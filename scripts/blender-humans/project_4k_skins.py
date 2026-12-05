"""Project Lee Perry-Smith's CC-BY 3.0 4K/6K DSLR head scan onto Earth Online's
canonical MPFB2 UV layout via headless Blender 5.3 Cycles baking, then combine
with 6 diverse MakeHuman CC0 photographic skin sets (`skins01`/`skins02`) into
6 non-repeating 4096x4096 PBR skin texture sets (`albedo.png`, `normal.png`,
`roughness_cavity_sss.png`, `wrinkle_normal.png`).

Zero painted-on hair/scalp/brow texture: scalp & brow regions are cleanly
de-painted into natural follicular skin so 3D GPU hair & brow strands shine.

Run headless via:
  blender --background --python scripts/blender-humans/project_4k_skins.py
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    GENERATED_DIR,
    LPS_SCAN_DIR,
    PHASE1_SKINS,
    WORK_DIR,
    gltf_to_blender_vec,
    write_png,
)

from bl_ext.blender_org.mpfb.services.locationservice import LocationService

BAKE_RES = 4096
# UV layout convention: Blender image buffers are bottom-up (row 0 = V=0 bottom);
# PNG files are top-down (row 0 = glTF V=0 top). We flip vertically right before PNG export!


def _img_to_np(img: bpy.types.Image) -> np.ndarray:
    """Read a Blender image into float32 (H, W, 4) bottom-up [0..1]."""
    w, h = img.size[0], img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    return buf.reshape(h, w, 4)


def _resize_bilinear(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Fast vectorized bilinear resize of float32 (H, W, C) array."""
    h, w = arr.shape[:2]
    if h == out_h and w == out_w:
        return arr.copy()
    ys = np.linspace(0.0, h - 1.0, out_h, dtype=np.float32)
    xs = np.linspace(0.0, w - 1.0, out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    top = arr[y0][:, x0] * (1.0 - wx) + arr[y0][:, x1] * wx
    bot = arr[y1][:, x0] * (1.0 - wx) + arr[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _box_blur(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable O(1)-per-pixel box blur on 2D or 3D float32 array using cumsum."""
    if radius <= 0:
        return arr.copy()
    k = 2 * radius + 1
    # Horizontal
    p = np.pad(arr, ((0, 0), (radius, radius)) + ((0, 0),) * (arr.ndim - 2), mode="edge")
    cs = np.cumsum(p, axis=1, dtype=np.float64)
    z = np.zeros((arr.shape[0], 1) + arr.shape[2:], dtype=np.float64)
    cs = np.concatenate([z, cs], axis=1)
    h_blur = ((cs[:, k:] - cs[:, :-k]) / k).astype(np.float32)
    # Vertical
    p2 = np.pad(h_blur, ((radius, radius), (0, 0)) + ((0, 0),) * (arr.ndim - 2), mode="edge")
    cs2 = np.cumsum(p2, axis=0, dtype=np.float64)
    z2 = np.zeros((1, arr.shape[1]) + arr.shape[2:], dtype=np.float64)
    cs2 = np.concatenate([z2, cs2], axis=0)
    return ((cs2[k:, :] - cs2[:-k, :]) / k).astype(np.float32)


def _height_to_normal(height: np.ndarray, strength: float) -> np.ndarray:
    """Convert scalar heightfield (H, W) [bottom-up] to tangent-space OpenGL normal map (H, W, 3) in [-1, 1].
    Note: since array row 0 is V=0 (bottom) and row H-1 is V=1 (top), +dy moves UP (+V = +Y tangent).
    """
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(height, dtype=np.float32)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    return np.stack([nx * inv_l, ny * inv_l, nz * inv_l], axis=-1).astype(np.float32)


def _blend_normals(n1: np.ndarray, n2: np.ndarray, weight2: np.ndarray | float = 1.0) -> np.ndarray:
    """Reoriented-style additive tangent normal detail blend."""
    w = weight2[..., None] if isinstance(weight2, np.ndarray) else weight2
    bx = n1[..., 0] + n2[..., 0] * (w[..., 0] if isinstance(w, np.ndarray) else w)
    by = n1[..., 1] + n2[..., 1] * (w[..., 0] if isinstance(w, np.ndarray) else w)
    bz = np.maximum(n1[..., 2] * (1.0 + (n2[..., 2] - 1.0) * (w[..., 0] if isinstance(w, np.ndarray) else w)), 0.15)
    inv_l = 1.0 / np.sqrt(bx * bx + by * by + bz * bz + 1e-12)
    return np.stack([bx * inv_l, by * inv_l, bz * inv_l], axis=-1).astype(np.float32)


def _setup_cycles_emit_bake(scene: bpy.types.Scene) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.render.bake.margin = 16
    scene.render.bake.margin_type = "EXTEND"


def _bake_lps_and_anatomy_plates() -> dict[str, np.ndarray]:
    """Run headless Blender Cycles EMIT baking to project:
      1. LPS CC-BY 3.0 6000x6000 `bump.png` -> 4096x4096 canonical UV
      2. LPS CC-BY 3.0 `Map-SPEC.jpg` -> 4096x4096 canonical UV
      3. LPS CC-BY 3.0 `lambertian.jpg` -> 4096x4096 canonical UV
      4. Canonical 3D position + anatomical region masks (`face`, `scalp`, `lips`, `ears`) -> 4096x4096 UV
    Caches intermediate plates under `_work/lps_plates_4k.npz` for fast deterministic reruns.
    """
    cache_path = WORK_DIR / "lps_plates_4k.npz"
    work_npz = np.load(WORK_DIR / "canonical_work.npz")
    eye_l_bl = gltf_to_blender_vec(work_npz["eye_l_gltf"])
    eye_r_bl = gltf_to_blender_vec(work_npz["eye_r_gltf"])
    nose_tip_bl = gltf_to_blender_vec(work_npz["nose_tip_gltf"])

    print("[skins] Opening canonical_body.blend and aligning Lee Perry-Smith 4K DSLR head scan...")
    bpy.ops.wm.open_mainfile(filepath=str(WORK_DIR / "canonical_body.blend"))
    scene = bpy.context.scene
    _setup_cycles_emit_bake(scene)

    body = bpy.data.objects["CanonicalSkinBody"]
    bco = np.array([v.co[:] for v in body.data.vertices], dtype=np.float32)
    face_vg = body.vertex_groups["face"].index
    scalp_vg = body.vertex_groups["scalp"].index
    ears_vg = body.vertex_groups["ears"].index
    lips_vg = body.vertex_groups["lips"].index

    is_face = np.array([any(g.group == face_vg and g.weight > 0.5 for g in v.groups) for v in body.data.vertices])
    is_scalp = np.array([any(g.group == scalp_vg and g.weight > 0.5 for g in v.groups) for v in body.data.vertices])
    is_ears = np.array([any(g.group == ears_vg and g.weight > 0.5 for g in v.groups) for v in body.data.vertices])
    is_lips = np.array([any(g.group == lips_vg and g.weight > 0.5 for g in v.groups) for v in body.data.vertices])

    canon_crown_z = float(np.max(bco[is_face, 2]))
    canon_head_w = float(np.max(bco[is_face, 0]) - np.min(bco[is_face, 0]))

    # Import LPS head.OBJ, reset object matrix to identity, and transform raw Y-up +Z-fwd -> Blender Z-up -Y-fwd!
    bpy.ops.wm.obj_import(
        filepath=str(LPS_SCAN_DIR / "head.OBJ"),
        forward_axis="NEGATIVE_Z",
        up_axis="Y",
    )
    lps = [o for o in bpy.data.objects if o != body and o.type == "MESH"][0]
    lps.name = "LpsHeadScan"
    lps.rotation_euler = (0.0, 0.0, 0.0)
    lps.location = (0.0, 0.0, 0.0)
    lps.scale = (1.0, 1.0, 1.0)
    # Remove any unresolved MTL textures (e.g. bump-lowRes.png) so Cycles stays 100% clean.
    for im in list(bpy.data.images):
        if not im.has_data and im.filepath:
            bpy.data.images.remove(im)

    # Raw vertices in head.OBJ have +Y up, +Z forward, +X left -> Blender Z-up -Y forward: (x, -z, y)!
    lco_raw = np.array([v.co[:] for v in lps.data.vertices], dtype=np.float32)
    lco_bl = np.stack([lco_raw[:, 0], -lco_raw[:, 2], lco_raw[:, 1]], axis=-1)

    # Exact landmark alignment: match LPS nose tip, crown height, and head width onto CanonicalSkinBody!
    l_top = lco_bl[lco_bl[:, 2] > -0.10]
    l_nose = l_top[np.argmin(l_top[:, 1])]  # front-most (-Y) in upper head = nose tip
    l_crown_z = float(np.max(l_top[:, 2]))
    l_head_w = float(np.max(l_top[:, 0]) - np.min(l_top[:, 0]))

    # Scale LPS head to match canonical crown-to-nose vertical & horizontal span cleanly.
    sx = 0.162 / max(l_head_w, 0.1)
    sz = (canon_crown_z - float(nose_tip_bl[2])) / max(l_crown_z - float(l_nose[2]), 0.1)
    sy = 0.5 * (sx + sz)
    s_vec = np.array([sx, sy, sz], dtype=np.float32)
    lco_aligned = (lco_bl - l_nose[None, :]) * s_vec[None, :] + nose_tip_bl[None, :]
    lps.data.vertices.foreach_set("co", lco_aligned.reshape(-1))
    lps.data.update()

    # Smooth Shrinkwrap onto CanonicalSkinBody so Cycles raycast achieves near-100% hit rate across face/ears/neck!
    sw = lps.modifiers.new("AlignWrap", "SHRINKWRAP")
    sw.wrap_method = "NEAREST_SURFACEPOINT"
    sw.wrap_mode = "ABOVE_SURFACE"
    sw.target = body
    sw.offset = 0.0020

    # Prepare target bake image & material on CanonicalSkinBody.
    target_img = bpy.data.images.new("BakeTarget", width=BAKE_RES, height=BAKE_RES, alpha=True, float_buffer=True)
    body_mat = bpy.data.materials.new("BodyBakeMat")
    body_mat.use_nodes = True
    bnt = body_mat.node_tree
    bnt.nodes.clear()
    b_out = bnt.nodes.new("ShaderNodeOutputMaterial")
    b_emit = bnt.nodes.new("ShaderNodeEmission")
    b_tex = bnt.nodes.new("ShaderNodeTexImage")
    b_tex.image = target_img
    bnt.links.new(b_emit.outputs["Emission"], b_out.inputs["Surface"])
    bnt.nodes.active = b_tex
    body.data.materials.clear()
    body.data.materials.append(body_mat)

    # Helper to bake one LPS texture onto CanonicalSkinBody via Cycles EMIT Selected-to-Active!
    lps_mat = bpy.data.materials.new("LpsEmitMat")
    lps_mat.use_nodes = True
    lnt = lps_mat.node_tree
    lnt.nodes.clear()
    l_out = lnt.nodes.new("ShaderNodeOutputMaterial")
    l_emit = lnt.nodes.new("ShaderNodeEmission")
    l_tex = lnt.nodes.new("ShaderNodeTexImage")
    lnt.links.new(l_tex.outputs["Color"], l_emit.inputs["Color"])
    lnt.links.new(l_emit.outputs["Emission"], l_out.inputs["Surface"])
    lps.data.materials.clear()
    lps.data.materials.append(lps_mat)

    def _bake_lps_tex(filename: str, colorspace: str) -> np.ndarray:
        src_img = bpy.data.images.load(str(LPS_SCAN_DIR / filename))
        src_img.colorspace_settings.name = colorspace
        l_tex.image = src_img
        # Clear target image to neutral 0.5 / 0 alpha so we know exact LPS coverage!
        target_img.pixels.foreach_set(np.zeros(BAKE_RES * BAKE_RES * 4, dtype=np.float32))
        bpy.ops.object.select_all(action="DESELECT")
        lps.select_set(True)
        body.select_set(True)
        bpy.context.view_layer.objects.active = body
        scene.render.bake.use_selected_to_active = True
        scene.render.bake.cage_extrusion = 0.020
        scene.render.bake.max_ray_distance = 0.035
        bpy.ops.object.bake(type="EMIT")
        arr = _img_to_np(target_img)
        bpy.data.images.remove(src_img)
        return arr

    print("[skins] Cycles EMIT baking LPS 6K bump.png -> 4K canonical UV...")
    lps_bump_4k = _bake_lps_tex("bump.png", "Non-Color")
    print("[skins] Cycles EMIT baking LPS Map-SPEC.jpg -> 4K canonical UV...")
    lps_spec_4k = _bake_lps_tex("Map-SPEC.jpg", "Non-Color")
    print("[skins] Cycles EMIT baking LPS 4K lambertian.jpg -> 4K canonical UV...")
    lps_alb_4k = _bake_lps_tex("lambertian.jpg", "sRGB")

    # Now bake CanonicalSkinBody's exact 3D coordinates + anatomical masks into 4K UV space!
    print("[skins] Cycles EMIT baking canonical 3D head-local position & anatomical UV masks...")
    # Store 3D head-relative coords normalized into [0, 1] in color attribute `PosAttr`
    # and masks (face, scalp, ears, lips) in `MaskAttr`.
    head_center_bl = np.array([0.0, float(nose_tip_bl[1]) + 0.08, float(eye_l_bl[2]) - 0.02], dtype=np.float32)
    pos_norm = np.clip((bco - head_center_bl[None, :]) / 0.40 + 0.5, 0.0, 1.0)

    def _bake_vertex_attr(attr_name: str, rgba_per_vert: np.ndarray) -> np.ndarray:
        ca = body.data.color_attributes.new(name=attr_name, type="FLOAT_COLOR", domain="POINT")
        ca.data.foreach_set("color", rgba_per_vert.astype(np.float32).reshape(-1))
        # Wire attribute -> emission on body_mat
        a_node = bnt.nodes.new("ShaderNodeAttribute")
        a_node.attribute_name = attr_name
        bnt.links.new(a_node.outputs["Color"], b_emit.inputs["Color"])
        bpy.ops.object.select_all(action="DESELECT")
        body.select_set(True)
        bpy.context.view_layer.objects.active = body
        scene.render.bake.use_selected_to_active = False
        bpy.ops.object.bake(type="EMIT")
        arr = _img_to_np(target_img)
        bnt.nodes.remove(a_node)
        return arr

    pos_rgba = np.ones((len(bco), 4), dtype=np.float32)
    pos_rgba[:, :3] = pos_norm
    uv_pos_4k = _bake_vertex_attr("PosAttr", pos_rgba)

    mask_rgba = np.stack([
        is_face.astype(np.float32),
        is_scalp.astype(np.float32),
        is_ears.astype(np.float32),
        is_lips.astype(np.float32),
    ], axis=-1)
    # Bake masks RGB (`face`, `scalp`, `ears`) and lips separately because Emission ignores alpha!
    mask_rgb_a = np.ones((len(bco), 4), dtype=np.float32)
    mask_rgb_a[:, :3] = mask_rgba[:, :3]
    uv_masks_4k = _bake_vertex_attr("MaskAttr", mask_rgb_a)

    lips_rgba = np.ones((len(bco), 4), dtype=np.float32)
    lips_rgba[:, 0] = is_lips.astype(np.float32)
    lips_rgba[:, 1] = np.clip((bco[:, 2] - 1.35) / 0.36, 0.0, 1.0)
    lips_rgba[:, 2] = 0.0
    uv_lips_4k = _bake_vertex_attr("LipsAttr", lips_rgba)

    plates = {
        "lps_bump": lps_bump_4k[:, :, 0].astype(np.float32),
        "lps_hit": ((lps_bump_4k[:, :, 0] > 0.01) & (uv_masks_4k[:, :, 0] > 0.3)).astype(np.float32),
        "lps_spec": lps_spec_4k[:, :, 0].astype(np.float32),
        "lps_alb": lps_alb_4k[:, :, :3].astype(np.float32),
        "uv_pos_bl": ((uv_pos_4k[:, :, :3] - 0.5) * 0.40 + head_center_bl[None, None, :]).astype(np.float32),
        "uv_face": uv_masks_4k[:, :, 0].astype(np.float32),
        "uv_scalp": uv_masks_4k[:, :, 1].astype(np.float32),
        "uv_ears": uv_masks_4k[:, :, 2].astype(np.float32),
        "uv_lips": uv_lips_4k[:, :, 0].astype(np.float32),
        "eye_l_bl": eye_l_bl.astype(np.float32),
        "eye_r_bl": eye_r_bl.astype(np.float32),
        "nose_tip_bl": nose_tip_bl.astype(np.float32),
    }
    print(f"[skins] LPS projection hit coverage on face UV: {float(np.mean(plates['lps_hit'][plates['uv_face'] > 0.5]))*100:.1f}%")
    return plates


def _synthesize_wrinkle_normal_4k(plates: dict[str, np.ndarray], lps_pore_hp: np.ndarray) -> np.ndarray:
    """Synthesize a genuine 4096x4096 anatomical dynamic expression wrinkle normal map
    in canonical MPFB2 UV space using exact 3D-in-UV head positions:
      - Frontalis horizontal forehead furrows
      - Corrugator vertical glabellar frown lines (between brows)
      - Radial orbicularis oculi crow's feet (lateral eye corners)
      - Nasolabial fold compression creases (alar wings to mouth corners)
      - Nasal bridge bunny lines
    Modulated by real projected LPS DSLR skin grain so dynamic tension wrinkles
    blend seamlessly with photographic skin pores.
    """
    p = plates["uv_pos_bl"]
    x, y, z = p[:, :, 0], p[:, :, 1], p[:, :, 2]
    face = plates["uv_face"]
    scalp = plates["uv_scalp"]
    el = plates["eye_l_bl"]
    er = plates["eye_r_bl"]
    nose = plates["nose_tip_bl"]
    eye_z = 0.5 * (el[2] + er[2])
    eye_y = 0.5 * (el[1] + er[1])
    front_face = np.clip(face * (1.0 - scalp) * np.clip((eye_y + 0.045 - y) / 0.035, 0.0, 1.0), 0.0, 1.0)

    h_w = np.zeros((BAKE_RES, BAKE_RES), dtype=np.float32)

    # 1. Forehead horizontal lines (4 natural slightly arched furrows above brow ridge).
    fh_z = (z - (eye_z + 0.028)) / 0.052
    fh_env = front_face * np.exp(-((np.abs(x) / 0.056) ** 2.4)) * np.clip(fh_z * (1.0 - fh_z) * 4.5, 0.0, 1.0)
    arch = 0.006 * (x / 0.055) ** 2
    fh_wave = np.cos((z - eye_z - 0.028 + arch) * (2.0 * math.pi / 0.0115))
    h_w -= 0.42 * fh_env * np.maximum(0.0, fh_wave) ** 1.6

    # 2. Glabellar vertical frown lines ("11" lines between eyebrows).
    gl_env = front_face * np.exp(-((z - (eye_z + 0.020)) / 0.015) ** 2) * np.exp(-((np.abs(x) - 0.008) / 0.011) ** 2)
    gl_wave = np.cos((np.abs(x) - 0.007) * (2.0 * math.pi / 0.0085))
    h_w -= 0.55 * gl_env * np.maximum(0.0, gl_wave) ** 1.8

    # 3. Crow's feet radial fans at left and right outer canthi.
    for ec, sign in [(el, 1.0), (er, -1.0)]:
        ox = (x - (ec[0] + sign * 0.017)) * sign
        oz = z - (ec[2] - 0.002)
        r = np.sqrt(ox * ox + oz * oz + 1e-10)
        ang = np.arctan2(oz, np.maximum(ox, 1e-4))
        cf_env = front_face * (ox > 0.0) * np.exp(-((r - 0.016) / 0.014) ** 2) * np.exp(-((ang / 0.68) ** 2))
        cf_rays = np.cos(ang * 10.5)
        h_w -= 0.48 * cf_env * np.maximum(0.0, cf_rays) ** 2.0

    # 4. Nasolabial fold creases sweeping from alar wings down toward outer mouth corners.
    ax = np.abs(x)
    nl_t = np.clip((nose[2] - 0.004 - z) / 0.055, 0.0, 1.0)
    nl_cx = 0.018 + 0.021 * nl_t + 0.004 * np.sin(nl_t * math.pi)
    nl_d = np.abs(ax - nl_cx)
    nl_env = front_face * np.clip(nl_t * (1.0 - nl_t) * 4.5, 0.0, 1.0) * np.exp(-(nl_d / 0.0055) ** 2)
    h_w -= 0.62 * nl_env

    # 5. Nasal bridge bunny lines.
    bn_env = front_face * np.exp(-((z - (eye_z - 0.014)) / 0.014) ** 2) * np.exp(-((ax - 0.011) / 0.010) ** 2)
    bn_wave = np.cos((z - eye_z + 0.35 * ax) * (2.0 * math.pi / 0.0055))
    h_w -= 0.30 * bn_env * np.maximum(0.0, bn_wave) ** 1.8

    # 6. Delicate organic under-eye lower-eyelid creases (`#247`: natural lived-in eye depth).
    for ec, sign in [(el, 1.0), (er, -1.0)]:
        ux = (x - ec[0]) * sign
        uz = z - (ec[2] - 0.013)
        ue_env = front_face * np.exp(-((ux / 0.017) ** 2)) * np.exp(-((uz / 0.0065) ** 2))
        ue_curve = uz - 0.0035 * ((ux / 0.016) ** 2)
        ue_wave = np.cos(ue_curve * (2.0 * math.pi / 0.0052))
        h_w -= 0.34 * ue_env * np.maximum(0.0, ue_wave) ** 1.8

    # Modulate wrinkles subtly with real LPS pore micro-variation so creases look organic, never CAD-smooth!
    h_w = h_w * (1.0 + 0.18 * np.clip(lps_pore_hp * 4.0, -0.35, 0.35))
    n_wrinkle = _height_to_normal(h_w, strength=6.5)
    return n_wrinkle


def _deterministic_fine_grain(h: int, w: int, seed: int) -> np.ndarray:
    """Fast non-repeating multi-scale fine dermis grain for body areas outside the LPS head scan."""
    rng = np.random.default_rng(seed)
    coarse = rng.standard_normal((h // 8, w // 8)).astype(np.float32)
    mid = rng.standard_normal((h // 4, w // 4)).astype(np.float32)
    fine = rng.standard_normal((h // 2, w // 2)).astype(np.float32)
    c_up = _resize_bilinear(coarse[:, :, None], h, w)[:, :, 0]
    m_up = _resize_bilinear(mid[:, :, None], h, w)[:, :, 0]
    f_up = _resize_bilinear(fine[:, :, None], h, w)[:, :, 0]
    return (0.45 * c_up + 0.35 * m_up + 0.20 * f_up).astype(np.float32)


def project_4k_skins() -> list[dict]:
    ud = LocationService.get_user_data()
    skins_root = Path(ud) / "skins"
    out_root = GENERATED_DIR / "skins"
    out_root.mkdir(parents=True, exist_ok=True)

    plates = _bake_lps_and_anatomy_plates()

    # Extract real regional DSLR pores from projected 6K LPS `bump.png` WITHOUT harsh low-frequency
    # seam folds or ear-concha tear artifacts (feathered smoothly down past jaw & neck!).
    lps_hit_raw = plates["lps_hit"]
    # Feather cleanly above jawline (`nose_z - 0.068`, smooth `radius=24`) so there is ZERO lacy
    # Cycles LPS ray-miss contour along the lower jaw/chin (`dna-macro-hair-and-garment.png`)!
    lps_interior = (_box_blur(lps_hit_raw, radius=24) > 0.985).astype(np.float32)
    face_interior = (_box_blur((plates["uv_face"] > 0.5).astype(np.float32), radius=16) > 0.97).astype(np.float32)
    ears_raw = _box_blur(plates["uv_ears"], radius=10)
    p_tmp = plates["uv_pos_bl"]
    neck_clean = np.clip((p_tmp[:, :, 2] - (float(plates["nose_tip_bl"][2]) - 0.056)) / 0.042, 0.0, 1.0)
    ear_safe = np.clip(1.0 - ears_raw * 1.4, 0.0, 1.0)
    lps_hit = _box_blur(lps_interior * face_interior * neck_clean * ear_safe, radius=24)

    bump_raw = plates["lps_bump"]
    bump_mid = _box_blur(bump_raw, radius=6)
    # Crisp high-pass DSLR skin pores only (strictly high-frequency -> crisp pores at 200%, ZERO gouges!).
    lps_pore_hp = np.clip(bump_raw - bump_mid, -0.042, 0.042) * lps_hit

    # Subtle LPS micro-albedo pore luminance modulation (strictly above lower jaw -> zero chin contour!).
    lps_alb_clean = np.clip((p_tmp[:, :, 2] - (float(plates["nose_tip_bl"][2]) - 0.046)) / 0.034, 0.0, 1.0)
    lps_lum = (0.299 * plates["lps_alb"][:, :, 0] + 0.587 * plates["lps_alb"][:, :, 1] + 0.114 * plates["lps_alb"][:, :, 2])
    lps_alb_hp = np.clip(lps_lum - _box_blur(lps_lum, radius=18), -0.040, 0.040) * lps_hit * lps_alb_clean

    # Real LPS DSLR regional specular oiliness (`Map-SPEC.jpg` projected onto canonical head UV).
    lps_spec = _box_blur(plates["lps_spec"], radius=12) * lps_hit + 0.35 * (1.0 - lps_hit)

    # Precompute anatomical 4K dynamic expression wrinkle normal map.
    print("[skins] Synthesizing 4K anatomical dynamic expression wrinkle normal map...")
    base_wrinkle_nrm = _synthesize_wrinkle_normal_4k(plates, lps_pore_hp)

    # Precompute non-repeating fine body grain for neck/arms/hands outside LPS head scan.
    body_grain = _deterministic_fine_grain(BAKE_RES, BAKE_RES, seed=4207)

    # Precompute anatomical UV masks for scalp de-painting, brow cleanup, SSS, and hemoglobin zones!
    p = plates["uv_pos_bl"]
    x, y, z = p[:, :, 0], p[:, :, 1], p[:, :, 2]
    el = plates["eye_l_bl"]
    er = plates["eye_r_bl"]
    nose = plates["nose_tip_bl"]
    eye_z = 0.5 * (el[2] + er[2])
    eye_y = 0.5 * (el[1] + er[1])
    face = plates["uv_face"]
    scalp = _box_blur(plates["uv_scalp"], radius=14)
    ears = _box_blur(plates["uv_ears"], radius=6)
    lips = _box_blur(plates["uv_lips"], radius=4)

    # Eyebrow mask in 3D head space (so painted MakeHuman brows are gently softened into natural skin under 3D brow strands!).
    brow_mask = np.zeros((BAKE_RES, BAKE_RES), dtype=np.float32)
    for ec, sign in [(el, 1.0), (er, -1.0)]:
        bx = (x - (ec[0] + sign * 0.003)) / 0.026
        bz = (z - (ec[2] + 0.0175)) / 0.0075
        bm_s = np.exp(-(bx * bx + bz * bz) * 1.4) * (y < eye_y + 0.012)
        brow_mask = np.maximum(brow_mask, bm_s)
    brow_mask = np.clip(brow_mask * face, 0.0, 1.0)

    # Precompute TRUE ANATOMICAL THICKNESS map (B channel of roughness_cavity_sss, matching
    # `people_hero_skin.wgsl:497`: low = thin translucent ear/ala cartilage, high = thick skull/hands/body!).
    d_nose = np.sqrt((x - nose[0]) ** 2 + (y - nose[1]) ** 2 + (z - nose[2]) ** 2)
    d_el = np.sqrt((x - el[0]) ** 2 + (y - el[1]) ** 2 + (z - el[2]) ** 2)
    d_er = np.sqrt((x - er[0]) ** 2 + (y - er[1]) ** 2 + (z - er[2]) ** 2)
    d_eye = np.minimum(d_el, d_er)

    cheek_m = face * (1.0 - scalp) * np.exp(-((np.abs(x) - 0.048) / 0.032) ** 2) * np.exp(-((z - (eye_z - 0.042)) / 0.034) ** 2)
    thick_map = np.full((BAKE_RES, BAKE_RES), 0.90, dtype=np.float32)  # thick body/hands/cranium (ZERO glowing hands!)
    thick_map = np.minimum(thick_map, 1.0 - 0.78 * ears)  # thin outer ears (~0.20 -> backlit crimson ear SSS!)
    thick_map = np.minimum(thick_map, 1.0 - 0.50 * np.clip(1.0 - d_nose / 0.022, 0.0, 1.0) * face)  # subtle nose alae (~0.45)
    thick_map = np.minimum(thick_map, 1.0 - 0.40 * lips)  # lips (~0.56)
    thick_map = np.minimum(thick_map, 1.0 - 0.34 * np.clip(1.0 - np.abs(d_eye - 0.015) / 0.009, 0.0, 1.0) * (y < eye_y + 0.006))
    thick_map = np.minimum(thick_map, 1.0 - 0.22 * cheek_m)  # cheeks (~0.74)
    thick_map = np.clip(thick_map, 0.16, 0.96)

    # Regional hemoglobin / melanin undertone map (A channel: 0.50 neutral, >0.5 rosy flush, <0.5 cool undertone).
    hemo_map = np.full((BAKE_RES, BAKE_RES), 0.50, dtype=np.float32)
    hemo_map += 0.14 * cheek_m
    hemo_map += 0.10 * np.clip(1.0 - d_nose / 0.022, 0.0, 1.0) * face
    hemo_map += 0.20 * lips
    hemo_map += 0.12 * ears
    orbital_m = face * np.exp(-((d_eye - 0.016) / 0.009) ** 2) * (z < eye_z - 0.004) * (y < eye_y + 0.006)
    hemo_map -= 0.10 * orbital_m
    hemo_map = np.clip(hemo_map, 0.25, 0.85)

    # Anatomical macro cavity AO (nostrils, eye sockets, ear concha) + gentle DSLR pore cavity AO.
    macro_ao = np.ones((BAKE_RES, BAKE_RES), dtype=np.float32)
    macro_ao -= 0.18 * np.clip(1.0 - d_eye / 0.022, 0.0, 1.0) * (y < eye_y + 0.008)
    macro_ao -= 0.24 * np.clip(1.0 - d_nose / 0.016, 0.0, 1.0) * (z < nose[2] - 0.006)
    macro_ao -= 0.14 * ears
    pore_ao_std = np.clip(1.0 + lps_pore_hp * 5.4, 0.72, 1.04)
    pore_ao_fair = np.clip(1.0 + lps_pore_hp * 7.2, 0.66, 1.05)

    # Precompute feathered follicular scalp root shadow starting softly right behind the front/temple
    # hairline (`z > eye_z + 0.044`, `y > eye_y + 0.040`, `radius=28`) so swept-back hairstyles
    # (`hair_ponytail_swept`) read lush & rooted with ZERO balding-stripe scalp flash (`#255`)!
    follicle_raw = (
        face
        * (1.0 - np.clip(ears * 2.2, 0.0, 1.0))
        * np.clip((z - (eye_z + 0.044)) / 0.024, 0.0, 1.0)
        + face
        * (1.0 - np.clip(ears * 2.2, 0.0, 1.0))
        * np.clip((y - (eye_y + 0.040)) / 0.026, 0.0, 1.0)
        * np.clip((z - (eye_z - 0.048)) / 0.028, 0.0, 1.0)
    )
    follicle_shadow = _box_blur(np.clip(follicle_raw, 0.0, 1.0), radius=28)

    # Internal mouth-bag UV mask in Blender bottom-up layout (`u >= 0.750`, `v_bl <= 0.145` <=>
    # glTF `v >= 0.855`): paint deep recessed oral maroon instead of bubblegum pink (#227)!
    mb_u0 = int(round(0.750 * BAKE_RES))
    mb_v1 = int(round(0.145 * BAKE_RES))
    mouth_bag_uv_mask = np.zeros((BAKE_RES, BAKE_RES), dtype=np.float32)
    mouth_bag_uv_mask[:mb_v1, mb_u0:] = 1.0
    mouth_bag_uv_mask = _box_blur(mouth_bag_uv_mask, radius=10)

    # Build all 6 non-repeating 4K PBR skin sets!
    skin_entries = []
    for si, scfg in enumerate(PHASE1_SKINS):
        sid = scfg["id"]
        sdir = out_root / sid
        sdir.mkdir(parents=True, exist_ok=True)
        print(f"[skins] ({si+1}/{len(PHASE1_SKINS)}) Generating 4K PBR set `{sid}` (melanin={scfg['melanin']}, age_tier={scfg['age_tier']})...")

        # Load primary + secondary MakeHuman CC0 photographic skins and upscale smoothly to 4K.
        im1 = bpy.data.images.load(str(skins_root / scfg["source_skin"]))
        a1 = _resize_bilinear(_img_to_np(im1)[:, :, :3], BAKE_RES, BAKE_RES)
        bpy.data.images.remove(im1)

        if scfg.get("secondary_skin") and scfg.get("secondary_blend", 0.0) > 0.0:
            im2 = bpy.data.images.load(str(skins_root / scfg["secondary_skin"]))
            a2 = _resize_bilinear(_img_to_np(im2)[:, :, :3], BAKE_RES, BAKE_RES)
            bpy.data.images.remove(im2)
            bw = float(scfg["secondary_blend"])
            alb = a1 * (1.0 - bw) + a2 * bw
        else:
            alb = a1

        # Apply natural per-set tone calibration (avoid uniform orange-peach studio tint!).
        tmul = np.array(scfg["tone_mul"], dtype=np.float32)[None, None, :]
        alb = np.clip(alb * tmul, 0.02, 0.98)

        # Sample clean forehead/cheek skin reference tone for scalp & painted-brow cleanup!
        forehead_zone = (face > 0.7) & (scalp < 0.05) & (z > eye_z + 0.022) & (z < eye_z + 0.055) & (np.abs(x) < 0.045) & (y < eye_y + 0.02)
        if np.any(forehead_zone):
            ref_skin_rgb = np.median(alb[forehead_zone], axis=0).astype(np.float32)
        else:
            ref_skin_rgb = np.array([0.65, 0.48, 0.38], dtype=np.float32)

        # Cleanly de-paint MakeHuman hair & painted eyebrows, then apply a gentle feathered follicular
        # root shadow strictly behind the hairline so fine 0.20 mm 3D strands never show bright pink scalp!
        scalp_clean = np.clip(ref_skin_rgb[None, None, :] * (0.94 + 0.025 * body_grain[:, :, None]), 0.03, 0.96)
        scalp_blend = np.clip(scalp * 1.15, 0.0, 1.0) * 0.92
        alb = alb * (1.0 - scalp_blend[:, :, None]) + scalp_clean * scalp_blend[:, :, None]
        # Subtle natural follicular density tint (lighter ash for silver/salt-pepper mature sets, deeper root shadow for dark hair)
        fol_mul = 0.85 if sid == "skin_fair_mature_weathered" else (0.80 if sid == "skin_tan_mature_asian" else 0.68)
        alb = alb * (1.0 - follicle_shadow[:, :, None] * (1.0 - fol_mul))
        # Soften painted eyebrow pigment by 55% (retaining a delicate feathered 45% natural brow-shadow
        # undertone under fine 3D brow strands so lighter/female brows read clearly & naturally! #240)
        brow_clean = np.clip(ref_skin_rgb[None, None, :] * 0.94, 0.03, 0.96)
        alb = alb * (1.0 - brow_mask[:, :, None] * 0.55) + brow_clean * (brow_mask[:, :, None] * 0.55)

        # Subtle organic multi-scale dermal pigment & capillary mottling across face (`#255`: kills
        # uniform plastic putty look on sunlit fair/tan faces while staying 100% photographic!)
        m_rng = np.random.default_rng(700 + si * 97)
        mc_r = _resize_bilinear(m_rng.standard_normal((BAKE_RES // 64, BAKE_RES // 64, 1)).astype(np.float32), BAKE_RES, BAKE_RES)[:, :, 0]
        mc_g = _resize_bilinear(m_rng.standard_normal((BAKE_RES // 32, BAKE_RES // 32, 1)).astype(np.float32), BAKE_RES, BAKE_RES)[:, :, 0]
        mottle_mask = face * (1.0 - scalp) * (1.0 - lips)
        mottle_warm = np.clip(mc_r * 0.015 + mc_g * 0.010, -0.026, 0.026) * mottle_mask
        mottle_cool = np.clip(-mc_r * 0.008 + mc_g * 0.012, -0.020, 0.020) * mottle_mask
        alb[:, :, 0] = np.clip(alb[:, :, 0] * (1.0 + mottle_warm * 1.15), 0.015, 0.98)
        alb[:, :, 1] = np.clip(alb[:, :, 1] * (1.0 + mottle_cool * 0.70), 0.015, 0.98)
        alb[:, :, 2] = np.clip(alb[:, :, 2] * (1.0 - mottle_warm * 0.65 + mottle_cool * 0.45), 0.015, 0.98)

        # Crisp real projected 4K Lee Perry-Smith DSLR pore micro-albedo variation (boosted slightly
        # on fair/tan sets so sunlit `Panel 1` skin reads with real macro pore relief like `Panel 8`!)
        is_fair_tan = int(scfg["melanin"]) < 150
        pore_alb_k = 1.15 if is_fair_tan else 0.88
        pore_albedo_mod = np.clip(1.0 + lps_alb_hp * 0.42 + lps_pore_hp * pore_alb_k, 0.88, 1.08)
        alb = np.clip(alb * pore_albedo_mod[:, :, None], 0.015, 0.98)

        # Paint internal mouth-bag UV region deep shadowed oral maroon (ZERO bright pink nostrils/void!)
        oral_dark = np.array([0.19, 0.075, 0.068], dtype=np.float32)[None, None, :]
        alb = alb * (1.0 - mouth_bag_uv_mask[:, :, None]) + oral_dark * mouth_bag_uv_mask[:, :, None]

        # Natural subtle organic nose-bridge & upper-cheek sun-freckles on freckled & fair sets!
        if scfg.get("has_freckles", False) or sid == "skin_fair_warm_young":
            f_rng = np.random.default_rng(1000 + si * 73)
            f_noise = f_rng.random((BAKE_RES // 4, BAKE_RES // 4)).astype(np.float32)
            thr = 0.978 if scfg.get("has_freckles", False) else 0.988
            f_spots = (f_noise > thr).astype(np.float32)
            f_spots = _box_blur(_resize_bilinear(f_spots[:, :, None], BAKE_RES, BAKE_RES)[:, :, 0], radius=2)
            f_zone = face * (1.0 - scalp) * np.exp(-((np.abs(x) / 0.058) ** 2)) * np.exp(-((z - (nose[2] + 0.008)) / 0.028) ** 2) * (y < eye_y + 0.015)
            f_max = 0.24 if scfg.get("has_freckles", False) else 0.11
            f_w = np.clip(f_spots * f_zone * 1.1, 0.0, f_max)
            freckle_tint = np.array([0.78, 0.64, 0.52], dtype=np.float32)[None, None, :]
            alb = alb * (1.0 - f_w[:, :, None]) + (alb * freckle_tint) * f_w[:, :, None]

        # Build CRISP photographic 4K tangent-space normal map (high-pass DSLR pores + subtle dermis
        # micro-grain so 200% macro renders read as real photographic pores, never smooth clay!).
        pore_s = float(scfg["pore_strength"])
        height_4k = (
            lps_pore_hp * (1.30 * pore_s)
            + body_grain * (0.0055 * (1.0 - 0.45 * lps_hit))
        )
        nrm_4k = _height_to_normal(height_4k, strength=21.8)
        # Natural lived-in periorbital, under-eye, glabella & nasolabial aging creases (`static_w = 0.20 / 0.34`,
        # strongly damped on upper forehead so close-ups feel lived-in with ZERO harsh forehead gouges! #255).
        if scfg["age_tier"] >= 1:
            base_sw = 0.20 if scfg["age_tier"] == 1 else 0.34
            fh_damp = 1.0 - 0.72 * np.clip((z - (eye_z + 0.022)) / 0.024, 0.0, 1.0)
            nrm_4k = _blend_normals(nrm_4k, base_wrinkle_nrm, weight2=base_sw * fh_damp)

        # Calibrated velvety-matte human skin roughness (`0.45..0.72` base; deep melanin reaches
        # ~0.64-0.70 velvety satin -> cures glossy dark-skin plastic hotspots in `frame_0030` R!).
        t_zone = face * (1.0 - scalp) * np.exp(-((np.abs(x) / 0.032) ** 2)) * np.exp(-((z - (nose[2] + 0.022)) / 0.055) ** 2) * (y < eye_y + 0.015)
        rough = np.clip(0.62 - 0.10 * lps_spec - 0.08 * t_zone + float(scfg["roughness_bias"]), 0.45, 0.72)
        rough = rough * (1.0 - 0.55 * lips) + 0.38 * (0.55 * lips)
        rough = np.clip(rough - lps_pore_hp * 0.78 + body_grain * 0.014, 0.36, 0.76)
        rough = rough * (1.0 - mouth_bag_uv_mask) + 0.58 * mouth_bag_uv_mask

        cavity_ao_base = np.clip(macro_ao * (pore_ao_fair if is_fair_tan else pore_ao_std), 0.40, 1.0)
        cav = np.clip(cavity_ao_base - (0.055 * scfg["age_tier"]) * (1.0 - np.clip(base_wrinkle_nrm[:, :, 2], 0.0, 1.0)), 0.36, 1.0)
        cav = cav * (1.0 - mouth_bag_uv_mask) + 0.30 * mouth_bag_uv_mask
        # B = true anatomical thickness (`thick_map`: 0.90 thick body/hands, 0.20 thin ear rim)!
        rcs = np.stack([rough, cav, thick_map, hemo_map], axis=-1)

        # Gentle dynamic expression wrinkle normal scaled by age maturity.
        w_scale = 0.72 + 0.18 * scfg["age_tier"]
        w_nrm = _blend_normals(np.array([0.0, 0.0, 1.0], dtype=np.float32), base_wrinkle_nrm, weight2=w_scale)

        # Flip vertically (Blender bottom-up -> PNG/glTF top-down) and save crisp 4K PNGs!
        alb_u8 = np.clip(np.round(alb[::-1] * 255.0), 0, 255).astype(np.uint8)
        nrm_u8 = np.clip(np.round((nrm_4k[::-1] * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        rcs_u8 = np.clip(np.round(rcs[::-1] * 255.0), 0, 255).astype(np.uint8)
        wrn_u8 = np.clip(np.round((w_nrm[::-1] * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

        write_png(sdir / "albedo.png", alb_u8, compress_level=2)
        write_png(sdir / "normal.png", nrm_u8, compress_level=2)
        write_png(sdir / "roughness_cavity_sss.png", rcs_u8, compress_level=2)
        write_png(sdir / "wrinkle_normal.png", wrn_u8, compress_level=2)

        skin_entries.append({
            "id": sid,
            "res": BAKE_RES,
            "melanin": scfg["melanin"],
            "age_tier": scfg["age_tier"],
            "sex_hint": scfg["sex_hint"],
            "has_freckles": scfg["has_freckles"],
            "default_iris_idx": scfg["default_iris_idx"],
            "albedo": f"skins/{sid}/albedo.png",
            "normal": f"skins/{sid}/normal.png",
            "roughness_cavity_sss": f"skins/{sid}/roughness_cavity_sss.png",
            "wrinkle_normal": f"skins/{sid}/wrinkle_normal.png",
        })
        print(f"  Wrote 4K PBR skin set `{sid}` -> {sdir}")

    print(f"[skins] DONE! Generated {len(skin_entries)} non-repeating 4096x4096 photographic PBR skin sets.")
    return skin_entries


if __name__ == "__main__":
    project_4k_skins()

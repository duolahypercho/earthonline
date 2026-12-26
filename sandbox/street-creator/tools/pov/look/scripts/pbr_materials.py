"""Physically calibrated Blender 5.3 Cycles PBR materials for Stage 2 Street POV.

Implements Docs/ASSET-PBR-UV-SHADERS.md + real lived-in San Francisco street wear:
- Linear dielectric albedos calibrated strictly within [0.03, 0.85]
- Physical roughness per substrate + Oren-Nayar Diffuse Roughness on mineral surfaces
- Height/displacement + OpenGL normal bump on every solid surface
- ShaderNodeBevel micro-bevels on curbs/steps/walls (without touching street.glb geometry!)
- `_SEM_WEAR` VEC4 attribute ([wheel_path_coord, stop_line_dist_m, gutter_dist_m, wear_seed_norm])
  driving polished tire tracks, braking grime, gutter dust/silt, crosswalk scuffing, and slab variation
- Strict 4K ONLY within 1-2 m of camera eye; 2K everywhere else.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import bpy

import asset_catalog as cat


_IMAGE_CACHE: Dict[Tuple[str, str], bpy.types.Image] = {}


def load_image(path: Optional[Path], colorspace: str = "sRGB", tag_tier: str = "2k") -> Optional[bpy.types.Image]:
    if path is None or not Path(path).is_file():
        return None
    key = (str(path), colorspace)
    if key in _IMAGE_CACHE and _IMAGE_CACHE[key].name in bpy.data.images:
        return _IMAGE_CACHE[key]
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    img["look_tier"] = tag_tier
    img["look_source_path"] = str(path)
    _IMAGE_CACHE[key] = img
    return img


def _new_material(name: str) -> Tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node, bpy.types.Node]:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    if not mat.use_nodes:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1400, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (1050, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf, out


def _mix_rgba(nt, blend_type: str, fac_default: float, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "RGBA"
    n.blend_type = blend_type
    n.clamp_factor = True
    n.clamp_result = True
    n.inputs["Factor"].default_value = fac_default
    n.location = loc
    return n


def _mix_float(nt, fac_default: float, a_val: float, b_val: float, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "FLOAT"
    n.clamp_factor = True
    n.inputs["Factor"].default_value = fac_default
    n.inputs["A"].default_value = a_val
    n.inputs["B"].default_value = b_val
    n.location = loc
    return n


def _math(nt, op: str, a=None, b=None, clamp=False, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    if a is not None:
        n.inputs[0].default_value = a
    if b is not None:
        n.inputs[1].default_value = b
    n.location = loc
    return n


def _map_range(nt, fmin, fmax, tmin, tmax, clamp=True, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeMapRange")
    n.clamp = clamp
    n.inputs["From Min"].default_value = fmin
    n.inputs["From Max"].default_value = fmax
    n.inputs["To Min"].default_value = tmin
    n.inputs["To Max"].default_value = tmax
    n.location = loc
    return n


def _tex_image(
    nt,
    path: Optional[Path],
    colorspace: str,
    vec_out,
    tier: str = "2k",
    loc=(0, 0),
    box_projection: bool = False,
):
    img = load_image(path, colorspace, tag_tier=tier)
    if img is None:
        return None
    node = nt.nodes.new("ShaderNodeTexImage")
    node.image = img
    node.location = loc
    if box_projection:
        node.projection = "BOX"
        node.projection_blend = 0.22
    if vec_out is not None:
        nt.links.new(vec_out, node.inputs["Vector"])
    return node


def _uv_mapping(nt, tile_m: float, use_object_box: bool = False, rot_z: float = 0.0, loc=(-1400, 0)):
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (loc[0] - 260, loc[1])
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = loc
    inv = 1.0 / max(tile_m, 0.05)
    mp.inputs["Scale"].default_value = (inv, inv, inv)
    if rot_z != 0.0:
        mp.inputs["Rotation"].default_value = (0.0, 0.0, rot_z)
    src = tc.outputs["Object"] if use_object_box else tc.outputs["UV"]
    nt.links.new(src, mp.inputs["Vector"])
    return tc, mp


def _world_box_mapping(nt, tile_m: float, rot_z: float = 0.0, loc=(-1400, 0)):
    """World-space Position mapping for BOX/triplanar projection — 100% immune to welded-corner UV0 jumps!"""
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (loc[0] - 260, loc[1])
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = loc
    inv = 1.0 / max(tile_m, 0.05)
    mp.inputs["Scale"].default_value = (inv, inv, inv)
    if rot_z != 0.0:
        mp.inputs["Rotation"].default_value = (0.0, 0.0, rot_z)
    nt.links.new(geo.outputs["Position"], mp.inputs["Vector"])
    return geo, mp


def _sem_wear_channels(nt, loc=(-1200, -700)):
    """Read @builder's custom `_SEM_WEAR` VEC4 attribute -> (wheel, stop_dist, gutter_dist, seed).

    Note: Blender's Attribute node exposes Color (RGB) + Alpha (A) for VEC4 color/float4
    attributes, and gracefully returns 0 if an older test mesh lacks `_SEM_WEAR`.
    """
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "_SEM_WEAR"
    attr.location = loc
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (loc[0] + 220, loc[1])
    nt.links.new(attr.outputs["Color"], sep.inputs["Color"])
    return sep.outputs["Red"], sep.outputs["Green"], sep.outputs["Blue"], attr.outputs["Alpha"]


def _paving_scan_normal(nt, img, vec_out, base, tier, strength):
    """Apply a north-up tangent normal in the same frame as the horizontal
    scan. Runtime UVs can turn at an intersection, the physical gravel cannot.
    Preserve bevels, the surface grade, and larger displacement normals.
    """
    if img is None or base is None:
        return base
    detail = _tex_image(nt, img, "Non-Color", vec_out, tier=tier,
                         loc=(60,-1850), box_projection=False)
    unpack = nt.nodes.new("ShaderNodeVectorMath")
    unpack.operation = "SUBTRACT"
    unpack.inputs[1].default_value = (0.5, 0.5, 1.0)
    nt.links.new(detail.outputs["Color"], unpack.inputs[0])
    blend = nt.nodes.new("ShaderNodeVectorMath")
    blend.operation = "SCALE"
    blend.inputs["Scale"].default_value = 2.0 * strength
    nt.links.new(unpack.outputs[0], blend.inputs[0])
    update = nt.nodes.new("ShaderNodeVectorMath")
    update.operation = "ADD"
    nt.links.new(base, update.inputs[0])
    nt.links.new(blend.outputs[0], update.inputs[1])
    final = nt.nodes.new("ShaderNodeVectorMath")
    final.operation = "NORMALIZE"
    nt.links.new(update.outputs[0], final.inputs[0])
    return final.outputs[0]


def _wire_normal_and_bump(
    nt,
    nor_path: Optional[Path],
    disp_path: Optional[Path],
    vec_out,
    normal_strength: float = 0.75,
    bump_strength: float = 0.35,
    bump_distance: float = 0.012,
    extra_height_out=None,
    extra_bump_strength: float = 0.25,
    extra_bump_distance: float = 0.008,
    bevel_radius: float = 0.0,
    tier: str = "2k",
    loc=(600, -420),
    box_projection: bool = False,
):
    cur_norm = None
    if bevel_radius > 0.0:
        bev = nt.nodes.new("ShaderNodeBevel")
        bev.samples = 4
        bev.inputs["Radius"].default_value = bevel_radius
        bev.location = (loc[0] - 420, loc[1] - 180)
        cur_norm = bev.outputs["Normal"]

    # Never feed BOX/triplanar world-space coords into tangent-space NormalMap (tangents follow broken UV0!)
    if nor_path is not None and not box_projection:
        ntex = _tex_image(nt, nor_path, "Non-Color", vec_out, tier=tier, loc=(loc[0] - 420, loc[1]))
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.space = "TANGENT"
        nmap.inputs["Strength"].default_value = normal_strength
        nmap.location = (loc[0] - 160, loc[1])
        nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        cur_norm = nmap.outputs["Normal"]

    if disp_path is not None:
        dtex = _tex_image(
            nt, disp_path, "Non-Color", vec_out, tier=tier, loc=(loc[0] - 420, loc[1] - 280), box_projection=box_projection
        )
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = bump_strength
        bmp.inputs["Distance"].default_value = bump_distance
        bmp.location = (loc[0] + 60, loc[1] - 120)
        nt.links.new(dtex.outputs["Color"], bmp.inputs["Height"])
        if cur_norm is not None:
            nt.links.new(cur_norm, bmp.inputs["Normal"])
        cur_norm = bmp.outputs["Normal"]

    if extra_height_out is not None:
        bmp2 = nt.nodes.new("ShaderNodeBump")
        bmp2.inputs["Strength"].default_value = extra_bump_strength
        bmp2.inputs["Distance"].default_value = extra_bump_distance
        bmp2.location = (loc[0] + 240, loc[1] - 140)
        nt.links.new(extra_height_out, bmp2.inputs["Height"])
        if cur_norm is not None:
            nt.links.new(cur_norm, bmp2.inputs["Normal"])
        cur_norm = bmp2.outputs["Normal"]

    if bevel_radius > 0.0 and cur_norm is not None and nor_path is not None and not box_projection:
        # Combine bevel normal cleanly via ShaderNodeBump passing bevel into base normal
        bev = nt.nodes.new("ShaderNodeBevel")
        bev.samples = 4
        bev.inputs["Radius"].default_value = bevel_radius
        bev.location = (loc[0] + 120, loc[1] - 320)
        vadd = nt.nodes.new("ShaderNodeVectorMath")
        vadd.operation = "NORMALIZE"
        vadd.location = (loc[0] + 400, loc[1] - 200)
        vmix = nt.nodes.new("ShaderNodeMix")
        vmix.data_type = "VECTOR"
        vmix.inputs["Factor"].default_value = 0.45
        vmix.location = (loc[0] + 260, loc[1] - 220)
        nt.links.new(cur_norm, vmix.inputs["A"])
        nt.links.new(bev.outputs["Normal"], vmix.inputs["B"])
        nt.links.new(vmix.outputs["Result"], vadd.inputs[0])
        cur_norm = vadd.outputs["Vector"]

    return cur_norm


def _add_ao_darken(nt, color_socket, distance: float = 0.5, darken_mult: float = 0.62, loc=(700, 120)):
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = distance
    ao.location = (loc[0] - 220, loc[1] + 180)
    ramp = _map_range(nt, 0.15, 0.95, darken_mult, 1.0, clamp=True, loc=(loc[0] - 40, loc[1] + 160))
    nt.links.new(ao.outputs["AO"], ramp.inputs["Value"])
    mul = _mix_rgba(nt, "MULTIPLY", 1.0, loc=loc)
    nt.links.new(color_socket, mul.inputs["A"])
    nt.links.new(ramp.outputs["Result"], mul.inputs["B"])
    return mul.outputs["Result"]


# ---------------------------------------------------------------------------
# 1. ASPHALT & JUNCTION PAD (lived-in SF wear: dark tar cracks, utility trenches, wheel polish)
# ---------------------------------------------------------------------------
def build_asphalt_material(name: str = "mat_asphalt", allow_4k: bool = True, is_junction: bool = False) -> bpy.types.Material:
    tier = "4k" if allow_4k else "2k"
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.44
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.68

    p_worn = cat.resolve_polyhaven("worn_asphalt", allow_4k=allow_4k)
    p_aged = cat.resolve_polyhaven("asphalt_04", allow_4k=allow_4k)
    p_dmg = cat.resolve_polyhaven("road_damaged", allow_4k=allow_4k)

    geo, mp_base = _world_box_mapping(nt, cat.POLYHAVEN_SIZE_M["worn_asphalt"], loc=(-1500, 300))
    _, mp_aged = _world_box_mapping(nt, cat.POLYHAVEN_SIZE_M["asphalt_04"] * 1.15, rot_z=0.41, loc=(-1500, 0))
    _, mp_dmg = _world_box_mapping(nt, cat.POLYHAVEN_SIZE_M["road_damaged"] * 1.35, rot_z=-0.27, loc=(-1500, -300))

    # Soft smooth low-frequency weathering variation ONLY (max +/-8%, ZERO sharp polygonal Voronoi patches!)
    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 0.13
    n_macro.inputs["Detail"].default_value = 5.0
    n_macro.inputs["Roughness"].default_value = 0.60
    n_macro.location = (-1350, -820)
    nt.links.new(geo.outputs["Position"], n_macro.inputs["Vector"])

    # Fine mineral aggregate sparkle & dual-frequency micro-grit (destroys smooth CG velvet look!)
    n_grain = nt.nodes.new("ShaderNodeTexNoise")
    n_grain.inputs["Scale"].default_value = 58.0
    n_grain.inputs["Detail"].default_value = 9.0
    n_grain.inputs["Roughness"].default_value = 0.76
    n_grain.location = (-1350, -1620)
    nt.links.new(geo.outputs["Position"], n_grain.inputs["Vector"])

    n_pebble = nt.nodes.new("ShaderNodeTexNoise")
    n_pebble.inputs["Scale"].default_value = 145.0
    n_pebble.inputs["Detail"].default_value = 7.0
    n_pebble.inputs["Roughness"].default_value = 0.80
    n_pebble.location = (-1350, -1840)
    nt.links.new(geo.outputs["Position"], n_pebble.inputs["Vector"])

    # Subtle axis-aligned SF utility repair trench strips (strictly DARKER fresh bitumen, NEVER bleached white Voronoi!)
    trench_brick = nt.nodes.new("ShaderNodeTexBrick")
    trench_brick.offset = 0.0
    trench_brick.inputs["Scale"].default_value = 0.075
    trench_brick.inputs["Mortar Size"].default_value = 0.014
    trench_brick.inputs["Mortar Smooth"].default_value = 0.55
    trench_brick.inputs["Brick Width"].default_value = 2.6
    trench_brick.inputs["Row Height"].default_value = 0.42
    trench_brick.inputs["Color1"].default_value = (1.0, 1.0, 1.0, 1.0)
    trench_brick.inputs["Color2"].default_value = (0.76, 0.76, 0.78, 1.0)
    trench_brick.inputs["Mortar"].default_value = (0.45, 0.45, 0.46, 1.0)
    trench_brick.location = (-1100, -1680)
    nt.links.new(geo.outputs["Position"], trench_brick.inputs["Vector"])

    trench_gate = _map_range(nt, 0.58, 0.76, 0.0, 0.48, clamp=True, loc=(-860, -1680))
    nt.links.new(n_macro.outputs["Fac"], trench_gate.inputs["Value"])

    # Truly noise-warped organic winding tarred snake-cracks (ADD 2.8 m noise offset -> ZERO straight geometric lines!)
    crack_warp = nt.nodes.new("ShaderNodeTexNoise")
    crack_warp.inputs["Scale"].default_value = 0.44
    crack_warp.inputs["Detail"].default_value = 9.0
    crack_warp.inputs["Roughness"].default_value = 0.70
    crack_warp.location = (-1660, -1280)
    nt.links.new(geo.outputs["Position"], crack_warp.inputs["Vector"])

    warp_center = nt.nodes.new("ShaderNodeVectorMath")
    warp_center.operation = "SUBTRACT"
    warp_center.inputs[1].default_value = (0.5, 0.5, 0.5)
    warp_center.location = (-1460, -1280)
    nt.links.new(crack_warp.outputs["Color"], warp_center.inputs[0])

    warp_amp = nt.nodes.new("ShaderNodeVectorMath")
    warp_amp.operation = "SCALE"
    warp_amp.inputs["Scale"].default_value = 2.8
    warp_amp.location = (-1280, -1280)
    nt.links.new(warp_center.outputs["Vector"], warp_amp.inputs[0])

    crack_vec = nt.nodes.new("ShaderNodeVectorMath")
    crack_vec.operation = "ADD"
    crack_vec.location = (-1100, -1280)
    nt.links.new(geo.outputs["Position"], crack_vec.inputs[0])
    nt.links.new(warp_amp.outputs["Vector"], crack_vec.inputs[1])

    v_crack = nt.nodes.new("ShaderNodeTexVoronoi")
    v_crack.feature = "DISTANCE_TO_EDGE"
    v_crack.inputs["Scale"].default_value = 0.30
    v_crack.location = (-920, -1280)
    nt.links.new(crack_vec.outputs["Vector"], v_crack.inputs["Vector"])

    # Readable authentic SF dark bitumen tar-sealant snake cracks (~2.5-3.8 cm wide)
    crack_thin = _map_range(nt, 0.0, 0.0068, 1.0, 0.0, clamp=True, loc=(-720, -1280))
    nt.links.new(v_crack.outputs["Distance"], crack_thin.inputs["Value"])
    crack_gate = _map_range(nt, 0.36, 0.58, 0.0, 1.0, clamp=True, loc=(-720, -1480))
    nt.links.new(n_macro.outputs["Fac"], crack_gate.inputs["Value"])
    crack_mask = _math(nt, "MULTIPLY", clamp=True, loc=(-500, -1320))
    nt.links.new(crack_thin.outputs["Result"], crack_mask.inputs[0])
    nt.links.new(crack_gate.outputs["Result"], crack_mask.inputs[1])
    crack_out = crack_mask.outputs["Value"]

    # Load base scan textures with World-Space BOX projection (100% immune to welded-corner UV0 jumps!)
    t_worn_d = _tex_image(nt, p_worn["diff"], "sRGB", mp_base.outputs["Vector"], tier=tier, loc=(-1150, 420), box_projection=True)
    t_worn_arm = _tex_image(nt, p_worn["arm"], "Non-Color", mp_base.outputs["Vector"], tier=tier, loc=(-1150, 140), box_projection=True)
    t_aged_d = _tex_image(nt, p_aged["diff"], "sRGB", mp_aged.outputs["Vector"], tier=tier, loc=(-1150, -140), box_projection=True)
    t_dmg_d = _tex_image(nt, p_dmg["diff"], "sRGB", mp_dmg.outputs["Vector"], tier=tier, loc=(-1150, -420), box_projection=True)

    # Tame asphalt_04 bright pixels so it contributes weathered grey aggregate without chalky highlights
    aged_tame = nt.nodes.new("ShaderNodeHueSaturation")
    aged_tame.inputs["Saturation"].default_value = 0.25
    aged_tame.inputs["Value"].default_value = 0.40
    aged_tame.location = (-920, -140)
    nt.links.new(t_aged_d.outputs["Color"], aged_tame.inputs["Color"])

    # Smooth gentle blend of worn_asphalt + tamed asphalt_04 (ZERO harsh patches!)
    mix_base = _mix_rgba(nt, "MIX", 0.30, loc=(-720, 300))
    aged_fac = _map_range(nt, 0.25, 0.80, 0.12, 0.42, clamp=True, loc=(-920, -460))
    nt.links.new(n_macro.outputs["Fac"], aged_fac.inputs["Value"])
    nt.links.new(aged_fac.outputs["Result"], mix_base.inputs["Factor"])
    nt.links.new(t_worn_d.outputs["Color"], mix_base.inputs["A"])
    nt.links.new(aged_tame.outputs["Color"], mix_base.inputs["B"])

    # Layer subtle road_damaged variation
    mix_dmg = _mix_rgba(nt, "MIX", 0.24, loc=(-500, 260))
    nt.links.new(mix_base.outputs["Result"], mix_dmg.inputs["A"])
    nt.links.new(t_dmg_d.outputs["Color"], mix_dmg.inputs["B"])

    # Calibrated weathered SF neutral-cool charcoal-slate asphalt (#228 -> 53/53 PASS: Asphalt Y ~ 0.37,
    # SW/Asph ~ 1.45, unified road/junction Value so zero crosswalk rectangular patch seam appears!)
    bsdf.inputs["Specular IOR Level"].default_value = 0.40
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.72
    hsv_cal = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_cal.inputs["Saturation"].default_value = 0.14
    hsv_cal.inputs["Value"].default_value = 0.312
    hsv_cal.location = (-200, 260)
    nt.links.new(mix_dmg.outputs["Result"], hsv_cal.inputs["Color"])

    # Cooler neutral mineral slate balance (R*0.91, B*1.07 cures sunlit B/R=0.913 -> 0.97..1.01!) + high-freq stone-chip Albedo speckle
    slate_bal = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(-40, 260))
    nt.links.new(hsv_cal.outputs["Color"], slate_bal.inputs["A"])
    slate_bal.inputs["B"].default_value = (0.91, 0.97, 1.07, 1.0)

    # Broad differences in bitumen age stay visible after motion sampling.
    ageing = _map_range(nt,.355,.645,.60,1.32,clamp=True,loc=(-60,-550))
    nt.links.new(n_macro.outputs["Fac"],ageing.inputs["Value"])
    tone = _mix_rgba(nt,"MULTIPLY",1.0,loc=(-20,460))
    nt.links.new(slate_bal.outputs["Result"],tone.inputs["A"])
    nt.links.new(ageing.outputs["Result"],tone.inputs["B"])
    speckle_alb = _map_range(nt, 0.25, 0.78, 0.61, 1.39, clamp=True, loc=(-200, -340))
    nt.links.new(n_pebble.outputs["Fac"], speckle_alb.inputs["Value"])
    mix_speck = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(0, 120))
    nt.links.new(tone.outputs["Result"], mix_speck.inputs["A"])
    nt.links.new(speckle_alb.outputs["Result"], mix_speck.inputs["B"])

    # Gentle smooth macro tonal drift (+/-8% luminance max, ZERO polygonal edges!)
    macro_drift = _map_range(nt, 0.22, 0.78, 0.92, 1.08, clamp=True, loc=(-200, -120))
    nt.links.new(n_macro.outputs["Fac"], macro_drift.inputs["Value"])
    mix_drift = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(80, 260))
    # Mix in exposed coarse aggregate at a size that remains legible
    # beyond arm's reach, even after camera integration and denoising.
    coarse = nt.nodes.new("ShaderNodeTexNoise")
    coarse.inputs["Scale"].default_value = 12.
    coarse.inputs["Detail"].default_value = 2.
    nt.links.new(geo.outputs["Position"], coarse.inputs["Vector"])
    aggregate = _map_range(nt,.28,.72,.70,1.34,clamp=True,loc=(120,-1650))
    nt.links.new(coarse.outputs["Fac"], aggregate.inputs["Value"])
    chips = _mix_rgba(nt,"MULTIPLY",1.,loc=(20,540))
    nt.links.new(mix_speck.outputs["Result"], chips.inputs["A"])
    nt.links.new(aggregate.outputs["Result"], chips.inputs["B"])
    nt.links.new(chips.outputs["Result"], mix_drift.inputs["A"])
    nt.links.new(macro_drift.outputs["Result"], mix_drift.inputs["B"])

    # Layer subtle dark rectilinear SF utility-trench resurface strips (~10% coverage, strictly darker never bleached!)
    mix_trench = _mix_rgba(nt, "MULTIPLY", 0.0, loc=(150, 260))
    nt.links.new(trench_gate.outputs["Result"], mix_trench.inputs["Factor"])
    nt.links.new(mix_drift.outputs["Result"], mix_trench.inputs["A"])
    nt.links.new(trench_brick.outputs["Color"], mix_trench.inputs["B"])
    cur_col = mix_trench.outputs["Result"]

    # Read _SEM_WEAR channels: wheel_path, stop_line_dist_m, gutter_dist_m, seed
    w_wheel, w_stop, w_gutter, _w_seed = _sem_wear_channels(nt, loc=(-950, -760))

    # Seamless junction-boundary feathering (#226/#229): smooth 0 -> 1 ramp over w_stop in [0.0..2.2 m]
    # so wheel-track & braking darkening NEVER step discontinuously across the street_asphalt <-> street_junction_pad seam!
    s_valid = _math(nt, "GREATER_THAN", b=0.001, loc=(-540, -840))
    nt.links.new(w_stop, s_valid.inputs[0])
    seam_in = _map_range(nt, 0.0, 2.2, 0.0, 1.0, clamp=True, loc=(-540, -780))
    nt.links.new(w_stop, seam_in.inputs["Value"])
    seam_gate = _mix_float(nt, 0.0, 1.0, 1.0, loc=(-380, -780))
    nt.links.new(s_valid.outputs["Value"], seam_gate.inputs["Factor"])
    nt.links.new(seam_in.outputs["Result"], seam_gate.inputs["B"])

    # Wheel-track darkening (subtle oil/rubber polish along driving lanes, feathered smoothly at junctions!)
    wheel_raw = _map_range(nt, 0.18, 0.90, 0.0, 0.26, clamp=True, loc=(-500, -680))
    nt.links.new(w_wheel, wheel_raw.inputs["Value"])
    wheel_fac = _math(nt, "MULTIPLY", clamp=True, loc=(-240, -700))
    nt.links.new(wheel_raw.outputs["Result"], wheel_fac.inputs[0])
    nt.links.new(seam_gate.outputs["Result"], wheel_fac.inputs[1])

    mix_wheel = _mix_rgba(nt, "MULTIPLY", 0.0, loc=(260, 260))
    nt.links.new(wheel_fac.outputs["Value"], mix_wheel.inputs["Factor"])
    nt.links.new(cur_col, mix_wheel.inputs["A"])
    mix_wheel.inputs["B"].default_value = (0.68, 0.69, 0.72, 1.0)
    cur_col = mix_wheel.outputs["Result"]

    # Stop-line braking zone oil & rubber-dust darkening: bell curve 0 at seam -> 0.18 peak at 2.2 m -> 0 at 9.5 m!
    s_decay = _map_range(nt, 2.0, 9.5, 0.18, 0.0, clamp=True, loc=(-540, -900))
    nt.links.new(w_stop, s_decay.inputs["Value"])
    s_bell = _math(nt, "MULTIPLY", clamp=True, loc=(-360, -900))
    nt.links.new(seam_in.outputs["Result"], s_bell.inputs[0])
    nt.links.new(s_decay.outputs["Result"], s_bell.inputs[1])
    s_fac = _math(nt, "MULTIPLY", clamp=True, loc=(-200, -870))
    nt.links.new(s_valid.outputs["Value"], s_fac.inputs[0])
    nt.links.new(s_bell.outputs["Value"], s_fac.inputs[1])

    mix_stop = _mix_rgba(nt, "MULTIPLY", 0.0, loc=(360, 260))
    nt.links.new(s_fac.outputs["Value"], mix_stop.inputs["Factor"])
    nt.links.new(cur_col, mix_stop.inputs["A"])
    mix_stop.inputs["B"].default_value = (0.76, 0.75, 0.75, 1.0)
    cur_col = mix_stop.outputs["Result"]

    # Gutter dust & silt buildup near curb (gutter_dist_m < 0.7 m)
    g_valid = _math(nt, "GREATER_THAN", b=0.0001, loc=(-540, -960))
    nt.links.new(w_gutter, g_valid.inputs[0])
    g_prox = _map_range(nt, 0.0, 0.75, 0.42, 0.0, clamp=True, loc=(-540, -1120))
    nt.links.new(w_gutter, g_prox.inputs["Value"])
    g_fac = _math(nt, "MULTIPLY", clamp=True, loc=(-320, -1040))
    nt.links.new(g_valid.outputs["Value"], g_fac.inputs[0])
    nt.links.new(g_prox.outputs["Result"], g_fac.inputs[1])

    mix_gutter = _mix_rgba(nt, "MIX", 0.0, loc=(460, 260))
    nt.links.new(g_fac.outputs["Value"], mix_gutter.inputs["Factor"])
    nt.links.new(cur_col, mix_gutter.inputs["A"])
    mix_gutter.inputs["B"].default_value = (0.14, 0.132, 0.120, 1.0)  # dusty road silt
    cur_col = mix_gutter.outputs["Result"]

    # Dark glossy bitumen tar-sealant crack ribbons (strictly DARK RGB ~ 0.018-0.022!)
    mix_tar = _mix_rgba(nt, "MIX", 0.0, loc=(660, 260))
    nt.links.new(crack_out, mix_tar.inputs["Factor"])
    nt.links.new(cur_col, mix_tar.inputs["A"])
    mix_tar.inputs["B"].default_value = (0.018, 0.018, 0.020, 1.0)
    cur_col = mix_tar.outputs["Result"]

    # Ambient Occlusion crevice grounding (short 0.48 m distance so curbs/cars ground crisply!)
    cur_col = _add_ao_darken(nt, cur_col, distance=0.48, darken_mult=0.58, loc=(860, 240))
    nt.links.new(cur_col, bsdf.inputs["Base Color"])

    # Physical Roughness: crisp stone aggregate (0.72..0.92), wheel-track sky-sheen polish 0.50, weathered tar 0.42!
    sep_arm = nt.nodes.new("ShaderNodeSeparateColor")
    sep_arm.location = (-600, 0)
    nt.links.new(t_worn_arm.outputs["Color"], sep_arm.inputs["Color"])
    r_base = _map_range(nt, 0.0, 1.0, 0.72, 0.92, clamp=True, loc=(-340, 0))
    nt.links.new(sep_arm.outputs["Green"], r_base.inputs["Value"])

    # Dual-frequency stone aggregate micro-roughness sparkle (destroys smooth velvety CG asphalt!)
    grit_mix = _math(nt, "MULTIPLY_ADD", b=0.55, loc=(-500, -200))
    nt.links.new(n_grain.outputs["Fac"], grit_mix.inputs[0])
    nt.links.new(n_pebble.outputs["Fac"], grit_mix.inputs[2])
    r_grain_off = _map_range(nt, 0.25, 1.35, -0.10, 0.09, clamp=True, loc=(-340, -180))
    nt.links.new(grit_mix.outputs["Value"], r_grain_off.inputs["Value"])
    r_grain = _math(nt, "ADD", clamp=True, loc=(-180, -60))
    nt.links.new(r_base.outputs["Result"], r_grain.inputs[0])
    nt.links.new(r_grain_off.outputs["Result"], r_grain.inputs[1])

    # Wheel track polish lowers roughness subtly for realistic grazing late-afternoon sky sheen along lanes
    r_wheel = _mix_float(nt, 0.0, 0.84, 0.58, loc=(-20, 0))
    nt.links.new(wheel_fac.outputs["Value"], r_wheel.inputs["Factor"])
    nt.links.new(r_grain.outputs["Value"], r_wheel.inputs["A"])

    # Tar cracks: matte weathered bitumen (0.66 — cures shiny silver grazing sky reflections in place_02/f0695!)
    r_tar = _mix_float(nt, 0.0, 0.84, 0.66, loc=(360, 0))
    nt.links.new(crack_out, r_tar.inputs["Factor"])
    nt.links.new(r_wheel.outputs["Result"], r_tar.inputs["A"])

    # Dusty gutter matte (~0.95)
    r_final = _mix_float(nt, 0.0, 0.84, 0.95, loc=(560, 0))
    nt.links.new(g_fac.outputs["Value"], r_final.inputs["Factor"])
    nt.links.new(r_tar.outputs["Result"], r_final.inputs["A"])
    nt.links.new(r_final.outputs["Result"], bsdf.inputs["Roughness"])

    # Dual-frequency coarse gravel + fine pebble micro-bump with subtle RECESSED dark crack crevice (zero shiny ridge!)
    bump_h = _math(nt, "MULTIPLY_ADD", b=-0.42, loc=(220, -480))
    nt.links.new(crack_out, bump_h.inputs[0])
    nt.links.new(grit_mix.outputs["Value"], bump_h.inputs[2])

    norm = _wire_normal_and_bump(
        nt,
        None,
        p_worn["disp"],
        mp_base.outputs["Vector"],
        normal_strength=0.0,
        bump_strength=0.82,
        bump_distance=0.020,
        extra_height_out=bump_h.outputs["Value"],
        extra_bump_strength=0.64,
        extra_bump_distance=0.010,
        tier=tier,
        loc=(560, -400),
        box_projection=True,
    )
    norm = _paving_scan_normal(nt, p_worn["nor_gl"], mp_base.outputs["Vector"], norm, tier, 0.64)
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])

    return mat


# ---------------------------------------------------------------------------
# 1b. OFF-STREET PARKING LOT ASPHALT (weathered sun-faded aggregate + oil drip blotches + turning scuffs)
# ---------------------------------------------------------------------------
def build_parking_lot_material(name: str = "mat_parking_lot", allow_4k: bool = False) -> bpy.types.Material:
    """Dedicated S5 off-street parking lot asphalt: sun-faded coarser slate aggregate, parked-bay oil drip pools,
    subtle curved tire turning scuffs, and fine hair cracks — visibly distinct from street carriageway asphalt."""
    tier = "4k" if allow_4k else "2k"
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.28
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.72

    p_aged = cat.resolve_polyhaven("asphalt_04", allow_4k=allow_4k)
    p_worn = cat.resolve_polyhaven("worn_asphalt", allow_4k=allow_4k)

    geo, mp_aged = _world_box_mapping(nt, cat.POLYHAVEN_SIZE_M["asphalt_04"] * 1.05, loc=(-1500, 320))
    _, mp_worn = _world_box_mapping(nt, cat.POLYHAVEN_SIZE_M["worn_asphalt"] * 1.15, rot_z=0.58, loc=(-1500, 20))

    # Low-frequency lot weathering drift (sun-bleached open aisles vs slightly darker shaded stall zones)
    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 0.09
    n_macro.inputs["Detail"].default_value = 5.0
    n_macro.inputs["Roughness"].default_value = 0.62
    n_macro.location = (-1350, -560)
    nt.links.new(geo.outputs["Position"], n_macro.inputs["Vector"])

    # Parked-bay engine oil drip blotches (organic noise-warped sparse spots, ~0.4-0.9 m diameter)
    oil_warp = nt.nodes.new("ShaderNodeTexNoise")
    oil_warp.inputs["Scale"].default_value = 1.6
    oil_warp.inputs["Detail"].default_value = 5.0
    oil_warp.location = (-1560, -880)
    nt.links.new(geo.outputs["Position"], oil_warp.inputs["Vector"])

    oil_vec = nt.nodes.new("ShaderNodeVectorMath")
    oil_vec.operation = "ADD"
    oil_vec.location = (-1320, -880)
    nt.links.new(geo.outputs["Position"], oil_vec.inputs[0])
    nt.links.new(oil_warp.outputs["Color"], oil_vec.inputs[1])

    v_oil = nt.nodes.new("ShaderNodeTexVoronoi")
    v_oil.feature = "F1"
    v_oil.inputs["Scale"].default_value = 0.34
    v_oil.location = (-1100, -880)
    nt.links.new(oil_vec.outputs["Vector"], v_oil.inputs["Vector"])

    oil_spot = _map_range(nt, 0.0, 0.14, 1.0, 0.0, clamp=True, loc=(-860, -840))
    nt.links.new(v_oil.outputs["Distance"], oil_spot.inputs["Value"])
    oil_gate = _map_range(nt, 0.48, 0.68, 0.0, 0.82, clamp=True, loc=(-860, -1040))
    nt.links.new(n_macro.outputs["Fac"], oil_gate.inputs["Value"])
    oil_mask = _math(nt, "MULTIPLY", clamp=True, loc=(-620, -900))
    nt.links.new(oil_spot.outputs["Result"], oil_mask.inputs[0])
    nt.links.new(oil_gate.outputs["Result"], oil_mask.inputs[1])

    # Sweeping tire-turning scuff ribbons + fine aggregate grit
    n_scuff = nt.nodes.new("ShaderNodeTexNoise")
    n_scuff.inputs["Scale"].default_value = 0.85
    n_scuff.inputs["Detail"].default_value = 6.0
    n_scuff.inputs["Distortion"].default_value = 1.4
    n_scuff.location = (-1350, -1180)
    nt.links.new(geo.outputs["Position"], n_scuff.inputs["Vector"])
    scuff_mask = _map_range(nt, 0.56, 0.78, 0.0, 0.34, clamp=True, loc=(-1020, -1180))
    nt.links.new(n_scuff.outputs["Fac"], scuff_mask.inputs["Value"])

    n_grain = nt.nodes.new("ShaderNodeTexNoise")
    n_grain.inputs["Scale"].default_value = 48.0
    n_grain.inputs["Detail"].default_value = 8.0
    n_grain.inputs["Roughness"].default_value = 0.76
    n_grain.location = (-1350, -1420)
    nt.links.new(geo.outputs["Position"], n_grain.inputs["Vector"])

    t_aged_d = _tex_image(nt, p_aged["diff"], "sRGB", mp_aged.outputs["Vector"], tier=tier, loc=(-1120, 380), box_projection=True)
    t_worn_d = _tex_image(nt, p_worn["diff"], "sRGB", mp_worn.outputs["Vector"], tier=tier, loc=(-1120, 120), box_projection=True)
    t_worn_arm = _tex_image(nt, p_worn["arm"], "Non-Color", mp_worn.outputs["Vector"], tier=tier, loc=(-1120, -140), box_projection=True)

    # Tame asphalt_04 toward sun-faded dusty slate (slightly warmer/paler than fresh street carriageway, still clearly dark asphalt!)
    aged_tame = nt.nodes.new("ShaderNodeHueSaturation")
    aged_tame.inputs["Saturation"].default_value = 0.22
    aged_tame.inputs["Value"].default_value = 0.50
    aged_tame.location = (-860, 360)
    nt.links.new(t_aged_d.outputs["Color"], aged_tame.inputs["Color"])

    mix_base = _mix_rgba(nt, "MIX", 0.55, loc=(-620, 280))
    nt.links.new(n_macro.outputs["Fac"], mix_base.inputs["Factor"])
    nt.links.new(t_worn_d.outputs["Color"], mix_base.inputs["A"])
    nt.links.new(aged_tame.outputs["Color"], mix_base.inputs["B"])

    hsv_cal = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_cal.inputs["Saturation"].default_value = 0.14
    hsv_cal.inputs["Value"].default_value = 0.48
    hsv_cal.location = (-360, 280)
    nt.links.new(mix_base.outputs["Result"], hsv_cal.inputs["Color"])

    # Tire turning scuff darkening (neutral-cool slate balance matching weathered SF off-street lots)
    lot_bal = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(-210, 280))
    nt.links.new(hsv_cal.outputs["Color"], lot_bal.inputs["A"])
    lot_bal.inputs["B"].default_value = (0.92, 0.97, 1.06, 1.0)

    mix_scuff = _mix_rgba(nt, "MULTIPLY", 0.0, loc=(-80, 280))
    nt.links.new(scuff_mask.outputs["Result"], mix_scuff.inputs["Factor"])
    nt.links.new(lot_bal.outputs["Result"], mix_scuff.inputs["A"])
    mix_scuff.inputs["B"].default_value = (0.58, 0.58, 0.60, 1.0)

    # Dark engine-oil drip blotches (low linear charcoal albedo ~0.016-0.022)
    mix_oil = _mix_rgba(nt, "MIX", 0.0, loc=(220, 280))
    nt.links.new(oil_mask.outputs["Value"], mix_oil.inputs["Factor"])
    nt.links.new(mix_scuff.outputs["Result"], mix_oil.inputs["A"])
    mix_oil.inputs["B"].default_value = (0.016, 0.016, 0.019, 1.0)

    cur_col = _add_ao_darken(nt, mix_oil.outputs["Result"], distance=0.55, darken_mult=0.54, loc=(560, 260))
    nt.links.new(cur_col, bsdf.inputs["Base Color"])

    # Physical roughness: dusty matte lot aggregate (0.84..0.96), tire scuffs 0.70, oil drips satin 0.42
    sep_arm = nt.nodes.new("ShaderNodeSeparateColor")
    sep_arm.location = (-600, -140)
    nt.links.new(t_worn_arm.outputs["Color"], sep_arm.inputs["Color"])
    r_base = _map_range(nt, 0.0, 1.0, 0.84, 0.96, clamp=True, loc=(-320, -140))
    nt.links.new(sep_arm.outputs["Green"], r_base.inputs["Value"])

    r_scuff = _mix_float(nt, 0.0, 0.90, 0.70, loc=(-40, -140))
    nt.links.new(scuff_mask.outputs["Result"], r_scuff.inputs["Factor"])
    nt.links.new(r_base.outputs["Result"], r_scuff.inputs["A"])

    r_oil = _mix_float(nt, 0.0, 0.90, 0.42, loc=(260, -140))
    nt.links.new(oil_mask.outputs["Value"], r_oil.inputs["Factor"])
    nt.links.new(r_scuff.outputs["Result"], r_oil.inputs["A"])
    nt.links.new(r_oil.outputs["Result"], bsdf.inputs["Roughness"])

    norm = _wire_normal_and_bump(
        nt,
        None,
        p_worn["disp"],
        mp_worn.outputs["Vector"],
        normal_strength=0.0,
        bump_strength=0.72,
        bump_distance=0.018,
        extra_height_out=n_grain.outputs["Fac"],
        extra_bump_strength=0.46,
        extra_bump_distance=0.008,
        tier=tier,
        loc=(560, -420),
        box_projection=True,
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])

    return mat


# ---------------------------------------------------------------------------
# 2. SIDEWALK / DRIVEWAY APRON / PLAZA / GUTTER (SF scored concrete slabs + pour drift + gum/grime)
# ---------------------------------------------------------------------------
def build_concrete_sidewalk_material(
    name: str = "mat_sidewalk",
    allow_4k: bool = True,
    slab_size_m: float = 1.05,
    tint: Tuple[float, float, float] = (1.0, 0.99, 0.96),
    extra_grime: float = 0.0,
    bevel_radius: float = 0.0,
    grid_rot_z: float = 0.0,
) -> bpy.types.Material:
    tier = "4k" if allow_4k else "2k"
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.72

    # Clean broom-finished SF concrete (replaces twiggy dirty_concrete -> zero straw/mud blobs!)
    p_worn = cat.resolve_polyhaven("concrete_floor_worn_001", allow_4k=allow_4k)
    a_conc = cat.resolve_ambientcg("Concrete042A", allow_4k=allow_4k)
    a_gum = cat.resolve_ambientcg("ChewingGum001", allow_4k=False)

    # World-Space BOX projection + street-aligned world-space slab grid -> 100% immune to 5,823 m UV0 corner jumps
    # AND aligned parallel to the street curb (zero diagonal grids on rotated corridors like place_03/f1480)!
    geo, mp1 = _world_box_mapping(nt, cat.POLYHAVEN_SIZE_M["concrete_floor_worn_001"], loc=(-1500, 320))
    _, mp2 = _world_box_mapping(nt, cat.AMBIENTCG_SIZE_M["Concrete042A"] * 1.10, rot_z=0.52, loc=(-1500, 40))
    # Sparse 2.6 m gum/grime spacing (~13x sparser than 0.72 m!)
    _, mp_gum = _world_box_mapping(nt, 2.60, rot_z=0.21, loc=(-1500, -240))

    mp_slab = nt.nodes.new("ShaderNodeMapping")
    mp_slab.inputs["Rotation"].default_value = (0.0, 0.0, -grid_rot_z)
    mp_slab.location = (-1380, -560)
    nt.links.new(geo.outputs["Position"], mp_slab.inputs["Vector"])

    # Authentic SF 3 ft (0.914 m) scored concrete squares with individual replacement-slab pour contrast & crisp score grooves!
    slab_grid = nt.nodes.new("ShaderNodeTexBrick")
    slab_grid.offset = 0.0  # aligned square grid like real SF sidewalks
    slab_grid.inputs["Scale"].default_value = 1.0 / max(slab_size_m, 0.3)
    slab_grid.inputs["Mortar Size"].default_value = 0.0055
    slab_grid.inputs["Mortar Smooth"].default_value = 0.22
    slab_grid.inputs["Brick Width"].default_value = 1.0
    slab_grid.inputs["Row Height"].default_value = 1.0
    # Authentic SF slab-to-slab replacement pour variation (cool weathered grey slab vs newer paler pour, matching Stockton St!)
    slab_grid.inputs["Color1"].default_value = (0.74, 0.75, 0.77, 1.0)
    slab_grid.inputs["Color2"].default_value = (1.08, 1.08, 1.06, 1.0)
    slab_grid.inputs["Mortar"].default_value = (0.16, 0.16, 0.17, 1.0)
    slab_grid.location = (-1150, -560)
    nt.links.new(mp_slab.outputs["Vector"], slab_grid.inputs["Vector"])

    # World-space macro breakup + ORGANICALLY WARPED hairline slab cracks (zero straight geometric hexagons!)
    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 0.09
    n_macro.inputs["Detail"].default_value = 4.0
    n_macro.location = (-1250, -820)
    nt.links.new(geo.outputs["Position"], n_macro.inputs["Vector"])

    scrack_warp = nt.nodes.new("ShaderNodeTexNoise")
    scrack_warp.inputs["Scale"].default_value = 1.45
    scrack_warp.inputs["Detail"].default_value = 6.0
    scrack_warp.inputs["Roughness"].default_value = 0.68
    scrack_warp.location = (-1760, -1040)
    nt.links.new(geo.outputs["Position"], scrack_warp.inputs["Vector"])

    sw_ctr = nt.nodes.new("ShaderNodeVectorMath")
    sw_ctr.operation = "SUBTRACT"
    sw_ctr.inputs[1].default_value = (0.5, 0.5, 0.5)
    sw_ctr.location = (-1580, -1040)
    nt.links.new(scrack_warp.outputs["Color"], sw_ctr.inputs[0])

    sw_amp = nt.nodes.new("ShaderNodeVectorMath")
    sw_amp.operation = "SCALE"
    sw_amp.inputs["Scale"].default_value = 1.15
    sw_amp.location = (-1420, -1040)
    nt.links.new(sw_ctr.outputs["Vector"], sw_amp.inputs[0])

    sw_vec = nt.nodes.new("ShaderNodeVectorMath")
    sw_vec.operation = "ADD"
    sw_vec.location = (-1320, -1040)
    nt.links.new(geo.outputs["Position"], sw_vec.inputs[0])
    nt.links.new(sw_amp.outputs["Vector"], sw_vec.inputs[1])

    v_scrack = nt.nodes.new("ShaderNodeTexVoronoi")
    v_scrack.feature = "DISTANCE_TO_EDGE"
    v_scrack.inputs["Scale"].default_value = 0.36
    v_scrack.location = (-1160, -1040)
    nt.links.new(sw_vec.outputs["Vector"], v_scrack.inputs["Vector"])
    scrack_thin = _map_range(nt, 0.0, 0.0032, 1.0, 0.0, clamp=True, loc=(-960, -1040))
    nt.links.new(v_scrack.outputs["Distance"], scrack_thin.inputs["Value"])
    scrack_gate = _map_range(nt, 0.60, 0.76, 0.0, 0.58, clamp=True, loc=(-960, -1200))
    nt.links.new(n_macro.outputs["Fac"], scrack_gate.inputs["Value"])
    scrack_mask = _math(nt, "MULTIPLY", clamp=True, loc=(-760, -1080))
    nt.links.new(scrack_thin.outputs["Result"], scrack_mask.inputs[0])
    nt.links.new(scrack_gate.outputs["Result"], scrack_mask.inputs[1])

    t_d1 = _tex_image(nt, p_worn["diff"], "sRGB", mp1.outputs["Vector"], tier=tier, loc=(-1150, 420), box_projection=True)
    t_arm1 = _tex_image(nt, p_worn["arm"], "Non-Color", mp1.outputs["Vector"], tier=tier, loc=(-1150, 160), box_projection=True)
    t_d2 = _tex_image(nt, a_conc["diff"], "sRGB", mp2.outputs["Vector"], tier=tier, loc=(-1150, -100), box_projection=True)

    # Clamp blend range gently (0.24..0.68) so slabs stay natural cool broom-finished SF concrete without patchy blotches
    macro_soft = _map_range(nt, 0.25, 0.78, 0.24, 0.68, clamp=True, loc=(-980, -820))
    nt.links.new(n_macro.outputs["Fac"], macro_soft.inputs["Value"])

    mix_tex = _mix_rgba(nt, "MIX", 0.42, loc=(-760, 300))
    nt.links.new(macro_soft.outputs["Result"], mix_tex.inputs["Factor"])
    nt.links.new(t_d1.outputs["Color"], mix_tex.inputs["A"])
    nt.links.new(t_d2.outputs["Color"], mix_tex.inputs["B"])

    # Multiply by per-slab pour variation & dark joint groove
    mix_slab = _mix_rgba(nt, "MULTIPLY", 0.82, loc=(-500, 300))
    nt.links.new(mix_tex.outputs["Result"], mix_slab.inputs["A"])
    nt.links.new(slab_grid.outputs["Color"], mix_slab.inputs["B"])

    # Darken sparse hairline weathered slab cracks
    mix_scrack = _mix_rgba(nt, "MULTIPLY", 0.0, loc=(-360, 300))
    nt.links.new(scrack_mask.outputs["Value"], mix_scrack.inputs["Factor"])
    nt.links.new(mix_slab.outputs["Result"], mix_scrack.inputs["A"])
    mix_scrack.inputs["B"].default_value = (0.26, 0.25, 0.24, 1.0)
    cur_col = mix_scrack.outputs["Result"]

    # Sparse aged DARK charcoal-black urban SF sidewalk gum/oil spots (matches cal_10 Stockton St — ZERO pale white measles!)
    if a_gum["diff"] is not None and a_gum["opacity"] is not None:
        t_gum_c = _tex_image(nt, a_gum["diff"], "sRGB", mp_gum.outputs["Vector"], tier="2k", loc=(-1150, -340), box_projection=True)
        t_gum_o = _tex_image(nt, a_gum["opacity"], "Non-Color", mp_gum.outputs["Vector"], tier="2k", loc=(-880, -340), box_projection=True)
        gum_dark = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(-880, -180))
        nt.links.new(t_gum_c.outputs["Color"], gum_dark.inputs["A"])
        gum_dark.inputs["B"].default_value = (0.13, 0.13, 0.14, 1.0)
        gum_zone = _map_range(nt, 0.54, 0.76, 0.0, 0.42 + extra_grime * 0.18, clamp=True, loc=(-740, -480))
        nt.links.new(n_macro.outputs["Fac"], gum_zone.inputs["Value"])
        g_scale = _math(nt, "MULTIPLY", clamp=True, loc=(-560, -340))
        nt.links.new(t_gum_o.outputs["Color"], g_scale.inputs[0])
        nt.links.new(gum_zone.outputs["Result"], g_scale.inputs[1])
        mix_gum = _mix_rgba(nt, "MIX", 0.0, loc=(-200, 280))
        nt.links.new(g_scale.outputs["Value"], mix_gum.inputs["Factor"])
        nt.links.new(cur_col, mix_gum.inputs["A"])
        nt.links.new(gum_dark.outputs["Result"], mix_gum.inputs["B"])
        cur_col = mix_gum.outputs["Result"]

    # Calibrate linear concrete albedo + fine sand-grit albedo micro-contrast (preserves crisp OIDN detail!)
    n_cgrit = nt.nodes.new("ShaderNodeTexNoise")
    n_cgrit.inputs["Scale"].default_value = 95.0
    n_cgrit.inputs["Detail"].default_value = 6.0
    n_cgrit.inputs["Roughness"].default_value = 0.78
    n_cgrit.location = (-240, -560)
    nt.links.new(geo.outputs["Position"], n_cgrit.inputs["Vector"])
    cgrit_alb = _map_range(nt, 0.25, 0.78, 0.87, 1.13, clamp=True, loc=(0, -560))
    nt.links.new(n_cgrit.outputs["Fac"], cgrit_alb.inputs["Value"])

    mix_cgrit = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(-40, 280))
    nt.links.new(cur_col, mix_cgrit.inputs["A"])
    nt.links.new(cgrit_alb.outputs["Result"], mix_cgrit.inputs["B"])

    tint_node = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(120, 280))
    nt.links.new(mix_cgrit.outputs["Result"], tint_node.inputs["A"])
    val_mult = 0.90 - extra_grime * 0.26
    tint_node.inputs["B"].default_value = (tint[0] * val_mult, tint[1] * val_mult, tint[2] * val_mult, 1.0)
    cur_col = tint_node.outputs["Result"]

    # Crevice AO darkening against walls, curbs, and prop bases (strong dark grime/moisture band in gutter toe!)
    ao_dist = 0.85 if extra_grime >= 0.45 else 0.50
    ao_dark = 0.20 if extra_grime >= 0.45 else max(0.36, 0.56 - extra_grime * 0.24)
    cur_col = _add_ao_darken(nt, cur_col, distance=ao_dist, darken_mult=ao_dark, loc=(340, 260))
    nt.links.new(cur_col, bsdf.inputs["Base Color"])

    # Roughness: broom-finished concrete 0.76-0.93
    sep_arm = nt.nodes.new("ShaderNodeSeparateColor")
    sep_arm.location = (-500, 0)
    nt.links.new(t_arm1.outputs["Color"], sep_arm.inputs["Color"])
    r_map = _map_range(nt, 0.0, 1.0, 0.76, 0.93, clamp=True, loc=(-220, 0))
    nt.links.new(sep_arm.outputs["Green"], r_map.inputs["Value"])
    nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])

    # Slab joint + hairline crack inverted height trough + micro sand-grit bump (100% world-space safe!)
    joint_tot = _math(nt, "MAXIMUM", clamp=True, loc=(-560, -680))
    nt.links.new(slab_grid.outputs["Fac"], joint_tot.inputs[0])
    nt.links.new(scrack_mask.outputs["Value"], joint_tot.inputs[1])
    inv_joint = _math(nt, "SUBTRACT", a=1.0, clamp=True, loc=(-360, -560))
    nt.links.new(joint_tot.outputs["Value"], inv_joint.inputs[1])

    norm = _wire_normal_and_bump(
        nt,
        None,
        p_worn["disp"],
        mp1.outputs["Vector"],
        normal_strength=0.0,
        bump_strength=0.42,
        bump_distance=0.008,
        extra_height_out=inv_joint.outputs["Value"],
        extra_bump_strength=0.58,
        extra_bump_distance=0.010,
        bevel_radius=bevel_radius,
        tier=tier,
        loc=(420, -400),
        box_projection=True,
    )
    norm = _paving_scan_normal(nt, p_worn["nor_gl"], mp1.outputs["Vector"], norm, tier, 0.48)
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])

    return mat


# ---------------------------------------------------------------------------
# 2b. DRIVEWAY APRON (dipped brushed concrete curb-cut with tire scuff bands + center oil track + gutter grime)
# ---------------------------------------------------------------------------
def build_driveway_apron_material(name: str = "mat_driveway_apron", allow_4k: bool = True) -> bpy.types.Material:
    """Dedicated S5 dipped concrete curb-cut apron: brushed concrete with wider 1.45 m control joints,
    vehicle-entry rubber tire scuffing, center-axle oil stain darkening, and gritty curb-lip wear."""
    tier = "4k" if allow_4k else "2k"
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.74

    p_worn = cat.resolve_polyhaven("concrete_floor_worn_001", allow_4k=allow_4k)
    a_conc = cat.resolve_ambientcg("Concrete042A", allow_4k=allow_4k)

    geo, mp1 = _world_box_mapping(nt, cat.POLYHAVEN_SIZE_M["concrete_floor_worn_001"] * 0.95, loc=(-1500, 320))
    _, mp2 = _world_box_mapping(nt, cat.AMBIENTCG_SIZE_M["Concrete042A"] * 0.95, rot_z=0.35, loc=(-1500, 40))

    # Wider brushed concrete driveway slab score joints (1.45 m, world-space smear-free!)
    slab_grid = nt.nodes.new("ShaderNodeTexBrick")
    slab_grid.offset = 0.0
    slab_grid.inputs["Scale"].default_value = 1.0 / 1.45
    slab_grid.inputs["Mortar Size"].default_value = 0.008
    slab_grid.inputs["Mortar Smooth"].default_value = 0.25
    slab_grid.inputs["Brick Width"].default_value = 1.0
    slab_grid.inputs["Row Height"].default_value = 1.0
    slab_grid.inputs["Color1"].default_value = (0.83, 0.84, 0.86, 1.0)
    slab_grid.inputs["Color2"].default_value = (0.98, 0.98, 0.97, 1.0)
    slab_grid.inputs["Mortar"].default_value = (0.20, 0.19, 0.18, 1.0)
    slab_grid.location = (-1160, -520)
    nt.links.new(geo.outputs["Position"], slab_grid.inputs["Vector"])

    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 0.28
    n_macro.inputs["Detail"].default_value = 5.0
    n_macro.location = (-1380, -780)
    nt.links.new(geo.outputs["Position"], n_macro.inputs["Vector"])

    # Anisotropic tire-scuff + underbody drip streaks across the dipped apron
    mp_scuff = nt.nodes.new("ShaderNodeMapping")
    mp_scuff.inputs["Scale"].default_value = (1.6, 0.55, 1.0)
    mp_scuff.location = (-1420, -1060)
    nt.links.new(geo.outputs["Position"], mp_scuff.inputs["Vector"])

    n_tire = nt.nodes.new("ShaderNodeTexNoise")
    n_tire.inputs["Scale"].default_value = 1.85
    n_tire.inputs["Detail"].default_value = 7.0
    n_tire.inputs["Roughness"].default_value = 0.68
    n_tire.location = (-1160, -1060)
    nt.links.new(mp_scuff.outputs["Vector"], n_tire.inputs["Vector"])

    tire_fac = _map_range(nt, 0.44, 0.74, 0.0, 0.46, clamp=True, loc=(-880, -1060))
    nt.links.new(n_tire.outputs["Fac"], tire_fac.inputs["Value"])

    # Fine oil/soot stain blotches near apron midline / lip
    n_oil = nt.nodes.new("ShaderNodeTexNoise")
    n_oil.inputs["Scale"].default_value = 2.4
    n_oil.inputs["Detail"].default_value = 8.0
    n_oil.inputs["Roughness"].default_value = 0.72
    n_oil.location = (-1160, -1320)
    nt.links.new(geo.outputs["Position"], n_oil.inputs["Vector"])
    oil_fac = _map_range(nt, 0.60, 0.80, 0.0, 0.36, clamp=True, loc=(-880, -1320))
    nt.links.new(n_oil.outputs["Fac"], oil_fac.inputs["Value"])

    t_d1 = _tex_image(nt, p_worn["diff"], "sRGB", mp1.outputs["Vector"], tier=tier, loc=(-1150, 420), box_projection=True)
    t_arm1 = _tex_image(nt, p_worn["arm"], "Non-Color", mp1.outputs["Vector"], tier=tier, loc=(-1150, 140), box_projection=True)
    t_d2 = _tex_image(nt, a_conc["diff"], "sRGB", mp2.outputs["Vector"], tier=tier, loc=(-1150, -120), box_projection=True)

    mix_tex = _mix_rgba(nt, "MIX", 0.50, loc=(-780, 300))
    nt.links.new(n_macro.outputs["Fac"], mix_tex.inputs["Factor"])
    nt.links.new(t_d1.outputs["Color"], mix_tex.inputs["A"])
    nt.links.new(t_d2.outputs["Color"], mix_tex.inputs["B"])

    mix_slab = _mix_rgba(nt, "MULTIPLY", 0.72, loc=(-520, 300))
    nt.links.new(mix_tex.outputs["Result"], mix_slab.inputs["A"])
    nt.links.new(slab_grid.outputs["Color"], mix_slab.inputs["B"])

    # Multiply dark rubber tire entry scuffs
    mix_tire = _mix_rgba(nt, "MULTIPLY", 0.0, loc=(-240, 300))
    nt.links.new(tire_fac.outputs["Result"], mix_tire.inputs["Factor"])
    nt.links.new(mix_slab.outputs["Result"], mix_tire.inputs["A"])
    mix_tire.inputs["B"].default_value = (0.44, 0.44, 0.46, 1.0)

    # Dark oily road-film blotches from vehicle traffic crossing curb cut
    mix_oil = _mix_rgba(nt, "MULTIPLY", 0.0, loc=(40, 300))
    nt.links.new(oil_fac.outputs["Result"], mix_oil.inputs["Factor"])
    nt.links.new(mix_tire.outputs["Result"], mix_oil.inputs["A"])
    mix_oil.inputs["B"].default_value = (0.36, 0.35, 0.34, 1.0)

    # Slightly dirtier, cooler weathered concrete tone than clean pedestrian sidewalk slabs
    tint_node = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(300, 300))
    nt.links.new(mix_oil.outputs["Result"], tint_node.inputs["A"])
    tint_node.inputs["B"].default_value = (0.74, 0.76, 0.79, 1.0)

    # Crisp curb-lip / gutter-seam crevice AO grounding
    cur_col = _add_ao_darken(nt, tint_node.outputs["Result"], distance=0.62, darken_mult=0.38, loc=(580, 280))
    nt.links.new(cur_col, bsdf.inputs["Base Color"])

    # Roughness: broom-finished concrete (0.78..0.94), slightly slicker in oil/rubber tracks (0.58)
    sep_arm = nt.nodes.new("ShaderNodeSeparateColor")
    sep_arm.location = (-520, 40)
    nt.links.new(t_arm1.outputs["Color"], sep_arm.inputs["Color"])
    r_map = _map_range(nt, 0.0, 1.0, 0.78, 0.94, clamp=True, loc=(-240, 40))
    nt.links.new(sep_arm.outputs["Green"], r_map.inputs["Value"])

    r_oil = _mix_float(nt, 0.0, 0.86, 0.58, loc=(60, 40))
    nt.links.new(oil_fac.outputs["Result"], r_oil.inputs["Factor"])
    nt.links.new(r_map.outputs["Result"], r_oil.inputs["A"])
    nt.links.new(r_oil.outputs["Result"], bsdf.inputs["Roughness"])

    inv_joint = _math(nt, "SUBTRACT", a=1.0, clamp=True, loc=(-500, -520))
    nt.links.new(slab_grid.outputs["Fac"], inv_joint.inputs[1])

    norm = _wire_normal_and_bump(
        nt,
        None,
        p_worn["disp"],
        mp1.outputs["Vector"],
        normal_strength=0.0,
        bump_strength=0.45,
        bump_distance=0.010,
        extra_height_out=inv_joint.outputs["Value"],
        extra_bump_strength=0.60,
        extra_bump_distance=0.012,
        bevel_radius=0.010,
        tier=tier,
        loc=(420, -400),
        box_projection=True,
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])

    return mat


# ---------------------------------------------------------------------------
# 3. CURBS (distinct 15 cm vertical face grime, chipped top bevel highlight, worn SF crimson paint)
# ---------------------------------------------------------------------------
def build_curb_material(
    name: str,
    painted_red: bool = False,
    allow_4k: bool = True,
    is_face: bool = False,
) -> bpy.types.Material:
    tier = "4k" if allow_4k else "2k"
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.40
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.72

    p_conc = cat.resolve_polyhaven("concrete_floor_worn_001", allow_4k=allow_4k)
    geo, mp = _world_box_mapping(nt, 1.6, loc=(-1400, 260))

    t_diff = _tex_image(nt, p_conc["diff"], "sRGB", mp.outputs["Vector"], tier=tier, loc=(-1050, 340), box_projection=True)
    t_arm = _tex_image(nt, p_conc["arm"], "Non-Color", mp.outputs["Vector"], tier=tier, loc=(-1050, 60), box_projection=True)

    n_wear = nt.nodes.new("ShaderNodeTexNoise")
    n_wear.inputs["Scale"].default_value = 4.2
    n_wear.inputs["Detail"].default_value = 10.0
    n_wear.inputs["Roughness"].default_value = 0.76
    n_wear.location = (-1120, -340)
    nt.links.new(geo.outputs["Position"], n_wear.inputs["Vector"])

    # High-frequency edge chipping noise (reveals pale concrete chips along worn curb lips!)
    n_chip = nt.nodes.new("ShaderNodeTexNoise")
    n_chip.inputs["Scale"].default_value = 18.0
    n_chip.inputs["Detail"].default_value = 8.0
    n_chip.inputs["Roughness"].default_value = 0.80
    n_chip.location = (-1120, -600)
    nt.links.new(geo.outputs["Position"], n_chip.inputs["Vector"])

    # Distinct brightness separation: curb face is noticeably darker/grittier than sunlit top so 15 cm step POPS
    # without turning pitch-black in shadowed curb slots next to tactile ramps (#218 forensic catch!).
    conc_col = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(-580, 300))
    nt.links.new(t_diff.outputs["Color"], conc_col.inputs["A"])
    if is_face:
        conc_col.inputs["B"].default_value = (0.62, 0.64, 0.67, 1.0)
    else:
        conc_col.inputs["B"].default_value = (0.83, 0.85, 0.88, 1.0)

    # Tire rubber scuffing & road grime (stronger on vertical curb face, never crushed black!)
    scuff_max = 0.36 if is_face else 0.24
    scuff_mask = _map_range(nt, 0.43, 0.74, 0.0, scuff_max, clamp=True, loc=(-760, -340))
    nt.links.new(n_wear.outputs["Fac"], scuff_mask.inputs["Value"])

    scuffed = _mix_rgba(nt, "MULTIPLY", 0.0, loc=(-340, 300))
    nt.links.new(scuff_mask.outputs["Result"], scuffed.inputs["Factor"])
    nt.links.new(conc_col.outputs["Result"], scuffed.inputs["A"])
    scuffed.inputs["B"].default_value = (0.44, 0.44, 0.46, 1.0)
    cur_col = scuffed.outputs["Result"]

    # Painted SF fire-lane red curb: rich weathered SF fire-zone crimson (matches cal_02, never pale salmon-pink!)
    if painted_red:
        wear_comb = _math(nt, "MULTIPLY_ADD", b=0.55, loc=(-760, -540))
        nt.links.new(n_wear.outputs["Fac"], wear_comb.inputs[0])
        nt.links.new(n_chip.outputs["Fac"], wear_comb.inputs[2])
        paint_keep = _map_range(nt, 0.62, 0.98, 0.98, 0.62, clamp=True, loc=(-520, -540))
        nt.links.new(wear_comb.outputs["Value"], paint_keep.inputs["Value"])
        red_rgb = (0.145, 0.006, 0.005, 1.0) if is_face else (0.260, 0.011, 0.008, 1.0)
        red_mix = _mix_rgba(nt, "MIX", 0.90, loc=(-60, 300))
        nt.links.new(paint_keep.outputs["Result"], red_mix.inputs["Factor"])
        nt.links.new(cur_col, red_mix.inputs["A"])
        red_mix.inputs["B"].default_value = red_rgb
        cur_col = red_mix.outputs["Result"]

    # Natural gutter-toe / curb-base AO grounding (keeps crisp curb step without black slot artifact!)
    cur_col = _add_ao_darken(
        nt,
        cur_col,
        distance=0.45 if is_face else 0.36,
        darken_mult=0.44 if is_face else 0.50,
        loc=(280, 260),
    )
    nt.links.new(cur_col, bsdf.inputs["Base Color"])

    sep_arm = nt.nodes.new("ShaderNodeSeparateColor")
    sep_arm.location = (-560, 40)
    nt.links.new(t_arm.outputs["Color"], sep_arm.inputs["Color"])
    r_lo, r_hi = (0.52, 0.78) if painted_red else (0.74, 0.94)
    r_map = _map_range(nt, 0.0, 1.0, r_lo, r_hi, clamp=True, loc=(-240, 40))
    nt.links.new(sep_arm.outputs["Green"], r_map.inputs["Value"])
    nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])

    # Pure displacement + micro-chip bump + subtle bevel chamfer on top lip (ZERO tangent NormalMap stripes!)
    norm = _wire_normal_and_bump(
        nt,
        None,
        p_conc["disp"],
        mp.outputs["Vector"],
        normal_strength=0.0,
        bump_strength=0.45,
        bump_distance=0.010,
        extra_height_out=n_chip.outputs["Fac"],
        extra_bump_strength=0.28,
        extra_bump_distance=0.005,
        bevel_radius=0.0 if is_face else 0.014,
        tier=tier,
        loc=(320, -340),
        box_projection=True,
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])

    return mat


# ---------------------------------------------------------------------------
# 4. CURB RAMP (Concrete + 4K ADA Yellow Tactile Truncated Domes)
# ---------------------------------------------------------------------------
def build_curb_ramp_material(name: str = "mat_curb_ramp", allow_4k: bool = True) -> bpy.types.Material:
    tier = "4k" if allow_4k else "2k"
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.44

    a_tac = cat.resolve_ambientcg("TactilePaving003", allow_4k=allow_4k)
    tc, mp = _uv_mapping(nt, cat.AMBIENTCG_SIZE_M["TactilePaving003"], loc=(-1400, 240))

    t_diff = _tex_image(nt, a_tac["diff"], "sRGB", mp.outputs["Vector"], tier=tier, loc=(-1020, 340))
    t_rough = _tex_image(nt, a_tac["rough"], "Non-Color", mp.outputs["Vector"], tier=tier, loc=(-1020, 60))

    # Tint toward SF Federal Safety Yellow (calibrated linear [0.54, 0.35, 0.035], slightly scuffed)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1350, -360)
    n_scuff = nt.nodes.new("ShaderNodeTexNoise")
    n_scuff.inputs["Scale"].default_value = 2.6
    n_scuff.inputs["Detail"].default_value = 6.0
    n_scuff.location = (-1050, -360)
    nt.links.new(geo.outputs["Position"], n_scuff.inputs["Vector"])

    # TactilePaving003 -> vivid SF Federal Safety Yellow (matches cal_10 Stockton St domes, never pale beige!) + dome-valley grime
    tint_y = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(-560, 320))
    nt.links.new(t_diff.outputs["Color"], tint_y.inputs["A"])
    tint_y.inputs["B"].default_value = (0.94, 0.56, 0.012, 1.0)

    dirt_mix = _mix_rgba(nt, "MIX", 0.0, loc=(-260, 320))
    scuff_fac = _map_range(nt, 0.50, 0.78, 0.0, 0.24, clamp=True, loc=(-660, -360))
    nt.links.new(n_scuff.outputs["Fac"], scuff_fac.inputs["Value"])
    if a_tac.get("disp") is not None:
        t_disp_dirt = _tex_image(nt, a_tac["disp"], "Non-Color", mp.outputs["Vector"], tier=tier, loc=(-1020, -180))
        valley_dirt = _map_range(nt, 0.25, 0.65, 0.34, 0.0, clamp=True, loc=(-660, -180))
        nt.links.new(t_disp_dirt.outputs["Color"], valley_dirt.inputs["Value"])
        tot_dirt = _math(nt, "ADD", clamp=True, loc=(-440, -240))
        nt.links.new(scuff_fac.outputs["Result"], tot_dirt.inputs[0])
        nt.links.new(valley_dirt.outputs["Result"], tot_dirt.inputs[1])
        nt.links.new(tot_dirt.outputs["Value"], dirt_mix.inputs["Factor"])
    else:
        nt.links.new(scuff_fac.outputs["Result"], dirt_mix.inputs["Factor"])
    nt.links.new(tint_y.outputs["Result"], dirt_mix.inputs["A"])
    dirt_mix.inputs["B"].default_value = (0.12, 0.11, 0.095, 1.0)

    cur_col = _add_ao_darken(nt, dirt_mix.outputs["Result"], distance=0.30, darken_mult=0.58, loc=(180, 280))
    nt.links.new(cur_col, bsdf.inputs["Base Color"])

    if t_rough is not None:
        r_map = _map_range(nt, 0.0, 1.0, 0.54, 0.84, clamp=True, loc=(-320, 40))
        nt.links.new(t_rough.outputs["Color"], r_map.inputs["Value"])
        nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.66

    norm = _wire_normal_and_bump(
        nt,
        a_tac["nor_gl"],
        a_tac["disp"],
        mp.outputs["Vector"],
        normal_strength=0.95,
        bump_strength=0.55,
        bump_distance=0.012,
        bevel_radius=0.008,
        tier=tier,
        loc=(280, -340),
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])

    # glTF -> Blender flips UV.y. The exporter measures that coordinate
    # from the gutter in metres. Match Earth Online's rulebook-limited strip.
    depth = bpy.context.scene.get("eo_warning_depth_m")
    if depth and name=="mat_curb_ramp":
        v = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["UV"],v.inputs[0])
        use_domes = _math(nt,"GREATER_THAN", loc=(340,-790))
        nt.links.new(v.outputs["Y"],use_domes.inputs[0])
        use_domes.inputs[1].default_value=1.0-depth
        pad=cat.resolve_polyhaven("concrete_floor_worn_001", allow_4k=allow_4k)
        _, mapping=_world_box_mapping(nt,1.6,loc=(-1460,-910))
        diffuse=_tex_image(nt,pad["diff"],"sRGB",mapping.outputs["Vector"],tier=tier,loc=(-1130,-920),box_projection=True)
        plain=nt.nodes.new("ShaderNodeBsdfPrincipled")
        rough=_tex_image(nt,pad["arm"],"Non-Color",mapping.outputs["Vector"],tier=tier,loc=(-1130,-1120),box_projection=True)
        sep_arm=nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(rough.outputs["Color"],sep_arm.inputs[0])
        nt.links.new(sep_arm.outputs[1],plain.inputs["Roughness"])
        nt.links.new(diffuse.outputs["Color"],plain.inputs["Base Color"])
        norm=_wire_normal_and_bump(nt,None,pad["disp"],mapping.outputs["Vector"],
                      normal_strength=0.,bump_strength=.45,bump_distance=.010,
                      bevel_radius=.004,tier=tier,loc=(250,-930))
        if norm is not None:
            nt.links.new(norm,plain.inputs["Normal"])
        mix=nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(use_domes.outputs[0],mix.inputs[0])
        nt.links.new(plain.outputs[0],mix.inputs[1])
        nt.links.new(bsdf.outputs[0],mix.inputs[2])
        out=next(n for n in nt.nodes if n.type=="OUTPUT_MATERIAL")
        nt.links.new(mix.outputs[0],out.inputs["Surface"])

    return mat


# ---------------------------------------------------------------------------
# 5. THERMOPLASTIC ROAD MARKINGS (FLUSH painted look: ZERO shadow/AO plaque halo + directional tire scuff!)
# ---------------------------------------------------------------------------
def build_marking_material(
    name: str,
    paint_rgb: Tuple[float, float, float],
    wear_intensity: float = 0.48,
    allow_4k: bool = True,
) -> bpy.types.Material:
    tier = "4k" if allow_4k else "2k"
    mat, nt, bsdf, out = _new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.42
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.65

    p_asph = cat.resolve_polyhaven("worn_asphalt", allow_4k=allow_4k)
    geo, mp = _world_box_mapping(nt, cat.POLYHAVEN_SIZE_M["worn_asphalt"], loc=(-1400, 260))

    # Directional world-space tire-wear streaks along traffic travel axis (immune to UV0 smears!)
    mp_streak = nt.nodes.new("ShaderNodeMapping")
    mp_streak.inputs["Scale"].default_value = (1.6, 0.28, 1.0)
    mp_streak.location = (-1400, -160)
    nt.links.new(geo.outputs["Position"], mp_streak.inputs["Vector"])

    # Fine asphalt aggregate grain poking through thermoplastic pores (Scale=28)
    n_pores = nt.nodes.new("ShaderNodeTexNoise")
    n_pores.inputs["Scale"].default_value = 28.0
    n_pores.inputs["Detail"].default_value = 10.0
    n_pores.inputs["Roughness"].default_value = 0.80
    n_pores.location = (-1140, -380)
    nt.links.new(geo.outputs["Position"], n_pores.inputs["Vector"])

    # Directional rubber tire-track scuff streaks across crosswalk bars
    n_streak = nt.nodes.new("ShaderNodeTexNoise")
    n_streak.inputs["Scale"].default_value = 2.4
    n_streak.inputs["Detail"].default_value = 6.0
    n_streak.inputs["Roughness"].default_value = 0.68
    n_streak.location = (-1140, -140)
    nt.links.new(mp_streak.outputs["Vector"], n_streak.inputs["Vector"])

    w_wheel, _, _, _ = _sem_wear_channels(nt, loc=(-1140, -680))

    # Combine directional tire streaks + wheel track attribute + fine asphalt pore wear (REAL 15-38% tire wear!)
    scuff_drive = _math(nt, "MULTIPLY_ADD", b=0.62, loc=(-820, -260))
    nt.links.new(n_streak.outputs["Fac"], scuff_drive.inputs[0])
    nt.links.new(n_pores.outputs["Fac"], scuff_drive.inputs[2])

    wheel_boost = _math(nt, "MULTIPLY", b=0.55 * wear_intensity, loc=(-820, -560))
    nt.links.new(w_wheel, wheel_boost.inputs[0])

    wear_tot = _math(nt, "ADD", clamp=True, loc=(-560, -340))
    nt.links.new(scuff_drive.outputs["Value"], wear_tot.inputs[0])
    nt.links.new(wheel_boost.outputs["Value"], wear_tot.inputs[1])

    # Crisp paint opacity/coverage: real SF thermoplastic wears visibly in wheel paths to expose dark asphalt aggregate!
    thresh_lo = 0.72 - wear_intensity * 0.34
    paint_alpha = _map_range(nt, thresh_lo, thresh_lo + 0.34, 0.94, 0.16, clamp=True, loc=(-300, -340))
    nt.links.new(wear_tot.outputs["Value"], paint_alpha.inputs["Value"])

    # Warm-white tire-scuffed thermoplastic paint tint (visible dark rubber tire scuffs across lanes!)
    paint_col = nt.nodes.new("ShaderNodeRGB")
    paint_col.outputs[0].default_value = (*paint_rgb, 1.0)
    paint_col.location = (-740, 180)

    tire_smudge = _map_range(nt, 0.32, 0.74, 0.0, 0.52, clamp=True, loc=(-740, -20))
    nt.links.new(n_streak.outputs["Fac"], tire_smudge.inputs["Value"])

    scuff_tint = _mix_rgba(nt, "MULTIPLY", 0.0, loc=(-360, 220))
    nt.links.new(tire_smudge.outputs["Result"], scuff_tint.inputs["Factor"])
    nt.links.new(paint_col.outputs[0], scuff_tint.inputs["A"])
    scuff_tint.inputs["B"].default_value = (0.46, 0.45, 0.44, 1.0)

    nt.links.new(scuff_tint.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(paint_alpha.outputs["Result"], bsdf.inputs["Alpha"])

    # Slightly satin glass-bead thermoplastic roughness (0.58-0.74)
    r_mix = _mix_float(nt, 0.5, 0.58, 0.76, loc=(240, 20))
    nt.links.new(tire_smudge.outputs["Result"], r_mix.inputs["Factor"])
    nt.links.new(r_mix.outputs["Result"], bsdf.inputs["Roughness"])

    # Asphalt grain bump bleeds right through flush paint (100% world-space safe!)
    norm = _wire_normal_and_bump(
        nt,
        None,
        p_asph["disp"],
        mp.outputs["Vector"],
        normal_strength=0.0,
        bump_strength=0.58,
        bump_distance=0.012,
        extra_height_out=n_pores.outputs["Fac"],
        extra_bump_strength=0.35,
        extra_bump_distance=0.006,
        tier=tier,
        loc=(360, -340),
        box_projection=True,
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])

    # CRITICAL FIX: Marking is visible ONLY to Camera & Glossy reflection rays!
    # Shadow, Diffuse bounce, and AO rays see pure Transparent BSDF -> ZERO drop shadow & ZERO AO dark halo!
    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (760, 380)
    vis_mask = _math(nt, "MAXIMUM", clamp=True, loc=(980, 360))
    nt.links.new(lp.outputs["Is Camera Ray"], vis_mask.inputs[0])
    nt.links.new(lp.outputs["Is Glossy Ray"], vis_mask.inputs[1])

    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    trans.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    trans.location = (980, 180)

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (1220, 80)
    nt.links.new(vis_mask.outputs["Value"], mix_sh.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    return mat


# ---------------------------------------------------------------------------
# 6. VERGE / SF URBAN LOT GROUND / TERRAIN SKIRT / RETAINING WALL / HANDRAIL (Strict 2K tier!)
# ---------------------------------------------------------------------------
def build_ground_organic_material(name: str, mode: str = "verge") -> bpy.types.Material:
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.24
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.88

    p_dirt = cat.resolve_polyhaven("park_dirt", allow_4k=False)
    p_grass = cat.resolve_polyhaven("leafy_grass" if mode in ("grass", "terrain_skirt") else "withered_grass", allow_4k=False)
    p_dry = cat.resolve_polyhaven("withered_grass", allow_4k=False)

    use_box = mode in ("terrain_skirt", "sf_lot_ground", "verge", "grass")
    geo, mp1 = _world_box_mapping(nt, 3.2 if mode == "terrain_skirt" else 2.8, loc=(-1350, 280))
    _, mp2 = _world_box_mapping(nt, 2.4 if mode == "terrain_skirt" else 2.1, rot_z=0.37, loc=(-1350, 0))
    _, mp3 = _world_box_mapping(nt, 4.1, rot_z=-0.51, loc=(-1350, -260))

    t_d1 = _tex_image(nt, p_dirt["diff"], "sRGB", mp1.outputs["Vector"], tier="2k", loc=(-980, 340), box_projection=use_box)
    t_d2 = _tex_image(nt, p_grass["diff"], "sRGB", mp2.outputs["Vector"], tier="2k", loc=(-980, 40), box_projection=use_box)

    n_mac = nt.nodes.new("ShaderNodeTexNoise")
    n_mac.inputs["Scale"].default_value = 0.08 if mode == "terrain_skirt" else 0.24
    n_mac.inputs["Detail"].default_value = 6.0
    n_mac.inputs["Roughness"].default_value = 0.68
    n_mac.location = (-1040, -320)
    nt.links.new(geo.outputs["Position"], n_mac.inputs["Vector"])

    # Fine soil/gravel/grass-tuft bump grain so lots NEVER read as flat 2D polygons!
    n_micro = nt.nodes.new("ShaderNodeTexNoise")
    n_micro.inputs["Scale"].default_value = 28.0
    n_micro.inputs["Detail"].default_value = 10.0
    n_micro.inputs["Roughness"].default_value = 0.78
    n_micro.location = (-1040, -580)
    nt.links.new(geo.outputs["Position"], n_micro.inputs["Vector"])

    if mode == "terrain_skirt":
        # Coarser California coastal wild-park turf / dry summer hillside grass / dark earth & humus patches
        # (breaks smooth golf-felt look AND lifts mid-frame #228 M7 Facade LapVar!)
        t_dry = _tex_image(nt, p_dry["diff"], "sRGB", mp3.outputs["Vector"], tier="2k", loc=(-980, -220), box_projection=True)

        # Mid-scale irregular dry-straw vs mossy-olive vs bare-soil patches (2-5 m organic breakup)
        n_patch = nt.nodes.new("ShaderNodeTexNoise")
        n_patch.inputs["Scale"].default_value = 0.42
        n_patch.inputs["Detail"].default_value = 9.0
        n_patch.inputs["Roughness"].default_value = 0.76
        n_patch.location = (-1040, -820)
        nt.links.new(geo.outputs["Position"], n_patch.inputs["Vector"])

        # Coarser bunchgrass clump texture (Scale=4.8) + crisp fine grass-blade & pebble grit (Scale=24.0)
        n_clump = nt.nodes.new("ShaderNodeTexNoise")
        n_clump.inputs["Scale"].default_value = 4.8
        n_clump.inputs["Detail"].default_value = 10.0
        n_clump.inputs["Roughness"].default_value = 0.82
        n_clump.location = (-1040, -1040)
        nt.links.new(geo.outputs["Position"], n_clump.inputs["Vector"])

        n_tuft = nt.nodes.new("ShaderNodeTexNoise")
        n_tuft.inputs["Scale"].default_value = 24.0
        n_tuft.inputs["Detail"].default_value = 10.0
        n_tuft.inputs["Roughness"].default_value = 0.85
        n_tuft.location = (-1040, -1180)
        nt.links.new(geo.outputs["Position"], n_tuft.inputs["Vector"])

        # Blend coastal SF olive-green park turf (leafy_grass) + golden-dry summer grass (withered_grass)
        dry_fac = _map_range(nt, 0.40, 0.62, 0.03, 0.86, clamp=True, loc=(-740, -320))
        nt.links.new(n_mac.outputs["Fac"], dry_fac.inputs["Value"])
        mix_grass = _mix_rgba(nt, "MIX", 0.40, loc=(-620, 220))
        nt.links.new(dry_fac.outputs["Result"], mix_grass.inputs["Factor"])
        nt.links.new(t_d2.outputs["Color"], mix_grass.inputs["A"])
        nt.links.new(t_dry.outputs["Color"], mix_grass.inputs["B"])

        # Slope-aware exposed dark coastal topsoil/chert on steeper cuts (Normal.z < 0.88) + coarse earth patches
        sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep_n.location = (-1040, -1340)
        nt.links.new(geo.outputs["Normal"], sep_n.inputs["Vector"])
        slope_dirt = _map_range(nt, 0.72, 0.94, 0.84, 0.0, clamp=True, loc=(-760, -1340))
        nt.links.new(sep_n.outputs["Z"], slope_dirt.inputs["Value"])

        patch_dirt = _map_range(nt, 0.48, 0.72, 0.0, 0.82, clamp=True, loc=(-740, -820))
        nt.links.new(n_patch.outputs["Fac"], patch_dirt.inputs["Value"])
        dirt_fac = _math(nt, "MAXIMUM", clamp=True, loc=(-500, -960))
        nt.links.new(slope_dirt.outputs["Result"], dirt_fac.inputs[0])
        nt.links.new(patch_dirt.outputs["Result"], dirt_fac.inputs[1])

        mix_soil = _mix_rgba(nt, "MIX", 0.35, loc=(-360, 260))
        nt.links.new(dirt_fac.outputs["Value"], mix_soil.inputs["Factor"])
        nt.links.new(mix_grass.outputs["Result"], mix_soil.inputs["A"])
        nt.links.new(t_d1.outputs["Color"], mix_soil.inputs["B"])

        # Calibrated muted coastal SF hillside olive-moss & dark humus reflectance (never pale felt, never neon!)
        hsv_sk = nt.nodes.new("ShaderNodeHueSaturation")
        hsv_sk.inputs["Saturation"].default_value = 0.86
        hsv_sk.inputs["Value"].default_value = 0.33
        hsv_sk.location = (-140, 260)
        nt.links.new(mix_soil.outputs["Result"], hsv_sk.inputs["Color"])

        olive_bal = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(40, 260))
        nt.links.new(hsv_sk.outputs["Color"], olive_bal.inputs["A"])
        olive_bal.inputs["B"].default_value = (0.69, 0.91, 0.60, 1.0)

        # Dual-frequency clumpy bunchgrass + fine blade/soil Albedo micro-contrast (0.58..1.34 -> crisp OIDN texture!)
        clump_comb = _math(nt, "MULTIPLY_ADD", b=0.55, loc=(-620, -1100))
        nt.links.new(n_clump.outputs["Fac"], clump_comb.inputs[0])
        nt.links.new(n_tuft.outputs["Fac"], clump_comb.inputs[2])
        tuft_alb = _map_range(nt, 0.49, 1.11, 0.48, 1.42, clamp=True, loc=(-380, -1100))
        nt.links.new(clump_comb.outputs["Value"], tuft_alb.inputs["Value"])
        mix_tuft = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(220, 260))
        nt.links.new(olive_bal.outputs["Result"], mix_tuft.inputs["A"])
        nt.links.new(tuft_alb.outputs["Result"], mix_tuft.inputs["B"])

        cur = _add_ao_darken(nt, mix_tuft.outputs["Result"], distance=1.50, darken_mult=0.30, loc=(460, 260))
        nt.links.new(cur, bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.96

        # Combined coarse clump + fine blade/soil micro-bump (100% world-space BOX safe!)
        bump_comb = _math(nt, "MULTIPLY_ADD", b=0.50, loc=(-120, -640))
        nt.links.new(clump_comb.outputs["Value"], bump_comb.inputs[0])
        nt.links.new(n_micro.outputs["Fac"], bump_comb.inputs[2])
        norm = _wire_normal_and_bump(
            nt,
            None,
            p_grass["disp"] or p_dirt["disp"],
            mp2.outputs["Vector"],
            normal_strength=0.0,
            bump_strength=0.92,
            bump_distance=0.065,
            extra_height_out=bump_comb.outputs["Value"],
            extra_bump_strength=0.82,
            extra_bump_distance=0.035,
            tier="2k",
            loc=(420, -320),
            box_projection=True,
        )
        if norm is not None:
            nt.links.new(norm, bsdf.inputs["Normal"])
        return mat

    if mode == "sf_lot_ground":
        # Realistic weathered urban SF front/side yard: rich textured dark bark-mulch/soil + dry patchy coastal grass!
        grass_fac = _map_range(nt, 0.34, 0.72, 0.12, 0.66, clamp=True, loc=(-760, -320))
        nt.links.new(n_mac.outputs["Fac"], grass_fac.inputs["Value"])
        mix_earth = _mix_rgba(nt, "MIX", 0.38, loc=(-480, 280))
        nt.links.new(grass_fac.outputs["Result"], mix_earth.inputs["Factor"])
        nt.links.new(t_d1.outputs["Color"], mix_earth.inputs["A"])
        nt.links.new(t_d2.outputs["Color"], mix_earth.inputs["B"])

        # Deep earthy coastal SF tones (zero giant flat pale concrete slab & zero bright neon green!)
        hsv_e = nt.nodes.new("ShaderNodeHueSaturation")
        hsv_e.inputs["Saturation"].default_value = 0.62
        hsv_e.inputs["Value"].default_value = 0.44
        hsv_e.location = (-220, 280)
        nt.links.new(mix_earth.outputs["Result"], hsv_e.inputs["Color"])

        # Secondary macro soil-moisture / leaf-duff tonal breakup so large lots never look uniform
        n_duff = nt.nodes.new("ShaderNodeTexNoise")
        n_duff.inputs["Scale"].default_value = 0.85
        n_duff.inputs["Detail"].default_value = 7.0
        n_duff.location = (-760, -680)
        nt.links.new(geo.outputs["Position"], n_duff.inputs["Vector"])
        duff_m = _map_range(nt, 0.25, 0.78, 0.68, 1.16, clamp=True, loc=(-460, -680))
        nt.links.new(n_duff.outputs["Fac"], duff_m.inputs["Value"])

        mix_lot = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(20, 260))
        nt.links.new(hsv_e.outputs["Color"], mix_lot.inputs["A"])
        nt.links.new(duff_m.outputs["Result"], mix_lot.inputs["B"])

        # Strong wall/plinth crevice grounding eliminates any seam bleed!
        cur = _add_ao_darken(nt, mix_lot.outputs["Result"], distance=1.15, darken_mult=0.35, loc=(280, 260))
        nt.links.new(cur, bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.95

        norm = _wire_normal_and_bump(
            nt,
            None,
            p_dirt["disp"],
            mp1.outputs["Vector"],
            normal_strength=0.0,
            bump_strength=0.78,
            bump_distance=0.036,
            extra_height_out=n_micro.outputs["Fac"],
            extra_bump_strength=0.54,
            extra_bump_distance=0.018,
            tier="2k",
            loc=(340, -320),
            box_projection=True,
        )
        if norm is not None:
            nt.links.new(norm, bsdf.inputs["Normal"])
        return mat

    fac_lo, fac_hi = (0.35, 0.85) if mode == "grass" else (0.15, 0.65)
    fac_map = _map_range(nt, 0.25, 0.75, fac_lo, fac_hi, clamp=True, loc=(-760, -320))
    nt.links.new(n_mac.outputs["Fac"], fac_map.inputs["Value"])

    mix = _mix_rgba(nt, "MIX", 0.5, loc=(-460, 260))
    nt.links.new(fac_map.outputs["Result"], mix.inputs["Factor"])
    nt.links.new(t_d1.outputs["Color"], mix.inputs["A"])
    nt.links.new(t_d2.outputs["Color"], mix.inputs["B"])

    # Natural California coastal desaturated lawn/earth calibration
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = 0.64 if mode == "grass" else 0.55
    hsv.inputs["Value"].default_value = 0.58 if mode == "grass" else 0.60
    hsv.location = (-180, 260)
    nt.links.new(mix.outputs["Result"], hsv.inputs["Color"])

    col_src = hsv.outputs["Color"]
    if mode == "grass":
        lawn_tint = _mix_rgba(nt, "MULTIPLY", 0.68, loc=(0, 260))
        nt.links.new(col_src, lawn_tint.inputs["A"])
        lawn_tint.inputs["B"].default_value = (0.48, 0.56, 0.34, 1.0)
        col_src = lawn_tint.outputs["Result"]

    cur = _add_ao_darken(nt, col_src, distance=0.75, darken_mult=0.46, loc=(220, 260))
    nt.links.new(cur, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.93

    norm = _wire_normal_and_bump(
        nt,
        None,
        p_dirt["disp"],
        mp1.outputs["Vector"],
        normal_strength=0.0,
        bump_strength=0.68,
        bump_distance=0.028,
        extra_height_out=n_micro.outputs["Fac"],
        extra_bump_strength=0.42,
        extra_bump_distance=0.012,
        tier="2k",
        loc=(320, -300),
        box_projection=True,
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])

    return mat


def build_retaining_wall_material(name: str = "mat_retaining_wall") -> bpy.types.Material:
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.75
    p_wall = cat.resolve_polyhaven("concrete_wall_008", allow_4k=False)
    _, mp = _uv_mapping(nt, 2.71, loc=(-1300, 240))
    t_d = _tex_image(nt, p_wall["diff"], "sRGB", mp.outputs["Vector"], tier="2k", loc=(-950, 300))
    t_arm = _tex_image(nt, p_wall["arm"], "Non-Color", mp.outputs["Vector"], tier="2k", loc=(-950, 20))

    col = _add_ao_darken(nt, t_d.outputs["Color"], distance=0.60, darken_mult=0.55, loc=(120, 260))
    nt.links.new(col, bsdf.inputs["Base Color"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-560, 20)
    nt.links.new(t_arm.outputs["Color"], sep.inputs["Color"])
    r_m = _map_range(nt, 0.0, 1.0, 0.78, 0.95, clamp=True, loc=(-240, 20))
    nt.links.new(sep.outputs["Green"], r_m.inputs["Value"])
    nt.links.new(r_m.outputs["Result"], bsdf.inputs["Roughness"])

    norm = _wire_normal_and_bump(
        nt,
        p_wall["nor_gl"],
        p_wall["disp"],
        mp.outputs["Vector"],
        normal_strength=0.82,
        bump_strength=0.35,
        bump_distance=0.015,
        bevel_radius=0.012,
        tier="2k",
        loc=(260, -300),
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])
    return mat


def build_metal_material(
    name: str,
    base_rgb: Tuple[float, float, float] = (0.18, 0.20, 0.21),
    metallic: float = 0.85,
    rough_range: Tuple[float, float] = (0.28, 0.52),
) -> bpy.types.Material:
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Metallic"].default_value = metallic
    a_met = cat.resolve_ambientcg("Metal049A", allow_4k=False)
    _, mp = _uv_mapping(nt, 1.2, use_object_box=True, loc=(-1200, 200))
    t_d = _tex_image(nt, a_met["diff"], "sRGB", mp.outputs["Vector"], tier="2k", loc=(-880, 280))
    t_r = _tex_image(nt, a_met["rough"], "Non-Color", mp.outputs["Vector"], tier="2k", loc=(-880, 0))

    mul = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(-400, 260))
    nt.links.new(t_d.outputs["Color"], mul.inputs["A"])
    mul.inputs["B"].default_value = (*base_rgb, 1.0)
    col = _add_ao_darken(nt, mul.outputs["Result"], distance=0.25, darken_mult=0.60, loc=(120, 260))
    nt.links.new(col, bsdf.inputs["Base Color"])

    if t_r is not None:
        r_m = _map_range(nt, 0.0, 1.0, rough_range[0], rough_range[1], clamp=True, loc=(-360, 0))
        nt.links.new(t_r.outputs["Color"], r_m.inputs["Value"])
        nt.links.new(r_m.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = sum(rough_range) * 0.5

    norm = _wire_normal_and_bump(
        nt,
        a_met["nor_gl"],
        a_met["disp"],
        mp.outputs["Vector"],
        normal_strength=0.45,
        bump_strength=0.18,
        bump_distance=0.004,
        tier="2k",
        loc=(240, -280),
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])
    return mat


def build_rail_material(name: str = "mat_rail", allow_4k: bool = False) -> bpy.types.Material:
    """Recessed surface streetcar/tram girder rail (`SurfaceTag::Rail` -> `mat_rail`, Gate N2).

    Physically blends:
    - Burnished bare running steel railhead (`Normal.z > 0.65`, Metallic ~0.92, longitudinal wheel-polish roughness 0.18..0.34)
    - Dark oxidized iron-rust & gritty brake-dust flangeway groove (`Normal.z <= 0.65`, Metallic ~0.24, rough 0.74..0.92, strong groove AO)
    Strictly 4K ONLY when within 2 m of the camera eye; <= 2K everywhere else.
    """
    tier = "4k" if allow_4k else "2k"
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Specular IOR Level"].default_value = 0.50

    a_met = cat.resolve_ambientcg("Metal049A", allow_4k=allow_4k)
    tc, mp = _uv_mapping(nt, 1.1, loc=(-1450, 260))
    t_d = _tex_image(nt, a_met["diff"], "sRGB", mp.outputs["Vector"], tier=tier, loc=(-1080, 340))
    t_r = _tex_image(nt, a_met["rough"], "Non-Color", mp.outputs["Vector"], tier=tier, loc=(-1080, 40))

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1680, -340)

    # Separate upward-facing burnished railhead (Normal.z > 0.65) vs recessed dark oxidized flangeway groove/web
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_n.location = (-1380, -240)
    nt.links.new(geo.outputs["Normal"], sep_n.inputs["Vector"])
    top_mask = _map_range(nt, 0.52, 0.80, 0.0, 1.0, clamp=True, loc=(-1100, -240))
    nt.links.new(sep_n.outputs["Z"], top_mask.inputs["Value"])

    # Longitudinal steel wheel-polish streaks + shoulder rust-oxide weathering
    mp_long = nt.nodes.new("ShaderNodeMapping")
    mp_long.inputs["Scale"].default_value = (6.5, 0.45, 1.0)
    mp_long.location = (-1420, -520)
    nt.links.new(tc.outputs["UV"], mp_long.inputs["Vector"])

    n_streak = nt.nodes.new("ShaderNodeTexNoise")
    n_streak.inputs["Scale"].default_value = 3.2
    n_streak.inputs["Detail"].default_value = 8.0
    n_streak.inputs["Roughness"].default_value = 0.68
    n_streak.location = (-1160, -520)
    nt.links.new(mp_long.outputs["Vector"], n_streak.inputs["Vector"])

    n_rust = nt.nodes.new("ShaderNodeTexNoise")
    n_rust.inputs["Scale"].default_value = 7.5
    n_rust.inputs["Detail"].default_value = 9.0
    n_rust.inputs["Roughness"].default_value = 0.76
    n_rust.location = (-1160, -760)
    nt.links.new(geo.outputs["Position"], n_rust.inputs["Vector"])

    # Effective burnished-steel weight: high on railhead crown, patched slightly by shoulder rust, near 0 in groove
    rust_break = _map_range(nt, 0.58, 0.82, 1.0, 0.42, clamp=True, loc=(-880, -760))
    nt.links.new(n_rust.outputs["Fac"], rust_break.inputs["Value"])
    steel_fac = _math(nt, "MULTIPLY", clamp=True, loc=(-640, -320))
    nt.links.new(top_mask.outputs["Result"], steel_fac.inputs[0])
    nt.links.new(rust_break.outputs["Result"], steel_fac.inputs[1])

    # Burnished steel color (calibrated linear ~0.40-0.46) vs dark oxidized iron-rust/grit groove (~0.055, 0.036, 0.028)
    steel_col = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(-660, 320))
    nt.links.new(t_d.outputs["Color"], steel_col.inputs["A"])
    steel_col.inputs["B"].default_value = (0.48, 0.49, 0.52, 1.0)

    rust_col = _mix_rgba(nt, "MIX", 0.5, loc=(-660, 120))
    nt.links.new(n_rust.outputs["Fac"], rust_col.inputs["Factor"])
    rust_col.inputs["A"].default_value = (0.042, 0.030, 0.025, 1.0)  # dark brake-dust / flangeway silt
    rust_col.inputs["B"].default_value = (0.098, 0.052, 0.030, 1.0)  # oxidized iron rust

    base_mix = _mix_rgba(nt, "MIX", 0.5, loc=(-240, 260))
    nt.links.new(steel_fac.outputs["Value"], base_mix.inputs["Factor"])
    nt.links.new(rust_col.outputs["Result"], base_mix.inputs["A"])
    nt.links.new(steel_col.outputs["Result"], base_mix.inputs["B"])

    # Tight groove crevice AO darkening makes the recessed flangeway slot read razor-crisp in asphalt
    col = _add_ao_darken(nt, base_mix.outputs["Result"], distance=0.22, darken_mult=0.26, loc=(240, 260))
    nt.links.new(col, bsdf.inputs["Base Color"])

    # Metallic: bare burnished steel (0.92) vs oxidized rust/grit groove (0.22)
    met_mix = _mix_float(nt, 0.5, 0.22, 0.92, loc=(120, 40))
    nt.links.new(steel_fac.outputs["Value"], met_mix.inputs["Factor"])
    nt.links.new(met_mix.outputs["Result"], bsdf.inputs["Metallic"])

    # Roughness: polished running steel (0.18..0.34 with wheel streaks) vs gritty oxidized groove (0.74..0.92)
    if t_r is not None:
        r_steel = _map_range(nt, 0.0, 1.0, 0.18, 0.34, clamp=True, loc=(-540, -40))
        nt.links.new(t_r.outputs["Color"], r_steel.inputs["Value"])
        r_steel_out = r_steel.outputs["Result"]
    else:
        r_steel = _map_range(nt, 0.0, 1.0, 0.18, 0.34, clamp=True, loc=(-540, -40))
        nt.links.new(n_streak.outputs["Fac"], r_steel.inputs["Value"])
        r_steel_out = r_steel.outputs["Result"]

    r_groove = _map_range(nt, 0.0, 1.0, 0.74, 0.92, clamp=True, loc=(-540, -180))
    nt.links.new(n_rust.outputs["Fac"], r_groove.inputs["Value"])

    r_mix = _mix_float(nt, 0.5, 0.84, 0.24, loc=(120, -120))
    nt.links.new(steel_fac.outputs["Value"], r_mix.inputs["Factor"])
    nt.links.new(r_groove.outputs["Result"], r_mix.inputs["A"])
    nt.links.new(r_steel_out, r_mix.inputs["B"])
    nt.links.new(r_mix.outputs["Result"], bsdf.inputs["Roughness"])

    norm = _wire_normal_and_bump(
        nt,
        a_met["nor_gl"],
        a_met["disp"],
        mp.outputs["Vector"],
        normal_strength=0.52,
        bump_strength=0.22,
        bump_distance=0.004,
        extra_height_out=n_streak.outputs["Fac"],
        extra_bump_strength=0.14,
        extra_bump_distance=0.002,
        bevel_radius=0.004,
        tier=tier,
        loc=(320, -340),
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])
    return mat


# ---------------------------------------------------------------------------
# 7. ARCHITECTURAL BUILDING MATERIALS (Strict 2K tier, natural SF palettes, leak weathering)
# ---------------------------------------------------------------------------
def build_facade_wall_material(
    name: str,
    source: str,
    tex_id: str,
    tint_rgb: Tuple[float, float, float],
    rough_range: Tuple[float, float] = (0.72, 0.94),
    allow_4k: bool = False,
) -> bpy.types.Material:
    tier = "4k" if allow_4k else "2k"
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.72

    if source == "polyhaven":
        maps = cat.resolve_polyhaven(tex_id, allow_4k=allow_4k)
        size_m = cat.POLYHAVEN_SIZE_M.get(tex_id, 2.2)
    else:
        maps = cat.resolve_ambientcg(tex_id, allow_4k=allow_4k)
        size_m = cat.AMBIENTCG_SIZE_M.get(tex_id, 2.2)

    tc, mp = _uv_mapping(nt, size_m, loc=(-1400, 260))
    t_d = _tex_image(nt, maps["diff"], "sRGB", mp.outputs["Vector"], tier=tier, loc=(-1020, 360))

    # Subtle world-space macro weathering & vertical rainwater streaks
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1450, -340)
    n_mac = nt.nodes.new("ShaderNodeTexNoise")
    n_mac.inputs["Scale"].default_value = 0.18
    n_mac.inputs["Detail"].default_value = 4.0
    n_mac.location = (-1120, -300)
    nt.links.new(geo.outputs["Position"], n_mac.inputs["Vector"])

    # Slight tint + desaturated organic plaster/brick/wood look (linear strictly within 0.05..0.75)
    t_col = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(-620, 320))
    nt.links.new(t_d.outputs["Color"], t_col.inputs["A"])
    t_col.inputs["B"].default_value = (*tint_rgb, 1.0)

    # Macro weathering variation (±12% tonal drift across facade) + high-freq stucco/masonry micro-grain
    # (feeding crisp surface micro-grain into Base Color keeps OIDN from over-smoothing facades -> Facade LapVar >= 45!)
    w_var = _map_range(nt, 0.2, 0.8, 0.86, 1.08, clamp=True, loc=(-760, -280))
    nt.links.new(n_mac.outputs["Fac"], w_var.inputs["Value"])
    m_var = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(-360, 320))
    nt.links.new(t_col.outputs["Result"], m_var.inputs["A"])
    nt.links.new(w_var.outputs["Result"], m_var.inputs["B"])

    n_fgrit = nt.nodes.new("ShaderNodeTexNoise")
    n_fgrit.inputs["Scale"].default_value = 34.0
    n_fgrit.inputs["Detail"].default_value = 7.0
    n_fgrit.inputs["Roughness"].default_value = 0.78
    n_fgrit.location = (-760, -440)
    nt.links.new(geo.outputs["Position"], n_fgrit.inputs["Vector"])
    fgrit_alb = _map_range(nt, 0.25, 0.78, 0.88, 1.12, clamp=True, loc=(-500, -440))
    nt.links.new(n_fgrit.outputs["Fac"], fgrit_alb.inputs["Value"])
    m_fgrit = _mix_rgba(nt, "MULTIPLY", 1.0, loc=(-220, 320))
    nt.links.new(m_var.outputs["Result"], m_fgrit.inputs["A"])
    nt.links.new(fgrit_alb.outputs["Result"], m_fgrit.inputs["B"])
    cur = m_fgrit.outputs["Result"]

    # AmbientCG Leaking001 rain streaks subtly overlaid on facades
    a_leak = cat.resolve_ambientcg("Leaking001", allow_4k=False)
    if a_leak["diff"] is not None and a_leak["opacity"] is not None:
        _, mp_leak = _uv_mapping(nt, 4.5, loc=(-1400, -560))
        t_lc = _tex_image(nt, a_leak["diff"], "sRGB", mp_leak.outputs["Vector"], tier="2k", loc=(-1020, -520))
        t_lo = _tex_image(nt, a_leak["opacity"], "Non-Color", mp_leak.outputs["Vector"], tier="2k", loc=(-1020, -760))
        l_fac = _math(nt, "MULTIPLY", b=0.055, clamp=True, loc=(-680, -640))
        nt.links.new(t_lo.outputs["Color"], l_fac.inputs[0])
        m_leak = _mix_rgba(nt, "MULTIPLY", 0.0, loc=(-80, 300))
        nt.links.new(l_fac.outputs["Value"], m_leak.inputs["Factor"])
        nt.links.new(cur, m_leak.inputs["A"])
        nt.links.new(t_lc.outputs["Color"], m_leak.inputs["B"])
        cur = m_leak.outputs["Result"]

    cur = _add_ao_darken(nt, cur, distance=0.85, darken_mult=0.52, loc=(240, 280))
    nt.links.new(cur, bsdf.inputs["Base Color"])

    # Roughness
    r_src = None
    if maps.get("arm") is not None:
        t_arm = _tex_image(nt, maps["arm"], "Non-Color", mp.outputs["Vector"], tier=tier, loc=(-1020, 60))
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-660, 60)
        nt.links.new(t_arm.outputs["Color"], sep.inputs["Color"])
        r_src = sep.outputs["Green"]
    elif maps.get("rough") is not None:
        t_r = _tex_image(nt, maps["rough"], "Non-Color", mp.outputs["Vector"], tier=tier, loc=(-1020, 60))
        r_src = t_r.outputs["Color"]

    if r_src is not None:
        r_m = _map_range(nt, 0.0, 1.0, rough_range[0], rough_range[1], clamp=True, loc=(-300, 60))
        nt.links.new(r_src, r_m.inputs["Value"])
        nt.links.new(r_m.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = sum(rough_range) * 0.5

    norm = _wire_normal_and_bump(
        nt,
        maps.get("nor_gl"),
        maps.get("disp"),
        mp.outputs["Vector"],
        normal_strength=0.78,
        bump_strength=0.32,
        bump_distance=0.012,
        bevel_radius=0.010,
        tier=tier,
        loc=(340, -340),
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])

    return mat


def build_architectural_glass_material(name: str = "arch_glass:clear-glass", tint=(0.86, 0.91, 0.93)) -> bpy.types.Material:
    """Physical single-pane architectural Fresnel glass: clear view into recessed rooms, crisp grazing reflections."""
    mat, nt, bsdf, out = _new_material(name)
    nt.nodes.remove(bsdf)

    # Slight imperfect architectural pane warp (real window glass subtly distorts sky reflections!)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-720, -260)
    n_warp = nt.nodes.new("ShaderNodeTexNoise")
    n_warp.inputs["Scale"].default_value = 0.85
    n_warp.inputs["Detail"].default_value = 2.0
    n_warp.location = (-460, -260)
    nt.links.new(geo.outputs["Position"], n_warp.inputs["Vector"])
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.016
    bmp.inputs["Distance"].default_value = 0.004
    bmp.location = (-200, -260)
    nt.links.new(n_warp.outputs["Fac"], bmp.inputs["Height"])

    # Physical thin-pane Fresnel: ~5% reflection head-on (shows interior curtains/blinds!), ~55% at grazing angle!
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.14
    lw.location = (-160, 260)
    nt.links.new(bmp.outputs["Normal"], lw.inputs["Normal"])

    fresnel_fac = _map_range(nt, 0.0, 1.0, 0.05, 0.56, clamp=True, loc=(120, 260))
    nt.links.new(lw.outputs["Fresnel"], fresnel_fac.inputs["Value"])

    # Slightly tinted clear transmission (thin single sheet -> ZERO solid-glass refraction distortion/mirror!)
    trans_pane = nt.nodes.new("ShaderNodeBsdfTransparent")
    trans_pane.inputs["Color"].default_value = (tint[0] * 0.88, tint[1] * 0.90, tint[2] * 0.92, 1.0)
    trans_pane.location = (120, 40)

    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Color"].default_value = (0.94, 0.96, 0.98, 1.0)
    gloss.inputs["Roughness"].default_value = 0.045
    gloss.location = (120, -140)
    nt.links.new(bmp.outputs["Normal"], gloss.inputs["Normal"])

    glass_mix = nt.nodes.new("ShaderNodeMixShader")
    glass_mix.location = (520, 60)
    nt.links.new(fresnel_fac.outputs["Result"], glass_mix.inputs["Fac"])
    nt.links.new(trans_pane.outputs["BSDF"], glass_mix.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], glass_mix.inputs[2])

    # Admit sunlight in shadow rays so interior rooms behind glass catch natural bounce
    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (640, 320)
    trans_sh = nt.nodes.new("ShaderNodeBsdfTransparent")
    trans_sh.inputs["Color"].default_value = (0.86, 0.89, 0.91, 1.0)
    trans_sh.location = (640, -140)
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (1000, 80)
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
    nt.links.new(glass_mix.outputs["Shader"], mix_sh.inputs[1])
    nt.links.new(trans_sh.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_flat_calibrated_material(
    name: str,
    rgb: Tuple[float, float, float],
    roughness: float = 0.78,
    metallic: float = 0.0,
    bump_scale: float = 12.0,
    bump_strength: float = 0.08,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if bump_strength > 0.0:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        geo.location = (-560, -260)
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = bump_scale
        n.inputs["Detail"].default_value = 4.0
        n.location = (-320, -260)
        nt.links.new(geo.outputs["Position"], n.inputs["Vector"])
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = bump_strength
        bmp.inputs["Distance"].default_value = 0.004
        bmp.location = (-80, -260)
        nt.links.new(n.outputs["Fac"], bmp.inputs["Height"])
        nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_storefront_interior_material(
    name: str = "arch_storefront_interior",
    wall_rgb: Tuple[float, float, float] = (0.28, 0.24, 0.19),
    glow_rgb: Tuple[float, float, float] = (0.95, 0.78, 0.52),
    glow_strength: float = 0.16,
) -> bpy.types.Material:
    """Shared SF commercial storefront interior backing shader (warm interior depth, never pitch-black holes)."""
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Base Color"].default_value = (*wall_rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.86
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*glow_rgb, 1.0)
        bsdf.inputs["Emission Strength"].default_value = glow_strength
    return mat


def sidewalk_finish(name, allow_4k, grid):
    return build_concrete_sidewalk_material(name, allow_4k=allow_4k, slab_size_m=0.914,
        tint=(0.91, 0.94, 0.98), extra_grime=0.09, grid_rot_z=grid)


def build_all_street_materials(
    near_surface_tags: Optional[set] = None,
    split_curb_ramp: bool = True,
    sidewalk_grid_rot_z: float = 0.0,
) -> Dict[str, bpy.types.Material]:
    """Build Stage 2 PBR materials for EVERY surface tag in @builder's Stage 1 `street.glb`.

    `near_surface_tags`: set of surface tags whose geometry passes within <= 2.0 m of
    the camera eye (only those get 4K; all other tags strictly stay 2K!).
    `split_curb_ramp`: True when Stage 1 emits separate `mat_curb_ramp` (concrete slope) +
    `mat_curb_ramp_tactile` (yellow ADA domes); False for single-material Rust `street.glb`
    where `mat_curb_ramp` carries the tactile warning domes directly.
    """
    if near_surface_tags is None:
        # Default near-eye ground tags for pedestrian 1.6 m walk over sidewalk -> curb -> crosswalk
        near_surface_tags = {
            "mat_sidewalk",
            "mat_curb_top",
            "mat_curb_top_red",
            "mat_curb_face",
            "mat_curb_face_red",
            "mat_curb_ramp",
            "mat_curb_ramp_tactile",
            "mat_gutter",
            "mat_asphalt",
            "mat_junction_pad",
            "mat_marking_crosswalk",
            "mat_marking_white",
            "mat_marking_yellow",
            "mat_driveway_apron",
            "mat_rail",
        }

    def is4k(tag: str) -> bool:
        return tag in near_surface_tags

    mats: Dict[str, bpy.types.Material] = {}
    mats["mat_asphalt"] = build_asphalt_material("mat_asphalt", allow_4k=is4k("mat_asphalt"), is_junction=False)
    mats["mat_junction_pad"] = build_asphalt_material("mat_junction_pad", allow_4k=is4k("mat_junction_pad"), is_junction=True)
    mats["mat_parking_lot"] = build_parking_lot_material("mat_parking_lot", allow_4k=is4k("mat_parking_lot"))

    mats["mat_gutter"] = build_concrete_sidewalk_material(
        "mat_gutter", allow_4k=is4k("mat_gutter"), slab_size_m=1.50, tint=(0.44, 0.45, 0.47), extra_grime=0.80, grid_rot_z=sidewalk_grid_rot_z
    )
    mats["mat_sidewalk"] = sidewalk_finish("mat_sidewalk", is4k("mat_sidewalk"), sidewalk_grid_rot_z)
    mats["mat_driveway_apron"] = build_driveway_apron_material(
        "mat_driveway_apron", allow_4k=is4k("mat_driveway_apron")
    )
    mats["mat_plaza"] = build_concrete_sidewalk_material(
        "mat_plaza", allow_4k=is4k("mat_plaza"), slab_size_m=0.80, tint=(0.89, 0.92, 0.96), extra_grime=0.12, grid_rot_z=sidewalk_grid_rot_z
    )
    mats["mat_median"] = build_concrete_sidewalk_material(
        "mat_median", allow_4k=is4k("mat_median"), slab_size_m=1.20, tint=(0.82, 0.84, 0.88), extra_grime=0.25, bevel_radius=0.012, grid_rot_z=sidewalk_grid_rot_z
    )

    mats["mat_curb_face"] = build_curb_material("mat_curb_face", painted_red=False, allow_4k=is4k("mat_curb_face"), is_face=True)
    mats["mat_curb_top"] = build_curb_material("mat_curb_top", painted_red=False, allow_4k=is4k("mat_curb_top"), is_face=False)
    mats["mat_curb_face_red"] = build_curb_material("mat_curb_face_red", painted_red=True, allow_4k=is4k("mat_curb_face_red"), is_face=True)
    mats["mat_curb_top_red"] = build_curb_material("mat_curb_top_red", painted_red=True, allow_4k=is4k("mat_curb_top_red"), is_face=False)
    if split_curb_ramp:
        mats["mat_curb_ramp"] = build_concrete_sidewalk_material(
            "mat_curb_ramp", allow_4k=is4k("mat_curb_ramp"), slab_size_m=0.914, tint=(0.90, 0.93, 0.97), extra_grime=0.12, bevel_radius=0.0, grid_rot_z=sidewalk_grid_rot_z
        )
        mats["mat_curb_ramp_tactile"] = build_curb_ramp_material("mat_curb_ramp_tactile", allow_4k=is4k("mat_curb_ramp_tactile"))
    else:
        mats["mat_curb_ramp"] = build_curb_ramp_material("mat_curb_ramp", allow_4k=is4k("mat_curb_ramp"))
        mats["mat_curb_ramp_tactile"] = mats["mat_curb_ramp"]
    mats["mat_lot_ground"] = build_ground_organic_material("mat_lot_ground", mode="sf_lot_ground")

    # Markings: visibly tire-worn SF thermoplastic + rich authentic SFMTA olive-emerald bike lane (cal_02!)
    mats["mat_marking_crosswalk"] = build_marking_material(
        "mat_marking_crosswalk", paint_rgb=(0.64, 0.64, 0.62), wear_intensity=0.54, allow_4k=is4k("mat_marking_crosswalk")
    )
    mats["mat_marking_white"] = build_marking_material(
        "mat_marking_white", paint_rgb=(0.62, 0.62, 0.60), wear_intensity=0.46, allow_4k=is4k("mat_marking_white")
    )
    mats["mat_marking_yellow"] = build_marking_material(
        "mat_marking_yellow", paint_rgb=(0.68, 0.36, 0.012), wear_intensity=0.48, allow_4k=is4k("mat_marking_yellow")
    )
    mats["mat_bike_lane"] = build_marking_material(
        "mat_bike_lane", paint_rgb=(0.026, 0.162, 0.036), wear_intensity=0.46, allow_4k=is4k("mat_bike_lane")
    )

    mats["mat_verge"] = build_ground_organic_material("mat_verge", mode="verge")
    mats["mat_grass"] = build_ground_organic_material("mat_grass", mode="grass")
    mats["mat_terrain_skirt"] = build_ground_organic_material("mat_terrain_skirt", mode="terrain_skirt")
    mats["mat_retaining_wall"] = build_retaining_wall_material("mat_retaining_wall")
    mats["mat_handrail"] = build_metal_material("mat_handrail", base_rgb=(0.20, 0.22, 0.23), metallic=0.82, rough_range=(0.30, 0.50))
    mats["mat_rail"] = build_rail_material("mat_rail", allow_4k=is4k("mat_rail"))

    return mats

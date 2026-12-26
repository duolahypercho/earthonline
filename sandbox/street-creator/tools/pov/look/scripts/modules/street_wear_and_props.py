"""Stage 2 weathered SF street furniture, aged street signs, storm grates & micro-detritus module.

Drop-in importable Blender 5.3 module owned by @detritus for @props (`props_and_dressing.py`),
@look, and @integrator.

Design & Asset-First Guarantees:
- 0% GPU ONLY (pure CPU Blender scene/material/placement construction & auditing).
- NEVER edits untouched `street.glb` geometry; reads BVHs only.
- Reuses verified repo-shipped real 3D GLB assets (`street-props`, `street-signs`,
  `signal-poles`) for every hydrant, Recology cart cluster, Bigbelly/waste bin, parking meter,
  traffic controller cabinet (`cabinet-v1.glb` + `pullBox-v1.glb`), utility box, bollard,
  bus-stop flag, sign post, backing channel, and sign plate — ZERO primitive substitutes for
  existing real assets!
- Uses lean smooth-shaded, UV0-unwrapped procedural civil/micro geometry ONLY where no GLB
  exists:
  1. Recessed 3D SF DPW cast-iron gutter catch-basin storm-drain grates (`Grate002` CC0 1K)
  2. Restrained urban micro-detritus (`< 15` tiny instanced gutter paper/cup/twig scraps per
     120 m patch — zero logos, zero trash-dump exaggeration)
- 100% of external textures/models referenced are already logged in `look/PROVENANCE.md`
  (CC0 / Apache-2.0 / Public Domain; ZERO commercial logos, ZERO Google imagery).
- Strict `<= 2K` texture cap enforced & re-packed on every prop/sign image.
- Matte PBR calibration verified programmatically:
  - Bins & painted-metal furniture: dielectric `Metallic = 0.0`, matte roughness `0.58–0.84`
    (`0.62–0.82` on Recology HDPE / trash bins, strictly `>= 0.55` everywhere).
  - Oxidized metal sign poles/posts: matte oxidized roughness `0.45–0.68`.
  - Aged SF street signs: subtle sun-fading, perimeter edge scratches, galvanized steel
    backing spangle + bolt crevice patina, faint lower-corner sticker/tape residue (100%
    legible!), and restrained Type III retroreflective-style face sheen.

Public API for `@props`:
- `apply_aged_sign_materials(target, *, is_pole=None, allow_sticker_residue=True, retro_sheen=0.12, wear_seed=0) -> dict`
- `apply_matte_recology_bin_materials(target) -> dict`
- `apply_weathered_hydrant_materials(target, *, variant="yellow_white_top") -> dict`
- `apply_weathered_furniture_materials(target, *, kind="generic") -> dict`
- `apply_weathered_manhole_materials(target) -> dict`
- `create_weathered_manhole_prototype(proto_root, key, acg_id="ManholeCover001", radius_m=0.36) -> Optional[bpy.types.Collection]`
- `create_storm_drain_grate_prototype(proto_root, name="proto_sf_storm_drain_grate") -> bpy.types.Collection`
- `place_aged_sf_signs(scene, target_col, sign_props, street_objs, walk_xy, *, lib=None, bvhs=None, occupied_xy=None, bldg_rings=None, add_backing_channels=True, add_bolt_heads=True) -> dict`
- `spawn_micro_detritus(scene, target_col, street_objs, walk_xy, *, lib=None, bvhs=None, bin_locations=None, max_pieces=12, seed_tag="sf") -> dict`
- `dress_street_furniture(scene, target_col, props_json, street_objs, walk_xy, *, buildings_json=None, geometry_2d=None, lib=None, bvhs=None, occupied_xy=None, include_detritus=True, max_detritus=12) -> dict`
- `audit_street_wear_and_props(target_col, street_objs, walk_xy, *, placed_records=None, bvhs=None, max_detritus=14) -> dict`
"""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

_LOOK_SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(_LOOK_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_LOOK_SCRIPTS_DIR))

import asset_catalog as cat
import pbr_materials as pbr


MAX_DETRITUS_HARD_CAP = 14  # Strictly < 15 tiny instanced scraps per 120 m patch


# ---------------------------------------------------------------------------
# DETERMINISTIC HASHING, 2K CAP & GEOMETRY/BVH HELPERS
# ---------------------------------------------------------------------------

def _h(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


def _cap_image_to_2k(img: Optional[bpy.types.Image]) -> bool:
    """In-place cap any prop/sign image > 2048 px down to <= 2048 px and re-pack for .blend persistence."""
    if img is None:
        return False
    w, h = int(img.size[0]), int(img.size[1])
    mx = max(w, h)
    if mx <= 2048 or w == 0 or h == 0:
        img["look_tier"] = "2k"
        return False
    scale = 2048.0 / float(mx)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    img.scale(nw, nh)
    if img.packed_file is not None:
        img.pack()
    img["look_tier"] = "2k"
    return True


def _cap_material_images_2k(mat: bpy.types.Material) -> int:
    if mat is None or not mat.node_tree:
        return 0
    capped = 0
    for node in mat.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image is not None:
            if _cap_image_to_2k(node.image):
                capped += 1
    return capped


def _safe_load_image(path: Optional[Path], colorspace: str = "sRGB", tag_tier: str = "2k") -> Optional[bpy.types.Image]:
    """Scene-reset-safe image loader (avoids stale StructRNA handles across multi-scene CPU tests)."""
    if path is None or not Path(path).is_file():
        return None
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    _cap_image_to_2k(img)
    img["look_tier"] = tag_tier
    img["look_source_path"] = str(path)
    return img


def _safe_tex_image(nt, path: Optional[Path], colorspace: str, vec_out, tier: str = "2k", loc=(0, 0)):
    img = _safe_load_image(path, colorspace, tag_tier=tier)
    if img is None:
        return None
    node = nt.nodes.new("ShaderNodeTexImage")
    node.image = img
    node.location = loc
    if vec_out is not None:
        nt.links.new(vec_out, node.inputs["Vector"])
    return node


def _safe_wire_normal_and_bump(
    nt,
    nor_path: Optional[Path],
    disp_path: Optional[Path],
    vec_out,
    normal_strength: float = 0.65,
    bump_strength: float = 0.32,
    bump_distance: float = 0.005,
    extra_height_out=None,
    extra_bump_strength: float = 0.18,
    extra_bump_distance: float = 0.003,
    tier: str = "2k",
    loc=(240, -340),
):
    cur_norm = None
    if nor_path is not None:
        ntex = _safe_tex_image(nt, nor_path, "Non-Color", vec_out, tier=tier, loc=(loc[0] - 420, loc[1]))
        if ntex is not None:
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.space = "TANGENT"
            nmap.inputs["Strength"].default_value = normal_strength
            nmap.location = (loc[0] - 160, loc[1])
            nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
            cur_norm = nmap.outputs["Normal"]
    if disp_path is not None:
        dtex = _safe_tex_image(nt, disp_path, "Non-Color", vec_out, tier=tier, loc=(loc[0] - 420, loc[1] - 260))
        if dtex is not None:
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
    return cur_norm


def _build_bvh(
    street_objs: Sequence[bpy.types.Object],
    name_substrs: Optional[Tuple[str, ...]] = None,
) -> Optional[BVHTree]:
    verts: List[Vector] = []
    polys: List[Tuple[int, ...]] = []
    for obj in street_objs:
        if obj.type != "MESH" or not obj.data:
            continue
        if name_substrs is not None and not any(s in obj.name.lower() for s in name_substrs):
            continue
        mw = obj.matrix_world
        mesh = obj.data
        off = len(verts)
        for v in mesh.vertices:
            verts.append(mw @ v.co)
        for poly in mesh.polygons:
            if len(poly.vertices) >= 3:
                polys.append(tuple(off + vi for vi in poly.vertices))
    if not polys:
        return None
    return BVHTree.FromPolygons(verts, polys)


def build_street_bvhs(street_objs: Sequence[bpy.types.Object]) -> Dict[str, Optional[BVHTree]]:
    """Build all read-only spatial BVHs needed for zero-intrusion street furniture placement & audits."""
    return {
        "all": _build_bvh(street_objs),
        "sidewalk": _build_bvh(street_objs, ("sidewalk",)),
        "asphalt": _build_bvh(street_objs, ("asphalt", "junction_pad")),
        "gutter": _build_bvh(street_objs, ("gutter",)),
        "curb_face": _build_bvh(street_objs, ("curb_face",)),
        "curb_top": _build_bvh(street_objs, ("curb_top",)),
        "red_curb": _build_bvh(street_objs, ("curb_top_red", "curb_face_red")),
        "ramp": _build_bvh(street_objs, ("curb_ramp",)),
        "driveway": _build_bvh(street_objs, ("driveway_apron",)),
        "crosswalk": _build_bvh(street_objs, ("crosswalk",)),
        "bike_lane": _build_bvh(street_objs, ("bike_lane",)),
    }


def _ensure_bvhs(
    street_objs: Sequence[bpy.types.Object],
    bvhs: Optional[Dict[str, Optional[BVHTree]]] = None,
) -> Dict[str, Optional[BVHTree]]:
    if bvhs is None:
        return build_street_bvhs(street_objs)
    out = dict(bvhs)
    defaults = (
        ("all", None),
        ("sidewalk", ("sidewalk",)),
        ("asphalt", ("asphalt", "junction_pad")),
        ("gutter", ("gutter",)),
        ("curb_face", ("curb_face",)),
        ("curb_top", ("curb_top",)),
        ("red_curb", ("curb_top_red", "curb_face_red")),
        ("ramp", ("curb_ramp",)),
        ("driveway", ("driveway_apron",)),
        ("crosswalk", ("crosswalk",)),
        ("bike_lane", ("bike_lane",)),
    )
    for k, sub in defaults:
        if k not in out:
            out[k] = _build_bvh(street_objs, sub)
    return out


def _raycast_down(
    bvh: Optional[BVHTree],
    x: float,
    y: float,
    z_hint: float,
    search_up: float = 5.0,
) -> Tuple[Optional[Vector], Optional[Vector]]:
    if bvh is None:
        return None, None
    origin = Vector((x, y, z_hint + search_up))
    loc, norm, _, _ = bvh.ray_cast(origin, Vector((0.0, 0.0, -1.0)), search_up * 2.5)
    if loc is not None and norm is not None:
        if norm.z < 0.0:
            norm = -norm
        return loc, norm
    return None, None


def _near_bvh_xy(
    bvh: Optional[BVHTree],
    x: float,
    y: float,
    z: float,
    radius_xy: float,
    max_dz: float = 4.0,
) -> bool:
    if bvh is None:
        return False
    loc, _, _, _ = bvh.find_nearest(Vector((x, y, z)), max(radius_xy + 1.5, max_dz))
    if loc is None:
        return False
    return math.hypot(loc.x - x, loc.y - y) <= radius_xy and abs(loc.z - z) <= max_dz


def _dist_bvh_xy(
    bvh: Optional[BVHTree],
    x: float,
    y: float,
    z: float,
    search_r: float = 6.0,
) -> float:
    if bvh is None:
        return 999.0
    loc, _, _, _ = bvh.find_nearest(Vector((x, y, z)), search_r)
    if loc is None:
        return 999.0
    return math.hypot(loc.x - x, loc.y - y)


def _nearest_bvh_pt(
    bvh: Optional[BVHTree],
    x: float,
    y: float,
    z: float,
    search_r: float = 6.0,
) -> Tuple[Optional[Vector], Optional[Vector]]:
    if bvh is None:
        return None, None
    loc, nrm, _, _ = bvh.find_nearest(Vector((x, y, z)), search_r)
    return loc, nrm


def _min_dist_to_walk(xy: Tuple[float, float], walk_xy: Sequence[Tuple[float, float]]) -> float:
    if not walk_xy:
        return 999.0
    x, y = xy
    step = 3 if len(walk_xy) > 120 else 1
    return min(math.hypot(x - wx, y - wy) for wx, wy in walk_xy[::step])


def _point_in_poly_2d(px: float, py: float, ring: Sequence[Tuple[float, float]]) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _extract_bldg_rings(
    buildings_json: Optional[dict],
) -> List[Tuple[float, float, float, float, float, List[Tuple[float, float]]]]:
    rings: List[Tuple[float, float, float, float, float, List[Tuple[float, float]]]] = []
    if not buildings_json:
        return rings
    for b in buildings_json.get("buildings") or []:
        pts = b.get("footprint_xy") or []
        if len(pts) >= 3:
            ring = [(float(p[0]), float(p[1])) for p in pts]
            xs = [p[0] for p in ring]
            ys = [p[1] for p in ring]
            zb = float(b.get("ground_z_m") or b.get("base_z_m") or 0.0)
            hb = float(b.get("height_m") or 12.0)
            rings.append((min(xs), max(xs), min(ys), max(ys), zb + hb, ring))
    return rings


def _dist_point_to_bldg_rings(
    px: float,
    py: float,
    bldg_rings: Sequence[Tuple[float, float, float, float, float, List[Tuple[float, float]]]],
) -> float:
    best = 999.0
    for minx, maxx, miny, maxy, _ztop, ring in bldg_rings:
        if px < minx - best or px > maxx + best or py < miny - best or py > maxy + best:
            continue
        if minx <= px <= maxx and miny <= py <= maxy and _point_in_poly_2d(px, py, ring):
            return 0.0
        n = len(ring)
        for i in range(n):
            x0, y0 = ring[i]
            x1, y1 = ring[(i + 1) % n]
            dx, dy = x1 - x0, y1 - y0
            l2 = dx * dx + dy * dy
            if l2 < 1e-8:
                d = math.hypot(px - x0, py - y0)
            else:
                t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
                d = math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))
            if d < best:
                best = d
    return best


def _slope_aligned_euler(normal: Optional[Vector], yaw: float) -> Euler:
    """Align local +Z to `normal` while preserving horizontal `yaw` (local +X along yaw)."""
    up = normal.normalized() if (normal is not None and normal.length > 0.1) else Vector((0.0, 0.0, 1.0))
    fwd_h = Vector((math.cos(yaw), math.sin(yaw), 0.0))
    y_ax = up.cross(fwd_h)
    if y_ax.length < 1e-4:
        y_ax = Vector((0.0, 1.0, 0.0))
    else:
        y_ax.normalize()
    x_ax = y_ax.cross(up).normalized()
    return Matrix((x_ax, y_ax, up)).transposed().to_euler("XYZ")


def _bay_long_dir_xy(bay: dict) -> Vector:
    """Exact world-XY unit long-axis direction of a parking bay (handles Rust `polygon_xy` / `yaw_rad`)."""
    poly = bay.get("polygon_xy") or []
    if len(poly) >= 4:
        e01 = Vector((float(poly[1][0]) - float(poly[0][0]), float(poly[1][1]) - float(poly[0][1]), 0.0))
        e12 = Vector((float(poly[2][0]) - float(poly[1][0]), float(poly[2][1]) - float(poly[1][1]), 0.0))
        long_e = e01 if e01.length >= e12.length else e12
        if long_e.length > 0.5:
            return long_e.normalized()
    yaw = float(bay.get("yaw_rad", 0.0))
    ang = -math.pi * 0.5 - yaw
    return Vector((math.cos(ang), math.sin(ang), 0.0))


def _ensure_proto_root(scene: bpy.types.Scene, lib: Any = None) -> bpy.types.Collection:
    if lib is not None and getattr(lib, "proto_root", None) is not None:
        return lib.proto_root
    existing = bpy.data.collections.get("_STAGE2_PROTOTYPES")
    if existing is not None:
        return existing
    col = bpy.data.collections.new("_STAGE2_PROTOTYPES")
    scene.collection.children.link(col)

    def _find_lc(lc, name):
        if lc.collection.name == name:
            return lc
        for c in lc.children:
            r = _find_lc(c, name)
            if r is not None:
                return r
        return None

    vlc = _find_lc(scene.view_layers[0].layer_collection, col.name)
    if vlc is not None:
        vlc.exclude = True
    return col


def _spawn_collection_instance(
    name: str,
    proto_col: bpy.types.Collection,
    target_col: bpy.types.Collection,
    location: Vector,
    rotation_euler: Euler = Euler((0.0, 0.0, 0.0)),
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    lib: Any = None,
) -> bpy.types.Object:
    if lib is not None and hasattr(lib, "spawn_instance"):
        return lib.spawn_instance(name, proto_col, target_col, location, rotation_euler, scale)
    inst = bpy.data.objects.new(name, None)
    inst.instance_type = "COLLECTION"
    inst.instance_collection = proto_col
    inst.location = location
    inst.rotation_euler = rotation_euler
    inst.scale = scale
    target_col.objects.link(inst)
    return inst


def _load_glb_proto_standalone(
    scene: bpy.types.Scene,
    key: str,
    glb_path: Path,
    *,
    lib: Any = None,
    recenter_min_z: bool = True,
) -> Optional[Tuple[bpy.types.Collection, float, Vector]]:
    """Load a GLB prototype ONCE into `_STAGE2_PROTOTYPES` (works with or without `@props`'s `PrototypeLibrary`)."""
    proto_name = f"proto_{key}"
    if lib is not None and hasattr(lib, "cache") and key in lib.cache:
        return lib.cache[key]
    existing_col = bpy.data.collections.get(proto_name)
    if existing_col is not None and len(existing_col.objects) > 0:
        min_v, max_v = _collection_bounds(existing_col)
        return (existing_col, 0.0, max_v - min_v)
    if not glb_path.is_file():
        return None

    proto_root = _ensure_proto_root(scene, lib)
    col = bpy.data.collections.new(proto_name)
    proto_root.children.link(col)

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    imported = [o for o in bpy.data.objects if o not in before]

    for o in imported:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
        if o.type == "MESH" and o.data:
            # Preserve authored custom glTF smooth normals; smooth any flat-only meshes without custom normals
            if not o.data.has_custom_normals and len(o.data.polygons) > 0:
                o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
            # Ensure finite UVMap exists
            if len(o.data.uv_layers) == 0:
                _assign_box_uv(o.data)
            for s in o.material_slots:
                if s.material is not None:
                    capped = _cap_material_images_2k(s.material)
                    if lib is not None and hasattr(lib, "prop_images_capped"):
                        lib.prop_images_capped += capped

    bpy.context.view_layer.update()
    min_v, max_v = _collection_bounds(col)
    min_z = float(min_v.z) if min_v.z < 1e8 else 0.0
    size = (max_v - min_v) if min_v.z < 1e8 else Vector((1.0, 1.0, 1.0))

    if recenter_min_z and abs(min_z) > 1e-4:
        for o in imported:
            if o.parent is None:
                o.location.z -= min_z
        bpy.context.view_layer.update()

    entry = (col, min_z, size)
    if lib is not None and hasattr(lib, "cache"):
        lib.cache[key] = entry
    return entry


def _collection_bounds(col: bpy.types.Collection) -> Tuple[Vector, Vector]:
    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))
    for o in col.objects:
        if o.type != "MESH" or not o.data:
            continue
        for c in o.bound_box:
            wc = o.matrix_world @ Vector(c)
            min_v.x = min(min_v.x, wc.x)
            min_v.y = min(min_v.y, wc.y)
            min_v.z = min(min_v.z, wc.z)
            max_v.x = max(max_v.x, wc.x)
            max_v.y = max(max_v.y, wc.y)
            max_v.z = max(max_v.z, wc.z)
    if min_v.x > 1e8:
        return Vector((0.0, 0.0, 0.0)), Vector((0.1, 0.1, 0.1))
    return min_v, max_v


def _assign_box_uv(mesh: bpy.types.Mesh) -> None:
    uv_layer = mesh.uv_layers.new(name="UVMap")
    uv_layer.active = True
    uv_layer.active_render = True
    for poly in mesh.polygons:
        n = poly.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            if az >= ax and az >= ay:
                uv_layer.data[li].uv = (co.x, co.y)
            elif ax >= ay:
                uv_layer.data[li].uv = (co.y, co.z)
            else:
                uv_layer.data[li].uv = (co.x, co.z)


def _iter_materials_from_target(
    target: Union[
        bpy.types.Object,
        bpy.types.Collection,
        bpy.types.Material,
        Iterable[Union[bpy.types.Object, bpy.types.Collection, bpy.types.Material]],
    ]
) -> List[Tuple[Optional[bpy.types.Object], bpy.types.Material]]:
    """Normalize object / collection / material / iterable into unique `(obj_or_None, mat)` pairs."""
    items: List[Any] = []
    if isinstance(target, (bpy.types.Object, bpy.types.Collection, bpy.types.Material)):
        items = [target]
    elif target is not None:
        items = list(target)

    out: List[Tuple[Optional[bpy.types.Object], bpy.types.Material]] = []
    seen = set()

    def _collect_obj(o: bpy.types.Object):
        if o.type == "MESH" and o.data:
            for s in o.material_slots:
                if s.material is not None and s.material.name not in seen:
                    seen.add(s.material.name)
                    out.append((o, s.material))
        elif o.instance_type == "COLLECTION" and o.instance_collection is not None:
            for co in o.instance_collection.objects:
                _collect_obj(co)

    for it in items:
        if isinstance(it, bpy.types.Material):
            if it.name not in seen:
                seen.add(it.name)
                out.append((None, it))
        elif isinstance(it, bpy.types.Object):
            _collect_obj(it)
        elif isinstance(it, bpy.types.Collection):
            for co in it.objects:
                _collect_obj(co)
    return out


def _get_principled_bsdf(mat: bpy.types.Material) -> Optional[bpy.types.Node]:
    if mat is None or not mat.node_tree:
        return None
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        return bsdf
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            return n
    return None


def _socket_or_const(nt: bpy.types.NodeTree, inp: bpy.types.NodeSocket):
    if inp.is_linked:
        return inp.links[0].from_socket
    return None


def _unlink_input(nt: bpy.types.NodeTree, inp: bpy.types.NodeSocket) -> None:
    for lk in list(inp.links):
        nt.links.remove(lk)


# ---------------------------------------------------------------------------
# 1. AGED / WEATHERED SF STREET SIGNS & OXIDIZED METAL POLES
# ---------------------------------------------------------------------------

def _is_pole_object_or_mat(obj: Optional[bpy.types.Object], mat: bpy.types.Material) -> bool:
    names = []
    if obj is not None:
        names.append(obj.name.lower())
    if mat is not None:
        names.append(mat.name.lower())
    joined = " ".join(names)
    if any(k in joined for k in ("signpost", "sign_post", "signpole", "sign_pole", "bracket", "channel", "mast", "pedestal", "pipe")):
        return True
    if "sign" in joined and any(k in joined for k in ("rusty", "battered", "plate", "stop", "parking", "speed", "way", "enter", "school", "turn")):
        return False
    return False


def _calibrate_oxidized_sign_pole_material(
    mat: bpy.types.Material,
    *,
    painted: bool = False,
    wear_seed: int = 0,
) -> Dict[str, Any]:
    """Matte oxidized galvanized or painted metal sign pole/post/bracket (`roughness 0.45–0.68`)."""
    images_capped = _cap_material_images_2k(mat)
    bsdf = _get_principled_bsdf(mat)
    if bsdf is None:
        return {"images_capped": images_capped, "modified": False}
    if mat.get("_sf_oxidized_pole_v2"):
        return {"images_capped": images_capped, "modified": False}
    mat["_sf_oxidized_pole_v2"] = True

    nt = mat.node_tree
    bc_sock = _socket_or_const(nt, bsdf.inputs["Base Color"])
    r_sock = _socket_or_const(nt, bsdf.inputs["Roughness"])
    m_sock = _socket_or_const(nt, bsdf.inputs["Metallic"])
    n_sock = _socket_or_const(nt, bsdf.inputs["Normal"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1320, -260)

    # Galvanized zinc spangle Voronoi + fine oxidation patina noise
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "F1"
    vor.inputs["Scale"].default_value = 46.0
    vor.location = (-1040, -140)
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])

    n_ox = nt.nodes.new("ShaderNodeTexNoise")
    n_ox.inputs["Scale"].default_value = 9.5 + (wear_seed % 5) * 0.7
    n_ox.inputs["Detail"].default_value = 7.0
    n_ox.inputs["Roughness"].default_value = 0.68
    n_ox.location = (-1040, -380)
    nt.links.new(tc.outputs["Object"], n_ox.inputs["Vector"])

    # Lower-pole pavement-splash grime (Object Z = 0..0.52 m)
    sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_z.location = (-1040, -600)
    nt.links.new(tc.outputs["Object"], sep_z.inputs["Vector"])
    splash_z = pbr._map_range(nt, 0.02, 0.52, 0.42, 0.0, clamp=True, loc=(-760, -600))
    nt.links.new(sep_z.outputs["Z"], splash_z.inputs["Value"])
    splash_m = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-520, -560))
    nt.links.new(splash_z.outputs["Result"], splash_m.inputs[0])
    nt.links.new(n_ox.outputs["Fac"], splash_m.inputs[1])

    # Albedo: subtle oxidized galvanized tone + spangle + lower-pole road-dust splash
    spangle_tint = pbr._map_range(nt, 0.0, 1.0, 0.86, 1.06, clamp=True, loc=(-760, -140))
    nt.links.new(vor.outputs["Color"], spangle_tint.inputs["Value"])

    if bc_sock is not None:
        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Saturation"].default_value = 0.72
        hsv.inputs["Value"].default_value = 0.80
        hsv.location = (-680, 220)
        nt.links.new(bc_sock, hsv.inputs["Color"])
        base_col_sock = hsv.outputs["Color"]
    else:
        col_mix = pbr._mix_rgba(nt, "MIX", 0.5, loc=(-680, 220))
        col_mix.inputs["A"].default_value = (0.26, 0.27, 0.28, 1.0)
        col_mix.inputs["B"].default_value = (0.36, 0.37, 0.38, 1.0)
        nt.links.new(n_ox.outputs["Fac"], col_mix.inputs["Factor"])
        base_col_sock = col_mix.outputs["Result"]

    mul_sp = pbr._mix_rgba(nt, "MULTIPLY", 0.55, loc=(-420, 220))
    nt.links.new(base_col_sock, mul_sp.inputs["A"])
    nt.links.new(spangle_tint.outputs["Result"], mul_sp.inputs["B"])

    mix_grime = pbr._mix_rgba(nt, "MIX", 0.0, loc=(-160, 220))
    nt.links.new(splash_m.outputs["Value"], mix_grime.inputs["Factor"])
    nt.links.new(mul_sp.outputs["Result"], mix_grime.inputs["A"])
    mix_grime.inputs["B"].default_value = (0.11, 0.105, 0.095, 1.0)

    ao_col = pbr._add_ao_darken(nt, mix_grime.outputs["Result"], distance=0.22, darken_mult=0.58, loc=(80, 220))
    _unlink_input(nt, bsdf.inputs["Base Color"])
    nt.links.new(ao_col, bsdf.inputs["Base Color"])

    # Metallic: bare oxidized galvanized steel (0.68..0.84, drops where pavement grime covers base)
    _unlink_input(nt, bsdf.inputs["Metallic"])
    if painted:
        bsdf.inputs["Metallic"].default_value = 0.0
    else:
        inv_grime = pbr._map_range(nt, 0.0, 0.45, 0.78, 0.12, clamp=True, loc=(-240, 20))
        nt.links.new(splash_m.outputs["Value"], inv_grime.inputs["Value"])
        if m_sock is not None:
            m_clean = pbr._map_range(nt, 0.0, 1.0, 0.58, 0.84, clamp=True, loc=(-460, 20))
            nt.links.new(m_sock, m_clean.inputs["Value"])
            m_fin = pbr._math(nt, "MINIMUM", clamp=True, loc=(-20, 20))
            nt.links.new(m_clean.outputs["Result"], m_fin.inputs[0])
            nt.links.new(inv_grime.outputs["Result"], m_fin.inputs[1])
            nt.links.new(m_fin.outputs["Value"], bsdf.inputs["Metallic"])
        else:
            nt.links.new(inv_grime.outputs["Result"], bsdf.inputs["Metallic"])

    # Roughness: strictly matte oxidized metal poles (`0.48–0.67` on shaft, `0.58–0.67` if painted — float32-safe <= 0.68!)
    r_lo = 0.58 if painted else 0.48
    r_hi = 0.67
    _unlink_input(nt, bsdf.inputs["Roughness"])
    r_ox = pbr._map_range(nt, 0.15, 0.85, r_lo, r_hi, clamp=True, loc=(-420, -140))
    nt.links.new(n_ox.outputs["Fac"], r_ox.inputs["Value"])
    if r_sock is not None:
        r_src = pbr._map_range(nt, 0.0, 1.0, r_lo, r_hi, clamp=True, loc=(-420, -320))
        nt.links.new(r_sock, r_src.inputs["Value"])
        r_blend = pbr._mix_float(nt, 0.45, 0.56, 0.62, loc=(-140, -180))
        nt.links.new(r_src.outputs["Result"], r_blend.inputs["A"])
        nt.links.new(r_ox.outputs["Result"], r_blend.inputs["B"])
        nt.links.new(r_blend.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        nt.links.new(r_ox.outputs["Result"], bsdf.inputs["Roughness"])

    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.36
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.0

    # Micro-oxidation & spangle bump
    bmp_h = pbr._mix_float(nt, 0.45, 0.0, 1.0, loc=(-240, -400))
    nt.links.new(n_ox.outputs["Fac"], bmp_h.inputs["A"])
    nt.links.new(vor.outputs["Distance"], bmp_h.inputs["B"])
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.16
    bmp.inputs["Distance"].default_value = 0.003
    bmp.location = (120, -320)
    nt.links.new(bmp_h.outputs["Result"], bmp.inputs["Height"])
    if n_sock is not None:
        nt.links.new(n_sock, bmp.inputs["Normal"])
    _unlink_input(nt, bsdf.inputs["Normal"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

    mat["_sf_material_role"] = "painted_metal" if painted else "oxidized_pole"
    mat["_sf_roughness_min"] = r_lo
    mat["_sf_roughness_max"] = r_hi
    return {"images_capped": images_capped, "modified": True, "role": mat["_sf_material_role"]}


def _calibrate_aged_sign_plate_material(
    mat: bpy.types.Material,
    *,
    allow_sticker_residue: bool = True,
    retro_sheen: float = 0.12,
    wear_seed: int = 0,
) -> Dict[str, Any]:
    """Aged/weathered SF street sign plate shader preserving crisp regulatory contrast & 100% legibility.

    Separates printed retroreflective sign face (`UV.y > 0.062`) from the galvanized aluminum/steel
    backing, mounting bolts, bands, and cast saddles (`UV.y <= 0.062` / ORM.B > 0.45):
    - Linear contrast deepening (`Gamma=1.48`) curing faded salmon `STOP` -> authentic weathered MUTCD
      crimson and washed-out `ONE WAY`/`SPEED LIMIT` grey -> crisp dark charcoal lettering
    - Subtle top-biased California sun-aging without bleaching red/black contrast
    - Fine edge scratches strictly along the outer <= 3.8% border exposing bare aluminum
    - Faint weathered peeled-sticker / tape residue strictly in the lower margin corner (~55% of signs)
    - Crisp grazing retroreflective coat (`Sheen=0.0` so zero milky velvet haze veils black/red faces!)
    - True galvanized zinc spangle + oxidized bolt/bracket crevice patina on backing (`roughness 0.48–0.66`)
    """
    images_capped = _cap_material_images_2k(mat)
    bsdf = _get_principled_bsdf(mat)
    if bsdf is None:
        return {"images_capped": images_capped, "modified": False}
    if mat.get("_sf_aged_sign_v3"):
        return {"images_capped": images_capped, "modified": False}
    mat["_sf_aged_sign_v3"] = True

    nt = mat.node_tree
    bc_sock = _socket_or_const(nt, bsdf.inputs["Base Color"])
    r_sock = _socket_or_const(nt, bsdf.inputs["Roughness"])
    m_sock = _socket_or_const(nt, bsdf.inputs["Metallic"])
    n_sock = _socket_or_const(nt, bsdf.inputs["Normal"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1960, -100)
    sep_uv = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_uv.location = (-1720, 120)
    nt.links.new(tc.outputs["UV"], sep_uv.inputs["Vector"])

    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    oinfo.location = (-1960, 420)
    wn = nt.nodes.new("ShaderNodeTexWhiteNoise")
    wn.noise_dimensions = "3D"
    wn.location = (-1720, 420)
    nt.links.new(oinfo.outputs["Location"], wn.inputs["Vector"])

    # 1. Clean front-face vs galvanized-backing/bolts mask (`UV.y > 0.062` & dielectric ORM.B < 0.45)
    uv_face_m = pbr._map_range(nt, 0.058, 0.066, 0.0, 1.0, clamp=True, loc=(-1440, 220))
    nt.links.new(sep_uv.outputs["Y"], uv_face_m.inputs["Value"])
    if m_sock is not None:
        non_met = pbr._map_range(nt, 0.30, 0.55, 1.0, 0.0, clamp=True, loc=(-1440, 20))
        nt.links.new(m_sock, non_met.inputs["Value"])
        face_mask = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-1180, 140))
        nt.links.new(uv_face_m.outputs["Result"], face_mask.inputs[0])
        nt.links.new(non_met.outputs["Result"], face_mask.inputs[1])
        face_sock = face_mask.outputs["Value"]
    else:
        face_sock = uv_face_m.outputs["Result"]

    # 2. Deepen washed-out regulatory sign contrast (Gamma=1.48) + subtle top-biased UV sun-aging
    #    - Faded salmon STOP (0.42, 0.070, 0.051) -> rich weathered MUTCD crimson (0.276, 0.019, 0.012)
    #    - Washed-out grey ONE WAY / SPEED LIMIT black ink (0.045) -> crisp dark charcoal (0.010)
    fade_v = pbr._map_range(nt, 0.15, 1.0, 1.08, 0.98, clamp=True, loc=(-1440, 440))
    nt.links.new(sep_uv.outputs["Y"], fade_v.inputs["Value"])
    inst_val = pbr._map_range(nt, 0.0, 1.0, 0.80, 0.90, clamp=True, loc=(-1440, 620))
    nt.links.new(wn.outputs["Value"], inst_val.inputs["Value"])

    if bc_sock is not None:
        gam = nt.nodes.new("ShaderNodeGamma")
        gam.inputs["Gamma"].default_value = 1.48
        gam.location = (-1320, 520)
        nt.links.new(bc_sock, gam.inputs["Color"])

        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Hue"].default_value = 0.5
        hsv.location = (-1040, 520)
        nt.links.new(fade_v.outputs["Result"], hsv.inputs["Saturation"])
        nt.links.new(inst_val.outputs["Result"], hsv.inputs["Value"])
        nt.links.new(gam.outputs["Color"], hsv.inputs["Color"])
        faded_face = hsv.outputs["Color"]
    else:
        faded_face = None

    # Fine surface weathering dust / oxidation noise
    n_wear = nt.nodes.new("ShaderNodeTexNoise")
    n_wear.inputs["Scale"].default_value = 18.0 + (wear_seed % 7) * 1.1
    n_wear.inputs["Detail"].default_value = 8.0
    n_wear.inputs["Roughness"].default_value = 0.72
    n_wear.location = (-1680, -340)
    nt.links.new(tc.outputs["UV"], n_wear.inputs["Vector"])

    # 3. Perimeter edge scratches (strictly outer <= 3.8% margin so sign legend stays 100% readable!)
    u_inv = pbr._math(nt, "SUBTRACT", a=1.0, clamp=True, loc=(-1440, -180))
    nt.links.new(sep_uv.outputs["X"], u_inv.inputs[1])
    edge_u = pbr._math(nt, "MINIMUM", clamp=True, loc=(-1220, -180))
    nt.links.new(sep_uv.outputs["X"], edge_u.inputs[0])
    nt.links.new(u_inv.outputs["Value"], edge_u.inputs[1])

    v_norm = pbr._map_range(nt, 0.062, 1.0, 0.0, 1.0, clamp=True, loc=(-1440, -360))
    nt.links.new(sep_uv.outputs["Y"], v_norm.inputs["Value"])
    v_inv = pbr._math(nt, "SUBTRACT", a=1.0, clamp=True, loc=(-1220, -360))
    nt.links.new(v_norm.outputs["Result"], v_inv.inputs[1])
    edge_v = pbr._math(nt, "MINIMUM", clamp=True, loc=(-1000, -360))
    nt.links.new(v_norm.outputs["Result"], edge_v.inputs[0])
    nt.links.new(v_inv.outputs["Value"], edge_v.inputs[1])

    edge_dist = pbr._math(nt, "MINIMUM", clamp=True, loc=(-800, -260))
    nt.links.new(edge_u.outputs["Value"], edge_dist.inputs[0])
    nt.links.new(edge_v.outputs["Value"], edge_dist.inputs[1])

    edge_band = pbr._map_range(nt, 0.008, 0.038, 1.0, 0.0, clamp=True, loc=(-580, -260))
    nt.links.new(edge_dist.outputs["Value"], edge_band.inputs["Value"])

    n_scr = nt.nodes.new("ShaderNodeTexNoise")
    n_scr.inputs["Scale"].default_value = 48.0
    n_scr.inputs["Detail"].default_value = 8.0
    n_scr.inputs["Roughness"].default_value = 0.78
    n_scr.location = (-800, -480)
    nt.links.new(tc.outputs["UV"], n_scr.inputs["Vector"])
    scr_thresh = pbr._map_range(nt, 0.58, 0.76, 0.0, 1.0, clamp=True, loc=(-580, -480))
    nt.links.new(n_scr.outputs["Fac"], scr_thresh.inputs["Value"])

    scr_raw = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-360, -340))
    nt.links.new(edge_band.outputs["Result"], scr_raw.inputs[0])
    nt.links.new(scr_thresh.outputs["Result"], scr_raw.inputs[1])
    scratch_mask = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-160, -340))
    nt.links.new(scr_raw.outputs["Value"], scratch_mask.inputs[0])
    nt.links.new(face_sock, scratch_mask.inputs[1])

    # 4. Faint weathered sticker / tape residue tucked strictly in lower margin (`u: 0.065..0.245, v: 0.095..0.215`)
    if allow_sticker_residue:
        u_lo = pbr._map_range(nt, 0.055, 0.080, 0.0, 1.0, clamp=True, loc=(-1440, -640))
        nt.links.new(sep_uv.outputs["X"], u_lo.inputs["Value"])
        u_hi = pbr._map_range(nt, 0.215, 0.245, 1.0, 0.0, clamp=True, loc=(-1440, -820))
        nt.links.new(sep_uv.outputs["X"], u_hi.inputs["Value"])
        box_u = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-1180, -720))
        nt.links.new(u_lo.outputs["Result"], box_u.inputs[0])
        nt.links.new(u_hi.outputs["Result"], box_u.inputs[1])

        v_lo = pbr._map_range(nt, 0.088, 0.106, 0.0, 1.0, clamp=True, loc=(-1440, -1000))
        nt.links.new(sep_uv.outputs["Y"], v_lo.inputs["Value"])
        v_hi = pbr._map_range(nt, 0.185, 0.210, 1.0, 0.0, clamp=True, loc=(-1440, -1180))
        nt.links.new(sep_uv.outputs["Y"], v_hi.inputs["Value"])
        box_v = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-1180, -1080))
        nt.links.new(v_lo.outputs["Result"], box_v.inputs[0])
        nt.links.new(v_hi.outputs["Result"], box_v.inputs[1])

        box_uv = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-960, -880))
        nt.links.new(box_u.outputs["Value"], box_uv.inputs[0])
        nt.links.new(box_v.outputs["Value"], box_uv.inputs[1])

        # Gate ~55% of signs via ObjectInfo location white noise + torn peeled noise alpha (max 0.28 -> always legible!)
        has_res = pbr._map_range(nt, 0.42, 0.48, 0.0, 1.0, clamp=True, loc=(-960, -680))
        nt.links.new(wn.outputs["Value"], has_res.inputs["Value"])
        torn = pbr._map_range(nt, 0.36, 0.74, 0.0, 0.28, clamp=True, loc=(-960, -1080))
        nt.links.new(n_wear.outputs["Fac"], torn.inputs["Value"])

        res_a = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-700, -820))
        nt.links.new(box_uv.outputs["Value"], res_a.inputs[0])
        nt.links.new(has_res.outputs["Result"], res_a.inputs[1])
        res_b = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-480, -880))
        nt.links.new(res_a.outputs["Value"], res_b.inputs[0])
        nt.links.new(torn.outputs["Result"], res_b.inputs[1])
        res_mask = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-240, -880))
        nt.links.new(res_b.outputs["Value"], res_mask.inputs[0])
        nt.links.new(face_sock, res_mask.inputs[1])
        res_sock = res_mask.outputs["Value"]
    else:
        res_val = nt.nodes.new("ShaderNodeValue")
        res_val.outputs[0].default_value = 0.0
        res_val.location = (-240, -880)
        res_sock = res_val.outputs[0]

    # 5. Galvanized steel/aluminum backing spangle & bolt crevice patina (back face & hardware)
    vor_galv = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_galv.feature = "F1"
    vor_galv.inputs["Scale"].default_value = 52.0
    vor_galv.location = (-1080, 820)
    nt.links.new(tc.outputs["Object"], vor_galv.inputs["Vector"])

    galv_col = pbr._mix_rgba(nt, "MIX", 0.5, loc=(-760, 820))
    galv_col.inputs["A"].default_value = (0.30, 0.31, 0.32, 1.0)
    galv_col.inputs["B"].default_value = (0.43, 0.44, 0.45, 1.0)
    nt.links.new(vor_galv.outputs["Color"], galv_col.inputs["Factor"])

    # Combine: galvanized back/bolts vs rich weathered face -> edge scratches -> faint lower-corner sticker residue
    if faded_face is not None:
        back_mix = pbr._mix_rgba(nt, "MIX", 0.48, loc=(-460, 760))
        nt.links.new(bc_sock, back_mix.inputs["A"])
        nt.links.new(galv_col.outputs["Result"], back_mix.inputs["B"])

        face_or_back = pbr._mix_rgba(nt, "MIX", 0.0, loc=(-160, 560))
        nt.links.new(face_sock, face_or_back.inputs["Factor"])
        nt.links.new(back_mix.outputs["Result"], face_or_back.inputs["A"])
        nt.links.new(faded_face, face_or_back.inputs["B"])
    else:
        face_or_back = galv_col

    with_scr = pbr._mix_rgba(nt, "MIX", 0.0, loc=(120, 520))
    nt.links.new(scratch_mask.outputs["Value"], with_scr.inputs["Factor"])
    nt.links.new(face_or_back.outputs["Result"], with_scr.inputs["A"])
    with_scr.inputs["B"].default_value = (0.44, 0.45, 0.46, 1.0)

    with_res = pbr._mix_rgba(nt, "MIX", 0.0, loc=(380, 480))
    nt.links.new(res_sock, with_res.inputs["Factor"])
    nt.links.new(with_scr.outputs["Result"], with_res.inputs["A"])
    with_res.inputs["B"].default_value = (0.50, 0.47, 0.40, 1.0)

    # Subtle AO crevice patina around bolts, brackets, and saddles
    final_col = pbr._add_ao_darken(nt, with_res.outputs["Result"], distance=0.14, darken_mult=0.62, loc=(640, 460))
    _unlink_input(nt, bsdf.inputs["Base Color"])
    nt.links.new(final_col, bsdf.inputs["Base Color"])

    # 6. Metallic: 0.0 on retroreflective sheeting face, ~0.82 on galvanized back/bolts & edge scratches
    back_mask = pbr._math(nt, "SUBTRACT", a=1.0, clamp=True, loc=(-160, 160))
    nt.links.new(face_sock, back_mask.inputs[1])
    met_back = pbr._math(nt, "MULTIPLY", b=0.84, clamp=True, loc=(100, 160))
    nt.links.new(back_mask.outputs["Value"], met_back.inputs[0])
    met_scr = pbr._math(nt, "MULTIPLY", b=0.80, clamp=True, loc=(100, 0))
    nt.links.new(scratch_mask.outputs["Value"], met_scr.inputs[0])
    met_fin = pbr._math(nt, "MAXIMUM", clamp=True, loc=(360, 120))
    nt.links.new(met_back.outputs["Value"], met_fin.inputs[0])
    nt.links.new(met_scr.outputs["Value"], met_fin.inputs[1])
    _unlink_input(nt, bsdf.inputs["Metallic"])
    nt.links.new(met_fin.outputs["Value"], bsdf.inputs["Metallic"])

    # 7. Roughness: intact face (0.48..0.72), stickered face (0.86), oxidized galvanized back (0.48..0.66)
    _unlink_input(nt, bsdf.inputs["Roughness"])
    if r_sock is not None:
        r_face_base = pbr._map_range(nt, 0.0, 1.0, 0.48, 0.74, clamp=True, loc=(100, -180))
        nt.links.new(r_sock, r_face_base.inputs["Value"])
        r_face_sock = r_face_base.outputs["Result"]
    else:
        r_face_n = pbr._map_range(nt, 0.15, 0.85, 0.50, 0.72, clamp=True, loc=(100, -180))
        nt.links.new(n_wear.outputs["Fac"], r_face_n.inputs["Value"])
        r_face_sock = r_face_n.outputs["Result"]

    r_back_n = pbr._map_range(nt, 0.0, 1.0, 0.48, 0.66, clamp=True, loc=(100, -380))
    nt.links.new(vor_galv.outputs["Color"], r_back_n.inputs["Value"])

    r_fb = pbr._mix_float(nt, 0.0, 0.54, 0.56, loc=(360, -240))
    nt.links.new(face_sock, r_fb.inputs["Factor"])
    nt.links.new(r_back_n.outputs["Result"], r_fb.inputs["A"])
    nt.links.new(r_face_sock, r_fb.inputs["B"])

    r_res = pbr._mix_float(nt, 0.0, 0.56, 0.86, loc=(600, -240))
    nt.links.new(res_sock, r_res.inputs["Factor"])
    nt.links.new(r_fb.outputs["Result"], r_res.inputs["A"])
    nt.links.new(r_res.outputs["Result"], bsdf.inputs["Roughness"])

    # 8. Crisp restrained retroreflective coat strictly on intact printed face; ZERO milky velvet Sheen!
    intact_inv = pbr._math(nt, "MAXIMUM", clamp=True, loc=(100, -560))
    nt.links.new(scratch_mask.outputs["Value"], intact_inv.inputs[0])
    nt.links.new(res_sock, intact_inv.inputs[1])
    intact_1 = pbr._math(nt, "SUBTRACT", a=1.0, clamp=True, loc=(320, -560))
    nt.links.new(intact_inv.outputs["Value"], intact_1.inputs[1])
    intact_face = pbr._math(nt, "MULTIPLY", clamp=True, loc=(540, -560))
    nt.links.new(face_sock, intact_face.inputs[0])
    nt.links.new(intact_1.outputs["Value"], intact_face.inputs[1])

    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.34
    if "Coat Weight" in bsdf.inputs:
        coat_w = pbr._math(nt, "MULTIPLY", b=max(0.0, min(0.16, float(retro_sheen))), clamp=True, loc=(740, -480))
        nt.links.new(intact_face.outputs["Value"], coat_w.inputs[0])
        nt.links.new(coat_w.outputs["Value"], bsdf.inputs["Coat Weight"])
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.22
    if "Sheen Weight" in bsdf.inputs:
        _unlink_input(nt, bsdf.inputs["Sheen Weight"])
        bsdf.inputs["Sheen Weight"].default_value = 0.0

    # 9. Micro-bump from scratches + sticker residue edge + galvanized backing spangle
    h_a = pbr._math(nt, "SUBTRACT", a=0.5, clamp=False, loc=(360, -780))
    nt.links.new(scratch_mask.outputs["Value"], h_a.inputs[1])
    h_b = pbr._math(nt, "ADD", clamp=False, loc=(580, -780))
    nt.links.new(h_a.outputs["Value"], h_b.inputs[0])
    nt.links.new(res_sock, h_b.inputs[1])
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.14
    bmp.inputs["Distance"].default_value = 0.0025
    bmp.location = (800, -780)
    nt.links.new(h_b.outputs["Value"], bmp.inputs["Height"])
    if n_sock is not None:
        nt.links.new(n_sock, bmp.inputs["Normal"])
    _unlink_input(nt, bsdf.inputs["Normal"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

    mat["_sf_material_role"] = "aged_sign_plate"
    mat["_sf_roughness_min"] = 0.48
    mat["_sf_roughness_max"] = 0.86
    return {"images_capped": images_capped, "modified": True, "role": "aged_sign_plate"}


def apply_aged_sign_materials(
    target: Union[
        bpy.types.Object,
        bpy.types.Collection,
        bpy.types.Material,
        Iterable[Union[bpy.types.Object, bpy.types.Collection, bpy.types.Material]],
    ],
    *,
    is_pole: Optional[bool] = None,
    allow_sticker_residue: bool = True,
    retro_sheen: float = 0.12,
    wear_seed: int = 0,
) -> Dict[str, Any]:
    """Apply weathered SF street-sign & matte oxidized pole shading to objects, collections, or materials.

    - Sign plates: subtle sun-fading, border edge scratches, galvanized steel backing spangle with
      bolt/bracket crevice patina, faint lower-corner sticker/tape residue (always legible!),
      and restrained Type III retroreflective sheen.
    - Metal poles/posts/brackets: matte oxidized galvanized steel (`roughness 0.48–0.68`, strictly
      within `0.45–0.68`), lower pavement-splash grime, zinc spangle grain.
    - Enforces `<= 2K` cap on every referenced texture.
    """
    pairs = _iter_materials_from_target(target)
    stats = {
        "plates_calibrated": 0,
        "poles_calibrated": 0,
        "images_capped": 0,
        "materials": [],
    }
    for idx, (obj, mat) in enumerate(pairs):
        pole_flag = _is_pole_object_or_mat(obj, mat) if is_pole is None else bool(is_pole)
        if pole_flag:
            res = _calibrate_oxidized_sign_pole_material(mat, painted=False, wear_seed=wear_seed + idx)
            if res["modified"]:
                stats["poles_calibrated"] += 1
        else:
            res = _calibrate_aged_sign_plate_material(
                mat,
                allow_sticker_residue=allow_sticker_residue,
                retro_sheen=retro_sheen,
                wear_seed=wear_seed + idx,
            )
            if res["modified"]:
                stats["plates_calibrated"] += 1
        stats["images_capped"] += int(res.get("images_capped", 0))
        stats["materials"].append(mat.name)
    return stats


# ---------------------------------------------------------------------------
# 2. MATTE WEATHERED RECOLOGY BINS, HYDRANTS & SF STREET FURNITURE SHADERS
# ---------------------------------------------------------------------------

def apply_matte_recology_bin_materials(
    target: Union[
        bpy.types.Object,
        bpy.types.Collection,
        bpy.types.Material,
        Iterable[Union[bpy.types.Object, bpy.types.Collection, bpy.types.Material]],
    ],
) -> Dict[str, Any]:
    """Kill glossy plastic shine on Recology rollout carts & SF public trash/recycling bins.

    Enforces strictly dielectric `Metallic = 0.0` on HDPE & painted steel cabinets (preserving
    metallic ONLY on bare stainless/steel axles & handles), matte scuffed roughness `0.64–0.82`
    (within `0.62–0.82` and `>= 0.55`), base grime (`Z < 0.48 m`), lid/corner scuffs, and `<= 2K` cap.
    """
    pairs = _iter_materials_from_target(target)
    stats = {"materials_calibrated": 0, "images_capped": 0, "materials": []}

    for _obj, mat in pairs:
        stats["images_capped"] += _cap_material_images_2k(mat)
        bsdf = _get_principled_bsdf(mat)
        if bsdf is None:
            continue
        mname = mat.name.lower()

        # Keep solar glazing realistic clear glass on Bigbelly solar panel roof
        if "glass" in mname or "solar" in mname:
            _unlink_input(mat.node_tree, bsdf.inputs["Metallic"])
            bsdf.inputs["Metallic"].default_value = 0.0
            _unlink_input(mat.node_tree, bsdf.inputs["Roughness"])
            bsdf.inputs["Roughness"].default_value = 0.09
            mat["_sf_material_role"] = "glass"
            mat["_sf_roughness_min"] = 0.09
            mat["_sf_roughness_max"] = 0.09
            continue

        # Bare stainless handles / steel wheel axles stay realistically metallic & moderately brushed
        if any(k in mname for k in (":stainless", "stainless", "steel_hardware", ":steel")) and "body_steel" not in mname:
            nt = mat.node_tree
            _unlink_input(nt, bsdf.inputs["Metallic"])
            bsdf.inputs["Metallic"].default_value = 0.86
            _unlink_input(nt, bsdf.inputs["Roughness"])
            bsdf.inputs["Roughness"].default_value = 0.36
            mat["_sf_material_role"] = "bare_metal"
            mat["_sf_roughness_min"] = 0.36
            mat["_sf_roughness_max"] = 0.36
            continue

        # Rubber wheels on Recology carts: dead-matte dusty rubber (`0.84`)
        if "rubber" in mname or "wheel" in mname:
            nt = mat.node_tree
            _unlink_input(nt, bsdf.inputs["Metallic"])
            bsdf.inputs["Metallic"].default_value = 0.0
            _unlink_input(nt, bsdf.inputs["Roughness"])
            bsdf.inputs["Roughness"].default_value = 0.84
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.22
            mat["_sf_material_role"] = "bin_rubber"
            mat["_sf_roughness_min"] = 0.84
            mat["_sf_roughness_max"] = 0.84
            continue

        if mat.get("_sf_bin_matte_v2"):
            continue
        mat["_sf_bin_matte_v2"] = True

        nt = mat.node_tree
        bc_sock = _socket_or_const(nt, bsdf.inputs["Base Color"])
        n_sock = _socket_or_const(nt, bsdf.inputs["Normal"])

        # Strictly dielectric HDPE plastic / powder-coated bin shell (ZERO ORM metallic shine!)
        _unlink_input(nt, bsdf.inputs["Metallic"])
        bsdf.inputs["Metallic"].default_value = 0.0
        _unlink_input(nt, bsdf.inputs["Roughness"])
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.0

        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-1180, -240)
        n_scuff = nt.nodes.new("ShaderNodeTexNoise")
        n_scuff.inputs["Scale"].default_value = 12.5
        n_scuff.inputs["Detail"].default_value = 8.0
        n_scuff.inputs["Roughness"].default_value = 0.74
        n_scuff.location = (-900, -180)
        nt.links.new(tc.outputs["Object"], n_scuff.inputs["Vector"])

        sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep_z.location = (-900, -440)
        nt.links.new(tc.outputs["Object"], sep_z.inputs["Vector"])

        # Base curb-grime / splash accumulation near ground (`Z = 0.0..0.48 m`)
        grime_z = pbr._map_range(nt, 0.02, 0.48, 0.46, 0.05, clamp=True, loc=(-620, -440))
        nt.links.new(sep_z.outputs["Z"], grime_z.inputs["Value"])
        scuff_f = pbr._map_range(nt, 0.30, 0.76, 0.08, 0.34, clamp=True, loc=(-620, -180))
        nt.links.new(n_scuff.outputs["Fac"], scuff_f.inputs["Value"])
        tot_grime = pbr._math(nt, "MAXIMUM", clamp=True, loc=(-360, -300))
        nt.links.new(grime_z.outputs["Result"], tot_grime.inputs[0])
        nt.links.new(scuff_f.outputs["Result"], tot_grime.inputs[1])

        if bc_sock is not None:
            hsv = nt.nodes.new("ShaderNodeHueSaturation")
            hsv.inputs["Saturation"].default_value = 0.64
            hsv.inputs["Value"].default_value = 0.74
            hsv.location = (-560, 220)
            nt.links.new(bc_sock, hsv.inputs["Color"])
            mix_g = pbr._mix_rgba(nt, "MIX", 0.0, loc=(-220, 220))
            nt.links.new(tot_grime.outputs["Value"], mix_g.inputs["Factor"])
            nt.links.new(hsv.outputs["Color"], mix_g.inputs["A"])
            mix_g.inputs["B"].default_value = (0.105, 0.100, 0.090, 1.0)
            ao_c = pbr._add_ao_darken(nt, mix_g.outputs["Result"], distance=0.30, darken_mult=0.52, loc=(60, 220))
            _unlink_input(nt, bsdf.inputs["Base Color"])
            nt.links.new(ao_c, bsdf.inputs["Base Color"])

        # Matte weathered HDPE / painted steel roughness strictly `0.64–0.82` (within `0.62–0.82`!)
        r_lo, r_hi = (0.64, 0.82)
        r_bin = pbr._map_range(nt, 0.15, 0.85, r_lo, r_hi, clamp=True, loc=(-120, -60))
        nt.links.new(n_scuff.outputs["Fac"], r_bin.inputs["Value"])
        nt.links.new(r_bin.outputs["Result"], bsdf.inputs["Roughness"])

        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.24 if "hdpe" in mname else 0.28

        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = 0.22
        bmp.inputs["Distance"].default_value = 0.004
        bmp.location = (120, -280)
        nt.links.new(n_scuff.outputs["Fac"], bmp.inputs["Height"])
        if n_sock is not None:
            nt.links.new(n_sock, bmp.inputs["Normal"])
        _unlink_input(nt, bsdf.inputs["Normal"])
        nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

        mat["_sf_material_role"] = "bin"
        mat["_sf_roughness_min"] = r_lo
        mat["_sf_roughness_max"] = r_hi
        stats["materials_calibrated"] += 1
        stats["materials"].append(mat.name)

    return stats


def _clone_materials_for_variant(col: bpy.types.Collection, suffix: str) -> None:
    """Duplicate material datablocks on a linked mesh wrapper so a variant gets independent shaders at ~0 mesh RAM."""
    remap: Dict[str, bpy.types.Material] = {}
    for o in col.objects:
        if o.type != "MESH" or not o.data:
            continue
        # Use object-linked material slots so mesh datablocks stay 100% shared across variants!
        for si, slot in enumerate(o.material_slots):
            src = slot.material
            if src is None:
                continue
            if src.name not in remap:
                dup = src.copy()
                dup.name = f"{src.name}_{suffix}"
                for k in list(dup.keys()):
                    if k.startswith("_sf_"):
                        del dup[k]
                remap[src.name] = dup
            slot.link = "OBJECT"
            slot.material = remap[src.name]


def apply_weathered_hydrant_materials(
    target: Union[
        bpy.types.Object,
        bpy.types.Collection,
        bpy.types.Material,
        Iterable[Union[bpy.types.Object, bpy.types.Collection, bpy.types.Material]],
    ],
    *,
    variant: str = "yellow_white_top",
) -> Dict[str, Any]:
    """Calibrate SF fire hydrant materials with chipped paint & matte weathered enamel (`roughness 0.58–0.82`).

    Variants:
    - `"yellow_white_top"` (default): classic SF municipal chipped matte golden-ochre yellow barrel +
      weathered off-white enamel bonnet top + exposed dark cast-iron primer/rust chips + base grime.
    - `"awss_white_blue"`: classic SF AWSS high-pressure chipped matte off-white barrel + dusty
      cobalt-blue ribbed bonnet.
    """
    pairs = _iter_materials_from_target(target)
    stats = {"materials_calibrated": 0, "images_capped": 0, "variant": variant, "materials": []}

    for _obj, mat in pairs:
        stats["images_capped"] += _cap_material_images_2k(mat)
        bsdf = _get_principled_bsdf(mat)
        if bsdf is None:
            continue
        mname = mat.name.lower()

        # Brass top operating nut & threaded collars
        if "brass" in mname:
            nt = mat.node_tree
            _unlink_input(nt, bsdf.inputs["Metallic"])
            bsdf.inputs["Metallic"].default_value = 0.85
            _unlink_input(nt, bsdf.inputs["Roughness"])
            bsdf.inputs["Roughness"].default_value = 0.42
            mat["_sf_material_role"] = "bare_metal"
            mat["_sf_roughness_min"] = 0.42
            mat["_sf_roughness_max"] = 0.42
            continue

        # Oxidized cast-iron chains & flange hex bolts
        if "chain" in mname or ":cast-iron" in mname:
            nt = mat.node_tree
            _unlink_input(nt, bsdf.inputs["Metallic"])
            bsdf.inputs["Metallic"].default_value = 0.62
            _unlink_input(nt, bsdf.inputs["Roughness"])
            bsdf.inputs["Roughness"].default_value = 0.68
            mat["_sf_material_role"] = "cast_iron"
            mat["_sf_roughness_min"] = 0.62
            mat["_sf_roughness_max"] = 0.76
            continue

        if mat.get("_sf_hydrant_v2"):
            continue
        mat["_sf_hydrant_v2"] = True

        nt = mat.node_tree
        bc_sock = _socket_or_const(nt, bsdf.inputs["Base Color"])
        n_sock = _socket_or_const(nt, bsdf.inputs["Normal"])

        _unlink_input(nt, bsdf.inputs["Metallic"])
        _unlink_input(nt, bsdf.inputs["Roughness"])
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.0

        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-1460, -220)
        sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep_z.location = (-1220, -480)
        nt.links.new(tc.outputs["Object"], sep_z.inputs["Vector"])

        # Multi-scale paint-chip mask (crisp Voronoi chips + noise edge breakup + crevice AO)
        n_chip = nt.nodes.new("ShaderNodeTexNoise")
        n_chip.inputs["Scale"].default_value = 26.0
        n_chip.inputs["Detail"].default_value = 9.0
        n_chip.inputs["Roughness"].default_value = 0.75
        n_chip.location = (-1220, -140)
        nt.links.new(tc.outputs["Object"], n_chip.inputs["Vector"])

        vor_chip = nt.nodes.new("ShaderNodeTexVoronoi")
        vor_chip.feature = "F1"
        vor_chip.inputs["Scale"].default_value = 34.0
        vor_chip.location = (-1220, 120)
        nt.links.new(tc.outputs["Object"], vor_chip.inputs["Vector"])

        chip_comb = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-940, -60))
        nt.links.new(n_chip.outputs["Fac"], chip_comb.inputs[0])
        nt.links.new(vor_chip.outputs["Distance"], chip_comb.inputs[1])
        chip_mask = pbr._map_range(nt, 0.34, 0.44, 0.0, 1.0, clamp=True, loc=(-700, -60))
        nt.links.new(chip_comb.outputs["Value"], chip_mask.inputs["Value"])

        # Base road/sidewalk splash grime (`Z < 0.24 m`)
        grime_z = pbr._map_range(nt, 0.0, 0.26, 0.48, 0.0, clamp=True, loc=(-940, -480))
        nt.links.new(sep_z.outputs["Z"], grime_z.inputs["Value"])
        grime_f = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-700, -440))
        nt.links.new(grime_z.outputs["Result"], grime_f.inputs[0])
        nt.links.new(n_chip.outputs["Fac"], grime_f.inputs[1])

        # Determine barrel vs bonnet paint palette
        is_bonnet = ("bonnet" in mname)
        if variant == "yellow_white_top":
            if is_bonnet:
                # Weathered matte SF off-white enamel top bonnet
                paint_col = (0.62, 0.60, 0.56, 1.0)
            elif "white_enamel" in mname:
                # Classic weathered municipal SF ochre-yellow barrel (never neon!)
                paint_col = (0.54, 0.34, 0.042, 1.0)
            else:
                # Single-material `hydrant-v2.glb`: Z-banded yellow barrel (< 0.56 m) + white bonnet (>= 0.56 m)
                paint_col = None
        else:
            # AWSS white barrel + dusty cobalt bonnet (preserve authored albedo but desaturate & weather)
            paint_col = None

        if paint_col is not None:
            # Preserve subtle baked AO/rust variation from albedo luminance while shifting to SF yellow/white
            if bc_sock is not None:
                bw = nt.nodes.new("ShaderNodeRGBToBW")
                bw.location = (-940, 340)
                nt.links.new(bc_sock, bw.inputs["Color"])
                lum_var = pbr._map_range(nt, 0.15, 0.85, 0.74, 1.08, clamp=True, loc=(-700, 340))
                nt.links.new(bw.outputs["Val"], lum_var.inputs["Value"])
                p_tinted = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-460, 340))
                p_tinted.inputs["A"].default_value = paint_col
                nt.links.new(lum_var.outputs["Result"], p_tinted.inputs["B"])
                base_paint = p_tinted.outputs["Result"]
            else:
                v_rgb = nt.nodes.new("ShaderNodeRGB")
                v_rgb.outputs[0].default_value = paint_col
                v_rgb.location = (-460, 340)
                base_paint = v_rgb.outputs[0]
        elif variant == "yellow_white_top":
            # Single-material hydrant Z-band split: yellow barrel + white top
            top_mask = pbr._map_range(nt, 0.54, 0.59, 0.0, 1.0, clamp=True, loc=(-700, 340))
            nt.links.new(sep_z.outputs["Z"], top_mask.inputs["Value"])
            z_paint = pbr._mix_rgba(nt, "MIX", 0.0, loc=(-460, 340))
            nt.links.new(top_mask.outputs["Result"], z_paint.inputs["Factor"])
            z_paint.inputs["A"].default_value = (0.54, 0.34, 0.042, 1.0)
            z_paint.inputs["B"].default_value = (0.62, 0.60, 0.56, 1.0)
            base_paint = z_paint.outputs["Result"]
        else:
            if bc_sock is not None:
                hsv = nt.nodes.new("ShaderNodeHueSaturation")
                hsv.inputs["Saturation"].default_value = 0.74
                hsv.inputs["Value"].default_value = 0.82
                hsv.location = (-460, 340)
                nt.links.new(bc_sock, hsv.inputs["Color"])
                base_paint = hsv.outputs["Color"]
            else:
                v_rgb = nt.nodes.new("ShaderNodeRGB")
                v_rgb.outputs[0].default_value = (0.58, 0.56, 0.52, 1.0)
                v_rgb.location = (-460, 340)
                base_paint = v_rgb.outputs[0]

        # Mix chipped exposed dark oxidized iron/rust spots + lower curb splash grime
        chip_col = pbr._mix_rgba(nt, "MIX", 0.0, loc=(-180, 300))
        nt.links.new(chip_mask.outputs["Result"], chip_col.inputs["Factor"])
        nt.links.new(base_paint, chip_col.inputs["A"])
        chip_col.inputs["B"].default_value = (0.14, 0.075, 0.045, 1.0)

        grime_col = pbr._mix_rgba(nt, "MIX", 0.0, loc=(60, 300))
        nt.links.new(grime_f.outputs["Value"], grime_col.inputs["Factor"])
        nt.links.new(chip_col.outputs["Result"], grime_col.inputs["A"])
        grime_col.inputs["B"].default_value = (0.12, 0.11, 0.095, 1.0)

        ao_col = pbr._add_ao_darken(nt, grime_col.outputs["Result"], distance=0.25, darken_mult=0.52, loc=(300, 300))
        _unlink_input(nt, bsdf.inputs["Base Color"])
        nt.links.new(ao_col, bsdf.inputs["Base Color"])

        # Dielectric painted coat (`0.0`), slight bare iron sheen (`0.35`) ONLY inside chipped flakes
        chip_met = pbr._math(nt, "MULTIPLY", b=0.35, clamp=True, loc=(60, 60))
        nt.links.new(chip_mask.outputs["Result"], chip_met.inputs[0])
        nt.links.new(chip_met.outputs["Value"], bsdf.inputs["Metallic"])

        # Matte weathered painted cast-iron enamel roughness strictly `0.58–0.82` (`>= 0.55`!)
        r_lo, r_hi = 0.58, 0.82
        r_hyd = pbr._map_range(nt, 0.15, 0.85, r_lo, r_hi, clamp=True, loc=(60, -140))
        nt.links.new(n_chip.outputs["Fac"], r_hyd.inputs["Value"])
        nt.links.new(r_hyd.outputs["Result"], bsdf.inputs["Roughness"])

        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.30

        # Crisp chipped paint edge relief bump
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = 0.28
        bmp.inputs["Distance"].default_value = 0.004
        bmp.location = (300, -280)
        inv_chip = pbr._math(nt, "SUBTRACT", a=1.0, clamp=True, loc=(60, -320))
        nt.links.new(chip_mask.outputs["Result"], inv_chip.inputs[1])
        nt.links.new(inv_chip.outputs["Value"], bmp.inputs["Height"])
        if n_sock is not None:
            nt.links.new(n_sock, bmp.inputs["Normal"])
        _unlink_input(nt, bsdf.inputs["Normal"])
        nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

        mat["_sf_material_role"] = "painted_metal"
        mat["_sf_roughness_min"] = r_lo
        mat["_sf_roughness_max"] = r_hi
        stats["materials_calibrated"] += 1
        stats["materials"].append(mat.name)

    return stats


def apply_weathered_furniture_materials(
    target: Union[
        bpy.types.Object,
        bpy.types.Collection,
        bpy.types.Material,
        Iterable[Union[bpy.types.Object, bpy.types.Collection, bpy.types.Material]],
    ],
    *,
    kind: str = "generic",
) -> Dict[str, Any]:
    """Calibrate matte dusty paint & weathering on SF cabinets, meters, bollards, bus flags & props.

    Guarantees dielectric painted-metal `Metallic = 0.0` (preserving true bare metal only on
    stainless/brass/chrome slots), calibrated matte roughness `0.58–0.84` (`>= 0.55`!), base
    road-splash grime, subtle rain-drip streaks, and strict `<= 2K` image cap.
    """
    pairs = _iter_materials_from_target(target)
    stats = {"materials_calibrated": 0, "images_capped": 0, "kind": kind, "materials": []}

    kind_l = (kind or "generic").lower()
    is_cabinet = kind_l in ("traffic_cabinet", "cabinet", "utility_box", "utility")
    is_bollard = kind_l in ("bollard",)
    is_pullbox = kind_l in ("pull_box", "pullbox")

    for _obj, mat in pairs:
        stats["images_capped"] += _cap_material_images_2k(mat)
        bsdf = _get_principled_bsdf(mat)
        if bsdf is None:
            continue
        mname = mat.name.lower()

        if any(g in mname for g in ("glass", "lens", ":clear-glass", ":emissive-glass")):
            _unlink_input(mat.node_tree, bsdf.inputs["Metallic"])
            bsdf.inputs["Metallic"].default_value = 0.0
            _unlink_input(mat.node_tree, bsdf.inputs["Roughness"])
            bsdf.inputs["Roughness"].default_value = 0.08
            mat["_sf_material_role"] = "glass"
            mat["_sf_roughness_min"] = 0.08
            mat["_sf_roughness_max"] = 0.08
            continue

        if any(m in mname for m in (":stainless", ":brass", ":chrome", ":bronze")):
            _unlink_input(mat.node_tree, bsdf.inputs["Metallic"])
            bsdf.inputs["Metallic"].default_value = 0.86
            _unlink_input(mat.node_tree, bsdf.inputs["Roughness"])
            bsdf.inputs["Roughness"].default_value = 0.38
            mat["_sf_material_role"] = "bare_metal"
            mat["_sf_roughness_min"] = 0.38
            mat["_sf_roughness_max"] = 0.38
            continue

        if mat.get("_sf_furniture_v2"):
            continue
        mat["_sf_furniture_v2"] = True

        nt = mat.node_tree
        bc_sock = _socket_or_const(nt, bsdf.inputs["Base Color"])
        r_sock = _socket_or_const(nt, bsdf.inputs["Roughness"])
        n_sock = _socket_or_const(nt, bsdf.inputs["Normal"])

        _unlink_input(nt, bsdf.inputs["Metallic"])
        bsdf.inputs["Metallic"].default_value = 0.0
        _unlink_input(nt, bsdf.inputs["Roughness"])
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.0

        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-1260, -240)
        n_dust = nt.nodes.new("ShaderNodeTexNoise")
        n_dust.inputs["Scale"].default_value = 9.0 if is_cabinet else 14.0
        n_dust.inputs["Detail"].default_value = 7.0
        n_dust.inputs["Roughness"].default_value = 0.70
        n_dust.location = (-980, -180)
        nt.links.new(tc.outputs["Object"], n_dust.inputs["Vector"])

        sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep_z.location = (-980, -440)
        nt.links.new(tc.outputs["Object"], sep_z.inputs["Vector"])

        # Base curb-splash grime (`Z < 0.42 m`)
        grime_z = pbr._map_range(nt, 0.02, 0.42, 0.42, 0.04, clamp=True, loc=(-700, -440))
        nt.links.new(sep_z.outputs["Z"], grime_z.inputs["Value"])
        dust_f = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-460, -340))
        nt.links.new(grime_z.outputs["Result"], dust_f.inputs[0])
        nt.links.new(n_dust.outputs["Fac"], dust_f.inputs[1])

        if bc_sock is not None:
            hsv = nt.nodes.new("ShaderNodeHueSaturation")
            hsv.inputs["Saturation"].default_value = 0.70 if is_cabinet else 0.76
            hsv.inputs["Value"].default_value = 0.78 if is_cabinet else 0.82
            hsv.location = (-680, 220)
            nt.links.new(bc_sock, hsv.inputs["Color"])
            src_col = hsv.outputs["Color"]

            # Cabinets: subtle vertical dust/rain streaks + mismatched neutral SF municipal touch-up patch
            if is_cabinet:
                mp_st = nt.nodes.new("ShaderNodeMapping")
                mp_st.inputs["Scale"].default_value = (6.0, 6.0, 0.85)
                mp_st.location = (-980, 440)
                nt.links.new(tc.outputs["Object"], mp_st.inputs["Vector"])
                n_st = nt.nodes.new("ShaderNodeTexNoise")
                n_st.inputs["Scale"].default_value = 4.0
                n_st.inputs["Detail"].default_value = 6.0
                n_st.location = (-740, 440)
                nt.links.new(mp_st.outputs["Vector"], n_st.inputs["Vector"])
                st_m = pbr._map_range(nt, 0.56, 0.78, 0.0, 0.22, clamp=True, loc=(-500, 440))
                nt.links.new(n_st.outputs["Fac"], st_m.inputs["Value"])
                mix_st = pbr._mix_rgba(nt, "MIX", 0.0, loc=(-300, 260))
                nt.links.new(st_m.outputs["Result"], mix_st.inputs["Factor"])
                nt.links.new(src_col, mix_st.inputs["A"])
                mix_st.inputs["B"].default_value = (0.24, 0.245, 0.235, 1.0)
                src_col = mix_st.outputs["Result"]
            elif is_bollard:
                # Subtle mid-height bumper-scuff wear band (`Z = 0.28..0.62 m`)
                sc_lo = pbr._map_range(nt, 0.24, 0.34, 0.0, 1.0, clamp=True, loc=(-740, 460))
                nt.links.new(sep_z.outputs["Z"], sc_lo.inputs["Value"])
                sc_hi = pbr._map_range(nt, 0.56, 0.68, 1.0, 0.0, clamp=True, loc=(-740, 620))
                nt.links.new(sep_z.outputs["Z"], sc_hi.inputs["Value"])
                sc_b = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-500, 520))
                nt.links.new(sc_lo.outputs["Result"], sc_b.inputs[0])
                nt.links.new(sc_hi.outputs["Result"], sc_b.inputs[1])
                sc_m = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-320, 520))
                nt.links.new(sc_b.outputs["Value"], sc_m.inputs[0])
                nt.links.new(n_dust.outputs["Fac"], sc_m.inputs[1])
                mix_sc = pbr._mix_rgba(nt, "MIX", 0.0, loc=(-140, 280))
                nt.links.new(sc_m.outputs["Value"], mix_sc.inputs["Factor"])
                nt.links.new(src_col, mix_sc.inputs["A"])
                mix_sc.inputs["B"].default_value = (0.17, 0.165, 0.155, 1.0)
                src_col = mix_sc.outputs["Result"]

            mix_g = pbr._mix_rgba(nt, "MIX", 0.0, loc=(40, 220))
            nt.links.new(dust_f.outputs["Value"], mix_g.inputs["Factor"])
            nt.links.new(src_col, mix_g.inputs["A"])
            mix_g.inputs["B"].default_value = (0.12, 0.115, 0.105, 1.0)

            ao_col = pbr._add_ao_darken(nt, mix_g.outputs["Result"], distance=0.28, darken_mult=0.56, loc=(280, 220))
            _unlink_input(nt, bsdf.inputs["Base Color"])
            nt.links.new(ao_col, bsdf.inputs["Base Color"])

        # Matte calibrated roughness (`>= 0.58` on painted metal / cabinets / meters / bollards; `0.86` on concrete pullBox)
        if is_pullbox:
            r_lo, r_hi = 0.80, 0.94
        elif is_cabinet:
            r_lo, r_hi = 0.62, 0.84
        else:
            r_lo, r_hi = 0.58, 0.82

        r_noise = pbr._map_range(nt, 0.15, 0.85, r_lo, r_hi, clamp=True, loc=(-120, -60))
        nt.links.new(n_dust.outputs["Fac"], r_noise.inputs["Value"])
        if r_sock is not None:
            r_orig = pbr._map_range(nt, 0.0, 1.0, r_lo, r_hi, clamp=True, loc=(-120, -240))
            nt.links.new(r_sock, r_orig.inputs["Value"])
            r_fin = pbr._mix_float(nt, 0.50, r_lo, r_hi, loc=(140, -120))
            nt.links.new(r_orig.outputs["Result"], r_fin.inputs["A"])
            nt.links.new(r_noise.outputs["Result"], r_fin.inputs["B"])
            nt.links.new(r_fin.outputs["Result"], bsdf.inputs["Roughness"])
        else:
            nt.links.new(r_noise.outputs["Result"], bsdf.inputs["Roughness"])

        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.28

        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = 0.16
        bmp.inputs["Distance"].default_value = 0.003
        bmp.location = (280, -260)
        nt.links.new(n_dust.outputs["Fac"], bmp.inputs["Height"])
        if n_sock is not None:
            nt.links.new(n_sock, bmp.inputs["Normal"])
        _unlink_input(nt, bsdf.inputs["Normal"])
        nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

        mat["_sf_material_role"] = "concrete" if is_pullbox else "painted_metal"
        mat["_sf_roughness_min"] = r_lo
        mat["_sf_roughness_max"] = r_hi
        stats["materials_calibrated"] += 1
        stats["materials"].append(mat.name)

    return stats


# ---------------------------------------------------------------------------
# 3. RECESSED 3D CAST-IRON STORM-DRAIN CATCH-BASIN GRATE (CIVIL STRUCTURE)
# ---------------------------------------------------------------------------

def _build_cast_iron_grate_material() -> bpy.types.Material:
    mat = bpy.data.materials.get("mat_sf_storm_grate_iron")
    if mat is not None:
        return mat
    mat, nt, bsdf, _ = pbr._new_material("mat_sf_storm_grate_iron")
    bsdf.inputs["Metallic"].default_value = 0.58
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.36

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1160, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.8, 1.8, 1.8)
    mp.location = (-920, 0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    # Use verified CC0 `Grate002` (1K, already in PROVENANCE.md!) for authentic cast-iron grit & pitting
    maps = {}
    try:
        maps = cat.resolve_ambientcg("Grate002", allow_4k=False)
    except FileNotFoundError:
        maps = {}

    n_rust = nt.nodes.new("ShaderNodeTexNoise")
    n_rust.inputs["Scale"].default_value = 16.0
    n_rust.inputs["Detail"].default_value = 8.0
    n_rust.location = (-720, -300)
    nt.links.new(tc.outputs["Object"], n_rust.inputs["Vector"])

    rust_fac = pbr._map_range(nt, 0.38, 0.78, 0.0, 0.55, clamp=True, loc=(-440, -300))
    nt.links.new(n_rust.outputs["Fac"], rust_fac.inputs["Value"])

    t_d = _safe_tex_image(nt, maps.get("diff"), "sRGB", mp.outputs["Vector"], tier="2k", loc=(-660, 260))
    if t_d is not None:
        dark_i = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-360, 260))
        nt.links.new(t_d.outputs["Color"], dark_i.inputs["A"])
        dark_i.inputs["B"].default_value = (0.34, 0.33, 0.32, 1.0)
        base_iron = dark_i.outputs["Result"]
    else:
        rgb = nt.nodes.new("ShaderNodeRGB")
        rgb.outputs[0].default_value = (0.095, 0.095, 0.098, 1.0)
        rgb.location = (-360, 260)
        base_iron = rgb.outputs[0]

    mix_r = pbr._mix_rgba(nt, "MIX", 0.0, loc=(-80, 240))
    nt.links.new(rust_fac.outputs["Result"], mix_r.inputs["Factor"])
    nt.links.new(base_iron, mix_r.inputs["A"])
    mix_r.inputs["B"].default_value = (0.145, 0.078, 0.042, 1.0)
    ao_c = pbr._add_ao_darken(nt, mix_r.outputs["Result"], distance=0.12, darken_mult=0.40, loc=(220, 240))
    nt.links.new(ao_c, bsdf.inputs["Base Color"])

    # Drop metalness in rusted/silty areas (`0.68 -> 0.14`) and keep matte oxidized roughness `0.58–0.84`
    met_r = pbr._map_range(nt, 0.0, 0.55, 0.68, 0.14, clamp=True, loc=(-120, 20))
    nt.links.new(rust_fac.outputs["Result"], met_r.inputs["Value"])
    nt.links.new(met_r.outputs["Result"], bsdf.inputs["Metallic"])

    r_r = pbr._map_range(nt, 0.0, 0.55, 0.58, 0.84, clamp=True, loc=(-120, -160))
    nt.links.new(rust_fac.outputs["Result"], r_r.inputs["Value"])
    nt.links.new(r_r.outputs["Result"], bsdf.inputs["Roughness"])

    norm = _safe_wire_normal_and_bump(
        nt,
        maps.get("nor_gl"),
        maps.get("disp"),
        mp.outputs["Vector"],
        normal_strength=0.65,
        bump_strength=0.32,
        bump_distance=0.005,
        extra_height_out=n_rust.outputs["Fac"],
        extra_bump_strength=0.18,
        extra_bump_distance=0.003,
        tier="2k",
        loc=(240, -340),
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])

    mat["_sf_material_role"] = "cast_iron"
    mat["_sf_roughness_min"] = 0.58
    mat["_sf_roughness_max"] = 0.84
    return mat


def _build_catch_basin_sump_material() -> bpy.types.Material:
    mat = bpy.data.materials.get("mat_sf_storm_grate_sump")
    if mat is not None:
        return mat
    mat, nt, bsdf, _ = pbr._new_material("mat_sf_storm_grate_sump")
    bsdf.inputs["Base Color"].default_value = (0.018, 0.018, 0.017, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.92
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.12
    mat["_sf_material_role"] = "sump_cavity"
    mat["_sf_roughness_min"] = 0.92
    mat["_sf_roughness_max"] = 0.92
    return mat


def create_storm_drain_grate_prototype(
    proto_root: bpy.types.Collection,
    name: str = "proto_sf_storm_drain_grate",
) -> bpy.types.Collection:
    """Build ONE instanced 3D recessed SF DPW cast-iron gutter catch-basin grate (`0.66 × 0.38 m`).

    Local frame:
    - `+X`: along curb tangent (`[-0.33, +0.33]`, length `0.66 m`)
    - `+Y`: across gutter pan (`[-0.19, +0.19]`, width `0.38 m` — fits inside `0.61 m` SF gutter pan!)
    - `+Z`: surface normal (`-0.022 m` buried skirt up to `+0.006 m` beveled flush cast-iron rim)
    """
    existing = bpy.data.collections.get(name)
    if existing is not None and len(existing.objects) > 0:
        return existing

    col = bpy.data.collections.new(name)
    proto_root.children.link(col)

    hx, hy = 0.33, 0.19
    frame_w = 0.044
    ix, iy = hx - frame_w, hy - frame_w
    z_top = 0.0065
    z_bar_top = 0.0050
    z_bar_bot = -0.0080
    z_skirt = -0.024

    def _add_box(bm: bmesh.types.BMesh, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float):
        vs = [
            bm.verts.new(Vector((x0, y0, z0))),
            bm.verts.new(Vector((x1, y0, z0))),
            bm.verts.new(Vector((x1, y1, z0))),
            bm.verts.new(Vector((x0, y1, z0))),
            bm.verts.new(Vector((x0, y0, z1))),
            bm.verts.new(Vector((x1, y0, z1))),
            bm.verts.new(Vector((x1, y1, z1))),
            bm.verts.new(Vector((x0, y1, z1))),
        ]
        bm.faces.new([vs[4], vs[5], vs[6], vs[7]])  # top
        bm.faces.new([vs[0], vs[3], vs[2], vs[1]])  # bottom
        bm.faces.new([vs[0], vs[1], vs[5], vs[4]])
        bm.faces.new([vs[1], vs[2], vs[6], vs[5]])
        bm.faces.new([vs[2], vs[3], vs[7], vs[6]])
        bm.faces.new([vs[3], vs[0], vs[4], vs[7]])

    # 1. Beveled cast-iron frame + recessed 3D drainage bars
    bm = bmesh.new()
    # 4 perimeter frame rails (deep -2.4 cm hill skirt prevents any corner floating on steep SF hills!)
    _add_box(bm, -hx, hx, iy, hy, z_skirt, z_top)
    _add_box(bm, -hx, hx, -hy, -iy, z_skirt, z_top)
    _add_box(bm, -hx, -ix, -iy, iy, z_skirt, z_top)
    _add_box(bm, ix, hx, -iy, iy, z_skirt, z_top)

    # Central stiffening rib across Y + 10 longitudinal cast-iron grate bars along X
    _add_box(bm, -0.015, 0.015, -iy, iy, z_bar_bot, z_bar_top)
    n_bars = 9
    bar_w = 0.014
    span_x = 2.0 * ix
    for bi in range(n_bars):
        t = (bi + 0.5) / float(n_bars)
        bx = -ix + t * span_x
        if abs(bx) < 0.022:
            continue
        _add_box(bm, bx - bar_w * 0.5, bx + bar_w * 0.5, -iy, iy, z_bar_bot, z_bar_top)

    # 2 intermediate cross-ribs along X so openings look like authentic SF DPW bicycle-safe grates
    for ry in (-0.052, 0.052):
        _add_box(bm, -ix, ix, ry - 0.008, ry + 0.008, z_bar_bot, z_bar_top - 0.001)

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0005)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    top_edges = [e for e in bm.edges if all(v.co.z >= z_bar_top - 0.0015 for v in e.verts)]
    if top_edges:
        bmesh.ops.bevel(bm, geom=top_edges, offset=0.0022, segments=1, affect="EDGES", clamp_overlap=True)

    uv_l = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            co = lp.vert.co
            lp[uv_l].uv = (co.x / (2.0 * hx) + 0.5, co.y / (2.0 * hy) + 0.5)

    mesh_iron = bpy.data.meshes.new("mesh_sf_storm_grate_iron")
    bm.to_mesh(mesh_iron)
    bm.free()
    mesh_iron.materials.append(_build_cast_iron_grate_material())
    obj_iron = bpy.data.objects.new("obj_sf_storm_grate_iron", mesh_iron)
    col.objects.link(obj_iron)

    # 2. Dark recessed catch-basin interior shadow cavity (`z = -0.009 m`, below bars, above street surface overlap)
    bm_s = bmesh.new()
    sv = [
        bm_s.verts.new(Vector((-ix - 0.005, -iy - 0.005, 0.0015))),
        bm_s.verts.new(Vector((ix + 0.005, -iy - 0.005, 0.0015))),
        bm_s.verts.new(Vector((ix + 0.005, iy + 0.005, 0.0015))),
        bm_s.verts.new(Vector((-ix - 0.005, iy + 0.005, 0.0015))),
    ]
    sf = bm_s.faces.new(sv)
    sf.smooth = True
    uv_s = bm_s.loops.layers.uv.new("UVMap")
    for lp, uv in zip(sf.loops, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        lp[uv_s].uv = uv
    mesh_sump = bpy.data.meshes.new("mesh_sf_storm_grate_sump")
    bm_s.to_mesh(mesh_sump)
    bm_s.free()
    mesh_sump.materials.append(_build_catch_basin_sump_material())
    obj_sump = bpy.data.objects.new("obj_sf_storm_grate_sump", mesh_sump)
    obj_sump.visible_shadow = False
    col.objects.link(obj_sump)

    return col


# ---------------------------------------------------------------------------
# 3B. WEATHERED DARK CAST-IRON MANHOLE COVERS (0.06-0.11 LINEAR + DARK COLLAR)
# ---------------------------------------------------------------------------

def apply_weathered_manhole_materials(
    target: Union[
        bpy.types.Object,
        bpy.types.Collection,
        bpy.types.Material,
        Iterable[Union[bpy.types.Object, bpy.types.Collection, bpy.types.Material]],
    ],
) -> Dict[str, Any]:
    """Recalibrate any manhole cover material from pinkish/pale to dark weathered cast iron (`0.06–0.11` linear).

    Kills warm/pinkish cast (`Sat = 0.18`), clamps linear albedo strictly into `[0.06, 0.11]` via cool
    neutral charcoal-iron scaling, drops high metallic reflection (`Metallic = 0.42` -> `0.10` in dusty
    grooves), and sets matte oxidized roughness `0.58–0.82` (`>= 0.55`).
    """
    pairs = _iter_materials_from_target(target)
    stats = {"materials_calibrated": 0, "images_capped": 0, "materials": []}

    for _obj, mat in pairs:
        stats["images_capped"] += _cap_material_images_2k(mat)
        bsdf = _get_principled_bsdf(mat)
        if bsdf is None:
            continue
        if mat.get("_sf_manhole_dark_v2"):
            continue
        mat["_sf_manhole_dark_v2"] = True

        nt = mat.node_tree
        bc_sock = _socket_or_const(nt, bsdf.inputs["Base Color"])
        r_sock = _socket_or_const(nt, bsdf.inputs["Roughness"])

        # Desaturate completely to kill pinkish/salmon cast and clamp into 0.06–0.11 dark cast-iron linear albedo!
        if bc_sock is not None:
            hsv = nt.nodes.new("ShaderNodeHueSaturation")
            hsv.inputs["Saturation"].default_value = 0.16
            hsv.inputs["Value"].default_value = 1.0
            hsv.location = (-360, 260)
            nt.links.new(bc_sock, hsv.inputs["Color"])

            bw = nt.nodes.new("ShaderNodeRGBToBW")
            bw.location = (-160, 120)
            nt.links.new(hsv.outputs["Color"], bw.inputs["Color"])

            # Map raw texture luminance cleanly into `[0.058, 0.108]` cool weathered cast-iron linear range
            lum_iron = pbr._map_range(nt, 0.04, 0.30, 0.058, 0.108, clamp=True, loc=(60, 180))
            nt.links.new(bw.outputs["Val"], lum_iron.inputs["Value"])

            tint = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(300, 240))
            nt.links.new(lum_iron.outputs["Result"], tint.inputs["A"])
            tint.inputs["B"].default_value = (0.96, 0.98, 1.04, 1.0)  # subtle cool slate-iron balance (zero pink!)
            _unlink_input(nt, bsdf.inputs["Base Color"])
            nt.links.new(tint.outputs["Result"], bsdf.inputs["Base Color"])

            # Moderate worn cast-iron metallic on raised lugs (`0.44`), low dielectric grime in valleys (`0.10`)
            met_m = pbr._map_range(nt, 0.05, 0.24, 0.10, 0.44, clamp=True, loc=(120, 20))
            nt.links.new(bw.outputs["Val"], met_m.inputs["Value"])
            _unlink_input(nt, bsdf.inputs["Metallic"])
            nt.links.new(met_m.outputs["Result"], bsdf.inputs["Metallic"])
        else:
            _unlink_input(nt, bsdf.inputs["Base Color"])
            bsdf.inputs["Base Color"].default_value = (0.075, 0.078, 0.082, 1.0)
            _unlink_input(nt, bsdf.inputs["Metallic"])
            bsdf.inputs["Metallic"].default_value = 0.32

        _unlink_input(nt, bsdf.inputs["Roughness"])
        if r_sock is not None:
            r_m = pbr._map_range(nt, 0.0, 1.0, 0.58, 0.82, clamp=True, loc=(120, -160))
            nt.links.new(r_sock, r_m.inputs["Value"])
            nt.links.new(r_m.outputs["Result"], bsdf.inputs["Roughness"])
        else:
            bsdf.inputs["Roughness"].default_value = 0.70

        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.34
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.0

        mat["_sf_material_role"] = "cast_iron"
        mat["_sf_roughness_min"] = 0.58
        mat["_sf_roughness_max"] = 0.82
        stats["materials_calibrated"] += 1
        stats["materials"].append(mat.name)

    return stats


def _build_manhole_collar_material() -> bpy.types.Material:
    mat = bpy.data.materials.get("mat_sf_manhole_collar_rim")
    if mat is not None:
        return mat
    mat, nt, bsdf, _ = pbr._new_material("mat_sf_manhole_collar_rim")
    bsdf.inputs["Base Color"].default_value = (0.028, 0.029, 0.032, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.22
    bsdf.inputs["Roughness"].default_value = 0.82
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.24
    mat["_sf_material_role"] = "cast_iron"
    mat["_sf_roughness_min"] = 0.82
    mat["_sf_roughness_max"] = 0.82
    return mat


def create_weathered_manhole_prototype(
    proto_root: bpy.types.Collection,
    key: str,
    acg_id: str = "ManholeCover001",
    radius_m: float = 0.36,
) -> Optional[bpy.types.Collection]:
    """Build ONE instanced dark weathered cast-iron SF manhole cover (`0.06–0.11` linear) + dark recessed collar rim.

    Replaces flat pale pinkish decals with a grounded 2-part assembly:
    - Outer beveled dark cast-iron collar ring & recessed perimeter seam groove (`-1.4 cm` hill skirt)
    - Patterned dark cast-iron lid disc (`ManholeCover001/003/004` CC0 <= 1K, zero pink cast, `rough 0.58–0.82`)
    """
    col_name = f"proto_{key}"
    existing = bpy.data.collections.get(col_name)
    if existing is not None and len(existing.objects) > 0:
        return existing

    try:
        maps = cat.resolve_ambientcg(acg_id, allow_4k=False)
    except FileNotFoundError:
        maps = {}
    if not maps.get("diff"):
        return None

    col = bpy.data.collections.new(col_name)
    proto_root.children.link(col)

    segs = 32
    r_lid = radius_m * 0.96
    r_gap = radius_m * 1.00
    r_col_in = radius_m * 1.01
    r_col_out = radius_m * 1.13

    # 1. Dark recessed cast-iron collar frame + perimeter groove rim
    bm_r = bmesh.new()
    rings_spec = [
        (r_lid * 0.94, 0.0010),
        (r_gap, 0.0005),
        (r_col_in, 0.0055),
        (r_col_out * 0.985, 0.0045),
        (r_col_out, -0.0140),
    ]
    rings = []
    for rad, zval in rings_spec:
        ring = []
        for si in range(segs):
            a = 2.0 * math.pi * si / float(segs)
            ring.append(bm_r.verts.new(Vector((math.cos(a) * rad, math.sin(a) * rad, zval))))
        rings.append(ring)
    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for si in range(segs):
            sn = (si + 1) % segs
            bm_r.faces.new([r0[si], r1[si], r1[sn], r0[sn]])
    bmesh.ops.recalc_face_normals(bm_r, faces=bm_r.faces)
    uv_r = bm_r.loops.layers.uv.new("UVMap")
    for f in bm_r.faces:
        f.smooth = True
        for lp in f.loops:
            co = lp.vert.co
            lp[uv_r].uv = (co.x / (2.0 * r_col_out) + 0.5, co.y / (2.0 * r_col_out) + 0.5)
    mesh_rim = bpy.data.meshes.new(f"mesh_{key}_collar")
    bm_r.to_mesh(mesh_rim)
    bm_r.free()
    mesh_rim.materials.append(_build_manhole_collar_material())
    obj_rim = bpy.data.objects.new(f"obj_{key}_collar", mesh_rim)
    obj_rim.visible_shadow = False
    col.objects.link(obj_rim)

    # 2. Dark weathered cast-iron patterned lid disc (`0.06–0.11` linear albedo, zero pinkish tint!)
    bm_l = bmesh.new()
    bmesh.ops.create_circle(bm_l, cap_ends=True, radius=r_lid, segments=segs)
    for v in bm_l.verts:
        v.co.z = 0.0058
    bmesh.ops.recalc_face_normals(bm_l, faces=bm_l.faces)
    uv_l = bm_l.loops.layers.uv.new("UVMap")
    for f in bm_l.faces:
        f.smooth = True
        for lp in f.loops:
            co = lp.vert.co
            lp[uv_l].uv = (co.x / (2.0 * radius_m) + 0.5, co.y / (2.0 * radius_m) + 0.5)
    mesh_lid = bpy.data.meshes.new(f"mesh_{key}_lid")
    bm_l.to_mesh(mesh_lid)
    bm_l.free()

    mat, nt, bsdf, _ = pbr._new_material(f"mat_sf_{key}_iron")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    t_d = _safe_tex_image(nt, maps.get("diff"), "sRGB", tc.outputs["UV"], tier="2k", loc=(-640, 280))
    t_r = _safe_tex_image(nt, maps.get("rough"), "Non-Color", tc.outputs["UV"], tier="2k", loc=(-640, 0))
    t_o = _safe_tex_image(nt, maps.get("opacity"), "Non-Color", tc.outputs["UV"], tier="2k", loc=(-640, -260))
    if t_d is not None:
        nt.links.new(t_d.outputs["Color"], bsdf.inputs["Base Color"])
    if t_r is not None:
        nt.links.new(t_r.outputs["Color"], bsdf.inputs["Roughness"])
    if t_o is not None:
        nt.links.new(t_o.outputs["Color"], bsdf.inputs["Alpha"])
    norm = _safe_wire_normal_and_bump(
        nt, maps.get("nor_gl"), maps.get("disp"), tc.outputs["UV"],
        normal_strength=0.90, bump_strength=0.45, bump_distance=0.008, tier="2k", loc=(240, -300),
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])

    apply_weathered_manhole_materials(mat)
    mesh_lid.materials.append(mat)
    obj_lid = bpy.data.objects.new(f"obj_{key}_lid", mesh_lid)
    obj_lid.visible_shadow = False
    col.objects.link(obj_lid)
    return col


# ---------------------------------------------------------------------------
# 4. RESTRAINED URBAN MICRO-DETRITUS PROTOTYPES (< 15 TINY INSTANCED PIECES)
# ---------------------------------------------------------------------------

def _create_paper_scrap_prototype(proto_root: bpy.types.Collection) -> bpy.types.Collection:
    """Tiny crumpled unbranded off-white/newsprint receipt/flyer scrap (~11 × 7.5 cm, zero logos!)."""
    name = "proto_sf_detritus_paper_scrap"
    existing = bpy.data.collections.get(name)
    if existing is not None and len(existing.objects) > 0:
        return existing

    col = bpy.data.collections.new(name)
    proto_root.children.link(col)

    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=4, y_segments=3, size=0.055)
    uv_l = bm.loops.layers.uv.new("UVMap")
    for v in bm.verts:
        # Irregular folded slip silhouette
        v.co.y *= 0.68
        u = (v.co.x + 0.055) / 0.110
        w = (v.co.y + 0.0375) / 0.075
        fold = 0.011 * math.sin(u * math.pi) * math.cos((w - 0.5) * 2.6) + 0.006 * abs(u - 0.42)
        curl = 0.005 * ((u - 0.5) ** 2 + (w - 0.5) ** 2)
        v.co.z = 0.003 + max(0.0, fold + curl)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            lp[uv_l].uv = ((lp.vert.co.x + 0.055) / 0.110, (lp.vert.co.y + 0.0375) / 0.075)

    mesh = bpy.data.meshes.new("mesh_sf_detritus_paper_scrap")
    bm.to_mesh(mesh)
    bm.free()

    mat = bpy.data.materials.get("mat_sf_detritus_paper")
    if mat is None:
        mat, nt, bsdf, _ = pbr._new_material("mat_sf_detritus_paper")
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = 0.92
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.16
        oi = nt.nodes.new("ShaderNodeObjectInfo")
        oi.location = (-860, 220)
        wn = nt.nodes.new("ShaderNodeTexWhiteNoise")
        wn.noise_dimensions = "3D"
        wn.location = (-640, 220)
        nt.links.new(oi.outputs["Location"], wn.inputs["Vector"])
        c_mix = pbr._mix_rgba(nt, "MIX", 0.5, loc=(-320, 220))
        nt.links.new(wn.outputs["Value"], c_mix.inputs["Factor"])
        c_mix.inputs["A"].default_value = (0.58, 0.56, 0.51, 1.0)  # muted weathered off-white slip
        c_mix.inputs["B"].default_value = (0.38, 0.31, 0.22, 1.0)  # muted kraft paper scrap
        nt.links.new(c_mix.outputs["Result"], bsdf.inputs["Base Color"])
        mat["_sf_material_role"] = "detritus_paper"
        mat["_sf_roughness_min"] = 0.92
        mat["_sf_roughness_max"] = 0.92

    mesh.materials.append(mat)
    obj = bpy.data.objects.new("obj_sf_detritus_paper_scrap", mesh)
    obj.visible_shadow = False
    col.objects.link(obj)
    return col


def _create_crushed_cup_prototype(proto_root: bpy.types.Collection) -> bpy.types.Collection:
    """Tiny squished unbranded matte paper takeaway cup resting on its side (~9.2 cm, zero logos!)."""
    name = "proto_sf_detritus_paper_cup"
    existing = bpy.data.collections.get(name)
    if existing is not None and len(existing.objects) > 0:
        return existing

    col = bpy.data.collections.new(name)
    proto_root.children.link(col)

    bm = bmesh.new()
    segs = 12
    rings_spec = [
        (-0.044, 0.026, 0.020),  # base
        (-0.010, 0.031, 0.019),  # mid-squished
        (0.028, 0.036, 0.022),   # upper wall
        (0.046, 0.038, 0.024),   # rolled lip
    ]
    rings = []
    for rx, ry_maj, rz_min in rings_spec:
        ring = []
        for si in range(segs):
            ang = 2.0 * math.pi * si / float(segs)
            y = math.cos(ang) * ry_maj
            z = math.sin(ang) * rz_min + rz_min + 0.001
            ring.append(bm.verts.new(Vector((rx, y, z))))
        rings.append(ring)

    # Side walls + base cap (open mouth at +X)
    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for si in range(segs):
            sn = (si + 1) % segs
            bm.faces.new([r0[si], r0[sn], r1[sn], r1[si]])
    bm.faces.new(list(reversed(rings[0])))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv_l = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            co = lp.vert.co
            u = (co.x + 0.044) / 0.090
            v = (math.atan2(co.z - 0.022, co.y) / (2.0 * math.pi)) + 0.5
            lp[uv_l].uv = (u, v)

    mesh = bpy.data.meshes.new("mesh_sf_detritus_paper_cup")
    bm.to_mesh(mesh)
    bm.free()

    mat = bpy.data.materials.get("mat_sf_detritus_cup")
    if mat is None:
        mat, nt, bsdf, _ = pbr._new_material("mat_sf_detritus_cup")
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = 0.86
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.20
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-860, 120)
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep.location = (-640, 120)
        nt.links.new(tc.outputs["UV"], sep.inputs["Vector"])
        # Unbranded kraft sleeve band in middle of off-white paper cup (zero logos/text!)
        s_lo = pbr._map_range(nt, 0.28, 0.33, 0.0, 1.0, clamp=True, loc=(-420, 220))
        nt.links.new(sep.outputs["X"], s_lo.inputs["Value"])
        s_hi = pbr._map_range(nt, 0.68, 0.73, 1.0, 0.0, clamp=True, loc=(-420, 20))
        nt.links.new(sep.outputs["X"], s_hi.inputs["Value"])
        band = pbr._math(nt, "MULTIPLY", clamp=True, loc=(-200, 140))
        nt.links.new(s_lo.outputs["Result"], band.inputs[0])
        nt.links.new(s_hi.outputs["Result"], band.inputs[1])
        mix_c = pbr._mix_rgba(nt, "MIX", 0.0, loc=(40, 140))
        nt.links.new(band.outputs["Value"], mix_c.inputs["Factor"])
        mix_c.inputs["A"].default_value = (0.56, 0.54, 0.50, 1.0)
        mix_c.inputs["B"].default_value = (0.31, 0.22, 0.14, 1.0)
        nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])
        mat["_sf_material_role"] = "detritus_cup"
        mat["_sf_roughness_min"] = 0.86
        mat["_sf_roughness_max"] = 0.86

    mesh.materials.append(mat)
    obj = bpy.data.objects.new("obj_sf_detritus_paper_cup", mesh)
    col.objects.link(obj)
    return col


def _create_twig_cluster_prototype(proto_root: bpy.types.Collection) -> bpy.types.Collection:
    """Tiny cluster of 2 fallen dry SF street-tree twigs (~14–19 cm long, 4 mm dia, smooth UV0)."""
    name = "proto_sf_detritus_twigs"
    existing = bpy.data.collections.get(name)
    if existing is not None and len(existing.objects) > 0:
        return existing

    col = bpy.data.collections.new(name)
    proto_root.children.link(col)

    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")

    def _add_twig(pts: List[Vector], radii: List[float]):
        rings = []
        for idx, (pt, rad) in enumerate(zip(pts, radii)):
            t_dir = (pts[min(len(pts) - 1, idx + 1)] - pts[max(0, idx - 1)]).normalized()
            side = t_dir.cross(Vector((0.0, 0.0, 1.0)))
            if side.length < 1e-4:
                side = Vector((1.0, 0.0, 0.0))
            else:
                side.normalize()
            up = side.cross(t_dir).normalized()
            ring = []
            for k in range(5):
                ang = 2.0 * math.pi * k / 5.0
                ring.append(bm.verts.new(pt + (side * math.cos(ang) + up * math.sin(ang)) * rad))
            rings.append(ring)
        for ri in range(len(rings) - 1):
            r0, r1 = rings[ri], rings[ri + 1]
            u0 = ri / float(len(rings) - 1)
            u1 = (ri + 1) / float(len(rings) - 1)
            for k in range(5):
                kn = (k + 1) % 5
                f = bm.faces.new([r0[k], r0[kn], r1[kn], r1[k]])
                f.smooth = True
                for lp, uv in zip(f.loops, ((u0, k / 5.0), (u0, kn / 5.0), (u1, kn / 5.0), (u1, k / 5.0))):
                    lp[uv_l].uv = uv

    _add_twig(
        [
            Vector((-0.095, -0.012, 0.004)),
            Vector((-0.030, 0.008, 0.005)),
            Vector((0.040, -0.004, 0.004)),
            Vector((0.095, 0.014, 0.003)),
        ],
        [0.0035, 0.0030, 0.0024, 0.0014],
    )
    _add_twig(
        [
            Vector((-0.025, 0.006, 0.005)),
            Vector((0.018, 0.036, 0.006)),
            Vector((0.056, 0.052, 0.004)),
        ],
        [0.0022, 0.0018, 0.0011],
    )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new("mesh_sf_detritus_twigs")
    bm.to_mesh(mesh)
    bm.free()

    mat = bpy.data.materials.get("mat_sf_detritus_twigs")
    if mat is None:
        mat, nt, bsdf, _ = pbr._new_material("mat_sf_detritus_twigs")
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = 0.90
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.16
        try:
            p_bark = cat.resolve_polyhaven("bark_platanus", allow_4k=False)
        except FileNotFoundError:
            p_bark = {}
        tc = nt.nodes.new("ShaderNodeTexCoord")
        t_d = _safe_tex_image(nt, p_bark.get("diff"), "sRGB", tc.outputs["UV"], tier="2k", loc=(-460, 180))
        if t_d is not None:
            mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-160, 180))
            nt.links.new(t_d.outputs["Color"], mul.inputs["A"])
            mul.inputs["B"].default_value = (0.62, 0.56, 0.48, 1.0)
            nt.links.new(mul.outputs["Result"], bsdf.inputs["Base Color"])
        else:
            bsdf.inputs["Base Color"].default_value = (0.14, 0.105, 0.075, 1.0)
        mat["_sf_material_role"] = "detritus_twig"
        mat["_sf_roughness_min"] = 0.90
        mat["_sf_roughness_max"] = 0.90

    mesh.materials.append(mat)
    obj = bpy.data.objects.new("obj_sf_detritus_twigs", mesh)
    obj.visible_shadow = False
    col.objects.link(obj)
    return col


def spawn_micro_detritus(
    scene: bpy.types.Scene,
    target_col: bpy.types.Collection,
    street_objs: Sequence[bpy.types.Object],
    walk_xy: Sequence[Tuple[float, float]],
    *,
    lib: Any = None,
    bvhs: Optional[Dict[str, Optional[BVHTree]]] = None,
    bin_locations: Optional[Sequence[Tuple[float, float, float]]] = None,
    max_pieces: int = 12,
    seed_tag: str = "sf",
) -> Dict[str, Any]:
    """Place sparse realistic gutter paper/cup/twig micro-detritus near bins & curb-toe gutters.

    Strictly enforces `< 15` tiny instanced pieces per 120 m patch (hard-capped at `14`),
    `0` travel-lane asphalt intrusions, `0` ramp intrusions, and `0` walk-path snags.
    """
    cap = max(0, min(int(max_pieces), MAX_DETRITUS_HARD_CAP))
    if cap == 0:
        return {"count": 0, "by_kind": {}, "placed_records": []}

    bvhs = _ensure_bvhs(street_objs, bvhs)
    sidewalk_bvh = bvhs.get("sidewalk")
    gutter_bvh = bvhs.get("gutter")
    curb_face_bvh = bvhs.get("curb_face") or bvhs.get("curb_top")
    asphalt_bvh = bvhs.get("asphalt")
    ramp_bvh = bvhs.get("ramp")
    crosswalk_bvh = bvhs.get("crosswalk")
    driveway_bvh = bvhs.get("driveway")

    proto_root = _ensure_proto_root(scene, lib)
    protos = [
        ("paper_scrap", _create_paper_scrap_prototype(proto_root)),
        ("twig_cluster", _create_twig_cluster_prototype(proto_root)),
        ("paper_cup", _create_crushed_cup_prototype(proto_root)),
    ]

    placed_xy: List[Tuple[float, float]] = []
    placed_records: List[Dict[str, Any]] = []
    by_kind: Dict[str, int] = {}

    def _try_place(zone: str, px: float, py: float, z_hint: float, yaw: float, kind_idx: int) -> bool:
        if len(placed_records) >= cap:
            return False
        if _min_dist_to_walk((px, py), walk_xy) < 1.15:
            return False
        if any(math.hypot(px - qx, py - qy) < 3.2 for qx, qy in placed_xy):
            return False

        target_bvh = sidewalk_bvh if zone == "sidewalk_bin" else gutter_bvh
        if target_bvh is None:
            return False
        loc, nrm = _raycast_down(target_bvh, px, py, z_hint, search_up=18.0)
        if loc is None or (nrm is not None and nrm.z < 0.86):
            return False
        if _near_bvh_xy(ramp_bvh, loc.x, loc.y, loc.z, 1.50):
            return False
        if _near_bvh_xy(crosswalk_bvh, loc.x, loc.y, loc.z, 1.25):
            return False
        if _near_bvh_xy(driveway_bvh, loc.x, loc.y, loc.z, 1.40):
            return False

        # Strict roadway travel-lane separation: never drop detritus onto asphalt travel lanes!
        if zone == "sidewalk_bin":
            if _dist_bvh_xy(asphalt_bvh, loc.x, loc.y, loc.z, search_r=1.5) < 0.45:
                return False
        else:
            # Gutter curb-toe: must sit snugly beside curb face (`<= 0.42 m` from curb, `>= 0.20 m` off asphalt!)
            if curb_face_bvh is not None and _dist_bvh_xy(curb_face_bvh, loc.x, loc.y, loc.z, search_r=2.0) > 0.42:
                return False
            if _dist_bvh_xy(asphalt_bvh, loc.x, loc.y, loc.z, search_r=1.5) < 0.22:
                return False

        dkind, pcol = protos[kind_idx % len(protos)]
        sc = 0.85 + ((_h(f"{seed_tag}_{len(placed_records)}_{dkind}") % 35) / 100.0)
        inst = _spawn_collection_instance(
            f"sf_detritus_{dkind}_{len(placed_records):02d}",
            pcol,
            target_col,
            loc + (nrm * 0.002 if nrm is not None else Vector((0.0, 0.0, 0.002))),
            _slope_aligned_euler(nrm, yaw),
            (sc, sc, sc),
            lib=lib,
        )
        placed_xy.append((loc.x, loc.y))
        by_kind[dkind] = by_kind.get(dkind, 0) + 1
        placed_records.append({
            "name": inst.name,
            "category": "detritus",
            "kind": dkind,
            "zone": zone,
            "pos_xyz": [round(loc.x, 3), round(loc.y, 3), round(loc.z, 3)],
            "radius_m": 0.08,
        })
        return True

    # A. First place 1 tiny scrap/cup tucked near each placed bin (up to half the budget)
    bin_budget = min(cap // 2, 5)
    for bi, (bx, by, bz) in enumerate(bin_locations or []):
        if len(placed_records) >= bin_budget:
            break
        hv = _h(f"{seed_tag}_bin_{bi}")
        for off_idx in range(6):
            ang = (hv % 628) / 100.0 + off_idx * 1.05
            rad = 0.62 + (off_idx % 2) * 0.28
            if _try_place("sidewalk_bin", bx + math.cos(ang) * rad, by + math.sin(ang) * rad, bz + 0.5, ang + 0.7, bi + off_idx):
                break

    # B. Fill remaining budget (strictly <= cap < 15) along gutter curb-toes sampled along the walk corridor
    if gutter_bvh is not None and walk_xy and len(placed_records) < cap:
        stride = max(18, len(walk_xy) // 36)
        for step_i, idx in enumerate(range(10, len(walk_xy), stride)):
            if len(placed_records) >= cap:
                break
            wx, wy = walk_xy[idx]
            hv = _h(f"{seed_tag}_gut_{idx}")
            # Find nearest gutter point within 1.5..6.5 m of walk frame, then pull toward curb toe
            best_g = None
            for probe_r in (2.2, 3.4, 4.8):
                for a_i in range(4):
                    ang = (hv % 314) / 100.0 + a_i * (math.pi * 0.5)
                    qx, qy = wx + math.cos(ang) * probe_r, wy + math.sin(ang) * probe_r
                    gloc, gnrm = _raycast_down(gutter_bvh, qx, qy, 40.0, search_up=100.0)
                    if gloc is not None:
                        # Pull slightly toward curb face so detritus tucks authentically into curb-gutter crease
                        if curb_face_bvh is not None:
                            cloc, _ = _nearest_bvh_pt(curb_face_bvh, gloc.x, gloc.y, gloc.z, search_r=1.5)
                            if cloc is not None:
                                v_to_c = Vector((cloc.x - gloc.x, cloc.y - gloc.y, 0.0))
                                if v_to_c.length > 0.14:
                                    v_to_c.normalize()
                                    gloc = Vector((cloc.x - v_to_c.x * 0.14, cloc.y - v_to_c.y * 0.14, gloc.z))
                        best_g = (gloc.x, gloc.y, gloc.z, ang)
                        break
                if best_g is not None:
                    break
            if best_g is not None:
                gx, gy, gz, gang = best_g
                # Keep paper cups rare (max 3 per 120 m patch; mostly paper slips & dry twigs!)
                k_idx = 2 if (by_kind.get("paper_cup", 0) < 3 and (step_i % 4 == 2)) else (step_i % 2)
                _try_place("gutter_toe", gx, gy, gz + 0.5, gang + 0.4, k_idx)

    return {
        "count": len(placed_records),
        "by_kind": by_kind,
        "placed_records": placed_records,
    }


# ---------------------------------------------------------------------------
# 5. AGED SF STREET SIGNS PLACEMENT HELPER (POSTS + BACKING CHANNELS + PLATES)
# ---------------------------------------------------------------------------

def _create_sign_bolt_prototype(proto_root: bpy.types.Collection) -> bpy.types.Collection:
    """Instanced smooth-shaded domed stainless/galvanized carriage bolt head (protrudes cleanly along -Y)."""
    name = "proto_sf_sign_bolt_head"
    existing = bpy.data.collections.get(name)
    if existing is not None and len(existing.objects) > 0:
        return existing

    col = bpy.data.collections.new(name)
    proto_root.children.link(col)

    bm = bmesh.new()
    segs = 8
    r_wash = 0.0115
    r_dome = 0.0082
    rings = [
        (r_wash, 0.0000),
        (r_wash, -0.0018),
        (r_dome, -0.0022),
        (r_dome * 0.62, -0.0052),
    ]
    v_rings = []
    for rad, yv in rings:
        ring = []
        for si in range(segs):
            a = 2.0 * math.pi * si / float(segs)
            ring.append(bm.verts.new(Vector((math.cos(a) * rad, yv, math.sin(a) * rad))))
        v_rings.append(ring)
    v_tip = bm.verts.new(Vector((0.0, -0.0064, 0.0)))
    for ri in range(len(v_rings) - 1):
        r0, r1 = v_rings[ri], v_rings[ri + 1]
        for si in range(segs):
            sn = (si + 1) % segs
            bm.faces.new([r0[si], r0[sn], r1[sn], r1[si]])
    top_r = v_rings[-1]
    for si in range(segs):
        sn = (si + 1) % segs
        bm.faces.new([top_r[si], top_r[sn], v_tip])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv_l = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            co = lp.vert.co
            lp[uv_l].uv = (co.x / (2.0 * r_wash) + 0.5, co.z / (2.0 * r_wash) + 0.5)

    mesh = bpy.data.meshes.new("mesh_sf_sign_bolt_head")
    bm.to_mesh(mesh)
    bm.free()

    mat = bpy.data.materials.get("mat_sf_sign_bolt_galv")
    if mat is None:
        mat, nt, bsdf, _ = pbr._new_material("mat_sf_sign_bolt_galv")
        bsdf.inputs["Base Color"].default_value = (0.36, 0.37, 0.38, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.84
        bsdf.inputs["Roughness"].default_value = 0.52
        mat["_sf_material_role"] = "oxidized_pole"
        mat["_sf_roughness_min"] = 0.52
        mat["_sf_roughness_max"] = 0.52

    mesh.materials.append(mat)
    obj = bpy.data.objects.new("obj_sf_sign_bolt_head", mesh)
    col.objects.link(obj)
    return col


def place_aged_sf_signs(
    scene: bpy.types.Scene,
    target_col: bpy.types.Collection,
    sign_props: Sequence[dict],
    street_objs: Sequence[bpy.types.Object],
    walk_xy: Sequence[Tuple[float, float]],
    *,
    lib: Any = None,
    bvhs: Optional[Dict[str, Optional[BVHTree]]] = None,
    occupied_xy: Optional[List[Tuple[float, float]]] = None,
    bldg_rings: Optional[Sequence[Tuple[float, float, float, float, float, List[Tuple[float, float]]]]] = None,
    add_backing_channels: bool = True,
    add_bolt_heads: bool = True,
) -> Dict[str, Any]:
    """Place deduplicated aged/weathered SF street signs on matte oxidized poles with backing hardware & bolts.

    Geometry guarantees:
    - Post terminates cleanly `4.5 cm` BELOW the highest mounted sign plate's top edge (zero post poking above!).
    - Plate sits cleanly `+2.0 cm` forward along the printed-face axis (`local -Y`, front face at `-0.070 m`
      vs `signPost` front edge `-0.047 m` -> mathematically ZERO post poke-through!).
    - Galvanized backing channels sit cleanly behind the plate (`-0.067..-0.048 m`) with domed bolt heads on front.
    - Applies `apply_aged_sign_materials(...)` automatically to every post, backing channel, and plate!
    """
    bvhs = _ensure_bvhs(street_objs, bvhs)
    sidewalk_bvh = bvhs.get("sidewalk")
    asphalt_bvh = bvhs.get("asphalt")
    gutter_bvh = bvhs.get("gutter")
    ramp_bvh = bvhs.get("ramp")
    driveway_bvh = bvhs.get("driveway")
    occ = occupied_xy if occupied_xy is not None else []
    brings = bldg_rings or []

    # Group co-located signs within 0.45 m XY onto ONE shared oxidized metal post
    groups: List[List[dict]] = []
    for p in sign_props:
        pos = p.get("pos_xyz") or [0.0, 0.0, 0.0]
        px, py = float(pos[0]), float(pos[1])
        merged = False
        for grp in groups:
            gpos = grp[0].get("pos_xyz") or [0.0, 0.0, 0.0]
            if math.hypot(px - float(gpos[0]), py - float(gpos[1])) < 0.45:
                grp.append(p)
                merged = True
                break
        if not merged:
            groups.append([p])

    post_glb = cat.street_prop_glb("sign_post", near_camera=False)
    post_res = _load_glb_proto_standalone(scene, "swp_sign_post", post_glb, lib=lib) if post_glb else None
    post_native_h = 3.353
    if post_res is not None:
        apply_aged_sign_materials(post_res[0], is_pole=True, wear_seed=11)
        post_native_h = max(1.5, float(post_res[2].z))

    chan_glb = cat.signal_part_glb("signChannel", galvanised=True) if add_backing_channels else None
    chan_res = _load_glb_proto_standalone(scene, "swp_sign_channel", chan_glb, lib=lib, recenter_min_z=False) if chan_glb else None
    if chan_res is not None:
        apply_aged_sign_materials(chan_res[0], is_pole=True, wear_seed=23)

    bolt_col = _create_sign_bolt_prototype(_ensure_proto_root(scene, lib)) if add_bolt_heads else None

    if sign_props and all(p.get('plates') for p in sign_props):
        from modules.inventory_plates import add_inventory
        return add_inventory(scene,target_col,sign_props,lib,post_res,chan_res,bolt_col,occ,sys.modules[__name__])

    posts_n = 0
    plates_n = 0
    channels_n = 0
    bolts_n = 0
    placed_records: List[Dict[str, Any]] = []

    for gi, grp in enumerate(groups):
        p0 = grp[0]
        pid = str(p0.get("id", f"sg{gi}"))
        gx, gy, gz = float(p0["pos_xyz"][0]), float(p0["pos_xyz"][1]), float(p0["pos_xyz"][2])
        yaw = float(p0.get("yaw_rad", 0.0))

        # Strictly ground on sidewalk (never on asphalt or gutter!)
        hit_loc, hit_nrm = _raycast_down(sidewalk_bvh, gx, gy, gz, search_up=5.0)
        if hit_loc is None:
            continue
        if hit_nrm is not None and hit_nrm.z < 0.85:
            continue
        if _min_dist_to_walk((hit_loc.x, hit_loc.y), walk_xy) < 0.80:
            continue
        if _near_bvh_xy(ramp_bvh, hit_loc.x, hit_loc.y, hit_loc.z, 0.70):
            continue
        if _near_bvh_xy(driveway_bvh, hit_loc.x, hit_loc.y, hit_loc.z, 0.90):
            continue
        if _dist_bvh_xy(asphalt_bvh, hit_loc.x, hit_loc.y, hit_loc.z, search_r=1.5) < 0.30:
            continue
        if _dist_bvh_xy(gutter_bvh, hit_loc.x, hit_loc.y, hit_loc.z, search_r=1.5) < 0.18:
            continue
        if brings and _dist_point_to_bldg_rings(hit_loc.x, hit_loc.y, brings) < 0.35:
            continue

        # Pre-resolve stacked plates so post height terminates cleanly BELOW highest plate top edge!
        grp_sorted = sorted(grp, key=lambda item: float(item.get("height_m") or 2.4), reverse=True)
        resolved_plates = []
        cur_top_z = 2.94
        for pi, item in enumerate(grp_sorted):
            iid = str(item.get("id", f"{pid}_{pi}"))
            hv = _h(iid)
            w_mod = hv % 20
            wear_choice = "rusty" if w_mod < 11 else ("battered" if w_mod < 18 else "clean")
            s_glb = cat.street_sign_glb(item.get("subtype") or "no_parking", wear=wear_choice)
            if not s_glb:
                continue
            sres = _load_glb_proto_standalone(scene, f"swp_sign_{s_glb.stem}", s_glb, lib=lib)
            if sres is None:
                continue
            apply_aged_sign_materials(sres[0], is_pole=False, allow_sticker_residue=True, wear_seed=hv)
            plate_w = max(0.24, float(sres[2].x))
            plate_h = max(0.16, float(sres[2].z))
            plate_bot_z = max(1.65, cur_top_z - plate_h)
            resolved_plates.append((iid, sres[0], plate_w, plate_h, plate_bot_z))
            cur_top_z = plate_bot_z - 0.045

        if not resolved_plates:
            continue

        sign_zrot = yaw + math.pi * 0.5
        # Sign plate printed art sits at `local Y = -0.0502` facing `local -Y` (`+sin(zrot), -cos(zrot)`).
        # Offset plate `+0.020 m` forward along `face_fwd` (`local -Y`) -> front face at `-0.0702 m`
        # vs `signPost-v2.glb` frontmost face at `-0.0466 m` (2.36 cm clean clearance, ZERO poke-through!).
        face_fwd = Vector((math.sin(sign_zrot), -math.cos(sign_zrot), 0.0))

        top_plate_top_z = max(pb + ph for _iid, _col, _pw, ph, pb in resolved_plates)
        post_embed_m = 0.05
        # Terminate post cleanly 4.5 cm below top edge of highest mounted plate!
        post_target_top_z = max(1.90, top_plate_top_z - 0.045)
        post_scale_z = max(0.50, min(1.0, (post_target_top_z + post_embed_m) / post_native_h))

        if post_res is not None:
            p_inst = _spawn_collection_instance(
                f"sf_sign_post_{pid}",
                post_res[0],
                target_col,
                hit_loc - Vector((0.0, 0.0, post_embed_m)),
                Euler((0.0, 0.0, sign_zrot)),
                (1.0, 1.0, post_scale_z),
                lib=lib,
            )
            posts_n += 1
            placed_records.append({
                "name": p_inst.name,
                "category": "sign_post",
                "kind": "sign_post",
                "zone": "sidewalk",
                "pos_xyz": [round(hit_loc.x, 3), round(hit_loc.y, 3), round(hit_loc.z, 3)],
                "radius_m": 0.05,
                "post_top_z_rel": round(post_scale_z * post_native_h - post_embed_m, 3),
                "top_plate_top_z_rel": round(top_plate_top_z, 3),
            })
        occ.append((hit_loc.x, hit_loc.y))

        for iid, scol, plate_w, plate_h, plate_bot_z in resolved_plates:
            plate_pos = hit_loc + face_fwd * 0.020 + Vector((0.0, 0.0, plate_bot_z))
            _spawn_collection_instance(
                f"sf_sign_plate_{iid}",
                scol,
                target_col,
                plate_pos,
                Euler((0.0, 0.0, sign_zrot)),
                lib=lib,
            )
            plates_n += 1

            # Galvanized backing mounting channels cleanly behind galvanized plate back (`-0.0682..-0.0485 m`)
            if chan_res is not None and plate_w >= 0.45:
                ch_len = plate_w * 0.80
                for frac_z in (0.28, 0.72):
                    ch_pos = hit_loc + face_fwd * 0.0675 + Vector((0.0, 0.0, plate_bot_z + plate_h * frac_z))
                    _spawn_collection_instance(
                        f"sf_sign_chan_{iid}_{int(frac_z * 100)}",
                        chan_res[0],
                        target_col,
                        ch_pos,
                        Euler((0.0, 0.0, sign_zrot)),
                        (ch_len, 1.0, 1.0),
                        lib=lib,
                    )
                    channels_n += 1

            # Two domed stainless/galvanized carriage bolt heads cleanly seated on front face (`-0.0702 m`)
            if bolt_col is not None:
                for frac_z in (0.28, 0.72):
                    b_pos = hit_loc + face_fwd * 0.0704 + Vector((0.0, 0.0, plate_bot_z + plate_h * frac_z))
                    _spawn_collection_instance(
                        f"sf_sign_bolt_{iid}_{int(frac_z * 100)}",
                        bolt_col,
                        target_col,
                        b_pos,
                        Euler((0.0, 0.0, sign_zrot)),
                        lib=lib,
                    )
                    bolts_n += 1

    return {
        "sign_posts": posts_n,
        "sign_plates": plates_n,
        "backing_channels": channels_n,
        "bolt_heads": bolts_n,
        "placed_records": placed_records,
    }


# ---------------------------------------------------------------------------
# 6. UNIFIED SF STREET FURNITURE, GRATES, HYDRANTS, METERS & DETRITUS DRESSER
# ---------------------------------------------------------------------------

def _sidewalk_tangent_and_street_dir(
    loc: Vector,
    asphalt_bvh: Optional[BVHTree],
    curb_bvh: Optional[BVHTree],
) -> Tuple[float, Vector]:
    """Return `(yaw_face_street, to_street_unit_xy)` so local `+Y` points toward the roadway/curb."""
    ref_bvh = curb_bvh or asphalt_bvh
    if ref_bvh is not None:
        near_p, _ = _nearest_bvh_pt(ref_bvh, loc.x, loc.y, loc.z, search_r=8.0)
        if near_p is not None:
            v = Vector((near_p.x - loc.x, near_p.y - loc.y, 0.0))
            if v.length > 0.05:
                v.normalize()
                # Local +Y points along `v` when Z rotation is `atan2(v.y, v.x) - pi/2`
                return math.atan2(v.y, v.x) - math.pi * 0.5, v
    return 0.0, Vector((0.0, 1.0, 0.0))


def _harvest_sidewalk_back_candidates(
    street_objs: Sequence[bpy.types.Object],
    bvhs: Dict[str, Optional[BVHTree]],
    bldg_rings: Sequence[Tuple[float, float, float, float, float, List[Tuple[float, float]]]],
    walk_xy: Sequence[Tuple[float, float]],
) -> Tuple[List[Tuple[float, float, float, float]], List[Tuple[float, float, float, float]]]:
    """Harvest clean `(x, y, z, yaw_face_street)` candidates for wall/back-sidewalk AND curb-furnishing zones.

    Works reliably even when `buildings.json` has few footprints (e.g., world_only exports)!
    """
    sidewalk_bvh = bvhs.get("sidewalk")
    asphalt_bvh = bvhs.get("asphalt")
    curb_bvh = bvhs.get("curb_face") or bvhs.get("curb_top")

    wall_cands: List[Tuple[float, float, float, float]] = []
    curb_cands: List[Tuple[float, float, float, float]] = []

    # 1. Building wall frontages (ideal for Recology carts & utility cabinets)
    for _minx, _maxx, _miny, _maxy, _ztop, ring in bldg_rings:
        n = len(ring)
        for i in range(n):
            x0, y0 = ring[i]
            x1, y1 = ring[(i + 1) % n]
            sl = math.hypot(x1 - x0, y1 - y0)
            if sl < 3.5:
                continue
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            dw = _min_dist_to_walk((mx, my), walk_xy)
            if not (2.0 <= dw <= 72.0):
                continue
            tx, ty = (x1 - x0) / sl, (y1 - y0) / sl
            nx, ny = ty, -tx
            for sign in (1.0, -1.0):
                cx, cy = mx + nx * sign * 0.82, my + ny * sign * 0.82
                if _dist_point_to_bldg_rings(cx, cy, bldg_rings) < 0.55:
                    continue
                loc, nrm = _raycast_down(sidewalk_bvh, cx, cy, 40.0, search_up=100.0)
                if loc is not None and (nrm is None or nrm.z > 0.88):
                    yaw_st, _ = _sidewalk_tangent_and_street_dir(loc, asphalt_bvh, curb_bvh)
                    wall_cands.append((loc.x, loc.y, loc.z, yaw_st))
                    break

    # 2. Direct sidewalk mesh sampling (fallback back-edge & curb-edge furnishing strip)
    sw_objs = [o for o in street_objs if o.type == "MESH" and o.data and "sidewalk" in o.name.lower()]
    for sw in sw_objs:
        mw = sw.matrix_world
        polys = sw.data.polygons
        stride = max(1, len(polys) // 260)
        for pi in range(0, len(polys), stride):
            c = mw @ polys[pi].center
            dw = _min_dist_to_walk((c.x, c.y), walk_xy)
            if not (1.15 <= dw <= 78.0):
                continue
            d_asph = _dist_bvh_xy(asphalt_bvh, c.x, c.y, c.z, search_r=5.0)
            yaw_st, _ = _sidewalk_tangent_and_street_dir(c, asphalt_bvh, curb_bvh)
            if 0.65 <= d_asph <= 1.35:
                curb_cands.append((c.x, c.y, c.z, yaw_st))
            elif 1.85 <= d_asph <= 4.20:
                wall_cands.append((c.x, c.y, c.z, yaw_st))

    return wall_cands, curb_cands


def _load_hydrant_variants(
    scene: bpy.types.Scene,
    lib: Any = None,
) -> Tuple[Optional[bpy.types.Collection], Optional[bpy.types.Collection]]:
    """Load real `sfAwssHydrant-v1.glb` once and build yellow/white-top (primary) + AWSS white/blue variants."""
    hyd_glb = cat.street_prop_glb("hydrant", near_camera=False)
    if hyd_glb is None:
        return None, None
    base_res = _load_glb_proto_standalone(scene, "swp_hydrant_yellow_white", hyd_glb, lib=lib)
    if base_res is None:
        return None, None
    col_yellow = base_res[0]
    apply_weathered_hydrant_materials(col_yellow, variant="yellow_white_top")

    # Zero-extra-mesh-RAM AWSS white/blue secondary variant sharing exact mesh datablocks
    awss_name = "proto_swp_hydrant_awss_wb"
    col_awss = bpy.data.collections.get(awss_name)
    if col_awss is None or len(col_awss.objects) == 0:
        proto_root = _ensure_proto_root(scene, lib)
        col_awss = bpy.data.collections.new(awss_name)
        proto_root.children.link(col_awss)
        for src in col_yellow.objects:
            if src.type != "MESH":
                continue
            dup = src.copy()
            dup.parent = None
            dup.matrix_world = src.matrix_world.copy()
            col_awss.objects.link(dup)
        _clone_materials_for_variant(col_awss, "awss_wb")
        apply_weathered_hydrant_materials(col_awss, variant="awss_white_blue")

    return col_yellow, col_awss


def dress_street_furniture(
    scene: bpy.types.Scene,
    target_col: bpy.types.Collection,
    props_json: dict,
    street_objs: Sequence[bpy.types.Object],
    walk_xy: Sequence[Tuple[float, float]],
    *,
    buildings_json: Optional[dict] = None,
    geometry_2d: Optional[dict] = None,
    lib: Any = None,
    bvhs: Optional[Dict[str, Optional[BVHTree]]] = None,
    occupied_xy: Optional[List[Tuple[float, float]]] = None,
    include_detritus: bool = True,
    max_detritus: int = 12,
) -> Dict[str, Any]:
    """Place & matte-weather SF street furniture, hydrants, meters, storm grates, cabinets & micro-detritus.

    All placements enforce:
    - `0` roadway travel-lane / ramp / driveway intrusions
    - `0` walk-path capsule snags (`>= 1.00 m` furniture, `>= 0.90 m` grates, `>= 1.15 m` detritus)
    - Parking meters strictly on NON-RED curbside bays (`>= 1.65 m` away from red curbs!)
    - Cast-iron storm-drain catch-basin grates recessed tangentially inside `street_gutter` near corners
      (never overlapping ramps or crosswalks!)
    - Matte weathered Recology bins & Bigbelly stations (`roughness 0.64–0.82`, `Metallic = 0.0`)
    - Chipped-paint yellow/white-top SF fire hydrants + traffic-control cabinets (`cabinet-v1.glb` +
      `pullBox-v1.glb`) + subtle bus-stop flags & corner bollards
    - Restrained urban micro-detritus (`< 15` tiny instanced scraps per 120 m patch)
    """
    bvhs = _ensure_bvhs(street_objs, bvhs)
    sidewalk_bvh = bvhs.get("sidewalk")
    asphalt_bvh = bvhs.get("asphalt")
    gutter_bvh = bvhs.get("gutter")
    curb_face_bvh = bvhs.get("curb_face")
    curb_top_bvh = bvhs.get("curb_top")
    red_curb_bvh = bvhs.get("red_curb")
    ramp_bvh = bvhs.get("ramp")
    driveway_bvh = bvhs.get("driveway")
    crosswalk_bvh = bvhs.get("crosswalk")

    bldg_rings = _extract_bldg_rings(buildings_json)
    occ = occupied_xy if occupied_xy is not None else []
    j_centers = [
        (float(jc[0]), float(jc[1]))
        for jc in ((geometry_2d or {}).get("junction_centers") or [])
        if len(jc) >= 2
    ]

    # Derive fallback corner anchors from signal poles if `geometry_2d.junction_centers` wasn't passed
    signal_anchors: List[Tuple[float, float, float]] = []
    for p in props_json.get("props") or []:
        k = (p.get("kind") or "").lower()
        if k in ("signal", "signal_pole", "signal_mast_arm"):
            pos = p.get("pos_xyz") or [0.0, 0.0, 0.0]
            signal_anchors.append((float(pos[0]), float(pos[1]), float(pos[2])))
    if not j_centers and signal_anchors:
        for sx, sy, _sz in signal_anchors:
            if not any(math.hypot(sx - jx, sy - jy) < 18.0 for jx, jy in j_centers):
                j_centers.append((sx, sy))

    counts: Dict[str, int] = {}
    placed_records: List[Dict[str, Any]] = []
    bin_locations: List[Tuple[float, float, float]] = []

    def bump(k: str, n: int = 1):
        counts[k] = counts.get(k, 0) + n

    def _sidewalk_spot_ok(
        x: float,
        y: float,
        z_hint: float,
        *,
        min_walk: float = 1.05,
        min_occ: float = 2.0,
        min_asphalt: float = 0.52,
        min_gutter: float = 0.28,
        min_ramp: float = 1.45,
        min_driveway: float = 1.65,
        min_bldg: float = 0.55,
        exclude_red_curb: float = 0.0,
    ) -> Optional[Tuple[Vector, Optional[Vector]]]:
        if sidewalk_bvh is None:
            return None
        if _min_dist_to_walk((x, y), walk_xy) < min_walk:
            return None
        if any(math.hypot(x - ox, y - oy) < min_occ for ox, oy in occ):
            return None
        if bldg_rings and _dist_point_to_bldg_rings(x, y, bldg_rings) < min_bldg:
            return None
        loc, nrm = _raycast_down(sidewalk_bvh, x, y, z_hint, search_up=18.0)
        if loc is None or (nrm is not None and nrm.z < 0.87):
            return None
        if _dist_bvh_xy(asphalt_bvh, loc.x, loc.y, loc.z, search_r=2.5) < min_asphalt:
            return None
        if _dist_bvh_xy(gutter_bvh, loc.x, loc.y, loc.z, search_r=2.0) < min_gutter:
            return None
        if _near_bvh_xy(ramp_bvh, loc.x, loc.y, loc.z, min_ramp):
            return None
        if _near_bvh_xy(driveway_bvh, loc.x, loc.y, loc.z, min_driveway):
            return None
        if exclude_red_curb > 0.0 and _near_bvh_xy(red_curb_bvh, loc.x, loc.y, loc.z, exclude_red_curb):
            return None
        return loc, nrm

    def _footprint_on_sidewalk(loc: Vector, yaw: float, half_x: float, half_y: float) -> bool:
        """Verify all 4 base corners of wide rectangular street furniture rest cleanly on `sidewalk_bvh`."""
        if sidewalk_bvh is None:
            return False
        ca, sa = math.cos(yaw), math.sin(yaw)
        for sx in (-half_x, half_x):
            for sy in (-half_y, half_y):
                kx = loc.x + ca * sx - sa * sy
                ky = loc.y + sa * sx + ca * sy
                kh, kn = _raycast_down(sidewalk_bvh, kx, ky, loc.z + 0.8, search_up=2.0)
                if kh is None or abs(kh.z - loc.z) > 0.18 or (kn is not None and kn.z < 0.84):
                    return False
                if _dist_bvh_xy(asphalt_bvh, kx, ky, kh.z, search_r=1.5) < 0.25:
                    return False
                if _near_bvh_xy(ramp_bvh, kx, ky, kh.z, 0.90):
                    return False
                if _min_dist_to_walk((kx, ky), walk_xy) < 0.82:
                    return False
                if bldg_rings and _dist_point_to_bldg_rings(kx, ky, bldg_rings) < 0.12:
                    return False
        return True

    wall_cands, curb_cands = _harvest_sidewalk_back_candidates(street_objs, bvhs, bldg_rings, walk_xy)

    # ------------------------------------------------------------------
    # 1. WEATHERED SF FIRE HYDRANTS (yellow/white-top chipped paint + AWSS)
    # ------------------------------------------------------------------
    hyd_yellow, hyd_awss = _load_hydrant_variants(scene, lib=lib)
    placed_hyds: List[Tuple[float, float]] = []
    if hyd_yellow is not None and sidewalk_bvh is not None:
        # Corner hydrants near junctions first
        for ji, (jx, jy) in enumerate(j_centers):
            placed_j = False
            for a_deg in (32, 122, 212, 302, 76, 166, 256, 346):
                rad = math.radians(a_deg + ji * 19)
                for dist_h in (9.0, 11.2, 13.4, 15.8):
                    hx, hy = jx + math.cos(rad) * dist_h, jy + math.sin(rad) * dist_h
                    if any(math.hypot(hx - px, hy - py) < 24.0 for px, py in placed_hyds):
                        continue
                    spot = _sidewalk_spot_ok(hx, hy, 40.0, min_walk=1.08, min_occ=2.2, min_asphalt=0.55, min_ramp=1.45, min_driveway=1.65, min_bldg=1.05)
                    if spot is None:
                        continue
                    loc, _ = spot
                    # Ensure hydrant stays in the curb-side furnishing zone (<= 1.85 m from asphalt)
                    if _dist_bvh_xy(asphalt_bvh, loc.x, loc.y, loc.z, search_r=3.0) > 1.85:
                        continue
                    yaw_st, _ = _sidewalk_tangent_and_street_dir(loc, asphalt_bvh, curb_face_bvh or curb_top_bvh)
                    pcol = hyd_awss if (hyd_awss is not None and (len(placed_hyds) % 4 == 3)) else hyd_yellow
                    inst = _spawn_collection_instance(
                        f"sf_hydrant_{len(placed_hyds):02d}",
                        pcol,
                        target_col,
                        loc - Vector((0.0, 0.0, 0.025)),
                        Euler((0.0, 0.0, yaw_st)),
                        lib=lib,
                    )
                    placed_hyds.append((loc.x, loc.y))
                    occ.append((loc.x, loc.y))
                    placed_records.append({
                        "name": inst.name,
                        "category": "furniture",
                        "kind": "hydrant",
                        "zone": "sidewalk",
                        "pos_xyz": [round(loc.x, 3), round(loc.y, 3), round(loc.z, 3)],
                        "radius_m": 0.28,
                    })
                    bump("hydrants")
                    placed_j = True
                    break
                if placed_j:
                    break

        # Mid-block curb-side hydrants so even sparse-junction corridors always carry authentic SF hydrants
        for ci, (cx, cy, cz, yaw_st) in enumerate(curb_cands):
            if len(placed_hyds) >= 6:
                break
            if any(math.hypot(cx - px, cy - py) < 34.0 for px, py in placed_hyds):
                continue
            spot = _sidewalk_spot_ok(cx, cy, cz + 0.5, min_walk=1.10, min_occ=2.4, min_asphalt=0.55, min_ramp=1.50, min_driveway=1.70, min_bldg=1.05)
            if spot is None:
                continue
            loc, _ = spot
            pcol = hyd_awss if (hyd_awss is not None and (len(placed_hyds) % 4 == 3)) else hyd_yellow
            inst = _spawn_collection_instance(
                f"sf_hydrant_{len(placed_hyds):02d}",
                pcol,
                target_col,
                loc - Vector((0.0, 0.0, 0.025)),
                Euler((0.0, 0.0, yaw_st)),
                lib=lib,
            )
            placed_hyds.append((loc.x, loc.y))
            occ.append((loc.x, loc.y))
            placed_records.append({
                "name": inst.name,
                "category": "furniture",
                "kind": "hydrant",
                "zone": "sidewalk",
                "pos_xyz": [round(loc.x, 3), round(loc.y, 3), round(loc.z, 3)],
                "radius_m": 0.28,
            })
            bump("hydrants")

    # ------------------------------------------------------------------
    # 2. RECESSED 3D CAST-IRON STORM-DRAIN CATCH-BASIN GRATES IN GUTTERS
    # ------------------------------------------------------------------
    proto_root = _ensure_proto_root(scene, lib)
    grate_col = create_storm_drain_grate_prototype(proto_root)
    placed_grates: List[Tuple[float, float]] = []
    if gutter_bvh is not None:
        # Build corner-prioritized gutter candidates from `street_gutter` polygons near junctions
        g_objs = [o for o in street_objs if o.type == "MESH" and o.data and "gutter" in o.name.lower()]
        grate_cands: List[Tuple[float, Vector]] = []
        for gobj in g_objs:
            mw = gobj.matrix_world
            polys = gobj.data.polygons
            stride = max(1, len(polys) // 450)
            for pi in range(0, len(polys), stride):
                c = mw @ polys[pi].center
                if j_centers:
                    dj = min(math.hypot(c.x - jx, c.y - jy) for jx, jy in j_centers)
                    if not (5.0 <= dj <= 20.0):
                        continue
                    score = abs(dj - 9.5) + 0.15 * _min_dist_to_walk((c.x, c.y), walk_xy)
                else:
                    dw = _min_dist_to_walk((c.x, c.y), walk_xy)
                    if dw > 45.0:
                        continue
                    score = dw
                grate_cands.append((score, c))
        grate_cands.sort(key=lambda t: t[0])

        curb_ref_bvh = curb_face_bvh or curb_top_bvh
        for _sc, cand_c in grate_cands:
            if len(placed_grates) >= 8:
                break
            if any(math.hypot(cand_c.x - gx, cand_c.y - gy) < 10.5 for gx, gy in placed_grates):
                continue
            if _min_dist_to_walk((cand_c.x, cand_c.y), walk_xy) < 0.95:
                continue
            loc_g, nrm_g = _raycast_down(gutter_bvh, cand_c.x, cand_c.y, cand_c.z + 1.0, search_up=3.0)
            if loc_g is None or nrm_g is None or nrm_g.z < 0.88:
                continue
            # STRICT: NEVER overlap curb ramps, crosswalks, or driveway aprons!
            if _near_bvh_xy(ramp_bvh, loc_g.x, loc_g.y, loc_g.z, 1.65):
                continue
            if _near_bvh_xy(crosswalk_bvh, loc_g.x, loc_g.y, loc_g.z, 1.25):
                continue
            if _near_bvh_xy(driveway_bvh, loc_g.x, loc_g.y, loc_g.z, 1.40):
                continue

            # Center grate cleanly inside the 0.61 m gutter pan & align local +X EXACTLY tangent to curb!
            to_curb = Vector((0.0, 1.0, 0.0))
            if curb_ref_bvh is not None:
                cloc, _ = _nearest_bvh_pt(curb_ref_bvh, loc_g.x, loc_g.y, loc_g.z, search_r=1.5)
                if cloc is None:
                    continue
                v_c = Vector((cloc.x - loc_g.x, cloc.y - loc_g.y, 0.0))
                if v_c.length < 0.05:
                    continue
                to_curb = v_c.normalized()
                # Place grate center 0.25 m out from curb face -> inner edge 0.06 m from curb, outer edge 0.44 m (inside 0.61 m pan!)
                cx = cloc.x - to_curb.x * 0.25
                cy = cloc.y - to_curb.y * 0.25
                loc_g2, nrm_g2 = _raycast_down(gutter_bvh, cx, cy, loc_g.z + 1.0, search_up=3.0)
                if loc_g2 is None or nrm_g2 is None or nrm_g2.z < 0.88:
                    continue
                loc_g, nrm_g = loc_g2, nrm_g2

            tang = Vector((-to_curb.y, to_curb.x, 0.0)).normalized()
            yaw_tang = math.atan2(tang.y, tang.x)

            # Verify ALL 4 corners of the 0.66 × 0.38 m grate hit `gutter_bvh` and stay off ramps/asphalt/sidewalk!
            corners_ok = True
            for sx in (-0.31, 0.31):
                for sy in (-0.17, 0.17):
                    kx = loc_g.x + tang.x * sx + to_curb.x * sy
                    ky = loc_g.y + tang.y * sx + to_curb.y * sy
                    kh, _ = _raycast_down(gutter_bvh, kx, ky, loc_g.z + 0.5, search_up=1.5)
                    if kh is None or abs(kh.z - loc_g.z) > 0.12:
                        corners_ok = False
                        break
                    if _near_bvh_xy(ramp_bvh, kx, ky, kh.z, 1.15):
                        corners_ok = False
                        break
                if not corners_ok:
                    break
            if not corners_ok:
                continue

            # Re-verify center distance from asphalt travel lane (must sit inside gutter pan, not on travel lane!)
            if _dist_bvh_xy(asphalt_bvh, loc_g.x, loc_g.y, loc_g.z, search_r=1.0) < 0.22:
                continue

            inst = _spawn_collection_instance(
                f"sf_storm_grate_{len(placed_grates):02d}",
                grate_col,
                target_col,
                loc_g,
                _slope_aligned_euler(nrm_g, yaw_tang),
                lib=lib,
            )
            placed_grates.append((loc_g.x, loc_g.y))
            placed_records.append({
                "name": inst.name,
                "category": "storm_grate",
                "kind": "storm_drain_grate",
                "zone": "gutter",
                "pos_xyz": [round(loc_g.x, 3), round(loc_g.y, 3), round(loc_g.z, 3)],
                "radius_m": 0.28,
            })
            bump("storm_drains")

    # ------------------------------------------------------------------
    # 3. PARKING METERS ALONG NON-RED CURBSIDE PARKING BAYS
    # ------------------------------------------------------------------
    meter_glb = cat.street_prop_glb("parking_meter", near_camera=False)
    meter_res = _load_glb_proto_standalone(scene, "swp_parking_meter", meter_glb, lib=lib) if meter_glb else None
    if meter_res is not None:
        apply_weathered_furniture_materials(meter_res[0], kind="parking_meter")

    placed_meters: List[Tuple[float, float]] = []
    if meter_res is not None and sidewalk_bvh is not None:
        for bay in props_json.get("parking_bays") or []:
            bkind = (bay.get("kind") or "").lower()
            if "parallel" not in bkind:
                continue
            if len(placed_meters) >= 16:
                break
            bid = str(bay.get("id", "0"))
            if (_h(f"swp_m_{bid}") % 3) != 0:
                continue
            pos = bay.get("pos_xyz") or [0.0, 0.0, 0.0]
            bx, by, bz = float(pos[0]), float(pos[1]), float(pos[2])
            # Strictly skip bays beside red no-parking curbs!
            if _near_bvh_xy(red_curb_bvh, bx, by, bz, 2.8):
                continue

            long_v = _bay_long_dir_xy(bay)
            lat_v = Vector((-long_v.y, long_v.x, 0.0))
            found = None
            for d_lat in (2.25, 2.55, 2.85):
                for side in (1.0, -1.0):
                    mx = bx + lat_v.x * side * d_lat
                    my = by + lat_v.y * side * d_lat
                    if any(math.hypot(mx - px, my - py) < 12.0 for px, py in placed_meters):
                        continue
                    spot = _sidewalk_spot_ok(
                        mx, my, bz + 0.35,
                        min_walk=1.05,
                        min_occ=1.85,
                        min_asphalt=0.45,
                        min_gutter=0.22,
                        min_ramp=1.45,
                        min_driveway=1.65,
                        min_bldg=0.85,
                        exclude_red_curb=1.65,
                    )
                    if spot is not None:
                        found = spot[0]
                        break
                if found is not None:
                    break

            if found is None:
                continue
            yaw_st, _ = _sidewalk_tangent_and_street_dir(found, asphalt_bvh, curb_face_bvh or curb_top_bvh)
            inst = _spawn_collection_instance(
                f"sf_parking_meter_{bid}",
                meter_res[0],
                target_col,
                found - Vector((0.0, 0.0, 0.03)),
                Euler((0.0, 0.0, yaw_st)),
                lib=lib,
            )
            placed_meters.append((found.x, found.y))
            occ.append((found.x, found.y))
            placed_records.append({
                "name": inst.name,
                "category": "furniture",
                "kind": "parking_meter",
                "zone": "sidewalk",
                "pos_xyz": [round(found.x, 3), round(found.y, 3), round(found.z, 3)],
                "radius_m": 0.16,
            })
            bump("parking_meters")

    # ------------------------------------------------------------------
    # 4. MATTE WEATHERED RECOLOGY CARTS & BIGBELLY / WASTE BINS
    # ------------------------------------------------------------------
    rec_glb = cat.street_prop_glb("recology_carts", near_camera=False)
    rec_res = _load_glb_proto_standalone(scene, "swp_recology_carts", rec_glb, lib=lib) if rec_glb else None
    if rec_res is not None:
        apply_matte_recology_bin_materials(rec_res[0])

    bb_glb = cat.street_prop_glb("waste_bin", near_camera=False)
    bb_res = _load_glb_proto_standalone(scene, "swp_waste_bin", bb_glb, lib=lib) if bb_glb else None
    if bb_res is not None:
        apply_matte_recology_bin_materials(bb_res[0])

    # Sort wall candidates deterministically by walk proximity (3..55 m)
    wall_sorted = sorted(wall_cands, key=lambda c: abs(_min_dist_to_walk((c[0], c[1]), walk_xy) - 16.0))
    curb_sorted = sorted(curb_cands, key=lambda c: abs(_min_dist_to_walk((c[0], c[1]), walk_xy) - 14.0))

    if rec_res is not None and sidewalk_bvh is not None:
        placed_rec = 0
        cart_half_length, cart_half_depth = 0.92, 0.39
        wall_clearance = 0.55
        for cx, cy, cz, yaw_st in wall_sorted:
            if placed_rec >= 4:
                break
            # Residential carts occupy frontage. Synthetic back-edge samples
            # on a wide plaza or park trail do not imply a serviceable wall.
            wall_distance = _dist_point_to_bldg_rings(cx, cy, bldg_rings)
            if not wall_clearance <= wall_distance <= wall_clearance + cart_half_depth:
                continue
            spot = _sidewalk_spot_ok(
                cx, cy, cz + 0.5,
                min_walk=1.85,
                min_occ=4.5,
                min_asphalt=0.95,
                min_gutter=0.70,
                min_ramp=1.80,
                min_driveway=2.20,
                min_bldg=wall_clearance,
            )
            if spot is None:
                continue
            loc, _ = spot
            if not _footprint_on_sidewalk(loc, yaw_st, cart_half_length, cart_half_depth):
                continue
            inst = _spawn_collection_instance(
                f"sf_recology_carts_{placed_rec:02d}",
                rec_res[0],
                target_col,
                loc - Vector((0.0, 0.0, 0.015)),
                Euler((0.0, 0.0, yaw_st)),
                lib=lib,
            )
            occ.append((loc.x, loc.y))
            bin_locations.append((loc.x, loc.y, loc.z))
            placed_records.append({
                "name": inst.name,
                "category": "furniture",
                "kind": "recology_carts",
                "zone": "sidewalk",
                "pos_xyz": [round(loc.x, 3), round(loc.y, 3), round(loc.z, 3)],
                "radius_m": 0.85,
            })
            bump("recology_carts")
            placed_rec += 1

    if bb_res is not None and sidewalk_bvh is not None:
        placed_bb = 0
        for cx, cy, cz, yaw_st in curb_sorted + wall_sorted:
            if placed_bb >= 3:
                break
            spot = _sidewalk_spot_ok(
                cx, cy, cz + 0.5,
                min_walk=1.45,
                min_occ=5.5,
                min_asphalt=0.72,
                min_gutter=0.45,
                min_ramp=1.65,
                min_driveway=2.00,
                min_bldg=0.65,
            )
            if spot is None:
                continue
            loc, _ = spot
            if not _footprint_on_sidewalk(loc, yaw_st, 0.64, 0.38):
                continue
            inst = _spawn_collection_instance(
                f"sf_waste_bin_{placed_bb:02d}",
                bb_res[0],
                target_col,
                loc - Vector((0.0, 0.0, 0.02)),
                Euler((0.0, 0.0, yaw_st)),
                lib=lib,
            )
            occ.append((loc.x, loc.y))
            bin_locations.append((loc.x, loc.y, loc.z))
            placed_records.append({
                "name": inst.name,
                "category": "furniture",
                "kind": "waste_bin",
                "zone": "sidewalk",
                "pos_xyz": [round(loc.x, 3), round(loc.y, 3), round(loc.z, 3)],
                "radius_m": 0.55,
            })
            bump("waste_bins")
            placed_bb += 1

    # ------------------------------------------------------------------
    # 5. TRAFFIC-CONTROL CABINETS (`cabinet-v1.glb` + `pullBox-v1.glb`) & UTILITY BOXES
    # ------------------------------------------------------------------
    cab_glb = cat.signal_part_glb("cabinet", galvanised=False)
    cab_res = _load_glb_proto_standalone(scene, "swp_traffic_cabinet", cab_glb, lib=lib) if cab_glb else None
    if cab_res is not None:
        apply_weathered_furniture_materials(cab_res[0], kind="traffic_cabinet")

    pbox_glb = cat.signal_part_glb("pullBox", galvanised=False)
    pbox_res = _load_glb_proto_standalone(scene, "swp_pull_box", pbox_glb, lib=lib, recenter_min_z=False) if pbox_glb else None
    if pbox_res is not None:
        apply_weathered_furniture_materials(pbox_res[0], kind="pull_box")

    util_glb = cat.street_prop_glb("utility_box", near_camera=False)
    util_res = _load_glb_proto_standalone(scene, "swp_utility_box", util_glb, lib=lib) if util_glb else None
    if util_res is not None:
        apply_weathered_furniture_materials(util_res[0], kind="utility_box")

    placed_cabs: List[Tuple[float, float]] = []
    if cab_res is not None and sidewalk_bvh is not None:
        # Place McCain MSF60 traffic controller cabinets near signalized intersections
        cab_anchors = signal_anchors[:10] if signal_anchors else [(jx, jy, 40.0) for jx, jy in j_centers[:3]]
        for ai, (ax, ay, az) in enumerate(cab_anchors):
            if len(placed_cabs) >= 2:
                break
            if any(math.hypot(ax - px, ay - py) < 28.0 for px, py in placed_cabs):
                continue
            found_cab = None
            for rad_off in (2.2, 3.2, 4.4):
                for a_deg in (0, 60, 120, 180, 240, 300):
                    ang = math.radians(a_deg + ai * 23)
                    qx, qy = ax + math.cos(ang) * rad_off, ay + math.sin(ang) * rad_off
                    spot = _sidewalk_spot_ok(
                        qx, qy, az + 1.0,
                        min_walk=1.55,
                        min_occ=2.4,
                        min_asphalt=0.80,
                        min_gutter=0.55,
                        min_ramp=1.75,
                        min_driveway=2.00,
                        min_bldg=0.70,
                    )
                    if spot is not None:
                        found_cab = spot
                        break
                if found_cab is not None:
                    break
            if found_cab is None:
                continue
            loc, nrm = found_cab
            yaw_st, _ = _sidewalk_tangent_and_street_dir(loc, asphalt_bvh, curb_face_bvh or curb_top_bvh)
            if not _footprint_on_sidewalk(loc, yaw_st, 0.50, 0.29):
                continue
            inst = _spawn_collection_instance(
                f"sf_traffic_cabinet_{len(placed_cabs):02d}",
                cab_res[0],
                target_col,
                loc - Vector((0.0, 0.0, 0.03)),
                Euler((0.0, 0.0, yaw_st)),
                lib=lib,
            )
            placed_cabs.append((loc.x, loc.y))
            occ.append((loc.x, loc.y))
            placed_records.append({
                "name": inst.name,
                "category": "furniture",
                "kind": "traffic_cabinet",
                "zone": "sidewalk",
                "pos_xyz": [round(loc.x, 3), round(loc.y, 3), round(loc.z, 3)],
                "radius_m": 0.52,
            })
            bump("traffic_cabinets")

            # Flush concrete No. 5 traffic pull box right beside the controller cabinet
            if pbox_res is not None:
                tang = Vector((math.cos(yaw_st), math.sin(yaw_st), 0.0))
                pb_spot = _sidewalk_spot_ok(
                    loc.x + tang.x * 0.92,
                    loc.y + tang.y * 0.92,
                    loc.z + 0.5,
                    min_walk=1.05,
                    min_occ=0.65,
                    min_asphalt=0.65,
                    min_gutter=0.45,
                    min_ramp=1.40,
                    min_driveway=1.60,
                    min_bldg=0.45,
                )
                if pb_spot is not None:
                    pb_loc, pb_nrm = pb_spot
                    _spawn_collection_instance(
                        f"sf_pull_box_{len(placed_cabs):02d}",
                        pbox_res[0],
                        target_col,
                        pb_loc + Vector((0.0, 0.0, 0.002)),
                        _slope_aligned_euler(pb_nrm, yaw_st),
                        lib=lib,
                    )
                    bump("pull_boxes")

    if util_res is not None and sidewalk_bvh is not None:
        placed_u = 0
        for cx, cy, cz, yaw_st in wall_sorted:
            if placed_u >= 2:
                break
            spot = _sidewalk_spot_ok(
                cx, cy, cz + 0.5,
                min_walk=1.55,
                min_occ=5.0,
                min_asphalt=0.80,
                min_gutter=0.55,
                min_ramp=1.75,
                min_driveway=2.00,
                min_bldg=0.60,
            )
            if spot is None:
                continue
            loc, _ = spot
            if not _footprint_on_sidewalk(loc, yaw_st, 0.45, 0.21):
                continue
            inst = _spawn_collection_instance(
                f"sf_utility_box_{placed_u:02d}",
                util_res[0],
                target_col,
                loc - Vector((0.0, 0.0, 0.02)),
                Euler((0.0, 0.0, yaw_st)),
                lib=lib,
            )
            occ.append((loc.x, loc.y))
            placed_records.append({
                "name": inst.name,
                "category": "furniture",
                "kind": "utility_box",
                "zone": "sidewalk",
                "pos_xyz": [round(loc.x, 3), round(loc.y, 3), round(loc.z, 3)],
                "radius_m": 0.48,
            })
            bump("utility_boxes")
            placed_u += 1

    # ------------------------------------------------------------------
    # 6. Protective hardware at existing utility cabinets.
    # Transit plates already come from GTFS through inventory_plates. A free
    # point along a curb is never evidence of a stop or a support.
    bol_glb = cat.street_prop_glb("bollard", near_camera=False)
    bol_res = _load_glb_proto_standalone(scene, "swp_bollard", bol_glb, lib=lib) if bol_glb else None
    if bol_res is not None:
        apply_weathered_furniture_materials(bol_res[0], kind="bollard")

    if bol_res is not None and sidewalk_bvh is not None:
        placed_bol = 0
        # Only paired cabinet guards. Keep transfer islands clear.
        bol_seeds: List[Tuple[float, float, float, float]] = []
        for cx, cy in placed_cabs:
            loc_c, _ = _raycast_down(sidewalk_bvh, cx, cy, 40.0, search_up=100.0)
            if loc_c is not None:
                yaw_st, _ = _sidewalk_tangent_and_street_dir(loc_c, asphalt_bvh, curb_face_bvh or curb_top_bvh)
                tang = Vector((math.cos(yaw_st), math.sin(yaw_st), 0.0))
                for sgn in (-1.0, 1.0):
                    bol_seeds.append((cx + tang.x * sgn * 0.88, cy + tang.y * sgn * 0.88, loc_c.z, yaw_st))


        for bx, by, bz, yaw_st in bol_seeds:
            if placed_bol >= 4:
                break
            spot = _sidewalk_spot_ok(
                bx, by, bz + 0.5,
                min_walk=1.20,
                min_occ=0.72,
                min_asphalt=0.52,
                min_gutter=0.28,
                min_ramp=1.55,
                min_driveway=1.70,
                min_bldg=0.70,
            )
            if spot is None:
                continue
            loc, _ = spot
            inst = _spawn_collection_instance(
                f"sf_bollard_{placed_bol:02d}",
                bol_res[0],
                target_col,
                loc - Vector((0.0, 0.0, 0.03)),
                Euler((0.0, 0.0, yaw_st)),
                lib=lib,
            )
            occ.append((loc.x, loc.y))
            placed_records.append({
                "name": inst.name,
                "category": "furniture",
                "kind": "bollard",
                "zone": "sidewalk",
                "pos_xyz": [round(loc.x, 3), round(loc.y, 3), round(loc.z, 3)],
                "radius_m": 0.10,
            })
            bump("bollards")
            placed_bol += 1

    # ------------------------------------------------------------------
    # 7. RESTRAINED URBAN MICRO-DETRITUS (< 15 TINY INSTANCED PIECES)
    # ------------------------------------------------------------------
    detritus_stats: Dict[str, Any] = {"count": 0, "by_kind": {}, "placed_records": []}
    if include_detritus and max_detritus > 0:
        detritus_stats = spawn_micro_detritus(
            scene,
            target_col,
            street_objs,
            walk_xy,
            lib=lib,
            bvhs=bvhs,
            bin_locations=bin_locations,
            max_pieces=min(int(max_detritus), MAX_DETRITUS_HARD_CAP),
        )
        if detritus_stats["count"]:
            bump("micro_detritus", detritus_stats["count"])
        placed_records.extend(detritus_stats["placed_records"])

    return {
        "counts": counts,
        "detritus": detritus_stats["by_kind"],
        "detritus_count": detritus_stats["count"],
        "placed_records": placed_records,
    }


# ---------------------------------------------------------------------------
# 7. 0%-GPU PROGRAMMATIC AUDIT (ZERO INTRUSIONS, UV0/NORMALS, <= 2K, ROUGHNESS)
# ---------------------------------------------------------------------------

def audit_street_wear_and_props(
    target_col: bpy.types.Collection,
    street_objs: Sequence[bpy.types.Object],
    walk_xy: Sequence[Tuple[float, float]],
    *,
    placed_records: Optional[Sequence[Dict[str, Any]]] = None,
    bvhs: Optional[Dict[str, Optional[BVHTree]]] = None,
    max_detritus: int = MAX_DETRITUS_HARD_CAP,
) -> Dict[str, Any]:
    """Comprehensive 0%-GPU spatial, UV0/normal, <=2K texture, and matte roughness verifier."""
    bvhs = _ensure_bvhs(street_objs, bvhs)
    asphalt_bvh = bvhs.get("asphalt")
    gutter_bvh = bvhs.get("gutter")
    ramp_bvh = bvhs.get("ramp")
    red_curb_bvh = bvhs.get("red_curb")

    roadway_intrusions: List[Dict[str, Any]] = []
    ramp_intrusions: List[Dict[str, Any]] = []
    walk_path_snags: List[Dict[str, Any]] = []
    red_curb_meter_violations: List[Dict[str, Any]] = []
    detritus_count = 0

    # Collect spatial records either from explicit list or directly from `target_col` instances
    records = list(placed_records) if placed_records is not None else []
    if not records:
        for obj in target_col.objects:
            nl = obj.name.lower()
            if "detritus" in nl:
                cat_k, zone_k, rad = "detritus", "gutter_toe", 0.08
            elif "grate" in nl:
                cat_k, zone_k, rad = "storm_grate", "gutter", 0.28
            elif "sign_post" in nl:
                cat_k, zone_k, rad = "sign_post", "sidewalk", 0.05
            elif "sign_plate" in nl or "sign_chan" in nl or "sign_bolt" in nl or "pull_box" in nl or "manhole" in nl:
                continue
            else:
                cat_k, zone_k, rad = "furniture", "sidewalk", 0.25
            records.append({
                "name": obj.name,
                "category": cat_k,
                "kind": "parking_meter" if "meter" in nl else cat_k,
                "zone": zone_k,
                "pos_xyz": [obj.location.x, obj.location.y, obj.location.z],
                "radius_m": rad,
            })

    for rec in records:
        x, y, z = float(rec["pos_xyz"][0]), float(rec["pos_xyz"][1]), float(rec["pos_xyz"][2])
        cat_k = rec.get("category", "furniture")
        kind_k = rec.get("kind", cat_k)
        zone_k = rec.get("zone", "sidewalk")
        rad = float(rec.get("radius_m", 0.2))

        if cat_k == "detritus":
            detritus_count += 1

        # 1. Roadway travel-lane intrusion check
        d_asph = _dist_bvh_xy(asphalt_bvh, x, y, z, search_r=2.0)
        if zone_k == "sidewalk":
            if d_asph < 0.25:
                roadway_intrusions.append({"name": rec["name"], "dist_asphalt_m": round(d_asph, 3)})
            # Also verify sidewalk objects don't drop into gutter pan
            d_gut = _dist_bvh_xy(gutter_bvh, x, y, z, search_r=1.5)
            if d_gut < 0.12:
                roadway_intrusions.append({"name": rec["name"], "dist_gutter_m": round(d_gut, 3)})
        else:
            # Storm grates & gutter curb-toe detritus must sit cleanly in gutter pan, never on asphalt travel lanes
            if d_asph < 0.18:
                roadway_intrusions.append({"name": rec["name"], "dist_asphalt_m": round(d_asph, 3)})

        # 2. Curb-ramp intrusion check (ZERO overlap on ramps!)
        ramp_clear = 0.50 if cat_k == "sign_post" else (0.95 if cat_k == "storm_grate" else 0.85)
        if _near_bvh_xy(ramp_bvh, x, y, z, ramp_clear):
            ramp_intrusions.append({"name": rec["name"], "kind": kind_k})

        # 3. Walk-path capsule snag check (walk capsule radius ~0.35 m -> enforce >= 0.70 m center clearance!)
        dw = _min_dist_to_walk((x, y), walk_xy)
        min_req_walk = 0.72 if cat_k == "sign_post" else 0.85
        if dw < min_req_walk:
            walk_path_snags.append({"name": rec["name"], "dist_walk_m": round(dw, 3), "min_req_m": min_req_walk})

        # 4. Non-red curb check for parking meters
        if kind_k == "parking_meter" and _near_bvh_xy(red_curb_bvh, x, y, z, 1.35):
            red_curb_meter_violations.append({"name": rec["name"]})

    # 5. UV0, normal validity, <= 2K texture cap & matte roughness calibration across every referenced mesh/material
    visited_meshes = set()
    visited_mats = set()
    uv0_missing: List[str] = []
    uv0_nonfinite: List[str] = []
    bad_normals: List[str] = []
    textures_over_2k: List[Dict[str, Any]] = []
    roughness_violations: List[Dict[str, Any]] = []
    checked_materials: List[Dict[str, Any]] = []
    total_unique_tris = 0

    def _inspect_mesh_obj(mobj: bpy.types.Object):
        nonlocal total_unique_tris
        if mobj.type != "MESH" or not mobj.data:
            return
        mesh = mobj.data
        if mesh.name not in visited_meshes:
            visited_meshes.add(mesh.name)
            mesh.calc_loop_triangles()
            total_unique_tris += len(mesh.loop_triangles)
            if len(mesh.uv_layers) == 0:
                uv0_missing.append(mesh.name)
            else:
                uv_data = mesh.uv_layers.active.data
                for li in range(0, len(uv_data), max(1, len(uv_data) // 256)):
                    u, v = uv_data[li].uv
                    if not (math.isfinite(u) and math.isfinite(v)):
                        uv0_nonfinite.append(mesh.name)
                        break
            for pi in range(0, len(mesh.polygons), max(1, len(mesh.polygons) // 128)):
                n = mesh.polygons[pi].normal
                if not (math.isfinite(n.x) and math.isfinite(n.y) and math.isfinite(n.z)) or n.length < 0.5:
                    bad_normals.append(mesh.name)
                    break

        for slot in mobj.material_slots:
            mat = slot.material
            if mat is None or mat.name in visited_mats:
                continue
            visited_mats.add(mat.name)
            if mat.node_tree:
                for node in mat.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image is not None:
                        w, h = int(node.image.size[0]), int(node.image.size[1])
                        if max(w, h) > 2048:
                            textures_over_2k.append({"mat": mat.name, "img": node.image.name, "size": [w, h]})

            role = str(mat.get("_sf_material_role", "untagged"))
            r_min = mat.get("_sf_roughness_min", None)
            r_max = mat.get("_sf_roughness_max", None)
            bsdf = _get_principled_bsdf(mat)
            if r_min is None and bsdf is not None and not bsdf.inputs["Roughness"].is_linked:
                r_min = float(bsdf.inputs["Roughness"].default_value)
                r_max = r_min

            checked_materials.append({
                "name": mat.name,
                "role": role,
                "roughness_min": round(float(r_min), 3) if r_min is not None else None,
                "roughness_max": round(float(r_max), 3) if r_max is not None else None,
            })

            # Enforce calibrated matte roughness on bins & painted metal (`>= 0.55`!) and oxidized poles (`0.45–0.68`)
            if role in ("bin", "painted_metal"):
                if r_min is None or float(r_min) < 0.55:
                    roughness_violations.append({"mat": mat.name, "role": role, "roughness_min": r_min, "req": ">=0.55"})
            elif role == "oxidized_pole":
                if r_min is None or float(r_min) < 0.45 or (r_max is not None and float(r_max) > 0.68):
                    roughness_violations.append({"mat": mat.name, "role": role, "range": [r_min, r_max], "req": "0.45-0.68"})

    for obj in target_col.objects:
        if obj.type == "MESH":
            _inspect_mesh_obj(obj)
        elif obj.instance_type == "COLLECTION" and obj.instance_collection is not None:
            for co in obj.instance_collection.objects:
                _inspect_mesh_obj(co)

    passed = (
        len(roadway_intrusions) == 0
        and len(ramp_intrusions) == 0
        and len(walk_path_snags) == 0
        and len(red_curb_meter_violations) == 0
        and len(uv0_missing) == 0
        and len(uv0_nonfinite) == 0
        and len(bad_normals) == 0
        and len(textures_over_2k) == 0
        and len(roughness_violations) == 0
        and detritus_count <= max_detritus
    )

    return {
        "passed": passed,
        "instances_total": len(target_col.objects),
        "unique_prototype_meshes": len(visited_meshes),
        "unique_prototype_tris": total_unique_tris,
        "roadway_intrusions": roadway_intrusions,
        "ramp_intrusions": ramp_intrusions,
        "walk_path_snags": walk_path_snags,
        "red_curb_meter_violations": red_curb_meter_violations,
        "detritus_count": detritus_count,
        "detritus_cap_ok": detritus_count <= max_detritus,
        "uv0_missing_meshes": uv0_missing,
        "uv0_nonfinite_meshes": uv0_nonfinite,
        "bad_normals_meshes": bad_normals,
        "textures_over_2k": textures_over_2k,
        "roughness_violations": roughness_violations,
        "checked_materials_count": len(checked_materials),
        "checked_materials": checked_materials,
    }

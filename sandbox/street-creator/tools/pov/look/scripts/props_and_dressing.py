"""Unified Stage 2 San Francisco street-life, vehicles, trees-wells, signals, signs, wires & detritus orchestrator.

Consumes @builder's `props.json` (`props`, `parking_bays`), `buildings.json`, `geometry_2d.json`,
and untouched `street.glb` BVH raycasting, cleanly wiring all 4 Stage 2 specialist sub-modules:
- `modules.vehicles_detail` (`@vehicles`): `fleet-v4` LOD0 <= 22 m / LOD1 > 22 m, 10 muted everyday SF paints
  + road dust, translucent tinted Fresnel glass + dark interior cab, 6 Pillow synthetic blurred CA plates,
  exact 4-wheel 3x3 grounding (`0` float), CVC §22509 >= 3% hill wheel-curbing, Gate N2 rail/red-curb/
  driveway/crosswalk/ramp exclusions, and off-street S5 `ParkingLot` / `SurfaceLotStall` population
- `modules.foliage_and_wells` (`@foliage`): 100% recessed SF tree wells (5 instanced concrete/granite/steel-
  frame/radial-grate/plaza-planter basins, 4.6–5.8 cm recess, deep hill skirts) + curled 3D fallen dry-leaf
  clusters & muted dusty coastal crack weeds (<= 8 cm, G/B <= 1.62, < 15k instanced tris)
- `modules.overhead_wires` (`@wires`): weathered creosote PG&E wooden poles (w/ transformers, insulators,
  guy wires) + green/grey SF Muni steel poles + thin-gauge hyperbolic-cosine (`cosh`) catenary wires
  verified against 2D+3D building meshes (`0` dangling ends, `0` building clips, < 20k tris)
- `modules.street_wear_and_props` (`@detritus`): aged/scratched stacked SF street signs (deduplicated
  oxidized posts, `signChannel-v1.glb` backings, sun-fading, edge scratches, sticker residue, retro sheen),
  matte Recology bins (`rough 0.64–0.82`), yellow/white-top SF hydrants, 3D beveled DPW gutter storm-drain
  grates, non-red-curb parking meters, Caltrans traffic cabinets/pull-boxes, bus flags, bollards, and
  restrained `< 15` micro-detritus pieces

Also owns:
- Caltrans traffic signal mast-arm assemblies (`mastPole` + `armLevel0..6` + `armRoot` + `mastMount0` +
  weathered dark olive-charcoal `signalHead` housings + crisp LED `pedHead` countdown faces) & weathered
  galvanized SF cobra street lamps
- Slender urban-pruned SF sidewalk street-tree generator (`0.22–0.42 m` trunk diameters, zero giant 24 m
  park cypresses on sidewalks, smooth trunk normals, `>= 2.65 m` pruned pedestrian canopy clearance,
  `>= 1.85 m` camera walk-path trunk buffer, `>= 2.8 m` anti-fusion tree spacing)
- Mailboxes, news boxes, bike racks, and dark weathered cast-iron asphalt manhole covers (clear of
  crosswalks & Gate N2 rail tracks; zero unposed A-pose pedestrians)
- Strict `<= 2K` prop texture cap & `.blend` re-packing (`4K` strictly reserved for `<= 2 m` street surfaces!)
"""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import asset_catalog as cat
import pbr_materials as pbr
import trees_calibrated as tcal
from modules import foliage_and_wells as fw
from modules import overhead_wires as ow
from modules import street_wear_and_props as swp
from modules import vehicles_detail as vd


def _h(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


def _cap_image_to_2k(img: Optional[bpy.types.Image]) -> bool:
    """In-place cap any prop image > 2048 px down to <= 2048 px and re-pack so `.blend` reload keeps it <= 2K."""
    if img is None:
        return False
    w, h = int(img.size[0]), int(img.size[1])
    mx = max(w, h)
    if mx <= 2048 or w == 0 or h == 0:
        return False
    scale = 2048.0 / float(mx)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    img.scale(nw, nh)
    if img.packed_file is not None:
        img.pack()
    img["look_tier"] = "2k"
    return True


def build_street_bvh(
    street_objs: List[bpy.types.Object],
    name_substrs: Optional[Tuple[str, ...]] = None,
) -> Optional[BVHTree]:
    """Combine untouched `street.glb` meshes (optionally filtered by name) into one exact world-space BVHTree."""
    verts: List[Vector] = []
    polys: List[Tuple[int, ...]] = []
    for obj in street_objs:
        if obj.type != "MESH" or not obj.data:
            continue
        if name_substrs is not None:
            tag = obj.name.lower() + " " + " ".join((s.material.name.lower() if s.material else "") for s in obj.material_slots)
            if not any(s in tag for s in name_substrs):
                continue
        mw = obj.matrix_world
        m = obj.data
        off = len(verts)
        for v in m.vertices:
            verts.append(mw @ v.co)
        for p in m.polygons:
            if len(p.vertices) >= 3:
                polys.append(tuple(off + vi for vi in p.vertices))
    if not polys:
        return None
    return BVHTree.FromPolygons(verts, polys)


def raycast_ground(
    bvh: Optional[BVHTree],
    x: float,
    y: float,
    z_hint: float,
    search_up: float = 4.5,
) -> Tuple[Optional[Vector], Optional[Vector]]:
    """Cast straight down onto actual street.glb geometry."""
    if bvh is None:
        return None, None
    origin = Vector((x, y, z_hint + search_up))
    loc, norm, _, _ = bvh.ray_cast(origin, Vector((0.0, 0.0, -1.0)), search_up * 2.5)
    if loc is not None and norm is not None:
        if norm.z < 0.0:
            norm = -norm
        return loc, norm
    return None, None


def _near_bvh_xy(bvh: Optional[BVHTree], x: float, y: float, z: float, radius_xy: float, max_dz: float = 4.0) -> bool:
    if bvh is None:
        return False
    loc, _, _, _ = bvh.find_nearest(Vector((x, y, z)), max(radius_xy + 1.5, max_dz))
    if loc is None:
        return False
    return math.hypot(loc.x - x, loc.y - y) <= radius_xy and abs(loc.z - z) <= max_dz


def _dist_bvh_xy(bvh: Optional[BVHTree], x: float, y: float, z: float, search_r: float = 6.0) -> float:
    if bvh is None:
        return 999.0
    loc, _, _, _ = bvh.find_nearest(Vector((x, y, z)), search_r)
    if loc is None:
        return 999.0
    return math.hypot(loc.x - x, loc.y - y)


def min_dist_to_walk(xy: Tuple[float, float], walk_xy: List[Tuple[float, float]]) -> float:
    if not walk_xy:
        return 999.0
    x, y = xy
    return min(math.hypot(x - wx, y - wy) for wx, wy in walk_xy[::3])


def _nearest_walk_pt(xy: Tuple[float, float], walk_xy: List[Tuple[float, float]]) -> Tuple[float, float, float]:
    if not walk_xy:
        return (0.0, 0.0, 999.0)
    x, y = xy
    best_d = 1e9
    bx, by = walk_xy[0]
    for wx, wy in walk_xy[::5]:
        d = math.hypot(x - wx, y - wy)
        if d < best_d:
            best_d = d
            bx, by = wx, wy
    return (bx, by, best_d)


def _point_in_poly_2d(px: float, py: float, ring: List[Tuple[float, float]]) -> bool:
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


def _dist_point_to_bldg_rings(
    px: float,
    py: float,
    bldg_rings: List[Tuple[float, float, float, float, float, List[Tuple[float, float]]]],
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


def _bay_long_dir_xy(bay: dict) -> Vector:
    """Return exact world-XY unit long-axis direction of a parking bay (from `polygon_xy` or `-pi/2 - yaw_rad`)."""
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


# ---------------------------------------------------------------------------
# WEATHERED SF METAL POLE, DARK OLIVE-CHARCOAL SIGNAL HOUSING & LED PED-FACE SHADERS
# ---------------------------------------------------------------------------

def _build_weathered_sf_metal_material(style: str) -> bpy.types.Material:
    """Build authentic weathered SF galvanized steel pole or dark olive-charcoal anodized signal material.

    Uses verified CC0 2K `Metal049A` + `Leaking001` (already logged in `look/PROVENANCE.md`) + world-space
    zinc spangle / curb-splash dust grime (`Z < 1.1 m`) so close-up poles (`place_02/f0240`) and signal
    housings (`place_01/f1480`) never read as flat smooth pale-grey CG cylinders!
    """
    mat_name = f"sf_metal_{style}"
    existing = bpy.data.materials.get(mat_name)
    if existing is not None:
        return existing

    mat, nt, bsdf, _ = pbr._new_material(mat_name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1650, 120)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1650, -260)

    # Box-projected object-space coordinates so poles/arms with stretched or simple UVs stay sharp
    mp_m = nt.nodes.new("ShaderNodeMapping")
    mp_m.inputs["Scale"].default_value = (1.6, 1.6, 1.6)
    mp_m.location = (-1380, 180)
    nt.links.new(tc.outputs["Object"], mp_m.inputs["Vector"])

    m49 = cat.resolve_ambientcg("Metal049A", allow_4k=False)
    leak = cat.resolve_ambientcg("Leaking001", allow_4k=False)

    t_mr = None
    if m49.get("rough") is not None:
        t_mr = pbr._tex_image(nt, m49["rough"], "Non-Color", mp_m.outputs["Vector"], tier="2k", loc=(-1080, 60))
        t_mr.projection = "BOX"
        t_mr.projection_blend = 0.25

    # Vertical rainwater grime / patina streaks (`Leaking001`) + multi-scale weathering noise
    n_spangle = nt.nodes.new("ShaderNodeTexNoise")
    n_spangle.inputs["Scale"].default_value = 18.0 if style == "galvanized" else 11.0
    n_spangle.inputs["Detail"].default_value = 7.0
    n_spangle.inputs["Roughness"].default_value = 0.65
    n_spangle.location = (-1120, -240)
    nt.links.new(geo.outputs["Position"], n_spangle.inputs["Vector"])

    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 1.8
    n_macro.inputs["Detail"].default_value = 4.0
    n_macro.location = (-1120, -480)
    nt.links.new(geo.outputs["Position"], n_macro.inputs["Vector"])

    # Lower curb-splash grime band (`local Z < 1.1 m`)
    sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_z.location = (-1380, -480)
    nt.links.new(tc.outputs["Object"], sep_z.inputs["Vector"])
    splash_fac = pbr._map_range(nt, 0.05, 1.15, 0.42, 0.0, clamp=True, loc=(-880, -480))
    nt.links.new(sep_z.outputs["Z"], splash_fac.inputs["Value"])

    if style == "galvanized":
        # Weathered oxidized SF galvanized steel (matches real SF cobra streetlight & Caltrans galv poles)
        col_a = (0.125, 0.135, 0.142, 1.0)
        col_b = (0.195, 0.208, 0.218, 1.0)
        col_grime = (0.072, 0.070, 0.064, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.78
        r_lo, r_hi = 0.38, 0.64
        bmp_str = 0.24
    elif style == "signal_housing":
        # Authentic SFMTA dark olive-charcoal anodized traffic signal housing / backplate / visor
        col_a = (0.028, 0.036, 0.028, 1.0)
        col_b = (0.052, 0.060, 0.050, 1.0)
        col_grime = (0.022, 0.024, 0.021, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.28
        r_lo, r_hi = 0.42, 0.66
        bmp_str = 0.18
    else:
        # Painted SFMTA dark olive-charcoal signal mast pole & historic iron pole
        col_a = (0.036, 0.044, 0.038, 1.0)
        col_b = (0.068, 0.078, 0.068, 1.0)
        col_grime = (0.042, 0.041, 0.038, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.36
        r_lo, r_hi = 0.40, 0.66
        bmp_str = 0.22

    mix_base = pbr._mix_rgba(nt, "MIX", 0.5, loc=(-620, 220))
    nt.links.new(n_spangle.outputs["Fac"], mix_base.inputs["Factor"])
    mix_base.inputs["A"].default_value = col_a
    mix_base.inputs["B"].default_value = col_b

    # Subtle rainwater streaking via `Leaking001` if present
    base_out = mix_base.outputs["Result"]
    if leak.get("diff") is not None:
        mp_lk = nt.nodes.new("ShaderNodeMapping")
        mp_lk.inputs["Scale"].default_value = (0.55, 0.55, 0.35)
        mp_lk.location = (-1380, -80)
        nt.links.new(tc.outputs["Object"], mp_lk.inputs["Vector"])
        t_lk = pbr._tex_image(nt, leak["diff"], "sRGB", mp_lk.outputs["Vector"], tier="2k", loc=(-1080, -80))
        t_lk.projection = "BOX"
        t_lk.projection_blend = 0.3
        mix_lk = pbr._mix_rgba(nt, "MULTIPLY", 0.26, loc=(-380, 220))
        nt.links.new(base_out, mix_lk.inputs["A"])
        nt.links.new(t_lk.outputs["Color"], mix_lk.inputs["B"])
        base_out = mix_lk.outputs["Result"]

    # Curb-splash dust & grime on bottom 1.1 m of pole
    mix_grime = pbr._mix_rgba(nt, "MIX", 0.0, loc=(-140, 220))
    nt.links.new(splash_fac.outputs["Result"], mix_grime.inputs["Factor"])
    nt.links.new(base_out, mix_grime.inputs["A"])
    mix_grime.inputs["B"].default_value = col_grime

    col_ao = pbr._add_ao_darken(nt, mix_grime.outputs["Result"], distance=0.45, darken_mult=0.68, loc=(100, 220))
    nt.links.new(col_ao, bsdf.inputs["Base Color"])

    if t_mr is not None:
        r_map = pbr._map_range(nt, 0.0, 1.0, r_lo, r_hi, clamp=True, loc=(-380, 0))
        nt.links.new(t_mr.outputs["Color"], r_map.inputs["Value"])
        nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        r_map = pbr._map_range(nt, 0.2, 0.8, r_lo, r_hi, clamp=True, loc=(-380, 0))
        nt.links.new(n_macro.outputs["Fac"], r_map.inputs["Value"])
        nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = bmp_str
    bmp.inputs["Distance"].default_value = 0.005
    bmp.location = (100, -240)
    nt.links.new(n_spangle.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def _build_ped_signal_face_material(phase: str) -> bpy.types.Material:
    """Build realistic smoked-black polycarbonate SF LED pedestrian countdown signal material."""
    p_key = "red" if phase == "red" else "green"
    mat_name = f"sf_ped_signal_face_{p_key}"
    existing = bpy.data.materials.get(mat_name)
    if existing is not None:
        return existing

    tex_paths = cat.generate_ped_signal_face_textures()
    tex_path = tex_paths[p_key]

    mat, nt, bsdf, _ = pbr._new_material(mat_name)
    # Deep smoked-black polycarbonate LED screen glass
    bsdf.inputs["Base Color"].default_value = (0.008, 0.009, 0.011, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.09
    bsdf.inputs["IOR"].default_value = 1.54
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.65
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.35
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.08

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-900, 120)
    t_icon = pbr._tex_image(nt, tex_path, "sRGB", tc.outputs["UV"], tier="2k", loc=(-580, 120))
    if t_icon is not None:
        # Drive ONLY the lit LED icon & digits into Emission (background stays pure black glass!)
        rgb2bw = nt.nodes.new("ShaderNodeRGBToBW")
        rgb2bw.location = (-260, -80)
        nt.links.new(t_icon.outputs["Color"], rgb2bw.inputs["Color"])
        # Gate out the subtle 0.018 dark-glass background so ONLY real LED pixels emit
        em_mask = pbr._map_range(nt, 0.05, 0.35, 0.0, 3.8 if p_key == "red" else 3.2, clamp=True, loc=(-20, -80))
        nt.links.new(rgb2bw.outputs["Val"], em_mask.inputs["Value"])
        nt.links.new(t_icon.outputs["Color"], bsdf.inputs["Emission Color"])
        nt.links.new(em_mask.outputs["Result"], bsdf.inputs["Emission Strength"])

    return mat


def _apply_weathered_sf_metal_pole_materials(proto_col: bpy.types.Collection, style: str = "galvanized"):
    """Replace pale flat GLB metal body material on streetlight/signal poles & housings with weathered SF metal."""
    metal_mat = _build_weathered_sf_metal_material(style)
    for o in proto_col.all_objects:
        if o.type != "MESH" or not o.data:
            continue
        if len(o.data.polygons) > 0:
            o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
        for si, slot in enumerate(o.material_slots):
            m = slot.material
            if m is None:
                continue
            mn = m.name.lower()
            # Preserve glass luminaires, signal lenses, and LED pedestrian screens!
            if any(k in mn for k in ("glass", "lens_", "ped_face", "sf_ped_signal")):
                continue
            o.data.materials[si] = metal_mat


# ---------------------------------------------------------------------------
# SLENDER URBAN-PRUNED SF SIDEWALK STREET-TREE MORPHOLOGIES (ZERO 6 m PARK CYPRESSES!)
# ---------------------------------------------------------------------------
# Every variant yields realistic SF sidewalk trunks (`d@1.0m = 0.25–0.38 m`, `fork_z >= 2.7 m`),
# diverse crown silhouettes (spreading, medium, columnar, airy eucalyptus), and >= 2.65 m pruned clearance!
SF_SIDEWALK_TREE_SPECIES: Tuple[str, ...] = ("platanus", "ficus", "lophostemon", "pittosporum", "gum")

SF_SIDEWALK_TREE_VARIANTS: Dict[str, List[dict]] = {
    "platanus": [
        {"seed": 7,  "height": 1.06, "spread": 0.90, "trunk": 0.34, "density": 0.94, "leaf_size": 0.92, "min_sprig_z": 3.15},
        {"seed": 29, "height": 1.12, "spread": 0.80, "trunk": 0.32, "density": 0.92, "leaf_size": 0.90, "min_sprig_z": 3.20},
        {"seed": 41, "height": 1.16, "spread": 0.72, "trunk": 0.30, "density": 0.90, "leaf_size": 0.88, "min_sprig_z": 3.25},
    ],
    "ficus": [
        {"seed": 13, "height": 1.06, "spread": 0.84, "trunk": 0.33, "density": 0.96, "leaf_size": 0.88, "min_sprig_z": 3.15},
        {"seed": 37, "height": 1.14, "spread": 0.70, "trunk": 0.29, "density": 0.94, "leaf_size": 0.85, "min_sprig_z": 3.20},
    ],
    "lophostemon": [
        {"seed": 17, "height": 1.10, "spread": 0.74, "trunk": 0.30, "density": 0.94, "leaf_size": 0.88, "min_sprig_z": 3.20},
        {"seed": 43, "height": 1.18, "spread": 0.66, "trunk": 0.28, "density": 0.92, "leaf_size": 0.86, "min_sprig_z": 3.25},
    ],
    "pittosporum": [
        {"seed": 23, "height": 1.06, "spread": 0.68, "trunk": 0.26, "density": 0.92, "leaf_size": 0.84, "min_sprig_z": 3.15},
        {"seed": 61, "height": 1.15, "spread": 0.62, "trunk": 0.25, "density": 0.90, "leaf_size": 0.82, "min_sprig_z": 3.25},
    ],
    "gum": [
        {"seed": 11, "height": 0.54, "spread": 0.68, "trunk": 0.24, "density": 0.95, "leaf_size": 0.92, "min_sprig_z": 3.80},
        {"seed": 23, "height": 0.64, "spread": 0.80, "trunk": 0.26, "density": 0.96, "leaf_size": 0.92, "min_sprig_z": 4.00},
    ],
}


def _resolve_sidewalk_tree_profile(subtype: str, seed_hash: int) -> str:
    """Resolve authentic SF sidewalk tree species — STRICTLY banning 24 m park `cypress` from street wells!"""
    prof = fw.resolve_sf_tree_profile(subtype, seed_hash=seed_hash)
    if prof == "cypress" or prof not in SF_SIDEWALK_TREE_VARIANTS:
        # Remap parkland Monterey cypress deterministically onto slender SF sidewalk street trees
        prof = SF_SIDEWALK_TREE_SPECIES[seed_hash % len(SF_SIDEWALK_TREE_SPECIES)]
    return prof


def _prune_low_sprigs(tree_data: dict, min_z_m: float) -> dict:
    """Crown-raise tree foliage sprigs cleanly above `min_z_m` (SF Public Works pedestrian clearance!)."""
    leaves = tree_data.get("leaves")
    if not isinstance(leaves, dict) or "position" not in leaves:
        return tree_data
    pos = leaves["position"]
    if len(pos) < 32:
        return tree_data
    keep = pos[:, 2] >= float(min_z_m)
    if int(keep.sum()) >= 32 and int(keep.sum()) < len(pos):
        new_leaves = {}
        for k, v in leaves.items():
            if hasattr(v, "__len__") and len(v) == len(pos):
                new_leaves[k] = v[keep]
            else:
                new_leaves[k] = v
        tree_data = dict(tree_data)
        tree_data["leaves"] = new_leaves
    return tree_data


# ---------------------------------------------------------------------------
# CLEAN EVERYDAY SF PEDESTRIAN MATERIALS (retained for optional posed future use; A-pose omitted)
# ---------------------------------------------------------------------------

SF_JACKET_COLORS = [
    (0.036, 0.040, 0.048), # charcoal jacket
    (0.028, 0.044, 0.082), # deep navy hoodie
    (0.058, 0.072, 0.052), # muted olive parka
    (0.110, 0.042, 0.044), # dark burgundy fleece
    (0.095, 0.098, 0.105), # heather grey sweatshirt
    (0.145, 0.115, 0.082), # warm camel/khaki coat
    (0.032, 0.058, 0.054), # dark coastal teal windbreaker
    (0.068, 0.052, 0.042), # espresso brown jacket
]

SF_PANTS_COLORS = [
    (0.038, 0.052, 0.088), # dark indigo jeans
    (0.038, 0.040, 0.044), # charcoal trousers
    (0.095, 0.086, 0.066), # muted khaki chinos
    (0.062, 0.068, 0.078), # slate denim
]

SF_HAIR_COLORS = [
    (0.024, 0.020, 0.018), # jet black / dark espresso
    (0.058, 0.038, 0.024), # chestnut brown
    (0.038, 0.030, 0.025), # dark brown
    (0.115, 0.092, 0.065), # muted warm ash-blonde
]


def _build_sf_pedestrian_materials() -> Tuple[bpy.types.Material, bpy.types.Material, bpy.types.Material]:
    """Build clean Z-banded everyday SF clothing + head + hair materials (zero broken .tga nodes!)."""
    m_body = bpy.data.materials.get("sf_ped_body_varied")
    m_head = bpy.data.materials.get("sf_ped_head_varied")
    m_hair = bpy.data.materials.get("sf_ped_hair_varied")
    if m_body and m_head and m_hair:
        return m_body, m_head, m_hair

    m_body, nt, bsdf, _ = pbr._new_material("sf_ped_body_varied")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.88
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.16

    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    oinfo.location = (-1500, 320)
    wn1 = nt.nodes.new("ShaderNodeTexWhiteNoise")
    wn1.noise_dimensions = "3D"
    wn1.location = (-1260, 400)
    nt.links.new(oinfo.outputs["Location"], wn1.inputs["Vector"])

    add_seed = nt.nodes.new("ShaderNodeVectorMath")
    add_seed.operation = "ADD"
    add_seed.inputs[1].default_value = (19.3, -7.1, 3.7)
    add_seed.location = (-1260, 140)
    nt.links.new(oinfo.outputs["Location"], add_seed.inputs[0])
    wn2 = nt.nodes.new("ShaderNodeTexWhiteNoise")
    wn2.noise_dimensions = "3D"
    wn2.location = (-1040, 140)
    nt.links.new(add_seed.outputs["Vector"], wn2.inputs["Vector"])

    ramp_j = nt.nodes.new("ShaderNodeValToRGB")
    ramp_j.color_ramp.interpolation = "CONSTANT"
    ramp_j.location = (-960, 420)
    ej = ramp_j.color_ramp.elements
    ej[0].position = 0.0
    ej[0].color = (*SF_JACKET_COLORS[0], 1.0)
    ej[1].position = 1.0 / len(SF_JACKET_COLORS)
    ej[1].color = (*SF_JACKET_COLORS[1], 1.0)
    for i in range(2, len(SF_JACKET_COLORS)):
        el = ej.new(i / len(SF_JACKET_COLORS))
        el.color = (*SF_JACKET_COLORS[i], 1.0)
    nt.links.new(wn1.outputs["Value"], ramp_j.inputs["Fac"])

    ramp_p = nt.nodes.new("ShaderNodeValToRGB")
    ramp_p.color_ramp.interpolation = "CONSTANT"
    ramp_p.location = (-780, 140)
    ep = ramp_p.color_ramp.elements
    ep[0].position = 0.0
    ep[0].color = (*SF_PANTS_COLORS[0], 1.0)
    ep[1].position = 1.0 / len(SF_PANTS_COLORS)
    ep[1].color = (*SF_PANTS_COLORS[1], 1.0)
    for i in range(2, len(SF_PANTS_COLORS)):
        el = ep.new(i / len(SF_PANTS_COLORS))
        el.color = (*SF_PANTS_COLORS[i], 1.0)
    nt.links.new(wn2.outputs["Value"], ramp_p.inputs["Fac"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1500, -220)
    sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_z.location = (-1260, -220)
    nt.links.new(tc.outputs["Object"], sep_z.inputs["Vector"])

    m_shoe = pbr._map_range(nt, 0.11, 0.16, 0.0, 1.0, clamp=True, loc=(-960, -160))
    nt.links.new(sep_z.outputs["Z"], m_shoe.inputs["Value"])
    m_waist = pbr._map_range(nt, 0.84, 0.90, 0.0, 1.0, clamp=True, loc=(-960, -360))
    nt.links.new(sep_z.outputs["Z"], m_waist.inputs["Value"])

    c_sp = pbr._mix_rgba(nt, "MIX", 0.0, loc=(-420, 160))
    nt.links.new(m_shoe.outputs["Result"], c_sp.inputs["Factor"])
    c_sp.inputs["A"].default_value = (0.036, 0.035, 0.034, 1.0)
    nt.links.new(ramp_p.outputs["Color"], c_sp.inputs["B"])

    c_all = pbr._mix_rgba(nt, "MIX", 0.0, loc=(-120, 260))
    nt.links.new(m_waist.outputs["Result"], c_all.inputs["Factor"])
    nt.links.new(c_sp.outputs["Result"], c_all.inputs["A"])
    nt.links.new(ramp_j.outputs["Color"], c_all.inputs["B"])

    n_fab = nt.nodes.new("ShaderNodeTexNoise")
    n_fab.inputs["Scale"].default_value = 38.0
    n_fab.inputs["Detail"].default_value = 5.0
    n_fab.location = (-720, -540)
    nt.links.new(tc.outputs["Object"], n_fab.inputs["Vector"])
    nt.links.new(c_all.outputs["Result"], bsdf.inputs["Base Color"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.14
    bmp.inputs["Distance"].default_value = 0.004
    bmp.location = (200, -260)
    nt.links.new(n_fab.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

    m_hair, nt_h, bsdf_h, _ = pbr._new_material("sf_ped_hair_varied")
    bsdf_h.inputs["Metallic"].default_value = 0.0
    bsdf_h.inputs["Roughness"].default_value = 0.74
    if "Specular IOR Level" in bsdf_h.inputs:
        bsdf_h.inputs["Specular IOR Level"].default_value = 0.24
    oi_h = nt_h.nodes.new("ShaderNodeObjectInfo")
    oi_h.location = (-900, 160)
    wn_h = nt_h.nodes.new("ShaderNodeTexWhiteNoise")
    wn_h.noise_dimensions = "3D"
    wn_h.location = (-660, 160)
    nt_h.links.new(oi_h.outputs["Location"], wn_h.inputs["Vector"])
    rmp_h = nt_h.nodes.new("ShaderNodeValToRGB")
    rmp_h.color_ramp.interpolation = "CONSTANT"
    rmp_h.location = (-380, 160)
    eh = rmp_h.color_ramp.elements
    eh[0].position = 0.0
    eh[0].color = (*SF_HAIR_COLORS[0], 1.0)
    eh[1].position = 1.0 / len(SF_HAIR_COLORS)
    eh[1].color = (*SF_HAIR_COLORS[1], 1.0)
    for i in range(2, len(SF_HAIR_COLORS)):
        el = eh.new(i / len(SF_HAIR_COLORS))
        el.color = (*SF_HAIR_COLORS[i], 1.0)
    nt_h.links.new(wn_h.outputs["Value"], rmp_h.inputs["Fac"])
    nt_h.links.new(rmp_h.outputs["Color"], bsdf_h.inputs["Base Color"])

    m_head, nt_s, bsdf_s, _ = pbr._new_material("sf_ped_head_varied")
    bsdf_s.inputs["Metallic"].default_value = 0.0
    bsdf_s.inputs["Roughness"].default_value = 0.68
    if "Specular IOR Level" in bsdf_s.inputs:
        bsdf_s.inputs["Specular IOR Level"].default_value = 0.28
    oi_s = nt_s.nodes.new("ShaderNodeObjectInfo")
    oi_s.location = (-1100, 220)
    wn_s = nt_s.nodes.new("ShaderNodeTexWhiteNoise")
    wn_s.noise_dimensions = "3D"
    wn_s.location = (-860, 220)
    nt_s.links.new(oi_s.outputs["Location"], wn_s.inputs["Vector"])
    skin_rmp = nt_s.nodes.new("ShaderNodeValToRGB")
    skin_rmp.color_ramp.interpolation = "LINEAR"
    skin_rmp.location = (-580, 260)
    skin_rmp.color_ramp.elements[0].position = 0.0
    skin_rmp.color_ramp.elements[0].color = (0.14, 0.082, 0.056, 1.0)
    skin_rmp.color_ramp.elements[1].position = 1.0
    skin_rmp.color_ramp.elements[1].color = (0.44, 0.29, 0.21, 1.0)
    nt_s.links.new(wn_s.outputs["Value"], skin_rmp.inputs["Fac"])

    tc_s = nt_s.nodes.new("ShaderNodeTexCoord")
    tc_s.location = (-1100, -140)
    sep_s = nt_s.nodes.new("ShaderNodeSeparateXYZ")
    sep_s.location = (-860, -140)
    nt_s.links.new(tc_s.outputs["Object"], sep_s.inputs["Vector"])
    cap_m = pbr._map_range(nt_s, 1.61, 1.67, 0.0, 1.0, clamp=True, loc=(-580, -140))
    nt_s.links.new(sep_s.outputs["Z"], cap_m.inputs["Value"])

    mix_sh = pbr._mix_rgba(nt_s, "MIX", 0.0, loc=(-180, 180))
    nt_s.links.new(cap_m.outputs["Result"], mix_sh.inputs["Factor"])
    nt_s.links.new(skin_rmp.outputs["Color"], mix_sh.inputs["A"])
    mix_sh.inputs["B"].default_value = (0.042, 0.032, 0.024, 1.0)
    nt_s.links.new(mix_sh.outputs["Result"], bsdf_s.inputs["Base Color"])

    return m_body, m_head, m_hair


class PrototypeLibrary:
    """Imports each unique GLB / tree once into a hidden `_STAGE2_PROTOTYPES` collection and spawns cheap instances."""

    def __init__(self, scene: bpy.types.Scene):
        self.scene = scene
        existing_root = bpy.data.collections.get("_STAGE2_PROTOTYPES")
        if existing_root is not None:
            self.proto_root = existing_root
        else:
            self.proto_root = bpy.data.collections.new("_STAGE2_PROTOTYPES")
            scene.collection.children.link(self.proto_root)
        vl_col = self._find_layer_col(scene.view_layers[0].layer_collection, self.proto_root.name)
        if vl_col is not None:
            vl_col.exclude = True
        self.cache: Dict[str, Tuple[bpy.types.Collection, float, Vector]] = {}
        # Per-tree-prototype bark clearance metadata: key -> (clear_trunk_z, low_bark_pts[(x, y, z)])
        self.tree_bark_meta: Dict[str, Tuple[float, List[Tuple[float, float, float]]]] = {}
        self.prop_images_capped: int = 0
        self._ped_body_mat, self._ped_head_mat, self._ped_hair_mat = _build_sf_pedestrian_materials()

    def _find_layer_col(self, lc, name):
        if lc.collection.name == name:
            return lc
        for c in lc.children:
            res = self._find_layer_col(c, name)
            if res is not None:
                return res
        return None

    def _calibrate_imported_materials(
        self,
        objs: List[bpy.types.Object],
        is_person: bool = False,
        signal_phase: Optional[str] = None,
    ):
        """Calibrate imported GLB materials per Docs/ASSET-PBR-UV-SHADERS.md + strict <= 2K prop cap."""
        bpy.context.view_layer.update()

        for obj in objs:
            if obj.type != "MESH" or not obj.data:
                continue

            if is_person:
                for si, slot in enumerate(obj.material_slots):
                    mat = slot.material
                    if mat is None:
                        continue
                    mn = mat.name.lower()
                    if "opacity" in mn or "hair" in mn:
                        obj.data.materials[si] = self._ped_hair_mat
                    elif "head" in mn or "face" in mn or "skin" in mn:
                        obj.data.materials[si] = self._ped_head_mat
                    else:
                        obj.data.materials[si] = self._ped_body_mat
                if len(obj.data.polygons) > 0:
                    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
                continue

            for si, slot in enumerate(obj.material_slots):
                mat = slot.material
                if mat is None:
                    continue
                mname = mat.name.lower().split(".")[0]

                if mat.use_nodes:
                    for node in mat.node_tree.nodes:
                        if node.type == "TEX_IMAGE" and node.image is not None:
                            if _cap_image_to_2k(node.image):
                                self.prop_images_capped += 1

                if not mat.use_nodes:
                    continue
                bsdf = mat.node_tree.nodes.get("Principled BSDF")
                if bsdf is None:
                    continue

                if signal_phase is not None:
                    if mname == "lens_red":
                        if signal_phase == "red":
                            bsdf.inputs["Base Color"].default_value = (0.35, 0.015, 0.010, 1.0)
                            bsdf.inputs["Emission Color"].default_value = (1.0, 0.055, 0.025, 1.0)
                            bsdf.inputs["Emission Strength"].default_value = 6.0
                        else:
                            bsdf.inputs["Base Color"].default_value = (0.045, 0.004, 0.003, 1.0)
                            bsdf.inputs["Emission Strength"].default_value = 0.0
                        bsdf.inputs["Roughness"].default_value = 0.14
                        continue
                    if mname == "lens_green":
                        if signal_phase == "green":
                            bsdf.inputs["Base Color"].default_value = (0.015, 0.30, 0.18, 1.0)
                            bsdf.inputs["Emission Color"].default_value = (0.05, 1.0, 0.52, 1.0)
                            bsdf.inputs["Emission Strength"].default_value = 5.5
                        else:
                            bsdf.inputs["Base Color"].default_value = (0.004, 0.035, 0.025, 1.0)
                            bsdf.inputs["Emission Strength"].default_value = 0.0
                        bsdf.inputs["Roughness"].default_value = 0.14
                        continue
                    if mname == "lens_amber":
                        bsdf.inputs["Base Color"].default_value = (0.055, 0.024, 0.003, 1.0)
                        bsdf.inputs["Emission Color"].default_value = (1.,.34,.018,1.)
                        bsdf.inputs["Emission Strength"].default_value = 8. if signal_phase=="amber" else 0.
                        bsdf.inputs["Roughness"].default_value = 0.14
                        continue
                    if mname == "ped_face":
                        if signal_phase == "dark":
                            from modules.registered_signals import _light
                            obj.data.materials[si] = _light("sf_ped_unlit",(.15,.16,.17),0.)
                        else:
                            obj.data.materials[si] = _build_ped_signal_face_material(signal_phase)
                        continue
                    if mname.startswith("body"):
                        obj.data.materials[si] = _build_weathered_sf_metal_material("signal_housing")
                        continue

                if any(g in mname for g in ("glass", "lens", ":clear-glass")):
                    for lk in list(bsdf.inputs["Metallic"].links):
                        mat.node_tree.links.remove(lk)
                    bsdf.inputs["Metallic"].default_value = 0.0
                    bsdf.inputs["Roughness"].default_value = 0.07 if "frosted" not in mname else 0.36
                    bsdf.inputs["IOR"].default_value = 1.52
                    continue

                for node in list(mat.node_tree.nodes):
                    if node.type == "TEX_IMAGE" and node.image is not None and (node.image.size[0] == 0 or node.image.size[1] == 0):
                        for lk in list(node.outputs["Color"].links):
                            mat.node_tree.links.remove(lk)
                        bsdf.inputs["Base Color"].default_value = (0.18, 0.18, 0.19, 1.0)

                if not bsdf.inputs["Roughness"].is_linked:
                    r = bsdf.inputs["Roughness"].default_value
                    if any(k in mname for k in (":stainless", ":chrome", ":brass", ":bronze", ":metallic", ":metal")):
                        bsdf.inputs["Metallic"].default_value = max(0.85, bsdf.inputs["Metallic"].default_value)
                        bsdf.inputs["Roughness"].default_value = max(0.24, min(0.46, r))
                    else:
                        bsdf.inputs["Roughness"].default_value = max(0.56, min(0.94, r))

    def load_glb_prototype(
        self,
        key: str,
        glb_path: Path,
        is_person: bool = False,
        signal_phase: Optional[str] = None,
    ) -> Optional[Tuple[bpy.types.Collection, float, Vector]]:
        if key in self.cache:
            return self.cache[key]
        if not glb_path.is_file():
            return None

        col = bpy.data.collections.new(f"proto_{key}")
        self.proto_root.children.link(col)

        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(glb_path))
        imported = [o for o in bpy.data.objects if o not in before]

        kept_imported = []
        for o in imported:
            on_l = o.name.lower()
            # Remove ONLY stray Rocketbox `Icosphere` helper spheres — KEEP `*_hipoly_81_bones_opacity` body mesh!
            if is_person and ("icosphere" in on_l or on_l.startswith("sphere")):
                bpy.data.objects.remove(o, do_unlink=True)
                continue
            for c in list(o.users_collection):
                c.objects.unlink(o)
            col.objects.link(o)
            kept_imported.append(o)
        imported = kept_imported

        self._calibrate_imported_materials(imported, is_person=is_person, signal_phase=signal_phase)

        bpy.context.view_layer.update()
        min_v = Vector((1e9, 1e9, 1e9))
        max_v = Vector((-1e9, -1e9, -1e9))
        for o in imported:
            if o.type != "MESH":
                continue
            for corner in o.bound_box:
                wc = o.matrix_world @ Vector(corner)
                min_v.x = min(min_v.x, wc.x)
                min_v.y = min(min_v.y, wc.y)
                min_v.z = min(min_v.z, wc.z)
                max_v.x = max(max_v.x, wc.x)
                max_v.y = max(max_v.y, wc.y)
                max_v.z = max(max_v.z, wc.z)

        min_z = min_v.z if min_v.z < 1e8 else 0.0
        size = (max_v - min_v) if min_v.z < 1e8 else Vector((1.0, 1.0, 1.0))
        if abs(min_z) > 1e-4:
            for o in imported:
                if o.parent is None:
                    o.location.z -= min_z
        bpy.context.view_layer.update()

        self.cache[key] = (col, min_z, size)
        return self.cache[key]

    def _measure_tree_bark_profile(self, tree_obj: bpy.types.Object) -> Tuple[float, float, List[Tuple[float, float, float]]]:
        """Measure prototype `(clear_trunk_z, trunk_diam_1m, low_bark_pts)` for walk-capsule & trunk-diameter gating."""
        mw = tree_obj.matrix_world
        m = tree_obj.data
        clear_z = 99.0
        max_r_low = 0.0
        low_pts: List[Tuple[float, float, float]] = []
        verts = m.vertices
        step = max(1, len(verts) // 2400)
        for i in range(0, len(verts), step):
            wv = mw @ verts[i].co
            if wv.z < 0.05 or wv.z > 4.60:
                continue
            r = math.hypot(wv.x, wv.y)
            if 0.10 <= wv.z <= 1.35 and r > max_r_low:
                max_r_low = r
            if wv.z >= 0.30 and r > 0.34 and wv.z < clear_z:
                clear_z = wv.z
            if wv.z >= 0.15:
                low_pts.append((float(wv.x), float(wv.y), float(wv.z)))
        if clear_z > 50.0:
            clear_z = max(2.6, float(tree_obj.dimensions.z) * 0.30)
        trunk_diam = max(0.20, 2.0 * max_r_low)
        return (clear_z, trunk_diam, low_pts)

    def load_photoreal_tree_prototype(
        self,
        profile_key: str,
        variant_idx: int = 0,
    ) -> Optional[Tuple[bpy.types.Collection, float, Vector, str]]:
        """Load an urban-pruned, smooth-barked SF sidewalk street-tree prototype (zero giant cypresses!)."""
        if profile_key not in SF_SIDEWALK_TREE_VARIANTS:
            profile_key = "platanus"
        variants = SF_SIDEWALK_TREE_VARIANTS[profile_key]
        vcfg = variants[int(variant_idx) % len(variants)]
        seed = int(vcfg["seed"])
        pt_species = tcal.SF_TREE_PROFILES[profile_key]["pt_species"]
        key = f"tree_{profile_key}_v{int(variant_idx) % len(variants)}_s{seed}"
        if key in self.cache:
            c_col, c_mz, c_dims = self.cache[key]
            return (c_col, c_mz, c_dims, key)

        addon_parent = str(cat.PHOTOREAL_TREES_ADDON_PARENT)
        if addon_parent not in sys.path:
            sys.path.insert(0, addon_parent)
        try:
            import photoreal_trees  # noqa: F401
            from photoreal_trees import build, generate
        except Exception as e:
            print(f"[warn] photoreal_trees import failed: {e}")
            return None

        col = bpy.data.collections.new(f"proto_{key}")
        self.proto_root.children.link(col)

        gen_params = {
            "seed": float(seed),
            "height": float(vcfg["height"]),
            "spread": float(vcfg["spread"]),
            "trunk": float(vcfg["trunk"]),
            "density": float(vcfg["density"]),
            "leaf_size": float(vcfg["leaf_size"]),
        }
        tree_data = generate.generate(pt_species, gen_params)
        tree_data = _prune_low_sprigs(tree_data, float(vcfg.get("min_sprig_z", 3.15)))
        obj = build.tree_object(f"{profile_key}_v{int(variant_idx) % len(variants)}_{seed}", tree_data)
        # Smooth trunk/branch normals so close-up street trees (`place_04/f0240`) never show faceted cylinder seams!
        if obj.type == "MESH" and obj.data and len(obj.data.polygons) > 0:
            obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
        tcal.apply_calibrated_sf_tree_materials(obj, profile_key, pt_build_module=build)
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)
        bpy.context.view_layer.update()

        self.tree_bark_meta[key] = self._measure_tree_bark_profile(obj)
        dims = obj.dimensions.copy()
        self.cache[key] = (col, 0.0, dims)
        return (col, 0.0, dims, key)

    def spawn_instance(
        self,
        name: str,
        proto_col: bpy.types.Collection,
        target_col: bpy.types.Collection,
        location: Vector,
        rotation_euler: Euler = Euler((0.0, 0.0, 0.0)),
        scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> bpy.types.Object:
        inst = bpy.data.objects.new(name, None)
        inst.instance_type = "COLLECTION"
        inst.instance_collection = proto_col
        inst.location = location
        inst.rotation_euler = rotation_euler
        inst.scale = scale
        target_col.objects.link(inst)
        return inst


# ---------------------------------------------------------------------------
# TREE WALK-CAPSULE LOW-BRANCH CLEARANCE SOLVER (FIXES @integrator #141!)
# ---------------------------------------------------------------------------

def _min_tree_bark_dist_to_walk_capsule(
    tree_origin: Vector,
    yaw_z: float,
    scale: float,
    low_bark_pts: List[Tuple[float, float, float]],
    near_walk_pts_3d: List[Tuple[float, float, float]],
) -> float:
    """Return exact minimum 3D distance from scaled/rotated solid tree bark vertices to the 0.40–1.75 m walk capsule."""
    if not near_walk_pts_3d or not low_bark_pts:
        return 999.0
    cy, sy = math.cos(yaw_z), math.sin(yaw_z)
    ox, oy, oz = tree_origin.x, tree_origin.y, tree_origin.z
    # Filter bark vertices to vertical band that can possibly reach [min_wz+0.2 .. max_wz+2.2]
    z_lo = min(p[2] for p in near_walk_pts_3d) - 0.15
    z_hi = max(p[2] for p in near_walk_pts_3d) + 2.35
    best_sq = 1e18
    for bx, by, bz in low_bark_pts:
        wz = oz + bz * scale
        if wz < z_lo or wz > z_hi:
            continue
        wx = ox + (bx * cy - by * sy) * scale
        wy = oy + (bx * sy + by * cy) * scale
        for px, py, pz in near_walk_pts_3d:
            dx = wx - px
            dy = wy - py
            dxy_sq = dx * dx + dy * dy
            if dxy_sq >= best_sq:
                continue
            # Clamp Z to vertical capsule segment [pz + 0.40, pz + 1.85]
            cz_lo = pz + 0.40
            cz_hi = pz + 1.85
            dz = (cz_lo - wz) if wz < cz_lo else ((wz - cz_hi) if wz > cz_hi else 0.0)
            d_sq = dxy_sq + dz * dz
            if d_sq < best_sq:
                best_sq = d_sq
    return math.sqrt(best_sq) if best_sq < 1e17 else 999.0


def _solve_clear_tree_transform(
    ground_p: Vector,
    base_yaw: float,
    target_sc: float,
    clear_trunk_z: float,
    low_bark_pts: List[Tuple[float, float, float]],
    walk_xy: List[Tuple[float, float]],
    bvh: Optional[BVHTree],
    min_capsule_clear_m: float = 0.46,
) -> Optional[Tuple[float, float]]:
    """Choose `(scale, yaw)` guaranteeing solid tree bark clears the 0.40–1.85 m walk capsule by >= 0.46 m!

    Matches SF Public Works 8 ft (2.44 m) pedestrian head-clearance pruning standard and eliminates
    low woody branch intrusions flagged by @integrator (#141).
    """
    # Gather nearby walk points within 5.5 m XY and resolve their actual street Z
    near_walk_3d: List[Tuple[float, float, float]] = []
    gx, gy, gz = ground_p.x, ground_p.y, ground_p.z
    for wx, wy in walk_xy[::4]:
        if math.hypot(wx - gx, wy - gy) <= 5.5:
            hit, _ = raycast_ground(bvh, wx, wy, gz, search_up=5.0)
            wz = hit.z if hit is not None else gz
            near_walk_3d.append((wx, wy, wz))
    if not near_walk_3d:
        return (target_sc, base_yaw)

    # Enforce SF Public Works >= 2.60 m pedestrian trunk clearance WITHOUT bloating trunk diameter > 0.42 m
    min_sc_clear = max(target_sc, min(1.08, 2.60 / max(clear_trunk_z, 0.90)))
    tree_origin = ground_p - Vector((0.0, 0.0, 0.06))

    for sc_try in (min_sc_clear, min(1.12, min_sc_clear * 1.06)):
        best_yaw = base_yaw
        best_d = -1.0
        for k in range(8):
            try_yaw = base_yaw + k * (math.pi * 0.25)
            d = _min_tree_bark_dist_to_walk_capsule(tree_origin, try_yaw, sc_try, low_bark_pts, near_walk_3d)
            if d > best_d:
                best_d = d
                best_yaw = try_yaw
        if best_d >= min_capsule_clear_m:
            return (sc_try, best_yaw)
    return None


# ---------------------------------------------------------------------------
# PROCEDURAL DARK WEATHERED CAST-IRON ASPHALT MANHOLES + COBRA LAMPS + SIGNAL MAST ARMS
# ---------------------------------------------------------------------------

def _create_manhole_disc_prototype(
    lib: PrototypeLibrary,
    key: str,
    acg_id: str,
    radius_m: float = 0.36,
) -> Optional[bpy.types.Collection]:
    """Build dark weathered SF cast-iron manhole disc with recessed iron collar rim (never pinkish/washed-out!)."""
    if key in lib.cache:
        return lib.cache[key][0]
    maps = cat.resolve_ambientcg(acg_id, allow_4k=False)
    if maps["diff"] is None:
        return None

    col = bpy.data.collections.new(f"proto_{key}")
    lib.proto_root.children.link(col)

    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, radius=radius_m, segments=32)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        f.smooth = True
        for l in f.loops:
            co = l.vert.co
            l[uv_layer].uv = (co.x / (2.0 * radius_m) + 0.5, co.y / (2.0 * radius_m) + 0.5)
    mesh = bpy.data.meshes.new(f"mesh_{key}")
    bm.to_mesh(mesh)
    bm.free()

    mat, nt, bsdf, _ = pbr._new_material(f"mat_{key}")
    # Road-oiled oxidized SF cast iron: low-mid metallic so it never reflects milky sky as bright pink!
    bsdf.inputs["Metallic"].default_value = 0.38
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.38
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1350, 120)
    t_d = pbr._tex_image(nt, maps["diff"], "sRGB", tc.outputs["UV"], tier="2k", loc=(-1020, 320))
    t_r = pbr._tex_image(nt, maps["rough"], "Non-Color", tc.outputs["UV"], tier="2k", loc=(-1020, 0))
    t_o = pbr._tex_image(nt, maps["opacity"], "Non-Color", tc.outputs["UV"], tier="2k", loc=(-1020, -280))

    # Desaturate & darken ambientCG rusty-pink diffuse into authentic dark weathered SF cast iron (0.055..0.105 lin!)
    hsv_iron = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_iron.inputs["Hue"].default_value = 0.50
    hsv_iron.inputs["Saturation"].default_value = 0.18
    hsv_iron.inputs["Value"].default_value = 0.24
    hsv_iron.location = (-680, 320)
    nt.links.new(t_d.outputs["Color"], hsv_iron.inputs["Color"])

    cool_tint = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-440, 320))
    nt.links.new(hsv_iron.outputs["Color"], cool_tint.inputs["A"])
    cool_tint.inputs["B"].default_value = (0.76, 0.80, 0.86, 1.0)

    # Dark recessed perimeter iron collar & asphalt-gap groove (`r_uv` from UV center `(0.5, 0.5)`)
    sub_c = nt.nodes.new("ShaderNodeVectorMath")
    sub_c.operation = "SUBTRACT"
    sub_c.inputs[1].default_value = (0.5, 0.5, 0.0)
    sub_c.location = (-1020, -540)
    nt.links.new(tc.outputs["UV"], sub_c.inputs[0])
    rad_len = nt.nodes.new("ShaderNodeVectorMath")
    rad_len.operation = "LENGTH"
    rad_len.location = (-780, -540)
    nt.links.new(sub_c.outputs["Vector"], rad_len.inputs[0])

    # Collar shadow groove around r in [0.43..0.485]
    rim_dark = pbr._map_range(nt, 0.42, 0.475, 1.0, 0.38, clamp=True, loc=(-500, -540))
    nt.links.new(rad_len.outputs["Value"], rim_dark.inputs["Value"])

    final_iron = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-180, 280))
    nt.links.new(cool_tint.outputs["Result"], final_iron.inputs["A"])
    nt.links.new(rim_dark.outputs["Result"], final_iron.inputs["B"])
    nt.links.new(final_iron.outputs["Result"], bsdf.inputs["Base Color"])

    if t_r is not None:
        r_m = pbr._map_range(nt, 0.0, 1.0, 0.56, 0.88, clamp=True, loc=(-320, 0))
        nt.links.new(t_r.outputs["Color"], r_m.inputs["Value"])
        nt.links.new(r_m.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.72
    if t_o is not None:
        nt.links.new(t_o.outputs["Color"], bsdf.inputs["Alpha"])
    norm = pbr._wire_normal_and_bump(nt, maps["nor_gl"], maps["disp"], tc.outputs["UV"], 1.05, 0.55, 0.012, tier="2k", loc=(200, -280))
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])

    mesh.materials.append(mat)
    obj = bpy.data.objects.new(f"obj_{key}", mesh)
    obj.visible_shadow = False
    obj.visible_diffuse = False
    col.objects.link(obj)
    lib.cache[key] = (col, 0.0, Vector((radius_m * 2.0, radius_m * 2.0, 0.01)))
    return col


def _place_cobra_lamps_fallback(
    lib: PrototypeLibrary,
    bays: List[dict],
    bldg_rings: List[Tuple[float, float, float, float, float, List[Tuple[float, float]]]],
    sidewalk_bvh: Optional[BVHTree],
    asphalt_bvh: Optional[BVHTree],
    ramp_bvh: Optional[BVHTree],
    driveway_bvh: Optional[BVHTree],
    rail_bvh: Optional[BVHTree],
    walk_xy: List[Tuple[float, float]],
    occupied_xy: List[Tuple[float, float]],
    target_col: bpy.types.Collection,
) -> int:
    """When Rust `props.json` omits street lamps, place realistic SF cobra street lamps cleanly along curbs."""
    if sidewalk_bvh is None or asphalt_bvh is None:
        return 0
    glb = cat.street_prop_glb("lamp_cobra", near_camera=False)
    if not glb:
        return 0
    res = lib.load_glb_prototype("prop_lamp_cobra_2k", glb)
    if not res:
        return 0
    _apply_weathered_sf_metal_pole_materials(res[0], style="galvanized")
    lamp_col = res[0]

    placed_lamps: List[Tuple[float, float]] = []
    for bay in bays:
        if len(placed_lamps) >= 12:
            break
        if "driveway" in (bay.get("kind") or "").lower():
            continue
        pos = bay.get("pos_xyz") or [0.0, 0.0, 0.0]
        bx, by, bz = float(pos[0]), float(pos[1]), float(pos[2])
        if any(math.hypot(bx - lx, by - ly) < 34.0 for lx, ly in placed_lamps):
            continue
        long_v = _bay_long_dir_xy(bay)
        lat_v = Vector((-long_v.y, long_v.x, 0.0))
        for d_lat in (2.25, 2.55):
            placed_one = False
            for side in (1.0, -1.0):
                px, py = bx + lat_v.x * side * d_lat, by + lat_v.y * side * d_lat
                if min_dist_to_walk((px, py), walk_xy) < 1.15:
                    continue
                if any(math.hypot(px - ox, py - oy) < 2.5 for ox, oy in occupied_xy):
                    continue
                if _dist_point_to_bldg_rings(px, py, bldg_rings) < 1.4:
                    continue
                loc, nrm = raycast_ground(sidewalk_bvh, px, py, bz + 0.18, search_up=4.5)
                if loc is None or (nrm and nrm.z < 0.88):
                    continue
                if _near_bvh_xy(ramp_bvh, loc.x, loc.y, loc.z, 1.8) or _near_bvh_xy(driveway_bvh, loc.x, loc.y, loc.z, 2.0):
                    continue
                if _near_bvh_xy(rail_bvh, loc.x, loc.y, loc.z, 1.5):
                    continue
                to_road_x = -lat_v.x * side
                to_road_y = -lat_v.y * side
                hit_r, _ = raycast_ground(asphalt_bvh, loc.x + to_road_x * 2.8, loc.y + to_road_y * 2.8, loc.z, search_up=4.0)
                if hit_r is None:
                    continue
                z_rot = math.atan2(to_road_y, to_road_x) - math.pi * 0.5
                lib.spawn_instance(f"sf_lamp_cobra_{len(placed_lamps):02d}", lamp_col, target_col, loc - Vector((0, 0, 0.04)), Euler((0.0, 0.0, z_rot)))
                placed_lamps.append((loc.x, loc.y))
                occupied_xy.append((loc.x, loc.y))
                placed_one = True
                break
            if placed_one:
                break
    return len(placed_lamps)


def _place_signal_assemblies(
    lib: PrototypeLibrary,
    signal_props: List[dict],
    junction_centers: List[Tuple[float, float]],
    bldg_rings: List[Tuple[float, float, float, float, float, List[Tuple[float, float]]]],
    sidewalk_bvh: Optional[BVHTree],
    road_bvh: Optional[BVHTree],
    ramp_bvh: Optional[BVHTree],
    rail_bvh: Optional[BVHTree],
    bvh: Optional[BVHTree],
    walk_xy: List[Tuple[float, float]],
    occupied_xy: List[Tuple[float, float]],
    target_col: bpy.types.Collection,
) -> Tuple[int, int, int]:
    """Assemble realistic Caltrans mast-arm signal poles (ONE pole + arm + mounts + lit heads + ped countdowns)."""
    if signal_props and all("head_offset_xyz" in p for p in signal_props):
        from modules.registered_signals import place
        return place(lib,signal_props,target_col,occupied_xy,_apply_weathered_sf_metal_pole_materials,_h)
    mast_groups: List[List[dict]] = []
    ped_singles: List[dict] = []
    for p in signal_props:
        kind = (p.get("kind") or "").lower()
        arm_l = float(p.get("arm_length_m") or 0.0)
        h_m = float(p.get("height_m") or 0.0)
        is_mast = (kind == "signal_mast_arm") or (arm_l >= 1.5) or (h_m >= 5.0)
        if not is_mast:
            ped_singles.append(p)
            continue
        px, py = float(p["pos_xyz"][0]), float(p["pos_xyz"][1])
        placed_g = False
        for grp in mast_groups:
            gx, gy = float(grp[0]["pos_xyz"][0]), float(grp[0]["pos_xyz"][1])
            if math.hypot(px - gx, py - gy) < 0.65:
                grp.append(p)
                placed_g = True
                break
        if not placed_g:
            mast_groups.append([p])

    mast_count = 0
    ped_count = 0
    head_count = 0

    head_red_glb = cat.signal_part_glb("signalHead")
    ped_head_glb = cat.signal_part_glb("pedHead")
    head_red_res = lib.load_glb_prototype("sig_head_red", head_red_glb, signal_phase="red") if head_red_glb else None
    head_grn_res = lib.load_glb_prototype("sig_head_green", head_red_glb, signal_phase="green") if head_red_glb else None
    ped_red_res = lib.load_glb_prototype("sig_ped_red", ped_head_glb, signal_phase="red") if ped_head_glb else None
    ped_off_res = lib.load_glb_prototype("sig_ped_off", ped_head_glb, signal_phase="green") if ped_head_glb else None

    for gi, grp in enumerate(mast_groups):
        p0 = grp[0]
        pid = str(p0.get("id", f"m{gi}"))
        hv = _h(pid)
        gx, gy, gz = float(p0["pos_xyz"][0]), float(p0["pos_xyz"][1]), float(p0["pos_xyz"][2])
        yaw = float(p0.get("yaw_rad", 0.0))

        hit_loc, _ = raycast_ground(sidewalk_bvh, gx, gy, gz, search_up=5.0)
        if hit_loc is None:
            hit_loc, _ = raycast_ground(bvh, gx, gy, gz, search_up=5.0)
        ground_p = hit_loc if hit_loc is not None else Vector((gx, gy, gz))
        if min_dist_to_walk((ground_p.x, ground_p.y), walk_xy) < 0.78:
            continue
        if _near_bvh_xy(ramp_bvh, ground_p.x, ground_p.y, ground_p.z, 0.55) or _near_bvh_xy(rail_bvh, ground_p.x, ground_p.y, ground_p.z, 1.2):
            continue

        galv = (hv % 3 == 0)
        pole_style = "galvanized" if galv else "olive_charcoal"
        pole_glb = cat.signal_part_glb("mastPole", galvanised=galv)
        if not pole_glb:
            continue
        pole_res = lib.load_glb_prototype(f"sig_mastPole_{int(galv)}", pole_glb)
        if not pole_res:
            continue
        _apply_weathered_sf_metal_pole_materials(pole_res[0], style=pole_style)

        max_arm = max(float(it.get("arm_length_m") or 4.5) for it in grp)
        max_arm = max(3.5, min(11.5, max_arm))
        arm_ang = math.pi - yaw
        if road_bvh is not None:
            best_ang = arm_ang
            best_score = -1e9
            for cand_ang in (math.pi - yaw, yaw, yaw + math.pi * 0.5, yaw - math.pi * 0.5):
                ca, sa = math.cos(cand_ang), math.sin(cand_ang)
                score = 0.0
                for d_t in (2.5, min(max_arm * 0.65, 5.0), max_arm):
                    tx, ty = ground_p.x + ca * d_t, ground_p.y + sa * d_t
                    if _dist_point_to_bldg_rings(tx, ty, bldg_rings) < 0.8:
                        score -= 10.0
                    rh, _ = raycast_ground(road_bvh, tx, ty, ground_p.z, search_up=4.0)
                    if rh is not None:
                        score += 3.0
                if abs(cand_ang - (math.pi - yaw)) < 1e-3:
                    score += 0.5
                if score > best_score:
                    best_score = score
                    best_ang = cand_ang
            arm_ang = best_ang

        lib.spawn_instance(
            f"sig_mast_pole_{pid}",
            pole_res[0],
            target_col,
            ground_p - Vector((0.0, 0.0, 0.06)),
            Euler((0.0, 0.0, arm_ang)),
        )
        occupied_xy.append((ground_p.x, ground_p.y))
        mast_count += 1

        arm_z = 5.60
        arm_glb, arm_nom_len = cat.signal_arm_glb(max_arm, galvanised=galv)
        if arm_glb:
            ares = lib.load_glb_prototype(f"sig_{arm_glb.stem}", arm_glb)
            if ares:
                _apply_weathered_sf_metal_pole_materials(ares[0], style=pole_style)
                sx = max(0.75, min(1.02, (max_arm + 0.45) / max(arm_nom_len, 1.0)))
                lib.spawn_instance(
                    f"sig_mast_arm_{pid}",
                    ares[0],
                    target_col,
                    ground_p + Vector((0.0, 0.0, arm_z)),
                    Euler((0.0, 0.0, arm_ang)),
                    (sx, 1.0, 1.0),
                )
        root_glb = cat.signal_part_glb("armRoot", galvanised=galv)
        if root_glb:
            rres = lib.load_glb_prototype(f"sig_armRoot_{int(galv)}", root_glb)
            if rres:
                _apply_weathered_sf_metal_pole_materials(rres[0], style=pole_style)
                lib.spawn_instance(
                    f"sig_arm_root_{pid}",
                    rres[0],
                    target_col,
                    ground_p + Vector((0.0, 0.0, arm_z)),
                    Euler((0.0, 0.0, arm_ang)),
                )

        arm_dir = Vector((math.cos(arm_ang), math.sin(arm_ang), 0.0))
        perp_l = Vector((-arm_dir.y, arm_dir.x, 0.0))
        face_dir = perp_l
        if junction_centers:
            jc = min(junction_centers, key=lambda c: math.hypot(c[0] - ground_p.x, c[1] - ground_p.y))
            to_jc = Vector((jc[0] - ground_p.x, jc[1] - ground_p.y, 0.0))
            if to_jc.dot(perp_l) < 0.0:
                face_dir = -perp_l
        face_ang = math.atan2(face_dir.y, face_dir.x)
        head_zrot = face_ang + math.pi * 0.5
        phase_is_green = abs(math.cos(face_ang)) >= abs(math.sin(face_ang))
        hres = head_grn_res if phase_is_green else head_red_res
        mount_glb = cat.signal_part_glb("mastMount0", galvanised=galv)
        mres = lib.load_glb_prototype(f"sig_mastMount_{int(galv)}", mount_glb) if mount_glb else None
        if mres:
            _apply_weathered_sf_metal_pole_materials(mres[0], style=pole_style)

        used_dists: List[float] = []
        for hi, it in enumerate(sorted(grp, key=lambda x: float(x.get("arm_length_m") or 4.0))):
            ad = max(2.2, min(max_arm, float(it.get("arm_length_m") or 4.0)))
            if any(abs(ad - ud) < 1.1 for ud in used_dists):
                continue
            used_dists.append(ad)
            h_pos = ground_p + arm_dir * ad + Vector((0.0, 0.0, arm_z - 0.14))
            if mres:
                lib.spawn_instance(
                    f"sig_mount_{pid}_{hi}",
                    mres[0],
                    target_col,
                    ground_p + arm_dir * ad + Vector((0.0, 0.0, arm_z)),
                    Euler((0.0, 0.0, arm_ang)),
                )
            if hres:
                lib.spawn_instance(
                    f"sig_head_{pid}_{hi}",
                    hres[0],
                    target_col,
                    h_pos,
                    Euler((0.0, 0.0, head_zrot)),
                )
                head_count += 1

        if hres:
            lib.spawn_instance(
                f"sig_side_head_{pid}",
                hres[0],
                target_col,
                ground_p + arm_dir * 0.32 + Vector((0.0, 0.0, 3.15)),
                Euler((0.0, 0.0, head_zrot)),
            )
            head_count += 1
        pres = ped_off_res if phase_is_green else ped_red_res
        if pres:
            ped_mount_glb = cat.signal_part_glb("pedMountMast", galvanised=galv)
            if ped_mount_glb:
                pmres = lib.load_glb_prototype(f"sig_pedMountMast_{int(galv)}", ped_mount_glb)
                if pmres:
                    _apply_weathered_sf_metal_pole_materials(pmres[0], style=pole_style)
                    lib.spawn_instance(
                        f"sig_ped_mount_{pid}",
                        pmres[0],
                        target_col,
                        ground_p + Vector((0.0, 0.0, 2.60)),
                        Euler((0.0, 0.0, arm_ang)),
                    )
            lib.spawn_instance(
                f"sig_ped_{pid}",
                pres[0],
                target_col,
                ground_p + arm_dir * 0.30 + Vector((0.0, 0.0, 2.60)),
                Euler((0.0, 0.0, arm_ang + math.pi * 0.5)),
            )

    for si, p in enumerate(ped_singles):
        pid = str(p.get("id", f"p{si}"))
        hv = _h(pid)
        gx, gy, gz = float(p["pos_xyz"][0]), float(p["pos_xyz"][1]), float(p["pos_xyz"][2])
        yaw = float(p.get("yaw_rad", 0.0))

        if any(math.hypot(gx - ox, gy - oy) < 0.85 for ox, oy in occupied_xy):
            continue
        hit_loc, _ = raycast_ground(sidewalk_bvh, gx, gy, gz, search_up=5.0)
        if hit_loc is None:
            hit_loc, _ = raycast_ground(bvh, gx, gy, gz, search_up=5.0)
        ground_p = hit_loc if hit_loc is not None else Vector((gx, gy, gz))
        if min_dist_to_walk((ground_p.x, ground_p.y), walk_xy) < 0.80:
            continue
        if _near_bvh_xy(ramp_bvh, ground_p.x, ground_p.y, ground_p.z, 0.55) or _near_bvh_xy(rail_bvh, ground_p.x, ground_p.y, ground_p.z, 1.2):
            continue

        galv = (hv % 3 == 0)
        pp_glb = cat.signal_part_glb("pedestalPole", galvanised=galv)
        if not pp_glb:
            continue
        pp_res = lib.load_glb_prototype(f"sig_pedPole_{int(galv)}", pp_glb)
        if not pp_res:
            continue
        _apply_weathered_sf_metal_pole_materials(pp_res[0], style="galvanized" if galv else "olive_charcoal")
        lib.spawn_instance(
            f"sig_ped_pole_{pid}",
            pp_res[0],
            target_col,
            ground_p - Vector((0.0, 0.0, 0.06)),
            Euler((0.0, 0.0, yaw)),
        )
        occupied_xy.append((ground_p.x, ground_p.y))
        ped_count += 1

        pres = ped_red_res if (hv % 2 == 0) else ped_off_res
        if pres:
            face_z = (math.pi - yaw) + math.pi * 0.5
            lib.spawn_instance(
                f"sig_ped_head_{pid}",
                pres[0],
                target_col,
                ground_p + Vector((0.0, 0.0, 2.65)),
                Euler((0.0, 0.0, face_z)),
            )

    return mast_count, ped_count, head_count


# ---------------------------------------------------------------------------
# MAIN UNIFIED STAGE 2 PROPS & DRESSING ENTRYPOINT
# ---------------------------------------------------------------------------

def populate_props_and_dressing(
    scene: bpy.types.Scene,
    props_json: dict,
    street_objs: List[bpy.types.Object],
    walk_xy: List[Tuple[float, float]],
    target_col: bpy.types.Collection,
    buildings_json: Optional[dict] = None,
    geometry_2d: Optional[dict] = None,
) -> dict:
    """Populate all Stage 2 props, vehicles, recessed tree wells, poles/wires, aged signs, furniture & pedestrians."""
    # Build shared read-only BVHs ONCE and pass down to all 4 specialist modules!
    swp_bvhs = swp.build_street_bvhs(street_objs)
    bvh = swp_bvhs.get("all")
    sidewalk_bvh = swp_bvhs.get("sidewalk")
    asphalt_bvh = swp_bvhs.get("asphalt")
    gutter_bvh = swp_bvhs.get("gutter")
    red_curb_bvh = swp_bvhs.get("red_curb")
    ramp_bvh = swp_bvhs.get("ramp")
    driveway_bvh = swp_bvhs.get("driveway")
    crosswalk_bvh = swp_bvhs.get("crosswalk")
    bike_lane_bvh = swp_bvhs.get("bike_lane")

    curb_bvh = build_street_bvh(street_objs, name_substrs=("curb_top", "curb_face"))
    road_bvh = build_street_bvh(street_objs, name_substrs=("asphalt", "gutter", "junction_pad", "parking_lot"))
    lot_bvh = build_street_bvh(street_objs, name_substrs=("lot_ground",))
    parking_lot_bvh = build_street_bvh(street_objs, name_substrs=("parking_lot",))
    # Trail materials share a sidewalk mesh. Match the dedicated rail mesh, not "trail".
    rail_bvh = build_street_bvh(street_objs, name_substrs=("street_rail", "mat_rail"))

    # Pre-index building 2D footprints + roof elevations for 3D clearance checks
    bldg_rings: List[Tuple[float, float, float, float, float, List[Tuple[float, float]]]] = []
    if buildings_json:
        for b in buildings_json.get("buildings") or []:
            pts = b.get("footprint_xy") or []
            if len(pts) >= 3:
                ring = [(float(p[0]), float(p[1])) for p in pts]
                xs = [p[0] for p in ring]
                ys = [p[1] for p in ring]
                z_base = float(b.get("ground_z_m") or b.get("base_z_m") or 0.0)
                h_b = float(b.get("height_m") or 12.0)
                bldg_rings.append((min(xs), max(xs), min(ys), max(ys), z_base + h_b, ring))

    j_centers = [(float(jc[0]), float(jc[1])) for jc in ((geometry_2d or {}).get("junction_centers") or []) if len(jc) >= 2]

    lib = PrototypeLibrary(scene)
    counts: Dict[str, object] = {
        "modules_wired": [
            "vehicles_detail",
            "foliage_and_wells",
            "overhead_wires",
            "street_wear_and_props",
        ],
        "audit": {},
    }
    occupied_xy: List[Tuple[float, float]] = []
    tree_well_records: List[dict] = []
    trees_branch_adjusted = 0
    trees_branch_skipped = 0

    def bump(k: str, n: int = 1):
        counts[k] = int(counts.get(k, 0)) + n

    if props_json.get("wheel_stops"):
        from modules import wheel_stops
        counts["wheel_stops"] = wheel_stops.place(
            props_json["wheel_stops"], target_col, road_bvh, occupied_xy)
    # Split exported props into dedicated pipelines
    raw_props = props_json.get("props") or []
    signal_props: List[dict] = []
    sign_props: List[dict] = []
    other_props: List[dict] = []
    for p in raw_props:
        k = (p.get("kind") or "").lower()
        if k in ("signal", "signal_pole", "signal_mast_arm"):
            signal_props.append(p)
        elif k == "sign":
            sign_props.append(p)
        else:
            other_props.append(p)

    # --- 1A. Caltrans Traffic Signal Mast Arms & Ped Countdowns ---
    n_mast, n_ped_sig, n_heads = _place_signal_assemblies(
        lib, signal_props, j_centers, bldg_rings, sidewalk_bvh, road_bvh, ramp_bvh, rail_bvh, bvh, walk_xy, occupied_xy, target_col
    )
    if n_mast + n_ped_sig:
        bump("signals", n_mast + n_ped_sig)
    if n_mast:
        bump("signal_mast_arms", n_mast)
    if n_heads:
        bump("signal_heads", n_heads)

    # --- 1B. Aged/Scratched Stacked SF Street Signs (`modules.street_wear_and_props`) ---
    signs_res = swp.place_aged_sf_signs(
        scene,
        target_col,
        sign_props,
        street_objs,
        walk_xy,
        lib=lib,
        bvhs=swp_bvhs,
        occupied_xy=occupied_xy,
        bldg_rings=bldg_rings,
        add_backing_channels=True,
    )
    if signs_res:
        counts["signs_detail"] = signs_res
        if signs_res.get("sign_posts", 0):
            bump("sign_posts", int(signs_res["sign_posts"]))
        if signs_res.get("sign_plates", 0):
            bump("signs", int(signs_res["sign_plates"]))

    # --- 1C. Exported Street Trees (slender 0.22–0.42 m trunks, ZERO park cypresses, >= 2.65 m canopy, 100% wells!) ---
    def sign_sightline(x, y):
        # Reserve the panel itself and its short approach sightline. A code-
        # generated planting must give way to a registered traffic control.
        headroom=0.
        for post in sign_props:
            dx,dy=x-post["pos_xyz"][0],y-post["pos_xyz"][1]
            d=math.hypot(dx,dy)
            if d>12.:continue
            for plate in post.get("plates",[]):
                nx,ny=plate["face"]
                front,side=nx*dx+ny*dy,abs(ny*dx-nx*dy)
                safety=plate["category"] in ("STOP","ALL WAY","YIELD")
                sight=0 < front < (16. if safety else 5.5) and side<plate["size"][0]*.5+(1.15 if safety else .47)
                if d<(2.45 if safety else 1.32) or sight:
                    return True, 3.8
                if d<3.4:
                    headroom=max(headroom,plate["center_m"]+plate["size"][1]*.5+.38)
        for post in signal_props:
            if math.hypot(x-post["pos_xyz"][0],y-post["pos_xyz"][1])<1.7:
                return True,3.8
        return False,headroom
    sightlines = fw.ApproachSightlines(sign_props, (geometry_2d or {}).get("sign_approaches"))
    placed_tree_xy: List[Tuple[float, float]] = []
    max_trunk_diam_seen = 0.0
    min_tree_walk_dist_seen = 999.0
    for p in other_props:
        pid = str(p.get("id", "0"))
        kind = (p.get("kind") or "").lower()
        subtype = (p.get("subtype") or "").lower()
        pos = p.get("pos_xyz") or [0.0, 0.0, 0.0]
        yaw = float(p.get("yaw_rad", 0.0))
        height_m = float(p.get("height_m") or 0.0)
        gx, gy, gz = float(pos[0]), float(pos[1]), float(pos[2])

        hit_loc, _ = raycast_ground(sidewalk_bvh if kind == "tree" else bvh, gx, gy, gz, search_up=5.0)
        if hit_loc is None:
            hit_loc, _ = raycast_ground(bvh, gx, gy, gz, search_up=5.0)
        ground_p = hit_loc if hit_loc is not None else Vector((gx, gy, gz))
        d_walk = min_dist_to_walk((ground_p.x, ground_p.y), walk_xy)
        hv = _h(pid)

        if kind == "tree":
            # Keep sidewalk trunks >= 1.85 m clear of walk camera centerline (never fills frame or buries lens!)
            if d_walk < 1.85:
                continue
            # Prevent overlapping/fused double trunks (`place_05/f1480`)
            if any(math.hypot(ground_p.x - tx, ground_p.y - ty) < 2.80 for tx, ty in placed_tree_xy):
                continue
            if _near_bvh_xy(ramp_bvh, ground_p.x, ground_p.y, ground_p.z, 1.35):
                continue
            if _near_bvh_xy(driveway_bvh, ground_p.x, ground_p.y, ground_p.z, 1.65):
                continue
            if _near_bvh_xy(rail_bvh, ground_p.x, ground_p.y, ground_p.z, 1.75):
                continue
            if _dist_point_to_bldg_rings(ground_p.x, ground_p.y, bldg_rings) < 0.85:
                continue
            # Keep trunk center well behind curb face so trunk NEVER overhangs curb or bike lane (`place_06/f0880`)
            d_curb = _dist_bvh_xy(asphalt_bvh, ground_p.x, ground_p.y, ground_p.z, search_r=3.2)
            d_bike = _dist_bvh_xy(bike_lane_bvh, ground_p.x, ground_p.y, ground_p.z, search_r=2.5)
            if d_curb < 0.58 or d_bike < 0.58:
                continue
            if asphalt_bvh is not None:
                ah, _ = raycast_ground(asphalt_bvh, ground_p.x, ground_p.y, ground_p.z + 0.5, search_up=1.0)
                sh, _ = raycast_ground(sidewalk_bvh, ground_p.x, ground_p.y, ground_p.z + 0.5, search_up=1.0)
                if ah is not None and sh is None:
                    continue

            blocks_view, trim_height = sign_sightline(ground_p.x,ground_p.y)
            if blocks_view and subtype == "rulebook_street_tree":
                counts.setdefault("sightline_clearance",[]).append(pid)
                continue
            prof = _resolve_sidewalk_tree_profile(subtype, seed_hash=hv)
            v_idx = (hv // 7) % len(SF_SIDEWALK_TREE_VARIANTS[prof])
            res = lib.load_photoreal_tree_prototype(prof, v_idx)
            if res is None:
                continue
            col, _, dims, tkey = res
            clear_z, trunk_diam_1m, low_pts = lib.tree_bark_meta.get(tkey, (2.8, 0.34, []))

            # Natural varied SF street-tree height (6.5–12.0 m) strictly capping final trunk diam <= 0.40 m!
            if 5.5 <= height_m <= 13.5:
                target_h = height_m * (0.86 + ((hv % 11) / 10.0) * 0.18)
            else:
                target_h = 7.4 + ((hv % 9) / 8.0) * 4.2
            sc = target_h / max(dims.z, 1.0)
            # Enforce realistic SF sidewalk trunk diameter [0.22 .. 0.40 m] & clear trunk >= 2.60 m
            sc_max_trunk = 0.40 / max(trunk_diam_1m, 0.18)
            sc_min_trunk = 0.22 / max(trunk_diam_1m, 0.18)
            sc_min_head = 2.62 / max(clear_z, 0.90)
            sc = max(0.68, sc_min_trunk, sc_min_head, min(sc, sc_max_trunk, 1.06))
            if sc > sc_max_trunk * 1.04:
                sc = min(sc, sc_max_trunk)
            base_yaw = yaw + (hv % 628) / 100.0

            # CRITICAL WALK-CAPSULE CHECK (`@integrator #141`): enforce >= 0.52 m clear of 0.40–1.85 m walk capsule!
            if d_walk < 5.5:
                solved = _solve_clear_tree_transform(
                    ground_p, base_yaw, sc, clear_z, low_pts, walk_xy, bvh, min_capsule_clear_m=0.52
                )
                if solved is None:
                    # Fallback to slender airy high-canopy SF `gum` (NEVER giant park cypress!)
                    res_alt = lib.load_photoreal_tree_prototype("gum", 0)
                    if res_alt is not None:
                        col_a, _, dims_a, tkey_a = res_alt
                        cz_a, td_a, lp_a = lib.tree_bark_meta.get(tkey_a, (3.5, 0.33, []))
                        sc_a = max(0.74, min(0.40 / max(td_a, 0.20), target_h / max(dims_a.z, 1.0)))
                        solved = _solve_clear_tree_transform(
                            ground_p, base_yaw, sc_a, cz_a, lp_a, walk_xy, bvh, min_capsule_clear_m=0.52
                        )
                        if solved is not None:
                            col = col_a
                            trunk_diam_1m = td_a
                if solved is None:
                    trees_branch_skipped += 1
                    continue
                if abs(solved[0] - sc) > 1e-3 or abs(solved[1] - base_yaw) > 1e-3:
                    trees_branch_adjusted += 1
                sc, base_yaw = solved

            # Subtle organic crown aspect & natural micro-lean (±1.6°) so street trees never read as identical clones
            xy_jit = 0.91 + ((hv % 19) / 18.0) * 0.16
            # Ensure trunk stays strictly <= 0.42 m even after subtle xy jitter
            if trunk_diam_1m * sc * xy_jit > 0.42:
                xy_jit = min(xy_jit, 0.41 / max(trunk_diam_1m * sc, 0.10))
            lean_x = math.radians((((hv >> 4) % 17) - 8) * 0.20)
            lean_y = math.radians((((hv >> 8) % 17) - 8) * 0.20)

            # Retain surveyed trunk locations. Use a raised crown next to
            # installed signs so leaves do not hang across their faces.
            height_scale=sc
            if trim_height:
                height_scale=max(sc,min(12./max(dims.z,1.),trim_height/max(clear_z,.9)))
            tree_instance = lib.spawn_instance(
                f"tree_{pid}",
                col,
                target_col,
                ground_p - Vector((0.0, 0.0, 0.06)),
                Euler((lean_x, lean_y, base_yaw)),
                (sc * xy_jit, sc * xy_jit, height_scale),
            )
            if subtype == 'rulebook_street_tree' and p.get('measurement_status') == 'rulebook_unfinished':
                conflict = sightlines.conflicts(tree_instance)
                if conflict:
                    bpy.data.objects.remove(tree_instance, do_unlink=True)
                    counts.setdefault("sightline_clearance", []).append(pid)
                    counts.setdefault("approach_occluders", {})[pid] = conflict
                    continue
            occupied_xy.append((ground_p.x, ground_p.y))
            placed_tree_xy.append((ground_p.x, ground_p.y))
            max_trunk_diam_seen = max(max_trunk_diam_seen, trunk_diam_1m * sc * xy_jit)
            min_tree_walk_dist_seen = min(min_tree_walk_dist_seen, d_walk)
            bump("trees")

            # 100% RECESSED SF TREE WELL (`modules.foliage_and_wells`)!
            d_bldg = _dist_point_to_bldg_rings(ground_p.x, ground_p.y, bldg_rings)
            is_plaza = (d_curb > 2.6 and d_bldg > 2.6 and d_walk > 2.3)
            well_rec = fw.spawn_tree_well(
                tree_id=pid,
                location=ground_p,
                yaw=yaw,
                target_col=target_col,
                sidewalk_bvh=sidewalk_bvh,
                ground_bvh=bvh,
                asphalt_bvh=asphalt_bvh,
                ramp_bvh=ramp_bvh,
                bldg_rings=bldg_rings,
                walk_xy=walk_xy,
                proto_root=lib.proto_root,
                variant="plaza_planter" if is_plaza else "auto",
                is_plaza=is_plaza,
                seed_hash=hv,
                stats=counts,
            )
            if well_rec is not None:
                tree_well_records.append(well_rec)

        elif kind == "lamp":
            if d_walk < 0.85 or _near_bvh_xy(ramp_bvh, ground_p.x, ground_p.y, ground_p.z, 0.75):
                continue
            prop_key = "lamp_historic" if "historic" in subtype else "lamp_cobra"
            glb = cat.street_prop_glb(prop_key, near_camera=False)
            if glb:
                res = lib.load_glb_prototype(f"prop_{prop_key}_2k", glb)
                if res:
                    _apply_weathered_sf_metal_pole_materials(
                        res[0], style="olive_charcoal" if prop_key == "lamp_historic" else "galvanized"
                    )
                    lib.spawn_instance(f"lamp_{pid}", res[0], target_col, ground_p - Vector((0, 0, 0.04)), Euler((0.0, 0.0, yaw)))
                    occupied_xy.append((ground_p.x, ground_p.y))
                    bump("lamps")

        else:
            if d_walk < 0.85 or _near_bvh_xy(ramp_bvh, ground_p.x, ground_p.y, ground_p.z, 0.85):
                continue
            kind_map = {
                "hydrant": "hydrant", "bin": "waste_bin", "waste_bin": "waste_bin", "trash": "waste_bin",
                "bench": "bench", "meter": "parking_meter", "parking_meter": "parking_meter",
                "pay_station": "pay_station", "bollard": "bollard", "bike_rack": "bike_rack",
                "shelter": "transit_shelter", "bus_stop": "bus_stop_flag", "utility_box": "utility_box",
                "utility_pole": "utility_pole", "mailbox": "mailbox", "carts": "recology_carts",
                "news_box": "news_box",
            }
            mapped = kind_map.get(kind) or kind_map.get(subtype)
            if mapped:
                glb = cat.street_prop_glb(mapped, near_camera=False)
                if glb:
                    res = lib.load_glb_prototype(f"prop_{mapped}_2k", glb)
                    if res:
                        if mapped == "recology_carts":
                            swp.apply_matte_recology_bin_materials(res[0])
                        elif mapped == "hydrant":
                            swp.apply_weathered_hydrant_materials(res[0], variant="yellow_white_top")
                        else:
                            swp.apply_weathered_furniture_materials(res[0], kind=mapped)
                        lib.spawn_instance(f"prop_{mapped}_{pid}", res[0], target_col, ground_p, Euler((0.0, 0.0, yaw)))
                        occupied_xy.append((ground_p.x, ground_p.y))
                        bump(mapped)

    # Keep the real approach and the turning space at the sill available.
    # Only procedural decorations consult this list; the measured inventory
    # above retains its own anchor and is checked by the approach cook.
    for lot in (buildings_json or {}).get("buildings", []):
        for path in lot.get("approaches") or []:
            for a, b in zip(path["axis"], path["axis"][1:]):
                width = 0.5 * path["width"]
                length = max(0.001, math.dist(a, b))
                u, v = (b[0]-a[0])/length, (b[1]-a[1])/length
                steps = int(math.ceil(length/0.4))
                for j in range(steps+1):
                    s = j*length/steps
                    for k in (-0.75, 0.0, 0.75):
                        occupied_xy.append((a[0]+s*u-k*width*v,a[1]+s*v+k*width*u))

    # --- 2. Overhead SF Utility & Muni Poles + Hyperbolic Catenary Wires (`modules.overhead_wires`) + Cobra Lamps ---
    ow_stats = ow.build_overhead_poles_and_wires(
        target_col,
        sidewalk_bvh,
        buildings_json or {"buildings": []},
        props_json,
        walk_xy,
        counts,
        asphalt_bvh=asphalt_bvh,
        ramp_bvh=ramp_bvh,
        driveway_bvh=driveway_bvh,
        curb_bvh=curb_bvh,
        occupied_xy=occupied_xy,
        street_objs=street_objs,
    )
    if ow_stats and ow_stats is not counts:
        counts["overhead_wires"] = ow_stats

    bays = props_json.get("parking_bays") or []
    if int(counts.get("lamps", 0)) == 0:
        n_lamps_fb = _place_cobra_lamps_fallback(
            lib, bays, bldg_rings, sidewalk_bvh, asphalt_bvh, ramp_bvh, driveway_bvh, rail_bvh, walk_xy, occupied_xy, target_col
        )
        if n_lamps_fb:
            bump("lamps", n_lamps_fb)

    # --- 3. Parked Cars & S5 Off-Street Parking Lots (`modules.vehicles_detail`) ---
    # Note: `vd.spawn_stage2_vehicles(..., stats=counts)` updates `counts["parked_cars"]`,
    # `counts["vehicles_audit"]`, and `counts["audit"]` in-place and returns `counts` itself.
    vd_stats = vd.spawn_stage2_vehicles(
        target_col,
        bvh,
        asphalt_bvh,
        walk_xy,
        bays,
        prop_catalog=cat,
        stats=counts,
        street_objs=street_objs,
        buildings_json=buildings_json,
        scene=scene,
        lod0_radius_m=22.0,
        hill_steer_grade=0.03,
        red_curb_bvh=red_curb_bvh,
        driveway_bvh=driveway_bvh,
        crosswalk_bvh=crosswalk_bvh,
        ramp_bvh=ramp_bvh,
        bike_lane_bvh=bike_lane_bvh,
        rail_bvh=rail_bvh,
        sidewalk_bvh=sidewalk_bvh,
        parking_lot_bvh=parking_lot_bvh,
        road_bvh=road_bvh,
    )
    if isinstance(vd_stats, dict) and vd_stats is not counts:
        counts["vehicles_detail"] = vd_stats

    # --- 4. Weathered SF Street Furniture, Storm Grates, Meters, Cabinets & Micro-Detritus (`modules.street_wear_and_props`) ---
    swp_stats = swp.dress_street_furniture(
        scene,
        target_col,
        props_json,
        street_objs,
        walk_xy,
        buildings_json=buildings_json,
        geometry_2d=geometry_2d,
        lib=lib,
        bvhs=swp_bvhs,
        occupied_xy=occupied_xy,
        include_detritus=True,
        max_detritus=12,
    )
    if swp_stats and swp_stats is not counts:
        counts["street_furniture_detail"] = swp_stats
        swp_counts = swp_stats.get("counts") if isinstance(swp_stats.get("counts"), dict) else swp_stats
        for k_src, k_dst in (
            ("hydrants", "hydrants"),
            ("storm_drains", "storm_drains"),
            ("parking_meters", "parking_meters"),
            ("recology_carts", "recology_carts"),
            ("waste_bins", "waste_bin"),
            ("waste_bin", "waste_bin"),
            ("utility_boxes", "utility_box"),
            ("utility_box", "utility_box"),
            ("traffic_cabinets", "traffic_cabinets"),
            ("pull_boxes", "pull_boxes"),
            ("bus_stop_flags", "bus_stop_flags"),
            ("bollards", "bollards"),
            ("micro_detritus", "micro_detritus"),
        ):
            if swp_counts.get(k_src):
                bump(k_dst, int(swp_counts[k_src]))

    # 4B. Supplemental SF news boxes, USPS mailboxes, and bike racks along wide sidewalk building fronts
    if sidewalk_bvh is not None and bldg_rings:
        wall_cands: List[Tuple[float, float, float]] = []
        for _minx, _maxx, _miny, _maxy, _ztop, ring in bldg_rings:
            n = len(ring)
            for i in range(n):
                x0, y0 = ring[i]
                x1, y1 = ring[(i + 1) % n]
                sl = math.hypot(x1 - x0, y1 - y0)
                if sl < 4.5:
                    continue
                mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                dw = min_dist_to_walk((mx, my), walk_xy)
                if not (2.5 <= dw <= 65.0):
                    continue
                tx, ty = (x1 - x0) / sl, (y1 - y0) / sl
                nx, ny = ty, -tx
                yaw_w = math.atan2(ny, nx)
                for sign in (1.0, -1.0):
                    cx_w, cy_w = mx + nx * sign * 0.78, my + ny * sign * 0.78
                    if _dist_point_to_bldg_rings(cx_w, cy_w, bldg_rings) >= 0.52:
                        wall_cands.append((cx_w, cy_w, yaw_w if sign > 0 else yaw_w + math.pi))
                        break
        w_idx = 0
        for pkind, max_n, min_w in (("news_box", 2, 1.50), ("mailbox", 2, 1.50), ("bike_rack", 2, 1.65)):
            glb = cat.street_prop_glb(pkind, near_camera=False)
            if not glb or not wall_cands:
                continue
            pres = lib.load_glb_prototype(f"prop_sf_{pkind}", glb)
            if not pres:
                continue
            swp.apply_weathered_furniture_materials(pres[0], kind=pkind)
            placed_k = 0
            for step_i in range(len(wall_cands)):
                cx_w, cy_w, yw = wall_cands[(w_idx + step_i * 7) % len(wall_cands)]
                if min_dist_to_walk((cx_w, cy_w), walk_xy) < min_w:
                    continue
                if any(math.hypot(cx_w - ox, cy_w - oy) < 4.2 for ox, oy in occupied_xy):
                    continue
                loc, nrm = raycast_ground(sidewalk_bvh, cx_w, cy_w, 50.0, search_up=120.0)
                if loc is not None and (nrm is None or nrm.z > 0.88):
                    if _near_bvh_xy(ramp_bvh, loc.x, loc.y, loc.z, 1.5) or _near_bvh_xy(driveway_bvh, loc.x, loc.y, loc.z, 2.0):
                        continue
                    if _dist_bvh_xy(asphalt_bvh, loc.x, loc.y, loc.z, search_r=1.8) < 0.65:
                        continue
                    lib.spawn_instance(f"sf_{pkind}_{placed_k}", pres[0], target_col, loc - Vector((0, 0, 0.015)), Euler((0.0, 0.0, yw)))
                    occupied_xy.append((loc.x, loc.y))
                    bump(pkind)
                    placed_k += 1
                    w_idx += 3
                    if placed_k >= max_n:
                        break

    # --- 5. Open `street_lot_ground` Yard Trees (100% `fw.spawn_tree_well(..., is_plaza=True)`) + Organic Leaves/Weeds ---
    if lot_bvh is not None and walk_xy:
        yard_protos = []
        for prof_y, vidx_y in (("pittosporum", 0), ("ficus", 1), ("lophostemon", 0)):
            res_y = lib.load_photoreal_tree_prototype(prof_y, vidx_y)
            if res_y is not None:
                yard_protos.append(res_y)
        placed_lot_trees: List[Tuple[float, float]] = []
        w_mid = walk_xy[len(walk_xy) // 2]
        if yard_protos:
            for k in range(240):
                if len(placed_lot_trees) >= 10:
                    break
                ang = k * 2.399963
                rad = 10.0 + math.sqrt(k) * 5.6
                sx = w_mid[0] + rad * math.cos(ang)
                sy = w_mid[1] + rad * math.sin(ang)
                if min_dist_to_walk((sx, sy), walk_xy) < 5.0:
                    continue
                if _dist_point_to_bldg_rings(sx, sy, bldg_rings) < 2.8:
                    continue
                if any(math.hypot(sx - px, sy - py) < 6.5 for px, py in placed_lot_trees):
                    continue
                loc, nrm = raycast_ground(lot_bvh, sx, sy, 50.0, search_up=120.0)
                if loc is None or (nrm and nrm.z < 0.85):
                    continue
                hit_any, _ = raycast_ground(bvh, sx, sy, loc.z + 2.0, search_up=2.0)
                if hit_any is not None and hit_any.z > loc.z + 0.08:
                    continue
                pcol_y, _, dims_y, _ = yard_protos[k % len(yard_protos)]
                target_h = 5.4 + (k % 4) * 0.95
                sc_s = max(0.55, min(0.85, target_h / max(dims_y.z, 1.0)))
                lot_tid = f"lot_{len(placed_lot_trees):02d}"
                lib.spawn_instance(
                    f"sf_lot_tree_{lot_tid}",
                    pcol_y, target_col,
                    loc - Vector((0.0, 0.0, 0.06)),
                    Euler((0.0, 0.0, ang)),
                    (sc_s, sc_s, sc_s),
                )
                well_rec = fw.spawn_tree_well(
                    tree_id=lot_tid,
                    location=loc,
                    yaw=ang,
                    target_col=target_col,
                    sidewalk_bvh=None,
                    ground_bvh=lot_bvh,
                    asphalt_bvh=asphalt_bvh,
                    ramp_bvh=ramp_bvh,
                    bldg_rings=bldg_rings,
                    walk_xy=walk_xy,
                    proto_root=lib.proto_root,
                    variant="plaza_planter",
                    is_plaza=True,
                    seed_hash=_h(lot_tid),
                    stats=counts,
                )
                if well_rec is not None:
                    tree_well_records.append(well_rec)
                bump("trees")
                bump("lot_trees")
                placed_lot_trees.append((sx, sy))

    # Curled 3D fallen dry-leaf clusters & muted dusty coastal crack weeds (`modules.foliage_and_wells`)
    org_stats = fw.spawn_ground_organics(
        target_col=target_col,
        tree_wells=tree_well_records,
        street_objs=street_objs,
        sidewalk_bvh=sidewalk_bvh,
        gutter_bvh=gutter_bvh,
        curb_bvh=curb_bvh,
        asphalt_bvh=asphalt_bvh,
        ramp_bvh=ramp_bvh,
        crosswalk_bvh=crosswalk_bvh,
        driveway_bvh=driveway_bvh,
        bldg_rings=bldg_rings,
        walk_xy=walk_xy,
        proto_root=lib.proto_root,
        max_total_tris=14500,
        stats=counts,
    )
    if org_stats:
        counts["ground_organics"] = org_stats

    # --- 6. Dark Weathered Cast-Iron Manhole Covers (strictly on ASPHALT, clear of crosswalks & Gate N2 rail!) ---
    mh_cols = []
    for i, acg_id in enumerate(("ManholeCover001", "ManholeCover003", "ManholeCover004")):
        c_mh = (
            swp.create_weathered_manhole_prototype(lib.proto_root, f"manhole_{i}", acg_id, 0.36)
            if hasattr(swp, "create_weathered_manhole_prototype")
            else _create_manhole_disc_prototype(lib, f"manhole_{i}", acg_id, 0.36)
        )
        if c_mh is not None:
            mh_cols.append(c_mh)
    if mh_cols and walk_xy and asphalt_bvh is not None:
        placed_mh: List[Tuple[float, float]] = []
        for idx in range(0, len(walk_xy), 210):
            wx, wy = walk_xy[idx]
            for ang in (0.0, 1.57, 3.14, 4.71):
                mx, my = wx + math.cos(ang) * 5.2, wy + math.sin(ang) * 5.2
                if any(math.hypot(mx - px, my - py) < 12.0 for px, py in placed_mh):
                    continue
                loc, nrm = raycast_ground(asphalt_bvh, mx, my, 50.0, search_up=120.0)
                if loc is not None and nrm is not None and nrm.z > 0.92:
                    if _near_bvh_xy(crosswalk_bvh, loc.x, loc.y, loc.z, 0.75) or _near_bvh_xy(rail_bvh, loc.x, loc.y, loc.z, 1.25):
                        continue
                    rot_q = nrm.to_track_quat("Z", "Y")
                    lib.spawn_instance(
                        f"manhole_{idx}",
                        mh_cols[idx % len(mh_cols)],
                        target_col,
                        loc + nrm * 0.004,
                        rot_q.to_euler(),
                    )
                    placed_mh.append((mx, my))
                    bump("manholes")
                    break

    # --- 7. Pedestrians (Round 2: ZERO unposed 45° A-pose Rocketbox mannequins anywhere!) ---
    # Rocketbox GLBs are static A-pose bind rigs that read immediately as CG mannequins (`place_02/f0850`,
    # `place_03/f0920`). Cleanly omitted per Stage 2 Round 2 critique (#212 / #214).
    ped_clean_n = 0
    min_ped_dist = None
    counts["pedestrians"] = 0

    # Final safety sweep: ensure EVERY image referenced by prop/module materials is <= 2K and re-packed!
    for img in bpy.data.images:
        if img.get("look_tier") == "4k":
            continue
        if max(img.size[0], img.size[1]) > 2048:
            # Street 4K images carry look_tier="4k"; cap any non-street prop image cleanly
            src_p = str(img.get("look_source_path") or img.filepath or "").lower()
            if "_4k" not in src_p and "4k-" not in src_p:
                if _cap_image_to_2k(img):
                    lib.prop_images_capped += 1

    # Aggregate unified audit summary
    audit = counts.setdefault("audit", {})
    if isinstance(audit, dict):
        trees_n = int(counts.get("trees", 0))
        wells_n = len(tree_well_records)
        counts["tree_wells"] = wells_n
        audit["tree_well_coverage_pct"] = round(100.0 * wells_n / trees_n, 1) if trees_n > 0 else 100.0
        audit["trees_max_trunk_diam_m"] = round(max_trunk_diam_seen, 3) if max_trunk_diam_seen > 0 else None
        audit["trees_min_walk_dist_m"] = round(min_tree_walk_dist_seen, 2) if min_tree_walk_dist_seen < 900.0 else None
        audit["trees_cypress_banned_sidewalk"] = True
        audit["trees_branch_adjusted_for_walk"] = trees_branch_adjusted
        audit["trees_branch_skipped_for_walk"] = trees_branch_skipped
        audit["pedestrians_clean_mesh_count"] = ped_clean_n
        audit["pedestrians_min_walk_dist_m"] = min_ped_dist
        audit["prop_images_capped_to_2k"] = lib.prop_images_capped
        audit["unique_prototypes_loaded"] = len(lib.cache)

    return counts


def enforce_and_audit_texture_resolution(near_4k_allowed_materials: set[str]) -> dict:
    """Enforce and report strict '4K ONLY within 1-2 m of eye (street surfaces), <= 2K elsewhere' gate.

    Any loaded image > 2048 px that is NOT referenced by an allowed near-eye material is
    automatically downscaled in-memory to <= 2048 px AND re-packed if packed so zero stray 4K maps
    ever survive `.blend` save/reload!
    """
    near_images = set()
    for mname in near_4k_allowed_materials:
        mat = bpy.data.materials.get(mname)
        if not mat or not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                near_images.add(node.image.name)

    report_4k = []
    report_2k = []
    downscaled = []
    for img in bpy.data.images:
        w, h = img.size[0], img.size[1]
        if w == 0 or h == 0:
            continue
        mx = max(w, h)
        if mx > 2048:
            if img.name in near_images or img.get("look_tier") == "4k":
                report_4k.append({"name": img.name, "size": [w, h], "tier": "4k_near_eye"})
            else:
                scale = 2048.0 / mx
                nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                img.scale(nw, nh)
                if img.packed_file is not None:
                    img.pack()
                downscaled.append({"name": img.name, "from": [w, h], "to": [nw, nh]})
                report_2k.append({"name": img.name, "size": [nw, nh], "tier": "2k_capped"})
        else:
            report_2k.append({"name": img.name, "size": [w, h], "tier": "2k_or_less"})

    return {
        "images_4k_near_eye_count": len(report_4k),
        "images_2k_or_less_count": len(report_2k),
        "auto_downscaled_count": len(downscaled),
        "images_4k_near_eye": report_4k,
        "auto_downscaled": downscaled,
    }

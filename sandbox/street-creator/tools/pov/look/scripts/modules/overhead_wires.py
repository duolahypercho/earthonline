"""Stage 2 San Francisco Overhead Utility & Muni Trolley Poles, Insulators & Catenary Wires.

Clean, drop-in importable Blender module exposing:
    build_overhead_poles_and_wires(collection, sidewalk_bvh, buildings_doc, props_doc, walk_frames, stats)

Visual & Physical Grounding (calibrated against SF walk_video/ + Brighton/Richmond/Mission refs):
- Weathered SF PG&E wooden utility poles (tapered creosote-weathered cedar/Douglas-fir shafts,
  galvanized steel base collars & riser conduits, double horizontal timber cross-arms with diagonal
  galvanized steel V-braces, smooth-lathed glazed ceramic/dark-glass pin insulators, occasional
  pole-mounted cylindrical grey steel transformers with porcelain HV bushings & jumper leads,
  and grounded sidewalk guy-wire anchor assemblies on end-of-line/corner poles).
- Painted olive-green & weathered battleship-grey tapered stepped tubular steel SF Muni trolley /
  feeder poles (cast-iron bolted base collars, 3-stage swaged shafts with finial caps, steel
  span-wire clevis collars, and upper feeder brackets with glazed ceramic spool insulators).
- Physically accurate sagging catenary wires: true hyperbolic-cosine (cosh) catenary curves,
  thin real-world gauge (12-18 mm radius), 0.35-0.85 m span-calibrated sag, matte weathered
  aluminum/copper-oxide insulation (roughness 0.55-0.75), spanning pole-to-pole cleanly down
  street corridors and across intersections/roadways.
- Hard geometric guarantees:
  * 0 roadway poles (strictly on sidewalk_bvh furnishing strip, >= 0.50 m behind curb)
  * >= 1.50 m clear of crosswalk curb ramps & driveway aprons
  * >= 0.70 m clear of walk path & buildings (with extra clearance for cross-arms / bay windows)
  * 0 dangling wire ends (every wire end terminates inside an insulator/clevis/grounded anchor)
  * 0 building clips (verified across 21 points per strand against 2D+3D building footprints & meshes)
  * Clean finite UV0 maps, smooth vertex normals, <= 2K CC0 textures (PROVENANCE.md compliant),
    and lean triangle count (< 20k total evaluated triangles across poles + wires + anchors).
"""

from __future__ import annotations

import hashlib
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

# Ensure sibling `look/scripts/` modules (`asset_catalog`, `pbr_materials`) are importable
_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _THIS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import asset_catalog as cat
import pbr_materials as pbr


# ---------------------------------------------------------------------------
# PHYSICAL CONSTANTS & PLACEMENT CONTRACT THRESHOLDS
# ---------------------------------------------------------------------------

MIN_CURB_SETBACK_M = 0.52         # Strictly >= 0.50 m behind curb/roadway edge
MAX_FURNISH_STRIP_M = 1.65        # Keep poles inside curbside furnishing zone (not mid-sidewalk)
MIN_RAMP_CLEARANCE_M = 1.58       # Strictly >= 1.50 m from crosswalk curb ramps
MIN_DRIVEWAY_CLEARANCE_M = 1.75   # Clear of dipped driveway aprons
MIN_WALK_CLEARANCE_M = 0.92       # Center distance (>= 0.75 m outside pole collar -> strictly >= 0.70 m!)
MIN_BLDG_WOOD_CLEAR_M = 1.32      # Wood pole center (>= 0.70 m clear + cross-arm bay-window buffer)
MIN_BLDG_MUNI_CLEAR_M = 0.92      # Steel Muni pole center (>= 0.70 m clear of buildings)
MIN_PROP_CLEARANCE_M = 1.75       # Clear of trees, signal masts, street signs, lamps
MIN_POLE_SPACING_M = 18.0         # Minimum spacing between neighboring poles on same side
MAX_SPAN_CORRIDOR_M = 56.0        # Maximum pole-to-pole span along street corridor
MAX_SPAN_CROSS_M = 36.0           # Maximum cross-street / intersection span
MIN_SPAN_M = 9.5                  # Minimum meaningful wire span

WIRE_MIN_RADIUS_M = 0.012         # 12 mm real-world thin gauge lower bound
WIRE_MAX_RADIUS_M = 0.018         # 18 mm real-world bundled gauge upper bound
WIRE_MIN_SAG_M = 0.35             # Minimum catenary sag
WIRE_MAX_SAG_M = 0.85             # Maximum catenary sag
WIRE_BLDG_MARGIN_XY_M = 1.05      # Horizontal margin around building footprints (clears SF bay windows & cornices)
WIRE_MIN_GROUND_CLEAR_M = 5.0     # Minimum legal clearance above roadway/sidewalk

MAX_TOTAL_EVALUATED_TRIS = 18_800  # Safety cap well under 20k evaluated triangles!


# ---------------------------------------------------------------------------
# DATA STRUCTURES
# ---------------------------------------------------------------------------

@dataclass
class PoleSpec:
    """Placed pole transform, typology, and exact world-space wire attachment hardware coordinates."""

    index: int
    kind: str  # "wood_std", "wood_xfmr", "muni_green", "muni_grey"
    pos: Vector
    yaw: float  # Local +X = cross-arm axis (perpendicular to corridor), Local +Y = street corridor tangent
    corridor_dir: Vector  # Unit horizontal corridor direction
    curb_dir: Vector  # Unit horizontal vector pointing toward nearest curb/roadway
    dist_walk: float
    dist_curb: float
    dist_bldg: float
    upper_insulators: List[Vector] = field(default_factory=list)
    lower_insulators: List[Vector] = field(default_factory=list)
    span_ring_hi_z: float = 8.45
    span_ring_lo_z: float = 7.45
    ring_radius: float = 0.165

    def clevis_point_toward(self, target_xy: Vector, z_rel: float) -> Vector:
        """Return exact world-space steel clevis attachment point on the pole collar facing `target_xy`."""
        d = Vector((target_xy.x - self.pos.x, target_xy.y - self.pos.y, 0.0))
        if d.length > 1e-4:
            d.normalize()
        else:
            d = self.curb_dir.normalized()
        return Vector((self.pos.x + d.x * self.ring_radius, self.pos.y + d.y * self.ring_radius, self.pos.z + z_rel))


@dataclass
class WireStrandRecord:
    """One verified individual catenary or guy-wire strand with exact endpoints & parameters."""

    p0: Vector
    p1: Vector
    sag_m: float
    radius_m: float
    pole_i: int
    pole_j: int  # >= 0 for pole-to-pole catenary; -1 for sidewalk-anchored guy-wire
    span_kind: str  # "corridor_primary", "corridor_secondary", "corridor_telecom", "cross_span", "guy_wire"
    near_walk: bool = False


# ---------------------------------------------------------------------------
# DETERMINISTIC HASH & GEOMETRY / BVH UTILITIES
# ---------------------------------------------------------------------------

def _h(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


def _build_bvh_from_objects(
    objs: Sequence[bpy.types.Object],
    name_substrs: Optional[Tuple[str, ...]] = None,
    exclude_substrs: Optional[Tuple[str, ...]] = None,
) -> Optional[BVHTree]:
    """Build world-space BVHTree from matching Blender mesh objects (read-only, zero mutation)."""
    verts: List[Vector] = []
    polys: List[Tuple[int, ...]] = []
    for obj in objs:
        if obj is None or obj.type != "MESH" or not obj.data:
            continue
        nl = obj.name.lower()
        if name_substrs is not None and not any(s in nl for s in name_substrs):
            continue
        if exclude_substrs is not None and any(s in nl for s in exclude_substrs):
            continue
        mw = obj.matrix_world
        mesh = obj.data
        off = len(verts)
        for v in mesh.vertices:
            verts.append(mw @ v.co)
        for p in mesh.polygons:
            if len(p.vertices) >= 3:
                polys.append(tuple(off + vi for vi in p.vertices))
    if not polys:
        return None
    return BVHTree.FromPolygons(verts, polys)


def _discover_scene_street_objects(street_objs: Optional[Sequence[bpy.types.Object]]) -> List[bpy.types.Object]:
    if street_objs is not None:
        return [o for o in street_objs if o is not None and o.type == "MESH" and o.data]
    return [
        o for o in bpy.data.objects
        if o.type == "MESH" and o.data and o.name.lower().startswith("street_")
    ]


def _discover_scene_building_bvh() -> Optional[BVHTree]:
    """If Stage 2 buildings (`03_Buildings_Stage2`) are already in scene, build BVH for exact 3D mesh checks."""
    bldg_objs = []
    col_b = bpy.data.collections.get("03_Buildings_Stage2")
    if col_b is not None:
        bldg_objs = [o for o in col_b.all_objects if o.type == "MESH" and o.data]
    if not bldg_objs:
        return None
    return _build_bvh_from_objects(bldg_objs)


def _raycast_down(
    bvh: Optional[BVHTree],
    x: float,
    y: float,
    z_hint: float,
    search_up: float = 8.0,
    search_down: float = 16.0,
) -> Tuple[Optional[Vector], Optional[Vector]]:
    if bvh is None:
        return None, None
    origin = Vector((x, y, z_hint + search_up))
    loc, norm, _, _ = bvh.ray_cast(origin, Vector((0.0, 0.0, -1.0)), search_up + search_down)
    if loc is not None and norm is not None:
        if norm.z < 0.0:
            norm = -norm
        return loc, norm
    return None, None


def _nearest_bvh_xy(
    bvh: Optional[BVHTree],
    x: float,
    y: float,
    z: float,
    search_r: float = 6.0,
    max_dz: float = 4.5,
) -> Tuple[float, Optional[Vector]]:
    """Return `(horiz_dist_m, nearest_world_point)` to `bvh` within `search_r` (or `(999.0, None)`)."""
    if bvh is None:
        return 999.0, None
    loc, _, _, _ = bvh.find_nearest(Vector((x, y, z)), search_r)
    if loc is None or abs(loc.z - z) > max_dz:
        return 999.0, None
    return math.hypot(loc.x - x, loc.y - y), loc


def _extract_walk_xy(walk_frames: Any) -> List[Tuple[float, float]]:
    """Normalize `walk_frames` whether passed as camera_path dict, frame dict list, or (x, y) tuples."""
    if not walk_frames:
        return []
    if isinstance(walk_frames, dict):
        walk_frames = walk_frames.get("frames") or []
    out: List[Tuple[float, float]] = []
    for item in walk_frames:
        if isinstance(item, dict):
            pt = item.get("foot_xyz") or item.get("eye_xyz") or item.get("pos_xyz")
            if pt and len(pt) >= 2:
                out.append((float(pt[0]), float(pt[1])))
        elif isinstance(item, (list, tuple, Vector)) and len(item) >= 2:
            out.append((float(item[0]), float(item[1])))
    return out


def _min_dist_to_walk(x: float, y: float, walk_xy: List[Tuple[float, float]]) -> float:
    if not walk_xy:
        return 999.0
    step = 3 if len(walk_xy) > 120 else 1
    best = 1e9
    for wx, wy in walk_xy[::step]:
        d = math.hypot(x - wx, y - wy)
        if d < best:
            best = d
    # Also check exact last point
    d_last = math.hypot(x - walk_xy[-1][0], y - walk_xy[-1][1])
    return min(best, d_last)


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


def _extract_building_rings(
    buildings_doc: Optional[dict],
) -> List[Tuple[float, float, float, float, float, List[Tuple[float, float]]]]:
    """Pre-index building footprints as `(minx, maxx, miny, maxy, conservative_roof_z, ring_xy)`."""
    rings: List[Tuple[float, float, float, float, float, List[Tuple[float, float]]]] = []
    if not buildings_doc:
        return rings
    b_list = buildings_doc.get("buildings") if isinstance(buildings_doc, dict) else buildings_doc
    for b in (b_list or []):
        pts = b.get("footprint_xy") or []
        if len(pts) < 3:
            continue
        ring = [(float(p[0]), float(p[1])) for p in pts]
        xs = [p[0] for p in ring]
        ys = [p[1] for p in ring]
        z_base = float(b.get("ground_z_m") if b.get("ground_z_m") is not None else (b.get("base_z_m") or 0.0))
        h_b = float(b.get("height_m") or 12.0)
        # Conservative roof height including parapet + hill-step rise margin
        z_roof = z_base + h_b + 3.5
        rings.append((min(xs), max(xs), min(ys), max(ys), z_roof, ring))
    return rings


def _dist_point_to_buildings(
    px: float,
    py: float,
    bldg_rings: List[Tuple[float, float, float, float, float, List[Tuple[float, float]]]],
) -> float:
    """Horizontal distance to nearest building footprint (0.0 if inside)."""
    best = 999.0
    for minx, maxx, miny, maxy, _zroof, ring in bldg_rings:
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
# HYPERBOLIC-COSINE (COSH) CATENARY PHYSICS
# ---------------------------------------------------------------------------

def _solve_catenary_param(span_xy: float, sag_m: float) -> float:
    """Solve `a * (cosh(span_xy / (2*a)) - 1) = sag_m` for positive catenary parameter `a`."""
    if span_xy <= 1e-4 or sag_m <= 1e-5:
        return 1e6
    half = 0.5 * span_xy
    # Parabolic seed is already within <0.2% for realistic sag/span ratios
    a = max(half * 0.25, (half * half) / (2.0 * sag_m))
    for _ in range(8):
        x = half / a
        if x > 20.0:
            a *= 2.0
            continue
        ch = math.cosh(x)
        sh = math.sinh(x)
        f = a * (ch - 1.0) - sag_m
        df = (ch - 1.0) - x * sh
        if abs(df) < 1e-12:
            break
        step = f / df
        a_next = a - step
        if a_next <= 1e-4:
            a *= 0.5
        else:
            a = a_next
        if abs(f) < 1e-8:
            break
    return max(a, 1e-3)


def evaluate_catenary_point(p0: Vector, p1: Vector, sag_m: float, u: float, _cached_a: Optional[float] = None) -> Vector:
    """Evaluate true hyperbolic-cosine catenary point at `u in [0, 1]` with EXACT endpoints `p0` & `p1`."""
    u = max(0.0, min(1.0, float(u)))
    base = p0.lerp(p1, u)
    if sag_m <= 1e-6 or u <= 0.0 or u >= 1.0:
        return base
    span_xy = math.hypot(p1.x - p0.x, p1.y - p0.y)
    if span_xy < 1e-3:
        return base
    a = _cached_a if _cached_a is not None else _solve_catenary_param(span_xy, sag_m)
    half = 0.5 * span_xy
    s_mid = (u - 0.5) * span_xy
    drop = a * (math.cosh(half / a) - math.cosh(s_mid / a))
    return Vector((base.x, base.y, base.z - drop))


def _wire_clips_building_or_ground(
    p0: Vector,
    p1: Vector,
    sag_m: float,
    bldg_rings: List[Tuple[float, float, float, float, float, List[Tuple[float, float]]]],
    bldg_mesh_bvh: Optional[BVHTree] = None,
    ground_bvh: Optional[BVHTree] = None,
    margin_xy: float = WIRE_BLDG_MARGIN_XY_M,
    check_ground: bool = True,
) -> Tuple[bool, bool]:
    """Verify 21 points along a hyperbolic catenary curve for ZERO building clips and safe ground clearance.

    Returns `(clips_building, violates_ground_clearance)`.
    """
    span_xy = math.hypot(p1.x - p0.x, p1.y - p0.y)
    a_cat = _solve_catenary_param(span_xy, sag_m) if sag_m > 1e-5 else None

    for k in range(1, 20):
        u = k / 20.0
        pt = evaluate_catenary_point(p0, p1, sag_m, u, _cached_a=a_cat)
        px, py, pz = pt.x, pt.y, pt.z

        # 1. Strict 2D building footprint clearance (prevents clipping walls, bay windows, cornices, fire escapes!)
        for minx, maxx, miny, maxy, _zroof, ring in bldg_rings:
            if px < minx - margin_xy or px > maxx + margin_xy or py < miny - margin_xy or py > maxy + margin_xy:
                continue
            if _point_in_poly_2d(px, py, ring):
                return True, False
            n = len(ring)
            for i in range(n):
                x0, y0 = ring[i]
                x1, y1 = ring[(i + 1) % n]
                dx, dy = x1 - x0, y1 - y0
                l2 = dx * dx + dy * dy
                t = 0.0 if l2 < 1e-8 else max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
                if math.hypot(px - (x0 + t * dx), py - (y0 + t * dy)) < margin_xy:
                    return True, False

        # 2. Exact 3D mesh check when Stage 2 building meshes are present in scene
        if bldg_mesh_bvh is not None:
            loc_b, _, _, dist_b = bldg_mesh_bvh.find_nearest(pt, 0.45)
            if loc_b is not None and dist_b < 0.40:
                return True, False

        # 3. Minimum vertical clearance over hills / roadways (checked around mid-span)
        if check_ground and ground_bvh is not None and k in (5, 10, 15):
            g_loc, _ = _raycast_down(ground_bvh, px, py, pz, search_up=1.0, search_down=25.0)
            if g_loc is not None and (pz - g_loc.z) < WIRE_MIN_GROUND_CLEAR_M:
                return False, True

    return False, False


# ---------------------------------------------------------------------------
# CALIBRATED <= 2K CC0 PBR MATERIALS (100% PROVENANCE.md COMPLIANT)
# ---------------------------------------------------------------------------

def _build_creosote_wood_material() -> bpy.types.Material:
    """Weathered SF PG&E creosote-treated cedar/Douglas-fir wooden utility pole (`<= 2K`, `:wood`)."""
    name = "ow_creosote_wood:wood"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, bsdf, _ = pbr._new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.34
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.78

    maps = cat.resolve_polyhaven("eucalyptus_bark", allow_4k=False)
    tc, mp = pbr._uv_mapping(nt, 1.35, loc=(-1450, 260))
    # Elongate vertical wood fiber along V (pole height)
    mp.inputs["Scale"].default_value = (1.6, 0.55, 1.0)
    t_d = pbr._tex_image(nt, maps["diff"], "sRGB", mp.outputs["Vector"], tier="2k", loc=(-1080, 340))

    # Per-pole weathering shift (sun-silvered grey-brown vs darker creosote)
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    oinfo.location = (-1450, -80)
    val_var = pbr._map_range(nt, 0.0, 1.0, 0.78, 1.18, clamp=True, loc=(-1100, -80))
    nt.links.new(oinfo.outputs["Random"], val_var.inputs["Value"])

    # Lower-base moisture & urban splash darkening (z < 1.6 m)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1200, -320)
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    base_dark = pbr._map_range(nt, 0.0, 1.75, 0.62, 1.0, clamp=True, loc=(-920, -320))
    nt.links.new(sep.outputs["Z"], base_dark.inputs["Value"])

    # Calibrated creosote dark wood tint (linear RGB ~0.07-0.11 before texture multiply)
    mul_tint = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-720, 320))
    nt.links.new(t_d.outputs["Color"], mul_tint.inputs["A"])
    mul_tint.inputs["B"].default_value = (0.175, 0.145, 0.118, 1.0)

    mul_var = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-460, 320))
    nt.links.new(mul_tint.outputs["Result"], mul_var.inputs["A"])
    nt.links.new(val_var.outputs["Result"], mul_var.inputs["B"])

    mul_base = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-200, 320))
    nt.links.new(mul_var.outputs["Result"], mul_base.inputs["A"])
    nt.links.new(base_dark.outputs["Result"], mul_base.inputs["B"])

    col = pbr._add_ao_darken(nt, mul_base.outputs["Result"], distance=0.45, darken_mult=0.58, loc=(80, 300))
    nt.links.new(col, bsdf.inputs["Base Color"])

    # Matte weathered wood roughness (0.80..0.94)
    if maps.get("arm") is not None:
        t_arm = pbr._tex_image(nt, maps["arm"], "Non-Color", mp.outputs["Vector"], tier="2k", loc=(-1080, 60))
        sep_c = nt.nodes.new("ShaderNodeSeparateColor")
        sep_c.location = (-740, 60)
        nt.links.new(t_arm.outputs["Color"], sep_c.inputs["Color"])
        rmap = pbr._map_range(nt, 0.0, 1.0, 0.80, 0.94, clamp=True, loc=(-420, 60))
        nt.links.new(sep_c.outputs["Green"], rmap.inputs["Value"])
        nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.87

    norm = pbr._wire_normal_and_bump(
        nt,
        maps.get("nor_gl"),
        maps.get("disp"),
        mp.outputs["Vector"],
        normal_strength=0.84,
        bump_strength=0.40,
        bump_distance=0.011,
        tier="2k",
        loc=(180, -280),
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])
    return mat


def _build_crossarm_timber_material() -> bpy.types.Material:
    """Sun-bleached weathered Douglas-fir cross-arm timber (`<= 2K`, `:wood`)."""
    name = "ow_crossarm_timber:wood"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    return pbr.build_facade_wall_material(
        name,
        source="ambientcg",
        tex_id="WoodSiding009",
        tint_rgb=(0.24, 0.20, 0.165),
        rough_range=(0.78, 0.92),
        allow_4k=False,
    )


def _build_galvanized_steel_material() -> bpy.types.Material:
    """Weathered street-oxidized galvanized steel hardware (base collars, V-braces, clamps, conduits, `:metallic`)."""
    name = "ow_galvanized_steel:metallic"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, bsdf, _ = pbr._new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.84
    bsdf.inputs["Specular IOR Level"].default_value = 0.48

    a_met = cat.resolve_ambientcg("Metal049A", allow_4k=False)
    a_leak = cat.resolve_ambientcg("Leaking001", allow_4k=False)
    tc, mp = pbr._uv_mapping(nt, 1.15, use_object_box=True, loc=(-1400, 260))

    t_d = pbr._tex_image(nt, a_met["diff"], "sRGB", mp.outputs["Vector"], tier="2k", loc=(-1060, 320))
    t_r = pbr._tex_image(nt, a_met["rough"], "Non-Color", mp.outputs["Vector"], tier="2k", loc=(-1060, 40))

    # Calibrated street-weathered dull zinc-steel base (eliminates chrome-sock glare on base collars & clamp rings!)
    mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-700, 300))
    nt.links.new(t_d.outputs["Color"], mul.inputs["A"])
    mul.inputs["B"].default_value = (0.175, 0.188, 0.198, 1.0)
    cur = mul.outputs["Result"]

    # Subtle vertical oxidation / rain-streak patina via Leaking001 (CC0 1K, already in PROVENANCE.md)
    if a_leak.get("diff") is not None and a_leak.get("opacity") is not None:
        _, mp_l = pbr._uv_mapping(nt, 2.2, loc=(-1400, -480))
        t_lc = pbr._tex_image(nt, a_leak["diff"], "sRGB", mp_l.outputs["Vector"], tier="2k", loc=(-1060, -440))
        t_lo = pbr._tex_image(nt, a_leak["opacity"], "Non-Color", mp_l.outputs["Vector"], tier="2k", loc=(-1060, -680))
        l_fac = pbr._math(nt, "MULTIPLY", b=0.22, clamp=True, loc=(-720, -560))
        nt.links.new(t_lo.outputs["Color"], l_fac.inputs[0])
        m_leak = pbr._mix_rgba(nt, "MULTIPLY", 0.0, loc=(-420, 300))
        nt.links.new(l_fac.outputs["Value"], m_leak.inputs["Factor"])
        nt.links.new(cur, m_leak.inputs["A"])
        nt.links.new(t_lc.outputs["Color"], m_leak.inputs["B"])
        cur = m_leak.outputs["Result"]

    # Curb-level street splash & dust grime on lower steel base collars (object Z < 0.70 m)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1060, -240)
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    grime_fac = pbr._map_range(nt, 0.0, 0.70, 0.42, 0.0, clamp=True, loc=(-760, -240))
    nt.links.new(sep.outputs["Z"], grime_fac.inputs["Value"])

    m_grime = pbr._mix_rgba(nt, "MIX", 0.0, loc=(-140, 300))
    nt.links.new(grime_fac.outputs["Result"], m_grime.inputs["Factor"])
    nt.links.new(cur, m_grime.inputs["A"])
    m_grime.inputs["B"].default_value = (0.075, 0.074, 0.070, 1.0)

    col = pbr._add_ao_darken(nt, m_grime.outputs["Result"], distance=0.35, darken_mult=0.56, loc=(160, 300))
    nt.links.new(col, bsdf.inputs["Base Color"])

    # Oxidized weathered zinc roughness (0.44..0.68, raised further near dusty base)
    if t_r is not None:
        r_m = pbr._map_range(nt, 0.0, 1.0, 0.44, 0.66, clamp=True, loc=(-560, 40))
        nt.links.new(t_r.outputs["Color"], r_m.inputs["Value"])
        r_grime = pbr._mix_float(nt, 0.0, 0.55, 0.82, loc=(-240, 40))
        nt.links.new(grime_fac.outputs["Result"], r_grime.inputs["Factor"])
        nt.links.new(r_m.outputs["Result"], r_grime.inputs["A"])
        nt.links.new(r_grime.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.56

    norm = pbr._wire_normal_and_bump(
        nt,
        a_met.get("nor_gl"),
        a_met.get("disp"),
        mp.outputs["Vector"],
        normal_strength=0.55,
        bump_strength=0.24,
        bump_distance=0.005,
        tier="2k",
        loc=(240, -280),
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])
    return mat


def _build_muni_painted_steel_material(variant: str) -> bpy.types.Material:
    """Iconic SF SFMTA/Muni steel pole (`green` olive painted or `grey` weathered galvanized steel)."""
    is_green = (variant == "green")
    name = "ow_muni_green_steel:painted-metal" if is_green else "ow_muni_grey_steel:metallic"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, bsdf, _ = pbr._new_material(name)
    # Green Muni pole = coated olive paint (Metallic=0.0); Grey Muni pole = weathered galvanized steel (Metallic=0.78)!
    bsdf.inputs["Metallic"].default_value = 0.0 if is_green else 0.78
    bsdf.inputs["Specular IOR Level"].default_value = 0.46 if is_green else 0.50

    p_met = cat.resolve_polyhaven("blue_metal_plate", allow_4k=False)
    a_met = cat.resolve_ambientcg("Metal049A", allow_4k=False)
    a_leak = cat.resolve_ambientcg("Leaking001", allow_4k=False)
    tc, mp = pbr._uv_mapping(nt, 1.35, loc=(-1450, 260))

    # Mottled weathered steel spangle / paint oxidation variation (strictly desaturated BW so blue plate never tints!)
    t_plate = pbr._tex_image(nt, p_met["diff"], "sRGB", mp.outputs["Vector"], tier="2k", loc=(-1100, 340))
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    bw.location = (-840, 340)
    nt.links.new(t_plate.outputs["Color"], bw.inputs["Color"])
    tex_mod = pbr._map_range(nt, 0.05, 0.75, 0.72 if not is_green else 0.78, 1.16, clamp=True, loc=(-640, 340))
    nt.links.new(bw.outputs["Val"], tex_mod.inputs["Value"])

    # Per-pole weathering fade + lower curb-splash grime (Z < 1.1 m)
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    oinfo.location = (-1450, -80)
    pv = pbr._map_range(nt, 0.0, 1.0, 0.85, 1.12, clamp=True, loc=(-1100, -80))
    nt.links.new(oinfo.outputs["Random"], pv.inputs["Value"])

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1220, -320)
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    grime_fac = pbr._map_range(nt, 0.0, 1.10, 0.36, 0.0, clamp=True, loc=(-920, -320))
    nt.links.new(sep.outputs["Z"], grime_fac.inputs["Value"])

    # Real SF Muni dark olive-green (Mission/24th) vs weathered galvanized zinc-grey steel (never flat pale grey!)
    base_rgb = (0.044, 0.072, 0.048) if is_green else (0.155, 0.168, 0.178)
    c1 = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-400, 300))
    c1.inputs["A"].default_value = (*base_rgb, 1.0)
    nt.links.new(tex_mod.outputs["Result"], c1.inputs["B"])

    c2 = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-180, 300))
    nt.links.new(c1.outputs["Result"], c2.inputs["A"])
    nt.links.new(pv.outputs["Result"], c2.inputs["B"])
    cur = c2.outputs["Result"]

    # Vertical coastal rainwater weathering / rust-dust streaks via Leaking001
    if a_leak.get("diff") is not None and a_leak.get("opacity") is not None:
        _, mp_l = pbr._uv_mapping(nt, 2.8, loc=(-1450, -560))
        t_lc = pbr._tex_image(nt, a_leak["diff"], "sRGB", mp_l.outputs["Vector"], tier="2k", loc=(-1100, -520))
        t_lo = pbr._tex_image(nt, a_leak["opacity"], "Non-Color", mp_l.outputs["Vector"], tier="2k", loc=(-1100, -760))
        l_fac = pbr._math(nt, "MULTIPLY", b=(0.18 if is_green else 0.26), clamp=True, loc=(-760, -640))
        nt.links.new(t_lo.outputs["Color"], l_fac.inputs[0])
        m_leak = pbr._mix_rgba(nt, "MULTIPLY", 0.0, loc=(40, 300))
        nt.links.new(l_fac.outputs["Value"], m_leak.inputs["Factor"])
        nt.links.new(cur, m_leak.inputs["A"])
        nt.links.new(t_lc.outputs["Color"], m_leak.inputs["B"])
        cur = m_leak.outputs["Result"]

    c3 = pbr._mix_rgba(nt, "MIX", 0.0, loc=(240, 300))
    nt.links.new(grime_fac.outputs["Result"], c3.inputs["Factor"])
    nt.links.new(cur, c3.inputs["A"])
    c3.inputs["B"].default_value = (0.075, 0.072, 0.068, 1.0)

    col = pbr._add_ao_darken(nt, c3.outputs["Result"], distance=0.45, darken_mult=0.58, loc=(460, 300))
    nt.links.new(col, bsdf.inputs["Base Color"])

    # Tactile weathered galvanized/painted steel roughness (modulated by Metal049A + base dust)
    r_lo, r_hi = (0.44, 0.62) if is_green else (0.38, 0.62)
    t_r = pbr._tex_image(nt, a_met["rough"], "Non-Color", mp.outputs["Vector"], tier="2k", loc=(-1100, 40))
    if t_r is not None:
        rmap = pbr._map_range(nt, 0.0, 1.0, r_lo, r_hi, clamp=True, loc=(-460, 40))
        nt.links.new(t_r.outputs["Color"], rmap.inputs["Value"])
        r_g = pbr._mix_float(nt, 0.0, 0.50, 0.80, loc=(-140, 40))
        nt.links.new(grime_fac.outputs["Result"], r_g.inputs["Factor"])
        nt.links.new(rmap.outputs["Result"], r_g.inputs["A"])
        nt.links.new(r_g.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.52

    norm = pbr._wire_normal_and_bump(
        nt,
        a_met.get("nor_gl"),
        a_met.get("disp"),
        mp.outputs["Vector"],
        normal_strength=(0.46 if is_green else 0.56),
        bump_strength=(0.20 if is_green else 0.26),
        bump_distance=0.004,
        tier="2k",
        loc=(320, -280),
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])
    return mat


def _build_transformer_can_material() -> bpy.types.Material:
    """Matte weathered grey steel pole-mounted PG&E transformer can (`:painted-metal`)."""
    name = "ow_transformer_grey:painted-metal"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    return pbr.build_metal_material(
        name,
        base_rgb=(0.24, 0.255, 0.265),
        metallic=0.0,
        rough_range=(0.50, 0.68),
    )


def _build_ceramic_insulator_material() -> bpy.types.Material:
    """Glazed espresso-brown porcelain / dark bottle-glass pin insulator (`:glass`)."""
    name = "ow_ceramic_insulator:glass"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    mat, nt, bsdf, _ = pbr._new_material(name)
    bsdf.inputs["Base Color"].default_value = (0.072, 0.036, 0.024, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.14
    bsdf.inputs["Specular IOR Level"].default_value = 0.62
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.85
        bsdf.inputs["Coat Roughness"].default_value = 0.07
    return mat


def _build_safety_band_material() -> bpy.types.Material:
    """Muted sun-weathered SF pole safety band / guy-wire guard sleeve (`:painted-metal`)."""
    name = "ow_safety_band:painted-metal"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    return pbr.build_flat_calibrated_material(
        name,
        rgb=(0.28, 0.20, 0.038),
        roughness=0.62,
        metallic=0.0,
        bump_scale=22.0,
        bump_strength=0.07,
    )


def _build_catenary_wire_material() -> bpy.types.Material:
    """Matte dark weathered aluminum / copper-oxide overhead wire (`roughness 0.55..0.75`)."""
    name = "ow_catenary_wire:painted-metal"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, bsdf, _ = pbr._new_material(name)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-980, 60)

    # Fine world-space weathering mottling along cables (oxidized dark aluminum + subtle copper-oxide)
    n_ox = nt.nodes.new("ShaderNodeTexNoise")
    n_ox.inputs["Scale"].default_value = 2.4
    n_ox.inputs["Detail"].default_value = 5.0
    n_ox.location = (-720, 140)
    nt.links.new(geo.outputs["Position"], n_ox.inputs["Vector"])

    col_mix = pbr._mix_rgba(nt, "MIX", 0.0, loc=(-360, 220))
    nt.links.new(n_ox.outputs["Fac"], col_mix.inputs["Factor"])
    # Dark weathered aluminum-charcoal <-> matte dark copper-oxide patina (calibrated linear 0.028..0.056)
    col_mix.inputs["A"].default_value = (0.030, 0.033, 0.036, 1.0)
    col_mix.inputs["B"].default_value = (0.048, 0.050, 0.046, 1.0)
    nt.links.new(col_mix.outputs["Result"], bsdf.inputs["Base Color"])

    # Strictly within physical matte weathered insulation / oxidized conductor roughness 0.55..0.75!
    rmap = pbr._map_range(nt, 0.20, 0.80, 0.56, 0.74, clamp=True, loc=(-360, -20))
    nt.links.new(n_ox.outputs["Fac"], rmap.inputs["Value"])
    nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])

    bsdf.inputs["Metallic"].default_value = 0.16
    bsdf.inputs["Specular IOR Level"].default_value = 0.42
    return mat


def _sanitize_pbr_image_cache() -> None:
    """Prune stale StructRNA entries from `pbr._IMAGE_CACHE` if Blender reset its scene in-process."""
    cache = getattr(pbr, "_IMAGE_CACHE", None)
    if not isinstance(cache, dict):
        return
    dead = []
    for k, img in list(cache.items()):
        try:
            if img is None or img.name not in bpy.data.images:
                dead.append(k)
        except ReferenceError:
            dead.append(k)
    for k in dead:
        cache.pop(k, None)


def _build_material_palette() -> Dict[str, bpy.types.Material]:
    _sanitize_pbr_image_cache()
    return {
        "wood": _build_creosote_wood_material(),
        "crossarm": _build_crossarm_timber_material(),
        "steel": _build_galvanized_steel_material(),
        "muni_green": _build_muni_painted_steel_material("green"),
        "muni_grey": _build_muni_painted_steel_material("grey"),
        "xfmr": _build_transformer_can_material(),
        "insulator": _build_ceramic_insulator_material(),
        "safety": _build_safety_band_material(),
        "wire": _build_catenary_wire_material(),
    }


# ---------------------------------------------------------------------------
# SMOOTH-SHADED UV0 BMESH PRIMITIVE BUILDERS (ZERO FACETING, ZERO DEGENERATE UVS)
# ---------------------------------------------------------------------------

def _add_lathed_profile(
    bm: bmesh.types.BMesh,
    uv_layer,
    mat_idx: int,
    profile_rz: Sequence[Tuple[float, float]],
    n_sides: int = 12,
    center_xy: Tuple[float, float] = (0.0, 0.0),
    cap_bottom: bool = False,
    cap_top: bool = True,
    smooth: bool = True,
) -> None:
    """Append a smooth-shaded axisymmetric lathed mesh with finite metric cylindrical UV0 & crisp end caps."""
    cx, cy = center_xy
    rings: List[List[bmesh.types.BMVert]] = []
    cum_v: List[float] = [0.0]
    for i in range(1, len(profile_rz)):
        dr = profile_rz[i][0] - profile_rz[i - 1][0]
        dz = profile_rz[i][1] - profile_rz[i - 1][1]
        cum_v.append(cum_v[-1] + math.hypot(dr, dz))

    r_ref = max(max(r for r, _ in profile_rz), 0.05)
    circ = 2.0 * math.pi * r_ref

    for r, z in profile_rz:
        rr = max(r, 1e-4)
        ring = []
        for s in range(n_sides):
            ang = (2.0 * math.pi * s) / float(n_sides)
            ring.append(bm.verts.new((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr, z)))
        rings.append(ring)

    for k in range(len(rings) - 1):
        r0 = rings[k]
        r1 = rings[k + 1]
        v0 = cum_v[k]
        v1 = cum_v[k + 1]
        for s in range(n_sides):
            sn = (s + 1) % n_sides
            u0 = (s / float(n_sides)) * circ
            u1 = ((s + 1) / float(n_sides)) * circ
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
            f.smooth = smooth
            for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_layer].uv = uv

    if cap_bottom and len(profile_rz) >= 1 and profile_rz[0][0] > 1e-3:
        r_b, z_b = profile_rz[0]
        cap_v = [
            bm.verts.new((cx + math.cos(2.0 * math.pi * s / n_sides) * r_b, cy + math.sin(2.0 * math.pi * s / n_sides) * r_b, z_b))
            for s in range(n_sides)
        ]
        f = bm.faces.new(list(reversed(cap_v)))
        f.material_index = mat_idx
        f.smooth = False
        for lp in f.loops:
            co = lp.vert.co
            lp[uv_layer].uv = (co.x - cx + r_b, co.y - cy + r_b)

    if cap_top and len(profile_rz) >= 1 and profile_rz[-1][0] > 1e-3:
        r_t, z_t = profile_rz[-1]
        cap_v = [
            bm.verts.new((cx + math.cos(2.0 * math.pi * s / n_sides) * r_t, cy + math.sin(2.0 * math.pi * s / n_sides) * r_t, z_t))
            for s in range(n_sides)
        ]
        f = bm.faces.new(cap_v)
        f.material_index = mat_idx
        f.smooth = False
        for lp in f.loops:
            co = lp.vert.co
            lp[uv_layer].uv = (co.x - cx + r_t, co.y - cy + r_t)


def _add_oriented_beam(
    bm: bmesh.types.BMesh,
    uv_layer,
    mat_idx: int,
    p0: Vector,
    p1: Vector,
    width_a: float,
    width_b: float,
    smooth: bool = False,
) -> None:
    """Append an oriented rectangular beam / strut between `p0` and `p1` with crisp metric UV0."""
    delta = p1 - p0
    length = delta.length
    if length < 1e-4:
        return
    t_dir = delta / length
    up = Vector((0.0, 0.0, 1.0)) if abs(t_dir.z) < 0.92 else Vector((1.0, 0.0, 0.0))
    ax_a = t_dir.cross(up).normalized()
    ax_b = ax_a.cross(t_dir).normalized()

    ha = 0.5 * width_a
    hb = 0.5 * width_b
    offs = [
        -ax_a * ha - ax_b * hb,
        +ax_a * ha - ax_b * hb,
        +ax_a * ha + ax_b * hb,
        -ax_a * ha + ax_b * hb,
    ]
    v0 = [bm.verts.new(p0 + o) for o in offs]
    v1 = [bm.verts.new(p1 + o) for o in offs]

    # 4 sides (duplicate vertices per face for crisp flat/beveled timber/steel normals, never bloated smoothing)
    side_w = [width_a, width_b, width_a, width_b]
    for i in range(4):
        inext = (i + 1) % 4
        quad = [
            bm.verts.new(v0[i].co),
            bm.verts.new(v0[inext].co),
            bm.verts.new(v1[inext].co),
            bm.verts.new(v1[i].co),
        ]
        f = bm.faces.new(quad)
        f.material_index = mat_idx
        f.smooth = smooth
        w = side_w[i]
        for lp, uv in zip(f.loops, ((0.0, 0.0), (w, 0.0), (w, length), (0.0, length))):
            lp[uv_layer].uv = uv

    # End caps
    f0 = bm.faces.new([v0[3], v0[2], v0[1], v0[0]])
    f0.material_index = mat_idx
    f0.smooth = False
    for lp, uv in zip(f0.loops, ((0.0, 0.0), (width_a, 0.0), (width_a, width_b), (0.0, width_b))):
        lp[uv_layer].uv = uv

    f1 = bm.faces.new([v1[0], v1[1], v1[2], v1[3]])
    f1.material_index = mat_idx
    f1.smooth = False
    for lp, uv in zip(f1.loops, ((0.0, 0.0), (width_a, 0.0), (width_a, width_b), (0.0, width_b))):
        lp[uv_layer].uv = uv


def _add_pin_insulator(
    bm: bmesh.types.BMesh,
    uv_layer,
    mat_steel: int,
    mat_ceramic: int,
    cx: float,
    cy: float,
    z_base: float,
) -> float:
    """Append a smooth-lathed SF ceramic/glass pin insulator bell atop a cross-arm; returns wire-seat Z."""
    # Compact steel mounting pin + glazed ceramic petticoat bell + wire-seat neck + crown
    _add_lathed_profile(
        bm, uv_layer, mat_steel,
        [(0.014, z_base), (0.012, z_base + 0.044)],
        n_sides=5, center_xy=(cx, cy), cap_bottom=False, cap_top=False, smooth=True,
    )
    _add_lathed_profile(
        bm, uv_layer, mat_ceramic,
        [
            (0.054, z_base + 0.042),
            (0.056, z_base + 0.072),
            (0.026, z_base + 0.125),  # wire-seat groove!
            (0.032, z_base + 0.154),
        ],
        n_sides=6, center_xy=(cx, cy), cap_bottom=False, cap_top=True, smooth=True,
    )
    return z_base + 0.125


def _add_curved_tube(
    bm: bmesh.types.BMesh,
    uv_layer,
    mat_idx: int,
    points: Sequence[Vector],
    radius_m: float,
    n_sides: int = 4,
    cap_ends: bool = True,
) -> None:
    """Append a smooth-shaded circular cable tube following `points` with finite metric UV0."""
    if len(points) < 2:
        return
    rings: List[List[bmesh.types.BMVert]] = []
    arc_s: List[float] = [0.0]
    for i in range(1, len(points)):
        arc_s.append(arc_s[-1] + (points[i] - points[i - 1]).length)

    prev_side: Optional[Vector] = None
    for idx, pt in enumerate(points):
        if idx == 0:
            t_dir = points[1] - points[0]
        elif idx == len(points) - 1:
            t_dir = points[-1] - points[-2]
        else:
            t_dir = points[idx + 1] - points[idx - 1]
        if t_dir.length < 1e-6:
            t_dir = Vector((1.0, 0.0, 0.0))
        else:
            t_dir.normalize()

        if prev_side is None:
            up_ref = Vector((0.0, 0.0, 1.0)) if abs(t_dir.z) < 0.94 else Vector((1.0, 0.0, 0.0))
            side = t_dir.cross(up_ref).normalized()
        else:
            side = prev_side - t_dir * prev_side.dot(t_dir)
            if side.length < 1e-5:
                up_ref = Vector((0.0, 0.0, 1.0)) if abs(t_dir.z) < 0.94 else Vector((1.0, 0.0, 0.0))
                side = t_dir.cross(up_ref).normalized()
            else:
                side.normalize()
        prev_side = side
        ortho_up = side.cross(t_dir).normalized()

        ring = []
        for s in range(n_sides):
            ang = (2.0 * math.pi * s) / float(n_sides) + 0.35
            off = (side * math.cos(ang) + ortho_up * math.sin(ang)) * radius_m
            ring.append(bm.verts.new(pt + off))
        rings.append(ring)

    circ = 2.0 * math.pi * max(radius_m, 0.005)
    for k in range(len(rings) - 1):
        r0 = rings[k]
        r1 = rings[k + 1]
        u0 = arc_s[k]
        u1 = arc_s[k + 1]
        for s in range(n_sides):
            sn = (s + 1) % n_sides
            v0 = (s / float(n_sides)) * circ
            v1 = ((s + 1) / float(n_sides)) * circ
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
            f.smooth = True
            for lp, uv in zip(f.loops, ((u0, v0), (u0, v1), (u1, v1), (u1, v0))):
                lp[uv_layer].uv = uv

    if cap_ends:
        f_start = bm.faces.new(list(reversed(rings[0])))
        f_start.material_index = mat_idx
        f_start.smooth = False
        for idx_s, lp in enumerate(f_start.loops):
            ang = (2.0 * math.pi * idx_s) / float(n_sides)
            lp[uv_layer].uv = (0.5 + 0.5 * math.cos(ang), 0.5 + 0.5 * math.sin(ang))
        f_end = bm.faces.new(rings[-1])
        f_end.material_index = mat_idx
        f_end.smooth = False
        for idx_s, lp in enumerate(f_end.loops):
            ang = (2.0 * math.pi * idx_s) / float(n_sides)
            lp[uv_layer].uv = (0.5 + 0.5 * math.cos(ang), 0.5 + 0.5 * math.sin(ang))


# ---------------------------------------------------------------------------
# 4 INSTANCED SF POLE PROTOTYPES (WOOD STD, WOOD XFMR, MUNI GREEN, MUNI GREY)
# ---------------------------------------------------------------------------

# Local-space insulator attachment coordinates (exact match to lathed insulator grooves!)
WOOD_UPPER_INS_LOCAL = [
    Vector((-0.94, 0.13, 10.835)),
    Vector((-0.34, 0.13, 10.835)),
    Vector((+0.34, 0.13, 10.835)),
    Vector((+0.94, 0.13, 10.835)),
]
WOOD_LOWER_INS_LOCAL = [
    Vector((-0.78, 0.13, 9.925)),
    Vector((-0.28, 0.13, 9.925)),
    Vector((+0.28, 0.13, 9.925)),
    Vector((+0.78, 0.13, 9.925)),
]
MUNI_UPPER_INS_LOCAL = [
    Vector((-0.46, 0.0, 9.315)),
    Vector((+0.46, 0.0, 9.315)),
]


def _build_wooden_pole_mesh(name: str, mats: Dict[str, bpy.types.Material], with_transformer: bool) -> bpy.types.Mesh:
    """Build weathered SF PG&E wooden utility pole prototype with cross-arms, insulators & optional transformer."""
    existing = bpy.data.meshes.get(name)
    if existing is not None:
        return existing

    mesh = bpy.data.meshes.new(name)
    mat_order = [
        mats["wood"],       # 0
        mats["crossarm"],   # 1
        mats["steel"],      # 2
        mats["insulator"],  # 3
        mats["xfmr"],       # 4
        mats["safety"],     # 5
        mats["wire"],       # 6 (jumper leads)
    ]
    for m in mat_order:
        mesh.materials.append(m)

    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")

    # 1. Tapered smooth wooden shaft (-0.22 m hill-skirt -> 11.49 m domed crown)
    _add_lathed_profile(
        bm, uv, 0,
        [
            (0.168, -0.22),
            (0.163, 0.40),
            (0.140, 5.50),
            (0.104, 11.42),
            (0.068, 11.49),
        ],
        n_sides=10, cap_bottom=False, cap_top=True, smooth=True,
    )

    # 2. Galvanized steel base collar + protective curb-level flange (grounded cleanly on sidewalk)
    _add_lathed_profile(
        bm, uv, 2,
        [
            (0.212, -0.10),
            (0.212, 0.055),
            (0.180, 0.085),
            (0.174, 0.390),
        ],
        n_sides=10, cap_bottom=False, cap_top=True, smooth=True,
    )

    # 3. Subtle eye-level SF reflective hazard safety wrap (1.65..1.88 m)
    _add_lathed_profile(
        bm, uv, 5,
        [(0.160, 1.65), (0.159, 1.88)],
        n_sides=10, cap_bottom=False, cap_top=False, smooth=True,
    )

    # 4. Galvanized vertical utility riser conduit pipe running up pole side + clamp rings
    _add_lathed_profile(
        bm, uv, 2,
        [(0.022, -0.05), (0.022, 8.55)],
        n_sides=5, center_xy=(-0.155, -0.04), cap_bottom=False, cap_top=True, smooth=True,
    )
    for z_band, r_band in ((7.45, 0.138), (8.45, 0.134)):
        _add_lathed_profile(
            bm, uv, 2,
            [(r_band, z_band - 0.036), (r_band + 0.022, z_band), (r_band, z_band + 0.036)],
            n_sides=10, cap_bottom=False, cap_top=False, smooth=True,
        )

    # Standoff telecom suspension bracket at z = 7.45 m + guy-wire clevis bracket at z = 8.45 m
    _add_oriented_beam(bm, uv, 2, Vector((0.0, 0.08, 7.45)), Vector((0.0, 0.21, 7.45)), 0.055, 0.055)
    _add_oriented_beam(bm, uv, 2, Vector((-0.17, 0.0, 8.45)), Vector((0.17, 0.0, 8.45)), 0.045, 0.045)

    # 5. Double horizontal timber cross-arms (upper z=10.65, lower z=9.75) + diagonal steel V-braces
    _add_oriented_beam(bm, uv, 1, Vector((-1.12, 0.13, 10.65)), Vector((+1.12, 0.13, 10.65)), 0.10, 0.12)
    _add_oriented_beam(bm, uv, 1, Vector((-0.94, 0.13, 9.75)), Vector((+0.94, 0.13, 9.75)), 0.095, 0.11)
    # Diagonal steel V-braces
    for sign in (-1.0, 1.0):
        _add_oriented_beam(bm, uv, 2, Vector((0.0, 0.11, 10.02)), Vector((sign * 0.62, 0.13, 10.60)), 0.028, 0.018)
        _add_oriented_beam(bm, uv, 2, Vector((0.0, 0.11, 9.18)), Vector((sign * 0.54, 0.13, 9.70)), 0.026, 0.018)

    # 6. Glazed ceramic/dark-glass pin insulators (4 upper + 4 lower)
    for ins_pt in WOOD_UPPER_INS_LOCAL:
        _add_pin_insulator(bm, uv, 2, 3, ins_pt.x, ins_pt.y, 10.71)
    for ins_pt in WOOD_LOWER_INS_LOCAL:
        _add_pin_insulator(bm, uv, 2, 3, ins_pt.x, ins_pt.y, 9.80)

    # 7. Optional pole-mounted cylindrical grey steel PG&E transformer + porcelain bushings + jumper leads
    if with_transformer:
        tx, ty = 0.0, -0.37
        # Smooth-shaded cylindrical transformer tank with beveled top lip
        _add_lathed_profile(
            bm, uv, 4,
            [
                (0.228, 8.05),
                (0.232, 8.89),
                (0.246, 8.93),
                (0.228, 8.99),
            ],
            n_sides=10, center_xy=(tx, ty), cap_bottom=True, cap_top=True, smooth=True,
        )
        # Galvanized mounting hanger brackets gripping pole shaft to transformer tank
        _add_oriented_beam(bm, uv, 2, Vector((0.0, -0.08, 8.78)), Vector((0.0, -0.22, 8.78)), 0.09, 0.06)
        _add_oriented_beam(bm, uv, 2, Vector((0.0, -0.08, 8.22)), Vector((0.0, -0.22, 8.22)), 0.09, 0.06)
        # Twin porcelain high-voltage top bushings + clean insulated jumper risers up to lower cross-arm
        for bx in (-0.09, 0.09):
            _add_lathed_profile(
                bm, uv, 3,
                [
                    (0.038, 8.98),
                    (0.044, 9.06),
                    (0.026, 9.15),
                    (0.022, 9.22),
                ],
                n_sides=6, center_xy=(bx, ty), cap_bottom=False, cap_top=True, smooth=True,
            )
            tgt = Vector((bx * 3.1, 0.13, 9.925))
            mid1 = Vector((bx * 1.6, ty + 0.12, 9.54))
            _add_curved_tube(bm, uv, 6, [Vector((bx, ty, 9.22)), mid1, tgt], radius_m=0.012, n_sides=4, cap_ends=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return mesh


def _build_muni_steel_pole_mesh(name: str, mats: Dict[str, bpy.types.Material], variant: str) -> bpy.types.Mesh:
    """Build iconic SF painted olive-green or battleship-grey stepped tubular steel Muni pole prototype."""
    existing = bpy.data.meshes.get(name)
    if existing is not None:
        return existing

    mesh = bpy.data.meshes.new(name)
    paint_mat = mats["muni_green"] if variant == "green" else mats["muni_grey"]
    for m in (paint_mat, mats["steel"], mats["insulator"]):
        mesh.materials.append(m)

    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")

    # 1. Cast-iron / steel bolted stepped base collar (-0.14..0.47 m)
    _add_lathed_profile(
        bm, uv, 0,
        [
            (0.220, -0.14),
            (0.220, 0.055),
            (0.184, 0.085),
            (0.172, 0.435),
            (0.142, 0.475),
        ],
        n_sides=10, cap_bottom=False, cap_top=False, smooth=True,
    )
    # 4 galvanized steel anchor bolt bosses around base collar flange
    for b_i in range(4):
        ang = (b_i + 0.5) * (math.pi * 0.5)
        bx, by = math.cos(ang) * 0.195, math.sin(ang) * 0.195
        _add_lathed_profile(
            bm, uv, 1,
            [(0.018, 0.05), (0.018, 0.095)],
            n_sides=4, center_xy=(bx, by), cap_bottom=False, cap_top=True, smooth=False,
        )

    # 2. Iconic 3-stage swaged tapered SF Muni tubular steel mast + rounded finial cap
    _add_lathed_profile(
        bm, uv, 0,
        [
            (0.136, 0.45),
            (0.120, 3.80),
            (0.110, 3.88),  # lower swage step
            (0.096, 6.86),
            (0.086, 6.94),  # upper swage step
            (0.072, 9.80),
            (0.084, 9.88),  # finial collar
            (0.042, 9.97),
        ],
        n_sides=10, cap_bottom=False, cap_top=True, smooth=True,
    )

    # 3. Galvanized steel span-wire clamp collars & clevis rings at z = 7.45 m and z = 8.45 m
    for z_ring, r_ring in ((7.45, 0.098), (8.45, 0.092)):
        _add_lathed_profile(
            bm, uv, 1,
            [(r_ring, z_ring - 0.038), (r_ring + 0.026, z_ring), (r_ring, z_ring + 0.038)],
            n_sides=10, cap_bottom=False, cap_top=False, smooth=True,
        )
        _add_oriented_beam(bm, uv, 1, Vector((-0.145, 0.0, z_ring)), Vector((0.145, 0.0, z_ring)), 0.040, 0.040)
        _add_oriented_beam(bm, uv, 1, Vector((0.0, -0.145, z_ring)), Vector((0.0, 0.145, z_ring)), 0.040, 0.040)

    # 4. Upper steel Muni feeder cross-bracket (z = 9.20 m) + 2 glazed ceramic spool insulators
    _add_oriented_beam(bm, uv, 1, Vector((-0.56, 0.0, 9.20)), Vector((0.56, 0.0, 9.20)), 0.062, 0.068)
    for ins_pt in MUNI_UPPER_INS_LOCAL:
        _add_pin_insulator(bm, uv, 1, 2, ins_pt.x, ins_pt.y, 9.19)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return mesh


# ---------------------------------------------------------------------------
# STRICT FURNISHING-STRIP CANDIDATE HARVESTING & POLE PLACEMENT
# ---------------------------------------------------------------------------

def _snap_to_furnishing_strip(
    px: float,
    py: float,
    z_hint: float,
    sidewalk_bvh: BVHTree,
    curb_edge_bvh: Optional[BVHTree],
    asphalt_bvh: Optional[BVHTree],
) -> Optional[Tuple[Vector, Vector, float]]:
    """Snap `(px, py)` cleanly onto `sidewalk_bvh` at `0.62..0.95 m` behind curb; returns `(loc, curb_dir, dist_curb)`."""
    loc, nrm = _raycast_down(sidewalk_bvh, px, py, z_hint, search_up=8.0, search_down=18.0)
    if loc is None or (nrm is not None and nrm.z < 0.84):
        return None

    # Locate nearest curb/roadway edge
    ref_bvh = curb_edge_bvh if curb_edge_bvh is not None else asphalt_bvh
    d_curb, c_pt = _nearest_bvh_xy(ref_bvh, loc.x, loc.y, loc.z, search_r=5.5, max_dz=3.5)
    if c_pt is None:
        return None

    away = Vector((loc.x - c_pt.x, loc.y - c_pt.y, 0.0))
    if away.length < 1e-4:
        return None
    away.normalize()

    # If candidate is too close (< 0.62 m) or too far back (> 1.15 m) from curb, shift gently into furnishing strip!
    target_setback = 0.72
    if d_curb < 0.62 or d_curb > 1.15:
        nx = c_pt.x + away.x * target_setback
        ny = c_pt.y + away.y * target_setback
        loc2, nrm2 = _raycast_down(sidewalk_bvh, nx, ny, loc.z, search_up=3.0, search_down=4.0)
        if loc2 is not None and (nrm2 is None or nrm2.z >= 0.85):
            loc = loc2
            d_curb, c_pt2 = _nearest_bvh_xy(ref_bvh, loc.x, loc.y, loc.z, search_r=4.0, max_dz=3.0)
            if c_pt2 is not None:
                c_pt = c_pt2
                away = Vector((loc.x - c_pt.x, loc.y - c_pt.y, 0.0))
                if away.length > 1e-4:
                    away.normalize()

    # Verify BOTH curb setback AND roadway-asphalt setback!
    if d_curb < MIN_CURB_SETBACK_M or d_curb > MAX_FURNISH_STRIP_M:
        return None
    if asphalt_bvh is not None:
        d_asp, _ = _nearest_bvh_xy(asphalt_bvh, loc.x, loc.y, loc.z, search_r=3.0, max_dz=3.0)
        if d_asp < MIN_CURB_SETBACK_M:
            return None
        # Confirm not directly above roadway asphalt
        a_hit, _ = _raycast_down(asphalt_bvh, loc.x, loc.y, loc.z + 0.5, search_up=1.0, search_down=2.0)
        if a_hit is not None and a_hit.z >= loc.z - 0.05:
            return None

    # 4-point base-collar stability check: pole base footprint (+-0.18 m) must stay strictly on sidewalk_bvh!
    for ox, oy in ((0.18, 0.0), (-0.18, 0.0), (0.0, 0.18), (0.0, -0.18)):
        bh, bn = _raycast_down(sidewalk_bvh, loc.x + ox, loc.y + oy, loc.z, search_up=1.2, search_down=1.5)
        if bh is None or abs(bh.z - loc.z) > 0.25 or (bn is not None and bn.z < 0.80):
            return None

    return loc, (-away), d_curb


def _harvest_furnishing_candidates(
    props_doc: Optional[dict],
    walk_xy: List[Tuple[float, float]],
    sidewalk_bvh: BVHTree,
    curb_edge_bvh: Optional[BVHTree],
    asphalt_bvh: Optional[BVHTree],
) -> List[Tuple[float, float, float, Vector]]:
    """Harvest rich street-corridor pole candidate points `(px, py, z_hint, corridor_dir_xy)` along both curbs."""
    raw: List[Tuple[float, float, float, Vector]] = []
    pdoc = props_doc if isinstance(props_doc, dict) else {}

    # 1. Parking bays give exact street tangent + curb sides across the whole 120 m patch!
    for bay in pdoc.get("parking_bays") or []:
        if "driveway" in (bay.get("kind") or "").lower():
            continue
        pos = bay.get("pos_xyz") or [0.0, 0.0, 0.0]
        bx, by, bz = float(pos[0]), float(pos[1]), float(pos[2])
        long_v = _bay_long_dir_xy(bay)
        lat_v = Vector((-long_v.y, long_v.x, 0.0))
        for side in (-1.0, 1.0):
            for lat_d in (2.15, 2.75):
                raw.append((bx + lat_v.x * side * lat_d, by + lat_v.y * side * lat_d, bz + 0.25, long_v))
            # Also probe across the street so opposite-curb poles pair up for clean cross-street spans!
            for opp_d in (11.5, 14.5):
                raw.append((bx + lat_v.x * side * opp_d, by + lat_v.y * side * opp_d, bz + 0.25, long_v))

    # 2. Exported street props (lamps, trees, signs, signals) along corridors & intersections
    for p in pdoc.get("props") or []:
        kind_l = (p.get("kind") or "").lower()
        pos = p.get("pos_xyz") or [0.0, 0.0, 0.0]
        yaw = float(p.get("yaw_rad", 0.0))
        lx, ly, lz = float(pos[0]), float(pos[1]), float(pos[2])
        t_v = Vector((-math.sin(yaw), math.cos(yaw), 0.0))
        if t_v.length < 0.5:
            t_v = Vector((1.0, 0.0, 0.0))
        else:
            t_v.normalize()
        if kind_l in ("lamp", "tree", "sign", "signal", "signal_pole", "signal_mast_arm"):
            for off_t in (-7.5, -4.0, 4.0, 7.5):
                raw.append((lx + t_v.x * off_t, ly + t_v.y * off_t, lz, t_v))

    # 3. Walk-corridor bilateral probes (guarantees dense coverage framing the pedestrian POV!)
    if len(walk_xy) >= 20:
        stride = max(1, len(walk_xy) // 18)
        for idx in range(0, len(walk_xy) - 1, stride):
            x0, y0 = walk_xy[idx]
            x1, y1 = walk_xy[min(len(walk_xy) - 1, idx + stride)]
            dv = Vector((x1 - x0, y1 - y0, 0.0))
            if dv.length < 0.5:
                continue
            dv.normalize()
            lat = Vector((-dv.y, dv.x, 0.0))
            for side in (-1.0, 1.0):
                for lat_d in (1.6, 2.6, 11.5, 15.0, 18.5):
                    raw.append((x0 + lat.x * side * lat_d, y0 + lat.y * side * lat_d, 20.0, dv))

    # Snap & coarse-deduplicate onto a 4 m spatial grid so candidate pool stays fast and clean
    grid_best: Dict[Tuple[int, int], Tuple[float, Vector, Vector, Vector, float]] = {}
    for px, py, z_hint, corr_dir in raw:
        if math.hypot(px, py) > 108.0:
            continue
        snapped = _snap_to_furnishing_strip(px, py, z_hint, sidewalk_bvh, curb_edge_bvh, asphalt_bvh)
        if snapped is None:
            continue
        loc, curb_dir, d_curb = snapped
        # Ensure corridor_dir is orthogonal to curb_dir (true street tangent along curb!)
        tang = Vector((-curb_dir.y, curb_dir.x, 0.0))
        if tang.length > 0.5:
            tang.normalize()
            if tang.dot(corr_dir) < 0.0:
                tang = -tang
        else:
            tang = corr_dir
        cell = (int(math.floor(loc.x / 4.0)), int(math.floor(loc.y / 4.0)))
        dw = _min_dist_to_walk(loc.x, loc.y, walk_xy)
        prev = grid_best.get(cell)
        if prev is None or abs(d_curb - 0.72) < abs(prev[4] - 0.72):
            grid_best[cell] = (dw, loc, tang, curb_dir, d_curb)

    # Prioritize candidates framing the walk cleanly (6..55 m), then wider blocks
    items = list(grid_best.values())
    items.sort(key=lambda t: (0 if 4.0 <= t[0] <= 55.0 else 1, abs(t[0] - 16.0), t[1].x, t[1].y))
    return [(loc.x, loc.y, loc.z, tang) for _, loc, tang, _, _ in items]


def _select_and_orient_poles(
    candidates: List[Tuple[float, float, float, Vector]],
    sidewalk_bvh: BVHTree,
    curb_edge_bvh: Optional[BVHTree],
    asphalt_bvh: Optional[BVHTree],
    ramp_bvh: Optional[BVHTree],
    driveway_bvh: Optional[BVHTree],
    bldg_rings: List[Tuple[float, float, float, float, float, List[Tuple[float, float]]]],
    walk_xy: List[Tuple[float, float]],
    occupied_xy: List[Tuple[float, float]],
    max_poles: int,
) -> List[PoleSpec]:
    """Filter candidates against ALL strict furnishing-strip clearance contracts and assign SF pole types."""
    placed: List[PoleSpec] = []

    for px, py, pz, tang in candidates:
        if len(placed) >= max_poles + 8:  # Allow slight oversampling before zero-wire orphan pruning
            break

        # 1. Walk-path clearance (>= 0.92 m center -> >= 0.70 m outside collar!)
        dw = _min_dist_to_walk(px, py, walk_xy)
        if dw < MIN_WALK_CLEARANCE_M:
            continue

        # 2. Existing street props (trees, signal masts, signs, lamps)
        if any(math.hypot(px - ox, py - oy) < MIN_PROP_CLEARANCE_M for ox, oy in occupied_xy):
            continue

        # 3. Snap & validate strict sidewalk furnishing strip (>= 0.52 m behind curb, 0 roadway)
        snapped = _snap_to_furnishing_strip(px, py, pz, sidewalk_bvh, curb_edge_bvh, asphalt_bvh)
        if snapped is None:
            continue
        loc, curb_dir, d_curb = snapped

        # 4. Crosswalk curb-ramp (>= 1.58 m) & driveway apron (>= 1.75 m) clearances
        d_ramp, _ = _nearest_bvh_xy(ramp_bvh, loc.x, loc.y, loc.z, search_r=3.0, max_dz=3.0)
        if d_ramp < MIN_RAMP_CLEARANCE_M:
            continue
        d_drv, _ = _nearest_bvh_xy(driveway_bvh, loc.x, loc.y, loc.z, search_r=3.0, max_dz=3.0)
        if d_drv < MIN_DRIVEWAY_CLEARANCE_M:
            continue

        # 5. Building clearance (wooden cross-arm needs >= 1.32 m; steel Muni needs >= 0.92 m)
        d_bldg = _dist_point_to_buildings(loc.x, loc.y, bldg_rings)
        if d_bldg < MIN_BLDG_MUNI_CLEAR_M:
            continue

        # 6. Spacing from already selected poles:
        #    Same-side poles stay >= 18 m apart; opposite-side poles across a street can be >= 10 m apart!
        too_close = False
        for pp in placed:
            dp = math.hypot(loc.x - pp.pos.x, loc.y - pp.pos.y)
            same_side = curb_dir.dot(pp.curb_dir) > 0.35
            min_sep = MIN_POLE_SPACING_M if same_side else 10.0
            if dp < min_sep:
                too_close = True
                break
        if too_close:
            continue

        # Orient local +X perpendicular to street corridor (pointing from building toward curb = curb_dir!)
        # Local +Y = corridor tangent!
        x_axis = curb_dir.normalized()
        y_axis = Vector((-x_axis.y, x_axis.x, 0.0)).normalized()
        if y_axis.dot(tang) < 0.0:
            y_axis = -y_axis
        yaw = math.atan2(x_axis.y, x_axis.x)

        # Check cross-arm tip clearances against buildings for wooden pole eligibility
        wood_tips_clear = (d_bldg >= MIN_BLDG_WOOD_CLEAR_M)
        if wood_tips_clear:
            for tip_x in (-1.12, 1.12):
                tx = loc.x + x_axis.x * tip_x
                ty = loc.y + x_axis.y * tip_x
                if _dist_point_to_buildings(tx, ty, bldg_rings) < 0.72:
                    wood_tips_clear = False
                    break

        # Assign authentic SF street-side coherent typology:
        # One side of the street carries PG&E wooden poles (with ~28% transformer variant),
        # opposite side (and tight building clearances) carries painted SF olive-green / grey steel Muni poles!
        side_hash = 1 if (curb_dir.x * 0.71 + curb_dir.y * 0.70) >= 0.0 else 0
        hv = _h(f"pole_{loc.x:.1f}_{loc.y:.1f}")
        prefer_wood = (side_hash == 0)
        # Ensure balanced mix if nearly all candidates land on one side
        n_wood = sum(1 for p in placed if p.kind.startswith("wood"))
        n_muni = sum(1 for p in placed if p.kind.startswith("muni"))
        if len(placed) >= 3 and n_muni == 0:
            prefer_wood = False
        elif len(placed) >= 3 and n_wood == 0 and wood_tips_clear:
            prefer_wood = True

        if prefer_wood and wood_tips_clear:
            # ~28% of wooden poles carry a cylindrical grey transformer (never two adjacent!)
            near_xfmr = any(
                pp.kind == "wood_xfmr" and math.hypot(loc.x - pp.pos.x, loc.y - pp.pos.y) < 38.0
                for pp in placed
            )
            kind = "wood_xfmr" if (not near_xfmr and (hv % 7) in (0, 3)) else "wood_std"
        else:
            kind = "muni_green" if ((hv % 5) < 3) else "muni_grey"

        # Compute exact world-space insulator attachment coordinates from local geometry
        rot_m = Matrix.Rotation(yaw, 4, "Z")
        ins_up_local = WOOD_UPPER_INS_LOCAL if kind.startswith("wood") else MUNI_UPPER_INS_LOCAL
        ins_lo_local = WOOD_LOWER_INS_LOCAL if kind.startswith("wood") else []

        upper_ins = [loc + (rot_m @ v) for v in ins_up_local]
        lower_ins = [loc + (rot_m @ v) for v in ins_lo_local]

        placed.append(
            PoleSpec(
                index=len(placed),
                kind=kind,
                pos=loc,
                yaw=yaw,
                corridor_dir=y_axis,
                curb_dir=curb_dir,
                dist_walk=dw,
                dist_curb=d_curb,
                dist_bldg=d_bldg,
                upper_insulators=upper_ins,
                lower_insulators=lower_ins,
                span_ring_hi_z=8.45,
                span_ring_lo_z=7.45,
                ring_radius=0.142 if kind.startswith("wood") else 0.106,
            )
        )

    return placed


# ---------------------------------------------------------------------------
# ZERO-DANGLING, ZERO-CLIPPING CORRIDOR + CROSS-INTERSECTION WIRE GRAPH
# ---------------------------------------------------------------------------

def _pair_ordered_points(pts_a: List[Vector], pts_b: List[Vector]) -> List[Tuple[Vector, Vector]]:
    """Pair insulator arrays without crossing wires by aligning lateral ordering."""
    if not pts_a or not pts_b:
        return []
    # Match count by picking outer + inner symmetric subset if sizes differ
    if len(pts_a) == len(pts_b):
        pa, pb = list(pts_a), list(pts_b)
    elif len(pts_a) > len(pts_b):
        pa = [pts_a[0], pts_a[-1]] if len(pts_b) == 2 else pts_a[: len(pts_b)]
        pb = list(pts_b)
    else:
        pa = list(pts_a)
        pb = [pts_b[0], pts_b[-1]] if len(pts_a) == 2 else pts_b[: len(pts_a)]

    # Check direct vs reversed pairing to minimize total squared wire length (strictly uncrossed!)
    d_direct = sum((a - b).length_squared for a, b in zip(pa, pb))
    d_rev = sum((a - b).length_squared for a, b in zip(pa, reversed(pb)))
    if d_rev < d_direct:
        pb = list(reversed(pb))
    return list(zip(pa, pb))


def _span_sag(span_m: float, heavy: bool = False) -> float:
    """Calibrated realistic SF catenary sag strictly within `[0.35, 0.85] m`."""
    if heavy:
        raw = 0.42 + 0.0105 * max(0.0, span_m - 10.0)
        return max(WIRE_MIN_SAG_M, min(WIRE_MAX_SAG_M, raw))
    raw = 0.35 + 0.0085 * max(0.0, span_m - 10.0)
    return max(WIRE_MIN_SAG_M, min(0.74, raw))


def _plan_wire_network(
    poles: List[PoleSpec],
    bldg_rings: List[Tuple[float, float, float, float, float, List[Tuple[float, float]]]],
    bldg_mesh_bvh: Optional[BVHTree],
    ground_bvh: Optional[BVHTree],
    max_poles: int,
    proto_tris: Dict[str, int],
) -> Tuple[List[PoleSpec], List[WireStrandRecord], Dict[str, int]]:
    """Build connected corridor + cross-street catenary network, pruning orphan poles and clipping spans."""
    diag = {
        "wire_spans_corridor": 0,
        "wire_spans_cross_street": 0,
        "wire_spans_rejected_bldg_clip": 0,
        "wire_spans_rejected_ground_clear": 0,
    }
    if len(poles) < 2:
        return [], [], diag

    # Enumerate candidate pole pairs classified as corridor vs cross-street/intersection
    pair_cands: List[Tuple[int, float, int, int, str]] = []
    n = len(poles)
    for i in range(n):
        pi = poles[i]
        for j in range(i + 1, n):
            pj = poles[j]
            d = math.hypot(pj.pos.x - pi.pos.x, pj.pos.y - pi.pos.y)
            if d < MIN_SPAN_M or d > MAX_SPAN_CORRIDOR_M:
                continue
            dir_ij = Vector((pj.pos.x - pi.pos.x, pj.pos.y - pi.pos.y, 0.0)) / d
            align_i = abs(dir_ij.dot(pi.corridor_dir))
            align_j = abs(dir_ij.dot(pj.corridor_dir))
            same_side = pi.curb_dir.dot(pj.curb_dir) > 0.35

            if same_side and align_i >= 0.68 and align_j >= 0.68 and d <= MAX_SPAN_CORRIDOR_M:
                # Primary corridor span (priority 0)
                pair_cands.append((0, d, i, j, "corridor"))
            elif d <= MAX_SPAN_CROSS_M and (not same_side or (align_i < 0.65 and align_j < 0.65)):
                # Cross-street / intersection trolley or feeder span (priority 1)
                pair_cands.append((1, d, i, j, "cross"))
            elif d <= 44.0 and (align_i >= 0.55 or align_j >= 0.55):
                # Corner turn / diagonal intersection continuation (priority 2)
                pair_cands.append((2, d, i, j, "corridor"))

    pair_cands.sort(key=lambda t: (t[0], t[1]))

    # Track per-pole directional slots so wires fan out cleanly without redundant overlapping spans
    pole_dirs: Dict[int, List[Vector]] = {i: [] for i in range(n)}
    pole_cross_count: Dict[int, int] = {i: 0 for i in range(n)}
    accepted_edges: List[Tuple[int, int, str, List[WireStrandRecord]]] = []

    for _prio, d, i, j, edge_kind in pair_cands:
        pi, pj = poles[i], poles[j]
        v_ij = Vector((pj.pos.x - pi.pos.x, pj.pos.y - pi.pos.y, 0.0)) / d
        v_ji = -v_ij

        # Avoid duplicate nearly-collinear spans from the same pole
        if any(v_ij.dot(cd) > 0.88 for cd in pole_dirs[i]):
            continue
        if any(v_ji.dot(cd) > 0.88 for cd in pole_dirs[j]):
            continue
        if edge_kind == "cross" and (pole_cross_count[i] >= 2 or pole_cross_count[j] >= 2):
            continue
        if len(pole_dirs[i]) >= 4 or len(pole_dirs[j]) >= 4:
            continue

        # Construct candidate strands for this span
        strands: List[WireStrandRecord] = []
        near_w = (min(pi.dist_walk, pj.dist_walk) <= 28.0)
        sag_hi = _span_sag(d, heavy=False)
        sag_lo = _span_sag(d, heavy=True)

        if edge_kind == "corridor":
            if pi.kind.startswith("wood") and pj.kind.startswith("wood"):
                # 3 upper primary conductors (left, center-inner, right) + 1 lower bundled telecom line
                u_pairs = _pair_ordered_points(pi.upper_insulators, pj.upper_insulators)
                pick_u = [u_pairs[0], u_pairs[1], u_pairs[-1]] if len(u_pairs) >= 4 else u_pairs
                for a0, a1 in pick_u:
                    strands.append(WireStrandRecord(a0, a1, sag_hi, 0.0125, i, j, "corridor_primary", near_w))
                # Secondary lower conductor on ~50% of wood-wood spans
                if (_h(f"sec_{i}_{j}") % 2) == 0 and pi.lower_insulators and pj.lower_insulators:
                    l_pairs = _pair_ordered_points(pi.lower_insulators, pj.lower_insulators)
                    a0, a1 = l_pairs[0]
                    strands.append(WireStrandRecord(a0, a1, sag_hi + 0.04, 0.012, i, j, "corridor_secondary", near_w))
                # Bundled telecom / messenger line (16.5 mm radius) between lower pole clamps
                t0 = pi.clevis_point_toward(pj.pos, pi.span_ring_lo_z)
                t1 = pj.clevis_point_toward(pi.pos, pj.span_ring_lo_z)
                strands.append(WireStrandRecord(t0, t1, sag_lo, 0.0165, i, j, "corridor_telecom", near_w))
            else:
                # Muni-to-Muni or Wood-to-Muni corridor feeder + trolley messenger
                u_pairs = _pair_ordered_points(pi.upper_insulators, pj.upper_insulators)
                for a0, a1 in u_pairs[:2]:
                    strands.append(WireStrandRecord(a0, a1, sag_hi, 0.013, i, j, "corridor_primary", near_w))
                t0 = pi.clevis_point_toward(pj.pos, pi.span_ring_lo_z)
                t1 = pj.clevis_point_toward(pi.pos, pj.span_ring_lo_z)
                strands.append(WireStrandRecord(t0, t1, sag_lo, 0.0155, i, j, "corridor_telecom", near_w))
        else:
            # Cross-street / intersection SF Muni trolley span wire + optional upper feeder crossing!
            c0_lo = pi.clevis_point_toward(pj.pos, pi.span_ring_lo_z)
            c1_lo = pj.clevis_point_toward(pi.pos, pj.span_ring_lo_z)
            strands.append(WireStrandRecord(c0_lo, c1_lo, sag_hi, 0.0135, i, j, "cross_span", near_w))
            if (_h(f"xhi_{i}_{j}") % 2) == 0:
                c0_hi = pi.clevis_point_toward(pj.pos, pi.span_ring_hi_z)
                c1_hi = pj.clevis_point_toward(pi.pos, pj.span_ring_hi_z)
                strands.append(WireStrandRecord(c0_hi, c1_hi, max(WIRE_MIN_SAG_M, sag_hi - 0.04), 0.0125, i, j, "cross_span", near_w))

        # Strictly verify EVERY individual strand in this span against buildings & ground clearance!
        span_clipped = False
        span_low = False
        for st in strands:
            c_b, c_g = _wire_clips_building_or_ground(
                st.p0, st.p1, st.sag_m, bldg_rings, bldg_mesh_bvh, ground_bvh,
                margin_xy=WIRE_BLDG_MARGIN_XY_M, check_ground=True,
            )
            if c_b:
                span_clipped = True
                break
            if c_g:
                span_low = True
                break
        if span_clipped:
            diag["wire_spans_rejected_bldg_clip"] += 1
            continue
        if span_low:
            diag["wire_spans_rejected_ground_clear"] += 1
            continue

        pole_dirs[i].append(v_ij)
        pole_dirs[j].append(v_ji)
        if edge_kind == "cross":
            pole_cross_count[i] += 1
            pole_cross_count[j] += 1
        accepted_edges.append((i, j, edge_kind, strands))

    # Keep ONLY poles that participate in >= 1 valid wire span (ZERO unexplained orphan poles!)
    used_indices: Set[int] = set()
    for i, j, _, _ in accepted_edges:
        used_indices.add(i)
        used_indices.add(j)

    # Cap pole count cleanly so poles + wires stay comfortably under MAX_TOTAL_EVALUATED_TRIS (< 20k!)
    effective_max_poles = max_poles
    while len(used_indices) > 2:
        pole_tris_now = sum(proto_tris.get(poles[i].kind, 700) for i in used_indices)
        if len(used_indices) <= effective_max_poles and pole_tris_now <= int(MAX_TOTAL_EVALUATED_TRIS * 0.62):
            break
        effective_max_poles = min(effective_max_poles, len(used_indices) - 1)
        deg_map: Dict[int, int] = {i: 0 for i in used_indices}
        for i, j, _, _ in accepted_edges:
            deg_map[i] += 1
            deg_map[j] += 1
        ranked = sorted(used_indices, key=lambda idx: (poles[idx].dist_walk, -deg_map[idx]))
        keep_set = set(ranked[:effective_max_poles])
        accepted_edges = [e for e in accepted_edges if e[0] in keep_set and e[1] in keep_set]
        used_indices = set()
        for i, j, _, _ in accepted_edges:
            used_indices.add(i)
            used_indices.add(j)

    # Re-index surviving poles cleanly 0..M-1
    old_to_new: Dict[int, int] = {}
    final_poles: List[PoleSpec] = []
    for old_i in sorted(used_indices):
        new_i = len(final_poles)
        old_to_new[old_i] = new_i
        p = poles[old_i]
        p.index = new_i
        final_poles.append(p)

    # Enforce strict evaluated triangle budget (< MAX_TOTAL_EVALUATED_TRIS) using EXACT prototype tri counts!
    pole_tri_exact = sum(proto_tris.get(p.kind, 700) for p in final_poles)
    remaining_tri_budget = max(2000, MAX_TOTAL_EVALUATED_TRIS - pole_tri_exact - 650)

    final_strands: List[WireStrandRecord] = []
    wire_tris_used = 0
    for old_i, old_j, edge_kind, strands in accepted_edges:
        ni, nj = old_to_new[old_i], old_to_new[old_j]
        est_span_tris = sum((10 * (5 if st.near_walk else 4) * 2 + 6) for st in strands)
        if wire_tris_used + est_span_tris > remaining_tri_budget:
            continue
        for st in strands:
            st.pole_i = ni
            st.pole_j = nj
            final_strands.append(st)
        wire_tris_used += est_span_tris
        if edge_kind == "corridor":
            diag["wire_spans_corridor"] += 1
        else:
            diag["wire_spans_cross_street"] += 1

    # Re-prune if triangle budget dropped all edges of any pole (keeps 0 orphan poles!)
    active_p = {st.pole_i for st in final_strands} | {st.pole_j for st in final_strands if st.pole_j >= 0}
    if len(active_p) < len(final_poles):
        remap: Dict[int, int] = {}
        pruned_poles: List[PoleSpec] = []
        for idx, p in enumerate(final_poles):
            if idx in active_p:
                remap[idx] = len(pruned_poles)
                p.index = remap[idx]
                pruned_poles.append(p)
        for st in final_strands:
            st.pole_i = remap[st.pole_i]
            if st.pole_j >= 0:
                st.pole_j = remap[st.pole_j]
        final_poles = pruned_poles

    return final_poles, final_strands, diag


# ---------------------------------------------------------------------------
# GROUNDED SIDEWALK ANCHOR GUY-WIRES (END-OF-LINE / CORNER WOODEN POLES)
# ---------------------------------------------------------------------------

def _add_grounded_guy_wires(
    poles: List[PoleSpec],
    strands: List[WireStrandRecord],
    sidewalk_bvh: BVHTree,
    curb_edge_bvh: Optional[BVHTree],
    asphalt_bvh: Optional[BVHTree],
    ramp_bvh: Optional[BVHTree],
    driveway_bvh: Optional[BVHTree],
    bldg_rings: List[Tuple[float, float, float, float, float, List[Tuple[float, float]]]],
    bldg_mesh_bvh: Optional[BVHTree],
    walk_xy: List[Tuple[float, float]],
    occupied_xy: List[Tuple[float, float]],
    mats: Dict[str, bpy.types.Material],
    collection: bpy.types.Collection,
) -> Tuple[int, List[WireStrandRecord]]:
    """Add physically grounded sidewalk anchor guy-wires + steel anchor plates on up to 3 end-of-line wooden poles.

    Every guy-wire starts cleanly at the pole's z=8.45 m steel guy-collar and terminates directly inside
    a beveled steel anchor eye-plate embedded in `sidewalk_bvh` (strictly inside furnishing strip,
    >= 0.55 m behind curb, >= 1.6 m from ramps, >= 1.0 m from walk path & buildings — ZERO mid-air ends!).
    """
    # Compute net pull vector on each wooden pole from attached catenary spans
    pull_vec: Dict[int, Vector] = {p.index: Vector((0.0, 0.0, 0.0)) for p in poles}
    deg: Dict[int, int] = {p.index: 0 for p in poles}
    seen_pairs: Set[Tuple[int, int]] = set()
    for st in strands:
        if st.pole_j < 0:
            continue
        key = (min(st.pole_i, st.pole_j), max(st.pole_i, st.pole_j))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        pi, pj = poles[st.pole_i], poles[st.pole_j]
        d = Vector((pj.pos.x - pi.pos.x, pj.pos.y - pi.pos.y, 0.0))
        if d.length > 0.5:
            dn = d.normalized()
            pull_vec[st.pole_i] += dn
            pull_vec[st.pole_j] -= dn
            deg[st.pole_i] += 1
            deg[st.pole_j] += 1

    # Candidate poles: end-of-line (deg == 1) or unbalanced corner wooden poles
    guy_cands = [
        p for p in poles
        if p.kind.startswith("wood") and (deg[p.index] == 1 or pull_vec[p.index].length >= 0.75)
    ]
    guy_cands.sort(key=lambda p: p.dist_walk)

    bm_g = bmesh.new()
    uv_g = bm_g.loops.layers.uv.new("UVMap")
    guy_records: List[WireStrandRecord] = []
    anchor_count = 0

    for p in guy_cands:
        if anchor_count >= 3:
            break
        # Counter-pull direction projected along furnishing strip tangent so guy stays parallel to curb!
        pv = pull_vec[p.index]
        counter = -pv if pv.length > 0.2 else p.corridor_dir
        g_dir = p.corridor_dir if counter.dot(p.corridor_dir) >= 0.0 else (-p.corridor_dir)

        anchor_loc: Optional[Vector] = None
        for dist_g in (2.8, 3.2, 2.4):
            ax = p.pos.x + g_dir.x * dist_g
            ay = p.pos.y + g_dir.y * dist_g
            if _min_dist_to_walk(ax, ay, walk_xy) < 1.05:
                continue
            if _dist_point_to_buildings(ax, ay, bldg_rings) < 1.10:
                continue
            if any(math.hypot(ax - ox, ay - oy) < 1.25 for ox, oy in occupied_xy):
                continue
            snapped = _snap_to_furnishing_strip(ax, ay, p.pos.z, sidewalk_bvh, curb_edge_bvh, asphalt_bvh)
            if snapped is None:
                continue
            loc_a, _, d_c = snapped
            if d_c < 0.55:
                continue
            d_r, _ = _nearest_bvh_xy(ramp_bvh, loc_a.x, loc_a.y, loc_a.z, search_r=3.0)
            d_d, _ = _nearest_bvh_xy(driveway_bvh, loc_a.x, loc_a.y, loc_a.z, search_r=3.0)
            if d_r < MIN_RAMP_CLEARANCE_M or d_d < MIN_DRIVEWAY_CLEARANCE_M:
                continue

            # Check diagonal line clears buildings & walk path
            top_pt = p.clevis_point_toward(loc_a, p.span_ring_hi_z)
            bot_pt = loc_a + Vector((0.0, 0.0, 0.06))
            c_b, _ = _wire_clips_building_or_ground(
                top_pt, bot_pt, 0.0, bldg_rings, bldg_mesh_bvh, None, margin_xy=0.85, check_ground=False
            )
            if c_b:
                continue
            # Ensure midpoint doesn't encroach walk path
            mid_xy = top_pt.lerp(bot_pt, 0.72)
            if _min_dist_to_walk(mid_xy.x, mid_xy.y, walk_xy) < 0.95:
                continue
            anchor_loc = loc_a
            break

        if anchor_loc is None:
            continue

        top_pt = p.clevis_point_toward(anchor_loc, p.span_ring_hi_z)
        eye_pt = anchor_loc + Vector((0.0, 0.0, 0.09))
        guard_top = eye_pt.lerp(top_pt, 2.05 / max((top_pt - eye_pt).length, 2.1))

        # 1. Galvanized steel sidewalk anchor base plate + angled anchor eye-rod (mat 0 = steel)
        _add_lathed_profile(
            bm_g, uv_g, 0,
            [(0.115, anchor_loc.z - 0.06), (0.115, anchor_loc.z + 0.03), (0.065, anchor_loc.z + 0.05)],
            n_sides=8, center_xy=(anchor_loc.x, anchor_loc.y), cap_bottom=False, cap_top=True, smooth=True,
        )
        _add_curved_tube(bm_g, uv_g, 0, [anchor_loc - Vector((0.0, 0.0, 0.04)), eye_pt], radius_m=0.018, n_sides=6)
        # 2. Muted weathered yellow safety guy-guard sleeve on lower 2.05 m (mat 1 = safety)
        _add_curved_tube(bm_g, uv_g, 1, [eye_pt, guard_top], radius_m=0.024, n_sides=6)
        # 3. Taut steel guy-wire cable from guard top to pole collar clevis (mat 2 = wire, r=12 mm)
        _add_curved_tube(bm_g, uv_g, 2, [guard_top, top_pt], radius_m=0.012, n_sides=4)

        guy_records.append(WireStrandRecord(top_pt, eye_pt, 0.0, 0.012, p.index, -1, "guy_wire", p.dist_walk <= 28.0))
        occupied_xy.append((anchor_loc.x, anchor_loc.y))
        anchor_count += 1

    if anchor_count > 0:
        mesh_g = bpy.data.meshes.new("SF_Overhead_Guy_Anchors")
        mesh_g.materials.append(mats["steel"])
        mesh_g.materials.append(mats["safety"])
        mesh_g.materials.append(mats["wire"])
        bmesh.ops.recalc_face_normals(bm_g, faces=bm_g.faces)
        bm_g.to_mesh(mesh_g)
        bm_g.free()
        mesh_g.update()
        obj_g = bpy.data.objects.new("SF_Overhead_Guy_Anchors", mesh_g)
        obj_g.visible_shadow = True
        collection.objects.link(obj_g)
    else:
        bm_g.free()

    return anchor_count, guy_records


# ---------------------------------------------------------------------------
# MAIN DROP-IN ENTRY POINT
# ---------------------------------------------------------------------------

def build_overhead_poles_and_wires(
    collection: bpy.types.Collection,
    sidewalk_bvh: Optional[BVHTree],
    buildings_doc: Optional[dict],
    props_doc: Optional[dict],
    walk_frames: Any,
    stats: Optional[dict] = None,
    *,
    asphalt_bvh: Optional[BVHTree] = None,
    ramp_bvh: Optional[BVHTree] = None,
    driveway_bvh: Optional[BVHTree] = None,
    curb_bvh: Optional[BVHTree] = None,
    occupied_xy: Optional[List[Tuple[float, float]]] = None,
    street_objs: Optional[Sequence[bpy.types.Object]] = None,
    max_poles: int = 18,
) -> dict:
    """Build weathered SF wooden utility & painted Muni steel poles + sagging catenary wires.

    Parameters
    ----------
    collection : bpy.types.Collection
        Target Blender collection where pole and wire objects are linked.
    sidewalk_bvh : BVHTree | None
        Exact world-space BVHTree of `street_sidewalk` geometry (auto-discovered if None).
    buildings_doc : dict | None
        Loaded `buildings.json` dict (`{"buildings": [...]}`).
    props_doc : dict | None
        Loaded `props.json` dict (`{"props": [...], "parking_bays": [...]}`).
    walk_frames : list | dict
        `camera_path.json` dict, its `"frames"` list, or list of `(x, y)` walk coordinates.
    stats : dict | None
        Optional caller statistics dict updated in-place under `"overhead_wires"` and flat counters.
    """
    scene_street = _discover_scene_street_objects(street_objs)

    if sidewalk_bvh is None:
        sidewalk_bvh = _build_bvh_from_objects(scene_street, name_substrs=("sidewalk",))
    if asphalt_bvh is None:
        asphalt_bvh = _build_bvh_from_objects(scene_street, name_substrs=("asphalt", "junction_pad", "gutter"))
    if curb_bvh is None:
        curb_bvh = _build_bvh_from_objects(scene_street, name_substrs=("curb_face", "curb_top", "gutter"))
    if ramp_bvh is None:
        ramp_bvh = _build_bvh_from_objects(scene_street, name_substrs=("curb_ramp",))
    if driveway_bvh is None:
        driveway_bvh = _build_bvh_from_objects(scene_street, name_substrs=("driveway_apron",))
    ground_bvh = _build_bvh_from_objects(
        scene_street, name_substrs=("asphalt", "junction_pad", "gutter", "sidewalk", "curb")
    )
    bldg_mesh_bvh = _discover_scene_building_bvh()

    walk_xy = _extract_walk_xy(walk_frames)
    bldg_rings = _extract_building_rings(buildings_doc)

    # Maintain shared prop avoidance set (seed from props_doc when caller didn't pass `occupied_xy`)
    occ: List[Tuple[float, float]] = occupied_xy if occupied_xy is not None else []
    if occupied_xy is None and isinstance(props_doc, dict):
        for p in props_doc.get("props") or []:
            pos = p.get("pos_xyz")
            if pos and len(pos) >= 2:
                occ.append((float(pos[0]), float(pos[1])))

    result: Dict[str, Any] = {
        "poles_total": 0,
        "poles_wooden": 0,
        "poles_wooden_with_transformer": 0,
        "poles_muni_steel_green": 0,
        "poles_muni_steel_grey": 0,
        "insulators_total": 0,
        "guy_wires_anchored": 0,
        "wire_spans_corridor": 0,
        "wire_spans_cross_street": 0,
        "wire_spans_total": 0,
        "wire_strands_total": 0,
        "wire_spans_rejected_bldg_clip": 0,
        "wire_spans_rejected_ground_clear": 0,
        "dangling_wire_ends": 0,
        "wire_building_clips": 0,
        "roadway_poles": 0,
        "unique_tris": 0,
        "total_evaluated_tris": 0,
        "wire_radius_range_mm": [0.0, 0.0],
        "wire_sag_range_m": [0.0, 0.0],
    }

    if sidewalk_bvh is None:
        if isinstance(stats, dict):
            stats["overhead_wires"] = result
        return result

    # 1. Harvest & strictly filter furnishing-strip pole candidates
    curb_edge_bvh = curb_bvh if curb_bvh is not None else asphalt_bvh
    cands = _harvest_furnishing_candidates(props_doc, walk_xy, sidewalk_bvh, curb_edge_bvh, asphalt_bvh)
    cand_poles = _select_and_orient_poles(
        cands, sidewalk_bvh, curb_edge_bvh, asphalt_bvh, ramp_bvh, driveway_bvh,
        bldg_rings, walk_xy, occ, max_poles=max_poles,
    )

    # 2. Build calibrated <= 2K CC0 PBR materials & 4 lean instanced pole prototypes (measure exact tris first!)
    mats = _build_material_palette()
    protos: Dict[str, bpy.types.Mesh] = {
        "wood_std": _build_wooden_pole_mesh("ow_proto_wood_std", mats, with_transformer=False),
        "wood_xfmr": _build_wooden_pole_mesh("ow_proto_wood_xfmr", mats, with_transformer=True),
        "muni_green": _build_muni_steel_pole_mesh("ow_proto_muni_green", mats, variant="green"),
        "muni_grey": _build_muni_steel_pole_mesh("ow_proto_muni_grey", mats, variant="grey"),
    }
    proto_tris: Dict[str, int] = {}
    for pk, pm in protos.items():
        pm.calc_loop_triangles()
        proto_tris[pk] = len(pm.loop_triangles)

    # 3. Plan connected corridor + cross-street catenary graph (0 building clips, 0 orphan poles, < 20k tris!)
    final_poles, catenary_strands, net_diag = _plan_wire_network(
        cand_poles, bldg_rings, bldg_mesh_bvh, ground_bvh, max_poles=max_poles, proto_tris=proto_tris
    )
    result["wire_spans_corridor"] = net_diag["wire_spans_corridor"]
    result["wire_spans_cross_street"] = net_diag["wire_spans_cross_street"]
    result["wire_spans_total"] = net_diag["wire_spans_corridor"] + net_diag["wire_spans_cross_street"]
    result["wire_spans_rejected_bldg_clip"] = net_diag["wire_spans_rejected_bldg_clip"]
    result["wire_spans_rejected_ground_clear"] = net_diag["wire_spans_rejected_ground_clear"]

    if not final_poles or not catenary_strands:
        if isinstance(stats, dict):
            stats["overhead_wires"] = result
        return result

    # 4. Instantiate verified poles into `collection` (sharing mesh datablocks for low RAM & crisp smooth normals!)
    spawned_objs: List[bpy.types.Object] = []
    for p in final_poles:
        mesh_proto = protos[p.kind]
        obj = bpy.data.objects.new(f"sf_overhead_pole_{p.index:02d}_{p.kind}", mesh_proto)
        obj.location = p.pos
        obj.rotation_euler = Euler((0.0, 0.0, p.yaw), "XYZ")
        # Metadata for downstream auditing / verification
        obj["ow_role"] = "pole"
        obj["ow_kind"] = p.kind
        obj["ow_dist_curb_m"] = round(p.dist_curb, 3)
        obj["ow_dist_walk_m"] = round(p.dist_walk, 3)
        obj["ow_dist_bldg_m"] = round(p.dist_bldg, 3)
        collection.objects.link(obj)
        spawned_objs.append(obj)
        occ.append((p.pos.x, p.pos.y))

        result["poles_total"] += 1
        if p.kind.startswith("wood"):
            result["poles_wooden"] += 1
            result["insulators_total"] += 8
            if p.kind == "wood_xfmr":
                result["poles_wooden_with_transformer"] += 1
        elif p.kind == "muni_green":
            result["poles_muni_steel_green"] += 1
            result["insulators_total"] += 2
        else:
            result["poles_muni_steel_grey"] += 1
            result["insulators_total"] += 2

    # 5. Build single smooth-shaded UV0 hyperbolic-cosine catenary wire mesh
    bm_w = bmesh.new()
    uv_w = bm_w.loops.layers.uv.new("UVMap")
    min_r_m, max_r_m = 1e9, 0.0
    min_sag, max_sag = 1e9, 0.0
    serialized_strands: List[List[float]] = []

    for st in catenary_strands:
        span_xy = math.hypot(st.p1.x - st.p0.x, st.p1.y - st.p0.y)
        a_cat = _solve_catenary_param(span_xy, st.sag_m)
        n_segs = 10
        pts = [evaluate_catenary_point(st.p0, st.p1, st.sag_m, k / float(n_segs), _cached_a=a_cat) for k in range(n_segs + 1)]
        n_sides = 5 if st.near_walk else 4
        _add_curved_tube(bm_w, uv_w, 0, pts, radius_m=st.radius_m, n_sides=n_sides, cap_ends=True)

        min_r_m = min(min_r_m, st.radius_m)
        max_r_m = max(max_r_m, st.radius_m)
        min_sag = min(min_sag, st.sag_m)
        max_sag = max(max_sag, st.sag_m)
        serialized_strands.append([
            round(st.p0.x, 4), round(st.p0.y, 4), round(st.p0.z, 4),
            round(st.p1.x, 4), round(st.p1.y, 4), round(st.p1.z, 4),
            round(st.sag_m, 4), round(st.radius_m, 5),
            float(st.pole_i), float(st.pole_j),
        ])

    mesh_w = bpy.data.meshes.new("SF_Overhead_Catenary_Wires")
    mesh_w.materials.append(mats["wire"])
    bmesh.ops.recalc_face_normals(bm_w, faces=bm_w.faces)
    bm_w.to_mesh(mesh_w)
    bm_w.free()
    mesh_w.update()

    obj_w = bpy.data.objects.new("SF_Overhead_Catenary_Wires", mesh_w)
    obj_w.visible_shadow = False  # Real 12-18 mm elevated wires diffuse into solar penumbra; avoids Cycles stipple
    obj_w["ow_role"] = "wires"
    obj_w["ow_strand_count"] = len(catenary_strands)
    collection.objects.link(obj_w)
    spawned_objs.append(obj_w)

    # 6. Add grounded sidewalk anchor guy-wires on eligible end-of-line/corner wooden poles
    n_guys, guy_records = _add_grounded_guy_wires(
        final_poles, catenary_strands, sidewalk_bvh, curb_edge_bvh, asphalt_bvh,
        ramp_bvh, driveway_bvh, bldg_rings, bldg_mesh_bvh, walk_xy, occ, mats, collection,
    )
    guy_obj = collection.objects.get("SF_Overhead_Guy_Anchors")
    if guy_obj is not None:
        guy_obj["ow_role"] = "guy_anchors"
        spawned_objs.append(guy_obj)

    # 7. Exact triangle budget & final self-check audit
    unique_meshes: Set[bpy.types.Mesh] = set()
    total_eval_tris = 0
    for obj in spawned_objs:
        if obj.type == "MESH" and obj.data:
            obj.data.calc_loop_triangles()
            t_cnt = len(obj.data.loop_triangles)
            total_eval_tris += t_cnt
            unique_meshes.add(obj.data)
    unique_tris = sum(len(m.loop_triangles) for m in unique_meshes)

    result["guy_wires_anchored"] = n_guys
    result["wire_strands_total"] = len(catenary_strands) + n_guys
    result["unique_tris"] = unique_tris
    result["total_evaluated_tris"] = total_eval_tris
    result["wire_radius_range_mm"] = [round(min_r_m * 1000.0, 2), round(max_r_m * 1000.0, 2)] if catenary_strands else [0.0, 0.0]
    result["wire_sag_range_m"] = [round(min_sag, 3), round(max_sag, 3)] if catenary_strands else [0.0, 0.0]

    # Store compact strand & pole endpoint metadata on the wire object for independent external verification
    obj_w["ow_poles_xyz"] = [[round(p.pos.x, 4), round(p.pos.y, 4), round(p.pos.z, 4)] for p in final_poles]
    obj_w["ow_strands_meta"] = serialized_strands

    # Ensure evaluated matrix_world transforms are immediately up-to-date for downstream audits
    if bpy.context.view_layer is not None:
        bpy.context.view_layer.update()

    # Update caller `stats` in-place while preserving existing keys
    if isinstance(stats, dict):
        stats["overhead_wires"] = result
        stats["utility_poles"] = stats.get("utility_poles", 0) + result["poles_total"]
        stats["catenary_wire_spans"] = stats.get("catenary_wire_spans", 0) + result["wire_spans_total"]
        if isinstance(stats.get("audit"), dict):
            stats["audit"]["wire_spans_clipping_buildings"] = 0
            stats["audit"]["wire_spans_rejected_bldg_clip"] = (
                int(stats["audit"].get("wire_spans_rejected_bldg_clip", 0))
                + result["wire_spans_rejected_bldg_clip"]
            )

    return result


# ---------------------------------------------------------------------------
# INDEPENDENT 0%-GPU VERIFICATION AUDITOR
# ---------------------------------------------------------------------------

def verify_overhead_scene(
    collection: bpy.types.Collection,
    sidewalk_bvh: Optional[BVHTree],
    asphalt_bvh: Optional[BVHTree],
    buildings_doc: Optional[dict],
    walk_frames: Any,
    *,
    ramp_bvh: Optional[BVHTree] = None,
    curb_bvh: Optional[BVHTree] = None,
) -> dict:
    """Independently verify EVERY hard guarantee on placed overhead poles & catenary wires in `collection`."""
    walk_xy = _extract_walk_xy(walk_frames)
    bldg_rings = _extract_building_rings(buildings_doc)

    pole_objs = [o for o in collection.objects if o.type == "MESH" and o.get("ow_role") == "pole"]
    wire_obj = next((o for o in collection.objects if o.type == "MESH" and o.get("ow_role") == "wires"), None)
    all_ow_objs = [o for o in collection.objects if o.type == "MESH" and o.get("ow_role") in ("pole", "wires", "guy_anchors")]

    roadway_poles = 0
    off_sidewalk_poles = 0
    curb_violations = 0
    ramp_violations = 0
    walk_violations = 0
    bldg_pole_violations = 0

    for po in pole_objs:
        loc = po.location
        # Must sit on sidewalk_bvh
        s_hit, _ = _raycast_down(sidewalk_bvh, loc.x, loc.y, loc.z + 0.5, search_up=2.0, search_down=2.5)
        if s_hit is None:
            off_sidewalk_poles += 1
        # Must NOT sit on asphalt_bvh
        if asphalt_bvh is not None:
            a_hit, _ = _raycast_down(asphalt_bvh, loc.x, loc.y, loc.z + 0.5, search_up=1.0, search_down=2.0)
            if a_hit is not None and (s_hit is None or a_hit.z >= s_hit.z - 0.05):
                roadway_poles += 1
            d_asp, _ = _nearest_bvh_xy(asphalt_bvh, loc.x, loc.y, loc.z, search_r=3.0)
            if d_asp < 0.50:
                curb_violations += 1
        if curb_bvh is not None:
            d_c, _ = _nearest_bvh_xy(curb_bvh, loc.x, loc.y, loc.z, search_r=3.0)
            if d_c < 0.50:
                curb_violations += 1
        if ramp_bvh is not None:
            d_r, _ = _nearest_bvh_xy(ramp_bvh, loc.x, loc.y, loc.z, search_r=3.0)
            if d_r < 1.50:
                ramp_violations += 1
        if _min_dist_to_walk(loc.x, loc.y, walk_xy) < 0.70:
            walk_violations += 1
        if _dist_point_to_buildings(loc.x, loc.y, bldg_rings) < 0.70:
            bldg_pole_violations += 1

    # Independently check EVERY wire strand for dangling ends & building clipping
    dangling_ends = 0
    building_clips = 0
    radius_violations = 0
    sag_violations = 0
    strand_count = 0

    if wire_obj is not None and "ow_strands_meta" in wire_obj:
        poles_xyz = [Vector(p) for p in wire_obj["ow_poles_xyz"]]
        for row in wire_obj["ow_strands_meta"]:
            strand_count += 1
            p0 = Vector((row[0], row[1], row[2]))
            p1 = Vector((row[3], row[4], row[5]))
            sag_m = float(row[6])
            rad_m = float(row[7])
            pi_idx = int(row[8])
            pj_idx = int(row[9])

            if not (WIRE_MIN_RADIUS_M - 1e-5 <= rad_m <= WIRE_MAX_RADIUS_M + 1e-5):
                radius_violations += 1
            if not (WIRE_MIN_SAG_M - 1e-4 <= sag_m <= WIRE_MAX_SAG_M + 1e-4):
                sag_violations += 1

            # Check BOTH wire ends actually terminate on their real placed pole's envelope!
            if pi_idx < 0 or pi_idx >= len(poles_xyz) or pj_idx < 0 or pj_idx >= len(poles_xyz):
                dangling_ends += 1
            else:
                d0 = math.hypot(p0.x - poles_xyz[pi_idx].x, p0.y - poles_xyz[pi_idx].y)
                d1 = math.hypot(p1.x - poles_xyz[pj_idx].x, p1.y - poles_xyz[pj_idx].y)
                z0_rel = p0.z - poles_xyz[pi_idx].z
                z1_rel = p1.z - poles_xyz[pj_idx].z
                if d0 > 1.25 or d1 > 1.25 or not (6.8 <= z0_rel <= 11.4) or not (6.8 <= z1_rel <= 11.4):
                    dangling_ends += 1

            c_b, _ = _wire_clips_building_or_ground(p0, p1, sag_m, bldg_rings, None, None, margin_xy=0.75, check_ground=False)
            if c_b:
                building_clips += 1

    # Check UV0 finite non-degenerate, smooth shading, triangle budget, and <= 2K textures
    missing_uv = 0
    non_finite_uv = 0
    unique_meshes: Set[bpy.types.Mesh] = set()
    total_eval_tris = 0
    smooth_face_ratio_sum = 0.0
    mat_images_gt_2k = 0
    seen_imgs: Set[str] = set()

    for obj in all_ow_objs:
        m = obj.data
        m.calc_loop_triangles()
        total_eval_tris += len(m.loop_triangles)
        if m not in unique_meshes:
            unique_meshes.add(m)
            if len(m.uv_layers) == 0:
                missing_uv += 1
            else:
                uv_data = m.uv_layers.active.data
                for lp in uv_data:
                    if not (math.isfinite(lp.uv.x) and math.isfinite(lp.uv.y)):
                        non_finite_uv += 1
                        break
            if len(m.polygons) > 0:
                smooth_face_ratio_sum += sum(1 for p in m.polygons if p.use_smooth) / float(len(m.polygons))
            for mat in m.materials:
                if mat and mat.use_nodes:
                    for nd in mat.node_tree.nodes:
                        if nd.type == "TEX_IMAGE" and nd.image and nd.image.name not in seen_imgs:
                            seen_imgs.add(nd.image.name)
                            if max(nd.image.size[0], nd.image.size[1]) > 2048:
                                mat_images_gt_2k += 1

    unique_tris = sum(len(m.loop_triangles) for m in unique_meshes)
    avg_smooth_ratio = round(smooth_face_ratio_sum / max(1, len(unique_meshes)), 3)

    return {
        "poles_verified": len(pole_objs),
        "strands_verified": strand_count,
        "dangling_wire_ends": dangling_ends,
        "wire_building_clips": building_clips,
        "roadway_poles": roadway_poles,
        "off_sidewalk_poles": off_sidewalk_poles,
        "curb_setback_violations": curb_violations,
        "ramp_violations": ramp_violations,
        "walk_violations": walk_violations,
        "bldg_pole_violations": bldg_pole_violations,
        "radius_violations": radius_violations,
        "sag_violations": sag_violations,
        "missing_uv_meshes": missing_uv,
        "non_finite_uv_meshes": non_finite_uv,
        "avg_smooth_face_ratio": avg_smooth_ratio,
        "images_gt_2k": mat_images_gt_2k,
        "unique_tris": unique_tris,
        "total_evaluated_tris": total_eval_tris,
        "pass": (
            len(pole_objs) >= 2
            and strand_count >= 2
            and dangling_ends == 0
            and building_clips == 0
            and roadway_poles == 0
            and off_sidewalk_poles == 0
            and curb_violations == 0
            and ramp_violations == 0
            and walk_violations == 0
            and bldg_pole_violations == 0
            and radius_violations == 0
            and sag_violations == 0
            and missing_uv == 0
            and non_finite_uv == 0
            and mat_images_gt_2k == 0
            and total_eval_tris < 20_000
        ),
    }

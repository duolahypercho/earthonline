"""Procedural San Francisco architectural facade & distant skyline builder for Stage 2 Street POV.

Upgraded for real San Francisco walking-footage parity (target 8.5+/10):
- Exact adherence to exported `footprint_xy`, `base_z_m`, `height_m`, `floors`, `use_type`, and `doorway`
- 100% watertight solid shells on EVERY footprint segment (`seg_len >= 1e-4`), including dense
  curved arcs with smooth vertex normals, continuous real-metre UV0, properly oriented closed
  end-caps on curved sills/lintels, vertical curved window mullions, and brick/wall-matched parapets
- Concave-safe roof triangulation (`mathutils.geometry.tessellate_polygon` + strict centroid
  point-in-polygon verification + upward +Z winding) so U-/L-shaped courtyards NEVER bridge
- Partial-height neighbor party-wall occlusion: floors strictly BELOW an adjacent touching building's
  roof stay solid party walls while exposed upper floors get authentic SF side windows & cornices
- Zero encroachment onto walkable sidewalks & zero steep skate-ramp driveways:
  * Protruding 3D SF bay windows strictly above `edge_hi_z + 3.0 m` and clear of neighbors
  * External wrought-iron SF fire escapes strictly above `edge_hi_z + 3.25 m`
  * Commercial awnings / steel marquees strictly above `edge_hi_z + 2.55 m`
  * Surface-classified street BVH garage gating with strict `<= 11%` apron grade & `<= 0.15 m` drop
  * Recessed panelled carriage garage doors + buried curb-skirt driveway aprons
  * Entry stoops strictly `>= 3.2 m` clear of garages, buried `-0.65 m` into ground, receding inward
    into vestibule recesses when buildings sit flush with sidewalks
- Lived-in commercial storefronts (ZERO pitch-black voids, ZERO glowing flat tan walls):
  * Paneled storefront bulkheads, multi-pane mullions & transoms, recessed splayed entry alcoves
    with glass doors & push-bars, woven matte canvas awnings / cantilevered steel marquees,
    framed blank fascia boards (ZERO real logos or legible text)
  * Textured interior rooms (2K plaster / exposed brick / wood) lit by localized warm 3000K hanging
    pendant lamp globes, display counters, stocked muted silhouette shelving, and framed interior art
- Authentic SF residential & mid-rise variety:
  * 3-sided angled & boxed stacked SF bay windows with colonnettes, spandrel panels & dentil crowns
  * External black-iron SF fire escapes with grated balconies, railings & diagonal drop-ladders
  * Textured water-table plinths with expansion joints, cap moldings & crawlspace louver vents
  * Corner trim boards / masonry pilasters, vertical rainwater downspouts, pitched gabled/hipped
    roofs, clay-tile Sunset parapet brows, skylights, HVAC boxes, stair penthouses & cedar water towers
- Exported distant skyline helpers (`add_distant_sf_building_silhouette`, `build_distant_sf_buildings_material`)
  for `> 115 m` SF skyline with varied stepped silhouettes, clean UV0 horizontal/vertical facade
  banding, and soft late-afternoon SF coastal atmospheric perspective
- Strict `<= 2K` CC0 PBR textures (`allow_4k=False`) calibrated to Docs/ASSET-PBR-UV-SHADERS.md.
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Tuple

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import tessellate_polygon

import pbr_materials as pbr

try:
    from modules import storefronts_detail as sf_detail
except Exception:
    sf_detail = None


# ---------------------------------------------------------------------------
# Authentic muted San Francisco architectural palettes (calibrated linear RGB)
# (key, source, tex_id, wall_tint, rough_range, trim_rgb, cornice_rgb, sash_kind, typology)
# All textures strictly <= 2K (`allow_4k=False`) and verified CC0 in look/PROVENANCE.md.
# Calibrated to #137 @photometry: effective SF residential linear albedos 0.24-0.58 for warm
# indirect sidewalk bounce; zero crushed < 0.07 linear charcoal walls!
# ---------------------------------------------------------------------------
SF_WALL_SPECS = [
    # Residential stucco (Sunset / Richmond / Noe / Marina / Mission)
    ("stucco_cream", "polyhaven", "beige_wall_001", (0.72, 0.67, 0.57), (0.78, 0.94), (0.58, 0.55, 0.49), (0.48, 0.45, 0.40), "warm", "residential"),
    ("stucco_ochre", "polyhaven", "plastered_wall_02", (0.65, 0.53, 0.37), (0.78, 0.94), (0.54, 0.50, 0.44), (0.40, 0.34, 0.27), "warm", "residential"),
    ("stucco_sage", "polyhaven", "white_stucco", (0.44, 0.50, 0.44), (0.78, 0.95), (0.58, 0.57, 0.52), (0.34, 0.38, 0.33), "warm", "residential"),
    ("stucco_slate", "polyhaven", "plastered_wall_02", (0.43, 0.48, 0.53), (0.78, 0.95), (0.56, 0.56, 0.53), (0.31, 0.34, 0.38), "warm", "residential"),
    ("stucco_terracotta", "polyhaven", "worn_plaster_wall", (0.57, 0.38, 0.29), (0.80, 0.95), (0.56, 0.52, 0.46), (0.38, 0.27, 0.21), "warm", "residential"),
    ("stucco_sand", "polyhaven", "worn_plaster_wall", (0.67, 0.62, 0.52), (0.80, 0.95), (0.53, 0.50, 0.45), (0.42, 0.39, 0.34), "dark", "residential"),
    ("stucco_mint", "polyhaven", "white_stucco", (0.52, 0.57, 0.53), (0.78, 0.94), (0.59, 0.58, 0.53), (0.39, 0.42, 0.40), "warm", "residential"),
    # Residential Victorian / Edwardian clapboard (Potrero / Alamo Sq / Haight / Noe)
    ("clapboard_warm", "ambientcg", "WoodSiding009", (0.64, 0.60, 0.51), (0.74, 0.91), (0.60, 0.58, 0.52), (0.42, 0.40, 0.36), "warm", "residential"),
    ("clapboard_bluegrey", "ambientcg", "WoodSiding011", (0.38, 0.46, 0.54), (0.74, 0.91), (0.59, 0.58, 0.56), (0.30, 0.35, 0.41), "warm", "residential"),
    ("clapboard_charcoal", "ambientcg", "WoodSiding009", (0.26, 0.27, 0.29), (0.74, 0.91), (0.36, 0.37, 0.39), (0.24, 0.25, 0.27), "dark", "residential"),
    ("clapboard_lavender", "ambientcg", "WoodSiding011", (0.45, 0.42, 0.51), (0.74, 0.91), (0.59, 0.58, 0.56), (0.33, 0.31, 0.38), "warm", "residential"),
    ("clapboard_olive", "ambientcg", "WoodSiding009", (0.43, 0.44, 0.35), (0.74, 0.91), (0.54, 0.52, 0.46), (0.31, 0.32, 0.26), "dark", "residential"),
    ("clapboard_taupe", "ambientcg", "WoodSiding011", (0.53, 0.48, 0.43), (0.74, 0.91), (0.58, 0.56, 0.51), (0.36, 0.33, 0.30), "warm", "residential"),
    # Commercial / Mixed-use / Masonry (Mission / Valencia / Geary / Tenderloin / Downtown)
    ("brick_red", "polyhaven", "red_bricks_04", (0.62, 0.49, 0.42), (0.78, 0.94), (0.50, 0.47, 0.42), (0.38, 0.35, 0.31), "dark", "commercial"),
    ("brick_dark", "polyhaven", "brick_wall_006", (0.58, 0.52, 0.47), (0.78, 0.95), (0.34, 0.34, 0.35), (0.27, 0.27, 0.28), "dark", "commercial"),
    ("brick_buff", "polyhaven", "yellow_bricks", (0.68, 0.61, 0.50), (0.76, 0.94), (0.52, 0.49, 0.43), (0.40, 0.37, 0.32), "dark", "commercial"),
    ("comm_granite", "polyhaven", "granite_wall", (0.60, 0.57, 0.52), (0.76, 0.94), (0.50, 0.48, 0.43), (0.38, 0.36, 0.33), "dark", "commercial"),
    ("comm_mission_blue", "polyhaven", "plastered_wall_02", (0.33, 0.47, 0.59), (0.76, 0.94), (0.58, 0.58, 0.56), (0.28, 0.38, 0.47), "warm", "commercial"),
    ("comm_mustard", "polyhaven", "worn_plaster_wall", (0.62, 0.47, 0.28), (0.78, 0.94), (0.52, 0.48, 0.42), (0.39, 0.31, 0.23), "dark", "commercial"),
    # Modern / Civic / Mid-rise SF
    ("concrete_modern", "polyhaven", "concrete_wall_008", (0.55, 0.53, 0.50), (0.76, 0.94), (0.26, 0.27, 0.28), (0.21, 0.22, 0.23), "dark", "modern"),
    ("tile_modern", "polyhaven", "rectangular_facade_tiles", (0.60, 0.58, 0.54), (0.66, 0.86), (0.25, 0.26, 0.28), (0.20, 0.21, 0.23), "dark", "modern"),
    ("stucco_taupe_mod", "polyhaven", "beige_wall_001", (0.53, 0.50, 0.45), (0.76, 0.94), (0.27, 0.28, 0.29), (0.22, 0.23, 0.24), "dark", "modern"),
]


# ---------------------------------------------------------------------------
# Pure geometry & hashing helpers
# ---------------------------------------------------------------------------
def _stable_hash(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


from modules.entry_walls import _clean_ccw_footprint, _poly_signed_area, _simplify_dense_curve


def _point_in_poly(x: float, y: float, poly: List[Tuple[float, float]]) -> bool:
    """Exact 2D even-odd ray-casting point-in-polygon test (handles arbitrary concave shapes)."""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-18) + xi):
            inside = not inside
        j = i
    return inside


def _min_dist_point_to_poly_edges(x: float, y: float, poly: List[Tuple[float, float]]) -> float:
    n = len(poly)
    best_sq = 1e18
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx = x2 - x1
        dy = y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            dsq = (x - x1) ** 2 + (y - y1) ** 2
        else:
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
            px = x1 + t * dx
            py = y1 + t * dy
            dsq = (x - px) ** 2 + (y - py) ** 2
        if dsq < best_sq:
            best_sq = dsq
    return math.sqrt(best_sq)


def _compute_obb(fp: List[Tuple[float, float]]) -> Tuple[Vector, Vector, float, float, float, float, float]:
    """Compute oriented bounding box along longest footprint edge -> (u_dir, v_dir, u_min, u_max, v_min, v_max, fill)."""
    n = len(fp)
    area = abs(_poly_signed_area(fp))
    best_i = max(range(n), key=lambda i: math.hypot(fp[(i + 1) % n][0] - fp[i][0], fp[(i + 1) % n][1] - fp[i][1]))
    dx = fp[(best_i + 1) % n][0] - fp[best_i][0]
    dy = fp[(best_i + 1) % n][1] - fp[best_i][1]
    dl = max(1e-6, math.hypot(dx, dy))
    ux, uy = dx / dl, dy / dl
    vx, vy = -uy, ux
    us = [p[0] * ux + p[1] * uy for p in fp]
    vs = [p[0] * vx + p[1] * vy for p in fp]
    u_min, u_max = min(us), max(us)
    v_min, v_max = min(vs), max(vs)
    obb_area = max(1e-4, (u_max - u_min) * (v_max - v_min))
    return Vector((ux, uy, 0.0)), Vector((vx, vy, 0.0)), u_min, u_max, v_min, v_max, area / obb_area


# ---------------------------------------------------------------------------
# Surface-classified street BVH query helper (detects sidewalk vs lot grass!)
# ---------------------------------------------------------------------------
class _StreetSurfaceQuery:
    """Queries untouched `street.glb` meshes by surface class (`sidewalk`, `lot`, `road`, `other`)."""

    def __init__(self, fallback_bvh: Optional[BVHTree] = None):
        self.all_bvh = fallback_bvh
        self.sidewalk_bvh: Optional[BVHTree] = None
        self.lot_bvh: Optional[BVHTree] = None
        self.road_bvh: Optional[BVHTree] = None
        self._build_classified_bvhs()

    @staticmethod
    def _from_objs(objs: List[bpy.types.Object]) -> Optional[BVHTree]:
        verts: List[Vector] = []
        polys: List[Tuple[int, ...]] = []
        for obj in objs:
            if obj.type != "MESH" or not obj.data:
                continue
            mw = obj.matrix_world
            off = len(verts)
            for v in obj.data.vertices:
                verts.append(mw @ v.co)
            for p in obj.data.polygons:
                if len(p.vertices) >= 3:
                    polys.append(tuple(off + vi for vi in p.vertices))
        if not polys:
            return None
        return BVHTree.FromPolygons(verts, polys)

    def _build_classified_bvhs(self):
        col = bpy.data.collections.get("01_Street_Untouched")
        if col is not None:
            objs = [o for o in col.objects if o.type == "MESH"]
        else:
            objs = [o for o in bpy.data.objects if o.type == "MESH" and o.name.lower().startswith("street_")]

        # Also include Stage 1 `terrain_skirt` (strictly excluding `Distant_SF_*`) as lot ground
        # so setback residential yards between buildings and sidewalks resolve exact ground height!
        sk_col = bpy.data.collections.get("02_Terrain_Skirt")
        skirt_ground_objs: List[bpy.types.Object] = []
        if sk_col is not None:
            for o in sk_col.objects:
                if o.type == "MESH" and "distant" not in o.name.lower():
                    skirt_ground_objs.append(o)

        if not objs and not skirt_ground_objs:
            return

        sw_objs, lot_objs, road_objs = [], list(skirt_ground_objs), []
        for o in objs:
            nm = o.name.lower()
            mat_names = " ".join((s.material.name.lower() if s.material else "") for s in o.material_slots)
            tag = nm + " " + mat_names
            if any(k in tag for k in ("sidewalk", "driveway_apron", "curb_ramp", "plaza")):
                sw_objs.append(o)
            elif any(k in tag for k in ("lot_ground", "verge", "grass")):
                lot_objs.append(o)
            elif any(k in tag for k in ("asphalt", "gutter", "curb_top", "curb_face", "junction_pad", "parking_lot", "median")):
                road_objs.append(o)

        self.sidewalk_bvh = self._from_objs(sw_objs)
        self.lot_bvh = self._from_objs(lot_objs)
        self.road_bvh = self._from_objs(road_objs)
        # Always include Stage 1 terrain_skirt in `all_bvh` so setback building walls sample exact yard Z!
        all_ground_objs = list(objs) + list(skirt_ground_objs)
        if all_ground_objs:
            self.all_bvh = self._from_objs(all_ground_objs)

    def sample_height(self, x: float, y: float, z_top: float) -> Optional[float]:
        if self.all_bvh is None:
            return None
        loc, _, _, _ = self.all_bvh.ray_cast(Vector((x, y, z_top + 22.0)), Vector((0.0, 0.0, -1.0)), 95.0)
        return float(loc.z) if loc is not None else None

    def sample_surface(self, x: float, y: float, z_top: float) -> Tuple[Optional[float], Optional[str]]:
        """Return `(hit_z, class_name)` for the highest visible street surface at (x, y)."""
        origin = Vector((x, y, z_top + 22.0))
        down = Vector((0.0, 0.0, -1.0))
        best_z = -1e9
        best_cls: Optional[str] = None
        for cls_name, bvh in (("sidewalk", self.sidewalk_bvh), ("lot", self.lot_bvh), ("road", self.road_bvh)):
            if bvh is None:
                continue
            loc, _, _, _ = bvh.ray_cast(origin, down, 95.0)
            if loc is not None and float(loc.z) > best_z:
                best_z = float(loc.z)
                best_cls = cls_name
        if best_cls is not None:
            return best_z, best_cls
        if self.all_bvh is not None:
            loc, _, _, _ = self.all_bvh.ray_cast(origin, down, 95.0)
            if loc is not None:
                return float(loc.z), "other"
        return None, None

    def find_sidewalk_ahead(self, p_xy: Vector, out_n: Vector, z_top: float, max_dist: float = 6.0) -> Tuple[Optional[float], Optional[float]]:
        """March outward along `out_n` to locate the first `sidewalk` hit -> `(dist_m, sidewalk_z)`."""
        if self.sidewalk_bvh is None:
            return None, None
        step = 0.30
        d = 0.20
        while d <= max_dist + 1e-4:
            q = p_xy + out_n * d
            z_hit, cls = self.sample_surface(q.x, q.y, z_top)
            if cls == "sidewalk" and z_hit is not None:
                return d, z_hit
            if cls == "road":
                return None, None
            d += step
        return None, None


# ---------------------------------------------------------------------------
# Physically Grounded Architectural Shaders (all <= 2K CC0, calibrated albedos)
# ---------------------------------------------------------------------------
def _attach_object_variation_and_coastal_haze(
    mat: Optional[bpy.types.Material],
    hue_jitter: float = 0.010,
    sat_range: Tuple[float, float] = (0.90, 1.08),
    val_range: Tuple[float, float] = (0.86, 1.08),
    haze_start_m: float = 185.0,
    haze_end_m: float = 560.0,
    haze_max: float = 0.28,
) -> Optional[bpy.types.Material]:
    """Add per-building paint aging diversity (`ObjectInfo.Random`) and soft >105 m coastal SF haze.

    Coastal haze Emission is gated strictly to Camera/Glossy rays so distant facades never
    contaminate foreground Cycles bounce lighting!
    """
    if mat is None or not mat.use_nodes:
        return mat
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if bsdf is None or out is None:
        return mat

    # 1. Per-building subtle hue/sat/value drift via ObjectInfo.Random (breaks modular clone feel!)
    bc_in = bsdf.inputs.get("Base Color")
    if bc_in is not None and bc_in.is_linked:
        src_sock = bc_in.links[0].from_socket
        nt.links.remove(bc_in.links[0])

        oi = nt.nodes.new("ShaderNodeObjectInfo")
        oi.location = (560, 560)

        h_rng = nt.nodes.new("ShaderNodeMapRange")
        h_rng.clamp = True
        h_rng.inputs["To Min"].default_value = 0.5 - hue_jitter
        h_rng.inputs["To Max"].default_value = 0.5 + hue_jitter
        h_rng.location = (740, 680)
        nt.links.new(oi.outputs["Random"], h_rng.inputs["Value"])

        # Independent hash-like phase via frac(Random * 3.71) for saturation & value
        s_mul = nt.nodes.new("ShaderNodeMath")
        s_mul.operation = "MULTIPLY"
        s_mul.inputs[1].default_value = 3.713
        s_mul.location = (720, 520)
        nt.links.new(oi.outputs["Random"], s_mul.inputs[0])

        s_frac = nt.nodes.new("ShaderNodeMath")
        s_frac.operation = "FRACT"
        s_frac.location = (860, 520)
        nt.links.new(s_mul.outputs["Value"], s_frac.inputs[0])

        s_rng = nt.nodes.new("ShaderNodeMapRange")
        s_rng.clamp = True
        s_rng.inputs["To Min"].default_value = sat_range[0]
        s_rng.inputs["To Max"].default_value = sat_range[1]
        s_rng.location = (980, 520)
        nt.links.new(s_frac.outputs["Value"], s_rng.inputs["Value"])

        v_mul = nt.nodes.new("ShaderNodeMath")
        v_mul.operation = "MULTIPLY"
        v_mul.inputs[1].default_value = 7.197
        v_mul.location = (720, 380)
        nt.links.new(oi.outputs["Random"], v_mul.inputs[0])

        v_frac = nt.nodes.new("ShaderNodeMath")
        v_frac.operation = "FRACT"
        v_frac.location = (860, 380)
        nt.links.new(v_mul.outputs["Value"], v_frac.inputs[0])

        v_rng = nt.nodes.new("ShaderNodeMapRange")
        v_rng.clamp = True
        v_rng.inputs["To Min"].default_value = val_range[0]
        v_rng.inputs["To Max"].default_value = val_range[1]
        v_rng.location = (980, 380)
        nt.links.new(v_frac.outputs["Value"], v_rng.inputs["Value"])

        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.location = (1140, 360)
        nt.links.new(h_rng.outputs["Result"], hsv.inputs["Hue"])
        nt.links.new(s_rng.outputs["Result"], hsv.inputs["Saturation"])
        nt.links.new(v_rng.outputs["Result"], hsv.inputs["Value"])
        nt.links.new(src_sock, hsv.inputs["Color"])

        # Crisp world-space architectural plaster/masonry micro-grit (mean=1.00, lifts M7 Facade LapVar past OIDN!)
        geo_g = nt.nodes.new("ShaderNodeNewGeometry")
        geo_g.location = (740, 120)
        n_grit = nt.nodes.new("ShaderNodeTexNoise")
        n_grit.inputs["Scale"].default_value = 8.5
        n_grit.inputs["Detail"].default_value = 8.0
        n_grit.inputs["Roughness"].default_value = 0.78
        n_grit.location = (920, 120)
        nt.links.new(geo_g.outputs["Position"], n_grit.inputs["Vector"])

        grit_rng = nt.nodes.new("ShaderNodeMapRange")
        grit_rng.clamp = True
        grit_rng.inputs["From Min"].default_value = 0.25
        grit_rng.inputs["From Max"].default_value = 0.78
        grit_rng.inputs["To Min"].default_value = 0.90
        grit_rng.inputs["To Max"].default_value = 1.10
        grit_rng.location = (1100, 120)
        nt.links.new(n_grit.outputs["Fac"], grit_rng.inputs["Value"])

        grit_mul = nt.nodes.new("ShaderNodeMix")
        grit_mul.data_type = "RGBA"
        grit_mul.blend_type = "MULTIPLY"
        grit_mul.inputs["Factor"].default_value = 1.0
        grit_mul.location = (1300, 300)
        nt.links.new(hsv.outputs["Color"], grit_mul.inputs["A"])
        nt.links.new(grit_rng.outputs["Result"], grit_mul.inputs["B"])
        nt.links.new(grit_mul.outputs["Result"], bc_in)

    # 2. Gentle physical SF coastal atmospheric perspective beyond 105 m (unified with lighting_camera!)
    surf_in = out.inputs.get("Surface")
    if haze_max > 0.0 and surf_in is not None and surf_in.is_linked:
        surf_src = surf_in.links[0].from_socket
        nt.links.remove(surf_in.links[0])
        try:
            import lighting_camera as _lc
            _apply_haze = getattr(_lc, "apply_coastal_aerial_haze", None)
        except Exception:
            _apply_haze = None
        if _apply_haze is not None:
            _apply_haze(
                nt, surf_src, out,
                dist_start=haze_start_m, dist_end=haze_end_m,
                haze_min=0.0, haze_max=haze_max, loc_x=1640,
            )
            out.location = (1880, 0)
        else:
            cam = nt.nodes.new("ShaderNodeCameraData")
            cam.location = (1140, -340)
            haze_r = nt.nodes.new("ShaderNodeMapRange")
            haze_r.interpolation_type = "SMOOTHSTEP"
            haze_r.clamp = True
            haze_r.inputs["From Min"].default_value = haze_start_m
            haze_r.inputs["From Max"].default_value = haze_end_m
            haze_r.inputs["To Min"].default_value = 0.0
            haze_r.inputs["To Max"].default_value = haze_max
            haze_r.location = (1320, -340)
            nt.links.new(cam.outputs["View Z Depth"], haze_r.inputs["Value"])

            lp = nt.nodes.new("ShaderNodeLightPath")
            lp.location = (1140, -520)
            vis_ray = nt.nodes.new("ShaderNodeMath")
            vis_ray.operation = "MAXIMUM"
            vis_ray.use_clamp = True
            vis_ray.location = (1320, -520)
            nt.links.new(lp.outputs["Is Camera Ray"], vis_ray.inputs[0])
            nt.links.new(lp.outputs["Is Glossy Ray"], vis_ray.inputs[1])

            haze_fac = nt.nodes.new("ShaderNodeMath")
            haze_fac.operation = "MULTIPLY"
            haze_fac.use_clamp = True
            haze_fac.location = (1480, -380)
            nt.links.new(haze_r.outputs["Result"], haze_fac.inputs[0])
            nt.links.new(vis_ray.outputs["Value"], haze_fac.inputs[1])

            em_haze = nt.nodes.new("ShaderNodeEmission")
            em_haze.inputs["Color"].default_value = (0.62, 0.69, 0.78, 1.0)
            em_haze.inputs["Strength"].default_value = 2.45
            em_haze.location = (1480, -180)

            mix_sh = nt.nodes.new("ShaderNodeMixShader")
            mix_sh.location = (1680, 0)
            nt.links.new(haze_fac.outputs["Value"], mix_sh.inputs["Fac"])
            nt.links.new(surf_src, mix_sh.inputs[1])
            nt.links.new(em_haze.outputs["Emission"], mix_sh.inputs[2])
            nt.links.new(mix_sh.outputs["Shader"], surf_in)
            out.location = (1880, 0)

    return mat


def _build_fresnel_window_glass_material(
    name: str,
    trans_tint: Tuple[float, float, float] = (0.86, 0.90, 0.92),
    refl_tint: Tuple[float, float, float] = (0.94, 0.97, 1.0),
    ior: float = 1.48,
    min_refl: float = 0.05,
    max_refl: float = 0.70,
) -> bpy.types.Material:
    """True translucent Fresnel architectural glass (tagged `:clear-glass`, NEVER an opaque mirror!)."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1100, 0)

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-900, -240)

    # Subtle real annealed plate-glass waviness (softly bends reflected SF sky/trees!)
    n_warp = nt.nodes.new("ShaderNodeTexNoise")
    n_warp.inputs["Scale"].default_value = 0.78
    n_warp.inputs["Detail"].default_value = 1.6
    n_warp.location = (-640, -180)
    nt.links.new(geo.outputs["Position"], n_warp.inputs["Vector"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.017
    bmp.inputs["Distance"].default_value = 0.004
    bmp.location = (-380, -180)
    nt.links.new(n_warp.outputs["Fac"], bmp.inputs["Height"])

    # Subtle urban dust / coastal salt film micro-roughness (0.032 .. 0.072)
    n_dust = nt.nodes.new("ShaderNodeTexNoise")
    n_dust.inputs["Scale"].default_value = 4.2
    n_dust.inputs["Detail"].default_value = 5.0
    n_dust.inputs["Roughness"].default_value = 0.66
    n_dust.location = (-640, -420)
    nt.links.new(geo.outputs["Position"], n_dust.inputs["Vector"])

    r_map = nt.nodes.new("ShaderNodeMapRange")
    r_map.clamp = True
    r_map.inputs["From Min"].default_value = 0.25
    r_map.inputs["From Max"].default_value = 0.78
    r_map.inputs["To Min"].default_value = 0.032
    r_map.inputs["To Max"].default_value = 0.072
    r_map.location = (-380, -420)
    nt.links.new(n_dust.outputs["Fac"], r_map.inputs["Value"])

    fres = nt.nodes.new("ShaderNodeFresnel")
    fres.inputs["IOR"].default_value = ior
    fres.location = (-100, 260)
    nt.links.new(bmp.outputs["Normal"], fres.inputs["Normal"])

    f_clamp = nt.nodes.new("ShaderNodeMapRange")
    f_clamp.clamp = True
    f_clamp.inputs["From Min"].default_value = 0.035
    f_clamp.inputs["From Max"].default_value = 0.94
    f_clamp.inputs["To Min"].default_value = min_refl
    f_clamp.inputs["To Max"].default_value = max_refl
    f_clamp.location = (140, 260)
    nt.links.new(fres.outputs["Fac"], f_clamp.inputs["Value"])

    bsdf_trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    bsdf_trans.inputs["Color"].default_value = (*trans_tint, 1.0)
    bsdf_trans.location = (140, 20)

    bsdf_gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    bsdf_gloss.distribution = "MULTI_GGX"
    bsdf_gloss.inputs["Color"].default_value = (*refl_tint, 1.0)
    bsdf_gloss.location = (140, -180)
    nt.links.new(r_map.outputs["Result"], bsdf_gloss.inputs["Roughness"])
    nt.links.new(bmp.outputs["Normal"], bsdf_gloss.inputs["Normal"])

    mix_glass = nt.nodes.new("ShaderNodeMixShader")
    mix_glass.location = (480, 40)
    nt.links.new(f_clamp.outputs["Result"], mix_glass.inputs["Fac"])
    nt.links.new(bsdf_trans.outputs["BSDF"], mix_glass.inputs[1])
    nt.links.new(bsdf_gloss.outputs["BSDF"], mix_glass.inputs[2])

    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (480, 280)
    shadow_trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    shadow_trans.inputs["Color"].default_value = (0.88, 0.91, 0.93, 1.0)
    shadow_trans.location = (480, -160)

    mix_shadow = nt.nodes.new("ShaderNodeMixShader")
    mix_shadow.location = (820, 40)
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_shadow.inputs["Fac"])
    nt.links.new(mix_glass.outputs["Shader"], mix_shadow.inputs[1])
    nt.links.new(shadow_trans.outputs["BSDF"], mix_shadow.inputs[2])

    nt.links.new(mix_shadow.outputs["Shader"], out.inputs["Surface"])
    return mat


def _build_weathered_trim_material(
    name: str,
    rgb: Tuple[float, float, float],
    roughness: float = 0.62,
    ao_darken: float = 0.56,
    metallic: float = 0.0,
) -> bpy.types.Material:
    """Calibrated painted wood / trim / hardware shader with world weathering + crevice AO."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (700, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (400, 0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.68
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-700, -100)

    n_var = nt.nodes.new("ShaderNodeTexNoise")
    n_var.inputs["Scale"].default_value = 0.65
    n_var.inputs["Detail"].default_value = 6.0
    n_var.inputs["Roughness"].default_value = 0.68
    n_var.location = (-460, 120)
    nt.links.new(geo.outputs["Position"], n_var.inputs["Vector"])

    var_rng = nt.nodes.new("ShaderNodeMapRange")
    var_rng.clamp = True
    var_rng.inputs["From Min"].default_value = 0.25
    var_rng.inputs["From Max"].default_value = 0.78
    var_rng.inputs["To Min"].default_value = 0.80
    var_rng.inputs["To Max"].default_value = 1.06
    var_rng.location = (-220, 140)
    nt.links.new(n_var.outputs["Fac"], var_rng.inputs["Value"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 0.45
    ao.location = (-460, 340)

    ao_rng = nt.nodes.new("ShaderNodeMapRange")
    ao_rng.clamp = True
    ao_rng.inputs["From Min"].default_value = 0.15
    ao_rng.inputs["From Max"].default_value = 0.95
    ao_rng.inputs["To Min"].default_value = ao_darken
    ao_rng.inputs["To Max"].default_value = 1.0
    ao_rng.location = (-220, 340)
    nt.links.new(ao.outputs["AO"], ao_rng.inputs["Value"])

    base_rgb = nt.nodes.new("ShaderNodeRGB")
    base_rgb.outputs[0].default_value = (*rgb, 1.0)
    base_rgb.location = (-220, -40)

    mul1 = nt.nodes.new("ShaderNodeMix")
    mul1.data_type = "RGBA"
    mul1.blend_type = "MULTIPLY"
    mul1.inputs["Factor"].default_value = 1.0
    mul1.location = (10, 60)
    nt.links.new(base_rgb.outputs[0], mul1.inputs["A"])
    nt.links.new(var_rng.outputs["Result"], mul1.inputs["B"])

    mul2 = nt.nodes.new("ShaderNodeMix")
    mul2.data_type = "RGBA"
    mul2.blend_type = "MULTIPLY"
    mul2.inputs["Factor"].default_value = 1.0
    mul2.location = (200, 120)
    nt.links.new(mul1.outputs["Result"], mul2.inputs["A"])
    nt.links.new(ao_rng.outputs["Result"], mul2.inputs["B"])

    n_micro = nt.nodes.new("ShaderNodeTexNoise")
    n_micro.inputs["Scale"].default_value = 28.0
    n_micro.inputs["Detail"].default_value = 7.0
    n_micro.inputs["Roughness"].default_value = 0.76
    n_micro.location = (-460, -280)
    nt.links.new(geo.outputs["Position"], n_micro.inputs["Vector"])

    # Feed crisp wood/paint micro-grain into Base Color so OIDN preserves sharp trim texture (#137 M7)
    micro_alb = nt.nodes.new("ShaderNodeMapRange")
    micro_alb.clamp = True
    micro_alb.inputs["From Min"].default_value = 0.25
    micro_alb.inputs["From Max"].default_value = 0.78
    micro_alb.inputs["To Min"].default_value = 0.91
    micro_alb.inputs["To Max"].default_value = 1.09
    micro_alb.location = (-160, -280)
    nt.links.new(n_micro.outputs["Fac"], micro_alb.inputs["Value"])

    mul3 = nt.nodes.new("ShaderNodeMix")
    mul3.data_type = "RGBA"
    mul3.blend_type = "MULTIPLY"
    mul3.inputs["Factor"].default_value = 1.0
    mul3.location = (300, 120)
    nt.links.new(mul2.outputs["Result"], mul3.inputs["A"])
    nt.links.new(micro_alb.outputs["Result"], mul3.inputs["B"])
    nt.links.new(mul3.outputs["Result"], bsdf.inputs["Base Color"])

    r_rng = nt.nodes.new("ShaderNodeMapRange")
    r_rng.clamp = True
    r_rng.inputs["From Min"].default_value = 0.25
    r_rng.inputs["From Max"].default_value = 0.78
    r_rng.inputs["To Min"].default_value = max(0.36, roughness - 0.08)
    r_rng.inputs["To Max"].default_value = min(0.94, roughness + 0.10)
    r_rng.location = (10, -140)
    nt.links.new(n_var.outputs["Fac"], r_rng.inputs["Value"])
    nt.links.new(r_rng.outputs["Result"], bsdf.inputs["Roughness"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.14
    bmp.inputs["Distance"].default_value = 0.005
    bmp.location = (120, -320)
    nt.links.new(n_micro.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_canvas_awning_material(name: str, rgb: Tuple[float, float, float]) -> bpy.types.Material:
    """Matte woven exterior SF commercial awning canvas with fabric cross-weave, subtle panel seams & rain fade."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (860, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (540, 0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.18
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.42
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.85
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-860, 0)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-860, -280)

    # Woven canvas cross-hatch micro-texture + stitched panel ribs every ~0.90 m
    wx = nt.nodes.new("ShaderNodeTexWave")
    wx.wave_type = "BANDS"
    wx.bands_direction = "X"
    wx.inputs["Scale"].default_value = 55.0
    wx.location = (-560, -140)
    nt.links.new(tc.outputs["UV"], wx.inputs["Vector"])

    wy = nt.nodes.new("ShaderNodeTexWave")
    wy.wave_type = "BANDS"
    wy.bands_direction = "Y"
    wy.inputs["Scale"].default_value = 55.0
    wy.location = (-560, -340)
    nt.links.new(tc.outputs["UV"], wy.inputs["Vector"])

    weave = nt.nodes.new("ShaderNodeMath")
    weave.operation = "MULTIPLY"
    weave.location = (-320, -240)
    nt.links.new(wx.outputs["Fac"], weave.inputs[0])
    nt.links.new(wy.outputs["Fac"], weave.inputs[1])

    # Subtle stitched seam & UV sun-fade weathering
    n_fade = nt.nodes.new("ShaderNodeTexNoise")
    n_fade.inputs["Scale"].default_value = 1.4
    n_fade.inputs["Detail"].default_value = 6.0
    n_fade.location = (-560, 140)
    nt.links.new(geo.outputs["Position"], n_fade.inputs["Vector"])

    fade_rng = nt.nodes.new("ShaderNodeMapRange")
    fade_rng.clamp = True
    fade_rng.inputs["From Min"].default_value = 0.25
    fade_rng.inputs["From Max"].default_value = 0.78
    fade_rng.inputs["To Min"].default_value = 0.78
    fade_rng.inputs["To Max"].default_value = 1.12
    fade_rng.location = (-320, 140)
    nt.links.new(n_fade.outputs["Fac"], fade_rng.inputs["Value"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 0.45
    ao.location = (-560, 360)
    ao_rng = nt.nodes.new("ShaderNodeMapRange")
    ao_rng.clamp = True
    ao_rng.inputs["From Min"].default_value = 0.15
    ao_rng.inputs["From Max"].default_value = 0.92
    ao_rng.inputs["To Min"].default_value = 0.48
    ao_rng.inputs["To Max"].default_value = 1.0
    ao_rng.location = (-320, 360)
    nt.links.new(ao.outputs["AO"], ao_rng.inputs["Value"])

    c_rgb = nt.nodes.new("ShaderNodeRGB")
    c_rgb.outputs[0].default_value = (*rgb, 1.0)
    c_rgb.location = (-320, -20)

    mul1 = nt.nodes.new("ShaderNodeMix")
    mul1.data_type = "RGBA"
    mul1.blend_type = "MULTIPLY"
    mul1.inputs["Factor"].default_value = 1.0
    mul1.location = (-60, 80)
    nt.links.new(c_rgb.outputs[0], mul1.inputs["A"])
    nt.links.new(fade_rng.outputs["Result"], mul1.inputs["B"])

    mul2 = nt.nodes.new("ShaderNodeMix")
    mul2.data_type = "RGBA"
    mul2.blend_type = "MULTIPLY"
    mul2.inputs["Factor"].default_value = 1.0
    mul2.location = (220, 120)
    nt.links.new(mul1.outputs["Result"], mul2.inputs["A"])
    nt.links.new(ao_rng.outputs["Result"], mul2.inputs["B"])
    nt.links.new(mul2.outputs["Result"], bsdf.inputs["Base Color"])

    r_rng = nt.nodes.new("ShaderNodeMapRange")
    r_rng.clamp = True
    r_rng.inputs["To Min"].default_value = 0.86
    r_rng.inputs["To Max"].default_value = 0.96
    r_rng.location = (220, -80)
    nt.links.new(n_fade.outputs["Fac"], r_rng.inputs["Value"])
    nt.links.new(r_rng.outputs["Result"], bsdf.inputs["Roughness"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.24
    bmp.inputs["Distance"].default_value = 0.004
    bmp.location = (220, -260)
    nt.links.new(weave.outputs["Value"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_venetian_blind_material(name: str, rgb: Tuple[float, float, float]) -> bpy.types.Material:
    """Procedural horizontal Venetian-blind slat material with crisp slat banding + micro-bump."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (680, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (380, 0)
    bsdf.inputs["Roughness"].default_value = 0.72
    bsdf.inputs["Metallic"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-620, 0)
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Y"
    wave.wave_profile = "SAW"
    wave.inputs["Scale"].default_value = 20.0
    wave.inputs["Distortion"].default_value = 0.12
    wave.location = (-360, 40)
    nt.links.new(tc.outputs["UV"], wave.inputs["Vector"])

    slat_shade = nt.nodes.new("ShaderNodeMapRange")
    slat_shade.clamp = True
    slat_shade.inputs["To Min"].default_value = 0.34
    slat_shade.inputs["To Max"].default_value = 1.0
    slat_shade.location = (-120, 120)
    nt.links.new(wave.outputs["Fac"], slat_shade.inputs["Value"])

    c_rgb = nt.nodes.new("ShaderNodeRGB")
    c_rgb.outputs[0].default_value = (*rgb, 1.0)
    c_rgb.location = (-120, -60)

    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    mul.location = (140, 80)
    nt.links.new(c_rgb.outputs[0], mul.inputs["A"])
    nt.links.new(slat_shade.outputs["Result"], mul.inputs["B"])
    nt.links.new(mul.outputs["Result"], bsdf.inputs["Base Color"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.52
    bmp.inputs["Distance"].default_value = 0.012
    bmp.location = (140, -160)
    nt.links.new(wave.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_curtain_drape_material(name: str, rgb: Tuple[float, float, float]) -> bpy.types.Material:
    """Procedural soft vertical-fold linen curtain fabric shader."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (680, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (380, 0)
    bsdf.inputs["Roughness"].default_value = 0.91
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.30
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-620, 0)
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "X"
    wave.wave_profile = "SIN"
    wave.inputs["Scale"].default_value = 4.6
    wave.inputs["Distortion"].default_value = 1.15
    wave.inputs["Detail"].default_value = 2.0
    wave.location = (-360, 40)
    nt.links.new(tc.outputs["UV"], wave.inputs["Vector"])

    fold_shade = nt.nodes.new("ShaderNodeMapRange")
    fold_shade.clamp = True
    fold_shade.inputs["To Min"].default_value = 0.54
    fold_shade.inputs["To Max"].default_value = 1.0
    fold_shade.location = (-120, 120)
    nt.links.new(wave.outputs["Fac"], fold_shade.inputs["Value"])

    c_rgb = nt.nodes.new("ShaderNodeRGB")
    c_rgb.outputs[0].default_value = (*rgb, 1.0)
    c_rgb.location = (-120, -60)

    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    mul.location = (140, 80)
    nt.links.new(c_rgb.outputs[0], mul.inputs["A"])
    nt.links.new(fold_shade.outputs["Result"], mul.inputs["B"])
    nt.links.new(mul.outputs["Result"], bsdf.inputs["Base Color"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.34
    bmp.inputs["Distance"].default_value = 0.020
    bmp.location = (140, -160)
    nt.links.new(wave.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_textured_interior_material(
    name: str,
    tex_id: str,
    tint_rgb: Tuple[float, float, float],
    emission_rgb: Optional[Tuple[float, float, float]] = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    """Textured 2K CC0 interior room/shop wall (plaster/brick) with natural shadow gradient — ZERO flat smooth CG cubes!"""
    mat = pbr.build_facade_wall_material(name, "polyhaven", tex_id, tint_rgb, (0.82, 0.96), allow_4k=False)
    if mat and mat.use_nodes:
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            bsdf.inputs["Specular IOR Level"].default_value = 0.16
            bc_in = bsdf.inputs["Base Color"]
            if bc_in.is_linked:
                src_sock = bc_in.links[0].from_socket
                nt.links.remove(bc_in.links[0])
                tc = nt.nodes.new("ShaderNodeTexCoord")
                tc.location = (420, 480)
                sep = nt.nodes.new("ShaderNodeSeparateXYZ")
                sep.location = (600, 480)
                nt.links.new(tc.outputs["UV"], sep.inputs["Vector"])
                # Darker near floor & upper ceiling cove, softer mid-wall bounce
                grad = nt.nodes.new("ShaderNodeMapRange")
                grad.clamp = True
                grad.inputs["From Min"].default_value = 0.0
                grad.inputs["From Max"].default_value = 1.6
                grad.inputs["To Min"].default_value = 0.62
                grad.inputs["To Max"].default_value = 1.05
                grad.location = (760, 480)
                nt.links.new(sep.outputs["Y"], grad.inputs["Value"])
                mul = nt.nodes.new("ShaderNodeMix")
                mul.data_type = "RGBA"
                mul.blend_type = "MULTIPLY"
                mul.inputs["Factor"].default_value = 1.0
                mul.location = (940, 320)
                nt.links.new(src_sock, mul.inputs["A"])
                nt.links.new(grad.outputs["Result"], mul.inputs["B"])
                nt.links.new(mul.outputs["Result"], bc_in)
            if emission_rgb is not None and emission_strength > 0.0 and "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = (*emission_rgb, 1.0)
                bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def _build_warm_lamp_emitter_material(
    name: str = "bldg_store_lamp_glow",
    rgb: Tuple[float, float, float] = (1.0, 0.80, 0.50),
    strength: float = 3.2,
) -> bpy.types.Material:
    """Localized physical warm 3000K pendant/troffer interior lamp material (casts natural pools onto interior walls!)."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (460, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (160, 0)
    bsdf.inputs["Base Color"].default_value = (0.85, 0.78, 0.66, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.35
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Emission Strength"].default_value = strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _build_weathered_plinth_material(name: str = "bldg_plinth_concrete", use_granite: bool = False) -> bpy.types.Material:
    """Textured weathered SF foundation concrete/granite with vertical control joints & damp crevice AO.

    Replaces flat smooth olive/grey plinth bands with crisp architectural foundation texture!
    """
    tex_id = "granite_wall" if use_granite else "concrete_wall_008"
    tint = (0.38, 0.36, 0.33) if use_granite else (0.36, 0.35, 0.33)
    mat = pbr.build_facade_wall_material(name, "polyhaven", tex_id, tint, (0.82, 0.96), allow_4k=False)
    if mat and mat.use_nodes:
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            bc_in = bsdf.inputs["Base Color"]
            if bc_in.is_linked:
                src_sock = bc_in.links[0].from_socket
                nt.links.remove(bc_in.links[0])

                # Subtle architectural vertical formwork / expansion joints every 1.85 m
                tc = nt.nodes.new("ShaderNodeTexCoord")
                tc.location = (220, 620)
                brick = nt.nodes.new("ShaderNodeTexBrick")
                brick.offset = 0.0
                brick.inputs["Scale"].default_value = 0.54
                brick.inputs["Mortar Size"].default_value = 0.008
                brick.inputs["Mortar Smooth"].default_value = 0.25
                brick.inputs["Brick Width"].default_value = 1.0
                brick.inputs["Row Height"].default_value = 2.4
                brick.inputs["Color1"].default_value = (0.94, 0.93, 0.91, 1.0)
                brick.inputs["Color2"].default_value = (1.06, 1.05, 1.02, 1.0)
                brick.inputs["Mortar"].default_value = (0.38, 0.37, 0.35, 1.0)
                brick.location = (440, 620)
                nt.links.new(tc.outputs["UV"], brick.inputs["Vector"])

                ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
                ao.samples = 2
                ao.inputs["Distance"].default_value = 0.65
                ao.location = (440, 380)
                ao_map = nt.nodes.new("ShaderNodeMapRange")
                ao_map.clamp = True
                ao_map.inputs["From Min"].default_value = 0.15
                ao_map.inputs["From Max"].default_value = 0.92
                ao_map.inputs["To Min"].default_value = 0.44
                ao_map.inputs["To Max"].default_value = 0.96
                ao_map.location = (640, 380)
                nt.links.new(ao.outputs["AO"], ao_map.inputs["Value"])

                mul1 = nt.nodes.new("ShaderNodeMix")
                mul1.data_type = "RGBA"
                mul1.blend_type = "MULTIPLY"
                mul1.inputs["Factor"].default_value = 0.72 if not use_granite else 0.25
                mul1.location = (760, 520)
                nt.links.new(src_sock, mul1.inputs["A"])
                nt.links.new(brick.outputs["Color"], mul1.inputs["B"])

                mul2 = nt.nodes.new("ShaderNodeMix")
                mul2.data_type = "RGBA"
                mul2.blend_type = "MULTIPLY"
                mul2.inputs["Factor"].default_value = 1.0
                mul2.location = (940, 360)
                nt.links.new(mul1.outputs["Result"], mul2.inputs["A"])
                nt.links.new(ao_map.outputs["Result"], mul2.inputs["B"])
                nt.links.new(mul2.outputs["Result"], bc_in)
    return _attach_object_variation_and_coastal_haze(mat, hue_jitter=0.006, sat_range=(0.92, 1.06), val_range=(0.88, 1.08))


def _build_storefront_sign_material(name: str = "bldg_store_sign_card") -> bpy.types.Material:
    """Muted framed cafe/shop interior display art / chalkboard card (abstract graphic bars, ZERO logos/text!)."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (720, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (420, 0)
    bsdf.inputs["Roughness"].default_value = 0.84
    bsdf.inputs["Metallic"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-600, 40)
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Y"
    wave.wave_profile = "SIN"
    wave.inputs["Scale"].default_value = 5.2
    wave.inputs["Distortion"].default_value = 0.40
    wave.location = (-360, 40)
    nt.links.new(tc.outputs["UV"], wave.inputs["Vector"])

    band = nt.nodes.new("ShaderNodeMapRange")
    band.clamp = True
    band.inputs["From Min"].default_value = 0.22
    band.inputs["From Max"].default_value = 0.84
    band.inputs["To Min"].default_value = 0.0
    band.inputs["To Max"].default_value = 1.0
    band.location = (-120, 40)
    nt.links.new(wave.outputs["Fac"], band.inputs["Value"])

    cmix = nt.nodes.new("ShaderNodeMix")
    cmix.data_type = "RGBA"
    cmix.location = (140, 60)
    cmix.inputs["A"].default_value = (0.14, 0.13, 0.12, 1.0)
    cmix.inputs["B"].default_value = (0.48, 0.44, 0.37, 1.0)
    nt.links.new(band.outputs["Result"], cmix.inputs["Factor"])
    nt.links.new(cmix.outputs["Result"], bsdf.inputs["Base Color"])

    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (0.95, 0.82, 0.62, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 0.10
    return mat


def _build_material_palette() -> Dict[str, bpy.types.Material]:
    mats: Dict[str, bpy.types.Material] = {}
    for key, src, tid, tint, rr, trim_rgb, cornice_rgb, _, typology in SF_WALL_SPECS:
        wmat = pbr.build_facade_wall_material(f"bldg_wall_{key}", src, tid, tint, rr, allow_4k=False)
        mats[f"wall_{key}"] = _attach_object_variation_and_coastal_haze(wmat)
        if "brick" in key or typology in ("commercial", "modern"):
            tmat = pbr.build_facade_wall_material(
                f"bldg_trim_{key}", "polyhaven", "concrete_wall_008", trim_rgb, (0.76, 0.93), allow_4k=False
            )
            cmat = pbr.build_facade_wall_material(
                f"bldg_cornice_{key}", "polyhaven", "concrete_wall_008", cornice_rgb, (0.78, 0.95), allow_4k=False
            )
        else:
            tmat = pbr.build_facade_wall_material(
                f"bldg_trim_{key}", "polyhaven", "plastered_wall_02", trim_rgb, (0.70, 0.88), allow_4k=False
            )
            cmat = pbr.build_facade_wall_material(
                f"bldg_cornice_{key}", "polyhaven", "beige_wall_001", cornice_rgb, (0.74, 0.92), allow_4k=False
            )
        mats[f"trim_{key}"] = _attach_object_variation_and_coastal_haze(tmat, hue_jitter=0.006, val_range=(0.90, 1.06))
        mats[f"cornice_{key}"] = _attach_object_variation_and_coastal_haze(cmat, hue_jitter=0.006, val_range=(0.90, 1.06))

    # Textured foundations, stoops, driveway aprons (strict 2K!)
    mats["plinth_conc"] = _build_weathered_plinth_material("bldg_plinth_concrete", use_granite=False)
    mats["plinth_stone"] = _build_weathered_plinth_material("bldg_plinth_stone", use_granite=True)
    mats["apron_concrete"] = _attach_object_variation_and_coastal_haze(
        pbr.build_facade_wall_material(
            "bldg_apron_concrete", "polyhaven", "dirty_concrete", (0.48, 0.46, 0.43), (0.80, 0.94), allow_4k=False
        ),
        hue_jitter=0.004,
        val_range=(0.92, 1.04),
    )

    # Roofs (flat gravel, terracotta clay tile, charcoal shingle — strict 2K!)
    mats["roof_gravel"] = _attach_object_variation_and_coastal_haze(
        pbr.build_facade_wall_material(
            "bldg_roof_gravel", "polyhaven", "tarred_gravel", (0.30, 0.29, 0.28), (0.84, 0.96), allow_4k=False
        )
    )
    mats["roof_tile"] = _attach_object_variation_and_coastal_haze(
        pbr.build_facade_wall_material(
            "bldg_roof_clay_tile", "polyhaven", "clay_roof_tiles_02", (0.56, 0.32, 0.21), (0.74, 0.92), allow_4k=False
        )
    )
    mats["roof_shingle"] = _attach_object_variation_and_coastal_haze(
        pbr.build_facade_wall_material(
            "bldg_roof_shingle", "polyhaven", "worn_asphalt", (0.20, 0.21, 0.22), (0.80, 0.94), allow_4k=False
        )
    )

    # Rooftop chimneys, galvanized HVAC boxes, cedar water towers & wrought-iron fire escapes
    mats["chimney_brick"] = _attach_object_variation_and_coastal_haze(
        pbr.build_facade_wall_material(
            "bldg_chimney_brick", "polyhaven", "red_bricks_04", (0.48, 0.34, 0.28), (0.80, 0.95), allow_4k=False
        )
    )
    mats["hvac_metal"] = pbr.build_metal_material(
        "bldg_hvac_galv:metal", base_rgb=(0.40, 0.42, 0.44), metallic=0.82, rough_range=(0.36, 0.54)
    )
    mats["fire_escape_iron"] = pbr.build_metal_material(
        "bldg_fire_escape_iron:painted-metal", base_rgb=(0.060, 0.064, 0.070), metallic=0.32, rough_range=(0.44, 0.68)
    )
    mats["water_tower_wood"] = _attach_object_variation_and_coastal_haze(
        pbr.build_facade_wall_material(
            "bldg_water_tower_cedar", "ambientcg", "WoodSiding009", (0.29, 0.23, 0.18), (0.82, 0.95), allow_4k=False
        )
    )

    # Physical Fresnel translucent window glazing (strictly tagged `:clear-glass`)
    mats["glass_res"] = _build_fresnel_window_glass_material(
        "bldg_glass_fresnel:clear-glass", trans_tint=(0.86, 0.90, 0.92), ior=1.48, min_refl=0.05, max_refl=0.70
    )
    mats["glass_store"] = _build_fresnel_window_glass_material(
        "bldg_glass_storefront:clear-glass", trans_tint=(0.88, 0.92, 0.93), ior=1.50, min_refl=0.07, max_refl=0.76
    )

    # Window frames, mullions, downspouts, iron handrails
    mats["frame_dark"] = pbr.build_metal_material(
        "bldg_frame_dark:painted-metal", base_rgb=(0.10, 0.11, 0.12), metallic=0.20, rough_range=(0.38, 0.56)
    )
    mats["frame_warm"] = _build_weathered_trim_material("bldg_frame_warm", (0.50, 0.48, 0.44), roughness=0.58)

    # Front doors (authentic SF painted wood entry doors)
    mats["door_espresso"] = _build_weathered_trim_material("bldg_door_espresso", (0.14, 0.085, 0.055), roughness=0.46)
    mats["door_burgundy"] = _build_weathered_trim_material("bldg_door_burgundy", (0.24, 0.065, 0.060), roughness=0.46)
    mats["door_forest"] = _build_weathered_trim_material("bldg_door_forest", (0.075, 0.16, 0.11), roughness=0.46)
    mats["door_ochre"] = _build_weathered_trim_material("bldg_door_ochre", (0.44, 0.23, 0.065), roughness=0.48)

    # Garage doors (textured 2K wood/shutter finishes — NEVER smooth untextured salmon slabs!)
    mats["garage_putty"] = pbr.build_facade_wall_material(
        "bldg_garage_putty", "ambientcg", "WoodSiding011", (0.44, 0.42, 0.39), (0.64, 0.84), allow_4k=False
    )
    mats["garage_wood"] = pbr.build_facade_wall_material(
        "bldg_garage_wood", "ambientcg", "WoodSiding009", (0.24, 0.15, 0.095), (0.62, 0.82), allow_4k=False
    )
    mats["garage_charcoal"] = pbr.build_facade_wall_material(
        "bldg_garage_charcoal", "polyhaven", "painted_metal_shutter", (0.18, 0.19, 0.20), (0.52, 0.74), allow_4k=False
    )

    # Textured deep recessed residential rooms (2K plaster — ZERO smooth untextured CGI cubes!)
    mats["int_cool_dark"] = _build_textured_interior_material("bldg_int_cool_dark", "plastered_wall_02", (0.065, 0.070, 0.078))
    mats["int_warm_dim"] = _build_textured_interior_material("bldg_int_warm_dim", "plastered_wall_02", (0.11, 0.095, 0.078))
    mats["int_sunlit"] = _build_textured_interior_material("bldg_int_sunlit", "worn_plaster_wall", (0.17, 0.15, 0.125))
    mats["int_lamp_glow"] = _build_textured_interior_material(
        "bldg_int_lamp_glow", "plastered_wall_02", (0.21, 0.17, 0.125),
        emission_rgb=(1.0, 0.76, 0.46), emission_strength=0.22,
    )

    # Textured dim-warm commercial storefront interiors + localized warm 3000K pendant lamps!
    mats["store_wall_warm"] = _build_textured_interior_material(
        "bldg_store_wall_warm", "plastered_wall_02", (0.22, 0.185, 0.145),
        emission_rgb=(1.0, 0.80, 0.52), emission_strength=0.06,
    )
    mats["store_wall_brick"] = _build_textured_interior_material(
        "bldg_store_wall_brick", "red_bricks_04", (0.24, 0.17, 0.13),
        emission_rgb=(1.0, 0.78, 0.48), emission_strength=0.05,
    )
    mats["store_ceil_lit"] = _build_warm_lamp_emitter_material("bldg_store_lamp_glow", (1.0, 0.79, 0.48), strength=3.4)
    mats["store_wood"] = pbr.build_facade_wall_material(
        "bldg_store_wood", "ambientcg", "WoodSiding009", (0.22, 0.135, 0.080), (0.56, 0.78), allow_4k=False
    )
    mats["store_sign"] = _build_storefront_sign_material("bldg_store_sign_card")

    # Procedural Venetian blinds & linen drapes
    mats["blind_cream"] = _build_venetian_blind_material("bldg_blind_cream", (0.54, 0.51, 0.45))
    mats["blind_wood"] = _build_venetian_blind_material("bldg_blind_wood", (0.28, 0.17, 0.10))
    mats["curtain_linen"] = _build_curtain_drape_material("bldg_curtain_linen", (0.50, 0.47, 0.42))
    mats["curtain_slate"] = _build_curtain_drape_material("bldg_curtain_slate", (0.24, 0.27, 0.30))

    # Matte woven commercial canvas awnings (cross-weave + rain fade, ZERO glossy plastic!)
    mats["awning_forest"] = _build_canvas_awning_material("bldg_awning_forest", (0.065, 0.135, 0.095))
    mats["awning_burgundy"] = _build_canvas_awning_material("bldg_awning_burgundy", (0.21, 0.058, 0.058))
    mats["awning_navy"] = _build_canvas_awning_material("bldg_awning_navy", (0.062, 0.098, 0.175))
    mats["awning_charcoal"] = _build_canvas_awning_material("bldg_awning_charcoal", (0.11, 0.12, 0.13))

    return mats


# ---------------------------------------------------------------------------
# EXPORTED DISTANT SF SKYLINE HELPERS (`> 115 m`, consumable by `lighting_camera.py`)
# ---------------------------------------------------------------------------
def build_distant_sf_buildings_material(name: str = "mat_distant_sf_buildings") -> bpy.types.Material:
    """Cinema-grade San Francisco mid-/far-distance architectural shader (`r = 45..560 m`).

    Round 3 overhaul (eliminates flat paper-cutout distant windows & boosts M7 Facade LapVar):
    - Sub-cell architectural window geometry in `2.40 m x 3.10 m` real-metre UV bays (`FLOORED_MODULO`):
      * Painted warm off-white outer window casings + protruding sills + header lintels (raised in Bump)
      * Crisp double-hung sash perimeter, horizontal meeting rail, and upper vertical muntin
      * Recessed glazing with physical top-reveal lintel shadow gradient, per-window deterministic
        Venetian-blind drop height with subtle horizontal slat banding (`TexBrick` per-cell hash),
        deep shaded / rare warm-lit room interiors, and restrained non-plastic sky reflection
      * Subtle horizontal story belt-courses on upper floors + multi-scale plaster/stucco micro-grain
        & rainwater streaking + ambient occlusion crevices + softened coastal haze (`155..560 m`).
    - Masks windows strictly to vertical walls (`abs(Normal.z) < 0.45`) above ground plinths
      (`UV.y > 0.85 m`), keeping roofs/cornices/gables/water towers (`UV.y = -50.0`) 100% solid.
    """
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    def _m_op(op: str, a, b=None, clamp: bool = False, loc=(0, 0)):
        nd = nt.nodes.new("ShaderNodeMath")
        nd.operation = op
        nd.use_clamp = clamp
        nd.location = loc
        if isinstance(a, (int, float)):
            nd.inputs[0].default_value = float(a)
        else:
            nt.links.new(a, nd.inputs[0])
        if b is not None:
            if isinstance(b, (int, float)):
                nd.inputs[1].default_value = float(b)
            else:
                nt.links.new(b, nd.inputs[1])
        return nd.outputs["Value"]

    def _in_band(sock, lo: float, hi: float, loc=(0, 0)):
        gt = _m_op("GREATER_THAN", sock, lo, loc=(loc[0], loc[1] + 40))
        lt = _m_op("LESS_THAN", sock, hi, loc=(loc[0], loc[1] - 40))
        return _m_op("MULTIPLY", gt, lt, clamp=True, loc=(loc[0] + 150, loc[1]))

    def _box2d(xs, ys, x0: float, x1: float, y0: float, y1: float, loc=(0, 0)):
        bx = _in_band(xs, x0, x1, loc=(loc[0], loc[1] + 80))
        by = _in_band(ys, y0, y1, loc=(loc[0], loc[1] - 80))
        return _m_op("MULTIPLY", bx, by, clamp=True, loc=(loc[0] + 300, loc[1]))

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (2100, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (1460, 120)
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.74

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "bldg_col"
    attr.location = (-1680, 620)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1960, 0)
    sep_uv = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_uv.location = (-1740, -60)
    nt.links.new(tc.outputs["UV"], sep_uv.inputs["Vector"])

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1960, -420)
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_n.location = (-1740, -420)
    nt.links.new(geo.outputs["Normal"], sep_n.inputs["Vector"])

    abs_nz = _m_op("ABSOLUTE", sep_n.outputs["Z"], loc=(-1520, -420))
    is_wall = _m_op("LESS_THAN", abs_nz, 0.45, loc=(-1340, -420))

    # Elevation gates: UV.y > 0.45 -> windowed wall (preserves full ground-floor sills at y=0.61!); -30..0.45 -> plinth; <= -49 -> solid roofs/cornices!
    above_plinth = _m_op("GREATER_THAN", sep_uv.outputs["Y"], 0.45, loc=(-1520, -220))
    in_plinth_y = _in_band(sep_uv.outputs["Y"], -30.0, 0.45, loc=(-1520, 40))
    is_plinth = _m_op("MULTIPLY", in_plinth_y, is_wall, clamp=True, loc=(-1160, 40))
    wall_win_zone = _m_op("MULTIPLY", is_wall, above_plinth, clamp=True, loc=(-1160, -240))

    # Sub-cell real-metre bay coordinates: x_loc in [0, 2.40), y_loc in [0, 3.10)
    x_loc = _m_op("FLOORED_MODULO", sep_uv.outputs["X"], 2.40, loc=(-1460, -620))
    y_loc = _m_op("FLOORED_MODULO", sep_uv.outputs["Y"], 3.10, loc=(-1460, -780))

    # 1. Recessed window opening (1.28 m x 1.80 m portrait)
    win_open = _box2d(x_loc, y_loc, 0.56, 1.84, 0.74, 2.54, loc=(-1180, -620))

    # 2. Refined slim painted wood / cast-stone casing (5.5 cm) + subtle protruding sill & header lintel!
    cas_main = _box2d(x_loc, y_loc, 0.505, 1.895, 0.685, 2.595, loc=(-1180, -900))
    cas_sill = _box2d(x_loc, y_loc, 0.46, 1.94, 0.60, 0.71, loc=(-1180, -1140))
    cas_head = _box2d(x_loc, y_loc, 0.46, 1.94, 2.55, 2.66, loc=(-1180, -1380))
    cas_u1 = _m_op("MAXIMUM", cas_main, cas_sill, clamp=True, loc=(-760, -1020))
    cas_all = _m_op("MAXIMUM", cas_u1, cas_head, clamp=True, loc=(-580, -1120))
    is_casing = _m_op("MULTIPLY", _m_op("SUBTRACT", cas_all, win_open, clamp=True, loc=(-400, -1040)), wall_win_zone, clamp=True, loc=(-200, -1040))

    # 3. Slim crisp double-hung sash bars inside opening (3.2 cm inner perimeter + 5.5 cm meeting rail + 3.2 cm upper muntin!)
    inner_clear = _box2d(x_loc, y_loc, 0.592, 1.808, 0.772, 2.508, loc=(-1180, -1620))
    sash_perim = _m_op("SUBTRACT", win_open, inner_clear, clamp=True, loc=(-760, -1580))
    meet_rail = _in_band(y_loc, 1.61, 1.665, loc=(-1180, -1840))
    munt_x = _in_band(x_loc, 1.184, 1.216, loc=(-1180, -2020))
    munt_y = _m_op("GREATER_THAN", y_loc, 1.64, loc=(-1180, -2140))
    upper_munt = _m_op("MULTIPLY", munt_x, munt_y, clamp=True, loc=(-920, -2060))
    sash_bars = _m_op("MAXIMUM", _m_op("MAXIMUM", sash_perim, meet_rail, clamp=True, loc=(-580, -1720)), upper_munt, clamp=True, loc=(-400, -1820))
    is_sash = _m_op("MULTIPLY", _m_op("MULTIPLY", sash_bars, win_open, clamp=True, loc=(-260, -1760)), wall_win_zone, clamp=True, loc=(-100, -1760))

    # Combined painted off-white frame mask (`is_frame`) & recessed glass pane mask (`is_pane`)
    is_frame = _m_op("MAXIMUM", is_casing, is_sash, clamp=True, loc=(120, -1240))
    is_pane = _m_op("MULTIPLY", _m_op("SUBTRACT", win_open, is_sash, clamp=True, loc=(120, -1480)), wall_win_zone, clamp=True, loc=(300, -1480))

    # 4. Subtle horizontal floor belt-course / stringcourse band on upper floors (`UV.y > 2.80`)
    belt_y = _m_op("LESS_THAN", y_loc, 0.09, loc=(-900, -380))
    above_gf = _m_op("GREATER_THAN", sep_uv.outputs["Y"], 2.80, loc=(-900, -480))
    is_belt = _m_op("MULTIPLY", _m_op("MULTIPLY", belt_y, above_gf, clamp=True, loc=(-700, -420)), is_wall, clamp=True, loc=(-520, -420))

    # 5. Deterministic per-window random hash `r_win in [0..1]` via TexBrick (pure per-cell tint!)
    br = nt.nodes.new("ShaderNodeTexBrick")
    br.offset = 0.0
    br.squash = 1.0
    br.inputs["Scale"].default_value = 1.0
    br.inputs["Brick Width"].default_value = 2.40
    br.inputs["Row Height"].default_value = 3.10
    br.inputs["Mortar Size"].default_value = 0.001
    br.inputs["Mortar Smooth"].default_value = 0.0
    br.inputs["Bias"].default_value = 0.0
    br.inputs["Color1"].default_value = (0.0, 0.0, 0.0, 1.0)
    br.inputs["Color2"].default_value = (1.0, 1.0, 1.0, 1.0)
    br.inputs["Mortar"].default_value = (0.0, 0.0, 0.0, 1.0)
    br.location = (-1180, -2360)
    nt.links.new(tc.outputs["UV"], br.inputs["Vector"])

    sep_r = nt.nodes.new("ShaderNodeSeparateColor")
    sep_r.location = (-940, -2360)
    nt.links.new(br.outputs["Color"], sep_r.inputs["Color"])
    r_win = sep_r.outputs["Red"]

    # Normalized pane vertical coord `v_pane` (0 at sill -> 1 at lintel head)
    v_pane_nd = nt.nodes.new("ShaderNodeMapRange")
    v_pane_nd.clamp = True
    v_pane_nd.inputs["From Min"].default_value = 0.74
    v_pane_nd.inputs["From Max"].default_value = 2.54
    v_pane_nd.inputs["To Min"].default_value = 0.0
    v_pane_nd.inputs["To Max"].default_value = 1.0
    v_pane_nd.location = (-940, -2560)
    nt.links.new(y_loc, v_pane_nd.inputs["Value"])
    v_pane = v_pane_nd.outputs["Result"]

    # Variable top-down Venetian blind drop height on ~28% of windows (`r_win > 0.70`) + subtle horizontal slats!
    blind_bot_nd = nt.nodes.new("ShaderNodeMapRange")
    blind_bot_nd.clamp = True
    blind_bot_nd.inputs["From Min"].default_value = 0.70
    blind_bot_nd.inputs["From Max"].default_value = 0.98
    blind_bot_nd.inputs["To Min"].default_value = 1.04
    blind_bot_nd.inputs["To Max"].default_value = 0.08
    blind_bot_nd.location = (-680, -2360)
    nt.links.new(r_win, blind_bot_nd.inputs["Value"])
    in_blind = _m_op("GREATER_THAN", v_pane, blind_bot_nd.outputs["Result"], loc=(-440, -2360))

    slat_w = nt.nodes.new("ShaderNodeTexWave")
    slat_w.wave_type = "BANDS"
    slat_w.bands_direction = "Y"
    slat_w.wave_profile = "SIN"
    slat_w.inputs["Scale"].default_value = 14.0
    slat_w.location = (-680, -2600)
    nt.links.new(tc.outputs["UV"], slat_w.inputs["Vector"])

    slat_shade = nt.nodes.new("ShaderNodeMapRange")
    slat_shade.clamp = True
    slat_shade.inputs["To Min"].default_value = 0.58
    slat_shade.inputs["To Max"].default_value = 1.0
    slat_shade.location = (-440, -2600)
    nt.links.new(slat_w.outputs["Fac"], slat_shade.inputs["Value"])

    blind_col = nt.nodes.new("ShaderNodeMix")
    blind_col.data_type = "RGBA"
    blind_col.blend_type = "MULTIPLY"
    blind_col.inputs["Factor"].default_value = 1.0
    blind_col.inputs["A"].default_value = (0.175, 0.165, 0.140, 1.0)
    blind_col.location = (-200, -2540)
    nt.links.new(slat_shade.outputs["Result"], blind_col.inputs["B"])

    # Deep dark shaded interiors vs occasional cozy dim-warm lit room (`r_win < 0.12`)
    is_lit_rm = _m_op("LESS_THAN", r_win, 0.12, loc=(-440, -2200))
    room_col = nt.nodes.new("ShaderNodeMix")
    room_col.data_type = "RGBA"
    room_col.inputs["A"].default_value = (0.012, 0.016, 0.023, 1.0)
    room_col.inputs["B"].default_value = (0.095, 0.070, 0.044, 1.0)
    room_col.location = (-200, -2240)
    nt.links.new(is_lit_rm, room_col.inputs["Factor"])

    pane_raw = nt.nodes.new("ShaderNodeMix")
    pane_raw.data_type = "RGBA"
    pane_raw.location = (60, -2360)
    nt.links.new(in_blind, pane_raw.inputs["Factor"])
    nt.links.new(room_col.outputs["Result"], pane_raw.inputs["A"])
    nt.links.new(blind_col.outputs["Result"], pane_raw.inputs["B"])

    # Physical lintel top-reveal shadow gradient (darkens upper reveal under window head -> real 3D recess depth!)
    head_sh = nt.nodes.new("ShaderNodeMapRange")
    head_sh.clamp = True
    head_sh.inputs["From Min"].default_value = 0.50
    head_sh.inputs["From Max"].default_value = 1.00
    head_sh.inputs["To Min"].default_value = 1.00
    head_sh.inputs["To Max"].default_value = 0.34
    head_sh.location = (60, -2580)
    nt.links.new(v_pane, head_sh.inputs["Value"])

    pane_col = nt.nodes.new("ShaderNodeMix")
    pane_col.data_type = "RGBA"
    pane_col.blend_type = "MULTIPLY"
    pane_col.inputs["Factor"].default_value = 1.0
    pane_col.location = (300, -2380)
    nt.links.new(pane_raw.outputs["Result"], pane_col.inputs["A"])
    nt.links.new(head_sh.outputs["Result"], pane_col.inputs["B"])

    # 6. Tri-scale weathered SF stucco/masonry micro-grain + subtle rainwater streaks (#228 M7 Facade LapVar boost!)
    n_mac = nt.nodes.new("ShaderNodeTexNoise")
    n_mac.inputs["Scale"].default_value = 0.14
    n_mac.inputs["Detail"].default_value = 5.0
    n_mac.location = (-1360, 620)
    nt.links.new(geo.outputs["Position"], n_mac.inputs["Vector"])
    mac_r = nt.nodes.new("ShaderNodeMapRange")
    mac_r.clamp = True
    mac_r.inputs["From Min"].default_value = 0.22
    mac_r.inputs["From Max"].default_value = 0.78
    mac_r.inputs["To Min"].default_value = 0.76
    mac_r.inputs["To Max"].default_value = 1.18
    mac_r.location = (-1100, 620)
    nt.links.new(n_mac.outputs["Fac"], mac_r.inputs["Value"])

    n_grain = nt.nodes.new("ShaderNodeTexNoise")
    n_grain.inputs["Scale"].default_value = 1.65
    n_grain.inputs["Detail"].default_value = 8.0
    n_grain.inputs["Roughness"].default_value = 0.80
    n_grain.location = (-1360, 400)
    nt.links.new(geo.outputs["Position"], n_grain.inputs["Vector"])
    grain_r = nt.nodes.new("ShaderNodeMapRange")
    grain_r.clamp = True
    grain_r.inputs["From Min"].default_value = 0.25
    grain_r.inputs["From Max"].default_value = 0.78
    grain_r.inputs["To Min"].default_value = 0.76
    grain_r.inputs["To Max"].default_value = 1.20
    grain_r.location = (-1100, 400)
    nt.links.new(n_grain.outputs["Fac"], grain_r.inputs["Value"])

    n_fine = nt.nodes.new("ShaderNodeTexNoise")
    n_fine.inputs["Scale"].default_value = 9.50
    n_fine.inputs["Detail"].default_value = 8.0
    n_fine.inputs["Roughness"].default_value = 0.80
    n_fine.location = (-1360, 180)
    nt.links.new(geo.outputs["Position"], n_fine.inputs["Vector"])
    fine_r = nt.nodes.new("ShaderNodeMapRange")
    fine_r.clamp = True
    fine_r.inputs["From Min"].default_value = 0.25
    fine_r.inputs["From Max"].default_value = 0.78
    fine_r.inputs["To Min"].default_value = 0.86
    fine_r.inputs["To Max"].default_value = 1.14
    fine_r.location = (-1100, 180)
    nt.links.new(n_fine.outputs["Fac"], fine_r.inputs["Value"])

    # Combine wall color * macro weathering * plaster grain * fine stucco grit
    mul_mac = nt.nodes.new("ShaderNodeMix")
    mul_mac.data_type = "RGBA"
    mul_mac.blend_type = "MULTIPLY"
    mul_mac.inputs["Factor"].default_value = 1.0
    mul_mac.location = (-780, 560)
    nt.links.new(attr.outputs["Color"], mul_mac.inputs["A"])
    nt.links.new(mac_r.outputs["Result"], mul_mac.inputs["B"])

    mul_grn = nt.nodes.new("ShaderNodeMix")
    mul_grn.data_type = "RGBA"
    mul_grn.blend_type = "MULTIPLY"
    mul_grn.inputs["Factor"].default_value = 1.0
    mul_grn.location = (-560, 520)
    nt.links.new(mul_mac.outputs["Result"], mul_grn.inputs["A"])
    nt.links.new(grain_r.outputs["Result"], mul_grn.inputs["B"])

    mul_fine = nt.nodes.new("ShaderNodeMix")
    mul_fine.data_type = "RGBA"
    mul_fine.blend_type = "MULTIPLY"
    mul_fine.inputs["Factor"].default_value = 1.0
    mul_fine.location = (-340, 480)
    nt.links.new(mul_grn.outputs["Result"], mul_fine.inputs["A"])
    nt.links.new(fine_r.outputs["Result"], mul_fine.inputs["B"])

    # Concrete plinth darkening (-30.0 < UV.y < 0.85)
    plinth_mul = nt.nodes.new("ShaderNodeMix")
    plinth_mul.data_type = "RGBA"
    plinth_mul.blend_type = "MULTIPLY"
    plinth_mul.inputs["B"].default_value = (0.58, 0.57, 0.55, 1.0)
    plinth_mul.location = (-100, 440)
    nt.links.new(is_plinth, plinth_mul.inputs["Factor"])
    nt.links.new(mul_fine.outputs["Result"], plinth_mul.inputs["A"])

    # Ambient occlusion crevices between adjacent SF hillside rowhouses
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 3.5
    ao.location = (-340, 740)
    ao_r = nt.nodes.new("ShaderNodeMapRange")
    ao_r.clamp = True
    ao_r.inputs["From Min"].default_value = 0.10
    ao_r.inputs["From Max"].default_value = 0.92
    ao_r.inputs["To Min"].default_value = 0.52
    ao_r.inputs["To Max"].default_value = 1.0
    ao_r.location = (-100, 740)
    nt.links.new(ao.outputs["AO"], ao_r.inputs["Value"])

    wall_ao = nt.nodes.new("ShaderNodeMix")
    wall_ao.data_type = "RGBA"
    wall_ao.blend_type = "MULTIPLY"
    wall_ao.inputs["Factor"].default_value = 1.0
    wall_ao.location = (160, 480)
    nt.links.new(plinth_mul.outputs["Result"], wall_ao.inputs["A"])
    nt.links.new(ao_r.outputs["Result"], wall_ao.inputs["B"])

    # Cohesive weathered SF off-white / warm-stone trim (harmonized 25% toward wall color -> zero harsh gingerbread outlines!)
    trim_tint = nt.nodes.new("ShaderNodeMix")
    trim_tint.data_type = "RGBA"
    trim_tint.inputs["Factor"].default_value = 0.25
    trim_tint.inputs["A"].default_value = (0.45, 0.43, 0.39, 1.0)
    trim_tint.location = (-40, 200)
    nt.links.new(attr.outputs["Color"], trim_tint.inputs["B"])

    trim_base = nt.nodes.new("ShaderNodeMix")
    trim_base.data_type = "RGBA"
    trim_base.blend_type = "MULTIPLY"
    trim_base.inputs["Factor"].default_value = 1.0
    trim_base.location = (160, 200)
    nt.links.new(trim_tint.outputs["Result"], trim_base.inputs["A"])
    nt.links.new(mac_r.outputs["Result"], trim_base.inputs["B"])

    trim_ao = nt.nodes.new("ShaderNodeMix")
    trim_ao.data_type = "RGBA"
    trim_ao.blend_type = "MULTIPLY"
    trim_ao.inputs["Factor"].default_value = 1.0
    trim_ao.location = (380, 200)
    nt.links.new(trim_base.outputs["Result"], trim_ao.inputs["A"])
    nt.links.new(ao_r.outputs["Result"], trim_ao.inputs["B"])

    # Composite layers: Wall -> Subtle Belt-course -> Slim Window Frame/Sash -> Recessed Glazed Pane!
    belt_fac = _m_op("MULTIPLY", is_belt, 0.24, clamp=True, loc=(420, 420))
    col_belt = nt.nodes.new("ShaderNodeMix")
    col_belt.data_type = "RGBA"
    col_belt.location = (620, 460)
    nt.links.new(belt_fac, col_belt.inputs["Factor"])
    nt.links.new(wall_ao.outputs["Result"], col_belt.inputs["A"])
    nt.links.new(trim_ao.outputs["Result"], col_belt.inputs["B"])

    col_frm = nt.nodes.new("ShaderNodeMix")
    col_frm.data_type = "RGBA"
    col_frm.location = (860, 380)
    nt.links.new(is_frame, col_frm.inputs["Factor"])
    nt.links.new(col_belt.outputs["Result"], col_frm.inputs["A"])
    nt.links.new(trim_ao.outputs["Result"], col_frm.inputs["B"])

    col_final = nt.nodes.new("ShaderNodeMix")
    col_final.data_type = "RGBA"
    col_final.location = (1120, 320)
    nt.links.new(is_pane, col_final.inputs["Factor"])
    nt.links.new(col_frm.outputs["Result"], col_final.inputs["A"])
    nt.links.new(pane_col.outputs["Result"], col_final.inputs["B"])
    nt.links.new(col_final.outputs["Result"], bsdf.inputs["Base Color"])

    # Roughness: matte walls (0.88), painted wood trim (0.72), varied subtle glass panes (0.06..0.15)
    pane_rough = nt.nodes.new("ShaderNodeMapRange")
    pane_rough.clamp = True
    pane_rough.inputs["To Min"].default_value = 0.06
    pane_rough.inputs["To Max"].default_value = 0.15
    pane_rough.location = (620, 60)
    nt.links.new(r_win, pane_rough.inputs["Value"])

    r_wall_frm = nt.nodes.new("ShaderNodeMix")
    r_wall_frm.data_type = "FLOAT"
    r_wall_frm.inputs["A"].default_value = 0.88
    r_wall_frm.inputs["B"].default_value = 0.72
    r_wall_frm.location = (860, 100)
    nt.links.new(is_frame, r_wall_frm.inputs["Factor"])

    r_final = nt.nodes.new("ShaderNodeMix")
    r_final.data_type = "FLOAT"
    r_final.location = (1120, 80)
    nt.links.new(is_pane, r_final.inputs["Factor"])
    nt.links.new(r_wall_frm.outputs["Result"], r_final.inputs["A"])
    nt.links.new(pane_rough.outputs["Result"], r_final.inputs["B"])
    nt.links.new(r_final.outputs["Result"], bsdf.inputs["Roughness"])

    # Specular: restrained crisp dark architectural glazing (0.30 -> deep glass depth + subtle sky glint!) vs matte stucco (0.24)
    spec_mix = nt.nodes.new("ShaderNodeMix")
    spec_mix.data_type = "FLOAT"
    spec_mix.inputs["A"].default_value = 0.24
    spec_mix.inputs["B"].default_value = 0.30
    spec_mix.location = (1120, -100)
    nt.links.new(is_pane, spec_mix.inputs["Factor"])
    nt.links.new(spec_mix.outputs["Result"], bsdf.inputs["Specular IOR Level"])

    # Physical 3D architectural relief Bump: protruding sills/lintels/casings (+0.38), belt (+0.20), sash (-0.12), recessed panes (-0.50)!
    h_base = _m_op("ADD", 0.50, _m_op("MULTIPLY", _m_op("MAXIMUM", is_casing, is_belt, clamp=True, loc=(420, -460)), 0.38, loc=(600, -460)), loc=(760, -460))
    h_sash = _m_op("SUBTRACT", h_base, _m_op("MULTIPLY", is_sash, 0.14, loc=(600, -620)), loc=(920, -520))
    h_arch = _m_op("SUBTRACT", h_sash, _m_op("MULTIPLY", is_pane, 0.50, loc=(600, -760)), clamp=True, loc=(1080, -560))

    bmp_arch = nt.nodes.new("ShaderNodeBump")
    bmp_arch.inputs["Strength"].default_value = 0.68
    bmp_arch.inputs["Distance"].default_value = 0.085
    bmp_arch.location = (940, -340)
    nt.links.new(h_arch, bmp_arch.inputs["Height"])

    # Plaster micro-grain bump on walls/trim vs subtle annealed glass waviness on panes!
    grain_blend = _m_op("ADD", _m_op("MULTIPLY", n_grain.outputs["Fac"], 0.65, loc=(420, -280)), _m_op("MULTIPLY", n_fine.outputs["Fac"], 0.35, loc=(420, -160)), loc=(600, -240))
    grn_strength = nt.nodes.new("ShaderNodeMix")
    grn_strength.data_type = "FLOAT"
    grn_strength.inputs["A"].default_value = 0.38
    grn_strength.inputs["B"].default_value = 0.025
    grn_strength.location = (860, -200)
    nt.links.new(is_pane, grn_strength.inputs["Factor"])

    bmp_grn = nt.nodes.new("ShaderNodeBump")
    bmp_grn.inputs["Distance"].default_value = 0.032
    bmp_grn.location = (1180, -340)
    nt.links.new(grn_strength.outputs["Result"], bmp_grn.inputs["Strength"])
    nt.links.new(grain_blend, bmp_grn.inputs["Height"])
    nt.links.new(bmp_arch.outputs["Normal"], bmp_grn.inputs["Normal"])
    nt.links.new(bmp_grn.outputs["Normal"], bsdf.inputs["Normal"])

    # Unified Camera/Glossy-gated gentle SF coastal atmospheric perspective (softens r=155..560 m cleanly!)
    try:
        import lighting_camera as _lc
        _apply_haze = getattr(_lc, "apply_coastal_aerial_haze", None)
    except Exception:
        _apply_haze = None
    if _apply_haze is not None:
        _apply_haze(
            nt, bsdf.outputs["BSDF"], out,
            dist_start=155.0, dist_end=560.0,
            haze_min=0.03, haze_max=0.40, loc_x=1760,
        )
    else:
        cam = nt.nodes.new("ShaderNodeCameraData")
        cam.location = (840, -680)
        haze_f = nt.nodes.new("ShaderNodeMapRange")
        haze_f.interpolation_type = "SMOOTHSTEP"
        haze_f.clamp = True
        haze_f.inputs["From Min"].default_value = 155.0
        haze_f.inputs["From Max"].default_value = 560.0
        haze_f.inputs["To Min"].default_value = 0.03
        haze_f.inputs["To Max"].default_value = 0.40
        haze_f.location = (1080, -680)
        nt.links.new(cam.outputs["View Z Depth"], haze_f.inputs["Value"])

        lp = nt.nodes.new("ShaderNodeLightPath")
        lp.location = (840, -860)
        vis_ray = _m_op("MAXIMUM", lp.outputs["Is Camera Ray"], lp.outputs["Is Glossy Ray"], clamp=True, loc=(1080, -860))
        haze_gated = _m_op("MULTIPLY", haze_f.outputs["Result"], vis_ray, clamp=True, loc=(1320, -720))

        em_haze = nt.nodes.new("ShaderNodeEmission")
        em_haze.inputs["Color"].default_value = (0.58, 0.66, 0.76, 1.0)
        em_haze.inputs["Strength"].default_value = 1.55
        em_haze.location = (1460, -480)

        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        mix_sh.location = (1760, 40)
        nt.links.new(haze_gated, mix_sh.inputs["Fac"])
        nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
        nt.links.new(em_haze.outputs["Emission"], mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


# Rich authentic SF neighborhood color palette for mid/far-distance buildings (linear RGB)
_DISTANT_SF_WALL_PALETTE = [
    (0.48, 0.43, 0.35),  # warm SF cream stucco
    (0.44, 0.34, 0.22),  # Sunset ochre plaster
    (0.36, 0.21, 0.16),  # Mission red brick
    (0.42, 0.25, 0.18),  # terracotta stucco
    (0.27, 0.33, 0.28),  # dusty coastal sage
    (0.23, 0.29, 0.35),  # Edwardian slate-blue
    (0.42, 0.38, 0.31),  # warm clapboard sand
    (0.27, 0.29, 0.21),  # weathered olive clapboard
    (0.35, 0.31, 0.27),  # warm taupe plaster
    (0.31, 0.28, 0.34),  # muted Victorian lavender-grey
    (0.25, 0.19, 0.16),  # brownstone / dark brick
    (0.34, 0.39, 0.36),  # soft coastal mint
    (0.40, 0.36, 0.30),  # buff sandstone / granite
    (0.21, 0.31, 0.39),  # Mission blue stucco
    (0.19, 0.20, 0.21),  # weathered dark pewter
    (0.51, 0.47, 0.41),  # warm ivory stucco
]


def elevation_uv(width_m, wall_bottom_m, wall_top_m, sill_ref_m, seed, edge):
    """Whole window bays per wall, with the same metre units at both distances."""
    if width_m < 1.55:
        return [(-50.0, -50.0), (-49.0, -50.0), (-49.0, -49.0), (-50.0, -49.0)]
    visible = max(3.0, wall_top_m - sill_ref_m)
    top = max(1, int(round(visible / 3.10))) * 3.10
    bottom = max(-28.0, (wall_bottom_m - sill_ref_m) * (top / visible))
    u0 = (seed % 97 + edge * 7) * 2.40
    u1 = u0 + max(1, int(round(width_m / 2.40))) * 2.40
    return [(u0, bottom), (u1, bottom), (u1, top), (u0, top)]


def add_distant_sf_building_silhouette(
    bm: bmesh.types.BMesh,
    uv_layer,
    col_layer,
    ring_xy: List[Tuple[float, float]],
    z_bot: float,
    z_top: float,
    wall_rgba: Tuple[float, float, float, float],
    roof_rgba: Tuple[float, float, float, float],
    seed_hash: int = 0,
):
    """Append a watertight mid-/far-distance SF building with crisp UV0, rich SF color,
    projecting parapet cornice/eaves, grounded dark roofs, and ZERO floating rooftop pieces!
    """
    # Keep the exact fitted perimeter. Decimating by index connects unrelated
    # corners across setbacks and can put walls back into a cleared sidewalk.
    pts = list(ring_xy)
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    if len(pts) < 3:
        return
    area = abs(_poly_signed_area(pts))
    if area < 4.0:
        return
    if _poly_signed_area(pts) < 0.:
        pts.reverse()

    # Deepen downhill foundation skirt by extra 8 m so wide hillside buildings NEVER hover on steep SF slopes!
    h_raw = max(3.0, z_top - z_bot)
    z_bot_safe = min(z_bot, z_top - max(h_raw, 10.0) - 8.0)
    h_m = z_top - z_bot_safe
    m = len(pts)
    up_z = Vector((0.0, 0.0, 1.0))

    # Rich authentic SF neighborhood color & dark roof palette (overrides uniform pale caller greys!)
    pal = _DISTANT_SF_WALL_PALETTE[seed_hash % len(_DISTANT_SF_WALL_PALETTE)]
    val_j = 0.90 + ((seed_hash // 17) % 19) * 0.01  # 0.90 .. 1.08
    w_rgba = (min(0.58, pal[0] * val_j), min(0.58, pal[1] * val_j), min(0.58, pal[2] * val_j), 1.0)
    flat_roof_rgba = (0.11 + (seed_hash % 4) * 0.012, 0.11 + (seed_hash % 3) * 0.010, 0.115 + (seed_hash % 3) * 0.010, 1.0)
    gable_roof_rgba = (0.33, 0.17, 0.11, 1.0) if ((seed_hash // 5) % 5 < 2) else (0.105, 0.112, 0.122, 1.0)
    trim_rgba = (0.52, 0.50, 0.45, 1.0) if ((seed_hash // 7) % 2 == 0) else (w_rgba[0] * 0.68, w_rgba[1] * 0.68, w_rgba[2] * 0.68, 1.0)
    pent_rgba = (min(0.56, w_rgba[0] * 0.92 + 0.04), min(0.56, w_rgba[1] * 0.92 + 0.04), min(0.56, w_rgba[2] * 0.92 + 0.04), 1.0)
    iron_rgba = (0.075, 0.080, 0.085, 1.0)

    # Solid non-window UV marker (UV.y = -50.0 < -30.0 -> 100% solid matte material, ZERO windows or plinth darkening!)
    SOLID_UV4 = [(-50.0, -50.0), (-49.0, -50.0), (-49.0, -49.0), (-50.0, -49.0)]
    SOLID_UV3 = [(-50.0, -50.0), (-49.0, -50.0), (-49.5, -49.0)]

    def _face_col_uv(vs: List[Vector], uvs: List[Tuple[float, float]], rgba: Tuple[float, float, float, float]):
        try:
            bm_vs = [bm.verts.new(p) for p in vs]
            f = bm.faces.new(bm_vs)
            f.smooth = False
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv
                loop[col_layer] = rgba
        except ValueError:
            pass

    def _box_col_uv(orig: Vector, ux: Vector, vy: Vector, wz: Vector, su: float, sv: float, sw: float, rgba, solid_no_win: bool = True):
        """Right-handed `(ux, vy, wz)` oriented box with strictly outward CCW normals & UV0."""
        if su <= 1e-3 or sv <= 1e-3 or sw <= 1e-3:
            return
        cs = [
            orig + ux * du + vy * dv + wz * dw
            for dw in (0.0, sw) for dv in (0.0, sv) for du in (0.0, su)
        ]
        if solid_no_win:
            quads = [
                ((0, 2, 3, 1), SOLID_UV4),
                ((4, 5, 7, 6), SOLID_UV4),
                ((0, 1, 5, 4), SOLID_UV4),
                ((2, 6, 7, 3), SOLID_UV4),
                ((0, 4, 6, 2), SOLID_UV4),
                ((1, 3, 7, 5), SOLID_UV4),
            ]
        else:
            quads = [
                ((0, 2, 3, 1), SOLID_UV4),
                ((4, 5, 7, 6), SOLID_UV4),
                ((0, 1, 5, 4), [(0, 0.9), (su, 0.9), (su, 0.9 + sw), (0, 0.9 + sw)]),
                ((2, 6, 7, 3), [(0, 0.9), (0, 0.9 + sw), (su, 0.9 + sw), (su, 0.9)]),
                ((0, 4, 6, 2), [(0, 0.9), (0, 0.9 + sw), (sv, 0.9 + sw), (sv, 0.9)]),
                ((1, 3, 7, 5), [(0, 0.9), (sv, 0.9), (sv, 0.9 + sw), (0, 0.9 + sw)]),
            ]
        is_lh = ux.cross(vy).dot(wz) < 0.0
        for idxs, uvs in quads:
            if is_lh:
                idxs = idxs[::-1]
                uvs = uvs[::-1]
            _face_col_uv([cs[i] for i in idxs], uvs, rgba)

    # 1. Exterior walls with corner-aligned integer-bay & whole-story UV0 (`n_bays * 2.40 m` x `n_fl * 3.10 m`)!
    # Guarantees solid masonry/stucco corner piers on EVERY wall segment (ZERO windows sliced across corners or rooflines!)
    z_uv_ref = z_bot + 4.8
    for i in range(m):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % m]
        seg_l = math.hypot(x1 - x0, y1 - y0)
        if seg_l < 1.e-7:
            continue
        uv_quad = elevation_uv(seg_l, z_bot_safe, z_top, z_uv_ref, seed_hash, i)
        _face_col_uv(
            [Vector((x0, y0, z_bot_safe)), Vector((x1, y1, z_bot_safe)), Vector((x1, y1, z_top)), Vector((x0, y0, z_top))],
            uv_quad,
            w_rgba,
        )

    # 2. Concave-safe dark flat roof base cap (UV.y < 0 -> zero windows on roofs!)
    tess = tessellate_polygon([[Vector((x, y, 0.0)) for x, y in pts]])
    for i0, i1, i2 in tess:
        x0, y0 = pts[i0]
        x1, y1 = pts[i1]
        x2, y2 = pts[i2]
        cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(cross) < 1e-4:
            continue
        if cross < 0.0:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if not _point_in_poly((x0 + x1 + x2) / 3.0, (y0 + y1 + y2) / 3.0, pts):
            continue
        _face_col_uv(
            [Vector((x0, y0, z_top)), Vector((x1, y1, z_top)), Vector((x2, y2, z_top))],
            SOLID_UV3,
            flat_roof_rgba,
        )

    # 3. Varied authentic SF distant roofline crown (overhanging gables, cornice rims, grounded penthouses & legged water towers!)
    u_dir, v_dir, u_min, u_max, v_min, v_max, fill = _compute_obb(pts)
    lu = u_max - u_min
    lv = v_max - v_min
    short_s = min(lu, lv)
    long_s = max(lu, lv)
    cx = sum(p[0] for p in pts) / m
    cy = sum(p[1] for p in pts) / m
    vis_h = max(3.0, z_top - z_uv_ref)

    # Style A: True gabled ridge roof with subtle eaves overhang on ~40% of compact low-rise SF houses
    if vis_h <= 13.5 and fill >= 0.78 and short_s >= 4.0 and long_s <= 24.0 and (seed_hash % 5) < 2:
        if lu >= lv:
            r_ax, s_ax, r0, r1, s0, s1 = u_dir, v_dir, u_min, u_max, v_min, v_max
        else:
            r_ax, s_ax, r0, r1, s0, s1 = v_dir, -u_dir, v_min, v_max, -u_max, -u_min
        rise = max(1.3, min(2.6, (s1 - s0) * 0.26))
        s_mid = 0.5 * (s0 + s1)
        ov = 0.22
        p00 = r_ax * (r0 - ov) + s_ax * (s0 - ov) + up_z * (z_top - 0.06)
        p10 = r_ax * (r1 + ov) + s_ax * (s0 - ov) + up_z * (z_top - 0.06)
        p11 = r_ax * (r1 + ov) + s_ax * (s1 + ov) + up_z * (z_top - 0.06)
        p01 = r_ax * (r0 - ov) + s_ax * (s1 + ov) + up_z * (z_top - 0.06)
        rd0 = r_ax * (r0 - ov) + s_ax * s_mid + up_z * (z_top + rise)
        rd1 = r_ax * (r1 + ov) + s_ax * s_mid + up_z * (z_top + rise)
        _face_col_uv([p00, p10, rd1, rd0], SOLID_UV4, gable_roof_rgba)
        _face_col_uv([p11, p01, rd0, rd1], SOLID_UV4, gable_roof_rgba)
        # Flush solid gable end walls (seated down into z_top - 0.08 so zero cracks!)
        g00 = r_ax * r0 + s_ax * s0 + up_z * (z_top - 0.08)
        g01 = r_ax * r0 + s_ax * s1 + up_z * (z_top - 0.08)
        g10 = r_ax * r1 + s_ax * s0 + up_z * (z_top - 0.08)
        g11 = r_ax * r1 + s_ax * s1 + up_z * (z_top - 0.08)
        grd0 = r_ax * r0 + s_ax * s_mid + up_z * (z_top + rise)
        grd1 = r_ax * r1 + s_ax * s_mid + up_z * (z_top + rise)
        _face_col_uv([g01, g00, grd0], SOLID_UV3, w_rgba)
        _face_col_uv([g10, g11, grd1], SOLID_UV3, w_rgba)
        return

    # Flat-roofed distant SF building: emit crisp dark/contrasting parapet cornice band around top perimeter!
    c_out = 0.22
    c_h = 0.38
    for i in range(m):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % m]
        seg_l = math.hypot(x1 - x0, y1 - y0)
        if seg_l < 0.8:
            continue
        tx, ty = (x1 - x0) / seg_l, (y1 - y0) / seg_l
        t_v = Vector((tx, ty, 0.0))
        n_v = Vector((ty, -tx, 0.0))
        _box_col_uv(
            Vector((x0, y0, z_top - 0.14)) - n_v * 0.08,
            t_v, n_v, up_z,
            seg_l, c_out + 0.08, c_h,
            trim_rgba, solid_no_win=True,
        )

    # Style B: Grounded stepped rooftop crown / penthouse + properly LEGGED water tower (ZERO floating parts!)
    def _box_fits_inside_fp(orig_xy: Vector, bw: float, bd: float) -> bool:
        for fu in (0.0, 0.5, 1.0):
            for fv in (0.0, 0.5, 1.0):
                q = orig_xy + u_dir * (bw * fu) + v_dir * (bd * fv)
                if not _point_in_poly(q.x, q.y, pts):
                    return False
        return True

    if _point_in_poly(cx, cy, pts) and _min_dist_point_to_poly_edges(cx, cy, pts) >= 1.8:
        if vis_h >= 14.0 and short_s >= 7.0:
            sw = max(3.2, min(lu * 0.52, short_s * 0.80))
            sd = max(3.2, min(lv * 0.52, short_s * 0.80))
            sh = 2.4 + (seed_hash % 3) * 0.8
            orig_xy = Vector((cx, cy, 0.0)) - u_dir * (sw * 0.5) - v_dir * (sd * 0.5)
            if _box_fits_inside_fp(orig_xy, sw, sd):
                # Sink base 0.15 m into z_top so setback NEVER floats + overhanging roof coping slab!
                _box_col_uv(orig_xy + up_z * (z_top - 0.15), u_dir, v_dir, up_z, sw, sd, sh + 0.15, pent_rgba, solid_no_win=True)
                _box_col_uv(orig_xy - u_dir * 0.12 - v_dir * 0.12 + up_z * (z_top + sh - 0.06), u_dir, v_dir, up_z, sw + 0.24, sd + 0.24, 0.20, trim_rgba, solid_no_win=True)
                # Grounded rooftop cedar water tower with 4 sturdy dark-iron trestle legs + base deck!
                if (seed_hash % 3) == 0 and sw >= 4.2 and sd >= 4.2:
                    wt_r = 1.05
                    wt_h = 2.25
                    legs_h = 0.78
                    wt_c = Vector((cx, cy, z_top + sh)) + u_dir * (sw * 0.16)
                    # Verify entire water tower deck sits strictly inside setback top!
                    if (abs(sw * 0.16) + wt_r + 0.15) < (sw * 0.5) and (wt_r + 0.15) < (sd * 0.5):
                        # 4 sturdy dark-iron legs anchored 0.18 m INTO setback roof up into tank floor!
                        leg_off = wt_r * 0.62
                        for sx in (-leg_off, leg_off):
                            for sy in (-leg_off, leg_off):
                                l_orig = wt_c + u_dir * (sx - 0.08) + v_dir * (sy - 0.08) - up_z * 0.18
                                _box_col_uv(l_orig, u_dir, v_dir, up_z, 0.16, 0.16, legs_h + 0.28, iron_rgba, solid_no_win=True)
                        # Support platform ring directly under cedar tank
                        _box_col_uv(
                            wt_c - u_dir * (wt_r * 0.85) - v_dir * (wt_r * 0.85) + up_z * (legs_h - 0.08),
                            u_dir, v_dir, up_z, wt_r * 1.70, wt_r * 1.70, 0.16, iron_rgba, solid_no_win=True,
                        )
                        wt_rgba = (0.28, 0.22, 0.17, 1.0)
                        n_wt = 8
                        ring_b = [wt_c + up_z * legs_h + u_dir * (wt_r * math.cos(2 * math.pi * k / n_wt)) + v_dir * (wt_r * math.sin(2 * math.pi * k / n_wt)) for k in range(n_wt)]
                        ring_t = [p + up_z * wt_h for p in ring_b]
                        peak = wt_c + up_z * (legs_h + wt_h + 0.80)
                        for k in range(n_wt):
                            kn = (k + 1) % n_wt
                            _face_col_uv([ring_b[k], ring_b[kn], ring_t[kn], ring_t[k]], SOLID_UV4, wt_rgba)
                            _face_col_uv([ring_t[k], ring_t[kn], peak], SOLID_UV3, flat_roof_rgba)
        elif short_s >= 4.5:
            pw = min(3.2, max(1.8, short_s * 0.34))
            pd = min(3.6, max(2.0, long_s * 0.24))
            ph = 1.5 + (seed_hash % 3) * 0.45
            orig_xy = Vector((cx, cy, 0.0)) - u_dir * (pw * 0.5) - v_dir * (pd * 0.5)
            if _box_fits_inside_fp(orig_xy, pw, pd):
                _box_col_uv(orig_xy + up_z * (z_top - 0.15), u_dir, v_dir, up_z, pw, pd, ph + 0.15, pent_rgba, solid_no_win=True)
                _box_col_uv(orig_xy - u_dir * 0.10 - v_dir * 0.10 + up_z * (z_top + ph - 0.05), u_dir, v_dir, up_z, pw + 0.20, pd + 0.20, 0.16, trim_rgba, solid_no_win=True)


# ---------------------------------------------------------------------------
# BMesh primitive builders (clean real-metre UV0, explicit smooth flag)
# ---------------------------------------------------------------------------
def _add_quad_uv(
    bm: bmesh.types.BMesh,
    uv_layer,
    mat_idx: int,
    p0: Vector,
    p1: Vector,
    p2: Vector,
    p3: Vector,
    u0: float = 0.0,
    v0: float = 0.0,
    u1: float = 1.0,
    v1: float = 1.0,
    smooth: bool = False,
    collect_verts: Optional[List[bmesh.types.BMVert]] = None,
):
    try:
        vs = [bm.verts.new(p) for p in (p0, p1, p2, p3)]
        f = bm.faces.new(vs)
        f.material_index = mat_idx
        f.smooth = smooth
        coords = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        for loop, uv in zip(f.loops, coords):
            loop[uv_layer].uv = uv
        if collect_verts is not None:
            collect_verts.extend(vs)
    except ValueError:
        pass


def _add_tri_uv(
    bm: bmesh.types.BMesh,
    uv_layer,
    mat_idx: int,
    p0: Vector,
    p1: Vector,
    p2: Vector,
    uv0: Tuple[float, float],
    uv1: Tuple[float, float],
    uv2: Tuple[float, float],
    smooth: bool = False,
):
    try:
        vs = [bm.verts.new(p0), bm.verts.new(p1), bm.verts.new(p2)]
        f = bm.faces.new(vs)
        f.material_index = mat_idx
        f.smooth = smooth
        for loop, uv in zip(f.loops, (uv0, uv1, uv2)):
            loop[uv_layer].uv = uv
    except ValueError:
        pass


def _add_box_uv(
    bm: bmesh.types.BMesh,
    uv_layer,
    mat_idx: int,
    origin: Vector,
    u_axis: Vector,
    v_axis: Vector,
    w_axis: Vector,
    size_u: float,
    size_v: float,
    size_w: float,
):
    """Add an oriented 3D box with clean real-metre UV0 and strictly outward normals (handles LH & RH frames)."""
    if size_u <= 1e-4 or size_v <= 1e-4 or size_w <= 1e-4:
        return
    corners = []
    for dw in (0.0, size_w):
        for dv in (0.0, size_v):
            for du in (0.0, size_u):
                corners.append(bm.verts.new(origin + u_axis * du + v_axis * dv + w_axis * dw))
    # Right-handed outward CCW quads: (u x v) . w > 0
    quads = [
        ((0, 2, 3, 1), (0, 0), (0, size_v), (size_u, size_v), (size_u, 0)),   # -w
        ((4, 5, 7, 6), (0, 0), (size_u, 0), (size_u, size_v), (0, size_v)),   # +w
        ((0, 1, 5, 4), (0, 0), (size_u, 0), (size_u, size_w), (0, size_w)),   # -v
        ((2, 6, 7, 3), (0, 0), (0, size_w), (size_u, size_w), (size_u, 0)),   # +v
        ((0, 4, 6, 2), (0, 0), (0, size_w), (size_v, size_w), (size_v, 0)),   # -u
        ((1, 3, 7, 5), (0, 0), (size_v, 0), (size_v, size_w), (0, size_w)),   # +u
    ]
    is_left_handed = u_axis.cross(v_axis).dot(w_axis) < 0.0
    for idxs, *uvs in quads:
        if is_left_handed:
            idxs = idxs[::-1]
            uvs = uvs[::-1]
        try:
            f = bm.faces.new([corners[i] for i in idxs])
            f.material_index = mat_idx
            f.smooth = False
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv
        except ValueError:
            pass


# ---------------------------------------------------------------------------
# Building typology & material index assignment
# ---------------------------------------------------------------------------
MAT_WALL = 0
MAT_PLINTH = 1
MAT_TRIM = 2
MAT_CORNICE = 3
MAT_ROOF_FLAT = 4
MAT_ROOF_PITCHED = 5
MAT_GLASS = 6
MAT_FRAME = 7
MAT_INT_COOL = 8
MAT_INT_WARM = 9
MAT_INT_SUNLIT = 10
MAT_INT_LAMP = 11
MAT_BLIND = 12
MAT_CURTAIN = 13
MAT_DOOR = 14
MAT_GARAGE = 15
MAT_AWNING = 16
MAT_APRON = 17
MAT_CHIMNEY = 18
MAT_HVAC = 19
MAT_STORE_WALL = 20
MAT_STORE_WALL_ALT = 21
MAT_STORE_CEIL_LIT = 22
MAT_STORE_WOOD = 23
MAT_STORE_SIGN = 24
MAT_FIRE_ESCAPE = 25
MAT_WATER_TOWER = 26


def _classify_building(bldg: dict, area_m2: float) -> Tuple[tuple, bool]:
    """Pick authentic SF architectural palette & commercial storefront flag from footprint/height/use."""
    bid = str(bldg.get("id", "0"))
    h = _stable_hash(bid)
    use = (bldg.get("use_type") or "").lower()
    height_m = max(3.4, float(bldg.get("height_m") or 9.0))
    raw_fl = bldg.get("floors")
    floors = max(1, int(raw_fl) if raw_fl is not None else int(round(height_m / 3.2)))

    comm_tokens = ("comm", "comr", "como", "comh", "commercial", "retail", "office", "mixed", "shop", "bakery", "industrial")
    is_explicit_comm = any(k in use for k in comm_tokens)
    is_unknown_or_world = ("world" in use) or ("unknown" in use) or (use == "")
    is_apt_or_condo = ("apart" in use) or ("condo" in use) or ("mres" in use)

    if is_explicit_comm:
        pool = [s for s in SF_WALL_SPECS if s[8] in ("commercial", "modern")] if floors >= 5 else [s for s in SF_WALL_SPECS if s[8] == "commercial"]
        spec = pool[h % len(pool)]
        return spec, True

    if floors >= 6:
        # 6+ storey SF mid/high-rise apartment or tower (e.g. Nob Hill / Russian Hill / Marina)
        if is_apt_or_condo:
            pool = [s for s in SF_WALL_SPECS if s[8] in ("commercial", "modern") or s[0] in ("stucco_cream", "stucco_sand", "stucco_slate")]
        else:
            pool = [s for s in SF_WALL_SPECS if s[8] in ("modern", "commercial")]
        spec = pool[h % len(pool)]
        return spec, (not is_apt_or_condo) or ((h % 3) == 0)

    if is_unknown_or_world:
        # World-only & unclassified SF buildings: deterministic realistic mix of residential rowhouses + mixed-use corners!
        if area_m2 >= 420.0 or floors >= 4:
            pool = [s for s in SF_WALL_SPECS if s[8] in ("commercial", "modern")]
            spec = pool[h % len(pool)]
            return spec, (spec[8] == "commercial" or (h % 2 == 0))
        if floors >= 3 and area_m2 >= 180.0 and (h % 3 == 0):
            pool = [s for s in SF_WALL_SPECS if s[8] == "commercial"]
            return pool[h % len(pool)], True
        pool = [s for s in SF_WALL_SPECS if s[8] == "residential"]
        return pool[h % len(pool)], False

    # Residential / Apartment / Condo (1-5 floors)
    if is_apt_or_condo and floors >= 3:
        pool = [s for s in SF_WALL_SPECS if s[8] == "commercial" or s[0].startswith("stucco_") or s[0] in ("clapboard_olive", "clapboard_bluegrey", "clapboard_charcoal")]
        spec = pool[h % len(pool)]
        is_comm = (spec[8] == "commercial") and ((h % 3) == 0)
        return spec, is_comm

    pool = [s for s in SF_WALL_SPECS if s[8] == "residential"]
    return pool[h % len(pool)], False


# ---------------------------------------------------------------------------
# Recessed Window & Storefront Unit (with localized warm pendant lamps & depth!)
# ---------------------------------------------------------------------------
def _emit_recessed_window_unit(
    bm: bmesh.types.BMesh,
    uv_layer,
    q_bl: Vector,
    t_dir: Vector,
    up_z: Vector,
    out_n: Vector,
    ow: float,
    oh: float,
    recess_d: float,
    room_d: float,
    win_hash: int,
    is_storefront: bool = False,
    add_sill_lintel: bool = True,
    add_divided_upper: bool = False,
    simple_lod: bool = False,
    is_masonry: bool = False,
    is_clapboard: bool = False,
    sill_proj: float = 0.055,
):
    """Emit a recessed SF architectural window or lived-in commercial storefront bay."""
    in_n = -out_n
    q_br = q_bl + t_dir * ow
    q_tr = q_br + up_z * oh
    q_tl = q_bl + up_z * oh
    r_off = in_n * recess_d

    # Wall reveals (strictly outward/opening-facing normals!)
    _add_quad_uv(bm, uv_layer, MAT_WALL, q_bl, q_bl + r_off, q_tl + r_off, q_tl, 0.0, 0.0, recess_d, oh)
    _add_quad_uv(bm, uv_layer, MAT_WALL, q_br + r_off, q_br, q_tr, q_tr + r_off, 0.0, 0.0, recess_d, oh)
    _add_quad_uv(bm, uv_layer, MAT_TRIM if is_masonry else MAT_WALL, q_tl + r_off, q_tr + r_off, q_tr, q_tl, 0.0, 0.0, ow, recess_d)
    _add_quad_uv(bm, uv_layer, MAT_TRIM, q_bl, q_br, q_br + r_off, q_bl + r_off, 0.0, 0.0, ow, recess_d)

    # Exterior trim: sleek cast-stone sill & lintel on masonry, OR classic painted wood casing on clapboard/stucco!
    if add_sill_lintel and not simple_lod:
        sill_h = 0.082 if is_masonry else 0.068
        lintel_h = 0.120 if is_masonry else 0.095
        eff_sill_proj = min(sill_proj, 0.052)
        eff_lintel_proj = min(sill_proj, 0.045)
        _add_box_uv(
            bm, uv_layer, MAT_TRIM,
            q_bl - t_dir * 0.055 - up_z * sill_h + in_n * 0.025,
            t_dir, up_z, out_n,
            ow + 0.11, sill_h, eff_sill_proj + 0.025,
        )
        _add_box_uv(
            bm, uv_layer, MAT_TRIM,
            q_tl - t_dir * 0.055 + in_n * 0.025,
            t_dir, up_z, out_n,
            ow + 0.11, lintel_h, eff_lintel_proj + 0.025,
        )
        # Classic SF painted wood side-casing trim boards on clapboard & stucco residential facades (NOT blocky stone!)
        if (not is_masonry) and (not is_storefront) and (is_clapboard or (win_hash % 3 != 0)):
            cw = 0.068
            cp = 0.024
            _add_box_uv(bm, uv_layer, MAT_TRIM, q_bl - t_dir * cw + in_n * 0.01, t_dir, up_z, out_n, cw, oh, cp + 0.01)
            _add_box_uv(bm, uv_layer, MAT_TRIM, q_br + in_n * 0.01, t_dir, up_z, out_n, cw, oh, cp + 0.01)

    # Window sash frame + double-hung depth offset / storefront multi-pane mullions
    ft = 0.058 if not is_storefront else 0.062
    if not simple_lod:
        s_front = r_off + out_n * 0.044
        _add_quad_uv(bm, uv_layer, MAT_FRAME, q_bl + s_front, q_br + s_front, q_br + up_z * ft + s_front, q_bl + up_z * ft + s_front, 0.0, 0.0, ow, ft)
        _add_quad_uv(bm, uv_layer, MAT_FRAME, q_tl - up_z * ft + s_front, q_tr - up_z * ft + s_front, q_tr + s_front, q_tl + s_front, 0.0, 0.0, ow, ft)
        _add_quad_uv(bm, uv_layer, MAT_FRAME, q_bl + up_z * ft + s_front, q_bl + t_dir * ft + up_z * ft + s_front, q_tl + t_dir * ft - up_z * ft + s_front, q_tl - up_z * ft + s_front, 0.0, 0.0, ft, max(0.05, oh - 2.0 * ft))
        _add_quad_uv(bm, uv_layer, MAT_FRAME, q_br - t_dir * ft + up_z * ft + s_front, q_br + up_z * ft + s_front, q_tr - up_z * ft + s_front, q_tr - t_dir * ft - up_z * ft + s_front, 0.0, 0.0, ft, max(0.05, oh - 2.0 * ft))
        _add_quad_uv(bm, uv_layer, MAT_FRAME, q_bl + t_dir * ft + up_z * ft + r_off, q_br - t_dir * ft + up_z * ft + r_off, q_br - t_dir * ft + up_z * ft + s_front, q_bl + t_dir * ft + up_z * ft + s_front, 0.0, 0.0, ow, 0.044)
        _add_quad_uv(bm, uv_layer, MAT_FRAME, q_tl + t_dir * ft - up_z * ft + s_front, q_tr - t_dir * ft - up_z * ft + s_front, q_tr - t_dir * ft - up_z * ft + r_off, q_tl + t_dir * ft - up_z * ft + r_off, 0.0, 0.0, ow, 0.044)

        if is_storefront:
            # Multi-pane SF commercial storefront vertical mullions (~1.2 m rhythm) + horizontal transom bar
            n_panes = max(1, min(4, int(round(ow / 1.25))))
            for pk in range(1, n_panes):
                mu = ow * (pk / n_panes) - 0.024
                _add_box_uv(bm, uv_layer, MAT_FRAME, q_bl + t_dir * mu + r_off, t_dir, up_z, out_n, 0.048, oh, 0.050)
            if oh > 1.75:
                tr_z = oh - 0.48
                _add_box_uv(bm, uv_layer, MAT_FRAME, q_bl + up_z * tr_z + r_off, t_dir, up_z, out_n, ow, 0.052, 0.050)
        else:
            # Classic SF double-hung meeting rail + upper sash muntin(s)
            mid_h = oh * 0.52
            _add_box_uv(bm, uv_layer, MAT_FRAME, q_bl + up_z * mid_h + r_off, t_dir, up_z, out_n, ow, 0.042, 0.044)
            if add_divided_upper and ow >= 0.68:
                n_munt = 2 if ow >= 1.25 else 1
                for mk in range(1, n_munt + 1):
                    mu0 = ow * (mk / (n_munt + 1)) - 0.015
                    _add_quad_uv(
                        bm, uv_layer, MAT_FRAME,
                        q_bl + t_dir * mu0 + up_z * (mid_h + 0.03) + s_front,
                        q_bl + t_dir * (mu0 + 0.030) + up_z * (mid_h + 0.03) + s_front,
                        q_bl + t_dir * (mu0 + 0.030) + up_z * (oh - ft) + s_front,
                        q_bl + t_dir * mu0 + up_z * (oh - ft) + s_front,
                        0.0, 0.0, 0.030, max(0.05, oh - mid_h - ft - 0.03),
                    )
    else:
        mid_h = oh * 0.52
        _add_quad_uv(
            bm, uv_layer, MAT_FRAME,
            q_bl + up_z * mid_h + r_off + out_n * 0.01,
            q_br + up_z * mid_h + r_off + out_n * 0.01,
            q_br + up_z * (mid_h + 0.048) + r_off + out_n * 0.01,
            q_bl + up_z * (mid_h + 0.048) + r_off + out_n * 0.01,
            0.0, 0.0, ow, 0.048,
        )

    # Physical Fresnel glazing pane
    g_off = in_n * (recess_d + 0.022)
    _add_quad_uv(bm, uv_layer, MAT_GLASS, q_bl + g_off, q_br + g_off, q_tr + g_off, q_tl + g_off, 0.0, 0.0, ow, oh)

    # Deep recessed textured interior room box (1.0..1.9 m deep)
    i_off = in_n * (recess_d + room_d)
    if is_storefront:
        swall_mat = MAT_STORE_WALL if (win_hash % 3 != 0) else MAT_STORE_WALL_ALT
        _add_quad_uv(bm, uv_layer, swall_mat, q_bl + i_off, q_br + i_off, q_tr + i_off, q_tl + i_off, 0.0, 0.0, ow, oh)
        if not simple_lod:
            _add_quad_uv(bm, uv_layer, swall_mat, q_bl + g_off, q_bl + i_off, q_tl + i_off, q_tl + g_off, 0.0, 0.0, room_d, oh)
            _add_quad_uv(bm, uv_layer, swall_mat, q_br + i_off, q_br + g_off, q_tr + g_off, q_tr + i_off, 0.0, 0.0, room_d, oh)
            _add_quad_uv(bm, uv_layer, MAT_APRON, q_bl + g_off, q_br + g_off, q_br + i_off, q_bl + i_off, 0.0, 0.0, ow, room_d)
            _add_quad_uv(bm, uv_layer, MAT_INT_COOL, q_tl + i_off, q_tr + i_off, q_tr + g_off, q_tl + g_off, 0.0, 0.0, ow, room_d)

            # Hanging warm 3000K pendant lamps suspended from ceiling (realistic local pools of shop light!)
            n_lamps = max(1, min(3, int(round(ow / 1.15))))
            lamp_d = recess_d + min(0.75, room_d * 0.45)
            cord_top = oh - 0.02
            shade_z = max(oh * 0.68, oh - 0.62)
            for lk in range(n_lamps):
                lu = ow * ((lk + 0.5) / n_lamps)
                lc_pt = q_bl + t_dir * lu + in_n * lamp_d
                # Thin suspension stem
                _add_box_uv(bm, uv_layer, MAT_FRAME, lc_pt - t_dir * 0.012 + up_z * (shade_z + 0.14) - in_n * 0.012, t_dir, up_z, out_n, 0.024, max(0.08, cord_top - shade_z - 0.14), 0.024)
                # Matte dark shade cap
                _add_box_uv(bm, uv_layer, MAT_FRAME, lc_pt - t_dir * 0.12 + up_z * (shade_z + 0.06) + in_n * 0.12, t_dir, up_z, out_n, 0.24, 0.09, 0.24)
                # Warm glowing 3000K bulb globe underneath shade!
                _add_box_uv(bm, uv_layer, MAT_STORE_CEIL_LIT, lc_pt - t_dir * 0.085 + up_z * (shade_z - 0.05) + in_n * 0.085, t_dir, up_z, out_n, 0.17, 0.11, 0.17)

            # Front display sill counter + rear multi-tier stocked wooden shelves + muted merchandise silhouettes
            cnt_h = min(0.78, oh * 0.30)
            cnt_d = min(0.42, room_d * 0.26)
            _add_box_uv(
                bm, uv_layer, MAT_STORE_WOOD,
                q_bl + t_dir * 0.10 + in_n * (recess_d + 0.36 + cnt_d),
                t_dir, up_z, out_n,
                max(0.25, ow - 0.20), cnt_h, cnt_d,
            )
            # Rear shelving tiers + varied low-poly stocked merchandise silhouettes (eliminates sterile empty boxes!)
            if oh >= 1.65:
                sh_in = in_n * (recess_d + room_d - 0.04)
                shelf_w = max(0.25, ow - 0.28)
                for si_idx, sh_frac in enumerate((0.40, 0.58, 0.74)):
                    sz = oh * sh_frac
                    _add_box_uv(
                        bm, uv_layer, MAT_STORE_WOOD,
                        q_bl + t_dir * 0.14 + up_z * sz + sh_in,
                        t_dir, up_z, out_n,
                        shelf_w, 0.042, 0.28,
                    )
                    # Stocked muted items (books/jars/boxes silhouettes) along each shelf
                    n_items = max(2, min(5, int(shelf_w // 0.38)))
                    for ik in range(n_items):
                        ih = win_hash + si_idx * 17 + ik * 31
                        if (ih % 4) == 0:
                            continue  # natural gaps between stocked items
                        iw = 0.14 + (ih % 3) * 0.06
                        iht = 0.16 + ((ih // 3) % 4) * 0.055
                        iu = 0.18 + (ik + 0.22) * (shelf_w / n_items)
                        if iu + iw < ow - 0.16:
                            imat = (MAT_TRIM, MAT_STORE_SIGN, MAT_DOOR, MAT_CURTAIN)[ih % 4]
                            _add_box_uv(
                                bm, uv_layer, imat,
                                q_bl + t_dir * iu + up_z * (sz + 0.042) + sh_in,
                                t_dir, up_z, out_n,
                                iw, min(iht, oh * 0.14), 0.16,
                            )

            # Interior partial partition column on wide shop bays (>= 2.6 m) for rich parallax depth
            if ow >= 2.6:
                pu = ow * (0.36 if (win_hash % 2 == 0) else 0.64)
                _add_box_uv(
                    bm, uv_layer, swall_mat,
                    q_bl + t_dir * pu + in_n * (recess_d + room_d - 0.12),
                    t_dir, up_z, out_n,
                    0.22, oh - 0.04, room_d * 0.42,
                )

            # Framed interior cafe menu / poster art card (ZERO brand text/logos!)
            if (win_hash % 10) < 7 and ow >= 1.15 and oh >= 1.45:
                card_w = min(0.58, ow * 0.26)
                card_h = min(0.72, oh * 0.32)
                card_u0 = ow * (0.14 if (win_hash % 2 == 0) else (0.86 - card_w / ow))
                card_z0 = oh * 0.36
                c_off = in_n * (recess_d + 0.24)
                _add_quad_uv(
                    bm, uv_layer, MAT_STORE_SIGN,
                    q_bl + t_dir * card_u0 + up_z * card_z0 + c_off,
                    q_bl + t_dir * (card_u0 + card_w) + up_z * card_z0 + c_off,
                    q_bl + t_dir * (card_u0 + card_w) + up_z * (card_z0 + card_h) + c_off,
                    q_bl + t_dir * card_u0 + up_z * (card_z0 + card_h) + c_off,
                    0.0, 0.0, card_w, card_h,
                )
        return

    # Residential / Office interior room
    rm_sel = win_hash % 15
    if rm_sel in (0, 1, 2):
        room_mat = MAT_INT_LAMP
    elif rm_sel in (3, 4, 5):
        room_mat = MAT_INT_SUNLIT
    elif rm_sel in (6, 7, 8, 9):
        room_mat = MAT_INT_WARM
    else:
        room_mat = MAT_INT_COOL

    _add_quad_uv(bm, uv_layer, room_mat, q_bl + i_off, q_br + i_off, q_tr + i_off, q_tl + i_off, 0.0, 0.0, ow, oh)
    if not simple_lod:
        side_mat = MAT_INT_WARM if room_mat in (MAT_INT_LAMP, MAT_INT_SUNLIT) else MAT_INT_COOL
        _add_quad_uv(bm, uv_layer, MAT_INT_COOL, q_tl + i_off, q_tr + i_off, q_tr + g_off, q_tl + g_off, 0.0, 0.0, ow, room_d)
        _add_quad_uv(bm, uv_layer, MAT_STORE_WOOD, q_bl + g_off, q_br + g_off, q_br + i_off, q_bl + i_off, 0.0, 0.0, ow, room_d)
        _add_quad_uv(bm, uv_layer, side_mat, q_bl + g_off, q_bl + i_off, q_tl + i_off, q_tl + g_off, 0.0, 0.0, room_d, oh)
        _add_quad_uv(bm, uv_layer, side_mat, q_br + i_off, q_br + g_off, q_tr + g_off, q_tr + i_off, 0.0, 0.0, room_d, oh)
        # Subtle lived-in warm interior table/pendant lamp or framed art on ~25% of residential rooms
        if room_mat == MAT_INT_LAMP and ow >= 0.70 and oh >= 1.0:
            lm_u = ow * (0.35 if (win_hash % 2 == 0) else 0.65)
            _add_box_uv(
                bm, uv_layer, MAT_STORE_CEIL_LIT,
                q_bl + t_dir * (lm_u - 0.07) + up_z * (oh * 0.72) + in_n * (recess_d + room_d * 0.58),
                t_dir, up_z, out_n,
                0.14, 0.12, 0.14,
            )

    if simple_lod:
        if ((win_hash // 7) % 10) < 5:
            drop_frac = (0.25, 0.45, 0.65, 0.80)[(win_hash // 13) % 4]
            c_drop = max(0.18, oh * drop_frac)
            b_off = in_n * (recess_d + 0.10)
            _add_quad_uv(
                bm, uv_layer, MAT_BLIND,
                q_bl + t_dir * 0.04 + up_z * (oh - c_drop) + b_off,
                q_br - t_dir * 0.04 + up_z * (oh - c_drop) + b_off,
                q_br - t_dir * 0.04 + up_z * (oh - 0.04) + b_off,
                q_bl + t_dir * 0.04 + up_z * (oh - 0.04) + b_off,
                0.0, 0.0, max(0.1, ow - 0.08), c_drop,
            )
        return

    # Varied lived-in residential blinds / parted curtains / lower cafe curtain!
    treat_sel = (win_hash // 7) % 10
    if treat_sel in (0, 1, 2, 3, 4):
        fracs = (0.18, 0.32, 0.48, 0.64, 0.78, 0.86)
        drop_frac = fracs[(win_hash // 13) % len(fracs)]
        c_drop = max(0.18, oh * drop_frac)
        b_off = in_n * (recess_d + 0.10)
        _add_quad_uv(
            bm, uv_layer, MAT_BLIND,
            q_bl + t_dir * 0.04 + up_z * (oh - c_drop) + b_off,
            q_br - t_dir * 0.04 + up_z * (oh - c_drop) + b_off,
            q_br - t_dir * 0.04 + up_z * (oh - 0.04) + b_off,
            q_bl + t_dir * 0.04 + up_z * (oh - 0.04) + b_off,
            0.0, 0.0, max(0.1, ow - 0.08), c_drop,
        )
    elif treat_sel in (5, 6, 7):
        curt_w = min(ow * 0.34, max(0.18, ow * (0.22 + 0.06 * ((win_hash // 17) % 3))))
        c_off = in_n * (recess_d + 0.11)
        _add_quad_uv(
            bm, uv_layer, MAT_CURTAIN,
            q_bl + t_dir * 0.04 + up_z * 0.05 + c_off,
            q_bl + t_dir * (0.04 + curt_w) + up_z * 0.05 + c_off,
            q_bl + t_dir * (0.04 + curt_w) + up_z * (oh - 0.04) + c_off,
            q_bl + t_dir * 0.04 + up_z * (oh - 0.04) + c_off,
            0.0, 0.0, curt_w, oh - 0.09,
        )
        _add_quad_uv(
            bm, uv_layer, MAT_CURTAIN,
            q_br - t_dir * (0.04 + curt_w) + up_z * 0.05 + c_off,
            q_br - t_dir * 0.04 + up_z * 0.05 + c_off,
            q_br - t_dir * 0.04 + up_z * (oh - 0.04) + c_off,
            q_br - t_dir * (0.04 + curt_w) + up_z * (oh - 0.04) + c_off,
            0.0, 0.0, curt_w, oh - 0.09,
        )
    elif treat_sel == 8:
        # Classic SF lower half-curtain / privacy cafe drape
        c_h = oh * 0.44
        c_off = in_n * (recess_d + 0.11)
        _add_quad_uv(
            bm, uv_layer, MAT_CURTAIN,
            q_bl + t_dir * 0.04 + up_z * 0.04 + c_off,
            q_br - t_dir * 0.04 + up_z * 0.04 + c_off,
            q_br - t_dir * 0.04 + up_z * (0.04 + c_h) + c_off,
            q_bl + t_dir * 0.04 + up_z * (0.04 + c_h) + c_off,
            0.0, 0.0, max(0.1, ow - 0.08), c_h,
        )


# ---------------------------------------------------------------------------
# Classic San Francisco Protruding 3D Bay Window (Angled 3-sided OR Boxed)
# ---------------------------------------------------------------------------
def _emit_sf_bay_window(
    bm: bmesh.types.BMesh,
    uv_layer,
    p_a: Vector,
    t_dir: Vector,
    up_z: Vector,
    out_n: Vector,
    u0: float,
    u1: float,
    fz0: float,
    fz1: float,
    base_z: float,
    bay_depth: float,
    angled: bool,
    bay_hash: int,
    divided_upper: bool,
    is_top_bay: bool = True,
    is_bottom_bay: bool = True,
):
    """Emit a watertight protruding 3D SF bay window (`u0..u1`, `fz0..fz1`, `bay_depth` outward).

    Vertically stacked multi-storey bays connect cleanly floor-to-floor (full height `fz0..fz1`)
    with corbel soffit on the bottom-most bay and overhanging crown cornice on the top-most bay!
    """
    bw = u1 - u0
    bh = fz1 - fz0
    if bw < 1.80 or bh < 1.90:
        return

    splay = min(bay_depth * 0.92, bw * 0.24) if angled else 0.0
    q0_xy = p_a + t_dir * u0
    q1_xy = p_a + t_dir * (u0 + splay) + out_n * bay_depth
    q2_xy = p_a + t_dir * (u1 - splay) + out_n * bay_depth
    q3_xy = p_a + t_dir * u1

    spandrel_bot = fz0 + (0.06 if is_bottom_bay else 0.0)
    sill_z = fz0 + 0.70
    head_z = fz1 - 0.34
    cornice_bot = fz1 - 0.16

    # Watertight bottom soffit (on bottom bay) & top roof cap (on top bay)
    b0, b1, b2, b3 = [q + up_z * spandrel_bot for q in (q0_xy, q1_xy, q2_xy, q3_xy)]
    t0, t1, t2, t3 = [q + up_z * fz1 for q in (q0_xy, q1_xy, q2_xy, q3_xy)]
    if is_bottom_bay:
        _add_quad_uv(bm, uv_layer, MAT_CORNICE, b0, b3, b2, b1, 0.0, 0.0, bw, bay_depth)
    if is_top_bay:
        _add_quad_uv(bm, uv_layer, MAT_CORNICE, t0, t1, t2, t3, 0.0, 0.0, bw, bay_depth)

    faces_pts = [
        (q0_xy, q1_xy, "left"),
        (q1_xy, q2_xy, "front"),
        (q2_xy, q3_xy, "right"),
    ]
    for fi_idx, (fa, fb, side_name) in enumerate(faces_pts):
        f_vec = fb - fa
        f_len = f_vec.length
        if f_len < 0.20:
            continue
        ft_dir = f_vec / f_len
        f_out = Vector((ft_dir.y, -ft_dir.x, 0.0))
        if f_out.dot(out_n) < -0.5:
            f_out = -f_out

        # Molded lower belt apron & projecting crown cornice on each bay face
        apron_proj = 0.085 if is_bottom_bay else 0.055
        _add_box_uv(
            bm, uv_layer, MAT_TRIM,
            fa + up_z * (spandrel_bot - (0.06 if is_bottom_bay else 0.02)) - f_out * 0.02,
            ft_dir, up_z, f_out,
            f_len, 0.13, apron_proj,
        )
        crown_proj = 0.13 if is_top_bay else 0.075
        _add_box_uv(
            bm, uv_layer, MAT_CORNICE,
            fa + up_z * cornice_bot - f_out * 0.02,
            ft_dir, up_z, f_out,
            f_len, 0.17, crown_proj,
        )
        # Molded sill rail across bay face just beneath window sills + recessed decorative spandrel panel border
        _add_box_uv(
            bm, uv_layer, MAT_TRIM,
            fa + up_z * (sill_z - 0.065) - f_out * 0.01,
            ft_dir, up_z, f_out,
            f_len, 0.065, 0.048,
        )
        if side_name == "front":
            # Corner colonnettes framing front bay panel
            _add_box_uv(bm, uv_layer, MAT_TRIM, fa + up_z * spandrel_bot - f_out * 0.02, ft_dir, up_z, f_out, 0.09, fz1 - spandrel_bot, 0.065)
            _add_box_uv(bm, uv_layer, MAT_TRIM, fb - ft_dir * 0.09 + up_z * spandrel_bot - f_out * 0.02, ft_dir, up_z, f_out, 0.09, fz1 - spandrel_bot, 0.065)
            # Decorative raised apron panel frame on bay spandrel
            if f_len >= 1.1:
                _add_box_uv(bm, uv_layer, MAT_TRIM, fa + ft_dir * 0.18 + up_z * (spandrel_bot + 0.14), ft_dir, up_z, f_out, f_len - 0.36, max(0.18, sill_z - spandrel_bot - 0.28), 0.026)

        margin = 0.14 if side_name == "front" else 0.10
        avail_w = f_len - 2.0 * margin
        if avail_w < 0.34 or head_z <= sill_z + 0.55:
            _add_quad_uv(
                bm, uv_layer, MAT_WALL,
                fa + up_z * spandrel_bot, fb + up_z * spandrel_bot,
                fb + up_z * fz1, fa + up_z * fz1,
                0.0, spandrel_bot - base_z, f_len, fz1 - base_z,
            )
            continue

        if side_name == "front" and avail_w >= 1.55:
            gap = 0.12
            sub_w = (avail_w - gap) * 0.5
            sub_spans = [(margin, margin + sub_w), (margin + sub_w + gap, margin + avail_w)]
        else:
            sub_spans = [(margin, f_len - margin)]

        cur_s = 0.0
        for si, (su0, su1) in enumerate(sub_spans):
            if su0 > cur_s + 0.01:
                _add_quad_uv(
                    bm, uv_layer, MAT_WALL,
                    fa + ft_dir * cur_s + up_z * spandrel_bot,
                    fa + ft_dir * su0 + up_z * spandrel_bot,
                    fa + ft_dir * su0 + up_z * fz1,
                    fa + ft_dir * cur_s + up_z * fz1,
                    cur_s, spandrel_bot - base_z, su0, fz1 - base_z,
                )
            _add_quad_uv(
                bm, uv_layer, MAT_WALL,
                fa + ft_dir * su0 + up_z * spandrel_bot,
                fa + ft_dir * su1 + up_z * spandrel_bot,
                fa + ft_dir * su1 + up_z * sill_z,
                fa + ft_dir * su0 + up_z * sill_z,
                su0, spandrel_bot - base_z, su1, sill_z - base_z,
            )
            _add_quad_uv(
                bm, uv_layer, MAT_WALL,
                fa + ft_dir * su0 + up_z * head_z,
                fa + ft_dir * su1 + up_z * head_z,
                fa + ft_dir * su1 + up_z * fz1,
                fa + ft_dir * su0 + up_z * fz1,
                su0, head_z - base_z, su1, fz1 - base_z,
            )
            _emit_recessed_window_unit(
                bm, uv_layer,
                fa + ft_dir * su0 + up_z * sill_z,
                ft_dir, up_z, f_out,
                su1 - su0, head_z - sill_z,
                recess_d=0.11,
                room_d=0.78 if side_name == "front" else 0.40,
                win_hash=bay_hash + fi_idx * 23 + si * 11,
                is_storefront=False,
                add_sill_lintel=False,
                add_divided_upper=divided_upper and (side_name == "front"),
            )
            cur_s = su1

        if f_len - cur_s > 0.01:
            _add_quad_uv(
                bm, uv_layer, MAT_WALL,
                fa + ft_dir * cur_s + up_z * spandrel_bot,
                fa + ft_dir * f_len + up_z * spandrel_bot,
                fa + ft_dir * f_len + up_z * fz1,
                fa + ft_dir * cur_s + up_z * fz1,
                cur_s, spandrel_bot - base_z, f_len, fz1 - base_z,
            )

    if spandrel_bot > fz0 + 0.005:
        _add_quad_uv(
            bm, uv_layer, MAT_WALL,
            q0_xy + up_z * fz0, q3_xy + up_z * fz0,
            q3_xy + up_z * spandrel_bot, q0_xy + up_z * spandrel_bot,
            u0, fz0 - base_z, u1, spandrel_bot - base_z,
        )


# ---------------------------------------------------------------------------
# Iconic SF External Wrought-Iron Fire Escape (multi-storey masonry/stucco!)
# ---------------------------------------------------------------------------
def _emit_sf_fire_escape(
    bm: bmesh.types.BMesh,
    uv_layer,
    p_a: Vector,
    t_dir: Vector,
    up_z: Vector,
    out_n: Vector,
    u_center: float,
    width_m: float,
    floor_zs: List[float],
    top_z: float,
    parapet_h: float,
):
    """Emit an iconic San Francisco black wrought-iron external fire escape across upper floors.

    Strictly called ONLY for `floor_zs` >= `edge_hi_z + 3.25 m` and clear of neighbors & bay windows.
    """
    if len(floor_zs) < 1:
        return
    u0 = u_center - width_m * 0.5
    depth = 0.72
    rail_h = 0.94

    for idx, fz in enumerate(floor_zs):
        plat_z = fz + 0.14
        orig = p_a + t_dir * u0 + up_z * plat_z

        # Outer steel perimeter deck beams + 2 support cross-bars + slender grated slats
        _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, orig + out_n * (depth - 0.055), t_dir, up_z, out_n, width_m, 0.065, 0.055)
        _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, orig, t_dir, up_z, out_n, 0.055, 0.065, depth)
        _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, orig + t_dir * (width_m - 0.055), t_dir, up_z, out_n, 0.055, 0.065, depth)
        # 3 longitudinal floor grating bars (crisp silhouette from street level, ultra-lean tris!)
        for frac in (0.25, 0.50, 0.75):
            _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, orig + out_n * (depth * frac - 0.015) + up_z * 0.03, t_dir, up_z, out_n, width_m, 0.025, 0.030)

        # Diagonal steel knee-brackets anchoring balcony back into masonry wall
        for bu in (u0 + 0.18, u0 + width_m - 0.22):
            p_wall = p_a + t_dir * bu + up_z * (plat_z - 0.42)
            p_tip = p_a + t_dir * bu + up_z * plat_z + out_n * (depth - 0.08)
            bv = p_tip - p_wall
            bl = bv.length
            bd = bv / max(bl, 1e-4)
            bu_up = bd.cross(t_dir)
            if bu_up.z < 0.0:
                bu_up = -bu_up
            bu_up.normalize()
            _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, p_wall, bd, bu_up, t_dir, bl, 0.036, 0.036)

        # Front & side top/bottom railing bars
        _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, orig + out_n * (depth - 0.036) + up_z * rail_h, t_dir, up_z, out_n, width_m, 0.036, 0.036)
        _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, orig + out_n * (depth - 0.030) + up_z * (rail_h * 0.48), t_dir, up_z, out_n, width_m, 0.024, 0.024)
        _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, orig + up_z * rail_h, t_dir, up_z, out_n, 0.036, 0.036, depth)
        _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, orig + t_dir * (width_m - 0.036) + up_z * rail_h, t_dir, up_z, out_n, 0.036, 0.036, depth)

        # Crisp vertical iron pickets along front railing (~0.30 m spacing)
        n_pickets = max(4, min(11, int(round(width_m / 0.30))))
        for pk in range(n_pickets + 1):
            pu = u0 + width_m * (pk / n_pickets)
            pw = 0.032 if pk in (0, n_pickets) else 0.018
            _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, p_a + t_dir * (pu - pw * 0.5) + out_n * (depth - 0.032) + up_z * (plat_z + 0.04), t_dir, up_z, out_n, pw, rail_h - 0.04, pw)

        # Diagonal inclined iron ladder stringers connecting balcony `idx` -> `idx + 1`
        if idx + 1 < len(floor_zs):
            next_z = floor_zs[idx + 1] + 0.18
            if idx % 2 == 0:
                lu0, lu1 = u0 + 0.32, u0 + width_m - 0.32
            else:
                lu0, lu1 = u0 + width_m - 0.32, u0 + 0.32
            p_lo = p_a + t_dir * lu0 + out_n * (depth * 0.56) + up_z * (plat_z + 0.06)
            p_hi = p_a + t_dir * lu1 + out_n * (depth * 0.56) + up_z * next_z
            lv = p_hi - p_lo
            ll = lv.length
            if ll > 0.6:
                ld = lv / ll
                lu_n = ld.cross(out_n).normalized()
                for off_o in (-0.16, 0.16):
                    _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, p_lo + out_n * off_o, ld, lu_n, out_n, ll, 0.042, 0.022)
                # Diagonal handrail bar parallel to stair stringer
                _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, p_lo + out_n * 0.16 + up_z * 0.72, ld, lu_n, out_n, ll, 0.026, 0.026)

    # Gooseneck roof-access ladder climbing from top balcony up & over parapet
    top_bal_z = floor_zs[-1] + 0.16
    lad_top = top_z + parapet_h + 0.55
    if lad_top > top_bal_z + 0.8:
        lu_lad = u0 + width_m * 0.5
        for side_o in (-0.18, 0.18):
            _add_box_uv(
                bm, uv_layer, MAT_FIRE_ESCAPE,
                p_a + t_dir * (lu_lad + side_o) + out_n * 0.24 + up_z * top_bal_z,
                t_dir, up_z, out_n,
                0.026, lad_top - top_bal_z, 0.026,
            )
        # Gooseneck return bar over parapet
        _add_box_uv(
            bm, uv_layer, MAT_FIRE_ESCAPE,
            p_a + t_dir * (lu_lad - 0.18) + up_z * (lad_top - 0.03),
            t_dir, up_z, out_n,
            0.39, 0.030, 0.28,
        )


# ---------------------------------------------------------------------------
# Curved-Arc Grouping Helper
# ---------------------------------------------------------------------------
def _identify_curved_runs(
    n: int,
    seg_lens: List[float],
    out_ns: List[Vector],
) -> Dict[int, Tuple[int, float, float]]:
    """Group contiguous short curved segments (`seg_len < 2.2`, gentle bend `dot >= 0.85`)."""
    is_short = [seg_lens[i] < 2.2 for i in range(n)]
    visited = [False] * n
    edge_run: Dict[int, Tuple[int, float, float]] = {}
    run_id = 0

    for i in range(n):
        if not is_short[i] or visited[i]:
            continue
        start = i
        steps = 0
        while steps < n:
            prev = (start - 1) % n
            if not is_short[prev] or visited[prev] or out_ns[prev].dot(out_ns[start]) < 0.85:
                break
            start = prev
            steps += 1
        chain = [start]
        visited[start] = True
        cur = start
        while len(chain) < n:
            nxt = (cur + 1) % n
            if not is_short[nxt] or visited[nxt] or out_ns[cur].dot(out_ns[nxt]) < 0.85:
                break
            chain.append(nxt)
            visited[nxt] = True
            cur = nxt
        total_arc = sum(seg_lens[e] for e in chain)
        s = 0.0
        for e in chain:
            edge_run[e] = (run_id, s, total_arc)
            s += seg_lens[e]
        run_id += 1
    return edge_run


# ---------------------------------------------------------------------------
# Pitched Roofs & Rooftop Silhouettes (Skylights, Chimneys, HVAC, Penthouses, Water Towers)
# ---------------------------------------------------------------------------
def _emit_pitched_roof(
    bm: bmesh.types.BMesh,
    uv_layer,
    fp: List[Tuple[float, float]],
    top_z: float,
    roof_mat_idx: int,
    h: int,
    allow_eave_overhang: bool = False,
    self_idx: int = -1,
    all_aabbs: Optional[List[Tuple[float, float, float, float]]] = None,
    all_fps: Optional[List[List[Tuple[float, float]]]] = None,
    all_top_zs: Optional[List[float]] = None,
) -> bool:
    """Add a clean gabled or hipped roof on compact rectangular-ish 1-2 story residential homes.

    Strictly stays inside footprint (`+0.05 m` inset) whenever neighbors are nearby AND verifies
    every OBB eave corner/midpoint against neighbor footprints so pitched roofs NEVER penetrate
    adjacent SF rowhouses (Gate N1)!
    """
    u_dir, v_dir, u_min, u_max, v_min, v_max, fill = _compute_obb(fp)
    len_u = u_max - u_min
    len_v = v_max - v_min
    short_span = min(len_u, len_v)
    long_span = max(len_u, len_v)
    if fill < 0.80 or short_span < 4.0 or long_span > 22.0 or (long_span / max(short_span, 0.1)) > 3.1:
        return False

    if len_u >= len_v:
        r_axis, s_axis = u_dir, v_dir
        r0, r1, s0, s1 = u_min, u_max, v_min, v_max
    else:
        r_axis, s_axis = v_dir, -u_dir
        r0, r1, s0, s1 = v_min, v_max, -u_max, -u_min

    span = s1 - s0
    length = r1 - r0
    rise = max(1.25, min(2.40, span * 0.26))
    wall_eave_z = top_z + 0.06
    ridge_z = wall_eave_z + rise
    s_mid = 0.5 * (s0 + s1)
    up_z = Vector((0.0, 0.0, 1.0))

    def pt(rv: float, sv: float, zv: float) -> Vector:
        return r_axis * rv + s_axis * sv + up_z * zv

    def _eaves_clear_of_neighbors(r0c: float, r1c: float, s0c: float, s1c: float, pad_m: float) -> bool:
        if all_aabbs is None or all_fps is None or all_top_zs is None:
            return True
        r_mid = 0.5 * (r0c + r1c)
        eave_probes = [
            pt(r0c, s0c, 0.0), pt(r1c, s0c, 0.0), pt(r1c, s1c, 0.0), pt(r0c, s1c, 0.0),
            pt(r_mid, s0c, 0.0), pt(r_mid, s1c, 0.0), pt(r0c, s_mid, 0.0), pt(r1c, s_mid, 0.0),
        ]
        for bi, (bx0, by0, bx1, by1) in enumerate(all_aabbs):
            if bi == self_idx or not all_fps[bi]:
                continue
            if (all_top_zs[bi] + 0.90) < (top_z - 0.50):
                continue
            fp_b = all_fps[bi]
            for ep in eave_probes:
                if bx0 - (pad_m + 0.08) <= ep.x <= bx1 + (pad_m + 0.08) and by0 - (pad_m + 0.08) <= ep.y <= by1 + (pad_m + 0.08):
                    if _point_in_poly(ep.x, ep.y, fp_b) or _min_dist_point_to_poly_edges(ep.x, ep.y, fp_b) < pad_m:
                        return False
        return True

    # Detached homes (>= 0.55 m clear): genuine 0.28 m overhanging eaves + 0.24 m gable rakes!
    # Tight SF rowhouses: fall back cleanly to strict inset (+0.05 / -0.04) -> Gate N1 0/0!
    has_overhang = False
    if allow_eave_overhang:
        s_ov_c, r_ov_c = 0.28, 0.24
        if _eaves_clear_of_neighbors(r0 - r_ov_c, r1 + r_ov_c, s0 - s_ov_c, s1 + s_ov_c, pad_m=0.20):
            s0_e, s1_e = s0 - s_ov_c, s1 + s_ov_c
            r0_e, r1_e = r0 - r_ov_c, r1 + r_ov_c
            has_overhang = True

    if not has_overhang:
        s0_e, s1_e = s0 + 0.05, s1 - 0.05
        r0_e, r1_e = r0 + 0.04, r1 - 0.04
        if not _eaves_clear_of_neighbors(r0_e, r1_e, s0_e, s1_e, pad_m=0.06):
            return False

    eff_len = max(0.5, r1_e - r0_e)
    eff_span = max(0.5, s1_e - s0_e)
    slope_tan = rise / max(0.5 * span, 0.5)
    eave_z = (wall_eave_z - slope_tan * 0.28) if has_overhang else wall_eave_z

    is_hipped = (h % 2 == 0) and (length >= span * 1.15)
    slope_len = math.hypot(0.5 * eff_span, ridge_z - eave_z)

    if is_hipped:
        hip_inset = min(eff_len * 0.34, eff_span * 0.48)
        rr0 = r0_e + hip_inset
        rr1 = r1_e - hip_inset
        c00 = pt(r0_e, s0_e, eave_z)
        c10 = pt(r1_e, s0_e, eave_z)
        c11 = pt(r1_e, s1_e, eave_z)
        c01 = pt(r0_e, s1_e, eave_z)
        rd0 = pt(rr0, s_mid, ridge_z)
        rd1 = pt(rr1, s_mid, ridge_z)
        _add_quad_uv(bm, uv_layer, roof_mat_idx, c00, c10, rd1, rd0, 0.0, 0.0, eff_len, slope_len)
        _add_quad_uv(bm, uv_layer, roof_mat_idx, c11, c01, rd0, rd1, 0.0, 0.0, eff_len, slope_len)
        _add_tri_uv(bm, uv_layer, roof_mat_idx, c01, c00, rd0, (0.0, 0.0), (eff_span, 0.0), (eff_span * 0.5, slope_len))
        _add_tri_uv(bm, uv_layer, roof_mat_idx, c10, c11, rd1, (0.0, 0.0), (eff_span, 0.0), (eff_span * 0.5, slope_len))
        _add_box_uv(bm, uv_layer, MAT_CORNICE, rd0 - s_axis * 0.07, r_axis, up_z, s_axis, max(0.2, rr1 - rr0), 0.08, 0.14)
        if has_overhang:
            # All 4 watertight overhanging soffit boards, fascia trim & dark metal rain gutters!
            _add_box_uv(bm, uv_layer, MAT_TRIM, pt(r0_e, s0_e, eave_z - 0.03), r_axis, up_z, s_axis, eff_len, 0.035, 0.34)
            _add_box_uv(bm, uv_layer, MAT_TRIM, pt(r0_e, s1 - 0.06, eave_z - 0.03), r_axis, up_z, s_axis, eff_len, 0.035, 0.34)
            _add_box_uv(bm, uv_layer, MAT_TRIM, pt(r0_e, s0_e, eave_z - 0.03), r_axis, up_z, s_axis, 0.30, 0.035, eff_span)
            _add_box_uv(bm, uv_layer, MAT_TRIM, pt(r1 - 0.06, s0_e, eave_z - 0.03), r_axis, up_z, s_axis, 0.30, 0.035, eff_span)
            _add_box_uv(bm, uv_layer, MAT_TRIM, pt(r0_e, s0_e, eave_z - 0.14), r_axis, up_z, s_axis, 0.035, 0.15, eff_span)
            _add_box_uv(bm, uv_layer, MAT_TRIM, pt(r1_e - 0.035, s0_e, eave_z - 0.14), r_axis, up_z, s_axis, 0.035, 0.15, eff_span)
            _add_box_uv(bm, uv_layer, MAT_FRAME, pt(r0_e - 0.075, s0_e - 0.06, eave_z - 0.10), r_axis, up_z, s_axis, 0.075, 0.085, eff_span + 0.12)
            _add_box_uv(bm, uv_layer, MAT_FRAME, pt(r1_e, s0_e - 0.06, eave_z - 0.10), r_axis, up_z, s_axis, 0.075, 0.085, eff_span + 0.12)
    else:
        c00 = pt(r0_e, s0_e, eave_z)
        c10 = pt(r1_e, s0_e, eave_z)
        c11 = pt(r1_e, s1_e, eave_z)
        c01 = pt(r0_e, s1_e, eave_z)
        rd0 = pt(r0_e, s_mid, ridge_z)
        rd1 = pt(r1_e, s_mid, ridge_z)
        _add_quad_uv(bm, uv_layer, roof_mat_idx, c00, c10, rd1, rd0, 0.0, 0.0, eff_len, slope_len)
        _add_quad_uv(bm, uv_layer, roof_mat_idx, c11, c01, rd0, rd1, 0.0, 0.0, eff_len, slope_len)
        g_r0 = r0 + 0.015
        g_r1 = r1 - 0.015
        g_s0 = s0 + 0.015
        g_s1 = s1 - 0.015
        g00, g01, gr0 = pt(g_r0, g_s0, wall_eave_z - 0.08), pt(g_r0, g_s1, wall_eave_z - 0.08), pt(g_r0, s_mid, ridge_z)
        g10, g11, gr1 = pt(g_r1, g_s0, wall_eave_z - 0.08), pt(g_r1, g_s1, wall_eave_z - 0.08), pt(g_r1, s_mid, ridge_z)
        _add_tri_uv(bm, uv_layer, MAT_WALL, g01, g00, gr0, (0.0, 0.0), (span, 0.0), (span * 0.5, rise))
        _add_tri_uv(bm, uv_layer, MAT_WALL, g10, g11, gr1, (0.0, 0.0), (span, 0.0), (span * 0.5, rise))
        # Framed attic louver vent on both gable ends!
        vent_z = wall_eave_z + rise * 0.38
        _add_box_uv(bm, uv_layer, MAT_TRIM, pt(g_r0 - 0.028, s_mid - 0.28, vent_z - 0.05), s_axis, up_z, r_axis, 0.56, 0.44, 0.045)
        _add_box_uv(bm, uv_layer, MAT_FRAME, pt(g_r0 - 0.036, s_mid - 0.22, vent_z), s_axis, up_z, r_axis, 0.44, 0.34, 0.045)
        _add_box_uv(bm, uv_layer, MAT_TRIM, pt(g_r1 - 0.017, s_mid - 0.28, vent_z - 0.05), s_axis, up_z, r_axis, 0.56, 0.44, 0.045)
        _add_box_uv(bm, uv_layer, MAT_FRAME, pt(g_r1 - 0.009, s_mid - 0.22, vent_z), s_axis, up_z, r_axis, 0.44, 0.34, 0.045)
        _add_box_uv(bm, uv_layer, MAT_CORNICE, rd0 - s_axis * 0.07, r_axis, up_z, s_axis, eff_len, 0.08, 0.14)

        if has_overhang:
            # Horizontal painted-wood gable frieze / belly-band trim breaking up blank stucco gables!
            _add_box_uv(bm, uv_layer, MAT_TRIM, pt(g_r0 - 0.032, g_s0, top_z - 0.12), s_axis, up_z, r_axis, g_s1 - g_s0, 0.14, 0.038)
            _add_box_uv(bm, uv_layer, MAT_TRIM, pt(g_r1 - 0.006, g_s0, top_z - 0.12), s_axis, up_z, r_axis, g_s1 - g_s0, 0.14, 0.038)
            # Watertight horizontal eave soffits under both side overhangs
            _add_box_uv(bm, uv_layer, MAT_TRIM, pt(r0_e, s0_e, eave_z - 0.03), r_axis, up_z, s_axis, eff_len, 0.035, 0.34)
            _add_box_uv(bm, uv_layer, MAT_TRIM, pt(r0_e, s1 - 0.06, eave_z - 0.03), r_axis, up_z, s_axis, eff_len, 0.035, 0.34)
            # Crisp sloped painted-wood gable bargeboards / rake trim + gable-overhang soffit rafters on BOTH ends!
            for g_end_r, g_in_r in ((r0_e, r0 + 0.04), (r1_e - 0.045, r1 - 0.04)):
                rake_w = abs(g_in_r - g_end_r) + 0.045
                rake_r0 = min(g_end_r, g_in_r)
                for s_edge, s_sgn in ((s0_e, 1.0), (s1_e, -1.0)):
                    p_lo = pt(g_end_r, s_edge, eave_z)
                    p_hi = pt(g_end_r, s_mid, ridge_z)
                    sv_vec = p_hi - p_lo
                    sv_len = sv_vec.length
                    if sv_len > 0.2:
                        sv_dir = sv_vec / sv_len
                        sv_n = sv_dir.cross(r_axis)
                        if sv_n.z < 0.0:
                            sv_n = -sv_n
                        sv_n.normalize()
                        # Outer rake bargeboard fascia (0.16 m deep, 0.045 m thick)
                        _add_box_uv(bm, uv_layer, MAT_TRIM, p_lo - sv_n * 0.16, sv_dir, sv_n, r_axis, sv_len, 0.17, 0.045)
                        # Under-roof gable overhang soffit board
                        _add_box_uv(bm, uv_layer, MAT_TRIM, pt(rake_r0, s_edge, eave_z) - sv_n * 0.04, sv_dir, sv_n, r_axis, sv_len, 0.04, rake_w)

    # Eave fascia boards along both sides + dark metal rain gutters when overhanging!
    fascia_mat = MAT_TRIM if has_overhang else MAT_CORNICE
    _add_box_uv(bm, uv_layer, fascia_mat, pt(r0_e, s0_e, eave_z - 0.14), r_axis, up_z, s_axis, eff_len, 0.16, 0.038)
    _add_box_uv(bm, uv_layer, fascia_mat, pt(r0_e, s1_e - 0.038, eave_z - 0.14), r_axis, up_z, s_axis, eff_len, 0.16, 0.038)
    if has_overhang:
        _add_box_uv(bm, uv_layer, MAT_FRAME, pt(r0_e, s0_e - 0.075, eave_z - 0.10), r_axis, up_z, s_axis, eff_len, 0.085, 0.075)
        _add_box_uv(bm, uv_layer, MAT_FRAME, pt(r0_e, s1_e, eave_z - 0.10), r_axis, up_z, s_axis, eff_len, 0.085, 0.075)
    return True


def _find_safe_roof_spots(
    fp: List[Tuple[float, float]],
    margin_m: float,
    max_spots: int = 5,
) -> List[Tuple[float, float]]:
    """Find interior 2D points strictly inside `fp` with `>= margin_m` clearance to every edge."""
    xs = [p[0] for p in fp]
    ys = [p[1] for p in fp]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)

    cands = [(cx, cy)]
    for fx in (0.30, 0.50, 0.70, 0.22, 0.78):
        for fy in (0.30, 0.50, 0.70, 0.22, 0.78):
            cands.append((min_x + (max_x - min_x) * fx, min_y + (max_y - min_y) * fy))

    spots: List[Tuple[float, float]] = []
    for x, y in cands:
        if len(spots) >= max_spots:
            break
        if any(math.hypot(x - sx, y - sy) < 2.6 for sx, sy in spots):
            continue
        if _point_in_poly(x, y, fp) and _min_dist_point_to_poly_edges(x, y, fp) >= margin_m:
            spots.append((x, y))
    return spots


def _emit_rooftop_water_tower(
    bm: bmesh.types.BMesh,
    uv_layer,
    center_xy: Vector,
    roof_z: float,
    u_dir: Vector,
    v_dir: Vector,
):
    """Emit an iconic SF elevated cedar-stave rooftop water tower on 5+ storey masonry/apartment roofs."""
    up_z = Vector((0.0, 0.0, 1.0))
    leg_h = 1.45
    tank_r = 1.15
    tank_h = 2.45
    cap_h = 0.85

    # 4 steel trestle legs + cross-brace ring
    for sx in (-0.72, 0.72):
        for sy in (-0.72, 0.72):
            lp = center_xy + u_dir * sx + v_dir * sy + up_z * roof_z
            _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, lp - u_dir * 0.06 - v_dir * 0.06, u_dir, up_z, v_dir, 0.12, leg_h + 0.10, 0.12)
    _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, center_xy - u_dir * 0.90 - v_dir * 0.90 + up_z * (roof_z + leg_h), u_dir, up_z, v_dir, 1.80, 0.12, 1.80)

    # 10-sided cedar stave cylinder + conical roof cap (smooth-shaded cylinder walls!)
    n_seg = 10
    z_tb = roof_z + leg_h + 0.12
    z_tt = z_tb + tank_h
    ring_b = [center_xy + up_z * z_tb + u_dir * (tank_r * math.cos(2 * math.pi * k / n_seg)) + v_dir * (tank_r * math.sin(2 * math.pi * k / n_seg)) for k in range(n_seg)]
    ring_t = [p + up_z * tank_h for p in ring_b]
    peak = center_xy + up_z * (z_tt + cap_h)
    seg_w = 2.0 * math.pi * tank_r / n_seg
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        _add_quad_uv(bm, uv_layer, MAT_WATER_TOWER, ring_b[k], ring_b[kn], ring_t[kn], ring_t[k], k * seg_w, 0.0, (k + 1) * seg_w, tank_h, smooth=True)
        _add_tri_uv(bm, uv_layer, MAT_ROOF_PITCHED, ring_t[k], ring_t[kn], peak, (0.0, 0.0), (seg_w, 0.0), (seg_w * 0.5, math.hypot(tank_r, cap_h)), smooth=False)


def _emit_rooftop_silhouettes(
    bm: bmesh.types.BMesh,
    uv_layer,
    fp: List[Tuple[float, float]],
    roof_z: float,
    floors: int,
    area_m2: float,
    is_commercial: bool,
    has_pitched_roof: bool,
    h: int,
):
    """Add authentic SF rooftop silhouettes (skylights, chimneys, HVAC units, stair penthouses, water towers)."""
    u_dir, v_dir, _, _, _, _, _ = _compute_obb(fp)
    up_z = Vector((0.0, 0.0, 1.0))

    if has_pitched_roof:
        spots = _find_safe_roof_spots(fp, margin_m=1.4, max_spots=1)
        if spots:
            sx, sy = spots[0]
            ch_h = 2.65 + (h % 3) * 0.25
            ch_mat = MAT_CHIMNEY if (h % 2 == 0) else MAT_WALL
            orig = Vector((sx, sy, roof_z)) - u_dir * 0.28 - v_dir * 0.28
            _add_box_uv(bm, uv_layer, ch_mat, orig, u_dir, up_z, v_dir, 0.56, ch_h, 0.56)
            _add_box_uv(bm, uv_layer, MAT_CORNICE, orig - u_dir * 0.04 - v_dir * 0.04 + up_z * ch_h, u_dir, up_z, v_dir, 0.64, 0.10, 0.64)
        return

    spots = _find_safe_roof_spots(fp, margin_m=1.65, max_spots=5)
    if not spots:
        spots = _find_safe_roof_spots(fp, margin_m=1.05, max_spots=2)
    if not spots:
        return

    water_tower_placed = False
    for idx, (sx, sy) in enumerate(spots):
        p0 = Vector((sx, sy, roof_z))
        if idx == 0 and (floors >= 3 or area_m2 >= 200.0):
            if _min_dist_point_to_poly_edges(sx, sy, fp) >= 2.2:
                pw, pd, ph = 2.4, 3.0, 2.30
                orig = p0 - u_dir * (pw * 0.5) - v_dir * (pd * 0.5)
                _add_box_uv(bm, uv_layer, MAT_WALL, orig, u_dir, up_z, v_dir, pw, ph, pd)
                _add_box_uv(bm, uv_layer, MAT_CORNICE, orig - u_dir * 0.06 - v_dir * 0.06 + up_z * ph, u_dir, up_z, v_dir, pw + 0.12, 0.12, pd + 0.12)
                _add_box_uv(bm, uv_layer, MAT_FRAME, orig + u_dir * 0.75 + v_dir * pd, u_dir, up_z, v_dir, 0.90, 2.0, 0.05)
                continue
        if (not water_tower_placed) and floors >= 5 and area_m2 >= 220.0 and ((h % 3) != 2) and _min_dist_point_to_poly_edges(sx, sy, fp) >= 2.0:
            _emit_rooftop_water_tower(bm, uv_layer, Vector((sx, sy, 0.0)), roof_z, u_dir, v_dir)
            water_tower_placed = True
            continue
        if idx == 1 and (not is_commercial or (h % 2 == 0)):
            # Iconic SF raised skylight curb + pitched glazed skylight top (super recognizable on hill views!)
            sk_w = 1.45 + (h % 3) * 0.25
            sk_d = 1.15 + ((h // 3) % 2) * 0.25
            sk_h = 0.42
            orig = p0 - u_dir * (sk_w * 0.5) - v_dir * (sk_d * 0.5)
            _add_box_uv(bm, uv_layer, MAT_TRIM, orig, u_dir, up_z, v_dir, sk_w, sk_h, sk_d)
            # Glazed pitched hip cap on skylight
            c00 = orig + up_z * sk_h
            c10 = orig + u_dir * sk_w + up_z * sk_h
            c11 = orig + u_dir * sk_w + v_dir * sk_d + up_z * sk_h
            c01 = orig + v_dir * sk_d + up_z * sk_h
            ridge0 = orig + u_dir * (sk_w * 0.22) + v_dir * (sk_d * 0.5) + up_z * (sk_h + 0.26)
            ridge1 = orig + u_dir * (sk_w * 0.78) + v_dir * (sk_d * 0.5) + up_z * (sk_h + 0.26)
            _add_quad_uv(bm, uv_layer, MAT_GLASS, c00, c10, ridge1, ridge0, 0.0, 0.0, sk_w, sk_d)
            _add_quad_uv(bm, uv_layer, MAT_GLASS, c11, c01, ridge0, ridge1, 0.0, 0.0, sk_w, sk_d)
            _add_tri_uv(bm, uv_layer, MAT_FRAME, c01, c00, ridge0, (0, 0), (1, 0), (0.5, 1))
            _add_tri_uv(bm, uv_layer, MAT_FRAME, c10, c11, ridge1, (0, 0), (1, 0), (0.5, 1))
            continue
        if is_commercial or floors >= 3 or (idx >= 2 and (h + idx) % 2 == 0):
            hw = 1.25 + ((h + idx) % 3) * 0.25
            hd = 0.95 + ((h + idx) % 2) * 0.25
            hh = 0.88 + ((h + idx) % 3) * 0.14
            orig = p0 - u_dir * (hw * 0.5) - v_dir * (hd * 0.5)
            _add_box_uv(bm, uv_layer, MAT_HVAC, orig, u_dir, up_z, v_dir, hw, hh, hd)
            _add_box_uv(bm, uv_layer, MAT_FRAME, orig + u_dir * 0.15 + up_z * 0.18 - v_dir * 0.02, u_dir, up_z, v_dir, hw - 0.30, hh - 0.34, 0.03)
        else:
            ch_h = 1.25 + ((h + idx) % 3) * 0.22
            ch_mat = MAT_CHIMNEY if ((h + idx) % 2 == 0) else MAT_WALL
            orig = p0 - u_dir * 0.28 - v_dir * 0.28
            _add_box_uv(bm, uv_layer, ch_mat, orig, u_dir, up_z, v_dir, 0.56, ch_h, 0.56)
            _add_box_uv(bm, uv_layer, MAT_CORNICE, orig - u_dir * 0.04 - v_dir * 0.04 + up_z * ch_h, u_dir, up_z, v_dir, 0.64, 0.09, 0.64)
            _add_box_uv(bm, uv_layer, MAT_HVAC, p0 + u_dir * 0.65, u_dir, up_z, v_dir, 0.09, 0.68, 0.09)


# ---------------------------------------------------------------------------
# Entry Steps & Gentle Terrain-Conforming Driveway Apron Helpers
# ---------------------------------------------------------------------------
def _emit_driveway_apron(
    bm: bmesh.types.BMesh,
    uv_layer,
    p_a: Vector,
    t_dir: Vector,
    out_n: Vector,
    u0: float,
    u1: float,
    z_start: float,
    d_end: float,
    street_query: _StreetSurfaceQuery,
    top_z: float,
    skirt_z: float,
):
    """Emit a gentle, terrain-conforming concrete driveway apron (`<= 11%` grade) with buried curb skirts."""
    up_z = Vector((0.0, 0.0, 1.0))
    au0 = u0 - 0.12
    au1 = u1 + 0.12
    aw = au1 - au0
    n_steps = max(2, min(6, int(math.ceil(d_end / 0.85))))
    ds = [d_end * (k / n_steps) for k in range(n_steps + 1)]

    zs_l: List[float] = []
    zs_r: List[float] = []
    for idx, d in enumerate(ds):
        if idx == 0:
            zs_l.append(z_start)
            zs_r.append(z_start)
            continue
        pl = p_a + t_dir * au0 + out_n * d
        pr = p_a + t_dir * au1 + out_n * d
        zl = street_query.sample_height(pl.x, pl.y, top_z)
        zr = street_query.sample_height(pr.x, pr.y, top_z)
        lift = 0.008 if idx == n_steps else 0.020
        zs_l.append((zl + lift) if zl is not None else zs_l[-1])
        zs_r.append((zr + lift) if zr is not None else zs_r[-1])

    bot_z = min(skirt_z, min(zs_l + zs_r) - 1.2)
    for k in range(n_steps):
        d0, d1 = ds[k], ds[k + 1]
        p00 = p_a + t_dir * au0 + out_n * d0 + up_z * zs_l[k]
        p10 = p_a + t_dir * au1 + out_n * d0 + up_z * zs_r[k]
        p11 = p_a + t_dir * au1 + out_n * d1 + up_z * zs_r[k + 1]
        p01 = p_a + t_dir * au0 + out_n * d1 + up_z * zs_l[k + 1]
        _add_quad_uv(bm, uv_layer, MAT_APRON, p00, p01, p11, p10, 0.0, d0, aw, d1)
        b00 = p_a + t_dir * au0 + out_n * d0 + up_z * bot_z
        b10 = p_a + t_dir * au1 + out_n * d0 + up_z * bot_z
        b01 = p_a + t_dir * au0 + out_n * d1 + up_z * bot_z
        b11 = p_a + t_dir * au1 + out_n * d1 + up_z * bot_z
        _add_quad_uv(bm, uv_layer, MAT_PLINTH, b00, b01, p01, p00, d0, 0.0, d1, max(0.3, zs_l[k] - bot_z))
        _add_quad_uv(bm, uv_layer, MAT_PLINTH, b11, b10, p10, p11, d0, 0.0, d1, max(0.3, zs_r[k] - bot_z))
    f0 = p_a + t_dir * au0 + out_n * d_end + up_z * zs_l[-1]
    f1 = p_a + t_dir * au1 + out_n * d_end + up_z * zs_r[-1]
    fb0 = p_a + t_dir * au0 + out_n * d_end + up_z * bot_z
    fb1 = p_a + t_dir * au1 + out_n * d_end + up_z * bot_z
    _add_quad_uv(bm, uv_layer, MAT_PLINTH, fb0, fb1, f1, f0, 0.0, 0.0, aw, max(0.3, zs_l[-1] - bot_z))


def _emit_entry_stoop_steps(
    bm: bmesh.types.BMesh,
    uv_layer,
    p_a: Vector,
    t_dir: Vector,
    out_n: Vector,
    u0: float,
    u1: float,
    door_z0: float,
    ground_z: float,
    max_proj_m: float,
    skirt_z: float,
):
    """Build 2-4 grounded concrete SF entry stoop steps + complete iron handrails strictly within `max_proj_m`."""
    dz = door_z0 - ground_z
    if dz <= 0.14 or max_proj_m < 0.45:
        return
    up_z = Vector((0.0, 0.0, 1.0))
    n_steps = max(2, min(4, int(round(dz / 0.175))))
    riser = dz / n_steps
    tread = min(0.28, (max_proj_m - 0.16) / n_steps)
    if tread < 0.18:
        return
    sw = (u1 - u0) + 0.24
    su0 = u0 - 0.12
    total_run = n_steps * tread
    step_bot = min(skirt_z, ground_z - 0.65)

    for s in range(n_steps):
        step_top = door_z0 - s * riser
        step_d = (s + 1) * tread
        _add_box_uv(
            bm, uv_layer, MAT_APRON,
            p_a + t_dir * su0 + up_z * step_bot,
            t_dir, up_z, out_n,
            sw, step_top - step_bot, step_d,
        )

    add_iron_rails = (dz >= 0.46) and (total_run >= 0.48)
    rail_h = 0.86
    for side_u in (su0 - 0.10, su0 + sw):
        for s in range(n_steps):
            c_top = door_z0 - s * riser + 0.10
            c_d0 = s * tread
            c_len = tread + (0.04 if s == n_steps - 1 else 0.0)
            _add_box_uv(
                bm, uv_layer, MAT_PLINTH,
                p_a + t_dir * side_u + out_n * c_d0 + up_z * step_bot,
                t_dir, up_z, out_n,
                0.10, c_top - step_bot, c_len,
            )

        if not add_iron_rails:
            continue

        post_u = side_u + 0.032
        bot_d = total_run - 0.06
        top_d = 0.06
        z_bot_base = ground_z + riser * 0.5 + 0.08
        z_top_base = door_z0 + 0.08
        z_bot_top = z_bot_base + rail_h
        z_top_top = z_top_base + rail_h

        _add_box_uv(bm, uv_layer, MAT_FRAME, p_a + t_dir * post_u + out_n * bot_d + up_z * z_bot_base, t_dir, up_z, out_n, 0.036, rail_h, 0.036)
        _add_box_uv(bm, uv_layer, MAT_FRAME, p_a + t_dir * post_u + out_n * top_d + up_z * z_top_base, t_dir, up_z, out_n, 0.036, rail_h, 0.036)
        mid_d = 0.5 * (bot_d + top_d)
        mid_base = 0.5 * (z_bot_base + z_top_base)
        _add_box_uv(bm, uv_layer, MAT_FRAME, p_a + t_dir * (post_u + 0.008) + out_n * mid_d + up_z * mid_base, t_dir, up_z, out_n, 0.022, rail_h, 0.022)

        p_bot = p_a + t_dir * (post_u - 0.005) + out_n * (bot_d + 0.04) + up_z * z_bot_top
        p_top = p_a + t_dir * (post_u - 0.005) + out_n * top_d + up_z * z_top_top
        r_vec = p_top - p_bot
        r_len = r_vec.length
        r_dir = r_vec / max(r_len, 1e-4)
        r_up = r_dir.cross(t_dir)
        if r_up.z < 0.0:
            r_up = -r_up
        r_up.normalize()
        _add_box_uv(bm, uv_layer, MAT_FRAME, p_bot - r_up * 0.042, r_dir, r_up, t_dir, r_len, 0.042, 0.046)
        _add_box_uv(bm, uv_layer, MAT_FRAME, p_bot - up_z * 0.38 - r_up * 0.028, r_dir, r_up, t_dir, r_len, 0.028, 0.034)
        _add_box_uv(
            bm, uv_layer, MAT_FRAME,
            p_a + t_dir * (post_u - 0.005) + up_z * (z_top_top - 0.042),
            t_dir, up_z, out_n,
            0.046, 0.042, top_d + 0.03,
        )


# ---------------------------------------------------------------------------
# Gate N1: Exact 3D Neighbor & Self-Concave Projection Clearance Engine
# ---------------------------------------------------------------------------
def _neighbor_occlusion_height(
    pt_xy: Vector,
    out_n: Vector,
    self_idx: int,
    all_aabbs: List[Tuple[float, float, float, float]],
    all_fps: List[List[Tuple[float, float]]],
    all_top_zs: List[float],
    check_dists: Tuple[float, ...] = (0.20, 0.55, 0.85),
) -> float:
    """Return max `top_z` of any neighbor building within `check_dists` outward, or `-1e9` if clear."""
    max_z = -1e9
    for d in check_dists:
        qx = pt_xy.x + out_n.x * d
        qy = pt_xy.y + out_n.y * d
        for bi, (x0, y0, x1, y1) in enumerate(all_aabbs):
            if bi == self_idx or not all_fps[bi]:
                continue
            if x0 - 0.25 <= qx <= x1 + 0.25 and y0 - 0.25 <= qy <= y1 + 0.25:
                if _point_in_poly(qx, qy, all_fps[bi]) or _min_dist_point_to_poly_edges(qx, qy, all_fps[bi]) < 0.30:
                    if all_top_zs[bi] > max_z:
                        max_z = all_top_zs[bi]
    return max_z


def _clip_seg_to_range(
    a0: float, b0: float, a1: float, b1: float, lo: float, hi: float
) -> Optional[Tuple[float, float]]:
    """Clip 2D segment `(a0, b0) -> (a1, b1)` to `a in [lo, hi]`; return `(b_lo, b_hi)` or None."""
    da = a1 - a0
    t0, t1 = 0.0, 1.0
    if abs(da) < 1e-12:
        if a0 < lo or a0 > hi:
            return None
    else:
        ta = (lo - a0) / da
        tb = (hi - a0) / da
        if ta > tb:
            ta, tb = tb, ta
        t0 = max(t0, ta)
        t1 = min(t1, tb)
        if t1 < t0:
            return None
    db = b1 - b0
    v0 = b0 + t0 * db
    v1 = b0 + t1 * db
    return (v0, v1) if v0 <= v1 else (v1, v0)


def _exact_box_clear_depth(
    p_a: Vector,
    t_dir: Vector,
    out_n: Vector,
    u0: float,
    u1: float,
    z0: float,
    z1: float,
    self_idx: int,
    all_aabbs: List[Tuple[float, float, float, float]],
    all_fps: List[List[Tuple[float, float]]],
    all_base_zs: List[float],
    all_top_zs: List[float],
    max_probe_m: float = 3.60,
    edge_len: Optional[float] = None,
) -> float:
    """Exact Gate N1 clear outward distance `d <= max_probe_m` for strip `[u0, u1] x [0, d] x [z0, z1]`.

    Analytically clips every overlapping-Z neighbor polygon (and concave self-polygon) in local
    `(u, w)` wall coordinates so flush side-by-side SF rowhouses NEVER falsely block street-facing
    cornices/bays/awnings while touching party walls, staggered neighbors, and narrow alleys return
    exact millimeter-accurate clearance!
    """
    if u1 <= u0 + 1e-4:
        return max_probe_m
    # Tiny 6 mm inset strictly at edge boundaries prevents flush side-touching rowhouses at w=0 from false-blocking
    u_lo = u0 + 0.006
    u_hi = u1 - 0.006
    if u_hi <= u_lo:
        u_lo = u_hi = 0.5 * (u0 + u1)

    p0 = p_a + t_dir * u0
    p1 = p_a + t_dir * u1
    sx0 = min(p0.x, p1.x, p0.x + out_n.x * max_probe_m, p1.x + out_n.x * max_probe_m) - 0.20
    sx1 = max(p0.x, p1.x, p0.x + out_n.x * max_probe_m, p1.x + out_n.x * max_probe_m) + 0.20
    sy0 = min(p0.y, p1.y, p0.y + out_n.y * max_probe_m, p1.y + out_n.y * max_probe_m) - 0.20
    sy1 = max(p0.y, p1.y, p0.y + out_n.y * max_probe_m, p1.y + out_n.y * max_probe_m) + 0.20

    ax, ay = float(p_a.x), float(p_a.y)
    tx, ty = float(t_dir.x), float(t_dir.y)
    nx, ny = float(out_n.x), float(out_n.y)

    # Dense interior probe points at w = +0.008 m catch any polygon fully enclosing the strip
    span = max(0.0, u_hi - u_lo)
    n_st = max(3, min(16, int(math.ceil(span / 1.2)) + 1))
    probe_pts = [
        (
            ax + tx * (u_lo + span * (k / max(1, n_st - 1))) + nx * 0.008,
            ay + ty * (u_lo + span * (k / max(1, n_st - 1))) + ny * 0.008,
        )
        for k in range(n_st)
    ]

    best_d = max_probe_m
    for bi, (bx0, by0, bx1, by1) in enumerate(all_aabbs):
        if bi == self_idx or not all_fps[bi]:
            continue
        if (all_top_zs[bi] + 0.90) < z0 or (all_base_zs[bi] - 4.0) > z1:
            continue
        if bx1 < sx0 or bx0 > sx1 or by1 < sy0 or by0 > sy1:
            continue
        fp_b = all_fps[bi]
        # 1. Check if strip at w = 8 mm already lies inside neighbor polygon
        for qx, qy in probe_pts:
            if bx0 <= qx <= bx1 and by0 <= qy <= by1 and _point_in_poly(qx, qy, fp_b):
                return 0.0
        # 2. Exact analytical segment clip of neighbor edges against u in [u_lo, u_hi]
        m = len(fp_b)
        loc = [((px - ax) * tx + (py - ay) * ty, (px - ax) * nx + (py - ay) * ny) for px, py in fp_b]
        for k in range(m):
            au, aw = loc[k]
            bu, bw = loc[(k + 1) % m]
            if (aw <= 0.006 and bw <= 0.006) or (aw >= best_d and bw >= best_d):
                continue
            wr = _clip_seg_to_range(au, aw, bu, bw, u_lo, u_hi)
            if wr is None:
                continue
            w_min, w_max = wr
            if w_max <= 0.006:
                continue
            if w_min <= 0.006:
                return 0.0
            if w_min < best_d:
                best_d = w_min

    # 3. Concave self-wall clearance (skip current edge plane w <= 0.025 m)
    self_fp = all_fps[self_idx] if 0 <= self_idx < len(all_fps) else []
    if len(self_fp) >= 5:
        m = len(self_fp)
        loc = [((px - ax) * tx + (py - ay) * ty, (px - ax) * nx + (py - ay) * ny) for px, py in self_fp]
        for k in range(m):
            au, aw = loc[k]
            bu, bw = loc[(k + 1) % m]
            if (aw <= 0.025 and bw <= 0.025) or (aw >= best_d and bw >= best_d):
                continue
            wr = _clip_seg_to_range(au, aw, bu, bw, u_lo, u_hi)
            if wr is None:
                continue
            w_min, w_max = wr
            if w_max <= 0.025:
                continue
            if w_min <= 0.025:
                return 0.0
            if w_min < best_d:
                best_d = w_min

    return max(0.0, best_d)


def _allowed_proj_from_clear(clear_m: float, max_probe_m: float = 3.60, safety_m: float = 0.038) -> float:
    """Convert raw clear distance to safe outward projection (half-gap when another building faces us)."""
    if clear_m >= max_probe_m - 0.05:
        return max_probe_m
    return max(0.0, 0.5 * clear_m - safety_m)


def _clear_u_subintervals(
    p_a: Vector,
    t_dir: Vector,
    out_n: Vector,
    u_start: float,
    u_end: float,
    z0: float,
    z1: float,
    req_clear_m: float,
    self_idx: int,
    all_aabbs: List[Tuple[float, float, float, float]],
    all_fps: List[List[Tuple[float, float]]],
    all_base_zs: List[float],
    all_top_zs: List[float],
    min_piece_m: float = 0.22,
) -> List[Tuple[float, float]]:
    """Subtract every neighbor/concave-self blocked `u`-interval within `w in [0.006, req_clear_m]`."""
    if u_end - u_start < min_piece_m:
        return []
    p0 = p_a + t_dir * u_start
    p1 = p_a + t_dir * u_end
    sx0 = min(p0.x, p1.x, p0.x + out_n.x * req_clear_m, p1.x + out_n.x * req_clear_m) - 0.20
    sx1 = max(p0.x, p1.x, p0.x + out_n.x * req_clear_m, p1.x + out_n.x * req_clear_m) + 0.20
    sy0 = min(p0.y, p1.y, p0.y + out_n.y * req_clear_m, p1.y + out_n.y * req_clear_m) - 0.20
    sy1 = max(p0.y, p1.y, p0.y + out_n.y * req_clear_m, p1.y + out_n.y * req_clear_m) + 0.20

    ax, ay = float(p_a.x), float(p_a.y)
    tx, ty = float(t_dir.x), float(t_dir.y)
    nx, ny = float(out_n.x), float(out_n.y)

    blocked: List[Tuple[float, float]] = []
    n_st = max(3, min(40, int(math.ceil((u_end - u_start) / 0.55)) + 1))
    st_us = [u_start + (u_end - u_start) * (k / max(1, n_st - 1)) for k in range(n_st)]

    for bi, (bx0, by0, bx1, by1) in enumerate(all_aabbs):
        if bi == self_idx or not all_fps[bi]:
            continue
        if (all_top_zs[bi] + 0.90) < z0 or (all_base_zs[bi] - 4.0) > z1:
            continue
        if bx1 < sx0 or bx0 > sx1 or by1 < sy0 or by0 > sy1:
            continue
        fp_b = all_fps[bi]
        m = len(fp_b)
        loc = [((px - ax) * tx + (py - ay) * ty, (px - ax) * nx + (py - ay) * ny) for px, py in fp_b]
        # 1. Clip neighbor edges into w in [0.006, req_clear_m]
        for k in range(m):
            au, aw = loc[k]
            bu, bw = loc[(k + 1) % m]
            ur = _clip_seg_to_range(aw, au, bw, bu, 0.006, req_clear_m)
            if ur is not None:
                blocked.append((ur[0] - 0.06, ur[1] + 0.06))
        # 2. Catch interior coverage when neighbor fully spans our wall at w = 1.5 cm
        step_u = (u_end - u_start) / max(1, n_st - 1)
        for su in st_us:
            qx = ax + tx * su + nx * 0.015
            qy = ay + ty * su + ny * 0.015
            if bx0 <= qx <= bx1 and by0 <= qy <= by1 and _point_in_poly(qx, qy, fp_b):
                blocked.append((su - step_u * 0.65, su + step_u * 0.65))

    # 3. Concave self-wall clipping in w in [0.03, req_clear_m]
    self_fp = all_fps[self_idx] if 0 <= self_idx < len(all_fps) else []
    if len(self_fp) >= 5:
        m = len(self_fp)
        loc = [((px - ax) * tx + (py - ay) * ty, (px - ax) * nx + (py - ay) * ny) for px, py in self_fp]
        for k in range(m):
            au, aw = loc[k]
            bu, bw = loc[(k + 1) % m]
            ur = _clip_seg_to_range(aw, au, bw, bu, 0.030, req_clear_m)
            if ur is not None:
                blocked.append((ur[0] - 0.06, ur[1] + 0.06))

    if not blocked:
        return [(u_start, u_end)]

    blocked.sort()
    merged: List[Tuple[float, float]] = [blocked[0]]
    for ba, bb in blocked[1:]:
        if ba <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], bb))
        else:
            merged.append((ba, bb))

    free: List[Tuple[float, float]] = []
    cur = u_start
    for ba, bb in merged:
        if bb <= cur:
            continue
        if ba >= u_end:
            break
        if ba > cur + min_piece_m:
            free.append((cur, min(ba, u_end)))
        cur = max(cur, bb)
        if cur >= u_end:
            break
    if u_end - cur >= min_piece_m:
        free.append((cur, u_end))
    return free


def _safe_opening_interior_depth(
    p_a: Vector,
    t_dir: Vector,
    in_n: Vector,
    u0: float,
    u1: float,
    fp: List[Tuple[float, float]],
    max_depth_m: float = 3.50,
    margin_m: float = 0.42,
) -> float:
    """Minimum safe inward room depth across `[u0, u1]` so interior rooms NEVER exit thin building wings."""
    n = len(fp)
    if n < 3:
        return max_depth_m
    dx, dy = float(in_n.x), float(in_n.y)
    dl = math.hypot(dx, dy)
    if dl < 1e-6:
        return max_depth_m
    dx /= dl
    dy /= dl

    # Project every boundary segment into the local opening rectangle.
    # A sliver or a re-entrant corner can pass between three sample rays.
    tx, ty = float(t_dir.x), float(t_dir.y)
    coords = [((x-p_a.x)*tx+(y-p_a.y)*ty, (x-p_a.x)*dx+(y-p_a.y)*dy) for x,y in fp]
    best_safe = max_depth_m
    for k,(u,v) in enumerate(coords):
        w,z = coords[k-1]
        if w < u:
            w,z,u,v = u,v,w,z
        if u > u1 + 0.003 or w < u0 - 0.003 or max(v,z) < 0.004:
            continue
        if w-u > 1e-7:
            a = min(1.,max(0.,(u0-0.003-u)/(w-u)))
            b = min(1.,max(0.,(u1+0.003-u)/(w-u)))
            va, vb = v+a*(z-v), v+b*(z-v)
        else:
            va,vb = v,z
        if max(va,vb) > 0.004:
            best_safe = min(best_safe, max(0.,min(va,vb)-margin_m))
    return best_safe


def _safe_inward_parapet_offset(
    pt_xy: Vector,
    m_vec: Vector,
    fp: List[Tuple[float, float]],
    target_d: float = 0.26,
) -> float:
    """Largest inward parapet offset `d <= target_d` whose entire segment `pt_xy - m_vec * [0..d]` stays inside `fp`.

    Prevents reflex/concave corner parapet returns (`pa_in_par`, `pa_in_rf`) from poking outside
    `fp` into adjacent taller SF rowhouses (Gate N1)!
    """
    for d in (target_d, 0.18, 0.12, 0.06, 0.025):
        if d > target_d + 1e-6:
            continue
        ok = True
        for frac in (0.25, 0.50, 0.75, 1.0):
            qx = pt_xy.x - m_vec.x * (d * frac)
            qy = pt_xy.y - m_vec.y * (d * frac)
            if not _point_in_poly(qx, qy, fp):
                ok = False
                break
        if ok:
            return d
    return 0.0


def _footprint_min_neighbor_dist(
    self_idx: int,
    all_aabbs: List[Tuple[float, float, float, float]],
    all_fps: List[List[Tuple[float, float]]],
    all_top_zs: List[float],
    z_check: float,
    max_probe: float = 0.60,
) -> float:
    """Min 2D clearance from footprint `self_idx` to any neighbor reaching `>= z_check`."""
    fp = all_fps[self_idx]
    if not fp:
        return max_probe
    x0, y0, x1, y1 = all_aabbs[self_idx]
    best = max_probe
    for bi, (bx0, by0, bx1, by1) in enumerate(all_aabbs):
        if bi == self_idx or not all_fps[bi]:
            continue
        if (all_top_zs[bi] + 0.85) < z_check:
            continue
        if bx1 < x0 - max_probe or bx0 > x1 + max_probe or by1 < y0 - max_probe or by0 > y1 + max_probe:
            continue
        fp_b = all_fps[bi]
        for px, py in fp:
            if _point_in_poly(px, py, fp_b):
                return 0.0
            d = _min_dist_point_to_poly_edges(px, py, fp_b)
            if d < best:
                best = d
    return best


def audit_stage2_building_overlaps(
    collection: bpy.types.Collection,
    raw_footprints: Optional[Dict[str, List[Tuple[float, float]]]] = None,
    inset_m: float = 0.015,
) -> dict:
    """Gate N1 helper (usable by `@integrator`): detect any 3D Stage 2 building-vs-building penetrations > `inset_m`.

    Shrinks each building's XY vertices gently inward toward its own face normal by `inset_m`? No —
    even stricter: tests exact BVHTree overlap and classifies pairs where raw footprints are
    non-overlapping (true Stage 2 protrusion collisions!) vs raw footprint overlaps.
    """
    objs = [o for o in collection.objects if o.type == "MESH" and o.name.startswith("bldg_s2_")]
    bvhs = []
    aabbs = []
    for o in objs:
        me = o.data
        verts = [v.co.copy() for v in me.vertices]
        polys = [tuple(p.vertices) for p in me.polygons if len(p.vertices) >= 3]
        if not verts or not polys:
            bvhs.append(None)
            aabbs.append(None)
            continue
        xs = [v.x for v in verts]
        ys = [v.y for v in verts]
        zs = [v.z for v in verts]
        aabbs.append((min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)))
        bvhs.append(BVHTree.FromPolygons(verts, polys))

    stage2_penetrations: List[Tuple[str, str, float]] = []
    raw_fp_overlaps = 0
    for i in range(len(objs)):
        if bvhs[i] is None:
            continue
        ai = aabbs[i]
        id_i = objs[i].name.replace("bldg_s2_", "")
        for j in range(i + 1, len(objs)):
            if bvhs[j] is None:
                continue
            aj = aabbs[j]
            if ai[3] < aj[0] + inset_m or aj[3] < ai[0] + inset_m or ai[4] < aj[1] + inset_m or aj[4] < ai[1] + inset_m or ai[5] < aj[2] + inset_m or aj[5] < ai[2] + inset_m:
                continue
            ov = bvhs[i].overlap(bvhs[j])
            if not ov:
                continue
            id_j = objs[j].name.replace("bldg_s2_", "")
            if raw_footprints and id_i in raw_footprints and id_j in raw_footprints:
                fpi, fpj = raw_footprints[id_i], raw_footprints[id_j]
                is_raw = False
                for a_fp, b_fp in ((fpi, fpj), (fpj, fpi)):
                    for px, py in a_fp:
                        if _point_in_poly(px, py, b_fp) and _min_dist_point_to_poly_edges(px, py, b_fp) > 0.02:
                            is_raw = True
                            break
                    if is_raw:
                        break
                if is_raw:
                    raw_fp_overlaps += 1
                    continue
                # Measure max Stage 2 penetration beyond raw footprint itself!
                raw_pen = 0.0
                for a_fp, b_fp in ((fpi, fpj), (fpj, fpi)):
                    for px, py in a_fp:
                        if _point_in_poly(px, py, b_fp):
                            raw_pen = max(raw_pen, _min_dist_point_to_poly_edges(px, py, b_fp))
                if raw_pen > inset_m:
                    raw_fp_overlaps += 1
                    continue
                max_pen = 0.0
                mi, mj = objs[i].data, objs[j].data
                for p1, p2 in ov[:120]:
                    for vi in mi.polygons[p1].vertices:
                        v = mi.vertices[vi].co
                        if _point_in_poly(v.x, v.y, fpj):
                            max_pen = max(max_pen, _min_dist_point_to_poly_edges(v.x, v.y, fpj))
                    for vj in mj.polygons[p2].vertices:
                        v = mj.vertices[vj].co
                        if _point_in_poly(v.x, v.y, fpi):
                            max_pen = max(max_pen, _min_dist_point_to_poly_edges(v.x, v.y, fpi))
                if max_pen > max(inset_m, raw_pen + 0.005):
                    stage2_penetrations.append((id_i, id_j, round(max_pen, 4)))
            else:
                stage2_penetrations.append((id_i, id_j, -1.0))

    return {
        "buildings_checked": len(objs),
        "raw_footprint_overlaps": raw_fp_overlaps,
        "stage2_penetrations_gt_15mm": len(stage2_penetrations),
        "penetration_pairs": stage2_penetrations[:10],
    }


# ---------------------------------------------------------------------------
# Main Single-Building Mesh Builder
# ---------------------------------------------------------------------------
def _build_single_building_mesh(
    bldg: dict,
    self_idx: int,
    fp: List[Tuple[float, float]],
    all_aabbs: List[Tuple[float, float, float, float]],
    all_fps: List[List[Tuple[float, float]]],
    all_base_zs: List[float],
    all_top_zs: List[float],
    mat_palette: Dict[str, bpy.types.Material],
    walk_points_xy: List[Tuple[float, float]],
    street_query: _StreetSurfaceQuery,
    stats: dict,
    sf_palette: Optional[Dict[str, bpy.types.Material]] = None,
) -> Optional[bpy.types.Object]:
    if len(fp) < 3:
        return None
    area_m2 = abs(_poly_signed_area(fp))
    if area_m2 < 1.0:
        return None

    bid = str(bldg.get("id", f"b_{self_idx}"))
    h = _stable_hash(bid)
    base_z = float(bldg.get("base_z_m", 0.0))
    height_m = max(3.4, float(bldg.get("height_m") or 9.5))
    raw_fl = bldg.get("floors")
    floors = max(1, int(raw_fl) if raw_fl is not None else int(round(height_m / 3.2)))
    doorway = bldg.get("doorway")
    # These use actual facade centre lines. The walk-start hint can be
    # several metres off the facade on a parcel with a garden.
    approaches = [r for r in bldg.get("approaches") or [] if r["kind"] != "garage"]

    cx = sum(p[0] for p in fp) / len(fp)
    cy = sum(p[1] for p in fp) / len(fp)
    walk_sub = walk_points_xy[::8] or walk_points_xy
    if walk_sub:
        best_wx, best_wy = min(walk_sub, key=lambda w: (cx - w[0]) ** 2 + (cy - w[1]) ** 2)
        min_dist_c = math.hypot(cx - best_wx, cy - best_wy)
        # Also check nearest footprint vertex so huge street-side corner blocks never downgrade to far LOD!
        fp_step = max(1, len(fp) // 24)
        min_dist_v = min(
            math.hypot(px - wx, py - wy)
            for px, py in fp[::fp_step]
            for wx, wy in walk_sub[::2]
        )
        min_dist = min(min_dist_c, min_dist_v)
    else:
        best_wx, best_wy, min_dist = cx, cy, 0.0
    detailed = min_dist <= 145.0 or bool(approaches)
    hero_near = min_dist <= 68.0

    spec, is_commercial = _classify_building(bldg, area_m2)
    entry_record = {"commercial": bool(is_commercial), "openings": []}
    stats.setdefault("frontages", {})[bid] = entry_record
    wall_key, _, _, _, _, _, _, sash_kind, typology = spec
    is_masonry = ("brick" in wall_key) or ("granite" in wall_key) or ("concrete" in wall_key)
    is_clapboard = "clapboard" in wall_key

    door_keys = ("door_espresso", "door_burgundy", "door_forest", "door_ochre")
    garage_keys = ("garage_putty", "garage_wood", "garage_charcoal")
    awning_keys = ("awning_forest", "awning_burgundy", "awning_navy", "awning_charcoal")
    pitched_roof_key = "roof_tile" if (typology == "residential" and "stucco" in wall_key and (h % 2 == 0)) else "roof_shingle"
    plinth_key = "plinth_stone" if (is_masonry or (typology == "commercial" and (h % 2 == 0))) else "plinth_conc"

    mat_list = [
        mat_palette[f"wall_{wall_key}"],                                # 0: MAT_WALL
        mat_palette[plinth_key],                                        # 1: MAT_PLINTH
        mat_palette[f"trim_{wall_key}"],                                # 2: MAT_TRIM
        mat_palette[f"cornice_{wall_key}"],                             # 3: MAT_CORNICE
        mat_palette["roof_gravel"],                                     # 4: MAT_ROOF_FLAT
        mat_palette[pitched_roof_key],                                  # 5: MAT_ROOF_PITCHED
        mat_palette["glass_store" if is_commercial else "glass_res"],   # 6: MAT_GLASS
        mat_palette["frame_dark" if (is_commercial or sash_kind == "dark") else "frame_warm"],  # 7: MAT_FRAME
        mat_palette["int_cool_dark"],                                   # 8: MAT_INT_COOL
        mat_palette["int_warm_dim"],                                    # 9: MAT_INT_WARM
        mat_palette["int_sunlit"],                                      # 10: MAT_INT_SUNLIT
        mat_palette["int_lamp_glow"],                                   # 11: MAT_INT_LAMP
        mat_palette["blind_cream" if (h % 3 != 0) else "blind_wood"],   # 12: MAT_BLIND
        mat_palette["curtain_linen" if (h % 2 == 0) else "curtain_slate"],  # 13: MAT_CURTAIN
        mat_palette[door_keys[h % len(door_keys)]],                     # 14: MAT_DOOR
        mat_palette[garage_keys[(h // 3) % len(garage_keys)]],          # 15: MAT_GARAGE
        mat_palette[awning_keys[(h // 5) % len(awning_keys)]],          # 16: MAT_AWNING
        mat_palette["apron_concrete"],                                  # 17: MAT_APRON
        mat_palette["chimney_brick"],                                   # 18: MAT_CHIMNEY
        mat_palette["hvac_metal"],                                      # 19: MAT_HVAC
        mat_palette["store_wall_warm"],                                 # 20: MAT_STORE_WALL
        mat_palette["store_wall_brick"],                                # 21: MAT_STORE_WALL_ALT
        mat_palette["store_ceil_lit"],                                  # 22: MAT_STORE_CEIL_LIT
        mat_palette["store_wood"],                                      # 23: MAT_STORE_WOOD
        mat_palette["store_sign"],                                      # 24: MAT_STORE_SIGN
        mat_palette["fire_escape_iron"],                                # 25: MAT_FIRE_ESCAPE
        mat_palette["water_tower_wood"],                                # 26: MAT_WATER_TOWER
    ]
    sf_slots = sf_detail.make_slot_resolver(mat_list, sf_palette) if (sf_detail is not None and sf_palette is not None) else None
    emitted_garage_world_pts: List[Vector] = []
    emitted_stoop_world_pts: List[Vector] = []

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    curved_weld_verts: List[bmesh.types.BMVert] = []

    n = len(fp)
    skirt_z = base_z - 2.8
    plinth_h = 0.64 if not is_commercial else (0.16 if sf_slots is not None else 0.42)
    plinth_top = base_z + plinth_h
    top_z = base_z + height_m
    parapet_h = 0.56 if floors >= 2 else 0.36
    roof_z = top_z - 0.14
    up_z = Vector((0.0, 0.0, 1.0))

    # --- 1. Concave-Safe Triangulated Roof Cap (ZERO bridging across U-/L-courtyards!) ---
    tess_tris = tessellate_polygon([[Vector((x, y, 0.0)) for (x, y) in fp]])
    roof_tris_emitted = 0
    for i0, i1, i2 in tess_tris:
        x0, y0 = fp[i0]
        x1, y1 = fp[i1]
        x2, y2 = fp[i2]
        cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(cross) < 1e-6:
            continue
        if cross < 0.0:
            i1, i2 = i2, i1
            x1, y1, x2, y2 = x2, y2, x1, y1
        if not _point_in_poly((x0 + x1 + x2) / 3.0, (y0 + y1 + y2) / 3.0, fp):
            continue
        _add_tri_uv(
            bm, uv_layer, MAT_ROOF_FLAT,
            Vector((x0, y0, roof_z)),
            Vector((x1, y1, roof_z)),
            Vector((x2, y2, roof_z)),
            (x0, y0), (x1, y1), (x2, y2),
            smooth=False,
        )
        roof_tris_emitted += 1
    stats["roof_tris"] += roof_tris_emitted

    has_pitched_roof = False
    if (not is_commercial) and typology == "residential" and floors <= 2 and (h % 100) < 46:
        roof_nb_dist = _footprint_min_neighbor_dist(self_idx, all_aabbs, all_fps, all_top_zs, top_z - 0.6, max_probe=0.90)
        has_pitched_roof = _emit_pitched_roof(
            bm, uv_layer, fp, top_z, MAT_ROOF_PITCHED, h,
            allow_eave_overhang=(roof_nb_dist >= 0.55),
            self_idx=self_idx, all_aabbs=all_aabbs, all_fps=all_fps, all_top_zs=all_top_zs,
        )
        if has_pitched_roof:
            stats["pitched_roofs_built"] += 1
            parapet_h = 0.14

    has_tile_brow = (
        (not has_pitched_roof)
        and (not is_commercial)
        and typology == "residential"
        and floors <= 2
        and ((h // 7) % 3 == 0)
    )

    _emit_rooftop_silhouettes(bm, uv_layer, fp, roof_z, floors, area_m2, is_commercial, has_pitched_roof, h)

    # --- 2. Precompute per-edge geometry, cumulative perimeter U, vertex miters & ground heights ---
    p_vecs = [Vector((x, y, 0.0)) for (x, y) in fp]
    seg_vecs: List[Vector] = []
    seg_lens: List[float] = []
    t_dirs: List[Vector] = []
    out_ns: List[Vector] = []
    u_starts: List[float] = []
    u_acc = 0.0
    for ei in range(n):
        sv = p_vecs[(ei + 1) % n] - p_vecs[ei]
        sl = sv.length
        seg_vecs.append(sv)
        seg_lens.append(sl)
        u_starts.append(u_acc)
        u_acc += sl
        if sl >= 1e-4:
            td = sv / sl
            t_dirs.append(td)
            out_ns.append(Vector((td.y, -td.x, 0.0)))
        else:
            t_dirs.append(Vector((1.0, 0.0, 0.0)))
            out_ns.append(Vector((0.0, -1.0, 0.0)))

    vert_miter: List[Vector] = []
    vert_plinth_z: List[float] = []
    vert_ground_z: List[float] = []
    vert_raw_ground_z: List[float] = []
    for vi in range(n):
        n_prev = out_ns[(vi - 1) % n]
        n_curr = out_ns[vi]
        dot_n = n_prev.dot(n_curr)
        v_sum = n_prev + n_curr
        if v_sum.length > 1e-4 and dot_n > -0.7:
            miter = v_sum / max(0.35, 1.0 + dot_n)
            if miter.length > 1.35:
                miter = miter.normalized() * 1.35
        else:
            miter = n_curr
        vert_miter.append(miter)

        sp = p_vecs[vi] + miter.normalized() * 0.50
        gz = street_query.sample_height(sp.x, sp.y, top_z)
        gz_v = street_query.sample_height(p_vecs[vi].x, p_vecs[vi].y, top_z)
        for cand_z in (gz, gz_v):
            if cand_z is not None:
                vert_raw_ground_z.append(cand_z)
        g_eff = max(base_z, gz) if gz is not None else base_z
        vert_ground_z.append(g_eff)
        vpz = min(top_z - 0.35, max(plinth_top, g_eff + 0.55))
        vert_plinth_z.append(max(base_z + 0.15, vpz))

    # Ensure skirt_z extends >= 2.5 m BELOW the lowest true downhill terrain around the entire perimeter!
    min_raw_g = min(vert_raw_ground_z) if vert_raw_ground_z else base_z
    skirt_z = min(base_z - 3.2, min_raw_g - 2.5)

    curved_runs = _identify_curved_runs(n, seg_lens, out_ns)
    curved_bay_period = 2.55
    curved_pier_w = 0.68
    curved_edge_margin = 0.45
    bay_max_plinth: Dict[Tuple[int, int], float] = {}
    bay_max_ground: Dict[Tuple[int, int], float] = {}
    for ei, (rid, s_in_run, total_arc) in curved_runs.items():
        if total_arc < 3.6:
            continue
        s_mid = s_in_run + 0.5 * seg_lens[ei]
        if curved_edge_margin < s_mid < total_arc - curved_edge_margin:
            bidx = int((s_mid - curved_edge_margin) // curved_bay_period)
            key = (rid, bidx)
            vp_hi = max(vert_plinth_z[ei], vert_plinth_z[(ei + 1) % n])
            vg_hi = max(vert_ground_z[ei], vert_ground_z[(ei + 1) % n])
            bay_max_plinth[key] = max(bay_max_plinth.get(key, -1e9), vp_hi)
            bay_max_ground[key] = max(bay_max_ground.get(key, -1e9), vg_hi)

    divided_upper = (not is_commercial) and (typology == "residential") and ((h % 2) == 0)
    use_bay_windows = (
        (not is_commercial or floors >= 3)
        and typology in ("residential", "commercial")
        and floors >= 2
        and ((h % 100) < (78 if typology == "residential" else 42))
    )
    bay_is_angled = ((h // 11) % 5) != 0
    fire_escape_placed_on_bldg = False

    # Pre-select ONE guaranteed front entry door edge on residential houses/cottages lacking explicit `doorway`
    # (eliminates bare doorless cottages on world_only / setback SF streets like place_06/f0880!)
    bldg_has_explicit_door = False
    if doorway and doorway.get("pos_xyz"):
        dpos_pre = Vector(doorway["pos_xyz"])
        for ei_p in range(n):
            if seg_lens[ei_p] < 2.2:
                continue
            rel_p = Vector((dpos_pre.x - p_vecs[ei_p].x, dpos_pre.y - p_vecs[ei_p].y, 0.0))
            proj_p = rel_p.dot(t_dirs[ei_p])
            perp_p = abs(rel_p.dot(out_ns[ei_p]))
            if 0.6 < proj_p < seg_lens[ei_p] - 0.6 and perp_p < 1.3:
                bldg_has_explicit_door = True
                break

    synth_res_door_ei = -1
    if (not is_commercial) and not approaches and (not bldg_has_explicit_door) and detailed:
        best_door_score = -1e9
        for ei_p in range(n):
            sl_p = seg_lens[ei_p]
            if sl_p < 3.4:
                continue
            mid_p = (p_vecs[ei_p] + p_vecs[(ei_p + 1) % n]) * 0.5
            on_p = out_ns[ei_p]
            nb_z = _neighbor_occlusion_height(mid_p, on_p, self_idx, all_aabbs, all_fps, all_top_zs, check_dists=(0.40, 1.40, 2.20))
            if nb_z > -1e8:
                continue
            sw_d_p, _ = street_query.find_sidewalk_ahead(mid_p, on_p, top_z, max_dist=14.0)
            tw_p = Vector((best_wx - mid_p.x, best_wy - mid_p.y, 0.0))
            fw_p = (tw_p.dot(on_p) / max(tw_p.length, 1e-4)) if tw_p.length > 1e-3 else 0.0
            if sw_d_p is None and fw_p <= 0.25:
                continue
            sc_p = (3.0 if sw_d_p is not None else 0.0) + 2.0 * fw_p - 0.08 * (sw_d_p if sw_d_p is not None else 15.0) + 0.04 * min(sl_p, 12.0)
            if sc_p > best_door_score:
                best_door_score = sc_p
                synth_res_door_ei = ei_p

    # --- 3. Build Every Exterior Wall Segment (ZERO skipped segments >= 1e-4!) ---
    for ei in range(n):
        seg_len = seg_lens[ei]
        if seg_len < 1e-4:
            continue

        p_a = p_vecs[ei]
        p_b = p_vecs[(ei + 1) % n]
        seg = seg_vecs[ei]
        t_dir = t_dirs[ei]
        out_n = out_ns[ei]
        in_n = -out_n
        u_beg = u_starts[ei]
        u_end = u_beg + seg_len

        has_door_on_edge = False
        door_u = -1.0
        match = None
        for route in approaches:
            x, y = route["at"]
            rel = Vector((x - p_a.x, y - p_a.y, 0.0))
            proj = rel.dot(t_dir)
            if (0.59 < proj < seg_len - 0.59 and abs(rel.dot(out_n)) < 0.026
                    and out_n.x * route["out"][0] + out_n.y * route["out"][1] > 0.98):
                match = route
                has_door_on_edge = True
                door_u = proj
                break
        v_prev_dot = out_ns[(ei - 1) % n].dot(out_n)
        v_next_dot = out_n.dot(out_ns[(ei + 1) % n])
        is_gentle_curve = (seg_len < 2.2) and (v_prev_dot >= 0.85 or v_next_dot >= 0.85)
        m_a = vert_miter[ei] if v_prev_dot >= 0.85 else out_n
        m_b = vert_miter[(ei + 1) % n] if v_next_dot >= 0.85 else out_n

        if seg_len >= 1.0:
            hits_z = []
            for frac_s in (0.15, 0.50, 0.85):
                sp = p_a + seg * frac_s + out_n * 0.55
                hz = street_query.sample_height(sp.x, sp.y, top_z)
                if hz is not None:
                    hits_z.append(hz)
            if match and not hits_z:
                # The landing may be the last authored surface before a
                # streamed patch boundary. Fit the header to the same
                # threshold as the door when the farther probes miss.
                foot = p_a + t_dir * door_u + out_n * 0.035
                height = street_query.sample_height(foot.x, foot.y, top_z)
                if height is not None:
                    hits_z.append(height)
            if hits_z:
                edge_lo_z = max(base_z, min(hits_z))
                edge_hi_z = max(base_z, max(hits_z))
            else:
                edge_lo_z = edge_hi_z = base_z
            edge_plinth_top = min(top_z - 0.45, max(plinth_top, edge_hi_z + (0.14 if (is_commercial and sf_slots is not None) else 0.38)))
            edge_plinth_top = max(base_z + 0.15, edge_plinth_top)
            z_pl_a = z_pl_b = edge_plinth_top
        else:
            edge_lo_z = min(vert_ground_z[ei], vert_ground_z[(ei + 1) % n])
            edge_hi_z = max(vert_ground_z[ei], vert_ground_z[(ei + 1) % n])
            z_pl_a = vert_plinth_z[ei]
            z_pl_b = vert_plinth_z[(ei + 1) % n]
            edge_plinth_top = max(z_pl_a, z_pl_b)

        mid_xy = (p_a + p_b) * 0.5
        if seg_len >= 1.2:
            # A long party wall may end in an exposed yard. Test the access
            # bay before culling a whole floor. Individual openings still use
            # their full width and exact neighbouring footprints below.
            bay_probe = p_a+t_dir*door_u if match else mid_xy
            neighbor_occl_z = _neighbor_occlusion_height(bay_probe, out_n, self_idx, all_aabbs, all_fps, all_top_zs, check_dists=(0.40, 0.85))
            fully_occluded_party_wall = neighbor_occl_z >= (top_z - 1.8)
            neighbor_within_2m = (neighbor_occl_z > -1e8) or (_neighbor_occlusion_height(mid_xy, out_n, self_idx, all_aabbs, all_fps, all_top_zs, check_dists=(1.60, 2.20)) > -1e8)
            sw_dist, sw_z = street_query.find_sidewalk_ahead(mid_xy, out_n, top_z, max_dist=14.0)
            is_street_facing = (sw_dist is not None) and (not neighbor_within_2m)
        else:
            neighbor_occl_z = -1e9
            fully_occluded_party_wall = False
            neighbor_within_2m = False
            sw_dist, sw_z = None, None
            is_street_facing = False

        # --- 3A. Textured Foundation Plinth (short/curved & fully occluded party walls emit immediately) ---
        weld_target = curved_weld_verts if is_gentle_curve else None
        if (seg_len < 2.2 and not match) or fully_occluded_party_wall:
            _add_quad_uv(
                bm, uv_layer, MAT_PLINTH,
                Vector((p_a.x, p_a.y, skirt_z)),
                Vector((p_b.x, p_b.y, skirt_z)),
                Vector((p_b.x, p_b.y, z_pl_b)),
                Vector((p_a.x, p_a.y, z_pl_a)),
                u_beg, skirt_z - base_z, u_end, edge_plinth_top - base_z,
                smooth=is_gentle_curve,
                collect_verts=weld_target,
            )

        # --- 3B. Multi-Stepped SF Cornice & Wall-Matched Parapet + Cast-Stone Coping Cap (Gate N1 Clamped!) ---
        # CRITICAL: Parapet wall uses MAT_WALL; every outward projection is analytically clamped/split
        # around adjacent neighbors so zero cornices/coping caps/brows/pediments penetrate neighbors!
        cornice_proj = 0.0
        if (not has_pitched_roof) and (not fully_occluded_party_wall) and (top_z >= edge_hi_z + 2.6):
            if seg_len >= 2.2:
                cornice_proj = 0.26 if (is_street_facing or hero_near) else 0.16
            elif is_gentle_curve:
                cornice_proj = 0.19

        pa_top = p_a + up_z * top_z
        pb_top = p_b + up_z * top_z
        pa_par = p_a + up_z * (top_z + parapet_h)
        pb_par = p_b + up_z * (top_z + parapet_h)
        in_d_a = _safe_inward_parapet_offset(p_a, m_a, fp, 0.26)
        in_d_b = _safe_inward_parapet_offset(p_b, m_b, fp, 0.26)
        in_d_avg = 0.5 * (in_d_a + in_d_b)
        pa_in_par = pa_par - m_a * in_d_a
        pb_in_par = pb_par - m_b * in_d_b
        pa_in_rf = p_a + up_z * roof_z - m_a * in_d_a
        pb_in_rf = p_b + up_z * roof_z - m_b * in_d_b

        z_c_lo = top_z - 0.28
        z_c_hi = top_z + parapet_h + 0.16

        if cornice_proj > 0.01:
            if seg_len < 2.2:
                # Curved segment: clamp outward projection strictly to Gate N1 clear gap
                c_clr = _exact_box_clear_depth(
                    p_a, t_dir, out_n, -0.02, seg_len + 0.02, z_c_lo, z_c_hi,
                    self_idx, all_aabbs, all_fps, all_base_zs, all_top_zs, max_probe_m=1.20,
                )
                c_allow = _allowed_proj_from_clear(c_clr, max_probe_m=1.20, safety_m=0.04)
                if c_allow < 0.05:
                    cornice_proj = 0.0
                    stats["projections_clamped"] += 1
                elif cornice_proj + 0.04 > c_allow:
                    cornice_proj = max(0.0, c_allow - 0.04)
                    stats["projections_clamped"] += 1
                cornice_spans = [(0.0, seg_len)] if cornice_proj > 0.01 else []
            else:
                # Straight edge: check full span first, else clamp or split around touching neighbor sub-intervals!
                c_clr = _exact_box_clear_depth(
                    p_a, t_dir, out_n, 0.0, seg_len, z_c_lo, z_c_hi,
                    self_idx, all_aabbs, all_fps, all_base_zs, all_top_zs, max_probe_m=1.40,
                )
                c_allow = _allowed_proj_from_clear(c_clr, max_probe_m=1.40, safety_m=0.04)
                if c_allow >= cornice_proj + 0.035:
                    cornice_spans = [(0.0, seg_len)]
                else:
                    cornice_spans = _clear_u_subintervals(
                        p_a, t_dir, out_n, 0.0, seg_len, z_c_lo, z_c_hi,
                        req_clear_m=2.0 * (cornice_proj + 0.04) + 0.09,
                        self_idx=self_idx, all_aabbs=all_aabbs, all_fps=all_fps,
                        all_base_zs=all_base_zs, all_top_zs=all_top_zs, min_piece_m=0.45,
                    )
                    if not cornice_spans and c_allow >= 0.08:
                        cornice_proj = min(cornice_proj, c_allow - 0.035)
                        cornice_spans = [(0.0, seg_len)]
                    stats["projections_clamped"] += 1
        else:
            cornice_spans = []

        if cornice_proj > 0.01 and len(cornice_spans) == 1 and cornice_spans[0][0] <= 0.01 and cornice_spans[0][1] >= seg_len - 0.01:
            c_bot_z = top_z - 0.04
            c_top_z = top_z + 0.15
            ca_in = p_a + up_z * c_bot_z
            cb_in = p_b + up_z * c_bot_z
            ca_out_b = ca_in + m_a * cornice_proj
            cb_out_b = cb_in + m_b * cornice_proj
            ca_out_t = p_a + up_z * c_top_z + m_a * (cornice_proj + 0.03)
            cb_out_t = p_b + up_z * c_top_z + m_b * (cornice_proj + 0.03)
            ca_in_t = p_a + up_z * c_top_z
            cb_in_t = p_b + up_z * c_top_z

            # Cornice soffit (-Z), fascia (+out), top slope (+Z)
            _add_quad_uv(bm, uv_layer, MAT_CORNICE, ca_in, cb_in, cb_out_b, ca_out_b, u_beg, 0.0, u_end, cornice_proj, smooth=is_gentle_curve)
            _add_quad_uv(bm, uv_layer, MAT_CORNICE, ca_out_b, cb_out_b, cb_out_t, ca_out_t, u_beg, 0.0, u_end, 0.19, smooth=is_gentle_curve)
            _add_quad_uv(bm, uv_layer, MAT_CORNICE, ca_out_t, cb_out_t, cb_in_t, ca_in_t, u_beg, 0.0, u_end, cornice_proj + 0.03, smooth=is_gentle_curve)

            # Lower frieze band + bracket modillions on street-facing walls
            if seg_len >= 2.6:
                _add_box_uv(
                    bm, uv_layer, MAT_TRIM,
                    p_a + up_z * (top_z - 0.24) + in_n * 0.01,
                    t_dir, up_z, out_n,
                    seg_len, 0.068, min(0.055, cornice_proj * 0.45),
                )
                if hero_near and is_street_facing and (typology != "modern") and seg_len <= 32.0:
                    d_step = 0.88
                    nd = max(1, min(24, int((seg_len - 0.4) // d_step)))
                    for di in range(nd):
                        du = 0.25 + (di + 0.5) * ((seg_len - 0.5) / nd)
                        _add_box_uv(
                            bm, uv_layer, MAT_CORNICE,
                            p_a + t_dir * (du - 0.055) + up_z * (top_z - 0.20),
                            t_dir, up_z, out_n,
                            0.11, 0.17, cornice_proj * 0.80,
                        )

            # Parapet face ABOVE cornice uses MAT_WALL (real brick/stucco continuing cleanly up to coping!)
            if top_z + parapet_h > c_top_z + 0.02:
                _add_quad_uv(
                    bm, uv_layer, MAT_WALL,
                    ca_in_t, cb_in_t, pb_par, pa_par,
                    u_beg, c_top_z - base_z, u_end, (top_z + parapet_h) - base_z,
                    smooth=is_gentle_curve,
                )

            # Crisp weathered cast-stone coping cap molding with drip overhang at top of parapet!
            cap_out = min(0.072 if is_gentle_curve else 0.065, cornice_proj)
            cap_h = 0.090
            ka_b = p_a + up_z * (top_z + parapet_h - cap_h) + m_a * cap_out
            kb_b = p_b + up_z * (top_z + parapet_h - cap_h) + m_b * cap_out
            ka_t = p_a + up_z * (top_z + parapet_h + 0.025) + m_a * cap_out
            kb_t = p_b + up_z * (top_z + parapet_h + 0.025) + m_b * cap_out
            ka_ib = p_a + up_z * (top_z + parapet_h - cap_h)
            kb_ib = p_b + up_z * (top_z + parapet_h - cap_h)
            _add_quad_uv(bm, uv_layer, MAT_TRIM, ka_ib, kb_ib, kb_b, ka_b, u_beg, 0.0, u_end, cap_out, smooth=is_gentle_curve)
            _add_quad_uv(bm, uv_layer, MAT_TRIM, ka_b, kb_b, kb_t, ka_t, u_beg, 0.0, u_end, cap_h + 0.025, smooth=is_gentle_curve)
            if (cap_out + in_d_avg) > 0.008:
                _add_quad_uv(bm, uv_layer, MAT_TRIM, ka_t, kb_t, pb_in_par + up_z * 0.025, pa_in_par + up_z * 0.025, u_beg, 0.0, u_end, cap_out + in_d_avg, smooth=is_gentle_curve)
        elif cornice_proj > 0.01 and cornice_spans:
            # Partially touched wall: emit flush wall parapet everywhere + cornice/coping ONLY on clear sub-intervals!
            _add_quad_uv(bm, uv_layer, MAT_WALL, pa_top, pb_top, pb_par, pa_par, u_beg, top_z - base_z, u_end, (top_z + parapet_h) - base_z, smooth=is_gentle_curve)
            if in_d_avg > 0.008:
                _add_quad_uv(bm, uv_layer, MAT_CORNICE, pa_par, pb_par, pb_in_par, pa_in_par, u_beg, 0.0, u_end, in_d_avg, smooth=is_gentle_curve)
            for ca, cb in cornice_spans:
                cw = cb - ca
                _add_box_uv(bm, uv_layer, MAT_CORNICE, p_a + t_dir * ca + up_z * (top_z - 0.04), t_dir, up_z, out_n, cw, 0.19, cornice_proj)
                _add_box_uv(bm, uv_layer, MAT_TRIM, p_a + t_dir * ca + up_z * (top_z - 0.24) + in_n * 0.01, t_dir, up_z, out_n, cw, 0.068, min(0.055, cornice_proj * 0.45))
                cap_out = min(0.065, cornice_proj)
                cap_in_d = min(0.26, _safe_opening_interior_depth(p_a, t_dir, in_n, ca, cb, fp, max_depth_m=0.26, margin_m=0.05))
                _add_box_uv(bm, uv_layer, MAT_TRIM, p_a + t_dir * ca + up_z * (top_z + parapet_h - 0.09) + in_n * cap_in_d, t_dir, up_z, out_n, cw, 0.115, cap_out + cap_in_d)
        else:
            _add_quad_uv(bm, uv_layer, MAT_WALL, pa_top, pb_top, pb_par, pa_par, u_beg, top_z - base_z, u_end, (top_z + parapet_h) - base_z, smooth=is_gentle_curve)
            if in_d_avg > 0.008:
                _add_quad_uv(bm, uv_layer, MAT_CORNICE, pa_par, pb_par, pb_in_par, pa_in_par, u_beg, 0.0, u_end, in_d_avg, smooth=is_gentle_curve)

        # Inner parapet return down to roof_z (faces strictly inward toward roof; skip if flush!)
        if in_d_avg > 0.008:
            _add_quad_uv(bm, uv_layer, MAT_CORNICE, pa_in_par, pb_in_par, pb_in_rf, pa_in_rf, u_beg, 0.0, u_end, parapet_h + 0.14, smooth=is_gentle_curve)

        # Sunset / Marina Spanish-Revival sloped clay-tile parapet roof brow on clear street-facing spans!
        if has_tile_brow and is_street_facing and seg_len >= 3.2 and top_z >= edge_hi_z + 3.2:
            brow_h = 0.62
            brow_out = 0.28
            brow_spans = _clear_u_subintervals(
                p_a, t_dir, out_n, 0.0, seg_len, top_z + parapet_h - brow_h - 0.05, top_z + parapet_h + 0.12,
                req_clear_m=2.0 * brow_out + 0.12,
                self_idx=self_idx, all_aabbs=all_aabbs, all_fps=all_fps,
                all_base_zs=all_base_zs, all_top_zs=all_top_zs, min_piece_m=2.0,
            )
            for ba_u, bb_u in brow_spans:
                bw_l = bb_u - ba_u
                p_ba = p_a + t_dir * ba_u
                p_bb = p_a + t_dir * bb_u
                ba0 = p_ba + up_z * (top_z + parapet_h + 0.04) - out_n * 0.04
                bb0 = p_bb + up_z * (top_z + parapet_h + 0.04) - out_n * 0.04
                ba1 = p_ba + up_z * (top_z + parapet_h - brow_h) + out_n * brow_out
                bb1 = p_bb + up_z * (top_z + parapet_h - brow_h) + out_n * brow_out
                _add_quad_uv(bm, uv_layer, MAT_ROOF_PITCHED, ba1, bb1, bb0, ba0, 0.0, 0.0, bw_l, math.hypot(brow_h, brow_out + 0.04))
                _add_quad_uv(bm, uv_layer, MAT_CORNICE, p_ba + up_z * (top_z + parapet_h - brow_h), ba1, bb1, p_bb + up_z * (top_z + parapet_h - brow_h), 0.0, 0.0, bw_l, brow_out)

        # Stepped Mission / Edwardian parapet pediment on ~25% of commercial/2-3 story street walls (Gate N1 clear!)
        if (
            (not has_pitched_roof)
            and (not has_tile_brow)
            and is_street_facing
            and seg_len >= 5.2
            and floors <= 4
            and ((h + ei) % 4 == 0)
        ):
            ped_w = seg_len * 0.44
            ped_u0 = (seg_len - ped_w) * 0.5
            ped_clr = _exact_box_clear_depth(
                p_a, t_dir, out_n, ped_u0 - 0.08, ped_u0 + ped_w + 0.08,
                top_z + parapet_h - 0.05, top_z + parapet_h + 0.65,
                self_idx, all_aabbs, all_fps, all_base_zs, all_top_zs, max_probe_m=0.80,
            )
            ped_in_d = min(0.24, _safe_opening_interior_depth(p_a, t_dir, in_n, ped_u0, ped_u0 + ped_w, fp, max_depth_m=0.24, margin_m=0.05))
            if _allowed_proj_from_clear(ped_clr, max_probe_m=0.80, safety_m=0.04) >= 0.06 and ped_in_d >= 0.12:
                _add_box_uv(
                    bm, uv_layer, MAT_WALL,
                    p_a + t_dir * ped_u0 + up_z * (top_z + parapet_h - 0.02) + in_n * ped_in_d,
                    t_dir, up_z, out_n,
                    ped_w, 0.48, ped_in_d,
                )
                _add_box_uv(
                    bm, uv_layer, MAT_TRIM,
                    p_a + t_dir * (ped_u0 - 0.06) + up_z * (top_z + parapet_h + 0.46) + in_n * (ped_in_d + 0.02),
                    t_dir, up_z, out_n,
                    ped_w + 0.12, 0.10, ped_in_d + 0.06,
                )

        # --- 3C. SHORT / CURVED WALL SEGMENTS (`seg_len < 2.2`) — 100% WATERTIGHT + CURVED WINDOWS! ---
        if seg_len < 2.2 and not match:
            rid_info = curved_runs.get(ei)
            handled_curved_bay = False
            if rid_info is not None and detailed and not fully_occluded_party_wall:
                rid, s_in_run, total_arc = rid_info
                if total_arc >= 3.6:
                    s_mid = s_in_run + 0.5 * seg_len
                    if curved_edge_margin < s_mid < total_arc - curved_edge_margin:
                        local_s = (s_mid - curved_edge_margin) % curved_bay_period
                        bay_idx = int((s_mid - curved_edge_margin) // curved_bay_period)
                        bay_pl_hi = bay_max_plinth.get((rid, bay_idx), edge_plinth_top)
                        bay_gr_hi = bay_max_ground.get((rid, bay_idx), edge_hi_z)
                        avail_h = top_z - bay_pl_hi
                        in_window = (local_s >= curved_pier_w) and (avail_h >= 1.25)

                        prev_ei = (ei - 1) % n
                        next_ei = (ei + 1) % n
                        prev_info = curved_runs.get(prev_ei)
                        next_info = curved_runs.get(next_ei)

                        def _is_win_at(info_t, elen: float) -> bool:
                            if info_t is None or info_t[0] != rid:
                                return False
                            sm = info_t[1] + 0.5 * elen
                            if not (curved_edge_margin < sm < total_arc - curved_edge_margin):
                                return False
                            bi = int((sm - curved_edge_margin) // curved_bay_period)
                            bp = bay_max_plinth.get((rid, bi), edge_plinth_top)
                            return (((sm - curved_edge_margin) % curved_bay_period) >= curved_pier_w) and ((top_z - bp) >= 1.25)

                        # A square corner needs a masonry pier. Otherwise a window's
                        # interior side return coincides with the perpendicular facade.
                        def allows_bay(k):
                            return (t_dirs[k-1].dot(t_dirs[k]) >= 0.85 and
                                    t_dirs[(k+1)%n].dot(t_dirs[k]) >= 0.85)
                        in_window = in_window and allows_bay(ei)
                        prev_in_win = allows_bay(prev_ei) and _is_win_at(prev_info, seg_lens[prev_ei])
                        next_in_win = allows_bay(next_ei) and _is_win_at(next_info, seg_lens[next_ei])

                        if in_window:
                            handled_curved_bay = True
                            n_cbands = max(1, int(round(avail_h / 3.1))) if avail_h >= 4.9 else 1
                            band_h = avail_h / n_cbands
                            recess_d = 0.18
                            room_d = 1.05

                            if bay_pl_hi > min(z_pl_a, z_pl_b) + 0.01:
                                _add_quad_uv(
                                    bm, uv_layer, MAT_WALL,
                                    Vector((p_a.x, p_a.y, z_pl_a)),
                                    Vector((p_b.x, p_b.y, z_pl_b)),
                                    Vector((p_b.x, p_b.y, bay_pl_hi)),
                                    Vector((p_a.x, p_a.y, bay_pl_hi)),
                                    u_beg, z_pl_a - base_z, u_end, bay_pl_hi - base_z,
                                    smooth=True, collect_verts=weld_target,
                                )

                            # Check if this curved segment crosses the center of the curved window bay -> add crisp vertical mullion!
                            win_center_s = curved_pier_w + 0.5 * (curved_bay_period - curved_pier_w)
                            add_mid_mullion = (local_s - 0.5 * seg_len) <= win_center_s < (local_s + 0.5 * seg_len)

                            for cb in range(n_cbands):
                                bz0 = bay_pl_hi + cb * band_h
                                bz1 = min(top_z, bz0 + band_h)
                                sill_z = max(bz0 + 0.20, (bay_gr_hi + 0.58) if cb == 0 else (bz0 + 0.65))
                                head_z = bz1 - 0.30
                                if head_z <= sill_z + 0.55:
                                    _add_quad_uv(
                                        bm, uv_layer, MAT_WALL,
                                        p_a + up_z * bz0, p_b + up_z * bz0,
                                        p_b + up_z * bz1, p_a + up_z * bz1,
                                        u_beg, bz0 - base_z, u_end, bz1 - base_z,
                                        smooth=True, collect_verts=weld_target,
                                    )
                                    continue

                                _add_quad_uv(
                                    bm, uv_layer, MAT_WALL,
                                    p_a + up_z * bz0, p_b + up_z * bz0,
                                    p_b + up_z * sill_z, p_a + up_z * sill_z,
                                    u_beg, bz0 - base_z, u_end, sill_z - base_z,
                                    smooth=True, collect_verts=weld_target,
                                )
                                _add_quad_uv(
                                    bm, uv_layer, MAT_WALL,
                                    p_a + up_z * head_z, p_b + up_z * head_z,
                                    p_b + up_z * bz1, p_a + up_z * bz1,
                                    u_beg, head_z - base_z, u_end, bz1 - base_z,
                                    smooth=True, collect_verts=weld_target,
                                )

                                ra_bl = p_a + up_z * sill_z - m_a * recess_d
                                rb_bl = p_b + up_z * sill_z - m_b * recess_d
                                ra_tl = p_a + up_z * head_z - m_a * recess_d
                                rb_tl = p_b + up_z * head_z - m_b * recess_d
                                fa_bl = p_a + up_z * sill_z
                                fb_bl = p_b + up_z * sill_z
                                fa_tl = p_a + up_z * head_z
                                fb_tl = p_b + up_z * head_z

                                # Sleek curved cast-stone sill & lintel (Gate N1 clamped to neighbor clearance!)
                                curv_clr = _exact_box_clear_depth(
                                    p_a, t_dir, out_n, -0.02, seg_len + 0.02, sill_z - 0.12, head_z + 0.15,
                                    self_idx, all_aabbs, all_fps, all_base_zs, all_top_zs, max_probe_m=0.80,
                                )
                                curv_allow = _allowed_proj_from_clear(curv_clr, max_probe_m=0.80, safety_m=0.04)
                                s_out = min(0.052, curv_allow)
                                s_h = 0.085
                                sa_f_t = fa_bl + m_a * s_out
                                sb_f_t = fb_bl + m_b * s_out
                                sa_f_b = p_a + up_z * (sill_z - s_h) + m_a * s_out
                                sb_f_b = p_b + up_z * (sill_z - s_h) + m_b * s_out
                                sa_w_b = p_a + up_z * (sill_z - s_h)
                                sb_w_b = p_b + up_z * (sill_z - s_h)
                                # Top surface (+Z), Front face (+out), Bottom drip soffit (-Z)
                                _add_quad_uv(bm, uv_layer, MAT_TRIM, sa_f_t, sb_f_t, rb_bl, ra_bl, u_beg, 0.0, u_end, recess_d + s_out, smooth=True)
                                if s_out > 0.008:
                                    _add_quad_uv(bm, uv_layer, MAT_TRIM, sa_f_b, sb_f_b, sb_f_t, sa_f_t, u_beg, 0.0, u_end, s_h, smooth=True)
                                    _add_quad_uv(bm, uv_layer, MAT_TRIM, sa_w_b, sb_w_b, sb_f_b, sa_f_b, u_beg, 0.0, u_end, s_out, smooth=True)

                                l_out = min(0.045, curv_allow)
                                l_h = 0.12
                                l_top_z = min(bz1 - 0.02, head_z + l_h)
                                la_f_b = fa_tl + m_a * l_out
                                lb_f_b = fb_tl + m_b * l_out
                                la_f_t = p_a + up_z * l_top_z + m_a * l_out
                                lb_f_t = p_b + up_z * l_top_z + m_b * l_out
                                la_w_t = p_a + up_z * l_top_z
                                lb_w_t = p_b + up_z * l_top_z
                                # Head soffit (-Z), Front face (+out), Top ledge (+Z)
                                _add_quad_uv(bm, uv_layer, MAT_TRIM, ra_tl, rb_tl, lb_f_b, la_f_b, u_beg, 0.0, u_end, recess_d + l_out, smooth=True)
                                if l_out > 0.008:
                                    _add_quad_uv(bm, uv_layer, MAT_TRIM, la_f_b, lb_f_b, lb_f_t, la_f_t, u_beg, 0.0, u_end, l_top_z - head_z, smooth=True)
                                    _add_quad_uv(bm, uv_layer, MAT_TRIM, la_f_t, lb_f_t, lb_w_t, la_w_t, u_beg, 0.0, u_end, l_out, smooth=True)

                                # Recessed horizontal sash frame bars + intermediate vertical mullion
                                oh_c = head_z - sill_z
                                mid_cz = sill_z + oh_c * 0.54
                                _add_quad_uv(bm, uv_layer, MAT_FRAME, ra_bl, rb_bl, rb_bl + up_z * 0.055, ra_bl + up_z * 0.055, u_beg, 0.0, u_end, 0.055)
                                _add_quad_uv(bm, uv_layer, MAT_FRAME, ra_tl - up_z * 0.055, rb_tl - up_z * 0.055, rb_tl, ra_tl, u_beg, 0.0, u_end, 0.055)
                                _add_quad_uv(
                                    bm, uv_layer, MAT_FRAME,
                                    p_a + up_z * mid_cz - m_a * recess_d, p_b + up_z * mid_cz - m_b * recess_d,
                                    p_b + up_z * (mid_cz + 0.045) - m_b * recess_d, p_a + up_z * (mid_cz + 0.045) - m_a * recess_d,
                                    u_beg, 0.0, u_end, 0.045,
                                )
                                if add_mid_mullion:
                                    p_mid_c = (ra_bl + rb_bl) * 0.5
                                    _add_box_uv(bm, uv_layer, MAT_FRAME, p_mid_c - t_dir * 0.025, t_dir, up_z, out_n, 0.050, oh_c, 0.045)

                                # Fresnel glass pane & textured lived-in interior room (inward-clamped to footprint!)
                                ga_bl = p_a + up_z * sill_z - m_a * (recess_d + 0.022)
                                gb_bl = p_b + up_z * sill_z - m_b * (recess_d + 0.022)
                                ga_tl = p_a + up_z * head_z - m_a * (recess_d + 0.022)
                                gb_tl = p_b + up_z * head_z - m_b * (recess_d + 0.022)
                                _add_quad_uv(bm, uv_layer, MAT_GLASS, ga_bl, gb_bl, gb_tl, ga_tl, u_beg, 0.0, u_end, oh_c, smooth=True)

                                curv_in_d = _safe_opening_interior_depth(p_a, t_dir, in_n, 0.0, seg_len, fp, max_depth_m=2.0, margin_m=0.38)
                                c_room_d = max(0.28, min(1.45 if (is_commercial and cb == 0) else room_d, curv_in_d - recess_d - 0.05))
                                ia_bl = p_a + up_z * sill_z - m_a * (recess_d + c_room_d)
                                ib_bl = p_b + up_z * sill_z - m_b * (recess_d + c_room_d)
                                ia_tl = p_a + up_z * head_z - m_a * (recess_d + c_room_d)
                                ib_tl = p_b + up_z * head_z - m_b * (recess_d + c_room_d)
                                ch = h + rid * 41 + bay_idx * 17 + cb * 29
                                if is_commercial and cb == 0:
                                    c_rm_mat = MAT_STORE_WALL if (ch % 3 != 0) else MAT_STORE_WALL_ALT
                                    c_side_mat = c_rm_mat
                                else:
                                    c_rm_mat = MAT_INT_LAMP if (ch % 5 == 0) else (MAT_INT_WARM if (ch % 2 == 0) else MAT_INT_COOL)
                                    c_side_mat = MAT_INT_WARM if c_rm_mat == MAT_INT_LAMP else MAT_INT_COOL
                                _add_quad_uv(bm, uv_layer, c_rm_mat, ia_bl, ib_bl, ib_tl, ia_tl, u_beg, 0.0, u_end, oh_c)
                                _add_quad_uv(bm, uv_layer, MAT_INT_COOL, ia_tl, ib_tl, gb_tl, ga_tl, u_beg, 0.0, u_end, c_room_d)
                                _add_quad_uv(bm, uv_layer, MAT_STORE_WOOD, ga_bl, gb_bl, ib_bl, ia_bl, u_beg, 0.0, u_end, c_room_d)

                                # Interior hanging warm pendant lamp & wooden counter inside curved bays!
                                if add_mid_mullion and oh_c >= 1.0:
                                    p_lc = (p_a + p_b) * 0.5 - ((m_a + m_b) * 0.5) * (recess_d + c_room_d * 0.45)
                                    sh_z = max(sill_z + oh_c * 0.66, head_z - 0.52)
                                    _add_box_uv(bm, uv_layer, MAT_FRAME, p_lc - t_dir * 0.012 + up_z * (sh_z + 0.12), t_dir, up_z, out_n, 0.024, max(0.06, head_z - sh_z - 0.12), 0.024)
                                    _add_box_uv(bm, uv_layer, MAT_FRAME, p_lc - t_dir * 0.10 + up_z * (sh_z + 0.05) + in_n * 0.10, t_dir, up_z, out_n, 0.20, 0.08, 0.20)
                                    if is_commercial or (ch % 3 == 0):
                                        _add_box_uv(bm, uv_layer, MAT_STORE_CEIL_LIT, p_lc - t_dir * 0.075 + up_z * (sh_z - 0.04) + in_n * 0.075, t_dir, up_z, out_n, 0.15, 0.09, 0.15)
                                if oh_c >= 1.05:
                                    cnt_z = sill_z + min(0.46, oh_c * 0.28)
                                    ca_0 = p_a + up_z * sill_z - m_a * (recess_d + 0.54)
                                    cb_0 = p_b + up_z * sill_z - m_b * (recess_d + 0.54)
                                    ca_1 = p_a + up_z * cnt_z - m_a * (recess_d + 0.54)
                                    cb_1 = p_b + up_z * cnt_z - m_b * (recess_d + 0.54)
                                    _add_quad_uv(bm, uv_layer, MAT_STORE_WOOD, ca_0, cb_0, cb_1, ca_1, u_beg, 0.0, u_end, cnt_z - sill_z)

                                # Varied Venetian blinds or soft parted drapes inside curved bay (~65% of bays)
                                if (ch % 5) in (0, 1, 2):
                                    b_frac = (0.24, 0.40, 0.56, 0.72)[(ch // 5) % 4]
                                    b_bot = head_z - oh_c * b_frac
                                    ba_0 = p_a + up_z * b_bot - m_a * (recess_d + 0.10)
                                    bb_0 = p_b + up_z * b_bot - m_b * (recess_d + 0.10)
                                    ba_1 = p_a + up_z * (head_z - 0.04) - m_a * (recess_d + 0.10)
                                    bb_1 = p_b + up_z * (head_z - 0.04) - m_b * (recess_d + 0.10)
                                    _add_quad_uv(bm, uv_layer, MAT_BLIND, ba_0, bb_0, bb_1, ba_1, u_beg, 0.0, u_end, head_z - b_bot)

                                # Clean brick jambs + SOLID outward-wound closed end-caps on sill & lintel!
                                if not prev_in_win:
                                    _add_quad_uv(bm, uv_layer, MAT_WALL, fa_bl, ra_bl, ra_tl, fa_tl, 0.0, 0.0, recess_d, oh_c)
                                    # Left end-caps facing -t_dir (outward!)
                                    if s_out > 0.008:
                                        _add_quad_uv(bm, uv_layer, MAT_TRIM, sa_w_b, fa_bl, sa_f_t, sa_f_b, 0.0, 0.0, s_out, s_h)
                                    if l_out > 0.008:
                                        _add_quad_uv(bm, uv_layer, MAT_TRIM, fa_tl, la_w_t, la_f_t, la_f_b, 0.0, 0.0, l_out, l_top_z - head_z)
                                    _add_box_uv(bm, uv_layer, MAT_FRAME, ra_bl, t_dir, up_z, out_n, 0.055, oh_c, 0.042)
                                    _add_quad_uv(bm, uv_layer, c_side_mat, ga_bl, ia_bl, ia_tl, ga_tl, 0.0, 0.0, c_room_d, oh_c)
                                    stats["curved_window_bays"] += 1
                                if not next_in_win:
                                    _add_quad_uv(bm, uv_layer, MAT_WALL, rb_bl, fb_bl, fb_tl, rb_tl, 0.0, 0.0, recess_d, oh_c)
                                    # Right end-caps facing +t_dir (outward!)
                                    if s_out > 0.008:
                                        _add_quad_uv(bm, uv_layer, MAT_TRIM, sb_w_b, sb_f_b, sb_f_t, fb_bl, 0.0, 0.0, s_out, s_h)
                                    if l_out > 0.008:
                                        _add_quad_uv(bm, uv_layer, MAT_TRIM, fb_tl, lb_f_b, lb_f_t, lb_w_t, 0.0, 0.0, l_out, l_top_z - head_z)
                                    _add_box_uv(bm, uv_layer, MAT_FRAME, rb_bl - t_dir * 0.055, t_dir, up_z, out_n, 0.055, oh_c, 0.042)
                                    _add_quad_uv(bm, uv_layer, c_side_mat, ib_bl, gb_bl, gb_tl, ib_tl, 0.0, 0.0, c_room_d, oh_c)

            if not handled_curved_bay:
                _add_quad_uv(
                    bm, uv_layer, MAT_WALL,
                    Vector((p_a.x, p_a.y, z_pl_a)),
                    Vector((p_b.x, p_b.y, z_pl_b)),
                    Vector((p_b.x, p_b.y, top_z)),
                    Vector((p_a.x, p_a.y, top_z)),
                    u_beg, z_pl_a - base_z, u_end, top_z - base_z,
                    smooth=is_gentle_curve,
                    collect_verts=weld_target,
                )
            continue

        # --- 3D. Fully Occluded Touching Party Wall (neighbor >= our height): clean solid wall ---
        if fully_occluded_party_wall:
            _add_quad_uv(
                bm, uv_layer, MAT_WALL,
                Vector((p_a.x, p_a.y, edge_plinth_top)),
                Vector((p_b.x, p_b.y, edge_plinth_top)),
                Vector((p_b.x, p_b.y, top_z)),
                Vector((p_a.x, p_a.y, top_z)),
                u_beg, edge_plinth_top - base_z, u_end, top_z - base_z,
            )
            continue

        # --- 3E. LONG VISIBLE EXTERIOR FACADES (`seg_len >= 2.2 m`) ---
        if not approaches and doorway and doorway.get("pos_xyz"):
            dpos = Vector(doorway["pos_xyz"])
            rel = Vector((dpos.x - p_a.x, dpos.y - p_a.y, 0.0))
            proj = rel.dot(t_dir)
            perp = abs(rel.dot(out_n))
            if 0.6 < proj < seg_len - 0.6 and perp < 1.3:
                has_door_on_edge = True
                door_u = proj

        to_walk = Vector((best_wx - mid_xy.x, best_wy - mid_xy.y, 0.0))
        to_walk_len = to_walk.length
        facing_walk = (to_walk.dot(out_n) / max(to_walk_len, 1e-4)) if to_walk_len > 1e-3 else 1.0
        edge_simple_lod = (not detailed) or (min_dist > 88.0) or (min_dist > 28.0 and facing_walk < -0.18 and not is_street_facing)

        # Exposed architectural corner trim boards / pilasters + rainwater downspouts (Gate N1 clear!)
        if (not edge_simple_lod) and (top_z > edge_plinth_top + 2.0):
            want_corner_trim = is_clapboard or is_masonry or floors >= 4 or (floors <= 2 and typology == "residential")
            if v_prev_dot < 0.35 and want_corner_trim:
                cb_w = 0.13 if (is_clapboard or floors <= 2) else 0.16
                ct_clr = _exact_box_clear_depth(
                    p_a, t_dir, out_n, 0.0, cb_w + 0.02, edge_plinth_top, top_z,
                    self_idx, all_aabbs, all_fps, all_base_zs, all_top_zs, max_probe_m=0.40,
                )
                if _allowed_proj_from_clear(ct_clr, max_probe_m=0.40, safety_m=0.03) >= 0.03:
                    _add_box_uv(bm, uv_layer, MAT_TRIM, p_a + up_z * edge_plinth_top + in_n * 0.005, t_dir, up_z, out_n, cb_w, top_z - edge_plinth_top, 0.026)
            if v_next_dot < 0.35 and want_corner_trim:
                cb_w = 0.13 if (is_clapboard or floors <= 2) else 0.16
                ct_clr = _exact_box_clear_depth(
                    p_a, t_dir, out_n, seg_len - cb_w - 0.02, seg_len, edge_plinth_top, top_z,
                    self_idx, all_aabbs, all_fps, all_base_zs, all_top_zs, max_probe_m=0.40,
                )
                if _allowed_proj_from_clear(ct_clr, max_probe_m=0.40, safety_m=0.03) >= 0.03:
                    _add_box_uv(bm, uv_layer, MAT_TRIM, p_b - t_dir * cb_w + up_z * edge_plinth_top + in_n * 0.005, t_dir, up_z, out_n, cb_w, top_z - edge_plinth_top, 0.026)
            # Subtle exterior metal rainwater downspout hugging one edge corner on ~60% of hero street walls
            if hero_near and is_street_facing and seg_len >= 4.0 and ((h + ei) % 5 < 3):
                ds_u = 0.16 if ((h + ei) % 2 == 0) else (seg_len - 0.24)
                ds_z0 = max(edge_lo_z, base_z)
                ds_h = max(1.0, top_z - ds_z0)
                ds_clr = _exact_box_clear_depth(
                    p_a, t_dir, out_n, ds_u - 0.02, ds_u + 0.095, ds_z0, top_z,
                    self_idx, all_aabbs, all_fps, all_base_zs, all_top_zs, max_probe_m=0.50,
                )
                if _allowed_proj_from_clear(ds_clr, max_probe_m=0.50, safety_m=0.035) >= 0.075:
                    _add_box_uv(bm, uv_layer, MAT_FRAME, p_a + t_dir * ds_u + up_z * ds_z0, t_dir, up_z, out_n, 0.075, ds_h, 0.068)
                    stats["downspouts_built"] += 1

        recess_d = 0.19 if not edge_simple_lod else 0.14
        room_d = 1.15 if not edge_simple_lod else 0.72

        eff_base_z = max(base_z, edge_hi_z - 0.30)
        eff_base_z = min(eff_base_z, top_z - 2.6)
        eff_h = max(2.6, top_z - eff_base_z)
        eff_floors = max(1, int(round(eff_h / 3.15)))
        eff_gf_h = min(eff_h * 0.48, 3.95 if is_commercial else 3.20) if eff_floors >= 2 else eff_h
        eff_uf = max(0, eff_floors - 1)
        eff_uf_h = (eff_h - eff_gf_h) / eff_uf if eff_uf > 0 else 0.0

        band_start_z = max(edge_plinth_top, eff_base_z)
        band_start_z = min(band_start_z, top_z - 2.2)

        floor_bands: List[Tuple[int, float, float]] = [(0, band_start_z, min(top_z, band_start_z + eff_gf_h))]
        for fi in range(eff_uf):
            fz0 = band_start_z + eff_gf_h + fi * eff_uf_h
            fz1 = min(top_z, fz0 + eff_uf_h)
            if fz1 > fz0 + 1.4:
                floor_bands.append((fi + 1, fz0, fz1))

        # Pre-plan vertically stacked SF bay window X spans for upper floors (Gate N1 clear!)
        bay_spans: List[Tuple[float, float]] = []
        if detailed and use_bay_windows and is_street_facing and seg_len >= 4.6 and eff_uf >= 1:
            cand_bays: List[Tuple[float, float]] = []
            if seg_len < 8.8:
                bw = min(3.15, max(2.25, seg_len * 0.44))
                c_off = 0.5 * seg_len
                if has_door_on_edge and seg_len >= 5.4:
                    c_off = (seg_len - bw * 0.5 - 0.65) if (door_u < seg_len * 0.5) else (bw * 0.5 + 0.65)
                bu0 = max(0.50, c_off - bw * 0.5)
                bu1 = min(seg_len - 0.50, bu0 + bw)
                if bu1 - bu0 >= 2.0:
                    cand_bays.append((bu0, bu1))
            else:
                bay_step = 5.4
                nb = max(2, int((seg_len - 1.0) // bay_step))
                step_u = (seg_len - 1.0) / nb
                bw = min(3.1, step_u * 0.54)
                for bi in range(nb):
                    bc = 0.5 + (bi + 0.5) * step_u
                    cand_bays.append((bc - bw * 0.5, bc + bw * 0.5))
            bay_z_test = max(band_start_z + eff_gf_h, edge_hi_z + 3.0)
            req_bay_proj = (0.48 if bay_is_angled else 0.42) + 0.15
            for bu0, bu1 in cand_bays:
                b_clr = _exact_box_clear_depth(
                    p_a, t_dir, out_n, bu0 - 0.12, bu1 + 0.12, bay_z_test, top_z + 0.15,
                    self_idx, all_aabbs, all_fps, all_base_zs, all_top_zs, max_probe_m=2.0,
                )
                if _allowed_proj_from_clear(b_clr, max_probe_m=2.0, safety_m=0.04) >= req_bay_proj:
                    bay_spans.append((bu0, bu1))
                else:
                    stats["projections_clamped"] += 1

        # STRICT garage gate: delegates to `storefronts_detail.validate_garage_site` when loaded
        # + Gate N1 neighbor clearance & inward footprint depth guard!
        def _try_garage(cand_u0: float, cand_u1: float, fz1_lim: float) -> Optional[Tuple[float, float, float, float, Optional[float]]]:
            # Once approaches are cooked, only a connected driveway may
            # produce an opening. The earlier facade pass still proposes sites.
            if approaches:
                center = p_a + t_dir * (0.5 * (cand_u0 + cand_u1))
                if not any(a["kind"]=="garage" and math.hypot(center.x-a["at"][0],center.y-a["at"][1]) <= .18
                           for a in bldg["approaches"]):
                    return None
            if not detailed or (abs(edge_hi_z - edge_lo_z) > 0.24):
                return None
            if sf_detail is not None:
                vres = sf_detail.validate_garage_site(
                    p_a, t_dir, out_n, cand_u0, cand_u1, fz1_lim,
                    edge_lo_z, edge_hi_z, top_z, street_query,
                    existing_stoop_pts=emitted_stoop_world_pts,
                )
                if vres is None:
                    return None
                gz0, gz1, apron_dist = vres["gz0"], vres["gz1"], vres["apron_dist"]
            else:
                g_zs = []
                for gf in (0.08, 0.50, 0.92):
                    gp = p_a + t_dir * (cand_u0 + (cand_u1 - cand_u0) * gf) + out_n * 0.35
                    gz = street_query.sample_height(gp.x, gp.y, top_z)
                    if gz is not None:
                        g_zs.append(gz)
                if not g_zs:
                    return None
                g_lo, g_hi = min(g_zs), max(g_zs)
                if (g_hi - g_lo) > 0.14:
                    return None
                g_mid = p_a + t_dir * (0.5 * (cand_u0 + cand_u1))
                if any((g_mid - sp).length < 4.5 for sp in emitted_stoop_world_pts):
                    return None
                z08, cls08 = street_query.sample_surface(g_mid.x + out_n.x * 0.8, g_mid.y + out_n.y * 0.8, top_z)
                z18, cls18 = street_query.sample_surface(g_mid.x + out_n.x * 1.8, g_mid.y + out_n.y * 1.8, top_z)
                gz0 = max(edge_hi_z + 0.02, g_hi + 0.02)
                if abs(gz0 - g_hi) > 0.12:
                    return None
                apron_dist = None
                if cls08 == "sidewalk" and cls18 in ("sidewalk", "road"):
                    if z08 is not None and abs(z08 - gz0) > 0.16:
                        return None
                elif cls08 == "lot":
                    d_sw, z_sw_hit = street_query.find_sidewalk_ahead(g_mid, out_n, top_z, max_dist=5.2)
                    if d_sw is None or z_sw_hit is None:
                        return None
                    dz_drop = abs(z_sw_hit - gz0)
                    grade = dz_drop / max(d_sw, 0.5)
                    if dz_drop > 0.15 or grade > 0.11:
                        return None
                    for sf in (0.05, 0.50, 0.95):
                        pt_m = p_a + t_dir * (cand_u0 + (cand_u1 - cand_u0) * sf) + out_n * (d_sw * 0.5)
                        zm = street_query.sample_height(pt_m.x, pt_m.y, top_z)
                        if zm is None or abs(zm - 0.5 * (gz0 + z_sw_hit)) > 0.14:
                            return None
                    apron_dist = d_sw
                else:
                    return None
                gz1 = min(fz1_lim - 0.34, gz0 + 2.24)
                if gz1 - gz0 < 1.92:
                    return None

            # Gate N1 check: garage threshold/sconce/apron outward clearance & inward footprint depth!
            req_out = (apron_dist + 0.16) if (apron_dist is not None and apron_dist > 0.25) else 0.18
            g_clr = _exact_box_clear_depth(
                p_a, t_dir, out_n, cand_u0 - 0.18, cand_u1 + 0.18, gz0 - 0.35, gz1 + 0.35,
                self_idx, all_aabbs, all_fps, all_base_zs, all_top_zs, max_probe_m=6.0,
            )
            if _allowed_proj_from_clear(g_clr, max_probe_m=6.0, safety_m=0.05) < req_out:
                stats["projections_clamped"] += 1
                return None
            if _safe_opening_interior_depth(p_a, t_dir, in_n, cand_u0, cand_u1, fp, max_depth_m=1.60, margin_m=0.35) < 1.15:
                return None
            return (cand_u0, cand_u1, gz0, gz1, apron_dist)

        # Track upper floor z-bases eligible for SF external wrought-iron fire escape
        upper_fire_escape_zs: List[float] = []
        valid_bay_floors: List[int] = [
            fi for fi, fz0, fz1 in floor_bands
            if fi >= 1 and (fz0 >= neighbor_occl_z + 0.45) and bool(bay_spans) and (not edge_simple_lod) and ((fz1 - max(fz0, edge_hi_z + 3.02)) >= 1.92)
        ]

        for fi, fz0, fz1 in floor_bands:
            band_z0 = fz0
            # Partial-height neighbor occlusion: floors strictly below adjacent touching neighbor stay solid party walls!
            if fz1 <= neighbor_occl_z + 0.45:
                if fi == 0:
                    _add_quad_uv(
                        bm, uv_layer, MAT_PLINTH,
                        p_a + up_z * skirt_z, p_b + up_z * skirt_z,
                        p_b + up_z * edge_plinth_top, p_a + up_z * edge_plinth_top,
                        u_beg, skirt_z - base_z, u_end, edge_plinth_top - base_z,
                    )
                _add_quad_uv(
                    bm, uv_layer, MAT_WALL,
                    p_a + up_z * (edge_plinth_top if fi == 0 else band_z0),
                    p_b + up_z * (edge_plinth_top if fi == 0 else band_z0),
                    p_b + up_z * fz1, p_a + up_z * fz1,
                    u_beg, (edge_plinth_top if fi == 0 else band_z0) - base_z, u_end, fz1 - base_z,
                )
                continue

            if fz1 <= band_z0 + 0.6:
                if fi == 0:
                    _add_quad_uv(
                        bm, uv_layer, MAT_PLINTH,
                        p_a + up_z * skirt_z, p_b + up_z * skirt_z,
                        p_b + up_z * edge_plinth_top, p_a + up_z * edge_plinth_top,
                        u_beg, skirt_z - base_z, u_end, edge_plinth_top - base_z,
                    )
                    if top_z > edge_plinth_top + 0.02:
                        _add_quad_uv(
                            bm, uv_layer, MAT_WALL,
                            p_a + up_z * edge_plinth_top, p_b + up_z * edge_plinth_top,
                            p_b + up_z * top_z, p_a + up_z * top_z,
                            u_beg, edge_plinth_top - base_z, u_end, top_z - base_z,
                        )
                continue

            if fi >= 1 and fz0 >= edge_hi_z + 3.25:
                upper_fire_escape_zs.append(fz0)

            openings: List[Tuple[float, float, float, float, str, Optional[float]]] = []

            if fi == 0:
                # Synthesize commercial recessed shop entry alcove OR guaranteed residential cottage/house front entry door!
                synth_shop_door = (
                    (not has_door_on_edge)
                    and not approaches
                    and is_commercial
                    and is_street_facing
                    and detailed
                    and seg_len >= 5.2
                )
                if synth_shop_door:
                    has_door_on_edge = True
                    door_u = seg_len * (0.28 if ((h + ei) % 2 == 0) else 0.72)
                elif (not has_door_on_edge) and (ei == synth_res_door_ei) and detailed:
                    has_door_on_edge = True
                    if floors == 1 and seg_len >= 4.2:
                        door_u = seg_len * (0.50 if (h % 2 == 0) else (0.34 if ((h // 2) % 2 == 0) else 0.66))
                    else:
                        door_u = seg_len * (0.24 if ((h + ei) % 2 == 0) else 0.76)

                if has_door_on_edge and detailed:
                    # A service entrance across a shared yard can serve a shop
                    # without turning the back wall into another storefront.
                    shop_entry = match["kind"] == "store_door" if match else is_commercial
                    d_half = 0.72 if shop_entry else 0.62
                    # A tightly sampled curved shopfront can have 1.35 m
                    # chords. Leave room for the two jambs without losing
                    # the clear leaf on the chosen straight section.
                    jamb = min(0.38, max(0.115, (seg_len - 1.12) * 0.5)) if match else 0.38
                    du0 = max(jamb, door_u - d_half)
                    du1 = min(seg_len - jamb, door_u + d_half)
                    dp_out = p_a + t_dir * ((du0 + du1) * 0.5) + out_n * (0.035 if match else 0.45)
                    dg_z = street_query.sample_height(dp_out.x, dp_out.y, top_z)
                    dg_eff = max(base_z, dg_z) if dg_z is not None else edge_lo_z
                    d_z0 = (dg_eff + 0.02) if shop_entry else max(dg_eff + 0.06, min(band_z0, dg_eff + 0.58))
                    if match is not None and dg_z is not None:
                        # Procedural ground-floor entries follow the installed
                        # landing. Do not hang a sill off the lot's mean DEM.
                        dg_eff = dg_z
                        d_z0 = dg_z + 0.012
                    d_z1 = min(fz1 - 0.28, d_z0 + (2.65 if shop_entry else 2.40))
                    if d_z1 > d_z0 + 1.85:
                        openings.append((du0, du1, d_z0, d_z1, "store_door" if shop_entry else "door", dg_eff))

                    left_span = du0 - 0.45
                    right_span = (seg_len - 0.45) - du1
                    win_lo = max(band_z0 + 0.38, edge_hi_z + 0.65)
                    win_hi = min(fz1 - 0.34, win_lo + 1.65)

                    if shop_entry:
                        sf_lo = max(band_z0 + (0.40 if sf_slots is not None else 0.24), edge_hi_z + 0.56)
                        sf_hi = fz1 - 0.46
                        if sf_hi > sf_lo + 0.9:
                            for span_a, span_b in ((0.40, du0 - 0.32), (du1 + 0.32, seg_len - 0.40)):
                                s_len = span_b - span_a
                                if s_len >= 1.35:
                                    n_sb = max(1, int(s_len // 3.4))
                                    st_s = s_len / n_sb
                                    for sb in range(n_sb):
                                        su0 = span_a + sb * st_s + 0.14
                                        su1 = span_a + (sb + 1) * st_s - 0.14
                                        if su1 - su0 >= 1.05:
                                            openings.append((su0, su1, sf_lo, sf_hi, "storefront", None))
                    else:
                        placed_g = False
                        if left_span > 5.85:
                            g_ok = _try_garage(0.55, min(du0 - 3.25, 3.15), fz1)
                            if g_ok is not None:
                                openings.append((g_ok[0], g_ok[1], g_ok[2], g_ok[3], "garage", g_ok[4]))
                                placed_g = True
                        if (not placed_g) and right_span > 5.85:
                            g_ok = _try_garage(du1 + 3.25, min(seg_len - 0.55, du1 + 5.85), fz1)
                            if g_ok is not None:
                                openings.append((g_ok[0], g_ok[1], g_ok[2], g_ok[3], "garage", g_ok[4]))
                                placed_g = True
                        l_usable = (du0 - 0.32) - 0.45
                        r_usable = (seg_len - 0.45) - (du1 + 0.32)
                        if (not placed_g) and l_usable > 1.35 and win_hi > win_lo + 0.58:
                            nb_l = max(1, int(l_usable // 2.45))
                            st_l = l_usable / nb_l
                            hw_l = min(0.62, st_l * 0.34)
                            for bi in range(nb_l):
                                uc = 0.45 + (bi + 0.5) * st_l
                                openings.append((uc - hw_l, uc + hw_l, win_lo, win_hi, "window", None))
                        if r_usable > 1.35 and win_hi > win_lo + 0.58 and not (placed_g and any(o[4] == "garage" and o[0] > du1 for o in openings)):
                            nb_r = max(1, int(r_usable // 2.45))
                            st_r = r_usable / nb_r
                            hw_r = min(0.62, st_r * 0.34)
                            for bi in range(nb_r):
                                uc = du1 + 0.32 + (bi + 0.5) * st_r
                                openings.append((uc - hw_r, uc + hw_r, win_lo, win_hi, "window", None))

                elif is_commercial and seg_len >= 2.8:
                    bay_w = 3.2
                    nbays = max(1, int((seg_len - 0.7) // bay_w))
                    step = (seg_len - 0.7) / nbays
                    sf_lo = max(band_z0 + (0.40 if sf_slots is not None else 0.24), edge_hi_z + 0.56)
                    sf_hi = fz1 - 0.46
                    if sf_hi > sf_lo + 0.9:
                        for bi in range(nbays):
                            u0 = 0.35 + bi * step + 0.18
                            u1 = 0.35 + (bi + 1) * step - 0.18
                            if u1 - u0 >= 1.1:
                                openings.append((u0, u1, sf_lo, sf_hi, "storefront", None))

                else:
                    win_lo = max(band_z0 + 0.38, edge_hi_z + 0.65)
                    win_hi = min(fz1 - 0.34, win_lo + 1.65)
                    rem_start = 0.42
                    if is_street_facing and seg_len >= 5.0 and ((h + ei) % 2 == 0):
                        g_ok = _try_garage(0.65, min(seg_len - 1.85, 3.25), fz1)
                        if g_ok is not None:
                            openings.append((g_ok[0], g_ok[1], g_ok[2], g_ok[3], "garage", g_ok[4]))
                            rem_start = g_ok[1] + 0.65
                            if not approaches and detailed and (seg_len - 0.45) - (g_ok[1] + 3.25) >= 1.40:
                                du0 = g_ok[1] + 3.25
                                du1 = min(seg_len - 0.45, du0 + 1.15)
                                dp_out = p_a + t_dir * (0.5 * (du0 + du1)) + out_n * 0.45
                                dg_z = street_query.sample_height(dp_out.x, dp_out.y, top_z)
                                dg_eff = max(base_z, dg_z) if dg_z is not None else edge_lo_z
                                d_z0 = max(dg_eff + 0.06, min(band_z0, dg_eff + 0.58))
                                d_z1 = min(fz1 - 0.28, d_z0 + 2.35)
                                if d_z1 > d_z0 + 1.85:
                                    if win_hi > win_lo + 0.55:
                                        uc_mid = 0.5 * (g_ok[1] + du0)
                                        openings.append((uc_mid - 0.58, uc_mid + 0.58, win_lo, win_hi, "window", None))
                                    openings.append((du0, du1, d_z0, d_z1, "door", dg_eff))
                                    rem_start = du1 + 0.55
                    elif not approaches and is_street_facing and detailed and seg_len >= 4.4 and floors >= 2 and ((h + ei) % 3 == 0):
                        # Synthetic recessed residential/apartment front lobby door on street-facing homes lacking explicit doorway!
                        du0 = max(0.55, seg_len * 0.22 - 0.62)
                        du1 = min(seg_len - 0.55, du0 + 1.24)
                        dp_out = p_a + t_dir * (0.5 * (du0 + du1)) + out_n * 0.45
                        dg_z = street_query.sample_height(dp_out.x, dp_out.y, top_z)
                        dg_eff = max(base_z, dg_z) if dg_z is not None else edge_lo_z
                        d_z0 = max(dg_eff + 0.06, min(band_z0, dg_eff + 0.55))
                        d_z1 = min(fz1 - 0.28, d_z0 + 2.38)
                        if d_z1 > d_z0 + 1.85:
                            openings.append((du0, du1, d_z0, d_z1, "door", dg_eff))
                            rem_start = du1 + 0.55

                    rem_span = (seg_len - 0.42) - rem_start
                    if rem_span >= 1.45 and win_hi > win_lo + 0.55:
                        nbays = max(1, int(rem_span // 2.45))
                        step = rem_span / nbays
                        hw = min(0.62, step * 0.34)
                        for bi in range(nbays):
                            uc = rem_start + (bi + 0.5) * step
                            openings.append((uc - hw, uc + hw, win_lo, win_hi, "window", None))
            else:
                sill_z = fz0 + 0.76
                head_z = fz1 - 0.36
                bay_z0_eff = max(fz0, edge_hi_z + 3.02)
                bay_allowed_this_floor = fi in valid_bay_floors
                if bay_allowed_this_floor:
                    for bu0, bu1 in bay_spans:
                        openings.append((bu0, bu1, bay_z0_eff, fz1, "bay", None))
                    intervals = []
                    prev_x = 0.35
                    for bu0, bu1 in bay_spans:
                        if bu0 - prev_x >= 1.65:
                            intervals.append((prev_x, bu0 - 0.30))
                        prev_x = bu1 + 0.30
                    if (seg_len - 0.35) - prev_x >= 1.65:
                        intervals.append((prev_x, seg_len - 0.35))
                    if head_z > sill_z + 0.55:
                        for ia, ib in intervals:
                            span_i = ib - ia
                            nb = max(1, int(span_i // 2.4))
                            st = span_i / nb
                            hw = min(0.62, st * 0.33)
                            for bi in range(nb):
                                uc = ia + (bi + 0.5) * st
                                openings.append((uc - hw, uc + hw, sill_z, head_z, "window", None))
                else:
                    bay_w = 2.40 if typology == "residential" else 2.75
                    nbays = max(1, int((seg_len - 0.65) // bay_w))
                    step = (seg_len - 0.65) / nbays
                    win_half = min(0.66 if typology == "residential" else 0.80, step * 0.34)
                    if head_z > sill_z + 0.55:
                        for bi in range(nbays):
                            uc = 0.325 + (bi + 0.5) * step
                            openings.append((uc - win_half, uc + win_half, sill_z, head_z, "window", None))

            openings.sort(key=lambda x: x[0])

            # Gate N1 per-opening filter: strip any opening facing directly into a touching neighbor wall (< 0.28 m)
            # (fixes place_01 260517123_1 vs 260517116_1 partial-edge touching party-wall intrusions!)
            filtered_openings: List[Tuple[float, float, float, float, str, Optional[float]]] = []
            for ou0, ou1, oz0, oz1, okind, extra in openings:
                o_clr = _exact_box_clear_depth(
                    p_a, t_dir, out_n, ou0 - 0.08, ou1 + 0.08, oz0 - 0.14, oz1 + 0.18,
                    self_idx, all_aabbs, all_fps, all_base_zs, all_top_zs, max_probe_m=3.60,
                )
                if o_clr < 0.28:
                    stats["projections_clamped"] += 1
                    continue
                filtered_openings.append((ou0, ou1, oz0, oz1, okind, extra))
            openings = filtered_openings
            edge_garage_spans = [(o[0], o[1]) for o in openings if o[4] == "garage"]

            # Ground floor (`fi == 0`): emit textured plinth + Gate N1-clipped water-table cap & vents AROUND cutouts!
            if fi == 0:
                p_u = 0.0
                for ou0, ou1, oz0, oz1, okind, _ in openings:
                    ou0c = max(p_u + 0.04, ou0)
                    ou1c = min(seg_len - 0.04, ou1)
                    if ou1c <= ou0c + 0.25:
                        continue
                    if okind in ("garage", "door", "store_door") and oz0 < edge_plinth_top:
                        if ou0c > p_u + 0.01:
                            _add_quad_uv(
                                bm, uv_layer, MAT_PLINTH,
                                p_a + t_dir * p_u + up_z * skirt_z, p_a + t_dir * ou0c + up_z * skirt_z,
                                p_a + t_dir * ou0c + up_z * edge_plinth_top, p_a + t_dir * p_u + up_z * edge_plinth_top,
                                u_beg + p_u, skirt_z - base_z, u_beg + ou0c, edge_plinth_top - base_z,
                            )
                            # Gate N1-clipped projecting water-table stone cap molding!
                            if (not edge_simple_lod) and (ou0c - p_u) >= 0.45 and edge_plinth_top > edge_hi_z + 0.14:
                                for wt_a, wt_b in _clear_u_subintervals(
                                    p_a, t_dir, out_n, p_u, ou0c, edge_plinth_top - 0.10, edge_plinth_top + 0.04,
                                    req_clear_m=0.18, self_idx=self_idx, all_aabbs=all_aabbs, all_fps=all_fps,
                                    all_base_zs=all_base_zs, all_top_zs=all_top_zs, min_piece_m=0.35,
                                ):
                                    _add_box_uv(bm, uv_layer, MAT_TRIM, p_a + t_dir * wt_a + up_z * (edge_plinth_top - 0.065), t_dir, up_z, out_n, wt_b - wt_a, 0.068, 0.036)
                            if band_start_z > edge_plinth_top + 0.02:
                                _add_quad_uv(
                                    bm, uv_layer, MAT_WALL,
                                    p_a + t_dir * p_u + up_z * edge_plinth_top, p_a + t_dir * ou0c + up_z * edge_plinth_top,
                                    p_a + t_dir * ou0c + up_z * band_start_z, p_a + t_dir * p_u + up_z * band_start_z,
                                    u_beg + p_u, edge_plinth_top - base_z, u_beg + ou0c, band_start_z - base_z,
                                )
                        p_u = ou1c
                if seg_len - p_u > 0.01:
                    _add_quad_uv(
                        bm, uv_layer, MAT_PLINTH,
                        p_a + t_dir * p_u + up_z * skirt_z, p_a + t_dir * seg_len + up_z * skirt_z,
                        p_a + t_dir * seg_len + up_z * edge_plinth_top, p_a + t_dir * p_u + up_z * edge_plinth_top,
                        u_beg + p_u, skirt_z - base_z, u_end, edge_plinth_top - base_z,
                    )
                    if (not edge_simple_lod) and (seg_len - p_u) >= 0.45 and edge_plinth_top > edge_hi_z + 0.14:
                        for wt_a, wt_b in _clear_u_subintervals(
                            p_a, t_dir, out_n, p_u, seg_len, edge_plinth_top - 0.10, edge_plinth_top + 0.04,
                            req_clear_m=0.18, self_idx=self_idx, all_aabbs=all_aabbs, all_fps=all_fps,
                            all_base_zs=all_base_zs, all_top_zs=all_top_zs, min_piece_m=0.35,
                        ):
                            _add_box_uv(bm, uv_layer, MAT_TRIM, p_a + t_dir * wt_a + up_z * (edge_plinth_top - 0.065), t_dir, up_z, out_n, wt_b - wt_a, 0.068, 0.036)
                        # Recessed dark crawlspace vent grille on clear long tall residential plinth spans
                        if (not is_commercial) and hero_near and (seg_len - p_u) >= 3.2 and (edge_plinth_top - edge_hi_z) >= 0.42:
                            vu = p_u + 0.5 * (seg_len - p_u) - 0.22
                            vz = edge_plinth_top - 0.34
                            v_clr = _exact_box_clear_depth(
                                p_a, t_dir, out_n, vu - 0.04, vu + 0.48, vz - 0.04, vz + 0.24,
                                self_idx, all_aabbs, all_fps, all_base_zs, all_top_zs, max_probe_m=0.40,
                            )
                            if _allowed_proj_from_clear(v_clr, max_probe_m=0.40, safety_m=0.03) >= 0.03:
                                _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, p_a + t_dir * vu + up_z * vz, t_dir, up_z, out_n, 0.44, 0.20, 0.022)
                    if band_start_z > edge_plinth_top + 0.02:
                        _add_quad_uv(
                            bm, uv_layer, MAT_WALL,
                            p_a + t_dir * p_u + up_z * edge_plinth_top, p_a + t_dir * seg_len + up_z * edge_plinth_top,
                            p_a + t_dir * seg_len + up_z * band_start_z, p_a + t_dir * p_u + up_z * band_start_z,
                            u_beg + p_u, edge_plinth_top - base_z, u_end, band_start_z - base_z,
                        )

            # Emit wall piers, spandrels, headers, and openings cleanly around sorted intervals
            cur_u = 0.0
            for idx_o, (ou0, ou1, oz0, oz1, okind, extra) in enumerate(openings):
                ou0 = max(cur_u + 0.04, ou0)
                ou1 = min(seg_len - 0.04, ou1)
                if ou1 <= ou0 + 0.25:
                    continue

                if ou0 > cur_u + 0.01:
                    _add_quad_uv(
                        bm, uv_layer, MAT_WALL,
                        p_a + t_dir * cur_u + up_z * band_z0,
                        p_a + t_dir * ou0 + up_z * band_z0,
                        p_a + t_dir * ou0 + up_z * fz1,
                        p_a + t_dir * cur_u + up_z * fz1,
                        u_beg + cur_u, band_z0 - base_z, u_beg + ou0, fz1 - base_z,
                    )

                if okind == "bay":
                    if oz0 > band_z0 + 0.02:
                        _add_quad_uv(
                            bm, uv_layer, MAT_WALL,
                            p_a + t_dir * ou0 + up_z * band_z0,
                            p_a + t_dir * ou1 + up_z * band_z0,
                            p_a + t_dir * ou1 + up_z * oz0,
                            p_a + t_dir * ou0 + up_z * oz0,
                            u_beg + ou0, band_z0 - base_z, u_beg + ou1, oz0 - base_z,
                        )
                    bay_depth = 0.48 if bay_is_angled else 0.42
                    is_bot_bay = (fi == valid_bay_floors[0]) if valid_bay_floors else True
                    is_top_bay = (fi == valid_bay_floors[-1]) if valid_bay_floors else True
                    _emit_sf_bay_window(
                        bm, uv_layer, p_a, t_dir, up_z, out_n,
                        ou0, ou1, oz0, fz1, base_z,
                        bay_depth=bay_depth,
                        angled=bay_is_angled,
                        bay_hash=h + fi * 37 + ei * 19 + idx_o * 13,
                        divided_upper=divided_upper,
                        is_top_bay=is_top_bay,
                        is_bottom_bay=is_bot_bay,
                    )
                    stats["bay_windows_built"] += 1
                    cur_u = ou1
                    continue

                # Compute exact Gate N1 outward clearance & safe inward room depth for this opening
                open_clr = _exact_box_clear_depth(
                    p_a, t_dir, out_n, ou0 - 0.12, ou1 + 0.12, oz0 - 0.14, fz1 + 0.12,
                    self_idx, all_aabbs, all_fps, all_base_zs, all_top_zs, max_probe_m=3.60,
                )
                open_allow = _allowed_proj_from_clear(open_clr, max_probe_m=3.60, safety_m=0.04)
                open_in_d = _safe_opening_interior_depth(p_a, t_dir, in_n, ou0, ou1, fp, max_depth_m=4.60, margin_m=0.42)
                if open_in_d < (0.62 if okind in ("window", "storefront") else 0.95):
                    # Keep the envelope solid at a narrow return.
                    _add_quad_uv(bm, uv_layer, MAT_WALL,
                                 p_a+t_dir*ou0+up_z*oz0, p_a+t_dir*ou1+up_z*oz0,
                                 p_a+t_dir*ou1+up_z*oz1, p_a+t_dir*ou0+up_z*oz1,
                                 u_beg+ou0, oz0-base_z, u_beg+ou1, oz1-base_z)
                    # The header and plinth below remain part of the wall.
                    okind = "closed_return"
                sf_simple = edge_simple_lod or (min_dist > 68.0 and not is_street_facing)
                use_sf_storefront = (
                    okind == "storefront"
                    and sf_detail is not None
                    and sf_slots is not None
                    and open_allow >= 0.08
                    and open_in_d >= 1.20
                )

                # Spandrel below opening (when `sf_detail` owns storefront bulkhead, emit crisp 5 cm recess returns instead!)
                if oz0 > band_z0 + 0.02:
                    if use_sf_storefront:
                        # Seal 5 cm vertical side returns between wall face (0.0) and recessed tiled/wood bulkhead (-0.05)
                        bl_0 = p_a + t_dir * ou0 + up_z * band_z0
                        bl_1 = p_a + t_dir * ou0 + up_z * oz0
                        br_0 = p_a + t_dir * ou1 + up_z * band_z0
                        br_1 = p_a + t_dir * ou1 + up_z * oz0
                        _add_quad_uv(bm, uv_layer, MAT_WALL, bl_0, bl_0 + in_n * 0.055, bl_1 + in_n * 0.055, bl_1, 0.0, 0.0, 0.055, oz0 - band_z0)
                        _add_quad_uv(bm, uv_layer, MAT_WALL, br_0 + in_n * 0.055, br_0, br_1, br_1 + in_n * 0.055, 0.0, 0.0, 0.055, oz0 - band_z0)
                    else:
                        sp_mat = MAT_STORE_WOOD if (okind == "storefront" and (h % 2 == 0)) else MAT_WALL
                        _add_quad_uv(
                            bm, uv_layer, sp_mat,
                            p_a + t_dir * ou0 + up_z * band_z0,
                            p_a + t_dir * ou1 + up_z * band_z0,
                            p_a + t_dir * ou1 + up_z * oz0,
                            p_a + t_dir * ou0 + up_z * oz0,
                            u_beg + ou0, band_z0 - base_z, u_beg + ou1, oz0 - base_z,
                        )
                        if okind == "storefront" and (not edge_simple_lod) and open_allow >= 0.04 and (oz0 - band_z0) >= 0.24 and (ou1 - ou0) >= 0.9:
                            _add_box_uv(
                                bm, uv_layer, MAT_FRAME,
                                p_a + t_dir * (ou0 + 0.12) + up_z * (band_z0 + 0.06),
                                t_dir, up_z, out_n,
                                (ou1 - ou0) - 0.24, max(0.10, (oz0 - band_z0) - 0.14), 0.028,
                            )
                if fz1 > oz1 + 0.02:
                    _add_quad_uv(
                        bm, uv_layer, MAT_WALL,
                        p_a + t_dir * ou0 + up_z * oz1,
                        p_a + t_dir * ou1 + up_z * oz1,
                        p_a + t_dir * ou1 + up_z * fz1,
                        p_a + t_dir * ou0 + up_z * fz1,
                        u_beg + ou0, oz1 - base_z, u_beg + ou1, fz1 - base_z,
                    )

                q_bl = p_a + t_dir * ou0 + up_z * oz0
                q_br = p_a + t_dir * ou1 + up_z * oz0
                q_tr = p_a + t_dir * ou1 + up_z * oz1
                q_tl = p_a + t_dir * ou0 + up_z * oz1
                ow = ou1 - ou0
                oh = oz1 - oz0

                if okind in ("door", "store_door", "garage"):
                    entry_record["openings"].append({
                        "kind": okind, "at": list((q_bl + q_br) * 0.5),
                        "out": [out_n.x, out_n.y], "width": ow, "edge": ei, "planned": bool(match),
                    })
                if okind == "closed_return":
                    pass
                elif okind == "storefront" and use_sf_storefront:
                    # Delegate full commercial storefront bay + weathered matte awning/fascia to `@storefronts`!
                    can_awning = detailed and is_street_facing and (not edge_simple_lod) and (open_allow >= 0.88)
                    can_fascia = (not sf_simple) and is_street_facing and (open_allow >= 0.38)
                    safe_room_d = max(0.85, min(3.45, open_in_d - 0.36))
                    sf_detail.emit_commercial_storefront_bay(
                        bm, uv_layer, sf_slots, p_a, t_dir, up_z, out_n,
                        ou0, ou1, band_z0, oz0, oz1, fz1, base_z, edge_hi_z,
                        street_query, h + fi * 31 + ei * 17 + idx_o * 13,
                        wall_mat_idx=MAT_WALL, plinth_mat_idx=MAT_PLINTH, trim_mat_idx=MAT_TRIM,
                        is_street_facing=is_street_facing,
                        simple_lod=sf_simple,
                        emit_awning=can_awning,
                        emit_fascia=can_fascia,
                        max_room_depth_m=safe_room_d,
                        stats=stats,
                    )
                elif okind in ("window", "storefront"):
                    eff_rec = 0.22 if okind == "storefront" else recess_d
                    eff_rd = max(0.28, min(1.80 if okind == "storefront" else room_d, open_in_d - eff_rec - 0.06))
                    can_sill = (not edge_simple_lod) and (open_allow >= 0.06)
                    _emit_recessed_window_unit(
                        bm, uv_layer, q_bl, t_dir, up_z, out_n, ow, oh,
                        recess_d=eff_rec,
                        room_d=eff_rd,
                        win_hash=h + fi * 31 + ei * 17 + idx_o * 13,
                        is_storefront=(okind == "storefront"),
                        add_sill_lintel=can_sill,
                        add_divided_upper=(okind == "window" and divided_upper),
                        simple_lod=edge_simple_lod,
                        is_masonry=is_masonry,
                        is_clapboard=is_clapboard,
                        sill_proj=min(0.052 if fi >= 1 else 0.042, open_allow),
                    )
                    if okind == "storefront":
                        stats["storefronts_built"] += 1
                    # Fallback commercial awning / steel marquee (strictly Gate N1 clear!)
                    if (
                        okind == "storefront"
                        and detailed
                        and is_street_facing
                        and (oz1 >= edge_hi_z + 2.55)
                        and (open_allow >= 0.68)
                    ):
                        if (not edge_simple_lod) and (fz1 - oz1) >= 0.42:
                            _add_box_uv(
                                bm, uv_layer, MAT_FRAME,
                                p_a + t_dir * (ou0 - 0.04) + up_z * (oz1 + 0.06),
                                t_dir, up_z, out_n,
                                ow + 0.08, min(0.36, fz1 - oz1 - 0.10), 0.036,
                            )
                        aw_mode = (h + ei) % 4
                        if aw_mode in (0, 1):
                            aw_top = min(fz1 - 0.08, oz1 + 0.34)
                            aw_bot = max(edge_hi_z + 2.52, oz1 - 0.14)
                            aw_proj = min(0.56, open_allow - 0.04)
                            if aw_top > aw_bot + 0.15 and aw_proj >= 0.35:
                                aa0 = p_a + t_dir * (ou0 - 0.05) + up_z * aw_top
                                ab0 = p_a + t_dir * (ou1 + 0.05) + up_z * aw_top
                                aa1 = p_a + t_dir * (ou0 - 0.05) + up_z * aw_bot + out_n * aw_proj
                                ab1 = p_a + t_dir * (ou1 + 0.05) + up_z * aw_bot + out_n * aw_proj
                                _add_quad_uv(bm, uv_layer, MAT_AWNING, aa1, ab1, ab0, aa0, 0.0, 0.0, ow + 0.1, 0.72)
                                _add_quad_uv(bm, uv_layer, MAT_AWNING, aa1 - up_z * 0.15, ab1 - up_z * 0.15, ab1, aa1, 0.0, 0.0, ow + 0.1, 0.15)
                                _add_tri_uv(bm, uv_layer, MAT_AWNING, aa0, p_a + t_dir * (ou0 - 0.05) + up_z * aw_bot, aa1, (0, 1), (0, 0), (1, 0))
                                _add_tri_uv(bm, uv_layer, MAT_AWNING, ab0, ab1, p_a + t_dir * (ou1 + 0.05) + up_z * aw_bot, (0, 1), (1, 0), (0, 0))
                                _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, p_a + t_dir * (ou0 - 0.02) + up_z * aw_bot, t_dir, up_z, out_n, 0.025, 0.025, aw_proj)
                                _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, p_a + t_dir * (ou1 - 0.005) + up_z * aw_bot, t_dir, up_z, out_n, 0.025, 0.025, aw_proj)
                        elif aw_mode == 2:
                            mq_z = max(edge_hi_z + 2.60, oz1 + 0.02)
                            mq_proj = min(0.62, open_allow - 0.04)
                            if mq_z + 0.14 < fz1 and mq_proj >= 0.35:
                                _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, p_a + t_dir * (ou0 - 0.08) + up_z * mq_z, t_dir, up_z, out_n, ow + 0.16, 0.10, mq_proj)
                                for tu in (ou0 + 0.18, ou1 - 0.18):
                                    p_tip = p_a + t_dir * tu + up_z * (mq_z + 0.08) + out_n * (mq_proj - 0.08)
                                    p_anc = p_a + t_dir * tu + up_z * min(fz1 - 0.05, mq_z + 0.48)
                                    rv = p_anc - p_tip
                                    rl = rv.length
                                    if rl > 0.2:
                                        rd = rv / rl
                                        ru = rd.cross(t_dir).normalized()
                                        _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, p_tip, rd, ru, t_dir, rl, 0.020, 0.020)

                elif okind == "store_door":
                    if sf_detail is not None and sf_slots is not None and open_allow >= 0.08 and open_in_d >= 2.35:
                        safe_lobby_d = max(0.90, min(3.15, open_in_d - 1.42))
                        sf_detail.emit_commercial_entry_alcove(
                            bm, uv_layer, sf_slots, p_a, t_dir, up_z, out_n,
                            ou0, ou1, oz0, oz1, skirt_z, h + ei * 19 + idx_o * 7,
                            wall_mat_idx=MAT_WALL, plinth_mat_idx=MAT_PLINTH, trim_mat_idx=MAT_TRIM,
                            simple_lod=sf_simple,
                            max_lobby_depth_m=safe_lobby_d,
                            stats=stats,
                        )
                    else:
                        d_depth = min(0.92, max(0.35, open_in_d * 0.38))
                        d_off = in_n * d_depth
                        _add_quad_uv(bm, uv_layer, MAT_GLASS, q_bl, q_bl + d_off, q_tl + d_off, q_tl, 0.0, 0.0, d_depth, oh)
                        _add_quad_uv(bm, uv_layer, MAT_GLASS, q_br + d_off, q_br, q_tr, q_tr + d_off, 0.0, 0.0, d_depth, oh)
                        _add_quad_uv(bm, uv_layer, MAT_INT_WARM, q_tl + d_off, q_tr + d_off, q_tr, q_tl, 0.0, 0.0, ow, d_depth)
                        _add_quad_uv(bm, uv_layer, MAT_APRON, q_bl, q_br, q_br + d_off, q_bl + d_off, 0.0, 0.0, ow, d_depth)
                        _add_box_uv(bm, uv_layer, MAT_STORE_CEIL_LIT, q_tl + t_dir * (ow * 0.35) + in_n * (d_depth * 0.60) - up_z * 0.02, t_dir, up_z, out_n, ow * 0.30, 0.02, 0.22)
                        if oz0 > skirt_z + 0.02:
                            _add_quad_uv(bm, uv_layer, MAT_PLINTH, p_a + t_dir * ou0 + up_z * skirt_z, p_a + t_dir * ou1 + up_z * skirt_z, q_br, q_bl, 0.0, 0.0, ow, oz0 - skirt_z)
                        transom_z = min(oz1 - 0.32, oz0 + 2.12)
                        _add_box_uv(bm, uv_layer, MAT_FRAME, q_bl + d_off, t_dir, up_z, out_n, ow, 0.22, 0.05)
                        _add_box_uv(bm, uv_layer, MAT_FRAME, q_bl + d_off, t_dir, up_z, out_n, 0.08, oh, 0.05)
                        _add_box_uv(bm, uv_layer, MAT_FRAME, q_br - t_dir * 0.08 + d_off, t_dir, up_z, out_n, 0.08, oh, 0.05)
                        _add_box_uv(bm, uv_layer, MAT_FRAME, p_a + t_dir * ou0 + up_z * (transom_z - 0.04) + d_off, t_dir, up_z, out_n, ow, 0.07, 0.05)
                        _add_box_uv(bm, uv_layer, MAT_HVAC, p_a + t_dir * (ou0 + 0.12) + up_z * (oz0 + 0.98) + d_off + out_n * 0.04, t_dir, up_z, out_n, max(0.2, ow - 0.24), 0.045, 0.05)
                        _add_quad_uv(bm, uv_layer, MAT_GLASS, q_bl + up_z * 0.22 + d_off + in_n * 0.015, q_br + up_z * 0.22 + d_off + in_n * 0.015, q_tr + d_off + in_n * 0.015, q_tl + d_off + in_n * 0.015, 0.0, 0.0, ow, oh - 0.22)
                        lobby_back = max(0.30, min(1.45, open_in_d - d_depth - 0.08))
                        _add_quad_uv(bm, uv_layer, MAT_STORE_WALL, q_bl + in_n * (d_depth + lobby_back), q_br + in_n * (d_depth + lobby_back), q_tr + in_n * (d_depth + lobby_back), q_tl + in_n * (d_depth + lobby_back), 0.0, 0.0, ow, oh)

                elif okind == "door":
                    dg_eff = extra if extra is not None else edge_lo_z
                    d_mid = p_a + t_dir * (0.5 * (ou0 + ou1))
                    _, d_cls = street_query.sample_surface(d_mid.x + out_n.x * 0.45, d_mid.y + out_n.y * 0.45, top_z)
                    d_sw_s, _ = street_query.find_sidewalk_ahead(d_mid, out_n, top_z, max_dist=5.5)
                    flush_with_sw = (d_cls != "lot") or (d_sw_s is not None and d_sw_s < 0.65)
                    near_edge_garage = any(max(ou0 - gu1, gu0 - ou1) < 3.2 for (gu0, gu1) in edge_garage_spans)
                    near_other_garage = any((d_mid - gp).length < 4.5 for gp in emitted_garage_world_pts)
                    clear_of_gar = (not near_edge_garage) and (not near_other_garage)
                    door_clr = _exact_box_clear_depth(
                        p_a, t_dir, out_n, ou0 - 0.30, ou1 + 0.30, min(dg_eff, oz0) - 0.20, oz1 + 0.24,
                        self_idx, all_aabbs, all_fps, all_base_zs, all_top_zs, max_probe_m=3.60,
                    )
                    door_allow = _allowed_proj_from_clear(door_clr, max_probe_m=3.60, safety_m=0.04)
                    max_stoop = min(1.12, (d_sw_s - 0.18) if d_sw_s is not None else 0.92, max(0.0, door_allow - 0.12))

                    if sf_detail is not None and sf_slots is not None and door_allow >= 0.14 and open_in_d >= 2.45:
                        d_res = sf_detail.emit_residential_entry_and_stoop(
                            bm, uv_layer, sf_slots, p_a, t_dir, up_z, out_n,
                            ou0, ou1, oz0, oz1, dg_eff, skirt_z, street_query,
                            h + ei * 23 + idx_o * 11,
                            wall_mat_idx=MAT_WALL, plinth_mat_idx=MAT_PLINTH, trim_mat_idx=MAT_TRIM,
                            is_clapboard=is_clapboard,
                            flush_with_sidewalk=flush_with_sw,
                            max_stoop_proj_m=max_stoop,
                            clear_of_garages=clear_of_gar,
                            simple_lod=sf_simple,
                            stats=stats,
                        )
                        if d_res.get("stoop_emitted"):
                            emitted_stoop_world_pts.append(d_mid)
                    else:
                        d_depth = min(0.78 if flush_with_sw else 0.58, max(0.30, open_in_d * 0.45))
                        d_off = in_n * d_depth
                        _add_quad_uv(bm, uv_layer, MAT_WALL, q_bl, q_bl + d_off, q_tl + d_off, q_tl, 0.0, 0.0, d_depth, oh)
                        _add_quad_uv(bm, uv_layer, MAT_WALL, q_br + d_off, q_br, q_tr, q_tr + d_off, 0.0, 0.0, d_depth, oh)
                        _add_quad_uv(bm, uv_layer, MAT_TRIM, q_tl + d_off, q_tr + d_off, q_tr, q_tl, 0.0, 0.0, ow, d_depth)
                        _add_quad_uv(bm, uv_layer, MAT_APRON, q_bl, q_br, q_br + d_off, q_bl + d_off, 0.0, 0.0, ow, d_depth)
                        if oz0 > skirt_z + 0.02:
                            _add_quad_uv(bm, uv_layer, MAT_PLINTH, p_a + t_dir * ou0 + up_z * skirt_z, p_a + t_dir * ou1 + up_z * skirt_z, q_br, q_bl, 0.0, 0.0, ow, oz0 - skirt_z)
                        if door_allow >= 0.05:
                            _add_box_uv(bm, uv_layer, MAT_TRIM, q_tl - t_dir * 0.07 + in_n * 0.02, t_dir, up_z, out_n, ow + 0.14, 0.13, min(0.055, door_allow + 0.02))
                            _add_box_uv(bm, uv_layer, MAT_TRIM, q_bl - t_dir * 0.07 + in_n * 0.01, t_dir, up_z, out_n, 0.07, oh, min(0.035, door_allow + 0.01))
                            _add_box_uv(bm, uv_layer, MAT_TRIM, q_br + in_n * 0.01, t_dir, up_z, out_n, 0.07, oh, min(0.035, door_allow + 0.01))
                        transom_z = min(oz1 - 0.28, oz0 + 2.04)
                        _add_quad_uv(bm, uv_layer, MAT_DOOR, q_bl + d_off, q_br + d_off, p_a + t_dir * ou1 + up_z * transom_z + d_off, p_a + t_dir * ou0 + up_z * transom_z + d_off, 0.0, 0.0, ow, transom_z - oz0)
                        _add_box_uv(bm, uv_layer, MAT_FRAME, q_bl + d_off, t_dir, up_z, out_n, ow, 0.09, 0.04)
                        _add_box_uv(bm, uv_layer, MAT_FRAME, p_a + t_dir * ou0 + up_z * (transom_z - 0.04) + d_off, t_dir, up_z, out_n, ow, 0.06, 0.05)
                        if oz1 > transom_z + 0.12:
                            tr_in = max(0.22, min(0.70, open_in_d - d_depth - 0.06))
                            _add_quad_uv(bm, uv_layer, MAT_GLASS, p_a + t_dir * ou0 + up_z * transom_z + d_off, p_a + t_dir * ou1 + up_z * transom_z + d_off, q_tr + d_off, q_tl + d_off, 0.0, 0.0, ow, oz1 - transom_z)
                            _add_quad_uv(bm, uv_layer, MAT_INT_WARM, p_a + t_dir * ou0 + up_z * transom_z + in_n * (d_depth + tr_in), p_a + t_dir * ou1 + up_z * transom_z + in_n * (d_depth + tr_in), q_tr + in_n * (d_depth + tr_in), q_tl + in_n * (d_depth + tr_in), 0.0, 0.0, ow, oz1 - transom_z)
                        if clear_of_gar and (not flush_with_sw) and (oz0 - dg_eff) > 0.14 and max_stoop >= 0.45:
                            _emit_entry_stoop_steps(bm, uv_layer, p_a, t_dir, out_n, ou0, ou1, oz0, dg_eff, max_stoop, skirt_z)
                            emitted_stoop_world_pts.append(d_mid)
                            stats["stoops_built"] += 1

                    # Cantilevered bracketed entry porch gable hood on detached 1-story SF cottages (Gate N1 clear!)
                    if (
                        floors == 1
                        and (not is_commercial)
                        and (not flush_with_sw)
                        and (not edge_simple_lod)
                        and clear_of_gar
                        and door_allow >= 0.78
                    ):
                        hood_proj = min(0.68, door_allow - 0.08)
                        hood_u0 = max(0.18, ou0 - 0.22)
                        hood_u1 = min(seg_len - 0.18, ou1 + 0.22)
                        hood_w = hood_u1 - hood_u0
                        hz0 = min(oz1 + 0.08, top_z - 0.42)
                        hood_rise = min(0.34, max(0.18, top_z - hz0 - 0.10))
                        if hood_w >= 1.15 and hz0 >= oz1 + 0.02:
                            # Soffit & fascia plate + pitched mini-gable roof + 2 Craftsman knee-brackets
                            _add_box_uv(bm, uv_layer, MAT_TRIM, p_a + t_dir * hood_u0 + up_z * (hz0 - 0.045), t_dir, up_z, out_n, hood_w, 0.055, hood_proj)
                            hu_mid = 0.5 * (hood_u0 + hood_u1)
                            hp_bl = p_a + t_dir * hood_u0 + up_z * (hz0 + 0.01)
                            hp_br = p_a + t_dir * hood_u1 + up_z * (hz0 + 0.01)
                            hp_fl = hp_bl + out_n * hood_proj
                            hp_fr = hp_br + out_n * hood_proj
                            hp_rb = p_a + t_dir * hu_mid + up_z * (hz0 + 0.01 + hood_rise)
                            hp_rf = hp_rb + out_n * hood_proj
                            h_sl = math.hypot(0.5 * hood_w, hood_rise)
                            _add_quad_uv(bm, uv_layer, MAT_ROOF_PITCHED, hp_bl, hp_fl, hp_rf, hp_rb, 0.0, 0.0, hood_proj, h_sl)
                            _add_quad_uv(bm, uv_layer, MAT_ROOF_PITCHED, hp_fr, hp_br, hp_rb, hp_rf, 0.0, 0.0, hood_proj, h_sl)
                            _add_tri_uv(bm, uv_layer, MAT_TRIM, hp_fl, hp_fr, hp_rf, (0.0, 0.0), (hood_w, 0.0), (hood_w * 0.5, hood_rise))
                            for bu_k in (hood_u0 + 0.12, hood_u1 - 0.16):
                                pk_w = p_a + t_dir * bu_k + up_z * (hz0 - 0.42)
                                pk_t = p_a + t_dir * bu_k + up_z * (hz0 - 0.04) + out_n * (hood_proj - 0.10)
                                kv = pk_t - pk_w
                                kl = kv.length
                                if kl > 0.15:
                                    kd = kv / kl
                                    ku = kd.cross(t_dir)
                                    if ku.z < 0.0:
                                        ku = -ku
                                    ku.normalize()
                                    _add_box_uv(bm, uv_layer, MAT_TRIM, pk_w, kd, ku, t_dir, kl, 0.055, 0.055)

                elif okind == "garage":
                    if sf_detail is not None and sf_slots is not None:
                        sf_detail.emit_residential_garage_bay(
                            bm, uv_layer, sf_slots, p_a, t_dir, up_z, out_n,
                            ou0, ou1, oz0, oz1, skirt_z, top_z, street_query,
                            h + ei * 29 + idx_o * 13,
                            wall_mat_idx=MAT_WALL, plinth_mat_idx=MAT_PLINTH, trim_mat_idx=MAT_TRIM,
                            apron_dist_m=extra,
                            simple_lod=edge_simple_lod,
                            stats=stats,
                        )
                        emitted_garage_world_pts.append(p_a + t_dir * (0.5 * (ou0 + ou1)))
                    else:
                        g_depth = 0.26
                        g_off = in_n * g_depth
                        _add_quad_uv(bm, uv_layer, MAT_APRON, q_bl, q_br, q_br + g_off, q_bl + g_off, 0.0, 0.0, ow, g_depth)
                        if oz0 > skirt_z + 0.02:
                            _add_quad_uv(bm, uv_layer, MAT_PLINTH, p_a + t_dir * ou0 + up_z * skirt_z, p_a + t_dir * ou1 + up_z * skirt_z, q_br, q_bl, 0.0, 0.0, ow, oz0 - skirt_z)
                        _add_quad_uv(bm, uv_layer, MAT_WALL, q_bl, q_bl + g_off, q_tl + g_off, q_tl, 0.0, 0.0, g_depth, oh)
                        _add_quad_uv(bm, uv_layer, MAT_WALL, q_br + g_off, q_br, q_tr, q_tr + g_off, 0.0, 0.0, g_depth, oh)
                        _add_quad_uv(bm, uv_layer, MAT_TRIM, q_tl + g_off, q_tr + g_off, q_tr, q_tl, 0.0, 0.0, ow, g_depth)
                        _add_box_uv(bm, uv_layer, MAT_TRIM, q_tl - t_dir * 0.06 + in_n * 0.02, t_dir, up_z, out_n, ow + 0.12, 0.10, 0.04)
                        pane_z0 = oz0 + oh * 0.78
                        pane_z1 = oz1 - 0.10
                        _add_quad_uv(bm, uv_layer, MAT_GARAGE, q_bl + g_off, q_br + g_off, p_a + t_dir * ou1 + up_z * pane_z0 + g_off, p_a + t_dir * ou0 + up_z * pane_z0 + g_off, 0.0, 0.0, ow, pane_z0 - oz0)
                        _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, q_bl + g_off, t_dir, up_z, out_n, ow, 0.045, 0.025)
                        n_rows, n_cols = 3, 4
                        row_h = (pane_z0 - oz0 - 0.08) / n_rows
                        col_w = (ow - 0.14) / n_cols
                        for r_i in range(n_rows):
                            rz = oz0 + 0.05 + r_i * row_h
                            _add_box_uv(bm, uv_layer, MAT_FRAME, p_a + t_dir * ou0 + up_z * rz + g_off, t_dir, up_z, out_n, ow, 0.028, 0.024)
                            if not edge_simple_lod:
                                for c_i in range(n_cols):
                                    pu = ou0 + 0.07 + c_i * col_w + 0.045
                                    pw = max(0.12, col_w - 0.09)
                                    ph = max(0.12, row_h - 0.11)
                                    _add_box_uv(bm, uv_layer, MAT_GARAGE, p_a + t_dir * pu + up_z * (rz + 0.055) + g_off, t_dir, up_z, out_n, pw, ph, 0.026)
                        _add_box_uv(bm, uv_layer, MAT_FRAME, p_a + t_dir * ou0 + up_z * pane_z0 + g_off, t_dir, up_z, out_n, ow, 0.036, 0.028)
                        _add_box_uv(bm, uv_layer, MAT_FIRE_ESCAPE, p_a + t_dir * (ou0 + ow * 0.5 - 0.08) + up_z * (oz0 + oh * 0.38) + g_off, t_dir, up_z, out_n, 0.16, 0.026, 0.042)
                        _add_quad_uv(bm, uv_layer, MAT_GARAGE, p_a + t_dir * ou0 + up_z * pane_z1 + g_off, p_a + t_dir * ou1 + up_z * pane_z1 + g_off, q_tr + g_off, q_tl + g_off, 0.0, 0.0, ow, oz1 - pane_z1)
                        _add_quad_uv(bm, uv_layer, MAT_GLASS, p_a + t_dir * ou0 + up_z * pane_z0 + g_off + in_n * 0.015, p_a + t_dir * ou1 + up_z * pane_z0 + g_off + in_n * 0.015, p_a + t_dir * ou1 + up_z * pane_z1 + g_off + in_n * 0.015, p_a + t_dir * ou0 + up_z * pane_z1 + g_off + in_n * 0.015, 0.0, 0.0, ow, pane_z1 - pane_z0)
                        _add_quad_uv(bm, uv_layer, MAT_INT_COOL, p_a + t_dir * ou0 + up_z * pane_z0 + g_off + in_n * 0.55, p_a + t_dir * ou1 + up_z * pane_z0 + g_off + in_n * 0.55, p_a + t_dir * ou1 + up_z * pane_z1 + g_off + in_n * 0.55, p_a + t_dir * ou0 + up_z * pane_z1 + g_off + in_n * 0.55, 0.0, 0.0, ow, pane_z1 - pane_z0)
                        for k in range(5):
                            mu = ou0 + ow * (k / 4.0)
                            _add_box_uv(bm, uv_layer, MAT_GARAGE, p_a + t_dir * (mu - 0.03) + up_z * pane_z0 + g_off, t_dir, up_z, out_n, 0.06, pane_z1 - pane_z0, 0.028)
                        stats["garages_built"] += 1
                        emitted_garage_world_pts.append(p_a + t_dir * (0.5 * (ou0 + ou1)))
                        if extra is not None and extra > 0.25:
                            _emit_driveway_apron(bm, uv_layer, p_a, t_dir, out_n, ou0, ou1, oz0 - 0.015, extra, street_query, top_z, skirt_z)
                            stats["garages_with_apron"] += 1

                cur_u = ou1

            if seg_len - cur_u > 0.01:
                _add_quad_uv(
                    bm, uv_layer, MAT_WALL,
                    p_a + t_dir * cur_u + up_z * band_z0,
                    p_a + t_dir * seg_len + up_z * band_z0,
                    p_a + t_dir * seg_len + up_z * fz1,
                    p_a + t_dir * cur_u + up_z * fz1,
                    u_beg + cur_u, band_z0 - base_z, u_end, fz1 - base_z,
                )

            # Gate N1-clipped belt-course / stringcourse molding (ZERO penetration into touching shorter neighbors!)
            add_belt = (fi == 0 and eff_uf > 0 and fz1 >= edge_hi_z + 2.85) or (floors >= 6 and fi > 0 and (fi % 3 == 0) and fz1 < top_z - 1.5)
            if add_belt:
                for bc_a, bc_b in _clear_u_subintervals(
                    p_a, t_dir, out_n, 0.0, seg_len, fz1 - 0.14, fz1 + 0.06,
                    req_clear_m=0.26, self_idx=self_idx, all_aabbs=all_aabbs, all_fps=all_fps,
                    all_base_zs=all_base_zs, all_top_zs=all_top_zs, min_piece_m=0.45,
                ):
                    _add_box_uv(
                        bm, uv_layer, MAT_CORNICE if is_commercial else MAT_TRIM,
                        p_a + t_dir * bc_a + up_z * (fz1 - 0.11) + in_n * 0.02,
                        t_dir, up_z, out_n,
                        bc_b - bc_a, 0.14, 0.085,
                    )

        # --- 3F. Iconic External Wrought-Iron SF Fire Escape (Gate N1 Clear!) ---
        if (
            (not fire_escape_placed_on_bldg)
            and (not edge_simple_lod)
            and (not neighbor_within_2m)
            and (is_street_facing or (floors >= 4 and facing_walk > 0.15))
            and len(upper_fire_escape_zs) >= 2
            and seg_len >= 5.2
            and (is_masonry or typology in ("commercial", "modern") or floors >= 4)
            and ((h + ei) % 3 != 2)
        ):
            fe_w = min(2.85, max(2.15, seg_len * 0.26))
            fe_cand_u: Optional[float] = None
            if not bay_spans:
                fe_cand_u = seg_len * (0.50 if seg_len < 12.0 else 0.36)
            else:
                gaps = []
                prev_x = 0.45
                for bu0, bu1 in bay_spans:
                    if bu0 - prev_x >= fe_w + 0.35:
                        gaps.append((prev_x, bu0))
                    prev_x = bu1
                if (seg_len - 0.45) - prev_x >= fe_w + 0.35:
                    gaps.append((prev_x, seg_len - 0.45))
                if gaps:
                    best_g = max(gaps, key=lambda g: g[1] - g[0])
                    fe_cand_u = 0.5 * (best_g[0] + best_g[1])
            if fe_cand_u is not None:
                fe_clr = _exact_box_clear_depth(
                    p_a, t_dir, out_n, fe_cand_u - fe_w * 0.5 - 0.08, fe_cand_u + fe_w * 0.5 + 0.08,
                    upper_fire_escape_zs[0] - 0.48, top_z + parapet_h + 0.60,
                    self_idx, all_aabbs, all_fps, all_base_zs, all_top_zs, max_probe_m=2.20,
                )
                if _allowed_proj_from_clear(fe_clr, max_probe_m=2.20, safety_m=0.05) >= 0.76:
                    _emit_sf_fire_escape(
                        bm, uv_layer, p_a, t_dir, up_z, out_n,
                        u_center=fe_cand_u,
                        width_m=fe_w,
                        floor_zs=upper_fire_escape_zs[:8],
                        top_z=top_z,
                        parapet_h=parapet_h,
                    )
                    fire_escape_placed_on_bldg = True
                    stats["fire_escapes_built"] += 1
                else:
                    stats["projections_clamped"] += 1

    # Weld shared vertices ONLY on curved wall/plinth arcs for smooth curved shading
    if curved_weld_verts:
        valid_cw = [v for v in curved_weld_verts if v.is_valid]
        if valid_cw:
            bmesh.ops.remove_doubles(bm, verts=valid_cw, dist=2e-4)

    # All faces are authored with deterministic outward CCW winding (avoiding `recalc_face_normals`
    # flipping open flat-roof caps or single-sided exterior facade quads!). Guarantee roof caps +Z.
    bm.normal_update()
    for f in bm.faces:
        if f.material_index == MAT_ROOF_FLAT and f.normal.z < 0.0:
            f.normal_flip()
    bm.normal_update()
    mesh = bpy.data.meshes.new(f"bldg_s2_{bid}")
    bm.to_mesh(mesh)
    bm.free()

    for m in mat_list:
        mesh.materials.append(m)
    mesh.update()

    obj = bpy.data.objects.new(f"bldg_s2_{bid}", mesh)
    return obj


def build_stage2_buildings(
    buildings_json: dict,
    walk_points_xy: List[Tuple[float, float]],
    collection: bpy.types.Collection,
    street_bvh=None,
) -> dict:
    """Build Stage 2 San Francisco architectural facades for every building in `buildings.json`."""
    mat_palette = _build_material_palette()
    sf_palette = sf_detail.build_storefront_material_palette() if sf_detail is not None else None
    street_query = _StreetSurfaceQuery(fallback_bvh=street_bvh)
    raw_buildings_all = buildings_json.get("buildings") or []

    # Defensive Gate N1 identical-ID deduplication (keeps every distinct building ID intact!)
    seen_ids: set = set()
    raw_buildings: List[dict] = []
    duplicate_ids_skipped = 0
    for idx, bldg in enumerate(raw_buildings_all):
        bid = str(bldg.get("id", f"b_{idx}"))
        if bid in seen_ids:
            duplicate_ids_skipped += 1
            continue
        seen_ids.add(bid)
        raw_buildings.append(bldg)

    clean_fps: List[List[Tuple[float, float]]] = []
    aabbs: List[Tuple[float, float, float, float]] = []
    base_zs: List[float] = []
    top_zs: List[float] = []
    for bldg in raw_buildings:
        raw_fp = bldg.get("footprint_xy") or []
        fp = _clean_ccw_footprint([(float(p[0]), float(p[1])) for p in raw_fp])
        if bldg.get('approaches'):
            from modules.entry_walls import exposed_bays
            fp = exposed_bays(fp, bldg['approaches'])
        clean_fps.append(fp)
        base_z = float(bldg.get("base_z_m", 0.0))
        height_m = max(3.4, float(bldg.get("height_m") or 9.5))
        base_zs.append(base_z)
        top_zs.append(base_z + height_m)
        if fp:
            xs = [p[0] for p in fp]
            ys = [p[1] for p in fp]
            aabbs.append((min(xs), min(ys), max(xs), max(ys)))
        else:
            aabbs.append((1e9, 1e9, -1e9, -1e9))

    stats = {
        "buildings_built": 0,
        "building_triangles": 0,
        "roof_tris": 0,
        "bay_windows_built": 0,
        "pitched_roofs_built": 0,
        "garages_built": 0,
        "garages_with_apron": 0,
        "stoops_built": 0,
        "curved_window_bays": 0,
        "storefronts_built": 0,
        "awnings_built": 0,
        "commercial_alcoves_built": 0,
        "fire_escapes_built": 0,
        "downspouts_built": 0,
        "projections_clamped": 0,
        "duplicate_ids_skipped": duplicate_ids_skipped,
        "storefronts_detail_active": bool(sf_detail is not None and sf_palette is not None),
    }

    for idx, bldg in enumerate(raw_buildings):
        obj = _build_single_building_mesh(
            bldg, idx, clean_fps[idx], aabbs, clean_fps, base_zs, top_zs,
            mat_palette, walk_points_xy, street_query, stats,
            sf_palette=sf_palette,
        )
        if obj is not None:
            collection.objects.link(obj)
            stats["buildings_built"] += 1
            obj.data.calc_loop_triangles()
            stats["building_triangles"] += len(obj.data.loop_triangles)

    return stats

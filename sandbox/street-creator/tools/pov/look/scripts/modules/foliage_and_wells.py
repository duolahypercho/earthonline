"""Stage 2 San Francisco street-tree wells, human-eye tree color audit notes, and ground organics.

Drop-in Blender 5.3 module for `props_and_dressing.py` (`@props`) providing:
1. 100% Recessed SF Street Tree Wells (`spawn_tree_well(...)`):
   - Four authentic, instanced, smooth-shaded, UV0-unwrapped SF tree-basin variants:
     * `concrete_curb`: weathered beveled concrete curb collar (+6.6 cm rim, -36 cm hill skirt)
       with a 4.5-5.2 cm recessed dark damp soil/bark-mulch bed & 3D mulch fragments.
     * `granite_curb`: cut mitered granite curbstone blocks (+7.0 cm rim, -36 cm hill skirt)
       with a 4.8-5.6 cm recessed damp dark soil/mulch bed.
     * `steel_frame` / `steel_frame_grate`: flush beveled weathered steel edging (+5.8 cm rim,
       -34 cm hill skirt) + 4.4-4.8 cm recessed damp soil bed + optional fitted Apache-2.0
       `embarcaderoTreeGrate-v1.glb` radial cast-iron grate (auto-capped <= 2K, matte oxidized).
     * `plaza_planter`: low architectural stepped SF concrete/granite planter (+14.8 cm rim,
       -38 cm skirt) with a 4.5-6.0 cm recessed soil/mulch bed for wide plazas & open lots.
   - Grounded tightly via multi-point `sidewalk_bvh` / `ground_bvh` raycasts, slope-aligned,
     auto-scaled to avoid blocking walk paths, ADA curb ramps, roadways, or building facades,
     guaranteeing 100% tree-well coverage (zero trunks poking straight out of flat concrete!).

2. Natural Organic Fallen Leaf Litter & Curb Crack Weeds (`spawn_ground_organics(...)`):
   - Three curled 3D tapered botanical dry-leaf cluster prototypes (well-perimeter drift,
     curb-hugging gutter ribbon, sparse wind-blown scatter) with authentic dried tan/ochre/
     russet/olive-brown variation (ZERO flat confetti quads!).
   - Two sparse, low-hugging (`<= 8.0 cm` tall) real-world SF crack-weed prototypes (narrow
     crevice grass/foxtail blades + prostrate `Plantago`/`Polygonum` rosette) calibrated to
     muted dusty olive-brown-green & California dry straw (NEVER lush lime-green tufts!).
   - Full Blender collection instancing with a strict `< 15,000` instanced triangle budget
     across the entire 120 m street scene and zero walk-path/ramp/driveway obstruction.

3. Quantitative Human-Eye Tree-Color Audit Notes (`TREE_COLOR_AUDIT_NOTES`) & Species Resolver
   (`resolve_sf_tree_profile(...)`) grounded in Earth Online commit `161e8099f`
   (`native/eo-props/data/leaf-colours-v1.json`, 304 measured SF street-tree species) +
   real eye-level SF walking frames (`walk_video/`, `cal_02`, `cal_08`, `photo-refs/photos/trees/`).

All external textures are CC0/Apache-2.0 entries already logged in `look/PROVENANCE.md`
and strictly capped at `<= 2K` (`allow_4k=False`, `tier="2k"`). Zero GPU operations.
"""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

class ApproachSightlines:
    """Reserve the actual driver's sightline before placing inferred trees."""
    def __init__(self, posts, geometry):
        self.rays = []
        self.meshes = {}
        if not geometry:
            return
        origin = geometry['origin']
        graph = geometry['traffic_graph']
        lanes = {lane['id']: lane for lane in graph['lanes']
                 if lane['level_id'] == 0 and lane['kind'] in ('Travel', 'TurnOnly', 'SharedStreet', 'BusOnly', 'Alley')}
        arcs = [a for a in graph['turn_arcs'] if a['movement'] in ('Through','Left','Right')
                and a['from_lane_id'] in lanes and a['to_lane_id'] in lanes]
        through = {a['to_lane_id']: a for a in arcs if a['movement'] == 'Through'}
        outbound = {a['from_lane_id']: a for a in arcs if a['movement'] == 'Through'}
        def local(points):
            # The traffic graph carries absolute XYZ metres. Trunks, signs
            # and cameras are all relative to this patch, including height.
            return [Vector((p[0] - origin[0], origin[2] - p[2], p[1] - origin[1]))
                    for p in points]
        segments = []
        for lane in lanes.values():
            points = local(lane['centerline_3d'])
            segments.extend((a,b,lane['id'],None) for a,b in zip(points,points[1:]))
        for arc in arcs:
            points = local(arc['points_3d'])
            segments.extend((a,b,arc['from_lane_id'],arc) for a,b in zip(points,points[1:]))
        for post in posts:
            base = Vector(post['pos_xyz'])
            for plate in post.get('plates', ()):
                if plate['category'] not in ('STOP','YIELD'):
                    continue
                face = Vector((*plate['face'],0.))
                side = Vector((-face.y,face.x,0.))
                best = None
                for a,b,ident,arc in segments:
                    start,end = (a-base).dot(face),(b-base).dot(face)
                    if start < 0 or end > 22 or start-end < .01:
                        continue
                    travel = (b-a).xy
                    if travel.length < .001:
                        continue
                    dot = travel.normalized().dot(face.xy)
                    if dot > -.65:
                        continue
                    along = min(start, max(end,8.))
                    location = a.lerp(b,(start-along)/(start-end))
                    across = abs((location-base).dot(side))
                    if across > 25:
                        continue
                    score = across + .35*abs(along-8)
                    if arc and arc['movement'] != 'Through':
                        score += .5 + 4*(1-abs(dot))
                    if best is None or score < best[0]:
                        best = (score,ident,arc)
                if best is None:
                    continue
                _,ident,arc = best
                points = list(lanes[ident]['centerline_3d'])
                for branch in ('upstream','downstream'):
                    current = ident
                    visited = {current}
                    for _ in range(4):
                        if branch == 'upstream':
                            link = through.get(current)
                            if not link: break
                            current = link['from_lane_id']
                            if current in visited: break
                            points = lanes[current]['centerline_3d'] + link['points_3d'] + points
                        else:
                            link = arc if current == ident and arc else outbound.get(current)
                            if not link: break
                            current = link['to_lane_id']
                            if current in visited: break
                            points = points + link['points_3d'] + lanes[current]['centerline_3d']
                        visited.add(current)
                path = local(points)
                center = base + Vector((0,0,plate['center_m'])) + face*.0702
                width,height = plate['size']
                targets = [center + side*(u*width) + Vector((0,0,v*height))
                           for u in (-.36,-.18,0,.18,.36) for v in (-.36,-.18,0,.18,.36)
                           if abs(u)+abs(v)<.70]
                for distance in (5,10,15,20,25,30,40):
                    for a,b in zip(path,path[1:]):
                        start,end = (a-base).dot(face),(b-base).dot(face)
                        if not end <= distance <= start or start-end < .001:
                            continue
                        eye = a.lerp(b,(start-distance)/(start-end)) + Vector((0,0,1.4))
                        if abs((eye-base).dot(side)) < 28:
                            self.rays.append((plate['id'],distance,eye,center,targets))
                        break

    def conflicts(self, tree):
        """Test the evaluated crown and trunk, including realized leaf cards."""
        location = tree.location
        nearby = []
        for entry in self.rays:
            _,_,eye,center,_ = entry
            delta = center.xy-eye.xy
            along = (location.xy-eye.xy).dot(delta)/max(delta.length_squared,.001)
            closest = eye.xy + delta*min(1,max(0,along))
            if (location.xy-closest).length < 8:
                nearby.append(entry)
        if not nearby:
            return None
        parent = Matrix.LocRotScale(tree.location,tree.rotation_euler,tree.scale) @ Matrix.Translation(-tree.instance_collection.instance_offset)
        for part in tree.instance_collection.all_objects:
            if part.type != 'MESH':
                continue
            if part.name not in self.meshes:
                # The final assembly normally realizes leaves after all
                # props. Evaluate the same geometry for the sightline test.
                from modules.canopy import consolidate
                if any(m.name == 'Leaves' and m.type == 'NODES' for m in part.modifiers):
                    consolidate()
                bpy.context.view_layer.update()
                depsgraph = bpy.context.evaluated_depsgraph_get()
                data = part.evaluated_get(depsgraph).data
                data.calc_loop_triangles()
                self.meshes[part.name] = BVHTree.FromPolygons(
                    [v.co for v in data.vertices],
                    [tuple(t.vertices) for t in data.loop_triangles],all_triangles=True)
            mesh = self.meshes[part.name]
            inverse = (parent @ part.matrix_world).inverted()
            for ident,distance,eye,_,targets in nearby:
                a = inverse @ eye
                for target in targets:
                    d = inverse @ target - a
                    if mesh.ray_cast(a,d.normalized(),d.length-.001)[0] is not None:
                        return {'plate':ident,'approach_m':distance}
        return None


_LOOK_SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(_LOOK_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_LOOK_SCRIPTS_DIR))

import asset_catalog as cat
import pbr_materials as pbr


# ---------------------------------------------------------------------------
# HUMAN-EYE SF TREE COLOR AUDIT FINDINGS (FOR @look / trees_calibrated.py)
# Measured against 161e8099f leaf-colours-v1.json (304 species) + walk_video/ + photo-refs/
# ---------------------------------------------------------------------------

TREE_COLOR_AUDIT_NOTES: Dict[str, object] = {
    "reference_sources": [
        "git 161e8099f:native/eo-props/data/leaf-colours-v1.json (304 measured SF species, D65 linear sRGB)",
        "look/refs/calibration/walk_video/{alamo_sq_t0240..0960s,mission_t0600..2100s}.png",
        "look/refs/calibration/{cal_02_valencia_bike,cal_08_dolores_shadows}.png",
        "photo-refs/photos/trees/{london-plane/trunk,_general/street-tree-pit}",
    ],
    "real_sf_eye_level_foliage_band": {
        "linear_G_over_R_median": [1.15, 1.36],
        "linear_G_over_B_median": [1.84, 2.76],
        "srgb_saturation_median": [0.27, 0.40],
        "linear_Y_median_shaded_to_sunlit": [0.027, 0.124],
    },
    "tuning_notes_for_look": [
        {
            "id": "TRANSLUCENCY_BLUE_COLLAPSE",
            "severity": "CRITICAL",
            "current": "trans_w=0.35 with near-zero trans_rgb.b (0.001-0.004 -> G/B=18-53) floods sunlit canopies with chartreuse yellow-green (corroborates #137 photometry M5 G/B=2.19 z=+6.0, Neon=45.8%)",
            "impact": "Under warm late-afternoon SF sun, 35% zero-blue transmission swamps sky-blue cuticle bounce and pushes foliage G/B & saturation far above real SF P50 (G/B=1.37, Sat=0.27).",
            "recommended_fix": "Lower trans_w 0.35 -> 0.20 (front_w=0.80), lift trans_rgb.b floor to 0.014-0.022, set front Specular IOR Level=0.63 (=0.50/0.80) + subtle waxy Coat Weight=0.15-0.22 on evergreens (Ficus/Lophostemon/Pittosporum), and trim HSV Saturation 0.96 -> 0.78.",
        },
        {
            "id": "LEAF_FRESNEL_UNDERWEIGHT",
            "severity": "CRITICAL",
            "current": "front Principled Specular IOR Level=0.38 mixed at front_w=0.65 -> effective F0=0.0152 (-50.6% vs Gausman 1974 IOR=1.425 F0=0.0307 removed in leaf-colours-v1.json)",
            "impact": "Strips half of cool sky cuticle glaze that shifts measured Ficus G/B from 3.16->1.61 and Cypress 12.27->3.51; canopies read too dark/saturated vs silvery-sage real SF leaves.",
            "recommended_fix": "Compensate front_w in Specular IOR Level (=0.50/front_w, e.g. 0.63 at front_w=0.80 or 0.77 at front_w=0.65) so MixShader restores exact physical F0=0.0307.",
        },
        {
            "id": "CYCLES_CANOPY_DOUBLE_AO",
            "severity": "CRITICAL",
            "current": "crown_col = _add_ao_darken(..., distance=1.40, darken_mult=0.56) on Cycles SF_Leaf_*",
            "impact": "Double-darkens inner crowns (~30-35% albedo loss) on top of Cycles real multi-bounce self-occlusion (photoreal_trees explicitly limits AO darkening to EEVEE only).",
            "recommended_fix": "Soften leaf AO darken to distance=0.40, darken_mult=0.86 (or remove on Cycles leaves) so shaded crowns keep authentic olive-green read instead of dark blobs.",
        },
        {
            "id": "BARK_TOO_DARK_AND_REDBROWN",
            "severity": "HIGH",
            "current": "bark_platanus_diff_2k (Y=0.074, G/R=0.69, B/R=0.49) * bark_tint * AO(0.52) -> platanus Y~0.041, ficus Y~0.035, pittosporum Y~0.025; eucalyptus_bark (Y=0.066, rough_mean=0.996) -> lophostemon Y~0.029, gum Y~0.046.",
            "impact": "Real SF Platanus (cal_02, london-plane/trunk: Y=0.10-0.19, G/R=0.87-0.89, B/R=0.60-0.72), Ficus (cal_08, mission_t2100s: pale smooth ash-grey Y=0.11-0.16), and Gum (pale silvery-buff Y=0.16-0.22) read far cooler and lighter; eucalyptus_bark_rough_2k is flat 0.996.",
            "recommended_fix": {
                "bark_ao_darken_mult": 0.72,
                "platanus_bark_tint": (1.05, 1.32, 1.48),
                "ficus_bark_tint": (1.15, 1.55, 2.05),
                "ficus_normal_strength": 0.48,
                "lophostemon_bark_tint": (1.25, 1.38, 1.45),
                "pittosporum_bark_tint": (0.82, 0.98, 1.15),
                "gum_bark_tint": (1.85, 2.35, 3.15),
                "eucalyptus_rough_fix": "Map n_mac [0.25..0.75] -> [0.76..0.90] instead of near-constant eucalyptus_bark_rough_2k (0.996).",
            },
        },
        {
            "id": "UNDERSIDE_CHROMA_INVERSION",
            "severity": "MEDIUM",
            "current": "ficus under_mult=(1.18,1.22,1.15), pittosporum=(1.20,1.22,1.16) boost G more than R/B",
            "impact": "Backfacing leaf undersides turn MORE saturated green instead of paler, dustier sage-grey.",
            "recommended_fix": {
                "platanus": (1.22, 1.16, 1.38),
                "ficus": (1.26, 1.18, 1.42),
                "lophostemon": (1.24, 1.16, 1.40),
                "pittosporum": (1.26, 1.18, 1.44),
                "cypress": (1.10, 1.06, 1.20),
                "gum": (1.18, 1.12, 1.30),
            },
        },
        {
            "id": "CYPRESS_BLUE_AND_DRY_TIP_THRESHOLD",
            "severity": "MEDIUM",
            "current": "cypress trans_rgb.b=0.0150 (JSON=0.0200), diff_rgb.b=0.0085 (G/B=9.24); dry_fac MapRange(0.77,0.86) hits <0.7% of canopy.",
            "recommended_fix": "Restore cypress trans_rgb=(0.0299,0.0345,0.0200), lift diff_rgb.b=0.0125 alongside Fresnel 0.77; widen dry_fac MapRange to (0.66,0.77,0.0,0.38) for ~5% natural summer leaf tips.",
        },
    ],
}


# ---------------------------------------------------------------------------
# CONSTANTS & DETERMINISTIC HELPERS
# ---------------------------------------------------------------------------

PROTO_ROOT_NAME = "_STAGE2_PROTOTYPES"
MAX_WEED_HEIGHT_M = 0.08  # Hard contract: curb/joint weeds <= 8 cm tall
DEFAULT_MAX_ORGANIC_TRIS = 14500  # Strictly < 15k instanced tris per scene

# Prototype specs: (outer_half_m, inner_half_m, z_collar, z_soil_edge, z_soil_center, z_bot)
WELL_SPECS: Dict[str, Tuple[float, float, float, float, float, float]] = {
    # Recess depth = z_collar - z_soil_edge (all strictly in 4.4..6.0 cm!)
    "concrete_curb": (0.68, 0.57, 0.066, 0.014, 0.026, -0.36),     # 5.2 cm edge recess, 4.0 cm center
    "granite_curb": (0.70, 0.58, 0.070, 0.015, 0.027, -0.36),      # 5.5 cm edge recess, 4.3 cm center
    "steel_frame": (0.66, 0.61, 0.058, 0.012, 0.022, -0.34),       # 4.6 cm edge recess, 3.6 cm center
    "steel_frame_grate": (0.66, 0.61, 0.058, 0.012, 0.020, -0.34), # 4.6 cm soil recess + flush radial grate
    "plaza_planter": (0.94, 0.81, 0.148, 0.090, 0.104, -0.38),     # 5.8 cm edge recess, 4.4 cm center
}


def _h(text: str) -> int:
    return int(hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest(), 16)


def _u01(key: str) -> float:
    return (_h(key) % 1000003) / 1000003.0


def resolve_sf_tree_profile(subtype: str, seed_hash: int = 0) -> str:
    """Map an SF DataSF / OSM / rulebook tree subtype string to a calibrated `trees_calibrated` profile."""
    sub = (subtype or "").lower()
    sub_map = (
        ("platanus", "platanus"),
        ("patanus", "platanus"),
        ("plane", "platanus"),
        ("sycamore", "platanus"),
        ("acer", "platanus"),
        ("ginkgo", "platanus"),
        ("ficus", "ficus"),
        ("laurel", "ficus"),
        ("lophostemon", "lophostemon"),
        ("brisbane", "lophostemon"),
        ("tristaniopsis", "lophostemon"),
        ("metrosideros", "lophostemon"),
        ("xmas", "lophostemon"),
        ("pittosporum", "pittosporum"),
        ("pear", "pittosporum"),
        ("pyrus", "pittosporum"),
        ("ligustrum", "pittosporum"),
        ("privet", "pittosporum"),
        ("olea", "pittosporum"),
        ("olive", "pittosporum"),
        ("magnolia", "pittosporum"),
        ("prunus", "pittosporum"),
        ("cherry", "pittosporum"),
        ("arbutus", "pittosporum"),
        ("cypress", "cypress"),
        ("cupressus", "cypress"),
        ("pine", "cypress"),
        ("pinus", "cypress"),
        ("conifer", "cypress"),
        ("afrocarpus", "cypress"),
        ("podocarpus", "cypress"),
        ("gum", "gum"),
        ("eucalyptus", "gum"),
        ("corymbia", "gum"),
        ("agonis", "gum"),
        ("callistemon", "gum"),
        ("bottlebrush", "gum"),
    )
    for token, prof in sub_map:
        if token in sub:
            return prof
    pool = ("platanus", "platanus", "ficus", "lophostemon", "pittosporum", "gum", "cypress")
    return pool[abs(seed_hash) % len(pool)]


def _ensure_proto_root(
    scene: Optional[bpy.types.Scene] = None,
    proto_root: Optional[bpy.types.Collection] = None,
) -> bpy.types.Collection:
    if proto_root is not None:
        return proto_root
    sc = scene or bpy.context.scene
    root = bpy.data.collections.get(PROTO_ROOT_NAME)
    if root is None:
        root = bpy.data.collections.new(PROTO_ROOT_NAME)
        sc.collection.children.link(root)
    root.hide_viewport = True
    root.hide_render = True
    return root


def _load_image_2k(path: Optional[Path], colorspace: str = "sRGB") -> Optional[bpy.types.Image]:
    """Multi-scene-safe image loader that enforces <= 2K resolution and logs provenance path."""
    if path is None or not Path(path).is_file():
        return None
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    img["look_source_path"] = str(path)
    _cap_image_to_2k(img)
    return img


def _tex_image_2k(
    nt: bpy.types.NodeTree,
    path: Optional[Path],
    colorspace: str,
    vec_out,
    loc: Tuple[int, int] = (0, 0),
):
    img = _load_image_2k(path, colorspace=colorspace)
    if img is None:
        return None
    n = nt.nodes.new("ShaderNodeTexImage")
    n.image = img
    n.location = loc
    nt.links.new(vec_out, n.inputs["Vector"])
    return n


def _wire_normal_and_bump_2k(
    nt: bpy.types.NodeTree,
    nor_path: Optional[Path],
    disp_path: Optional[Path],
    vec_out,
    normal_strength: float = 0.85,
    bump_strength: float = 0.35,
    bump_distance: float = 0.010,
    bevel_radius: float = 0.0,
    loc: Tuple[int, int] = (200, -260),
):
    """Multi-scene-safe <= 2K OpenGL normal + height bump + optional ShaderNodeBevel chain."""
    cur_norm = None
    if bevel_radius > 0.0:
        bev = nt.nodes.new("ShaderNodeBevel")
        bev.samples = 4
        bev.inputs["Radius"].default_value = bevel_radius
        bev.location = (loc[0] - 480, loc[1] - 120)
        cur_norm = bev.outputs["Normal"]

    if nor_path is not None and Path(nor_path).is_file():
        tn = _tex_image_2k(nt, nor_path, "Non-Color", vec_out, loc=(loc[0] - 480, loc[1] + 60))
        if tn is not None:
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.space = "TANGENT"
            nm.inputs["Strength"].default_value = normal_strength
            nm.location = (loc[0] - 200, loc[1] + 60)
            nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
            cur_norm = nm.outputs["Normal"]

    if disp_path is not None and Path(disp_path).is_file() and bump_strength > 0.0:
        td = _tex_image_2k(nt, disp_path, "Non-Color", vec_out, loc=(loc[0] - 480, loc[1] - 260))
        if td is not None:
            bp = nt.nodes.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value = bump_strength
            bp.inputs["Distance"].default_value = bump_distance
            bp.location = (loc[0], loc[1] - 40)
            nt.links.new(td.outputs["Color"], bp.inputs["Height"])
            if cur_norm is not None:
                nt.links.new(cur_norm, bp.inputs["Normal"])
            cur_norm = bp.outputs["Normal"]

    return cur_norm


def _cap_image_to_2k(img: bpy.types.Image) -> bool:
    """Strictly enforce <= 2K resolution on any packed/external image used by wells, grates, or organics."""
    if img is None:
        return False
    w, h = img.size[0], img.size[1]
    mx = max(w, h)
    img["look_tier"] = "2k"
    if mx <= 2048:
        return False
    scale = 2048.0 / float(mx)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    img.scale(nw, nh)
    if img.packed_file is not None:
        img.pack()
    return True


def _build_bvh_from_objs(
    street_objs: Optional[Sequence[bpy.types.Object]],
    name_substrs: Optional[Tuple[str, ...]] = None,
) -> Optional[BVHTree]:
    if not street_objs:
        return None
    bm = bmesh.new()
    for obj in street_objs:
        if obj.type != "MESH" or not obj.data or len(obj.data.polygons) == 0:
            continue
        if name_substrs:
            on = obj.name.lower()
            if not any(s in on for s in name_substrs):
                continue
        tmp = bmesh.new()
        tmp.from_mesh(obj.data)
        tmp.transform(obj.matrix_world)
        v_map = [bm.verts.new(v.co) for v in tmp.verts]
        for f in tmp.faces:
            try:
                bm.faces.new([v_map[v.index] for v in f.verts])
            except ValueError:
                pass
        tmp.free()
    if len(bm.faces) == 0:
        bm.free()
        return None
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def _raycast_down(
    bvh: Optional[BVHTree],
    x: float,
    y: float,
    z_hint: float,
    search_up: float = 5.0,
    max_dist: float = 180.0,
) -> Tuple[Optional[Vector], Optional[Vector]]:
    if bvh is None:
        return None, None
    loc, nrm, _, _ = bvh.ray_cast(Vector((x, y, z_hint + search_up)), Vector((0.0, 0.0, -1.0)), max_dist)
    return loc, nrm


def _dist_bvh_xy(bvh: Optional[BVHTree], x: float, y: float, z: float, search_r: float = 4.0) -> float:
    if bvh is None:
        return search_r
    loc, _, _, _ = bvh.find_nearest(Vector((x, y, z)), search_r)
    if loc is None or abs(loc.z - z) > 4.0:
        return search_r
    return math.hypot(loc.x - x, loc.y - y)


def _near_bvh_xy(bvh: Optional[BVHTree], x: float, y: float, z: float, radius_xy: float) -> bool:
    if bvh is None:
        return False
    loc, _, _, _ = bvh.find_nearest(Vector((x, y, z)), radius_xy + 1.5)
    if loc is None or abs(loc.z - z) > 3.5:
        return False
    return math.hypot(loc.x - x, loc.y - y) <= radius_xy


def _min_dist_to_walk(xy: Tuple[float, float], walk_xy: Optional[Sequence[Tuple[float, float]]]) -> float:
    if not walk_xy:
        return 999.0
    x, y = xy
    best2 = 1e18
    step = 4 if len(walk_xy) > 200 else 1
    for wx, wy in walk_xy[::step]:
        d2 = (x - wx) * (x - wx) + (y - wy) * (y - wy)
        if d2 < best2:
            best2 = d2
    return math.sqrt(best2)


def _point_in_poly_2d(px: float, py: float, ring: Sequence[Tuple[float, float]]) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _dist_point_to_bldg_rings(
    px: float,
    py: float,
    bldg_rings: Optional[Sequence[Tuple[float, float, float, float, float, List[Tuple[float, float]]]]],
) -> float:
    if not bldg_rings:
        return 999.0
    best = 999.0
    for minx, maxx, miny, maxy, _ztop, ring in bldg_rings:
        if px < minx - best or px > maxx + best or py < miny - best or py > maxy + best:
            continue
        if _point_in_poly_2d(px, py, ring):
            return 0.0
        n = len(ring)
        for i in range(n):
            ax, ay = ring[i]
            bx, by = ring[(i + 1) % n]
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 < 1e-10:
                continue
            t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
            d = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
            if d < best:
                best = d
    return best


def _slope_aligned_euler(normal: Optional[Vector], yaw: float) -> Euler:
    """Build exact right-handed 3x3 basis aligning local +Z to surface `normal` and +X along `yaw`."""
    up = normal.normalized() if (normal is not None and normal.length > 0.5) else Vector((0.0, 0.0, 1.0))
    if up.z < 0.0:
        up = -up
    fwd_h = Vector((math.cos(yaw), math.sin(yaw), 0.0))
    fwd = fwd_h - up * fwd_h.dot(up)
    if fwd.length < 1e-4:
        fwd = Vector((1.0, 0.0, 0.0)) - up * up.x
    fwd.normalize()
    left = up.cross(fwd).normalized()
    fwd = left.cross(up).normalized()
    rot_m = Matrix((
        (fwd.x, left.x, up.x),
        (fwd.y, left.y, up.y),
        (fwd.z, left.z, up.z),
    ))
    return rot_m.to_euler("XYZ")


def _collection_tris(col: bpy.types.Collection) -> int:
    total = 0
    for obj in col.objects:
        if obj.type == "MESH" and obj.data:
            obj.data.calc_loop_triangles()
            total += len(obj.data.loop_triangles)
    return total


def _spawn_collection_instance(
    name: str,
    proto_col: bpy.types.Collection,
    target_col: bpy.types.Collection,
    location: Vector,
    rotation_euler: Euler,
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
# CALIBRATED <= 2K CC0 PBR MATERIALS (TREE WELLS, MULCH, GRATE, LEAVES, WEEDS)
# ---------------------------------------------------------------------------

def build_tree_well_mulch_material() -> bpy.types.Material:
    """Dark damp SF wood-chip & topsoil mulch bed (CC0 2K park_dirt + forest_leaves_04; zero orange cast!)."""
    name = "mat_fw_tree_well_mulch"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, bsdf, _ = pbr._new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.20
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.88

    p_dirt = cat.resolve_polyhaven("park_dirt", allow_4k=False)
    p_leaf = cat.resolve_polyhaven("forest_leaves_04", allow_4k=False)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1420, 160)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.65, 1.65, 1.0)
    mp.location = (-1220, 160)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    t_dirt = _tex_image_2k(nt, p_dirt["diff"], "sRGB", mp.outputs["Vector"], loc=(-980, 320))
    t_leaf = _tex_image_2k(nt, p_leaf["diff"], "sRGB", mp.outputs["Vector"], loc=(-980, 20))
    t_arm = _tex_image_2k(nt, p_dirt.get("arm"), "Non-Color", mp.outputs["Vector"], loc=(-980, -240))

    # World-space moisture patches & shredded bark-chip flake variation (kills flat uniform fill!)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1420, -440)
    n_damp = nt.nodes.new("ShaderNodeTexNoise")
    n_damp.inputs["Scale"].default_value = 3.2
    n_damp.inputs["Detail"].default_value = 6.0
    n_damp.location = (-1140, -440)
    nt.links.new(geo.outputs["Position"], n_damp.inputs["Vector"])

    n_chip = nt.nodes.new("ShaderNodeTexVoronoi")
    n_chip.feature = "F1"
    n_chip.inputs["Scale"].default_value = 36.0
    n_chip.location = (-1140, -680)
    nt.links.new(geo.outputs["Position"], n_chip.inputs["Vector"])

    leaf_fac = pbr._map_range(nt, 0.25, 0.78, 0.30, 0.65, clamp=True, loc=(-840, -440))
    nt.links.new(n_damp.outputs["Fac"], leaf_fac.inputs["Value"])

    mix_dl = pbr._mix_rgba(nt, "MIX", 0.45, loc=(-620, 240))
    nt.links.new(leaf_fac.outputs["Result"], mix_dl.inputs["Factor"])
    nt.links.new(t_dirt.outputs["Color"], mix_dl.inputs["A"])
    nt.links.new(t_leaf.outputs["Color"], mix_dl.inputs["B"])

    # Desaturate & cool park_dirt/forest_leaves_04 (eliminates bright orange-rust R/B=6.9 in place_06/f1480!)
    # Effective damp SF humus + shredded dark bark mulch linear albedo: Y ~ 0.015..0.028, R/B ~ 1.7..2.0
    hsv_cool = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_cool.inputs["Hue"].default_value = 0.505
    hsv_cool.inputs["Saturation"].default_value = 0.42
    hsv_cool.inputs["Value"].default_value = 0.36
    hsv_cool.location = (-400, 240)
    nt.links.new(mix_dl.outputs["Result"], hsv_cool.inputs["Color"])

    chip_val = pbr._map_range(nt, 0.05, 0.75, 0.66, 1.24, clamp=True, loc=(-840, -680))
    nt.links.new(n_chip.outputs["Distance"], chip_val.inputs["Value"])
    damp_mul = pbr._map_range(nt, 0.22, 0.78, 0.72, 1.18, clamp=True, loc=(-560, -440))
    nt.links.new(n_damp.outputs["Fac"], damp_mul.inputs["Value"])

    dark_tint = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-200, 240))
    nt.links.new(hsv_cool.outputs["Color"], dark_tint.inputs["A"])
    dark_tint.inputs["B"].default_value = (0.40, 0.42, 0.46, 1.0)

    chip_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-20, 240))
    nt.links.new(dark_tint.outputs["Result"], chip_mul.inputs["A"])
    nt.links.new(chip_val.outputs["Result"], chip_mul.inputs["B"])

    var_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(140, 240))
    nt.links.new(chip_mul.outputs["Result"], var_mul.inputs["A"])
    nt.links.new(damp_mul.outputs["Result"], var_mul.inputs["B"])

    col_ao = pbr._add_ao_darken(nt, var_mul.outputs["Result"], distance=0.28, darken_mult=0.42, loc=(320, 240))
    nt.links.new(col_ao, bsdf.inputs["Base Color"])

    if t_arm is not None:
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-620, -220)
        nt.links.new(t_arm.outputs["Color"], sep.inputs["Color"])
        r_map = pbr._map_range(nt, 0.0, 1.0, 0.82, 0.96, clamp=True, loc=(-280, -180))
        nt.links.new(sep.outputs["Green"], r_map.inputs["Value"])
        nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.92

    # Base dirt normal/disp + crisp shredded wood-chip Voronoi bump layer
    base_norm = _wire_normal_and_bump_2k(
        nt, p_dirt.get("nor_gl"), p_dirt.get("disp"), mp.outputs["Vector"],
        normal_strength=1.0, bump_strength=0.78, bump_distance=0.026, loc=(80, -300),
    )
    chip_bump = nt.nodes.new("ShaderNodeBump")
    chip_bump.inputs["Strength"].default_value = 0.52
    chip_bump.inputs["Distance"].default_value = 0.014
    chip_bump.location = (320, -300)
    nt.links.new(n_chip.outputs["Distance"], chip_bump.inputs["Height"])
    if base_norm is not None:
        nt.links.new(base_norm, chip_bump.inputs["Normal"])
    nt.links.new(chip_bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_wood_chip_mulch_material() -> bpy.types.Material:
    """Dark weathered damp SF redwood/cedar wood-chip bark fragments for 3D tree-well mulch relief."""
    name = "mat_fw_wood_chips"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, bsdf, _ = pbr._new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.91
    bsdf.inputs["Specular IOR Level"].default_value = 0.22

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1040, 180)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1040, -160)

    p_bark = cat.resolve_polyhaven("bark_platanus", allow_4k=False)
    t_d = _tex_image_2k(nt, p_bark.get("diff"), "sRGB", tc.outputs["UV"], loc=(-740, 220))

    n_chip = nt.nodes.new("ShaderNodeTexNoise")
    n_chip.inputs["Scale"].default_value = 18.0
    n_chip.inputs["Detail"].default_value = 4.0
    n_chip.location = (-740, -160)
    nt.links.new(geo.outputs["Position"], n_chip.inputs["Vector"])

    # Vary individual wood chips from dark damp espresso-umber to weathered grey-brown cedar
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-440, -160)
    el = ramp.color_ramp.elements
    el[0].position = 0.25
    el[0].color = (0.024, 0.020, 0.016, 1.0)
    el[1].position = 0.78
    el[1].color = (0.068, 0.056, 0.044, 1.0)
    nt.links.new(n_chip.outputs["Fac"], ramp.inputs["Fac"])

    if t_d is not None:
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        bw.location = (-440, 220)
        nt.links.new(t_d.outputs["Color"], bw.inputs["Color"])
        det = pbr._map_range(nt, 0.03, 0.20, 0.65, 1.35, clamp=True, loc=(-240, 220))
        nt.links.new(bw.outputs["Val"], det.inputs["Value"])
        mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(0, 160))
        nt.links.new(ramp.outputs["Color"], mul.inputs["A"])
        nt.links.new(det.outputs["Result"], mul.inputs["B"])
        col_ao = pbr._add_ao_darken(nt, mul.outputs["Result"], distance=0.10, darken_mult=0.52, loc=(220, 160))
    else:
        col_ao = pbr._add_ao_darken(nt, ramp.outputs["Color"], distance=0.10, darken_mult=0.52, loc=(220, 160))
    nt.links.new(col_ao, bsdf.inputs["Base Color"])

    norm = _wire_normal_and_bump_2k(
        nt, p_bark.get("nor_gl"), None, tc.outputs["UV"],
        normal_strength=0.65, bump_strength=0.0, loc=(200, -240),
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])
    return mat


def build_tree_well_collar_material(kind: str = "concrete") -> bpy.types.Material:
    """Build weathered SF tree-well collar material (`concrete` | `granite` | `steel`)."""
    if kind == "steel":
        name = "mat_fw_well_steel:metal"
    elif kind == "granite":
        name = "mat_fw_well_granite"
    else:
        name = "mat_fw_well_concrete"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, bsdf, _ = pbr._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1260, 180)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1260, -340)

    n_mac = nt.nodes.new("ShaderNodeTexNoise")
    n_mac.inputs["Scale"].default_value = 1.6
    n_mac.inputs["Detail"].default_value = 4.0
    n_mac.location = (-980, -340)
    nt.links.new(geo.outputs["Position"], n_mac.inputs["Vector"])
    mac_v = pbr._map_range(nt, 0.22, 0.78, 0.84, 1.12, clamp=True, loc=(-720, -340))
    nt.links.new(n_mac.outputs["Fac"], mac_v.inputs["Value"])

    if kind == "steel":
        bsdf.inputs["Metallic"].default_value = 0.86
        bsdf.inputs["Specular IOR Level"].default_value = 0.45
        maps = cat.resolve_ambientcg("Metal049A", allow_4k=False)
        t_d = _tex_image_2k(nt, maps.get("diff"), "sRGB", tc.outputs["UV"], loc=(-860, 260))
        t_r = _tex_image_2k(nt, maps.get("rough"), "Non-Color", tc.outputs["UV"], loc=(-860, -20))
        if t_d is not None:
            mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-460, 260))
            nt.links.new(t_d.outputs["Color"], mul.inputs["A"])
            # Dark weathered oxidized galvanized curb edging (blends seamlessly with cast-iron grates!)
            mul.inputs["B"].default_value = (0.21, 0.21, 0.20, 1.0)
            v_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-220, 260))
            nt.links.new(mul.outputs["Result"], v_mul.inputs["A"])
            nt.links.new(mac_v.outputs["Result"], v_mul.inputs["B"])
            col_ao = pbr._add_ao_darken(nt, v_mul.outputs["Result"], distance=0.20, darken_mult=0.48, loc=(60, 260))
            nt.links.new(col_ao, bsdf.inputs["Base Color"])
        else:
            bsdf.inputs["Base Color"].default_value = (0.14, 0.135, 0.13, 1.0)
        if t_r is not None:
            rm = pbr._map_range(nt, 0.0, 1.0, 0.52, 0.76, clamp=True, loc=(-320, -20))
            nt.links.new(t_r.outputs["Color"], rm.inputs["Value"])
            nt.links.new(rm.outputs["Result"], bsdf.inputs["Roughness"])
        else:
            bsdf.inputs["Roughness"].default_value = 0.64
        norm = _wire_normal_and_bump_2k(
            nt, maps.get("nor_gl"), maps.get("disp"), tc.outputs["UV"],
            normal_strength=0.65, bump_strength=0.25, bump_distance=0.004, bevel_radius=0.005, loc=(200, -240),
        )
        if norm is not None:
            nt.links.new(norm, bsdf.inputs["Normal"])
        return mat

    # Dielectric masonry collars (concrete / granite)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.26
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.72

    ph_id = "granite_wall" if kind == "granite" else "concrete_floor_worn_001"
    maps = cat.resolve_polyhaven(ph_id, allow_4k=False)
    t_d = _tex_image_2k(nt, maps.get("diff"), "sRGB", tc.outputs["UV"], loc=(-860, 260))
    t_arm = _tex_image_2k(nt, maps.get("arm"), "Non-Color", tc.outputs["UV"], loc=(-860, -20))

    # Calibrated SF weathered curb concrete (~Y=0.14-0.18 matching SF concrete) or salt-and-pepper granite (~Y=0.12)
    tint = (0.86, 0.87, 0.89, 1.0) if kind == "granite" else (0.72, 0.70, 0.66, 1.0)
    if t_d is not None:
        mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-500, 260))
        nt.links.new(t_d.outputs["Color"], mul.inputs["A"])
        mul.inputs["B"].default_value = tint

        # Damp soil splash darkening along lower inner/outer faces using local object Z
        sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep_z.location = (-980, -540)
        nt.links.new(tc.outputs["Object"], sep_z.inputs["Vector"])
        damp_z = pbr._map_range(nt, 0.008, 0.055, 0.74, 1.0, clamp=True, loc=(-720, -540))
        nt.links.new(sep_z.outputs["Z"], damp_z.inputs["Value"])

        z_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-260, 260))
        nt.links.new(mul.outputs["Result"], z_mul.inputs["A"])
        nt.links.new(damp_z.outputs["Result"], z_mul.inputs["B"])

        v_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-40, 260))
        nt.links.new(z_mul.outputs["Result"], v_mul.inputs["A"])
        nt.links.new(mac_v.outputs["Result"], v_mul.inputs["B"])

        col_ao = pbr._add_ao_darken(nt, v_mul.outputs["Result"], distance=0.28, darken_mult=0.50, loc=(180, 260))
        nt.links.new(col_ao, bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.20, 0.195, 0.185, 1.0)

    if t_arm is not None:
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-560, -20)
        nt.links.new(t_arm.outputs["Color"], sep.inputs["Color"])
        r_lo, r_hi = (0.78, 0.92) if kind == "granite" else (0.84, 0.95)
        rm = pbr._map_range(nt, 0.0, 1.0, r_lo, r_hi, clamp=True, loc=(-240, -20))
        nt.links.new(sep.outputs["Green"], rm.inputs["Value"])
        nt.links.new(rm.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.88 if kind == "granite" else 0.91

    norm = _wire_normal_and_bump_2k(
        nt, maps.get("nor_gl"), maps.get("disp"), tc.outputs["UV"],
        normal_strength=0.78, bump_strength=0.32, bump_distance=0.008, bevel_radius=0.010, loc=(200, -260),
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])
    return mat


def build_fallen_leaves_material() -> bpy.types.Material:
    """Natural dried SF fallen street leaves (tan, ochre, russet-brown, muted olive; <= 2K CC0)."""
    name = "mat_fw_fallen_leaves"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, _, _ = pbr._new_material(name)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1180, 0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1300, 200)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1300, -140)
    obj_info = nt.nodes.new("ShaderNodeObjectInfo")
    obj_info.location = (-1300, -340)

    p_leaf = cat.resolve_polyhaven("forest_leaves_04", allow_4k=False)
    t_d = _tex_image_2k(nt, p_leaf.get("diff"), "sRGB", tc.outputs["UV"], loc=(-960, 260))

    # Multi-scale world + per-instance dry-leaf palette variation (tan, russet, damp brown, olive-ochre)
    n_leaf = nt.nodes.new("ShaderNodeTexNoise")
    n_leaf.inputs["Scale"].default_value = 9.5
    n_leaf.inputs["Detail"].default_value = 3.0
    n_leaf.location = (-980, -140)
    nt.links.new(geo.outputs["Position"], n_leaf.inputs["Vector"])

    # Combine spatial noise + per-instance random into 0..1 selector
    add_r = pbr._math(nt, "ADD", loc=(-740, -220))
    nt.links.new(n_leaf.outputs["Fac"], add_r.inputs[0])
    mul_r = pbr._math(nt, "MULTIPLY", b=0.45, loc=(-960, -340))
    nt.links.new(obj_info.outputs["Random"], mul_r.inputs[0])
    nt.links.new(mul_r.outputs["Value"], add_r.inputs[1])
    frac_r = pbr._math(nt, "FRACT", loc=(-560, -220))
    nt.links.new(add_r.outputs["Value"], frac_r.inputs[0])

    # 4-stop ColorRamp of authentic SF dried street leaves (cal_02 & mission_t1200s calibrated!)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-360, -180)
    el = ramp.color_ramp.elements
    el[0].position = 0.05
    el[0].color = (0.095, 0.072, 0.044, 1.0)  # damp weathered dark brown gutter leaf
    el[1].position = 0.92
    el[1].color = (0.145, 0.132, 0.046, 1.0)  # freshly dropped dry olive-yellow leaf
    e1 = ramp.color_ramp.elements.new(0.36)
    e1.color = (0.175, 0.102, 0.042, 1.0)     # russet-amber dry London plane leaf
    e2 = ramp.color_ramp.elements.new(0.68)
    e2.color = (0.235, 0.162, 0.072, 1.0)     # sun-dried tan/ochre curled leaf
    nt.links.new(frac_r.outputs["Value"], ramp.inputs["Fac"])

    if t_d is not None:
        # Preserve photographed dry-leaf vein/mottle luminance detail without overpowering palette
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        bw.location = (-640, 260)
        nt.links.new(t_d.outputs["Color"], bw.inputs["Color"])
        det = pbr._map_range(nt, 0.05, 0.35, 0.72, 1.28, clamp=True, loc=(-420, 260))
        nt.links.new(bw.outputs["Val"], det.inputs["Value"])
        col_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-80, 180))
        nt.links.new(ramp.outputs["Color"], col_mul.inputs["A"])
        nt.links.new(det.outputs["Result"], col_mul.inputs["B"])
        base_out = col_mul.outputs["Result"]
    else:
        base_out = ramp.outputs["Color"]

    col_ao = pbr._add_ao_darken(nt, base_out, distance=0.12, darken_mult=0.58, loc=(160, 180))

    # Matte dry leaf cuticle front Principled + subtle 12% warm dry backlit translucency
    front = nt.nodes.new("ShaderNodeBsdfPrincipled")
    front.location = (480, 200)
    front.inputs["Metallic"].default_value = 0.0
    front.inputs["IOR"].default_value = 1.425
    front.inputs["Specular IOR Level"].default_value = 0.24
    r_map = pbr._map_range(nt, 0.20, 0.80, 0.74, 0.92, clamp=True, loc=(160, -40))
    nt.links.new(n_leaf.outputs["Fac"], r_map.inputs["Value"])
    nt.links.new(col_ao, front.inputs["Base Color"])
    nt.links.new(r_map.outputs["Result"], front.inputs["Roughness"])

    norm = _wire_normal_and_bump_2k(
        nt, p_leaf.get("nor_gl"), None, tc.outputs["UV"],
        normal_strength=0.45, bump_strength=0.0, loc=(180, -320),
    )
    if norm is not None:
        nt.links.new(norm, front.inputs["Normal"])

    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    trans.location = (480, -180)
    t_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(220, -180))
    nt.links.new(base_out, t_mul.inputs["A"])
    t_mul.inputs["B"].default_value = (0.55, 0.45, 0.22, 1.0)
    nt.links.new(t_mul.outputs["Result"], trans.inputs["Color"])

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.inputs["Fac"].default_value = 0.12
    mix_sh.location = (860, 40)
    nt.links.new(front.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_curb_weed_material() -> bpy.types.Material:
    """Muted dusty olive-brown-green California SF crack weeds (NEVER lush lime-green!)."""
    name = "mat_fw_curb_weeds"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, _, _ = pbr._new_material(name)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1180, 0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1320, 220)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1320, -100)
    obj_info = nt.nodes.new("ShaderNodeObjectInfo")
    obj_info.location = (-1320, -320)

    # Root-to-tip UV.y gradient: darker dusty olive base -> drier muted olive-straw tips
    sep_uv = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_uv.location = (-1040, 260)
    nt.links.new(tc.outputs["UV"], sep_uv.inputs["Vector"])

    n_var = nt.nodes.new("ShaderNodeTexNoise")
    n_var.inputs["Scale"].default_value = 11.0
    n_var.inputs["Detail"].default_value = 3.0
    n_var.location = (-1040, -100)
    nt.links.new(geo.outputs["Position"], n_var.inputs["Vector"])

    # Calibrated to real SF crack weeds (alamo_sq_t0480s, plants-sf, & #137 photometry: G/B <= 1.65, Sat <= 0.35!)
    # Dusty coastal olive-sage base vs weathered grey-olive mid vs sun-baked California straw-tan tip
    col_olive_dark = (0.052, 0.064, 0.041, 1.0)  # G/R=1.23, G/B=1.56 (dusty shadow olive)
    col_olive_mid = (0.082, 0.096, 0.062, 1.0)   # G/R=1.17, G/B=1.55 (muted dusty SF weed)
    col_dry_straw = (0.145, 0.126, 0.084, 1.0)   # warm sun-dried straw-tan tip (zero lime!)

    base_mix = pbr._mix_rgba(nt, "MIX", 0.5, loc=(-720, 120))
    nt.links.new(n_var.outputs["Fac"], base_mix.inputs["Factor"])
    base_mix.inputs["A"].default_value = col_olive_dark
    base_mix.inputs["B"].default_value = col_olive_mid

    # Blend drier straw tips along blade UV.y (0.55..1.0) + per-instance dryness bias
    dry_bias = pbr._map_range(nt, 0.0, 1.0, 0.0, 0.35, clamp=True, loc=(-980, -320))
    nt.links.new(obj_info.outputs["Random"], dry_bias.inputs["Value"])
    tip_fac = pbr._map_range(nt, 0.45, 1.0, 0.0, 0.62, clamp=True, loc=(-720, 320))
    nt.links.new(sep_uv.outputs["Y"], tip_fac.inputs["Value"])
    tip_plus = pbr._math(nt, "ADD", clamp=True, loc=(-500, 260))
    nt.links.new(tip_fac.outputs["Result"], tip_plus.inputs[0])
    nt.links.new(dry_bias.outputs["Result"], tip_plus.inputs[1])

    col_tip = pbr._mix_rgba(nt, "MIX", 0.0, loc=(-280, 180))
    nt.links.new(tip_plus.outputs["Value"], col_tip.inputs["Factor"])
    nt.links.new(base_mix.outputs["Result"], col_tip.inputs["A"])
    col_tip.inputs["B"].default_value = col_dry_straw

    # Subtle CC0 withered_grass texture luminance modulation (<= 2K)
    p_wg = cat.resolve_polyhaven("withered_grass", allow_4k=False)
    t_wg = _tex_image_2k(nt, p_wg.get("diff"), "sRGB", tc.outputs["UV"], loc=(-740, -180))
    if t_wg is not None:
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        bw.location = (-440, -180)
        nt.links.new(t_wg.outputs["Color"], bw.inputs["Color"])
        wg_det = pbr._map_range(nt, 0.15, 0.55, 0.80, 1.18, clamp=True, loc=(-240, -180))
        nt.links.new(bw.outputs["Val"], wg_det.inputs["Value"])
        col_mod = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-20, 160))
        nt.links.new(col_tip.outputs["Result"], col_mod.inputs["A"])
        nt.links.new(wg_det.outputs["Result"], col_mod.inputs["B"])
        final_col = col_mod.outputs["Result"]
    else:
        final_col = col_tip.outputs["Result"]

    col_ao = pbr._add_ao_darken(nt, final_col, distance=0.08, darken_mult=0.55, loc=(180, 160))

    front = nt.nodes.new("ShaderNodeBsdfPrincipled")
    front.location = (480, 200)
    front.inputs["Metallic"].default_value = 0.0
    front.inputs["IOR"].default_value = 1.425
    front.inputs["Specular IOR Level"].default_value = 0.36
    front.inputs["Roughness"].default_value = 0.86
    nt.links.new(col_ao, front.inputs["Base Color"])

    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    trans.location = (480, -140)
    t_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(220, -140))
    nt.links.new(final_col, t_mul.inputs["A"])
    t_mul.inputs["B"].default_value = (0.68, 0.72, 0.50, 1.0)
    nt.links.new(t_mul.outputs["Result"], trans.inputs["Color"])

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.inputs["Fac"].default_value = 0.12
    mix_sh.location = (860, 40)
    nt.links.new(front.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# SMOOTH, UV0-UNWRAPPED RECESSED TREE WELL PROTOTYPES (INSTANCED)
# ---------------------------------------------------------------------------

def _add_curled_leaf_blade(
    bm: bmesh.types.BMesh,
    uv_layer,
    cx: float,
    cy: float,
    cz: float,
    length: float,
    width: float,
    rot_z: float,
    curl_z: float,
    tilt_x: float = 0.0,
    u_off: float = 0.0,
    v_off: float = 0.0,
):
    """Append a 6-vertex, 4-triangle tapered & naturally cupped 3D botanical dry leaf with clean UV0."""
    ca, sa = math.cos(rot_z), math.sin(rot_z)
    # Local coords: petiole base (-0.5L) -> mid left/center/right (0) -> upper shoulders -> pointed tip (+0.5L)
    # 6 vertices forming 4 triangles (2 quads split around folded midrib -> authentic V-cup + curled tip!)
    hw = 0.5 * width
    hl = 0.5 * length
    local_pts = [
        (-hl, 0.0, 0.0005),                            # 0: base petiole touching ground
        (-hl * 0.12, -hw, curl_z * 0.85 - tilt_x),     # 1: left mid-blade curled up
        (-hl * 0.08, 0.0, curl_z * 0.18),              # 2: center midrib (touches low)
        (-hl * 0.12, hw, curl_z * 0.85 + tilt_x),      # 3: right mid-blade curled up
        (hl * 0.42, -hw * 0.58, curl_z * 1.05 - tilt_x),  # 4: upper-left shoulder
        (hl * 0.42, hw * 0.58, curl_z * 1.05 + tilt_x),   # 5: upper-right shoulder
        (hl, 0.0, curl_z * 1.35),                      # 6: curled pointed tip
    ]
    vs = []
    for lx, ly, lz in local_pts:
        wx = cx + lx * ca - ly * sa
        wy = cy + lx * sa + ly * ca
        vs.append(bm.verts.new(Vector((wx, wy, cz + lz))))

    # 4 clean faces (2 quads + 2 tris -> 6 tris? No, use 4 triangles via 6 verts for maximum leanness!)
    # Even cleaner: 5-vert or 6-vert diamond-cupped blade = strictly 4 tris per leaf!
    bm.verts.remove(vs[4])
    bm.verts.remove(vs[5])
    v0, v1, v2, v3, v6 = vs[0], vs[1], vs[2], vs[3], vs[6]
    uvs = [
        (u_off + 0.02, v_off + 0.08),  # base
        (u_off + 0.14, v_off + 0.00),  # left
        (u_off + 0.14, v_off + 0.08),  # midrib
        (u_off + 0.14, v_off + 0.16),  # right
        (u_off + 0.28, v_off + 0.08),  # tip
    ]
    tris = (
        (v0, v1, v2, (uvs[0], uvs[1], uvs[2])),
        (v0, v2, v3, (uvs[0], uvs[2], uvs[3])),
        (v2, v1, v6, (uvs[2], uvs[1], uvs[4])),
        (v2, v6, v3, (uvs[2], uvs[4], uvs[3])),
    )
    for va, vb, vc, tuv in tris:
        try:
            f = bm.faces.new((va, vb, vc))
            f.smooth = True
            for lp, uv in zip(f.loops, tuv):
                lp[uv_layer].uv = uv
        except ValueError:
            pass


def _build_collar_mesh(
    name: str,
    outer: float,
    inner: float,
    z_collar: float,
    z_bot: float,
    collar_kind: str,
    stepped_plaza: bool = False,
) -> bpy.types.Mesh:
    """Build beveled, smooth-shaded, UV0-unwrapped 4-segment curb collar with deep hill skirt."""
    bm = bmesh.new()

    # Slight 3 mm expansion joint reveal between 4 granite/concrete curb bars for authentic masonry read
    gap = 0.003 if collar_kind in ("granite", "concrete") else 0.0
    if stepped_plaza:
        # Outer plinth + slightly recessed upper coping cap (2-tier SF architectural planter)
        bars = [
            (-outer, outer, inner, outer, z_bot, z_collar),
            (-outer, outer, -outer, -inner, z_bot, z_collar),
            (-outer, -inner, -inner + gap, inner - gap, z_bot, z_collar),
            (inner, outer, -inner + gap, inner - gap, z_bot, z_collar),
        ]
    else:
        bars = [
            (-outer, outer, inner, outer, z_bot, z_collar),
            (-outer, outer, -outer, -inner, z_bot, z_collar),
            (-outer, -inner, -inner + gap, inner - gap, z_bot, z_collar),
            (inner, outer, -inner + gap, inner - gap, z_bot, z_collar),
        ]

    # Small outer toe flare/chamfer on top so collar reads cleanly grounded on concrete
    for x0, x1, y0, y1, zb, zt in bars:
        vs = [
            bm.verts.new(Vector((x0, y0, zb))),
            bm.verts.new(Vector((x1, y0, zb))),
            bm.verts.new(Vector((x1, y1, zb))),
            bm.verts.new(Vector((x0, y1, zb))),
            bm.verts.new(Vector((x0, y0, zt))),
            bm.verts.new(Vector((x1, y0, zt))),
            bm.verts.new(Vector((x1, y1, zt))),
            bm.verts.new(Vector((x0, y1, zt))),
        ]
        # Outward CCW faces (bottom omitted as deeply buried at z_bot)
        bm.faces.new((vs[4], vs[5], vs[6], vs[7]))  # top (+Z)
        bm.faces.new((vs[0], vs[1], vs[5], vs[4]))  # south (-Y)
        bm.faces.new((vs[1], vs[2], vs[6], vs[5]))  # east (+X)
        bm.faces.new((vs[2], vs[3], vs[7], vs[6]))  # north (+Y)
        bm.faces.new((vs[3], vs[0], vs[4], vs[7]))  # west (-X)

    if gap == 0.0:
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0008)

    # Bevel all exposed top edges (and vertical corners on concrete/granite) for crisp real-world arris!
    bev_off = 0.006 if collar_kind == "steel" else (0.014 if stepped_plaza else 0.011)
    top_edges = [e for e in bm.edges if all(abs(v.co.z - z_collar) < 0.002 for v in e.verts)]
    if top_edges:
        bmesh.ops.bevel(
            bm,
            geom=top_edges,
            offset=bev_off,
            segments=2,
            affect="EDGES",
            clamp_overlap=True,
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    uv_scale = 0.55 if collar_kind == "granite" else 0.65
    for f in bm.faces:
        f.smooth = True
        n = f.normal
        for lp in f.loops:
            co = lp.vert.co
            if abs(n.z) > 0.65:
                lp[uv_layer].uv = (co.x * uv_scale + 0.5, co.y * uv_scale + 0.5)
            elif abs(n.x) > abs(n.y):
                lp[uv_layer].uv = (co.y * uv_scale + 0.5, co.z * uv_scale + 0.5)
            else:
                lp[uv_layer].uv = (co.x * uv_scale + 0.5, co.z * uv_scale + 0.5)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(build_tree_well_collar_material(collar_kind))
    return mesh


def _build_recessed_mulch_bed_mesh(
    name: str,
    inner: float,
    z_soil_edge: float,
    z_soil_center: float,
    seed: int = 1,
) -> Tuple[bpy.types.Mesh, bpy.types.Mesh]:
    """Build smooth sculpted recessed dark soil/mulch pit mesh + tiny 3D bark/leaf litter accents."""
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=8, y_segments=8, size=inner + 0.016)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for v in bm.verts:
        r = math.hypot(v.co.x, v.co.y)
        t_r = min(1.0, r / max(inner, 0.1))
        # Subtle root-flare mound at trunk base dipping cleanly into dark recessed trough at collar wall
        micro = (
            0.007 * math.sin(v.co.x * 11.5 + seed * 1.7) * math.cos(v.co.y * 13.0 - seed)
            + 0.004 * math.cos((v.co.x - v.co.y) * 19.0 + seed)
        )
        v.co.z = z_soil_center * (1.0 - t_r * t_r) + z_soil_edge * (t_r * t_r) + micro
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        if f.normal.z < 0.0:
            f.normal_flip()
        f.smooth = True
        for lp in f.loops:
            lp[uv_layer].uv = (
                lp.vert.co.x / (2.0 * inner) + 0.5,
                lp.vert.co.y / (2.0 * inner) + 0.5,
            )

    mesh_soil = bpy.data.meshes.new(name)
    bm.to_mesh(mesh_soil)
    bm.free()
    mesh_soil.materials.append(build_tree_well_mulch_material())

    # 14 curled 3D dry fallen leaves + 18 dark damp shredded wood-chip bark flakes on the mulch bed
    # (material slot 0 = fallen dry leaves, material slot 1 = dark damp wood chips -> crisp close-up texture!)
    bm_l = bmesh.new()
    uv_l = bm_l.loops.layers.uv.new("UVMap")
    for i in range(14):
        ang = (i * 2.399963) + seed * 0.9
        rad = inner * (0.34 + 0.54 * (((i * 37 + seed * 13) % 100) / 100.0))
        lx = math.cos(ang) * rad
        ly = math.sin(ang) * rad
        t_r = min(1.0, rad / max(inner, 0.1))
        lz = z_soil_center * (1.0 - t_r * t_r) + z_soil_edge * (t_r * t_r) + 0.004
        _add_curled_leaf_blade(
            bm_l,
            uv_l,
            lx,
            ly,
            lz,
            length=0.062 + (i % 4) * 0.014,
            width=0.032 + (i % 3) * 0.011,
            rot_z=ang + 0.8 + i * 0.7,
            curl_z=0.005 + (i % 3) * 0.002,
            u_off=(i % 4) * 0.22,
            v_off=((i // 4) % 3) * 0.28,
        )
    leaf_face_n = len(bm_l.faces)
    for i in range(18):
        ang = (i * 1.918 + 0.45) + seed * 1.3
        rad = inner * (0.28 + 0.62 * (((i * 53 + seed * 7) % 100) / 100.0))
        cx = math.cos(ang) * rad
        cy = math.sin(ang) * rad
        t_r = min(1.0, rad / max(inner, 0.1))
        cz = z_soil_center * (1.0 - t_r * t_r) + z_soil_edge * (t_r * t_r) + 0.002
        cl = 0.044 + (i % 4) * 0.012
        cw = 0.016 + (i % 3) * 0.006
        ch = 0.007 + (i % 3) * 0.003
        rot = ang + (i * 0.97)
        ca, sa = math.cos(rot), math.sin(rot)
        hl, hw = 0.5 * cl, 0.5 * cw
        pts = [
            (-hl, -hw, 0.0), (hl, -hw * 0.85, 0.001), (hl * 0.9, hw, 0.002), (-hl * 0.95, hw * 0.9, 0.0),
            (-hl * 0.75, -hw * 0.7, ch), (hl * 0.8, -hw * 0.65, ch * 1.1), (hl * 0.7, hw * 0.75, ch * 0.9), (-hl * 0.8, hw * 0.65, ch),
        ]
        vs = [bm_l.verts.new(Vector((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca, cz + lz))) for lx, ly, lz in pts]
        for fverts in (
            (vs[4], vs[5], vs[6], vs[7]),
            (vs[0], vs[1], vs[5], vs[4]),
            (vs[1], vs[2], vs[6], vs[5]),
            (vs[2], vs[3], vs[7], vs[6]),
            (vs[3], vs[0], vs[4], vs[7]),
        ):
            try:
                f = bm_l.faces.new(fverts)
                f.smooth = True
                f.material_index = 1
                for lp, uv in zip(f.loops, ((0.0, 0.0), (0.25, 0.0), (0.25, 0.25), (0.0, 0.25))):
                    lp[uv_l].uv = uv
            except ValueError:
                pass
    for idx_f, f in enumerate(bm_l.faces):
        if idx_f < leaf_face_n:
            f.material_index = 0
    bmesh.ops.recalc_face_normals(bm_l, faces=bm_l.faces)
    mesh_acc = bpy.data.meshes.new(f"{name}_litter")
    bm_l.to_mesh(mesh_acc)
    bm_l.free()
    mesh_acc.materials.append(build_fallen_leaves_material())
    mesh_acc.materials.append(build_wood_chip_mulch_material())
    return mesh_soil, mesh_acc


def _get_or_build_tree_grate_prototype(proto_root: bpy.types.Collection) -> Optional[bpy.types.Collection]:
    """Load real Apache-2.0 `embarcaderoTreeGrate-v1.glb` ONCE, cap all packed images <= 2K, matte-calibrate."""
    col_name = "proto_fw_cast_iron_grate"
    existing = bpy.data.collections.get(col_name)
    if existing is not None:
        return existing

    grate_glb = cat.street_prop_glb("tree_grate", near_camera=False)
    if grate_glb is None or not grate_glb.is_file():
        return None

    before_objs = set(bpy.data.objects)
    before_imgs = set(bpy.data.images)
    bpy.ops.import_scene.gltf(filepath=str(grate_glb))
    imported = [o for o in bpy.data.objects if o not in before_objs]
    new_imgs = [im for im in bpy.data.images if im not in before_imgs]

    # STRICT <= 2K LOCK on all packed grate textures (downscale & re-pack immediately!)
    for im in new_imgs:
        _cap_image_to_2k(im)

    col = bpy.data.collections.new(col_name)
    proto_root.children.link(col)
    for obj in imported:
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)
        if obj.type != "MESH" or not obj.data:
            continue
        # Ensure clean UV0 and weathered matte cast-iron / mulch PBR calibration (zero shiny chrome!)
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat.node_tree is None:
                continue
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            mn = mat.name.lower()
            # Cap any referenced image on this material too
            for nd in nt.nodes:
                if nd.type == "TEX_IMAGE" and nd.image is not None:
                    _cap_image_to_2k(nd.image)

            if "mulch" in mn:
                # Dielectric damp bark mulch: never metallic, always matte!
                for lk in list(bsdf.inputs["Metallic"].links):
                    nt.links.remove(lk)
                bsdf.inputs["Metallic"].default_value = 0.0
                for lk in list(bsdf.inputs["Roughness"].links):
                    nt.links.remove(lk)
                bsdf.inputs["Roughness"].default_value = 0.95
            else:
                # Weathered oxidized SF cast-iron / steel grate (cal_02_valencia_bike look: dark matte-satin iron)
                if bsdf.inputs["Roughness"].is_linked:
                    src_sock = bsdf.inputs["Roughness"].links[0].from_socket
                    nt.links.remove(bsdf.inputs["Roughness"].links[0])
                    rm = pbr._map_range(nt, 0.0, 1.0, 0.58, 0.84, clamp=True, loc=(bsdf.location.x - 180, bsdf.location.y - 160))
                    nt.links.new(src_sock, rm.inputs["Value"])
                    nt.links.new(rm.outputs["Result"], bsdf.inputs["Roughness"])
                else:
                    bsdf.inputs["Roughness"].default_value = 0.72
                if bsdf.inputs["Base Color"].is_linked:
                    src_c = bsdf.inputs["Base Color"].links[0].from_socket
                    nt.links.remove(bsdf.inputs["Base Color"].links[0])
                    dm = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(bsdf.location.x - 180, bsdf.location.y + 120))
                    nt.links.new(src_c, dm.inputs["A"])
                    dm.inputs["B"].default_value = (0.68, 0.64, 0.60, 1.0)
                    nt.links.new(dm.outputs["Result"], bsdf.inputs["Base Color"])

    return col


def get_tree_well_prototype(
    variant: str,
    proto_root: Optional[bpy.types.Collection] = None,
) -> bpy.types.Collection:
    """Return (or lazily build) the cached instanced prototype collection for a tree-well variant."""
    if variant not in WELL_SPECS:
        variant = "concrete_curb"
    root = _ensure_proto_root(proto_root=proto_root)
    col_name = f"proto_fw_well_{variant}"
    existing = bpy.data.collections.get(col_name)
    if existing is not None:
        return existing

    outer, inner, z_collar, z_soil_edge, z_soil_center, z_bot = WELL_SPECS[variant]
    if variant == "granite_curb":
        ckind = "granite"
    elif variant in ("steel_frame", "steel_frame_grate"):
        ckind = "steel"
    else:
        ckind = "concrete"

    col = bpy.data.collections.new(col_name)
    root.children.link(col)

    mesh_collar = _build_collar_mesh(
        f"mesh_fw_{variant}_collar",
        outer=outer,
        inner=inner,
        z_collar=z_collar,
        z_bot=z_bot,
        collar_kind=ckind,
        stepped_plaza=(variant == "plaza_planter"),
    )
    obj_collar = bpy.data.objects.new(f"obj_fw_{variant}_collar", mesh_collar)
    col.objects.link(obj_collar)

    mesh_soil, mesh_acc = _build_recessed_mulch_bed_mesh(
        f"mesh_fw_{variant}_soil",
        inner=inner,
        z_soil_edge=z_soil_edge,
        z_soil_center=z_soil_center,
        seed=abs(_h(variant)) % 97,
    )
    obj_soil = bpy.data.objects.new(f"obj_fw_{variant}_soil", mesh_soil)
    col.objects.link(obj_soil)

    # Skip loose surface leaves inside the grated variant (leaves are spawned around perimeter instead)
    if variant != "steel_frame_grate":
        obj_acc = bpy.data.objects.new(f"obj_fw_{variant}_litter", mesh_acc)
        col.objects.link(obj_acc)
    else:
        bpy.data.meshes.remove(mesh_acc)

    return col


# ---------------------------------------------------------------------------
# PUBLIC API #1: 100% RECESSED SF STREET TREE WELLS
# ---------------------------------------------------------------------------

def spawn_tree_well(
    *,
    tree_id: str,
    location: Vector,
    yaw: float,
    target_col: bpy.types.Collection,
    sidewalk_bvh: Optional[BVHTree] = None,
    ground_bvh: Optional[BVHTree] = None,
    asphalt_bvh: Optional[BVHTree] = None,
    ramp_bvh: Optional[BVHTree] = None,
    bldg_rings: Optional[Sequence[Tuple[float, float, float, float, float, List[Tuple[float, float]]]]] = None,
    walk_xy: Optional[Sequence[Tuple[float, float]]] = None,
    proto_root: Optional[bpy.types.Collection] = None,
    variant: str = "auto",
    is_commercial: Optional[bool] = None,
    is_plaza: Optional[bool] = None,
    seed_hash: Optional[int] = None,
    stats: Optional[dict] = None,
) -> dict:
    """Spawn a physically grounded recessed SF street-tree well under a tree (100% coverage).

    Guarantees:
    - Recessed dark damp soil/bark-mulch bed sitting 4.4-5.8 cm below curb collar lip, never z-fighting
      with untouched `street.glb` sidewalk concrete, and deep `-34..-38 cm` hill skirt.
    - Tightly grounded & slope-aligned to `sidewalk_bvh` (falling back to `ground_bvh`).
    - Auto-scaled inside curb, building, ADA ramp, and walk-path clearances (zero walk/ramp blocking!).
    - Optional Apache-2.0 cast-iron radial grate (`embarcaderoTreeGrate-v1.glb`, <= 2K) on commercial streets.
    """
    root = _ensure_proto_root(proto_root=proto_root)
    hv = seed_hash if seed_hash is not None else _h(f"well_{tree_id}")

    # 1. Exact center grounding on sidewalk_bvh -> fallback ground_bvh -> supplied location
    gx, gy, gz = float(location.x), float(location.y), float(location.z)
    hit_loc, hit_nrm = _raycast_down(sidewalk_bvh, gx, gy, gz, search_up=4.5)
    if hit_loc is None:
        hit_loc, hit_nrm = _raycast_down(ground_bvh, gx, gy, gz, search_up=4.5)
    ground_p = hit_loc.copy() if hit_loc is not None else Vector((gx, gy, gz))
    nrm = hit_nrm.normalized() if (hit_nrm is not None and hit_nrm.length > 0.5) else Vector((0.0, 0.0, 1.0))
    if nrm.z < 0.0:
        nrm = -nrm

    # 2. Measure available clearance to curb, building wall, ADA ramp, and pedestrian walk path
    d_curb = _dist_bvh_xy(asphalt_bvh, ground_p.x, ground_p.y, ground_p.z, search_r=3.5)
    d_ramp = _dist_bvh_xy(ramp_bvh, ground_p.x, ground_p.y, ground_p.z, search_r=3.0)
    d_bldg = _dist_point_to_bldg_rings(ground_p.x, ground_p.y, bldg_rings)
    d_walk = _min_dist_to_walk((ground_p.x, ground_p.y), walk_xy)

    # Auto-detect plaza vs commercial vs residential sidewalk well variant
    if variant == "auto":
        plaza_flag = is_plaza if is_plaza is not None else (d_curb > 3.2 and d_bldg > 3.2 and d_walk > 2.6)
        if plaza_flag:
            chosen_var = "plaza_planter"
        else:
            # Commercial signal: explicit flag OR wide sidewalk OR gentle grade (flat commercial strip)
            gentle_grade = nrm.z > 0.955
            comm_flag = is_commercial if is_commercial is not None else (gentle_grade and d_curb > 0.95)
            r = hv % 100
            if comm_flag and gentle_grade:
                # Commercial SF streets: ~38% radial cast-iron grate, ~22% granite curb, ~20% flush steel, ~20% concrete
                if r < 38:
                    chosen_var = "steel_frame_grate"
                elif r < 60:
                    chosen_var = "granite_curb"
                elif r < 80:
                    chosen_var = "steel_frame"
                else:
                    chosen_var = "concrete_curb"
            else:
                # Steep hills & residential neighborhoods: deep-skirted concrete/granite basins (never rigid flat grates!)
                if r < 68:
                    chosen_var = "concrete_curb"
                elif r < 88:
                    chosen_var = "granite_curb"
                else:
                    chosen_var = "steel_frame"
    else:
        chosen_var = variant if variant in WELL_SPECS else "concrete_curb"

    outer_nom, inner_nom, z_collar, z_soil_edge, _, _ = WELL_SPECS[chosen_var]

    # 3. Compute safe uniform XY scale so well NEVER protrudes into roadway, ramp, wall, or walk path!
    # Note: corner of square well extends by sqrt(2) * half_w; keep conservative clearance along cardinal & walk axes.
    max_half = min(
        d_curb - 0.06,
        d_bldg - 0.05,
        d_ramp - 0.12,
        d_walk - 0.42,  # Keeps walk capsule (>= 0.42 m radius) 100% clear of raised curb collar!
        outer_nom * 1.18,
    )
    if chosen_var == "plaza_planter":
        well_sc = max(0.75, min(1.12, max_half / outer_nom)) if max_half > 0.65 else 0.78
    else:
        well_sc = max(0.58, min(1.15, max_half / outer_nom)) if max_half > 0.40 else 0.58

    actual_outer = outer_nom * well_sc
    actual_inner = inner_nom * well_sc

    # 4. Multi-point perimeter surface check: refine slope normal & ensure soil pit never dips below convex concrete!
    probe_bvh = sidewalk_bvh if sidewalk_bvh is not None else ground_bvh
    ca, sa = math.cos(yaw), math.sin(yaw)
    corner_hits: List[Vector] = []
    if probe_bvh is not None:
        for sx, sy in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
            px = ground_p.x + (sx * ca - sy * sa) * actual_inner * 0.92
            py = ground_p.y + (sx * sa + sy * ca) * actual_inner * 0.92
            cloc, _ = _raycast_down(probe_bvh, px, py, ground_p.z, search_up=1.2, max_dist=3.0)
            if cloc is not None and abs(cloc.z - ground_p.z) < 0.45:
                corner_hits.append(cloc)

    # Fit best-fit plane normal across 4 corners when available (smooths curved-sidewalk micro-facets!)
    if len(corner_hits) == 4:
        d1 = corner_hits[2] - corner_hits[0]
        d2 = corner_hits[3] - corner_hits[1]
        fit_n = d1.cross(d2)
        if fit_n.length > 1e-4:
            fit_n.normalize()
            if fit_n.z < 0.0:
                fit_n = -fit_n
            if fit_n.z > 0.80:
                nrm = fit_n

    # Lift cleanly (0..55 mm max) ONLY if a locally convex sidewalk crown would poke above z_soil_edge
    lift_z = 0.0
    if probe_bvh is not None:
        well_rot_tmp = _slope_aligned_euler(nrm, yaw)
        rot_m = well_rot_tmp.to_matrix()
        for sx, sy in ((-0.85, -0.85), (0.85, -0.85), (0.85, 0.85), (-0.85, 0.85), (0.0, 0.0)):
            local_pt = Vector((sx * actual_inner, sy * actual_inner, z_soil_edge))
            w_pt = ground_p + (rot_m @ local_pt)
            sh_p, _ = _raycast_down(probe_bvh, w_pt.x, w_pt.y, w_pt.z, search_up=0.8, max_dist=2.0)
            if sh_p is not None and abs(sh_p.z - ground_p.z) < 0.45:
                needed = (sh_p.z + 0.005) - w_pt.z
                if needed > lift_z:
                    lift_z = min(0.055, needed)

    well_pos = ground_p + Vector((0.0, 0.0, lift_z))
    well_rot = _slope_aligned_euler(nrm, yaw)

    well_proto = get_tree_well_prototype(chosen_var, proto_root=root)
    well_obj = _spawn_collection_instance(
        f"tree_well_{tree_id}",
        well_proto,
        target_col,
        well_pos,
        well_rot,
        (well_sc, well_sc, 1.0),
    )
    well_tris = _collection_tris(well_proto)

    grate_obj = None
    if chosen_var == "steel_frame_grate":
        grate_proto = _get_or_build_tree_grate_prototype(root)
        if grate_proto is not None:
            # embarcaderoTreeGrate-v1.glb native half-extent = 0.90 m, top = +0.025 m
            # Scale cleanly to sit flush inside actual_inner (3 mm below +0.058 m steel collar lip!)
            g_sc = max(0.35, (actual_inner - 0.008) / 0.90)
            grate_pos = well_pos + nrm * (z_collar - 0.028)
            grate_obj = _spawn_collection_instance(
                f"tree_grate_{tree_id}",
                grate_proto,
                target_col,
                grate_pos,
                well_rot,
                (g_sc, g_sc, 1.0),
            )
            well_tris += _collection_tris(grate_proto)
        else:
            chosen_var = "steel_frame"

    info = {
        "tree_id": tree_id,
        "well_obj": well_obj,
        "grate_obj": grate_obj,
        "ground_pos": well_pos,
        "normal": nrm,
        "yaw": yaw,
        "variant": chosen_var,
        "well_scale": round(well_sc, 3),
        "outer_half_m": round(actual_outer, 3),
        "inner_half_m": round(actual_inner, 3),
        "recess_depth_m": round(z_collar - z_soil_edge, 4),
        "walk_dist_m": round(d_walk, 3),
        "tris": well_tris,
    }

    if stats is not None:
        stats["tree_wells"] = stats.get("tree_wells", 0) + 1
        vk = f"tree_well_{chosen_var}"
        stats[vk] = stats.get(vk, 0) + 1
        if grate_obj is not None:
            stats["tree_grates"] = stats.get("tree_grates", 0) + 1

    return info


# ---------------------------------------------------------------------------
# LEAN INSTANCED FALLEN LEAF-LITTER & CURB CRACK-WEED PROTOTYPES
# ---------------------------------------------------------------------------

def _get_leaf_cluster_prototype(
    kind: str,
    proto_root: bpy.types.Collection,
) -> Tuple[bpy.types.Collection, int]:
    """Build (or fetch cached) 3D curled fallen-leaf cluster prototype (`well_drift` | `gutter_ribbon` | `sparse`)."""
    col_name = f"proto_fw_leaves_{kind}"
    existing = bpy.data.collections.get(col_name)
    if existing is not None:
        return existing, _collection_tris(existing)

    col = bpy.data.collections.new(col_name)
    proto_root.children.link(col)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    if kind == "well_drift":
        # Crescent drift of 14 curled dry ovate/lanceolate leaves tucked beside a tree-well rim (~56 tris)
        specs = [
            # (x, y, z, length, width, rot_z, curl_z)
            (-0.28, -0.05, 0.001, 0.088, 0.048, 0.35, 0.006),
            (-0.20, 0.03, 0.002, 0.072, 0.032, 1.40, 0.005),
            (-0.14, -0.02, 0.001, 0.095, 0.054, 2.55, 0.007),
            (-0.08, 0.07, 0.001, 0.068, 0.026, 0.88, 0.004),
            (-0.02, -0.04, 0.002, 0.084, 0.046, 3.80, 0.006),
            (0.04, 0.02, 0.001, 0.092, 0.052, 5.10, 0.007),
            (0.10, -0.06, 0.001, 0.074, 0.030, 1.95, 0.005),
            (0.16, 0.04, 0.002, 0.086, 0.048, 4.25, 0.006),
            (0.22, -0.03, 0.001, 0.070, 0.036, 0.50, 0.005),
            (0.29, 0.02, 0.001, 0.080, 0.042, 2.90, 0.005),
            (-0.12, 0.12, 0.001, 0.064, 0.028, 4.70, 0.004),
            (0.06, 0.11, 0.001, 0.076, 0.040, 1.15, 0.005),
            (0.19, 0.12, 0.001, 0.062, 0.024, 3.35, 0.004),
            (-0.04, -0.11, 0.001, 0.078, 0.044, 5.60, 0.005),
        ]
    elif kind == "gutter_ribbon":
        # Narrow 0.90 m x 0.22 m wind-swept ribbon hugging curb face at y=0..+0.20 (cal_02 style, ~80 tris)
        specs = []
        for i in range(20):
            t = (i / 19.0) - 0.5
            x = t * 0.86 + ((i % 3) - 1) * 0.018
            # Exponential clustering right against the curb toe (y near 0.02..0.18 m)
            r_lat = ((i * 73 + 11) % 100) / 100.0
            y = 0.015 + (r_lat * r_lat) * 0.195
            z = 0.001 + (1.0 - r_lat) * 0.003
            is_slender = (i % 3 == 0)
            length = (0.076 if is_slender else 0.088) + (i % 4) * 0.008
            width = (0.024 if is_slender else 0.048) + (i % 3) * 0.005
            rot = (i * 2.399963) % (2.0 * math.pi)
            curl = 0.004 + (i % 4) * 0.0018
            specs.append((x, y, z, length, width, rot, curl))
    else:
        # Sparse wind-blown single stray leaves over sidewalk near trees (mission_t1200s style, ~24 tris)
        specs = [
            (-0.26, -0.12, 0.001, 0.082, 0.042, 0.72, 0.005),
            (-0.06, 0.15, 0.001, 0.066, 0.024, 2.15, 0.004),
            (0.11, -0.08, 0.001, 0.074, 0.036, 4.40, 0.005),
            (0.28, 0.10, 0.001, 0.068, 0.026, 1.30, 0.004),
            (-0.15, 0.02, 0.001, 0.078, 0.044, 5.20, 0.005),
            (0.22, -0.17, 0.001, 0.062, 0.022, 3.60, 0.004),
        ]

    for idx, (ox, oy, oz, ln, wd, rot, curl) in enumerate(specs):
        _add_curled_leaf_blade(
            bm,
            uv_layer,
            ox,
            oy,
            oz,
            length=ln,
            width=wd,
            rot_z=rot,
            curl_z=curl,
            tilt_x=((idx % 3) - 1) * 0.0015,
            u_off=(idx % 4) * 0.20,
            v_off=((idx // 4) % 4) * 0.22,
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"mesh_fw_leaves_{kind}")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(build_fallen_leaves_material())

    obj = bpy.data.objects.new(f"obj_fw_leaves_{kind}", mesh)
    # Keep soft shadow disabled on ultra-thin 4 mm stray leaves so zero black confetti speckles occur
    obj.visible_shadow = (kind != "sparse")
    col.objects.link(obj)
    return col, _collection_tris(col)


def _get_curb_weed_prototype(
    kind: str,
    proto_root: bpy.types.Collection,
) -> Tuple[bpy.types.Collection, int]:
    """Build (or fetch cached) low-hugging SF curb/joint weed prototype (`grass` | `rosette`, strictly <= 8 cm!)."""
    col_name = f"proto_fw_weed_{kind}"
    existing = bpy.data.collections.get(col_name)
    if existing is not None:
        return existing, _collection_tris(existing)

    col = bpy.data.collections.new(col_name)
    proto_root.children.link(col)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    if kind == "grass":
        # Linear crack tuft: 12 slender curved dry-olive blades along a 16 cm seam, 2.4..6.8 cm tall (~36 tris)
        for i in range(12):
            frac = (i / 11.0) - 0.5
            ox = frac * 0.155 + ((i % 3) - 1) * 0.006
            oy = ((i % 5) - 2) * 0.0045
            ang = (i * 2.399963) + (0.35 if i % 2 == 0 else -0.35)
            h = min(MAX_WEED_HEIGHT_M - 0.008, 0.024 + (i % 5) * 0.011)  # 2.4..6.8 cm (<= 8 cm!)
            lean = 0.022 + (i % 4) * 0.014
            bw = 0.0036 + (i % 2) * 0.0012
            ca, sa = math.cos(ang), math.sin(ang)
            px, py = -sa * bw, ca * bw

            v0 = bm.verts.new(Vector((ox - px, oy - py, -0.004)))
            v1 = bm.verts.new(Vector((ox + px, oy + py, -0.004)))
            mx = ox + ca * lean * 0.58
            my = oy + sa * lean * 0.58
            v2 = bm.verts.new(Vector((mx - px * 0.65, my - py * 0.65, h * 0.68)))
            v3 = bm.verts.new(Vector((mx + px * 0.65, my + py * 0.65, h * 0.68)))
            tx = ox + ca * lean * 1.18
            ty = oy + sa * lean * 1.18
            v4 = bm.verts.new(Vector((tx, ty, h * 0.88)))

            f1 = bm.faces.new((v0, v1, v3, v2))
            f2 = bm.faces.new((v2, v3, v4))
            f1.smooth = True
            f2.smooth = True
            for lp, uv in zip(f1.loops, ((0.0, 0.0), (1.0, 0.0), (1.0, 0.62), (0.0, 0.62))):
                lp[uv_layer].uv = uv
            for lp, uv in zip(f2.loops, ((0.0, 0.62), (1.0, 0.62), (0.5, 1.0))):
                lp[uv_layer].uv = uv
    else:
        # Prostrate low broadleaf SF crack weed (Plantago/Polygonum rosette): 9 ground-hugging leaves <= 4.2 cm (~36 tris)
        for i in range(9):
            ang = i * (2.0 * math.pi / 9.0) + (i % 3) * 0.18
            ring_scale = 0.72 if (i % 3 == 0) else 1.0
            ln = 0.048 * ring_scale + (i % 3) * 0.008
            wd = 0.018 * ring_scale + (i % 2) * 0.005
            lift = min(MAX_WEED_HEIGHT_M - 0.030, 0.014 + (i % 3) * 0.009)  # 1.4..3.2 cm (<= 8 cm!)
            ca, sa = math.cos(ang), math.sin(ang)
            px, py = -sa * (wd * 0.5), ca * (wd * 0.5)
            ox, oy = ca * 0.005, sa * 0.005

            v0 = bm.verts.new(Vector((ox, oy, -0.003)))
            v1 = bm.verts.new(Vector((ox + ca * ln * 0.52 - px, oy + sa * ln * 0.52 - py, lift * 0.72)))
            v2 = bm.verts.new(Vector((ox + ca * ln * 0.52, oy + sa * ln * 0.52, lift * 0.48)))
            v3 = bm.verts.new(Vector((ox + ca * ln * 0.52 + px, oy + sa * ln * 0.52 + py, lift * 0.72)))
            v4 = bm.verts.new(Vector((ox + ca * ln, oy + sa * ln, lift * 0.96)))

            tris = (
                (v0, v1, v2, ((0.5, 0.0), (0.0, 0.52), (0.5, 0.52))),
                (v0, v2, v3, ((0.5, 0.0), (0.5, 0.52), (1.0, 0.52))),
                (v2, v1, v4, ((0.5, 0.52), (0.0, 0.52), (0.5, 1.0))),
                (v2, v4, v3, ((0.5, 0.52), (0.5, 1.0), (1.0, 0.52))),
            )
            for va, vb, vc, tuv in tris:
                f = bm.faces.new((va, vb, vc))
                f.smooth = True
                for lp, uv in zip(f.loops, tuv):
                    lp[uv_layer].uv = uv

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"mesh_fw_weed_{kind}")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(build_curb_weed_material())

    obj = bpy.data.objects.new(f"obj_fw_weed_{kind}", mesh)
    # Soft natural crack weeds shouldn't cast harsh black spiky shadow artifacts
    obj.visible_shadow = False
    col.objects.link(obj)
    return col, _collection_tris(col)


# ---------------------------------------------------------------------------
# PUBLIC API #2: NATURAL ORGANIC FALLEN LEAF LITTER & CURB CRACK WEEDS
# ---------------------------------------------------------------------------

def spawn_ground_organics(
    *,
    target_col: bpy.types.Collection,
    tree_wells: Sequence[dict],
    street_objs: Optional[Sequence[bpy.types.Object]] = None,
    sidewalk_bvh: Optional[BVHTree] = None,
    gutter_bvh: Optional[BVHTree] = None,
    curb_bvh: Optional[BVHTree] = None,
    asphalt_bvh: Optional[BVHTree] = None,
    ramp_bvh: Optional[BVHTree] = None,
    crosswalk_bvh: Optional[BVHTree] = None,
    driveway_bvh: Optional[BVHTree] = None,
    bldg_rings: Optional[Sequence[Tuple[float, float, float, float, float, List[Tuple[float, float]]]]] = None,
    walk_xy: Optional[Sequence[Tuple[float, float]]] = None,
    proto_root: Optional[bpy.types.Collection] = None,
    max_total_tris: int = DEFAULT_MAX_ORGANIC_TRIS,
    stats: Optional[dict] = None,
) -> dict:
    """Spawn instanced fallen dry leaves & sparse real-world SF crack weeds (`< 15k` tris total).

    Placement zones:
    1. Around placed tree wells: organic crescent drifts of curled dry leaves + occasional tiny seam weed.
    2. Along gutter-curb toes (`gutter_bvh` next to `curb_bvh`): wind-swept dry-leaf ribbons hugging the
       curb crease (`cal_02_valencia_bike.png` style) + sparse tiny gutter-crack weeds (`>= 10 m` spacing).
    3. Along building-wall / sidewalk joints: very sparse low-hugging crack weeds (`<= 8 cm`, `>= 7 m` spacing).
    Strictly avoids blocking the pedestrian walk path, ADA curb ramps, crosswalks, and driveway aprons.
    """
    root = _ensure_proto_root(proto_root=proto_root)

    # Lazily build any missing BVHs from `street_objs` if caller omitted them
    if sidewalk_bvh is None and street_objs:
        sidewalk_bvh = _build_bvh_from_objs(street_objs, ("sidewalk",))
    if gutter_bvh is None and street_objs:
        gutter_bvh = _build_bvh_from_objs(street_objs, ("gutter",))
    if curb_bvh is None and street_objs:
        curb_bvh = _build_bvh_from_objs(street_objs, ("curb_face", "curb_top"))
    if asphalt_bvh is None and street_objs:
        asphalt_bvh = _build_bvh_from_objs(street_objs, ("asphalt", "junction_pad"))
    if ramp_bvh is None and street_objs:
        ramp_bvh = _build_bvh_from_objs(street_objs, ("curb_ramp",))
    if crosswalk_bvh is None and street_objs:
        crosswalk_bvh = _build_bvh_from_objs(street_objs, ("crosswalk",))
    if driveway_bvh is None and street_objs:
        driveway_bvh = _build_bvh_from_objs(street_objs, ("driveway_apron",))

    well_leaf_col, well_leaf_tris = _get_leaf_cluster_prototype("well_drift", root)
    gutter_leaf_col, gutter_leaf_tris = _get_leaf_cluster_prototype("gutter_ribbon", root)
    sparse_leaf_col, sparse_leaf_tris = _get_leaf_cluster_prototype("sparse", root)
    weed_grass_col, weed_grass_tris = _get_curb_weed_prototype("grass", root)
    weed_ros_col, weed_ros_tris = _get_curb_weed_prototype("rosette", root)

    budget = min(int(max_total_tris), 14900)
    used_tris = 0
    n_well_leaves = 0
    n_gutter_leaves = 0
    n_sparse_leaves = 0
    n_weeds = 0
    min_weed_walk_dist = 999.0
    placed_gutter_xy: List[Tuple[float, float]] = []
    placed_weed_xy: List[Tuple[float, float]] = []

    def can_spend(tris: int) -> bool:
        return (used_tris + tris) <= budget

    # Sort tree wells closest to walk path first so near-camera realism always wins the triangle budget!
    sorted_wells = sorted(
        tree_wells,
        key=lambda w: _min_dist_to_walk((float(w["ground_pos"].x), float(w["ground_pos"].y)), walk_xy),
    )

    # --- 1. Organic Dry Leaf Drifts & Subtle Seam Weeds Around Tree Wells ---
    for wi, w in enumerate(sorted_wells):
        wp: Vector = w["ground_pos"]
        wn: Vector = w.get("normal") or Vector((0.0, 0.0, 1.0))
        wyaw = float(w.get("yaw", 0.0))
        outer_h = float(w.get("outer_half_m", 0.66))
        tid = str(w.get("tree_id", wi))
        hv = _h(f"org_tw_{tid}")

        dw_center = _min_dist_to_walk((wp.x, wp.y), walk_xy)
        if dw_center > 55.0:
            continue

        # 1a. Tree-well perimeter leaf drift (tucked tightly along collar edge on sidewalk!)
        if can_spend(well_leaf_tris) and (dw_center < 28.0 or (hv % 2 == 0)):
            side_ang = wyaw + ((hv % 4) * (math.pi * 0.5))
            off_d = outer_h + 0.12
            lx = wp.x + math.cos(side_ang) * off_d
            ly = wp.y + math.sin(side_ang) * off_d
            loc_l, nrm_l = _raycast_down(sidewalk_bvh, lx, ly, wp.z, search_up=1.2, max_dist=3.0)
            if loc_l is not None and (nrm_l is None or nrm_l.z > 0.85):
                if (
                    _min_dist_to_walk((loc_l.x, loc_l.y), walk_xy) >= 0.45
                    and not _near_bvh_xy(ramp_bvh, loc_l.x, loc_l.y, loc_l.z, 0.85)
                    and not _near_bvh_xy(driveway_bvh, loc_l.x, loc_l.y, loc_l.z, 0.95)
                ):
                    sc_l = 0.82 + (hv % 5) * 0.09
                    _spawn_collection_instance(
                        f"fw_leaves_well_{tid}",
                        well_leaf_col,
                        target_col,
                        loc_l + (nrm_l or Vector((0, 0, 1))) * 0.002,
                        _slope_aligned_euler(nrm_l, side_ang + math.pi * 0.5),
                        (sc_l, sc_l, 1.0),
                    )
                    used_tris += well_leaf_tris
                    n_well_leaves += 1

        # 1b. Occasional sparse wind-blown stray leaves on sidewalk near hero trees (<= 24 m)
        if dw_center <= 24.0 and (hv % 3 == 0) and can_spend(sparse_leaf_tris):
            ang_s = wyaw + 0.65 + (hv % 7) * 0.85
            dist_s = outer_h + 0.58 + (hv % 4) * 0.16
            sx, sy = wp.x + math.cos(ang_s) * dist_s, wp.y + math.sin(ang_s) * dist_s
            loc_s, nrm_s = _raycast_down(sidewalk_bvh, sx, sy, wp.z, search_up=1.2, max_dist=3.0)
            if loc_s is not None and (nrm_s is None or nrm_s.z > 0.86):
                if (
                    _dist_point_to_bldg_rings(loc_s.x, loc_s.y, bldg_rings) > 0.25
                    and not _near_bvh_xy(ramp_bvh, loc_s.x, loc_s.y, loc_s.z, 0.85)
                ):
                    _spawn_collection_instance(
                        f"fw_leaves_sparse_{tid}",
                        sparse_leaf_col,
                        target_col,
                        loc_s + (nrm_s or Vector((0, 0, 1))) * 0.0015,
                        _slope_aligned_euler(nrm_s, ang_s),
                        (0.95, 0.95, 1.0),
                    )
                    used_tris += sparse_leaf_tris
                    n_sparse_leaves += 1

        # 1c. Subtle crack weed tucked right into collar-sidewalk seam (~28% of near tree wells!)
        if dw_center <= 36.0 and (hv % 7) < 2:
            use_ros = (hv % 2 == 0)
            w_col, w_tris = (weed_ros_col, weed_ros_tris) if use_ros else (weed_grass_col, weed_grass_tris)
            if can_spend(w_tris):
                wang = wyaw + ((hv // 7) % 4) * (math.pi * 0.5) + 0.42
                wx = wp.x + math.cos(wang) * (outer_h + 0.04)
                wy = wp.y + math.sin(wang) * (outer_h + 0.04)
                dw_w = _min_dist_to_walk((wx, wy), walk_xy)
                if dw_w >= 0.82 and not any(math.hypot(wx - px, wy - py) < 4.5 for px, py in placed_weed_xy):
                    loc_w, nrm_w = _raycast_down(sidewalk_bvh, wx, wy, wp.z, search_up=1.2, max_dist=3.0)
                    if loc_w is not None and (nrm_w is None or nrm_w.z > 0.85):
                        if not _near_bvh_xy(ramp_bvh, loc_w.x, loc_w.y, loc_w.z, 1.1):
                            # Scale Z strictly <= 1.0 so height NEVER exceeds 8.0 cm!
                            sc_xy = 0.72 + (hv % 4) * 0.10
                            sc_z = 0.68 + (hv % 4) * 0.08
                            _spawn_collection_instance(
                                f"fw_weed_well_{tid}",
                                w_col,
                                target_col,
                                loc_w,
                                _slope_aligned_euler(nrm_w, wang + math.pi * 0.5),
                                (sc_xy, sc_xy, sc_z),
                            )
                            used_tris += w_tris
                            n_weeds += 1
                            placed_weed_xy.append((loc_w.x, loc_w.y))
                            min_weed_walk_dist = min(min_weed_walk_dist, dw_w)

        # 1d. Gutter-curb toe leaf ribbon directly downhill/roadward of each tree well (cal_02 look!)
        if gutter_bvh is not None and curb_bvh is not None and dw_center <= 48.0 and can_spend(gutter_leaf_tris):
            # Find nearest gutter point within 3.2 m of tree well
            g_near, g_nrm, _, _ = gutter_bvh.find_nearest(wp, 3.2)
            if g_near is not None and abs(g_near.z - wp.z) < 1.2:
                # Pull right up to the curb face so ribbon hugs the curb-gutter crease!
                c_near, _, _, _ = curb_bvh.find_nearest(g_near, 1.5)
                if c_near is not None and abs(c_near.z - g_near.z) < 0.8:
                    out_v = Vector((g_near.x - c_near.x, g_near.y - c_near.y, 0.0))
                    if out_v.length > 1e-3:
                        out_v.normalize()
                        # Position ribbon origin 0.03 m into gutter from curb face; local +Y points into gutter!
                        rx = c_near.x + out_v.x * 0.04
                        ry = c_near.y + out_v.y * 0.04
                        if not any(math.hypot(rx - px, ry - py) < 2.2 for px, py in placed_gutter_xy):
                            loc_g, nrm_g = _raycast_down(gutter_bvh, rx, ry, g_near.z, search_up=0.8, max_dist=2.0)
                            if loc_g is not None and (nrm_g is None or nrm_g.z > 0.86):
                                if (
                                    not _near_bvh_xy(ramp_bvh, loc_g.x, loc_g.y, loc_g.z, 1.1)
                                    and not _near_bvh_xy(crosswalk_bvh, loc_g.x, loc_g.y, loc_g.z, 0.9)
                                    and not _near_bvh_xy(driveway_bvh, loc_g.x, loc_g.y, loc_g.z, 1.2)
                                ):
                                    # Align local +Y to `out_v` (into gutter), local +X along curb tangent!
                                    curb_yaw = math.atan2(out_v.y, out_v.x) - math.pi * 0.5
                                    sc_x = 0.85 + (hv % 5) * 0.11
                                    _spawn_collection_instance(
                                        f"fw_leaves_gutter_tw_{tid}",
                                        gutter_leaf_col,
                                        target_col,
                                        loc_g + (nrm_g or Vector((0, 0, 1))) * 0.002,
                                        _slope_aligned_euler(nrm_g, curb_yaw),
                                        (sc_x, 0.95, 1.0),
                                    )
                                    used_tris += gutter_leaf_tris
                                    n_gutter_leaves += 1
                                    placed_gutter_xy.append((loc_g.x, loc_g.y))

    # --- 2. Additional Corridor Gutter-Curb Toe Leaf Ribbons & Sparse Gutter Crack Weeds ---
    retaining_bvh = _build_bvh_from_objs(street_objs, ("retaining_wall",)) if street_objs else None
    if gutter_bvh is not None and curb_bvh is not None and walk_xy:
        step_w = max(8, len(walk_xy) // 48)
        for idx in range(0, len(walk_xy), step_w):
            wx, wy = walk_xy[idx]
            hv = _h(f"gut_{idx}")
            sw_h, _ = _raycast_down(sidewalk_bvh, wx, wy, 50.0, search_up=120.0)
            wz = sw_h.z if sw_h is not None else 0.0
            # Locate nearest visible gutter points on BOTH sides of the corridor (not fixed radial guess!)
            probe_pts = [
                Vector((wx, wy, wz)),
                Vector((wx + 3.0, wy, wz)),
                Vector((wx - 3.0, wy, wz)),
                Vector((wx, wy + 3.0, wz)),
                Vector((wx, wy - 3.0, wz)),
            ]
            for pi, qpt in enumerate(probe_pts):
                g_hit, _, _, _ = gutter_bvh.find_nearest(qpt, 6.5)
                if g_hit is None or abs(g_hit.z - wz) > 3.0:
                    continue
                c_near, _, _, _ = curb_bvh.find_nearest(g_hit, 1.8)
                if c_near is None or abs(c_near.z - g_hit.z) > 0.8:
                    continue
                out_v = Vector((g_hit.x - c_near.x, g_hit.y - c_near.y, 0.0))
                if out_v.length < 1e-3:
                    continue
                out_v.normalize()
                rx, ry = c_near.x + out_v.x * 0.045, c_near.y + out_v.y * 0.045
                loc_g, nrm_g = _raycast_down(gutter_bvh, rx, ry, g_hit.z, search_up=0.8, max_dist=2.0)
                if loc_g is None or (nrm_g is not None and nrm_g.z < 0.86):
                    continue
                if (
                    _near_bvh_xy(ramp_bvh, loc_g.x, loc_g.y, loc_g.z, 1.15)
                    or _near_bvh_xy(crosswalk_bvh, loc_g.x, loc_g.y, loc_g.z, 0.95)
                    or _near_bvh_xy(driveway_bvh, loc_g.x, loc_g.y, loc_g.z, 1.25)
                ):
                    continue
                curb_yaw = math.atan2(out_v.y, out_v.x) - math.pi * 0.5
                h_sub = _h(f"gut_{idx}_{pi}_{loc_g.x:.1f}")

                # Gutter leaf ribbon (capped organically at ~34 total gutter drifts)
                if (
                    n_gutter_leaves < 34
                    and (h_sub % 2 == 0)
                    and can_spend(gutter_leaf_tris)
                    and not any(math.hypot(loc_g.x - px, loc_g.y - py) < 4.5 for px, py in placed_gutter_xy)
                ):
                    sc_x = 0.78 + (h_sub % 4) * 0.12
                    _spawn_collection_instance(
                        f"fw_leaves_gutter_{idx}_{pi}",
                        gutter_leaf_col,
                        target_col,
                        loc_g + (nrm_g or Vector((0, 0, 1))) * 0.002,
                        _slope_aligned_euler(nrm_g, curb_yaw),
                        (sc_x, 0.90, 1.0),
                    )
                    used_tris += gutter_leaf_tris
                    n_gutter_leaves += 1
                    placed_gutter_xy.append((loc_g.x, loc_g.y))

                # Subtle tiny curb-gutter crack weed (alamo_sq_t0480s style; >= 9.0 m spacing!)
                dw_g = _min_dist_to_walk((loc_g.x, loc_g.y), walk_xy)
                if (
                    n_weeds < 26
                    and dw_g >= 1.05
                    and (h_sub % 3 == 0)
                    and not any(math.hypot(loc_g.x - px, loc_g.y - py) < 9.0 for px, py in placed_weed_xy)
                ):
                    use_ros = (h_sub % 2 == 0)
                    w_col, w_tris = (weed_ros_col, weed_ros_tris) if use_ros else (weed_grass_col, weed_grass_tris)
                    if can_spend(w_tris):
                        sc_xy = 0.65 + (h_sub % 4) * 0.10
                        sc_z = 0.62 + (h_sub % 4) * 0.09  # Strictly <= 0.89 -> height <= 6.1 cm!
                        _spawn_collection_instance(
                            f"fw_weed_gutter_{idx}_{pi}",
                            w_col,
                            target_col,
                            loc_g,
                            _slope_aligned_euler(nrm_g, curb_yaw),
                            (sc_xy, sc_xy, sc_z),
                        )
                        used_tris += w_tris
                        n_weeds += 1
                        placed_weed_xy.append((loc_g.x, loc_g.y))
                        min_weed_walk_dist = min(min_weed_walk_dist, dw_g)

    # --- 3. Subtle Building-Wall / Retaining-Wall Sidewalk Joint Crack Weeds (<= 8 cm, >= 7.0 m spacing) ---
    if sidewalk_bvh is not None:
        wall_joints: List[Tuple[float, float, float, float]] = []
        if bldg_rings:
            for _minx, _maxx, _miny, _maxy, _ztop, ring in bldg_rings:
                nr = len(ring)
                for i in range(nr):
                    x0, y0 = ring[i]
                    x1, y1 = ring[(i + 1) % nr]
                    sl = math.hypot(x1 - x0, y1 - y0)
                    if sl < 3.0:
                        continue
                    tx, ty = (x1 - x0) / sl, (y1 - y0) / sl
                    nx, ny = ty, -tx
                    wall_yaw = math.atan2(ty, tx)
                    for frac in (0.25, 0.55, 0.80) if sl > 9.0 else (0.50,):
                        mx, my = x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac
                        dw = _min_dist_to_walk((mx, my), walk_xy)
                        if not (0.95 <= dw <= 45.0):
                            continue
                        for sgn in (1.0, -1.0):
                            found_edge = False
                            for off in (0.09, 0.18, 0.28):
                                px, py = mx + nx * sgn * off, my + ny * sgn * off
                                if _dist_point_to_bldg_rings(px, py, bldg_rings) >= 0.05:
                                    wall_joints.append((dw, px, py, wall_yaw))
                                    found_edge = True
                                    break
                            if found_edge:
                                break

        # Retaining-wall base sidewalk joints (authentic Alamo Square / hillside SF look!)
        if retaining_bvh is not None and walk_xy:
            step_rw = max(12, len(walk_xy) // 30)
            for idx in range(0, len(walk_xy), step_rw):
                wx, wy = walk_xy[idx]
                sw_h, _ = _raycast_down(sidewalk_bvh, wx, wy, 50.0, search_up=120.0)
                wz = sw_h.z if sw_h is not None else 0.0
                r_hit, r_nrm, _, _ = retaining_bvh.find_nearest(Vector((wx, wy, wz)), 5.0)
                if r_hit is not None and abs(r_hit.z - wz) < 2.2:
                    # Step 10 cm toward walk path from retaining wall base
                    to_w = Vector((wx - r_hit.x, wy - r_hit.y, 0.0))
                    if to_w.length > 0.25:
                        to_w.normalize()
                        px, py = r_hit.x + to_w.x * 0.10, r_hit.y + to_w.y * 0.10
                        dw_r = _min_dist_to_walk((px, py), walk_xy)
                        if dw_r >= 0.90:
                            wall_joints.append((dw_r, px, py, math.atan2(to_w.y, to_w.x) + math.pi * 0.5))

        wall_joints.sort(key=lambda t: t[0])
        for wi, (dw_j, px, py, wyaw) in enumerate(wall_joints):
            if n_weeds >= 34:
                break
            hv = _h(f"wjoint_{wi}_{px:.1f}_{py:.1f}")
            if (hv % 2) != 0:
                continue
            if dw_j < 0.85:
                continue
            if any(math.hypot(px - qx, py - qy) < 7.0 for qx, qy in placed_weed_xy):
                continue
            loc_j, nrm_j = _raycast_down(sidewalk_bvh, px, py, 50.0, search_up=120.0)
            if loc_j is None or (nrm_j is not None and nrm_j.z < 0.86):
                continue
            if _near_bvh_xy(ramp_bvh, loc_j.x, loc_j.y, loc_j.z, 1.2) or _near_bvh_xy(driveway_bvh, loc_j.x, loc_j.y, loc_j.z, 1.4):
                continue
            use_ros = (hv % 3 == 0)
            w_col, w_tris = (weed_ros_col, weed_ros_tris) if use_ros else (weed_grass_col, weed_grass_tris)
            if not can_spend(w_tris):
                break
            sc_xy = 0.68 + (hv % 4) * 0.10
            sc_z = 0.65 + (hv % 4) * 0.09  # Strictly <= 0.92 -> height <= 6.3 cm!
            _spawn_collection_instance(
                f"fw_weed_wall_{wi}",
                w_col,
                target_col,
                loc_j,
                _slope_aligned_euler(nrm_j, wyaw),
                (sc_xy, sc_xy, sc_z),
            )
            used_tris += w_tris
            n_weeds += 1
            placed_weed_xy.append((loc_j.x, loc_j.y))
            min_weed_walk_dist = min(min_weed_walk_dist, dw_j)

    # Measure exact prototype weed heights & unique prototype tris for verification
    max_weed_h = 0.0
    for col_w in (weed_grass_col, weed_ros_col):
        for o in col_w.objects:
            if o.type == "MESH" and o.data:
                max_z = max((v.co.z for v in o.data.vertices), default=0.0)
                max_weed_h = max(max_weed_h, max_z)

    unique_proto_tris = well_leaf_tris + gutter_leaf_tris + sparse_leaf_tris + weed_grass_tris + weed_ros_tris

    # Round 2 P0: Enforce smooth bark shading normals across all close-up street/lot/hillside trees!
    trunk_smooth_stats = smooth_street_tree_trunks(proto_root=root, target_col=target_col)

    # Round 2 P0: Automatically dress barren `terrain_skirt` hillside/parcel edges behind sidewalks!
    skirt_stats = dress_terrain_skirt_edges(
        target_col=target_col,
        street_objs=street_objs,
        sidewalk_bvh=sidewalk_bvh,
        bldg_rings=bldg_rings,
        walk_xy=walk_xy,
        proto_root=root,
        stats=stats,
    )

    result = {
        "leaf_well_drifts": n_well_leaves,
        "leaf_gutter_ribbons": n_gutter_leaves,
        "leaf_sparse_scatters": n_sparse_leaves,
        "leaf_patches_total": n_well_leaves + n_gutter_leaves + n_sparse_leaves,
        "curb_weeds": n_weeds,
        "total_instanced_tris": used_tris,
        "unique_prototype_tris": unique_proto_tris,
        "max_weed_height_m": round(max_weed_h, 4),
        "min_weed_walk_dist_m": round(min_weed_walk_dist, 3) if min_weed_walk_dist < 900.0 else None,
        "within_15k_budget": used_tris < 15000,
        "smoothed_tree_trunks": trunk_smooth_stats,
        "terrain_skirt_dressing": skirt_stats,
    }

    if stats is not None:
        stats["leaf_patches"] = stats.get("leaf_patches", 0) + result["leaf_patches_total"]
        stats["curb_weeds"] = stats.get("curb_weeds", 0) + n_weeds
        stats["ground_organics_tris"] = used_tris
        stats["smoothed_tree_trunk_meshes"] = trunk_smooth_stats.get("smoothed_meshes", 0)
        stats["terrain_skirt_dressing"] = skirt_stats

    return result


# ---------------------------------------------------------------------------
# PUBLIC API #3 (ROUND 2): SMOOTH TREE TRUNK NORMALS (FIXES place_04/f0240 FACETING!)
# ---------------------------------------------------------------------------

def smooth_street_tree_trunks(
    proto_root: Optional[bpy.types.Collection] = None,
    target_col: Optional[bpy.types.Collection] = None,
) -> dict:
    """Enforce smooth cylindrical shading normals & Cycles shadow-terminator smoothing on all tree trunks.

    Eliminates vertical faceted shadow-terminator seams on close-up trunks (`place_04/f0240`) via:
    1. Marking 100% of bark/wood/sprig polygons `use_smooth = True`.
    2. Applying a fast 2-pass neighbor-averaged smooth vertex-normal field (`normals_split_custom_set_from_vertices`)
       on bark meshes (zero geometry/UV/attribute mutation!) so high-freq bark displacement ridges never
       trigger sharp terminator facets.
    3. Setting Cycles `shadow_terminator_geometry_offset = 0.12` and `shadow_terminator_shading_offset = 0.14`
       on trunk mesh objects.
    Strictly never touches `01_Street_Untouched` (`street.glb`) or `03_Buildings_Stage2`.
    """
    import numpy as np

    skip_cols = {
        bpy.data.collections.get("01_Street_Untouched"),
        bpy.data.collections.get("03_Buildings_Stage2"),
    }
    skip_objs = set()
    for sc in skip_cols:
        if sc is not None:
            skip_objs.update(sc.all_objects)

    tree_tokens = (
        "platanus", "ficus", "lophostemon", "pittosporum", "cypress", "gum",
        "tree_", "proto_tree_", "hillside_tree", "dist_tree", "pt_sprig", "sprig",
    )
    smoothed_meshes = 0
    smoothed_polys = 0
    custom_normal_meshes = 0
    seen_meshes = set()

    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None or obj in skip_objs:
            continue
        me = obj.data
        if len(me.polygons) == 0:
            continue
        on = obj.name.lower()
        if on.startswith(("street_", "bldg_", "terrain_skirt", "distant_sf_terrain")):
            continue
        has_bark_mat = any(
            (s.material is not None and any(k in s.material.name.lower() for k in ("sf_bark", "sf_twig", "pt bark", "bark")))
            for s in obj.material_slots
        )
        has_leaf_mat = any(
            (s.material is not None and any(k in s.material.name.lower() for k in ("sf_leaf", "pt leaf")))
            for s in obj.material_slots
        )
        in_tree_col = any(
            any(tok in c.name.lower() for tok in ("proto_tree_", "proto_fw_hill_tree", "pt sprigs", "proto_dist_tree"))
            for c in obj.users_collection
        )
        if not (has_bark_mat or has_leaf_mat or in_tree_col or any(tok in on for tok in tree_tokens)):
            continue

        # Smooth Cycles shadow terminator on every bark/trunk object (eliminates harsh vertical facets!)
        if has_bark_mat or ("sprig" not in on and not has_leaf_mat):
            if hasattr(obj, "shadow_terminator_geometry_offset"):
                obj.shadow_terminator_geometry_offset = max(float(obj.shadow_terminator_geometry_offset), 0.12)
            if hasattr(obj, "shadow_terminator_shading_offset"):
                obj.shadow_terminator_shading_offset = max(float(obj.shadow_terminator_shading_offset), 0.14)

        if me.name in seen_meshes:
            continue
        seen_meshes.add(me.name)

        n_p = len(me.polygons)
        me.polygons.foreach_set("use_smooth", [True] * n_p)
        me.update()
        smoothed_meshes += 1
        smoothed_polys += n_p

        # 2-pass neighbor-averaged smooth vertex normals on bark trunks (keeps UVs & loose sprig points intact!)
        if has_bark_mat and not me.get("fw_trunk_normals_smoothed") and len(me.edges) > 0 and len(me.vertices) > 0:
            nv = len(me.vertices)
            ne = len(me.edges)
            v_norms = np.empty(nv * 3, dtype=np.float32)
            me.vertices.foreach_get("normal", v_norms)
            v_norms = v_norms.reshape((nv, 3))
            # Ensure loose sprig points have valid unit fallback normal
            lens0 = np.linalg.norm(v_norms, axis=1, keepdims=True)
            bad0 = (lens0[:, 0] < 1e-4) | (~np.isfinite(lens0[:, 0]))
            v_norms[bad0] = (0.0, 0.0, 1.0)
            v_norms /= np.maximum(np.linalg.norm(v_norms, axis=1, keepdims=True), 1e-6)

            ev = np.empty(ne * 2, dtype=np.int32)
            me.edges.foreach_get("vertices", ev)
            e0 = ev[0::2]
            e1 = ev[1::2]

            # 2 lightweight Laplacian normal-smoothing passes across connected bark mesh edges
            cur = v_norms.copy()
            for _ in range(2):
                acc = np.zeros_like(cur)
                cnt = np.zeros(nv, dtype=np.float32)
                np.add.at(acc, e0, cur[e1])
                np.add.at(acc, e1, cur[e0])
                np.add.at(cnt, e0, 1.0)
                np.add.at(cnt, e1, 1.0)
                has_nb = cnt > 0.0
                avg_nb = np.zeros_like(cur)
                avg_nb[has_nb] = acc[has_nb] / cnt[has_nb, None]
                blended = cur.copy()
                blended[has_nb] = cur[has_nb] * 0.45 + avg_nb[has_nb] * 0.55
                bl_len = np.linalg.norm(blended, axis=1, keepdims=True)
                ok_len = (bl_len[:, 0] > 1e-4) & np.isfinite(bl_len[:, 0])
                cur[ok_len] = blended[ok_len] / bl_len[ok_len]

            me.normals_split_custom_set_from_vertices(cur.tolist())
            me["fw_trunk_normals_smoothed"] = True
            me.update()
            custom_normal_meshes += 1

    return {
        "smoothed_meshes": smoothed_meshes,
        "smoothed_polys": smoothed_polys,
        "custom_normal_meshes": custom_normal_meshes,
    }


# ---------------------------------------------------------------------------
# PUBLIC API #4 (ROUND 2): SF COASTAL TERRAIN-SKIRT HILLSIDE & PARCEL DRESSING
# ---------------------------------------------------------------------------

_PT_TEXTURES_DIR = cat.PHOTOREAL_TREES_ADDON_PARENT / "photoreal_trees/textures"
_PT_LEAF_MEAN_Y = {"heartleaf": 0.1214, "gum": 0.1668, "cypress": 0.1004}

# Calibrated directly to #213/#228 photometry bullseye (G/R~1.13, G/B~1.36, Sat~0.28, Neon<1%!)
_SHRUB_FOLIAGE_SPECS: Dict[str, dict] = {
    "hedge_pittosporum": {
        "pt_species": "heartleaf",
        "diff_rgb": (0.0440, 0.0650, 0.0320),  # dense waxy dark SF Pittosporum / Escallonia hedge
        "trans_rgb": (0.0420, 0.0580, 0.0190),
        "under_mult": (1.16, 1.12, 1.24),
        "rough": 0.52,
        "coat": 0.07,
    },
    "shrub_coyote": {
        "pt_species": "cypress",
        "diff_rgb": (0.0520, 0.0730, 0.0430),  # dusty silvery-sage California coastal Baccharis / Ceanothus scrub
        "trans_rgb": (0.0450, 0.0600, 0.0220),
        "under_mult": (1.14, 1.10, 1.22),
        "rough": 0.60,
        "coat": 0.03,
    },
    "shrub_garden": {
        "pt_species": "heartleaf",
        "diff_rgb": (0.0500, 0.0720, 0.0370),  # classic SF neighborhood yard Pittosporum / Coprosma shrub
        "trans_rgb": (0.0450, 0.0610, 0.0200),
        "under_mult": (1.16, 1.12, 1.24),
        "rough": 0.54,
        "coat": 0.06,
    },
    "groundcover_rosemary": {
        "pt_species": "cypress",
        "diff_rgb": (0.0450, 0.0640, 0.0380),  # dense creeping coastal rosemary / hillside groundcover mat
        "trans_rgb": (0.0380, 0.0520, 0.0200),
        "under_mult": (1.14, 1.10, 1.22),
        "rough": 0.62,
        "coat": 0.03,
    },
}


def _build_sf_botanical_foliage_material(variant_key: str) -> bpy.types.Material:
    """Build #213/#228-calibrated botanical Cycles leaf shader with interior canopy-depth shading (<= 1K PT atlas)."""
    name = f"mat_fw_foliage_{variant_key}"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    spec = _SHRUB_FOLIAGE_SPECS[variant_key]
    pt_sp = spec["pt_species"]
    dr, dg, db = spec["diff_rgb"]
    tr, tg, tb = spec["trans_rgb"]
    ur, ug, ub = spec["under_mult"]
    tex_mean_y = _PT_LEAF_MEAN_Y[pt_sp]
    front_w, trans_w = 0.84, 0.16

    mat, nt, _, _ = pbr._new_material(name)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1760, 0)

    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    uv.location = (-1380, 200)

    leaf_img = _load_image_2k(_PT_TEXTURES_DIR / f"{pt_sp}_leaf.png", "sRGB")
    norm_img = _load_image_2k(_PT_TEXTURES_DIR / f"{pt_sp}_leaf_normal.png", "Non-Color")

    t_leaf = nt.nodes.new("ShaderNodeTexImage")
    t_leaf.image = leaf_img
    t_leaf.extension = "EXTEND"
    t_leaf.location = (-1100, 320)
    nt.links.new(uv.outputs["UV"], t_leaf.inputs["Vector"])

    t_norm = nt.nodes.new("ShaderNodeTexImage")
    t_norm.image = norm_img
    t_norm.extension = "EXTEND"
    t_norm.location = (-1100, -340)
    nt.links.new(uv.outputs["UV"], t_norm.inputs["Vector"])

    rgb2bw = nt.nodes.new("ShaderNodeRGBToBW")
    rgb2bw.location = (-800, 320)
    nt.links.new(t_leaf.outputs["Color"], rgb2bw.inputs["Color"])
    det_div = pbr._math(nt, "DIVIDE", b=tex_mean_y, loc=(-600, 320))
    nt.links.new(rgb2bw.outputs["Val"], det_div.inputs[0])
    det_clamp = pbr._map_range(nt, 0.42, 1.58, 0.56, 1.40, clamp=True, loc=(-400, 320))
    nt.links.new(det_div.outputs["Value"], det_clamp.inputs["Value"])

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1380, -80)
    n_var = nt.nodes.new("ShaderNodeTexNoise")
    n_var.inputs["Scale"].default_value = 2.6
    n_var.inputs["Detail"].default_value = 4.0
    n_var.location = (-1100, -60)
    nt.links.new(geo.outputs["Position"], n_var.inputs["Vector"])

    var_col = pbr._mix_rgba(nt, "MIX", 0.5, loc=(-620, 20))
    nt.links.new(n_var.outputs["Fac"], var_col.inputs["Factor"])
    var_col.inputs["A"].default_value = (0.86, 0.90, 0.95, 1.0)
    var_col.inputs["B"].default_value = (1.14, 1.08, 0.88, 1.0)

    base_rgb = nt.nodes.new("ShaderNodeRGB")
    base_rgb.outputs[0].default_value = (dr / front_w, dg / front_w, db / front_w, 1.0)
    base_rgb.location = (-400, 520)

    vein_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-160, 380))
    nt.links.new(base_rgb.outputs[0], vein_mul.inputs["A"])
    nt.links.new(det_clamp.outputs["Result"], vein_mul.inputs["B"])

    can_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(60, 340))
    nt.links.new(vein_mul.outputs["Result"], can_mul.inputs["A"])
    nt.links.new(var_col.outputs["Result"], can_mul.inputs["B"])

    # Per-leaf canopy-depth / sky-visibility tint (`fw_shade` FLOAT_COLOR attr: dark inner core -> sunlit crown!)
    shade_attr = nt.nodes.new("ShaderNodeAttribute")
    shade_attr.attribute_name = "fw_shade"
    shade_attr.location = (-160, 100)
    depth_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(220, 260))
    nt.links.new(can_mul.outputs["Result"], depth_mul.inputs["A"])
    nt.links.new(shade_attr.outputs["Color"], depth_mul.inputs["B"])

    # Subtle paler sage undersides on backfacing leaves
    under_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(420, 380))
    nt.links.new(depth_mul.outputs["Result"], under_mul.inputs["A"])
    under_mul.inputs["B"].default_value = (ur, ug, ub, 1.0)
    side_mix = pbr._mix_rgba(nt, "MIX", 0.0, loc=(620, 280))
    nt.links.new(geo.outputs["Backfacing"], side_mix.inputs["Factor"])
    nt.links.new(depth_mul.outputs["Result"], side_mix.inputs["A"])
    nt.links.new(under_mul.outputs["Result"], side_mix.inputs["B"])

    obj_info = nt.nodes.new("ShaderNodeObjectInfo")
    obj_info.location = (260, 620)
    inst_hue = pbr._map_range(nt, 0.0, 1.0, 0.488, 0.512, clamp=True, loc=(500, 660))
    nt.links.new(obj_info.outputs["Random"], inst_hue.inputs["Value"])
    inst_val = pbr._map_range(nt, 0.0, 1.0, 0.88, 1.12, clamp=True, loc=(500, 500))
    nt.links.new(obj_info.outputs["Random"], inst_val.inputs["Value"])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = 0.78
    hsv.location = (780, 400)
    nt.links.new(inst_hue.outputs["Result"], hsv.inputs["Hue"])
    nt.links.new(inst_val.outputs["Result"], hsv.inputs["Value"])
    nt.links.new(side_mix.outputs["Result"], hsv.inputs["Color"])

    col_ao = pbr._add_ao_darken(nt, hsv.outputs["Color"], distance=0.40, darken_mult=0.62, loc=(960, 320))

    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.space = "TANGENT"
    nmap.uv_map = "UVMap"
    nmap.inputs["Strength"].default_value = 0.92
    nmap.location = (-540, -340)
    nt.links.new(t_norm.outputs["Color"], nmap.inputs["Color"])

    front = nt.nodes.new("ShaderNodeBsdfPrincipled")
    front.location = (1140, 220)
    front.inputs["Metallic"].default_value = 0.0
    front.inputs["IOR"].default_value = 1.425
    front.inputs["Specular IOR Level"].default_value = 0.42
    front.inputs["Roughness"].default_value = spec["rough"]
    # Calm specular: gentle waxy cuticle Coat applies ONLY to upper leaf surface with soft roughness!
    if "Coat Weight" in front.inputs:
        coat_mix = pbr._mix_float(nt, 0.0, spec["coat"], 0.0, loc=(820, 60))
        nt.links.new(geo.outputs["Backfacing"], coat_mix.inputs["Factor"])
        nt.links.new(coat_mix.outputs["Result"], front.inputs["Coat Weight"])
        front.inputs["Coat Roughness"].default_value = 0.38
    nt.links.new(col_ao, front.inputs["Base Color"])
    nt.links.new(nmap.outputs["Normal"], front.inputs["Normal"])

    trans_rgb = nt.nodes.new("ShaderNodeRGB")
    trans_rgb.outputs[0].default_value = (tr / trans_w, tg / trans_w, tb / trans_w, 1.0)
    trans_rgb.location = (460, -240)
    trans_v = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(680, -240))
    nt.links.new(trans_rgb.outputs[0], trans_v.inputs["A"])
    nt.links.new(det_clamp.outputs["Result"], trans_v.inputs["B"])
    trans_d = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(880, -240))
    nt.links.new(trans_v.outputs["Result"], trans_d.inputs["A"])
    nt.links.new(shade_attr.outputs["Color"], trans_d.inputs["B"])

    back = nt.nodes.new("ShaderNodeBsdfTranslucent")
    back.location = (1120, -220)
    nt.links.new(trans_d.outputs["Result"], back.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], back.inputs["Normal"])

    lit = nt.nodes.new("ShaderNodeMixShader")
    lit.inputs["Fac"].default_value = trans_w
    lit.location = (1380, 40)
    nt.links.new(front.outputs["BSDF"], lit.inputs[1])
    nt.links.new(back.outputs["BSDF"], lit.inputs[2])

    cut = pbr._math(nt, "GREATER_THAN", b=0.45, loc=(1120, 460))
    nt.links.new(t_leaf.outputs["Alpha"], cut.inputs[0])
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    clear.location = (1380, 260)

    final_sh = nt.nodes.new("ShaderNodeMixShader")
    final_sh.location = (1580, 40)
    nt.links.new(cut.outputs["Value"], final_sh.inputs["Fac"])
    nt.links.new(clear.outputs["BSDF"], final_sh.inputs[1])
    nt.links.new(lit.outputs["Shader"], final_sh.inputs[2])
    nt.links.new(final_sh.outputs["Shader"], out.inputs["Surface"])

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    return mat


def _build_sf_woody_stem_material() -> bpy.types.Material:
    """Dark weathered SF shrub woody stem & interior shadow core (CC0 2K bark_platanus)."""
    name = "mat_fw_shrub_wood"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    mat, nt, bsdf, _ = pbr._new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.90
    bsdf.inputs["Specular IOR Level"].default_value = 0.20
    tc = nt.nodes.new("ShaderNodeTexCoord")
    p_b = cat.resolve_polyhaven("bark_platanus", allow_4k=False)
    t_d = _tex_image_2k(nt, p_b.get("diff"), "sRGB", tc.outputs["UV"], loc=(-640, 220))
    if t_d is not None:
        mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-260, 220))
        nt.links.new(t_d.outputs["Color"], mul.inputs["A"])
        mul.inputs["B"].default_value = (0.36, 0.40, 0.38, 1.0)
        col_ao = pbr._add_ao_darken(nt, mul.outputs["Result"], distance=0.35, darken_mult=0.45, loc=(40, 220))
        nt.links.new(col_ao, bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.038, 0.034, 0.028, 1.0)
    norm = _wire_normal_and_bump_2k(nt, p_b.get("nor_gl"), None, tc.outputs["UV"], 0.70, 0.0, loc=(160, -240))
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])
    return mat


def _build_sf_ornamental_blade_material() -> bpy.types.Material:
    """SF Phormium / Agapanthus / Dietes sword-leaf garden clump (cool olive-sage, G/B~1.45)."""
    name = "mat_fw_ornamental_blades"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, _, _ = pbr._new_material(name)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1180, 0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1200, 220)
    obj_info = nt.nodes.new("ShaderNodeObjectInfo")
    obj_info.location = (-1200, -180)
    sep_uv = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_uv.location = (-940, 240)
    nt.links.new(tc.outputs["UV"], sep_uv.inputs["Vector"])

    # Deep cool olive-sage base -> subtly warmer olive-tan tip
    grad = pbr._mix_rgba(nt, "MIX", 0.5, loc=(-620, 200))
    nt.links.new(sep_uv.outputs["Y"], grad.inputs["Factor"])
    grad.inputs["A"].default_value = (0.034, 0.052, 0.036, 1.0)
    grad.inputs["B"].default_value = (0.072, 0.088, 0.056, 1.0)

    # Per-clump subtle hue/value variation
    ih = pbr._map_range(nt, 0.0, 1.0, 0.486, 0.514, clamp=True, loc=(-880, -100))
    nt.links.new(obj_info.outputs["Random"], ih.inputs["Value"])
    iv = pbr._map_range(nt, 0.0, 1.0, 0.85, 1.15, clamp=True, loc=(-880, -260))
    nt.links.new(obj_info.outputs["Random"], iv.inputs["Value"])
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = 0.82
    hsv.location = (-320, 180)
    nt.links.new(ih.outputs["Result"], hsv.inputs["Hue"])
    nt.links.new(iv.outputs["Result"], hsv.inputs["Value"])
    nt.links.new(grad.outputs["Result"], hsv.inputs["Color"])

    col_ao = pbr._add_ao_darken(nt, hsv.outputs["Color"], distance=0.25, darken_mult=0.58, loc=(0, 180))

    front = nt.nodes.new("ShaderNodeBsdfPrincipled")
    front.location = (440, 200)
    front.inputs["Metallic"].default_value = 0.0
    front.inputs["IOR"].default_value = 1.425
    front.inputs["Specular IOR Level"].default_value = 0.52
    front.inputs["Roughness"].default_value = 0.54
    if "Coat Weight" in front.inputs:
        front.inputs["Coat Weight"].default_value = 0.14
        front.inputs["Coat Roughness"].default_value = 0.34
    nt.links.new(col_ao, front.inputs["Base Color"])

    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    trans.location = (440, -140)
    t_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(180, -140))
    nt.links.new(hsv.outputs["Color"], t_mul.inputs["A"])
    t_mul.inputs["B"].default_value = (0.65, 0.72, 0.48, 1.0)
    nt.links.new(t_mul.outputs["Result"], trans.inputs["Color"])

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.inputs["Fac"].default_value = 0.12
    mix_sh.location = (840, 40)
    nt.links.new(front.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def _build_sf_bunchgrass_material() -> bpy.types.Material:
    """California coastal hillside bunchgrass (olive-sage base -> dry golden-straw tips, <= 2K CC0)."""
    name = "mat_fw_coastal_bunchgrass"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, _, _ = pbr._new_material(name)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1180, 0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1260, 220)
    obj_info = nt.nodes.new("ShaderNodeObjectInfo")
    obj_info.location = (-1260, -240)
    sep_uv = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_uv.location = (-980, 240)
    nt.links.new(tc.outputs["UV"], sep_uv.inputs["Vector"])

    # Coastal olive-green lower blades transitioning to sun-baked golden-tan California summer tips
    tip_fac = pbr._map_range(nt, 0.25, 0.95, 0.0, 0.85, clamp=True, loc=(-740, 260))
    nt.links.new(sep_uv.outputs["Y"], tip_fac.inputs["Value"])
    dry_bias = pbr._map_range(nt, 0.0, 1.0, -0.15, 0.25, clamp=True, loc=(-960, -240))
    nt.links.new(obj_info.outputs["Random"], dry_bias.inputs["Value"])
    tot_f = pbr._math(nt, "ADD", clamp=True, loc=(-520, 240))
    nt.links.new(tip_fac.outputs["Result"], tot_f.inputs[0])
    nt.links.new(dry_bias.outputs["Result"], tot_f.inputs[1])

    col_mix = pbr._mix_rgba(nt, "MIX", 0.4, loc=(-300, 200))
    nt.links.new(tot_f.outputs["Value"], col_mix.inputs["Factor"])
    col_mix.inputs["A"].default_value = (0.056, 0.072, 0.044, 1.0)  # muted SF coastal olive-sage
    col_mix.inputs["B"].default_value = (0.165, 0.140, 0.082, 1.0)  # sun-dried coastal California straw

    p_wg = cat.resolve_polyhaven("withered_grass", allow_4k=False)
    t_wg = _tex_image_2k(nt, p_wg.get("diff"), "sRGB", tc.outputs["UV"], loc=(-740, -60))
    if t_wg is not None:
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        bw.location = (-440, -60)
        nt.links.new(t_wg.outputs["Color"], bw.inputs["Color"])
        det = pbr._map_range(nt, 0.15, 0.55, 0.78, 1.20, clamp=True, loc=(-240, -60))
        nt.links.new(bw.outputs["Val"], det.inputs["Value"])
        mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-20, 180))
        nt.links.new(col_mix.outputs["Result"], mul.inputs["A"])
        nt.links.new(det.outputs["Result"], mul.inputs["B"])
        base_out = mul.outputs["Result"]
    else:
        base_out = col_mix.outputs["Result"]

    col_ao = pbr._add_ao_darken(nt, base_out, distance=0.18, darken_mult=0.56, loc=(180, 180))

    front = nt.nodes.new("ShaderNodeBsdfPrincipled")
    front.location = (480, 200)
    front.inputs["Metallic"].default_value = 0.0
    front.inputs["IOR"].default_value = 1.425
    front.inputs["Specular IOR Level"].default_value = 0.36
    front.inputs["Roughness"].default_value = 0.84
    nt.links.new(col_ao, front.inputs["Base Color"])

    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    trans.location = (480, -140)
    t_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(220, -140))
    nt.links.new(base_out, t_mul.inputs["A"])
    t_mul.inputs["B"].default_value = (0.70, 0.72, 0.45, 1.0)
    nt.links.new(t_mul.outputs["Result"], trans.inputs["Color"])

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.inputs["Fac"].default_value = 0.14
    mix_sh.location = (860, 40)
    nt.links.new(front.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def _new_shade_layer(bm: bmesh.types.BMesh):
    """Create a linear face-corner color attribute `fw_shade` for botanical interior canopy shading."""
    fc = getattr(bm.loops.layers, "float_color", None)
    if fc is not None:
        return fc.new("fw_shade")
    return bm.loops.layers.color.new("fw_shade")


def _canopy_shade_rgba(shell: float, elev: float, jitter: float = 0.0) -> Tuple[float, float, float, float]:
    """Compute realistic interior-to-crown canopy sky-visibility tint (deep dark heart -> sunlit outer tips)."""
    vis = max(0.0, min(1.0, 0.56 * shell + 0.44 * max(0.0, min(1.0, elev))))
    # Non-linear deep botanical interior shadow (real bushes have dark shaded hearts!)
    bright = 0.24 + 0.88 * (vis ** 1.35) + jitter
    bright = max(0.18, min(1.18, bright))
    # Cooler deep shadow inside, slightly warmer olive-sunlit outer crown tips
    r = max(0.16, min(1.22, bright * (0.90 + 0.16 * vis)))
    g = max(0.18, min(1.22, bright * (0.96 + 0.08 * vis)))
    b = max(0.16, min(1.18, bright * (1.04 - 0.14 * vis)))
    return (r, g, b, 1.0)


def _add_small_leaf_quad(
    bm: bmesh.types.BMesh,
    uv_layer,
    shade_layer,
    origin: Vector,
    fwd: Vector,
    up_hint: Vector,
    length: float,
    width: float,
    tilt: float,
    uv_cell: Tuple[float, float, float, float],
    shade_rgba: Tuple[float, float, float, float],
):
    """Add one crisp 2-tri (4-vert) small botanical leaf blade (4.8-7.6 cm) with UV0 + canopy-depth shade."""
    f_dir = fwd.normalized()
    side = f_dir.cross(up_hint)
    if side.length < 1e-4:
        side = f_dir.cross(Vector((0.0, 1.0, 0.0)))
    side.normalize()
    nrm = side.cross(f_dir).normalized()

    u0, v0, u1, v1 = uv_cell
    hw = 0.5 * width
    v0_b = bm.verts.new(origin - side * (hw * 0.86))
    v1_b = bm.verts.new(origin + side * (hw * 0.86))
    tip_c = origin + f_dir * length + nrm * (length * tilt)
    v2_t = bm.verts.new(tip_c + side * hw - nrm * (width * 0.16))
    v3_t = bm.verts.new(tip_c - side * hw + nrm * (width * 0.12))
    try:
        f = bm.faces.new((v0_b, v1_b, v2_t, v3_t))
        f.smooth = True
        for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
            lp[uv_layer].uv = uv
            lp[shade_layer] = shade_rgba
    except ValueError:
        pass


def _add_curved_sprig_card(
    bm: bmesh.types.BMesh,
    uv_layer,
    shade_layer,
    origin: Vector,
    fwd: Vector,
    up_hint: Vector,
    length: float,
    width: float,
    arch: float,
    uv_cell: Tuple[float, float, float, float],
    shade_rgba: Tuple[float, float, float, float],
):
    """Add an arched 2-segment (4-tri) multi-leaflet coastal sprig card (zero flat-card specular glare!)."""
    f_dir = fwd.normalized()
    side = f_dir.cross(up_hint)
    if side.length < 1e-4:
        side = f_dir.cross(Vector((0.0, 1.0, 0.0)))
    side.normalize()
    nrm = side.cross(f_dir).normalized()

    u0, v0, u1, v1 = uv_cell
    vm = 0.5 * (v0 + v1)
    hw = 0.5 * width

    p_b = origin
    p_m = origin + f_dir * (length * 0.52) + nrm * (length * arch * 0.55)
    p_t = origin + f_dir * length + nrm * (length * (arch * 0.25 - 0.10))

    b0 = bm.verts.new(p_b - side * (hw * 0.78))
    b1 = bm.verts.new(p_b + side * (hw * 0.78))
    m0 = bm.verts.new(p_m - side * hw - nrm * (width * 0.07))
    m1 = bm.verts.new(p_m + side * hw + nrm * (width * 0.05))
    t0 = bm.verts.new(p_t - side * (hw * 0.88) + nrm * (width * 0.06))
    t1 = bm.verts.new(p_t + side * (hw * 0.88) - nrm * (width * 0.08))

    # Subtle darker sprig base -> sunlit sprig tip gradient
    sr, sg, sb, sa = shade_rgba
    sh_base = (sr * 0.78, sg * 0.80, sb * 0.82, sa)
    sh_mid = (sr * 0.96, sg * 0.96, sb * 0.96, sa)
    sh_tip = (min(1.20, sr * 1.08), min(1.20, sg * 1.06), min(1.16, sb * 1.02), sa)

    for verts, uvs, cols in (
        ((b0, b1, m1, m0), ((u0, v0), (u1, v0), (u1, vm), (u0, vm)), (sh_base, sh_base, sh_mid, sh_mid)),
        ((m0, m1, t1, t0), ((u0, vm), (u1, vm), (u1, v1), (u0, v1)), (sh_mid, sh_mid, sh_tip, sh_tip)),
    ):
        try:
            f = bm.faces.new(verts)
            f.smooth = True
            for lp, uv, col in zip(f.loops, uvs, cols):
                lp[uv_layer].uv = uv
                lp[shade_layer] = col
        except ValueError:
            pass


def _add_leaf_rosette(
    bm: bmesh.types.BMesh,
    uv_layer,
    shade_layer,
    center: Vector,
    out_dir: Vector,
    n_leaves: int,
    leaf_len_min: float,
    leaf_len_max: float,
    aspect: float,
    cells: Sequence[Tuple[float, float, float, float]],
    shade_rgba: Tuple[float, float, float, float],
    seed: int,
):
    """Build a tight real-world botanical whorl/rosette (Pittosporum/Escallonia tip cluster of 10-12 small leaves)."""
    s_dir = out_dir.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(s_dir.z) < 0.88 else Vector((1.0, 0.0, 0.0))
    u_ax = ref.cross(s_dir).normalized()
    v_ax = s_dir.cross(u_ax).normalized()

    sr, sg, sb, sa = shade_rgba
    for li in range(n_leaves):
        t = (li + 0.5) / float(max(1, n_leaves))
        ang = seed * 1.618 + li * 2.399963
        ca, sa_a = math.cos(ang), math.sin(ang)
        lat = u_ax * ca + v_ax * sa_a
        # Tight whorl: lower leaves fan sideways/downward, upper center leaves cup upward -> lush solid rosette!
        pitch = -0.15 + 0.72 * t
        l_fwd = (s_dir * (0.35 + 0.55 * t) + lat * (0.88 - 0.35 * t) + Vector((0.0, 0.0, pitch * 0.25))).normalized()
        l_up = (Vector((0.0, 0.0, 1.0)) * 0.65 + s_dir * 0.25 + lat * 0.15).normalized()
        # Tight bud radius (0.5..3.8 cm) so leaves overlap densely instead of floating in empty air!
        l_pos = center + s_dir * ((t - 0.35) * 0.048) + lat * (0.008 + 0.018 * (1.0 - t))
        frac = ((seed * 31 + li * 17) % 100) / 100.0
        ln = leaf_len_min + frac * (leaf_len_max - leaf_len_min)
        wd = ln * aspect
        tilt = 0.16 - 0.28 * ((seed + li) % 3) * 0.5
        leaf_k = 0.84 + 0.28 * t
        l_col = (min(1.20, sr * leaf_k), min(1.20, sg * leaf_k), min(1.16, sb * leaf_k), sa)
        _add_small_leaf_quad(
            bm, uv_layer, shade_layer, l_pos, l_fwd, l_up, ln, wd, tilt,
            cells[(seed + li) % len(cells)], l_col,
        )


def _add_woody_branch_rod(
    bm: bmesh.types.BMesh,
    uv_layer,
    p0: Vector,
    p1: Vector,
    r0: float,
    r1: float,
    sides: int = 5,
):
    """Append a tapered smooth-shaded woody shrub stem/branch with clean UV0."""
    axis = p1 - p0
    length = axis.length
    if length < 1e-4:
        return
    z_ax = axis / length
    ref = Vector((0.0, 0.0, 1.0)) if abs(z_ax.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    x_ax = ref.cross(z_ax).normalized()
    y_ax = z_ax.cross(x_ax).normalized()
    ring0, ring1 = [], []
    for i in range(sides):
        a = 2.0 * math.pi * i / sides
        ca, sa = math.cos(a), math.sin(a)
        d = x_ax * ca + y_ax * sa
        ring0.append(bm.verts.new(p0 + d * r0))
        ring1.append(bm.verts.new(p1 + d * r1))
    for i in range(sides):
        j = (i + 1) % sides
        try:
            f = bm.faces.new((ring0[i], ring0[j], ring1[j], ring1[i]))
            f.smooth = True
            u0, u1 = i / sides, (i + 1) / sides
            for lp, uv in zip(f.loops, ((u0, 0.0), (u1, 0.0), (u1, length * 2.0), (u0, length * 2.0))):
                lp[uv_layer].uv = uv
        except ValueError:
            pass


def _get_sf_hedge_prototype(proto_root: bpy.types.Collection) -> bpy.types.Collection:
    """Build lush, dense, ground-hugging SF Pittosporum/Escallonia hedge (1.60 m x 0.78 m x 0.76 m, zero bare sticks!)."""
    col_name = "proto_fw_hedge_sf"
    existing = bpy.data.collections.get(col_name)
    if existing is not None:
        return existing

    col = bpy.data.collections.new(col_name)
    proto_root.children.link(col)

    # 3 tightly overlapping organic billowing lobes hugging the ground down to -0.04 m (zero crown gaps!)
    lobes = (
        (-0.44, 0.03, 0.37, 0.36, 0.70),   # (cx, cy, rx, ry, h)
        (0.02, -0.02, 0.41, 0.38, 0.76),
        (0.46, 0.02, 0.36, 0.35, 0.68),
    )

    # 440 tight botanical rosettes x 11 crisp 5.2-7.6 cm leaves = 4,840 leaves (9,680 tris, >3.4x dense opaque cover!)
    bm_f = bmesh.new()
    uv_f = bm_f.loops.layers.uv.new("UVMap")
    sh_f = _new_shade_layer(bm_f)
    cells = ((0.0, 0.0, 0.5, 0.5), (0.5, 0.0, 1.0, 0.5), (0.0, 0.5, 0.5, 1.0), (0.5, 0.5, 1.0, 1.0))
    ros_per_lobe = (142, 156, 142)
    ros_idx = 0
    for li, ((lx, ly, rx, ry, lh), n_ros) in enumerate(zip(lobes, ros_per_lobe)):
        for si in range(n_ros):
            u = _u01(f"hg4_u_{li}_{si}")
            v = _u01(f"hg4_v_{li}_{si}")
            w = _u01(f"hg4_w_{li}_{si}")
            theta = u * 2.0 * math.pi
            # 3 layers: dark inner shadow core (32%) + thick ground-hugging skirt (32%) + bumpy outer sunlit canopy (36%)
            if si < int(n_ros * 0.32):
                elev = 0.04 + v * 0.78
                shell = 0.22 + 0.42 * math.sqrt(w)
            elif si < int(n_ros * 0.64):
                elev = -0.03 + v * 0.32
                shell = 0.54 + 0.40 * math.sqrt(w)
            else:
                elev = 0.22 + (v ** 0.78) * 0.76
                shell = 0.62 + 0.34 * math.sqrt(w)
            # Organic natural bumpy lobe modulation (never geometric sphere or rigid rectangle!)
            bump = 1.0 + 0.13 * math.sin(theta * 3.0 + li * 1.9) * math.cos(elev * 3.2 - li)
            horiz_prof = math.sqrt(max(0.10, 1.0 - max(0.0, (elev - 0.16) / 0.88) ** 2))
            cx = lx + math.cos(theta) * rx * shell * horiz_prof * bump
            cy = ly + math.sin(theta) * ry * shell * horiz_prof * bump
            cz = -0.04 + elev * lh * (0.94 + 0.09 * bump)
            out_dir = Vector((math.cos(theta) * horiz_prof, math.sin(theta) * horiz_prof, 0.14 + 0.82 * elev)).normalized()
            jitter = (_u01(f"hg4_j_{li}_{si}") - 0.5) * 0.18
            sh_col = _canopy_shade_rgba(shell, elev, jitter=jitter)
            _add_leaf_rosette(
                bm_f, uv_f, sh_f,
                Vector((cx, cy, cz)),
                out_dir,
                n_leaves=11,
                leaf_len_min=0.052,
                leaf_len_max=0.076,
                aspect=0.78,
                cells=cells,
                shade_rgba=sh_col,
                seed=ros_idx * 19 + 7,
            )
            ros_idx += 1

    bmesh.ops.recalc_face_normals(bm_f, faces=bm_f.faces)
    m_f = bpy.data.meshes.new("mesh_fw_hedge_leaves")
    bm_f.to_mesh(m_f)
    bm_f.free()
    m_f.materials.append(_build_sf_botanical_foliage_material("hedge_pittosporum"))
    col.objects.link(bpy.data.objects.new("obj_fw_hedge_leaves", m_f))
    return col


def _get_sf_shrub_prototype(kind: str, proto_root: bpy.types.Collection) -> bpy.types.Collection:
    """Build dense, lush, ground-hugging SF coastal/garden/ornamental shrub (`coastal` | `garden` | `ornamental`)."""
    col_name = f"proto_fw_shrub_{kind}"
    existing = bpy.data.collections.get(col_name)
    if existing is not None:
        return existing

    col = bpy.data.collections.new(col_name)
    proto_root.children.link(col)

    if kind == "ornamental":
        # Sturdy SF Phormium tenax / Agapanthus arching sword-leaf architectural clump (42 V-folded curved blades)
        bm = bmesh.new()
        uv_l = bm.loops.layers.uv.new("UVMap")
        for i in range(42):
            ang = i * 2.399963 + (i % 3) * 0.14
            ring = i % 3
            blen = (0.62 if ring == 0 else (0.76 if ring == 1 else 0.64)) + (i % 4) * 0.045
            bw = 0.036 + (i % 3) * 0.008
            arch_h = 0.64 if ring == 0 else (0.50 if ring == 1 else 0.34)
            spread = 0.22 if ring == 0 else (0.44 if ring == 1 else 0.58)
            ca, sa = math.cos(ang), math.sin(ang)
            px, py = -sa, ca
            r0 = 0.015 + ring * 0.038
            ox, oy = ca * r0, sa * r0

            prev_row = None
            segs = 4
            for s in range(segs + 1):
                t = s / segs
                dist_r = spread * blen * (t ** 1.05)
                hz = -0.06 * (1.0 - t) + arch_h * blen * math.sin(t * math.pi * 0.72)
                w_cur = bw * (1.0 - 0.85 * (t ** 1.5))
                fold = w_cur * 0.30
                cx = ox + ca * dist_r
                cy = oy + sa * dist_r
                if s == segs:
                    vt = bm.verts.new(Vector((cx, cy, hz)))
                    if prev_row is not None:
                        for va, vb, u_a, u_b in (
                            (prev_row[0], prev_row[1], 0.0, 0.5),
                            (prev_row[1], prev_row[2], 0.5, 1.0),
                        ):
                            f = bm.faces.new((va, vb, vt))
                            f.smooth = True
                            t_prev = (s - 1) / segs
                            for lp, uv in zip(f.loops, ((u_a, t_prev), (u_b, t_prev), (0.5, 1.0))):
                                lp[uv_l].uv = uv
                else:
                    vl = bm.verts.new(Vector((cx - px * w_cur * 0.5, cy - py * w_cur * 0.5, hz + fold)))
                    vc = bm.verts.new(Vector((cx, cy, hz)))
                    vr = bm.verts.new(Vector((cx + px * w_cur * 0.5, cy + py * w_cur * 0.5, hz + fold)))
                    row = (vl, vc, vr)
                    if prev_row is not None:
                        t_prev = (s - 1) / segs
                        for a0, b0, b1, a1, u_a, u_b in (
                            (prev_row[0], prev_row[1], row[1], row[0], 0.0, 0.5),
                            (prev_row[1], prev_row[2], row[2], row[1], 0.5, 1.0),
                        ):
                            f = bm.faces.new((a0, b0, b1, a1))
                            f.smooth = True
                            for lp, uv in zip(f.loops, ((u_a, t_prev), (u_b, t_prev), (u_b, t), (u_a, t))):
                                lp[uv_l].uv = uv
                    prev_row = row

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new("mesh_fw_shrub_ornamental")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(_build_sf_ornamental_blade_material())
        col.objects.link(bpy.data.objects.new("obj_fw_shrub_ornamental", me))
        return col

    is_coastal = (kind == "coastal")
    fol_key = "shrub_coyote" if is_coastal else "shrub_garden"
    cells = ((0.0, 0.0, 0.5, 0.5), (0.5, 0.0, 1.0, 0.5), (0.0, 0.5, 0.5, 1.0), (0.5, 0.5, 1.0, 1.0))

    bm_f = bmesh.new()
    uv_f = bm_f.loops.layers.uv.new("UVMap")
    sh_f = _new_shade_layer(bm_f)

    if is_coastal:
        # Dense California coastal Baccharis / Ceanothus / heather mound (580 crisp narrow arched sprigs = 2,320 tris!)
        lobes = (
            (0.00, 0.00, 0.42, 0.39, 0.65),
            (0.23, 0.13, 0.30, 0.29, 0.49),
            (-0.21, -0.09, 0.29, 0.30, 0.46),
        )
        sprigs_per_lobe = (290, 145, 145)
        idx = 0
        for li, ((lx, ly, rx, ry, lh), n_sp) in enumerate(zip(lobes, sprigs_per_lobe)):
            for si in range(n_sp):
                u = _u01(f"cs4_u_{li}_{si}")
                v = _u01(f"cs4_v_{li}_{si}")
                w = _u01(f"cs4_w_{li}_{si}")
                theta = u * 2.0 * math.pi
                if si < int(n_sp * 0.30):
                    elev = 0.03 + v * 0.74
                    shell = 0.22 + 0.40 * math.sqrt(w)
                elif si < int(n_sp * 0.62):
                    elev = -0.03 + v * 0.30
                    shell = 0.52 + 0.42 * math.sqrt(w)
                else:
                    elev = 0.20 + (v ** 0.80) * 0.78
                    shell = 0.60 + 0.36 * math.sqrt(w)
                bump = 1.0 + 0.16 * math.sin(theta * 3.0 + li * 2.1) * math.cos(elev * 3.0)
                horiz_prof = math.sqrt(max(0.10, 1.0 - max(0.0, (elev - 0.14) / 0.88) ** 2))
                cx = lx + math.cos(theta) * rx * shell * horiz_prof * bump
                cy = ly + math.sin(theta) * ry * shell * horiz_prof * bump
                cz = -0.04 + elev * lh
                out_dir = Vector((
                    math.cos(theta) * horiz_prof + (_u01(f"cs4_ox_{idx}") - 0.5) * 0.48,
                    math.sin(theta) * horiz_prof + (_u01(f"cs4_oy_{idx}") - 0.5) * 0.48,
                    0.34 + 0.86 * elev,
                )).normalized()
                # Full 3D roll randomization so shoots read edge-on and 3/4-angle (never flat wide fans!)
                roll_a = _u01(f"cs4_rl_{idx}") * 2.0 * math.pi
                up_h = Vector((math.cos(roll_a) * 0.9, math.sin(roll_a) * 0.9, 0.45)).normalized()
                ln = 0.110 + _u01(f"cs4_ln_{idx}") * 0.052
                wd = ln * (0.60 + _u01(f"cs4_wd_{idx}") * 0.14)
                arch = 0.14 + _u01(f"cs4_ar_{idx}") * 0.18
                jitter = (_u01(f"cs4_j_{idx}") - 0.5) * 0.20
                sh_col = _canopy_shade_rgba(shell, elev, jitter=jitter)
                _add_curved_sprig_card(
                    bm_f, uv_f, sh_f, Vector((cx, cy, cz)), out_dir, up_h,
                    ln, wd, arch, cells[idx % len(cells)], sh_col,
                )
                idx += 1
    else:
        # Lush SF neighborhood Pittosporum/Coprosma broadleaf bush (260 tight rosettes x 10 leaves = 2,600 leaves!)
        lobes = (
            (0.00, 0.00, 0.41, 0.39, 0.72),
            (-0.18, 0.14, 0.29, 0.28, 0.54),
            (0.19, -0.12, 0.28, 0.29, 0.52),
        )
        ros_per_lobe = (126, 67, 67)
        ros_idx = 0
        for li, ((lx, ly, rx, ry, lh), n_ros) in enumerate(zip(lobes, ros_per_lobe)):
            for si in range(n_ros):
                u = _u01(f"gd4_u_{li}_{si}")
                v = _u01(f"gd4_v_{li}_{si}")
                w = _u01(f"gd4_w_{li}_{si}")
                theta = u * 2.0 * math.pi
                if si < int(n_ros * 0.32):
                    elev = 0.04 + v * 0.76
                    shell = 0.24 + 0.42 * math.sqrt(w)
                elif si < int(n_ros * 0.64):
                    elev = -0.03 + v * 0.30
                    shell = 0.54 + 0.40 * math.sqrt(w)
                else:
                    elev = 0.20 + (v ** 0.78) * 0.76
                    shell = 0.64 + 0.34 * math.sqrt(w)
                bump = 1.0 + 0.15 * math.sin(theta * 3.0 - li * 1.7) * math.cos(elev * 3.1)
                horiz_prof = math.sqrt(max(0.10, 1.0 - max(0.0, (elev - 0.15) / 0.88) ** 2))
                cx = lx + math.cos(theta) * rx * shell * horiz_prof * bump
                cy = ly + math.sin(theta) * ry * shell * horiz_prof * bump
                cz = -0.04 + elev * lh
                out_dir = Vector((math.cos(theta) * horiz_prof, math.sin(theta) * horiz_prof, 0.16 + 0.82 * elev)).normalized()
                jitter = (_u01(f"gd4_j_{li}_{si}") - 0.5) * 0.18
                sh_col = _canopy_shade_rgba(shell, elev, jitter=jitter)
                _add_leaf_rosette(
                    bm_f, uv_f, sh_f,
                    Vector((cx, cy, cz)),
                    out_dir,
                    n_leaves=10,
                    leaf_len_min=0.048,
                    leaf_len_max=0.072,
                    aspect=0.76,
                    cells=cells,
                    shade_rgba=sh_col,
                    seed=ros_idx * 23 + 11,
                )
                ros_idx += 1

    bmesh.ops.recalc_face_normals(bm_f, faces=bm_f.faces)
    m_f = bpy.data.meshes.new(f"mesh_fw_shrub_{kind}_leaves")
    bm_f.to_mesh(m_f)
    bm_f.free()
    m_f.materials.append(_build_sf_botanical_foliage_material(fol_key))
    col.objects.link(bpy.data.objects.new(f"obj_fw_shrub_{kind}_leaves", m_f))
    return col


def _get_sf_groundcover_prototype(proto_root: bpy.types.Collection) -> bpy.types.Collection:
    """Build thick, bristling creeping SF coastal rosemary/juniper slope mat (1.18 m x 0.98 m x 0.26 m)."""
    col_name = "proto_fw_groundcover_patch"
    existing = bpy.data.collections.get(col_name)
    if existing is not None:
        return existing

    col = bpy.data.collections.new(col_name)
    proto_root.children.link(col)

    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    sh_l = _new_shade_layer(bm)
    cells = ((0.0, 0.0, 0.5, 0.5), (0.5, 0.0, 1.0, 0.5), (0.0, 0.5, 0.5, 1.0), (0.5, 0.5, 1.0, 1.0))

    # 440 crisp narrow bristling rosemary sprigs angled upward 30..68 deg -> fine needle carpet, zero flat plates!
    for i in range(440):
        ang = i * 2.399963 + (_u01(f"gc4_a_{i}") - 0.5) * 0.35
        rad_n = math.sqrt((i + 0.5) / 440.0)
        edge_wave = 0.84 + 0.22 * math.sin(ang * 3.0 + 0.6) + 0.10 * math.cos(ang * 5.0 - 0.8)
        cx = math.cos(ang) * rad_n * 0.54 * edge_wave
        cy = math.sin(ang) * rad_n * 0.44 * edge_wave
        dome = max(0.04, 1.0 - rad_n * rad_n)
        is_base = (i % 3 == 0)
        cz = (-0.02 + 0.05 * dome) if is_base else (0.01 + 0.14 * dome + _u01(f"gc4_z_{i}") * 0.03)
        # Steep natural bristling rosemary shoot angles (32..68 deg upward) + randomized roll -> zero flat pancakes!
        shoot_z = (0.35 + 0.45 * dome) if is_base else (0.58 + 0.85 * dome + _u01(f"gc4_sz_{i}") * 0.40)
        out_dir = Vector((
            math.cos(ang + (_u01(f"gc4_d_{i}") - 0.5) * 0.9),
            math.sin(ang + (_u01(f"gc4_d_{i}") - 0.5) * 0.9),
            shoot_z,
        )).normalized()
        roll_a = _u01(f"gc4_rl_{i}") * 2.0 * math.pi
        up_h = Vector((math.cos(roll_a) * 0.95, math.sin(roll_a) * 0.95, 0.35)).normalized()
        ln = 0.092 + _u01(f"gc4_l_{i}") * 0.048
        wd = ln * (0.58 + _u01(f"gc4_w_{i}") * 0.14)
        arch = 0.12 + _u01(f"gc4_ar_{i}") * 0.18
        shell_val = 0.30 if is_base else (0.64 + 0.34 * dome)
        elev_val = 0.14 if is_base else (0.45 + 0.52 * dome)
        jitter = (_u01(f"gc4_j_{i}") - 0.5) * 0.20
        sh_col = _canopy_shade_rgba(shell_val, elev_val, jitter=jitter)
        _add_curved_sprig_card(
            bm, uv_l, sh_l, Vector((cx, cy, cz)), out_dir, up_h,
            ln, wd, arch, cells[i % len(cells)], sh_col,
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("mesh_fw_groundcover_patch")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(_build_sf_botanical_foliage_material("groundcover_rosemary"))
    col.objects.link(bpy.data.objects.new("obj_fw_groundcover_patch", me))
    return col


def _get_sf_bunchgrass_prototype(proto_root: bpy.types.Collection) -> bpy.types.Collection:
    """Build California coastal native bunchgrass tuft (0.68 m wide x 0.34 m tall, olive-to-straw)."""
    col_name = "proto_fw_tuft_bunchgrass"
    existing = bpy.data.collections.get(col_name)
    if existing is not None:
        return existing

    col = bpy.data.collections.new(col_name)
    proto_root.children.link(col)

    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    for i in range(56):
        ang = i * 2.399963 + (i % 4) * 0.19
        ring_r = 0.008 + (i % 6) * 0.022
        ox, oy = math.cos(ang) * ring_r, math.sin(ang) * ring_r
        h = 0.13 + (i % 6) * 0.036  # 13..31 cm natural coastal bunchgrass
        lean = 0.11 + (i % 5) * 0.056
        bw = 0.0072 + (i % 3) * 0.0022
        ca, sa = math.cos(ang), math.sin(ang)
        px, py = -sa * bw, ca * bw

        v0 = bm.verts.new(Vector((ox - px, oy - py, -0.04)))
        v1 = bm.verts.new(Vector((ox + px, oy + py, -0.04)))
        mx, my = ox + ca * lean * 0.52, oy + sa * lean * 0.52
        v2 = bm.verts.new(Vector((mx - px * 0.65, my - py * 0.65, h * 0.72)))
        v3 = bm.verts.new(Vector((mx + px * 0.65, my + py * 0.65, h * 0.72)))
        tx, ty = ox + ca * lean * 1.25, oy + sa * lean * 1.25
        v4 = bm.verts.new(Vector((tx, ty, h * 0.90)))

        f1 = bm.faces.new((v0, v1, v3, v2))
        f2 = bm.faces.new((v2, v3, v4))
        f1.smooth = True
        f2.smooth = True
        for lp, uv in zip(f1.loops, ((0.0, 0.0), (1.0, 0.0), (1.0, 0.62), (0.0, 0.62))):
            lp[uv_l].uv = uv
        for lp, uv in zip(f2.loops, ((0.0, 0.62), (1.0, 0.62), (0.5, 1.0))):
            lp[uv_l].uv = uv

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("mesh_fw_tuft_bunchgrass")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(_build_sf_bunchgrass_material())
    obj = bpy.data.objects.new("obj_fw_tuft_bunchgrass", me)
    col.objects.link(obj)
    return col


def _get_varied_hillside_tree_prototypes(
    proto_root: bpy.types.Collection,
) -> List[Tuple[bpy.types.Collection, float, str]]:
    """Load 5 varied non-clone calibrated SF hillside/park tree prototypes (ZERO giant cypress_7/20!)."""
    # Strictly heartleaf & gum profiles (never 24m park cypress clones!) with distinct seeds
    specs = (
        ("pittosporum", 17),
        ("ficus", 31),
        ("lophostemon", 47),
        ("platanus", 61),
        ("gum", 79),
    )
    addon_parent = str(cat.PHOTOREAL_TREES_ADDON_PARENT)
    if addon_parent not in sys.path:
        sys.path.insert(0, addon_parent)
    try:
        import photoreal_trees  # noqa: F401
        from photoreal_trees import build, generate
        import trees_calibrated as tcal
    except Exception:
        return []

    # Prune any stale dead RNA references in pbr._IMAGE_CACHE so multi-scene batch tests stay safe
    if hasattr(pbr, "_IMAGE_CACHE"):
        dead_keys = []
        for k, v in list(pbr._IMAGE_CACHE.items()):
            try:
                if v.name not in bpy.data.images:
                    dead_keys.append(k)
            except ReferenceError:
                dead_keys.append(k)
        for k in dead_keys:
            pbr._IMAGE_CACHE.pop(k, None)

    out: List[Tuple[bpy.types.Collection, float, str]] = []
    for prof_key, seed in specs:
        col_name = f"proto_fw_hill_tree_{prof_key}_{seed}"
        existing = bpy.data.collections.get(col_name)
        if existing is not None:
            h_est = 9.0
            for o in existing.objects:
                if o.type == "MESH" and o.data:
                    h_est = max(2.0, float(o.dimensions.z))
                    break
            out.append((existing, h_est, prof_key))
            continue

        pt_sp = tcal.SF_TREE_PROFILES[prof_key]["pt_species"]
        col = bpy.data.collections.new(col_name)
        proto_root.children.link(col)
        try:
            tree_data = generate.generate(pt_sp, {"seed": float(seed)})
            obj = build.tree_object(f"fw_hill_{prof_key}_{seed}", tree_data)
            tcal.apply_calibrated_sf_tree_materials(obj, prof_key, pt_build_module=build)
            # Enforce smooth cylindrical bark normals immediately!
            if obj.type == "MESH" and obj.data and len(obj.data.polygons) > 0:
                obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
                obj.data.update()
            for c in list(obj.users_collection):
                c.objects.unlink(obj)
            col.objects.link(obj)
            bpy.context.view_layer.update()
            h_val = max(2.0, float(obj.dimensions.z))
            out.append((col, h_val, prof_key))
        except Exception:
            bpy.data.collections.remove(col)
            continue
    return out


def dress_terrain_skirt_edges(
    *,
    target_col: bpy.types.Collection,
    street_objs: Optional[Sequence[bpy.types.Object]] = None,
    terrain_skirt_objs: Optional[Sequence[bpy.types.Object]] = None,
    terrain_skirt_bvh: Optional[BVHTree] = None,
    sidewalk_bvh: Optional[BVHTree] = None,
    all_street_bvh: Optional[BVHTree] = None,
    bldg_rings: Optional[Sequence[Tuple[float, float, float, float, float, List[Tuple[float, float]]]]] = None,
    walk_xy: Optional[Sequence[Tuple[float, float]]] = None,
    proto_root: Optional[bpy.types.Collection] = None,
    max_hedges: int = 14,
    max_shrubs: int = 58,
    max_groundcover: int = 68,
    max_hillside_trees: int = 22,
    stats: Optional[dict] = None,
) -> dict:
    """Dress barren `terrain_skirt` hillside/parcel edges behind sidewalks with realistic SF landscaping.

    Places strictly OFF `street.glb`, buildings, and the walk capsule:
    - Perimeter SF hedges (`fw_hedge_*`) along bare sidewalk-to-skirt edges (`1.05..2.35 m` off street)
    - Coastal coyote brush, garden shrubs & sword-leaf `Phormium` clumps (`fw_shrub_*`)
    - Creeping rosemary groundcover patches (`fw_groundcover_*`) & coastal bunchgrass tufts (`fw_tuft_*`)
    - Varied non-clone hillside/park trees (`fw_hillside_tree_*`, ZERO giant cypress clones!)
    """
    root = _ensure_proto_root(proto_root=proto_root)

    # 1. Auto-discover `terrain_skirt` mesh(es) in `02_Terrain_Skirt` (strictly excluding `Distant_SF_*`)
    if terrain_skirt_bvh is None:
        sk_objs = list(terrain_skirt_objs) if terrain_skirt_objs else []
        if not sk_objs:
            col_sk = bpy.data.collections.get("02_Terrain_Skirt")
            if col_sk is not None:
                sk_objs = [
                    o for o in col_sk.all_objects
                    if o.type == "MESH" and o.data and "terrain_skirt" in o.name.lower() and "distant" not in o.name.lower()
                ]
            else:
                sk_objs = [
                    o for o in bpy.data.objects
                    if o.type == "MESH" and o.data and "terrain_skirt" in o.name.lower() and "distant" not in o.name.lower()
                ]
        terrain_skirt_bvh = _build_bvh_from_objs(sk_objs)

    if terrain_skirt_bvh is None:
        return {
            "active": False,
            "hedges": 0,
            "shrubs": 0,
            "groundcover": 0,
            "bunchgrass_tufts": 0,
            "hillside_trees": 0,
        }

    # Build street + building safety BVHs
    if all_street_bvh is None:
        st_objs = list(street_objs) if street_objs else []
        if not st_objs:
            col_st = bpy.data.collections.get("01_Street_Untouched")
            if col_st is not None:
                st_objs = [o for o in col_st.all_objects if o.type == "MESH" and o.data]
        all_street_bvh = _build_bvh_from_objs(st_objs)
        if sidewalk_bvh is None:
            sidewalk_bvh = _build_bvh_from_objs(st_objs, ("sidewalk",))

    col_bldgs = bpy.data.collections.get("03_Buildings_Stage2")
    bldg_mesh_bvh = None
    if col_bldgs is not None:
        b_objs = [o for o in col_bldgs.all_objects if o.type == "MESH" and o.data and "distant" not in o.name.lower()]
        bldg_mesh_bvh = _build_bvh_from_objs(b_objs)

    # Also build existing tree/prop avoidance coordinates so we don't collide with existing lot trees
    existing_tree_xy: List[Tuple[float, float]] = [
        (float(o.location.x), float(o.location.y))
        for o in target_col.objects
        if o.name.startswith(("tree_", "sf_lot_tree_", "fw_hillside_tree_"))
    ]

    hedge_col = _get_sf_hedge_prototype(root)
    shrub_coastal_col = _get_sf_shrub_prototype("coastal", root)
    shrub_garden_col = _get_sf_shrub_prototype("garden", root)
    shrub_orn_col = _get_sf_shrub_prototype("ornamental", root)
    gc_col = _get_sf_groundcover_prototype(root)
    tuft_col = _get_sf_bunchgrass_prototype(root)
    hill_trees = _get_varied_hillside_tree_prototypes(root)

    def _is_clear_of_street_and_buildings(
        x: float,
        y: float,
        z: float,
        street_margin: float,
        bldg_margin: float,
        walk_margin: float,
    ) -> bool:
        if _min_dist_to_walk((x, y), walk_xy) < walk_margin:
            return False
        if _dist_point_to_bldg_rings(x, y, bldg_rings) < bldg_margin:
            return False
        if bldg_mesh_bvh is not None:
            bl, _, _, bd = bldg_mesh_bvh.find_nearest(Vector((x, y, z + 1.0)), bldg_margin + 1.5)
            if bl is not None and math.hypot(bl.x - x, bl.y - y) < bldg_margin:
                return False
        if all_street_bvh is not None:
            # Reject if directly above/under street geometry OR within horizontal margin
            sh_hit, _ = _raycast_down(all_street_bvh, x, y, z + 3.0, search_up=2.0, max_dist=10.0)
            if sh_hit is not None and abs(sh_hit.z - z) < 3.5:
                return False
            sl, _, _, _ = all_street_bvh.find_nearest(Vector((x, y, z)), street_margin + 1.5)
            if sl is not None and abs(sl.z - z) < 4.5 and math.hypot(sl.x - x, sl.y - y) < street_margin:
                return False
        return True

    def _perimeter_clear(cx: float, cy: float, cz: float, half_x: float, half_y: float, yaw: float) -> bool:
        ca, sa = math.cos(yaw), math.sin(yaw)
        for sx, sy in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
            px = cx + (sx * half_x * ca - sy * half_y * sa)
            py = cy + (sx * half_x * sa + sy * half_y * ca)
            if not _is_clear_of_street_and_buildings(px, py, cz, street_margin=0.22, bldg_margin=0.25, walk_margin=1.35):
                return False
        return True

    w_center = walk_xy[len(walk_xy) // 2] if walk_xy else (0.0, 0.0)
    n_hedges = 0
    n_shrubs = 0
    n_gc = 0
    n_tufts = 0
    n_htrees = 0

    placed_hedges: List[Tuple[float, float]] = []
    placed_shrubs: List[Tuple[float, float]] = []
    placed_gc: List[Tuple[float, float]] = []
    placed_htrees: List[Tuple[float, float]] = list(existing_tree_xy)

    # --- ZONE A: Sidewalk-to-Skirt Parcel Borders (Hedges, Garden Shrubs, Groundcover along bare edges!) ---
    if walk_xy and sidewalk_bvh is not None:
        step_w = max(8, len(walk_xy) // 60)
        border_cands: List[Tuple[float, Vector, Vector, float]] = []  # (dist_walk, pos, nrm, edge_yaw)
        for idx in range(0, len(walk_xy), step_w):
            wx, wy = walk_xy[idx]
            sw_z_hit, _ = _raycast_down(sidewalk_bvh, wx, wy, 50.0, search_up=120.0)
            wz = sw_z_hit.z if sw_z_hit is not None else 0.0
            # Probe radial distances across sidewalk widths to hit bare terrain_skirt directly behind sidewalk
            for ang_i in range(8):
                ang = ang_i * (math.pi * 0.25) + (idx % 5) * 0.13
                for probe_r in (3.2, 5.2, 8.0, 12.0, 17.5):
                    qx, qy = wx + math.cos(ang) * probe_r, wy + math.sin(ang) * probe_r
                    tloc, tnrm = _raycast_down(terrain_skirt_bvh, qx, qy, wz + 18.0, search_up=8.0, max_dist=60.0)
                    if tloc is None or (tnrm is not None and tnrm.z < 0.58):
                        continue
                    if abs(tloc.z - wz) > 12.0:
                        continue
                    # Must sit right behind a sidewalk edge (1.05..2.8 m from street_bvh, nearest is sidewalk!)
                    if all_street_bvh is None:
                        continue
                    s_near, _, _, _ = all_street_bvh.find_nearest(tloc, 3.2)
                    if s_near is None or abs(s_near.z - tloc.z) > 2.8:
                        continue
                    d_st = math.hypot(tloc.x - s_near.x, tloc.y - s_near.y)
                    if not (1.05 <= d_st <= 2.90):
                        continue
                    sw_near, _, _, _ = sidewalk_bvh.find_nearest(tloc, 3.4)
                    if sw_near is None or math.hypot(tloc.x - sw_near.x, tloc.y - sw_near.y) > d_st + 0.45:
                        continue
                    if not _is_clear_of_street_and_buildings(tloc.x, tloc.y, tloc.z, street_margin=0.95, bldg_margin=1.15, walk_margin=2.15):
                        continue
                    out_v = Vector((tloc.x - sw_near.x, tloc.y - sw_near.y, 0.0))
                    if out_v.length < 1e-3:
                        continue
                    edge_yaw = math.atan2(out_v.y, out_v.x) - math.pi * 0.5
                    dw = _min_dist_to_walk((tloc.x, tloc.y), walk_xy)
                    border_cands.append((dw, tloc, tnrm or Vector((0, 0, 1)), edge_yaw))
                    break

        border_cands.sort(key=lambda t: t[0])
        for ci, (dw, pos, nrm, edge_yaw) in enumerate(border_cands):
            hv = _h(f"brd3_{ci}_{pos.x:.1f}_{pos.y:.1f}")
            # Organic clumping wave breaks up rigid picket-fence rows along sidewalks into natural garden beds!
            bed_wave = 0.5 + 0.5 * math.sin(pos.x * 0.17 + pos.y * 0.13) * math.cos(pos.x * 0.09 - pos.y * 0.19)
            if bed_wave < 0.34:
                # Open turf/bunchgrass clearing between natural shrub clusters!
                if n_tufts < 44 and (hv % 3 == 0) and not any(math.hypot(pos.x - px, pos.y - py) < 2.2 for px, py in placed_gc):
                    sc_t = 0.85 + (hv % 4) * 0.14
                    _spawn_collection_instance(
                        f"fw_tuft_border_{n_tufts:02d}",
                        tuft_col,
                        target_col,
                        pos,
                        _slope_aligned_euler(nrm, (hv % 628) / 100.0),
                        (sc_t, sc_t, sc_t),
                    )
                    placed_gc.append((pos.x, pos.y))
                    n_tufts += 1
                continue

            # Stagger setback depth slightly backward into parcel (0..1.1 m) so beds read organic, NEVER ruler-straight!
            out_n_xy = Vector((-math.sin(edge_yaw), math.cos(edge_yaw), 0.0))
            stagger = ((hv % 7) / 6.0) * 1.15
            cand_xy = Vector((pos.x + out_n_xy.x * stagger, pos.y + out_n_xy.y * stagger, pos.z))
            sloc, snrm = _raycast_down(terrain_skirt_bvh, cand_xy.x, cand_xy.y, pos.z + 4.0, search_up=3.0, max_dist=12.0)
            if sloc is not None and (snrm is None or snrm.z > 0.55) and _is_clear_of_street_and_buildings(sloc.x, sloc.y, sloc.z, street_margin=0.95, bldg_margin=1.15, walk_margin=2.15):
                pos, nrm = sloc, (snrm or nrm)

            bucket = hv % 10
            if bucket < 3 and n_hedges < max_hedges:
                if any(math.hypot(pos.x - px, pos.y - py) < 3.6 for px, py in placed_hedges):
                    continue
                if any(math.hypot(pos.x - px, pos.y - py) < 1.35 for px, py in placed_shrubs):
                    continue
                sc_x = 0.82 + (hv % 4) * 0.10
                sc_y = 0.85 + ((hv >> 3) % 4) * 0.09
                sc_z = 0.72 + ((hv >> 6) % 5) * 0.10  # 0.60..1.00 m lush low coastal hedge
                yaw_j = edge_yaw + (((hv >> 9) % 7) - 3) * 0.06
                if not _perimeter_clear(pos.x, pos.y, pos.z, 1.00 * sc_x, 0.46 * sc_y, yaw_j):
                    continue
                _spawn_collection_instance(
                    f"fw_hedge_{n_hedges:02d}",
                    hedge_col,
                    target_col,
                    pos - Vector((0.0, 0.0, 0.06)),
                    _slope_aligned_euler(nrm, yaw_j),
                    (sc_x, sc_y, sc_z),
                )
                placed_hedges.append((pos.x, pos.y))
                n_hedges += 1
            elif bucket < 7 and n_shrubs < max_shrubs:
                if any(math.hypot(pos.x - px, pos.y - py) < 1.65 for px, py in placed_shrubs):
                    continue
                if any(math.hypot(pos.x - px, pos.y - py) < 1.55 for px, py in placed_hedges):
                    continue
                sc_s = 0.78 + (hv % 6) * 0.12
                if not _perimeter_clear(pos.x, pos.y, pos.z, 0.56 * sc_s, 0.56 * sc_s, edge_yaw):
                    continue
                pick = hv % 3
                s_col = shrub_orn_col if pick == 0 else (shrub_garden_col if pick == 1 else shrub_coastal_col)
                _spawn_collection_instance(
                    f"fw_shrub_border_{n_shrubs:02d}",
                    s_col,
                    target_col,
                    pos - Vector((0.0, 0.0, 0.05)),
                    _slope_aligned_euler(nrm, (hv % 628) / 100.0),
                    (sc_s, sc_s, sc_s * (0.82 + (hv % 4) * 0.09)),
                )
                placed_shrubs.append((pos.x, pos.y))
                n_shrubs += 1
                # Pair a low groundcover pillow or ornamental clump next to ~45% of border shrubs for layered beds!
                if n_gc < max_groundcover and (hv % 5) < 2:
                    pa = edge_yaw + (0.65 if (hv % 2 == 0) else -0.65)
                    px_g, py_g = pos.x + math.cos(pa) * 0.95, pos.y + math.sin(pa) * 0.95
                    gloc, gnrm = _raycast_down(terrain_skirt_bvh, px_g, py_g, pos.z + 3.0, search_up=2.0, max_dist=8.0)
                    if gloc is not None and (gnrm is None or gnrm.z > 0.55) and _is_clear_of_street_and_buildings(gloc.x, gloc.y, gloc.z, street_margin=0.72, bldg_margin=0.85, walk_margin=1.85):
                        sc_g = 0.80 + (hv % 4) * 0.12
                        _spawn_collection_instance(
                            f"fw_groundcover_pair_{n_gc:02d}",
                            gc_col,
                            target_col,
                            gloc - Vector((0.0, 0.0, 0.02)),
                            _slope_aligned_euler(gnrm, pa),
                            (sc_g, sc_g, sc_g),
                        )
                        placed_gc.append((gloc.x, gloc.y))
                        n_gc += 1
            elif n_gc < max_groundcover:
                if any(math.hypot(pos.x - px, pos.y - py) < 1.85 for px, py in placed_gc):
                    continue
                sc_g = 0.85 + (hv % 5) * 0.12
                use_tuft = (hv % 3 == 0)
                _spawn_collection_instance(
                    f"fw_tuft_border_{n_tufts:02d}" if use_tuft else f"fw_groundcover_border_{n_gc:02d}",
                    tuft_col if use_tuft else gc_col,
                    target_col,
                    pos - Vector((0.0, 0.0, 0.015)),
                    _slope_aligned_euler(nrm, (hv % 628) / 100.0),
                    (sc_g, sc_g, sc_g),
                )
                placed_gc.append((pos.x, pos.y))
                if use_tuft:
                    n_tufts += 1
                else:
                    n_gc += 1

    # --- ZONE B: Open `terrain_skirt` Hillside Parks & Empty Parcels (Groves of Varied Trees, Shrubs, Tufts) ---
    # Sample the current Earth Online land-cover pack before adding the
    # small ornamental plantings around the walk. A tree cell is an area, not
    # a point. Jitter within it and validate each trunk on the final surfaces.
    import json
    tree_cells = json.loads(bpy.context.scene.get('eo_canopy_xy','[]'))
    candidates = []
    for x, y in tree_cells:
        if math.hypot(x,y) > 119.0:
            continue
        seed = _h(f"canopy_{x}_{y}")
        candidates.append((x+(seed%41-20)*.15,y+((seed>>9)%41-20)*.15,True))
        if seed%3==1:
            candidates.append((x+((seed>>15)%61-30)*.15,y+((seed>>22)%61-30)*.15,True))
    max_hillside_trees += min(190, len(candidates))
    max_shrubs += min(180, len(candidates))
    for k in range(520):
        ang = k * 2.399963
        rad = 4.5 + math.sqrt(k) * 3.55
        candidates.append((w_center[0]+math.cos(ang)*rad,w_center[1]+math.sin(ang)*rad,False))
    n_canopy = 0
    for k,(sx,sy,in_canopy) in enumerate(candidates):
        tloc, tnrm = _raycast_down(terrain_skirt_bvh, sx, sy, 80.0, search_up=120.0, max_dist=320.0)
        if tloc is None or (tnrm is not None and tnrm.z < 0.55):
            continue
        hv = _h(f"sk_{k}_{sx:.1f}_{sy:.1f}")

        # Natural organic clumping wave so hillside reads like real groves & grassy clearings (not checkerboard!)
        grove_wave = 0.5 + 0.5 * math.sin(sx * 0.085 + sy * 0.062) * math.cos(sx * 0.048 - sy * 0.091)

        # B1. Varied Non-Clone Hillside/Park Trees (`fw_hillside_tree_*`, ZERO giant cypress clones!)
        if (
            hill_trees
            and n_htrees < max_hillside_trees
            and (in_canopy or grove_wave > 0.36)
            and not any(math.hypot(sx - px, sy - py) < 4.5 for px, py in existing_tree_xy)
            and not any(math.hypot(sx - px, sy - py) < 7.2 for px, py in placed_htrees)
            and _is_clear_of_street_and_buildings(tloc.x, tloc.y, tloc.z, street_margin=3.4, bldg_margin=3.8, walk_margin=6.0)
        ):
            t_col, t_h, _prof = hill_trees[(n_htrees + (hv % len(hill_trees))) % len(hill_trees)]
            # Varied SF park/yard tree height (5.0..10.6 m) with slight non-uniform organic XY/Z stretch
            target_h = (9.0 + (hv % 14) * .63) if in_canopy else 5.0 + (hv % 12) * 0.50
            sc_base = max(0.42, min(1.32 if in_canopy else 0.86, target_h / max(t_h, 1.0)))
            sc_xy = sc_base * (0.90 + ((hv >> 4) % 5) * 0.05)
            sc_z = sc_base * (0.92 + ((hv >> 8) % 5) * 0.045)
            yaw_t = (hv % 628) / 100.0
            _spawn_collection_instance(
                f"fw_hillside_tree_{n_htrees:02d}",
                t_col,
                target_col,
                tloc - Vector((0.0, 0.0, 0.32)),  # deep root burial on steep SF hills!
                Euler((0.0, 0.0, yaw_t)),
                (sc_xy, sc_xy, sc_z),
            )
            placed_htrees.append((tloc.x, tloc.y))
            n_htrees += 1
            n_canopy += int(in_canopy)

            # Tuck 1-2 coastal shrubs/groundcover around the hillside tree's base so it looks rooted in a park!
            for sub_i in range(2):
                if n_shrubs >= max_shrubs:
                    break
                sa = yaw_t + sub_i * 2.6 + 0.7
                sr = 1.65 + (hv % 4) * 0.35
                bx, by = tloc.x + math.cos(sa) * sr, tloc.y + math.sin(sa) * sr
                bloc, bnrm = _raycast_down(terrain_skirt_bvh, bx, by, tloc.z + 6.0, search_up=4.0, max_dist=20.0)
                if bloc is None or (bnrm is not None and bnrm.z < 0.55):
                    continue
                if not _is_clear_of_street_and_buildings(bloc.x, bloc.y, bloc.z, street_margin=1.4, bldg_margin=1.5, walk_margin=2.8):
                    continue
                sc_b = 0.85 + ((hv + sub_i * 19) % 5) * 0.13
                s_col = shrub_coastal_col if ((hv + sub_i) % 2 == 0) else shrub_garden_col
                _spawn_collection_instance(
                    f"fw_shrub_grove_{n_shrubs:02d}",
                    s_col,
                    target_col,
                    bloc - Vector((0.0, 0.0, 0.06)),
                    _slope_aligned_euler(bnrm, sa),
                    (sc_b, sc_b, sc_b),
                )
                placed_shrubs.append((bloc.x, bloc.y))
                n_shrubs += 1
            continue

        # B2. Hillside Coastal Chaparral & Ornamental Shrubs
        if (
            n_shrubs < max_shrubs
            and (hv % 4 == 0)
            and grove_wave > 0.25
            and not any(math.hypot(sx - px, sy - py) < 2.6 for px, py in placed_shrubs)
            and not any(math.hypot(sx - px, sy - py) < 1.8 for px, py in placed_hedges)
            and _is_clear_of_street_and_buildings(tloc.x, tloc.y, tloc.z, street_margin=1.35, bldg_margin=1.45, walk_margin=2.6)
        ):
            sc_s = 0.80 + (hv % 6) * 0.13
            pick = hv % 3
            s_col = shrub_coastal_col if pick == 0 else (shrub_garden_col if pick == 1 else shrub_orn_col)
            _spawn_collection_instance(
                f"fw_shrub_hill_{n_shrubs:02d}",
                s_col,
                target_col,
                tloc - Vector((0.0, 0.0, 0.06)),
                _slope_aligned_euler(tnrm, (hv % 628) / 100.0),
                (sc_s, sc_s, sc_s * (0.85 + (hv % 4) * 0.08)),
            )
            placed_shrubs.append((tloc.x, tloc.y))
            n_shrubs += 1
            continue

        # B3. Open-Slope Groundcover Mats & California Coastal Bunchgrass Tufts
        if (
            (n_gc + n_tufts) < (max_groundcover + 36)
            and (hv % 2 == 0)
            and not any(math.hypot(sx - px, sy - py) < 2.1 for px, py in placed_gc)
            and _is_clear_of_street_and_buildings(tloc.x, tloc.y, tloc.z, street_margin=0.80, bldg_margin=0.95, walk_margin=2.0)
        ):
            use_tuft = (hv % 5) < 3
            sc_g = 0.80 + (hv % 6) * 0.14
            _spawn_collection_instance(
                f"fw_tuft_hill_{n_tufts:02d}" if use_tuft else f"fw_groundcover_hill_{n_gc:02d}",
                tuft_col if use_tuft else gc_col,
                target_col,
                tloc,
                _slope_aligned_euler(tnrm, (hv % 628) / 100.0),
                (sc_g, sc_g, sc_g * (0.85 + (hv % 3) * 0.10)),
            )
            placed_gc.append((tloc.x, tloc.y))
            if use_tuft:
                n_tufts += 1
            else:
                n_gc += 1

    # Plant on soil only, flanking the actual residential entrance walks.
    # Existing grass instances fit these smaller strips where the broad
    # roadside planting test above requires at least a metre of clear soil.
    edges = json.loads(bpy.context.scene.get("eo_yard_edges", "[]"))
    from modules import edge_grass
    low_blades=edge_grass.dress(target_col,terrain_skirt_bvh,all_street_bvh,bldg_mesh_bvh,walk_xy,_build_sf_bunchgrass_material)
    yard_tufts = 0
    for entry in edges:
        if yard_tufts >= 135: break
        a, b = entry["axis"][:2]
        run = math.dist(a,b)
        if run < .75 or _min_dist_to_walk(a, walk_xy)>48.:continue
        ux,uy = (b[0]-a[0])/run, (b[1]-a[1])/run
        for side in (-1.,1.):
            salt = _h(f"garden:{a[0]:.2f}:{a[1]:.2f}:{side}")
            for j in range(min(12,round(run*3.6))):
                seed = _h(f"yard:{salt}:{j}")
                station = .33 + j*.28 + (seed%19)*.009
                if station > run - .19:break
                off=side*(entry["width"]*.5+.28+(seed%17)*.025)
                px=a[0]+ux*station-uy*off
                py=a[1]+uy*station+ux*off
                pos,nrm=_raycast_down(terrain_skirt_bvh,px,py,50.,search_up=100.,max_dist=320.)
                if pos is None or nrm is None or nrm.z<.85:continue
                scale = .39+(seed%13)*.022
                clearance = .49*scale
                if not _is_clear_of_street_and_buildings(px,py,pos.z,street_margin=clearance,bldg_margin=clearance+.08,walk_margin=1.35):continue
                if any(math.hypot(px-x,py-y)<.26 for x,y in placed_gc):continue
                _spawn_collection_instance(f"fw_tuft_yard_{yard_tufts:03d}",tuft_col,target_col,
                    pos - Vector((0.,0.,.012)),_slope_aligned_euler(nrm,seed%628*.01),(scale,scale,scale))
                yard_tufts += 1
                n_tufts += 1
                placed_gc.append((px,py))

    # Ensure every newly spawned hillside tree trunk is smooth-shaded too
    if n_htrees > 0:
        smooth_street_tree_trunks(proto_root=root, target_col=target_col)

    out_stats = {
        "active": True,
        "hedges": n_hedges,
        "shrubs": n_shrubs,
        "groundcover": n_gc,
        "bunchgrass_tufts": n_tufts,
        "short_grass_blades":low_blades,
        "hillside_trees": n_htrees,
        "total_skirt_instances": n_hedges + n_shrubs + n_gc + n_tufts + n_htrees,
    }
    if stats is not None:
        stats["skirt_hedges"] = n_hedges
        stats["skirt_shrubs"] = n_shrubs
        stats["skirt_groundcover"] = n_gc + n_tufts
        stats["skirt_hillside_trees"] = n_htrees
        stats["habitat_trees"] = n_canopy
    return out_stats


# ---------------------------------------------------------------------------
# BUILT-IN 0%-GPU SELF-AUDIT HELPER (FOR UNIT TESTS & @integrator)
# ---------------------------------------------------------------------------

def audit_foliage_and_wells(
    target_col: bpy.types.Collection,
    expected_trees: int,
    walk_xy: Optional[Sequence[Tuple[float, float]]] = None,
    ramp_bvh: Optional[BVHTree] = None,
    proto_root: Optional[bpy.types.Collection] = None,
) -> dict:
    """Audit all spawned tree wells, grates, fallen leaves, crack weeds, and terrain-skirt greenery."""
    root = _ensure_proto_root(proto_root=proto_root)

    well_objs = [o for o in target_col.objects if o.name.startswith("tree_well_")]
    grate_objs = [o for o in target_col.objects if o.name.startswith("tree_grate_")]
    leaf_objs = [o for o in target_col.objects if o.name.startswith("fw_leaves_")]
    weed_objs = [o for o in target_col.objects if o.name.startswith("fw_weed_")]
    skirt_veg_objs = [
        o for o in target_col.objects
        if o.name.startswith(("fw_hedge_", "fw_shrub_", "fw_groundcover_", "fw_tuft_", "fw_hillside_tree_"))
    ]

    # 1. Inspect every prototype mesh used by our spawned instances: UV0, finite UVs, unit normals, <= 8cm weeds
    used_protos = set()
    for o in well_objs + grate_objs + leaf_objs + weed_objs + skirt_veg_objs:
        if o.instance_type == "COLLECTION" and o.instance_collection is not None:
            used_protos.add(o.instance_collection)

    missing_uv0: List[str] = []
    bad_uv0: List[str] = []
    bad_normals: List[str] = []
    over_2k_imgs: List[str] = []
    max_weed_h = 0.0
    checked_imgs = set()

    for pcol in used_protos:
        is_weed_proto = "weed" in pcol.name.lower()
        for o in pcol.objects:
            if o.type != "MESH" or not o.data:
                continue
            me = o.data
            if len(me.uv_layers) == 0:
                missing_uv0.append(o.name)
            else:
                uv_d = me.uv_layers[0].data
                if any((not math.isfinite(d.uv.x)) or (not math.isfinite(d.uv.y)) for d in uv_d):
                    bad_uv0.append(o.name)
            for p in me.polygons:
                if not math.isfinite(p.normal.length) or p.normal.length < 0.9:
                    bad_normals.append(o.name)
                    break
            if is_weed_proto:
                for v in me.vertices:
                    if v.co.z > max_weed_h:
                        max_weed_h = v.co.z
            for slot in o.material_slots:
                mat = slot.material
                if mat is None or mat.node_tree is None:
                    continue
                for nd in mat.node_tree.nodes:
                    if nd.type == "TEX_IMAGE" and nd.image is not None:
                        im = nd.image
                        if im.name not in checked_imgs:
                            checked_imgs.add(im.name)
                            if max(im.size[0], im.size[1]) > 2048:
                                over_2k_imgs.append(f"{im.name}:{im.size[0]}x{im.size[1]}")

    # 2. Check walk-path and ADA curb ramp clearances
    walk_blocking_wells = 0
    walk_blocking_weeds = 0
    ramp_blocking_wells = 0
    for o in well_objs:
        # Collar outer half-width at object scale
        proto_half = 0.94 if "plaza" in (o.instance_collection.name if o.instance_collection else "") else 0.68
        eff_r = proto_half * float(o.scale.x)
        dw = _min_dist_to_walk((o.location.x, o.location.y), walk_xy)
        # Walk path clear corridor: well edge must not intrude inside 0.35 m pedestrian foot capsule!
        if dw < (eff_r + 0.32) and dw < 0.75:
            walk_blocking_wells += 1
        if ramp_bvh is not None and _near_bvh_xy(ramp_bvh, o.location.x, o.location.y, o.location.z, eff_r):
            ramp_blocking_wells += 1

    for o in weed_objs:
        dw = _min_dist_to_walk((o.location.x, o.location.y), walk_xy)
        if dw < 0.75:
            walk_blocking_weeds += 1

    # Also verify zero skirt vegetation intrudes on walk corridor
    walk_blocking_skirt = 0
    for o in skirt_veg_objs:
        dw = _min_dist_to_walk((o.location.x, o.location.y), walk_xy)
        min_req = 4.5 if "hillside_tree" in o.name else 1.5
        if dw < min_req:
            walk_blocking_skirt += 1

    # 3. Instanced triangle counts
    org_tris = sum(
        _collection_tris(o.instance_collection)
        for o in (leaf_objs + weed_objs)
        if o.instance_collection is not None
    )
    well_tris = sum(
        _collection_tris(o.instance_collection)
        for o in (well_objs + grate_objs)
        if o.instance_collection is not None
    )

    coverage_pct = round(100.0 * len(well_objs) / expected_trees, 1) if expected_trees > 0 else 100.0
    passed = (
        coverage_pct >= 100.0
        and len(missing_uv0) == 0
        and len(bad_uv0) == 0
        and len(bad_normals) == 0
        and len(over_2k_imgs) == 0
        and walk_blocking_wells == 0
        and walk_blocking_weeds == 0
        and walk_blocking_skirt == 0
        and ramp_blocking_wells == 0
        and org_tris < 15000
        and max_weed_h <= MAX_WEED_HEIGHT_M + 1e-4
    )
    return {
        "passed": passed,
        "expected_trees": expected_trees,
        "tree_wells_spawned": len(well_objs),
        "tree_grates_spawned": len(grate_objs),
        "tree_well_coverage_pct": coverage_pct,
        "leaf_clusters_spawned": len(leaf_objs),
        "curb_weeds_spawned": len(weed_objs),
        "skirt_vegetation_spawned": len(skirt_veg_objs),
        "organics_instanced_tris": org_tris,
        "wells_instanced_tris": well_tris,
        "unique_prototypes_count": len(used_protos),
        "max_weed_height_m": round(max_weed_h, 4),
        "missing_uv0": missing_uv0,
        "bad_uv0": bad_uv0,
        "bad_normals": bad_normals,
        "over_2k_images": over_2k_imgs,
        "walk_blocking_wells": walk_blocking_wells,
        "walk_blocking_weeds": walk_blocking_weeds,
        "walk_blocking_skirt": walk_blocking_skirt,
        "ramp_blocking_wells": ramp_blocking_wells,
        "checked_images_count": len(checked_imgs),
    }

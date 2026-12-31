#!/usr/bin/env python3
"""Stage 2 0%-GPU CPU Assembly, Regression, Texture-Budget & Provenance Gatekeeper.

Owned by @integrator.
STRICT SAFETY:
- 0% GPU ONLY: invokes Blender 5.3 strictly in `--mode assemble --device CPU --cycles-device CPU`.
  NEVER invokes Metal GPU renders, NEVER starts `eo-app`, NEVER mutates `street.glb`, NEVER edits
  specialist modules.

Dual-mode self-contained script:
  1. Host Driver Mode (run with normal python3):
       python3 look/scripts/verify_stage2_integration.py \
         [--places <dir1> <dir2> ...] [--exam-dir <dir>] \
         [--tag <run_tag>] [--require-all-modules] [--keep-blends]

  2. Blender Inspector Mode (auto-invoked by Host Driver inside Blender 5.3 CPU):
       Blender --background --factory-startup --python-exit-code 1 --cycles-device CPU \
         --python look/scripts/verify_stage2_integration.py -- \
         --inspect-blend <assembled.blend> --export-dir <place_dir> \
         --scene-audit <scene_audit.json> --provenance-md <PROVENANCE.md> \
         --audit-out <blend_audit.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import py_compile
import re
import resource
import subprocess
import sys
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


SCRIPT_PATH = Path(__file__).resolve()
LOOK_SCRIPTS_DIR = SCRIPT_PATH.parent
LOOK_DIR = LOOK_SCRIPTS_DIR.parent
STREET_POV_DIR = LOOK_DIR.parent
DEFAULT_BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
DEFAULT_PROVENANCE_MD = LOOK_DIR / "PROVENANCE.md"
DEFAULT_INTEGRATION_OUT = LOOK_DIR / "work" / "integration"

DEFAULT_PLACES = [
    STREET_POV_DIR / "builder/exports/stage1_exam_5/place_01",
    STREET_POV_DIR / "builder/exports/stage1_exam_5/place_04",
    STREET_POV_DIR / "builder/exports/stage1_exam_5/place_05",
]

# Expected Stage 2 specialist sub-modules under look/scripts/modules/
EXPECTED_SPECIALIST_MODULES: Dict[str, Dict[str, Any]] = {
    "vehicles_detail.py": {
        "owner": "@vehicles",
        "expected_callers": ["props_and_dressing.py", "assemble_and_render.py"],
    },
    "storefronts_detail.py": {
        "owner": "@storefronts",
        "expected_callers": ["buildings_stage2.py", "assemble_and_render.py"],
    },
    "foliage_and_wells.py": {
        "owner": "@foliage",
        "expected_callers": ["props_and_dressing.py", "assemble_and_render.py"],
    },
    "overhead_wires.py": {
        "owner": "@wires",
        "expected_callers": ["props_and_dressing.py", "assemble_and_render.py"],
    },
    "street_wear_and_props.py": {
        "owner": "@detritus",
        "expected_callers": ["props_and_dressing.py", "assemble_and_render.py"],
    },
}

SCRIPT_OWNER_MAP: Dict[str, str] = {
    "assemble_and_render.py": "@look",
    "pbr_materials.py": "@look",
    "lighting_camera.py": "@look",
    "trees_calibrated.py": "@look",
    "package_stage2_exam.py": "@look",
    "run_stage2_exam.py": "@look",
    "buildings_stage2.py": "@arch",
    "props_and_dressing.py": "@props",
    "asset_catalog.py": "@props",
    "vehicles_detail.py": "@vehicles",
    "storefronts_detail.py": "@storefronts",
    "foliage_and_wells.py": "@foliage",
    "overhead_wires.py": "@wires",
    "street_wear_and_props.py": "@detritus",
    "photometry_audit.py": "@photometry",
    "verify_stage2_integration.py": "@integrator",
}

FORBIDDEN_PROVENANCE_TOKENS = (
    "arcline-35",
    "arcline_35",
    "ginkgo-gt",
    "ginkgo_gt",
    "sports-coupe",
    "sports_coupe",
    "maps.googleapis.com",
    "streetviewpixels",
    "google_street_view",
    "googlestreetview",
    "khms.google",
    "earth.google",
)

ALLOWED_LICENSE_KEYWORDS = (
    "cc0",
    "public domain",
    "cc-by",
    "cc by",
    "mit",
    "apache-2.0",
    "apache 2.0",
    "gpl-3.0",
)

# ===========================================================================
# Shared Pure-Python Helpers (used in both Host Mode and Blender Inspector)
# ===========================================================================


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def owner_for_script(name: str) -> str:
    base = Path(name).name
    return SCRIPT_OWNER_MAP.get(base, "@look")


def parse_provenance_doc(prov_md: Path) -> dict:
    """Parse look/PROVENANCE.md (and sibling provenance.json if present) into logged asset IDs."""
    logged_ids: Set[str] = set()
    excluded_ids: Set[str] = set()
    logged_lower: Set[str] = set()
    licenses_by_id: Dict[str, str] = {}
    in_excluded = False

    if prov_md.is_file():
        text = prov_md.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("## "):
                in_excluded = "excluded" in s.lower()
                continue
            if not s.startswith("|") or s.startswith("| ---"):
                continue
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not cells:
                continue
            first = cells[0]
            # Extract backticked IDs e.g. [`worn_asphalt`](...) or `fleet-v4`
            m_bt = re.findall(r"`([^`]+)`", first)
            for token in m_bt:
                tok_clean = token.strip()
                if not tok_clean:
                    continue
                if in_excluded:
                    excluded_ids.add(tok_clean.lower())
                else:
                    logged_ids.add(tok_clean)
                    logged_lower.add(tok_clean.lower())
                    if len(cells) >= 4:
                        licenses_by_id[tok_clean.lower()] = cells[3]

    # Also cross-read provenance.json for local_path / id mapping
    prov_json = prov_md.parent / "provenance.json"
    if prov_json.is_file():
        try:
            pj = json.loads(prov_json.read_text(encoding="utf-8"))
            for item in pj.get("pbr_textures") or []:
                aid = str(item.get("id") or "").strip()
                if aid:
                    logged_ids.add(aid)
                    logged_lower.add(aid.lower())
                    licenses_by_id.setdefault(aid.lower(), str(item.get("license") or ""))
            for item in pj.get("models_and_generators") or []:
                aid = str(item.get("id") or "").strip()
                if aid:
                    logged_ids.add(aid)
                    logged_lower.add(aid.lower())
                    licenses_by_id.setdefault(aid.lower(), str(item.get("license") or ""))
        except Exception:
            pass

    return {
        "provenance_md": str(prov_md),
        "logged_ids": sorted(logged_ids),
        "logged_lower": logged_lower,
        "excluded_lower": excluded_ids,
        "licenses_by_id": licenses_by_id,
    }


def classify_image_provenance(img_name: str, filepath: str, source_path: str) -> dict:
    """Map a Blender image (file/cached/packed) to its canonical provenance pack ID and category."""
    raw_path = source_path or filepath or ""
    if raw_path and not raw_path.startswith("//"):
        raw_path = os.path.normpath(raw_path)
    norm = raw_path.replace("\\", "/")
    norm_l = norm.lower()
    name_l = img_name.lower()

    # Check forbidden tokens first
    for tok in FORBIDDEN_PROVENANCE_TOKENS:
        if tok in norm_l or tok in name_l:
            return {
                "category": "forbidden",
                "pack_id": tok,
                "reason": f"Matched forbidden token '{tok}'",
                "path": raw_path,
            }

    # 1. Explicit external/cc0/polyhaven/<id>/...
    m = re.search(r"/external/cc0/polyhaven/([^/]+)/", norm, re.IGNORECASE)
    if m:
        return {"category": "pbr_polyhaven", "pack_id": m.group(1), "path": raw_path}

    # 2. Explicit external/cc0/ambientcg/<id>/...
    m = re.search(r"/external/cc0/ambientcg/([^/]+)/", norm, re.IGNORECASE)
    if m:
        return {"category": "pbr_ambientcg", "pack_id": m.group(1), "path": raw_path}

    # 3. Cached CPU-downscaled 2K copies in look/work/tex_cache_2k/
    fname = Path(norm).name if norm else img_name
    m = re.match(r"^ph_(.+?)_(diff|arm|rough|nor_gl|disp)_2k\.", fname, re.IGNORECASE)
    if m:
        return {"category": "pbr_polyhaven_2k_cache", "pack_id": m.group(1), "path": raw_path}
    m = re.match(r"^acg_([^_]+?)_(Color|Roughness|Metalness|AmbientOcclusion|NormalGL|Displacement|Opacity)_2k\.", fname, re.IGNORECASE)
    if m:
        return {"category": "pbr_ambientcg_2k_cache", "pack_id": m.group(1), "path": raw_path}

    # 4. Locally generated procedural textures under look/work/ (synthetic CA plates, non-logo awnings, etc.)
    if "/look/work/" in norm_l or fname.lower().startswith("ca_plate_synth_"):
        return {"category": "local_procedural", "pack_id": f"local_procedural:{fname}", "path": raw_path}

    # 5. External trees / vegetation / people packs
    if "/external/photoreal-trees/" in norm_l:
        return {"category": "model_pack", "pack_id": "photoreal-trees", "path": raw_path}
    if "/external/vegetation/ficus-microcarpa/" in norm_l:
        return {"category": "model_pack", "pack_id": "ficus-microcarpa-v1", "path": raw_path}
    if "/external/people/" in norm_l:
        return {"category": "model_pack", "pack_id": "rocketbox-avatars", "path": raw_path}
    if "/external/sign-art/" in norm_l:
        return {"category": "model_pack", "pack_id": "street-signs-v1-v2", "path": raw_path}

    # 6. Repo public/assets packs
    if "/public/assets/vehicles/fleet-v4/" in norm_l:
        return {"category": "model_pack", "pack_id": "fleet-v4", "path": raw_path}
    if "/public/assets/street-props/" in norm_l:
        return {"category": "model_pack", "pack_id": "street-props-v2-and-4k", "path": raw_path}
    if "/public/assets/street-signs/" in norm_l:
        return {"category": "model_pack", "pack_id": "street-signs-v1-v2", "path": raw_path}
    if "/public/assets/signal-poles/" in norm_l:
        return {"category": "model_pack", "pack_id": "signal-poles-v1", "path": raw_path}
    if "/public/assets/street-signals/" in norm_l:
        return {"category": "model_pack", "pack_id": "street-signals-v1", "path": raw_path}
    if "/public/assets/bicycles/" in norm_l:
        return {"category": "model_pack", "pack_id": "bicycles-commuter", "path": raw_path}

    # 7. Packed GLB images (from already-verified GLB packs loaded via asset_catalog)
    if not raw_path or raw_path.startswith("//textures/") or raw_path.startswith("//"):
        # Check packed image name for known PolyHaven/AmbientCG naming patterns just in case
        m_acg = re.match(r"^([A-Za-z]+\d+[A-Za-z]*)_\d+K-", img_name)
        if m_acg:
            return {"category": "pbr_ambientcg", "pack_id": m_acg.group(1), "path": raw_path}
        return {"category": "packed_glb_embedded", "pack_id": "packed_glb_embedded", "path": raw_path}

    return {"category": "unknown_external", "pack_id": fname or img_name, "path": raw_path}


def _point_in_poly_2d(px: float, py: float, poly: List[Tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-18) + xi):
            inside = not inside
        j = i
    return inside


def _dist_point_to_polyline_2d(px: float, py: float, pts: List[Tuple[float, float]]) -> float:
    if len(pts) < 2:
        if len(pts) == 1:
            return math.hypot(px - pts[0][0], py - pts[0][1])
        return 1e9
    best_sq = 1e18
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            dsq = (px - x0) ** 2 + (py - y0) ** 2
        else:
            t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
            dsq = (px - (x0 + t * dx)) ** 2 + (py - (y0 + t * dy)) ** 2
        if dsq < best_sq:
            best_sq = dsq
    return math.sqrt(best_sq)


def _min_dist_point_to_poly_edges_2d(px: float, py: float, poly: List[Tuple[float, float]]) -> float:
    n = len(poly)
    best_sq = 1e18
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            dsq = (px - x0) ** 2 + (py - y0) ** 2
        else:
            t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
            dsq = (px - (x0 + t * dx)) ** 2 + (py - (y0 + t * dy)) ** 2
        if dsq < best_sq:
            best_sq = dsq
    return math.sqrt(best_sq)


def _clip_convex_poly_halfplane(
    poly: List[Tuple[float, float]],
    ax: float, ay: float, bx: float, by: float,
) -> List[Tuple[float, float]]:
    """Sutherland-Hodgman clip against left side of directed edge (a -> b)."""
    if not poly:
        return []
    ex, ey = bx - ax, by - ay
    out: List[Tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        p0 = poly[i]
        p1 = poly[(i + 1) % n]
        c0 = ex * (p0[1] - ay) - ey * (p0[0] - ax)
        c1 = ex * (p1[1] - ay) - ey * (p1[0] - ax)
        in0 = c0 >= -1e-11
        in1 = c1 >= -1e-11
        if in0 and in1:
            out.append(p1)
        elif in0 and not in1:
            denom = c0 - c1
            t = c0 / denom if abs(denom) > 1e-15 else 0.0
            out.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
        elif not in0 and in1:
            denom = c0 - c1
            t = c0 / denom if abs(denom) > 1e-15 else 0.0
            out.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
            out.append(p1)
    return out


def _tri_tri_overlap_area_2d(
    t1: List[Tuple[float, float]],
    t2: List[Tuple[float, float]],
) -> float:
    """Exact 2D intersection area of two CCW triangles."""
    poly = list(t1)
    for i in range(3):
        a = t2[i]
        b = t2[(i + 1) % 3]
        poly = _clip_convex_poly_halfplane(poly, a[0], a[1], b[0], b[1])
        if len(poly) < 3:
            return 0.0
    return abs(_poly_signed_area(poly))


def _poly_signed_area(pts: List[Tuple[float, float]]) -> float:
    s = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def _clean_ccw_footprint(raw_pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if len(raw_pts) < 3:
        return []
    pts = [raw_pts[0]]
    for p in raw_pts[1:]:
        if math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) >= 1e-4:
            pts.append(p)
    while len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-4:
        pts.pop()
    if len(pts) < 3:
        return []
    if _poly_signed_area(pts) < 0.0:
        pts.reverse()
    return pts


# ===========================================================================
# MODE 2: Blender 5.3 CPU Reloaded-.blend Deep Inspector
# ===========================================================================


def _run_blender_inspect_mode(args: argparse.Namespace) -> int:
    import bpy
    from mathutils import Matrix, Vector
    from mathutils.bvhtree import BVHTree

    t0 = time.time()
    blend_path = Path(args.inspect_blend).resolve()
    exp_dir = Path(args.export_dir).resolve()
    prov_md = Path(args.provenance_md).resolve()
    scene_audit_path = Path(args.scene_audit).resolve() if args.scene_audit else None

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    meta = json.loads((exp_dir / "metadata.json").read_text()) if (exp_dir / "metadata.json").is_file() else {}
    cam_json = json.loads((exp_dir / "camera_path.json").read_text()) if (exp_dir / "camera_path.json").is_file() else {"frames": []}
    bldg_json = json.loads((exp_dir / "buildings.json").read_text()) if (exp_dir / "buildings.json").is_file() else {"buildings": []}
    props_json = json.loads((exp_dir / "props.json").read_text()) if (exp_dir / "props.json").is_file() else {"props": [], "parking_bays": []}
    contracts = json.loads((exp_dir / "audit_contracts.json").read_text()) if (exp_dir / "audit_contracts.json").is_file() else {}
    surf_legend = json.loads((exp_dir / "surface_legend.json").read_text()) if (exp_dir / "surface_legend.json").is_file() else {"surfaces": []}
    scene_audit = json.loads(scene_audit_path.read_text()) if (scene_audit_path and scene_audit_path.is_file()) else {}

    frames = cam_json.get("frames") or []
    eye_pts = [Vector(f["eye_xyz"]) for f in frames]
    foot_pts = [Vector(f["foot_xyz"]) for f in frames]
    walk_xy = [(float(f["eye_xyz"][0]), float(f["eye_xyz"][1])) for f in frames]

    col_street = bpy.data.collections.get("01_Street_Untouched")
    col_skirt = bpy.data.collections.get("02_Terrain_Skirt")
    col_bldgs = bpy.data.collections.get("03_Buildings_Stage2")
    col_props = bpy.data.collections.get("04_Props_Vehicles_Trees")

    def _col_all_objs(col: Optional[bpy.types.Collection]) -> List[bpy.types.Object]:
        if col is None:
            return []
        return list(col.all_objects)

    street_objs = [o for o in _col_all_objs(col_street) if o.type == "MESH" and o.data]
    skirt_objs = [o for o in _col_all_objs(col_skirt) if o.type == "MESH" and o.data]
    bldg_objs = [o for o in _col_all_objs(col_bldgs) if o.type == "MESH" and o.data]
    prop_top_objs = _col_all_objs(col_props)

    violations: List[dict] = []
    warnings: List[dict] = []

    def add_violation(code: str, owner: str, detail: str, extra: Optional[dict] = None):
        entry = {"code": code, "owner": owner, "detail": detail}
        if extra:
            entry["extra"] = extra
        violations.append(entry)

    def add_warning(code: str, owner: str, detail: str, extra: Optional[dict] = None):
        entry = {"code": code, "owner": owner, "detail": detail}
        if extra:
            entry["extra"] = extra
        warnings.append(entry)

    # Helper: build BVHTree from mesh objects
    def _build_bvh(objs: List[bpy.types.Object], name_substrs: Optional[Tuple[str, ...]] = None) -> Optional[BVHTree]:
        verts: List[Vector] = []
        polys: List[Tuple[int, ...]] = []
        for obj in objs:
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

    def _ray_down(bvh: Optional[BVHTree], x: float, y: float, z_top: float, dist: float = 12.0):
        if bvh is None:
            return None, None
        loc, nrm, _, _ = bvh.ray_cast(Vector((x, y, z_top)), Vector((0.0, 0.0, -1.0)), dist)
        if loc is not None and nrm is not None and nrm.z < 0.0:
            nrm = -nrm
        return loc, nrm

    def _collect_instance_meshes(inst_obj: bpy.types.Object) -> List[Tuple[bpy.types.Object, Matrix]]:
        """Return list of (mesh_obj, world_matrix) for an object or nested collection instance."""
        out: List[Tuple[bpy.types.Object, Matrix]] = []

        def rec(o: bpy.types.Object, parent_mw: Matrix):
            mw = parent_mw @ o.matrix_local if o is not inst_obj else o.matrix_world
            if o.type == "MESH" and o.data:
                out.append((o, mw))
            elif o.instance_type == "COLLECTION" and o.instance_collection is not None:
                col_inst = o.instance_collection
                off = Matrix.Translation(-col_inst.instance_offset)
                base_mw = mw @ off
                for child in col_inst.all_objects:
                    if child.type == "MESH" and child.data:
                        out.append((child, base_mw @ child.matrix_world))
                    elif child.instance_type == "COLLECTION" and child.instance_collection is not None:
                        rec(child, base_mw @ child.matrix_world)

        rec(inst_obj, Matrix.Identity(4))
        return out

    # Collect all instantiated collections & materials by bucket
    mat_to_buckets: Dict[str, Set[str]] = defaultdict(set)
    mat_to_objs: Dict[str, Set[str]] = defaultdict(set)
    active_proto_meshes: Dict[str, Tuple[bpy.types.Object, str]] = {}

    def _register_obj_materials(obj: bpy.types.Object, bucket: str, display_name: str):
        if obj.type != "MESH" or not obj.data:
            return
        for slot in obj.material_slots:
            if slot.material is not None:
                mat_to_buckets[slot.material.name].add(bucket)
                mat_to_objs[slot.material.name].add(display_name)
        for m in obj.data.materials:
            if m is not None:
                mat_to_buckets[m.name].add(bucket)
                mat_to_objs[m.name].add(display_name)

    for o in street_objs:
        _register_obj_materials(o, "street", o.name)
    for o in skirt_objs:
        _register_obj_materials(o, "skirt", o.name)
    for o in bldg_objs:
        _register_obj_materials(o, "buildings", o.name)
    for o in prop_top_objs:
        if o.type == "MESH" and o.data:
            _register_obj_materials(o, "props", o.name)
            active_proto_meshes[o.data.name] = (o, f"props:{o.name}")
        elif o.instance_type == "COLLECTION" and o.instance_collection is not None:
            for ch_o, _ in _collect_instance_meshes(o):
                _register_obj_materials(ch_o, "props", f"{o.name}/{ch_o.name}")
                active_proto_meshes[ch_o.data.name] = (ch_o, f"props_proto:{o.instance_collection.name}/{ch_o.name}")

    # -----------------------------------------------------------------------
    # CHECK 1: Unmatched Surface Tags & Street Material Integrity
    # -----------------------------------------------------------------------
    unmatched_tags = list(scene_audit.get("unmatched_surface_tags") or [])
    broken_street_mats: List[str] = []
    for o in street_objs:
        if len(o.material_slots) == 0:
            broken_street_mats.append(f"{o.name}:no_material_slots")
        for si, slot in enumerate(o.material_slots):
            m = slot.material
            if m is None:
                broken_street_mats.append(f"{o.name}:slot_{si}_null")
                continue
            if m.node_tree is None:
                broken_street_mats.append(f"{o.name}:{m.name}:no_nodes")
                continue
            out_n = next((n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL"), None)
            if out_n is None or not out_n.inputs["Surface"].is_linked:
                broken_street_mats.append(f"{o.name}:{m.name}:unlinked_surface")

    if (exp_dir / "trail_surfaces.json").is_file():
        if str(LOOK_SCRIPTS_DIR) not in sys.path:
            sys.path.insert(0, str(LOOK_SCRIPTS_DIR))
        from modules import trail_surfaces
        try:
            trail_surfaces.verify(exp_dir, street_objs + _col_all_objs(bpy.data.collections.get("06_Native_Halo")))
        except (KeyError, ValueError, IndexError) as exc:
            add_violation("trail_surface_material", "@look", str(exc))

    if unmatched_tags:
        add_violation("unmatched_surface_tags", "@look", f"Unmatched surface tags: {unmatched_tags}", {"tags": unmatched_tags})
    if broken_street_mats:
        add_violation("broken_street_materials", "@look", f"{len(broken_street_mats)} broken street material slots", {"samples": broken_street_mats[:10]})

    # -----------------------------------------------------------------------
    # CHECK 2: Strict Texture-Tier Audit (4K ONLY <= 2.05 m from eye, <= 2K elsewhere!)
    # -----------------------------------------------------------------------
    def _collect_node_tree_images(nt, seen_trees: Set[int]) -> Set[str]:
        found: Set[str] = set()
        if nt is None or id(nt) in seen_trees:
            return found
        seen_trees.add(id(nt))
        for n in nt.nodes:
            if n.type == "TEX_IMAGE" and n.image is not None:
                found.add(n.image.name)
            elif n.type == "GROUP" and getattr(n, "node_tree", None) is not None:
                found |= _collect_node_tree_images(n.node_tree, seen_trees)
        return found

    img_to_mats: Dict[str, Set[str]] = defaultdict(set)
    for mat in bpy.data.materials:
        if mat.node_tree is not None:
            for iname in _collect_node_tree_images(mat.node_tree, set()):
                img_to_mats[iname].add(mat.name)

    # Precompute exact minimum 3D Euclidean distance from each street object to ALL camera eye points
    street_obj_min_eye_dist: Dict[str, float] = {}
    street_mat_min_eye_dist: Dict[str, float] = {}
    eye_sample_pts = eye_pts  # full 1800-frame fidelity!
    for o in street_objs:
        mw = o.matrix_world
        inv_mw = mw.inverted()
        bb = [mw @ Vector(c) for c in o.bound_box]
        min_x, max_x = min(c.x for c in bb), max(c.x for c in bb)
        min_y, max_y = min(c.y for c in bb), max(c.y for c in bb)
        min_z, max_z = min(c.z for c in bb), max(c.z for c in bb)
        best_d = 1e9
        for ep in eye_sample_pts:
            # Fast AABB lower-bound prune
            dx = max(min_x - ep.x, 0.0, ep.x - max_x)
            dy = max(min_y - ep.y, 0.0, ep.y - max_y)
            dz = max(min_z - ep.z, 0.0, ep.z - max_z)
            lb = math.sqrt(dx * dx + dy * dy + dz * dz)
            if lb >= best_d:
                continue
            ok, loc, _, _ = o.closest_point_on_mesh(inv_mw @ ep)
            if ok:
                d = ((mw @ loc) - ep).length
                if d < best_d:
                    best_d = d
        street_obj_min_eye_dist[o.name] = round(best_d, 4)
        for slot in o.material_slots:
            if slot.material is not None:
                mn = slot.material.name
                prev = street_mat_min_eye_dist.get(mn, 1e9)
                if best_d < prev:
                    street_mat_min_eye_dist[mn] = round(best_d, 4)

    tex_4k_valid = []
    tex_2k_or_less = 0
    tex_violations = []
    broken_images = []
    ignore_builtin_imgs = {"Render Result", "Viewer Node"}

    for img in bpy.data.images:
        if img.name in ignore_builtin_imgs:
            continue
        w, h = int(img.size[0]), int(img.size[1])
        mx = max(w, h)
        using_mats = sorted(img_to_mats.get(img.name, set()))
        buckets: Set[str] = set()
        objs_sample: List[str] = []
        for mn in using_mats:
            buckets |= mat_to_buckets.get(mn, set())
            objs_sample.extend(sorted(mat_to_objs.get(mn, set()))[:3])
        active = len(buckets) > 0

        if w == 0 or h == 0:
            if active:
                broken_images.append({"name": img.name, "filepath": img.filepath, "mats": using_mats, "buckets": sorted(buckets)})
                owner = "@props" if "props" in buckets else ("@arch" if "buildings" in buckets else "@look")
                add_violation("broken_zero_size_image", owner, f"Active 0x0/missing image '{img.name}' used by {using_mats}", {"buckets": sorted(buckets)})
            continue

        if mx > 4096:
            owner = "@props" if "props" in buckets else ("@arch" if "buildings" in buckets else "@look")
            v = {"name": img.name, "size": [w, h], "buckets": sorted(buckets), "mats": using_mats, "reason": "exceeds_4096px"}
            tex_violations.append(v)
            add_violation("texture_exceeds_4k", owner, f"Image '{img.name}' is {w}x{h} (> 4096 px)", v)
            continue

        if mx > 2048:
            # Strict rule: 4K ONLY within <= 2.05 m of camera eye on untouched street surfaces; <= 2K everywhere else!
            non_street_buckets = sorted(b for b in buckets if b != "street")
            if non_street_buckets:
                owner = "@props" if "props" in non_street_buckets else ("@arch" if "buildings" in non_street_buckets else "@look")
                v = {
                    "name": img.name, "size": [w, h], "buckets": sorted(buckets),
                    "mats": using_mats, "objs": objs_sample[:6], "reason": "4k_on_non_street",
                }
                tex_violations.append(v)
                add_violation("texture_4k_on_non_street", owner, f"4K image '{img.name}' ({w}x{h}) referenced by non-street {non_street_buckets} via {using_mats}", v)
            elif "street" not in buckets:
                # Stray >2K image packed/loaded in blend (e.g. unpacked/unreferenced prop texture!)
                owner = "@props" if img.packed_file is not None else "@look"
                v = {"name": img.name, "size": [w, h], "packed": img.packed_file is not None, "filepath": img.filepath, "mats": using_mats, "reason": "stray_4k_image_in_blend"}
                tex_violations.append(v)
                add_violation("stray_4k_image_in_blend", owner, f"Stray >2K image '{img.name}' ({w}x{h}) loaded in .blend without near-eye street assignment", v)
            else:
                # Verify EVERY street material using this 4K image actually comes within <= 2.05 m of the camera eye!
                street_mats_using = [mn for mn in using_mats if "street" in mat_to_buckets.get(mn, set())]
                far_mats = []
                min_d_overall = 1e9
                for mn in street_mats_using:
                    d_m = street_mat_min_eye_dist.get(mn, 1e9)
                    if d_m < min_d_overall:
                        min_d_overall = d_m
                    if d_m > 2.05:
                        far_mats.append({"mat": mn, "min_eye_dist_m": d_m})
                if far_mats:
                    v = {"name": img.name, "size": [w, h], "far_mats": far_mats, "reason": "4k_beyond_2m_from_camera"}
                    tex_violations.append(v)
                    add_violation("texture_4k_beyond_2m", "@look", f"4K image '{img.name}' ({w}x{h}) used on street material >2.05m from camera: {far_mats}", v)
                else:
                    tex_4k_valid.append({"name": img.name, "size": [w, h], "mats": street_mats_using, "min_eye_dist_m": round(min_d_overall, 3)})
        else:
            tex_2k_or_less += 1

    # -----------------------------------------------------------------------
    # CHECK 3: Zero Missing UV0 Meshes & Zero Non-Finite Vertices
    # -----------------------------------------------------------------------
    missing_uv0: List[dict] = []
    procedural_no_uv0_info: List[dict] = []
    nonfinite_meshes: List[dict] = []

    def _mat_uses_uv_or_image(mat: Optional[bpy.types.Material], seen: Optional[Set[int]] = None) -> bool:
        if mat is None or mat.node_tree is None:
            return False
        if seen is None:
            seen = set()

        def _scan_nt(nt) -> bool:
            if nt is None or id(nt) in seen:
                return False
            seen.add(id(nt))
            for n in nt.nodes:
                if n.type in ("TEX_IMAGE", "UVMAP"):
                    return True
                if n.type == "TEX_COORD" and n.outputs.get("UV") and n.outputs["UV"].is_linked:
                    return True
                if n.type == "GROUP" and getattr(n, "node_tree", None) is not None:
                    if _scan_nt(n.node_tree):
                        return True
            return False

        return _scan_nt(mat.node_tree)

    def _obj_requires_uv0(obj: bpy.types.Object, bucket: str, label: str) -> bool:
        # Street meshes & Stage 2 architectural buildings MUST unconditionally carry UV0.
        if bucket in ("street", "buildings"):
            return True
        # Distant SF buildings & Stage 1 terrain skirt MUST carry UV0; procedural world-pos Distant_SF_Terrain is checked by material.
        if bucket == "skirt" and obj.name != "Distant_SF_Terrain":
            return True
        # Any mesh whose material uses TEX_IMAGE, UVMap, or TexCoord.UV MUST carry UV0!
        for slot in obj.material_slots:
            if _mat_uses_uv_or_image(slot.material):
                return True
        for m in (obj.data.materials if obj.data else []):
            if _mat_uses_uv_or_image(m):
                return True
        # Stage 2 authored non-GLB procedural meshes (wires, tree wells, planters, weeds, decals) MUST carry UV0.
        if bucket == "props" and not label.startswith("props_proto:proto_car_"):
            return True
        return False

    def _audit_mesh_uv_and_verts(obj: bpy.types.Object, bucket: str, label: str):
        m = obj.data
        if m is None or len(m.polygons) == 0:
            # Geometry Nodes trees may have 0 base polygons and emit geometry via modifier — inspect evaluated mesh!
            if len(obj.modifiers) > 0:
                o_eval = obj.evaluated_get(depsgraph)
                me = o_eval.to_mesh()
                try:
                    if me is not None and len(me.polygons) > 0:
                        has_uv = (len(me.uv_layers) > 0) or ("UVMap" in me.attributes) or any(a.name.lower().startswith("uv") for a in me.attributes)
                        if not has_uv:
                            missing_uv0.append({"bucket": bucket, "object": label, "polys": len(me.polygons), "evaluated": True})
                finally:
                    o_eval.to_mesh_clear()
            return

        has_uv = len(m.uv_layers) > 0
        if not has_uv:
            # Also check if a Geometry Nodes modifier provides UVMap attribute on evaluated output
            if len(obj.modifiers) > 0:
                o_eval = obj.evaluated_get(depsgraph)
                me = o_eval.to_mesh()
                try:
                    if me is not None and ((len(me.uv_layers) > 0) or ("UVMap" in me.attributes)):
                        has_uv = True
                finally:
                    o_eval.to_mesh_clear()
        if not has_uv:
            if _obj_requires_uv0(obj, bucket, label):
                missing_uv0.append({"bucket": bucket, "object": label, "polys": len(m.polygons)})
            else:
                procedural_no_uv0_info.append({"bucket": bucket, "object": label, "polys": len(m.polygons)})

        # Sample/check vertex finiteness
        for v in m.vertices:
            if not (math.isfinite(v.co.x) and math.isfinite(v.co.y) and math.isfinite(v.co.z)):
                nonfinite_meshes.append({"bucket": bucket, "object": label})
                break

    for o in street_objs:
        _audit_mesh_uv_and_verts(o, "street", o.name)
    for o in skirt_objs:
        _audit_mesh_uv_and_verts(o, "skirt", o.name)
    for o in bldg_objs:
        _audit_mesh_uv_and_verts(o, "buildings", o.name)
    for _, (po, lbl) in active_proto_meshes.items():
        _audit_mesh_uv_and_verts(po, "props", lbl)

    if missing_uv0:
        by_b = defaultdict(list)
        for item in missing_uv0:
            by_b[item["bucket"]].append(item["object"])
        for bkt, objs_l in by_b.items():
            owner = "@arch" if bkt == "buildings" else ("@props" if bkt == "props" else "@look")
            add_violation("missing_uv0_meshes", owner, f"{len(objs_l)} mesh(es) in '{bkt}' lack UV0: {objs_l[:8]}", {"objects": objs_l[:20]})
    if nonfinite_meshes:
        add_violation("nonfinite_mesh_vertices", "@arch", f"Non-finite vertices detected in {nonfinite_meshes[:6]}", {"meshes": nonfinite_meshes[:10]})

    # -----------------------------------------------------------------------
    # CHECK 3B (Round 2): Distant_SF_Terrain Smooth-Shaded Check (prevents faceted origami hills!)
    # -----------------------------------------------------------------------
    dist_terrain_obj = bpy.data.objects.get("Distant_SF_Terrain")
    dist_terrain_flat_polys = 0
    if dist_terrain_obj is not None and dist_terrain_obj.type == "MESH" and dist_terrain_obj.data:
        for p in dist_terrain_obj.data.polygons:
            if not p.use_smooth:
                dist_terrain_flat_polys += 1
        if dist_terrain_flat_polys > 0:
            add_warning(
                "distant_terrain_flat_shaded",
                "@look",
                f"Distant_SF_Terrain has {dist_terrain_flat_polys}/{len(dist_terrain_obj.data.polygons)} flat-shaded polygons (should be smooth-shaded!)",
            )

    # -----------------------------------------------------------------------
    # Build Stage 1 classified BVHs for downstream geometric audits
    # -----------------------------------------------------------------------
    all_street_bvh = _build_bvh(street_objs)
    road_bvh = _build_bvh(street_objs, ("asphalt", "junction_pad", "gutter", "parking_lot", "driveway_apron"))
    sidewalk_bvh = _build_bvh(street_objs, ("sidewalk", "plaza"))
    red_curb_bvh = _build_bvh(street_objs, ("curb_top_red", "curb_face_red"))
    driveway_bvh = _build_bvh(street_objs, ("driveway_apron",))
    crosswalk_bvh = _build_bvh(street_objs, ("marking_crosswalk",))
    ramp_bvh = _build_bvh(street_objs, ("curb_ramp",))
    parking_lot_bvh = _build_bvh(street_objs, ("parking_lot",))
    rail_bvh = _build_bvh(street_objs, ("street_rail", "mat_rail"))

    # Gate N2: verify mat_rail PBR shader when SurfaceTag::Rail is present in street.glb
    rail_objs = [
        o for o in street_objs
        if (
            ("handrail" not in o.name.lower() and (o.name.lower() == "street_rail" or o.name.lower().endswith("_rail")))
            or any((s.material and s.material.name.split(".")[0].lower() == "mat_rail") for s in o.material_slots)
        )
    ]
    rail_shader_ok = True
    if rail_objs:
        for ro in rail_objs:
            has_pbr_rail = False
            for s in ro.material_slots:
                m = s.material
                if m and m.node_tree:
                    bsdfs = [n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]
                    if bsdfs:
                        has_pbr_rail = True
            if not has_pbr_rail:
                rail_shader_ok = False
                add_violation("rail_material_invalid", "@look", f"Gate N2: Rail object '{ro.name}' lacks calibrated Cycles PBR mat_rail shader!")

    # -----------------------------------------------------------------------
    # CHECK 4: Zero Hollow Curved Walls (independent raycast verification!)
    # -----------------------------------------------------------------------
    raw_buildings = bldg_json.get("buildings") or []
    bldg_obj_by_id: Dict[str, bpy.types.Object] = {}
    for bo in bldg_objs:
        if bo.name.startswith("bldg_s2_"):
            bldg_obj_by_id[bo.name[len("bldg_s2_"):]] = bo

    curved_segments_checked = 0
    hollow_curved_hits: List[dict] = []
    inverted_curved_hits: List[dict] = []
    missing_buildings: List[str] = []

    for idx, b in enumerate(raw_buildings):
        bid = str(b.get("id", idx))
        raw_fp = b.get("footprint_xy") or []
        fp = _clean_ccw_footprint([(float(p[0]), float(p[1])) for p in raw_fp])
        if len(fp) < 3:
            continue
        bo = bldg_obj_by_id.get(bid)
        if bo is None or len(bo.data.polygons) == 0:
            missing_buildings.append(bid)
            continue

        base_z = float(b.get("base_z_m", 0.0))
        height_m = max(3.4, float(b.get("height_m") or 9.5))
        top_z = base_z + height_m
        n = len(fp)

        # Find curved-run edges (consecutive short segments < 2.2 m with gentle turn < 55 deg)
        seg_lens = [math.hypot(fp[(i + 1) % n][0] - fp[i][0], fp[(i + 1) % n][1] - fp[i][1]) for i in range(n)]
        dirs = []
        for i in range(n):
            p0, p1 = fp[i], fp[(i + 1) % n]
            l = max(seg_lens[i], 1e-9)
            dirs.append(((p1[0] - p0[0]) / l, (p1[1] - p0[1]) / l))

        curved_eis = []
        for i in range(n):
            if seg_lens[i] >= 2.2 or seg_lens[i] < 0.08:
                continue
            prev_i = (i - 1) % n
            next_i = (i + 1) % n
            d_prev = dirs[prev_i][0] * dirs[i][0] + dirs[prev_i][1] * dirs[i][1]
            d_next = dirs[i][0] * dirs[next_i][0] + dirs[i][1] * dirs[next_i][1]
            if (seg_lens[prev_i] < 2.2 and d_prev > 0.57) or (seg_lens[next_i] < 2.2 and d_next > 0.57):
                curved_eis.append(i)

        if not curved_eis:
            continue

        b_bvh = _build_bvh([bo])
        if b_bvh is None:
            hollow_curved_hits.append({"building_id": bid, "reason": "empty_bvh"})
            continue

        # Stride long dense curves slightly if > 60 segments while always checking >= 40 probes
        step = max(1, len(curved_eis) // 50)
        for ei in curved_eis[::step]:
            p0 = fp[ei]
            p1 = fp[(ei + 1) % n]
            mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
            tx, ty = dirs[ei]
            # CCW polygon -> outward normal is (ty, -tx)
            out_n = Vector((ty, -tx, 0.0))
            in_dir = -out_n

            # Sample ground Z just outside wall so we only probe exposed wall height above terrain!
            g_loc, _ = _ray_down(all_street_bvh, mx + out_n.x * 0.4, my + out_n.y * 0.4, top_z + 10.0, dist=80.0)
            z_lo = max(base_z, float(g_loc.z) + 0.35) if g_loc is not None else (base_z + 0.5)
            z_hi = top_z - 0.35
            if z_hi <= z_lo + 0.6:
                continue

            curved_segments_checked += 1
            for frac in (0.35, 0.58, 0.78):
                pz = z_lo + (z_hi - z_lo) * frac
                origin = Vector((mx + out_n.x * 0.28, my + out_n.y * 0.28, pz))
                hit_loc, hit_nrm, _, hit_dist = b_bvh.ray_cast(origin, in_dir, 4.5)
                if hit_loc is None:
                    hollow_curved_hits.append({
                        "building_id": bid, "edge_idx": ei,
                        "pos_xyz": [round(mx, 2), round(my, 2), round(pz, 2)],
                        "reason": "ray_missed_wall_into_void",
                    })
                    break
                if hit_dist > 0.85 and hit_nrm is not None and hit_nrm.dot(in_dir) > 0.25:
                    hollow_curved_hits.append({
                        "building_id": bid, "edge_idx": ei,
                        "pos_xyz": [round(mx, 2), round(my, 2), round(pz, 2)],
                        "hit_dist_m": round(hit_dist, 3),
                        "reason": "hit_opposite_interior_backface",
                    })
                    break
                if hit_dist < 0.36 and hit_nrm is not None and hit_nrm.dot(out_n) < -0.55:
                    inverted_curved_hits.append({
                        "building_id": bid, "edge_idx": ei,
                        "pos_xyz": [round(mx, 2), round(my, 2), round(pz, 2)],
                        "normal_dot_out": round(hit_nrm.dot(out_n), 3),
                    })
                    break

    if missing_buildings:
        add_violation("missing_buildings", "@arch", f"{len(missing_buildings)} buildings from buildings.json were not built: {missing_buildings[:8]}")
    if hollow_curved_hits:
        add_violation("hollow_curved_walls", "@arch", f"{len(hollow_curved_hits)} hollow/missing curved wall segments detected!", {"samples": hollow_curved_hits[:10]})
    if inverted_curved_hits:
        add_violation("inverted_curved_wall_normals", "@arch", f"{len(inverted_curved_hits)} inverted outward normals on curved walls!", {"samples": inverted_curved_hits[:10]})

    # -----------------------------------------------------------------------
    # CHECK 4B (Gate N1): Zero Duplicated or Conflicting Buildings (<= 1 cm / <= 0.01 m^2)
    # Checks BOTH Stage 1 footprints AND Stage 2 extruded building meshes (bay windows/storefronts/stoops)!
    # -----------------------------------------------------------------------
    from mathutils.geometry import tessellate_polygon

    bldg_n1_records: List[dict] = []
    for idx, b in enumerate(raw_buildings):
        bid = str(b.get("id", idx))
        fp = _clean_ccw_footprint([(float(p[0]), float(p[1])) for p in (b.get("footprint_xy") or [])])
        if len(fp) < 3:
            continue
        xs = [p[0] for p in fp]
        ys = [p[1] for p in fp]
        base_z = float(b.get("base_z_m", 0.0))
        top_z = base_z + max(3.4, float(b.get("height_m") or 9.5))
        # Tessellate concave-safe 2D triangles for exact intersection area
        tris_2d: List[Tuple[List[Tuple[float, float]], Tuple[float, float, float, float]]] = []
        try:
            raw_tris = tessellate_polygon([[Vector((p[0], p[1], 0.0)) for p in fp]])
            for i0, i1, i2 in raw_tris:
                tp = [fp[i0], fp[i1], fp[i2]]
                sa = _poly_signed_area(tp)
                if abs(sa) < 1e-8:
                    continue
                if sa < 0.0:
                    tp.reverse()
                cx_t = (tp[0][0] + tp[1][0] + tp[2][0]) / 3.0
                cy_t = (tp[0][1] + tp[1][1] + tp[2][1]) / 3.0
                if not _point_in_poly_2d(cx_t, cy_t, fp):
                    continue
                tb = (min(p[0] for p in tp), min(p[1] for p in tp), max(p[0] for p in tp), max(p[1] for p in tp))
                tris_2d.append((tp, tb))
        except Exception:
            pass
        bo = bldg_obj_by_id.get(bid)
        b_aabb_3d = None
        if bo is not None and bo.data and len(bo.data.vertices) > 0:
            bbw = [bo.matrix_world @ Vector(c) for c in bo.bound_box]
            b_aabb_3d = (
                min(p.x for p in bbw), min(p.y for p in bbw), min(p.z for p in bbw),
                max(p.x for p in bbw), max(p.y for p in bbw), max(p.z for p in bbw),
            )
        bldg_n1_records.append({
            "id": bid, "fp": fp, "aabb2": (min(xs), min(ys), max(xs), max(ys)),
            "base_z": base_z, "top_z": top_z, "tris_2d": tris_2d,
            "obj": bo, "aabb3": b_aabb_3d,
        })

    n1_footprint_overlaps: List[dict] = []
    n1_stage2_extrusion_conflicts: List[dict] = []
    fp_overlap_pairs: Set[Tuple[str, str]] = set()

    for i in range(len(bldg_n1_records)):
        ri = bldg_n1_records[i]
        ax0, ay0, ax1, ay1 = ri["aabb2"]
        for j in range(i + 1, len(bldg_n1_records)):
            rj = bldg_n1_records[j]
            bx0, by0, bx1, by1 = rj["aabb2"]
            # Exact 2D footprint overlap check (if 2D AABBs overlap by > 0.005 m)
            if ax1 > bx0 + 0.005 and bx1 > ax0 + 0.005 and ay1 > by0 + 0.005 and by1 > ay0 + 0.005:
                ov_area = 0.0
                for t1, tb1 in ri["tris_2d"]:
                    if tb1[2] <= bx0 + 1e-4 or tb1[0] >= bx1 - 1e-4 or tb1[3] <= by0 + 1e-4 or tb1[1] >= by1 - 1e-4:
                        continue
                    for t2, tb2 in rj["tris_2d"]:
                        if tb1[2] <= tb2[0] + 1e-4 or tb2[2] <= tb1[0] + 1e-4 or tb1[3] <= tb2[1] + 1e-4 or tb2[3] <= tb1[1] + 1e-4:
                            continue
                        ov_area += _tri_tri_overlap_area_2d(t1, t2)
                if ov_area > 0.01:
                    fp_overlap_pairs.add((ri["id"], rj["id"]))
                    fp_overlap_pairs.add((rj["id"], ri["id"]))
                    n1_footprint_overlaps.append({
                        "bldg_a": ri["id"], "bldg_b": rj["id"],
                        "overlap_area_m2": round(ov_area, 4),
                    })

    # Stage 2 extruded mesh penetration check (bay windows / awnings / stoops / storefronts punching > 1.5 cm into neighbor!)
    for i in range(len(bldg_n1_records)):
        ri = bldg_n1_records[i]
        oi = ri["obj"]
        a3i = ri["aabb3"]
        if oi is None or a3i is None:
            continue
        mw_i = oi.matrix_world
        for j in range(len(bldg_n1_records)):
            if i == j:
                continue
            rj = bldg_n1_records[j]
            if (ri["id"], rj["id"]) in fp_overlap_pairs:
                continue  # already flagged as Stage 1 footprint overlap
            bx0, by0, bx1, by1 = rj["aabb2"]
            # Quick 3D AABB reject
            if a3i[3] <= bx0 + 0.015 or a3i[0] >= bx1 - 0.015 or a3i[4] <= by0 + 0.015 or a3i[1] >= by1 - 0.015:
                continue
            if a3i[5] <= rj["base_z"] + 0.05 or a3i[2] >= rj["top_z"] - 0.05:
                continue
            max_pen = 0.0
            pen_pt = None
            z_lo_j = rj["base_z"] + 0.05
            z_hi_j = rj["top_z"] - 0.05
            for v in oi.data.vertices:
                wp = mw_i @ v.co
                if wp.x <= bx0 + 0.015 or wp.x >= bx1 - 0.015 or wp.y <= by0 + 0.015 or wp.y >= by1 - 0.015:
                    continue
                if wp.z <= z_lo_j or wp.z >= z_hi_j:
                    continue
                if _point_in_poly_2d(wp.x, wp.y, rj["fp"]):
                    d_edge = _min_dist_point_to_poly_edges_2d(wp.x, wp.y, rj["fp"])
                    if d_edge > max_pen:
                        max_pen = d_edge
                        pen_pt = [round(wp.x, 2), round(wp.y, 2), round(wp.z, 2)]
            if max_pen > 0.015:
                # Compare against raw Stage 1 footprint penetration so Stage 1 overlaps are never misattributed to @arch!
                raw_fp_pen = 0.0
                for fx, fy in ri["fp"]:
                    if _point_in_poly_2d(fx, fy, rj["fp"]):
                        raw_fp_pen = max(raw_fp_pen, _min_dist_point_to_poly_edges_2d(fx, fy, rj["fp"]))
                if max_pen > raw_fp_pen + 0.005:
                    n1_stage2_extrusion_conflicts.append({
                        "extruding_bldg": ri["id"], "intruded_neighbor": rj["id"],
                        "max_penetration_m": round(max_pen, 4),
                        "raw_fp_penetration_m": round(raw_fp_pen, 4),
                        "sample_xyz": pen_pt,
                    })
                elif raw_fp_pen > 0.010 and (ri["id"], rj["id"]) not in fp_overlap_pairs:
                    fp_overlap_pairs.add((ri["id"], rj["id"]))
                    fp_overlap_pairs.add((rj["id"], ri["id"]))
                    n1_footprint_overlaps.append({
                        "bldg_a": ri["id"], "bldg_b": rj["id"],
                        "overlap_area_m2": 0.0,
                        "max_vertex_penetration_m": round(raw_fp_pen, 4),
                    })

    if n1_footprint_overlaps:
        add_violation(
            "gate_n1_building_footprint_overlap",
            "@builder",
            f"Gate N1: {len(n1_footprint_overlaps)} overlapping building footprint pair(s) (> 0.01 m^2) in buildings.json!",
            {"samples": n1_footprint_overlaps[:10]},
        )
    if n1_stage2_extrusion_conflicts:
        add_violation(
            "gate_n1_stage2_building_extrusion_conflict",
            "@arch",
            f"Gate N1: {len(n1_stage2_extrusion_conflicts)} Stage 2 building extrusion(s) penetrate > 1.5 cm into a neighbor building!",
            {"samples": n1_stage2_extrusion_conflicts[:10]},
        )

    # -----------------------------------------------------------------------
    # CHECK 5 & 6: Zero Floating Wheels & Zero Cars on Red Curbs / Driveways
    # -----------------------------------------------------------------------
    def _is_vehicle_obj(o: bpy.types.Object) -> bool:
        nl = o.name.lower()
        if nl.startswith(("car_", "veh_", "vehicle_")):
            return True
        if o.instance_type == "COLLECTION" and o.instance_collection is not None:
            cn = o.instance_collection.name.lower()
            if "car_" in cn or "fleet" in cn or "vehicle" in cn:
                return True
        return False

    car_objs = [o for o in prop_top_objs if _is_vehicle_obj(o)]
    driveway_polys = [
        [(float(p[0]), float(p[1])) for p in (d.get("apron_polygon_xy") or [])]
        for d in (contracts.get("driveways") or [])
        if len(d.get("apron_polygon_xy") or []) >= 3
    ]
    red_curb_lines = [
        [(float(p[0]), float(p[1])) for p in (rc.get("points_xy") or [])]
        for rc in (contracts.get("red_curbs") or [])
        if len(rc.get("points_xy") or []) >= 2
    ]

    floating_wheel_violations: List[dict] = []
    buried_wheel_violations: List[dict] = []
    car_zone_violations: List[dict] = []
    car_lod_warnings: List[dict] = []
    forbidden_cars: List[dict] = []
    max_wheel_float_seen = -999.0
    total_wheels_checked = 0
    cars_lod0_near = 0
    cars_lod1_near = 0

    def _min_walk_dist_xy(px: float, py: float) -> float:
        if not walk_xy:
            return 999.0
        return min(math.hypot(px - wx, py - wy) for wx, wy in walk_xy[::3])

    for co in car_objs:
        cn_l = (co.name + " " + (co.instance_collection.name if co.instance_collection else "")).lower()
        for bad_tok in ("arcline", "ginkgo", "sports-coupe", "sportscoupe"):
            if bad_tok in cn_l:
                forbidden_cars.append({"car": co.name, "token": bad_tok})

        meshes_with_mw = _collect_instance_meshes(co)
        if not meshes_with_mw:
            continue

        # Check LOD near walk path
        d_walk = _min_walk_dist_xy(co.location.x, co.location.y)
        is_lod0 = ("lod0" in cn_l)
        is_lod1 = ("lod1" in cn_l)
        if d_walk <= 19.5:
            if is_lod0:
                cars_lod0_near += 1
            elif is_lod1:
                cars_lod1_near += 1
                car_lod_warnings.append({"car": co.name, "d_walk_m": round(d_walk, 2), "proto": co.instance_collection.name if co.instance_collection else ""})

        # Wheel grounding audit (strictly road-contacting tires, NEVER steering wheel / brake calipers / lug bolts!)
        tire_meshes = [
            (m_o, mw) for (m_o, mw) in meshes_with_mw
            if ("tyre" in m_o.name.lower() or "tire" in m_o.name.lower())
            and "steering" not in m_o.name.lower()
            and "spare" not in m_o.name.lower()
        ]
        if tire_meshes:
            wheel_meshes = tire_meshes
        else:
            excl_wheel_parts = ("steering", "spare", "caliper", "disc", "rotor", "lug", "bolt", "spoke", "hub", "lip", "rim", "cap", "well", "arch")
            wheel_meshes = [
                (m_o, mw) for (m_o, mw) in meshes_with_mw
                if "wheel" in m_o.name.lower()
                and not any(ex in m_o.name.lower() for ex in excl_wheel_parts)
            ]

        # License plate sanity: strictly PlateFront / PlateRear face meshes (NOT PlateFront_Frame / PlateRear_Lamps!)
        for m_o, _ in meshes_with_mw:
            base_nm = m_o.name.lower().split(".")[0]
            if base_nm in ("platefront", "platerear", "licenseplate", "license_plate"):
                has_tex_plate = any(_mat_uses_uv_or_image(s.material) for s in m_o.material_slots)
                if not has_tex_plate:
                    add_violation("blank_license_plate", "@vehicles", f"Vehicle '{co.name}' plate '{m_o.name}' lacks textured synthetic CA plate material!")
                    break
        car_min_z = 1e9
        car_pts_local_min = Vector((1e9, 1e9, 1e9))
        car_pts_local_max = Vector((-1e9, -1e9, -1e9))
        inv_car_mw = co.matrix_world.inverted()

        for m_o, mw in meshes_with_mw:
            rel_m = inv_car_mw @ mw
            for c_pt in m_o.bound_box:
                lp = rel_m @ Vector(c_pt)
                car_pts_local_min.x = min(car_pts_local_min.x, lp.x)
                car_pts_local_min.y = min(car_pts_local_min.y, lp.y)
                car_pts_local_min.z = min(car_pts_local_min.z, lp.z)
                car_pts_local_max.x = max(car_pts_local_max.x, lp.x)
                car_pts_local_max.y = max(car_pts_local_max.y, lp.y)
                car_pts_local_max.z = max(car_pts_local_max.z, lp.z)
                wp = mw @ Vector(c_pt)
                if wp.z < car_min_z:
                    car_min_z = wp.z

        if wheel_meshes:
            for wm_o, mw in wheel_meshes:
                # Transform wheel vertices to find exact lowest tread point & wheel horizontal center
                xs, ys, zs = [], [], []
                for v in wm_o.data.vertices:
                    wp = mw @ v.co
                    xs.append(wp.x)
                    ys.append(wp.y)
                    zs.append(wp.z)
                if not zs:
                    continue
                wx = 0.5 * (min(xs) + max(xs))
                wy = 0.5 * (min(ys) + max(ys))
                w_min_z = min(zs)
                total_wheels_checked += 1

                hit_loc, _ = _ray_down(road_bvh, wx, wy, w_min_z + 0.45, dist=1.8)
                if hit_loc is None:
                    hit_loc, _ = _ray_down(all_street_bvh, wx, wy, w_min_z + 0.45, dist=1.8)
                if hit_loc is None:
                    floating_wheel_violations.append({
                        "car": co.name, "wheel": wm_o.name,
                        "pos_xyz": [round(wx, 2), round(wy, 2), round(w_min_z, 3)],
                        "reason": "no_road_surface_under_wheel",
                    })
                    continue
                gap_m = w_min_z - float(hit_loc.z)
                if gap_m > max_wheel_float_seen:
                    max_wheel_float_seen = gap_m
                if gap_m > 0.025:
                    floating_wheel_violations.append({
                        "car": co.name, "wheel": wm_o.name,
                        "pos_xyz": [round(wx, 2), round(wy, 2), round(w_min_z, 3)],
                        "float_m": round(gap_m, 4),
                    })
                elif gap_m < -0.18:
                    buried_wheel_violations.append({
                        "car": co.name, "wheel": wm_o.name,
                        "pos_xyz": [round(wx, 2), round(wy, 2), round(w_min_z, 3)],
                        "buried_m": round(gap_m, 4),
                    })

        # Car forbidden zone check (red curb, driveway, crosswalk, ramp, sidewalk)
        # Build tight 9-point footprint (center + 4 corners inset 5 cm + 4 edge midpoints)
        lx0, lx1 = car_pts_local_min.x + 0.05, car_pts_local_max.x - 0.05
        ly0, ly1 = car_pts_local_min.y + 0.05, car_pts_local_max.y - 0.05
        lxc, lyc = 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1)
        lz_ref = car_pts_local_min.z + 0.25
        fp_local = [
            Vector((lxc, lyc, lz_ref)),
            Vector((lx0, ly0, lz_ref)), Vector((lx1, ly0, lz_ref)),
            Vector((lx1, ly1, lz_ref)), Vector((lx0, ly1, lz_ref)),
            Vector((lxc, ly0, lz_ref)), Vector((lxc, ly1, lz_ref)),
            Vector((lx0, lyc, lz_ref)), Vector((lx1, lyc, lz_ref)),
        ]
        fp_world = [co.matrix_world @ p for p in fp_local]
        c_world = fp_world[0]

        # Is this an off-street parking lot car?
        in_lot = False
        if parking_lot_bvh is not None:
            hl, _ = _ray_down(parking_lot_bvh, c_world.x, c_world.y, c_world.z + 1.0, dist=2.5)
            if hl is not None:
                in_lot = True

        # Check driveways (contracts polygon OR driveway_bvh)
        hit_driveway = False
        for wp in fp_world:
            if any(_point_in_poly_2d(wp.x, wp.y, dpoly) for dpoly in driveway_polys):
                hit_driveway = True
                break
            if driveway_bvh is not None:
                loc_d, _, _, _ = driveway_bvh.find_nearest(wp, 1.2)
                if loc_d is not None and math.hypot(loc_d.x - wp.x, loc_d.y - wp.y) < 0.28 and abs(loc_d.z - wp.z) < 1.2:
                    hit_driveway = True
                    break
        if hit_driveway:
            car_zone_violations.append({"car": co.name, "zone": "driveway", "pos_xy": [round(c_world.x, 2), round(c_world.y, 2)]})

        # Check red curbs (only for on-street cars; car parked beside red curb has side within < 0.90 m of red curb)
        if not in_lot:
            hit_red = False
            best_red_d = 999.0
            for wp in fp_world:
                if red_curb_bvh is not None:
                    loc_r, _, _, _ = red_curb_bvh.find_nearest(wp, 1.5)
                    if loc_r is not None and abs(loc_r.z - wp.z) < 1.2:
                        d_r = math.hypot(loc_r.x - wp.x, loc_r.y - wp.y)
                        if d_r < best_red_d:
                            best_red_d = d_r
                        if d_r < 0.85:
                            hit_red = True
                            break
                for rline in red_curb_lines:
                    d_r2 = _dist_point_to_polyline_2d(wp.x, wp.y, rline)
                    if d_r2 < best_red_d:
                        best_red_d = d_r2
                    if d_r2 < 0.85:
                        hit_red = True
                        break
                if hit_red:
                    break
            if hit_red:
                car_zone_violations.append({
                    "car": co.name, "zone": "red_curb",
                    "pos_xy": [round(c_world.x, 2), round(c_world.y, 2)],
                    "dist_m": round(best_red_d, 3),
                })

        # Check crosswalk, curb ramp & Gate N2 surface rail tracks
        for wp in fp_world:
            if crosswalk_bvh is not None:
                loc_cw, _, _, _ = crosswalk_bvh.find_nearest(wp, 1.2)
                if loc_cw is not None and math.hypot(loc_cw.x - wp.x, loc_cw.y - wp.y) < 0.20 and abs(loc_cw.z - wp.z) < 1.0:
                    car_zone_violations.append({"car": co.name, "zone": "crosswalk", "pos_xy": [round(c_world.x, 2), round(c_world.y, 2)]})
                    break
            if ramp_bvh is not None:
                loc_rp, _, _, _ = ramp_bvh.find_nearest(wp, 1.2)
                if loc_rp is not None and math.hypot(loc_rp.x - wp.x, loc_rp.y - wp.y) < 0.30 and abs(loc_rp.z - wp.z) < 1.0:
                    car_zone_violations.append({"car": co.name, "zone": "curb_ramp", "pos_xy": [round(c_world.x, 2), round(c_world.y, 2)]})
                    break
            if rail_bvh is not None:
                loc_rl, _, _, _ = rail_bvh.find_nearest(wp, 1.2)
                if loc_rl is not None and math.hypot(loc_rl.x - wp.x, loc_rl.y - wp.y) < 0.25 and abs(loc_rl.z - wp.z) < 1.0:
                    car_zone_violations.append({"car": co.name, "zone": "surface_rail_track", "pos_xy": [round(c_world.x, 2), round(c_world.y, 2)]})
                    break

    if forbidden_cars:
        add_violation("forbidden_vehicle_asset", "@vehicles", f"Excluded workshop vehicle(s) detected: {forbidden_cars}")
    if floating_wheel_violations:
        add_violation("floating_wheels", "@vehicles", f"{len(floating_wheel_violations)} floating wheel(s) detected (>2.5cm or over void)!", {"samples": floating_wheel_violations[:10]})
    if buried_wheel_violations:
        add_violation("buried_wheels", "@vehicles", f"{len(buried_wheel_violations)} deeply buried wheel(s) (>18cm)!", {"samples": buried_wheel_violations[:10]})
    if car_zone_violations:
        add_violation("cars_in_forbidden_zones", "@vehicles", f"{len(car_zone_violations)} car(s) encroaching on red curb / driveway / crosswalk / ramp!", {"samples": car_zone_violations[:10]})
    if car_lod_warnings:
        add_warning("car_lod1_near_walk", "@vehicles", f"{len(car_lod_warnings)} car(s) within 19.5 m of walk still using lod1", {"samples": car_lod_warnings[:6]})

    # -----------------------------------------------------------------------
    # CHECK 7: 100% Tree-Well Coverage
    # -----------------------------------------------------------------------
    tree_objs: List[bpy.types.Object] = []
    well_objs: List[bpy.types.Object] = []

    for o in prop_top_objs:
        nl = o.name.lower()
        cn = o.instance_collection.name.lower() if (o.instance_type == "COLLECTION" and o.instance_collection) else ""
        # Skip natural hillside/terrain-skirt perimeter shrubs, hedges, and hillside park trees from concrete sidewalk tree-well check
        if any(k in nl for k in ("shrub", "hedge", "groundcover", "hill_tree", "skirt_tree", "hillside_tree", "slope_tree", "tuft")):
            continue
        if any(k in nl for k in ("tree_well", "fw_well", "planter", "tree_basin", "tree_grate")) or any(k in cn for k in ("tree_well", "fw_well", "planter", "tree_basin", "tree_grate", "fw_cast_iron_grate")):
            well_objs.append(o)
        elif (
            (nl.startswith(("tree_", "sf_lot_tree_", "foliage_tree_")) and "leaves" not in nl and "weed" not in nl)
            or ("proto_tree_" in cn and "well" not in cn and "grate" not in cn)
        ):
            tree_objs.append(o)

    uncovered_trees: List[dict] = []
    well_coords = [(wo.location.x, wo.location.y, wo.location.z, wo.name) for wo in well_objs]
    for to in tree_objs:
        tx, ty, tz = to.location.x, to.location.y, to.location.z
        best_d = 999.0
        for wx, wy, wz, _ in well_coords:
            dxy = math.hypot(tx - wx, ty - wy)
            if dxy < best_d and abs(tz - wz) < 0.75:
                best_d = dxy
        if best_d > 0.75:
            uncovered_trees.append({"tree": to.name, "pos_xyz": [round(tx, 2), round(ty, 2), round(tz, 2)], "nearest_well_m": round(best_d, 2)})

    tree_well_cov_pct = round(100.0 * (len(tree_objs) - len(uncovered_trees)) / len(tree_objs), 2) if tree_objs else 100.0
    if uncovered_trees:
        add_violation("missing_tree_wells", "@foliage", f"{len(uncovered_trees)}/{len(tree_objs)} trees lack a recessed tree well/planter ({tree_well_cov_pct}% coverage)!", {"samples": uncovered_trees[:10]})

    # -----------------------------------------------------------------------
    # CHECK 8: Zero Dangling Wire Ends & Zero Wire-Building Clips
    # -----------------------------------------------------------------------
    pole_records: List[Tuple[float, float, float, float, str]] = []
    wire_objs: List[bpy.types.Object] = []

    for o in prop_top_objs:
        nl = o.name.lower()
        cn = o.instance_collection.name.lower() if (o.instance_type == "COLLECTION" and o.instance_collection) else ""
        if o.type == "MESH" and o.data and ("wire" in nl or "catenary" in nl):
            wire_objs.append(o)
        elif any(k in nl or k in cn for k in ("utility_pole", "muni_pole", "signal_mast", "signal_pole", "pole_", "lamp_", "sf_pole", "overhead_pole")):
            # Compute world Z span of pole
            z_lo, z_hi = o.location.z - 0.5, o.location.z + 12.0
            m_list = _collect_instance_meshes(o)
            if m_list:
                zs = [(mw @ Vector(c)).z for mo, mw in m_list for c in mo.bound_box]
                if zs:
                    z_lo, z_hi = min(zs), max(zs)
            pole_records.append((o.location.x, o.location.y, z_lo, z_hi, o.name))

    # Precompute 3D building footprint rings for fast exact wire-building clip test
    bldg_rings_3d = []
    for b in raw_buildings:
        fp = _clean_ccw_footprint([(float(p[0]), float(p[1])) for p in (b.get("footprint_xy") or [])])
        if len(fp) < 3:
            continue
        xs = [p[0] for p in fp]
        ys = [p[1] for p in fp]
        b_top = float(b.get("base_z_m", 0.0)) + max(3.4, float(b.get("height_m") or 9.5))
        bldg_rings_3d.append((min(xs), max(xs), min(ys), max(ys), b_top, fp, str(b.get("id", ""))))

    wire_tubes_checked = 0
    dangling_wire_ends: List[dict] = []
    wire_bldg_clips: List[dict] = []

    for wo in wire_objs:
        m = wo.data
        mw = wo.matrix_world
        n_v = len(m.vertices)
        if n_v == 0:
            continue
        adj: List[List[int]] = [[] for _ in range(n_v)]
        edge_face_count: Dict[Tuple[int, int], int] = defaultdict(int)
        for p in m.polygons:
            vs = list(p.vertices)
            k = len(vs)
            for i in range(k):
                u, v = vs[i], vs[(i + 1) % k]
                adj[u].append(v)
                adj[v].append(u)
                ek = (u, v) if u < v else (v, u)
                edge_face_count[ek] += 1
        for e in m.edges:
            u, v = e.vertices[0], e.vertices[1]
            adj[u].append(v)
            adj[v].append(u)

        boundary_verts: Set[int] = set()
        for (u, v), cnt in edge_face_count.items():
            if cnt == 1:
                boundary_verts.add(u)
                boundary_verts.add(v)

        visited = [False] * n_v
        w_coords = [mw @ v.co for v in m.vertices]

        for start_v in range(n_v):
            if visited[start_v]:
                continue
            comp: List[int] = []
            q = deque([start_v])
            visited[start_v] = True
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nb in adj[cur]:
                    if not visited[nb]:
                        visited[nb] = True
                        q.append(nb)
            if len(comp) < 4:
                continue
            wire_tubes_checked += 1

            # Extract the 2 endpoints of this cable component
            comp_pts = [w_coords[i] for i in comp]
            # Find farthest pair via 2-pass sweep (exact diameter on convex/catenary curve!)
            p_a = comp_pts[0]
            p_far1 = max(comp_pts, key=lambda p: (p - p_a).length_squared)
            p_far2 = max(comp_pts, key=lambda p: (p - p_far1).length_squared)
            span_vec = p_far2 - p_far1
            span_len = span_vec.length
            if span_len < 0.5:
                continue
            span_dir = span_vec / span_len

            # Average vertices within 0.15 m of each extreme end to get true tube end center
            end0_pts = [p for p in comp_pts if (p - p_far1).dot(span_dir) <= 0.18]
            end1_pts = [p for p in comp_pts if (p_far2 - p).dot(span_dir) <= 0.18]
            e0 = sum(end0_pts, Vector((0, 0, 0))) / max(1, len(end0_pts))
            e1 = sum(end1_pts, Vector((0, 0, 0))) / max(1, len(end1_pts))

            for end_idx, ep in enumerate((e0, e1)):
                # Check if anchored to a pole (crossarms extend up to ~1.6 m from pole shaft!)
                anchored = False
                best_pole_d = 999.0
                for px, py, pz0, pz1, _pname in pole_records:
                    dxy = math.hypot(ep.x - px, ep.y - py)
                    if dxy < best_pole_d:
                        best_pole_d = dxy
                    if dxy <= 1.85 and (pz0 - 0.5 <= ep.z <= pz1 + 1.2):
                        anchored = True
                        break
                if not anchored:
                    # Allow grounded guy-wire anchor within 4.5 m of a pole (touching ground <= +0.30 m)
                    g_loc, _ = _ray_down(all_street_bvh, ep.x, ep.y, ep.z + 1.0, dist=4.0)
                    if g_loc is not None and (ep.z - float(g_loc.z)) <= 0.35 and best_pole_d <= 4.5:
                        anchored = True
                if not anchored:
                    dangling_wire_ends.append({
                        "wire_obj": wo.name, "end": end_idx,
                        "pos_xyz": [round(ep.x, 2), round(ep.y, 2), round(ep.z, 2)],
                        "nearest_pole_xy_m": round(best_pole_d, 2),
                    })

            # Check interior sample vertices of this wire tube against all 3D building footprints!
            step_c = max(1, len(comp_pts) // 16)
            for pt in comp_pts[::step_c]:
                # Skip endpoints within 0.3 m of ends (wall-mounted anchors are okay if outside building)
                if (pt - e0).length < 0.25 or (pt - e1).length < 0.25:
                    continue
                for minx, maxx, miny, maxy, b_top, ring, bid in bldg_rings_3d:
                    if pt.x < minx or pt.x > maxx or pt.y < miny or pt.y > maxy:
                        continue
                    if pt.z > b_top + 0.5:
                        continue
                    if _point_in_poly_2d(pt.x, pt.y, ring):
                        wire_bldg_clips.append({
                            "wire_obj": wo.name, "building_id": bid,
                            "pos_xyz": [round(pt.x, 2), round(pt.y, 2), round(pt.z, 2)],
                            "bldg_top_z": round(b_top, 2),
                        })
                        break

    if dangling_wire_ends:
        add_violation("dangling_wire_ends", "@wires", f"{len(dangling_wire_ends)} dangling wire end(s) not anchored to a pole!", {"samples": dangling_wire_ends[:10]})
    if wire_bldg_clips:
        add_violation("wire_clips_building", "@wires", f"{len(wire_bldg_clips)} overhead wire sample(s) clipping through buildings!", {"samples": wire_bldg_clips[:10]})

    # -----------------------------------------------------------------------
    # CHECK 9: Zero Walk-Path Capsule Obstructions (all frames, 0.30 m radius, torso+head)
    # -----------------------------------------------------------------------
    capsule_radius_m = 0.30
    capsule_heights_m = (0.35, 0.70, 1.05, 1.40, 1.75)
    frame_stride = 2 if len(foot_pts) > 600 else 1
    walk_bldg_hits: List[dict] = []
    walk_prop_hits: List[dict] = []
    walk_canopy_brushes: List[dict] = []
    min_bldg_clearance_m = 999.0
    min_prop_clearance_m = 999.0

    # 9A. Test all Stage 2 buildings
    bldg_bvh_all = _build_bvh(bldg_objs)
    if bldg_bvh_all is not None and foot_pts:
        for fi in range(0, len(foot_pts), frame_stride):
            fp_pt = foot_pts[fi]
            for hz in capsule_heights_m:
                probe = Vector((fp_pt.x, fp_pt.y, fp_pt.z + hz))
                loc, _, _, dist = bldg_bvh_all.find_nearest(probe, 8.0)
                if loc is not None and dist is not None:
                    if dist < min_bldg_clearance_m:
                        min_bldg_clearance_m = dist
                    if dist < capsule_radius_m:
                        walk_bldg_hits.append({
                            "frame": fi + 1, "t_s": round(fi / 30.0, 2),
                            "probe_xyz": [round(probe.x, 2), round(probe.y, 2), round(probe.z, 2)],
                            "clearance_m": round(dist, 3),
                        })
                        break

    # 9B. Test all Stage 2 props/trees/cars/poles/signs/pedestrians via fast AABB prune + cached local prototype BVHs!
    if foot_pts:
        w_min_x = min(p.x for p in foot_pts) - 2.5
        w_max_x = max(p.x for p in foot_pts) + 2.5
        w_min_y = min(p.y for p in foot_pts) - 2.5
        w_max_y = max(p.y for p in foot_pts) + 2.5

        proto_bvh_cache: Dict[str, Optional[BVHTree]] = {}
        proto_poly_mats: Dict[str, List[str]] = {}
        proto_is_canopy: Dict[str, bool] = {}

        def _get_mesh_local_bvh(m_obj: bpy.types.Object) -> Tuple[Optional[BVHTree], bool, List[str]]:
            ckey = f"{m_obj.name}::{m_obj.data.name if m_obj.data else ''}"
            if ckey in proto_bvh_cache:
                return proto_bvh_cache[ckey], proto_is_canopy[ckey], proto_poly_mats[ckey]
            # Check if pure leaf/canopy mesh
            mat_str = " ".join((s.material.name.lower() if s.material else "") for s in m_obj.material_slots)
            is_can = ("leaf" in mat_str or "foliage" in mat_str) and ("bark" not in mat_str and "trunk" not in mat_str)

            # Evaluate modifiers (for Geometry Nodes photoreal trees!)
            verts: List[Vector] = []
            polys: List[Tuple[int, ...]] = []
            pmats: List[str] = []
            if len(m_obj.modifiers) > 0:
                o_eval = m_obj.evaluated_get(depsgraph)
                me = o_eval.to_mesh()
                try:
                    if me is not None and len(me.polygons) > 0:
                        mat_names = [(m.name if m else "") for m in me.materials]
                        verts = [v.co.copy() for v in me.vertices]
                        for p in me.polygons:
                            if len(p.vertices) >= 3:
                                polys.append(tuple(p.vertices))
                                mi = p.material_index
                                pmats.append(mat_names[mi] if 0 <= mi < len(mat_names) else "")
                finally:
                    o_eval.to_mesh_clear()
            elif m_obj.data and len(m_obj.data.polygons) > 0:
                mat_names = [(m.name if m else "") for m in m_obj.data.materials]
                verts = [v.co.copy() for v in m_obj.data.vertices]
                for p in m_obj.data.polygons:
                    if len(p.vertices) >= 3:
                        polys.append(tuple(p.vertices))
                        mi = p.material_index
                        pmats.append(mat_names[mi] if 0 <= mi < len(mat_names) else "")

            bvh_loc = BVHTree.FromPolygons(verts, polys) if polys else None
            proto_bvh_cache[ckey] = bvh_loc
            proto_poly_mats[ckey] = pmats
            proto_is_canopy[ckey] = is_can
            return bvh_loc, is_can, pmats

        # Collect candidate prop mesh instances whose world AABB overlaps walk corridor
        near_prop_candidates: List[Tuple[str, bpy.types.Object, Matrix, Tuple[float, float, float, float, float, float]]] = []
        for po in prop_top_objs:
            nl = po.name.lower()
            # Skip flush ground decals, flat leaf patches, tiny crack weeds, and recessed ground tree wells/grates (<15 cm tall)
            if any(k in nl for k in ("manhole", "storm_grate", "leaves_", "leaf_", "fw_leaves", "weed_", "fw_weed", "tree_well", "fw_well", "tree_grate", "detritus", "groundcover")):
                continue
            for m_o, mw in _collect_instance_meshes(po):
                bb_w = [mw @ Vector(c) for c in m_o.bound_box]
                if not bb_w:
                    continue
                bx0, bx1 = min(p.x for p in bb_w), max(p.x for p in bb_w)
                by0, by1 = min(p.y for p in bb_w), max(p.y for p in bb_w)
                bz0, bz1 = min(p.z for p in bb_w), max(p.z for p in bb_w)
                if bx1 < w_min_x or bx0 > w_max_x or by1 < w_min_y or by0 > w_max_y:
                    continue
                # Quick distance to walk path
                cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                rad_xy = 0.5 * math.hypot(bx1 - bx0, by1 - by0)
                if _min_walk_dist_xy(cx, cy) > rad_xy + 1.2:
                    continue
                near_prop_candidates.append((f"{po.name}/{m_o.name}", m_o, mw, (bx0, bx1, by0, by1, bz0, bz1)))

        for label, m_o, mw, (bx0, bx1, by0, by1, bz0, bz1) in near_prop_candidates:
            # Find walk frames overlapping this object's expanded AABB
            cand_frames = [
                fi for fi in range(0, len(foot_pts), frame_stride)
                if (bx0 - 1.0 <= foot_pts[fi].x <= bx1 + 1.0)
                and (by0 - 1.0 <= foot_pts[fi].y <= by1 + 1.0)
                and (bz0 - 0.5 <= foot_pts[fi].z + 1.85 and bz1 + 0.5 >= foot_pts[fi].z + 0.25)
            ]
            if not cand_frames:
                continue
            bvh_loc, is_canopy, pmats = _get_mesh_local_bvh(m_o)
            if bvh_loc is None:
                continue
            try:
                inv_mw = mw.inverted()
            except ValueError:
                continue
            # Scale factor to convert local distance accurately to world metres (evaluate world distance directly via mw @ hit_loc!)
            max_scale = max(mw.to_scale().x, mw.to_scale().y, mw.to_scale().z, 1e-4)
            local_search = 1.5 / max_scale

            hit_this_obj = False
            for fi in cand_frames:
                fp_pt = foot_pts[fi]
                for hz in capsule_heights_m:
                    probe_w = Vector((fp_pt.x, fp_pt.y, fp_pt.z + hz))
                    probe_l = inv_mw @ probe_w
                    hit_l, _, hit_pidx, _ = bvh_loc.find_nearest(probe_l, local_search)
                    if hit_l is None:
                        continue
                    hit_w = mw @ hit_l
                    dist_w = (hit_w - probe_w).length
                    hit_mat = pmats[hit_pidx] if (hit_pidx is not None and 0 <= hit_pidx < len(pmats)) else ""
                    hit_is_leaf = is_canopy or ("leaf" in hit_mat.lower() or "foliage" in hit_mat.lower())
                    if not hit_is_leaf and dist_w < min_prop_clearance_m:
                        min_prop_clearance_m = dist_w
                    if dist_w < capsule_radius_m:
                        rec = {
                            "frame": fi + 1, "t_s": round(fi / 30.0, 2),
                            "object": label, "hit_material": hit_mat,
                            "hz_above_foot_m": hz,
                            "probe_xyz": [round(probe_w.x, 2), round(probe_w.y, 2), round(probe_w.z, 2)],
                            "clearance_m": round(dist_w, 3),
                        }
                        # Soft overhead leaf brush (>= 1.65 m) is a warning; low torso/face hit or solid bark/prop is a hard obstruction!
                        if hit_is_leaf and hz >= 1.65:
                            walk_canopy_brushes.append(rec)
                        else:
                            walk_prop_hits.append(rec)
                        hit_this_obj = True
                        break
                if hit_this_obj:
                    break

    if walk_bldg_hits:
        add_violation("walk_path_building_obstruction", "@arch", f"{len(walk_bldg_hits)} walk-path frame(s) obstructed by Stage 2 buildings (<0.30m)!", {"samples": walk_bldg_hits[:10]})
    if walk_prop_hits:
        add_violation("walk_path_prop_obstruction", "@props", f"{len(walk_prop_hits)} Stage 2 prop/car/pole/tree obstruction(s) in walk capsule (<0.30m)!", {"samples": walk_prop_hits[:10]})
    if walk_canopy_brushes:
        add_warning("walk_path_low_canopy_brush", "@props", f"{len(walk_canopy_brushes)} low tree branch/leaf brush(es) near head height along walk path", {"samples": walk_canopy_brushes[:6]})

    # -----------------------------------------------------------------------
    # CHECK 10: Provenance Audit (every external image/pack in .blend logged in PROVENANCE.md!)
    # -----------------------------------------------------------------------
    prov = parse_provenance_doc(prov_md)
    logged_lower = prov["logged_lower"]
    excluded_lower = prov["excluded_lower"]

    prov_unlogged: Dict[str, dict] = {}
    prov_forbidden: List[dict] = []
    prov_verified_packs: Set[str] = set()
    prov_local_procedural: Set[str] = set()

    for img in bpy.data.images:
        if img.name in ignore_builtin_imgs:
            continue
        src_p = str(img.get("look_source_path") or "")
        fp_abs = bpy.path.abspath(img.filepath) if img.filepath else ""
        info = classify_image_provenance(img.name, fp_abs, src_p)
        cat_k = info["category"]
        pid = info["pack_id"]
        pid_l = pid.lower()

        if cat_k == "forbidden" or pid_l in excluded_lower:
            prov_forbidden.append({"image": img.name, **info})
            continue
        if cat_k in ("local_procedural", "packed_glb_embedded"):
            if cat_k == "local_procedural":
                prov_local_procedural.add(pid)
            continue

        # Check if logged in look/PROVENANCE.md
        if pid_l in logged_lower:
            prov_verified_packs.add(pid)
            lic = prov["licenses_by_id"].get(pid_l, "").lower()
            if lic and not any(k in lic for k in ALLOWED_LICENSE_KEYWORDS):
                prov_forbidden.append({"image": img.name, "pack_id": pid, "reason": f"Unapproved license '{lic}'"})
        else:
            if pid not in prov_unlogged:
                using_mats = sorted(img_to_mats.get(img.name, set()))
                buckets = sorted(set().union(*(mat_to_buckets.get(m, set()) for m in using_mats))) if using_mats else []
                owner = "@arch" if "buildings" in buckets else ("@props" if "props" in buckets else "@look")
                prov_unlogged[pid] = {
                    "pack_id": pid, "category": cat_k, "sample_image": img.name,
                    "path": info.get("path", ""), "buckets": buckets, "owner": owner,
                }

    if prov_forbidden:
        add_violation("forbidden_provenance_asset", "@look", f"{len(prov_forbidden)} forbidden/excluded asset(s) loaded in .blend!", {"items": prov_forbidden[:10]})
    if prov_unlogged:
        for pid, uinfo in sorted(prov_unlogged.items()):
            add_violation(
                "unlogged_provenance_asset",
                uinfo["owner"],
                f"External texture/asset pack '{pid}' ({uinfo['category']}) is used in .blend (buckets={uinfo['buckets']}) but NOT logged in look/PROVENANCE.md!",
                uinfo,
            )

    # -----------------------------------------------------------------------
    # CHECK 11: Triangle Counts & Scene Budget Metrics
    # -----------------------------------------------------------------------
    def _count_tris_verts(objs: List[bpy.types.Object]) -> Tuple[int, int]:
        t, v = 0, 0
        for o in objs:
            if o.type != "MESH" or not o.data:
                continue
            o.data.calc_loop_triangles()
            t += len(o.data.loop_triangles)
            v += len(o.data.vertices)
        return t, v

    street_tris, street_verts = _count_tris_verts(street_objs)
    skirt_tris, skirt_verts = _count_tris_verts(skirt_objs)
    bldg_tris, bldg_verts = _count_tris_verts(bldg_objs)

    # Count unique prop mesh tris + instanced effective tris
    seen_prop_mesh_names: Set[str] = set()
    props_unique_tris = 0
    props_instanced_tris = 0
    for po in prop_top_objs:
        for m_o, _ in _collect_instance_meshes(po):
            m = m_o.data
            if m is None:
                continue
            m.calc_loop_triangles()
            nt = len(m.loop_triangles)
            props_instanced_tris += nt
            if m.name not in seen_prop_mesh_names:
                seen_prop_mesh_names.add(m.name)
                props_unique_tris += nt

    # -----------------------------------------------------------------------
    # CHECK 12: Exact Stage 1 `street.glb` Geometric Identity Check (run LAST!)
    # -----------------------------------------------------------------------
    expected_street_tris = meta.get("triangles", {}).get("street")
    expected_street_verts = meta.get("street_vertices")

    def _mesh_signature(objs: List[bpy.types.Object]) -> List[Tuple[int, int, Tuple[int, int, int], Tuple[int, int, int]]]:
        sig = []
        for o in objs:
            if o.type != "MESH" or not o.data:
                continue
            o.data.calc_loop_triangles()
            bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
            bmin = (int(round(min(p.x for p in bb) * 1000)), int(round(min(p.y for p in bb) * 1000)), int(round(min(p.z for p in bb) * 1000)))
            bmax = (int(round(max(p.x for p in bb) * 1000)), int(round(max(p.y for p in bb) * 1000)), int(round(max(p.z for p in bb) * 1000)))
            sig.append((len(o.data.vertices), len(o.data.loop_triangles), bmin, bmax))
        sig.sort()
        return sig

    blend_street_sig = _mesh_signature(street_objs)
    street_glb_path = exp_dir / "street.glb"
    ref_street_tris = None
    ref_street_verts = None
    street_sig_identical = False

    if street_glb_path.is_file():
        before_objs = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(street_glb_path))
        ref_objs = [o for o in bpy.data.objects if o not in before_objs and o.type == "MESH" and o.data]
        bpy.context.view_layer.update()
        ref_street_tris, ref_street_verts = _count_tris_verts(ref_objs)
        ref_sig = _mesh_signature(ref_objs)
        street_sig_identical = (blend_street_sig == ref_sig)

    if expected_street_tris is not None and street_tris != int(expected_street_tris):
        add_violation("street_triangle_mismatch", "@look", f"01_Street_Untouched tris={street_tris} != Stage 1 metadata={expected_street_tris}")
    if expected_street_verts is not None and street_verts != int(expected_street_verts):
        add_violation("street_vertex_mismatch", "@look", f"01_Street_Untouched verts={street_verts} != Stage 1 metadata={expected_street_verts}")
    if ref_street_tris is not None and not street_sig_identical:
        add_violation("street_geometry_modified", "@look", f"01_Street_Untouched mesh signature differs from untouched street.glb (blend={street_tris} tris/{street_verts} verts vs ref={ref_street_tris} tris/{ref_street_verts} verts)!")

    inspect_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1)
    report = {
        "blend_path": str(blend_path),
        "blend_size_mb": round(blend_path.stat().st_size / (1024 * 1024), 2),
        "export_dir": str(exp_dir),
        "inspect_seconds": round(time.time() - t0, 2),
        "inspect_peak_rss_mb": inspect_rss_mb,
        "verdict": "PASS" if len(violations) == 0 else "FAIL",
        "violation_count": len(violations),
        "warning_count": len(warnings),
        "violations": violations,
        "warnings": warnings,
        "metrics": {
            "street_untouched": {
                "blend_meshes": len(street_objs),
                "blend_triangles": street_tris,
                "blend_vertices": street_verts,
                "expected_metadata_triangles": expected_street_tris,
                "expected_metadata_vertices": expected_street_verts,
                "ref_glb_triangles": ref_street_tris,
                "ref_glb_vertices": ref_street_verts,
                "exact_signature_match": street_sig_identical,
            },
            "surface_tags": {
                "unmatched_surface_tags": unmatched_tags,
                "broken_street_material_slots": len(broken_street_mats),
            },
            "texture_tier": {
                "images_4k_near_eye_valid": len(tex_4k_valid),
                "images_2k_or_less": tex_2k_or_less,
                "broken_zero_size_images": len(broken_images),
                "tier_violations": len(tex_violations),
                "auto_downscaled_in_assemble": scene_audit.get("texture_resolution_audit", {}).get("auto_downscaled_count"),
                "valid_4k_details": tex_4k_valid,
            },
            "uv0_audit": {
                "missing_uv0_count": len(missing_uv0),
                "procedural_solid_only_no_uv0_count": len(procedural_no_uv0_info),
                "nonfinite_meshes_count": len(nonfinite_meshes),
            },
            "buildings_curved_walls": {
                "buildings_expected": len([b for b in raw_buildings if len(b.get("footprint_xy") or []) >= 3]),
                "buildings_built": len(bldg_objs),
                "curved_segments_checked": curved_segments_checked,
                "hollow_curved_hits": len(hollow_curved_hits),
                "inverted_curved_normals": len(inverted_curved_hits),
                "gate_n1_footprint_overlaps": len(n1_footprint_overlaps),
                "gate_n1_stage2_extrusion_conflicts": len(n1_stage2_extrusion_conflicts),
            },
            "gate_n2_rail": {
                "rail_meshes_present": len(rail_objs),
                "rail_shader_ok": rail_shader_ok,
            },
            "vehicles": {
                "cars_count": len(car_objs),
                "wheels_checked": total_wheels_checked,
                "floating_wheels": len(floating_wheel_violations),
                "buried_wheels": len(buried_wheel_violations),
                "max_wheel_float_m": round(max_wheel_float_seen, 4) if max_wheel_float_seen > -900 else None,
                "zone_violations": len(car_zone_violations),
                "cars_lod0_within_19_5m": cars_lod0_near,
                "cars_lod1_within_19_5m": cars_lod1_near,
                "forbidden_cars": len(forbidden_cars),
            },
            "tree_wells": {
                "trees_count": len(tree_objs),
                "wells_count": len(well_objs),
                "uncovered_trees": len(uncovered_trees),
                "coverage_pct": tree_well_cov_pct,
            },
            "wires": {
                "pole_anchors_count": len(pole_records),
                "wire_objects_count": len(wire_objs),
                "wire_tubes_checked": wire_tubes_checked,
                "dangling_wire_ends": len(dangling_wire_ends),
                "wire_building_clips": len(wire_bldg_clips),
            },
            "walk_capsule": {
                "frames_checked": len(range(0, len(foot_pts), frame_stride)),
                "capsule_radius_m": capsule_radius_m,
                "building_obstructions": len(walk_bldg_hits),
                "prop_obstructions": len(walk_prop_hits),
                "low_canopy_brushes": len(walk_canopy_brushes),
                "min_building_clearance_m": round(min_bldg_clearance_m, 3) if min_bldg_clearance_m < 900 else None,
                "min_prop_clearance_m": round(min_prop_clearance_m, 3) if min_prop_clearance_m < 900 else None,
            },
            "provenance": {
                "verified_packs_used": sorted(prov_verified_packs),
                "local_procedural_used": sorted(prov_local_procedural),
                "unlogged_packs": sorted(prov_unlogged.keys()),
                "forbidden_assets": len(prov_forbidden),
            },
            "triangles": {
                "street": street_tris,
                "terrain_skirt_and_horizon": skirt_tris,
                "buildings": bldg_tris,
                "props_unique_mesh": props_unique_tris,
                "props_instanced_effective": props_instanced_tris,
                "total_unique_scene": street_tris + skirt_tris + bldg_tris + props_unique_tris,
                "total_instanced_scene": street_tris + skirt_tris + bldg_tris + props_instanced_tris,
            },
        },
    }

    out_p = Path(args.audit_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[inspect] {report['verdict']} | violations={len(violations)} warnings={len(warnings)} | {report['inspect_seconds']}s | RSS {inspect_rss_mb} MB")
    return 0


# ===========================================================================
# MODE 1: Host 0%-GPU Integration Test Suite Driver
# ===========================================================================


def _run_py_compile_checks(blender_bin: Path) -> dict:
    """Compile 100% of look/scripts/*.py and look/scripts/modules/*.py via host Python + Blender Python."""
    files: List[Path] = sorted(LOOK_SCRIPTS_DIR.glob("*.py"))
    mod_dir = LOOK_SCRIPTS_DIR / "modules"
    if mod_dir.is_dir():
        files.extend(sorted(mod_dir.glob("*.py")))

    host_failures = []
    for f in files:
        try:
            py_compile.compile(str(f), doraise=True)
        except py_compile.PyCompileError as e:
            host_failures.append({"file": str(f), "owner": owner_for_script(f.name), "error": str(e)})

    # Also compile using Blender 5.3's bundled Python (3.13)
    blender_py_failures = []
    blender_py_checked = False
    if blender_bin.is_file() and files:
        expr = (
            "import py_compile, sys, json; "
            "errs=[]; "
            "[errs.append((p, str(e))) for p in sys.argv[sys.argv.index('--')+1:] "
            "for e in ([None] if (lambda q: (py_compile.compile(q, doraise=True), True)[1])(p) else [])]"
        )
        # Simpler & safer explicit loop
        expr = (
            "import py_compile, sys, json\n"
            "errs = []\n"
            "for p in sys.argv[sys.argv.index('--')+1:]:\n"
            "    try:\n"
            "        py_compile.compile(p, doraise=True)\n"
            "    except Exception as e:\n"
            "        errs.append({'file': p, 'error': str(e)})\n"
            "print('__PYCOMPILE_JSON__' + json.dumps(errs))\n"
            "sys.exit(1 if errs else 0)\n"
        )
        cmd = [
            str(blender_bin), "--background", "--factory-startup",
            "--python-exit-code", "1",
            "--python-expr", expr,
            "--", *[str(f) for f in files],
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        blender_py_checked = True
        for line in res.stdout.splitlines():
            if line.startswith("__PYCOMPILE_JSON__"):
                for err in json.loads(line[len("__PYCOMPILE_JSON__"):]):
                    blender_py_failures.append({
                        "file": err["file"],
                        "owner": owner_for_script(err["file"]),
                        "error": err["error"],
                    })
        if res.returncode != 0 and not blender_py_failures:
            blender_py_failures.append({"file": "<blender-python>", "owner": "@look", "error": (res.stderr or res.stdout)[-400:]})

    return {
        "files_checked": [str(f.relative_to(LOOK_DIR)) for f in files],
        "count": len(files),
        "host_python_pass": len(host_failures) == 0,
        "blender_python_checked": blender_py_checked,
        "blender_python_pass": len(blender_py_failures) == 0,
        "failures": host_failures + blender_py_failures,
    }


def _audit_specialist_modules_and_static_provenance(prov_md: Path) -> dict:
    """Check presence & wiring of the 5 specialist modules + static script provenance scan."""
    mod_dir = LOOK_SCRIPTS_DIR / "modules"
    caller_texts: Dict[str, str] = {}
    for cname in ("buildings_stage2.py", "props_and_dressing.py", "assemble_and_render.py", "pbr_materials.py", "asset_catalog.py"):
        cp = LOOK_SCRIPTS_DIR / cname
        if cp.is_file():
            caller_texts[cname] = cp.read_text(encoding="utf-8", errors="replace")

    modules_status = {}
    for mod_file, spec in EXPECTED_SPECIALIST_MODULES.items():
        mp = mod_dir / mod_file
        mod_stem = Path(mod_file).stem
        wired_in = []
        for cname, ctxt in caller_texts.items():
            if re.search(rf"\b{re.escape(mod_stem)}\b", ctxt):
                wired_in.append(cname)
        modules_status[mod_file] = {
            "owner": spec["owner"],
            "exists": mp.is_file(),
            "size_bytes": mp.stat().st_size if mp.is_file() else 0,
            "wired_in": wired_in,
            "wired": len(wired_in) > 0,
        }

    # Static provenance scan across all Stage 2 scripts for forbidden keywords or unlogged packs
    prov = parse_provenance_doc(prov_md)
    logged_lower = prov["logged_lower"]
    static_forbidden = []
    static_unlogged_packs: Dict[str, List[str]] = defaultdict(list)

    scan_files = sorted(LOOK_SCRIPTS_DIR.glob("*.py")) + (sorted(mod_dir.glob("*.py")) if mod_dir.is_dir() else [])
    for sf in scan_files:
        if sf.name == SCRIPT_PATH.name:
            continue
        txt = sf.read_text(encoding="utf-8", errors="replace")
        in_denylist_block = False
        for line_no, line in enumerate(txt.splitlines(), 1):
            ll = line.lower()
            s_strip = ll.strip()
            # Track explicit deny-list constant definitions like FORBIDDEN_VEHICLE_TOKENS: Tuple[str, ...] = ( ... )
            if re.match(r"^(?:forbidden|excluded|banned|deny)_[a-z0-9_]*\b.*=", s_strip):
                rhs = s_strip.split("=", 1)[1].strip()
                in_denylist_block = (
                    (rhs.endswith("(") or rhs.endswith("[") or rhs.endswith("{"))
                    or (("(" in rhs or "[" in rhs or "{" in rhs) and not (")" in rhs or "]" in rhs or "}" in rhs))
                )
                continue
            if in_denylist_block:
                if ")" in s_strip or "]" in s_strip or "}" in s_strip:
                    in_denylist_block = False
                continue
            # Ignore comments explicitly stating "exclude ..." or "zero google..."
            if s_strip.startswith("#"):
                continue
            for tok in FORBIDDEN_PROVENANCE_TOKENS:
                if tok in ll and "exclude" not in ll and "never" not in ll and "zero" not in ll and "forbidden" not in ll:
                    static_forbidden.append({"file": sf.name, "line": line_no, "owner": owner_for_script(sf.name), "token": tok})
            # Check explicit polyhaven / ambientcg string literals
            for m in re.finditer(r'resolve_(?:polyhaven|ambientcg)\(\s*["\']([^"\']+)["\']', line):
                tid = m.group(1)
                if tid.lower() not in logged_lower:
                    static_unlogged_packs[tid].append(f"{sf.name}:{line_no}")
            for m in re.finditer(r'\(\s*["\'][^"\']+["\']\s*,\s*["\'](?:polyhaven|ambientcg)["\']\s*,\s*["\']([^"\']+)["\']', line):
                tid = m.group(1)
                if tid.lower() not in logged_lower:
                    static_unlogged_packs[tid].append(f"{sf.name}:{line_no}")

    return {
        "modules": modules_status,
        "all_5_present": all(m["exists"] for m in modules_status.values()),
        "all_5_wired": all(m["exists"] and m["wired"] for m in modules_status.values()),
        "static_forbidden_hits": static_forbidden,
        "static_unlogged_packs": dict(static_unlogged_packs),
    }


def _extract_traceback_owner(log_text: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract failing script owner and concise traceback snippet from Blender log."""
    idx = log_text.rfind("Traceback (most recent call last):")
    if idx < 0:
        return None, None
    tb = log_text[idx:idx + 2400].strip()
    matches = re.findall(r'File "([^"]+\.py)", line (\d+)', tb)
    owner = "@look"
    for fpath, _ in reversed(matches):
        bn = Path(fpath).name
        if bn in SCRIPT_OWNER_MAP:
            owner = SCRIPT_OWNER_MAP[bn]
            break
    return owner, tb


def _run_place_verification(
    place_dir: Path,
    run_out_dir: Path,
    blender_bin: Path,
    prov_md: Path,
    nice_lvl: int,
    keep_blends: bool,
) -> dict:
    place_name = place_dir.name
    place_out = run_out_dir / place_name
    place_out.mkdir(parents=True, exist_ok=True)

    street_glb = place_dir / "street.glb"
    meta = json.loads((place_dir / "metadata.json").read_text()) if (place_dir / "metadata.json").is_file() else {}
    pre_sha256 = sha256_file(street_glb) if street_glb.is_file() else None

    blend_path = place_out / "assembled.blend"
    if blend_path.exists():
        blend_path.unlink()

    assemble_cmd = [
        "nice", "-n", str(nice_lvl),
        str(blender_bin), "--background", "--factory-startup",
        "--python-exit-code", "1",
        "--python", str(LOOK_SCRIPTS_DIR / "assemble_and_render.py"),
        "--",
        "--export-dir", str(place_dir),
        "--out-dir", str(place_out),
        "--mode", "assemble",
        "--device", "CPU",
        "--save-blend", str(blend_path),
    ]
    t0 = time.time()
    asm_proc = subprocess.run(assemble_cmd, capture_output=True, text=True)
    asm_wall = round(time.time() - t0, 2)
    asm_log = asm_proc.stdout + ("\n--- STDERR ---\n" + asm_proc.stderr if asm_proc.stderr else "")
    (place_out / "assemble.log").write_text(asm_log, encoding="utf-8")

    post_sha256 = sha256_file(street_glb) if street_glb.is_file() else None
    sha_unchanged = (pre_sha256 is not None and pre_sha256 == post_sha256)

    place_violations: List[dict] = []
    place_warnings: List[dict] = []

    if not sha_unchanged:
        place_violations.append({
            "code": "street_glb_sha256_changed",
            "owner": "@look",
            "detail": f"street.glb SHA-256 changed during assembly! pre={pre_sha256} post={post_sha256}",
        })

    tb_owner, tb_snippet = _extract_traceback_owner(asm_log)
    if asm_proc.returncode != 0 or tb_snippet is not None:
        place_violations.append({
            "code": "blender_assemble_exception",
            "owner": tb_owner or "@look",
            "detail": f"Blender --mode assemble failed (rc={asm_proc.returncode}) on {place_name}",
            "extra": {"traceback": (tb_snippet or asm_log[-1200:])},
        })

    scene_audit_path = place_out / "scene_audit.json"
    scene_audit = json.loads(scene_audit_path.read_text()) if scene_audit_path.is_file() else {}

    blend_audit: Optional[dict] = None
    blend_audit_path = place_out / "blend_audit.json"

    if blend_path.is_file() and asm_proc.returncode == 0:
        inspect_cmd = [
            "nice", "-n", str(nice_lvl),
            str(blender_bin), "--background", "--factory-startup",
            "--python-exit-code", "1",
            "--python", str(SCRIPT_PATH),
            "--",
            "--inspect-blend", str(blend_path),
            "--export-dir", str(place_dir),
            "--scene-audit", str(scene_audit_path),
            "--provenance-md", str(prov_md),
            "--audit-out", str(blend_audit_path),
        ]
        ins_proc = subprocess.run(inspect_cmd, capture_output=True, text=True)
        ins_log = ins_proc.stdout + ("\n--- STDERR ---\n" + ins_proc.stderr if ins_proc.stderr else "")
        (place_out / "inspect.log").write_text(ins_log, encoding="utf-8")

        if ins_proc.returncode != 0 or not blend_audit_path.is_file():
            itb_owner, itb_snip = _extract_traceback_owner(ins_log)
            place_violations.append({
                "code": "blender_inspect_crash",
                "owner": itb_owner or "@integrator",
                "detail": f"Reloaded-.blend inspector crashed (rc={ins_proc.returncode}) on {place_name}",
                "extra": {"traceback": (itb_snip or ins_log[-1200:])},
            })
        else:
            blend_audit = json.loads(blend_audit_path.read_text())
            place_violations.extend(blend_audit.get("violations") or [])
            place_warnings.extend(blend_audit.get("warnings") or [])
    elif not blend_path.is_file():
        place_violations.append({
            "code": "missing_assembled_blend",
            "owner": "@look",
            "detail": f"assembled.blend was not written by --mode assemble on {place_name}",
        })

    verdict = "PASS" if len(place_violations) == 0 else "FAIL"

    # Keep .blend on FAIL or if --keep-blends requested; remove on PASS to avoid GBs of scratch bloat
    if blend_path.is_file() and verdict == "PASS" and not keep_blends:
        blend_path.unlink()

    return {
        "place": place_name,
        "export_dir": str(place_dir),
        "place_category": meta.get("place_category"),
        "data_mode": meta.get("data_mode"),
        "verdict": verdict,
        "assemble_wall_seconds": asm_wall,
        "assemble_internal_seconds": scene_audit.get("assemble_seconds"),
        "peak_rss_mb": scene_audit.get("peak_rss_mb"),
        "street_glb_sha256": pre_sha256,
        "street_glb_sha256_unchanged": sha_unchanged,
        "violation_count": len(place_violations),
        "warning_count": len(place_warnings),
        "violations": place_violations,
        "warnings": place_warnings,
        "blend_metrics": (blend_audit or {}).get("metrics"),
        "scene_audit_summary": {
            "buildings": scene_audit.get("buildings"),
            "horizon": scene_audit.get("horizon"),
            "props_audit": (scene_audit.get("props_and_dressing") or {}).get("audit"),
            "texture_resolution_audit": {
                k: v for k, v in (scene_audit.get("texture_resolution_audit") or {}).items()
                if k != "images_4k_near_eye"
            },
        },
    }


def _render_markdown_report(report: dict) -> str:
    lines: List[str] = []
    lines.append(f"# Stage 2 Integration Verification Report (`{report['tag']}`)")
    lines.append("")
    lines.append(f"- **Overall Verdict:** **{report['overall_verdict']}**")
    lines.append(f"- **Timestamp (UTC):** `{report['timestamp_utc']}`")
    lines.append(f"- **GPU Usage:** `0% GPU` (strictly CPU Blender `--mode assemble --device CPU`)")
    lines.append(f"- **Require All 5 Specialist Modules:** `{report['require_all_modules']}`")
    lines.append(f"- **Total Wall Time:** `{report['total_wall_seconds']} s`")
    lines.append("")

    pc = report["py_compile"]
    lines.append("## 1. `py_compile` & Specialist Module Wiring")
    lines.append(
        f"- **Scripts compiled:** `{pc['count']}` | Host Python: `{'PASS' if pc['host_python_pass'] else 'FAIL'}` "
        f"| Blender 5.3 Python: `{'PASS' if pc['blender_python_pass'] else 'FAIL'}`"
    )
    if pc["failures"]:
        for f in pc["failures"]:
            lines.append(f"  - FAIL ({f['owner']}): `{f['file']}` -> {f['error']}")
    lines.append("")
    lines.append("| Specialist Module | Owner | Present | Wired In |")
    lines.append("| --- | --- | --- | --- |")
    for mname, minfo in report["modules_audit"]["modules"].items():
        wired_str = ", ".join(f"`{c}`" for c in minfo["wired_in"]) if minfo["wired_in"] else "(not yet wired)"
        lines.append(f"| `modules/{mname}` | {minfo['owner']} | {'YES' if minfo['exists'] else 'NO'} | {wired_str} |")
    lines.append("")

    lines.append("## 2. Multi-Place Assembly & Reloaded-`.blend` Verification")
    lines.append("")
    lines.append("| Place | Cat / Mode | Verdict | Time | Peak RSS | Street Tris (Match) | Bldg Tris | Gate N1 (FP/S2) | Total Scene Tris (Unique / Inst) | 4K / <=2K (Viol) | Cars (Float / Zone) | Tree Wells | Wires (Dangle / Clip) | Walk Obst (Bldg / Prop) | Prov Unlogged |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for p in report["places"]:
        bm = p.get("blend_metrics") or {}
        st = bm.get("street_untouched") or {}
        bc = bm.get("buildings_curved_walls") or {}
        tr = bm.get("triangles") or {}
        tx = bm.get("texture_tier") or {}
        vh = bm.get("vehicles") or {}
        tw = bm.get("tree_wells") or {}
        wr = bm.get("wires") or {}
        wk = bm.get("walk_capsule") or {}
        pr = bm.get("provenance") or {}
        st_ok = "OK" if (p.get("street_glb_sha256_unchanged") and st.get("exact_signature_match")) else "MISMATCH"
        lines.append(
            f"| `{p['place']}` | `{p.get('place_category')}/{p.get('data_mode')}` | **{p['verdict']}** "
            f"| `{p['assemble_wall_seconds']}s` | `{p.get('peak_rss_mb')} MB` "
            f"| `{st.get('blend_triangles')}` ({st_ok}) | `{tr.get('buildings')}` "
            f"| `{bc.get('gate_n1_footprint_overlaps')}`/`{bc.get('gate_n1_stage2_extrusion_conflicts')}` "
            f"| `{tr.get('total_unique_scene')}` / `{tr.get('total_instanced_scene')}` "
            f"| `{tx.get('images_4k_near_eye_valid')}` / `{tx.get('images_2k_or_less')}` (`{tx.get('tier_violations')}`) "
            f"| `{vh.get('cars_count')}` (`{vh.get('floating_wheels')}`/`{vh.get('zone_violations')}`) "
            f"| `{tw.get('coverage_pct')}%` (`{tw.get('trees_count')}`) "
            f"| `{wr.get('wire_tubes_checked')}` (`{wr.get('dangling_wire_ends')}`/`{wr.get('wire_building_clips')}`) "
            f"| `{wk.get('building_obstructions')}` / `{wk.get('prop_obstructions')}` "
            f"| `{len(pr.get('unlogged_packs') or [])}` |"
        )
    lines.append("")

    if report["violations_by_owner"]:
        lines.append("## 3. Actionable Violations by Owning Specialist")
        lines.append("")
        for owner, vlist in sorted(report["violations_by_owner"].items()):
            lines.append(f"### {owner} ({len(vlist)} violation(s))")
            for v in vlist:
                lines.append(f"- **`[{v['place']}] {v['code']}`**: {v['detail']}")
                if v.get("extra"):
                    extra_s = json.dumps(v["extra"], ensure_ascii=False)
                    if len(extra_s) > 500:
                        extra_s = extra_s[:500] + "..."
                    lines.append(f"  - details: `{extra_s}`")
            lines.append("")
    else:
        lines.append("## 3. Violations")
        lines.append("")
        lines.append("ZERO violations across all gates and all tested places!")
        lines.append("")

    if report["warnings_by_owner"]:
        lines.append("## 4. Non-Blocking Warnings")
        lines.append("")
        for owner, wlist in sorted(report["warnings_by_owner"].items()):
            for w in wlist:
                lines.append(f"- `{owner}` `[{w['place']}] {w['code']}`: {w['detail']}")
        lines.append("")

    return "\n".join(lines)


def _discover_places(args: argparse.Namespace) -> List[Path]:
    if args.places:
        return [Path(p).resolve() for p in args.places]
    if args.exam_dir:
        ed = Path(args.exam_dir).resolve()
        found = []
        for sub in sorted(ed.glob("place_*")):
            if not sub.is_dir() or not (sub / "street.glb").is_file():
                continue
            if not args.include_stage1_fail and (sub / "cpu_verify.json").is_file():
                cv = json.loads((sub / "cpu_verify.json").read_text())
                if cv.get("verdict") != "PASS":
                    continue
            found.append(sub)
        return found
    return [p for p in DEFAULT_PLACES if p.is_dir()]


def _run_host_driver(args: argparse.Namespace) -> int:
    t_all = time.time()
    blender_bin = Path(args.blender)
    if not blender_bin.is_file():
        print(f"[ERROR] Blender binary not found: {blender_bin}", file=sys.stderr)
        return 2

    places = _discover_places(args)
    if not places:
        print("[ERROR] No export places found to verify.", file=sys.stderr)
        return 2

    tag = args.tag or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    out_root = Path(args.out_dir).resolve() / tag
    out_root.mkdir(parents=True, exist_ok=True)
    prov_md = Path(args.provenance_md).resolve()

    print(f"[integrator] Starting 0%-GPU Stage 2 integration suite (tag={tag}, places={len(places)})", flush=True)

    # Phase 1: py_compile & specialist module wiring
    py_comp = _run_py_compile_checks(blender_bin)
    mod_audit = _audit_specialist_modules_and_static_provenance(prov_md)
    print(
        f"[integrator] py_compile: {py_comp['count']} files | host={'PASS' if py_comp['host_python_pass'] else 'FAIL'} "
        f"| blender={'PASS' if py_comp['blender_python_pass'] else 'FAIL'} | modules 5/5 present={mod_audit['all_5_present']} wired={mod_audit['all_5_wired']}",
        flush=True,
    )

    global_violations: List[dict] = []
    for f in py_comp["failures"]:
        global_violations.append({"place": "<static>", "code": "py_compile_failed", "owner": f["owner"], "detail": f"{f['file']}: {f['error']}"})
    for h in mod_audit["static_forbidden_hits"]:
        global_violations.append({"place": "<static>", "code": "forbidden_source_reference", "owner": h["owner"], "detail": f"{h['file']}:{h['line']} references forbidden token '{h['token']}'"})
    if args.require_all_modules:
        for mname, minfo in mod_audit["modules"].items():
            if not minfo["exists"]:
                global_violations.append({"place": "<static>", "code": "missing_specialist_module", "owner": minfo["owner"], "detail": f"Expected specialist module look/scripts/modules/{mname} does not exist yet"})
            elif not minfo["wired"]:
                caller_owner = "@arch" if mname == "storefronts_detail.py" else "@props"
                global_violations.append({"place": "<static>", "code": "unwired_specialist_module", "owner": caller_owner, "detail": f"Specialist module look/scripts/modules/{mname} exists but is not yet imported/wired!"})

    # Phase 2: Multi-place 0%-GPU CPU assembly + reloaded-.blend audit
    place_results = []
    for pdir in places:
        print(f"[integrator] Running 0%-GPU CPU assemble + deep audit on {pdir.name} ...", flush=True)
        res = _run_place_verification(
            pdir, out_root, blender_bin, prov_md,
            nice_lvl=args.nice, keep_blends=args.keep_blends,
        )
        place_results.append(res)
        print(
            f"[integrator] {res['place']}: {res['verdict']} ({res['assemble_wall_seconds']}s, RSS {res.get('peak_rss_mb')} MB, "
            f"violations={res['violation_count']}, warnings={res['warning_count']})",
            flush=True,
        )

    # Phase 3: Aggregate & route violations by owning specialist
    violations_by_owner: Dict[str, List[dict]] = defaultdict(list)
    warnings_by_owner: Dict[str, List[dict]] = defaultdict(list)

    for gv in global_violations:
        violations_by_owner[gv["owner"]].append(gv)
    for pr in place_results:
        for v in pr["violations"]:
            violations_by_owner[v["owner"]].append({"place": pr["place"], **v})
        for w in pr["warnings"]:
            warnings_by_owner[w["owner"]].append({"place": pr["place"], **w})

    total_violations = sum(len(v) for v in violations_by_owner.values())
    overall_verdict = "PASS" if total_violations == 0 else "FAIL"

    report = {
        "schema": "street-pov-stage2-integration-v1",
        "tag": tag,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "overall_verdict": overall_verdict,
        "require_all_modules": bool(args.require_all_modules),
        "total_wall_seconds": round(time.time() - t_all, 2),
        "total_violations": total_violations,
        "py_compile": py_comp,
        "modules_audit": mod_audit,
        "places": place_results,
        "violations_by_owner": dict(violations_by_owner),
        "warnings_by_owner": dict(warnings_by_owner),
    }

    rep_json = out_root / "integration_report.json"
    rep_md = out_root / "integration_report.md"
    rep_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_text = _render_markdown_report(report)
    rep_md.write_text(md_text, encoding="utf-8")

    # Update top-level latest pointers
    latest_json = Path(args.out_dir).resolve() / "latest_report.json"
    latest_md = Path(args.out_dir).resolve() / "latest_report.md"
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")

    print(f"[integrator] DONE -> {overall_verdict} (violations={total_violations}) | report: {rep_md}", flush=True)
    return 0 if overall_verdict == "PASS" else 1


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description="Stage 2 0%-GPU CPU Integration Gatekeeper")
    # Blender inspector mode arguments
    ap.add_argument("--inspect-blend", type=Path, default=None, help="Internal mode: inspect a reloaded .blend inside Blender CPU")
    ap.add_argument("--export-dir", type=Path, default=None)
    ap.add_argument("--scene-audit", type=Path, default=None)
    ap.add_argument("--audit-out", type=Path, default=None)

    # Host driver arguments
    ap.add_argument("--places", nargs="*", type=Path, default=None, help="Explicit Stage 1 export place dirs to verify")
    ap.add_argument("--exam-dir", type=Path, default=None, help="Auto-discover passing place_* dirs inside an exam export folder")
    ap.add_argument("--include-stage1-fail", action="store_true", help="Include places whose Stage 1 cpu_verify.json was FAIL")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_INTEGRATION_OUT)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--provenance-md", type=Path, default=DEFAULT_PROVENANCE_MD)
    ap.add_argument("--blender", type=Path, default=DEFAULT_BLENDER)
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--require-all-modules", action="store_true", help="Fail unless all 5 specialist modules exist & are wired")
    ap.add_argument("--keep-blends", action="store_true", help="Keep assembled.blend even on PASS")
    args = ap.parse_args(argv)

    if args.inspect_blend is not None:
        return _run_blender_inspect_mode(args)
    return _run_host_driver(args)


if __name__ == "__main__":
    sys.exit(main())

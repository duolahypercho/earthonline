"""Main headless Blender 5.3 Stage 2 scene assembly and render driver.

Usage:
  /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
    --python-exit-code 1 --python look/scripts/assemble_and_render.py -- \
    --export-dir <builder/exports/stage1_exam_1/<slot_id>> \
    --out-dir <look/rounds/round1/<slot_id>> \
    --mode stills --frames 1,360,720,1080,1440,1750 \
    --samples 96 --device METAL --save-blend <path.blend>

Modes:
  assemble  Build Stage 2 scene, run texture/triangle audit, save .blend (ZERO GPU render!)
  stills    Assemble (or load --blend) and render selected 1920x1080 Cycles stills
  preview   Render a short motion preview (e.g. 90 frames = 3 s) + encode MP4 via ffmpeg
  walk      Render the full 1800-frame (60 s @ 30 fps) unbroken 1920x1080 Cycles walk + MP4

HARD CONTRACT GUARANTEES:
- Imports `street.glb` and `terrain_skirt.glb` UNTOUCHED (zero geometry edits!)
- Replays `camera_path.json` frame-by-frame with LINEAR interpolation (zero smoothing!)
- Enforces 4K ONLY within 1-2 m of camera eye, 2K elsewhere (logged in scene_audit.json)
- Checks `engine10/quiet` and `eo-guard.py --status` before any GPU render!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Set, Tuple

import bpy
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import buildings_stage2 as bldg_s2
import lighting_camera as lc
import pbr_materials as pbr
import props_and_dressing as dressing


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Stage 2 Photorealistic Cycles Scene Assembler & Renderer")
    ap.add_argument("--export-dir", type=Path, help="Stage 1 export dir containing street.glb + JSONs")
    ap.add_argument("--blend", type=Path, help="Optional pre-assembled Stage 2 .blend to render from")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for renders & audit")
    ap.add_argument("--mode", choices=("assemble", "stills", "preview", "walk"), default="assemble")
    ap.add_argument("--frames", type=str, default="1,360,720,1080,1440,1750", help="Comma-separated 1-based frames for stills")
    ap.add_argument("--frame-start", type=int, default=1)
    ap.add_argument("--frame-end", type=int, default=90)
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--adaptive-threshold", type=float, default=0.025)
    ap.add_argument("--device", choices=("METAL", "CPU"), default="METAL")
    ap.add_argument("--cpu-threads", type=int, default=24)
    ap.add_argument("--exposure", type=float, default=-2.57)
    ap.add_argument("--sun-elev", type=float, default=32.5)
    ap.add_argument("--sun-azim", type=float, default=244.0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--save-blend", type=Path, default=None)
    ap.add_argument("--skip-gpu-wait", action="store_true", help="Do not wait if GPU busy; fall back to CPU")
    return ap.parse_args(argv)


def _find_near_eye_surface_tags(
    street_objs: List[bpy.types.Object],
    eye_points: List[Vector],
    threshold_m: float = 2.05,
) -> Set[str]:
    """Identify which `street.glb` surface tags pass within <= 2.0 m of the camera eye (exact surface distance)."""
    near_tags: Set[str] = set()
    pts = eye_points[::10] or eye_points
    if not pts:
        return near_tags
    for obj in street_objs:
        if obj.type != "MESH" or not obj.data or len(obj.data.polygons) == 0:
            continue
        mw = obj.matrix_world
        inv_mw = mw.inverted()
        bb = [mw @ Vector(c) for c in obj.bound_box]
        min_x = min(c.x for c in bb) - threshold_m
        max_x = max(c.x for c in bb) + threshold_m
        min_y = min(c.y for c in bb) - threshold_m
        max_y = max(c.y for c in bb) + threshold_m
        cand_pts = [p for p in pts if min_x <= p.x <= max_x and min_y <= p.y <= max_y]
        if not cand_pts:
            continue
        hit = False
        for ep in cand_pts:
            ok, loc, _, _ = obj.closest_point_on_mesh(inv_mw @ ep, distance=threshold_m)
            if ok and ((mw @ loc) - ep).length <= threshold_m:
                hit = True
                break
        if hit:
            for slot in obj.material_slots:
                if slot.material:
                    near_tags.add(slot.material.name.split(".")[0])
    return near_tags


def _import_glb_into_collection(glb_path: Path, col: bpy.types.Collection) -> List[bpy.types.Object]:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    imported = [o for o in bpy.data.objects if o not in before]
    for o in imported:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
    bpy.context.view_layer.update()
    return imported


def _ensure_smooth_normals_and_uv_audit(objs: List[bpy.types.Object]) -> dict:
    """Audit (NEVER modify geometry!) vertex/triangle counts and UV0 presence on untouched street.glb."""
    tris = 0
    missing_uv = []
    for o in objs:
        if o.type != "MESH" or not o.data:
            continue
        o.data.calc_loop_triangles()
        tris += len(o.data.loop_triangles)
        if len(o.data.uv_layers) == 0:
            missing_uv.append(o.name)
    return {"street_triangles": tris, "meshes_missing_uv0": missing_uv}


def assemble_stage2_scene(args: argparse.Namespace) -> dict:
    t0 = time.time()
    exp = args.export_dir
    if exp is None or not exp.is_dir():
        raise FileNotFoundError(f"Export dir not found: {exp}")

    street_glb = exp / "street.glb"
    skirt_glb = exp / "terrain_skirt.glb"
    cam_json = json.loads((exp / "camera_path.json").read_text())
    bldg_json = json.loads((exp / "buildings.json").read_text()) if (exp / "buildings.json").is_file() else {"buildings": []}
    props_json = json.loads((exp / "props.json").read_text()) if (exp / "props.json").is_file() else {"props": [], "parking_bays": []}
    from modules.signal_clock import schedule
    signal_timeline = schedule(exp, props_json, cam_json)
    geom2d_json = json.loads((exp / "geometry_2d.json").read_text()) if (exp / "geometry_2d.json").is_file() else {}
    if not geom2d_json.get("junction_centers") and (exp / "junctions_audit.json").is_file():
        ja = json.loads((exp / "junctions_audit.json").read_text())
        geom2d_json["junction_centers"] = [
            j["center_xy"] for j in (ja.get("junctions") or []) if j.get("center_xy")
        ]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    pbr._IMAGE_CACHE.clear()
    scene = bpy.context.scene
    metadata=json.loads((exp/"metadata.json").read_text())
    if (exp / "contract.json").is_file():
        graph = json.loads((exp / "contract.json").read_text()).get("traffic_graph")
        if graph:
            geom2d_json["sign_approaches"] = dict(origin=metadata["origin_game_xyz"], traffic_graph=graph)
    if "warning_depth_m" in metadata:
        scene["eo_warning_depth_m"] = float(metadata["warning_depth_m"])

    # Clean organized collections
    col_street = bpy.data.collections.new("01_Street_Untouched")
    col_skirt = bpy.data.collections.new("02_Terrain_Skirt")
    col_bldgs = bpy.data.collections.new("03_Buildings_Stage2")
    col_props = bpy.data.collections.new("04_Props_Vehicles_Trees")
    col_cam = bpy.data.collections.new("05_Camera_Rig")
    for c in (col_street, col_skirt, col_bldgs, col_props, col_cam):
        scene.collection.children.link(c)

    # 1. Import UNTOUCHED Stage 1 street geometry + terrain skirt
    street_objs = _import_glb_into_collection(street_glb, col_street)
    skirt_objs = _import_glb_into_collection(skirt_glb, col_skirt) if skirt_glb.is_file() else []
    halo_objs=[]
    if (exp/'horizon.glb').is_file() and metadata.get('context_triangles'):
        col_halo=bpy.data.collections.new("06_Native_Halo")
        scene.collection.children.link(col_halo)
        halo_objs=_import_glb_into_collection(exp/'horizon.glb',col_halo)
    # Smooth shading normals ONLY on terrain_skirt (zero geometry edit, zero touch on street.glb!)
    for so in skirt_objs:
        if so.type == "MESH" and so.data and len(so.data.polygons) > 0:
            so.data.polygons.foreach_set("use_smooth", [True] * len(so.data.polygons))
    street_audit = _ensure_smooth_normals_and_uv_audit(street_objs)

    # Extract camera eye & walk footprint coordinates
    frames = cam_json.get("frames") or []
    eye_pts = [Vector(f["eye_xyz"]) for f in frames]
    walk_xy = [(float(f["eye_xyz"][0]), float(f["eye_xyz"][1])) for f in frames]

    # 2. Compute exact near-eye (<= 2.0 m) street surface tags for strict 4K/2K gate
    near_tags = _find_near_eye_surface_tags(street_objs, eye_pts, threshold_m=2.05)

    # Compute primary street heading from camera walk_xy (modulo pi/2) so World-Space concrete slab grids
    # align parallel to the street curb while remaining 100% immune to welded-corner UV0 jumps!
    sidewalk_grid_rot_z = 0.0
    if len(walk_xy) >= 12:
        c4, s4 = 0.0, 0.0
        n_samp = min(len(walk_xy) - 1, 450)
        for wi in range(0, n_samp, 3):
            dx = walk_xy[wi + 1][0] - walk_xy[wi][0]
            dy = walk_xy[wi + 1][1] - walk_xy[wi][1]
            dl = math.hypot(dx, dy)
            if dl > 0.01:
                ang4 = 4.0 * math.atan2(dy, dx)
                c4 += dl * math.cos(ang4)
                s4 += dl * math.sin(ang4)
        if math.hypot(c4, s4) > 1e-4:
            sidewalk_grid_rot_z = 0.25 * math.atan2(s4, c4)

    # 3. Build physically calibrated Stage 2 PBR materials & assign ONLY by material tag name
    # Auto-detect two-material ramps (`mat_curb_ramp_tactile` present) vs single-material Rust `street.glb`
    has_split_tactile = any(
        slot.material is not None and slot.material.name.split(".")[0] == "mat_curb_ramp_tactile"
        for obj in street_objs
        if obj.type == "MESH" and obj.data
        for slot in obj.material_slots
    )
    street_mats = pbr.build_all_street_materials(
        near_surface_tags=near_tags,
        split_curb_ramp=has_split_tactile,
        sidewalk_grid_rot_z=sidewalk_grid_rot_z,
    )
    marking_tags = {"mat_marking_crosswalk", "mat_marking_white", "mat_marking_yellow", "mat_bike_lane"}
    replaced_slots = 0
    unmatched_tags: Set[str] = set()
    for obj in street_objs + skirt_objs + halo_objs:
        if obj.type != "MESH" or not obj.data:
            continue
        oname_l = obj.name.lower()
        is_marking = oname_l.startswith(("street_marking","halo_marking")) or ("bike_lane" in oname_l)
        for si, slot in enumerate(obj.material_slots):
            if slot.material is None:
                continue
            raw_name = slot.material.name.split(".")[0]
            if raw_name in marking_tags:
                is_marking = True
            if raw_name in street_mats:
                obj.data.materials[si] = street_mats[raw_name]
                replaced_slots += 1
            else:
                unmatched_tags.add(raw_name)
        # Flush painted markings: Camera & Glossy ONLY -> ZERO drop shadows AND ZERO AO dark edge halos!
        if is_marking:
            obj.visible_shadow = False
            obj.visible_diffuse = False
            obj.visible_transmission = False
            obj.visible_volume_scatter = False

    from modules import trail_surfaces, trail_edges
    path_paving = trail_surfaces.assign(exp, street_objs + halo_objs, near_tags)
    trail_boundary = trail_edges.perimeter(
        trail_surfaces.selections(exp, street_objs + halo_objs),street_objs + halo_objs)
    scene["eo_canopy_xy"] = json.dumps(props_json.get("tree_cover_cells_xy", []))
    # 4. Build Stage 2 hill-stepped architectural facades from exact `buildings.json`
    street_bvh_for_bldgs = dressing.build_street_bvh(street_objs)
    bldg_stats = bldg_s2.build_stage2_buildings(bldg_json, walk_xy, col_bldgs, street_bvh=street_bvh_for_bldgs)

    # 4b. True San Francisco urban continuation (r=48..620 m real DEM + Gate-N1-clear inner-ring & horizon buildings + canopy!)
    existing_bldg_centers: List[Tuple[float, float]] = []
    existing_bldg_rings: List[List[Tuple[float, float]]] = []
    for b in bldg_json.get("buildings") or []:
        fp = b.get("footprint_xy") or []
        if len(fp) >= 3:
            ring_t = [(float(p[0]), float(p[1])) for p in fp]
            existing_bldg_rings.append(ring_t)
            existing_bldg_centers.append(
                (sum(p[0] for p in ring_t) / len(ring_t), sum(p[1] for p in ring_t) / len(ring_t))
            )
    inner_ring_footprints: List[dict] = []
    horizon_stats = lc.build_sf_urban_horizon(
        col_skirt,
        export_dir=exp,
        base_z=float(eye_pts[0].z - 4.0) if eye_pts else 0.0,
        existing_bldg_centers=existing_bldg_centers,
        skirt_objs=skirt_objs,
        existing_bldg_rings=existing_bldg_rings,
        street_bvh=street_bvh_for_bldgs,
        walk_xy=walk_xy,
        out_inner_footprints=inner_ring_footprints,
        sidewalk_angle=sidewalk_grid_rot_z,
        halo_bvh=dressing.build_street_bvh(halo_objs) if halo_objs else None,
        soil_bvh=dressing.build_street_bvh(skirt_objs) if halo_objs else None,
    )

    # Reserve the yard-edge strips without using a time-varying camera cut.
    scene["eo_yard_edges"] = json.dumps([a for b in bldg_json["buildings"] for a in b.get("approaches") or []
                                         if a["kind"] == "door" and a["length"] > 1.45])
    # 5. Populate instanced trees+wells, poles/wires, LOD0 cars, SF props, weeds, shrubs, hillside landscaping
    # Pass combined building footprints (Stage 1 + Gate-N1-clear inner-ring) so zero shrubs/trees/poles collide!
    bldg_json_for_props = bldg_json
    if inner_ring_footprints:
        bldg_json_for_props = dict(bldg_json)
        bldg_json_for_props["buildings"] = list(bldg_json.get("buildings") or []) + inner_ring_footprints
    prop_stats = dressing.populate_props_and_dressing(
        scene,
        props_json,
        street_objs,
        walk_xy,
        col_props,
        buildings_json=bldg_json_for_props,
        geometry_2d=geom2d_json,
    )

    if trail_boundary:
        prop_stats["trail_grass_blades"] = trail_edges.vegetation(
            col_props,trail_boundary,street_objs + halo_objs,skirt_objs,walk_xy)
    # 6. Lighting + SF marine clouds, AgX, subtle photographic compositor, and exact Stage 1 camera replay
    lc.setup_sf_late_afternoon_world(scene, sun_elevation_deg=args.sun_elev, sun_azimuth_deg=args.sun_azim)
    cam_obj, f_start, f_end = lc.setup_exact_stage1_camera(scene, cam_json, col_cam)
    lc.setup_cycles_and_agx(
        scene,
        device="CPU" if args.mode == "assemble" else args.device,
        samples=args.samples,
        adaptive_threshold=args.adaptive_threshold,
        exposure=args.exposure,
        width=args.width,
        height=args.height,
        motion_blur=False,
    )
    comp_stats = lc.setup_photographic_compositor(scene)

    # 7. Enforce & audit strict 4K <= 2.0 m / 2K elsewhere texture resolution gate
    tex_audit = dressing.enforce_and_audit_texture_resolution(near_tags)

    from modules.canopy import consolidate
    canopy_groups = consolidate()
    if args.save_blend is not None:
        args.save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save_blend))

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    audit = {
        "export_dir": str(exp),
        "assemble_seconds": round(time.time() - t0, 2),
        "peak_rss_mb": round(peak_mb, 1),
        "frame_range": [f_start, f_end],
        "street_audit": street_audit,
        "near_eye_4k_tags": sorted(near_tags),
        "ramp_material_mode": "split_tactile" if has_split_tactile else "single_material_tactile",
        "replaced_material_slots": replaced_slots,
        "trail_surfaces": path_paving,
        "unmatched_surface_tags": sorted(unmatched_tags),
        "buildings": bldg_stats,
        "horizon": horizon_stats,
        "compositor": comp_stats,
        "props_and_dressing": prop_stats,
        "signal_timeline": signal_timeline,
        "canopy_prototypes": canopy_groups,
        "texture_resolution_audit": tex_audit,
    }
    return audit


def _ffmpeg_bin() -> str:
    import shutil
    return shutil.which("ffmpeg") or "ffmpeg"


def _encode_mp4(frames_pattern: str, fps: int, out_mp4: Path, start_number: int, n_frames: int):
    # A resumed or interrupted job must never replace a complete movie with a partial one.
    tmp = out_mp4.with_suffix(".pending.mp4")
    cmd = [
        _ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(fps),
        "-start_number", str(start_number),
        "-i", frames_pattern,
        "-frames:v", str(n_frames), "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-map_metadata", "-1",
        "-movflags", "+faststart",
        str(tmp),
    ]
    subprocess.run(cmd, check=True)
    report = subprocess.check_output([_ffmpeg_bin(), "-v", "error", "-xerror", "-nostats",
        "-progress", "pipe:1", "-i", str(tmp), "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "null", "-"], text=True)
    counts = [int(row.split("=")[1]) for row in report.splitlines() if row.startswith("frame=")]
    if not counts or counts[-1] != n_frames:
        raise RuntimeError(f"Incomplete decode with {counts[-1:]} frames instead of {n_frames}")
    tmp.replace(out_mp4)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.blend is not None and args.blend.is_file():
        bpy.ops.wm.open_mainfile(filepath=str(args.blend))
        audit = {"loaded_blend": str(args.blend)}
        lc.setup_cycles_and_agx(
            bpy.context.scene,
            device=args.device,
            samples=args.samples,
            adaptive_threshold=args.adaptive_threshold,
            exposure=args.exposure,
            width=args.width,
            height=args.height,
            motion_blur=False,
            cpu_threads=args.cpu_threads,
        )
    else:
        audit = assemble_stage2_scene(args)

    scene = bpy.context.scene

    if args.mode == "assemble":
        (args.out_dir / "scene_audit.json").write_text(json.dumps(audit, indent=2))
        print(f"[assemble] OK in {audit.get('assemble_seconds')}s | RSS {audit.get('peak_rss_mb')} MB | 4K={audit['texture_resolution_audit']['images_4k_near_eye_count']} 2K={audit['texture_resolution_audit']['images_2k_or_less_count']}")
        return

    # Shared GPU safety check before ANY render!
    if args.device == "METAL":
        gpu_state = lc.check_shared_gpu_safe(wait=(not args.skip_gpu_wait), max_wait_s=180)
        audit["gpu_guard"] = gpu_state
        if not gpu_state["gpu_safe"]:
            print(f"[guard] Shared GPU busy ({gpu_state}); falling back to throttled CPU Cycles!")
            lc.setup_cycles_and_agx(
                scene, device="CPU", samples=args.samples,
                adaptive_threshold=args.adaptive_threshold, exposure=args.exposure,
                width=args.width, height=args.height, motion_blur=False,
                cpu_threads=args.cpu_threads,
            )

    t_ren0 = time.time()
    rendered_files = []

    if args.mode == "stills":
        frame_list = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
        for fr in frame_list:
            fr_clamped = max(scene.frame_start, min(scene.frame_end, fr))
            scene.frame_set(fr_clamped)
            out_png = args.out_dir / f"still_f{fr_clamped:04d}.png"
            scene.render.filepath = str(out_png)
            t_f = time.time()
            bpy.ops.render.render(write_still=True)
            dt = round(time.time() - t_f, 2)
            rendered_files.append({"frame": fr_clamped, "file": out_png.name, "seconds": dt})
            print(f"[still] frame {fr_clamped:04d} -> {out_png.name} ({dt}s)")

    elif args.mode in ("preview", "walk"):
        f0 = scene.frame_start if args.mode == "walk" else max(scene.frame_start, args.frame_start)
        f1 = scene.frame_end if args.mode == "walk" else min(scene.frame_end, args.frame_end)
        frames_dir = args.out_dir / ("walk_frames" if args.mode == "walk" else "preview_frames")
        frames_dir.mkdir(parents=True, exist_ok=True)
        # Fast high-quality JPEG intermediate for multi-frame video avoids PNG compression overhead & huge disk usage
        scene.render.image_settings.file_format = "JPEG"
        scene.render.image_settings.quality = 95
        # A single animation job keeps the static scene resident. Render only gaps
        # on resumption and promote each frame on its write-complete callback.
        scene.render.use_compositing = False
        scene.cycles.denoising_quality = "FAST"
        if args.samples <= 6:
            # The tiny subpixel octaves alias in motion. Preserve the
            # material and its measured scans, band-limit procedural detail.
            scene.cycles.use_adaptive_sampling = False
            scene.cycles.denoising_prefilter = 'FAST'
            for mat in bpy.data.materials:
                if not mat.node_tree: continue
                for nd in mat.node_tree.nodes:
                    if nd.type == 'TEX_NOISE':
                        freq = nd.inputs.get("Scale")
                        detail = nd.inputs.get("Detail")
                        if freq is not None and detail is not None and not freq.is_linked and not detail.is_linked:
                            cap = 3.0 if freq.default_value > 12.0 else 5.0
                            detail.default_value = min(detail.default_value, cap)
                    elif nd.type in ('BEVEL', 'AMBIENT_OCCLUSION'):
                        nd.samples = min(nd.samples, 2 if nd.type == 'BEVEL' else 1)
        scene.cycles.diffuse_bounces = 1
        scene.cycles.glossy_bounces = 1
        scene.cycles.max_bounces = 3
        scene.cycles.transparent_max_bounces = 18
        scene.render.filepath = str(frames_dir / "writing_####.jpg")
        def accept(scene, *unused):
            fr = scene.frame_current
            current = frames_dir / f"writing_{fr:04d}.jpg"
            out_jpg = frames_dir / f"frame_{fr:04d}.jpg"
            with current.open("rb") as check:
                check.seek(-2, 2)
                if check.read() != bytes([255,217]):
                    raise IOError(f"incomplete frame {fr}")
            current.replace(out_jpg)
            if (fr - f0) % 30 == 0 or fr == f1:
                elapsed = time.time() - t_ren0
                done_n = max(1, fr - first + 1)
                eta = elapsed / done_n * (f1 - fr)
                print(f"[{args.mode}] frame {fr}/{f1} | elapsed {elapsed:.1f}s | eta {eta:.1f}s", flush=True)
        bpy.app.handlers.render_write.append(accept)
        try:
            first = f0
            while first <= f1 and (frames_dir / f"frame_{first:04d}.jpg").is_file():
                first += 1
            if first <= f1:
                scene.frame_start, scene.frame_end = first, f1
                bpy.ops.render.render(animation=True)
        finally:
            bpy.app.handlers.render_write.remove(accept)
        out_mp4 = args.out_dir / ("walk_60s_1080p.mp4" if args.mode == "walk" else f"preview_{f0}_{f1}.mp4")
        _encode_mp4(str(frames_dir / "frame_%04d.jpg"), scene.render.fps, out_mp4, start_number=f0, n_frames=f1-f0+1)
        # Drop the intermediate sequence only after a full decode.
        if out_mp4.is_file() and out_mp4.stat().st_size > 50_000:
            for fr in range(f0, f1 + 1):
                (frames_dir / f"frame_{fr:04d}.jpg").unlink()
            try:
                frames_dir.rmdir()
            except OSError:
                pass
        rendered_files.append({"mp4": out_mp4.name, "frames": [f0, f1]})

    audit["render_seconds"] = round(time.time() - t_ren0, 2)
    audit["rendered"] = rendered_files
    audit["final_peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1)
    (args.out_dir / "scene_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"[{args.mode}] DONE in {audit['render_seconds']}s | Peak RSS {audit['final_peak_rss_mb']} MB")


if __name__ == "__main__":
    main()

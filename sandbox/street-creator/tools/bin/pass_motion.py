"""CPU-only sedan passage in a loaded street scene. No scene save or edits to existing films."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pov/look/scripts"))
import lighting_camera as lc

WHEELS = ("FL", "FR", "RL", "RR")
DIAGONAL = (1, -1, -1, 1)
PAVED = {f"{prefix}_{tag}" for prefix in ("street", "halo")
         for tag in ("asphalt", "junction_pad", "gutter")}
DOWN = Vector((0., 0., -1.))


def read(path):
    return json.loads(path.read_bytes())


def mesh(obj):
    data = obj.data
    data.calc_loop_triangles()
    xyz = np.empty(len(data.vertices) * 3, np.float32)
    indices = np.empty(len(data.loop_triangles) * 3, np.int32)
    data.vertices.foreach_get("co", xyz)
    data.loop_triangles.foreach_get("vertices", indices)
    m = np.asarray(obj.matrix_world)
    return xyz.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], indices.reshape(-1, 3)


def pavement(scene, bounds):
    points, faces = [], []
    offset = 0
    for obj in scene.objects:
        name = obj.name.split(".")[0]
        if obj.type != "MESH" or name not in PAVED:
            continue
        xyz, ids = mesh(obj)
        nearby = ((xyz[ids, :2].min(axis=1) <= bounds[1]) &
                  (xyz[ids, :2].max(axis=1) >= bounds[0])).all(axis=1)
        ids = ids[nearby]
        if len(ids):
            points.append(xyz)
            faces.append(ids + offset)
            offset += len(xyz)
    tree = BVHTree.FromPolygons(np.vstack(points).tolist(), np.vstack(faces).tolist(), all_triangles=True)

    def height(xy):
        hit, _, _, _ = tree.ray_cast(Vector((xy[0], xy[1], 100.)), DOWN, 200.)
        if hit is None:
            raise ValueError(f"Missing road below {xy}")
        return hit.z
    return height


def load_cars(scene, check):
    repo = Path(os.environ.get("EO_REPO_ROOT") or read(ROOT / "repo.local.json")["asset_root"])
    model = repo / check["asset"]
    receipt = read(model.parent / "fleet-v4.provenance.json")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    assert digest == receipt["bodies"]["sedan"]["lods"][0]["sha256"] == check["sha256"]
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(model), import_pack_images=True)
    bpy.context.view_layer.update()
    imported = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in imported if o.type == "MESH"]
    originals = [(o.name.split(".")[0], o.data, np.array(o.matrix_world), mesh(o)) for o in meshes]
    tyres = {name[6:8]: xyz for name, _, _, (xyz, _) in originals
             if name in [f"Wheel_{key}_Tyre" for key in WHEELS]}
    assert set(tyres) == set(WHEELS)
    pivots = {key: (xyz.min(0) + xyz.max(0))*.5 for key, xyz in tyres.items()}
    rear = (pivots["RL"] + pivots["RR"])*.5
    front = (pivots["FL"] + pivots["FR"])*.5
    assert abs(np.linalg.norm(rear-front) - check["wheelbase_m"]) < 1.e-5
    body = np.vstack([xyz for _, _, _, (xyz, _) in originals])
    count = sum(len(faces) for _, _, _, (_, faces) in originals)
    dims = np.ptp(body, axis=0)
    print("SEDAN", digest, count, "triangles", dims.tolist(), flush=True)
    # Blender drops two degenerate GLB triangles on import. Verify physical
    # dimensions against the accepted scene in addition to the source hash.
    source = read(ROOT / "render/atCrossing/place_01/car_scale.json")["vehicle"]
    assert np.allclose(dims, [source["width_m"],source["length_m"],source["height_m"]], atol=1e-5)
    for obj in imported:
        for collection in list(obj.users_collection):
            collection.objects.unlink(obj)

    actors = []
    for i in range(2):
        parts = []
        for name, data, transform, _ in originals:
            instance = bpy.data.objects.new(f"Passage_{i+1}_{name}", data)
            scene.collection.objects.link(instance)
            wheel = next((k for k in WHEELS if name.startswith(f"Wheel_{k}_")), None)
            parts.append((instance, wheel, name, transform))
        actors.append(parts)
    return actors, rear, pivots, tyres, np.stack([body.min(0), body.max(0)])


def transforms(record, rear, pivots):
    x, y, z, dx, dy, sx, sy, spin, steer, ticks = record
    normal = np.array([-sx, -sy, 1.])
    normal /= np.linalg.norm(normal)
    nose = np.array([dx, dy, dx*sx + dy*sy])
    nose /= np.linalg.norm(nose)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([np.cross(normal, nose), -nose, normal])
    pose[:3, 3] = np.array([x, y, z]) - pose[:3, :3] @ rear
    axes = {None: pose}
    for i, key in enumerate(WHEELS):
        center = Vector(pivots[key])
        lift = Matrix.Translation((0., 0., .002 * ticks * DIAGONAL[i]))
        rotation = Matrix.Rotation(steer if i < 2 else 0., 4, "Z")
        wheel = lift @ Matrix.Translation(center) @ rotation
        axes[key] = pose @ np.array(wheel @ Matrix.Translation(-center))
        axes[key + "_spin"] = pose @ np.array(
            wheel @ Matrix.Rotation(spin, 4, "X") @ Matrix.Translation(-center))
    return axes


def inspect(frame, sample, actors, rear, pivots, tyres, body, ground, camera, lens, eye_height):
    eye = np.array(sample[:3])
    direction = np.array(sample[3:6])
    if eye_height is not None:
        # Preserve the certified tracking path and its target, lowering each
        # camera to a fixed distance above the actual carriageway.
        target = eye + direction * np.linalg.norm(
            np.mean([a[:3] for a in sample[6]], axis=0) + [0., 0., .48] +
            np.array([*sample[6][0][3:5], 0.])*1.3 - eye)
        eye[2] = ground(eye[:2]) + eye_height
        direction = target - eye
        direction /= np.linalg.norm(direction)
    camera.location = eye
    camera.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler("XYZ")
    camera.data.lens = lens
    right = np.cross(direction, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    margins = []
    gaps = []
    for parts, record in zip(actors, sample[6]):
        axes = transforms(record, rear, pivots)
        for inst, wheel, name, original in parts:
            key = wheel
            if wheel and not name.endswith("_Caliper"):
                key = wheel + "_spin"
            inst.matrix_world = Matrix(axes[key] @ original)
        for key in WHEELS:
            matrix = axes[key + "_spin"]
            points = tyres[key] @ matrix[:3, :3].T + matrix[:3, 3]
            band = points[points[:, 2] < points[:, 2].min() + .075]
            gap = min(p[2] - ground(p[:2]) for p in band)
            gaps.append(float(gap))
        corners = np.array([[body[x,0],body[y,1],body[z,2]]
                            for x in (0,1) for y in (0,1) for z in (0,1)])
        world = corners @ axes[None][:3, :3].T + axes[None][:3, 3]
        ray = world-eye
        distance = ray @ direction
        x = (ray @ right) / distance * lens / 18.
        y = (ray @ up) / distance * lens / (18.*9/16)
        assert distance.min() > 0.5
        margins.append(float(max(abs(x).max(), abs(y).max())))
    assert max(abs(x) for x in gaps) < 0.005, (frame, gaps)
    assert max(margins) < 0.96, (frame, margins)
    bpy.context.view_layer.update()
    return dict(frame=frame, eye_xyz=eye.tolist(), direction=direction.tolist(),
                wheel_gap_m=gaps, max_ndc=max(margins))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=["CPU"], default="CPU")
    parser.add_argument("--frames", default="0,150,300")
    parser.add_argument("--width", type=int, default=896)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--eye-height", type=float)
    parser.add_argument("--drivers",type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--source-label", help="Bind the render to this cooked street patch")
    parser.add_argument("--sidecar", type=Path, help="Fresh motion sidecar under logs; requires --source-label")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    assert Path(args.output).name == args.output and args.output not in (".","..")
    source = Path(bpy.data.filepath).parent.resolve()
    assert source.parent.parent == (ROOT / "render").resolve() and source.name == "place_01"
    assert 1<=args.threads<=32
    audit = read(source / "scene_audit.json")
    export = Path(audit["export_dir"])
    if args.sidecar is not None:
        assert args.source_label
        sys.path.insert(0, str(ROOT / "bin"))
        from vehicle_inputs import check_sedan_motion
        check = check_sedan_motion(args.source_label, source, args.sidecar)
    else:
        check = read(ROOT.parent / "street-walks/checks/place_01.motion.json")
        assert hashlib.sha256((ROOT / "logs/pair-crossRefit-01.json").read_bytes()).hexdigest() == check["motion"]["source_sha256"]
    assert read(export / "metadata.json")["origin_game_xyz"] == check["origin"]
    accepted = read(ROOT / "render/atCrossing/place_01/car_scale.json")
    assert accepted["vehicle"]["sha256"] == check["sha256"]
    if args.source_label:
        expected = (ROOT / "check" / args.source_label / "place_01").resolve()
        assert expected.parent.parent == (ROOT / "check").resolve()
        assert read(expected / "cpu_verify.json")["verdict"] == "PASS"
        for name in ["street.glb","terrain_skirt.glb","horizon.glb","props.json",
                     "buildings.json","camera_path.json","frontage.json"]:
            assert (export / name).read_bytes() == (expected / name).read_bytes(), name
    else:
        assert (ROOT / accepted["source"]).resolve() == source
    data = check["motion"]
    frames = data["frames"]
    assert len(frames) == 301 and data["fps"] == 30
    selected = list(range(len(frames))) if args.frames == "all" else [int(i) for i in args.frames.split(",")]
    assert len(selected) == len(set(selected)) and all(0 <= i < len(frames) for i in selected)
    output = ROOT / "render" / args.output / "place_01"
    assert output != source and not (output / "scene.blend").exists()
    output.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.frame_set(check["frame"])
    cam = scene.camera
    cam.animation_data_clear()
    cam.data.animation_data_clear()
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.
    cam.data.shift_x = cam.data.shift_y = 0.
    lc.setup_cycles_and_agx(scene, device=args.device, samples=args.samples, adaptive_threshold=.04,
                            exposure=-2.52, width=args.width, height=round(args.width*9/16),
                            motion_blur=False, cpu_threads=args.threads)
    scene.render.use_compositing = False
    scene.render.fps = 30
    assert scene.cycles.device == "CPU" and scene.render.threads == args.threads
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 0
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.denoising_prefilter = "FAST"
    positions = np.array([a[:2] for f in frames for a in f[6]])
    ground = pavement(scene, (positions.min(axis=0)-20.,positions.max(axis=0)+20.))
    actors, rear, pivots, tyres, body = load_cars(scene, check)
    drivers,paint=[],[]
    if args.drivers:
        sys.path.insert(0,str(ROOT/'bin'))
        from ride_occupants import seat,paint_sedans
        paint=paint_sedans(actors)
        drivers=seat(actors,args.drivers,"sedan")
    # Current sidecars carry the exact grounded camera. Older checks
    # still accept the explicit adjustment when replaying their elevated view.
    grounded = data.get("eye_height_m")
    requested_height = args.eye_height
    if grounded is not None:
        assert requested_height is None or abs(requested_height-grounded) < 1e-6
        assert all(abs(f[2]-ground(f[:2])-grounded) < .001 for f in frames)
        requested_height = None
    records = []
    for index in selected:
        record = inspect(index, frames[index], actors, rear, pivots, tyres, body, ground,
                         cam, data["lens_mm"], requested_height)
        records.append(record)
        if args.check_only and index not in (0,150,300):
            continue
        print("POSE", index, "max_ndc", record["max_ndc"], "max_gap_mm",
              max(abs(x) for x in record["wheel_gap_m"])*1000., flush=True)
        if not args.check_only:
            file = output / f"frame_{index:04d}.png"
            if file.exists():
                raise FileExistsError(file)
            scene.render.filepath = str(file)
            start = time.monotonic()
            bpy.ops.render.render(write_still=True)
            print("RENDERED", file.name, round(time.monotonic()-start, 2), flush=True)
    result = dict(drivers=drivers,paint=paint,source=str(source.relative_to(ROOT)), export=str(export.relative_to(ROOT)),
                  geometry_sha256=hashlib.sha256((export/"street.glb").read_bytes()).hexdigest(),
                  asset=check["asset"], sha256=check["sha256"],
                  fps=data["fps"], lens_mm=data["lens_mm"], width=args.width, samples=args.samples,
                  eye_height_m=grounded if grounded is not None else args.eye_height, poses=records)
    report = "passage_check.json" if args.check_only else "passage.json"
    (output / report).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("PASS_MOTION_COMPLETE", len(records), flush=True)


if __name__ == "__main__":
    main()

"""CPU-only, distance-timed bus inspection in the certified Forest Hill scene."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pov/look/scripts"), str(ROOT / "pov/builder/scripts")]
import lighting_camera as lc
from cpu_verifier import load_glb_meshes

PLAYBACK = ROOT / "logs/route-crosscheck-playback-centerLock-curb6-03.json"
PLAYBACK_SHA = "81955c0048dc8f9c7123ef4655ec823234b08d4330d6567bade7412aac84f9bd"
PAVED = {"asphalt", "gutter", "junction_pad"}
WHEELS = ("FL", "FR", "RL", "RR")
DOWN = Vector((0., 0., -1.))
COUNT = 450


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mesh_data(obj):
    mesh = obj.data
    xyz = np.empty(len(mesh.vertices)*3, np.float32)
    mesh.vertices.foreach_get("co", xyz)
    m = np.asarray(obj.matrix_world)
    return xyz.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def surfaces(export):
    def tree(paths):
        points, faces, tags = [], [], []
        offset = 0
        for path in paths:
            for item in load_glb_meshes(export / path).values():
                if item["tag"].startswith("marking"):
                    continue
                points.append(item["pos"])
                faces.append(item["tris"] + offset)
                offset += len(item["pos"])
                tags.extend([item["tag"]]*len(item["tris"]))
        bvh = BVHTree.FromPolygons(np.vstack(points).tolist(), np.vstack(faces).tolist(), all_triangles=True)
        return bvh, tags

    road, tags = tree(["street.glb"])
    obstacles, _ = tree(["buildings_proxy.glb", "props_proxy.glb"])

    def ground(pos, tyre=False):
        hit, _, idx, _ = road.ray_cast(Vector((pos[0], pos[1], 100.)), DOWN, 200.)
        if hit is None or (tyre and tags[idx] not in PAVED):
            raise ValueError(f"Missing pavement at {pos}, tag {tags[idx] if hit else None}")
        return hit.z, tags[idx]

    return ground, obstacles


def import_bus(route):
    repo = Path(os.environ.get("EO_REPO_ROOT") or read(ROOT / "repo.local.json")["asset_root"])
    folder = repo / "public/assets/vehicles/city-bus"
    model = folder / "cityBus-lod0.glb"
    manifest = read(folder / "city-bus.provenance.json")
    digest = sha(model)
    assert digest == manifest["outputs"]["/assets/vehicles/city-bus/cityBus-lod0.glb"]["sha256"]
    assert digest == route["vehicle"]["sha256"]
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(model), import_pack_images=True)
    bpy.context.view_layer.update()
    objects = [obj for obj in bpy.data.objects if obj not in before]
    pivots = {k: np.array(next(o for o in objects if o.name.split(".")[0] == "Wheel_"+k)
                          .matrix_world.translation) for k in WHEELS}
    rear = (pivots["RL"] + pivots["RR"])*.5
    base = np.linalg.norm((pivots["FL"] + pivots["FR"])*.5 - rear)
    assert np.isclose(base, route["vehicle"]["wheelbase"], atol=1e-6)
    parts, tyres, extents = [], {}, []
    for obj in objects:
        if obj.type != "MESH":
            continue
        name = obj.name.split(".")[0]
        chain, parent = [], obj.parent
        while parent:
            chain.append(parent.name.split(".")[0])
            parent = parent.parent
        wheel = next((k for k in WHEELS if "Wheel_"+k in chain), None)
        spinning = wheel is not None and "Wheel_"+wheel+"_Spin" in chain
        parts.append((obj, np.array(obj.matrix_world), wheel, spinning))
        xyz = mesh_data(obj)
        extents.append(xyz)
        if name.startswith("Tyre_"):
            assert spinning
            tyres[name] = (wheel, xyz)
    assert set(tyres) == set(route["poses"][0]["tread_gap_m"])
    body = np.vstack(extents)
    assert np.allclose(np.ptp(body, axis=0), np.array(route["vehicle"]["body_extents"])[[0,2,1]], atol=1e-5)
    bounds = np.array([[x,y,z] for x in [body[:,0].min(),body[:,0].max()]
                       for y in [body[:,1].min(),body[:,1].max()]
                       for z in [body[:,2].min(),body[:,2].max()]])
    radii = {k: max(np.linalg.norm(xyz[:,1:] - pivots[k][1:], axis=1).max()
                    for wheel, xyz in tyres.values() if wheel == k) for k in WHEELS}
    for obj, _, _, _ in parts:
        obj.parent = None
    print("BUS", digest, len(parts), "parts", len(tyres), "tyres", radii, flush=True)
    return parts, tyres, pivots, rear, base, radii, bounds


def smooth(x, sigma):
    # Smooth only the camera, never the measured body trajectory.
    r = 3*sigma
    kernel = np.exp(-.5*(np.arange(-r, r+1)/sigma)**2)
    kernel /= kernel.sum()
    padded = np.pad(x, ((r,r),(0,0)), mode="edge")
    return np.column_stack([np.convolve(col, kernel, mode="valid") for col in padded.T])


def schedule(route, ground, pivots, base, radii, eye_height):
    samples = route["poses"]
    assert len(samples) == 435 and [p["index"] for p in samples] == list(range(len(samples)))
    xyz = np.array([p["rear_axle_xyz"] for p in samples])
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz[:,:2],axis=0),axis=1))]
    assert np.all(np.diff(distance) > 0.)
    stations = np.linspace(0.,distance[-1],COUNT)

    def interp(values):
        return np.interp(stations, distance, values)

    def columns(key):
        return np.column_stack([interp(col) for col in np.array([p[key] for p in samples]).T])

    position = columns("rear_axle_xyz")
    grade = columns("grade_xy")
    heading = np.array([p["heading_xy"] for p in samples])
    yaw = interp(np.unwrap(np.arctan2(heading[:,1],heading[:,0])))
    tangent = np.column_stack([np.cos(yaw),np.sin(yaw)])
    up = np.column_stack([-grade, np.ones(COUNT)])
    up /= np.linalg.norm(up,axis=1)[:,None]
    nose = np.column_stack([tangent,(tangent*grade).sum(axis=1)])
    nose /= np.linalg.norm(nose,axis=1)[:,None]
    basis = np.stack([np.cross(up, nose), -nose, up],axis=2)
    steering = np.radians(interp([p["steering_deg"] for p in samples]))
    roll = np.radians(interp([p["rear_roll_deg"] for p in samples]))
    travel = {k: interp([p["axle_suspension_m"][k] for p in samples]) for k in WHEELS}
    # Roll each wheel over the length of its own 3D path. The centerline
    # is horizontal chainage and undercounts travel on a grade. In a turn
    # the steered front axle also travels farther than the rear axle.
    spin = {}
    rear = .5*(pivots["RL"] + pivots["RR"])
    for k in WHEELS:
        local = np.tile(pivots[k] - rear, (len(stations),1))
        if k.startswith("R"):
            x,z = local[:,0].copy(),local[:,2].copy()
            local[:,0] = x*np.cos(roll) + z*np.sin(roll)
            local[:,2] = z*np.cos(roll) - x*np.sin(roll)
        hub = position + np.einsum("nij,nj->ni",basis,local)
        hub[:,2] += travel[k]
        ds = np.linalg.norm(np.diff(hub,axis=0),axis=1)
        assert np.all(ds > 0) and np.isfinite(ds).all()
        spin[k] = np.r_[0.,np.cumsum(ds)] / radii[k]
    # Follow the road ahead of the bus, rather than cutting across the
    # outside of the bend with a fixed longitudinal offset.
    lead = stations + 17.
    ahead = np.column_stack([np.interp(lead,stations,col) for col in position[:,:2].T])
    ahead += np.maximum(0.,lead-stations[-1])[:,None]*tangent[-1]
    direction = np.interp(lead,stations,yaw)
    right = np.column_stack([np.sin(direction),-np.cos(direction)])
    # Stay inside the two crossing poles, then ease across for a side view
    # once the bus clears the turnout.
    t = np.clip((stations-28.)/19., 0., 1.)
    offset = 2.2 + 4.3*t*t*(3.-2.*t)
    camera_xy = smooth(ahead + offset[:,None]*right, 8)
    heights = np.array([ground(xy)[0] for xy in camera_xy])
    eye = np.column_stack([camera_xy, smooth(heights[:,None],4)[:,0]+eye_height])
    target = position - 4.5*basis[:,:,1] + basis[:,:,2]
    return stations, position, basis, steering, roll, travel, spin, eye, target


def pose(i, bus, timeline, ground, obstacles, camera, lens):
    parts, tyres, pivots, rear, base, radii, bounds = bus
    stations, position, basis, steering, roll, travel, spin, eye, target = timeline
    body = np.eye(4)
    body[:3,:3] = basis[i]
    body[:3,3] = position[i] - basis[i] @ rear
    angles = {}
    # Each pair of dual tires shares one hub. Resolve axle roll against
    # the spinning treads on both sides of the road. Keeping only the
    # interpolated roll can leave one entire hub off the ground at a seam.
    axle_roll = roll[i]
    width = pivots["RL"][0] - pivots["RR"][0]
    assert abs(width) > 1.
    def seat(axle_roll):
        transforms = {(None,False): body}
        for k in WHEELS:
            pivot = Vector(pivots[k])
            if k.startswith("F"):
                turn = math.tan(steering[i])/base
                yaw = math.atan2(base*turn, 1.-pivots[k][0]*turn)
                angles[k] = math.degrees(yaw)
                axle = Matrix.Translation(pivot) @ Matrix.Rotation(yaw,4,"Z") @ Matrix.Translation(-pivot)
            else:
                axle = Matrix.Translation(Vector(rear)) @ Matrix.Rotation(axle_roll,4,"Y") @ Matrix.Translation(Vector(-rear))
            wheel = Matrix.Translation(pivot) @ Matrix.Rotation(spin[k][i],4,"X") @ Matrix.Translation(-pivot)
            transforms[k,False] = body @ np.asarray(axle)
            transforms[k,True] = body @ np.asarray(axle @ wheel)
            for moving in (False,True):
                transforms[k,moving][2,3] += travel[k][i]
        contacts = {}
        for name,(k,xyz) in tyres.items():
            m = transforms[k,True]
            verts = xyz @ m[:3,:3].T + m[:3,3]
            bottom = verts[verts[:,2] < verts[:,2].min()+.06]
            supports = (ground(v,True) for v in bottom)
            contacts[name] = max((z-v[2],tag) for v,(z,tag) in zip(bottom,supports))
        adjust = {k: max(contacts[name][0] for name,(wheel,_) in tyres.items() if wheel == k) for k in WHEELS}
        error = adjust["RR"] - adjust["RL"]
        adjust["RL"] = adjust["RR"] = max(adjust["RL"],adjust["RR"])
        gaps = {name: adjust[k]-contacts[name][0] for name,(k,_) in tyres.items()}
        return error, gaps, adjust, contacts, transforms

    # At a gutter the two outer treads can sit on a different grade.
    # Find the closest joint seating compatible with all six treads.
    fitted = seat(axle_roll)
    for _ in range(6):
        if abs(fitted[0]) < .000025:
            break
        axle_roll += fitted[0] / width
        fitted = seat(axle_roll)
    if max(fitted[1].values()) > .0119:
        low, high = roll[i], axle_roll
        fitted = seat(low)
        assert max(fitted[1].values()) < .012
        for _ in range(10):
            candidate = (low+high)*.5
            trial = seat(candidate)
            if max(trial[1].values()) < .0119:
                low, fitted = candidate, trial
            else:
                high = candidate
        axle_roll = low
    error, gaps, adjust, contacts, transforms = fitted
    assert abs(error) < .0045 and abs(axle_roll) < .1, (i, error, axle_roll)
    suspension = {k: travel[k][i]+adjust[k] for k in WHEELS}
    assert max(map(abs,adjust.values())) < .02 and max(map(abs,suspension.values())) < .075, (i,adjust,suspension)
    assert max(gaps.values()) < .012, (i,gaps)
    for k in WHEELS:
        for moving in (False, True):
            transforms[k,moving][2,3] += adjust[k]
    for obj,original,k,spinning in parts:
        obj.matrix_world = Matrix(transforms[k,spinning] @ original)
    # Check the camera center ray against the same prop and building proxies.
    sightline = Vector(target[i] - eye[i])
    hit, _, _, _ = obstacles.ray_cast(Vector(eye[i]), sightline.normalized(), sightline.length)
    assert hit is None, (i, "occluded camera", hit)
    camera.location = Vector(eye[i])
    camera.rotation_euler = Vector(target[i]-eye[i]).to_track_quat("-Z","Y").to_euler()
    camera.data.lens = lens
    bpy.context.view_layer.update()
    world = bounds @ body[:3,:3].T + body[:3,3]
    local = (world-eye[i]) @ np.array(camera.matrix_world)[:3,:3]
    depth = -local[:,2]
    ndc = np.abs(local[:,:2]/depth[:,None]) * (2.*lens / np.array([36.,36.*9/16]))
    assert depth.min() > 1 and ndc.max() < .96, (i,depth.min(),ndc.max())
    return dict(frame=i, distance_m=stations[i], rear_axle_xyz=position[i].tolist(),
                forward_xy=(-basis[i,:2,1] / np.linalg.norm(basis[i,:2,1])).tolist(),
                grade_xy=(-basis[i,:2,2] / basis[i,2,2]).tolist(),
                steering_deg=math.degrees(steering[i]), steering_by_wheel=angles,
                spin_rad={k:spin[k][i] for k in WHEELS}, rear_roll_deg=math.degrees(axle_roll),
                axle_suspension_m=suspension, tread_gap_m=gaps,
                ground_tags={name:tag for name,(_,tag) in contacts.items()},
                camera_xyz=eye[i].tolist(), target_xyz=target[i].tolist(),
                max_ndc=float(ndc.max()), nearest_depth_m=float(depth.min()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--background", type=Path, required=True)
    parser.add_argument("--playback", type=Path, default=PLAYBACK)
    parser.add_argument("--playback-sha256", default=PLAYBACK_SHA)
    parser.add_argument("--device", choices=["CPU"], required=True)
    parser.add_argument("--threads", type=int, choices=range(1,17), default=4)
    parser.add_argument("--output", default="busMotion")
    parser.add_argument("--frames", default="all")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--eye-height", type=float, default=1.65)
    parser.add_argument("--lens", type=float, default=30.)
    parser.add_argument("--drivers",type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    assert args.width > 0 and args.samples > 0 and args.lens > 0 and args.eye_height > 0
    source = args.background.resolve()
    if source.is_dir():
        source = source / "scene.blend"
    assert source == Path(bpy.data.filepath).resolve() and source.parent.name == "place_03"
    assert source.parent.parent.parent == ROOT / "render"
    export = Path(read(source.parent/"scene_audit.json")["export_dir"])
    assert read(export/"cpu_verify.json")["verdict"] == "PASS"
    playback = args.playback.resolve()
    assert playback.parent == ROOT / "logs" and sha(playback) == args.playback_sha256
    route = read(playback)
    assert route["site"] == "place_03"
    assert route["street_sha256"] == sha(export/"street.glb")
    assert route["body"]["body"]["outside_m2"] == 0.
    selected = list(range(COUNT)) if args.frames == "all" else [int(i) for i in args.frames.split(",")]
    assert len(set(selected)) == len(selected) and all(0 <= i < COUNT for i in selected)
    assert Path(args.output).name == args.output and args.output not in (".","..")
    output = ROOT / "render" / args.output / "place_03"
    assert output != source.parent and not (output / "scene.blend").exists()
    output.mkdir(parents=True,exist_ok=True)
    scene = bpy.context.scene
    scene.frame_set(809)
    camera = scene.camera
    camera.animation_data_clear()
    camera.data.animation_data_clear()
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.sensor_width = 36.
    camera.data.shift_x = camera.data.shift_y = 0.
    lc.setup_cycles_and_agx(scene, device=args.device, samples=args.samples, adaptive_threshold=.04,
                            exposure=-2.57, width=args.width, height=round(args.width*9/16),
                            motion_blur=False, cpu_threads=args.threads)
    scene.render.use_compositing = False
    scene.render.fps = 30
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 0
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.denoising_prefilter = "FAST"
    assert scene.cycles.device == "CPU" and scene.render.threads == args.threads
    ground, obstacles = surfaces(export)
    bus = import_bus(route)
    drivers=[]
    if args.drivers:
        sys.path.insert(0,str(ROOT/'bin'))
        from ride_occupants import seat
        drivers=seat([bus[0]],args.drivers,"bus")
    timeline = schedule(route,ground,bus[2],bus[4],bus[5],args.eye_height)
    records = []
    for i in selected:
        try:
            record = pose(i,bus,timeline,ground,obstacles,camera,args.lens)
        except Exception as e:
            raise ValueError(f"Bus frame {i} failed. {e}") from e
        records.append(record)
        if not args.check_only or i in (0,150,449):
            print("POSE",i,"max_ndc",record["max_ndc"],"max_gap_mm",
                  max(record["tread_gap_m"].values())*1000,flush=True)
        if not args.check_only:
            file = output / f"frame_{i:04d}.png"
            if file.exists():
                raise FileExistsError(file)
            scene.render.filepath = str(file)
            start = time.monotonic()
            bpy.ops.render.render(write_still=True)
            print("RENDERED",file.name,round(time.monotonic()-start,2),flush=True)
    report = dict(drivers=drivers,background=str(source.relative_to(ROOT)), export=str(export.relative_to(ROOT)),
                  playback=str(playback.relative_to(ROOT)), playback_sha256=args.playback_sha256,
                  street_sha256=route["street_sha256"], vehicle=route["vehicle"],
                  fps=30, width=args.width, samples=args.samples, lens_mm=args.lens, eye_height_m=args.eye_height,
                  poses=records)
    file = "bus_motion_check.json" if args.check_only else "bus_motion.json"
    (output/file).write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("BUS_MOTION_COMPLETE",len(records),flush=True)


if __name__ == "__main__":
    main()

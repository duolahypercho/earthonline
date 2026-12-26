"""Recheck the retained smoothB path on a fresh Forest Hill export, offline.

Run qa-py/bin/python -B bin/recheck_bus.py LABEL from the sandbox root.
Only a successful run creates logs/vehicle_second_look/LABEL. No rendering.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import shapely as sp

import route_crosscheck_station_treads as seats
from route_crosscheck_bus import Street, vehicle, footprints
from route_crosscheck_station import glb_parts
from swept_vehicle import length, load_glb_meshes, unit
from vehicle_motion import basis
from refresh_bus import refresh
import vehicle_inputs

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "logs/vehicle_second_look"
ORIGINAL = WORK / "smoothB"
PAVED = {"asphalt", "gutter", "junction_pad"}
WHEELS = ("FL", "FR", "RL", "RR")
FILES = ("street.glb", "horizon.glb", "props.json", "props_proxy.glb",
         "buildings_proxy.glb", "camera_path.json", "contract.json",
         "metadata.json", "network.json", "cpu_verify.json")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def file_name(kind, label):
    return f"route-crosscheck-{kind}-smoothB-{label}-03.json"


def write(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")


def source(kind):
    return ORIGINAL / file_name(kind, "sixWalks")


def route_check(street, q, h):
    # Recover the directed approach, bypass and departure by actual
    # geometry. A legal connector must link each pair in the current graph.
    lanes = {k: lane for k, lane in street.lanes.items()
             if lane["kind"] in ("Travel", "BusOnly", "Ramp", "Alley", "SharedYield")}
    options = []
    for a in street.arc:
        if not a["legal"] or a["movement"] == "UTurn":
            continue
        start, middle = a["from_lane_id"], a["to_lane_id"]
        if start not in lanes or middle not in lanes or lanes[middle]["kind"] != "BusOnly":
            continue
        if length(street.paths[start][0] - q[0]) > 5:
            continue
        for b in street.arc:
            end = b["to_lane_id"]
            if not b["legal"] or b["from_lane_id"] != middle or end not in lanes:
                continue
            if length(street.paths[end][-1] - q[-1]) > 5:
                continue
            path = np.vstack([street.paths[start], street.local(a["points_3d"]),
                              street.paths[middle], street.local(b["points_3d"]), street.paths[end]])
            line = sp.LineString(path)
            stations = sp.line_locate_point(line, sp.points(q))
            gaps = sp.distance(line, sp.points(q))
            if np.min(np.diff(stations)) < -.01 or stations[-1] - stations[0] < .95 * line.length:
                continue
            if np.min(np.sum(unit(np.diff(q, axis=0)) * h[:-1], axis=1)) < .98:
                continue
            ids = [start, middle, end]
            if gaps.max() > min(lanes[k]["width_m"] for k in ids)*.5:
                continue
            options.append(dict(lanes=ids, ways=[lanes[k]["way_id"] for k in ids],
                                arcs=[a["id"], b["id"]], peak_offset_m=float(gaps.max())))
    assert options, "No legal continuous approach, bypass and departure"
    return min(options, key=lambda c: c["peak_offset_m"])


def sweep(street, q, h, shape, wheels=False):
    tracks = footprints(q, h, shape)
    segments = np.stack([tracks[:-1], tracks[1:]], axis=2)
    if wheels:
        areas = sp.linestrings(segments)
    else:
        areas = sp.convex_hull(sp.multipoints(segments.reshape(len(q)-1, -1, 2)))
    assert sp.covers(street.allowed, areas).all(), "Sweep leaves allowed pavement"
    gaps = sp.distance(street.allowed.boundary, areas)
    assert gaps.min() > 0
    return dict(clearance_m=float(gaps.min()), outside_m2=0., intervals=len(q)-1,
                nearest_interval=int(np.unravel_index(gaps.argmin(), gaps.shape)[0]))


def fit(folder, label, stage, parts, record):
    # Use the original six-tread solver with a private output directory.
    field = seats.Surface(folder)
    with patch.object(seats, "root", stage), patch.object(seats, "glb_parts", return_value=parts), \
            patch.object(seats, "vehicle", return_value=(record,)):
        seats.contact(label, "smoothB", field=field)
    data = read(stage/"logs"/file_name("contacts", label))
    assert data["source"] == file_name("station", label)
    assert np.max(data["gaps_m"]) <= .012
    assert np.max(np.abs(data["suspension_m"])) <= .075
    assert set(np.ravel(data["ground_tags"])) <= PAVED
    return data, field


def playback(label, folder, logs, path, ground, upper):
    poses = []
    refs = ground["refs"]
    for i, (p, h) in enumerate(zip(path["rear_axles"], path["headings"])):
        poses.append(dict(index=i, rear_axle_xyz=p+[ground["rear_axle_z"][i]],
            heading_xy=h, grade_xy=ground["grade_xy"][i], steering_deg=ground["steer_deg"][i],
            rear_roll_deg=ground["rear_roll_deg"][i],
            axle_suspension_m={name.rsplit("_", 1)[-1]: value for name, value in zip(refs, ground["suspension_m"][i])},
            tread_gap_m=dict(zip(refs, ground["gaps_m"][i])),
            ground_tags=dict(zip(refs, ground["ground_tags"][i]))))
    def digest(kind):
        return sha(logs/file_name(kind, label))
    result = dict(label=label, site="place_03", vehicle=path["robot"], poses=poses,
                  motion_file=file_name("station", label), motion_sha256=digest("station"),
                  contact_sha256=digest("contacts"), overhang_sha256=digest("overhangs"),
                  street_sha256=sha(folder/"street.glb"),
                  minimum_vertical_clearance_m=min(x["margin_m"] for x in upper),
                  peak_steering_deg=max(abs(p["steering_deg"]) for p in poses), body=path["sweep"])
    write(logs/file_name("playback", label), result)
    # Exercise the actual reader without writing a production binding.
    with patch.object(vehicle_inputs, "LOGS", logs), patch.object(
            vehicle_inputs, "bus_proof_file", side_effect=lambda l, k="playback": logs/file_name(k, l)):
        assert vehicle_inputs.bus_source(label, folder)[1] == result
    return result


def schedule(route, field, pivots, parts, rear):
    # Match bus_motion's 30 fps distance clock and road-relative camera.
    poses = route["poses"]
    xyz = np.array([p["rear_axle_xyz"] for p in poses])
    chain = np.r_[0., np.cumsum(length(np.diff(xyz[:, :2], axis=0)))]
    assert np.all(np.diff(chain) > 0)
    stations = np.linspace(0., chain[-1], 450)

    def interp(values):
        return np.interp(stations, chain, values)

    def columns(key):
        return np.column_stack([interp(col) for col in np.array([p[key] for p in poses]).T])

    pos = columns("rear_axle_xyz")
    headings = np.array([p["heading_xy"] for p in poses])
    yaw = interp(np.unwrap(np.arctan2(headings[:, 1], headings[:, 0])))
    forward = np.column_stack([np.cos(yaw), np.sin(yaw)])
    matrix = basis(forward, columns("grade_xy"))
    roll = np.radians(interp([p["rear_roll_deg"] for p in poses]))
    steer = np.radians(interp([p["steering_deg"] for p in poses]))
    travel = {k: interp([p["axle_suspension_m"][k] for p in poses]) for k in WHEELS}
    tyres = {name: np.unique(faces.reshape(-1, 3), axis=0) for name, faces in parts
             if name.startswith("Tyre_")}
    spin = {}
    for k, pivot in pivots.items():
        local = np.broadcast_to(pivot-rear, pos.shape)
        if k.startswith("R"):
            local = Rotation.from_euler("z", -roll[:, None]).apply(local)
        hub = pos + np.einsum("nij,nj->ni", matrix, local)
        hub[:, 2] += travel[k]
        steps = length(np.diff(hub, axis=0))
        assert np.all(steps > 0)
        radius = max(length((v-pivot)[:, 1:]).max() for name, v in tyres.items() if name.endswith(k))
        spin[k] = np.r_[0., np.cumsum(steps)] / radius

    def smooth(x, sigma):
        weights = np.exp(-.5*(np.arange(-3*sigma, 3*sigma+1)/sigma)**2)
        weights /= weights.sum()
        return np.column_stack([np.convolve(np.pad(col, 3*sigma, mode="edge"), weights, mode="valid")
                                for col in x.T])

    lead = stations + 17.
    ahead = np.column_stack([np.interp(lead, stations, col) for col in pos[:, :2].T])
    ahead += np.maximum(0., lead-stations[-1])[:, None]*forward[-1]
    direction = np.interp(lead, stations, yaw)
    right = np.column_stack([np.sin(direction), -np.cos(direction)])
    t = np.clip((stations-28.)/19., 0., 1.)
    offset = 2.2 + 4.3*t*t*(3.-2.*t)
    xy = smooth(ahead + offset[:, None]*right, 8)
    floor = field.sample(xy)[0]
    eye = np.column_stack([xy, smooth(floor[:, None], 4)[:, 0]+1.65])
    assert np.min(eye[:, 2]-floor) > 1.
    target = pos + 4.5*matrix[:, :, 2] + matrix[:, :, 1]
    return pos, matrix, steer, roll, travel, spin, tyres, eye, target


def rolling(route, field, parts, pivots, reference):
    rear, meshes = parts
    pos, matrix, steer, roll, travel, spin, tyres, eye, target = schedule(
        route, field, pivots, meshes, rear)
    wheelbase = route["vehicle"]["wheelbase"]
    width = pivots["RL"][0] - pivots["RR"][0]
    assert width > 1.
    assert len(tyres) == 6
    maximum = dict(tread_gap_m=0., suspension_m=0., correction_m=0., axle_error_m=0.)
    for i, frame in enumerate(reference):
        assert np.allclose(pos[i], frame["rear_axle_xyz"], rtol=0., atol=1e-5)
        assert np.allclose(eye[i], frame["camera_xyz"], rtol=0., atol=1e-5)
        assert np.allclose(target[i], frame["target_xyz"], rtol=0., atol=1e-5)
        # The captured Blender hub axis is single precision. One 0.1 mrad
        # tolerance bounds the drift to <0.05 mm along the tyre skin.
        assert all(abs(spin[k][i] - frame["spin_rad"][k]) < 1e-4 for k in WHEELS)
        bands = {}
        for name, raw in tyres.items():
            k = name[-2:]
            pivot = pivots[k]
            wheel = Rotation.from_euler("x", -spin[k][i]).apply(raw-pivot) + pivot
            if k.startswith("F"):
                turn = np.tan(steer[i])/wheelbase
                yaw = np.arctan2(wheelbase*turn, 1.-pivot[0]*turn)
                wheel = Rotation.from_euler("y", -yaw).apply(wheel-pivot) + pivot
            bands[name] = wheel-rear

        def seat(angle):
            contacts = {}
            for name, wheel in bands.items():
                k = name[-2:]
                if k.startswith("R"):
                    wheel = Rotation.from_euler("z", -angle).apply(wheel)
                xyz = wheel @ matrix[i].T + pos[i]
                xyz[:, 2] += travel[k][i]
                bottom = xyz[xyz[:, 2] < xyz[:, 2].min()+.06]
                height, tags = field.sample(bottom[:, :2])
                assert set(field.tags[tags]) <= PAVED, (i, name)
                contacts[name] = float(np.max(height-bottom[:, 2]))
            adjust = {k: max(value for name, value in contacts.items() if name.endswith(k)) for k in WHEELS}
            error = adjust["RR"]-adjust["RL"]
            adjust["RL"] = adjust["RR"] = max(adjust["RL"], adjust["RR"])
            gap = max(adjust[name[-2:]]-value for name, value in contacts.items())
            return error, gap, adjust

        angle = roll[i]
        fitted = seat(angle)
        for _ in range(6):
            if abs(fitted[0]) < .000025:
                break
            angle += fitted[0]/width
            fitted = seat(angle)
        if fitted[1] > .0119:
            low, high = roll[i], angle
            fitted = seat(low)
            assert fitted[1] < .012
            for _ in range(10):
                candidate = (low+high)*.5
                trial = seat(candidate)
                if trial[1] < .0119:
                    low, fitted = candidate, trial
                else:
                    high = candidate
            angle = low
        error, gap, adjust = fitted
        correction = max(map(abs, adjust.values()))
        suspension = max(abs(travel[k][i] + adjust[k]) for k in WHEELS)
        assert abs(error) < .0045 and abs(angle) < .1 and gap < .012 and correction < .02 and suspension < .075, i
        for key, value in zip(maximum, (gap, suspension, correction, abs(error))):
            maximum[key] = max(maximum[key], value)
    return maximum, (pos, matrix, eye, target)


def overhangs(path, ground, field, parts):
    rear, meshes = parts
    points = np.vstack([v for name, v in meshes if not name.startswith("Tyre_")]) - rear
    names = np.repeat([n for n, v in meshes if not n.startswith("Tyre_")],
                      [len(v) for n, v in meshes if not n.startswith("Tyre_")])
    bank = field.tri[np.isin(field.tags, ["curb_top", "curb_top_red", "median", "sidewalk",
        "curb_ramp", "verge", "parking_lot", "driveway_apron", "bike_lane"])]
    tree = sp.STRtree(sp.polygons(bank[:, :, :2]))
    anchors = np.column_stack([path["rear_axles"], ground["rear_axle_z"]])
    matrices = basis(np.array(path["headings"]), np.array(ground["grade_xy"]))
    lo, hi = points.min(1), points.max(1)
    from scipy.spatial import ConvexHull
    cloud = points.reshape(-1, 3)
    hull = cloud[ConvexHull(cloud).vertices]
    rows = []
    for i, (anchor, matrix) in enumerate(zip(anchors, matrices)):
        outline = sp.convex_hull(sp.multipoints((hull @ matrix.T + anchor)[:, :2]))
        nearby = tree.query(outline, predicate="intersects")
        if not len(nearby):
            continue
        selected = (bank[nearby].reshape(-1, 3) - anchor) @ matrix
        # A vertical line through a bank point can intersect any height
        # of the model. Bound its local projection by the full height range.
        z = (hull @ matrix.T)[:, 2]
        bank_z = bank[nearby, :, 2] - anchor[2]
        pad = np.abs(matrix[2, :]) * max(z.max()-bank_z.min(), bank_z.max()-z.min()) + .01
        keep = np.all((lo <= selected.max(0)+pad) & (hi >= selected.min(0)-pad), axis=1)
        world = points[keep] @ matrix.T + anchor
        u, w = tree.query(sp.polygons(world[:, :, :2]), predicate="intersects")
        if not len(u):
            continue
        gap = world[u, :, 2].min(1) - bank[w, :, 2].max(1)
        j = int(gap.argmin())
        assert gap[j] > 0., (i, gap[j])
        rows.append(dict(index=i, margin_m=float(gap[j]), part_min_xyz=world[u[j]].min(0).tolist(),
                         bank_xyz=bank[w[j]].tolist(), samples=len(gap), part=str(names[keep][u[j]])))
    assert rows
    return rows


def camera(folder, timeline, parts):
    pos, matrix, eye, target = timeline
    rear, meshes = parts
    all_points = np.vstack([v.reshape(-1, 3) for _, v in meshes]) - rear
    bounds = np.array(np.meshgrid(*np.stack([all_points.min(0), all_points.max(0)]).T)).reshape(3, -1).T
    model = bounds @ matrix.transpose(0, 2, 1) + pos[:, None, :]
    forward = unit(target-eye)
    right = unit(np.cross(forward, [0., 0., 1.]))
    up = np.cross(right, forward)
    local = (model-eye[:, None]) @ np.stack([right, up, forward], axis=2)
    depth = local[:, :, 2]
    ndc = np.abs(local[:, :, :2]/depth[:, :, None])*60./np.array([36., 36.*9/16])
    assert depth.min() > 1. and ndc.max() < .96
    # Segment/triangle intersection against both real exported proxy sets.
    triangles = np.vstack([m["pos"][m["tris"]] for file in ("props_proxy.glb", "buildings_proxy.glb")
                           for m in load_glb_meshes(folder/file).values()]).astype(float)
    a, b, c = triangles.transpose(1, 0, 2)
    e1, e2 = b-a, c-a
    for i, (point, direction) in enumerate(zip(eye, target-eye)):
        p = np.cross(direction, e2)
        det = np.sum(e1*p, axis=1)
        idx = np.flatnonzero(np.abs(det) > 1e-10)
        offset = point-a[idx]
        q = np.cross(offset, e1[idx])
        u = np.sum(offset*p[idx], axis=1)/det[idx]
        v = (q@direction)/det[idx]
        t = np.sum(e2[idx]*q, axis=1)/det[idx]
        assert not np.any((u >= 0) & (v >= 0) & (u+v <= 1) & (t >= 0) & (t <= 1)), (i, "Occluded camera")
    return dict(frames=len(eye), max_ndc=float(ndc.max()), nearest_depth_m=float(depth.min()),
                proxy_triangles=len(triangles), occluded_center_rays=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    args = parser.parse_args()
    label = args.label
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", label):
        raise ValueError("Bad export label")
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    dest = WORK/label
    if dest.exists():
        raise FileExistsError(dest)
    folder = ROOT/"check"/label/"place_03"
    hashes = {k: sha(folder/k) for k in FILES}
    verdict = read(folder/"cpu_verify.json")
    assert verdict["verdict"] == "PASS" and not verdict["failures"]
    assert Path(verdict["export_dir"]).resolve() == folder.resolve()
    old = ROOT/"check/sixWalks/place_03"
    assert read(folder/"metadata.json")["origin_game_xyz"] == read(old/"metadata.json")["origin_game_xyz"]
    assert hashes["camera_path.json"] == sha(old/"camera_path.json")
    route = read(source("playback"))
    assert sha(old/"street.glb") == route["street_sha256"]
    assert sha(source("station")) == route["motion_sha256"]
    assert sha(source("contacts")) == route["contact_sha256"]
    assert sha(source("overhangs")) == route["overhang_sha256"]
    spin_check = read(ORIGINAL/"spin_check.json")
    assert spin_check["playback_sha256"] == sha(source("playback"))
    assert len(spin_check["poses"]) == 450
    assert spin_check["vehicle"] == route["vehicle"]
    assert spin_check["street_sha256"] == route["street_sha256"]
    assert len(route["poses"]) == 435
    path = read(source("station"))
    record, body, _, wheels = vehicle()
    assert record == route["vehicle"] == path["robot"]
    parts = glb_parts()
    rear, meshes = parts
    bus = Path(read(ROOT/"repo.local.json")["asset_root"])/"public/assets/vehicles/city-bus/cityBus-lod0.glb"
    assert sha(bus) == record["sha256"]
    payload = bus.read_bytes()
    gltf = json.loads(payload[20:20+struct.unpack_from("<I", payload, 12)[0]])
    pivots = {n["name"][-2:]: np.array(n["translation"]) for n in gltf["nodes"]
              if n.get("name") in ["Wheel_"+k for k in WHEELS]}
    assert set(pivots) == set(WHEELS)
    q, h = np.array(path["rear_axles"]), np.array(path["headings"])
    assert q.shape == h.shape == (435, 2) and np.allclose(length(h), 1.)
    assert np.array_equal(q, [p["rear_axle_xyz"][:2] for p in route["poses"]])
    assert np.array_equal(h, [p["heading_xy"] for p in route["poses"]])
    street = Street(label, 3)
    directed = route_check(street, q, h)
    print("DIRECTED", directed, flush=True)
    low = np.vstack([v.reshape(-1, 3) for n, v in meshes if not n.startswith("Tyre_")])
    low = low[low[:, 1]<.36][:, [2, 0]] - [rear[2], 0.]
    shape = np.asarray(sp.convex_hull(sp.multipoints(np.vstack([body, low]))).exterior.coords)[:-1]
    sweeps = dict(body=sweep(street, q, h, body), low_body=sweep(street, q, h, shape),
                  outer_wheels=sweep(street, q, h, wheels, True))
    print("SWEEP", sweeps, flush=True)
    assert all(sweeps[k]["clearance_m"] >= path["sweep"][k]["clearance_m"] - 1e-8 for k in sweeps)
    path.update(road=str(folder.relative_to(ROOT)), source=str(source("station").relative_to(ROOT)),
                source_sha256=sha(source("station")), sweep=sweeps,
                contact_outer_tyres=footprints(q, h, wheels).tolist(), directed=directed)
    with TemporaryDirectory(dir=WORK) as tmp:
        stage = Path(tmp)
        logs = stage/"logs"
        logs.mkdir()
        write(logs/file_name("station", label), path)
        ground, field = fit(folder, label, stage, parts, record)
        upper = overhangs(path, ground, field, parts)
        write(logs/file_name("overhangs", label), upper)
        fresh = playback(label, folder, logs, path, ground, upper)
        print("OVERHANG", len(upper), fresh["minimum_vertical_clearance_m"], flush=True)
        assert fresh["minimum_vertical_clearance_m"] >= route["minimum_vertical_clearance_m"] - 1e-8
        # The captured reference is valid only on its original street. Run
        # its full regression before carrying measured geometry deltas forward.
        original_field = seats.Surface(old)
        original_roll, _ = rolling(route, original_field, parts, pivots, spin_check["poses"])
        frames, change = refresh(route, fresh, original_field, field, parts, pivots, spin_check["poses"])
        print("ORIGINAL", original_roll, "REFRESH", change, flush=True)
        roll, timeline = rolling(fresh, field, parts, pivots, frames)
        camera_check = camera(folder, timeline, parts)
        print("ROLLING", roll, "CAMERA", camera_check, flush=True)
        assert hashes == {k: sha(folder/k) for k in FILES}
        report = dict(label=label, inputs=hashes, path=directed, rolling=roll, camera=camera_check,
                      source_playback_sha256=sha(source("playback")),
                      source_spin_sha256=sha(ORIGINAL/"spin_check.json"),
                      original_rolling=original_roll, geometry_refresh=change,
                      products={f.name: sha(f) for f in logs.iterdir()})
        write(logs/"recheck.json", report)
        logs.rename(dest)
        print("PASS", dest, flush=True)


if __name__ == "__main__":
    main()

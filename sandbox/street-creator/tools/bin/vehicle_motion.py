"""Generate the optional moving two-sedan proof with the original swept-axle data.

Run from the sandbox root with qa-py/bin/python -B bin/vehicle_motion.py.
Only the inspection sidecar is written. No scene or packet is rebuilt.
"""
from pathlib import Path
import argparse
import hashlib
import json
import struct

import numpy as np
import shapely as sp

from paired_passage import car, sweep
from swept_vehicle import DRIVE, Street, length, load_glb_meshes, normal, root, unit

from stage_walks import OUT as WALKS
PROOF = root / "logs/pair-crossRefit-01.json"
STILL = WALKS / "checks/place_01.json"
OUTPUT = WALKS / "checks/place_01.motion.json"
CAMERA_CHECK = root / "render/passageGrade/place_01/passage_check.json"
CAMERA_SHA256 = "1eb727e8698743b256a66a0edf916d00a2bb05fbecf0e419cb329303d80421f2"
EYE_HEIGHT = 1.65
FPS = 30
DURATION = 10
WHEELS = ("FL", "FR", "RL", "RR")


def checked_asset(asset):
    repo = Path(json.loads((root / "repo.local.json").read_bytes())["asset_root"])
    path = repo / asset["asset"]
    payload = path.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == asset["sha256"]
    doc = json.loads(payload[20:20 + struct.unpack_from("<I", payload, 12)[0]])
    by_name = {n["name"]: n for n in doc["nodes"]}
    meshes = load_glb_meshes(path)
    pivots, bands = [], []
    for code in WHEELS:
        wheel = by_name["Wheel_" + code]
        spin = by_name["Wheel_" + code + "_Spin"]
        tyre = by_name["Wheel_" + code + "_Tyre"]
        assert all(k not in node for node in (wheel, spin, tyre) for k in ("rotation", "scale", "matrix"))
        assert "translation" not in spin and "translation" not in tyre
        pivots.append(wheel["translation"])
        # The mesh helper returns Blender ENU axes. Restore body x, y up, z nose.
        points = meshes[tyre["name"]]["pos"][:, [0, 2, 1]] * [1, 1, -1]
        bands.append(points)
    pivots = np.array(pivots)
    rear = pivots[2:].mean(axis=0)
    assert abs(length(pivots[:2].mean(axis=0) - rear) - asset["wheelbase_m"]) < 1e-5
    assert np.allclose(rear, np.array(asset["rear_axle_local"])[[0, 2, 1]] * [1, 1, -1], atol=1e-5)
    return pivots, rear, bands


class Road:
    def __init__(self, folder, bounds):
        triangles = []
        for mesh in load_glb_meshes(folder / "street.glb").values():
            if mesh["tag"] not in DRIVE:
                continue
            f = mesh["pos"][mesh["tris"]]
            lo, hi = bounds
            nearby = ((f[:, :, :2].max(axis=1) >= lo) & (f[:, :, :2].min(axis=1) <= hi)).all(axis=1)
            triangles.extend(f[nearby])
        tri = np.array(triangles)
        edge = tri[:, 1:] - tri[:, :1]
        keep = abs(np.linalg.det(edge[:, :, :2])) > 1e-9
        self.first = tri[keep, 0]
        self.inverse = np.linalg.inv(edge[keep, :, :2])
        self.slope = edge[keep, :, 2]
        self.index = sp.STRtree(sp.polygons(tri[keep, :, :2]))

    def heights(self, xy):
        flat = xy.reshape(-1, 2)
        point, tri = self.index.query(sp.points(flat))
        coeff = np.einsum("ni,nij->nj", flat[point] - self.first[tri, :2], self.inverse[tri])
        valid = (coeff.min(axis=1) >= -1e-6) & (coeff.sum(axis=1) <= 1.000001)
        h = self.first[tri, 2] + (coeff * self.slope[tri]).sum(axis=1)
        out = np.full(len(flat), -np.inf)
        np.maximum.at(out, point[valid], h[valid])
        if not np.isfinite(out).all():
            raise ValueError(f"Missing road at {flat[~np.isfinite(out)][:3]}")
        return out.reshape(xy.shape[:-1])


def path_samples(proof):
    # The long first and last segments are straight tangent extensions.
    # The 321 intermediate headings were analytically sampled at 50 mm.
    a = np.array(proof["axle"])
    h = np.array(proof["direction"])
    assert a.shape == (2, len(h), 2) and len(h) > 2
    center = a.mean(axis=0)
    distance = np.r_[0., np.cumsum(length(np.diff(center, axis=0)))]
    s = np.linspace(0., distance[-1], FPS * DURATION + 1)
    angles = np.unwrap(np.arctan2(h[:, 1], h[:, 0]))
    theta = np.interp(s, distance, angles)
    heading = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    xy = np.stack([np.column_stack([np.interp(s, distance, column) for column in side.T])
                   for side in a])
    travel = np.concatenate([np.zeros((2, 1)), np.cumsum(length(np.diff(xy, axis=1)), axis=1)], axis=1)
    steer = np.arctan(proof["vehicle"]["wheelbase_m"] * np.gradient(theta, axis=0)
                      / np.gradient(travel, axis=1))
    assert np.max(abs(steer)) <= proof["max_steer_rad"] + 0.001
    return xy, heading, travel, steer


def basis(heading, grade):
    up = unit(np.column_stack([-grade, np.ones(len(grade))]))
    nose = unit(np.column_stack([heading, (heading * grade).sum(axis=1)]))
    return np.stack([np.cross(up, nose), up, nose], axis=2)


def fit(road, xy, heading, spin, steer, pivots, rear, bands, static=False):
    # Use the same spun and steered tread band as the shared agent shader.
    count = len(xy)
    wheel = []
    for i, band in enumerate(bands):
        x, y, z = band.T
        c, s = np.cos(spin[:, None]), np.sin(spin[:, None])
        height, ahead = y*c - z*s, y*s + z*c
        yaw = steer[:, None] if i < 2 else np.zeros((count, 1))
        side = x*np.cos(yaw) + ahead*np.sin(yaw)
        forward = ahead*np.cos(yaw) - x*np.sin(yaw)
        # Spin can move any point onto the bottom band. Retain the whole
        # contact band and extra samples before fitting the road datum.
        n = min(384, len(band))
        selected = np.argpartition(height, n - 1, axis=1)[:, :n]
        rows = np.arange(count)[:, None]
        if n < len(band):
            assert np.max(height[rows, selected], axis=1).min() > -0.24
        wheel.append(np.stack([side[rows, selected], height[rows, selected],
                               forward[rows, selected]], axis=2) + pivots[i] - rear)
    # The two cars share the same tyres. Group all contacts for fast batched rays.
    lengths = [w.shape[1] for w in wheel]
    points = np.concatenate(wheel, axis=1)
    splits = np.cumsum(lengths)[:-1]
    grade = np.zeros((count, 2))
    height = road.heights(xy) + rear[1]
    for _ in range(7):
        world = points @ basis(heading, grade).transpose(0, 2, 1)
        world += np.column_stack([xy, height])[:, None, :]
        gaps = road.heights(world[:, :, :2]) - world[:, :, 2]
        groups = np.split(gaps, splits, axis=1)
        sample = np.stack([g.argmax(axis=1) for g in groups], axis=1)
        sample += np.r_[0, splits]
        rows = np.arange(count)[:, None]
        support = world[rows, sample]
        residual = gaps[rows, sample]
        matrix = np.concatenate([support[:, :, :2] - xy[:, None, :], np.ones((count, 4, 1))], axis=2)
        step = (np.linalg.pinv(matrix) @ residual[:, :, None])[:, :, 0]
        grade += step[:, :2]
        height += step[:, 2]
    # One independent suspension mode remains after fitting the rigid plane.
    # The body-space travel is quantized in 2 mm increments. Verify all
    # four spun bands again, including the shifted wheel centers.
    diagonal = np.array([1., -1., -1., 1.])
    if static:
        # Static instances use world-vertical travel, without the animated
        # shader's 2 mm diagonal quantization. Recheck all four contacts.
        assert np.max(abs(residual)) < .025
        for i, section in enumerate(np.split(world, splits, axis=1)):
            section[:, :, 2] += residual[:, i, None]
        gaps = road.heights(world[:, :, :2]) - world[:, :, 2]
        measured = np.stack([g.max(axis=1) for g in np.split(gaps, splits, axis=1)], axis=1)
        assert abs(measured).max() < .0001
        return np.column_stack([xy, height]), grade, measured, residual
    ticks = np.rint((residual @ diagonal) / (4. * 0.002)).astype(int)
    assert max(abs(ticks)) <= 6
    for i, section in enumerate(np.split(points, splits, axis=1)):
        section[:, :, 1] += (ticks * 0.002 * diagonal[i])[:, None]
    world = points @ basis(heading, grade).transpose(0, 2, 1)
    world += np.column_stack([xy, height])[:, None, :]
    gaps = road.heights(world[:, :, :2]) - world[:, :, 2]
    measured = np.stack([g.max(axis=1) for g in np.split(gaps, splits, axis=1)], axis=1)
    assert abs(measured).max() < 0.003
    return np.column_stack([xy, height]), grade, measured, ticks


def checked_passage(street, proof):
    """Check each swept mirror envelope on the requested street."""
    xy, heading, travel, steer = path_samples(proof)
    regions = [sweep(p, heading, car(proof["vehicle"])) for p in xy]
    assert all(street.allowed.covers(p) for p in regions)
    gap = regions[0].distance(regions[1])
    edge = min(region.distance(street.allowed.boundary) for region in regions)
    assert gap > 0.3 and edge > 0.4
    return xy, heading, travel, steer, gap, edge


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check-label",help="Verify the approved motion against a second street export without writing it")
    parser.add_argument("--label",help="Build a fresh pair of inspection sidecars from this cooked export")
    parser.add_argument("--scene", type=Path, help="Optional assembled place_01 directory or scene.blend")
    parser.add_argument("--proof", type=Path, help="Explicit pair report, otherwise logs/pair-LABEL-01.json")
    parser.add_argument("--output-dir", type=Path, help="Fresh sidecars go to a subfolder of logs")
    args = parser.parse_args()
    verify = args.check_label
    fresh = args.label is not None
    if fresh:
        from vehicle_inputs import camera_digest, export, output_dir, pair_source
        from vehicle_check import sedan
        assert not verify and args.output_dir
        folder = export(args.label, 1, args.scene)
        source, proof = pair_source(args.label, args.proof)
        output = output_dir(args.output_dir)
        still = sedan(folder, source, proof)
    else:
        assert not (args.scene or args.output_dir or args.proof)
        source = PROOF
        proof = json.loads(PROOF.read_bytes())
        still = json.loads(STILL.read_bytes())
    assert proof["passage"] and still["sha256"] == proof["vehicle"]["sha256"]
    street = Street(args.label or verify or "facing", 1)
    assert np.allclose(street.origin, still["origin"], atol=1e-6)
    xy, heading, travel, steer, gap, edge = checked_passage(street, proof)
    print("passage", travel[:, -1], "body gap", gap, "road clearance", edge, flush=True)
    pivots, rear, bands = checked_asset(proof["vehicle"])
    road = Road(street.folder, (xy.min(axis=(0, 1)) - 5., xy.max(axis=(0, 1)) + 5.))
    spin = travel / rear[1]
    fits = [fit(road, xy[i], heading, spin[i], steer[i], pivots, rear, bands) for i in range(2)]
    for axle, grade, residual, ticks in fits:
        print("tread residual range (mm)", np.min(residual)*1000, np.max(residual)*1000, "grades", grade.min(axis=0), grade.max(axis=0))
    # Use the front tracking path at the same eye height as the filmed view.
    center = np.mean([fit[0] for fit in fits], axis=0)
    forward = np.column_stack([heading, np.zeros(len(heading))])
    lateral = np.column_stack([normal(heading), np.zeros(len(heading))])
    eyes = center + 10.75*forward + 1.35*lateral
    aim = center + 1.3*forward + [0.,0.,0.48]
    lens = 31.
    folder = street.folder if verify or fresh else root / "check/curb6/place_01"
    assert json.loads((folder/"cpu_verify.json").read_bytes())["verdict"] == "PASS"
    camera_road = Road(folder, (eyes[:,:2].min(axis=0)-1., eyes[:,:2].max(axis=0)+1.))
    eyes[:,2] = camera_road.heights(eyes[:,:2]) + EYE_HEIGHT
    # The Blender BVH casts in f32. Verify the independently reconstructed
    # path first, then store the exact readback vectors from the checked scene.
    if fresh:
        # Reconstruct the same camera in the newly seated grade. Only the
        # legacy mode consumes the historical Blender readback receipt.
        look = unit(aim-eyes)
    else:
        receipt = CAMERA_CHECK.read_bytes()
        assert hashlib.sha256(receipt).hexdigest() == CAMERA_SHA256
        checked = json.loads(receipt)
        assert checked["sha256"] == still["sha256"] and checked["eye_height_m"] == EYE_HEIGHT
        assert checked["lens_mm"] == lens and checked["fps"] == FPS
        rows = checked["poses"]
        assert [row["frame"] for row in rows] == list(range(len(eyes)))
        filmed = np.array([row["eye_xyz"] for row in rows])
        look = np.array([row["direction"] for row in rows])
        assert np.max(np.abs(eyes-filmed)) < 0.00005
        assert np.max(np.abs(look-unit(aim-filmed))) < 0.000005
        eyes = filmed
        camera_hash = CAMERA_SHA256
    right = unit(np.cross(look,[0.,0.,1.]))
    camera_up = np.cross(right,look)
    extents = []
    for axle, grade, residual, ticks in fits:
        # Conservative full-size corners, with the actual chassis orientation.
        shape = car(proof["vehicle"])
        corners = np.array([[lateral, z, ahead] for ahead, lateral in shape
                            for z in [-rear[1], proof["vehicle"]["height_m"]-rear[1]]])
        xyz = corners @ basis(heading,grade).transpose(0,2,1) + axle[:,None,:]
        ray = xyz - eyes[:,None,:]
        depth = np.einsum("ijk,ik->ij",ray,look)
        assert depth.min() > 0.5
        x = np.einsum("ijk,ik->ij",ray,right) / depth * lens / 18.
        y = np.einsum("ijk,ik->ij",ray,camera_up) / depth * lens / (18.*9/16)
        extents.append([abs(x).max(),abs(y).max()])
    print("camera framing",np.max(extents,axis=0),"ticks",np.unique(np.concatenate([f[3] for f in fits])))
    assert np.max(extents) < 0.95
    frames = []
    for i in range(len(heading)):
        actors = []
        for j,(axle,grade,residual,ticks) in enumerate(fits):
            actors.append([*axle[i], *heading[i], *grade[i], spin[j,i], steer[j,i], int(ticks[i])])
        frames.append([*eyes[i], *look[i], actors])
    motion = dict(fps=FPS, lens_mm=lens, frames=frames, distance_m=travel[:,-1].tolist(),
        eye_height_m=EYE_HEIGHT, camera_sha256=camera_digest(frames) if fresh else camera_hash,
        clearance_m=edge, between_cars_m=gap,
        max_tread_error_m=max(abs(f[2]).max() for f in fits),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    if fresh:
        motion.update(street_sha256=still["proof"]["street_sha256"],camera_source="grounded-tracking")
        static = output / "place_01.json"
        static.write_text(json.dumps(still,indent=2,allow_nan=False)+"\n")
        destination = output / "place_01.motion.json"
        destination.write_text(json.dumps(dict(still,motion=motion),separators=(",",":"),allow_nan=False)+"\n")
        print(static, destination, len(frames), "frames")
        return
    still["motion"] = motion
    if verify:
        assert still==json.loads(OUTPUT.read_bytes()),"Drive, suspension or camera changed since certification"
        print("MATCH", verify)
    else:
        OUTPUT.write_text(json.dumps(still, separators=(",",":"), allow_nan=False) + "\n")
    print(OUTPUT.name, len(frames), "frames", OUTPUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()

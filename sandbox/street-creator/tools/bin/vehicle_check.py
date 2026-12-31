"""Extract the accepted static vehicle poses into playback-local ENU sidecars."""
from pathlib import Path
import gzip
import json
import math

BOX = Path(__file__).resolve().parents[1]
WALKS = BOX.parent / "street-walks"
AXLES = ("FL", "FR", "RL", "RR")


def source(rel):
    return json.loads((BOX / rel).read_bytes())


def record(site, body, proof, frames, eye, facing, lens, poses):
    place = f"place_{site:02}"
    with gzip.open(WALKS / "patches" / place / "street.eo.json.gz") as stream:
        patch = json.load(stream)
    asset = proof.get("vehicle", proof)
    sidecar = dict(version=1, origin=patch["origin"], body=body, asset=asset["asset"],
                   sha256=asset["sha256"], wheelbase_m=asset["wheelbase_m"],
                   frame=frames, eye_xyz=eye, forward_xyz=facing, lens_mm=lens, poses=poses)
    if "transverse_extent_gap_m" in proof:
        sidecar["transverse_extent_gap_m"] = proof["transverse_extent_gap_m"]
    dest = WALKS / "checks" / f"{place}.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(sidecar, indent=2, allow_nan=False) + "\n")
    print(dest.name, body, len(poses), "vehicles")


def pose(item, suspension, steer=0.0, roll=0.0):
    return dict(rear_axle_xyz=item["rear_axle_xyz"], grade_xy=item["grade_xy"],
                forward_xy=item.get("forward_xy", item.get("heading_xy")),
                suspension_m=[suspension[k] for k in AXLES],
                steering_deg=steer, rear_roll_deg=roll)


def sedan_points(asset, suspension):
    """Recover every rigid and suspended model vertex, including the mirrors."""
    import struct
    import numpy as np
    from vehicle_inputs import digest

    path = Path(source("repo.local.json")["asset_root"]) / asset["asset"]
    assert digest(path) == asset["sha256"]
    payload = path.read_bytes()
    end = 20 + struct.unpack_from("<I", payload, 12)[0]
    gltf = json.loads(payload[20:end])
    buffer = memoryview(payload)[end + 8:]
    points = []

    def visit(index, parent, lift):
        node = gltf["nodes"][index]
        assert not any(k in node for k in ("scale", "rotation", "matrix"))
        offset = parent + np.array(node.get("translation", [0., 0., 0.]))
        if node["name"] in {"Wheel_" + key for key in AXLES}:
            lift = suspension[AXLES.index(node["name"][6:])]
        if "mesh" in node:
            for primitive in gltf["meshes"][node["mesh"]]["primitives"]:
                acc = gltf["accessors"][primitive["attributes"]["POSITION"]]
                view = gltf["bufferViews"][acc["bufferView"]]
                assert acc["componentType"] == 5126 and acc["type"] == "VEC3"
                assert view.get("byteStride", 12) == 12 and "sparse" not in acc
                start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
                v = np.frombuffer(buffer, "<f4", 3*acc["count"], start).reshape(-1,3)
                points.append((v + offset, lift))
        for child in node.get("children", []):
            visit(child, offset, lift)

    for index in gltf["scenes"][gltf.get("scene", 0)]["nodes"]:
        visit(index, np.zeros(3), 0.)
    return points


def framing(positions, eye, direction, lens):
    import numpy as np
    direction = direction / np.linalg.norm(direction)
    right = np.cross(direction, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    ray = positions - eye
    depth = ray @ direction
    assert depth.min() > .5
    ndc = np.column_stack([ray @ right, ray @ up]) / depth[:,None] * lens / [18., 10.125]
    assert np.max(abs(ndc)) < .95
    return float(np.max(abs(ndc)))


def sedan(folder, proof_file, proof):
    """Re-seat the approved entrance pose on the current pavement."""
    import numpy as np
    from vehicle_motion import Road, basis, checked_asset, fit
    from vehicle_inputs import provenance, read

    asset = proof["vehicle"]
    pivots, rear, bands = checked_asset(asset)
    if "inspection" in proof:
        # Preserve the independently photographed, stationary reference.
        reference = proof["inspection"]
        xy = np.asarray(reference["rear_axles_xy"])
        heading = np.asarray([reference["heading_xy"]])
        assert xy.shape == (2, 2) and heading.shape == (1, 2)
        assert abs(np.linalg.norm(xy[1]-xy[0])-proof["lane_spacing_m"]) < 1e-5
        assert abs((xy[1]-xy[0])@heading[0]) < 1e-5
    else:
        xy = np.array(proof["axle"])[:, 1]
        heading = np.array(proof["direction"])[1:2]
    assert abs(np.linalg.norm(heading)-1.) < 1.e-6
    road = Road(folder, (xy.min(axis=0)-6., xy.max(axis=0)+6.))
    path = read(folder / "camera_path.json")
    frame = path["frames"][1469]
    assert frame["frame"] == 1469 and frame["hit_ok"] and path["sensor_width_mm"] == 36.
    eye = frame["eye_xyz"]
    direction = np.array(frame["look_dir"])
    lens = path["focal_length_mm"]
    lateral = np.array([-heading[0,1], heading[0,0], 0.])
    poses, extents = [], []
    for point in xy:
        axle, grade, gaps, travel = fit(road, point[None,:], heading, np.zeros(1),
                                         np.zeros(1), pivots, rear, bands, static=True)
        poses.append(dict(rear_axle_xyz=axle[0].tolist(), grade_xy=grade[0].tolist(),
                          forward_xy=heading[0].tolist(), suspension_m=travel[0].tolist(),
                          steering_deg=0., rear_roll_deg=0.))
        rotation = basis(heading, grade)[0]
        vertices = np.vstack([(v-rear) @ rotation.T + axle[0] + [0.,0.,lift]
                              for v,lift in sedan_points(asset, travel[0])])
        transverse = vertices @ lateral
        extents.append((float(transverse.min()), float(transverse.max())))
        framing(vertices, eye, direction, lens)
    extents.sort()
    gap = extents[1][0]-extents[0][1]
    assert gap > .3
    return dict(version=1, origin=read(folder / "metadata.json")["origin_game_xyz"],
                body="sedan", asset=asset["asset"], sha256=asset["sha256"],
                wheelbase_m=asset["wheelbase_m"], frame=1469, eye_xyz=eye,
                forward_xyz=direction.tolist(), lens_mm=lens, poses=poses,
                transverse_extent_gap_m=gap, proof=provenance(folder,proof_file))


def bus(folder, label):
    from vehicle_inputs import bus_source, provenance, read
    source_file, route, previous = bus_source(label, folder)
    row = route["poses"][96]
    # Preserve the approved wide view relative to the current rear axle.
    offset = row["rear_axle_xyz"][2]-previous["rear_axle_xyz"][2]
    return dict(version=1, origin=read(folder / "metadata.json")["origin_game_xyz"],
                body="cityBus", asset=previous["asset"], sha256=previous["sha256"],
                wheelbase_m=previous["wheelbase_m"], frame=96,
                eye_xyz=[64, -67, 15.3+offset], forward_xyz=[4, 15, -9.9], lens_mm=40,
                poses=[pose(row, row["axle_suspension_m"], row["steering_deg"], row["rear_roll_deg"])],
                proof=provenance(folder,source_file))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", help="Cooked street label for a fresh static check")
    parser.add_argument("--site", type=int, choices=(1,3))
    parser.add_argument("--proof", type=Path, help="Optional validated sedan pair report")
    parser.add_argument("--scene", type=Path, help="Optional matching assembled scene")
    parser.add_argument("--output-dir", type=Path, help="Fresh output subfolder under logs")
    args = parser.parse_args()
    if args.label:
        from vehicle_inputs import export, output_dir, pair_source
        assert args.site and args.output_dir
        folder = export(args.label, args.site, args.scene)
        if args.site == 1:
            from vehicle_motion import Street, checked_passage
            file, proof = pair_source(args.label, args.proof)
            checked_passage(Street(args.label,1), proof)
            record = sedan(folder, file, proof)
        else:
            assert args.proof is None
            record = bus(folder, args.label)
        dest = output_dir(args.output_dir) / f"place_{args.site:02}.json"
        dest.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
        print(dest, record["body"], len(record["poses"]), "vehicles")
        return
    assert not (args.site or args.proof or args.scene or args.output_dir)
    legacy()


def legacy():
    pair = source("render/atCrossing/place_01/car_scale.json")
    cam = pair["camera"]["frame_1469"]
    tilt, _, yaw = cam["rotation"]
    forward = [-math.sin(tilt)*math.sin(yaw), math.sin(tilt)*math.cos(yaw), -math.cos(tilt)]
    record(1, "sedan", pair, 1469, cam["eye"], forward, cam["lens_mm"],
           [pose(item, item["suspension_m"]) for item in pair["poses"]])

    bus = source("render/busFinalWide/place_03/bus_96.json")
    survey = next(p for p in source("render/busScale/place_03/probe_raw03.json")
                  if p["index"] == bus["index"])
    assert survey["xy"] == bus["rear_axle_xyz"][:2] and survey["floor_z"] == bus["rear_axle_xyz"][2]
    assert survey["grade"] == bus["grade_xy"] and survey["heading"] == bus["heading_xy"]
    assert survey["suspension"] == bus["axle_suspension_m"] and survey["gaps"] == bus["tread_gap_m"]
    # The station index labels this proof. Its camera comes from the accepted
    # busFinalWide invocation, independent of the pedestrian timeline.
    record(3, "cityBus", bus, bus["index"], [64, -67, 15.3], [4, 15, -9.9], 40,
           [pose(bus, bus["axle_suspension_m"], bus["steering_deg"], survey["rear_roll_deg"])])


if __name__ == "__main__":
    main()

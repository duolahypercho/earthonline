"""Derive a native single-bus playback sidecar from a complete checked Blender trajectory."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT.parent / "street-walks/checks"
WHEELS = ["FL", "FR", "RL", "RR"]


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checked", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=CHECKS / "place_03.motion.json")
    ap.add_argument("--label",help="Bind a completed 450-frame proof to a fresh street label")
    ap.add_argument("--scene",type=Path,help="Optional matching scene directory or scene.blend")
    ap.add_argument("--output-dir",type=Path,help="Fresh output subfolder under logs")
    args = ap.parse_args()
    proof = read(args.checked)
    folder = ROOT / proof["export"]
    assert folder.name == "place_03"
    assert digest(folder/"street.glb") == proof["street_sha256"]
    assert read(folder/"cpu_verify.json")["verdict"] == "PASS"
    source = ROOT / proof.get("playback","logs/route-crosscheck-playback-centerLock-curb6-03.json")
    assert source.resolve().parent == ROOT / "logs"
    assert digest(source) == proof["playback_sha256"]
    route = read(source)
    assert proof["vehicle"] == route["vehicle"] and proof["street_sha256"] == route["street_sha256"]
    if args.label:
        from vehicle_inputs import export, output_dir, bus_proof_file
        from vehicle_check import bus
        assert args.output_dir and args.output == CHECKS / "place_03.motion.json"
        expected = export(args.label, 3, args.scene)
        assert expected.resolve() == folder.resolve()
        assert source == bus_proof_file(args.label)
        if args.scene:
            scene = args.scene.resolve()
            if scene.name == "scene.blend":
                scene = scene.parent
            background = (ROOT / proof["background"]).resolve()
            assert (background.parent if background.name == "scene.blend" else background) == scene
        static = bus(folder, args.label)
        dest = output_dir(args.output_dir)
        args.output = dest / "place_03.motion.json"
    else:
        assert not (args.output_dir or args.scene)
        static = read(CHECKS / "place_03.json")
    assert static["body"] == "cityBus" and static["sha256"] == route["vehicle"]["sha256"]
    assert static["origin"] == read(folder/"metadata.json")["origin_game_xyz"]
    rows = proof["poses"]
    assert len(rows) == 450 and proof["fps"] == 30
    frames = []
    for i, row in enumerate(rows):
        assert i == row["frame"] and row["max_ndc"] < .96 and row["nearest_depth_m"] > 1.
        assert max(row["tread_gap_m"].values()) < .012
        eye = row["camera_xyz"]
        direction = [x-y for x,y in zip(row["target_xyz"],eye)]
        travel = [row["axle_suspension_m"][key] for key in WHEELS]
        spin = [row["spin_rad"][key] for key in WHEELS]
        values = [*eye,*direction,*row["rear_axle_xyz"],*row["forward_xy"],*row["grade_xy"],
                  math.radians(row["steering_deg"]),math.radians(row["rear_roll_deg"]),*travel,*spin]
        assert len(values) == 23 and all(map(math.isfinite, values))
        frames.append(values)
    if args.label:
        checked_static = dict(static)
        assert route["label"] == args.label and source == bus_proof_file(args.label)
    first = rows[0]
    static.update(frame=0, eye_xyz=frames[0][:3], forward_xyz=frames[0][3:6], lens_mm=proof["lens_mm"])
    static["poses"] = [dict(rear_axle_xyz=first["rear_axle_xyz"], grade_xy=first["grade_xy"],
                            forward_xy=first["forward_xy"], suspension_m=frames[0][15:19],
                            steering_deg=first["steering_deg"], rear_roll_deg=first["rear_roll_deg"])]
    static["motion"] = dict(format="cityBus-v1", fps=30, lens_mm=proof["lens_mm"],
                            source_sha256=proof["playback_sha256"], street_sha256=proof["street_sha256"],
                            checked_sha256=digest(args.checked), distance_m=rows[-1]["distance_m"],
                            clearance_m=route["body"]["body"]["clearance_m"], frames=frames)
    if args.label:
        (dest / "place_03.json").write_text(json.dumps(checked_static,allow_nan=False,indent=2)+"\n")
    else:
        assert args.output.resolve().parent in (CHECKS, args.checked.resolve().parent)
    args.output.write_text(json.dumps(static,allow_nan=False,separators=(",",":"))+"\n")
    print(args.output, len(frames), "frames", digest(args.output))


if __name__ == "__main__":
    main()

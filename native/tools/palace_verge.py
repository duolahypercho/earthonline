#!/usr/bin/env python3
"""Reproduce the eastern Palace path comparison, including the low grass edge.

From native/ run
    python3 tools/palace_verge.py assets
    python3 tools/palace_verge.py poses --out bench-out/verge/cameras.json
    python3 tools/palace_verge.py pairs --before bench-out/verge/off --after bench-out/verge/on

Use the generated cameras with --shots in fresh release processes on both
sides. Keep --play-look --palace-garden --palace-event-hall fixed and toggle
--no-palace-verge against --palace-verge. Inspect the PNGs after the checks.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

NATIVE = Path(__file__).resolve().parents[1]
SCALES = {
    "worn_asphalt": 2.0, "clean_asphalt": 2.1, "leafy_grass": 2.0,
    "withered_grass": 2.0, "park_dirt": 3.0, "granite_wall": 1.9,
    "asphalt_04": 4.04, "seaside_rock": 2.0,
    "road_damaged": 2.2, "gravel_floor_03": 2.5,
}
OFF, ON = "--no-palace-verge", "--palace-verge"


def require(ok, issue):
    if not ok:
        raise ValueError(issue)


def poses(only, walk_frames=False):
    # Keep the five original palace-garden cameras usable in a clean checkout.
    east = dict(name="east", eye=[-2439.6, 2.6, -2770], look_at=[-2446, 1.55, -2782],
                fov=69, weather="clear", time_of_day=16.2)
    cloudy = dict(weather="overcast", time_of_day=12.6)
    views = [
        east,
        # Ground-relative eye inside the right edge, looking across the seam.
        dict(name="east-low", geo_eye=dict(lat=37.8030511, lon=-122.4471135,
             height_m=0.85, heading=4, pitch=-23, fov=58), weather="clear", time_of_day=16.2),
        dict(east, name="east-overcast", weather="overcast"),
        dict(name="walk", geo_eye=dict(lat=37.80306014, lon=-122.44712634,
             height_m=1.7, heading=352.55, pitch=-9, fov=64), day_of_year=150, **cloudy),
        dict(name="approach", geo_eye=dict(lat=37.80346711, lon=-122.44706455,
             height_m=1.7, heading=253.64, pitch=-9, fov=64), day_of_year=150, **cloudy),
        dict(name="baker", eye=[-2427.2, 5.12, -2771], look_at=[-2436, 2.05, -2783],
             fov=68, **cloudy),
        dict(name="detail", eye=[-2544.2, 2.4, -2828], look_at=[-2564, 5.6, -2829.2],
             fov=62, **cloudy),
    ]
    if walk_frames:
        # Approximate viewpoints for checking the upper sidewalk, reed
        # bed and retained water edge. No surveyed camera positions.
        views = [
            dict(name=name, geo_eye=dict(lat=lat, lon=lon, height_m=h, heading=bearing,
                 pitch=pitch, fov=fov), weather="clear", time_of_day=13.4, day_of_year=150)
            for name, lat, lon, h, bearing, pitch, fov in (
                ("entry", 37.80314632, -122.44701451, 1.63, 339, -9, 56),
                ("bend", 37.80338527, -122.44718163, 1.55, 337, -13, 61),
                ("coping", 37.80306188, -122.44715207, 1.48, 349, -16, 57),
            )
        ]
    if only is not None:
        keys = [s.strip() for s in only.split(",") if s.strip()]
        views = [v for v in views if any(k in v["name"] for k in keys)]
        require(views, f"No cameras match {only!r}")
    return views


def assets(root):
    from PIL import Image

    manifest = json.loads((NATIVE / "assets/cc0-manifest.json").read_text())
    materials = {a["id"]: a for a in manifest["assets"]}
    for name, metres in SCALES.items():
        material = materials[name]
        require(material["licence"] == "CC0-1.0", f"{name} licence changed")
        require(material["size_m"] == [metres, metres], f"{name} expected {metres} m repeat")
        files = {f["role"]: f for f in material["files"]}
        for role in ("albedo", "normal", "arm", "height"):
            record = files[role]
            path = root / record["path"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            require(digest == record["sha256"], f"SHA-256 mismatch for {path}")
            with Image.open(path) as image:
                require(image.size == (4096, 4096), f"{path} has size {image.size}")
        print(f"{name}  {metres:g} × {metres:g} m  4 verified maps at 4096 × 4096")


def capture(folder, pose, flag):
    from PIL import Image

    name = pose["name"]
    path = folder / f"{name}.json"
    meta = json.loads(path.read_text())
    require(meta["mode"] == "shots" and meta["input"] == pose, f"{path} unexpected camera input")
    require(meta["build"]["profile"] == "release" and meta["switches"]["play_look"],
            f"{path} requires release --play-look")
    require(meta["settle"]["settled"] and meta["taa"]["converged"], f"{path} unsettled")
    args = list(meta["command_line"])
    for switch in ("--play-look", "--palace-garden", "--palace-event-hall", flag):
        require(args.count(switch) == 1, f"{path} expected {switch}")
    for switch in ("--no-palace-garden", "--no-palace-event-hall", "--no-palace-approach",
                   "--no-palace-cinematic", "--no-palace-of-fine-arts", ON if flag == OFF else OFF):
        require(switch not in args, f"{path} conflicting {switch}")
    args.remove(flag)
    # Output folders and filtered recaptures can differ. The input pose itself
    # was checked above, independently of the camera list's file name.
    for option in ("--out", "--shots", "--shots-only"):
        if option in args:
            i = args.index(option)
            del args[i:i + 2]
    with Image.open(folder / f"{name}.png") as image:
        require(image.format == "PNG" and image.size == (meta["width"], meta["height"]),
                f"{path} PNG dimensions or format disagree")
        image.verify()
    return meta, args


def pairs(args):
    require(args.before.resolve() != args.after.resolve(), "Use two separate capture directories")
    for log in args.gpu_log:
        with log.open(errors="replace") as lines:
            require(any(re.search(r"cc0: [1-9]\d* sets at 4096 px on the GPU", s) for s in lines),
                    f"{log} no 4096 px CC0 residency message")
        print(f"{log}  4096 px CC0 arrays resident")
    for pose in poses(args.shots_only, args.walk_frames):
        name = pose["name"]
        before, left = capture(args.before, pose, OFF)
        after, right = capture(args.after, pose, ON)
        require(left == right, f"{name} executable or settings differ")
        for key in ("width", "height", "resolved", "time_of_day", "weather",
                    "water_clock_s", "cloud_clock_s", "daylight"):
            require(before[key] == after[key], f"{name} mismatched {key}")
        for section, keys in (("taa", ("frames", "rule")), ("sky", ("weather",)),
                              ("build", ("commit", "checkout_commit")),
                              ("switches", ("ground_plan_scale", "height_scale", "msaa"))):
            for key in keys:
                require(before[section][key] == after[section][key], f"{name} mismatched {section}.{key}")
        print(f"{name}  {after['width']} × {after['height']}  {after['weather']}  "
              f"{after['time_of_day']} h  {after['taa']['frames']} frames")
    print("Capture settings matched. Inspect the edge, planting, wear and shadows in both images.")


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="action", required=True)
    scans = commands.add_parser("assets")
    scans.add_argument("--root", type=Path,
                       default=Path(os.environ.get("EO_CC0_ROOT") or NATIVE.parent / "external/cc0"))
    cameras = commands.add_parser("poses")
    cameras.add_argument("--out", type=Path, required=True)
    compare = commands.add_parser("pairs")
    compare.add_argument("--before", type=Path, required=True)
    compare.add_argument("--after", type=Path, required=True)
    compare.add_argument("--gpu-log", type=Path, action="append", default=[])
    for cmd in (cameras, compare):
        cmd.add_argument("--walk-frames", action="store_true", help="Use the three daylight entrance and bank views")
        cmd.add_argument("--shots-only", help="Comma-separated camera name substrings, as in eo-app")
    args = cli.parse_args()
    try:
        if args.action == "poses":
            views = poses(args.shots_only, args.walk_frames)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(views, indent=2) + "\n")
            print(args.out, ", ".join(v["name"] for v in views))
        elif args.action == "assets":
            assets(args.root)
        else:
            pairs(args)
    except (OSError, ImportError, ValueError, KeyError, SyntaxError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()

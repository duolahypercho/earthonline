#!/usr/bin/env python3
"""Render San Francisco from native/. Pass eo-app overrides after --."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from capture_round import gated


COMMON = """
    --play-look --quality high --photoreal --cine-camera --anamorphic
    --cinematic-reflections --lens-flare --lens-halation --rt-contact --wet-surfaces
    --cc0-4k --shadow-map 4096 --street-pbr --road-wear --pavement-age
    --crack-weeds --leaf-fall --street-life 2 --grime 2 --drip-grime
    --crowd --npc-life --npc-hero --shop-light 2 --shop-patrons --vehicle-occupants
    --pigeons --game-cinematic --matte-lane-paint
""".split()

# Moving cameras follow the fixed game coordinates of the standard play streets.
# The street creator set uses geographic coordinates and follows its solved pavement.
STILLS = """
    --white-posts --stucco-wear --roof-bitumen --rt-shadows --rt-reflect
    --glass-rt --traced-windows --car-rt --taa --taa-polish --render-scale 1
    --streetscape --surveyed-frontages --sidewalk-blend --streetscape-look
    --real-paving --driveway-cuts --bikeways --bike-lane-green --bike-separators --width 2560 --height 1072
""".split()
PLAY_STREETS = """
    --global-patina --global-gi --hybrid-reflect --structure-weather --far-city
    --stucco-wear --roof-bitumen --taa --taa-polish --render-scale 1
""".split()


def fixed_shots(paths):
    """Pin the camera above one solution when the other changes the grade."""
    result = []
    for path in paths:
        frame = json.loads(path.read_text(encoding="utf-8"))
        pose = dict(frame["input"])
        if "geo_eye" in pose:
            stand = pose.pop("geo_eye")
            pose.update(eye=frame["resolved"]["eye"], yaw=stand["heading"],
                        pitch=stand["pitch"], fov=stand["fov"])
        result.append(pose)
    return result


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stills", "details", "motion"))
    parser.add_argument("--binary", default="./target/release/eo-app")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--match", type=Path, nargs="+", metavar="SHOT.json",
                        help="reuse resolved positions from still manifests in a different output folder")
    parser.add_argument("--dry-run", action="store_true")
    sep = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:sep])
    out = args.out or Path("target/sf-cinematic") / args.mode
    if args.mode == "stills":
        source, flags = ["--shots", "tools/critic/cards/sf-cinematic.shots.json"], STILLS
    elif args.mode == "details":
        source = ["--shots", "tools/critic/cards/sf-cinematic.details.json"]
        flags = PLAY_STREETS + [
            "--white-posts", "--traced-windows", "--glass-rt", "--rt-reflect",
            "--car-rt", "--width", "3840", "--height", "1608",
        ]
    else:
        source = ["--clip", "tools/critic/cards/sf-cinematic.clips.json"]
        flags = PLAY_STREETS + ["--width", "1920", "--height", "804"]
    if args.match:
        if args.mode == "motion":
            parser.error("--match needs still manifests")
        if any(p.resolve().parent == out.resolve() for p in args.match):
            parser.error("use a separate output folder for the comparison")
        try:
            poses = fixed_shots(args.match)
        except (KeyError, OSError, TypeError, ValueError) as error:
            parser.error(f"could not read shot manifest ({error})")
        fixed = out / "fixed.shots.json"
        if not args.dry_run:
            out.mkdir(parents=True, exist_ok=True)
            fixed.write_text(json.dumps(poses, indent=2) + "\n", encoding="utf-8")
        source = ["--shots", str(fixed.resolve())]
    cmd = gated([args.binary, *source, *COMMON, *flags, *argv[sep + 1:], "--out", str(out)])
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return 0
    return subprocess.run(cmd, cwd=Path(__file__).resolve().parents[2]).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

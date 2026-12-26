#!/usr/bin/env python3
"""Open one native Earth Online street patch without attaching to the game."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
import walk_checks

HERE = Path(__file__).resolve().parent
BOX = HERE.parent / "street-sandbox"


def verify(street):
    path = HERE / "patches" / f"place_{street:02}"
    manifest = json.loads((path / "manifest.json").read_bytes())
    if path.name != manifest["id"] or (path / "terrain_skirt.glb").exists():
        raise ValueError("Unexpected patch path or terrain override")
    for file, checksum in manifest["sha256"].items():
        if file != Path(file).name or hashlib.sha256((path / file).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Check failed for {file}")
    return path, manifest


def open_street(street, args, *, vehicle=False, motion=False):
    path, manifest = verify(street)
    if vehicle:
        suffix = ".motion.json" if motion else ".json"
        proof = HERE / "checks" / f"place_{street:02}{suffix}"
        if not proof.is_file():
            raise ValueError(f"No vehicle inspection for street {street}.")
        walk_checks.verify(proof, manifest["source_sha256"],
                           manifest.get("vehicle_sha256", {}).get(proof.name))
    if not (BOX / "bin" / "native_capture.py").is_file():
        raise ValueError("Keep the street-sandbox folder beside street-walks for the native player.")
    creator = "creator" in manifest
    native = BOX / ("creator/native" if creator else "native")
    binary = native / "target/release/examples/street_frame"
    if not os.access(binary, os.X_OK):
        raise ValueError("The native sandbox needs the compiled street_frame example in " + str(binary.parent))
    asset_root = os.environ.get("EO_REPO_ROOT")
    if not asset_root:
        if not (BOX / "repo.local.json").is_file():
            raise ValueError("Set EO_REPO_ROOT to the Earth Online asset checkout.")
        asset_root = json.loads((BOX / "repo.local.json").read_bytes())["asset_root"]
    root = Path(asset_root).resolve()
    if not (root / "native" / "Cargo.toml").is_file():
        raise ValueError("Set EO_REPO_ROOT to the Earth Online asset checkout. Missing native/Cargo.toml at " + str(root))
    cache = BOX / "render" / "native-cache"
    cache.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-B", str(BOX / "bin" / "native_capture.py"),
           "--wait", str(args.wait), "--", "--out", str(cache),
           "--play", "--ground", "--signals", "--trees", "--facades",
           "--street-root", str(root)]
    if creator:
        cmd.insert(3, "--creator")
    if vehicle:
        cmd.extend(["--vehicle-check", str(proof)])
    if args.near_only:
        cmd.append("--no-horizon")
    if args.scans:
        cmd.extend(["--cc0-root", str(root / "external" / "cc0")])
    if args.check_only:
        cmd.append("--check-only")
    cmd.append(str(path / "street.eo.json.gz"))
    print(f"\n{manifest['name']} · {manifest['cross']}    {manifest['input_bytes']/1048576:.1f} MiB of local geometry and controls", flush=True)
    if not args.check_only and motion:
        label = "Bend test" if street == 1 else "Bus turnout"
        print(f"{label}    Space pause    ← and → seek    Home replay    R guide    Esc close", flush=True)
    elif not args.check_only and vehicle:
        print("Vehicle inspection    Drag look    Space resume guide    Home start    Esc close", flush=True)
    elif not args.check_only:
        print("WASD walk    Drag look    R return to guide    Space pause or resume    ← / → jump 5 s    Home start    Esc close", flush=True)
    code = subprocess.call(cmd, env=dict(os.environ, EO_REPO_ROOT=str(root)))
    if code == 75:
        print("The shared GPU is in use. Open index.html for the recorded walkthrough or try again later.")
    if code == 0 and args.check_only:
        print("Patch, camera and vehicle geometry verified." if vehicle else "Patch and camera path verified.")
    return code


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("street", nargs="?", type=int, choices=range(1, 7))
    ap.add_argument("--motion", action="store_true", help="Follow the two sedans on street 1 or the bus on street 3")
    ap.add_argument("--vehicle-check", action="store_true",
                    help="Inspect a measured, stationary vehicle on the selected street")
    ap.add_argument("--scans", action="store_true", help="Enable the optional 4K material pack")
    ap.add_argument("--near-only", action="store_true", help="Skip the distant hills and skyline")
    ap.add_argument("--check-only", action="store_true", help="Verify the patch and camera without a window")
    ap.add_argument("--wait", type=int, default=15, help="Maximum seconds to wait for the shared GPU")
    args = ap.parse_args()
    if args.wait < 1:
        ap.error("--wait must be positive")
    if args.motion and (args.street not in (1, 3) or args.vehicle_check):
        ap.error("Use --motion with street 1 or 3 instead of --vehicle-check")
    if args.vehicle_check and args.street is None:
        ap.error("--vehicle-check needs a street number")
    if args.street:
        return open_street(args.street, args, vehicle=args.vehicle_check or args.motion, motion=args.motion)
    print("\n  Earth Online    /    San Francisco streets\n")
    static = set()
    for i in range(1, 7):
        data = json.loads((HERE / "patches" / f"place_{i:02}" / "manifest.json").read_bytes())
        inspection = f"place_{i:02}.json"
        if inspection in data.get("vehicle_sha256", {}) and (HERE / "checks" / inspection).is_file():
            static.add(f"v{i}")
        key = f"V{i}" if f"v{i}" in static else "  "
        print(f"    {i}   {key}   {data['name']:<14} {data['cross']}")
    while True:
        mode = "4K scans" if args.scans else "lightweight"
        pick = input(f"\n  {mode}    1–6 walk    V + number inspect    M1 cars    M3 bus\n  Q switch textures    Return close    ").strip().lower()
        if pick == "q":
            args.scans = not args.scans
            continue
        if not pick:
            return 0
        vehicle = pick in static or pick in ("m1", "m3")
        if vehicle or pick in tuple("123456"):
            street = int(pick[-1])
            code = open_street(street, args, vehicle=vehicle, motion=pick in ("m1", "m3"))
            if code not in (0, 75):
                print(f"Unable to load street {street}. The renderer returned {code}.")
        else:
            print("Choose a street number or one of the available letter and number pairs.")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        sys.exit(0)
    except (FileNotFoundError, ValueError, OSError, KeyError) as exc:
        print(f"Cannot open local sandbox. {exc}", file=sys.stderr)
        sys.exit(1)

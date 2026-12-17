#!/usr/bin/env python3
"""Build, pin, check, push and fetch the cars' imperfection textures (Docs/CAR-MATERIALS-PLAN.md, step CM3).

`make_wear_textures.py` makes two tileable 4096 x 4096 RGBA PNGs from four CC0 ambientCG scans
(dust, road specks, run-off streaks, fingerprints) and three generated sets (dried rain spots,
stone chips, swirl scratches with their direction). They are shared by every car and read through
object-space projection (the imperfections layer), so they are not per body.

They are not in the repository (Docs/ASSET-STORE.md): they sit beside the CM8 masks, under
`wear/` in the folder EO_VEHICLE_MASKS_ROOT names (else the git-ignored external/vehicle-masks/),
and are kept in the asset store that EO_ASSET_REMOTE names, each at sha256/<sha256>. The tracked
pin lists them (bytes and SHA-256 per file); a checkout without them draws every car without
the layer's textures.

Writes (from the repository root):
  external/vehicle-masks/wear/wear-scan.png, wear-marks.png        (or under EO_VEHICLE_MASKS_ROOT)
  native/eo-agents/data/vehicle-wear-textures.json                 (the pin, read by eo-agents automotive/wear.rs)
  native/eo-agents/data/vehicle-wear-textures.provenance.json

Usage:
  python3 scripts/assets/enhance-vehicles/build_wear.py --build --python <python with numpy and OpenImageIO> --scans <folder>
  python3 scripts/assets/enhance-vehicles/build_wear.py --check
  EO_ASSET_REMOTE=<store> python3 scripts/assets/enhance-vehicles/build_wear.py --push
  EO_ASSET_REMOTE=<store> python3 scripts/assets/enhance-vehicles/build_wear.py --fetch

`--scans` is a folder holding the four ambientCG `<asset>_4K-PNG_Opacity.png` maps (from each
asset's 4K-PNG zip; make_wear_textures.py lists them). The pinned Blender 4.5.3's own Python has
numpy and OpenImageIO. `--check` makes nothing: it checks the pin and the provenance against each
other and the generator, and the files that are present against the pin (absent ones are counted);
it exits 1 on drift. `--push` uploads the pinned files (checked first); `--fetch` downloads them and
refuses a mismatch. Both use rclone.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_masks import ROOT, asset_remote, file_sha, masks_root, matches, rclone_bin, rel  # noqa: E402

HERE = Path(__file__).resolve().parent
MAKE = HERE / "make_wear_textures.py"
PIN = ROOT / "native" / "eo-agents" / "data" / "vehicle-wear-textures.json"
PROVENANCE = PIN.with_name("vehicle-wear-textures.provenance.json")
ROOT_REL = "external/vehicle-masks"
ROOT_ENV = "EO_VEHICLE_MASKS_ROOT"
SUBDIR = "wear"
FILES = {"scan": "wear-scan.png", "marks": "wear-marks.png"}
STORE = ("Not in the repository. Get the textures from the asset store that EO_ASSET_REMOTE names (a local folder or an "
         "rclone remote; Docs/ASSET-STORE.md), where each file is kept by its SHA-256 at sha256/<sha256>: "
         "`EO_ASSET_REMOTE=<store> python3 scripts/assets/enhance-vehicles/build_wear.py --fetch` copies and checks them "
         f"into {ROOT_ENV} (else {ROOT_REL}), under {SUBDIR}/. Or make them again with `--build`. Without them every car is drawn "
         "without the imperfections layer's textures")
PACKING = {
    "file": "4096 x 4096 RGBA, 8 bits per channel, linear (not sRGB); each tiles; read by object-space projection from three sides",
    "wear-scan.png": {
        "R": "dust (ambientCG SurfaceImperfections015 Opacity), rank-equalised: a threshold at 1 - c shows a share c",
        "G": "road-spray specks (ambientCG SurfaceImperfections019 Opacity), rank-equalised",
        "B": "run-off streaks, vertical in the tile (ambientCG SurfaceImperfections003 Opacity), rank-equalised",
        "A": "dried rain spots (generated): 0 none, else 1 - 0.99 x the spot's rank; discs of 1.37-2.74 mm covering 0.25 of the tile at rank 1",
    },
    "wear-marks.png": {
        "R": "fingerprints and smudges (ambientCG Fingerprints002 Opacity), rank-equalised",
        "G": "stone chips (generated): 0 none, else 1 - 0.99 x the chip's rank",
        "B": "swirl scratch direction (generated): 0.5 + 0.5 x cos(2t) x m, t the scratch's direction, m = 1 - 0.9 x its rank",
        "A": "swirl scratch direction (generated): 0.5 + 0.5 x sin(2t) x m; no scratch is (0.5, 0.5)",
    },
}


def files_of_pin() -> list[dict]:
    pin = json.loads(PIN.read_text())
    out = []
    for key, name in FILES.items():
        f = pin["files"][key]
        if f["path"] != f"{SUBDIR}/{name}" or len(f["sha256"]) != 64:
            raise SystemExit(f"{rel(PIN)}: refused entry {f}")
        int(f["sha256"], 16)
        out.append(f)
    return out


def build(python: str, scans: Path, staging: Path) -> int:
    staging.mkdir(parents=True, exist_ok=True)
    report_path = staging / "report.json"
    r = subprocess.run([python, "-I", str(MAKE), "--scans", str(scans), "--out", str(staging), "--report", str(report_path)],
                       stdout=subprocess.DEVNULL)
    if r.returncode != 0:
        raise SystemExit(f"make_wear_textures.py failed ({r.returncode})")
    report = json.loads(report_path.read_text())
    version = subprocess.run([python, "-I", "-c", "import sys; print(sys.version.split()[0])"], capture_output=True, text=True, check=True).stdout.strip()
    dest = masks_root() / SUBDIR
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    for key, name in FILES.items():
        shutil.copyfile(staging / name, dest / name)
        files[key] = dict(path=f"{SUBDIR}/{name}", sha256=file_sha(dest / name), bytes=(dest / name).stat().st_size)
    pin = dict(generated_by=rel(Path(__file__)), root=ROOT_REL, root_env=ROOT_ENV, store=STORE, size=report["size"], packing=PACKING, files=files)
    prov = dict(
        schemaVersion=1,
        asset="vehicle-wear-textures",
        name="The cars' tileable imperfection textures (CM3): dust, road specks, run-off streaks, rain spots, fingerprints, stone chips, swirls",
        licence=("CC0 1.0 for the four scanned masks (ambientCG, by Lennart Demes; https://docs.ambientcg.com/license/); "
                 "the rain spots, chips and swirls are generated here (original work of the Earth Online contributors)"),
        thirdPartyContent=True,
        sources=report["scans"],
        location=f"not in the repository: {ROOT_REL}/{SUBDIR}/ (or {ROOT_ENV}), from the asset store by SHA-256 (--fetch)",
        generator=rel(Path(__file__)),
        generatorSha256=file_sha(Path(__file__)),
        recipeSha256={rel(MAKE): file_sha(MAKE)},
        python=version,
        numpy=report["numpy"],
        openimageio=report["oiio"],
        seed=report["seed"],
        generated=report["channels"],
        consumer=f"{rel(PIN)} (eo-agents automotive/wear.rs, registration); no shader reads the textures yet",
        outputs=files,
    )
    PIN.write_text(json.dumps(pin, indent=1) + "\n")
    PROVENANCE.write_text(json.dumps(prov, indent=1) + "\n")
    print(f"wrote {dest}/ and {rel(PIN)}, {rel(PROVENANCE)}")
    return 0


def check() -> int:
    if not (PIN.is_file() and PROVENANCE.is_file()):
        print(f"{rel(PIN)} or {rel(PROVENANCE)} is missing")
        return 1
    pin, prov = json.loads(PIN.read_text()), json.loads(PROVENANCE.read_text())
    bad = []
    if (pin.get("root"), pin.get("root_env"), pin.get("store"), pin.get("packing")) != (ROOT_REL, ROOT_ENV, STORE, PACKING):
        bad.append(f"{rel(PIN)}: root, root_env, store or packing is not this script's")
    if prov.get("outputs") != pin.get("files"):
        bad.append("provenance and pin differ")
    if prov.get("recipeSha256") != {rel(MAKE): file_sha(MAKE)}:
        bad.append(f"{rel(MAKE)} is not the script that made the textures")
    root, present, absent = masks_root(), 0, 0
    for f in files_of_pin():
        p = root / f["path"]
        if not p.exists():
            absent += 1
        elif matches(p, f):
            present += 1
        else:
            bad.append(f"{p}: drifted from {rel(PIN)}")
    for b in bad:
        print(b)
    print(f"vehicle wear textures: {present} files present and correct, {absent} not fetched, in {root / SUBDIR}")
    print("vehicle wear textures: " + ("in step" if not bad else "DRIFT"))
    return 1 if bad else 0


def push() -> int:
    remote, rclone, root = asset_remote(), rclone_bin(), masks_root()
    files = files_of_pin()
    for f in files:
        if not matches(root / f["path"], f):
            raise SystemExit(f"{root / f['path']} is missing or differs from {rel(PIN)}: --build or --fetch it first")
    listed = subprocess.run([rclone, "lsf", f"{remote}/sha256/"], capture_output=True, text=True)
    if listed.returncode != 0 and "directory not found" not in listed.stderr.lower():
        raise SystemExit(f"rclone lsf {remote}/sha256/ failed: {listed.stderr.strip()}")
    present = set(listed.stdout.split()) if listed.returncode == 0 else set()
    up = held = 0
    for f in files:
        if f["sha256"] in present:
            held += 1
            continue
        if subprocess.run([rclone, "copyto", str(root / f["path"]), f"{remote}/sha256/{f['sha256']}"]).returncode != 0:
            raise SystemExit(f"rclone copyto failed for {f['path']}")
        up += 1
        print(f"up  {f['path']} -> sha256/{f['sha256'][:16]}...", flush=True)
    print(f"pushed {up} wear textures, {held} already in the store")
    return 0


def fetch() -> int:
    remote, rclone, root = asset_remote(), rclone_bin(), masks_root()
    got = ok = 0
    for f in files_of_pin():
        dst = root / f["path"]
        if matches(dst, f):
            ok += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".partial")
        if subprocess.run([rclone, "copyto", f"{remote}/sha256/{f['sha256']}", str(tmp)]).returncode != 0:
            tmp.unlink(missing_ok=True)
            raise SystemExit(f"rclone copyto failed for {f['path']} (sha256/{f['sha256']})")
        sha, size = file_sha(tmp), tmp.stat().st_size
        if sha != f["sha256"] or size != f["bytes"]:
            tmp.unlink()
            raise SystemExit(f"{f['path']} came back as {size} bytes, {sha}; {rel(PIN)} says {f['bytes']} bytes, {f['sha256']}. Refused")
        tmp.replace(dst)
        got += 1
        print(f"dn  {f['path']}", flush=True)
    print(f"fetched {got} wear textures into {root / SUBDIR}, {ok} already there and correct")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true", help="make the textures, copy them in and write the pin")
    ap.add_argument("--python", help="a Python with numpy and OpenImageIO (Blender 4.5.3's own)")
    ap.add_argument("--scans", type=Path, help="folder with the four ambientCG Opacity maps")
    ap.add_argument("--staging", type=Path, help="scratch folder (default: a new temporary folder)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        return check()
    if a.push:
        return push()
    if a.fetch:
        return fetch()
    if a.build:
        if not (a.python and a.scans):
            ap.error("--build needs --python and --scans")
        return build(a.python, a.scans, a.staging or Path(tempfile.mkdtemp(prefix="vehicle-wear-")))
    ap.error("pick one of --build, --check, --push, --fetch")
    return 2


if __name__ == "__main__":
    sys.exit(main())

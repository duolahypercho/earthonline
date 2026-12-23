#!/usr/bin/env python3
"""Make one imported car's kit: its wear masks, crash cage, sticker frames and tyre measurements.

The fleet's bodies have these from build_masks.py, build_cages.py, car-decals/frames.py and
build_treads.py, listed in tracked files by the body's URL. An imported car (a vehicle workshop
export, a local GLB) has no URL and may not be named in a tracked file, so its kit is a folder
of its own, named by the GLB's SHA-256 and kept out of the repository:

    external/vehicle-kits/<sha256>/       (or EO_VEHICLE_KITS_ROOT)
      kit.json          what each part is, with every file's bytes and SHA-256
      masks.png         4096 x 4096 RGBA (bake_masks.py)
      mask-uv.bin       each triangle corner's place in the masks (bake_masks.py)
      body.cage.bin     the crash cage and each vertex's weights (bake_cages.py)

The bakes are the fleet's own scripts, unchanged, run once here at import with the pinned
Blender. The game reads the folder (native/eo-agents/src/automotive/kit.rs) and bakes nothing.
A part that cannot be made for a car (no `Wheel_*` tyres, an atlas that will not unwrap) is
left out, with the reason under "left_out"; the car draws without that part alone.

    python3 scripts/assets/enhance-vehicles/build_kit.py --glb CAR.glb [--tyre-type passenger] [--brake midsize]
    python3 scripts/assets/enhance-vehicles/build_kit.py --workshop       the car external/vehicle-workshop/active.json names
    python3 scripts/assets/enhance-vehicles/build_kit.py --check --glb CAR.glb

A kit already there is never written over: the script checks it and stops. Move the folder away
to make it again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VERSION = 1
PARTS = ("masks", "cage", "frames", "tyres")
BLENDER = Path.home() / "Library/Caches/earth-online-tools/Blender-4.5.3.app/Contents/MacOS/Blender"
PINNED_BLENDER = "Blender 4.5.3"


def kits_root() -> Path:
    env = os.environ.get("EO_VEHICLE_KITS_ROOT")
    return Path(env) if env else ROOT / "external" / "vehicle-kits"


def file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def listed(p: Path) -> dict:
    return dict(path=p.name, sha256=file_sha(p), bytes=p.stat().st_size)


def run(cmd: list, log: Path) -> None:
    """Runs one bake at low priority; SystemExit with the log's last error when it fails."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with log.open("w") as f:
        r = subprocess.run(["nice", "-n", "10", *map(str, cmd)], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    if r.returncode:
        lines = [s for s in log.read_text(errors="replace").splitlines() if s.strip() and "Blender quit" not in s]
        raise SystemExit((lines or ["no output"])[-1].strip())


def bake(blender: Path, script: str, args: list, log: Path) -> None:
    run([blender, "--background", "--factory-startup", "--python-exit-code", "1", "--python", HERE / script, "--", *args], log)


def masks(blender: Path, glb: Path, sha: str, out: Path, work: Path, _a) -> dict:
    report = work / "masks.json"
    bake(blender, "bake_masks.py", ["--glb", glb, "--png", out / "masks.png", "--uv", out / "mask-uv.bin", "--report", report], work / "masks.log")
    rep = json.loads(report.read_text())
    return dict(glb_sha256=sha, maps=listed(out / "masks.png"), uv=listed(out / "mask-uv.bin"), corners=rep["corners"])


def cage(blender: Path, glb: Path, sha: str, out: Path, work: Path, _a) -> dict:
    report = work / "cage.json"
    bake(blender, "bake_cages.py", ["--glb", glb, "--out", out, "--report", report], work / "cage.log")
    rep = json.loads(report.read_text())
    lod = rep["lods"][0]
    entry = dict(url=f"kit:{sha}", glb_sha256=sha, **listed(out / "body.cage.bin"), vertices=lod["vertices"], rigid_vertices=lod["rigid_vertices"])
    return dict(cage_points=rep["points"], cage_sha256=rep["cage_sha256"], lods=[entry])


def frames(blender: Path, glb: Path, sha: str, _out: Path, work: Path, _a) -> dict:
    result = work / "frames.json"
    run([bundled_python(blender), __file__, "--frames-of", glb, result], work / "frames.log")
    got = json.loads(result.read_text())
    if not got["frames"]:
        raise SystemExit("no ray met the body")
    return dict(glb_sha256=sha, **got)


def tyres(blender: Path, glb: Path, sha: str, _out: Path, work: Path, a) -> dict:
    sys.path.insert(0, str(HERE))
    sys.dont_write_bytecode = True
    import build_treads as bt
    url = f"kit:{sha}"
    todo, result = work / "tyres.list.json", work / "tyres.json"
    todo.write_text(json.dumps([dict(url=url, path=str(glb), sha256=sha)]))
    bake(blender, "bake_treads.py", ["--measure", todo, "--out", result], work / "tyres.log")
    measured = json.loads(result.read_text())
    if not measured[url]:
        raise SystemExit("no VehicleTyre material under a Wheel_FL, Wheel_FR, Wheel_RL or Wheel_RR node")
    # build_treads keys a body's tyre type and brakes by its name: this car's are the options'
    bt.TYPE_OF[url], bt.BRAKE_OF[url] = a.tyre_type, a.brake
    return bt.body_entry("kit", url, [dict(url=url, sha256=sha)], measured, bt.designs_of(bt.records()))


def bundled_python(blender: Path) -> Path:
    found = sorted(blender.resolve().parents[1].glob("Resources/*/python/bin/python3*"))
    if not found:
        raise SystemExit(f"no Python beside {blender}")
    return found[0]


def frames_of(glb: Path, out: Path) -> None:
    """(Blender's own Python, for numpy) the sticker frames by car-decals/frames.py's rules."""
    sys.path.insert(0, str(ROOT / "scripts/assets/car-decals"))
    import frames as fr
    named = fr.kind
    # an export may number its copies of a material (`VehicleGlass.001`)
    fr.kind = lambda m: named(m.rsplit(".", 1)[0] if "." in m and m.rsplit(".", 1)[1].isdigit() else m)
    out.write_text(json.dumps(fr.body_frames(glb)))


def workshop() -> Path:
    root = Path(os.environ.get("EO_VEHICLE_WORKSHOP_ROOT") or ROOT / "external/vehicle-workshop")
    receipt = json.loads((root / "active.json").read_text())
    return root / f"{receipt['sha256']}.glb"


def check(at: Path, sha: str) -> list[str]:
    """What is wrong with the kit at `at` (nothing: its files are the ones it lists)."""
    kit = json.loads((at / "kit.json").read_text())
    if kit["version"] != VERSION or kit["glb_sha256"] != sha:
        return ["it is another version's or another car's"]
    files = [kit["masks"][k] for k in ("maps", "uv")] if kit.get("masks") else []
    files += kit["cage"]["lods"] if kit.get("cage") else []
    return [f"{f['path']} is not the listed file" for f in files
            if not (at / f["path"]).is_file() or (at / f["path"]).stat().st_size != f["bytes"] or file_sha(at / f["path"]) != f["sha256"]]


def main() -> int:
    if sys.argv[1:2] == ["--frames-of"]:
        frames_of(Path(sys.argv[2]), Path(sys.argv[3]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--glb", type=Path)
    which.add_argument("--workshop", action="store_true", help="the car external/vehicle-workshop/active.json names")
    ap.add_argument("--check", action="store_true", help="check the kit that is there; make nothing")
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    ap.add_argument("--tyre-type", choices=["passenger", "light_truck", "bus_truck"], default="passenger")
    ap.add_argument("--brake", default="midsize", help="the car's brake class in car-wheels.json (car/brake/<class>)")
    ap.add_argument("--blender", type=Path, default=BLENDER, help=f"path to {PINNED_BLENDER}")
    a = ap.parse_args()
    glb = (workshop() if a.workshop else a.glb).resolve()
    sha = file_sha(glb)
    root = kits_root()
    at = root / sha
    if at.exists():
        wrong = check(at, sha)
        print(f"{at}: " + ("; ".join(wrong) if wrong else "the kit is there and its files check out"))
        return 1 if wrong else 0
    if a.check:
        print(f"{at}: no kit")
        return 1
    version = subprocess.run([str(a.blender), "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    if not version.startswith(PINNED_BLENDER):
        raise SystemExit(f"{a.blender} is {version!r}; the kits are made with {PINNED_BLENDER}")
    records = json.loads((ROOT / "native/eo-agents/data/car-wheels.json").read_text())
    if f'"car/brake/{a.brake}"' not in json.dumps(records):
        raise SystemExit(f"no brake class {a.brake} in car-wheels.json")
    work = root / f".making-{sha[:16]}-{os.getpid()}"
    out = work / "kit"
    out.mkdir(parents=True)
    body = work / "body.glb"  # the scripts name their files by the GLB's
    body.symlink_to(glb)
    kit = dict(version=VERSION, glb_sha256=sha, glb_bytes=glb.stat().st_size, made_by="scripts/assets/enhance-vehicles/build_kit.py", blender=version,
               masks=None, cage=None, frames=None, tyres=None, left_out={})
    try:
        for part in PARTS:
            t = time.time()
            if part not in a.parts:
                kit["left_out"][part] = "not asked for"
                continue
            try:
                kit[part] = globals()[part](a.blender, body, sha, out, work, a)
                print(f"{part}: {time.time() - t:.1f} s", flush=True)
            except SystemExit as e:
                kit["left_out"][part] = str(e)
                print(f"{part}: left out: {e}", flush=True)
        if not any(kit[p] for p in PARTS):
            raise SystemExit("nothing could be made for this car")
        (out / "kit.json").write_text(json.dumps(kit, indent=1) + "\n")
        out.rename(at)  # whole or not at all
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {at}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

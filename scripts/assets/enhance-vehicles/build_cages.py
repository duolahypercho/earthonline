#!/usr/bin/env python3
"""Bake every fleet body's crash cage and cage weights (Docs/CAR-MATERIALS-PLAN.md, step CM11).

For each body of a caged set (fleet-v4, the studio cars), `bake_cages.py` runs headless
in the pinned Blender 4.5.3 LTS on the body's shipped GLBs, as listed in the set's
catalogue overlay. It builds one cage of control points from the finest GLB and writes,
for every level of detail:

  <set>/<body>-lod<k>.cage.bin   the cage points and each drawn vertex's weights to its
                                 nearest cage points (format in bake_cages.py)

The cages are not in the repository (Docs/ASSET-STORE.md): they go to the folder
EO_VEHICLE_CAGES_ROOT names, else the git-ignored external/vehicle-cages/, and are kept in
the asset store that EO_ASSET_REMOTE names (a local folder or an rclone remote), each at
sha256/<sha256>. The tracked list pins them (bytes and SHA-256 per file); a checkout
without them draws every car undented.

The GLBs are read, never written: the game draws exactly as before until a shader reads
the cages. The bake is deterministic (a seeded spread, fixed arithmetic; two runs give the
same bytes).

Writes (from the repository root):
  external/vehicle-cages/<set>/<body>-lod<k>.cage.bin   (or under EO_VEHICLE_CAGES_ROOT)
  native/eo-agents/data/vehicle-cages.json              (the pin, read by vehicle registration)
  native/eo-agents/data/vehicle-cages.provenance.json

Usage:
  python3 scripts/assets/enhance-vehicles/build_cages.py --blender <Blender 4.5.3> [--set fleet-v4|studio-cars|patrol-sedan|all]
          [--bodies sedan,coupe] [--staging DIR] [--jobs 4]
  python3 scripts/assets/enhance-vehicles/build_cages.py --check
  python3 scripts/assets/enhance-vehicles/build_cages.py --blender <Blender 4.5.3> --verify [--bodies ...]
  EO_ASSET_REMOTE=<store> python3 scripts/assets/enhance-vehicles/build_cages.py --push
  EO_ASSET_REMOTE=<store> python3 scripts/assets/enhance-vehicles/build_cages.py --fetch

`--check` bakes nothing: it verifies the list and the provenance against each other, the
GLBs the overlays name and the bake script, and the cage files that are present against
the list (absent ones are only counted); it exits 1 on drift. `--verify` bakes again into
the staging folder and compares bytes with the list. `--push` uploads the listed files
(checked first) to the store; `--fetch` downloads them, checks bytes and SHA-256 against
the list and refuses a mismatch. Both use rclone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BAKE = HERE / "bake_cages.py"
READER = HERE / "bake_masks.py"  # bake_cages.py reads the GLBs with its reader
PUBLIC = ROOT / "public"
LIST = ROOT / "native" / "eo-agents" / "data" / "vehicle-cages.json"
PROVENANCE = LIST.with_name("vehicle-cages.provenance.json")
CAGES_REL = "external/vehicle-cages"
CAGES_ENV = "EO_VEHICLE_CAGES_ROOT"
STORE = ("Not in the repository. Get the cages from the asset store that EO_ASSET_REMOTE names (a local folder or an "
         "rclone remote; Docs/ASSET-STORE.md), where each file is kept by its SHA-256 at sha256/<sha256>: "
         "`EO_ASSET_REMOTE=<store> python3 scripts/assets/enhance-vehicles/build_cages.py --fetch` copies and checks them "
         f"into {CAGES_ENV} (else {CAGES_REL}). Or bake them again with `--blender <Blender 4.5.3>`. Without them every "
         "car is drawn undented")
SETS = {
    "fleet-v4": ROOT / "native" / "eo-agents" / "data" / "fleet-v4.json",
    "studio-cars": ROOT / "native" / "eo-agents" / "data" / "studio-cars.json",
    "patrol-sedan": ROOT / "native" / "eo-agents" / "data" / "patrol-sedan.json",
}
PINNED_BLENDER = "Blender 4.5.3"
PACKING = dict(
    file=("<body>-lod<k>.cage.bin, little-endian: b'EOCAGE01', u32 version 1, u32 cage points P, u32 vertices N, u32 K, "
          "u32 primitives M, u32 rigid vertices, the GLB's SHA-256 (32 bytes), the cage's SHA-256 (of its P x 3 f32; "
          "the same at every level of a body); M x (u32 node index, u32 primitive index, u32 vertex count); "
          "P x (f32 x, y, z) cage points in the glTF scene frame (metres, +Y up, +Z forward); "
          "N x K x u32: cage index in the low 16 bits, unorm16 weight in the high 16 bits, nearest first"),
    vertices=("every POSITION row of every mesh node of the default scene: nodes by node index, each mesh's primitives "
              "in order, each primitive's rows in order"),
    weights=("modified Shepard (Franke and Nielson) over the K nearest cage points, power ALPHA (Kenwright 2023: 3 to 4), "
             "zero at the (K+1)th; each vertex's weights sum to exactly 65535, or are all 0 for a rigid vertex "
             "(at or under a Wheel_* node)"),
    deformation="v' = v + sum_i w_i (c_i' - c_i) / 65535, in the scene frame, before any node's animation",
)


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def blender_version(blender: str) -> str:
    out = subprocess.run([blender, "--version"], capture_output=True, text=True, check=True).stdout
    first = out.strip().splitlines()[0].strip()
    if not first.startswith(PINNED_BLENDER):
        raise SystemExit(f"{blender} is {first!r}; the cages are baked with {PINNED_BLENDER}")
    return first


def bodies(sets: list[str]) -> list[tuple[str, str, list[dict]]]:
    """(set, body, LOD records) of every body of the sets, from their overlays, GLB digests checked."""
    out = []
    for s in sets:
        overlay = json.loads(SETS[s].read_text())
        for body, rec in sorted(overlay["vehicles"].items()):
            for lod in rec["lods"]:
                glb = PUBLIC / lod["url"].lstrip("/")
                data = glb.read_bytes()
                if hashlib.sha256(data).hexdigest() != lod["sha256"] or len(data) != lod["bytes"]:
                    raise SystemExit(f"{rel(glb)} is not the GLB {rel(SETS[s])} lists")
            out.append((s, body, rec["lods"]))
    return out


def name(lod: dict) -> str:
    return lod["url"].rsplit("/", 1)[1].removesuffix(".glb") + ".cage.bin"


def cages_root() -> Path:
    """The cages' folder: EO_VEHICLE_CAGES_ROOT when it is set and not empty, else <repo>/external/vehicle-cages."""
    v = os.environ.get(CAGES_ENV, "")
    return Path(v).expanduser() if v else ROOT / CAGES_REL


def listed_files() -> list[dict]:
    """Every file the list pins: path (under the cages' folder), sha256, bytes."""
    out = []
    for e in json.loads(LIST.read_text())["bodies"].values():
        for f in e["lods"]:
            parts = f["path"].split("/")
            if len(parts) != 2 or parts[0] not in SETS or not parts[1] or parts[1].startswith(".") or len(f["sha256"]) != 64:
                raise SystemExit(f"{rel(LIST)}: refused entry {f['path']}")
            int(f["sha256"], 16)
            out.append(f)
    return out


def matches(p: Path, f: dict) -> bool:
    return p.is_file() and p.stat().st_size == f["bytes"] and file_sha(p) == f["sha256"]


def bake(blender: str, s: str, body: str, lods: list[dict], staging: Path) -> dict:
    out = staging / s
    out.mkdir(parents=True, exist_ok=True)
    report = out / f"{body}.report.json"
    log = out / f"{body}.log"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with log.open("w") as f:
        r = subprocess.run([blender, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(BAKE), "--",
                            "--glb", *[str(PUBLIC / l["url"].lstrip("/")) for l in lods], "--out", str(out),
                            "--report", str(report)], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    if r.returncode != 0:
        raise SystemExit(f"{s}/{body}: bake_cages.py failed ({r.returncode}); see {log}")
    rep = json.loads(report.read_text())
    print(f"{s}/{body}: {rep['points']} cage points, {[l['vertices'] for l in rep['lods']]} vertices, {rep['seconds']['total']} s", flush=True)
    return dict(set=s, body=body, lods=lods, dir=out, report=rep)


def record(b: dict, here: Path) -> tuple[dict, dict]:
    """The list's entry and the provenance's, for the files at `here`."""
    rep = b["report"]
    files = []
    for lod, r in zip(b["lods"], rep["lods"]):
        data = (here / name(lod)).read_bytes()
        files.append(dict(url=lod["url"], glb_sha256=lod["sha256"], path=f"{b['set']}/{name(lod)}",
                          sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), vertices=r["vertices"],
                          rigid_vertices=r["rigid_vertices"]))
    entry = dict(cage_points=rep["points"], cage_sha256=rep["cage_sha256"], lods=files)
    prov = dict(set=b["set"], body=b["body"], glbs=[dict(url=l["url"], sha256=l["sha256"], bytes=l["bytes"]) for l in b["lods"]],
                outputs=[{k: f[k] for k in ("path", "sha256", "bytes")} for f in files],
                cage=dict(points=rep["points"], surface_points=rep["surface_points"], interior_points=rep["interior_points"],
                          hull_area_m2=rep["hull_area_m2"], hull_triangles=rep["hull_triangles"],
                          extent_m=rep["extent"]))
    return entry, prov


def write_json(path: Path, value: dict, indent: int) -> None:
    path.write_text(json.dumps(value, indent=indent) + "\n")


def documents(entries: dict, provs: dict, blender: str, settings: dict) -> tuple[dict, dict]:
    listing = dict(generated_by=rel(Path(__file__)), root=CAGES_REL, root_env=CAGES_ENV, store=STORE, packing=PACKING,
                   bodies=dict(sorted(entries.items())))
    prov = dict(
        schemaVersion=1,
        asset="vehicle-cages",
        name="Crash cages and cage weights of every fleet-v4 body and studio car (every level of detail)",
        licence="Same as the bodies they are built from (original work of the Earth Online contributors)",
        thirdPartyContent=False,
        method=("Kenwright 2023, real-time vehicle deformation with a cage of control points (arXiv 2304.05045): "
                "control points spread over the finest GLB's convex hull and on a grid inside it; each vertex weighted to "
                "its nearest K points by modified Shepard inverse distance (Franke and Nielson 1980), the wheels rigid"),
        sourcePixels="none: built from the shipped GLBs' geometry alone",
        location=f"not in the repository: {CAGES_REL}/<set>/ (or {CAGES_ENV}), from the asset store by SHA-256 (--fetch)",
        generator=rel(Path(__file__)),
        generatorSha256=file_sha(Path(__file__)),
        recipeSha256={rel(BAKE): file_sha(BAKE), rel(READER): file_sha(READER)},
        blender=blender,
        settings=settings,
        packing=PACKING,
        consumer=f"{rel(LIST)} (eo-agents automotive/cages.rs, vehicle registration); no shader reads the cages yet",
        bodies=dict(sorted(provs.items())),
    )
    return listing, prov


def settings_of_bake() -> dict:
    """The bake's fixed settings, read from bake_cages.py's own constants."""
    keys = ("SPACING_M", "INTERIOR_SPACING_M", "SAMPLES_PER_M2", "SEED", "K", "ALPHA", "HULL_SKIP", "WHEEL")
    found = {}
    for line in BAKE.read_text().splitlines():
        key = line.split("=", 1)[0].strip()
        if key in keys and key not in found and "=" in line:
            found[key] = line.split("=", 1)[1].split("#", 1)[0].strip()
    missing = [k for k in keys if k not in found]
    if missing:
        raise SystemExit(f"bake_cages.py lacks {missing}")
    return found


def check(sets: list[str]) -> int:
    if not (LIST.is_file() and PROVENANCE.is_file()):
        print(f"{rel(LIST)} or {rel(PROVENANCE)} is missing")
        return 1
    listing = json.loads(LIST.read_text())
    prov = json.loads(PROVENANCE.read_text())
    all_bodies = bodies(sets)
    want = {lods[0]["url"] for _, _, lods in all_bodies}
    bad = []
    if set(listing["bodies"]) != want:
        bad.append(f"listed bodies {sorted(set(listing['bodies']) ^ want)} differ from the overlays")
    if (listing.get("root"), listing.get("root_env"), listing.get("store"), listing.get("packing")) != (CAGES_REL, CAGES_ENV, STORE, PACKING):
        bad.append(f"{rel(LIST)}: root, root_env, store or packing is not this script's")
    for url, e in listing["bodies"].items():
        p = prov["bodies"].get(url)
        if p is None or p["outputs"] != [{k: f[k] for k in ("path", "sha256", "bytes")} for f in e["lods"]]:
            bad.append(f"{url}: provenance and list differ")
    root, present, absent = cages_root(), 0, 0
    for f in listed_files():
        path = root / f["path"]
        if not path.exists():
            absent += 1
        elif matches(path, f):
            present += 1
        else:
            bad.append(f"{path}: drifted from {rel(LIST)}")
    for _, _, lods in all_bodies:
        e = listing["bodies"].get(lods[0]["url"])
        if e and [(f["url"], f["glb_sha256"]) for f in e["lods"]] != [(l["url"], l["sha256"]) for l in lods]:
            bad.append(f"{lods[0]['url']}: cages of another build")
    if prov.get("recipeSha256") != {rel(BAKE): file_sha(BAKE), rel(READER): file_sha(READER)}:
        bad.append(f"{rel(BAKE)} (or the reader it uses) is not the script that baked the cages")
    for b in bad:
        print(b)
    print(f"vehicle cages: {present} files present and correct, {absent} not fetched, in {root}")
    print("vehicle cages: " + ("in step" if not bad else "DRIFT"))
    return 1 if bad else 0


def rclone_bin() -> str:
    found = shutil.which("rclone")
    if found:
        return found
    user = Path.home() / ".local" / "bin" / "rclone"
    if user.is_file():
        return str(user)
    raise SystemExit("rclone not found: install it (https://rclone.org; Docs/ASSET-STORE.md)")


def asset_remote() -> str:
    remote = os.environ.get("EO_ASSET_REMOTE", "").rstrip("/")
    if not remote:
        raise SystemExit("EO_ASSET_REMOTE is unset: set it to the asset store, a local folder or an rclone remote "
                         "(for example r2:<bucket>), as in Docs/ASSET-STORE.md")
    return remote


def push() -> int:
    """Upload each listed cage file, checked against the list first, to <EO_ASSET_REMOTE>/sha256/<sha256>."""
    remote, rclone, root = asset_remote(), rclone_bin(), cages_root()
    files = listed_files()
    for f in files:
        if not matches(root / f["path"], f):
            raise SystemExit(f"{root / f['path']} is missing or differs from {rel(LIST)}: bake it (--blender) or --fetch it first")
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
    print(f"pushed {up} cage files, {held} already in the store")
    return 0


def fetch() -> int:
    """Download each listed cage file from <EO_ASSET_REMOTE>/sha256/<sha256> into the cages' folder, checked by bytes and SHA-256."""
    remote, rclone, root = asset_remote(), rclone_bin(), cages_root()
    got = ok = 0
    for f in listed_files():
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
            raise SystemExit(f"{f['path']} came back as {size} bytes, {sha}; {rel(LIST)} says {f['bytes']} bytes, "
                             f"{f['sha256']}. Refused")
        tmp.replace(dst)
        got += 1
        print(f"dn  {f['path']}", flush=True)
    print(f"fetched {got} cage files into {root}, {ok} already there and correct")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blender", help=f"path to {PINNED_BLENDER}")
    ap.add_argument("--set", choices=[*SETS, "all"], default="all")
    ap.add_argument("--bodies", help="comma-separated body keys (default: every body of the set)")
    ap.add_argument("--staging", type=Path, help="scratch folder for the bakes (default: a new temporary folder)")
    ap.add_argument("--jobs", type=int, default=4, help="bakes at once")
    ap.add_argument("--check", action="store_true", help="verify only; bake and write nothing")
    ap.add_argument("--verify", action="store_true", help="bake into the staging folder and compare bytes; write nothing")
    ap.add_argument("--push", action="store_true", help="upload the listed cage files to the asset store (EO_ASSET_REMOTE)")
    ap.add_argument("--fetch", action="store_true", help="download the listed cage files from the asset store and check them (no Blender)")
    a = ap.parse_args(argv)
    sets = list(SETS) if a.set == "all" else [a.set]
    if a.check:
        return check(list(SETS))
    if a.push:
        return push()
    if a.fetch:
        return fetch()
    if not a.blender:
        ap.error("--blender is required to bake (or pass --check)")
    version = blender_version(a.blender)
    todo = bodies(sets)
    if a.bodies:
        keep = set(a.bodies.split(","))
        todo = [t for t in todo if t[1] in keep]
        if {t[1] for t in todo} != keep:
            raise SystemExit(f"unknown bodies: {sorted(keep - {t[1] for t in todo})}")
    staging = a.staging or Path(tempfile.mkdtemp(prefix="vehicle-cages-"))
    staging.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        baked = list(pool.map(lambda t: bake(a.blender, *t, staging), todo))
    if a.verify:
        listing = json.loads(LIST.read_text())
        bad = 0
        for b in baked:
            entry, _ = record(b, b["dir"])
            if entry != listing["bodies"].get(b["lods"][0]["url"]):
                print(f"{b['set']}/{b['body']}: the bake differs from the shipped cages")
                bad += 1
        print("vehicle cages: " + ("reproduced byte for byte" if not bad else f"{bad} bodies differ"))
        return 1 if bad else 0
    listing = json.loads(LIST.read_text()) if LIST.is_file() else dict(bodies={})
    previous = json.loads(PROVENANCE.read_text()) if PROVENANCE.is_file() else dict(bodies={})
    entries, provs = dict(listing["bodies"]), dict(previous["bodies"])
    for b in baked:
        dest = cages_root() / b["set"]
        dest.mkdir(parents=True, exist_ok=True)
        for lod in b["lods"]:
            shutil.copyfile(b["dir"] / name(lod), dest / name(lod))
        entries[b["lods"][0]["url"]], provs[b["lods"][0]["url"]] = record(b, dest)
    # Bodies no overlay lists any more leave the list; their files stay for a person to delete.
    live = {lods[0]["url"] for _, _, lods in bodies(list(SETS))}
    entries = {k: v for k, v in entries.items() if k in live}
    provs = {k: v for k, v in provs.items() if k in live}
    listing, prov = documents(entries, provs, version, settings_of_bake())
    write_json(LIST, listing, 1)
    write_json(PROVENANCE, prov, 1)
    print(f"wrote {len(baked)} bodies' cages into {cages_root()}, {rel(LIST)} and {rel(PROVENANCE)}; logs in {staging}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

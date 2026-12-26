#!/usr/bin/env python3
"""Bake every fleet body's 4096 x 4096 wear masks (Docs/CAR-MATERIALS-PLAN.md, step CM8).

For each body of a masked set (fleet-v4, the studio cars), `bake_masks.py` runs
headless in the pinned Blender 4.5.3 LTS on the body's shipped LOD0 GLB, as
listed in the set's catalogue overlay, and writes:

  <set>/<body>-lod0.masks.png    4096 x 4096 RGBA, 8 bits, linear:
                                 R ambient occlusion (1 open), G cavity (1 in a crease),
                                 B edge wear (1 on a convex edge), A dirt (1 heavy)
  <set>/<body>-lod0.mask-uv.bin  the atlas coordinate of every triangle corner of the GLB

The masks are not in the repository (Docs/ASSET-STORE.md): they go to the
folder EO_VEHICLE_MASKS_ROOT names, else the git-ignored external/vehicle-masks/,
and are kept in the asset store that EO_ASSET_REMOTE names (a local folder or
an rclone remote), each at sha256/<sha256>. The tracked list pins them (bytes
and SHA-256 per file); a checkout without them draws every car without masks.

The GLBs are read, never written: the game draws exactly as before until a
shader reads the masks. The bake is deterministic (fixed samples, seed and
thread count; two runs give the same bytes).

Writes (from the repository root):
  external/vehicle-masks/<set>/<body>-lod0.masks.png, .mask-uv.bin   (or under EO_VEHICLE_MASKS_ROOT)
  native/eo-agents/data/vehicle-masks.json              (the pin, read by vehicle registration)
  native/eo-agents/data/vehicle-masks.provenance.json

Usage:
  python3 scripts/assets/enhance-vehicles/build_masks.py --blender <Blender 4.5.3> [--set fleet-v4|studio-cars|patrol-sedan|all]
          [--bodies sedan,coupe] [--staging DIR] [--jobs 2]
  python3 scripts/assets/enhance-vehicles/build_masks.py --check
  python3 scripts/assets/enhance-vehicles/build_masks.py --blender <Blender 4.5.3> --verify [--bodies ...]
  EO_ASSET_REMOTE=<store> python3 scripts/assets/enhance-vehicles/build_masks.py --push
  EO_ASSET_REMOTE=<store> python3 scripts/assets/enhance-vehicles/build_masks.py --fetch

`--check` bakes nothing: it verifies the list and the provenance against each
other, the GLBs the overlays name and the bake script, and the mask files that
are present against the list (absent ones are only counted); it exits 1 on
drift. `--verify` bakes again into the staging folder and compares bytes with
the list. `--push` uploads the listed files (checked first) to the store;
`--fetch` downloads them, checks bytes and SHA-256 against the list and
refuses a mismatch. Both use rclone.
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
BAKE = HERE / "bake_masks.py"
PUBLIC = ROOT / "public"
LIST = ROOT / "native" / "eo-agents" / "data" / "vehicle-masks.json"
PROVENANCE = LIST.with_name("vehicle-masks.provenance.json")
MASKS_REL = "external/vehicle-masks"
MASKS_ENV = "EO_VEHICLE_MASKS_ROOT"
STORE = ("Not in the repository. Get the masks from the asset store that EO_ASSET_REMOTE names (a local folder or an "
         "rclone remote; Docs/ASSET-STORE.md), where each file is kept by its SHA-256 at sha256/<sha256>: "
         "`EO_ASSET_REMOTE=<store> python3 scripts/assets/enhance-vehicles/build_masks.py --fetch` copies and checks them "
         f"into {MASKS_ENV} (else {MASKS_REL}). Or bake them again with `--blender <Blender 4.5.3>`. Without them every "
         "car is drawn without masks")
SETS = {
    "fleet-v4": ROOT / "native" / "eo-agents" / "data" / "fleet-v4.json",
    "studio-cars": ROOT / "native" / "eo-agents" / "data" / "studio-cars.json",
    "patrol-sedan": ROOT / "native" / "eo-agents" / "data" / "patrol-sedan.json",
}
PINNED_BLENDER = "Blender 4.5.3"
PACKING = dict(
    file="<body>-lod0.masks.png: 4096 x 4096 RGBA, 8 bits per channel, linear (not sRGB), rows top to bottom (glTF: v = 0 is the top row)",
    R="ambient occlusion: the open share of the hemisphere within 1 m, the road plane included; 1 open",
    G="cavity: 1 - the open share within 4 cm; 1 deep in a panel gap, recess or seam",
    B="edge wear: the normal's turn over a 1 cm bevel (Cycles Bevel node), on open surfaces only; 1 on a sharp convex edge",
    A="dirt: road film low on the body (below 0.6 m), surfaces facing the road, creases, sheltered places and dust on open tops; 1 heavy",
    empty="texels no triangle covers: their covered neighbours' mean for 16 texels, then R 255, G B A 0",
    coordinates=("<body>-lod0.mask-uv.bin: 48-byte header (b'EOMASKUV', u32 version 1, u32 corner count, the GLB's SHA-256), "
                 "then a unorm16 (u, v) pair per triangle corner, glTF convention, in the order of the default scene's mesh nodes "
                 "by node index, each mesh's primitives in order, each primitive's indices in order"),
)


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def blender_version(blender: str) -> str:
    out = subprocess.run([blender, "--version"], capture_output=True, text=True, check=True).stdout
    first = out.strip().splitlines()[0].strip()
    if not first.startswith(PINNED_BLENDER):
        raise SystemExit(f"{blender} is {first!r}; the masks are baked with {PINNED_BLENDER}")
    return first


def bodies(sets: list[str]) -> list[tuple[str, str, dict]]:
    """(set, body, LOD0 record) of every body of the sets, from their overlays, GLB digests checked."""
    out = []
    for s in sets:
        overlay = json.loads(SETS[s].read_text())
        for body, rec in sorted(overlay["vehicles"].items()):
            lod0 = rec["lods"][0]
            glb = PUBLIC / lod0["url"].lstrip("/")
            data = glb.read_bytes()
            if hashlib.sha256(data).hexdigest() != lod0["sha256"] or len(data) != lod0["bytes"]:
                raise SystemExit(f"{rel(glb)} is not the GLB {rel(SETS[s])} lists")
            out.append((s, body, lod0))
    return out


def names(lod0: dict) -> tuple[str, str]:
    stem = lod0["url"].rsplit("/", 1)[1].removesuffix(".glb")
    return f"{stem}.masks.png", f"{stem}.mask-uv.bin"


def masks_root() -> Path:
    """The masks' folder: EO_VEHICLE_MASKS_ROOT when it is set and not empty, else <repo>/external/vehicle-masks."""
    v = os.environ.get(MASKS_ENV, "")
    return Path(v).expanduser() if v else ROOT / MASKS_REL


def listed_files() -> list[dict]:
    """Every file the list pins: path (under the masks' folder), sha256, bytes."""
    out = []
    for e in json.loads(LIST.read_text())["bodies"].values():
        for f in (e["maps"], e["uv"]):
            parts = f["path"].split("/")
            if len(parts) != 2 or parts[0] not in SETS or not parts[1] or parts[1].startswith(".") or len(f["sha256"]) != 64:
                raise SystemExit(f"{rel(LIST)}: refused entry {f['path']}")
            int(f["sha256"], 16)
            out.append(f)
    return out


def matches(p: Path, f: dict) -> bool:
    return p.is_file() and p.stat().st_size == f["bytes"] and file_sha(p) == f["sha256"]


def bake(blender: str, s: str, body: str, lod0: dict, staging: Path) -> dict:
    out = staging / s
    out.mkdir(parents=True, exist_ok=True)
    png, uv = names(lod0)
    report = out / f"{body}.report.json"
    log = out / f"{body}.log"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with log.open("w") as f:
        r = subprocess.run([blender, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(BAKE), "--",
                            "--glb", str(PUBLIC / lod0["url"].lstrip("/")), "--png", str(out / png), "--uv", str(out / uv),
                            "--report", str(report)], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    if r.returncode != 0:
        raise SystemExit(f"{s}/{body}: bake_masks.py failed ({r.returncode}); see {log}")
    rep = json.loads(report.read_text())
    print(f"{s}/{body}: {rep['seconds']['total']} s, {rep['png']['bytes']} + {rep['uv']['bytes']} bytes", flush=True)
    return dict(set=s, body=body, lod0=lod0, png=out / png, uv=out / uv, report=rep)


def record(b: dict, here: Path) -> tuple[dict, dict]:
    """The list's entry and the provenance's, for the files at `here`."""
    png, uv = names(b["lod0"])
    files = {}
    for key, name in (("maps", png), ("uv", uv)):
        data = (here / name).read_bytes()
        files[key] = dict(path=f"{b['set']}/{name}", sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    rep = b["report"]
    entry = dict(glb_sha256=b["lod0"]["sha256"], maps=files["maps"], uv=files["uv"], corners=rep["corners"])
    uvq = {k: rep[k] for k in ("primitives", "triangles", "corners", "repeatedVertexTriangles", "zeroAreaTriangles", "collapsedSlivers", "largestCollapsedSliverTexels", "widestCollapsedSliverTexels",
                               "uvDegenerateTriangles", "uvDegenerateOnNonZeroArea",
                               "uvCutOutTriangles", "uvOverlappingTriangles", "coveredShare", "texelsPerMetre")}
    prov = dict(set=b["set"], body=b["body"], glb=dict(url=b["lod0"]["url"], sha256=b["lod0"]["sha256"], bytes=b["lod0"]["bytes"]),
                outputs=files, uv=uvq, channels={k: rep[k] for k in ("r_ao", "g_cavity", "b_edge", "a_dirt")})
    return entry, prov


def write_json(path: Path, value: dict, indent: int) -> None:
    path.write_text(json.dumps(value, indent=indent) + "\n")


def documents(entries: dict, provs: dict, blender: str, settings: dict) -> tuple[dict, dict]:
    listing = dict(generated_by=rel(Path(__file__)), root=MASKS_REL, root_env=MASKS_ENV, store=STORE, packing=PACKING,
                   bodies=dict(sorted(entries.items())))
    prov = dict(
        schemaVersion=1,
        asset="vehicle-masks",
        name="Baked wear masks of every fleet-v4 body and studio car (LOD0)",
        licence="Same as the bodies they are baked from (original work of the Earth Online contributors)",
        thirdPartyContent=False,
        sourcePixels="none: baked from the shipped GLBs' geometry alone",
        location=f"not in the repository: {MASKS_REL}/<set>/ (or {MASKS_ENV}), from the asset store by SHA-256 (--fetch)",
        generator=rel(Path(__file__)),
        generatorSha256=file_sha(Path(__file__)),
        recipeSha256={rel(BAKE): file_sha(BAKE)},
        blender=blender,
        settings=settings,
        packing=PACKING,
        consumer=f"{rel(LIST)} (eo-agents automotive/masks.rs, vehicle registration); no shader reads the masks yet",
        bodies=dict(sorted(provs.items())),
    )
    return listing, prov


def settings_of_bake() -> dict:
    """The bake's fixed settings, read from bake_masks.py's own constants."""
    keys = ("SIZE", "AA_SAMPLES", "SEED", "THREADS", "AO_DISTANCE_M", "AO_SAMPLES", "CAVITY_DISTANCE_M", "CAVITY_SAMPLES",
            "EDGE_RADIUS_M", "EDGE_SAMPLES", "EDGE_TURN", "SMART_ANGLE_DEG", "PACK_MARGIN", "PACK_SHAPE", "CUT_ROUNDS", "GUTTER_FILL_PX", "GROUND_HALF_M",
            "DIRT_WEIGHTS", "DIRT_LOW_M", "DIRT_DOWN_NZ", "DIRT_UP_NZ", "MIN_TEXELS", "MIN_WIDTH_TEXELS", "MIN_ATLAS_SHARE")
    found = {}
    for line in BAKE.read_text().splitlines():
        name = line.split("=", 1)[0].strip()
        if name in keys and name not in found and "=" in line:
            found[name] = line.split("=", 1)[1].split("#", 1)[0].strip()
    missing = [k for k in keys if k not in found]
    if missing:
        raise SystemExit(f"bake_masks.py lacks {missing}")
    return found


def check(sets: list[str]) -> int:
    if not (LIST.is_file() and PROVENANCE.is_file()):
        print(f"{rel(LIST)} or {rel(PROVENANCE)} is missing")
        return 1
    listing = json.loads(LIST.read_text())
    prov = json.loads(PROVENANCE.read_text())
    want = {lod0["url"] for _, _, lod0 in bodies(sets)}
    bad = []
    if set(listing["bodies"]) != want:
        bad.append(f"listed bodies {sorted(set(listing['bodies']) ^ want)} differ from the overlays")
    if (listing.get("root"), listing.get("root_env"), listing.get("store")) != (MASKS_REL, MASKS_ENV, STORE):
        bad.append(f"{rel(LIST)}: root, root_env or store is not this script's")
    for url, e in listing["bodies"].items():
        p = prov["bodies"].get(url)
        if p is None or p["glb"]["sha256"] != e["glb_sha256"] or p["outputs"] != {"maps": e["maps"], "uv": e["uv"]}:
            bad.append(f"{url}: provenance and list differ")
    root, present, absent = masks_root(), 0, 0
    for f in listed_files():
        path = root / f["path"]
        if not path.exists():
            absent += 1
        elif matches(path, f):
            present += 1
        else:
            bad.append(f"{path}: drifted from {rel(LIST)}")
    for _, _, lod0 in bodies(sets):
        e = listing["bodies"].get(lod0["url"])
        if e and e["glb_sha256"] != lod0["sha256"]:
            bad.append(f"{lod0['url']}: masks of another build")
    if prov.get("recipeSha256") != {rel(BAKE): file_sha(BAKE)}:
        bad.append(f"{rel(BAKE)} is not the script that baked the masks")
    for b in bad:
        print(b)
    print(f"vehicle masks: {present} files present and correct, {absent} not fetched, in {root}")
    print("vehicle masks: " + ("in step" if not bad else "DRIFT"))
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
    """Upload each listed mask file, checked against the list first, to <EO_ASSET_REMOTE>/sha256/<sha256>."""
    remote, rclone, root = asset_remote(), rclone_bin(), masks_root()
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
    print(f"pushed {up} mask files, {held} already in the store")
    return 0


def fetch() -> int:
    """Download each listed mask file from <EO_ASSET_REMOTE>/sha256/<sha256> into the masks' folder, checked by bytes and SHA-256."""
    remote, rclone, root = asset_remote(), rclone_bin(), masks_root()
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
    print(f"fetched {got} mask files into {root}, {ok} already there and correct")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blender", help=f"path to {PINNED_BLENDER}")
    ap.add_argument("--set", choices=[*SETS, "all"], default="all")
    ap.add_argument("--bodies", help="comma-separated body keys (default: every body of the set)")
    ap.add_argument("--staging", type=Path, help="scratch folder for the bakes (default: a new temporary folder)")
    ap.add_argument("--jobs", type=int, default=2, help="bakes at once (each uses bake_masks.THREADS threads)")
    ap.add_argument("--check", action="store_true", help="verify only; bake and write nothing")
    ap.add_argument("--verify", action="store_true", help="bake into the staging folder and compare bytes; write nothing")
    ap.add_argument("--push", action="store_true", help="upload the listed mask files to the asset store (EO_ASSET_REMOTE)")
    ap.add_argument("--fetch", action="store_true", help="download the listed mask files from the asset store and check them (no Blender)")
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
    staging = a.staging or Path(tempfile.mkdtemp(prefix="vehicle-masks-"))
    staging.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        baked = list(pool.map(lambda t: bake(a.blender, *t, staging), todo))
    if a.verify:
        listing = json.loads(LIST.read_text())
        bad = 0
        for b in baked:
            entry, _ = record(b, b["png"].parent)
            if entry != listing["bodies"].get(b["lod0"]["url"]):
                print(f"{b['set']}/{b['body']}: the bake differs from the shipped masks")
                bad += 1
        print("vehicle masks: " + ("reproduced byte for byte" if not bad else f"{bad} bodies differ"))
        return 1 if bad else 0
    listing = json.loads(LIST.read_text()) if LIST.is_file() else dict(bodies={})
    previous = json.loads(PROVENANCE.read_text()) if PROVENANCE.is_file() else dict(bodies={})
    entries, provs = dict(listing["bodies"]), dict(previous["bodies"])
    for b in baked:
        png, uv = names(b["lod0"])
        dest = masks_root() / b["set"]
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(b["png"], dest / png)
        shutil.copyfile(b["uv"], dest / uv)
        entries[b["lod0"]["url"]], provs[b["lod0"]["url"]] = record(b, dest)
    # Bodies no overlay lists any more leave the list; their files stay for a person to delete.
    live = {lod0["url"] for _, _, lod0 in bodies(list(SETS))}
    entries = {k: v for k, v in entries.items() if k in live}
    provs = {k: v for k, v in provs.items() if k in live}
    listing, prov = documents(entries, provs, version, settings_of_bake())
    write_json(LIST, listing, 1)
    write_json(PROVENANCE, prov, 1)
    print(f"wrote {len(baked)} bodies' masks into {masks_root()}, {rel(LIST)} and {rel(PROVENANCE)}; logs in {staging}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

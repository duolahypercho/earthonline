#!/usr/bin/env python3
"""Bake the tyres' 4096 x 4096 tread and sidewall maps and measure every fleet tyre (Docs/CAR-MATERIALS-PLAN.md, step CM7).

Three tyre types (passenger, light_truck, bus_truck), each with a tread map and a
sidewall map, are drawn by `bake_treads.py` headless in the pinned Blender 4.5.3
LTS from the sourced design figures in native/eo-agents/data/car-wheels.json:

  <type>/tread.normal.png      4096 x 4096 RGB, 8 bits: tangent-space normal of the tread's relief
  <type>/tread.hao.png         4096 x 4096 RGBA, 8 bits, linear: R height, G occlusion, B void, A wear bar
  <type>/sidewall.normal.png   4096 x 4096 RGB, 8 bits: tangent-space normal of the sidewall's relief
  <type>/sidewall.hao.png      4096 x 4096 RGBA, 8 bits, linear: R height, G occlusion, B lettering, A ribs

Every body of fleet-v3, fleet-v4 and the studio cars is measured from its shipped
LOD0 and LOD1 GLBs (read, never written): each wheel's tyres, their outer, bead
and shoulder radius, the tread band, the modelled grooves and whether the tread is
ribbed, patterned or slick. From that the list gives each body its tyre type, its
brake record, whether the tread map is laid on the tread face (not on a modelled
pattern, nor where the modelled grooves do not match the map's), the tiles around
the tyre, and the knots that put the map's grooves on the modelled ones.

The maps are not in the repository (Docs/ASSET-STORE.md): they go to the folder
EO_VEHICLE_TREADS_ROOT names, else the git-ignored external/vehicle-treads/, and
are kept in the asset store that EO_ASSET_REMOTE names (a local folder or an
rclone remote), each at sha256/<sha256>. The tracked list pins them (bytes and
SHA-256 per file); a checkout without them draws every tyre without tread maps.
No shader reads them yet (the plan's CM7 shader work, after CM2).

Writes (from the repository root):
  external/vehicle-treads/<type>/<part>.normal.png, .hao.png   (or under EO_VEHICLE_TREADS_ROOT)
  native/eo-agents/data/vehicle-treads.json              (the list, read by vehicle registration)
  native/eo-agents/data/vehicle-treads.provenance.json

Usage:
  python3 scripts/assets/enhance-vehicles/build_treads.py --blender <Blender 4.5.3> [--staging DIR] [--jobs 2]
  python3 scripts/assets/enhance-vehicles/build_treads.py --blender <Blender 4.5.3> --measure-only
  python3 scripts/assets/enhance-vehicles/build_treads.py --check
  python3 scripts/assets/enhance-vehicles/build_treads.py --blender <Blender 4.5.3> --verify
  EO_ASSET_REMOTE=<store> python3 scripts/assets/enhance-vehicles/build_treads.py --push
  EO_ASSET_REMOTE=<store> python3 scripts/assets/enhance-vehicles/build_treads.py --fetch

`--check` bakes nothing: it verifies the list and the provenance against each
other, the GLBs the catalogues name, the records and the bake script, and the
map files that are present against the list (absent ones are only counted); it
exits 1 on drift. `--verify` measures and bakes again into the staging folder
and compares with the list. `--push` uploads the listed files (checked first) to
the store; `--fetch` downloads them, checks bytes and SHA-256 against the list
and refuses a mismatch. Both use rclone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BAKE = HERE / "bake_treads.py"
PUBLIC = ROOT / "public"
DATA = ROOT / "native" / "eo-agents" / "data"
RECORDS = DATA / "car-wheels.json"
LIST = DATA / "vehicle-treads.json"
PROVENANCE = LIST.with_name("vehicle-treads.provenance.json")
TREADS_REL = "external/vehicle-treads"
TREADS_ENV = "EO_VEHICLE_TREADS_ROOT"
STORE = ("Not in the repository. Get the maps from the asset store that EO_ASSET_REMOTE names (a local folder or an "
         "rclone remote; Docs/ASSET-STORE.md), where each file is kept by its SHA-256 at sha256/<sha256>: "
         "`EO_ASSET_REMOTE=<store> python3 scripts/assets/enhance-vehicles/build_treads.py --fetch` copies and checks them "
         f"into {TREADS_ENV} (else {TREADS_REL}). Or bake them again with `--blender <Blender 4.5.3>`. Without them every "
         "tyre is drawn without tread maps")
SETS = {
    "fleet-v3": DATA / "agents-js.json",
    "fleet-v4": DATA / "fleet-v4.json",
    "studio-cars": DATA / "studio-cars.json",
    "patrol-sedan": DATA / "patrol-sedan.json",
}
PREFIX = {s: f"/assets/vehicles/{s}/" for s in SETS}
TYPES = ("passenger", "light_truck", "bus_truck")
PARTS = ("tread", "sidewall")
FILES = ("normal", "hao")
MAPPED_LODS = 2   # LOD0 (to 22 m) and LOD1 (to 60 m) carry the maps; LOD2 and the box none
# Tyre type per body (Docs/CAR-MATERIALS-PLAN.md CM7): commercial tyres on the bus and the box
# truck, light-truck (LT / C) tyres on the van and the pickup, passenger tyres on the rest.
TYPE_OF = {"boxTruck": "bus_truck", "cityBus": "bus_truck", "deliveryVan": "light_truck", "pickup": "light_truck"}
# Brake record per body (car-wheels.json car/brake/<class>).
BRAKE_OF = {
    "compactHatch": "compact", "compactHatchCross": "compact",
    "compactHatchSport": "sport", "coupe": "sport", "sedanSport": "sport",
    "sedan": "midsize", "sedanLuxe": "midsize", "taxi": "midsize", "taxiAdBoard": "midsize", "taxiCheckered": "midsize",
    "wagon": "midsize",
    "exoticCoupe": "exotic", "patrolSedan": "police_sedan", "patrolSuv": "police_suv", "compactSuv": "compact_suv",
    "fullSizeSuv": "full_size_suv", "minivan": "minivan", "pickup": "pickup", "deliveryVan": "van",
    "boxTruck": "box_truck", "cityBus": "city_bus",
}
PINNED_BLENDER = "Blender 4.5.3"
PACKING = dict(
    files="<type>/<part>.normal.png: 4096 x 4096 RGB, 8 bits, linear; <type>/<part>.hao.png: 4096 x 4096 RGBA, 8 bits, linear; rows top to bottom",
    normal="tangent-space normal of the part's height field, x along +column, y image up (-row; OpenGL convention), z out, each n * 0.5 + 0.5",
    tread=("a square tile as long around the tyre as the tread is wide; columns across the tread from the inboard edge (left) to "
           "the outboard edge (right), rows around the tyre (row 0 first as the wheel's angle grows), repeating top to bottom"),
    tread_hao=("R height (0 the groove floor at new depth, 1 the tread's top); G ambient occlusion of the relief (1 open); "
               "B void (1 deeper than 0.5 mm under the top); A wear-bar footprint, one bar a main groove in the tile's middle pitch "
               "(the shader raises it on car/tread/wear-bars count tiles only)"),
    sidewall=("180 degrees of the sidewall at mid-height (twice around a tyre); columns around the tyre, clockwise seen from "
              "outboard, repeating left to right; rows from the shoulder (row 0) to the bead (last row)"),
    sidewall_hao=("R height over car/sidewall/<type> relief_range_mm; G ambient occlusion (1 open); B the size code's letters; "
                  "A raised ribs (rim protector, buttress)"),
    knots=("per tyre: [map mm, mesh mm] pairs, piecewise linear, from the map's column (mm across the tread, centred, outboard "
           "positive) to the tyre's axial position (mm from the wheel's pivot, outboard positive): the band's edges and each "
           "main groove"),
)


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def blender_version(blender: str) -> str:
    out = subprocess.run([blender, "--version"], capture_output=True, text=True, check=True).stdout
    first = out.strip().splitlines()[0].strip()
    if not first.startswith(PINNED_BLENDER):
        raise SystemExit(f"{blender} is {first!r}; the maps are baked with {PINNED_BLENDER}")
    return first


def records() -> dict:
    doc = json.loads(RECORDS.read_text())
    return {r["id"]: {k: (v["value"] if isinstance(v, dict) else v) for k, v in r.get("params", {}).items()} for r in doc["records"]}


def bodies() -> list[tuple[str, str, list[dict]]]:
    """(set, body, mapped LOD records) of every body of the three sets, from their catalogues, GLB digests checked."""
    out = []
    for s, path in SETS.items():
        for body, rec in sorted(json.loads(path.read_text())["vehicles"].items()):
            lods = rec["lods"][:MAPPED_LODS]
            if not lods[0]["url"].startswith(PREFIX[s]):
                continue   # fleet-v3's catalogue also lists bodies outside the set's folder (not shipped)
            for lod in lods:
                data = (PUBLIC / lod["url"].lstrip("/")).read_bytes()
                if hashlib.sha256(data).hexdigest() != lod["sha256"] or len(data) != lod["bytes"]:
                    raise SystemExit(f"{lod['url']} is not the GLB {rel(path)} lists")
            out.append((s, body, lods))
    return out


def treads_root() -> Path:
    """The maps' folder: EO_VEHICLE_TREADS_ROOT when it is set and not empty, else <repo>/external/vehicle-treads."""
    v = os.environ.get(TREADS_ENV, "")
    return Path(v).expanduser() if v else ROOT / TREADS_REL


def listed_files() -> list[dict]:
    """Every file the list pins: path (under the maps' folder), sha256, bytes."""
    out = []
    for t, parts in json.loads(LIST.read_text())["types"].items():
        for part in PARTS:
            for k in FILES:
                f = parts[part][k]
                if f["path"] != f"{t}/{part}.{k}.png" or t not in TYPES or len(f["sha256"]) != 64:
                    raise SystemExit(f"{rel(LIST)}: refused entry {f['path']}")
                int(f["sha256"], 16)
                out.append(f)
    return out


def matches(p: Path, f: dict) -> bool:
    return p.is_file() and p.stat().st_size == f["bytes"] and file_sha(p) == f["sha256"]


def run_blender(blender: str, args: list[str], log: Path) -> None:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with log.open("w") as f:
        r = subprocess.run([blender, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(BAKE), "--", *args],
                           stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    if r.returncode != 0:
        raise SystemExit(f"bake_treads.py failed ({r.returncode}); see {log}")


def measure(blender: str, todo: list, staging: Path) -> dict:
    staging.mkdir(parents=True, exist_ok=True)
    listing = [dict(url=l["url"], path=str(PUBLIC / l["url"].lstrip("/")), sha256=l["sha256"]) for _, _, lods in todo for l in lods]
    (staging / "measure.list.json").write_text(json.dumps(listing, indent=1) + "\n")
    out = staging / "measure.json"
    run_blender(blender, ["--measure", str(staging / "measure.list.json"), "--out", str(out)], staging / "measure.log")
    return json.loads(out.read_text())


def bake(blender: str, kind: str, part: str, staging: Path) -> dict:
    out = staging / kind
    out.mkdir(parents=True, exist_ok=True)
    report = out / f"{part}.report.json"
    run_blender(blender, ["--records", str(RECORDS), "--type", kind, "--part", part, "--normal", str(out / f"{part}.normal.png"),
                          "--hao", str(out / f"{part}.hao.png"), "--report", str(report)], out / f"{part}.log")
    rep = json.loads(report.read_text())
    print(f"{kind}/{part}: {rep['seconds']} s, {rep['normal']['bytes']} + {rep['hao']['bytes']} bytes", flush=True)
    return dict(type=kind, part=part, dir=out, report=rep)


# --------------------------------------------------------------------------------------------
# Laying the maps on each body's tyres
# --------------------------------------------------------------------------------------------

def tyre_entry(t: dict, design: dict, lod0_grooves: list) -> dict:
    """A measured tyre as the list keeps it, with its tiles and knots. Every level of detail lays the map's grooves on the
    finest level's modelled grooves (when their count is the map's), so the pattern does not move between levels."""
    k_map = design["grooves_mm"]
    W = design["width_mm"]
    b0, b1 = t["band_mm"]
    mesh = sorted(g["centre_mm"] for g in t["grooves"])
    knots = [[-W / 2, b0]]
    if len(lod0_grooves) == len(k_map) and b0 < lod0_grooves[0] and lod0_grooves[-1] < b1:
        knots += [[g, m] for g, m in zip(k_map, lod0_grooves)]
    knots.append([W / 2, b1])
    r = t["outer_radius_mm"]
    return dict(axial_mm=t["axial_mm"], band_mm=t["band_mm"], outer_radius_mm=r, bead_radius_mm=t["bead_radius_mm"],
                shoulder_radius_mm=t["shoulder_radius_mm"], tread=t["tread"], cut_share=t["cut_share"], grooves_mm=mesh,
                groove_depths_mm=[g["depth_mm"] for g in sorted(t["grooves"], key=lambda g: g["centre_mm"])],
                tread_tiles=max(1, round(2 * math.pi * r / design["tile_mm"])), knots_mm=[[round(a, 2), round(b, 2)] for a, b in knots])


def body_entry(s: str, body: str, lods: list[dict], measured: dict, designs: dict) -> dict:
    kind = TYPE_OF.get(body, "passenger")
    design = designs[kind]
    first = measured[lods[0]["url"]]
    tyres0 = [t for w in first.values() for t in w["tyres"]]
    if not tyres0:
        raise SystemExit(f"{lods[0]['url']}: no tyre found on any wheel")
    looks = {t["tread"] for t in tyres0}
    counts = {len(t["grooves"]) for t in tyres0}
    k_map = len(design["grooves_mm"])
    if "patterned" in looks:
        face, why = "off", "the GLB models a tread pattern (lateral cuts or many grooves): the map would cut a second pattern over it; sidewall map only"
    elif counts == {0}:
        face, why = "on", "slick tread face: the map's grooves are laid across the measured band"
    elif counts == {k_map}:
        face, why = "on", f"{k_map} modelled grooves: the map's {k_map} grooves are laid on them (knots)"
    else:
        face, why = "off", f"{sorted(counts)} modelled grooves, the {kind} map has {k_map}: sidewall map only"
    out_lods = []
    for i, lod in enumerate(lods):
        wheels = {}
        for w, m in sorted(measured[lod["url"]].items()):
            ts0 = first.get(w, {}).get("tyres", [])
            if len(ts0) != len(m["tyres"]):
                raise SystemExit(f"{lod['url']} {w}: {len(m['tyres'])} tyres, LOD0 has {len(ts0)}")
            wheels[w] = [tyre_entry(t, design, sorted(g["centre_mm"] for g in t0["grooves"])) for t, t0 in zip(m["tyres"], ts0)]
        out_lods.append(dict(url=lod["url"], sha256=lod["sha256"], wheels=wheels))
    return dict(set=s, body=body, glb_sha256=lods[0]["sha256"], type=kind, brake=f"car/brake/{BRAKE_OF[body]}",
                tread=sorted(looks)[0] if len(looks) == 1 else "mixed", tread_face=face, why=why, lods=out_lods)


def designs_of(recs: dict) -> dict:
    """Each type's tile figures for laying the maps, from the records (as bake_treads.py draws them)."""
    out = {}
    for kind in TYPES:
        R = recs[f"car/tread/{kind}"]
        W = R["tread_width_mm"]
        if "rib_widths_mm" in R:
            x, centres = -W / 2, []
            for i, r in enumerate(R["rib_widths_mm"][:-1]):
                x += r
                centres.append(round(x + R["main_groove_width_mm"] / 2, 3))
                x += R["main_groove_width_mm"]
        else:
            k, g = int(R["main_grooves"]), R["main_groove_spacing_mm"]
            centres = [round((i - (k - 1) / 2) * g, 3) for i in range(k)]
        out[kind] = dict(width_mm=W, tile_mm=W, depth_mm=R["new_depth_mm"], grooves_mm=centres)
    return out


def documents(types: dict, entries: dict, reports: dict, blender: str, settings: dict) -> tuple[dict, dict]:
    listing = dict(generated_by=rel(Path(__file__)), root=TREADS_REL, root_env=TREADS_ENV, store=STORE, packing=PACKING,
                   records=dict(path=rel(RECORDS), sha256=file_sha(RECORDS)), mapped_lods=MAPPED_LODS,
                   types=types, bodies=dict(sorted(entries.items())))
    prov = dict(
        schemaVersion=1,
        asset="vehicle-treads",
        name="Baked tread and sidewall maps of three generic tyre types, and every fleet tyre measured (LOD0, LOD1)",
        licence="Original work of the Earth Online contributors: patterns drawn from the sourced figures in car-wheels.json, no maker's tread traced",
        thirdPartyContent=False,
        sourcePixels="none: drawn from numbers (car-wheels.json); occlusion baked from the drawn heights",
        location=f"not in the repository: {TREADS_REL}/<type>/ (or {TREADS_ENV}), from the asset store by SHA-256 (--fetch)",
        generator=rel(Path(__file__)),
        generatorSha256=file_sha(Path(__file__)),
        recipeSha256={rel(BAKE): file_sha(BAKE)},
        records={rel(RECORDS): file_sha(RECORDS)},
        blender=blender,
        settings=settings,
        packing=PACKING,
        consumer=f"{rel(LIST)} (eo-agents automotive/treads.rs, vehicle registration); no shader reads the maps yet",
        types=reports,
        glbs={l["url"]: l["sha256"] for e in entries.values() for l in e["lods"]},
    )
    return listing, prov


def settings_of_bake() -> dict:
    """The bake's fixed settings, read from bake_treads.py's own constants."""
    keys = ("SIZE", "MESH", "AA_SAMPLES", "AO_SAMPLES", "SEED", "THREADS", "AO_TREAD_DEPTHS", "AO_SIDEWALL_MM", "GUTTER_FILL_PX",
            "VOID_BELOW_MM", "SIDEWALL_ARC_DEG", "SIDEWALL_BASE_MM", "SIZE_CODES", "RIM_RIB_AT", "RIM_RIB_HALF_MM", "TEXT_AT",
            "SERRATION_BAND", "BUTTRESS_FROM", "BUTTRESS_EVERY_DEG", "BUTTRESS_WIDTH_MM", "LETTER_STROKE", "LETTER_ADVANCE",
            "LETTER_EDGE_MM", "SIPE_WAVE_MM", "TRIANGLE_STEPS", "BIN_MM", "LAND_WINDOW_MM", "BAND_DEPTH_MM", "GROOVE_MIN_MM",
            "GROOVE_MIN_WIDTH_MM", "CUT_DEPTH_MM", "PATTERN_SHARE", "MAX_RIBBED_GROOVES", "DUAL_GAP_M")
    found = {}
    for line in BAKE.read_text().splitlines():
        name = line.split("=", 1)[0].strip()
        if name in keys and name not in found and "=" in line:
            found[name] = line.split("=", 1)[1].split("#", 1)[0].strip()
    missing = [k for k in keys if k not in found]
    if missing:
        raise SystemExit(f"bake_treads.py lacks {missing}")
    return found


def dump(value) -> str:
    """JSON with one-space indent; a list of numbers or strings, or of such lists, on one line."""
    def flat(v) -> bool:
        return isinstance(v, list) and all(not isinstance(x, (dict, list)) or (isinstance(x, list) and flat(x)) for x in v)

    def go(v, pad: str) -> str:
        if isinstance(v, dict):
            if not v:
                return "{}"
            inner = pad + " "
            return "{\n" + ",\n".join(f"{inner}{json.dumps(k)}: {go(x, inner)}" for k, x in v.items()) + "\n" + pad + "}"
        if isinstance(v, list) and not flat(v):
            inner = pad + " "
            return "[\n" + ",\n".join(inner + go(x, inner) for x in v) + "\n" + pad + "]"
        return json.dumps(v, separators=(", ", ": "))
    return go(value, "") + "\n"


# --------------------------------------------------------------------------------------------
# Check, push, fetch
# --------------------------------------------------------------------------------------------

def check() -> int:
    if not (LIST.is_file() and PROVENANCE.is_file()):
        print(f"{rel(LIST)} or {rel(PROVENANCE)} is missing")
        return 1
    listing = json.loads(LIST.read_text())
    prov = json.loads(PROVENANCE.read_text())
    todo = bodies()
    want = {lods[0]["url"]: lods for _, _, lods in todo}
    bad = []
    if set(listing["bodies"]) != set(want):
        bad.append(f"listed bodies {sorted(set(listing['bodies']) ^ set(want))} differ from the catalogues")
    if (listing.get("root"), listing.get("root_env"), listing.get("store"), listing.get("packing")) != (TREADS_REL, TREADS_ENV, STORE, PACKING):
        bad.append(f"{rel(LIST)}: root, root_env, store or packing is not this script's")
    if listing["records"] != dict(path=rel(RECORDS), sha256=file_sha(RECORDS)):
        bad.append(f"{rel(RECORDS)} changed since the maps were baked from it")
    for url, e in listing["bodies"].items():
        lods = want.get(url, [])
        if [(l["url"], l["sha256"]) for l in e["lods"]] != [(l["url"], l["sha256"]) for l in lods]:
            bad.append(f"{url}: measured from another build")
        for l in e["lods"]:
            if prov["glbs"].get(l["url"]) != l["sha256"]:
                bad.append(f"{l['url']}: provenance and list differ")
    for t in TYPES:
        for part in PARTS:
            outs = {k: listing["types"][t][part][k] for k in FILES}
            if prov["types"].get(t, {}).get(part, {}).get("outputs") != outs:
                bad.append(f"{t}/{part}: provenance and list differ")
    root, present, absent = treads_root(), 0, 0
    for f in listed_files():
        path = root / f["path"]
        if not path.exists():
            absent += 1
        elif matches(path, f):
            present += 1
        else:
            bad.append(f"{path}: drifted from {rel(LIST)}")
    if prov.get("recipeSha256") != {rel(BAKE): file_sha(BAKE)}:
        bad.append(f"{rel(BAKE)} is not the script that baked the maps")
    for b in bad:
        print(b)
    print(f"vehicle treads: {present} files present and correct, {absent} not fetched, in {root}")
    print("vehicle treads: " + ("in step" if not bad else "DRIFT"))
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
    """Upload each listed map, checked against the list first, to <EO_ASSET_REMOTE>/sha256/<sha256>."""
    remote, rclone, root = asset_remote(), rclone_bin(), treads_root()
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
    print(f"pushed {up} tread map files, {held} already in the store")
    return 0


def fetch() -> int:
    """Download each listed map from <EO_ASSET_REMOTE>/sha256/<sha256> into the maps' folder, checked by bytes and SHA-256."""
    remote, rclone, root = asset_remote(), rclone_bin(), treads_root()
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
    print(f"fetched {got} tread map files into {root}, {ok} already there and correct")
    return 0


def summary(entries: dict) -> None:
    for url, e in sorted(entries.items()):
        t0 = next(t for w in e["lods"][0]["wheels"].values() for t in w)
        t1 = next(t for w in e["lods"][-1]["wheels"].values() for t in w)
        print(f"{e['set']:11} {e['body']:17} {e['type']:11} {e['tread']:9} {e['tread_face']:3} R {t0['outer_radius_mm']:5.1f} "
              f"sh {t0['shoulder_radius_mm']} bead {t0['bead_radius_mm']:5.1f} band {t0['band_mm']} cut {t0['cut_share']} "
              f"grooves {t0['grooves_mm']} d {t0['groove_depths_mm']} | lod1 {t1['tread']} R {t1['outer_radius_mm']:5.1f} "
              f"g {t1['grooves_mm']} | duals {max(len(w) for w in e['lods'][0]['wheels'].values())}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blender", help=f"path to {PINNED_BLENDER}")
    ap.add_argument("--staging", type=Path, help="scratch folder for the bakes (default: a new temporary folder)")
    ap.add_argument("--jobs", type=int, default=2, help="bakes at once (each uses bake_treads.THREADS threads)")
    ap.add_argument("--measure-only", action="store_true", help="measure the fleet's tyres and print them; write nothing")
    ap.add_argument("--check", action="store_true", help="verify only; bake and write nothing")
    ap.add_argument("--verify", action="store_true", help="measure and bake into the staging folder and compare; write nothing")
    ap.add_argument("--push", action="store_true", help="upload the listed maps to the asset store (EO_ASSET_REMOTE)")
    ap.add_argument("--fetch", action="store_true", help="download the listed maps from the asset store and check them (no Blender)")
    a = ap.parse_args(argv)
    if a.check:
        return check()
    if a.push:
        return push()
    if a.fetch:
        return fetch()
    if not a.blender:
        ap.error("--blender is required to bake (or pass --check)")
    version = blender_version(a.blender)
    staging = a.staging or Path(tempfile.mkdtemp(prefix="vehicle-treads-"))
    staging.mkdir(parents=True, exist_ok=True)
    todo = bodies()
    designs = designs_of(records())
    measured = measure(a.blender, todo, staging)
    entries = {lods[0]["url"]: body_entry(s, b, lods, measured, designs) for s, b, lods in todo}
    summary(entries)
    if a.measure_only:
        (staging / "bodies.json").write_text(dump(entries))
        print(f"measured {len(entries)} bodies; nothing written outside {staging}")
        return 0
    jobs = [(t, p) for t in TYPES for p in PARTS]
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        baked = list(pool.map(lambda j: bake(a.blender, *j, staging), jobs))
    types: dict = {t: {} for t in TYPES}
    reports: dict = {t: {} for t in TYPES}
    for b in baked:
        files = {}
        for k in FILES:
            data = (b["dir"] / f"{b['part']}.{k}.png").read_bytes()
            files[k] = dict(path=f"{b['type']}/{b['part']}.{k}.png", sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        rep = b["report"]
        figures = {k: rep[k] for k in ("tile_length_mm", "tread_width_mm", "new_depth_mm", "groove_centres_mm", "void_ratio",
                                       "length_mm", "span_mm", "size_code", "relief_range_mm") if k in rep}
        types[b["type"]][b["part"]] = dict(files, **figures)
        reports[b["type"]][b["part"]] = dict(outputs=files, report={k: v for k, v in rep.items() if k not in ("normal", "hao")})
    if a.verify:
        listing = json.loads(LIST.read_text())
        bad = [f"{t}/{p}" for t in TYPES for p in PARTS if types[t][p] != listing["types"][t][p]]
        bad += [u for u, e in entries.items() if listing["bodies"].get(u) != e]
        for x in bad:
            print(f"{x}: differs from the shipped list")
        print("vehicle treads: " + ("reproduced byte for byte" if not bad else f"{len(bad)} entries differ"))
        return 1 if bad else 0
    for b in baked:
        dest = treads_root() / b["type"]
        dest.mkdir(parents=True, exist_ok=True)
        for k in FILES:
            shutil.copyfile(b["dir"] / f"{b['part']}.{k}.png", dest / f"{b['part']}.{k}.png")
    listing, prov = documents(types, entries, reports, version, settings_of_bake())
    LIST.write_text(dump(listing))
    PROVENANCE.write_text(dump(prov))
    print(f"wrote {len(baked)} map pairs into {treads_root()}, {len(entries)} bodies into {rel(LIST)} and {rel(PROVENANCE)}; logs in {staging}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

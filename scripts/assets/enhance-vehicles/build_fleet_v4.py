#!/usr/bin/env python3
"""Build fleet-v4: ten fleet-v3 car bodies with photoreal detail, beside fleet-v3.

fleet-v4 replaces a fleet-v3 body key by key, and only under eo-app's
`--fleet-v4` switch (off by default): the catalogue overlay this script writes,
native/eo-agents/data/fleet-v4.json, swaps a body's three LOD files for its
fleet-v4 ones. fleet-v3 itself and native/eo-agents/data/agents-js.json are
never touched.

Every body is built here, headless, with the pinned Blender 4.5.3 LTS: its
`enhance_<body>.py` on the body's fleet-v3 LOD0, then `build_lods.py` (LOD1 and
LOD2 from that LOD0). The build is deterministic (two runs give the same
bytes), and the digests recorded are the scripts that ran.

The scripts come from the authoring run of 2026-11-29/30 (commit
AUTHORING_COMMIT), fixed after the gate review of 2026-11-30 (NOTES). That run's
own GLBs are not shipped: it kept editing `common_parts.py` and
`build_lods.py` after exporting most bodies, and the versions that made them
are not recoverable. Its recorded digests stay in each body's `authoringRun`
record, for history.

Writes (from the repository root):
  public/assets/vehicles/fleet-v4/<body>-lod{0,1,2}.glb
  public/assets/vehicles/fleet-v4/fleet-v4.provenance.json
  native/eo-agents/data/fleet-v4.json
and then, through build_masks.py, each body's baked wear masks (not in the
repository: external/vehicle-masks/fleet-v4/<body>-lod0.masks.png and
.mask-uv.bin, pinned by native/eo-agents/data/vehicle-masks.json, with their
provenance beside it).

Usage:
  python3 scripts/assets/enhance-vehicles/build_fleet_v4.py --blender <Blender 4.5.3> [--staging DIR]
  python3 scripts/assets/enhance-vehicles/build_fleet_v4.py --check

`--check` builds nothing: it verifies the GLBs, the provenance and the overlay
against each other and against fleet-v3's source LOD0s, then the masks
(`build_masks.py --check`), and exits 1 on drift.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
V3 = ROOT / "public" / "assets" / "vehicles" / "fleet-v3"
V4 = ROOT / "public" / "assets" / "vehicles" / "fleet-v4"
PROVENANCE = V4 / "fleet-v4.provenance.json"
OVERLAY = ROOT / "native" / "eo-agents" / "data" / "fleet-v4.json"

PINNED_BLENDER = "Blender 4.5.3"
# The commit holding the authoring run's scripts, GLBs and fleet-v3 build report
# (branch backup/live-checkout-2026-11-30): each body's `authoringRun` record.
AUTHORING_COMMIT = "606b0899"
AUTHORING_REPORT = "public/assets/vehicles/fleet-v3/build-report.json"

BODIES = {
    # body: the scripts it runs, in order (enhance first; build_lods is shared)
    "coupe": ["enhance_coupe.py"],
    "compactSuv": ["enhance_compact_suv.py"],
    "patrolSuv": ["enhance_patrol_suv.py", "enhance_compact_suv.py"],
    "deliveryVan": ["enhance_delivery_van.py"],
    "sedan": ["enhance_sedan.py"],
    "sedanSport": ["enhance_sedan_sport.py"],
    "sedanLuxe": ["enhance_sedan_luxe.py"],
    "compactHatch": ["enhance_compact_hatch.py"],
    "compactHatchCross": ["enhance_compact_hatch_cross.py"],
    "compactHatchSport": ["enhance_compact_hatch_sport.py"],
}
SHARED = ["common_parts.py", "build_lods.py"]
# Read by build_lods.py, from main's scripts/assets.
UPSTREAM = ["scripts/assets/vehicle_mid_lod.py", "scripts/assets/export-skill-vehicle-lods.py"]

# What the gate review of 2026-11-30 fixed, every body: the door-mirror glass faces the driver and
# reflects as chromium glass (45 %), not a white cap seen from behind; satin wheel nuts, not a chrome
# speck; LOD1 drops the grille and intake lattices instead of decimating them into shards and stray
# struts; the wheel-arch liners' ends stay inside the body below the axle.
COMMON_FIXES = ("gate review 2026-11-30: mirror glass faces the driver at 45 % reflectance; satin wheel nuts; "
                "LOD1 drops grille and intake lattices; arch-liner ends clamped inside the body below the axle")
NOTES = {
    "coupe": "twin spokes made radial (they read as skewed)",
    "compactSuv": "no front skid plate (it read as a slab jutting out), a flatter front bumper, and both bumper wraps run flush into the wheel arches (a dark flap stood out behind the rear wheel)",
    "patrolSuv": "both bumper wraps run flush into the wheel arches (the shared SUV platform)",
    "deliveryVan": "",
    "sedan": "door handles and mirrors as the committed common_parts.py builds them (the authoring run's handles had chrome inlays)",
    "sedanSport": "door handles and mirrors as the committed common_parts.py builds them",
    "sedanLuxe": "door handles and mirrors as the committed common_parts.py builds them",
    "compactHatch": "mirrors and arch liners as the committed common_parts.py builds them",
    "compactHatchCross": "mirrors and arch liners as the committed common_parts.py builds them",
    "compactHatchSport": "lower air dam narrowed to the bumper's forward face inside a gloss-black bezel, its diagonal struts removed (its edges tore into ragged paint)",
}

# Which of the authoring run's GLBs its own scripts (commit AUTHORING_COMMIT) rebuild byte for byte:
# measured 2026-11-30 with Blender 5.3.0 (the exporter string in that run's GLBs, glTF I/O v5.3.43);
# with Blender 4.5.3 none is byte-identical. The other bodies' runs used common_parts.py and
# build_lods.py versions edited away afterwards.
AUTHORING_REPRODUCED = {
    "patrolSuv": dict(reproducedWith="Blender 5.3.0 from the scripts at commit 606b0899: all three GLBs byte for byte"),
    "deliveryVan": dict(reproducedWith="Blender 5.3.0 from the scripts at commit 606b0899: LOD0 byte for byte; LOD1 and LOD2 were made by an earlier build_lods.py"),
    "coupe": dict(reproducedWith="Blender 5.3.0 from the scripts at commit 606b0899: LOD2 byte for byte; LOD0 and LOD1 within 2 mm (common_parts.py edited after the run)"),
}

LICENCE = "Original work of this repository (Earth Online contributors): the fleet-v3 hand-built bodies, detailed by the scripts named here; no third-party geometry or pixels"
REFERENCES = ("Look-only concept images (front three-quarter, rear three-quarter and side views per body) made with an "
              "image generator in the authoring agent's workspace; not in the repository, and no pixel, trace or "
              "geometry from them is in the asset. No text- or image-to-3D generator was used: every part is built "
              "by Blender Python in the scripts named here")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    return sha256(path.read_bytes())


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def glb_facts(data: bytes) -> dict:
    """Triangles (per drawn node), node and material counts and the exporter of a GLB."""
    magic, version, total = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2 or total != len(data):
        raise ValueError("not a glTF 2.0 binary")
    jlen, jtype = struct.unpack_from("<II", data, 12)
    if jtype != 0x4E4F534A:
        raise ValueError("first chunk is not JSON")
    doc = json.loads(data[20:20 + jlen])
    acc = doc["accessors"]

    def tris(mesh: int) -> int:
        n = 0
        for p in doc["meshes"][mesh]["primitives"]:
            if p.get("mode", 4) != 4:
                continue
            n += (acc[p["indices"]]["count"] if "indices" in p else acc[p["attributes"]["POSITION"]]["count"]) // 3
        return n

    total_tris = 0
    stack = list(doc["scenes"][doc.get("scene", 0)]["nodes"])
    while stack:
        node = doc["nodes"][stack.pop()]
        if "mesh" in node:
            total_tris += tris(node["mesh"])
        stack.extend(node.get("children", []))
    return dict(triangles=total_tris, nodes=len(doc.get("nodes", [])), materials=len(doc.get("materials", [])),
                exporter=doc.get("asset", {}).get("generator", ""))


def git_show(rev: str, path: str) -> bytes | None:
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"{rev}:{path}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def authoring_report(previous: dict | None) -> dict:
    """The authoring run's per-body record (LOD digests and recorded recipe), from
    its commit, else from the provenance written before (the commit may be gone)."""
    raw = git_show(AUTHORING_COMMIT, AUTHORING_REPORT)
    if raw is not None:
        bodies = json.loads(raw)["bodies"]
        return {
            key: dict(
                lods=[dict(file=l["file"], sha256=l["sha256"], bytes=l["bytes"], triangles=l["triangles"]) for l in bodies[key]["lods"]],
                recordedRecipeSha256={k: v for k, v in bodies[key]["recipeSha256"].items() if "enhance-vehicles/" in k},
            )
            for key in BODIES
        }
    if previous is None:
        raise SystemExit(f"commit {AUTHORING_COMMIT} is not in this clone and no earlier {rel(PROVENANCE)} records it")
    return {key: {k: v for k, v in b["authoringRun"].items() if k not in ("commit", "reproducedWith")} for key, b in previous["bodies"].items()}


def blender_version(blender: str) -> str:
    out = subprocess.run([blender, "--version"], capture_output=True, text=True, check=True).stdout
    first = out.strip().splitlines()[0].strip()
    if not first.startswith(PINNED_BLENDER):
        raise SystemExit(f"{blender} is {first!r}; fleet-v4 is built with {PINNED_BLENDER}")
    return first


def run_blender(blender: str, script: Path, args: list[str], log: Path, cwd: Path) -> None:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with log.open("w") as f:
        r = subprocess.run([blender, "--background", "--factory-startup", "--python-exit-code", "1",
                            "--python", str(script), "--", *args], stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=env)
    if r.returncode != 0:
        raise SystemExit(f"{script.name} failed ({r.returncode}); see {log}")


def v3_record(key: str) -> dict:
    return json.loads((V3 / "build-report.json").read_text())["bodies"][key]


def recipe(key: str) -> dict:
    files = [HERE / s for s in BODIES[key]] + [HERE / s for s in SHARED] + [ROOT / u for u in UPSTREAM]
    return {rel(p): file_sha(p) for p in files}


def build(blender: str, staging: Path) -> str:
    version = blender_version(blender)
    for key, scripts in BODIES.items():
        src = V3 / f"{key}-lod0.glb"
        out = staging / key
        out.mkdir(parents=True, exist_ok=True)
        print(f"{key}: {scripts[0]} on {rel(src)}", flush=True)
        run_blender(blender, HERE / scripts[0], ["--src", str(src), "--out-dir", str(out)], out / "enhance.log", staging)
        run_blender(blender, HERE / "build_lods.py", ["--body", key, "--lod0", str(out / f"{key}-lod0.glb"), "--out-dir", str(out)],
                    out / "build_lods.log", staging)
        for k in range(3):
            shutil.copyfile(out / f"{key}-lod{k}.glb", V4 / f"{key}-lod{k}.glb")
    return version


def lod_record(path: Path) -> tuple[dict, dict]:
    data = path.read_bytes()
    facts = glb_facts(data)
    return dict(file=path.name, sha256=sha256(data), bytes=len(data), triangles=facts["triangles"]), facts


def manifests(blender: str | None, authoring: dict, previous: dict | None) -> tuple[dict, dict]:
    bodies, outputs, overlay = {}, {}, {}
    for key in BODIES:
        v3 = v3_record(key)
        src = V3 / f"{key}-lod0.glb"
        src_sha = file_sha(src)
        if src_sha != v3["lods"][0]["sha256"]:
            raise SystemExit(f"{rel(src)} does not match fleet-v3's build report")
        lods, facts = [], []
        for k in range(3):
            r, f = lod_record(V4 / f"{key}-lod{k}.glb")
            lods.append(r)
            facts.append(f)
        exporters = sorted({f["exporter"] for f in facts})
        if blender is None:
            blender = previous["bodies"][key]["blender"] if previous else None
        rec = dict(
            vehicleId=v3["vehicleId"], body=key, label=v3["label"], lengthM=v3["lengthM"], wheelRadiusM=v3["wheelRadiusM"],
            typeIds=v3["typeIds"], lods=lods,
            replaces=[dict(file=f"fleet-v3/{l['file']}", sha256=l["sha256"], bytes=l["bytes"], triangles=l["triangles"]) for l in v3["lods"]],
            source=dict(file=rel(src), sha256=src_sha, bytes=src.stat().st_size,
                        method="fleet-v3's hand-built body (scripts/assets/export-skill-vehicle-lods.py), detailed by the enhance script below"),
            blender=blender,
            gltfExporter=exporters[0] if len(exporters) == 1 else exporters,
            recipeSha256=recipe(key),
            reproducible=True,
            fixes=COMMON_FIXES + ("; " + NOTES[key] if NOTES[key] else ""),
            authoringRun=dict(commit=AUTHORING_COMMIT, **authoring[key], **AUTHORING_REPRODUCED.get(key, {})),
            status="candidate; interaction and blind visual review required",
        )
        bodies[key] = rec
        overlay[key] = dict(lods=[dict(url=f"/assets/vehicles/fleet-v4/{l['file']}", sha256=l["sha256"], bytes=l["bytes"]) for l in lods])
        for k, l in enumerate(lods):
            outputs[f"assets/vehicles/fleet-v4/{l['file']}"] = dict(path=f"public/assets/vehicles/fleet-v4/{l['file']}", sha256=l["sha256"],
                                                                     bytes=l["bytes"], triangles=l["triangles"], body=key, lod=k)
    provenance = dict(
        schemaVersion=1,
        asset="fleet-v4",
        name="Fleet v4: ten fleet-v3 car bodies with photoreal detail",
        replaces="public/assets/vehicles/fleet-v3, body by body, only under eo-app --fleet-v4 (off by default)",
        licence=LICENCE,
        thirdPartyContent=False,
        sourcePixels="none",
        copyrightOwner="Earth Online contributors",
        references=REFERENCES,
        generator=rel(Path(__file__)),
        generatorSha256=file_sha(Path(__file__)),
        consumer="native/eo-agents/data/fleet-v4.json (eo-agents catalog `AgentsJs::apply_fleet_v4`); every GLB is SHA-256 checked at load",
        frame="lhd-v1, as fleet-v3: glTF +Y up, +X left, +Z toward the nose, metres, the ground at y = 0",
        bodies=bodies,
        outputs=dict(sorted(outputs.items())),
    )
    ov = dict(generated_by=rel(Path(__file__)), replaces="fleet-v3", vehicles=overlay)
    return provenance, ov


def write_json(path: Path, value: dict, indent: int) -> None:
    path.write_text(json.dumps(value, indent=indent) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blender", help=f"path to {PINNED_BLENDER}")
    ap.add_argument("--staging", type=Path, help="scratch folder for the Blender runs (default: a new temporary folder)")
    ap.add_argument("--check", action="store_true", help="verify only; build and write nothing")
    a = ap.parse_args()
    previous = json.loads(PROVENANCE.read_text()) if PROVENANCE.is_file() else None
    if a.check:
        if previous is None:
            print(f"{rel(PROVENANCE)} is missing")
            return 1
        authoring = {key: {k: v for k, v in b["authoringRun"].items() if k not in ("commit", "reproducedWith")} for key, b in previous["bodies"].items()}
        prov, ov = manifests(None, authoring, previous)
        prov["generatorSha256"] = previous["generatorSha256"]
        ok = prov == previous and ov == json.loads(OVERLAY.read_text())
        print("fleet-v4: " + ("in step" if ok else "DRIFT between the GLBs, the provenance and the overlay"))
        return 0 if ok and masks(["--check"]) == 0 else 1
    if not a.blender:
        ap.error("--blender is required to build (or pass --check)")
    authoring = authoring_report(previous)
    V4.mkdir(parents=True, exist_ok=True)
    staging = a.staging or Path(tempfile.mkdtemp(prefix="fleet-v4-"))
    staging.mkdir(parents=True, exist_ok=True)
    version = build(a.blender, staging)
    prov, ov = manifests(version, authoring, previous)
    write_json(PROVENANCE, prov, 2)
    write_json(OVERLAY, ov, 1)
    print(f"wrote {rel(PROVENANCE)} and {rel(OVERLAY)}; Blender logs in {staging}")
    # Each body's wear masks, baked from the LOD0 just written (registration requires them).
    return masks(["--blender", a.blender, "--set", "fleet-v4", "--staging", str(staging / "masks")])


def masks(args: list[str]) -> int:
    return subprocess.run([sys.executable, str(HERE / "build_masks.py"), *args], cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main())

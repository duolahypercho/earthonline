"""Lossless, self-contained street inputs for a local Earth Online sandbox."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil

BOX = Path(__file__).resolve().parents[1]
GALLERY = os.environ.get("EO_WALK_GALLERY", "street-walks")
if GALLERY not in {"street-walks", "street-creator"}:
    raise ValueError("Unknown sandbox gallery")
OUT = BOX.parent / GALLERY
NAMES = [
    ("Fulton", "Chain of Lakes Drive"),
    ("Powell", "Jackson Street"),
    ("Forest Hill", "Laguna Honda Boulevard"),
    ("Geary", "26th Avenue"),
    ("Guerrero", "Cesar Chavez Street"),
    ("Sloat", "47th Avenue"),
]


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def save(target, data):
    if target.exists() and target.read_bytes() == data:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name("." + target.name + ".partial")
    tmp.write_bytes(data)
    os.replace(tmp, target)


def write_json(target, data):
    save(target, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())


def credits():
    for name in ["NOTICE", "LICENSE", "THIRD_PARTY_NOTICES.md", "records/sources.json"]:
        save(OUT / "credits" / name, (BOX / name).read_bytes())
    for directory, pattern in [
        ("LICENSES", "*.txt"), ("records", "**/*.NOTICE.txt"),
        ("public/data/sf", "*.NOTICE.txt")
    ]:
        for file in (BOX / directory).glob(pattern):
            save(OUT / "credits" / file.relative_to(BOX), file.read_bytes())


def stage(label, batch, number):
    place = f"place_{number:02}"
    patch = BOX / "check" / label / place
    scene = BOX / "render" / batch / place
    exports = Path(json.loads((scene / "scene_audit.json").read_bytes())["export_dir"])
    if json.loads((patch / "cpu_verify.json").read_bytes())["verdict"] != "PASS":
        raise ValueError(f"{place} has no passing export")
    # The films and the light packages must represent exactly the same scene.
    visual = ["street.glb", "terrain_skirt.glb", "horizon.glb", "props.json",
              "buildings.json", "camera_path.json", "frontage.json", "trail_surfaces.json"]
    original = {}
    for name in visual:
        if name == "trail_surfaces.json" and not (exports / name).exists():
            if json.loads((patch / name).read_bytes()):
                raise ValueError(f"Missing trail surfaces at {place}")
            continue
        data = (patch / name).read_bytes()
        if (exports / name).read_bytes() != data:
            raise ValueError(f"Divergent {place} {name}")
        original[name] = sha(data)
    target = OUT / "patches" / place
    files = {}
    for name in ["street.eo.json.gz", "signal_clock.json", "placed_trees.json"]:
        data = (patch / name).read_bytes()
        if name == "placed_trees.json" and data != (scene / name).read_bytes():
            raise ValueError("Tree locations differ from rendered positions")
        files[name] = data
    sky = (scene / "horizon.eo.json.gz").read_bytes()
    horizon = json.loads(gzip.decompress(sky))
    source_origin = json.loads((patch / "metadata.json").read_bytes())["origin_game_xyz"]
    if horizon.get("version") != 1 or horizon["origin"] != source_origin or not horizon["faces"]:
        raise ValueError(f"Invalid horizon at {place}")
    files["horizon.eo.json.gz"] = sky
    terrain = (patch / "terrain_skirt.glb").read_bytes()
    files["terrain_skirt.glb.gz"] = gzip.compress(terrain, compresslevel=6, mtime=0)
    if gzip.decompress(files["terrain_skirt.glb.gz"]) != terrain:
        raise ValueError("Lossy terrain conversion")
    # Traffic, intersections and paths are rebuilt from SourceNetwork at load.
    # Only the signal hardware and fallback timings need a separate sidecar.
    plan = json.loads((patch / "contract.json").read_bytes())
    lights = {k: plan[k] for k in ("signal_heads", "signal_plans")}
    # Preserve the actual crossing boundary for walking off the guide,
    # including inter-stripe gaps and the road level under a structure.
    lights["pedestrian_graph"] = {"crosswalks": [
        {key: row[key] for key in ("level_id", "polygon_2d")}
        for row in plan["pedestrian_graph"]["crosswalks"]
    ]}
    files["contract.json"] = json.dumps(lights, separators=(",", ":")).encode()
    # Reject a stale trajectory before touching any staged street files.
    import importlib.util
    spec = importlib.util.spec_from_file_location("walk_checks", OUT / "walk_checks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    vehicles = {}
    for file in sorted((OUT / "checks").glob(place + "*.json")):
        if file.name not in (place + ".json", place + ".motion.json"):
            continue
        blob = file.read_bytes()
        route = module.proof_for(blob, original, animated=file.name.endswith(".motion.json"))
        local = BOX / "logs" / "fit_source" / label / route["source_file"]
        if local.is_file():
            if local.with_name(file.name).read_bytes() != blob:
                raise ValueError(f"Different physical vehicle or pose at {place}")
            witness = local
        else:
            witness = BOX / "logs" / route["source_file"]
        if route["source_sha256"] != sha(witness.read_bytes()):
            raise ValueError(f"Vehicle proof is stale at {place}")
        vehicles[file.name] = sha(blob)
    for name, data in files.items():
        save(target / name, data)
    if (target / "terrain_skirt.glb").exists():
        raise ValueError("Unpacked terrain shadows compressed terrain")
    manifest = {
        "id": place, "name": NAMES[number - 1][0], "cross": NAMES[number - 1][1],
        "input_bytes": sum(map(len, files.values())),
        "sha256": {name: sha(data) for name, data in files.items()},
        "source_sha256": original,
        "data": "© OpenStreetMap contributors, ODbL 1.0. SFMTA, DataSF, USGS. See credits.",
    }
    manifest["vehicle_sha256"] = vehicles
    if GALLERY == "street-creator":
        if place + ".json" not in vehicles or (number in {1,3} and place + ".motion.json" not in vehicles):
            raise ValueError(f"Missing vehicle proof at {place}")
        manifest["creator"] = label
        manifest["inputs"] = {
            "records": json.loads((patch / "record_hashes.json").read_bytes()),
            "planner": sha((patch.parent / "source_hashes.json").read_bytes()),
            "contract": sha((patch / "contract.json").read_bytes()),
            "clock": sha((patch / "signal_clock.json").read_bytes()),
        }
    write_json(target / "manifest.json", manifest)
    print(place, manifest["input_bytes"], "bytes", flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("batch")
    ap.add_argument("numbers", nargs="*", type=int, metavar="STREET")
    args = ap.parse_args()
    if any(i not in range(1,7) for i in args.numbers):
        ap.error("street numbers must be between 1 and 6")
    credits()
    for i in args.numbers or range(1, 7):
        stage(args.label, args.batch, i)
    root = Path(os.environ["EO_REPO_ROOT"]).resolve()
    if not (root / "native" / "Cargo.toml").is_file():
        raise ValueError("Invalid engine asset root")
    write_json(BOX / "repo.local.json", {"asset_root": str(root)})


if __name__ == "__main__":
    main()

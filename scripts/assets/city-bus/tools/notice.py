"""Copy the three game files into an engine checkout, write their provenance beside them, and put the scripts they are
built with into scripts/assets/city-bus.

    python3 tools/notice.py /path/to/engine-checkout      then there: python3 scripts/assets/pin-city-bus.py"""
import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = Path(sys.argv[1]) / "public/assets/vehicles/city-bus"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731


def triangles(p):
    raw = p.read_bytes()
    d = json.loads(raw[20:20 + struct.unpack_from("<I", raw, 12)[0]])
    return sum(d["accessors"][q["indices"]]["count"] // 3 for m in d["meshes"] for q in m["primitives"])


DEST.mkdir(parents=True, exist_ok=True)
out = {}
for k in range(3):
    src, to = ROOT / f"game/cityBus-lod{k}.glb", DEST / f"cityBus-lod{k}.glb"
    shutil.copyfile(src, to)
    out[f"/assets/vehicles/city-bus/{to.name}"] = {"triangles": triangles(to), "sha256": sha(to), "bytes": to.stat().st_size}
TOOLS = ("mats.py", "stage.py", "skin.py", "layout.py", "orient.py", "dump.py", "winding.py", "game.py", "far_kit.py", "shade.py", "ship.sh",
         "sweep.py", "assemble.py", "spot.py", "lod_shots.py", "schemes_sheet.py", "notice.py")
recipe = sorted([*ROOT.glob("build/*.py"), *(ROOT / "tools" / n for n in TOOLS)])
KEEP = Path(sys.argv[1]) / "scripts/assets/city-bus"
for p in [*recipe, ROOT / "layout.json", ROOT / "liveries.json"]:
    to = KEEP / p.relative_to(ROOT)
    to.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(p, to)
(KEEP / "README.md").write_text("""# San Francisco city bus: how the model is built

Everything in `public/assets/vehicles/city-bus/` comes from these scripts: nine part builders, then the three game levels.
They write `parts/`, `game/`, `renders/` and `final/` beside themselves, so run them in a copy of this folder outside the repository.

1. `BUS_CPU=1 BLENDER=/path/to/Blender-4.5.3 zsh tools/ship.sh cabin cockpit doors front outfit roof sides tail wheels` builds the
   parts, turns every skin the right way out and writes `game/cityBus-lod0.glb` to `-lod2.glb`. It needs `.venv/bin/python`
   with numpy and meshoptimizer.
2. `tools/sweep.py` opens the doors and steers the wheels and lists what touches. `tools/shade.py` measures how far each level's
   shading turns away from the full model's.
3. `python3 tools/notice.py CHECKOUT` copies the files and these scripts into a checkout. There run
   `python3 scripts/assets/pin-city-bus.py`, and `python3 scripts/assets/bus-liveries.py scripts/assets/city-bus/liveries.json`
   after a change to the paint schemes.

Axes in Blender: nose at -Y, street side +X, Z up, metres. The model carries no logo, lettering, advertisement or fleet number.
""")
(DEST / "city-bus.provenance.json").write_text(json.dumps({
    "licence": "Original work of Earth Online contributors, modelled by script in Blender from measurements of photographs.",
    "copyrightOwner": "Earth Online contributors",
    "method": "Scripted Blender construction. No image-to-3D generator output, no scan and no other model is in the mesh.",
    "sourcePixels": "none",
    "marks": "No logo, wordmark, seal, maker's badge, advertisement or fleet number; the plates and the destination signs are blank.",
    "measuredFrom": ["Wikimedia Commons photographs of San Francisco's 40-foot low-floor hybrid buses (study only, nothing of them is shipped)",
                     "New Flyer Xcelsior family brochure, 2021 (dimensions)", "FTA Altoona vehicle data form (dimensions, axles)"],
    "recipeSha256": {str(p.relative_to(ROOT)): sha(p) for p in recipe},
    "layoutSha256": sha(ROOT / "layout.json"),
    "blender": "4.5.3",
    "outputs": out}, indent=1) + "\n")
print(json.dumps(out, indent=1))

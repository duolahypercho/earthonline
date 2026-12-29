"""Put a body built outside build.py (an imported master) into the studio-cars set, or check it is there.

    python3 scripts/assets/studio-cars/add_body.py deliveryVan LODS_DIR --master van.blend [--note TEXT] [--verify]

LODS_DIR holds <id>-lod0.glb, -lod1.glb and -lod2.glb. Writes the three GLBs, their pins in
native/eo-agents/data/studio-cars.json, and their record in studio-cars.provenance.json. build.py keeps
every body marked "imported" when it writes the set again.
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEST = ROOT / "public/assets/vehicles/studio-cars"
CATALOG = ROOT / "native/eo-agents/data/studio-cars.json"
PROVENANCE = DEST / "studio-cars.provenance.json"
CAPS = (147_000, 22_000, 6_000)  # tests/studio_cars.rs
NOTE = (
    "Body shape from an image-to-3D model (Tripo H3.5, paid plan), rebuilt as separate parts by script; "
    "cabin, wheels, engine bay, load space, underside and lamps modelled by script. No picture is used."
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def triangles(raw):
    """Triangles as drawn: a mesh counts once per node that shows it."""
    doc = json.loads(raw[20 : 20 + struct.unpack_from("<I", raw, 12)[0]])
    per = [sum(doc["accessors"][p["indices"]]["count"] // 3 for p in m["primitives"]) for m in doc["meshes"]]
    return sum(per[n["mesh"]] for n in doc["nodes"] if "mesh" in n), doc["asset"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("lods", type=Path)
    ap.add_argument("--master", type=Path, required=True)
    ap.add_argument("--note", help="where the shape comes from; without it the recorded note stays, a new body gets the standard one")
    ap.add_argument("--verify", action="store_true", help="compare with what is installed, write nothing")
    a = ap.parse_args()
    catalog, prov = json.loads(CATALOG.read_text()), json.loads(PROVENANCE.read_text())
    out, levels = {}, []
    for k, cap in enumerate(CAPS):
        name = f"{a.id}-lod{k}.glb"
        raw = (a.lods / name).read_bytes()
        count, asset = triangles(raw)
        assert 0 < count <= cap, f"{name}: {count} triangles, at most {cap}"
        info = {"sha256": digest(raw), "bytes": len(raw)}
        url = f"/assets/vehicles/studio-cars/{name}"
        prov["outputs"][url] = {"triangles": count, **info}
        levels.append({"url": url, **info})
        out[DEST / name] = raw
        print(name, count, "triangles,", len(raw), "bytes")
    prov["bodies"][a.id] = {
        "imported": True,
        "master": a.master.name,
        "masterSha256": digest(a.master.read_bytes()),
        "generator": asset["generator"],
        "aiGenerated": True,
        "aiTraining": "not permitted",
        "note": a.note or prov["bodies"].get(a.id, {}).get("note") or NOTE,
    }
    recipe = str((HERE / "add_body.py").relative_to(ROOT))
    prov["recipeSha256"][recipe] = digest((HERE / "add_body.py").read_bytes())
    build = str((HERE / "build.py").relative_to(ROOT))
    prov["recipeSha256"][build] = digest((HERE / "build.py").read_bytes())
    catalog["vehicles"][a.id] = {"lods": levels}
    pins = (json.dumps(catalog, indent=2) + "\n").encode()
    out[CATALOG] = pins
    out[PROVENANCE] = (json.dumps(prov, indent=2) + "\n").encode()
    notice = CATALOG.with_suffix(".NOTICE.txt")
    lines = [
        f"Output sha256: {digest(pins)} ({CATALOG.name})\n" if x.startswith("Output sha256: ") else x
        for x in notice.read_text().splitlines(keepends=True)
    ]
    out[notice] = "".join(lines).encode()
    if a.verify:
        wrong = [str(p.relative_to(ROOT)) for p, raw in out.items() if not p.is_file() or p.read_bytes() != raw]
        assert not wrong, f"not as installed: {wrong}"
        print("Verified", len(out), "files")
        return
    for p, raw in out.items():
        p.write_bytes(raw)
    print("Installed", len(out), "files")


if __name__ == "__main__":
    main()

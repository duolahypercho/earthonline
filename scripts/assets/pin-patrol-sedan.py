"""Measure the new patrol sedan's model files, put them in place and pin them for --sf-patrol-sedan.

    python3 scripts/assets/pin-patrol-sedan.py --from LOD0.glb LOD1.glb LOD2.glb   copy the three files, then pin
    python3 scripts/assets/pin-patrol-sedan.py                                     pin the files in place
    python3 scripts/assets/pin-patrol-sedan.py --check                             measure and compare, write nothing

Reads public/assets/vehicles/patrol-sedan/patrolSedan-lod{0,1,2}.glb and writes their SHA-256 and
sizes and the four door handles' centres (car-age.json `car/wear/handles`' order: FL, FR, RL, RR)
to native/eo-agents/data/patrol-sedan.json, with its notice and the files' provenance. Refuses a
file whose wheels, wheelbase, ground or plates the game could not use, or whose tyres or length
are not the catalogue's. Reports, and does not refuse, triangle counts over the studio cars' caps.

After it: the tread list, the masks, the cages and the decal frames are of another build, so bake
them again (the commands it prints), then rebuild eo-app.
"""
import hashlib
import json
import math
import shutil
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "public/assets/vehicles/patrol-sedan"
DATA = ROOT / "native/eo-agents/data"
URL = "/assets/vehicles/patrol-sedan/"
BODY = "patrolSedan"
WHEELS = ("Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR")
HANDLES = ("Handle_FL", "Handle_FR", "Handle_RL", "Handle_RR")
CAPS = (147_000, 22_000, 6_000)  # eo-agents tests/studio_cars.rs
IDENTITY = tuple(tuple(float(r == c) for c in range(4)) for r in range(4))
FILES = [MODELS / f"{BODY}-lod{k}.glb" for k in range(3)]


def product(a, b):
    return tuple(tuple(sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)) for r in range(4))


def local(node):
    if "matrix" in node:
        m = node["matrix"]
        return tuple(tuple(m[c * 4 + r] for c in range(4)) for r in range(4))
    t, s = node.get("translation", (0, 0, 0)), node.get("scale", (1, 1, 1))
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    turn = ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)))
    return tuple(tuple(turn[r][c] * s[c] for c in range(3)) + (t[r],) for r in range(3)) + ((0.0, 0.0, 0.0, 1.0),)


def read(path):
    """A GLB's nodes in the body frame: name -> (origin, [(material, point)]), and its triangles."""
    raw = path.read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    doc, blob = json.loads(raw[20:20 + size]), raw[28 + size:]

    def positions(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        at, step = view.get("byteOffset", 0) + a.get("byteOffset", 0), view.get("byteStride", 12)
        return [struct.unpack_from("<3f", blob, at + i * step) for i in range(a["count"])]

    names = [m.get("name", "") for m in doc.get("materials", [])]
    nodes, triangles = {}, 0
    stack = [(n, IDENTITY, None) for n in doc["scenes"][doc.get("scene", 0)]["nodes"]]
    while stack:
        index, parent, wheel = stack.pop()
        node = doc["nodes"][index]
        name = node.get("name", "")
        world = product(parent, local(node))
        wheel = name if name in WHEELS else wheel
        stack += [(c, world, wheel) for c in node.get("children", ())]
        points = []
        for part in doc["meshes"][node["mesh"]]["primitives"] if "mesh" in node else ():
            triangles += doc["accessors"][part["indices"]]["count"] // 3
            material = names[part["material"]] if "material" in part else ""
            for p in positions(part["attributes"]["POSITION"]):
                points.append((material, tuple(sum(world[r][k] * p[k] for k in range(3)) + world[r][3] for r in range(3))))
        nodes[name] = (tuple(world[r][3] for r in range(3)), points, wheel)
    return nodes, triangles


def centre(points):
    return [(min(p[i] for _, p in points) + max(p[i] for _, p in points)) / 2 for i in range(3)]


def measure(path, level, catalogue):
    """Triangles, handles (level 0) and what makes the file unusable."""
    nodes, triangles = read(path)
    wrong = [f"no node {w}" for w in WHEELS if w not in nodes]
    if wrong:
        return triangles, None, wrong
    fl, fr, rl, rr = (nodes[w][0] for w in WHEELS)
    if not (fl[0] > 0 > fr[0] and rl[0] > 0 > rr[0] and fl[2] > 0 > rl[2]):
        wrong.append("the wheels are not where +x is the left side and +z the nose")
    every = [p for _, points, _ in nodes.values() for _, p in points]
    low, tail, nose = min(p[1] for p in every), min(p[2] for p in every), max(p[2] for p in every)
    tyre = max((math.hypot(p[1] - nodes[w][0][1], p[2] - nodes[w][0][2]) for _, points, w in nodes.values() if w
                for m, p in points if m.startswith("VehicleTyre")), default=0.0)
    length, radius = catalogue["length_m"], catalogue["wheel_radius_m"]
    if abs(tyre - radius) > 0.012:
        wrong.append(f"the tyre's radius is {tyre:.3f} m, the catalogue's {radius}")
    if abs(low) > 0.03:
        wrong.append(f"the lowest point is at {low:.3f} m, not on the ground")
    # the catalogue's length is the body's; a push bumper may stand up to 0.2 m before it
    if not length - 0.1 <= nose - tail <= length + 0.2:
        wrong.append(f"the car is {nose - tail:.3f} m long, the catalogue's {length}")
    for name, (_, points, _) in nodes.items():
        plate = [p for m, p in points if m.split(":")[0].split("@")[0] == "VehiclePlate"]
        if plate and ("Rear" in name) != (sum(p[2] for p in plate) < 0):
            wrong.append(f"plate node {name}: the game turns the characters only for a name holding 'Rear'")
    # what eo-agents' registration asks of every level, and what the light bar needs to flash
    roles = {m.split(":")[0].split("@")[0] for _, points, _ in nodes.values() for m, _ in points}
    lacks = [r for r in ("VehicleTyre", "VehicleHeadlamp", "VehicleTaillamp") if r not in roles]
    if lacks:
        print(f"  {path.name}: REGISTRATION WILL REFUSE IT, no {', '.join(lacks)}")
    dark = [r for r in ("VehicleEmergencyRed", "VehicleEmergencyBlue") if r not in roles]
    if dark:
        print(f"  {path.name}: no {', '.join(dark)}: the light bar cannot flash at this level")
    raw = path.read_bytes()
    for m in json.loads(raw[20:20 + struct.unpack_from("<I", raw, 12)[0]]).get("materials", []):
        if m.get("name", "").startswith("VehicleEmergency") and not any(m.get("emissiveFactor", ())):
            print(f"  {path.name}: {m['name']} has no emissiveFactor: dark in play unless --vehicle-materials or --car-lamp-master")
    handles = None
    if level == 0:
        missing = [h for h in HANDLES if not (h in nodes and nodes[h][1])]
        if missing:
            wrong.append(f"no handle mesh {', '.join(missing)}")
        else:
            handles = [round(v, 3) for h in HANDLES for v in centre(nodes[h][1])]
    print(f"  {path.name}: {triangles} triangles (cap {CAPS[level]}{'' if triangles <= CAPS[level] else ', OVER'}), "
          f"{nose - tail:.3f} m long, {2 * max(abs(p[0]) for p in every):.3f} m over everything, tyres {tyre:.3f} m, "
          f"wheelbase {fl[2] - rl[2]:.3f} m")
    return triangles, handles, wrong


def sha(data):
    return hashlib.sha256(data).hexdigest()


def notices():
    """After the bakes: the digests their notices record, as they are now (as studio-cars/build.py does its own)."""
    for stem in ("vehicle-treads", "vehicle-masks", "vehicle-cages", "car-decal-frames"):
        notice = DATA / f"{stem}.NOTICE.txt"
        lines = notice.read_text().splitlines(keepends=True)
        for i, line in enumerate(lines):
            if line.startswith("Output sha256: "):
                name = line.rsplit("(", 1)[1].split(")", 1)[0]
                lines[i] = f"Output sha256: {sha((DATA / name).read_bytes())} ({name})\n"
        notice.write_text("".join(lines))
        print(f"recorded the digests in {notice.relative_to(ROOT)}")


def main():
    args = sys.argv[1:]
    if args == ["--notices"]:
        return notices()
    check = "--check" in args
    if "--from" in args:
        given = [Path(a) for a in args[args.index("--from") + 1:]]
        if check or len(given) != 3:
            sys.exit(__doc__)
        MODELS.mkdir(parents=True, exist_ok=True)
        for source, target in zip(given, FILES):
            shutil.copyfile(source, target)
    missing = [str(p.relative_to(ROOT)) for p in FILES if not p.is_file()]
    if missing:
        sys.exit("not there yet: " + ", ".join(missing))
    catalogue = json.loads((DATA / "agents-js.json").read_text())["vehicles"][BODY]
    levels, wrong, handles, outputs = [], [], None, {}
    for level, path in enumerate(FILES):
        triangles, found, why = measure(path, level, catalogue)
        handles = found or handles
        wrong += [f"{path.name}: {w}" for w in why]
        raw = path.read_bytes()
        pin = {"url": URL + path.name, "sha256": sha(raw), "bytes": len(raw)}
        levels.append(pin)
        outputs[pin["url"]] = {"triangles": triangles, "sha256": pin["sha256"], "bytes": pin["bytes"]}
    if wrong:
        sys.exit("\n".join(wrong))
    rows = ",\n".join("    " + json.dumps(pin) for pin in levels)
    text = f"""{{
 "note": "--sf-patrol-sedan: the new patrol sedan in place of the fleet's. Written by scripts/assets/pin-patrol-sedan.py.",
 "handles_m": {json.dumps(handles)},
 "vehicles": {{
  "{BODY}": {{
   "lods": [
{rows}
   ]
  }}
 }}
}}
"""
    provenance = json.dumps({
        "licence": "Original work of Earth Online contributors; the body's shape comes from an image-to-3D model.",
        "copyrightOwner": "Earth Online contributors",
        "sourcePixels": "none",
        "aiGenerated": True,
        "aiTraining": "not permitted",
        "status": "provisional: not approved by the owner; drawn only under --sf-patrol-sedan",
        "note": "Body shape from an image-to-3D model (Tripo H3.5, paid plan), rebuilt as separate parts by script; "
                "cabin, wheels, engine bay, trunk, underside, lamps and equipment modelled by script. No picture is used.",
        "outputs": outputs,
    }, indent=2) + "\n"
    notice = f"""patrol-sedan.json: digests, sizes and door handle centres of the new patrol sedan's model files (public/assets/vehicles/patrol-sedan), for eo-agents' --sf-patrol-sedan.
Written by scripts/assets/pin-patrol-sedan.py from the files themselves.
Output sha256: {sha(text.encode())} (patrol-sedan.json)

Licence: Apache-2.0 (measurements by Earth Online contributors; the models carry their own provenance).
"""
    outs = {DATA / "patrol-sedan.json": text, DATA / "patrol-sedan.NOTICE.txt": notice,
            MODELS / "patrol-sedan.provenance.json": provenance}
    if check:
        drift = [str(p.relative_to(ROOT)) for p, t in outs.items() if not p.is_file() or p.read_text() != t]
        sys.exit("drift: " + ", ".join(drift) if drift else 0)
    for path, content in outs.items():
        path.write_text(content)
    print(f"wrote {', '.join(str(p.relative_to(ROOT)) for p in outs)}")
    print("""now, from the repository root (B = Blender 4.5.3, P = a Python with numpy):
  EO_VEHICLE_TREADS_ROOT=native/target/patrol/treads python3 scripts/assets/enhance-vehicles/build_treads.py --blender B
  python3 scripts/assets/enhance-vehicles/build_masks.py --blender B --set patrol-sedan
  python3 scripts/assets/enhance-vehicles/build_cages.py --blender B --set patrol-sedan
  P scripts/assets/car-decals/frames.py
  python3 scripts/assets/pin-patrol-sedan.py --notices
then rebuild eo-app.""")


if __name__ == "__main__":
    main()

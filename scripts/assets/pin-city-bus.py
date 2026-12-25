"""Measure the new city bus's model files and pin them for --sf-city-bus.

    python3 scripts/assets/pin-city-bus.py             measure public/assets/vehicles/city-bus, write the pins
    python3 scripts/assets/pin-city-bus.py --check     the same measurements, nothing written

Reads cityBus-lod0.glb, -lod1.glb and -lod2.glb and writes their SHA-256 and sizes, the length
over everything drawn and the tyre's radius to native/eo-agents/data/city-bus.json, with its
notice. Refuses a file the game could not use: the body frame (+x left, +y up, +z the nose, the
ground at 0, the origin midway between the bumpers), the four wheel nodes and the paint. Rebuild
eo-app afterwards: the pins are compiled in, and --sf-city-bus refuses without them.
"""
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "public/assets/vehicles/city-bus"
DATA = ROOT / "native/eo-agents/data"
URL = "/assets/vehicles/city-bus/"
WHEELS = ("Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR")
FRAME = "VehicleBrushed | window frame"
# The bus the schemes were measured on, in metres: between its bumpers' faces, between its axles,
# to its tyre's tread. A rack folded on the nose may stand up to 0.6 m before the bumper.
LENGTH, WHEELBASE, TYRE, RACK = 12.49, 7.207, 0.499, 0.6
IDENTITY = tuple(tuple(float(r == c) for c in range(4)) for r in range(4))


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
    """A GLB's vertices in the body frame as (wheel or None, material's name, point), its nodes' origins and materials."""
    raw = path.read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    doc, blob = json.loads(raw[20:20 + size]), raw[28 + size:]

    def positions(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        at, step = view.get("byteOffset", 0) + a.get("byteOffset", 0), view.get("byteStride", 12)
        return [struct.unpack_from("<3f", blob, at + i * step) for i in range(a["count"])]

    points, origins = [], {}
    names = [m.get("name", "") for m in doc.get("materials", [])]
    stack = [(n, IDENTITY, None) for n in doc["scenes"][doc.get("scene", 0)]["nodes"]]
    while stack:
        index, parent, wheel = stack.pop()
        node = doc["nodes"][index]
        name = node.get("name", "")
        world = product(parent, local(node))
        origins[name] = tuple(world[r][3] for r in range(3))
        wheel = name if name in WHEELS else wheel
        stack += [(c, world, wheel) for c in node.get("children", ())]
        for part in doc["meshes"][node["mesh"]]["primitives"] if "mesh" in node else ():
            material = names[part["material"]] if "material" in part else ""
            for p in positions(part["attributes"]["POSITION"]):
                points.append((wheel, material, tuple(sum(world[r][k] * p[k] for k in range(3)) + world[r][3] for r in range(3))))
    return points, origins, names


def measure(path):
    """The file's length and tyre radius, or the reasons it cannot be used."""
    points, origins, names = read(path)
    wrong = [f"no node {w}" for w in WHEELS if w not in origins]
    if not any(n.split(" | ")[0].split("@")[0] == "VehiclePaint" for n in names):
        wrong.append("no material VehiclePaint: nothing takes the paint schemes")
    odd = [n for n in names if not n.startswith("Vehicle")]
    if odd:
        print(f"  {path.name}: materials that bind to no finish: {', '.join(odd)}")
    if FRAME not in names:
        print(f"  {path.name}: no material {FRAME!r}: its window frames stay as they are in every scheme")
    if wrong:
        return None, wrong
    fl, fr, rl, rr = (origins[w] for w in WHEELS)
    if not (fl[0] > 0 > fr[0] and rl[0] > 0 > rr[0] and fl[2] > 0 > rl[2]):
        wrong.append("the wheels are not where +x is the left side and +z the nose")
    low, high = (min(p[1] for *_, p in points), (min(p[2] for *_, p in points), max(p[2] for *_, p in points)))
    tyres = [math.hypot(p[1] - origins[w][1], p[2] - origins[w][2]) for w, m, p in points if w and m.startswith("VehicleTyre")]
    tyre = max(tyres, default=0.0)
    for what, got, want, off in (("the wheelbase", fl[2] - rl[2], WHEELBASE, 0.02), ("the tyre's radius", tyre, TYRE, 0.012),
                                 ("the ground", low, 0.0, 0.03), ("the tail", high[0], -LENGTH / 2, 0.1)):
        if abs(got - want) > off:
            wrong.append(f"{what} is at {got:.3f} m, not {want:.3f}")
    if not LENGTH / 2 - 0.1 <= high[1] <= LENGTH / 2 + RACK:
        wrong.append(f"the nose is at {high[1]:.3f} m, not {LENGTH / 2:.3f} to {LENGTH / 2 + RACK:.3f}")
    return (high[1] - high[0], tyre), wrong


def main():
    paths = [MODELS / f"cityBus-lod{i}.glb" for i in range(3)]
    missing = [str(p.relative_to(ROOT)) for p in paths if not p.is_file()]
    if missing:
        sys.exit("not there yet: " + ", ".join(missing))
    sizes, wrong = [], []
    for p in paths:
        got, why = measure(p)
        sizes.append(got)
        wrong += [f"{p.name}: {w}" for w in why]
        if got:
            print(f"  {p.name}: {got[0]:.3f} m long, tyres {got[1]:.3f} m")
    if wrong:
        sys.exit("\n".join(wrong))
    if "--check" in sys.argv[1:]:
        return
    out = DATA / "city-bus.json"
    old = json.loads(out.read_text())
    rows = ",\n".join("    " + json.dumps({"url": URL + p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size})
                      for p in paths)
    text = f"""{{
 "note": {json.dumps(old["note"])},
 "vehicles": {{
  "cityBus": {{
   "length_m": {sizes[0][0]:.3f},
   "wheel_radius_m": {sizes[0][1]:.3f},
   "lods": [
{rows}
   ]
  }}
 }}
}}
"""
    json.loads(text)
    out.write_text(text)
    notice(out)
    print(f"wrote {out.relative_to(ROOT)}: rebuild eo-app")


def notice(out):
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_name("city-bus.NOTICE.txt").write_text(f"""city-bus.json: digests, sizes and measurements of the city bus's model files (public/assets/vehicles/city-bus), for eo-agents' --sf-city-bus.
Written by scripts/assets/pin-city-bus.py from the files themselves.
Output sha256: {digest} (city-bus.json)

Licence: Apache-2.0 (measurements by Earth Online contributors; the models carry their own notice).
""")


if __name__ == "__main__":
    main()

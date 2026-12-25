#!/usr/bin/env python3
"""pin-fleet-v5.py : write native/eo-agents/data/fleet-v5.json from the files in public/assets/vehicles/fleet-v5.

Every <body>-lod0.glb there needs its -lod1 and -lod2, and a <body>.provenance.json that says where the model comes from; its file list and
digests are written here. Length and tyre radius are measured on the finest level."""
import hashlib
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = ROOT / "public/assets/vehicles/fleet-v5"
OUT = ROOT / "native/eo-agents/data/fleet-v5.json"


def matrix(n):
    if "matrix" in n:
        m = n["matrix"]
        return [[m[c * 4 + r] for c in range(4)] for r in range(4)]
    x, y, z, w = n.get("rotation", (0, 0, 0, 1))
    s, t = n.get("scale", (1, 1, 1)), n.get("translation", (0, 0, 0))
    r = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    return [[r[i][0] * s[0], r[i][1] * s[1], r[i][2] * s[2], t[i]] for i in range(3)] + [[0, 0, 0, 1]]


def mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def measure(path):
    """Length along the car (glTF z) and the tyres' radius, from the accessors' bounds."""
    d = path.read_bytes()
    g = json.loads(d[20:20 + struct.unpack_from("<I", d, 12)[0]])
    lo, hi, tyre = 1e9, -1e9, []

    def walk(i, m):
        nonlocal lo, hi
        n = g["nodes"][i]
        m = mul(m, matrix(n))
        if "mesh" in n:
            for p in g["meshes"][n["mesh"]]["primitives"]:
                a = g["accessors"][p["attributes"]["POSITION"]]
                c = [[sum(m[r][k] * v[k] for k in range(3)) + m[r][3] for r in range(3)]
                     for v in ((x, y, z) for x in (a["min"][0], a["max"][0]) for y in (a["min"][1], a["max"][1]) for z in (a["min"][2], a["max"][2]))]
                lo, hi = min(lo, *(v[2] for v in c)), max(hi, *(v[2] for v in c))
                if g["materials"][p["material"]]["name"].startswith("VehicleTyre"):
                    tyre.append((max(v[1] for v in c) - min(v[1] for v in c)) / 2)
        for k in n.get("children", ()):
            walk(k, m)
    one = [[float(i == j) for j in range(4)] for i in range(4)]
    for i in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(i, one)
    return round(hi - lo, 3), round(max(tyre), 3)


cars = {}
for f in sorted(FILES.glob("*-lod0.glb")):
    body = f.name[:-len("-lod0.glb")]
    length, radius = measure(f)
    lods = []
    for k in range(3):
        d = (FILES / f"{body}-lod{k}.glb").read_bytes()
        lods.append(dict(url=f"/assets/vehicles/fleet-v5/{body}-lod{k}.glb", sha256=hashlib.sha256(d).hexdigest(), bytes=len(d)))
    cars[body] = dict(length_m=length, wheel_radius_m=radius, lods=lods)
    note = FILES / f"{body}.provenance.json"
    told = json.loads(note.read_text())
    told["models"] = {f"{body}-lod{k}": x for k, x in enumerate(lods)}
    note.write_text(json.dumps(told, indent=1) + "\n")
    print(body, length, radius, [x["bytes"] for x in lods])
OUT.write_text(json.dumps(dict(note="The next road cars (--fleet-v5), written by scripts/assets/pin-fleet-v5.py.", vehicles=cars), indent=1) + "\n")

"""Write the assembled bus as plain arrays for tools/game.py.

Blender -b --factory-startup --python tools/dump.py        -> game/bus.npz and game/bus.json

Every mesh object becomes one piece: triangles with their own corners (position, normal, UV), a material per triangle,
and the moving node it hangs on. Positions are in the node's own frame, already turned to glTF axes (+X left, +Y up, +Z nose).
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import shade  # noqa: E402
import stage  # noqa: E402

stage.new()
parts = stage.load()
mats.get("VehiclePaint")
mats.refresh("VehicleGlass", "VehicleGlassTint", "VehicleWindshield")
bpy.context.view_layer.update()
TO = Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))   # Blender (nose -Y, Z up) to glTF
home = {o.name: c.name for c in bpy.data.collections for o in c.objects}


def get(coll, attr, width, dtype=np.float32):
    a = np.empty(len(coll) * width, dtype)
    coll.foreach_get(attr, a)
    return a.reshape(-1, width) if width > 1 else a


def node_of(o):
    """The nearest parent that moves; meshes that move by themselves are their own node."""
    if o.name in OWN:
        return o.name
    p = o.parent
    while p:
        if p.type == "EMPTY" or p.name in OWN:
            return p.name
        p = p.parent
    return ""


def slots_of(me):
    return {m.name for m in me.materials if m}


OWN = {o.name for o in bpy.data.objects if o.type == "MESH" and (o.name.startswith(("SteeringWheel_", "Needle_", "Wiper_", "TieRod")))}
nodes = {}
for o in bpy.data.objects:
    if o.type == "EMPTY" or o.name in OWN:
        p = o.parent
        while p and not (p.type == "EMPTY" or p.name in OWN):
            p = p.parent
        extras = {k: (v if isinstance(v, (int, float, str)) else list(v)) for k, v in o.items() if not k.startswith("_")}
        M = TO @ o.matrix_world @ TO.inverted()
        nodes[o.name] = {"parent": p.name if p else "", "matrix": [list(r) for r in M], "extras": extras}

out, info, materials = {}, [], []
for o in sorted((o for o in bpy.data.objects if o.type == "MESH" and len(o.data.polygons)), key=lambda q: q.name):
    me = o.data
    n = node_of(o)
    base = Matrix([list(r) for r in nodes[n]["matrix"]]) if n else Matrix()
    M = base.inverted() @ TO @ o.matrix_world
    me.calc_loop_triangles()
    co = get(me.vertices, "co", 3)
    tl = get(me.loop_triangles, "loops", 3, np.int32)
    tv = get(me.loop_triangles, "vertices", 3, np.int32)
    mi = get(me.loop_triangles, "material_index", 1, np.int32)
    cn = get(me.corner_normals, "vector", 3)
    uv = get(me.uv_layers.active.data, "uv", 2) if me.uv_layers.active else np.zeros((len(me.loops), 2), np.float32)
    R = np.array(M.to_3x3())
    p = co @ R.T + np.array(M.translation)
    nn = cn @ np.linalg.inv(R)
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
    if np.linalg.det(R) < 0:
        tl, tv = tl[:, ::-1], tv[:, ::-1]
    slots = []
    for m in me.materials:
        name = m.name if m else ""
        if name not in materials:
            materials.append(name)
        slots.append(materials.index(name))
    k = len(info)
    out[f"p{k}"], out[f"n{k}"], out[f"u{k}"] = p[tv].astype(np.float32), nn[tl].astype(np.float32), uv[tl].astype(np.float32)
    out[f"m{k}"] = np.array(slots or [0], np.int32)[mi]
    if home[o.name] in ("cabin", "cockpit") or not shade.SHINY & {n.split(" | ")[0] for n in slots_of(me)}:      # paint and glass carry normals set by their builders
        out[f"n{k}"] = shade.weigh(out[f"p{k}"], out[f"n{k}"])
    info.append({"name": o.name, "part": home[o.name], "node": n, "tris": len(tv)})

# seen from outside: a ray from the triangle's middle leaves the bus without meeting anything opaque
import random  # noqa: E402

from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

CLEAR = {i for i, n in enumerate(materials) if n.split(" | ")[0] in ("VehicleWindshield", "VehicleGlass", "VehicleGlassTint", "VehicleInstrumentGlass", "VehicleHeadlampLens", "VehicleTaillampLens", "VehicleIndicatorLens", "VehicleReverseLens")}
world = []
for k, i in enumerate(info):
    M = np.array(nodes[i["node"]]["matrix"]) if i["node"] else np.eye(4)
    world.append(out[f"p{k}"] @ M[:3, :3].T + M[:3, 3])
solid = np.concatenate([w[~np.isin(out[f"m{k}"], list(CLEAR))] for k, w in enumerate(world)]).reshape(-1, 3)
bvh = BVHTree.FromPolygons(solid.tolist(), [(i, i + 1, i + 2) for i in range(0, len(solid), 3)], epsilon=0)
rng = random.Random(7)
D = []
while len(D) < 90:
    v = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()
    if v.y > -.06:
        D.append(v)
seen = 0
for k, w in enumerate(world):
    e1, e2 = w[:, 1] - w[:, 0], w[:, 2] - w[:, 0]
    n = np.cross(e1, e2)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    c = w.mean(1)
    s = np.zeros(len(w), np.uint8)
    o = np.zeros(len(w), np.uint8)
    for t in range(len(w)):
        nn_ = Vector(n[t].tolist())
        at = Vector(c[t].tolist()) + nn_ * 2e-4
        o[t] = sum(d.dot(nn_) > .1 and bvh.ray_cast(at, d)[0] is None for d in D)
        for at in (c[t], *(w[t] * .8 + c[t] * .2)):
            at = Vector(at.tolist())
            for d in D:
                q = d.dot(nn_)
                if abs(q) > .02 and bvh.ray_cast(at + nn_ * math.copysign(2e-4, q), d)[0] is None:
                    s[t] = 1
                    break
            if s[t]:
                break
    out[f"v{k}"], out[f"o{k}"] = s, o
    seen += int(s.sum())
EYES = [Vector((x, z, -y)) for y in np.arange(-5.4, 5.5, .6) for x in (-.8, -.3, .3, .8) for z in ((.9, 1.35, 1.75, 2.2) if y < 1.7 else (1.35, 1.75, 2.2))]
EYES += [Vector((.62, 1.72, 4.98)), Vector((.62, 1.45, 5.2)), Vector((.3, 1.2, 5.3))]
EV = np.array([tuple(e) for e in EYES])
kept = 0
for k, w in enumerate(world):
    s = out[f"v{k}"].copy()
    if info[k]["node"] or info[k]["part"] in ("doors", "wheels") or not info[k]["tris"]:
        s[:] = 1                          # what moves shows other sides
    todo = np.nonzero(s == 0)[0]
    n = np.cross(w[:, 1] - w[:, 0], w[:, 2] - w[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    for t in todo:
        c = w[t].mean(0)
        order = np.argsort(((EV - c) ** 2).sum(1))[:40]
        for at in (c, *(w[t] * .8 + c * .2)):
            for e in order:
                d = EV[e] - at
                L = float(np.linalg.norm(d))
                d = d / L
                q = float(d @ n[t])
                if abs(q) > .01 and bvh.ray_cast(Vector((at + n[t] * math.copysign(2e-4, q)).tolist()), Vector(d.tolist()), L)[0] is None:
                    s[t] = 1
                    break
            if s[t]:
                break
    out[f"w{k}"] = s
    kept += int(s.sum())
print("SEEN from anywhere", kept, flush=True)
print("SEEN from outside", seen, "of", sum(i["tris"] for i in info), flush=True)

table = {}
for name in materials:
    m = bpy.data.materials[name]
    b = mats._bsdf(m)
    v = lambda s: b.inputs[s].default_value  # noqa: E731
    table[name] = {"base": list(v("Base Color"))[:3], "alpha": v("Alpha"), "rough": v("Roughness"), "metal": v("Metallic"),
                   "emit": [c * v("Emission Strength") for c in list(v("Emission Color"))[:3]] if v("Emission Strength") else [0, 0, 0], "coat": v("Coat Weight")}
(ROOT / "game").mkdir(exist_ok=True)
np.savez(ROOT / "game/bus.npz", **out)
(ROOT / "game/bus.json").write_text(json.dumps({"parts": parts, "pieces": info, "nodes": nodes, "materials": materials, "table": table}, indent=1))
print("DUMP", len(info), "pieces", sum(i["tris"] for i in info), "triangles", len(materials), "materials", len(nodes), "nodes")
print("NODES", {n: v["parent"] for n, v in nodes.items()})
print("EXTRAS", {n: v["extras"] for n, v in nodes.items() if v["extras"]})

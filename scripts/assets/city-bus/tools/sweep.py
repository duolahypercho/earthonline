"""Moves the doors, the ramp and the steered front wheels through their whole travel on the assembled bus
and lists everything they touch, with the place of the contact.
Blender -b --factory-startup --python tools/sweep.py
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import stage  # noqa: E402

stage.new()
stage.load()
bpy.context.view_layer.update()
D = {o.name: o for o in bpy.data.objects}
home = {o.name: c.name for c in bpy.data.collections for o in c.objects}


def tree(o, M):
    V = [M @ v.co for v in o.data.vertices]
    F = [tuple(p.vertices) for p in o.data.polygons]
    return BVHTree.FromPolygons(V, F, epsilon=0), V, F


def below(e):
    return [c for c in e.children_recursive if c.type == "MESH"]


DOORS = [n for n in ("Door_F1", "Door_F2", "Door_R1", "Door_R2") if n in D]
moving = {c.name for n in [*DOORS, "Ramp"] for c in below(D[n])}
wheels = {c.name for n in ("Wheel_FL", "Wheel_FR") for c in below(D[n])}
still = {n: tree(o, o.matrix_world) for n, o in D.items() if o.type == "MESH" and n not in moving}
box = {n: (np.min([tuple(p) for p in t[1]], 0), np.max([tuple(p) for p in t[1]], 0)) for n, t in still.items()}


def run(label, e, poses, skip=(), own=(), each=None):
    kids = below(e)
    base = {c.name: e.matrix_world.inverted() @ c.matrix_world for c in kids}
    seen = {}
    for t, R in poses:
        if each:
            each(t)
        for c in kids:
            a, V, F = tree(c, e.matrix_world @ R @ base[c.name])
            v = np.array([tuple(p) for p in V])
            lo, hi = v.min(0), v.max(0)
            for n, (b, W, G) in still.items():
                if n in skip or n in own or (box[n][0] > hi).any() or (box[n][1] < lo).any():
                    continue
                hit = a.overlap(b)
                if hit:
                    q = np.array([tuple(sum((W[i] for i in G[j]), W[0] * 0) / len(G[j])) for j in {j for _, j in hit}])
                    p = np.array([tuple(sum((V[i] for i in F[j]), V[0] * 0) / len(F[j])) for j in {j for j, _ in hit}])
                    r = seen.setdefault((c.name, n), [t, t, p.min(0), p.max(0), 0, q])
                    r[1], r[2], r[3], r[4] = t, np.minimum(r[2], p.min(0)), np.maximum(r[3], p.max(0)), max(r[4], len(hit))
    print(label, "contacts", len(seen), flush=True)
    for (c, n), (t0, t1, lo, hi, k, _) in sorted(seen.items(), key=lambda i: -i[1][4]):
        print(f"  HIT {c} x {n} [{home.get(n)}] {t0:.2f}..{t1:.2f} tris {k} near {lo.round(3).tolist()} to {hi.round(3).tolist()}", flush=True)


for n in DOORS:
    e = D[n]
    run("DOOR " + n, e, [(i / 24, Matrix.Rotation(math.radians(e["open_deg"] * i / 24), 4, e["axis"])) for i in range(25)])
e = D["Ramp"]
run("RAMP", e, [(i / 16, Matrix.Rotation(math.radians(e["open_deg"] * i / 16), 4, e["axis"])) for i in range(17)])
rod = D["TieRod_Front"]
rod0 = rod.matrix_world.copy()


def tie(d):
    """The tie rod follows the steering arms, as build/wheels.py says."""
    a = math.radians(d)
    M = Matrix.Translation((-.150 * math.sin(a), -.150 * (1 - math.cos(a)), 0)) @ rod0 @ Matrix.Rotation(-.1135 * math.sin(a), 4, "Z")
    still["TieRod_Front"] = t = tree(rod, M)
    box["TieRod_Front"] = (np.min([tuple(p) for p in t[1]], 0), np.max([tuple(p) for p in t[1]], 0))


for n in ("Wheel_FL", "Wheel_FR"):
    run("STEER " + n, D[n], [(d, Matrix.Rotation(math.radians(d), 4, "Z")) for d in range(-45, 46, 5)], own=wheels, each=tie)
P = [n for n in D if "late_Front" in n or "Nose_Plate" in n]
print("PLATES", P)

"""Doors against the real parts of the other builders: what touches at rest, in the swing, and when the ramp folds out.
usage: Blender -b --python build/doors_fit.py"""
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
mine = set(bpy.data.collections["doors"].all_objects)
part = {o: c.name for c in bpy.data.collections for o in c.all_objects}


def geo(o, M=None):
    M = M or o.matrix_world
    return [M @ v.co for v in o.data.vertices], [tuple(p.vertices) for p in o.data.polygons]


def near(v):
    a = np.array([tuple(p) for p in v])
    lo, hi = a.min(0), a.max(0)
    return lo[0] < -.35 and ((lo[1] < -4.4) or (lo[1] < 2.0 and hi[1] > -.1)) and hi[2] > .2 and lo[2] < 2.65


T = {}
for o in bpy.data.objects:
    if o.type == "MESH" and o not in mine and len(o.data.polygons):
        v, f = geo(o)
        if near(v):
            T[o] = (BVHTree.FromPolygons(v, f, epsilon=0), v, f)


def hit(name, g, log, tag):
    t = BVHTree.FromPolygons(*g, epsilon=0)
    for o, (b, v, f) in T.items():
        pairs = t.overlap(b)
        if pairs:
            p = np.array([tuple(sum((v[i] for i in f[q]), v[f[q][0]] * 0) / len(f[q])) for _, q in pairs])
            q = np.array([tuple(sum((g[0][i] for i in g[1][q]), g[0][0] * 0) / len(g[1][q])) for q, _ in pairs])
            log.setdefault((name, part[o] + "/" + o.name), []).append((tag, len(pairs), q.min(0).round(3), q.max(0).round(3)))


rest, swing, ramp = {}, {}, {}
for o in mine:
    if o.type == "MESH":
        hit(o.name, geo(o), rest, 0)
for e in (o for o in mine if o.type == "EMPTY"):
    n = 30
    for i in range(1, n + 1):
        M = e.matrix_world @ Matrix.Rotation(math.radians(e["open_deg"] * i / n), 4, e["axis"])
        for c in e.children:
            hit(c.name, geo(c, M), ramp if e.name == "Ramp" else swing, round(e["open_deg"] * i / n))
for title, log in (("AT REST", rest), ("SWING", swing), ("RAMP", ramp)):
    print("==", title)
    for k, v in log.items():
        lo, hi = np.min([x[2] for x in v], 0), np.max([x[3] for x in v], 0)
        print("HIT", k[0], "x", k[1], "| deg", v[0][0], "to", v[-1][0], "| faces", max(x[1] for x in v), "| at", lo, hi)

"""Turns the leaves and the ramp through their whole travel and reports every contact, the sweep, and the closed gaps.
usage: Blender -b --python build/doors_check.py"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import skin  # noqa: E402
import stage  # noqa: E402

stage.new()
stage.load("doors")
bpy.context.view_layer.update()
D = {o.name: o for o in bpy.data.objects}
PIV = [n for n in D if D[n].type == "EMPTY"]


def raw(o, M=None):
    M = M or o.matrix_world
    return [M @ v.co for v in o.data.vertices], [tuple(p.vertices) for p in o.data.polygons]


def tree(parts):
    V, F = [], []
    for v, f in parts:
        n = len(V)
        V += v
        F += [tuple(i + n for i in q) for q in f]
    return BVHTree.FromPolygons(V, F, epsilon=0), V, F


def block(x, y, z):
    (a, b), (c, d), (e, g) = x, y, z
    v = [Vector(p) for p in ((a, c, e), (b, c, e), (b, d, e), (a, d, e), (a, c, g), (b, c, g), (b, d, g), (a, d, g))]
    return v, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


fo, ro = skin.L["doors"]["front"]["opening_y"], skin.L["doors"]["rear"]["opening_y"]
fixed = {n: tree([raw(D[n])]) for n in D if D[n].type == "MESH" and not D[n].parent}
# stand-ins for the neighbours, from CONTRACT.md: the 63 mm wall and the passenger floor
for k, (a, b) in {"wall aft of front door": (fo[1], fo[1] + .3), "wall ahead of rear door": (ro[0] - .3, ro[0]), "wall aft of rear door": (ro[1], ro[1] + .3)}.items():
    fixed[k] = tree([block((-1.298, -1.235), (a, b), (.285, 2.83))])
fixed["passenger floor"] = tree([block((-1.204, 0), (-5.75, 1.95), (.2, .400))])
fixed["Ramp_Panel (closed)"] = tree([raw(D["Ramp_Panel"])])


def moved(pivot, t):
    e = D[pivot]
    M = e.matrix_world @ Matrix.Rotation(math.radians(e["open_deg"] * t), 4, e["axis"])
    return {c.name: raw(c, M) for c in e.children}


print("== leaves, 0 to 1 in 60 steps: fixed parts, neighbours, the other leaf")
doors = [p for p in PIV if p.startswith("Door_")]
bad, sweep = {}, {p: [np.array([9e9] * 3), np.array([-9e9] * 3)] for p in PIV}
for i in range(61):
    t = i / 60
    pose = {p: moved(p, t) for p in doors}
    T = {p: {c: tree([g]) for c, g in pose[p].items()} for p in doors}
    for p in doors:
        for c, g in pose[p].items():
            v = np.array([tuple(q) for q in g[0]])
            sweep[p] = [np.minimum(sweep[p][0], v.min(0)), np.maximum(sweep[p][1], v.max(0))]
            for n, f in fixed.items():
                if T[p][c][0].overlap(f[0]):
                    bad.setdefault((c, n), []).append(i)
    for a, b in (("Door_F1", "Door_F2"), ("Door_R1", "Door_R2")):
        for ca, ta in T[a].items():
            for cb, tb in T[b].items():
                if ta[0].overlap(tb[0]):
                    bad.setdefault((ca, cb), []).append(i)
for k, v in bad.items():
    print("CONTACT", *k, "at", f"{v[0] * D['Door_F1']['open_deg'] / 60:.1f} to {v[-1] * D['Door_F1']['open_deg'] / 60:.1f} deg", len(v), "steps")
print("contacts:", len(bad))
for p in doors:
    print("sweep", p, "from", sweep[p][0].round(3), "to", sweep[p][1].round(3))

print("== own parts of one leaf against each other's frame at rest")
for p in doors:
    g = moved(p, 0)
    fr = tree([g[p + "_Frame"]])
    for c in ("_Rail",):
        print(p + c, "touches frame (its feet should):", bool(tree([g[p + c]])[0].overlap(fr[0])))

print("== ramp, open leaves")
rb = {}
op = {f"{c} (open)": tree([g]) for p in ("Door_F1", "Door_F2") for c, g in moved(p, 1).items()}
for i in range(1, 41):
    r = tree(list(moved("Ramp", i / 40).values()))
    for n, f in {**{k: v for k, v in fixed.items() if "closed" not in k and "floor" not in k}, **op}.items():
        if r[0].overlap(f[0]):
            rb.setdefault(n, []).append(i)
for k, v in rb.items():
    print("CONTACT ramp", k, f"{v[0] * D['Ramp']['open_deg'] / 40:.0f} to {v[-1] * D['Ramp']['open_deg'] / 40:.0f} deg")
print("ramp contacts:", len(rb))
for p in ("Door_F1", "Door_F2", "Door_R1", "Door_R2"):
    v = np.array([tuple(x) for c, g in moved(p, 1).items() if not c.endswith("_Arm") for x in g[0]])
    low = v[v[:, 2] < 1.2]
    print("open", p, "all y", v[:, 1].min().round(3), v[:, 1].max().round(3), " below z 1.2: y", low[:, 1].min().round(3), low[:, 1].max().round(3), " x", v[:, 0].min().round(3), v[:, 0].max().round(3))
v = np.array([tuple(q) for q in moved("Ramp", 1)["Ramp_Panel"][0]])
print("ramp out: from", v.min(0).round(3), "to", v.max(0).round(3))

print("== closed gaps in mm (jamb edge of each leaf frame to the frame beside it, by height)")


def edge_gap(leaf, other, zs, axis_dir):
    """Ray from the leaf's jamb edge along Y to the fixed frame."""
    f = tree([raw(D[leaf + "_Frame"])])
    out = []
    for z in zs:
        best = None
        for x in np.arange(-1.290, -1.215, .0015):
            far = 1.0 * axis_dir
            mid = D[leaf].location.y
            h = f[0].ray_cast(Vector((x, mid + far, z)), Vector((0, -axis_dir, 0)))
            if h[0] is None:
                continue
            g = fixed[other][0].ray_cast(h[0] + Vector((0, axis_dir * 1e-4, 0)), Vector((0, axis_dir, 0)), .2)
            if g[0] is not None:
                d = abs(g[0].y - h[0].y)
                best = d if best is None else min(best, d)
        out.append(None if best is None else round(best * 1000, 1))
    return out


Z = [.43, .60, .9, 1.2, 1.5, 1.62, 1.8, 2.0, 2.2, 2.25]
print("z      ", Z)
for leaf, other, s in (("Door_F1", "DoorFront_Frame", -1), ("Door_F2", "DoorFront_Frame", 1), ("Door_R1", "DoorRear_Frame", -1), ("Door_R2", "DoorRear_Frame", 1)):
    print(leaf, edge_gap(leaf, other, Z, s))
for leaf, other in (("Door_F1", "DoorFront_Frame"), ("Door_F2", "DoorFront_Frame"), ("Door_R1", "DoorRear_Frame"), ("Door_R2", "DoorRear_Frame")):
    v, _ = raw(D[leaf + "_Frame"])
    top = max(p.z for p in v)
    hd = min((fixed[other][0].ray_cast(Vector((x, D[leaf].location.y, top - .1)), Vector((0, 0, 1)))[0] or Vector((0, 0, 9))).z for x in np.arange(-1.265, -1.225, .004))
    print(leaf, "top gap", round((hd - top) * 1000, 1), " bottom to floor level 0.400:", round((min(p.z for p in v) - .4) * 1000, 1))
for a, b in (("Door_F1", "Door_F2"), ("Door_R1", "Door_R2")):
    ta, tb = tree([raw(D[a + "_Seal"])]), tree([raw(D[b + "_Seal"])])
    print(a, b, "rubber to rubber, nearest:", round(min(tb[0].find_nearest(p)[3] for p in ta[1]) * 1000, 1), " same Y line:", round((max(p.y for p in tb[1]) and (min(p.y for p in tb[1]) - max(p.y for p in ta[1]))) * 1000, 1))

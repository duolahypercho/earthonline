"""Do things pass through each other? Triangle-against-triangle test of every pair of separate objects (dishes, pieces
of cutlery, beaker, tray and feet, the wire basket), a containment test for turned pieces, and how close the things
that should rest or touch really come. sh blender.sh clearance.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import dish_rack as d

m = d.lib.Model(0); d.make(m)

def group(n):
    if n.startswith(('rim', 'base', 'post', 'bar', 'cross', 'loop')): return 'wires'
    if n.startswith(('tray', 'foot')): return 'tray'
    if n.startswith('cup'): return 'mug'
    for k in ('fork', 'spoon', 'knife', 'tea'):
        if n.startswith(k): return k
    return n.split('.')[0]

trees, verts = {}, {}
for s in m.solids:
    if s.tri:
        v = [Vector(p) for t in s.tri for p in t]
        trees[s.name] = BVHTree.FromPolygons(v, [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(s.tri))])
        verts.setdefault(group(s.name), []).extend(v)
names, hits = list(trees), {}
verts_of = {s.name: np.array(s.tri).reshape(-1, 3) for s in m.solids if s.tri}
for i, a in enumerate(names):
    for b in names[i + 1:]:
        ga, gb = group(a), group(b)
        if ga == gb or {ga, gb} == {'tray', 'wires'}:         # joints inside one object; feet meet the wires
            continue
        n = len(trees[a].overlap(trees[b]))
        if n:
            hits[(a, b)] = hits.get((a, b), 0) + n
for k, n in hits.items():
    print('CROSS', k, n)
print('CROSSING PAIRS', len(hits))
for g in ('bowl', 'cup'):
    print('WHERE', g, [(k, np.round(np.array([verts_of[k].min(0), verts_of[k].max(0)]), 3).tolist()) for pair in hits for k in pair if group(k) == 'wires' and g in [group(x) for x in pair]])

inside = []
for name, (o, e1, e2, a, prof) in d.PLACED.items():
    for g, v in verts.items():
        if g != group(name):
            sd = d.signed(prof, o, e1, e2, a, np.array(v))
            if sd.min() < -0.0001:
                inside.append((name, g, round(float(-sd.min()) * 1000, 2)))
print('INSIDE A WALL', inside)

def nearest(piece, others):
    best = 1e9
    for s in m.solids:
        if s.tri and s.name.startswith(piece):
            t = np.array(s.tri)
            u = np.linspace(0, 1, 9)
            p = np.concatenate([t[:, 0] * (1 - x - y) + t[:, 1] * x + t[:, 2] * y for x in u for y in u if x + y <= 1.0001])
            if others == 'wires':
                p = p[p[:, 2] < 0.040]
            for q in p:
                for n, tr in trees.items():
                    if n.startswith(others) if others != 'wires' else n.startswith(('bar', 'cross')):
                        hit = tr.find_nearest(Vector(q), min(best, 0.02))
                        if hit[0] is not None:
                            best = min(best, hit[3])
    return round(best * 1000, 2)

for piece in ('plate_back', 'plate_mid', 'plate_salad', 'bowl', 'cup', 'holder'):
    print('REST', piece, 'to wires mm', nearest(piece, 'wires'))
print('TOUCH bowl to small plate mm', nearest('bowl', 'plate_salad'))
for o, e1, e2, a, prof in [d.PLACED['holder']]:
    for k in ('fork', 'spoon', 'knife', 'tea'):
        q = np.array(verts[k]) - o
        h, r = q @ a, np.hypot(q @ e1, q @ e2)
        low = h < 0.125
        print('IN BEAKER', k, 'clear of the inner wall mm', round(float((np.interp(h[low], [0.006, 0.122, 0.125], [0.0412, 0.0444, 0.045]) - r[low]).min()) * 1000, 2))
print('SHIFT', {k: round(float(v), 5) for k, v in d.SHIFT.items()})
allp = np.concatenate([np.array(v) for v in verts.values()])
print('BOUNDS', allp.min(0).round(4).tolist(), allp.max(0).round(4).tolist())

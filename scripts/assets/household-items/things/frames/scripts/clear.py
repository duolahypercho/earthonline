"""sh blender.sh clear.py : the door set's leaf in the three widths of frame, turned 0..92 deg about its hinge; least gap, mm."""
import bpy, math, os, json
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOORS = os.path.join(os.path.dirname(ROOT), 'doors', 'out')
PAIR = dict(door_frame_081_a='room_door_32', door_frame_081_b='room_door_32', door_frame_071='room_door_28')


def load(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    V, F = [], []
    for o in set(bpy.data.objects) - before:
        me = o.data; me.calc_loop_triangles()
        n = len(V)
        V += [o.matrix_world @ v.co for v in me.vertices]
        F += [[n + i for i in t.vertices] for t in me.loop_triangles]
    return V, F


def samples(V, F, step=0.012):
    out = []
    for f in F:
        a, b, c = (np.array(V[i]) for i in f)
        n = max(1, int(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / step))
        for i in range(n + 1):
            for j in range(n + 1 - i):
                out.append(a + (b - a) * (i / n) + (c - a) * (j / n))
    return np.unique(np.round(np.array(out), 6), axis=0)


out = {}
for item, leaf in PAIR.items():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    fv, ff = load(os.path.join(ROOT, 'out', item, item + '.glb'))
    lv, lf = load(os.path.join(DOORS, leaf, leaf + '__leaf.glb'))
    frame = BVHTree.FromPolygons(fv, ff)
    meta = json.load(open(os.path.join(DOORS, leaf, leaf + '.meta.json')))
    pivot = Vector((meta['hinge_axis_glb']['x'], -meta['hinge_axis_glb']['z'], 0))
    # the leaf's painted-over hinge necks are let onto the jamb by design (they reach 0.2 mm past the lining's face): measured apart
    hinge = [f for f in lf if all(lv[i].x < pivot.x + 0.0030 for i in f)]
    hinge_x = min(lv[i].x for f in hinge for i in f)
    lf = [f for f in lf if not all(lv[i].x < pivot.x + 0.0030 for i in f)]
    pts = samples(lv, lf)
    fpts = samples(fv, ff)
    fpts = fpts[(np.abs(fpts[:, 0]) < 0.45) & (fpts[:, 1] > -0.06) & (fpts[:, 1] < 0.06)]
    best, rows, crossing = (9.0, None, None), [], []
    for deg in [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 10, 15, 20, 30, 45, 60, 75, 85, 90, 92]:
        R = Matrix.Translation(pivot) @ Matrix.Rotation(math.radians(deg), 4, 'Z') @ Matrix.Translation(-pivot)
        moved = [R @ v for v in lv]
        tree = BVHTree.FromPolygons(moved, lf)
        if tree.overlap(frame):
            crossing.append(deg)
        M = np.array(R)
        p = pts @ M[:3, :3].T + M[:3, 3]
        d1, at = min(((frame.find_nearest(Vector(q), 0.05)[3] or 9.0), tuple(np.round(q, 4).tolist())) for q in p)
        near = fpts
        d2 = min((tree.find_nearest(Vector(q), 0.05)[3] or 9.0) for q in near[::3])
        d = min(d1, d2)
        rows.append((deg, round(d * 1000, 2)))
        if d < best[0]:
            best = (d, deg, at)
    out[item] = dict(leaf=leaf, min_gap_mm=round(best[0] * 1000, 2), at_deg=best[1], at_point_xyz_plan=best[2], shut_gap_mm=rows[0][1], crossing_at_deg=crossing,
                     hinge_neck_into_lining_mm=round((-(json.load(open(os.path.join(ROOT, 'out', item, item + '.meta.json')))['doorway_m']['width'] / 2 - 0.001) - hinge_x) * 1000, 2))
    print('CLEAR', item, out[item], flush=True)
    print('CLEARROWS', item, rows, flush=True)
json.dump(out, open(os.path.join(ROOT, 'out', 'clearance.json'), 'w'), indent=1)

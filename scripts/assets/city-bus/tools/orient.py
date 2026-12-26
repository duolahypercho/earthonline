"""Turn every skin of the bus the right way out and save the parts again. Run it after rebuilding any part.

Blender -b --factory-startup --python tools/orient.py -- [--dry]

Faces are grouped into islands across the edges two faces share. Inside an island the winding is made the same all over. A
closed island then faces away from its own volume; an open one faces the side a person can see, from the street, or from the
cabin where the street does not reach. Corner normals that a builder set by hand turn with their faces.
"""
import random
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import stage  # noqa: E402

DRY = "--dry" in sys.argv
CLEAR = ("VehicleWindshield", "VehicleGlass", "VehicleInstrumentGlass", "VehicleHeadlampLens", "VehicleTaillampLens", "VehicleIndicatorLens", "VehicleReverseLens")
rng = random.Random(5)
RAYS = []
while len(RAYS) < 48:
    v = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)))
    if v.length > .1:
        RAYS.append(v.normalized())


def world_soup():
    P = []
    for o in bpy.data.objects:
        if o.type != "MESH" or not len(o.data.polygons):
            continue
        me = o.data
        me.calc_loop_triangles()
        see = [bool(m) and m.name.split(" | ")[0].startswith(CLEAR) for m in me.materials] or [False]
        co = [o.matrix_world @ v.co for v in me.vertices]
        P += [co[i] for t in me.loop_triangles if not see[min(t.material_index, len(see) - 1)] for i in t.vertices]
    return BVHTree.FromPolygons(P, [(i, i + 1, i + 2) for i in range(0, len(P), 3)], epsilon=0)


# heads in the aisle (the rear floor is higher) and at the wheel
EYES = [Vector((0, y / 2, 1.6 if y < 3 else 1.95)) for y in range(-10, 11)] + [Vector((.62, -4.98, 1.72))]
AXLES = [Vector((x, y, .5)) for x in (-1.05, 1.05) for y in (-3.6, 3.6)]


def view(bvh, at, n):
    """What can see the side n points to: 1 for each way out to the sky, 1.5 for each head on board, a little for room."""
    total = 0
    for e in EYES:
        d = e - at
        if .15 < d.length < 4 and d.normalized().dot(n) > .08:
            r = bvh.ray_cast(at + n * 3e-4, d.normalized(), d.length)
            total += 1.5 if r[0] is None else 0
    for d in RAYS:
        e = d if d.dot(n) > 0 else -d
        if e.dot(n) < .15:
            continue
        if e.z < -.35:                       # nobody looks from under the road
            continue
        r = bvh.ray_cast(at + n * 3e-4, e)
        total += 1 if r[0] is None else .04 * min(r[3], .6) / .6
    return total


def islands(bm, place):
    """Lists of (face, turned) with one winding each, and whether each is closed."""
    edges = {}
    for f in bm.faces:
        q = [place[v.index] for v in f.verts]
        for a, b in zip(q, q[1:] + q[:1]):
            if a != b:
                edges.setdefault((min(a, b), max(a, b)), []).append((f.index, a < b))
    near = [[] for _ in bm.faces]
    lone = set()
    for e in edges.values():
        if len(e) == 2 and e[0][0] != e[1][0]:
            (f, s), (g, t) = e
            near[f].append((g, s == t))
            near[g].append((f, s == t))
        else:
            lone.update(f for f, _ in e)
    done, out = {}, []
    for f in range(len(near)):
        if f in done:
            continue
        done[f], todo, got = False, [f], []
        while todo:
            g = todo.pop()
            got.append((g, done[g]))
            for h, odd in near[g]:
                if h not in done:
                    done[h] = done[g] ^ odd
                    todo.append(h)
        out.append((got, not any(g in lone for g, _ in got)))
    return out


stage.new()
parts = stage.load()
bpy.context.view_layer.update()
bvh = world_soup()
seen_mesh, changed, total, unsure = set(), {}, 0, []
for o in sorted((o for o in bpy.data.objects if o.type == "MESH" and len(o.data.polygons)), key=lambda q: q.name):
    me = o.data
    if me in seen_mesh:
        continue
    seen_mesh.add(me)
    hand = me.has_custom_normals
    cn = np.array([c.vector for c in me.corner_normals]) if hand else None
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    where, place = {}, []
    for v in bm.verts:
        place.append(where.setdefault(tuple(round(c * 5e4) for c in v.co), len(where)))
    flip = np.zeros(len(bm.faces), bool)
    for faces, closed in islands(bm, place):
        size = [bm.faces[f].calc_area() for f, _ in faces]
        if closed and len(faces) >= 4:
            c0 = bm.faces[faces[0][0]].calc_center_median()
            vol = 0
            for f, turned in faces:
                q = [v.co - c0 for v in bm.faces[f].verts]
                s = sum(q[0].dot(q[i].cross(q[i + 1])) for i in range(1, len(q) - 1))
                vol += -s if turned else s
            wrong = vol < 0
        else:
            pick = [i for i in range(len(faces)) if size[i] > 1e-9]
            pick = rng.choices(pick, [size[i] for i in pick], k=min(40, 6 + len(pick))) if pick else []
            front = back = 0
            for i in pick:
                f, turned = faces[i]
                n = (o.matrix_world.to_3x3() @ bm.faces[f].normal).normalized() * (-1 if turned else 1)
                c = o.matrix_world @ bm.faces[f].calc_center_median()
                front, back = front + view(bvh, c, n), back + view(bvh, c, -n)
            wrong = back > front
            clear = all((m := me.materials[bm.faces[f].material_index]) and m.name.split(" | ")[0].startswith(CLEAR) for f, _ in faces)
            if o.name.startswith("Arch_") and sum(size) > .8:   # a wheel arch faces its wheel
                w = min(AXLES, key=lambda q: (q - o.matrix_world @ bm.faces[faces[0][0]].calc_center_median()).length)
                s = sum(bm.faces[f].calc_area() * (-1 if t else 1) * bm.faces[f].normal.dot((w - bm.faces[f].calc_center_median()).normalized()) for f, t in faces)
                wrong = s < 0
            elif clear or abs(back - front) < .15 * (front + back) or front + back < 1:   # not clear enough to touch: only made even
                wrong = sum(q for (f, t), q in zip(faces, size) if t) > sum(size) / 2
                if sum(size) > .02:
                    unsure.append((o.name, "glass" if clear else "even", round(sum(size), 3), round(front, 1), round(back, 1)))
        for f, turned in faces:
            flip[f] = turned != wrong
    if flip.any():
        k = np.nonzero(flip)[0]
        area = sum(bm.faces[f].calc_area() for f in k)
        changed[o.name] = (len(k), len(bm.faces), area)
        total += area
        loop_poly = np.repeat(np.arange(len(me.polygons)), [p.loop_total for p in me.polygons])
        before = loop_poly * len(me.vertices) + np.array([l.vertex_index for l in me.loops])
        bmesh.ops.reverse_faces(bm, faces=[bm.faces[f] for f in k])
        bm.to_mesh(me)
        me.update()
        if hand:
            after = loop_poly * len(me.vertices) + np.array([l.vertex_index for l in me.loops])
            a, b = np.argsort(before, kind="stable"), np.argsort(after, kind="stable")
            assert (before[a] == after[b]).all(), o.name
            new = np.empty_like(cn)
            new[b] = cn[a]
            new[flip[loop_poly]] *= -1
            me.normals_split_custom_set([tuple(map(float, q)) for q in new])
    bm.free()
for n, (k, of, a) in sorted(changed.items(), key=lambda q: -q[1][2])[:200]:
    print(f"TURNED {n:32s} {k} of {of} faces, {a:.3f} m2")
print("UNSURE", unsure)
print("ORIENT", len(changed), "pieces,", round(total, 2), "m2 turned", "(dry)" if DRY else "", flush=True)
if not DRY:
    for p in parts:
        stage.save_part(p)

"""Measure the closed Luxe and each delivered LOD. blender -b MASTER -P ... -- GLB_DIR"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

# Millimetres. Stay above the pressed arch lips and below the handles.
HEIGHTS = (760, 785, 810, 835, 860, 870, 890)
Y = np.arange(-1510, 1511, 5)
# Maximum inward sag between the rear handle approach and the quarter,
# 60 mm chord error, deviation from the master, and unfilled seam length.
LIMITS = {
    "Blender": (0.75, 0.8, 0, 10),
    "LOD0": (1, 1, 1.5, 10),
    "LOD1": (2, 2, 4, 15),
    "LOD2": (3, 4, 9, 25),
}


def outer_skin(objects):
    points, triangles = [], []
    for ob in objects:
        if ob.type != "MESH":
            continue
        paint = {
            i
            for i, m in enumerate(ob.data.materials)
            if m and m.name.split(".")[0] == "VehiclePaint"
        }
        if not paint:
            continue
        mesh = ob.data
        start = len(points)
        points.extend(ob.matrix_world @ v.co for v in mesh.vertices)
        triangles.extend(
            tuple(start + i for i in f.vertices)
            for f in mesh.loop_triangles
            if f.material_index in paint
        )
    assert triangles
    return BVHTree.FromPolygons(points, triangles, all_triangles=True)


def scan(tree, sign):
    rows = []
    gap = 0
    for z in HEIGHTS:
        widths = []
        for y in Y:
            hit = tree.ray_cast((1.1 * sign, y / 1000, z / 1000), (-sign, 0, 0), 0.34)[
                0
            ]
            widths.append(abs(hit.x) * 1000 if hit else np.nan)
        ok = np.flatnonzero(np.isfinite(widths))
        assert ok[0] == 0 and ok[-1] == len(Y) - 1, (sign, z, ok[[0, -1]])
        gap = max(gap, 5 * (np.diff(ok).max() - 1))
        rows.append(np.interp(Y, Y[ok], np.array(widths)[ok]))
    return np.array(rows), gap


def metrics(rows, gap, reference):
    door = rows[:, (Y >= 600) & (Y <= 1150)]
    chord = np.linspace(door[:, 0], door[:, -1], door.shape[1]).T
    sag = (chord - door).max()
    # Curvature probe on the continuous flanks, away from the hood roll-off.
    section = rows[:, (Y >= -1220) & (Y <= 1460)]
    ripple = abs(section[:, 6:-6] - (section[:, :-12] + section[:, 12:]) / 2).max()
    error = abs(reference - rows).max()
    return sag, ripple, error, gap


root = bpy.data.objects["Luxe controls"]
for key in list(root.keys()):
    if key.startswith(("Door_", "Hood", "Trunk")):
        root[key] = 0.0
root.update_tag()
bpy.context.view_layer.update()
directory = Path(sys.argv[-1]).resolve()
reference = {}
failed = []
for i, (name, limits) in enumerate(LIMITS.items()):
    if i:
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(directory / f"sedanLuxe-lod{i - 1}.glb"))
        bpy.context.view_layer.update()
        objects = set(bpy.data.objects) - before
    else:
        objects = root.children_recursive
    tree = outer_skin(objects)
    for sign, side in [(1, "L"), (-1, "R")]:
        rows, gap = scan(tree, sign)
        values = metrics(rows, gap, reference.setdefault(side, rows))
        print("SECTION", name, side, "sag/ripple/error/gap mm", np.round(values, 3))
        for k, actual, limit in zip(("sag", "ripple", "error", "gap"), values, limits):
            if actual > limit:
                failed.append((name, side, k, round(float(actual), 3), limit))
assert not failed, failed
print("PASS", len(HEIGHTS) * len(Y) * 2 * len(LIMITS), "body probes")

"""Blender 5.3, on Studio 09: -P check_luxe_glass.py -- PREVIOUS_MASTER GLB_DIR."""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

panes = ("Windscreen", "RearWindow", "Window_FL", "Window_FR", "Window_RL", "Window_RR")


def points(obj):
    return np.array([obj.matrix_world @ v.co for v in obj.data.vertices])


def rim(xyz):
    grid = xyz.reshape(-1, 95 if len(xyz) == 4845 else 49, 3)
    return np.concatenate((grid[0], grid[-1], grid[:, 0], grid[:, -1]))


def inspect(obj, name, slot, reference=None):
    mesh = obj.data
    material = "VehicleGlassTint" if slot in (1, 4, 5) else "VehicleGlass"
    mats = [m.name.split(".")[0] for m in mesh.materials]
    faces = [t for t in mesh.loop_triangles if mats[t.material_index] == material]
    assert faces and mesh.uv_layers.active, (obj.name, material)
    pos = points(obj)
    ids = np.array([t.vertices[:] for t in faces])
    tri = np.array([t.loops[:] for t in faces])
    uv = np.array([c.uv for c in mesh.uv_layers.active.data])[tri]
    # UVs must stay within this pane's atlas tile, without flipped triangles,
    # folds, near-zero chart area or changes of scale across detail levels.
    low = np.array([slot % 2 / 2, (slot // 2) / 3])
    assert (uv > low).all() and (uv < low + (0.5, 1 / 3)).all(), name
    a, b, c = uv.transpose(1, 0, 2)
    area = np.linalg.det(np.stack((b - a, c - a), axis=1))
    assert area.min() > 1e-9, (name, area.min())
    a, b, c = pos[ids].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    scale = np.linalg.norm(cross, axis=1)
    ratio = area * 3.2**2 / scale
    assert ratio.min() > 0.85 and ratio.max() < 1.001, (name, ratio.min(), ratio.max())
    normals = np.array([n.vector for n in mesh.corner_normals])[tri]
    normals = normals @ np.linalg.inv(np.array(obj.matrix_world)[:3, :3])
    assert np.allclose(np.linalg.norm(normals, axis=2), 1, atol=1e-5), name
    dot = np.sum(normals * (cross / scale[:, None])[:, None], axis=2)
    assert dot.min() > 0.94, (name, dot.min())
    outside = normals[..., 2] if slot < 2 else normals[..., 0] * (1 if name.endswith("L") else -1)
    assert outside.min() > 0.7, (name, outside.min())
    if reference is None:
        return pos
    # Compare with the curved studio surface, including every edge point.
    tree = BVHTree.FromPolygons(pos.tolist(), ids.tolist(), all_triangles=True)
    return max(tree.find_nearest(Vector(p))[3] for p in reference) * 1000


def accessories():
    for name, prefix, limits in (("Windscreen", "Wiper ", (0, 0.03)),
                                 ("RearWindow", "Defroster", (-0.005, 0))):
        pane = bpy.data.objects[name]
        surface = BVHTree.FromPolygons(points(pane).tolist(), [p.vertices[:] for p in pane.data.polygons])
        parts = [o for o in bpy.data.objects if o.name.startswith(prefix)]
        assert len(parts) == (4 if name == "Windscreen" else 11)
        for part in parts:
            for vertex in points(part):
                nearest, normal, _, _ = surface.find_nearest(Vector(vertex))
                clearance = (Vector(vertex) - nearest).dot(normal)
                assert limits[0] < clearance < limits[1], (part.name, clearance)
    print("PASS exterior wipers and interior defroster clearances")


def motion():
    root = bpy.data.objects["Luxe controls"]
    for name in panes[2:]:
        window = bpy.data.objects[name]
        door = window.parent
        assert door.name == "Door_" + name[-2:] and root[door.name] == 0
        closed = points(window)
        relative = door.matrix_world.inverted() @ window.matrix_world
        for t in [*np.linspace(0, 1, 13), 0.75, 0.5, 0.25, 0]:
            root[door.name] = float(t)
            root.update_tag()
            bpy.context.view_layer.update()
            assert np.allclose(window.matrix_world, door.matrix_world @ relative, atol=1e-6)
            if t == 1:
                assert abs(points(window) - closed).max() > 0.5
        assert abs(points(window) - closed).max() < 1e-6
    print("PASS four windows move and reclose with their doors")


previous, directory = map(lambda p: Path(p).resolve(), sys.argv[-2:])
current = bpy.data.filepath
bpy.ops.wm.open_mainfile(filepath=str(previous), load_ui=False)
old = {name: points(bpy.data.objects[name]) for name in (*panes, "HoodSkin")}
bpy.ops.wm.open_mainfile(filepath=current, load_ui=False)
assert np.array_equal(points(bpy.data.objects["HoodSkin"]), old["HoodSkin"])
master = []
for i, name in enumerate(panes):
    p = inspect(bpy.data.objects[name], name, i)
    master.append(p)
    assert np.max(abs(rim(p) - rim(old[name]))) < 1e-6, name
    if i < 2:
        def crown(v):
            row = v.reshape(-1, 95, 3)[:, 47]
            chord = row[-1] - row[0]
            height = np.cross(row - row[0], chord) / np.linalg.norm(chord)
            return np.max(np.linalg.norm(height, axis=1)) * 1000
        assert 0 < crown(p) < crown(old[name])
        print(name, "centre bow (mm)", round(crown(old[name]), 2), "->", round(crown(p), 2))
accessories()
motion()
for level in range(3):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(directory / f"sedanLuxe-lod{level}.glb"))
    bpy.context.view_layer.update()
    errors = []
    for i, name in enumerate(panes):
        part = bpy.data.objects["Body" if i < 2 else "Door_" + name[-2:]]
        errors.append(inspect(part, name, i, master[i]))
    print("LOD", level, "maximum glass deviation (mm)", np.round(errors, 2))
    assert max(errors) < (2, 10, 25)[level], (level, errors)
print("PASS six panes in master and all LODs, UV charts, shading, perimeter and door ownership")

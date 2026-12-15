"""Check Studio 08 in Blender: -b MASTER -P check_luxe_hood.py -- GLB_DIR."""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree


def points(obj):
    return np.array([obj.matrix_world @ v.co for v in obj.data.vertices])


def check_sheet(ob):
    mesh = ob.data
    pos = points(ob)
    uv = mesh.uv_layers.active
    assert uv is not None, ob.name
    corners = [loop.vertex_index for loop in mesh.loops]
    coords = np.array([loop.uv for loop in uv.data])
    # The same two metres span both axes of all three panels. Inspect the
    # imported UVs after glTF's vertical coordinate conversion.
    expected = (pos[corners, :2] + (1, 2.5)) / 2
    assert np.allclose(coords, expected, atol=1e-6), ob.name
    tri = np.array([t.loops[:] for t in mesh.loop_triangles])
    a, b, c = coords[tri].transpose(1, 0, 2)
    area = np.linalg.det(np.stack((b - a, c - a), axis=1))
    assert np.min(area) > 1e-9, (ob.name, area.min())
    normals = np.array([n.vector for n in mesh.corner_normals])
    normals = normals @ np.linalg.inv(np.asarray(ob.matrix_world)[:3, :3])
    assert np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)
    # A rolled return bleeding into the paint turns edge normals sideways.
    assert normals[:, 2].min() > 0.8, (ob.name, normals[:, 2].min())


def check_trim(ob):
    mesh = ob.data
    assert mesh.uv_layers.active is not None, ob.name
    uv = np.array([loop.uv for loop in mesh.uv_layers.active.data])
    assert np.isfinite(uv).all() and uv.min() >= 0 and uv.max() <= 1, ob.name
    tri = np.array([t.loops[:] for t in mesh.loop_triangles])
    a, b, c = uv[tri].transpose(1, 0, 2)
    area = np.linalg.det(np.stack((b - a, c - a), axis=1))
    assert np.min(abs(area)) > 1e-9, (ob.name, np.min(abs(area)))
    normals = np.array([n.vector for n in mesh.corner_normals])
    assert np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5), ob.name


def tree(obj):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return BVHTree.FromPolygons(points(ev).tolist(), [f.vertices[:] for f in ev.data.polygons])


def sweep():
    root = bpy.data.objects["Luxe controls"]
    assert root["Hood"] == 0
    closed = points(bpy.data.objects["HoodSkin"])
    skin = closed.reshape(-1, 155, 3)
    for col in [0, -1]:
        x, y = skin[:, col, :2].T
        angles = np.degrees(np.arctan(np.diff(x) / np.diff(y)))
        assert np.max(abs(np.diff(angles))) < 1.0, "kink in hood shut line"
    fixed = {
        obj.name: tree(obj) for obj in root.children_recursive
        if obj.type == "MESH" and obj.name.startswith((
            "Fender ", "Hood shut", "Upper brow", "Header nose", "Hood front seal",
            "Grille surround", "Hood bracket", "Front bay inside", "Wiper",
        ))
    }
    assert len(fixed) >= 19
    # Most likely interference is where the folded edge first clears the seal.
    poses = [*np.linspace(0, .04, 41), *np.linspace(.05, 1, 39), .75, .5, .25, 0]
    for t in poses:
        root["Hood"] = float(t)
        root.update_tag()
        bpy.context.view_layer.update()
        for name in ("HoodSkin", "Hood hem L", "Hood hem R", "Hood liner"):
            part = tree(bpy.data.objects[name])
            for neighbor, solid in fixed.items():
                assert not part.overlap(solid), (t, name, neighbor)
        if t == 1:
            assert points(bpy.data.objects["HoodSkin"])[77, 2] > closed[77, 2] + 1
    assert np.max(abs(closed - points(bpy.data.objects["HoodSkin"]))) < 1e-5
    print("PASS", len(poses), "hood positions against", len(fixed), "fixed parts")


sweep()
for name in ("HoodSkin", "Fender L", "Fender R"):
    check_sheet(bpy.data.objects[name])
for name in ("Hood hem L", "Hood hem R", "Front bay inside L", "Front bay inside R",
             "Grille surround", "Hood front seal", "Hood shut line", "Hood shut line.001"):
    check_trim(bpy.data.objects[name])
for k in range(3):
    before = set(bpy.data.objects)
    file = Path(sys.argv[-1]).resolve() / f"sedanLuxe-lod{k}.glb"
    bpy.ops.import_scene.gltf(filepath=str(file))
    bpy.context.view_layer.update()
    added = {o.name.split(".")[0]: o for o in set(bpy.data.objects) - before}
    for name in ("Hood", "Fender_L", "Fender_R"):
        check_sheet(added[name])
    assert added["Hood_Trim"].parent == added["Hood"]
    assert added["Front_Trim"].parent != added["Hood"]
    for name in ("Hood_Trim", "Front_Trim"):
        check_trim(added[name])
print("PASS hood and both fenders, UVs and normals in Blender and all three LODs")

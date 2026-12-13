"""Head charts for the close-up complexion, in the undeformed pose."""

import bpy
import numpy as np


def _charts(vertices, faces, points):
    # Split a temporary mesh along seams behind the ears, below the jaw and
    # under the hair. Leave every weld, weight and morph on the body intact.
    skin = {"head", "nose", "ear", "neck", "nostril", "eyelid", "brow"}
    labels = np.array([v[2] for v in vertices])
    wanted = np.array([(v[3] == "Skin" and v[2].split(".")[0] in skin)
                       or v[2].startswith("lip.") for v in vertices])
    chart = np.full(len(faces), -1, dtype=np.int32)
    chart[wanted[faces].all(axis=1)] = 0
    skull = np.isin(labels, ("head", "neck", "nose"))[faces].all(axis=1)
    _, up, depth = points[faces].mean(axis=1).T
    chart[skull & (depth < .003)] = 1
    chart[skull & (up > 1.724)] = 2
    chart[skull & (up < 1.531)] += 3
    for side in ("L", "R"):
        # The generator emits equal numbers of triangles before and after
        # the outermost helix ring. Give the back of each ear its own island.
        ear = (labels == "ear." + side)[faces].all(axis=1)
        ids = np.flatnonzero(ear)
        chart[ids[len(ids) // 2:]] = 5
    return chart


def _unwrap(points, triangles):
    layer = bpy.context.view_layer
    active = layer.objects.active
    selected = bpy.context.selected_objects
    mesh = bpy.data.meshes.new("Head charts")
    proxy = bpy.data.objects.new(mesh.name, mesh)
    try:
        mesh.from_pydata(points, [], triangles)
        mesh.update()
        mesh.uv_layers.new()
        bpy.context.collection.objects.link(proxy)
        for obj in selected:
            obj.select_set(False)
        proxy.select_set(True)
        layer.objects.active = proxy
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.unwrap(method="MINIMUM_STRETCH", no_flip=True, iterations=7,
                          fill_holes=False, margin_method="ADD", margin=.0025)
        bpy.ops.uv.average_islands_scale()
        bpy.ops.uv.pack_islands(margin=.0025, margin_method="ADD", shape_method="CONVEX")
        bpy.ops.uv.select_overlap(extend=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        overlap = np.empty(len(triangles), dtype=bool)
        mesh.attributes[".uv_select_face"].data.foreach_get("value", overlap)
        if overlap.any():
            raise ValueError(f"Overlapping head UV faces: {int(overlap.sum())}")
        uv = np.empty((len(triangles), 3, 2), dtype=np.float32)
        mesh.uv_layers.active.data.foreach_get("uv", uv.ravel())
        a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        if not (np.all(area > 0) and uv.min() > 0 and uv.max() < 1):
            raise ValueError("Inverted, collapsed or out-of-bounds head UVs")
        return uv
    finally:
        if proxy.mode == "EDIT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.data.objects.remove(proxy, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        for obj in selected:
            obj.select_set(True)
        layer.objects.active = active


def layout(mesh, vertices):
    """Return UVs per triangle corner, with -1 outside the complexion."""
    if bpy.context.mode != "OBJECT" or len(mesh.loops) != 3 * len(mesh.polygons):
        raise ValueError("Head UVs require a triangulated mesh in object mode")
    points = np.asarray([v[0] for v in vertices])
    faces = np.empty((len(mesh.polygons), 3), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", faces.ravel())
    charts = _charts(vertices, faces, points)
    use = charts >= 0
    keys = faces[use] + charts[use, None] * len(vertices)
    ids, corners = np.unique(keys, return_inverse=True)
    # Size the proxy islands in millimetres, giving more texels to the face
    # than to the occiput, crown, lower neck and backs of the ears.
    density = np.array([1.48, .78, .72, .94, .85, .90])
    xyz = points[ids % len(vertices)] * 1000.
    xyz *= density[ids // len(vertices), None]
    atlas = np.full((*faces.shape, 2), -1, dtype=np.float32)
    atlas[use] = _unwrap(xyz, corners.reshape(-1, 3))
    return atlas

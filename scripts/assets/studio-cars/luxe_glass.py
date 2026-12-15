"""Run in Blender 5.3 on Studio 08 with -P luxe_glass.py -- <Studio 09.blend>."""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def points(obj):
    return np.array([obj.matrix_world @ v.co for v in obj.data.vertices])


def set_points(obj, world):
    m = np.asarray(obj.matrix_world)
    local = (world.reshape(-1, 3) - m[:3, 3]) @ np.linalg.inv(m[:3, :3]).T
    obj.data.vertices.foreach_set("co", local.astype("f").ravel())
    obj.data.update()


def smooth_pane(p, name):
    # Preserve the entire gasket seat. Work in metres along the base-to-roof
    # chord so uneven row spacing does not become a visible crease.
    if name in ("Windscreen", "RearWindow"):
        axis = p[-1, 47] - p[0, 47]
        axis /= np.linalg.norm(axis)
        normal = np.cross([1, 0, 0], axis)
        if normal[2] < 0:
            normal *= -1
        t = (p - p[0]) @ axis / ((p[-1] - p[0]) @ axis)
        u = p[..., 0] / p[:, -1:, 0]
        sag = (p - p[0]) @ normal - t * ((p[-1] - p[0]) @ normal)
        # Carry the corner curves into a gentle crown. The lower edge
        # has a steeper rake than the shallow roof transition.
        if name == "Windscreen":
            crown = 0.027 * (1.37 - 0.74 * t)
        else:
            crown = 0.032 * (1.14 - 0.28 * t)
        blend = 1 - u**4
        delta = blend * (4 * t * (1 - t) * crown - sag)
        return p + delta[..., None] * normal
    # The passenger glass should have one flowing reflection from the
    # beltline to the roof. Fit the lateral depth in physical door space.
    x, y, z = p.transpose(2, 0, 1)
    u = (y - y[:, :1]) / (y[:, -1:] - y[:, :1])
    v = (z - z[0]) / (z[-1] - z[0])
    a, b = (y - y.mean()) * 2, (z - z.mean()) * 5
    basis = np.stack([a**i * b**j for i in range(4) for j in range(4 - i)], axis=-1)
    weight = 1 + 2 * ((2 * u - 1)**4 + (2 * v - 1)**4)
    fit = np.linalg.lstsq((basis * weight[..., None]).reshape(x.size, -1),
                          (x * weight).ravel(), rcond=None)[0]
    delta = basis @ fit - x
    delta *= (1 - (2 * v - 1)**2) * (1 - (2 * u - 1)**2)
    out = p.copy()
    out[..., 0] += delta
    return out


def chart(obj, p, slot):
    # Each row in UV space contains two panels. Project along the glass rake
    # to preserve the taper, with the same metres per texel on every pane.
    if slot < 2:
        across = p[..., 0] if slot == 0 else -p[..., 0]
        up = p[-1, 47] - p[0, 47]
    else:
        side = 1 if obj.name.endswith("L") else -1
        across = p[..., 1] * side
        up = np.array([-0.5 * side, 0, 1])
    height = p @ (up / np.linalg.norm(up))
    xy = np.stack((across, height), axis=-1).reshape(-1, 2)
    uv = (xy - (xy.min(0) + xy.max(0)) / 2) / 3.2
    uv += (0.25 + (slot % 2) * 0.5, (slot // 2 + 0.5) / 3)
    mesh = obj.data
    layer = mesh.uv_layers.active or mesh.uv_layers.new(name="UVMap")
    ids = [loop.vertex_index for loop in mesh.loops]
    layer.data.foreach_set("uv", uv[ids].astype("f").ravel())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    counts = np.bincount([loop.edge_index for loop in mesh.loops])
    mesh.edges.foreach_set("use_edge_sharp", counts == 1)
    mesh.update()


def surface(obj):
    return BVHTree.FromPolygons(points(obj).tolist(), [f.vertices[:] for f in obj.data.polygons])


def follow(part, before, after):
    # Keep the wire cross section and original clearance. Translate each ring
    # as a unit, including the rings that sit just outside the windshield.
    cols = 6 if part.name.startswith("Defroster") else 8
    p = points(part).reshape(-1, cols, 3)
    for ring in p:
        center = Vector(ring.mean(0))
        a, normal, _, _ = before.find_nearest(center)
        b, _, _, _ = after.ray_cast(a + normal * 0.06, -normal, 0.12)
        if b is not None:
            ring += np.array(b - a)
    set_points(part, p)


dest = Path(sys.argv[-1]).resolve()
assert dest.suffix == ".blend" and dest != Path(bpy.data.filepath).resolve()
objects = bpy.data.objects
bpy.context.view_layer.update()
for slot, name in enumerate(("Windscreen", "RearWindow", "Window_FL", "Window_FR", "Window_RL", "Window_RR")):
    ob = objects[name]
    assert ob.type == "MESH" and ob.data.users == 1
    assert slot < 2 or ob.parent.name == "Door_" + name[-2:]
    original = points(ob).reshape(-1, 95 if slot < 2 else 49, 3)
    before = surface(ob)
    fitted = smooth_pane(original, name)
    assert np.allclose(fitted[[0, -1]], original[[0, -1]], rtol=0, atol=1e-7)
    assert np.allclose(fitted[:, [0, -1]], original[:, [0, -1]], rtol=0, atol=1e-7)
    set_points(ob, fitted)
    chart(ob, fitted, slot)
    if slot < 2:
        after = surface(ob)
        for part in objects:
            if part.name.startswith("Defroster" if slot else "Wiper "):
                follow(part, before, after)

bpy.context.view_layer.update()
dest.parent.mkdir(exist_ok=True, parents=True)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True)

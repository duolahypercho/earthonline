"""Fair Studio 06's separate stampings in closed world space. Blender -P ... -- OUTPUT.blend."""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

out = Path(sys.argv[-1]).resolve()
assert out != Path(bpy.data.filepath).resolve() and out.suffix == ".blend"
root = bpy.data.objects["Luxe controls"]
for key in list(root.keys()):
    root[key] = float(key in {"Low", "Running", "Tail"})
root.update_tag()
bpy.context.scene.frame_set(1)
bpy.context.view_layer.update()


def ease(t):
    u = np.clip(t, 0, 1)
    return u**3 * (10 + u * (-15 + 6 * u))


def roll(t, radius):
    """Rounded hinge with continuous first and second derivatives."""
    return np.logaddexp(0, t / radius) * radius


def side(y, z):
    # A shared crown through all four door cuts. The wheel openings trim this
    # surface, they do not create local maxima in the metal above the wheels.
    waist = 0.891 + 0.022 * y - 0.009 * y**2
    waist -= 0.044 * ease((y - 1.03) / 0.77)
    waist -= 0.040 * ease((-y - 0.54) / 0.87)
    front = np.exp(-(((y + 1.36) / 0.69) ** 2))
    rear = np.exp(-(((y - 1.22) / 0.74) ** 2))
    breadth = 0.882 + 0.049 * front + 0.032 * rear
    breadth -= 0.144 * roll(y - 1.365, 0.112)
    breadth -= 0.166 * roll(-y - 1.448, 0.105)
    crown = breadth - 0.106 * (z - 0.774) ** 2
    crown -= 0.123 * roll(z - waist + 0.068, 0.030)
    crown -= (0.815 - 0.28 * ease((y - 1.10) / 0.58)) * roll(z - waist, 0.012)
    crown -= 0.31 * roll(z - waist - 0.052, 0.026)
    return crown


def influence(y, z):
    # Hold the existing sill, belt moulding, hood perimeter and lamp sockets.
    top = 1.002 + 0.019 * y - 0.014 * y**2
    top -= 0.044 * ease((-y - 0.88) / 0.70)
    blend = 0.094 - 0.036 * ease((-y - 0.4) / 0.58)
    return (
        ease((z - 0.277) / 0.222)
        * ease((top - z) / blend)
        * ease((y + 1.842) / 0.35)
        * ease((1.784 - y) / (0.24 + 0.20 * ease((z - 0.79) / 0.12)))
    )


def points(ob):
    return np.array([ob.matrix_world @ v.co for v in ob.data.vertices])


def write(ob, p):
    m = np.asarray(ob.matrix_world)
    co = (p - m[:3, 3]) @ np.linalg.inv(m[:3, :3]).T
    if ob.data.users > 1:
        ob.data = ob.data.copy()
    ob.data.vertices.foreach_set("co", co.astype("f").ravel())
    ob.data.update()


objects = [o for o in root.children_recursive if o.type == "MESH"]
skins = [
    o
    for o in objects
    if o.name.startswith(("Panel_", "Jamb F", "Quarter L", "Quarter R", "Front wing "))
]
assert len(skins) == 26
# Interpolate the actual offsets on the old skins to the arch lip, liners,
# door returns and handles. Project in the side plane to preserve relief.
verts, faces, shifts = [], [], []
for ob in skins:
    p = points(ob)
    x, y, z = p.T
    dx = np.sign(x) * (side(y, z) - abs(x)) * influence(y, z)
    if x.mean() > 0:
        start = len(verts)
        verts.extend(zip(np.zeros(len(y)), y, z))
        faces.extend(tuple(start + k for k in f.vertices) for f in ob.data.polygons)
        shifts.extend(dx)
    x += dx
    write(ob, p)
    # Keep the thickness wall from rolling the exterior normal into the
    # joint between the arch and the upper stamp.
    mesh = ob.data
    indices = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", indices)
    mesh.edges.foreach_set("use_edge_sharp", np.bincount(indices) == 1)

tree = BVHTree.FromPolygons(verts, faces)
verts = np.asarray(verts)
shifts = np.asarray(shifts)


def offset(y, z):
    hit, _, index, _ = tree.find_nearest((0, y, z))
    ids = list(faces[index])
    d = np.linalg.norm(verts[ids] - hit[:], axis=1)
    return np.average(shifts[ids], weights=1 / (d**2 + 1e-9))


for ob in objects:
    if ob.name.startswith(
        (
            "Arch liner",
            "Heel liner",
            "Pressed arch",
            "Door return",
            "Handle ",
            "Aperture hinge",
            "Aperture striker",
            "Aperture quarter",
        )
    ):
        p = points(ob)
        x, y, z = p.T
        # Normalise the offsets of rigid pulls at their mounting plane.
        if ob.name.startswith("Handle well"):
            # Conform the backplate to the new door curvature. Keep both
            # faces of its shallow relief outside the paint.
            relief = (abs(x) - abs(x).min()) / np.ptp(x)
            x[:] = np.sign(x) * (side(y, z) + 0.0005 + 0.002 * relief)
            write(ob, p)
            continue
        if ob.name.startswith("Handle "):
            dx = offset(y.mean(), z.mean())
        else:
            dx = np.array([offset(a, b) for a, b in zip(y, z)])
        x += np.sign(x) * dx * ease((abs(x) - 0.68) / 0.12)
        write(ob, p)
    elif ob.name == "Fuel door":
        # Move each loop of the right rear filler seam with the sheet metal.
        # A rigid translation leaves part of the ring buried in the haunch.
        rings = points(ob).reshape(-1, 8, 3)
        for ring in rings:
            _, y, z = ring.mean(axis=0)
            ring[:, 0] -= offset(y, z)
        write(ob, rings.reshape(-1, 3))
    elif ob.name in ("Corner L", "Corner R"):
        # Fair each rail below the rear lens between fixed perimeter curves.
        q = points(ob).reshape(47, 63, 3)
        u = np.linspace(0, 1, 63)[None, :, None]
        v = np.linspace(0, 1, 47)[:, None, None]
        linear = q[:1] * (1 - v) + q[-1:] * v
        bow = q[23:24] - linear[23:24]
        a = np.linspace(-1, 1, 63)
        bow = np.polynomial.chebyshev.chebvander(
            a, 3
        ) @ np.polynomial.chebyshev.chebfit(a, bow[0], 3)
        target = linear + 4 * v * (1 - v) * bow
        q += (target - q) * ease(u / 0.23) * ease((1 - u) / 0.25)
        write(ob, q.reshape(-1, 3))

bpy.context.view_layer.update()
bpy.context.preferences.filepaths.save_version = 0
out.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)

"""Fit the closed Studio 05 Luxe to the lens detail sheet. Blender -P ... -- OUTPUT.blend."""

import sys
from math import cos, sin, tau
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

O = bpy.data.objects
M = bpy.data.materials
scene = bpy.context.scene
root = O["Luxe controls"]
out = Path(sys.argv[-1]).resolve()
assert out != Path(bpy.data.filepath).resolve() and out.suffix == ".blend"
bpy.context.preferences.filepaths.save_version = 0
for key in list(root.keys()):
    root[key] = float(key in {"Low", "Running", "Tail"})
root.update_tag()
scene.frame_set(1)
bpy.context.view_layer.update()


def vertices(ob):
    return np.array([ob.matrix_world @ v.co for v in ob.data.vertices])


def update(ob, points):
    inv = ob.matrix_world.inverted()
    for v, p in zip(ob.data.vertices, points, strict=True):
        v.co = inv @ Vector(p)
    ob.data.update()


def skin(name, template, rows, material, reverse=False, smooth=True):
    """Join equal-size rings in world space, retaining the donor's articulation."""
    old = O.get(name)
    ref = old or O[template]
    mesh = bpy.data.meshes.new(name)
    obj = old or bpy.data.objects.new(name, mesh)
    if old:
        obj.data = mesh
    else:
        ref.users_collection[0].objects.link(obj)
        obj.parent = ref.parent
        obj.matrix_parent_inverse = ref.parent.matrix_world.inverted()
    inv = obj.matrix_world.inverted() if old else None
    nr, n = len(rows), len(rows[0])
    pts = [inv @ Vector(p) if inv else p for row in rows for p in row]
    faces = []
    for j in range(nr - 1):
        for i in range(n):
            a = j * n + i
            b = j * n + (i + 1) % n
            q = (a, b, b + n, a + n)
            faces.append(q[::-1] if reverse else q)
    mesh.from_pydata(pts, [], faces)
    mesh.materials.append(M[material])
    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    mesh.update()
    return obj


def finish(name, base, r, m=0.0, coat=0.25):
    mat = M.new(name)
    mat.use_nodes = True
    p = mat.node_tree.nodes["Principled BSDF"]
    for key, value in [
        ("Base Color", (*base, 1)),
        ("Metallic", m),
        ("Roughness", r),
        ("Coat Weight", coat),
        ("Coat Roughness", 0.055),
    ]:
        p.inputs[key].default_value = value


def strength(name, s):
    d = M[name].node_tree.animation_data.drivers[0].driver
    d.expression = f"({d.expression})*{s}"


finish("Optic shadow", (0.009, 0.011, 0.018), 0.16, 0.66)
finish("Iris steel", (0.115, 0.135, 0.163), 0.14, 0.93)
finish("Diamond edge", (0.55, 0.57, 0.61), 0.127, 0.93)
finish("Garnet channel", (0.084, 0.00065, 0.0007), 0.215, 0.3)
for ob in list(O):
    if ob.name.startswith("Knurl"):
        bpy.data.objects.remove(ob, do_unlink=True)
for name in ["Main", "Dipped"]:
    strength(name, 2.65)
    p = M[name].node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.004, 0.006, 0.009, 1)
    p.inputs["Roughness"].default_value = 0.09
    p.inputs["Metallic"].default_value = 0.7
for name in ["VehicleHeadlampLens", "VehicleTaillampLens"]:
    nodes = M[name].node_tree.nodes
    mix = next(n for n in nodes if n.type == "MATH")
    mix.inputs[1].default_value = 0.20
    mix.inputs[2].default_value = 0.057 if name == "VehicleHeadlampLens" else 0.085
    p = nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.14, 0.155, 0.17, 1)
    p.inputs["Roughness"].default_value = 0.058
    if name == "VehicleTaillampLens":
        next(n for n in nodes if n.type == "BSDF_TRANSPARENT").inputs[
            0
        ].default_value = (0.94, 0.70, 0.66, 1)

# The transparent cap is separate from the emitter. Reflections travel across
# its convex surface, while the optical bowl and iris sit behind it.
glass = M["VehicleHeadlampLens"].copy()
glass.name = "Projector crown glass"
nodes = glass.node_tree.nodes
nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.22, 0.28, 0.37, 1)
next(n for n in nodes if n.type == "MATH").inputs[2].default_value = 0.34
strength("Opal guide", 1.28)
strength("Amber L", 1.3)
strength("Amber R", 1.3)


def projector(side, sign, label, x, y, z, rake, lamp):
    suffix = " " + label + " " + side
    # Rigid, concentric parts on an axis independent of the hood and fender.
    center = Vector((x * sign, y, z))
    normal = Vector((sign * rake, -1, 0)).normalized()
    horizontal = Vector((1, sign * rake, 0)).normalized()
    up = Vector((0, 0, 1))

    def lathe(name, profile, mat):
        rows = []
        for radius, depth in profile:
            rows.append(
                [
                    center
                    + 0.001
                    * (
                        depth * normal
                        + 1.055 * radius * (cos(a) * horizontal + sin(a) * up)
                    )
                    for a in np.arange(96) * tau / 96
                ]
            )
        skin(name + suffix, "Barrel" + suffix, rows, mat)

    lathe(
        "Barrel",
        [(0.1, -12), (42, -12), (44, -8), (44, 0), (43, 3), (40, 4), (37, 0)],
        "Optic shadow",
    )
    lathe(
        "Bezel",
        [(41, 1), (41, 3), (40.3, 4.8), (39.6, 5.2), (38, 5.25), (37.3, 4), (37, 3)],
        "Diamond edge",
    )
    lathe(
        "Cup",
        [(37.3, 3), (36, 3.2), (35.6, 4), (34.6, 4), (34, 2), (30, -2), (29, -4)],
        "Iris steel",
    )
    lathe(
        "Projector ring",
        [(36.3, 3.5), (35.8, 4.65), (35, 4.8), (34.2, 4.2), (34, 3)],
        "Diamond edge",
    )
    lathe(
        "Reflector",
        [(33.7, 1.5), (32, 1.5), (31, -1), (29, -2), (25, -3), (23, -6), (18, -7)],
        "Optic shadow",
    )
    lathe("Focus rim", [(28, -2), (27.6, -1), (26.7, -1.1), (26, -3)], "Iris steel")
    lathe(
        "Focal cup",
        [(23, -5), (22.6, -4), (21, -5.5), (17, -7.8), (15, -8)],
        "Diamond edge",
    )
    # Individual reflector facets light up under their own bulb.
    facet = M[lamp].copy()
    facet.name = "Condensing facets " + label
    shader = facet.node_tree.nodes["Principled BSDF"]
    for link in list(shader.inputs["Emission Color"].links):
        facet.node_tree.links.remove(link)
    shader.inputs["Emission Color"].default_value = (0.35, 0.56, 1, 1)
    shader.inputs["Base Color"].default_value = (0.063, 0.075, 0.1, 1)
    strength(facet.name, 0.094)
    n = 72
    rows = []
    for r, d in [(26.7, -3.6), (24.5, -3.8), (22.8, -5.4)]:
        rows.append(
            [
                center
                + 0.001
                * (
                    (d + 0.46 * (j % 2)) * normal
                    + 1.055
                    * r
                    * (cos(j * tau / n) * horizontal + sin(j * tau / n) * up)
                )
                for j in range(n)
            ]
        )
    skin("Fluted annulus" + suffix, "Barrel" + suffix, rows, facet.name, smooth=False)
    lathe("Emitter", [(18, -8), (15, -7.6), (0.03, -7.6)], lamp)
    lathe(
        "Crown",
        [
            (27, -3),
            (25, 0),
            (22, 2.6),
            (18, 5.35),
            (13, 7.6),
            (8, 8.9),
            (4, 9.5),
            (0.02, 9.7),
        ],
        "Projector crown glass",
    )
    cast = O[("Low" if label == "Outer" else "High") + " beam • " + side]
    # Register the cast to the emitting disc behind the tilted crown.
    cast.location.x = (center - normal * 0.0076).x
    cast.location.z = z
    cast.data.shadow_soft_size = 0.012


for side, sg in [("L", 1), ("R", -1)]:
    projector(side, sg, "Inner", 0.621, -2.079, 0.677, 0.17, "Main")
    projector(side, sg, "Outer", 0.739, -1.990, 0.683, 0.39, "Dipped")
    O["Brow " + side].data.materials[0] = M["Optic shadow"]
    for part in ["Guide", "Bed", "Diffuser"]:
        o = O[part + " " + side]
        p = vertices(o).reshape(-1, 14, 3)
        c = p.mean(1)
        p = c[:, None, :] + (p - c[:, None, :]) * 1.09
        # Fair the lower edge and maintain its gap to the outboard lens.
        rise = (
            0.004
            * np.clip((abs(c[:, 0]) - 0.56) / 0.20, 0, 1)
            * np.clip((0.67 - c[:, 2]) / 0.06, 0, 1)
        )
        p[:, :, 2] += rise[:, None]
        update(o, p.reshape(-1, 3))

# Tail surfaces are split at the moving decklid. Sample each curved cover
# independently to give the inner and outer guides the same elevation.
for name in ["Tail blade", "Ruby trace"]:
    strength(name, 3.6)
    shader = M[name].node_tree.nodes["Principled BSDF"]
    shader.inputs["Emission Color"].default_value = (1, 0.005, 0.001, 1)
    shader.inputs["Base Color"].default_value = (0.148, 0.002, 0.001, 1)
strength("Reverse", 1.9)
for obj in list(O):
    if obj.name.startswith("Stop cell"):
        bpy.data.objects.remove(obj, do_unlink=True)


def tail(side, sg, moving):
    suffix = (" moving " if moving else " fixed ") + side
    cover = "Tail" + suffix
    from mathutils.bvhtree import BVHTree

    ob = O[cover]
    tree = BVHTree.FromPolygons(vertices(ob), [p.vertices[:] for p in ob.data.polygons])

    def depth(x, z):
        point = tree.ray_cast((sg * x, 2.5, z), (0, -1, 0))[0]
        if point is None:
            raise ValueError((cover, x, z))
        return point.y

    def blade(part, material, a, b, height, back, half, thick, taper=False):
        rows = []
        # Rounded edge and a crisp diagonal on the pointed end.
        for u in np.linspace(0, 1, 38):
            x = a + (b - a) * u
            z = height + 0.006 * max(0, (x - 0.54) / 0.25) ** 2
            offset = 0.003 * max(0, (x - 0.70) / 0.08) ** 2
            row = []
            for dy, dz in [
                (-1, -0.82),
                (-0.58, -1),
                (0.4, -1),
                (1, -0.76),
                (1, 0.76),
                (0.4, 1),
                (-0.58, 1),
                (-1, 0.82),
            ]:
                edge = x - dz * half * max(0, 1 - 6 * u) if moving and taper else x
                height_at_edge = z + dz * half
                y = depth(edge, height_at_edge) - back - offset
                row.append((sg * edge, y + dy * thick, height_at_edge))
            rows.append(row)
        skin(part + suffix, cover, rows, material, sg < 0, False)

    # Each brake reflector backs the matching parking strip. It lights the
    # two edges around that strip while the parking core also intensifies.
    for part, h, material, inner, outer in [
        ("Trace", 0.837, "Ruby trace", 0.301, 0.777),
        ("Guide", 0.806, "Tail blade", 0.351, 0.758),
    ]:
        a, b = (inner, 0.5315) if moving else (0.5458, outer)
        blade(
            "Channel" if part == "Guide" else "Upper channel",
            "Garnet channel",
            a,
            b,
            h,
            0.014,
            0.008,
            0.0025,
            True,
        )
        blade("Return " + part, "Brake array", a, b, h, 0.009, 0.0056, 0.002, True)
        blade(part, material, a + 0.001, b - 0.0003, h, 0.0056, 0.0033, 0.001, True)
    if moving:
        blade("Ice", "Reverse", 0.400, 0.521, 0.784, 0.008, 0.004, 0.002, True)
    else:
        blade("Signal", "Amber " + side, 0.56, 0.756, 0.864, 0.009, 0.0037, 0.002)
    O["Ruby seat" + suffix].data.materials[0] = M["Garnet channel"]
    bpy.data.objects.remove(O["Tail garnet" + suffix], do_unlink=True)
    seal = O["Tail seal" + suffix]
    p = vertices(seal).reshape(-1, 8, 3)
    c = p.mean(1, keepdims=True)
    radius = 0.5 - 0.26 * np.clip((0.021 - abs(abs(c[:, :, :1]) - 0.538)) / 0.015, 0, 1)
    update(seal, (c + radius * (p - c)).reshape(-1, 3))


for side, sg in [("L", 1), ("R", -1)]:
    for moving in [False, True]:
        tail(side, sg, moving)
    obj = O["Reverse cast " + side]
    obj.location.x = 0.46 * sg
    obj.location.z = 0.784
    obj.rotation_euler = (
        Vector((sg * 0.16, 1, -0.48)).to_track_quat("-Z", "Y").to_euler()
    )
    obj.data.spread = 1.8
    obj.data.color = (0.82, 0.92, 1.0)
    obj.data.size = 0.114

bpy.context.view_layer.update()
out.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)

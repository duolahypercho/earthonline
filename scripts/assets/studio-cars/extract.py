"""Evaluate the selected closed Blender master without saving any scene changes."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np

source, cache = map(Path, sys.argv[sys.argv.index("--") + 1 :])
assert bpy.app.version == (5, 3, 0), bpy.app.version
bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
objects = bpy.context.scene.objects
LAGOON = "LAGOON   •   Controls"
root = next(
    (
        o
        for o in objects
        if o.name
        in {
            "Coupe controls",
            "Metro controls",
            "Luxe controls",
            LAGOON,
        }
    ),
    None,
)
doors = ["Door_FL", "Door_FR", "Door_RL", "Door_RR"]
anchors = (
    doors
    + ["Seat_FL", "Seat_FR", "SteeringWheel"]
    + ["Wheel_" + end for end in ("FL", "FR", "RL", "RR")]
)


def set_doors(value):
    if root:
        for name in doors:
            control = "Open " + name[-2:] if root.name == LAGOON else name
            if control in root:
                root[control] = value
        root.update_tag()
    bpy.context.view_layer.update()
    return {
        name: objects[name].matrix_world.copy() for name in anchors if name in objects
    }


if root and root.name == LAGOON:
    # Keep the separate indicator tucked under the upper trim.
    for side in ("L", "R"):
        objects[f"Signal blade {side}"].data.bevel_depth = 0.002

opened = set_doors(1.0)
closed = set_doors(0.0)
if root and root.name == "Metro controls":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import metro_optics

    metro_optics.refit(bpy, export=True)
rig = {}
for name, mat in closed.items():
    entry = {"pivot": list(mat.translation)}
    if name in doors:
        rot = (opened[name] @ mat.inverted()).to_quaternion()
        if rot.w < 0:
            rot.negate()
        entry.update(axis=list(rot.axis), angle=rot.angle)
        if not root:
            entry.update(
                axis=[0.0, 0.0, -1.0 if name.endswith("L") else 1.0], angle=1.15
            )
        assert 0.4 < entry["angle"] < 2.0, (name, entry)
    rig[name] = entry
print("RIG", rig, flush=True)
dg = bpy.context.evaluated_depsgraph_get()
meshes = []
arrays = {}


def array(seq, key, dtype, columns):
    a = np.empty(len(seq) * columns, dtype=dtype)
    seq.foreach_get(key, a)
    return a.reshape(-1, columns)


for ob in sorted(objects, key=lambda o: o.name):
    if (
        ob.type not in {"MESH", "CURVE", "FONT", "SURFACE"}
        or ob.hide_render
        or not ob.visible_camera
    ):
        continue
    parent, group = ob, "Body"
    while parent:
        if parent.name in doors or (
            group == "Body"
            and parent.name.startswith("Wheel_")
            and parent.type == "EMPTY"
        ):
            group = parent.name
        if parent.name in ("SteeringWheel", "Hood", "Trunk"):
            group = parent.name
        if not parent.parent:
            break
        parent = parent.parent
    if root and parent != root:
        continue
    if ob.name.startswith(
        ("Stage", "Reflector •", "Graduated", "Softbox", "Matte screen", "Haze")
    ):
        continue
    # The negative-offset solidify return shares vertices with the exterior.
    # Export the original smooth stamp, so simplification cannot blend its
    # normals with inward-facing triangles or collapse the two layers together.
    stamping = (
        root
        and ob.type == "MESH"
        and len(ob.modifiers) == 1
        and ob.modifiers[0].type == "SOLIDIFY"
        and ob.modifiers[0].offset == -1
    )
    skin = (
        stamping
        and root.name == "Luxe controls"
        and (group != "Hood" or ob.name == "HoodSkin")
        and ob.data.materials.get("VehiclePaint")
    )
    # Lagoon adds a bevel after its rolled return, including on the glazing.
    # Use the original outside surface so inward normals at the seam cannot
    # be averaged into the paint or glass by the game mesh simplifier.
    if root and root.name == LAGOON and ob.type == "MESH":
        skin = (
            ob.modifiers
            and ob.modifiers[0].type == "SOLIDIFY"
            and ob.modifiers[0].offset == -1
        )
    # Export a single optical surface per pane. The inner surface and edge
    # of the solidified glass would blend a second time at a different angle.
    glass = (
        stamping
        and root.name == "Luxe controls"
        and ob.name in ("Windscreen", "RearWindow", "Window_FL", "Window_FR", "Window_RL", "Window_RR")
    )
    surround = (
        stamping
        and root.name == "Luxe controls"
        and ob.name.startswith(("B forward ", "B aft ", "Window rail ", "Reveal"))
        and ob.data.materials.get("VehicleTrimGloss")
    )
    metro_panel = (
        stamping
        and root.name == "Metro controls"
        and any(
            mat and mat.name in {"VehiclePaint", "VehicleGlass", "VehicleGlassTint", "VehicleTrimGloss"}
            for mat in ob.data.materials
        )
    )
    # Retain the exposed undersides of the spoiler, skirts, splitter and
    # valance. Sample their top and bottom normals independently of the rim.
    thick = metro_panel and ob.name.startswith(("Wing blade", "Skirt ", "Splitter", "Valance"))
    thick = thick or surround
    obj = ob if skin or glass or (metro_panel and not thick) else ob.evaluated_get(dg)
    mesh = obj.to_mesh()
    mesh.calc_loop_triangles()
    if len(mesh.loop_triangles):
        transform = np.asarray(obj.matrix_world)
        verts = (
            array(mesh.vertices, "co", "f", 3) @ transform[:3, :3].T + transform[:3, 3]
        )
        normal = array(mesh.vertices, "normal", "f", 3) @ np.linalg.inv(
            transform[:3, :3]
        )
        if thick:
            outer = array(ob.data.vertices, "normal", "f", 3)
            assert len(normal) == 2 * len(outer)
            normal = np.vstack((outer, -outer)) @ np.linalg.inv(transform[:3, :3])
        indices = array(mesh.loop_triangles, "vertices", "i", 3)
        if np.linalg.det(transform[:3, :3]) < 0:
            indices = indices[:, ::-1]
        if thick:
            # A rim joins the opposing sides. Without a split the interpolated
            # normal goes through zero along its centre, creating a jagged edge.
            inside = indices >= len(outer)
            rim = inside.any(axis=1) & ~inside.all(axis=1)
            edge, local = np.unique(indices[rim].ravel(), return_inverse=True)
            a, b, c = verts[indices[rim]].transpose(1, 0, 2)
            rim_normals = np.zeros_like(verts[edge])
            np.add.at(rim_normals, local, np.repeat(np.cross(b - a, c - a), 3, axis=0))
            indices[rim] = len(verts) + local.reshape(-1, 3)
            verts = np.vstack((verts, verts[edge]))
            normal = np.vstack((normal, rim_normals))
        mats = [m.name if m else "" for m in mesh.materials] or [""]
        slots = array(mesh.loop_triangles, "material_index", "i", 1)
        key = str(len(meshes))
        if glass or (skin and root.name == "Luxe controls" and ob.name in ("HoodSkin", "Fender L", "Fender R")):
            # Both the glazing and the front stampings have metric UV charts.
            # A single coordinate per vertex must survive the LOD remap.
            uv = array(mesh.uv_layers.active.data, "uv", "f", 2)
            ids = array(mesh.loops, "vertex_index", "i", 1).ravel()
            chart = np.empty((len(verts), 2), dtype="<f4")
            chart[ids] = uv
            assert np.array_equal(chart[ids], uv)
            chart[:, 1] = 1 - chart[:, 1]
            arrays["uv" + key] = chart
        arrays["v" + key] = np.column_stack((verts, normal)).astype("<f4")
        arrays["t" + key] = np.column_stack((indices, slots)).astype("<i4")
        meshes.append([ob.name, group, mats])
    obj.to_mesh_clear()
np.savez(cache, meta=json.dumps([rig, meshes]), **arrays)

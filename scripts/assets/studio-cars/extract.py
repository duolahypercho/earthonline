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


opened = set_doors(1.0)
closed = set_doors(0.0)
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
    skin = (
        root
        and root.name == "Luxe controls"
        and group != "Hood"
        and ob.type == "MESH"
        and len(ob.modifiers) == 1
        and ob.modifiers[0].type == "SOLIDIFY"
        and ob.modifiers[0].offset == -1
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
    obj = ob if skin else ob.evaluated_get(dg)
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
        indices = array(mesh.loop_triangles, "vertices", "i", 3)
        if np.linalg.det(transform[:3, :3]) < 0:
            indices = indices[:, ::-1]
        mats = [m.name if m else "" for m in mesh.materials] or [""]
        slots = array(mesh.loop_triangles, "material_index", "i", 1)
        key = str(len(meshes))
        arrays["v" + key] = np.column_stack((verts, normal)).astype("<f4")
        arrays["t" + key] = np.column_stack((indices, slots)).astype("<i4")
        meshes.append([ob.name, group, mats])
    obj.to_mesh_clear()
np.savez(cache, meta=json.dumps([rig, meshes]), **arrays)

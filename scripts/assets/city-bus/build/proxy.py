"""A plain block model straight from layout.json and skin.py. It proves the shared surface against the photos.
Reference only: never ship it, never copy it into a part."""
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import skin  # noqa: E402
import stage  # noqa: E402

L = skin.L
stage.new()
col = bpy.data.collections.new("proxy")
bpy.context.scene.collection.children.link(col)


def add(name, verts, faces, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], faces)
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    col.objects.link(o)
    return o


zs = np.concatenate([np.linspace(.285, 2.40, 40), np.linspace(2.42, 2.83, 12)])
rings = [np.column_stack([p, np.full(len(p), z)]) for z in zs for p in [skin.plan(z)]]
n = len(rings[0])
v = np.vstack(rings)
f = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(zs) - 1) for j in range(n)]
body = add("body", v, f, mats.paint())
# roof
ys, xs = np.linspace(-5.75, 6.0, 60), np.linspace(-1.298, 1.298, 25)
rv, rf = [], []
for y in ys:
    for x in xs:
        rv.append((x, max(y, float(skin.front_y(x, min(2.99, float(skin.roof_z(x, y))))) if y < -5.4 else y), float(skin.roof_z(x, y))))
m = len(xs)
rf = [(i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j) for i in range(len(ys) - 1) for j in range(m - 1)]
add("roof", rv, rf, mats.paint())


def box(name, x, y, z, mat):
    (a, b), (c, d), (e, g) = x, y, z
    add(name, [(a, c, e), (b, c, e), (b, d, e), (a, d, e), (a, c, g), (b, c, g), (b, d, g), (a, d, g)],
        [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat)


glass, black, alu = mats.get("VehicleTrimGloss"), mats.get("VehicleTrimBlack"), mats.get("VehicleBrushed")
box("fairing", (-1.2, 1.2), (-3.9, 5.65), (2.84, 3.24), mats.paint())
for side, s in (("curb", -1), ("street", 1)):
    for w in L["windows"][side]:
        a, b, zz = w["y"][0], w["y"][1], w["z"]
        q = [(a, zz[0]), (b, zz[0]), (b, zz[1]), (a, zz[1])] if "slant_from_z" not in w else [(a, zz[0]), (w["slant_bottom_y"], zz[0]), (b, w["slant_from_z"]), (b, zz[1]), (a, zz[1])]
        add("frame " + w["id"], [(s * 1.300, *p) for p in q], [tuple(range(len(q)))], alu)
        c = np.mean(q, 0)
        g = [tuple(np.add(c, np.subtract(p, c) * .93)) for p in q]
        add("glass " + w["id"], [(s * 1.302, *p) for p in g], [tuple(range(len(g)))], glass)
for d in L["doors"].values():
    box("door", (-1.303, -1.25), d["opening_y"], d["z"], black)
g = L["side_details"]["engine_grille_street"]
box("grille", (1.25, 1.303), g["y"], g["z"], black)
box("front bumper", (-1.29, 1.29), (-6.245, -5.89), L["front"]["bumper_z"], black)
box("rear bumper", (-1.29, 1.29), (5.905, 6.245), L["rear"]["bumper_z"], black)
# windshield and sign glass on the skin
F = L["front"]
gv, k = [], 0
Z, X = np.linspace(1.30, 2.75, 20), np.linspace(-1.24, 1.24, 41)
for z in Z:
    for x in X:
        gv.append((x, float(skin.front_y(x, z)) - .004, z))
add("windshield", gv, [(i * 41 + j, i * 41 + j + 1, (i + 1) * 41 + j + 1, (i + 1) * 41 + j) for i in range(19) for j in range(40)], glass)
for y in (L["axles"]["front_y"], L["axles"]["rear_y"]):
    for s in (-1, 1):
        bpy.ops.mesh.primitive_cylinder_add(radius=.499, depth=.3, location=(s * 1.10, y, .485), rotation=(0, np.pi / 2, 0), vertices=48)
        o = bpy.context.object
        o.data.materials.append(mats.get("VehicleTyre"))
        bpy.ops.mesh.primitive_cylinder_add(radius=.29, depth=.02, location=(s * 1.25, y, .485), rotation=(0, np.pi / 2, 0), vertices=48)
        bpy.context.object.data.materials.append(mats.get("VehicleAlloy"))
for sx in (-1, 1):
    for name, z in L["rear"]["lamps"]["z"].items():
        bpy.ops.mesh.primitive_cylinder_add(radius=.085, depth=.02, location=(sx * 1.12, 6.075, z), rotation=(np.pi / 2, 0, 0))
        bpy.context.object.data.materials.append(mats.get("VehicleIndicator" if "amber" in name else "VehicleTaillamp" if "red" in name else "VehicleReverse"))
    bpy.ops.mesh.primitive_cube_add(size=.12, location=(sx * 1.0, float(skin.front_y(1.0, .9)), .9))
    bpy.context.object.data.materials.append(mats.get("VehicleHeadlamp"))
out = ROOT / "renders/proxy"
for p in (sys.argv[sys.argv.index("--") + 1:] or "ABCDE"):
    stage.photo(p, out / f"{p}.png", samples=16)

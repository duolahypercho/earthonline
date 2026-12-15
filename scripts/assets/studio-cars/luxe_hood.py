"""Blender 5.3: open Studio 07, run -P luxe_hood.py -- <Studio 08 master>."""

import sys
from pathlib import Path

import bpy
import numpy as np

dest = Path(sys.argv[-1]).resolve()
assert dest.suffix == ".blend" and dest != Path(bpy.data.filepath).resolve()
objects = bpy.data.objects
root = objects["Luxe controls"]
assert not root["Hood"]
bpy.context.view_layer.update()


def points(name, columns):
    ob = objects[name]
    return np.array([ob.matrix_world @ v.co for v in ob.data.vertices],
                    dtype=float).reshape(-1, columns, 3)


def write(name, grid, paint=False):
    ob = objects[name]
    if ob.data.users > 1:
        ob.data = ob.data.copy()
    mesh = ob.data
    world = grid.reshape(-1, 3)
    m = np.asarray(ob.matrix_world)
    local = (world - m[:3, 3]) @ np.linalg.inv(m[:3, :3]).T
    mesh.vertices.foreach_set("co", local.astype("f").ravel())
    mesh.update()
    uv = mesh.uv_layers.active or mesh.uv_layers.new(name="UVMap")
    if paint:
        # One metric chart for the three stampings. Split the solidify rim
        # from the outer normals even when the hood is viewed from beneath.
        coords = (world[:, :2] + (1.0, 2.5)) * 0.5
        corners = [loop.vertex_index for loop in mesh.loops]
        uv.data.foreach_set("uv", coords[corners].astype("f").ravel())
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
        counts = np.bincount([loop.edge_index for loop in mesh.loops])
        mesh.edges.foreach_set("use_edge_sharp", counts == 1)
    else:
        # Unroll the ordered strips. Split the wrap face on each tube,
        # reserving a separate pair of islands for the two seal caps.
        rows, cols = grid.shape[:2]
        tube = cols in (8, 16)
        ring = name == "Grille surround"
        for face in mesh.polygons:
            i, j = np.divmod(np.array(face.vertices), cols)
            if len(i) > 4:
                a = 2 * np.pi * j / cols
                u = 0.25 + 0.5 * (i[0] != 0) + 0.08 * np.cos(a)
                v = 0.9 + 0.08 * np.sin(a)
            else:
                if ring and np.ptp(i) > 1:
                    i[i == 0] = rows
                if tube and np.ptp(j) > 1:
                    j[j == 0] = cols
                u = j / (cols if tube else cols - 1)
                v = i / (rows if ring else rows - 1)
                if tube and not ring:
                    v *= 0.8
            for loop, a, b in zip(face.loop_indices, u, v):
                uv.data[loop].uv = (a, b)
    mesh.update()


def smoothstep(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


hood = points("HoodSkin", 155)
old_edge = hood[:, -1].copy()
front, rear = old_edge[[0, -1]]
span = rear[1] - front[1]


def edge(y):
    # A continuous flare with the same two endpoints and no reverse bend.
    t = (rear[1] - y) / span
    return rear[0] + (front[0] - rear[0]) * (0.72 * t + 0.28 * t**6)


def move(y):
    yc = np.clip(y, front[1], rear[1])
    return edge(yc) - np.interp(yc, old_edge[:, 1], old_edge[:, 0])


def basis(x, y):
    # Even across the centre. Fit by metres, independent of the irregular
    # sampling density over the lamps. The soft ridge runs toward the grille.
    u, v = (x / 0.65)**2, (y + 1.6) / 0.68
    return np.stack([u**i * v**j for i in range(5) for j in range(6-i)], axis=-1)


x, y, z = hood.transpose(2, 0, 1)
x += np.sign(x) * move(y) * smoothstep((abs(x) - 0.34) / 0.15)
weight = np.ones_like(x)
weight[[0, -1]] = 4
fit = np.linalg.lstsq((basis(x, y) * weight[..., None]).reshape(x.size, -1),
                     (weight * z).ravel(), rcond=None)[0]
height = basis(x, y) @ fit
ridge = 0.32 + (y + 2.22) * 0.063
height += 0.003 * np.exp(-((abs(x) - ridge) / 0.042)**2)
# Preserve the exact lamp, grille and cowl seats. Fade their small stamping
# details out within the lip, rather than carrying them along the sheet.
lip = np.exp(-((y - y[:1]) / 0.105)**2)
cowl = np.exp(-((y - y[-1:]) / 0.12)**2)
height += lip * (z[:1] - height[:1]) + cowl * (z[-1:] - height[-1:])
z[:] = height
# Give the rolled edge room to swing past the upper grille. Pull the
# trailing flange of its dark gasket forward under the chrome lip.
inset = 0.019 * (1 - smoothstep((abs(x) - 0.375) / 0.11))
y += inset * np.exp(-((y - y[:1]) / 0.28)**2)
z += 0.24 * inset * np.exp(-((y - y[:1]) / 0.28)**2)
write("HoodSkin", hood, True)
trim = points("Grille surround", 16)
tx, ty, tz = trim.transpose(2, 0, 1)
limit = np.interp(tx, x[0], y[0]) - 0.005
# Round the back edge without moving the visible front of the trim.
ty -= 0.014 * np.logaddexp(0, (ty - limit) / 0.014) * smoothstep((tz - 0.68) / 0.062)
write("Grille surround", trim)
seal = points("Hood front seal", 8)
seal[:, :, 1] -= 0.010 * smoothstep((abs(seal[:, :, 0]) - 0.47) / 0.11)
seal[:, :, 2] -= 0.012
write("Hood front seal", seal)


def seam_z(y):
    return np.interp(y, old_edge[:, 1], z[:, -1])


def lift(y):
    return seam_z(y) - np.interp(y, old_edge[:, 1], old_edge[:, 2])


for sign, side in [(1, "L"), (-1, "R")]:
    name = "Fender " + side
    panel = points(name, 63)
    px, py, pz = panel.transpose(2, 0, 1)
    station = py[:, 0]
    # Keep the outboard wing, A pillar and headlamp seat fixed.
    inner = 1 - smoothstep(np.linspace(0, 1, panel.shape[1]))
    gap = 0.0038 + 0.0006 * smoothstep((rear[1] - station) / span)
    gap += (abs(px[0, 0]) - edge(station[0]) - gap[0]) * (
        1 - smoothstep((station - station[0]) / 0.13))
    dx = sign * (edge(station) + gap) - px[:, 0]
    dz = seam_z(station) - 0.00045 - pz[:, 0]
    taper = smoothstep((station - station[0]) / 0.095) * smoothstep(
        (station[-1] - station) / 0.065)
    px += (dx * smoothstep((station[-1] - station) / 0.065))[:, None] * inner
    pz += (taper * dz)[:, None] * inner
    write(name, panel, True)

    # Recess the black seal between the panels. The return and engine bay
    # wall move with their respective stampings, never with the other hinge.
    seal = "Hood shut line" + (".001" if sign < 0 else "")
    tube = points(seal, 8)
    center = tube.mean(axis=1)
    ys = center[:, 1]
    mx = np.interp(ys, station, px[:, 0])
    cx = np.interp(ys, old_edge[:, 1], hood[:, -1, 0]) * sign
    mz = np.interp(ys, station, pz[:, 0])
    target = np.column_stack(((cx + mx) / 2, ys, (seam_z(ys) + mz) / 2 - 0.002))
    write(seal, (tube - center[:, None]) * 0.39 + target[:, None])
    for label, cols in [("Hood hem ", 73), ("Front bay inside ", 71)]:
        part = points(label + side, cols)
        part[:, :, 0] += sign * move(part[:, :, 1])
        part[:, :, 2] += lift(part[:, :, 1])
        if label == "Hood hem ":
            # Tuck the folded nose behind the lamp brow during the first
            # few millimetres of opening, without moving the strut pickups.
            fade = smoothstep((-part[:, :, 1] - 1.84) / 0.2)
            part[:, :, 0] -= sign * (0.003 + 0.013 * fade
                                     + 0.003 * smoothstep((-part[:, :, 1] - 1.6) / 0.25))
            part[:, :, 1] += 0.017 * fade
        write(label + side, part)

bpy.context.view_layer.update()
dest.parent.mkdir(exist_ok=True, parents=True)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True)

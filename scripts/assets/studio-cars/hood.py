"""Fit the four studio hoods. Run on the previous master and save a separate revision."""

from pathlib import Path
import sys
import bpy as b
import numpy as np

O = b.data.objects
key = sys.argv[-2]
spec = {
    "sedanLuxe": ("Luxe controls", 155, 1.20, 0.043, 0.033, 1.0, 0.52, 0.724, 0.90),
    "sedanSport": (None, 145, 1.16, 0.027, 0.025, 0.76, 0.63, 0.819, 1.13),
    "coupe": ("Coupe controls", 137, 1.10, 0.038, 0.022, 0.77, 0.46, 0.64, 0.84),
    "compactHatchSport": (
        "Metro controls",
        155,
        0.99,
        0.031,
        0.023,
        0.80,
        0.55,
        0.752,
        0.92,
    ),
}
rig, cols, start, mid, outer, strength, low, high, limit = spec[key]
root = O[rig] if rig else None
hood = O["HoodSkin" if rig else "Hood"]


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def points(o):
    transform = np.asarray(o.matrix_world)
    v = np.empty(3 * len(o.data.vertices), dtype="f")
    o.data.vertices.foreach_get("co", v)
    return v.reshape(-1, 3) @ transform[:3, :3].T + transform[:3, 3]


skin = points(hood).reshape(-1, cols, 3)
# Fit every longitudinal rail from the original cowl tangent to a higher,
# shallower leading edge. Leave the cross-car ridge pattern in the skin.
x0 = np.abs(skin[0, :, 0])
reach = -skin[:, :, 1]
span = reach[0] - start
u = np.clip((reach - start) / span, 0, 1)
lift = mid + (outer - mid) * smooth((x0 - 0.28) / 0.34)
base = np.array(
    [np.interp(start, r[::-1], z[::-1]) for r, z in zip(reach.T, skin[:, :, 2].T)]
)
drop = base - skin[0, :, 2] - lift
target = base - drop * (0.30 * u + 0.99 * u**2 - 0.29 * u**3)
offset = strength * (target - skin[:, :, 2]) * smooth((reach - start) / 0.32)
# Extend the same field over the seal, grille crown, upper lamp housing
# and adjacent wing. Keep the projector barrels and wheel arches fixed.
stations = np.linspace(start - 0.02, 2.40, 180)
values = np.stack(
    [np.interp(stations, r[::-1], d[::-1]) for r, d in zip(reach.T, offset.T)], axis=1
)
lateral = np.stack(
    [np.interp(stations, r[::-1], x[::-1]) for r, x in zip(reach.T, skin[:, :, 0].T)],
    axis=1,
)
widths = np.linspace(-1.0, 1.0, 401)
grid = np.array([np.interp(widths, x, d) for x, d in zip(lateral, values)])
for _ in range(9):
    grid[:, 1:-1] = 0.25 * grid[:, :-2] + 0.5 * grid[:, 1:-1] + 0.25 * grid[:, 2:]


def displacement(p):
    x, y, z = p.T
    r = -y
    i = np.clip(
        (r - stations[0]) / (stations[1] - stations[0]), 0, len(stations) - 1.001
    )
    j = np.clip((x + 1.0) * 200.0, 0, 399.999)
    a, b = i.astype(int), j.astype(int)
    f, g = i - a, j - b
    dz = (1 - f) * ((1 - g) * grid[a, b] + g * grid[a, b + 1]) + f * (
        (1 - g) * grid[a + 1, b] + g * grid[a + 1, b + 1]
    )
    shoulder = smooth((abs(x) - 0.34) / 0.215)
    if key == "compactHatchSport":
        # Blend out the small rise where the outer shoulders leave the cowl.
        dz -= 0.004 * shoulder * smooth((r - 0.85) / 0.29) * smooth((1.43 - r) / 0.29)
    support = low + 0.13 * shoulder + 0.08 * smooth((1.84 - r) / 0.34)
    cover = (
        high + (0.034 if rig else 0.0) * shoulder + 0.065 * smooth((1.84 - r) / 0.34)
    )
    return (
        dz * smooth((z - support) / (cover - support)) * smooth((limit - abs(x)) / 0.20)
    )


for o in root.children_recursive if root else O:
    if (
        o.type != "MESH"
        or o.constraints
        or o.name.startswith(
            (
                "Wheel",
                "Engine",
                "Projector",
                "Barrel",
                "Emitter",
                "Crown ",
                "Knurl",
                "Dipped",
                "Main ",
                "Bed ",
                "Diffuser ",
                "Guide ",
                "Ball",
                "Hood rod",
                "Hood cylinder",
                "Stage",
                "Softbox",
                "Reflector •",
            )
        )
    ):
        continue
    p = points(o)
    onset = 0.85 if key == "compactHatchSport" else start
    if not len(p) or p[:, 1].min() > -onset or p[:, 2].max() < low:
        continue
    dz = displacement(p)
    if key == "sedanLuxe" and o.name == "Hood liner":
        dz -= 0.012 * smooth((-p[:, 1] - start) / 0.32)
    if abs(dz).max() < 0.000001:
        continue
    p[:, 2] += dz
    mw = np.asarray(o.matrix_world)
    local = (p - mw[:3, 3]) @ np.linalg.inv(mw[:3, :3]).T
    if o.data.users > 1:
        o.data = o.data.copy()
    o.data.vertices.foreach_set("co", local.astype("f").ravel())
    o.data.update()
if key == "sedanLuxe":
    # Move each rod constraint target and its visible socket together. The
    # ball mesh in Studio 04 has an offset origin, so use its world bounds.
    for side, name in [("L", "Ball.001"), ("R", "Ball.003")]:
        socket = O[name]
        anchor = O["Hood ball " + side + ".001"]
        pivot = np.array(anchor.matrix_world.translation)
        pivot[2] += displacement(pivot[None, :])[0] - 0.010
        anchor.matrix_world.translation = pivot
        v = points(socket)
        center = (v.min(0) + v.max(0)) / 2
        socket.matrix_world.translation = np.array(socket.matrix_world.translation) + pivot - center
b.context.view_layer.update()
after = points(hood).reshape(-1, cols, 3)
for col in [0, cols // 6, cols // 2, cols - 1 - cols // 6, cols - 1]:
    for name, arr in [("Before", skin), ("After", after)]:
        r = -arr[:, col, 1]
        zs = arr[:, col, 2]
        slopes = np.diff(zs) / np.diff(r)
        peak = float(np.rad2deg(np.arctan(abs(slopes[r[:-1] > start]).max())))
        print("SLOPE", col, name, round(peak, 2), round(zs[0] * 1000, 1), flush=True)
b.context.preferences.filepaths.save_version = 0
dest = Path(sys.argv[-1]).resolve()
assert dest != Path(b.data.filepath).resolve()
dest.parent.mkdir(parents=True, exist_ok=True)
b.ops.wm.save_as_mainfile(filepath=str(dest), compress=True)

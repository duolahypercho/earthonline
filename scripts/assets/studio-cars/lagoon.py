"""Map Lagoon's optical stack and trim to the shared vehicle materials."""

from itertools import pairwise

import numpy as np
import xatlas

# The upper guide and wraparound filament stay lit with the running lights.
# The individual cells and high mount use the separate brake channel.
MATERIALS = {
    "LED   /   Dipped": "VehicleHeadlamp",
    "LED   /   Main": "VehicleHeadlamp",
    "LED   /   Daylight": "VehicleDRL",
    "Signal L": "VehicleIndicator",
    "Signal R": "VehicleIndicator",
    "Direction L": "VehicleIndicator",
    "Direction R": "VehicleIndicator",
    "Backing light": "VehicleReverse",
    "Light guide | Garnet": "VehicleTaillamp",
    "Flute | Garnet": "VehicleTaillamp",
    "Light guide | Stop": "VehicleTaillamp",
    "Flute | Brake": "VehicleTaillamp",
    "Brake cell": "VehicleBrakeLamp",
    "Brake return face": "VehicleBrakeLamp",
    "Brake emitter": "VehicleBrakeLamp",
    "High mount | Stop": "VehicleBrakeLamp",
    "Hardcoat | Rose clear": "VehicleTaillampLens",
    "Lens | Fresnel comb": "VehicleHeadlampLens",
    "Vacuum aluminised cups": "VehicleLampReflector",
    "Dark nickel baffle": "VehicleMetalDark",
    "Smoked bezel": "VehicleTrimGloss",
    "Deep red acetate": "VehicleGarnet",
    "Burgundy reflector": "VehicleGarnet",
    "Red optical ribs": "VehicleGarnet",
    "EPDM   /   Velvet channel": "VehicleTrimBlack",
    "Cargo   /   Charcoal pile": "VehicleInterior",
}


def fit(rig, fleet):
    """Align the shell and arches to the game chassis in Blender coordinates."""
    nodes = {node["name"]: node for node in fleet["nodes"]}
    front = np.array(rig["Wheel_FL"]["pivot"])
    rear = np.array(rig["Wheel_RL"]["pivot"])
    fx, _, fz = nodes["Wheel_FL"]["translation"]
    rx, _, rz = nodes["Wheel_RL"]["translation"]
    # Fit the mean track. The two axles differ by less than 1 mm after scaling.
    track = (fx + rx) / (front[0] + rear[0])
    wheelbase = (fz - rz) / (rear[1] - front[1])
    scale = np.array([track, wheelbase, 1.0])
    shift = np.array([0.0, -fz - wheelbase * front[1], 0.0])
    return scale, shift


def optics(palette):
    # Leave the red housing passive. A clear cover over the cells needs
    # less tint than the fleet's single-layer lens.
    palette["VehicleGarnet"] = {
        "name": "VehicleGarnet",
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.079, 0.004, 0.006, 1],
            "metallicFactor": 0,
            "roughnessFactor": 0.21,
        },
    }
    for label, rgba in {
        # A saturated tint activates the shared shader's full-lens brake
        # fill. The clear hardcoat lets the separate red guides show through.
        "VehicleTaillampLens": [0.12, 0.099, 0.10, 0.09],
        "VehicleTaillamp": [0.28, 0.009, 0.006, 1],
        "VehicleIndicator": [0.13, 0.056, 0.012, 1],
        "VehicleReverse": [0.19, 0.21, 0.23, 1],
        "VehicleHeadlamp": [0.38, 0.41, 0.45, 1],
    }.items():
        palette[label]["pbrMetallicRoughness"]["baseColorFactor"] = rgba


def front_wing(p, faces):
    """Join the apron to the wheel arch by height on the Lagoon stamp."""
    grid = np.arange(len(p)).reshape(69, 110)
    tri = faces.reshape(-1, 3)
    # Across each end of the arch the first row steps up from the sill
    # to the hub. Connecting equal row numbers creates 130 mm slivers.
    columns = tri % grid.shape[1]
    keep = ~np.isin(columns, [12, 98]).any(axis=1)
    strips = []
    for edge, arch, outer in [(12, 13, 11), (98, 97, 99)]:
        apron = grid[:, edge]
        low = apron[p[apron, 1] < p[arch, 1]]
        a = grid[:, outer]
        b = np.concatenate((low, grid[:, arch]))
        if edge > arch:
            a, b = b, a
        # Advance the lower of the two edges, keeping both boundaries.
        i = j = 0
        while i + 1 < len(a) or j + 1 < len(b):
            left = j + 1 == len(b) or (
                i + 1 < len(a) and p[a[i + 1], 1] < p[b[j + 1], 1]
            )
            strips.append([a[i], b[j], a[i + 1] if left else b[j + 1]])
            i += int(left)
            j += int(not left)
    patch = np.asarray(strips, dtype=np.uint32)
    if p[0, 0] < 0:
        patch = patch[:, ::-1]
    tri = np.vstack((tri[keep], patch))
    a, b, c = p[tri].transpose(1, 0, 2)
    face = np.cross(b - a, c - a)
    normals = np.zeros_like(p)
    for corner in tri.T:
        np.add.at(normals, corner, face)
    ids, local = np.unique(tri, return_inverse=True)
    normals = normals[ids]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return p[ids], normals, local.ravel().astype(np.uint32)


def running_lights(cover, level):
    """Sweep the two guides just behind the curved cover, in vehicle space."""
    # The master has 36 cells across each lamp and 12 up its face.
    grid = cover.reshape(13, 37, 3)
    assert np.all(np.diff(grid[:, :, 1], axis=0) > 0)
    side = np.sign(grid[0, 0, 0])

    def on_cover(u, height):
        i = u.astype(int)
        column = grid[:, i] + (grid[:, i + 1] - grid[:, i]) * (u - i)[None, :, None]
        j = (column[:, :, 1] <= height).sum(0) - 1
        assert np.all((0 <= j) & (j < 12))
        k = np.arange(len(u))
        a, b = column[j, k], column[j + 1, k]
        return a + (b - a) * ((height - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]

    # Each path starts at its inboard tip. Control points are cover column
    # and height in mm. The long guide continues the grille bar at 644.5 mm.
    paths = (
        [
            (0.9, 644.5),
            (17, 648),
            (22, 656),
            (25, 667),
            (28, 678),
            (30, 708),
            (31.7, 773),
        ],
        [
            (17.8, 637),
            (23, 642),
            (26, 644),
            (28.6, 664),
            (31.2, 684),
            (33, 717),
            (34.3, 773),
        ],
    )
    steps = (20, 10, 5)[level]
    t = np.arange(steps)[:, None] / steps
    weights = np.hstack(((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t**2 * (1 - t), t**3))
    for index, controls in enumerate(paths):
        u, h = np.vstack(
            (weights @ controls[:4], weights @ controls[3:], controls[-1])
        ).T
        # Form a constant-width ribbon even where the path turns upwards.
        du, dh = np.gradient(u * 11.0), np.gradient(h)
        length = np.hypot(du, dh)
        width = (4.5, 3.6)[index]
        for material, half, depth in (
            ("VehicleDRL", width, 0.008),
            ("VehicleChrome", width + 1.35, 0.011),
        ):
            if level and material == "VehicleChrome":
                continue
            dx = -half * dh / length / 11
            dy = half * du / length
            a = on_cover(u - dx, (h - dy) * 0.001)
            b = on_cover(u + dx, (h + dy) * 0.001)
            p = np.vstack((a, b))
            p[:, 2] -= depth
            n = side * np.cross(np.gradient(a + b, axis=0), b - a)
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            k = len(a)
            i = np.arange(k - 1)
            tri = np.vstack(
                (
                    np.column_stack((i, i + 1, i + k)),
                    np.column_stack((i + 1, i + k + 1, i + k)),
                )
            )
            if side < 0:
                tri = tri[:, ::-1]
            yield (
                material,
                (p.astype("f"), np.vstack((n, n)).astype("f"), tri.ravel().astype("I")),
            )


def projector(p, level):
    """Fit a clear dome, retaining collar and segmented light source to the barrel."""
    lo, hi = p.min(axis=0), p.max(axis=0)
    center = (lo + hi) / 2
    radius = (hi - lo) / 2
    # Inner and outer apertures follow the narrow rims of the reference.
    aperture = 0.86 if radius[0] > 0.04 else 0.82
    steps = (32, 16, 8)[level]
    angle = np.arange(steps) * (2 * np.pi / steps)
    radial = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(steps)))
    # A cubic superellipse retains the flat shoulders of the projector.
    radial /= np.sum(abs(radial) ** 3, axis=1, keepdims=True) ** (1 / 3)
    gradient = radial * abs(radial)
    radius[1] *= 0.73
    axis = np.array([0, 0, 1])
    i = np.arange(steps)
    j = (i + 1) % steps
    fan = np.column_stack((i, j, np.full(steps, steps)))
    strip = np.vstack(
        (np.column_stack((i, i + steps, j)), np.column_stack((j, i + steps, j + steps)))
    )

    def ring(r, z):
        return center + radius * (r * radial + z * axis)

    def surface(points, normals, faces):
        normals = normals / radius
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        return points.astype("f"), normals.astype("f"), faces.ravel().astype("I")

    lip = ring(aperture, 0.54)
    dome = np.vstack((lip, center + radius * axis))
    normals = np.vstack((gradient * (0.92 / aperture) + axis, axis))
    if level == 2:
        yield "VehicleHeadlamp", surface(dome, normals, fan)
        return
    yield "VehicleHeadlampLens", surface(dome, normals, fan)

    # A horizontal source sits between two concave reflector halves.
    # Leave the existing barrel behind them and keep the lip inside the cover.
    columns = (8, 6)[level]
    x = np.linspace(-1, 1, columns + 1)
    rows = (
        [0.09, 0.16, 0.36, 0.55, 0.7, 0.83, 0.93, 0.99]
        if not level
        else [0.12, 0.4, 0.78, 0.99]
    )
    k = np.arange(columns)
    a = k + columns + 1
    quads = np.vstack(
        (np.column_stack((k, k + 1, a)), np.column_stack((a, k + 1, a + 1)))
    )

    def section(y):
        u = x * (1 - abs(y) ** 3) ** (1 / 3)
        z = 0.06 + 0.25 * u**2 + 0.32 * y**2 * (1 - 0.52 * u**2)
        return center + radius * np.column_stack(
            (aperture * u, np.full_like(u, aperture * y), z)
        )

    for bottom, top in pairwise([-v for v in reversed(rows)] + rows):
        band = np.vstack((section(bottom), section(top)))
        emitter = bottom < 0 < top
        # Separate normals along the flutes keep the horizontal reflections
        # crisp under a moving light while the cup curves across its width.
        n = np.tile(axis.astype(float), (len(band), 1))
        u, y = ((band - center) / (radius * aperture))[:, :2].T
        n[:, 0] = -u * (0.5 - 0.3328 * y**2) / aperture
        n[:, 1] = -0.64 * y * (1 - 0.52 * u**2) / aperture
        if emitter and level == 0:
            # Eight cells per module. The horizontal arrangement is a
            # modeling choice. All cells share the game headlamp channel.
            for col in k:
                ids = [col, col + 1, a[col], a[col] + 1]
                cell = band[ids].copy()
                cell[:, 0] += 0.06 * (cell[:, 0].mean() - cell[:, 0])
                yield (
                    "VehicleHeadlamp",
                    surface(cell, n[ids], np.array([0, 1, 2, 1, 3, 2])),
                )
            continue
        if not emitter:
            n[: columns + 1, 1] += 0.055
            n[columns + 1 :, 1] -= 0.055
        yield (
            "VehicleHeadlamp" if emitter else "VehicleLampReflector",
            surface(band, n, quads),
        )
    profile = [
        (aperture, 0.0, "VehicleTrimGloss"),
        (aperture, 0.54, "VehicleTrimGloss"),
        (0.91, 0.63, "VehicleChrome"),
        (0.95, 0.72, "VehicleChrome"),
        (1.0, 0.59, "VehicleTrimGloss"),
        (1.08, -0.55, None),
    ]
    for (r, z, material), (outer, depth, _) in pairwise(profile):
        normal = (z - depth) * gradient + (outer - r) * axis
        yield (
            material,
            surface(
                np.vstack((ring(r, z), ring(outer, depth))),
                np.vstack((normal, normal)),
                strip,
            ),
        )


def unwrap(streams, batches):
    """Pack one padded UV atlas per detail level, across all moving parts."""
    atlas = xatlas.Atlas()
    inputs = {}
    for key, (p, n, indices, _) in streams.items():
        faces = indices.reshape(-1, 3)
        a, b, c = p[faces].astype("d").transpose(1, 0, 2)
        # Rolled edges and pole caps can collapse during simplification.
        faces = faces[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-11]
        if len(faces):
            # Start each painted panel in its own dominant plane. Without
            # these guides the unwrap cuts islands through the hatch skin.
            hint = None
            if key[1] == "VehiclePaint":
                panels = []
                for points, normals, _ in batches[key]:
                    axis = np.abs(normals.mean(axis=0)).argmax()
                    panels.append(np.delete(points, axis, axis=1))
                hint = np.vstack(panels).astype("f")
            atlas.add_mesh(p, faces.astype("I"), n, hint)
            inputs[key] = p, n, faces
    options = xatlas.PackOptions()
    options.resolution = 4096
    options.padding = 2
    charts = xatlas.ChartOptions()
    charts.use_input_mesh_uvs = True
    atlas.generate(chart_options=charts, pack_options=options)

    result = {}
    tiny = 0
    for i, (key, (p, n, faces)) in enumerate(inputs.items()):
        ids, tri, uv = atlas[i]
        assert np.array_equal(ids[tri], faces)
        # Snap to the game's unorm16 grid. Reserve four 8-pixel rows at the
        # top for slivers that flatten to a line at that precision.
        q = np.rint(uv * [65407, 64895] + 64).astype(np.int64)
        a, b, c = q[tri].transpose(1, 0, 2)
        flat = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) == (b[:, 1] - a[:, 1]) * (
            c[:, 0] - a[:, 0]
        )
        if flat.any():
            slots = np.arange(tiny, tiny + flat.sum())
            tiny += len(slots)
            # Each sliver gets a separate island with a two-pixel gutter.
            cells = np.column_stack((slots % 512, slots // 512))
            corners = cells[:, None] * 128 + [[32, 32], [96, 32], [32, 96]]
            corners[:, :, 1] += 65024
            ids = np.concatenate((ids, ids[tri[flat]].ravel()))
            tri[flat] = len(q) + np.arange(len(slots) * 3).reshape(-1, 3)
            q = np.vstack((q, corners.reshape(-1, 2)))
        assert q.min() >= 0 and q.max() <= 65535
        dtype = "<u2" if len(ids) < 65536 else "<u4"
        result[key] = (
            p[ids],
            n[ids],
            tri.ravel().astype(dtype),
            (q / 65535).astype("<f4"),
        )
    return result

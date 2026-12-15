"""Map Lagoon's optical stack and trim to the shared vehicle materials."""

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
        "VehicleHeadlamp": [0.035, 0.048, 0.065, 1],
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


def projector(p, n, idx):
    """Weld the lathe seam and poles before simplifying the projector domes."""
    pos, inverse = np.unique(p, axis=0, return_inverse=True)
    normals = np.zeros_like(pos)
    np.add.at(normals, inverse, n)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    faces = inverse[idx].reshape(-1, 3)
    keep = (faces != np.roll(faces, 1, axis=1)).all(axis=1)
    return pos, normals, faces[keep].ravel().astype(np.uint32)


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

"""Metro Sport hatch and quarter optics from the Studio 01 Optics sheet.

The close-up governs the internal guides. Preserve the Studio 02 body datums,
hatch split and controls. Dimensions in the lens sections below are metres.
"""

import numpy as np

# Neutral polycarbonate over red mouldings. A second red lens would cause
# the game's cover fill to light up the entire aperture, even over the cells.
FINISH = {
    "VehicleMetroLens": ((0.058, 0.041, 0.043, 0.10), 0.0, 0.064),
    "VehicleRuby": ((0.245, 0.003, 0.006, 1), 0.0, 0.155),
    "VehicleGarnet": ((0.052, 0.0012, 0.002, 1), 0.0, 0.23),
    "VehiclePrism": ((0.24, 0.255, 0.263, 1), 0.93, 0.25),
}


def palette(materials):
    for name, (rgba, metal, rough) in FINISH.items():
        materials[name] = {
            "name": name,
            "alphaMode": "BLEND" if rgba[3] < 1 else "OPAQUE",
            "pbrMetallicRoughness": {
                "baseColorFactor": rgba,
                "metallicFactor": metal,
                "roughnessFactor": rough,
            },
        }
    # The silver bed shows between the diodes. Keep the unlit die dark.
    for name, color in [
        ("VehicleReverse", (0.103, 0.114, 0.125)),
        ("VehicleTaillamp", (0.33, 0.002, 0.003)),
        ("VehicleIndicator", (0.125, 0.028, 0.002)),
    ]:
        materials[name]["pbrMetallicRoughness"]["baseColorFactor"] = [*color, 1]


def _sill(x):
    # Lower return below the three rows of stop cells.
    t = np.clip((x - 0.34) / 0.103, 0, 1)
    return 0.902 - 0.067 * t * t * (3 - 2 * t)


def _tip(v):
    # The inner corner rolls into the brow above the gate centre panel.
    return np.interp(
        v,
        [0, 0.24, 0.34, 0.45, 0.60, 0.77, 1],
        [0.34, 0.318, 0.315, 0.318, 0.335, 0.374, 0.445],
    )


def fit_gate(objects):
    # Recut just the two mating edges. Retain each section's original depth
    # profile below the lamp. The unmodified outer ends meet the quarter lamps.
    obj = objects["TrunkSkin L"]
    verts = obj.data.vertices
    assert len(verts) == 47 * 151
    for col in range(151):
        top = verts[46 * 151 + col].co
        x = abs(top.x)
        if not 0.34 < x < 0.56:
            continue
        delta = float(_sill(x)) - top.z
        section = [verts[row * 151 + col].co for row in range(47)]
        depth, height = np.array(section)[:, 1:].T
        for row, p in enumerate(section):
            p.z += delta * max(0, (row - 20) / 26)
            p.y = float(np.interp(p.z, height, depth))
    obj.data.update()
    centre = objects["Hatch center"]
    for p in centre.data.vertices:
        x, y, z = p.co
        xx = x * float(_tip((z - 0.902) / 0.074)) / 0.313
        p.co = (xx, y - 0.155 * (xx * xx - x * x), z)
    centre.data.update()


def _ease(t):
    x = np.clip(t, 0, 1)
    return x * x * (3 - 2 * x)


def _shut(x, z):
    """The deck cut leans in just below the glass and turns into the lower shut line."""
    weight = _ease((x - 0.365) / 0.186) * _ease((0.82 - x) / 0.186)
    dx = -0.021 * weight * _ease((0.979 - z) / 0.137) * _ease((z - 0.669) / 0.145)
    return dx, -0.155 * dx * (2 * x + dx)


def fit_returns(objects):
    from mathutils import Vector

    for ob in objects:
        if not ob.name.startswith(
            (
                "Corner L",
                "Corner R",
                "Liftgate seal",
                "Gate reveal ",
                "Gate side return ",
                "TrunkSkin L",
            )
        ):
            continue
        pts = np.array([ob.matrix_world @ v.co for v in ob.data.vertices])
        x, _, z = pts.T
        dx, dy = _shut(abs(x), z)
        pts[:, 0] += np.sign(x) * dx
        pts[:, 1] += dy
        inv = ob.matrix_world.inverted()
        for v, p in zip(ob.data.vertices, pts):
            v.co = inv @ Vector(p)
        ob.data.update()


def _section(grid, moving):
    # The cover is the depth datum. Turn the direction of the recess with
    # the quarter instead of pushing every optical element along world Y.
    def sample(u, v, recess=0):
        u, v = np.broadcast_arrays(u, v)
        if moving:
            x0 = 0.34 + 0.244 * u
            x = x0 + (_tip(v) - 0.34) * (1 - u) ** 2
            # Set the pocket wall inside the painted return where the
            # upper taper runs almost parallel to the deck.
            x += (
                0.010
                * _ease((v - 0.58) / 0.32)
                * _ease(u / 0.039)
                * _ease((0.38 - u) / 0.27)
            )
            z = _sill(x0) * (1 - v) + 0.976 * v
            y = np.interp(z, grid[:, 0, 2], grid[:, 0, 1])
            y += 0.155 * (0.313**2 - x**2) - 0.164 * np.maximum(0, 0.902 - z)
            end = np.interp(z, grid[:, -1, 2], grid[:, -1, 1])
            y += _ease((x - 0.46) / 0.124) * (end + 0.155 * (0.584**2 - x**2) - y)
            angle = 0.17 * _ease((0.96 - u) / 0.45) * _ease(u / 0.375)
        else:
            col, row = 74 * u, 18 * v
            i = np.clip(col.astype(int), 0, 73)
            j = np.clip(row.astype(int), 0, 17)
            a, b = (col - i)[..., None], (row - j)[..., None]
            p = (1 - b) * ((1 - a) * grid[j, i] + a * grid[j, i + 1])
            p += b * ((1 - a) * grid[j + 1, i] + a * grid[j + 1, i + 1])
            x, y, z = np.moveaxis(p, -1, 0)
            angle = (0.14 + 0.44 * u + 0.37 * u * u) * _ease(u / 0.21)
        dx, dy = _shut(x, z)
        x = x + dx - np.sin(angle) * recess
        y = y + dy - np.cos(angle) * recess
        return np.stack(np.broadcast_arrays(x, y, z), axis=-1)

    return sample


def assembly(grid, moving, level, *, studio=False):
    """Build a complete half-lamp in its own panel space. Recesses are in metres."""
    sample = _section(grid, moving)
    parts = []

    def patch(label, material, p):
        a = np.arange(p.size // 3).reshape(p.shape[:-1])
        bl, br, tl, tr = (
            a[..., :-1, :-1],
            a[..., :-1, 1:],
            a[..., 1:, :-1],
            a[..., 1:, 1:],
        )
        faces = np.stack((bl, tl, tr, bl, tr, br), -1).reshape(-1, 3)
        parts.append((label, material, p.reshape(-1, 3), faces))

    def band(label, mat, u, lo, hi, d):
        lo, hi, _ = np.broadcast_arrays(lo, hi, u)
        patch(label, mat, sample(u, np.stack((lo, hi)), d))

    def facets(label, mat, u0, u1, v0, v1, depth, relief):
        # Four flat faces per pillow. An offset peak breaks up the reflection
        # under a strip light. Split the faces before the game's normal bake.
        a, b, c, d = np.broadcast_arrays(u0, u1, v0, v1)
        peak = np.arange(a.size).reshape(a.shape)
        x = a + (b - a) * (0.44 + 0.09 * (peak % 2))
        z = c + (d - c) * (0.46 + 0.09 * (peak % 3 == 0))
        corners = sample(np.stack((a, a, b, b), -1), np.stack((c, d, d, c), -1), depth)
        top = sample(x, z, depth - relief)
        tris = np.stack(
            (
                corners,
                np.roll(corners, -1, axis=-2),
                np.broadcast_to(top[..., None, :], corners.shape),
            ),
            axis=-2,
        )
        parts.append(
            (label, mat, tris.reshape(-1, 3), np.arange(tris.size // 3).reshape(-1, 3))
        )

    cols, rows = (52, 26) if studio else ((19, 9), (10, 4), (4, 2))[level]
    u, v = np.linspace(0, 1, cols + 1), np.linspace(0, 1, rows + 1)

    def rim(r, d):
        a = np.r_[u[:-1], np.ones(rows), 1 - u[:-1], np.zeros(rows + 1)]
        b = np.r_[np.zeros(cols), v[:-1], np.ones(cols), 1 - v]
        rail = r + a * (1 - 2 * r)
        if moving and r < 0:
            rail -= 0.0075 * _ease((rail - 0.90) / 0.09)
        h = 1.64 * r + b * (1 - 3.28 * r)
        return sample(rail, h, d)

    if level < 2:
        # Rolled lens, independent gasket and burgundy end walls. Keep the
        # inner edge straight at the split so each unit has a finished cap.
        patch(
            "Seal",
            "VehicleTrimBlack",
            np.stack((rim(-0.005, 0.006), rim(0.008, 0.0006))),
        )
        patch(
            "Weld rim", "VehicleRuby", np.stack((rim(0.008, 0.0006), rim(0.021, 0.003)))
        )
        patch(
            "Return", "VehicleGarnet", np.stack((rim(0.021, 0.003), rim(0.034, 0.026)))
        )
        x, z = np.meshgrid(0.008 + 0.984 * u, 0.01312 + 0.97376 * v)
        crown = (
            0.0006 - 0.0045 * np.sin(np.pi * u)[None, :] * np.sin(np.pi * v)[:, None]
        )
        patch("Shield", "VehicleMetroLens", sample(x, z, crown))
    inset = 0.034 if level < 2 else -0.02
    count = (24, 12) if studio else ((12, 6), (6, 3), (4, 2))[level]
    zz = np.linspace(1.64 * inset, 1 - 1.64 * inset, count[1])
    if moving and level == 2:
        zz = [inset, 0.34, 1 - inset]
    patch(
        "Well",
        "VehicleGarnet",
        sample(
            *np.meshgrid(np.linspace(inset, 1 - inset, count[0]), zz),
            0.026 if level < 2 else 0.014,
        ),
    )

    # An unpowered ruby prism above the running guide continues onto
    # the quarter. It catches a thin metallic highlight along its top.
    if level < 2:
        x = np.linspace(0.063 if moving else 0.043, 0.961, cols)
        if moving:
            low = _sill(0.34 + 0.244 * x)
            mid = (0.943 + 0.002 * x - low) / (0.976 - low)
            hw = 0.006 / (0.976 - low)
        else:
            mid = 0.776 + 0.035 * x
            hw = 0.044
        band("Brow", "VehicleRuby", x, mid - hw, mid + hw, 0.012)
        if not level:
            band("Foil", "VehiclePrism", x, mid + hw, mid + hw + 0.009, 0.010)
        if studio:
            k = np.linspace(x[0], x[-1], 96)
            centre = np.interp(k, x, mid)
            h = np.interp(k, x, np.broadcast_to(hw, x.shape))
            facets(
                "Brow prisms",
                "VehicleRuby",
                k[:-1],
                k[1:],
                (centre - h)[:-1],
                (centre + h)[:-1],
                0.011,
                0.0011,
            )

    # A shared tangent at the closed seam connects two finished flat guides.
    if moving:
        x = np.array(
            [
                0.139,
                0.158,
                0.19,
                0.25,
                0.32,
                0.4,
                0.51,
                0.60,
                0.66,
                0.70,
                0.74,
                0.78,
                0.82,
                0.86,
                0.91,
                0.966,
            ]
        )
        if level == 1:
            x = x[[0, 2, 4, 6, 8, 10, 12, 15]]
        if level == 2:
            x = x[[0, 3, 7, 11, 15]]
        low = _sill(0.34 + 0.244 * x)
        h = 0.976 - low
        # A shallow slope at the inboard tip, then a radiused descent.
        z = (
            0.920
            - 0.001 * x
            - 0.116 * np.maximum(0, x - 0.62) ** 2
            + 0.057 * np.maximum(0, x - 0.80) ** 2
        )
        z -= 0.059 * np.maximum(0, x - 0.71)
        mid = (z - low) / h
        half = (
            np.interp(x, [0.139, 0.17, 0.8, 0.966], [0.003, 0.0061, 0.0065, 0.007]) / h
        )
        path = np.stack((x, mid), -1)
        width = np.stack((np.zeros_like(x), half), -1)
        label = "Gate guide"
    else:
        path = np.array(
            [
                [0.033, 0.359],
                [0.07, 0.314],
                [0.11, 0.273],
                [0.155, 0.236],
                [0.2, 0.212],
                [0.25, 0.202],
                [0.32, 0.202],
                [0.39, 0.205],
                [0.468, 0.216],
                [0.505, 0.226],
                [0.54, 0.244],
                [0.568, 0.274],
                [0.591, 0.318],
                [0.612, 0.384],
                [0.63, 0.46],
                [0.649, 0.551],
                [0.664, 0.609],
                [0.679, 0.64],
            ]
        )
        if level == 1:
            path = path[[0, 2, 4, 6, 8, 10, 12, 14, 16, 17]]
        elif level == 2:
            path = path[[0, 4, 8, 12, 17]]
        metric = np.array([0.346, 0.137])
        dx, dz = np.gradient(path * metric, axis=0).T
        width = np.stack((-dz, dx), -1) / np.hypot(dx, dz)[:, None] / metric * 0.0071
        label = "Corner guide"

    def ribbon(name, mat, offset, depth):
        coord = path + np.asarray(offset)[:, None, None] * width
        if not moving:
            coord[:, 0, 0] = 0.043 if name in ("Recess", "Cradle") else 0.029
        patch(
            name,
            mat,
            sample(*np.moveaxis(coord, -1, 0), np.asarray(depth).reshape(-1, 1)),
        )

    if level < 2:
        ribbon("Recess", "VehicleTrimGloss", [-1.53, 1.53], [0.018, 0.018])
        ribbon("Cradle", "VehicleRuby", [-1.32, 1.32], [0.015, 0.015])
    ribbon(
        label,
        "VehicleTaillamp",
        [-1, 1],
        [0.009, 0.009] if not level else [0.005, 0.005],
    )
    if studio:
        for side in (-1, 1):
            ribbon(
                "Filament " + str(side),
                "Guide filament",
                np.array([-0.064, 0.064]) + 0.82 * side,
                [0.007, 0.007],
            )
        # Rows of shallow lenses sit just ahead of the continuous luminous face.
        k = np.linspace(0, len(path) - 1, 110)

        def dense(field):
            return np.stack(
                [np.interp(k, np.arange(len(path)), values) for values in field.T], -1
            )

        guide, w = dense(path), dense(width)
        coord = guide + np.array([-0.72, 0, 0.72])[:, None, None] * w
        patch(
            "Guide diffuser",
            "Fluted clear",
            sample(
                *np.moveaxis(coord, -1, 0), 0.006 + 0.00036 * (np.arange(len(k)) % 2)
            ),
        )
    if moving and level == 0:
        # Three rows of separated cups share an aperture with the reversing
        # flutes. As the guide turns down, shorten the outermost pockets.
        def row_height(x, r):
            low = _sill(0.34 + 0.244 * x)
            h = 0.8625 + 0.01235 * r - (0.006 + 0.0006 * r) * _ease((x - 0.52) / 0.412)
            return (h - low) / (0.976 - low)

        x = np.linspace(0.362, 0.952, 45 if studio else 12)
        bottom = row_height(x, 0) - 0.068
        top = row_height(x, 2) + 0.04
        band("Cell surround", "VehicleTrimGloss", x, bottom - 0.015, top + 0.016, 0.022)
        band("Nickel bed", "VehiclePrism", x, bottom, top, 0.020)
        for r in range(3):
            a = np.linspace(0.413 - 0.029 * r, 0.91, 15)
            b = a + 0.029
            mid = row_height((a + b) / 2, r)
            half = np.full_like(a, 0.0215)
            suffix = " " + str(r + 1)
            if studio:
                # Inset red wells with a small bright die beneath each optic.
                outside = np.stack(
                    (a - 0.0025, a - 0.0025, b + 0.0025, b + 0.0025, a - 0.0025), axis=1
                )
                z = mid[:, None] + (half[:, None] + 0.003) * np.array(
                    [-1, 1, 1, -1, -1]
                )
                cx = (a + b)[:, None] * 0.5
                mouth = sample(outside, z, 0.0108)
                base = sample(
                    cx + 0.65 * (outside - cx),
                    mid[:, None] + 0.63 * (z - mid[:, None]),
                    0.0178,
                )
                patch("Cup" + suffix, "VehicleRuby", np.stack((mouth, base), axis=1))
                facets(
                    "Stop row" + suffix,
                    "VehicleBrakeLamp",
                    a + 0.0035,
                    b - 0.0035,
                    mid - half * 0.7,
                    mid + half * 0.7,
                    0.0169,
                    0.0017,
                )
                facets(
                    "Pillow" + suffix,
                    "Fluted clear",
                    a,
                    b,
                    mid - half,
                    mid + half,
                    0.0095,
                    0.0015,
                )
                ribs = row_height(x, r)
                band(
                    "Separator" + suffix,
                    "VehicleGarnet",
                    x,
                    ribs + 0.024,
                    ribs + 0.033,
                    0.010,
                )
            else:
                facets(
                    "Stop row" + suffix,
                    "VehicleBrakeLamp",
                    a,
                    b,
                    mid - half,
                    mid + half,
                    0.014,
                    0.0019,
                )
            slot = row_height(x, r) - 0.024
            band(
                "Reverse flute" + suffix,
                "VehicleReverse",
                x,
                slot - 0.029,
                slot - 0.006,
                0.014,
            )
            if studio:
                facets(
                    "Reverse optic" + suffix,
                    "Fluted clear",
                    x[:-1],
                    x[1:],
                    slot[:-1] - 0.026,
                    slot[:-1] - 0.007,
                    0.009,
                    0.0013,
                )
    elif moving:
        x = np.linspace(0.36, 0.935, 5 if level == 1 else 3)
        fall = 0.076 * _ease((x - 0.70) / 0.225)
        band("Stop", "VehicleBrakeLamp", x, 0.228 - fall, 0.383 - fall, 0.008)
        band(
            "Reverse",
            "VehicleReverse",
            x,
            0.135 - 0.36 * fall,
            0.196 - 0.36 * fall,
            0.008,
        )
    elif level == 0:
        # The tip turns up the quarter. The indicator and reflex facets
        # follow the inside and outside of this curve respectively.
        for r in range(3):
            a = np.linspace(0.203 - 0.035 * r, 0.495 + 0.014 * r, 14)
            b = a + 0.021
            z = (
                0.315
                + 0.071 * r
                + 0.48 * np.maximum(0.23 - a, 0)
                + 0.77 * np.maximum(a - 0.462, 0)
            )
            if studio:
                facets(
                    "Signal cup " + str(r),
                    "VehicleRuby",
                    a - 0.002,
                    b + 0.002,
                    z - 0.003,
                    z + 0.044,
                    0.016,
                    0.001,
                )
                facets(
                    "Signal optic " + str(r),
                    "Fluted clear",
                    a,
                    b,
                    z,
                    z + 0.041,
                    0.008,
                    0.0017,
                )
            facets(
                "Indicator row " + str(r + 1),
                "VehicleIndicator",
                a,
                b,
                z,
                z + 0.041,
                0.014,
                0.002,
            )
        a = np.linspace(0.255, 0.854, 48 if studio else 26)
        lo = 0.079 + 0.021 * (a - 0.3)
        hi = 0.112 + 0.555 * _ease((a - 0.60) / 0.233)
        band("Reflex bed", "VehicleRuby", a, lo, hi, 0.023)
        if studio:
            for r in range(6):
                z0 = lo + (hi - lo) * r / 6
                z1 = lo + (hi - lo) * (r + 0.96) / 6
                facets(
                    "Reflex " + str(r),
                    "VehicleRuby",
                    a[:-1],
                    a[1:] - 0.0006,
                    z0[:-1],
                    z1[:-1],
                    0.014,
                    0.002,
                )
        else:
            facets(
                "Reflex", "VehicleRuby", a[:-1], a[1:], lo[:-1], hi[:-1], 0.014, 0.002
            )
    else:
        band("Indicator", "VehicleIndicator", [0.212, 0.4, 0.524], 0.322, 0.485, 0.008)
    return parts


def _clear(m, name, tint, roughness):
    # One optical interface per shield. No emission and no back-face tint
    # accumulation through a closed solid. The red belongs to the reflector.
    m.name = name
    m.use_nodes = True
    tree = m.node_tree
    tree.nodes.clear()

    def make(kind, x, y):
        node = tree.nodes.new("ShaderNode" + kind)
        node.location = (x, y)
        return node

    out = make("OutputMaterial", 360, 40)
    mix = make("MixShader", 115, 40)
    fresnel = make("Fresnel", -185, 215)
    fresnel.inputs["IOR"].default_value = 1.55
    tr = make("BsdfTransparent", -185, 45)
    tr.inputs["Color"].default_value = (*tint, 1)
    spec = make("BsdfAnisotropic", -185, -120)
    spec.inputs["Color"].default_value = (0.94, 0.96, 0.98, 1)
    spec.inputs["Roughness"].default_value = roughness
    for i, node in enumerate((fresnel, tr, spec)):
        tree.links.new(node.outputs[0], mix.inputs[i])
    tree.links.new(mix.outputs[0], out.inputs[0])


def refit(bpy, export=False):
    """Apply to the loaded, closed Studio 02 master. Keep every body control."""
    scene = bpy.context.scene
    objects = scene.objects
    root = objects["Metro controls"]
    assert root["Trunk"] == 0 and "Metro optic 0 Shield moving R" not in objects
    fit_gate(objects)
    fit_returns(objects)
    grids = {}
    for kind in ("moving", "fixed"):
        for side in "LR":
            obj = objects[f"Tail {kind} {side}"]
            grid = np.array([obj.matrix_world @ p.co for p in obj.data.vertices])
            grid[:, 0] = abs(grid[:, 0])
            grids[kind, side] = grid.reshape(19, 75, 3)
    old = (
        "Tail ",
        "Trace moving ",
        "Trace fixed ",
        "Signal fixed ",
        "Ice moving ",
        "Channel fixed ",
        "Channel moving ",
        "Guide fixed ",
        "Guide moving ",
        "Ruby seat ",
        "Stop cell ",
        "Reflector pocket",
    )
    for ob in list(objects):
        if ob.type == "MESH" and ob.name.startswith(old):
            bpy.data.objects.remove(ob, do_unlink=True)
    # The original root drives the high centre stop and the two amber channels.
    mats = bpy.data.materials
    for name, (color, metal, rough) in FINISH.items():
        if name == "VehicleMetroLens":
            _clear(mats.new(name), name, (0.989, 0.934, 0.941), rough)
            continue
        m = mats.new(name)
        m.diffuse_color = color
        m.use_nodes = True
        bs = m.node_tree.nodes["Principled BSDF"]
        for socket, value in [
            ("Base Color", color),
            ("Metallic", metal),
            ("Roughness", rough),
            ("Alpha", color[3]),
        ]:
            bs.inputs[socket].default_value = value

    collection = bpy.data.collections["23 • Lighting"]
    if not export:
        _clear(mats.new("Fluted clear"), "Fluted clear", (0.96, 0.96, 0.95), 0.145)
        for name, expr in [
            ("Tail blade", "max(v0*.91,v1*1.92)"),
            ("Brake array", "v0*5.4"),
        ]:
            tree = mats[name].node_tree
            tree.animation_data.drivers[0].driver.expression = expr
        for side in "LR":
            # The outer guide shares the flashing amber bank in the optical study.
            # Follow its existing driver, including the original hazard cadence.
            guide = mats["Tail blade"].copy()
            guide.name = "Corner switchback " + side
            bs = guide.node_tree.nodes["Principled BSDF"]
            amber = mats["Amber " + side]
            for socket, channel, expression in [
                ("Emission Color", 1, "0.26 if flash else 0.006"),
                ("Emission Strength", -1, "max(flash,tail*.95,brake*2.48)"),
            ]:
                driver = bs.inputs[socket].driver_add("default_value", channel).driver
                while driver.variables:
                    driver.variables.remove(driver.variables[0])
                for key in ("flash", "tail", "brake"):
                    v = driver.variables.new()
                    v.type = "SINGLE_PROP"
                    v.name = key
                    target = v.targets[0]
                    if key == "flash":
                        target.id_type = "MATERIAL"
                        target.id = amber
                        target.data_path = "node_tree." + amber.node_tree.nodes[
                            "Principled BSDF"
                        ].inputs["Emission Strength"].path_from_id("default_value")
                    else:
                        target.id = root
                        target.data_path = '["' + key.title() + '"]'
                driver.expression = expression
        for source in ["Tail blade", "Corner switchback L", "Corner switchback R"]:
            filament = mats[source].copy()
            filament.name = "Edge " + source
            for fc in filament.node_tree.animation_data.drivers:
                if "Emission Strength" in fc.data_path or fc.data_path.endswith(
                    "inputs[31].default_value"
                ):
                    fc.driver.expression = "1.45*(" + fc.driver.expression + ")"
    for (kind, side), grid in grids.items():
        moving = kind == "moving"
        parent = objects["Trunk"] if moving else root
        for level in range(3 if export else 1):
            for label, role, xyz, faces in assembly(
                grid, moving, level, studio=not export
            ):
                name = f"Metro optic {level} {label} {kind} {side}"
                if side == "R":
                    xyz[:, 0] *= -1
                    faces = faces[:, ::-1]
                mesh = bpy.data.meshes.new(name)
                mesh.from_pydata(xyz.tolist(), [], faces.tolist())
                mesh.update()
                if not label.startswith(
                    (
                        "Pillow",
                        "Reflex ",
                        "Stop row",
                        "Indicator row",
                        "Brow prisms",
                        "Signal ",
                        "Reverse optic",
                    )
                ):
                    mesh.polygons.foreach_set(
                        "use_smooth", np.ones(len(faces), dtype=bool)
                    )
                obj = bpy.data.objects.new(name, mesh)
                collection.objects.link(obj)
                obj.parent = parent
                obj.matrix_parent_inverse = parent.matrix_world.inverted()
                mat = {
                    "VehicleIndicator": "Amber " + side,
                    "VehicleTaillamp": "Tail blade",
                    "VehicleBrakeLamp": "Brake array",
                    "VehicleReverse": "Reverse",
                }.get(role, role)
                if not export and label == "Corner guide":
                    mat = "Corner switchback " + side
                if role == "Guide filament":
                    mat = "Edge " + (
                        "Tail blade" if moving else "Corner switchback " + side
                    )
                mesh.materials.append(mats[mat])
    bpy.context.view_layer.update()

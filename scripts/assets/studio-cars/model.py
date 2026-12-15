"""Convert evaluated studio geometry to the native vehicle coordinate and material contracts."""

import json
from collections import defaultdict

import lagoon
import meshoptimizer as opt
import numpy as np

CAPS = (147000, 22000, 6000)
LIGHTS = {
    "VehicleHeadlamp",
    "VehicleDRL",
    "VehicleTaillamp",
    "VehicleIndicator",
    "VehicleReverse",
    "VehicleBrakeLamp",
}
SHELL = {
    "VehiclePaint",
    "VehicleGlass",
    "VehicleGlassTint",
    "VehicleTyre",
    "VehiclePlate",
    "VehicleHeadlampLens",
    "VehicleTaillampLens",
}
ROLES = {
    "Headlamp": [
        "Dipped",
        "Main",
        "Low",
        "High",
        "Optic • Low emitter",
        "Optic • High emitter",
    ],
    "DRL": ["Opal guide", "Optic • Ribbon", "Front switchback L", "Front switchback R"],
    "Indicator": [
        "Turn L",
        "Turn R",
        "Amber L",
        "Amber R",
        "Optic • Amber",
        "Optic • Orange",
        "Outer signal guide L",
        "Outer signal guide R",
    ],
    "Taillamp": [
        "Tail blade",
        "Ruby trace",
        "Rear dual filament L",
        "Rear dual filament R",
        "Rear inner filament",
        "Rear • light guide",
    ],
    "BrakeLamp": ["High stop", "Brake array", "Stop"],
    "Reverse": ["Reverse"],
    "TaillampLens": [
        "Rear ruby",
        "Ruby",
        "Rear • smoked garnet",
        "Rear • red prism",
        "Rear carmine reflector",
    ],
    "HeadlampLens": [
        "Optic • Cover",
        "Optic • Crystal",
        "Optical clear",
        "Projector crown glass",
        "Lens blue",
    ],
    "LampReflector": [
        "Optic • Silver",
        "Optic • Polished",
        "Projector aluminium",
        "Rear prism silver",
        "Optic • Metal",
    ],
    "Chrome": [
        "Diamond edge",
        "Satin nickel",
        "Polished rim",
        "Optic • Edge",
        "Projector catch ring",
        "Light alloy",
    ],
    "Interior": ["Graphite nappa", "Charcoal pile", "Load space felt"],
    "SeatInsert": ["Chestnut hide", "Saddle insert"],
    "InteriorTrim": ["Open pore walnut", "Flax stitching"],
    "Plate": ["Press plate"],
    "TrimGloss": [
        "Black nickel",
        "Grille enamel",
        "Optic • Black",
        "Iris steel",
        "Optic shadow",
        "Garnet channel",
    ],
}
LOOKUP = {s: "Vehicle" + key for key, names in ROLES.items() for s in names}


def role(name, mat):
    if name.startswith("Rear • LED upper"):
        return "VehicleBrakeLamp"
    if mat.startswith("Vehicle"):
        return mat
    if name.startswith("Rear • Turn and reverse"):
        return "VehicleReverse"
    if " / " in mat:
        if "_Tyre" in name or "_Mold" in name:
            return "VehicleTyre"
        if "_Caliper" in name:
            return "VehicleCaliper"
        if "_Disc" in name:
            return "VehicleBrakeDisc"
        return (
            "VehicleAlloyDark"
            if any(t in mat for t in ("graphite", "barrel", "Recess"))
            else "VehicleAlloy"
        )
    return LOOKUP.get(mat, "VehicleTrimBlack")


def frame(p):
    return np.asarray(p)[..., [0, 2, 1]] * [1.0, 1.0, -1.0]


def parts(key, file, fleet):
    # The Studio 06 coupe was modelled at 2.575 m between axles. Keep each
    # wheel round and map each track to the original game's spinning nodes.
    scale = np.ones(3)
    shift = np.zeros(3)
    if key == "coupe":
        scale = np.array([1.60 / 1.5058, 2.72 / 2.575, 0.345 / 0.3301])
        shift[1] = -1.33 + scale[1] * 1.2725
    data = np.load(file)
    rig, objects = json.loads(str(data["meta"]))
    if key == "compactHatch":
        scale, shift = lagoon.fit(rig, fleet)
    offsets = {}
    wheel_shifts = {}
    for label, entry in rig.items():
        p = np.array(entry["pivot"]) * scale + shift
        if label.startswith("Wheel_") and key == "compactHatch":
            wheel_shifts[label] = p - entry["pivot"]
        if label.startswith("Wheel_") and key == "coupe":
            offsets[label] = np.sign(p[0]) * 0.8 - p[0]
            p[0] += offsets[label]
        entry["pivot"] = frame(p)
        if "axis" in entry:
            axis = frame(entry["axis"])
            entry["axis"] = (axis / np.linalg.norm(axis)).tolist()
    out = []
    for i, (name, parent, mats) in enumerate(objects):
        if (
            name.startswith(
                (
                    "Engine",
                    "Underhood",
                    "Bonnet lining",
                    "Hood liner",
                    "Boot liner",
                    "Bay ",
                    "Wheel well bolt",
                )
            )
            or "_Mold" in name
        ):
            continue
        v = data["v" + str(i)]
        t = data["t" + str(i)]
        if parent[:8] in wheel_shifts:
            # Translate whole wheel assemblies so the tyres stay round.
            xyz = v[:, :3] + wheel_shifts[parent[:8]]
            norm = v[:, 3:].astype("d")
        else:
            xyz = v[:, :3] * scale + shift
            if parent.startswith("Wheel_"):
                xyz[:, 0] += offsets.get(parent[:8], 0.0)
            norm = v[:, 3:] / scale
        assert abs(xyz).max() < 2.65 and xyz[:, 2].min() > -0.02, name
        norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1e-10)
        pos = frame(xyz).astype("f")
        normal = frame(norm).astype("f")
        group = np.full(len(t), parent, dtype=object)
        if name.startswith(("SteeringWheel_Rim", "SteeringWheel_Hub")):
            group[:] = "SteeringWheel_Rim"
        # Garnet uses continuous quarter skins and window strips. Partition
        # the actual faces at the existing sill, front reveal and B-pillar.
        if key == "sedanSport" and name.startswith(
            ("Body • sill", "Door •", "Window •", "Belt", "Glass •", "Side •")
        ):
            x, y, z = xyz[t[:, :3]].mean(1).T
            side = (abs(x) > 0.63) & (z > 0.245) & (y > -0.88) & (y < 0.212)
            for sign, end in [(1, "FL"), (-1, "FR")]:
                group[side & (x * sign > 0)] = "Door_" + end
        for part in sorted(set(group)):
            for slot in np.unique(t[:, 3]):
                tris = t[(group == part) & (t[:, 3] == slot), :3]
                if not len(tris):
                    continue
                material = role(name, mats[slot])
                if key == "compactHatch" and not mats[slot].startswith("Vehicle"):
                    material = lagoon.MATERIALS.get(mats[slot])
                    if not material:
                        # Small service items inside the closed engine bay.
                        assert mats[slot] in {
                            "Cap",
                            "Marking",
                            "Reservoir shell",
                            "Light   /   Garnet acrylic",
                        }
                        continue
                node = part
                if material == "VehiclePlate":
                    node = "PlateRear" if xyz[:, 1].mean() > 0 else "PlateFront"
                if part == "Door_FL" and name.startswith(
                    ("Handle_FL", "Door • body colour pull", "Handle L", "Handle FL")
                ):
                    node = "Handle_FL"
                vertices, flat = np.unique(tris.ravel(), return_inverse=True)
                p = np.ascontiguousarray(pos[vertices])
                faces = flat.astype(np.uint32)
                span = np.ptp(p, axis=0)
                size = float(np.linalg.norm(span))
                if size < 0.004:
                    continue
                normals = normal[vertices]
                if key == "compactHatch" and material == "VehicleHeadlamp":
                    p, normals, faces = lagoon.projector(p, normals, faces)
                if key == "compactHatch" and name in ("Front wing L", "Front wing R"):
                    p, normals, faces = lagoon.front_wing(p, faces)
                out.append((node, material, name, p, normals, faces, size))
    return rig, out


def distant_wheels(rig, key, batches):
    """A continuous tyre, lip, dark barrel and spaced spokes at low screen coverage."""
    sides = 16
    angles = np.arange(sides) * 2 * np.pi / sides
    radial = np.column_stack((np.zeros(sides), np.cos(angles), np.sin(angles)))
    spokes = {
        "sedanLuxe": 10,
        "sedanSport": 8,
        "coupe": 5,
        "compactHatchSport": 5,
        "compactHatch": 5,
    }[key]
    for end in ("FL", "FR", "RL", "RR"):
        name = "Wheel_" + end
        center = rig[name]["pivot"]
        radius = center[1]
        side = np.sign(center[0])
        axis = np.array([side, 0.0, 0.0])
        width = radius * 0.35

        def add(mat, points, normals, faces, *, side=side, name=name, center=center):
            idx = np.asarray(faces).reshape(-1, 3)
            if side < 0:
                idx = idx[:, ::-1]
            batches[name + "_Spin", mat].append((center + points, normals, idx.ravel()))

        ring = []
        for i in range(sides):
            j = (i + 1) % sides
            ring.extend([(i, j, i + sides), (j, j + sides, i + sides)])

        def band(mat, a, b, na, nb, *, ring=ring):
            add(mat, np.vstack((a, b)), np.vstack((na, nb)), ring)

        tread = radial * radius
        face = np.tile(axis, (sides, 1))
        band("VehicleTyre", tread - width * axis, tread + width * axis, radial, radial)
        band(
            "VehicleTyre", tread + width * axis, tread * 0.77 + width * axis, face, face
        )
        band(
            "VehicleAlloy",
            tread * 0.77 + width * axis,
            tread * 0.71 + width * axis,
            face,
            face,
        )
        add(
            "VehicleAlloyDark",
            tread * 0.72 + axis * (width - 0.009),
            face,
            [(0, i, i + 1) for i in range(1, sides - 1)],
        )
        for t in np.arange(spokes) * 2 * np.pi / spokes:
            direction = np.array([0.0, np.cos(t), np.sin(t)])
            edge = np.cross(axis * side, direction)
            pts = np.array(
                [
                    r * direction + w * edge
                    for r, w in [(0.0, -0.08), (0.74, -0.05), (0.74, 0.05), (0.0, 0.08)]
                ]
            )
            add(
                "VehicleAlloy",
                radius * pts + axis * width,
                face[:4],
                [(0, 1, 2), (2, 3, 0)],
            )


def luxe_lamp(name, mat, p, n, level):
    """Sample the original optical rings and rails without collapsing their ends."""
    if name.startswith(
        (
            "Emitter ",
            "Bezel ",
            "Projector ring ",
            "Cup ",
            "Crown ",
            "Reflector ",
            "Focal cup ",
            "Focus rim ",
        )
    ) and name.endswith(("Inner L", "Inner R", "Outer L", "Outer R")):
        # Retain a circular aperture even at the far distance.
        assert len(p) % 96 == 0
        ring = np.arange(0, 96, (3, 6, 12)[level])
        if name.startswith("Crown "):
            # Retain the convex shoulder of the projector lens.
            ids = np.concatenate([ring + 96 * row for row in (0, 2, 4, 7)])
            i = np.arange(3 * len(ring))
            j = (i + 1) % len(ring) + (i // len(ring)) * len(ring)
            k = len(ring)
        else:
            ids = np.r_[ring, ring + len(p) - 96]
            k = len(ring)
            i = np.arange(k)
            j = np.roll(i, -1)
    elif (
        mat in LIGHTS
        and len(p) == 38 * 8
        and name.startswith(("Guide ", "Trace ", "Return ", "Signal ", "Ice "))
    ):
        # The cover follows the quarter panel. Keep both corners of its
        # luminous face at each station, including the diagonal tip.
        stations = np.rint(np.linspace(0, 37, (25, 12, 6)[level])).astype(int)
        ids = np.r_[stations * 8 + 3, stations * 8 + 4]
        k = len(stations)
        i = np.arange(k - 1)
        j = i + 1
    else:
        return None
    tris = np.vstack(
        [np.column_stack([i, j, j + k]), np.column_stack([i, j + k, i + k])]
    )
    a, b, c = p[ids[tris]].transpose(1, 0, 2)
    flip = np.sum(np.cross(b - a, c - a) * n[ids[tris[:, 0]]], axis=1) < 0
    tris[flip] = tris[flip, ::-1]
    return p[ids], n[ids], tris.astype(np.uint32).ravel()


def simplify(meshes, level, budget, rig, key):
    selected = []
    batches = defaultdict(list)
    if level == 2:
        distant_wheels(rig, key, batches)
    count = sum(len(idx) // 3 for batch in batches.values() for _, _, idx in batch)
    for node, mat, name, p, n, idx, size in meshes:
        if level == 2 and node.startswith("Wheel_"):
            continue
        if key == "sedanLuxe":
            if name == "Fuel door":
                # A thin tube reduced by unconstrained edge collapse punctures
                # the right quarter. Keep a continuous loop around the filler.
                if level < 2:
                    assert len(p) == 52 * 8
                    rings = np.arange(0, 52, 1 + level)
                    ids = (8 * rings[:, None] + np.arange(0, 8, 2)).ravel()
                    a = np.arange(len(ids)).reshape(-1, 4)
                    b = np.roll(a, -1, axis=1)
                    c = np.roll(a, -1, axis=0)
                    d = np.roll(b, -1, axis=0)
                    tris = np.stack((a, b, d, a, d, c), axis=-1)
                    pos = p[ids].copy()
                    pos[:, 0] -= (0.0006, 0.0015)[level]
                    batches[node, mat].append((pos, n[ids], tris.ravel()))
                    count += tris.size // 3
                continue
            if node == "Hood" and mat == "VehiclePaint":
                # Retain the validated hood tessellation independently of lamp detail.
                faces = np.empty_like(idx)
                length = opt.simplify(
                    faces,
                    idx,
                    p,
                    target_index_count=3 * (2796, 364, 138)[level],
                    target_error=1.0,
                )
                assert length >= 3
                ids, local = np.unique(faces[:length], return_inverse=True)
                batches[node, mat].append((p[ids], n[ids], local))
                count += length // 3
                continue
            if name.endswith(("Inner L", "Inner R", "Outer L", "Outer R")):
                # A simplified housing can fold across the emitter. The continuous
                # dark lamp well already closes the back of the game assembly.
                if name.startswith(("Barrel ", "Fluted annulus ")):
                    continue
                if level and not name.startswith(("Emitter ", "Bezel ", "Focal cup ")):
                    continue
                if level == 2 and name.startswith("Focal cup "):
                    continue
            optics = luxe_lamp(name, mat, p, n, level)
            if optics is not None:
                batches[node, mat].append(optics)
                count += len(optics[2]) // 3
                continue
        important = (
            mat in LIGHTS
            or mat == "VehiclePlate"
            or node in ("SteeringWheel_Rim", "Handle_FL")
        )
        if not important and size < (0.014, 0.13, 0.34)[level]:
            continue
        if level and name.startswith(
            (
                "Hinge",
                "Gasket",
                "Seal",
                "Stitch",
                "Strut",
                "Harness",
                "Liner",
                "Reflector fin",
                "Vent rib",
                "Buckle",
                "Switch",
                "Bolt",
                "Stud",
                "Trim seam",
                "Door return",
            )
        ):
            continue
        if (
            level == 2
            and mat not in SHELL | LIGHTS
            and not (
                important or size > 0.75 or name.startswith(("Chrome vane", "Grille"))
            )
        ):
            continue
        floor = min(len(idx) // 3, 12 if mat == "VehiclePlate" else (6, 4, 2)[level])
        factor = 2.4 if mat in SHELL else 1.5 if important else 1.0
        if level and name.startswith(("Panel_", "Nose", "Grille surround", "Chin")):
            factor *= 1.75
        if (
            key == "sedanLuxe"
            and level == 2
            and name
            in (
                "Front wing L",
                "Front wing R",
                "Quarter L",
                "Quarter R",
                "Jamb FL",
                "Jamb FR",
            )
        ):
            # Preserve the compound curve from arch crown to shoulder.
            factor *= 1.7
        if key == "compactHatch" and mat == "VehicleHeadlamp":
            floor = (96, 32, 12)[level]
        # Retain the compact hood's roll-off where the crown meets the nose.
        if key == "compactHatch" and name == "HoodSkin" and level == 2:
            floor = 210
        if key == "sedanLuxe" and mat == "VehicleDRL":
            floor = (220, 96, 36)[level]
        weight = factor * min(size, 2.0) ** 0.7 * (len(idx) / 3) ** 0.44
        selected.append((floor, weight, node, mat, p, n, idx))
    free = budget - count - sum(v[0] for v in selected)
    total = sum(v[1] for v in selected)
    for floor, w, node, mat, p, n, idx in selected:
        target = 3 * max(floor, round(free * w / total) + floor)
        faces = idx
        if len(idx) > target:
            buf = np.empty_like(idx)
            length = opt.simplify(
                buf, idx, p, target_index_count=target, target_error=1.0
            )
            if length >= 3:
                faces = buf[:length]
            if len(faces) > max(target * 2, 72) and mat not in SHELL:
                coarse = np.empty_like(idx)
                k = opt.simplify_sloppy(
                    coarse, idx, p, target_index_count=target, target_error=1.0
                )
                if k >= 6:
                    faces = coarse[:k]
                elif (
                    level
                    and mat not in LIGHTS
                    and node not in ("Handle_FL", "SteeringWheel_Rim")
                ):
                    continue
        ids, local = np.unique(faces, return_inverse=True)
        batches[node, mat].append((p[ids], n[ids], local))
        count += len(faces) // 3
    return count, batches


def tiers(meshes, rig, key):
    for level, cap in enumerate(CAPS):
        budget = cap
        for attempt in range(9):
            count, batches = simplify(meshes, level, budget, rig, key)
            if count <= cap:
                break
            budget = int(budget * cap / count * 0.94)
        assert 0 < count <= cap, (level, budget, count)
        yield level, count, batches

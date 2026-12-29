"""Rowan's editable strand groom. Guides use millimetres from the chin."""
import bpy
from mathutils import Matrix
import numpy as np


def _fit_points(points):
    """Trim the outer envelope in chin-relative millimetres, leaving roots fixed."""
    x, y, z = points.reshape(-1, 3).T
    # The parietal cap is only 13 mm above the skull. Let it settle less
    # than the swept locks, which rise another 22 mm above the cap.
    # Let loose ends stand above the fitted wave instead of pressing
    # the stray fibres into the surface of the cut.
    crest = np.clip((y - 235.) / 55., 0., 1.)
    y -= 20. * crest ** 1.65
    x -= np.sign(x) * 0.21 * np.maximum(np.abs(x) - 84., 0.)
    z += 0.28 * np.maximum(-z - 109., 0.)
    z -= 0.31 * np.maximum(z - 100., 0.)


def fit_cut(vertices, cast=False, sheets=None):
    """Recover paired guide edges from the native near-camera ribbons."""
    guides = {}
    origin = np.array((0., 1535., 20.))
    if sheets is not None:
        guides = _cast_guides(vertices, origin)
        guides["sheets"] = _portrait_sheets(vertices, origin, sheets)
        return guides
    for part in ("hair.flow", "hair.fade"):
        samples = [v[0] for v in vertices if v[2] == part]
        if samples:
            # Fifteen pairs in growth order per ribbon, in chin-local mm.
            guides[part] = np.asarray(samples).reshape(-1, 15, 2, 3) * 1000. - origin
    if guides:
        # The scalp mesh sets the size of the sparse, hand-combed temple
        # wisps too. Ribbon and lock guides below are already in bind space.
        skin = np.array([p for p, _, part, *_ in vertices if part == "head"])
        guides["crown"] = skin[:, 1].max() * 1000. - origin[1]
        # Each near-camera swept lock is capped by its root and tip.
        # Retain the intervening rings to fit the small temple sections.
        locks = [v[0] for v in vertices if v[2] == "hair.swept"]
        guides["locks"] = np.asarray(locks).reshape(-1, 158, 3) * 1000. - origin
        roots = [v[0] for v in vertices if v[2] == "hair.root"]
        if roots:
            guides["roots"] = np.asarray(roots).reshape(-1, 7, 2, 3) * 1000. - origin
        for v in vertices:
            if v[2] in ("hair.flow", "hair.fade", "hair.swept", "hair.root"):
                v[2] = "hair"
        return guides

    if cast:
        return _cast_guides(vertices, origin)

    # Original unfitted exports have their own guide set and cut envelope.
    hair = [v[0] for v in vertices if v[2] == "hair"]
    points = np.asarray(hair, dtype=float) * 1000. - origin
    _fit_points(points)
    for xyz, fitted in zip(hair, (points + origin) * 0.001):
        xyz[:] = fitted.tolist()


def _portrait_sheets(vertices, origin, sheets):
    """Read the original fitted rows in bind space, indexed within hair.portrait."""
    xyz = np.asarray([v[0] for v in vertices if v[2] == "hair.portrait"]) * 1000. - origin
    if not isinstance(sheets, list) or not sheets or not np.isfinite(xyz).all():
        raise ValueError("Invalid portrait hair guides")
    grids = []
    end = 0
    for row in sheets:
        if not isinstance(row, list) or len(row) != 3 or any(type(i) is not int for i in row):
            raise ValueError("Expected a portrait hair grid [base, across, along]")
        base, across, along = row
        previous = end
        end = base + (across + 1) * (along + 1)
        if base != previous or min(across, along) < 1 or end > len(xyz):
            raise ValueError("Invalid portrait hair grid range")
        grids.append(xyz[base:end].reshape(along + 1, across + 1, 3))
    if end != len(xyz):
        raise ValueError("Incomplete portrait hair guides")
    return grids


def _cast_guides(vertices, origin):
    """Decode the close-up cap, oval volumes and feather ribbons from hairstyle()."""
    rows = [v for v in vertices if v[2] == "hair"]
    xyz = np.asarray([v[0] for v in rows]) * 1000. - origin
    gain = np.asarray([v[4] for v in rows])
    # The first 16 rings have a welded seam. The last row collapses
    # at the crown, where the two sides can have distinct fitted depths.
    end = 16 * 64
    cap = xyz[:end].reshape(16, 64, 3)
    while end < len(xyz) and abs(xyz[end, 1] - xyz[1024, 1]) < .1 and abs(xyz[end, 0]) < .01:
        end += 1
    pole = np.broadcast_to(xyz[1024:end].mean(axis=0), (1, 64, 3))
    ribbons, volumes = [], []
    while end < len(xyz):
        # Ovals have eight complete 14-point rings of one shade.
        # Locks have a root, thirteen 12-point rings and a tip,
        # followed by thin flat ribbons welded at both ends.
        if end + 112 <= len(xyz) and np.all(gain[end:end+112] == gain[end]):
            volumes.append(xyz[end:end+112].reshape(8, 14, 3))
            end += 112
            continue
        end += 158
        first = end
        for _ in range(34):
            if end + 28 > len(xyz) or not np.all(gain[end:end+28] == gain[end]):
                break
            ribbon = xyz[end:end+28]
            ribbons.append(np.vstack((ribbon[0], ribbon[1:-1].reshape(13, 2, 3).mean(axis=1),
                                      ribbon[-1])))
            end += 28
            # A uniform oval can immediately follow a small lock.
            if end - first == 14 * 28 and end + 112 <= len(xyz) and np.all(
                    gain[end:end+112] == gain[end]):
                break
        if end - first not in (14 * 28, 34 * 28):
            raise ValueError(f"Unrecognised native hair guide at vertex {first}")
    return {"cap": np.concatenate((cap, pole)), "volumes": volumes, "ribbons": ribbons}


def _cast_groom(guides):
    """Grow strands directly on the fitted cap and the individual cut volumes."""
    rng = np.random.default_rng(92813)
    t = np.linspace(0., 1., 15)[None, :]
    strands, radii = [], []

    def rand(n):
        return rng.random((n, 1))

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-7)

    def add(points, radius):
        strands.append(points)
        radii.append(radius * (.67 + .62 * rand(len(points))) * (1. - .96 * t**3.1))

    def surface(grid, h, a):
        # Interpolate through the periodic seam, including short temple hairs.
        h = np.clip(h, 0., len(grid) - 1.00001)
        i = h.astype(int)
        j = np.floor(a).astype(int)
        w = (a - j)[..., None]
        def row(k):
            return grid[k, j % grid.shape[1]] * (1. - w) + grid[k, (j+1) % grid.shape[1]] * w
        return row(i) * (1. - h + i)[..., None] + row(i+1) * (h - i)[..., None]

    cap = guides["cap"]
    short = len(guides["ribbons"]) == 28 and not guides["volumes"]
    n = 32000 if short else 14000
    angle = rand(n) * 64
    tip = 0.26 + rand(n)**1.38 * 15.4
    span = (0.73 + 1.64 * rand(n)) if short else (3.5 + 4.2 * rand(n))
    h = tip + np.minimum(15.98 - tip, span) * (1. - t)
    a = angle + (1. - t) * ((.4 if short else 2.2) * np.sin(angle * np.pi / 32)
                             + .65 * (rand(n) - .5))
    points = surface(cap, h, a)
    radial = unit(points - [0., 131., -9.])
    lift = -.92 * (1. - t)**6 + (.6 + 1.75 * rand(n)) * np.sin(t * 2.34)
    add(points + radial * lift[..., None], .066 if short else .081)

    for grid in guides.get("sheets", ()):
        # Sample along each full strip, including both endpoints. Keep each
        # strand on one side of the lock through the bend and down the tail.
        along, across, _ = grid.shape
        u = rand(192) * (across - 1)
        i = u.astype(int)
        w = (u - i)[..., None]
        columns = grid[:, i[:, 0]].transpose(1, 0, 2)
        adjacent = grid[:, i[:, 0] + 1].transpose(1, 0, 2)
        path = columns * (1. - w) + adjacent * w
        v = t * (along - 1)
        j = np.minimum(v.astype(int), along - 2)
        f = (v - j)[..., None]
        add(path[:, j[0]] * (1. - f) + path[:, j[0] + 1] * f, .075)

    for volume in guides["volumes"]:
        # Follow the actual nape, bun or cropped curl. Smaller clusters
        # have a tighter spiral with individual coils breaking the outline.
        size = np.ptp(volume, axis=(0, 1)).max()
        curl = size < 86.
        n = 960 if curl else 5200
        h = .12 + rand(n) * 3.5 + (1. - t) * 3.38
        a = 14. * rand(n) + (1.7 if curl else .65) * t
        points = surface(volume, h, a)
        radial = unit(points - volume.mean(axis=(0, 1)))
        tangent = unit(np.cross(radial, [0., 1., 0.]))
        phase = 6.28 * (rand(n) + t * (1.65 + 1.02 * rand(n)))
        scale = (2.25 if curl else .55) * np.sin(t * 2.5)
        lift = -1.6 * (1. - t)**6 + (1.7 + 2.3 * rand(n)) * np.sin(t * 2.25)
        add(points + radial * (lift + scale * np.sin(phase))[..., None]
            + tangent * (scale * np.cos(phase))[..., None], .078)

    if guides["ribbons"]:
        points = np.repeat(np.asarray(guides["ribbons"]), 88, axis=0)
        n = len(points)
        normal = unit(points - [0., 131., -9.])
        across = unit(np.cross(np.gradient(points, axis=1), normal))
        wave = np.sin(6.28 * rand(n) + t * (3.2 + 2. * rand(n)))
        spread = (rand(n) - .5) * 5.4 + wave * .58
        lift = (rand(n) - .5) * 2.9 * np.sin(t * 2.65) - 1.4 * (1. - t)**6
        add(points + across * spread[..., None] + normal * lift[..., None], .075)
    return np.concatenate(strands), np.concatenate(radii)


def _drive(socket, target, path, index=-1):
    d = socket.driver_add("default_value", index).driver
    d.type = 'AVERAGE'
    var = d.variables.new()
    var.type = 'SINGLE_PROP'
    var.targets[0].id_type = target.id_type
    var.targets[0].id = target
    var.targets[0].data_path = path


def _node(tree, kind, name, x, y):
    node = tree.nodes.new(kind)
    node.location = (x, y)
    node.name = node.label = name
    return node


def _pigment(base, closeup=False):
    # Embedded shader trees have no independent ID after a file reload.
    # Anchor the drivers to the material that owns the color controls.
    controls = base.node_tree.nodes
    mat = bpy.data.materials.new("Hair strands")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    node = lambda *args: _node(tree, *args)
    link = tree.links.new
    info = node("ShaderNodeHairInfo", "Strand", -1090, 70)
    mix = node("ShaderNodeMixRGB", "Root to tip", -545, 50)
    for label, y, dest in (("Hair color", 180, 1), ("Tips", -15, 2)):
        source = controls[label].outputs[0]
        color = node("ShaderNodeRGB", label, -805, y).outputs[0]
        for i in range(3):
            _drive(color, base, "node_tree." + source.path_from_id("default_value") + f"[{i}]", i)
        link(color, mix.inputs[dest])
    strength = node("ShaderNodeMath", "Tip strength", -815, 375)
    strength.operation = 'MULTIPLY'
    link(info.outputs["Intercept"], strength.inputs[0])
    _drive(strength.inputs[1], base, "node_tree." + controls["Tip strength"].outputs[0].path_from_id("default_value"))
    link(strength.outputs[0], mix.inputs[0])
    value = node("ShaderNodeMath", "Pigment variation", -525, -225)
    value.operation = 'MULTIPLY_ADD'
    link(info.outputs["Random"], value.inputs[0])
    value.inputs[1].default_value = 1.22
    value.inputs[2].default_value = 0.38
    tint = node("ShaderNodeMixRGB", "Pigment", -260, 130)
    tint.blend_type = 'MULTIPLY'
    tint.inputs[0].default_value = 1
    link(mix.outputs[0], tint.inputs[1])
    link(value.outputs[0], tint.inputs[2])
    hair = node("ShaderNodeBsdfHairPrincipled", "Keratin", 0, 130)
    hair.model = 'CHIANG'
    hair.parametrization = 'COLOR'
    hair.inputs["Roughness"].default_value = 0.50
    hair.inputs["Radial Roughness"].default_value = 0.54
    hair.inputs["Random Roughness"].default_value = 0.16
    if closeup:
        # Neighbouring shafts grow in the same pigment family. Keep the
        # colour and tip controls live and vary absorption at both scales.
        family = node("ShaderNodeAttribute", "Lock pigment", -825, -430)
        family.attribute_name = "Lock pigment"
        value.inputs[1].default_value = .91
        value.inputs[2].default_value = .54
        shade = node("ShaderNodeMath", "Fibre pigment", -300, -230)
        shade.operation = 'MULTIPLY'
        link(value.outputs[0], shade.inputs[0])
        link(family.outputs["Fac"], shade.inputs[1])
        link(shade.outputs[0], tint.inputs[2])
        # A weathered tip scatters over a wider angle than the newly
        # grown shaft. Keep variation across strands independent of length.
        wear = node("ShaderNodeMath", "Cuticle wear", -300, -455)
        wear.operation = 'MULTIPLY_ADD'
        link(info.outputs["Intercept"], wear.inputs[0])
        wear.inputs[1].default_value = .135
        wear.inputs[2].default_value = .305
        link(wear.outputs[0], hair.inputs["Roughness"])
        hair.inputs["Radial Roughness"].default_value = .495
        hair.inputs["Random Roughness"].default_value = .22
    link(tint.outputs[0], hair.inputs["Color"])
    out = node("ShaderNodeOutputMaterial", "Output", 310, 130)
    link(hair.outputs[0], out.inputs[0])
    return mat


def _morph(obj, keys):
    tree = bpy.data.node_groups.new("Hair fit", 'GeometryNodeTree')
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    node = lambda *args: _node(tree, *args)
    link = tree.links.new
    start = node('NodeGroupInput', 'Strands', -80, 400)
    end = node('NodeGroupOutput', 'Styled', 520, 375)
    move = node('GeometryNodeSetPosition', 'Shape', 275, 370)
    link(start.outputs[0], move.inputs[0])
    link(move.outputs[0], end.inputs[0])
    offset = node("ShaderNodeVectorMath", "Combined offset", 50, 125)
    offset.operation = 'ADD'
    for i, name in enumerate(("Hair volume", "Hair sweep")):
        attribute = node("GeometryNodeInputNamedAttribute", name, -500, 170 - i * 240)
        attribute.data_type = 'FLOAT_VECTOR'
        attribute.inputs["Name"].default_value = name
        scale = node("ShaderNodeVectorMath", "Amount", -240, 170 - i * 240)
        scale.operation = 'SCALE'
        _drive(scale.inputs["Scale"], keys, keys.key_blocks[name].path_from_id("value"))
        link(attribute.outputs[0], scale.inputs[0])
        link(scale.outputs[0], offset.inputs[i])
    link(offset.outputs[0], move.inputs["Offset"])
    obj.modifiers.new("Hair shape keys", "NODES").node_group = tree


def _groom():
    rng = np.random.default_rng(314159)
    strands, radii = [], []
    count = 23
    t = np.linspace(0., 1., count)[None, :]

    def rand(n):
        return rng.random((n, 1))

    def clump(n):
        # Neighbouring fibres share a bend and a direction, with softer
        # individual variation superimposed on their common wave.
        return np.repeat(rand(n // 8), 8, axis=0) + rng.normal(0, 0.011, (n, 1))

    def add(x, y, z, thickness):
        strands.append(np.stack([x, y, z], axis=-1))
        radii.append(thickness * (0.65 + 0.64 * rand(len(x))) * (1. - 0.945 * t**3.2))

    # Crown to nape. Strands fan backwards from the temples and flatten
    # against the skull where the cut runs down behind each ear.
    n = 19000
    a = (clump(n) * 2 - 1) * np.pi
    sn, cs = np.sin(a), np.cos(a)
    hairline = np.where(cs > 0, 133 + 60 * cs.clip(0)**0.65 - 10*np.cos(sn*4.5) + 4*sn, 133 + cs*61)
    low = np.arcsin((hairline - 131)/137)
    span = (np.pi/2 - low)
    length = 0.28 + rand(n)*0.45
    h = low + span * clump(n).clip(0,1)**1.55 * (1-length*0.67)
    polar = h + span * length * (1-t) + .035*np.sin(5*t + clump(n)*6)
    angle = a - np.sin(a) * (1-t) * (0.25+0.42*clump(n))
    r = 1.017 + .027*rand(n) + .017*np.sin(6*t+clump(n)*6)
    r += (rand(n)<.021)*rand(n)*.077*np.sin(t*np.pi)
    r -= .063 * (1-t)**8 + .11 * (1 - (polar-low)/.17).clip(0,1)**2
    add(99*r*np.cos(polar)*np.sin(angle), 131+137*r*np.sin(polar), -9+127*r*np.cos(polar)*np.cos(angle), .098)

    def wave(control, size, n):
        # Cubic guides and elliptical sections match the underlying locks.
        # Follow their envelope in loose bundles with staggered, tapered tips.
        a,b,c,d = np.asarray(control, dtype=float)
        u = t * (0.80 + 0.20*rand(n))
        v = 1-u
        expand = lambda x: x[...,None]
        p = expand(v**3)*a + expand(3*u*v**2)*b + expand(3*v*u**2)*c + expand(u**3)*d
        tangent = expand(v*v)*(b-a) + expand(2*u*v)*(c-b) + expand(u*u)*(d-c)
        normalize = lambda x: x / np.linalg.norm(x, axis=2, keepdims=True)
        tangent = normalize(tangent)
        normal = normalize(np.cross(tangent, (0,0,1)))
        lateral = np.cross(normal,tangent)
        phase = clump(n)*np.pi*2
        angle = clump(n)*np.pi*2 + (clump(n)-.5)*.53*t + .038*np.cos(t*7+phase)
        fly = (rand(n)<.087)*rand(n)
        radius = np.sqrt(np.sin(np.pi*u))*(1-.47*u)
        radius *= 1.04 + .125*rand(n) + .065*np.sin(t*5 + phase) + fly*.48*np.sin(np.pi*t)
        raised = expand(np.sin(angle)*radius*size[0])*normal + expand(np.cos(angle)*radius*size[1])*lateral
        p += raised + expand(.57*np.sin(t*11+rand(n)*6))*normal
        add(*np.moveaxis(p,2,0), .092)

    for f in np.linspace(0,1,6):
        h,z = 19*f, 82-134*f
        wave([(47,184+h,z-9),(62-54*f,268+h,z+42),(-82,275+h,z+31),(-91+12*f,155+h,z-51)],(29,36), 1736)
    wave([(38,184,72),(67,247,89),(98,185,36),(84,124,1)],(26,34),1824)
    wave([(38,184,65),(34,240,117),(-74,224,95),(-81,156,25)],(29,33),2352)
    wave([(42,195,81),(19,226,133),(-64,191,108),(-72,161,56)],(17,22),1792)
    wave([(-41,211,83),(-83,201,87),(-98,190,70),(-84,131,37)],(11,15),896)
    for k in (-1,1):
        wave([(k*80,180,32),(k*96,161,24),(k*92,119,27),(k*89,102,21)],(8,13),536)

    # Escaping tips across the forehead and at the temples. Each tuft
    # splits as its hairs fall away from the main wave.
    def wisp(control, n, width):
        a,b,c,d = np.asarray(control, dtype=float)
        u = (t*(.64 + rand(n)*.36))[...,None]
        v = 1-u
        p = v**3*a + 3*u*v**2*b + 3*v*u**2*c + u**3*d
        spread = rng.normal(0, width, (n, 1, 3))
        p += spread*(.34 + .75*u) + .65*np.sin(u*7 + rng.random((n,1,3))*6)
        add(*np.moveaxis(p,2,0), .071)

    wisp([(30,208,92),(-19,225,127),(-61,180,100),(-74,150,60)], 185, 2.1)
    wisp([(39,204,97),(-5,180,126),(-41,165,109),(-58,148,88)], 45, 2.5)
    wisp([(52,214,87),(81,202,71),(83,178,62),(73,147,64)], 137, 2.4)
    for k in (-1,1):
        wisp([(k*89,171,42),(k*104,139,23),(k*91,114,29),(k*87,93,32)], 145, 2.4)
    # Finer threads break up the solid edge of the front parting.
    for i in range(8):
        k = i/7
        wisp([(34+12*k,190,80),(31-15*k,220+10*k,119),(-24-17*k,202,118),
              (-50-20*k,163+7*k,90-16*k)], 43, 2.2)
    return np.concatenate(strands), np.concatenate(radii)


def _swept_groom(guides):
    """Comb small families of strands along the actual game cut."""
    rng = np.random.default_rng(28619)
    strands, radii = [], []
    closeup = "roots" in guides
    t = np.linspace(0., 1., 29 if closeup else 23)[None, :, None]

    def unit(d):
        return d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1.e-9)

    def add(points, radius):
        size = rng.uniform(0.67, 1.24, (len(points), 1))
        strands.append(points)
        if closeup:
            # Scalp hairs retain their gauge for much of the length.
            # The last third thins at a different rate on each strand.
            u = t[..., 0]
            end = rng.uniform(1.9, 4.7, size.shape)
            taper = (1. - .16 * u) * (1. - .97 * u**end)
            radii.append(radius * size * taper)
        else:
            radii.append(radius * size * (1. - 0.955 * t[..., 0]**2.7))

    for label, count in (("hair.flow", 88), ("hair.fade", 156)):
        edges = guides[label]
        fade = label == "hair.fade"
        center = edges.mean(axis=2)
        across = unit(edges[:, :, 1] - edges[:, :, 0])
        outward = unit(np.cross(across, np.gradient(center, axis=1)))
        # Control ribbons can wind in either direction. Point the fibre
        # lift out of the skull and tuck the roots under the surface.
        direction = center - (0., 139., -9.)
        sign = np.sign((outward * direction).sum(axis=(1, 2)))
        outward *= sign[:, None, None]
        index = np.repeat(np.arange(len(edges)), count)[:, None]
        n = len(index)

        def random():
            return rng.random((n, 1, 1))

        def bundle():
            # Shared strand-family variation plus a fine independent curl.
            return np.repeat(rng.random(((n + 7) // 8, 1, 1)), 8, axis=0)[:n]

        if fade:
            # Interpolate between adjacent game guides. Vary the growth
            # interval along each path so the top is covered even where a
            # short strand ends above the ear or begins close to the nape.
            layer = bundle()
            root = np.where(layer < 0.30, random() * 0.035, 0.66 * random())
            tip = np.where(layer < 0.30, 0.38 + 0.52 * random(),
                           0.86 + 0.14 * np.sqrt(random()))
            u = root + t * (tip - root)
            between = 0.73 * random() + 0.27 * bundle()
            other = (index + 1) % len(edges)
        else:
            u = t * (0.79 + 0.17 * bundle() + 0.04 * random())
        s = 14. * u
        lo = np.minimum(s[..., 0].astype(int), 13)
        w = s - lo[..., None]

        def sample(field):
            def at(ids):
                p, q = field[ids, lo], field[ids, lo + 1]
                line = p * (1. - w) + q * w
                if not closeup:
                    return line
                # Cubic interpolation avoids a repeated kink and highlight
                # at each of the fourteen segments of a native ribbon.
                left = field[ids, np.maximum(lo - 1, 0)]
                right = field[ids, np.minimum(lo + 2, 14)]
                return line + .5 * w * (1. - w) * (
                    (2.*p - q - left) * (1. - w) + (2.*q - p - right) * w)

            a = at(index)
            if not fade:
                return a
            b = at(other)
            return a * (1. - between) + b * between

        phase = 6.283 * bundle()
        # Sections narrow near long tips and spread at the cropped nape.
        width = (2.2 if fade else 4.1) * (0.84 + 0.22 * bundle())
        offset = width * (2. * bundle() - 1.) + 1.9 * (random() - 0.5)
        spread = (0.56 + 0.51 * t) if fade else (0.51 + 0.52 * np.sin(2.86 * t))
        offset = offset * spread
        offset += 0.68 * np.sin(phase + 5.3 * t)
        offset += 0.24 * np.sin(6.283 * random() + 9.1 * t)
        lift = (0.19 + 1.16 * bundle() + random()) * np.sin(t * 2.72)
        lift += 0.44 * np.sin(phase + 7.6 * t) - 1.75 * (1. - t)**5
        lift += (random() < 0.023) * random() * (3. if fade else 6.) * np.sin(np.pi * t)
        if fade:
            # Keep the whorl above the scalp. Bury the cut ends on the
            # forehead under the fringe so the visible tips sweep sideways.
            lift += 1.4 * np.exp(-((u / 0.20)**2))
            forehead = np.clip((center[index, -1, 2][..., None] - 34.) / 36., 0., 1.)
            lift -= 4. * forehead * t**3
        radius = 0.067 if fade else 0.076
        if closeup:
            # Guide families diverge as they rise from the scalp, gather
            # along the bend and release again near the cut ends. A shared
            # wave casts narrow shadows without turning into parallel bands.
            arc = np.sin(np.pi * t)
            bend = .32 + .38 * bundle()
            gather = np.exp(-((t - bend) / .26)**2)
            turn = np.sin(phase + (4.5 + 3.5 * bundle()) * t)
            sway = np.sin(random() * 6.283 + t * (8. + 5. * random()))
            split = np.clip((t - .45 - .28 * bundle()) * 3., 0., 1.)
            split = split**2 * (3. - 2. * split)
            # Correlate the transverse and normal motion within each lock,
            # with finer motion confined to the free ends of the shafts.
            drift = (bundle() - .5) * (3. if fade else 7.8)
            width = (2.35 if fade else 5.35) * (2. * bundle() - 1.)
            offset = width * spread + (drift + 1.35 * turn) * arc
            offset += (random() - .5) * (1.95 - 1.43 * gather + 1.1 * split)
            offset += .30 * sway * arc + (random() - .5) * split * (1.3 if fade else 3.8)
            if not fade:
                lift = -1.8 * (1. - t)**5 + (.55 + 3.6 * bundle()) * arc
            lift += arc * (1.36 * turn + .45 * sway + .73 * (random() - .5))
            # A sparse outer layer leaves the guide, then settles back.
            loose = random() < (.036 if fade else .064)
            lift += loose * arc * (1.6 + random() * (2.7 if fade else 5.3))
            offset += loose * split * (random() - .5) * (6. if fade else 13.)
            radius = .038 if fade else .043
        points = sample(center) + sample(across) * offset + sample(outward) * lift
        add(points, radius)

    # The broad strokes above the ears terminate lower than their
    # guide ribbons. Grow the last part of these locks directly over
    # their sections, following the irregular taper right to the tip.
    for lock in guides["locks"]:
        root, tip = lock[0], lock[-1]
        if root[1] < 180. or tip[1] >= 158. or abs(tip[0]) < 78.:
            continue
        rings = lock[1:-1].reshape(13, 12, 3)
        axis = rings.mean(axis=1)
        n = 528
        around = rng.uniform(0., 12., (n, 1))
        around += 0.29 * rng.normal(size=(n, 1))
        theta = around + 0.15 * np.sin(t[..., 0] * 5. + around)
        first = np.floor(theta).astype(int)
        blend = (theta - first)[..., None]
        start = rng.uniform(2., 5., (n, 1))
        stop = rng.uniform(12.1, 14., (n, 1))
        along = start + t[..., 0] * (stop - start)
        low = np.floor(along).astype(int)
        u = (along - low)[..., None]
        # Extrapolate the last cross-section towards the tip to avoid
        # collapsing a whole bundle to a single visible point.
        last = tip + 0.31 * (rings[-1] - axis[-1])
        sections = np.concatenate((rings, last[None]), axis=0)
        centerline = np.concatenate((axis, tip[None]), axis=0)
        center = centerline[low-1] * (1.-u) + centerline[low] * u
        def section(i):
            return sections[i, first % 12] * (1. - blend) + sections[i, (first + 1) % 12] * blend
        points = section(low-1) * (1.-u) + section(low) * u
        normal = unit(points - center)
        loft = rng.uniform(0.45, 1.35, (n, 1, 1)) + 0.22 * np.sin(6.*t + around[..., None])
        points += normal * (loft - 1.6 * (1.-t)**5)
        add(points, .042 if closeup else .071)

    def tuft(control, n, width, radius):
        a, b, c, d = np.asarray(control)
        u = t * rng.uniform(0.72, 1., (n, 1, 1))
        v = 1. - u
        p = v**3 * a + 3. * u * v**2 * b + 3. * u**2 * v * c + u**3 * d
        if closeup:
            groups = ((n + 7) // 8, 1, 3)
            drift = np.repeat(rng.normal(0., width, groups), 8, axis=0)[:n]
            phase = np.repeat(rng.uniform(0., 6.283, groups), 8, axis=0)[:n]
            p += drift * (.42 + .69 * u) + 1.3 * np.sin(6. * u + phase) * np.sin(np.pi * u)
            p += rng.normal(0., .49, (n, 1, 3)) * (.92 + .8 * u**3)
            radius = min(radius, .044)
        else:
            p += rng.normal(0., width, (n, 1, 3)) * (0.35 + u)
        p += 0.38 * np.sin(7. * u + rng.random((n, 1, 3)) * 6.283)
        # Only the free tips use control points from the unscaled cut.
        # Fit them about the brow. Preserve the anchored sideburn length.
        drop = 255. - guides["crown"]
        if drop > 0.1:
            x, y, z = p.reshape(-1, 3).T
            u = ((y - 146.) / 109.).clip(0., 1.)
            side = ((np.abs(x) - 45.) / 34.).clip(0., 1.)
            x *= 1. - 0.071 * side**2 * (3. - 2. * side)
            y -= drop * u**2 * (3. - 2. * u) + 4. * (x / 85.)**2 * u
        add(p, radius)

    # At the part the two directions diverge immediately from the roots.
    for i in range(6):
        k = i / 5.
        tuft([(34+4*k, 188+10*k, 80-6*k), (25, 226+9*k, 119),
              (-38-6*k, 187+16*k, 110), (-61-9*k, 155+14*k, 75)], 47, 1.55, 0.058)
        tuft([(49+3*k, 187, 70), (75, 216+7*k, 82),
              (94, 186, 69), (78+6*k, 138+9*k, 49)], 29, 1.36, 0.055)
    # Fill the turn of the quiff with nested arcs. Carry the adjacent
    # section into the right temple to close the break above the part.
    for k in np.linspace(0., 1., 7):
        tuft([(32+8*k, 186+6*k, 78-6*k), (54-6*k, 245+8*k, 103-20*k),
              (19-12*k, 257+10*k, 117-22*k), (-64, 217, 68-12*k)], 92, 1.85, 0.069)
        tuft([(46+4*k, 184, 72), (63+4*k, 224, 97-14*k),
              (82+6*k, 198-9*k, 73-12*k), (83, 153, 28-8*k)], 64, 1.7, 0.062)
    # Thin, staggered ends on the temples and sideburns, plus a few
    # longer tips carried above the wave by its change of direction.
    for side in (-1., 1.):
        for i in range(5):
            h = 4. * i
            tuft([(side*79, 159, 22+h), (side*92, 144, 27+h),
                  (side*87, 116, 24+h), (side*79, 90+h, 22+0.67*h)], 61, 1.6, 0.057)
        tuft([(side*68, 176, 59), (side*87, 169, 53),
              (side*82, 146, 51), (side*78, 135, 40)], 84, 1.12, 0.048)
    tuft([(27, 189, 81), (8, 218, 120), (-58, 208, 108), (-78, 156, 56)], 186, 2.5, 0.064)
    tuft([(-35, 192, 79), (-76, 201, 98), (-98, 158, 61), (-82, 124, 27)], 95, 2.3, 0.058)
    # Let the two highest wisps settle with the lower swept sections.
    # The front bank turns towards the scalp before the rear one does.
    settle = 12. if "roots" in guides else 0.
    tuft([(31, 191, 77), (51, 286-settle, 136-.5*settle),
          (-55, 294-settle, 107-.5*settle), (-90, 193, 61)], 19, 1.45, 0.052)
    tuft([(25, 207, 58), (17, 298-.65*settle, 86),
          (-69, 289-.65*settle, 79), (-87, 171, 6)], 24, 1.65, 0.049)
    if "roots" in guides:
        # Stagger shallow bends across the main wave. The upper sections
        # rise from the part while the lower ones fall over the temple.
        for i in range(23):
            u = i / 22.
            z = 73. - 22. * u
            bend = 6. * np.sin(i * 2.4)
            tuft([(39-5*u, 191+14*u, z), (39-17*u, 223+60*u, 124-22*u),
                  (-44+bend, 216+58*u, 128-36*u), (-83, 146+24*u, 38+2*bend)],
                 93, 2.7, .048)
            tuft([(43+2*u, 188+13*u, z), (49+6*u, 216+26*u, 94-15*u),
                  (91, 214-15*u+bend, 68-19*u), (85, 131+17*u, 8+bend)],
                 57, 2.3, .045)
        # Comb the short sides diagonally beneath the longer sweep.
        # Stagger their ends above and behind the ear.
        for side in (-1., 1.):
            for i in range(14):
                u = i / 13.
                x = side * (51 + 12*u)
                tuft([(x, 182+12*u, 58-21*u), (side*84, 201+16*u, 81-12*u),
                      (side*101, 178-3*u, 52-47*u), (side*89, 137+18*u, 15-52*u)],
                     64, 2.3, .043)
        # A handful of longer, unbound tips peel away from the swept fringe.
        for i in range(8):
            u = i / 7.
            tuft([(34, 193, 76), (4+19*u, 201+12*u, 133),
                  (-51, 173+23*u, 123-8*u), (-64-9*u, 144+8*u, 72)],
                 16, 1.85, .039)
        # A second bank crosses the crest in separated locks. Let its
        # ends fall back between the broader swept sections instead of
        # drawing a continuous highlight around the outline.
        for i in range(34):
            k = (i + rng.random()) / 34.
            roll, yaw = rng.normal(0., (4.7, 3.5))
            h = 237. + 48. * k + roll
            z = 123. - 24. * k + yaw
            tuft([(34+6*k, 184+12*k, 76-8*k), (54+roll, h, z),
                  (-47+yaw, h+12., z+4.), (-76, 174+31*k+roll, 41+2*yaw)],
                 24, 1.05, .042)
            if i % 2 == 0:
                tuft([(43., 184+6*k, 68.), (66+roll, 228+18*k, 91-13*k),
                      (94+yaw, 210+roll, 72-14*k), (87., 132+18*k, 12+yaw)],
                     16, .9, .040)
        # Preserve the buried bases. Stagger the ends of individual hairs
        # along the short native guides and let them fan into the sweep.
        edges = guides["roots"]
        center = edges.mean(axis=2)
        across = unit(edges[:, :, 1] - edges[:, :, 0])
        index = np.repeat(np.arange(len(edges)), 13)[:, None]
        n = len(index)
        fine = rng.random((n, 1, 1)) < .28
        length = rng.uniform(.75, 1., (n, 1, 1)) * np.where(fine, .71, 1.)
        s = 6. * t * length
        lo = np.minimum(s[..., 0].astype(int), 5)
        w = s - lo[..., None]

        def edge_sample(field):
            return field[index, lo] * (1. - w) + field[index, lo + 1] * w

        points = edge_sample(center)
        normal = unit(points - (0., 139., -9.))
        # Scatter in the scalp tangent plane, not solely across each
        # lock. Give the shortest, sparsest fibres a little extra curl.
        lateral = edge_sample(across)
        along = unit(np.cross(normal, lateral))
        phase = rng.uniform(0., 2. * np.pi, (n, 1, 1))
        offset = rng.normal(0., 1.12, (n, 1, 1))
        rise = rng.uniform(-1.8, 3.6, (n, 1, 1)) * (1. - t)
        rise -= fine * 1.65 * (1. - t)**2
        arc = np.sin(np.pi * t)
        curl = np.sin(6. * t + phase) * arc
        stray = rng.random((n, 1, 1)) < .12
        points += along * (rise + .63 * curl - stray * (1.25 + 1.5 * arc))
        points += lateral * (offset + (.75 + stray) * curl)
        points += normal * arc * rng.uniform(-.86, .62, (n, 1, 1))
        # Sparse fine hairs lean away from the comb direction. Longer
        # neighbours turn into the wave after the shaft clears the skin.
        fall = np.clip((np.abs(points[:, :1, :1]) - 49.) / 22., 0., 1.)
        bank = np.tanh((points[:, :1, :1] - 39.) / 7.)
        drift = rng.uniform(.22, 1., (n, 1, 1)) * (1. - .8 * fall)
        points[..., :1] += bank * drift * (13. * t**2 + 2.1 * curl)
        points += normal * drift * (4. * arc + 7. * t**2)
        points[..., 1:2] -= drift * (3. * arc + 2.7 * t)
        # Ease the buried first point into the tangent. The shorter,
        # thinner hairs break up the boundary under the long forelock.
        points -= normal * (.55 + .65 * fine) * (1. - t)**5
        add(points, np.where(fine[:, 0], .018, .031))
    return np.concatenate(strands), np.concatenate(radii)


def style_hair(body, rig, guides=None):
    if guides is None:
        points, radius = _groom()
        _fit_points(points)
    elif "cap" in guides:
        points, radius = _cast_groom(guides)
    else:
        points, radius = _swept_groom(guides)
    n, count, _ = points.shape
    x,y,z = points.reshape(-1,3).T
    data = bpy.data.hair_curves.new("Rowan strands")
    data.add_curves([count] * n)
    data.position_data.foreach_set("vector", np.column_stack((x,-z-20,y+1535)).astype('f').ravel()*.001)
    data.attributes.new('radius','FLOAT','POINT').data.foreach_set("value", radius.astype('f').ravel()*.001)
    mass = ((y - 131)/130).clip(0,1)
    if guides and "roots" in guides:
        # Eight neighbouring shafts follow one guide. Give each family
        # a stable pigment multiplier and preserve it through deformation.
        rng = np.random.default_rng(19027)
        pigment = rng.lognormal(-.085, .40, (n + 7) // 8).clip(.38, 1.87)
        family = data.attributes.new("Lock pigment", 'FLOAT', 'CURVE')
        family.data.foreach_set("value", np.repeat(pigment, 8)[:n].astype('f'))
        # Match the hair mesh shape keys. Pin the new hairline to the skull.
        mass *= ((y - 183.) / 50.).clip(0., 1.)
    for name, delta in (("Hair volume", (x*mass*.29, -z*mass*.25, 42*mass)),
                        ("Hair sweep", (37*mass**2, 12*mass, np.zeros_like(x)))):
        a = data.attributes.new(name, 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set("vector", np.column_stack(delta).astype('f').ravel()*.001)
    obj = bpy.data.objects.new("Rowan • swept hair", data)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = rig
    obj.parent_type = 'BONE'
    obj.parent_bone = 'Head'
    head = rig.data.bones["Head"]
    obj.matrix_parent_inverse = (head.matrix_local @ Matrix.Translation((0,head.length,0))).inverted()
    data.materials.append(_pigment(body.data.materials["Hair"], guides and "roots" in guides))
    _morph(obj, body.data.shape_keys)
    bpy.context.view_layer.update()
    return obj


def snapshot_hair(hair, copy):
    """Freeze the current cut and tint on a posed display copy."""
    bpy.context.view_layer.update()
    strand = hair.copy()
    bpy.context.scene.collection.objects.link(strand)
    strand.parent = None
    strand.matrix_world = copy.matrix_world @ hair.matrix_world
    group = strand.modifiers[0].node_group.copy()
    group.animation_data_clear()
    strand.modifiers[0].node_group = group
    slot = strand.material_slots[0]
    slot.link = 'OBJECT'
    slot.material = hair.data.materials[0].copy()
    slot.material.node_tree.animation_data_clear()
    strand.hide_render = True
    return strand


def stubble(vertices, indices):
    """Root short tapered beard fibres on the weighted lower-face triangles."""
    rng = np.random.default_rng(36)
    xyz = np.array([point[0] for point in vertices])
    face = np.array([point[2] == "head" for point in vertices])
    tri = np.asarray(indices).reshape(-1, 3)
    tri = tri[face[tri].all(axis=1)]
    a, b, c = xyz[tri].transpose(1, 0, 2)
    norm = np.cross(b - a, c - a)
    area = np.linalg.norm(norm, axis=1)
    norm /= np.maximum(area[:, None], 1.e-14)
    # Sample by area so a dense edge loop doesn't create a stripe.
    cells = rng.choice(len(tri), 24000, p=area/area.sum())
    u, v = rng.random((2, len(cells), 1))
    u = np.sqrt(u)
    points = a[cells]*(1-u) + b[cells]*u*(1-v) + c[cells]*u*v
    for point, normal, cell in zip(points, norm[cells], cells):
        x, y, z = point * 1000
        h, a = y-1535, abs(x)
        if z < 13 or h > 95 or h < 2:
            continue
        upper = 33 + 0.93 * max(0, a - 17)
        on_cheek = h < upper and (a > 29 or h < 35)
        moustache = 60 < h < 72-0.29*a and a < 26
        if not (on_cheek or moustache):
            continue
        density = min(1, (z-13)/26, h/9, (upper-h)/13 if on_cheek else 0.8)
        if rng.random() > density:
            continue
        # Anchor the beard on the same head/jaw blend as its underlying face.
        nearest = min(tri[cell], key=lambda idx: np.linalg.norm(xyz[idx]-point))
        weight = vertices[nearest][1]
        base = len(vertices)
        fall = np.array([0.44*np.sign(x) if moustache else 0, -1, -0.1])
        direction = fall + normal*0.76 + rng.normal(0,0.28,3)
        direction /= np.linalg.norm(direction)
        side = np.cross(normal, direction)
        side *= rng.uniform(0.000032,0.000073)/max(np.linalg.norm(side),1.e-9)
        pigment = list(rng.uniform(0.14,0.39) * np.array([1.0, 0.75, 0.63]))
        start = point - normal*0.000026
        end = point + direction*rng.uniform(0.00045,0.00152)
        for p in (start-side, start+side, end+0.24*side, end-0.24*side):
            vertices.append((p.tolist(), weight, 'beard', 'Solid', 1., pigment))
        indices.extend((base,base+1,base+2, base,base+2,base+3))

"""Match the moving lids, ocular pigment and brows to each fitted head."""
import math
from typing import NamedTuple


# Bind-pose measurements in mm, shared with the close-up eye sectors.
PUPIL = 1.85
LIMBUS = 5.75
# Soft tissue of the inner corner. It stays with the canthus, like the
# white, but keeps its own relief, pigment and material.
CANTHAL = ("eye.caruncle.", "eye.plica.")


class Orbit(NamedTuple):
    # Bind millimetres. Width converts local horizontal measurements to
    # the actual head, span is measured before that scale.
    center: float = 33.40
    height: float = 1658.24
    width: float = 1.
    span: float = 14.85
    temple: float = 0.

    @property
    def pivot(self):
        return self.center + .60*self.width

    def lateral(self, x):
        reach = abs(x)*1000 - self.pivot
        extent = self.width*self.span
        # The temple sculpt shifts the lateral corner away from the
        # design span. Match the measured edge for the last third.
        turn = max(0., min(1., 3*reach/extent - 2))
        return max(-1., min(1., reach/(extent + self.temple*turn)))

    def local(self, x, y):
        return (abs(x)*1000-self.center)/self.width, y*1000-self.height


orbit = Orbit()


def fit_orbits(vertices):
    """Fit the generator's eye frame before building UVs, normals and controls."""
    global orbit
    limbus = [(abs(p[0])*1000, p[1]*1000) for p, _, part, *_ in vertices
              if part.startswith("iris.limbus.")]
    # Only the white spans the aperture. The caruncle continues past it.
    white = [abs(p[0])*1000 for p, _, part, *_ in vertices if part in ("eye.L", "eye.R")]
    inner = min(white)
    x, y = zip(*limbus)
    # The temple sculpt moves the far corner. Use the untouched nasal
    # points to recover the scale once we know which aperture was used.
    estimate = (max(x)-min(x))/(2*LIMBUS)
    span = 15.15 if (min(x)-inner)/estimate + LIMBUS + .60 > 15. else 14.85
    width = (min(x)-inner)/(span - .60 - LIMBUS)
    temple = max(white) - inner - 2*span*width
    orbit = Orbit(min(x) + width*LIMBUS, (min(y)+max(y))*.5, width, span, temple)


def _falloff(distance):
    return math.exp(-distance * distance)


def _margin(x, y, upper):
    """Distance from the lash bed in millimetres, positive onto the lid."""
    u = orbit.lateral(x)
    _, rim = _lid_profile(u, 1 if x > 0 else -1, upper, True)
    return u, (1 if upper else -1) * (1000*y - rim)


def shade(part, slot, x, y, z, shade, closeup=False):
    """Return linear color multipliers in the neutral, Y-up bind pose."""
    r, g, b = shade
    horizontal = abs(x) * 1000
    if closeup and ".wet.tear." in part:
        # The clear film has no pigment of its own.
        return shade
    if closeup and part.startswith("eye.caruncle."):
        # Both margins close over the tear lake and shade its ends.
        _, top = _margin(x, y, True)
        _, bottom = _margin(x, y, False)
        light = .86 - .24*_falloff(top / .85) - .18*_falloff(bottom / .70)
        return r*light, g*light, b*light
    if closeup and part.startswith("eyelid.") and slot == "Skin":
        upper = part.startswith("eyelid.T.")
        u, d = _margin(x, y, upper)
        arc = (1 - u*u)**0.48
        flush = _falloff(d / 1.72) * arc
        if upper:
            fullness = 13.*(orbit.width - 1.) + (.12 if orbit.span > 15. else 0.)
            fold = 4.34 + .86*u - .56*u*u + math.copysign(.19, x) - 1.35*fullness
            crease = _falloff((d - fold) / 1.08)
            shadow = arc * (0.29 * crease + 0.36 * _falloff(d / 1.33))
        else:
            crease = _falloff((d - 3.97 - 0.64*u) / 1.17)
            shadow = arc * (0.19 * crease + 0.23 * _falloff(d / 1.34))
        return (r * (1 + 0.12 * flush - shadow),
                g * (1 - 0.17 * flush - shadow),
                b * (1 - 0.14 * flush - shadow))
    if closeup and part.startswith(("eyelid.T.wet.", "eyelid.B.wet.")):
        # Keep the wet return distinct from the darker lash band. Both
        # margins turn into a warmer, shaded pocket at either canthus.
        u = orbit.lateral(x)
        ends = _falloff((u + .96)/.23) + _falloff((u - .96)/.24)
        light = (.74 if part.startswith("eyelid.T.") else .94) - .12*ends
        return r*light, g*(light-.03-.05*ends), b*(light-.01-.03*ends)
    if closeup and part.startswith("eye.") and slot == "Solid":
        # The fold beside the caruncle shades as the white it grows from.
        # Measure against the two curved margins. The canthi close down the
        # aperture and the lower tear lake gathers a little reflected red.
        u, top = _margin(x, y, True)
        _, bottom = _margin(x, y, False)
        inner = _falloff((u + 0.95) / 0.25)
        outer = _falloff((u - 0.96) / 0.28)
        lake = _falloff(bottom / 0.96)
        # The generator already darkens the cap near its rim. Preserve
        # the diffuse bounce under the top lid and the warm lower edge.
        shade = (0.89 - 0.26 * _falloff(top / 1.86) - 0.16 * lake
                 - 0.13 * _falloff(top / 4.70) - 0.19 * outer - 0.08 * inner)
        flush = 0.22 * inner + 0.18 * outer + 0.09 * lake
        return (r * shade * (1.045 + 0.25 * flush),
                g * shade * (1.00 - 0.75 * flush),
                b * shade * (0.95 - 0.64 * flush))
    if part.startswith("brow."):
        # The coarser hair at the arch tapers into finer, sparser ends.
        root = _falloff((horizontal - 12) / 7.5)
        tail = _falloff((horizontal - 61) / 9)
        ends = 0.58 * root + tail
        if closeup and slot == "Hair":
            # Stay continuous through the inner fan. Let the fine hairs
            # lose contrast towards both ends of the brow.
            lift = 1. + .73*ends
            return r*lift, g*lift, b*lift
        if slot == "Hair":
            grain = math.sin(2031 * x + 3145 * y - 812 * z)
            lift = 1 + ends * (0.86 + 0.14 * grain)
            return r * lift, g * lift, b * lift
        if slot == "Skin":
            # Blend the base patch into the surrounding skin near the temples.
            return tuple(c + (1 - c) * (0.08 + 0.42 * ends) for c in shade)

    # The signed distance along either eye starts at the nose and runs
    # outward. The corners already carry baked shadow and some redness.
    u = (horizontal - 34) / 15.5
    inner = _falloff((u + 1) / 0.27)
    outer = _falloff((u - 1) / 0.31)
    ends = inner + outer
    if part.startswith("eye.") and slot == "Solid":
        # Soften the bright sclera toward the tear lake and lateral corner.
        return (r * (0.91 - 0.07 * outer + 0.04 * inner),
                g * (0.92 - 0.14 * outer - 0.20 * inner),
                b * (0.94 - 0.12 * outer - 0.16 * inner))

    if part.startswith("eyelid."):
        upper = part.startswith("eyelid.T.")
        if slot == "Solid":
            if upper:
                # Ease the lash line into the pink inner canthus.
                fade = 0.10 + 0.47 * inner + 0.16 * outer
                return tuple(c + (t - c) * fade for c, t in zip(shade, (0.16, 0.062, 0.035)))
            return r * (0.94 - 0.14 * ends), g * (0.91 - 0.17 * ends), b * (0.93 - 0.13 * ends)
        if slot == "Skin":
            arc = max(0, 1 - u * u)
            margin = 1657.75 + 1.37 * u + (4.36 if upper else -4.17) * arc
            tint = _falloff((y * 1000 - margin) / 2.2) * (0.65 + 0.35 * inner)
            return r * (1 + 0.06 * tint), g * (1 - 0.11 * tint), b * (1 - 0.07 * tint)
    return r, g, b


def ocular_uv(x, y):
    """Two 32 × 16 mm anterior projections, carried by the moving eye."""
    half = 0.5 if x > 0 else 0.
    dx, dy = orbit.local(x, y)
    u, v = dx / 32. + .5, dy / 16. + .5
    return half + 0.5 * min(0.998, max(0.002, u)), min(0.996, max(0.004, v))


def ocular_pigment(identity=0):
    """Bind-space iris fibres and conjunctival vessels below the clear coat."""
    import bpy
    import numpy as np

    # Each half runs nasal to temporal. The exposed eye spans less than
    # thirty millimetres. Keep small branches under a tenth of a millimetre.
    y, x = (np.mgrid[:256, :512] + 0.5) / 16.
    x, y = x - 16., y - 8.
    radius = np.hypot(x, y)
    angle = np.arctan2(x, y)
    pixels = np.ones((256, 1024, 4), dtype=np.float32)
    whites = np.ones_like(pixels)
    for index in range(2):
        # A stable identity keeps the same crypts on re-export. Separate
        # the vessel stream so changes to the iris leave the sclera intact.
        rng = np.random.default_rng((2303, identity, index))
        veins = np.random.default_rng((8039, identity, index))
        turn = rng.uniform(-np.pi, np.pi)
        side = pixels[:, 512*index:512*(index+1), :3]
        # Partial rings and radial striations surround a smooth pupil.
        phase = (angle + turn + 0.026 * np.sin(15*angle + radius + turn)
                 + 0.008 * np.sin(22*angle - 3.2*radius))
        fibres = sum(np.cos(n*phase + rng.uniform(0., 6.28) + radius*rng.uniform(-2., 2.))
                     for n in (51, 68, 87, 115, 135))
        ridge = np.sin(17*radius + np.cos(7*angle+index)) * np.exp(-((radius-4.6)/0.56)**2)
        # The collarette is scalloped and interrupted. Broad sectors of
        # pigment and short pale streaks break up the darker outer zone.
        collar = (2.96 + 0.13*np.sin(19*angle+turn) + 0.075*np.sin(11*angle-1.3*turn)
                  + 0.14*np.cos(5*angle+2*turn))
        inner = np.exp(-((radius - collar)/0.47)**2)
        sector = np.cos(5*phase + index) + 0.52*np.cos(13*angle - radius)
        fleck = np.maximum(0., np.sin(37*phase+index) + 0.63*np.cos(18*phase+radius) - 0.88)
        # Irregular dark crypts interrupt the fine fibres around the collar.
        pits = np.zeros_like(radius)
        for theta in rng.uniform(-np.pi, np.pi, 36):
            rx = x*np.sin(theta) + y*np.cos(theta) - rng.uniform(2.7, 3.95)
            ry = x*np.cos(theta) - y*np.sin(theta)
            pits += np.exp(-(rx/rng.uniform(0.14, 0.42))**2 - (ry/rng.uniform(0.07, 0.18))**2)
        # Long pigment sectors interrupt the fine spokes. Fibres lose
        # contrast as they run under the translucent edge of the cornea.
        patches = np.zeros_like(radius)
        for n in (3, 7, 11, 17):
            patches += np.sin(n*phase + rng.uniform(-np.pi, np.pi) + radius*rng.uniform(-1., 1.))
        clear = np.clip((LIMBUS-radius)/1.05, 0., 1.)
        stroma = (0.81 + 0.036*patches + 0.032*sector
                  + clear*(0.045*fibres + 0.05*ridge + 0.23*fleck*inner - 0.32*pits))
        ring = (radius > PUPIL) & (radius < LIMBUS)
        colour = (stroma[ring, None]*(0.98, 1., 0.98)
                  + inner[ring, None]*(0.12, -0.015, -0.15)
                  + sector[ring, None]*(0.02, -0.01, -0.025))
        side[ring] = np.clip(colour, 0.31, 1.)

        # Branches converge from the canthi and thin out before the limbus.
        # Work one column at a time so their width stays subpixel at the tips.
        vessels = np.zeros_like(x)
        for sign in (-1, 1):
            for root in veins.uniform(-4., 3.7, 8):
                length = veins.uniform(3.8, 8.6)
                slope = veins.uniform(-0.28, 0.28)
                distance = 15. - sign*x[0]
                wobble = veins.uniform(0., 6.28)
                mid = root + slope*distance + 0.19*np.sin(wobble + distance*1.57)
                mid += 0.07*np.sin(4.7*distance + wobble)
                for fork in (False, True):
                    start = veins.uniform(1.5, 3.4) if fork else 0.
                    t = np.clip((distance-start)/(length-start), 0., 1.)
                    branch = mid + veins.uniform(-1.6, 1.6)*t if fork else mid
                    width = (0.038 if fork else 0.062) * (1. - 0.44*t)
                    weight = (distance >= start) * (1. - t)**0.65
                    vessels = np.maximum(vessels, np.exp(-((y-branch)/width)**2)*weight)
        # The cap moves over the conjunctiva when gaze changes. Only the
        # cap may carry a limbal ring or radial fibres. A stationary copy
        # on the underlying white would emerge behind a turned iris.
        redness = vessels + 0.38 * (x/16.)**4
        whites[:, index*512:(index+1)*512, :3] = (
            1. - redness[:, :, None]*(0.06, 0.40, 0.35))

    def pack(name, data):
        image = bpy.data.images.new(name, width=1024, height=256, alpha=False)
        image.colorspace_settings.name = "sRGB"
        image.pixels.foreach_set(data.ravel())
        image.update()
        image.pack()
        return image

    return {"Iris": pack("Ocular pigment", pixels),
            "Tear film": pack("Conjunctival vessels", whites)}


def wet_surface(shader, slot, closeup=False):
    """The clear layer follows the dome normals, including over the pupil."""
    if closeup:
        # Keep a narrow highlight on the curved tear bead, a softer one
        # over the iris and only a broad response on the conjunctiva.
        layers = {
            # tissue roughness, base specular, coat weight, coat roughness
            "Iris": (0.50, 0.025, 0.47, 0.092),
            "Tear film": (0.46, 0.11, 0.21, 0.245),
            "Lid meniscus": (0.35, 0.075, 0.73, 0.065),
            "Canthal tissue": (0.46, 0.10, 0.30, 0.12),
        }
    else:
        layers = {"Iris": (0.32, 0.13, 1.0, 0.074), "Tear film": (0.44, 0.13, 0.64, 0.13)}
    if slot in layers:
        rough, spec, coat, spread = layers[slot]
        shader.inputs["Roughness"].default_value = rough
        shader.inputs["Specular IOR Level"].default_value = spec
        shader.inputs["Coat Weight"].default_value = coat
        shader.inputs["Coat IOR"].default_value = 1.376 if slot == "Iris" else 1.336
        shader.inputs["Coat Roughness"].default_value = spread


def canthal_surface(material, slot):
    """Moist tissue of the inner corner, and the clear line of tears."""
    tree = material.node_tree
    shader = tree.nodes["Principled BSDF"]
    if slot == "Canthal tissue":
        # A random walk leaks through these thin, open sheets and bleaches
        # them. Diffusion keeps the vascular colour of the mound and fold.
        shader.subsurface_method = "BURLEY"
        shader.inputs["Subsurface Weight"].default_value = .85
        shader.inputs["Subsurface Radius"].default_value = (1., .30, .18)
        shader.inputs["Subsurface Scale"].default_value = .0006
        # Glandular grain interrupts the film into small glints.
        grain = tree.nodes.new("ShaderNodeTexNoise")
        grain.name = grain.label = "Glandular grain"
        grain.inputs["Scale"].default_value = 5200
        grain.inputs["Detail"].default_value = 3.
        where = tree.nodes.new("ShaderNodeTexCoord")
        tree.links.new(where.outputs["Object"], grain.inputs["Vector"])
        relief = tree.nodes.new("ShaderNodeBump")
        relief.inputs["Strength"].default_value = .12
        relief.inputs["Distance"].default_value = .00009
        tree.links.new(grain.outputs["Fac"], relief.inputs["Height"])
        tree.links.new(relief.outputs["Normal"], shader.inputs["Normal"])
        tree.links.new(relief.outputs["Normal"], shader.inputs["Coat Normal"])
    elif slot == "Tear line":
        # Light passes through the film. Only its mirror image shows, as
        # a thin line where the curved surface faces a lamp or the sky.
        shader.inputs["Roughness"].default_value = .035
        clear = tree.nodes.new("ShaderNodeBsdfTransparent")
        gloss = tree.nodes.new("ShaderNodeBsdfGlossy")
        gloss.inputs["Roughness"].default_value = .035
        fresnel = tree.nodes.new("ShaderNodeFresnel")
        fresnel.inputs["IOR"].default_value = 1.336
        # The fillet turns edge-on where it meets the lid. Cap its mirror
        # there, or an unlit room draws the line black.
        limit = tree.nodes.new("ShaderNodeMath")
        limit.operation = "MINIMUM"
        limit.inputs[1].default_value = .16
        tree.links.new(fresnel.outputs["Fac"], limit.inputs[0])
        film = tree.nodes.new("ShaderNodeMixShader")
        film.name = film.label = "Clear film"
        tree.links.new(limit.outputs["Value"], film.inputs["Fac"])
        tree.links.new(clear.outputs["BSDF"], film.inputs[1])
        tree.links.new(gloss.outputs["BSDF"], film.inputs[2])
        tree.links.new(film.outputs["Shader"], tree.nodes["Material Output"].inputs["Surface"])
        # A clear film must not throw a solid shadow on the eye beneath it.
        material.use_transparent_shadow = True


def margin_dryness(mesh, vertices):
    """Mark the lid shelf from moist lining (0) to skin at the lashes (1).

    The front row of the shelf shares the skin edge of the lid, so the
    distance to that skin says how far back a point lies on the shelf.
    """
    from mathutils.kdtree import KDTree
    skin = [v[0] for v in vertices if v[2].startswith("eyelid.") and v[3] == "Skin"]
    tree = KDTree(len(skin))
    for i, p in enumerate(skin):
        tree.insert(p, i)
    tree.balance()
    values = [0.] * len(vertices)
    for i, (p, _, part, *_) in enumerate(vertices):
        if part.startswith(("eyelid.T.wet.", "eyelid.B.wet.")) and ".wet.tear." not in part:
            # Skin for the first tenth of a millimetre, lining past 0.85 mm.
            t = min(1., max(0., 1. - (tree.find(p)[2]*1000 - .10) / .75))
            values[i] = t*t*(3. - 2.*t)
    mesh.attributes.new("Margin dryness", "FLOAT", "POINT").data.foreach_set("value", values)


def margin_surface(material):
    """Wet lining beside the eye, skin toward the lashes, glands between."""
    tree = material.node_tree
    shader = tree.nodes["Principled BSDF"]
    dry = tree.nodes.new("ShaderNodeAttribute")
    dry.name = dry.label = "Margin dryness"
    dry.attribute_name = "Margin dryness"

    def blend(low, high, start=0., end=1., source=None):
        node = tree.nodes.new("ShaderNodeMapRange")
        node.interpolation_type = "SMOOTHSTEP"
        for name, value in (("From Min", start), ("From Max", end), ("To Min", low), ("To Max", high)):
            node.inputs[name].default_value = value
        tree.links.new(source or dry.outputs["Fac"], node.inputs["Value"])
        return node.outputs["Result"]

    # The lining is wet, and oil from the glands keeps the rest of the
    # shelf and its rounded front border moist. A flat shelf mirrors the
    # brow, so the light is caught where the border turns into the skin.
    for name, wet, skin in (("Roughness", .35, .42), ("Coat Weight", .73, .55),
                            ("Coat Roughness", .065, .12), ("Specular IOR Level", .075, .14)):
        tree.links.new(blend(wet, skin, .45, .98), shader.inputs[name])

    def math_node(operation, *sources):
        node = tree.nodes.new("ShaderNodeMath")
        node.operation = operation
        for socket, source in zip(node.inputs, sources):
            if isinstance(source, float):
                socket.default_value = source
            else:
                tree.links.new(source, socket)
        return node.outputs["Value"]

    # The oil glands open in one row just in front of the lining, about
    # one a millimetre. They sit flush and show only as faint yellowish
    # spots. Their spacing wanders, and many are too faint to see.
    where = tree.nodes.new("ShaderNodeTexCoord")
    axes = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(where.outputs["Object"], axes.inputs["Vector"])
    # A film never lies even. It pools and thins along the lid, which
    # breaks the highlight into pieces of different sharpness.
    film = tree.nodes.new("ShaderNodeTexNoise")
    film.name = film.label = "Film thickness"
    film.inputs["Scale"].default_value = 1100.
    film.inputs["Detail"].default_value = 2.
    tree.links.new(where.outputs["Object"], film.inputs["Vector"])
    spread = shader.inputs["Coat Roughness"].links[0].from_socket
    uneven = blend(-.02, .11, .30, .72, film.outputs["Fac"])
    tree.links.new(math_node("ADD", spread, uneven), shader.inputs["Coat Roughness"])
    ripple = tree.nodes.new("ShaderNodeBump")
    ripple.inputs["Strength"].default_value = .3
    ripple.inputs["Distance"].default_value = .00004
    tree.links.new(film.outputs["Fac"], ripple.inputs["Height"])
    tree.links.new(ripple.outputs["Normal"], shader.inputs["Coat Normal"])
    amount = shader.inputs["Coat Weight"].links[0].from_socket
    patchy = blend(.35, 1., .35, .65, film.outputs["Fac"])
    tree.links.new(math_node("MULTIPLY", amount, patchy), shader.inputs["Coat Weight"])
    drift = tree.nodes.new("ShaderNodeTexNoise")
    drift.noise_dimensions = "1D"
    drift.inputs["Scale"].default_value = 1400.
    drift.inputs["Detail"].default_value = 0.
    tree.links.new(axes.outputs["X"], drift.inputs["W"])
    phase = math_node("ADD", math_node("MULTIPLY", axes.outputs["X"], 2.*math.pi / .00095),
                      math_node("MULTIPLY", drift.outputs["Fac"], 2.5))
    spot = blend(0., 1., .92, .995, math_node("COSINE", phase))
    some = tree.nodes.new("ShaderNodeTexNoise")
    some.noise_dimensions = "1D"
    some.inputs["Scale"].default_value = 620.
    some.inputs["Detail"].default_value = 0.
    tree.links.new(axes.outputs["X"], some.inputs["W"])
    open_ones = blend(0., 1., .40, .62, some.outputs["Fac"])
    row = math_node("MULTIPLY", blend(0., 1., .04, .08), blend(1., 0., .14, .22))
    gland = math_node("MULTIPLY", math_node("MULTIPLY", spot, row), open_ones)
    tree.nodes[-1].name = tree.nodes[-1].label = "Gland openings"
    base = shader.inputs["Base Color"].links[0].from_socket
    oil = tree.nodes.new("ShaderNodeMixRGB")
    oil.name = oil.label = "Gland oil"
    # Scene colours are linear, so tint the shelf's own colour: a fixed
    # pale colour turns white on dark skin.
    oil.blend_type = "MULTIPLY"
    oil.inputs[2].default_value = (1.50, 1.30, .74, 1.)
    tree.links.new(gland, oil.inputs[0])
    tree.links.new(base, oil.inputs[1])
    tree.links.new(oil.outputs[0], shader.inputs["Base Color"])


def iris_pigment(x, y, closeup=False):
    """Radial variations in the iris. Keep the colour independent of the light."""
    dx, dy = abs(x) * 1000 - 33.68, y * 1000 - 1658.20
    if closeup:
        dx, dy = orbit.local(x, y)
    angle = math.atan2(dy, dx)
    radius = math.hypot(dx, dy)
    if closeup:
        if radius <= PUPIL + 0.005:
            return 0.016, 0.017, 0.024
        theta = math.atan2(dx if x > 0 else -dx, dy)
        warp = math.sin(19 * theta + math.copysign(1., x)) + 0.56 * math.cos(31 * theta)
        collarette = _falloff((radius - 2.96 - 0.15 * warp) / 0.48)
        fibres = (0.10 * math.sin(31 * theta + radius * 1.27 + 0.51 * warp)
                  + 0.072 * math.cos(13 * theta - radius * 1.69) + 0.04 * warp
                  + 0.055 * math.cos(43 * theta + 0.78 * warp - 0.82 * radius))
        ruff = 1 - 0.54 * _falloff((radius - PUPIL - 0.04*warp) / 0.30)
        limbus = 1 - 0.74 * _falloff((radius - LIMBUS + 0.07*warp) / 0.64)
        value = (0.72 + fibres) * ruff * limbus * (1 - 0.38 * dy / LIMBUS)
        return tuple(value * (base + shift * collarette) for base, shift in
                     ((0.94, 0.24), (0.98, 0.04), (1.0, -0.09)))
    if radius <= 2.29:
        return 0.021, 0.020, 0.037
    phase = angle + 0.023 * math.sin(11 * angle + radius * 1.5)
    fibres = (0.22 * math.sin(31 * phase) + 0.13 * math.sin(17 * phase + radius * 0.35)
              + 0.17 * math.cos(9 * angle - 0.37 * radius))
    collarette = _falloff((radius - 3.04 - 0.19 * math.sin(9 * angle)) / 0.59)
    limbus = 1 - 0.82 * _falloff((radius - 5.95) / 0.64)
    pigment = (1.03 + fibres) * limbus * (1 - 0.36 * dy / 6)
    return tuple(pigment * (base + shift * collarette) for base, shift in
                 ((1.03, 0.72), (1.04, 0.12), (0.92, -0.28)))


def _lid_profile(u, sign, upper, closeup):
    if closeup:
        # Same profile as the bind-space aperture in fitted_eye.
        lake = _falloff((u + .98) / .14)
        corner = orbit.height - .71 + .94*u + .12*sign - .18*lake
        if upper:
            height = (4.88 - 1.84*u - .68*u*u - .06*sign
                      - 1.46*_falloff((u + .785) / .209)
                      + (.20 + .08*sign)*_falloff((u + .24) / .265)
                      - .30*_falloff((u - .52) / .255))
        else:
            height = (-4.21 - 1.32*u + .44*u*u + .03*sign
                      + .32*_falloff((u + .70) / .18)
                      - .12*_falloff((u - .43) / .31))
        scale = 1.02 if orbit.span > 15. else 1.
        return corner, corner + scale*height * (1 - u*u)**(.70 - .115*u - .22*lake)
    arc = (1 - u*u)**0.77
    corner = 1657.65 + 1.32*u + 0.18*sign - 0.48*_falloff((u+0.86)/0.11)
    height = 4.49 - 2.00*u - 0.70*u*u - 0.17*sign if upper else -3.89 - 2.10*u + 0.39*u*u
    return corner, corner + height * arc


def _globe_depth(dx, dy):
    """Depth in mm relative to the scleral centre, matching fitted_eye."""
    d = math.hypot(dx, dy)
    foot = min(d, 8.5)
    depth = math.sqrt(13.5**2 - foot**2)
    if d > foot:
        # Continue the sclera tangentially into the corners. The medial
        # conjunctiva flattens into the tear lake.
        run = d - foot
        ease = 1. + .28*run if dx < 0 else 1.
        return depth - foot/depth * run/ease
    if d >= LIMBUS:
        return depth
    # Continue the two spherical caps at the limbus. The small clearance
    # for the moving iris is already built into the resting lid thickness.
    return (math.sqrt(13.5**2 - LIMBUS**2) + math.sqrt(8.5**2 - d**2)
            - math.sqrt(8.5**2 - LIMBUS**2))


def _lid_roll(x, y, upper, travel, follow):
    """Depth change for a signed vertical movement in mm over the globe."""
    if follow <= 0.:
        return 0.
    # Move the entire thickness with its margin, then ease out over the
    # fold. Measuring each row at its own height would shear the wet edge.
    dx, dy = orbit.local(x, y)
    _, offset = _margin(x, y, upper)
    dy -= offset if upper else -offset
    return follow * (_globe_depth(dx, dy + travel/follow) - _globe_depth(dx, dy))


def lid_motion(x, y, part, closeup=False):
    """Close the two margins to a common arc while the orbit stays in place."""
    sign = 1 if x > 0 else -1
    side = part[-1]
    u = orbit.lateral(x) if closeup else min(1, max(-1, (abs(x) * 1000 - 34) / 14.85))
    arc = (1 - u*u)**0.77
    upper = part.startswith("eyelid.T.")
    corner, margin = _lid_profile(u, sign, upper, closeup)
    if part.startswith("eyelid."):
        distance = abs(y*1000 - margin)
        follow = _falloff(max(0, distance - 1.2) / (5.5 if upper else 6.1))
        seam = corner - 0.95*arc
        # Close with a small overlap at the wet edge. Preserve lid thickness
        # and the sweep of the lashes instead of flattening them to a line.
        if closeup:
            contact = min(1., max(0., (1 - u*u) / (0.055 + 0.15*max(0., distance - 0.6))))
            follow *= contact * contact * (3 - 2 * contact)
        travel = (seam-margin + (-0.14 if upper else 0.14)*arc) * follow
        if closeup:
            # Sculpting the temple moves the outer rim laterally. Close
            # this thin strip from its actual margin height, easing back
            # to the analytic profile beyond the first eyelid roll.
            lateral = min(1., max(0., (u - 0.62) / 0.16))
            travel -= .90 * (y*1000 - margin) * lateral * _falloff((distance / 0.45)**2) * follow
            outward = _lid_roll(x, y, upper, travel, follow)
            if upper:
                # The linear key cuts a chord through the cornea at mid
                # blink. Allow half the approximate sag of that chord
                # at full travel, inside the wet rim's overlap.
                outward += travel*travel / (16.*8.5)
        else:
            outward = .98*arc*follow
        yield "Blink." + side, (0., .001*travel, .001*outward)
        if closeup:
            # Follow the travelling corneal bulge. A lateral glance lifts
            # the margin on the advancing side and relaxes it behind the
            # iris. Fade the lift outside the cornea and along the fold.
            dx, dy = orbit.local(x, y)
            contact = _falloff((dx*dx + dy*dy) / 47.) * follow
            yield "Gaze horizontal", (0, 0, sign * 0.00026 * dx * contact)
        # Keep both edges together when blinking into a vertical look.
        vertical = (0.00084 if upper else 0.00078) if closeup else (0.00115 if upper else 0.00056)
        yield "Gaze vertical", (0, vertical*arc*follow, 0)
    elif not closeup:
        yield "Blink." + side, (0, (corner*0.001-y)*0.999, -0.007)
    if part.startswith("iris."):
        dx, dy = abs(x)-0.03368, y-1.65820
        if closeup:
            dx, dy = (v*.001 for v in orbit.local(x, y))
            # Rotate the dome about the globe, using an infinitesimal
            # rotation for each signed control. The rim travels less than
            # the pole and depth reverses cleanly across the optical axis.
            radius = math.sqrt(max(0., .0085**2-dx*dx-dy*dy))
            lever = .00610 + radius
            yaw, pitch = .00324/.01460, .00255/.01460
            yield "Gaze horizontal", (yaw*lever*orbit.width, 0, -yaw*sign*dx)
            yield "Gaze vertical", (0, pitch*lever, -pitch*dy)
            yield "Iris size", (sign*dx*.22*orbit.width, dy*.22, -.00056*(dx*dx+dy*dy)/.00575**2)
            return
        # First-order displacement along the tangent of the eye surface.
        yield "Gaze horizontal", (0.00385, 0, 0.00385*sign*(-0.13-52*dx))
        yield "Gaze vertical", (0, 0.00335, -0.00335*62*dy)
        radius = 0.00608
        yield "Iris size", (sign*dx*0.22, dy*0.22, -0.00037*(dx*dx+dy*dy)/radius**2)


def _rim_support(pos, part, slot, smile_motion=None, lip_seal=None, radius=0.0272):
    """Shape-key displacements across the skin side of a welded join, in metres."""
    x, y, z = pos
    a = abs(x)
    sign = 1 if x > 0 else -1

    def ramp(start, end, value):
        t = min(1., max(0., (value-start)/(end-start)))
        return t*t*(3.-2.*t)

    skin = part in ("head", "nose", "beard")
    if skin and z > 0.02:
        # Preserve full eye sizing and spacing up to the last orbital
        # ring. Attenuate over the bridge, temple, brow and cheek.
        support = (ramp(0., 0.012, a)*ramp(0.079, 0.056, a)
                 * ramp(1.611, 1.632, y)*ramp(1.703, 1.676, y)
                 * ramp(0.02, 0.062, z))
        if support > 0.:
            center = orbit.pivot*.001
            yield "Eye spacing", (0.005*sign, 0., -0.002*a/center), support
            yield "Eye size", ((x-sign*center)*0.20, (y-1.658)*0.25, -0.07*(a-center)), support

    if part.startswith("eyelid."):
        # Pin the supporting skin near each canthus without damping
        # the closing edge. The temple sculpt shifts the lower margin
        # farther from the analytic profile than the upper one (mm).
        upper = part.startswith("eyelid.T.")
        _, distance = _margin(x, y, upper)
        center = orbit.pivot*.001
        allowance = (.034 if upper else .080) if a > center else 0.
        # The posterior edge extends into the opening. Attenuate the
        # outer supporting skin only, or the return pulls off its margin.
        support = ramp(allowance, allowance + (.013 if upper else .04), distance)
        reach = (abs(orbit.lateral(x))-1.) * orbit.span*orbit.width*.001
        strength, start = (.28, -.0009) if a > center else (.33, -.00145)
        corner = strength*ramp(start, -0.00054, reach)*support
        yield "Blink."+part[-1], (0., 0., 0.), corner

    if part.startswith("eyelid.B.") and slot == "Skin" and smile_motion:
        # Carry the raised cheek onto the lower lid below the tear trough.
        yield "Smile."+part[-1], smile_motion(x, y, z), ramp(1.651, 1.639, y)

    if part.startswith("eyelid.T.") and slot == "Skin":
        # Carry the brow over the fold but keep the lash line anchored.
        def zone(v, lo, hi, feather):
            return min(1., max(0., (v-lo)/feather))*min(1., max(0., (hi-v)/feather))

        side = "." + part[-1]
        brow = zone(y, 1.661, 1.704, 0.014)*min(1., a/0.010)
        inner = brow*zone(a, 0.002, 0.043, 0.017)
        outer = brow*zone(a, 0.030, 0.077, 0.019)
        follow = ramp(1.663, 1.673, y)
        yield "Inner brow"+side, (-sign*0.002*inner, 0.008*inner, 0.001*inner), follow
        yield "Outer brow"+side, (sign*0.001*outer, 0.007*outer, 0.), follow

    if part in ("lip.T", "lip.B"):
        # Both rolls must settle at their shared corner.
        key = "Upper lip" if part == "lip.T" else "Lower lip"
        yield key, (0., 0., 0.), ramp(0.012, radius, a)
        if part == "lip.B" and not lip_seal:
            yield "Lower lip down."+("L" if x > 0 else "R"), (0., 0., 0.), ramp(0.020, radius, a)
    # On the shared corner both rolls follow the same cheek field.
    # Independent vertical pulls would tear apart the corner pocket.
    corner = ramp(.68*radius, .89*radius, a) if lip_seal and part in ("lip.T", "lip.B") else 0.
    # Round the zero crossing of the two unilateral pulls over the cheek.
    # A sharp clamp through a long oblique cell can turn it inside out.
    if ((skin and 0.024 < a < 0.038) or corner) and 1.553 <= y <= 1.626 and z > 0.059:
        side = ".L" if x > 0 else ".R"

        def pull(lo, hi, feather, end, width):
            along = min(1., max(0., (y-lo)/feather))*min(1., max(0., (hi-y)/feather))
            d = end-a
            reach = d if d > 0.006 else max(0., d+0.006)**2/0.024
            return along*reach/width

        weight = 1. if skin else corner
        lift = pull(1.581, 1.626, 0.014, 0.032, 0.013)
        lower = pull(1.553, 1.590, 0.016, 0.030, 0.012)
        yield "Sneer"+side, (0., 0.0055*lift, 0.001*lift), weight
        yield "Lower lip down"+side, (sign*0.0015*lower, -0.0055*lower, 0.0006*lower), weight

    if not skin:
        return
    # The commissures carry width, pursing and compression into the
    # surrounding skin. Leave the inner seal and both free edges alone.
    support = (ramp(0.051, radius, a)*ramp(1.553, 1.574, y)
               * ramp(1.613, 1.595, y)*ramp(0.048, 0.087, z))
    if support <= 0.:
        return
    u = min(1., a/radius)
    corner = u**1.7
    seal = max(0., 1.-(a/(radius if lip_seal else 0.026))**2)
    yield "Mouth width", (x*0.19, 0., -0.001*corner), support
    yield "Pucker", (-x*0.28, 0., 0.005*(1.-corner)), support
    line = lip_seal(sign*u) if lip_seal else 1.585
    yield "Lip press", (0., (line-y)*0.57*seal, -0.0007*seal), support
    seam = line if lip_seal else 1.5856 - 0.0023*u*u + 0.00062*sign*u
    lower = ramp(0.002, -0.002, y-seam)
    roll = (0., max(-0.011, min(0.010, y-line))*0.48, 0.001)
    support_roll = support*ramp(radius, 0.012, a)
    yield "Lower lip", roll, support_roll*lower
    yield "Upper lip", roll, support_roll*(1.-lower)
    yield "Jaw open", (0., -0.007*(1.-corner)*lower, 0.), support


def blend_margins(mesh, vertices, detail, lash_rings, smile_motion=None):
    """Continue cheek normals onto the lips and match lid pigment to the orbit."""
    from mathutils.bvhtree import BVHTree
    from mathutils.geometry import barycentric_transform
    from mathutils import Vector

    # Sample the actual cheek surface. Projecting to the nearest vertex
    # produces steps on the coarser rings at the outer canthus.
    faces = [tuple(p.vertices) for p in mesh.polygons
             if vertices[p.vertices[0]][2] in ("head", "nose")]
    points = [v.co.copy() for v in mesh.vertices]
    welded = any(vertices[i][2].startswith("lip.") for face in faces for i in face)
    skin_tree = None if welded else BVHTree.FromPolygons(points, faces, all_triangles=True)
    # Zero leaves the ordinary deforming normals alone. Match only the
    # peripheral vertices to the smooth normal field of the orbit.
    custom = [(0., 0., 0.)] * len(points)
    radius = mesh.get("Lip radius", 0.0272)
    lip_seal = None
    if mesh.get("Fitted seal"):
        from original_skin import lip_seal
    keys = mesh.shape_keys.key_blocks
    expressions = [k.data for k in keys if k.name.startswith((
        "Dimple.", "Smile.", "Cheek lift.", "Inner brow.", "Outer brow.",
        "Squint.", "Jaw open", "Mouth shift", "Mouth width", "Sneer.", "Pucker",
        "Lower lip down.", "Lip press", "Gaze vertical"))]
    for i, (_, _, part, slot, *_) in enumerate(vertices):
        if part.startswith(CANTHAL):
            # The lobes and the fold are lit by their own surface.
            continue
        if part.startswith(("iris.", "eye.")):
            # Match the uninterrupted spherical field in ocular_normals.
            # These points are still in Y-up millimetres after conversion,
            # whereas Blender receives the normal in its Z-up basis.
            x, y, _ = vertices[i][0]
            dx, dy = orbit.local(x, y)
            dx *= 1 if x > 0 else -1
            if part.startswith("iris."):
                dz = math.sqrt(max(0., 8.5**2 - dx*dx - dy*dy))
            else:
                distance = math.hypot(dx, dy)
                foot = min(distance, 8.5)
                ease = 1. + .28*(distance-foot) if dx*x < 0 else 1.
                dz = math.sqrt(13.5**2 - foot*foot)
                if distance > foot:
                    dz *= distance/foot * ease**2
            custom[i] = tuple(Vector((dx/orbit.width, -dz, dy)).normalized())
            continue
        if welded:
            # Shared indices give a continuous normal by construction.
            # Extend controls onto supporting skin instead of searching
            # for a second, uncut surface behind the mobile features.
            for name, (x, y, z), weight in _rim_support(vertices[i][0], part, slot, smile_motion, lip_seal, radius):
                point = keys[name].data[i]
                point.co = point.co.lerp(points[i] + Vector((x, -z, y)), weight)
            continue
        lip = part in ("lip.T", "lip.B")
        if not lip and (slot != "Skin" or not part.startswith("eyelid.")):
            continue
        p, _, face, gap = skin_tree.find_nearest(points[i], 0.002)
        if p is None:
            continue
        tri = faces[face]
        # Lip colour uses a separate dye. Interpolate only its normal,
        # leaving the curved inner returns and the sealing edge untouched.
        if not lip:
            tone = barycentric_transform(p, *(points[j] for j in tri),
                                         *(Vector(detail.data[j].color[:3]) for j in tri))
            mix = min(1., max(0., (gap - 0.00035) / 0.00165))
            current = detail.data[i].color
            tone = tone.lerp(Vector(current[:3]), mix * mix * (3. - 2. * mix))
            detail.data[i].color = (*tone, current[3])
        normal = barycentric_transform(p, *(points[j] for j in tri),
                                       *(mesh.vertices[j].normal for j in tri))
        blend = min(1., gap / (0.00085 if lip else 0.0016))
        blend = blend * blend * (3. - 2. * blend)
        normal = normal.lerp(mesh.vertices[i].normal, blend)
        custom[i] = tuple(normal.normalized())

        # Match displacement, not position, so a smile or squint cannot
        # expose the free edge of the fitted patch. The inner rolls and
        # wet margins still follow their own controls.
        x, y, _ = vertices[i][0]
        if lip:
            distance = abs(y - 1.585) * 1000
        else:
            _, distance = _margin(x, y, part.startswith("eyelid.T."))
        if distance > 2.5 and blend < 1.:
            weight = (1. - blend) * min(1., (distance - 2.5) / 1.8)
            for data in expressions:
                moved = barycentric_transform(p, *(points[j] for j in tri),
                                               *(data[j].co for j in tri))
                data[i].co = data[i].co.lerp(points[i] + (moved - p), weight)
    # The shelf of each lid ends on the skin edge as separate points at
    # the same place. Share one normal there, so the front border lights
    # as a rounded turn and not as a crease.
    from mathutils.kdtree import KDTree
    edge = [i for i, v in enumerate(vertices) if v[2].startswith("eyelid.") and v[3] == "Skin"]
    near = KDTree(len(edge))
    for i in edge:
        near.insert(points[i], i)
    near.balance()
    for i, (_, _, part, *_) in enumerate(vertices):
        if part.startswith(("eyelid.T.wet.", "eyelid.B.wet.")) and ".wet.tear." not in part:
            _, j, gap = near.find(points[i])
            if gap < 2e-6:
                shared = tuple((mesh.vertices[i].normal + mesh.vertices[j].normal).normalized())
                custom[i] = custom[j] = shared
    # The taper at the last section biases area-weighted face normals.
    # Give each triangular section a round cross section in the lighting.
    for ring in lash_rings.reshape(-1, 3):
        center = sum((points[i] for i in ring), Vector()) / 3
        for i in ring:
            custom[i] = tuple((points[i] - center).normalized())
    mesh.normals_split_custom_set_from_vertices(custom)


def smooth_hairs(vertices, indices, prefix):
    """Sample the four game rings as a cubic for close-up interchange."""
    import numpy as np

    ids = np.array([i for i, (_, _, part, slot, *_) in enumerate(vertices)
                    if part.startswith(prefix) and slot == "Hair"], dtype=np.int32)
    if not len(ids) or len(ids) % 12 or np.any(np.diff(ids.reshape(-1, 12), axis=1) != 1):
        raise ValueError("Expected consecutive four-ring hairs")
    guides = ids.reshape(-1, 4, 3)
    xyz = np.array([vertices[i][0] for i in ids]).reshape(-1, 4, 3, 3)
    delta = np.diff(xyz, axis=1)
    tangent = np.concatenate((delta[:, :1], .5*(delta[:, 1:]+delta[:, :-1]), delta[:, -1:]), axis=1)
    # Keep follicle, tip and intermediate guide sections exactly in place.
    rings = np.empty((len(guides), 10, 3), dtype=np.int32)
    rings[:, ::3] = guides
    for step in (1, 2):
        t = step/3.
        shape = (xyz[:, :-1] + (3.-2.*t)*t*t*delta
                 + t*(1.-t)*((1.-t)*tangent[:, :-1] - t*tangent[:, 1:]))
        added = np.arange(len(vertices), len(vertices) + shape.size//3, dtype=np.int32)
        rings[:, step::3] = added.reshape(-1, 3, 3)
        for p, source in zip(shape.reshape(-1, 3), guides[:, :-1].flat):
            vertices.append([p.tolist(), *vertices[source][1:]])

    # Replace only the hair faces in place, then append the extra faces.
    # The game binds the authored skin by triangle index.
    def strips(rows):
        a, c = rows[:, :-1], rows[:, 1:]
        b, d = np.roll(a, -1, axis=2), np.roll(c, -1, axis=2)
        return np.stack((a, b, c, b, d, c), axis=-1).reshape(-1, 3)

    source = np.asarray(indices).reshape(-1, 3)
    mask = np.isin(source[:, 0], ids)
    if not np.array_equal(source[mask], strips(guides)):
        raise ValueError("Hair guide and triangle order disagree")
    faces = strips(rings)
    count = mask.sum()
    source[mask] = faces[:count]
    indices[:] = source.ravel().tolist()
    indices.extend(faces[count:].ravel().tolist())
    return rings


def hair_finish(rings, lashes, identity):
    """Roughness follows the strand from its follicle to its dry tip."""
    import bpy
    import numpy as np

    # A small linear ORM table keeps the same response on interchange.
    # Other parts of the Hair material use the neutral column at UV zero.
    data = np.ones((16, 32, 4), dtype=np.float32)
    data[:, :, 1] = .68
    data[:, :, 2] = 0.
    data[:, 4:28, 1] = (np.linspace(.43, .57, 24)[None, :]
                         + np.linspace(0., .086, 16)[:, None])
    image = bpy.data.images.new("Brow roughness", width=32, height=16, alpha=False)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(data.ravel())
    image.update()
    image.pack()

    samples = {}
    rng = np.random.default_rng((427, identity))
    steps = np.linspace(0., 3., rings.shape[1])
    rows = np.interp(steps, np.arange(4), (1, 5, 10, 14))
    gains = np.interp(steps, np.arange(4), (1.36, .96, 1., 1.43))
    for shaft in rings:
        # Vary the finish between hairs, never across a single ring.
        col = rng.integers(4, 28)
        tone = rng.uniform(.87, 1.14)
        for ring, row, gain in zip(shaft, rows, gains):
            for i in ring:
                samples[i] = (((col+.5)/32, (row+.5)/16), tone*gain)
    # Let light through the finer tips. Sample one roughness
    # column per shaft, with a separate root row for the lash follicles.
    for shaft in lashes:
        col = rng.integers(6, 26)
        for ring, t in zip(shaft, np.linspace(0., 1., len(shaft))):
            for i in ring:
                samples[i] = (((col+.5)/32, (2.5+12.*t)/16), 1.24 + .54*t*t)
    return image, samples


def link_brow_finish(tree, shader, image):
    table = tree.nodes.new("ShaderNodeTexImage")
    table.name = table.label = "Brow roughness"
    table.image = image
    table.location = (-995, -1230)
    split = tree.nodes.new("ShaderNodeSeparateColor")
    split.location = (-635, -1230)
    tree.links.new(table.outputs[0], split.inputs[0])
    tree.links.new(split.outputs[1], shader.inputs["Roughness"])


def _surface_anchors(rest, faces, roots):
    """Return the triangle and barycentric coordinates under each hair."""
    import numpy as np
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    region, local = np.unique(faces, return_inverse=True)
    tree = BVHTree.FromPolygons(rest[region].tolist(), local.reshape(-1, 3).tolist(),
                                all_triangles=True)
    anchors = np.empty((len(roots), 3), np.int32)
    hits = np.empty((len(roots), 3))
    for i, point in enumerate(roots):
        hit, _, face, _ = tree.find_nearest(Vector(point))
        anchors[i] = faces[face]
        hits[i] = hit

    # Tiny triangles at the crease need double precision for their
    # area ratios. Work in coordinates relative to the first corner.
    a, b, c = rest[anchors].astype(float).transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    normal /= np.sum(normal*normal, axis=1)[:, None]
    u = np.sum(np.cross(hits-a, c-a)*normal, axis=1)
    v = np.sum(np.cross(b-a, hits-a)*normal, axis=1)
    return anchors, np.stack((1.-u-v, u, v), axis=1)


def anchor_lash_motion(mesh, vertices, rings):
    """Move each shaft with one patch of lid skin, then roll it on closure."""
    import numpy as np

    mask = np.zeros(len(vertices), np.float32)
    mask[rings] = 1.
    mesh.attributes.new("Lash", 'FLOAT', 'POINT').data.foreach_set("value", mask)

    keys = mesh.shape_keys.key_blocks
    rest = np.empty((len(vertices), 3), np.float32)
    keys[0].data.foreach_get("co", rest.ravel())
    triangles = np.empty((len(mesh.polygons), 3), np.int32)
    mesh.loops.foreach_get("vertex_index", triangles.ravel())
    # Estimate attenuation through one side of the tapered tube. A
    # through-ray intersects two sides. This artistic absorption length
    # gives the thinner lower row and fine tips a lighter cast shadow.
    points = rest[rings]
    centers = points.mean(axis=2)
    radius = np.linalg.norm(points - centers[:, :, None, :], axis=3).mean(axis=2)
    transmission = np.zeros(len(vertices), np.float32)
    transmission[rings] = (0.78 * np.exp(-radius / .000024))[:, :, None]
    mesh.attributes.new("Lash transmission", 'FLOAT', 'POINT').data.foreach_set(
        "value", transmission)

    root = centers[:, 0]
    parts = np.array([vertices[i][2] for i in rings[:, 0, 0]])
    anchors = np.empty((len(rings), 3), np.int32)
    weights = np.empty((len(rings), 3))
    # Restrict the nearest surface to the same lid, excluding the wet strip.
    for part in np.unique(parts):
        skin = np.array([name == part and slot == "Skin"
                         for _, _, name, slot, *_ in vertices])
        faces = triangles[skin[triangles].all(axis=1)]
        which = parts == part
        anchors[which], weights[which] = _surface_anchors(rest, faces, root[which])

    posed = np.empty_like(rest)
    upper = np.char.startswith(parts, "eyelid.T.")
    for key in list(keys)[1:]:
        key.data.foreach_get("co", posed.ravel())
        delta = posed[anchors] - rest[anchors]
        if not np.any(delta) and np.array_equal(posed[rings], rest[rings]):
            continue
        travel = np.einsum("ij,ijk->ik", weights, delta)
        strand = rest[rings] + travel[:, None, None, :]
        if key.name.startswith("Blink."):
            # In Blender the eye looks down -Y. Roll the upper lashes down
            # and the shorter lower ones up, fading with the corner motion.
            angle = np.minimum(1., np.abs(travel[:, 2]) / .0045) * np.where(upper, 1.03, -.23)
            c, s = (fn(angle)[:, None, None] for fn in (np.cos, np.sin))
            offset = rest[rings] - root[:, None, None, :]
            y, z = offset[..., 1], offset[..., 2]
            strand[..., 1] += (c-1.)*y - s*z
            strand[..., 2] += s*y + (c-1.)*z
        posed[rings] = strand
        key.data.foreach_set("co", posed.ravel())


def anchor_brow_motion(mesh, vertices):
    """Bind each brow section to the finished skin deltas in rest space."""
    import numpy as np

    hairs = np.array([i for i, (_, _, part, slot, *_) in enumerate(vertices)
                      if part.startswith("brow.") and slot == "Hair"], dtype=np.int32)
    if not len(hairs):
        return
    # The three vertices of a section travel together to preserve its radius.
    rings = hairs.reshape(-1, 3)
    if np.any(np.diff(rings, axis=1) != 1):
        raise ValueError("Expected triangular brow rings")
    keys = mesh.shape_keys.key_blocks
    rest = np.empty((len(vertices), 3), np.float32)
    keys[0].data.foreach_get("co", rest.ravel())
    x, depth, z = rest.T
    skin = np.array([slot == "Skin" and (part in ("head", "nose")
                     or part.startswith("eyelid.T.")) for _, _, part, slot, *_ in vertices])
    skin &= (z > 1.650) & (z < 1.719) & (depth < -.038)
    triangles = np.empty((len(mesh.polygons), 3), np.int32)
    mesh.loops.foreach_get("vertex_index", triangles.ravel())
    faces = triangles[skin[triangles].all(axis=1)]
    anchors, weights = _surface_anchors(rest, faces, rest[rings].mean(axis=1))

    # The three shape controls used to act on the hairs alone. Carry
    # them through the brow pad and attenuate above the lash line,
    # across the bridge and towards the temple and upper forehead.
    def ramp(lo, hi, values):
        t = np.clip((values-lo)/(hi-lo), 0., 1.)
        return t*t*(3.-2.*t)

    a = np.abs(x)
    center = orbit.pivot * .001
    support = (skin * ramp(.001, .012, a) * ramp(center+.045, center+.023, a)
               * ramp(1.663, 1.678, z) * ramp(1.711, 1.682, z) * ramp(.045, .075, -depth))
    shaped = {}
    for side, sign in (("L", 1), ("R", -1)):
        amount = support * (sign*x > 0)
        shaped["Brow lift."+side] = .011 * amount
        shaped["Brow angle."+side] = .007 * (a-center)/.026 * amount
    shaped["Brow weight"] = .36 * (z-1.678) * support

    # The same barycentric weights apply to every expression and their
    # linear combinations. Transport offsets only, preserving each root's
    # original embed depth and the authored curvature of the free tip.
    posed = np.empty_like(rest)
    for key in list(keys)[1:]:
        key.data.foreach_get("co", posed.ravel())
        if key.name in shaped:
            posed[skin, 2] = rest[skin, 2] + shaped[key.name][skin]
            if key.name == "Brow weight":
                posed[skin, 1] = rest[skin, 1] - .0009 * support[skin]
        delta = posed[anchors] - rest[anchors]
        if key.name not in shaped and not np.any(delta) and np.array_equal(posed[hairs], rest[hairs]):
            continue
        travel = np.einsum("ij,ijk->ik", weights, delta)
        posed[rings] = rest[rings] + travel[:, None, :]
        key.data.foreach_set("co", posed.ravel())

"""Editable facial relief in rest space, added after the game export."""

import math
import numpy as np


def lip_seal(u, exp=math.exp):
    """Signed upper/lower contact curve in metres, shared with the sculpt."""
    def g(center, width):
        return exp(-((u-center)/width)**2)

    return (1.58514 - .00120*u*u + .00034*u + .00027*u*u*u
            - .00042*g(-.027, .21) + .00022*g(.338, .19)
            + .00016*g(-.285, .21) - .00014*g(.74, .18) + .00010*g(-.79, .16))


def lip_border(u, height, span):
    """Follow the fuller lateral rolls while fading before each corner."""
    return height/span + u*u*(.74 + .26*u*u)


def fitted_seal(vertices):
    """Recognize the contour by its two shared corner points in old and new exports."""
    lip = [pos for pos, _, part, *_ in vertices if part == "lip.T"]
    return bool(lip) and all(abs(p[1] - lip_seal(side)) < 0.0001
                             for p, side in ((min(lip), -1.), (max(lip), 1.)))


def _fields(mesh):
    # Bind these fields once so pores and folds move with the shape keys.
    xyz = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", xyz.ravel())
    x, depth, z = xyz.T
    a = np.abs(x)

    def patch(cx, cz, sx, sz):
        return np.exp(-((a - cx) / sx)**2 - ((z - cz) / sz)**2)

    face = np.clip((z - 1.51) / .055, 0, 1) * np.clip((-depth - .019) / .056, 0, 1)
    nose = patch(0, 1.628, .018, .034)
    cheek = patch(.030, 1.627, .020, .021)
    forehead = patch(0, 1.700, .053, .023)
    socket = patch(.033, 1.657, .023, .012)
    # Shrink the pore openings over thin lids and widen them beside the nose.
    radius = .27 + .16 * nose + .11 * cheek + .06 * forehead - .105 * socket
    film = face * (.025 + .105 * nose + .057 * forehead + .039 * cheek)
    lines = face * (.22 * forehead + .39 * patch(.039, 1.644, .027, .009)
                    + .26 * patch(.054, 1.655, .012, .012))
    # Warp the crosswise grain up around the rim of the orbit.
    arc = .0065 * patch(.032, 1.646, .018, .024) + .001 * np.sin(132 * x)
    flow = np.column_stack((.20 * x, .21 * depth, z + arc))
    # Let the vertical furrows die away towards the dry border and corners.
    # Use the same seal curve as the paint layer, before any expression.
    u = np.clip(x / mesh.get("Lip radius", .0272), -1., 1.)
    seal = (1.5856 - .0023*u*u + .00062*u - .00081*np.exp(-(4.7*u)**2)
            + .00037*np.exp(-((np.abs(u)-.31)*5.8)**2))
    if mesh.get("Fitted seal"):
        seal = lip_seal(u, np.exp)
    edge = np.abs(z-seal) / np.where(z > seal, .0083, .0101) + u*u
    if mesh.get("Fitted seal"):
        edge = lip_border(u, np.abs(z-seal), np.where(z > seal, .0088, .0105))
    damp = np.clip((.97 - edge) / .56, 0, 1)
    damp = damp*damp*(3. - 2.*damp)
    for name, data in (("Facial coverage", face), ("Pore radius", radius),
                       ("Lip moisture", damp),
                       ("Surface film", film), ("Fold depth", lines), ("Fold direction", flow)):
        vector = data.ndim == 2
        field = mesh.attributes.get(name)
        if field is None:
            field = mesh.attributes.new(name, "FLOAT_VECTOR" if vector else "FLOAT", "POINT")
        field.data.foreach_set("vector" if vector else "value", data.ravel())


class _Graph:
    def __init__(self, material):
        self.nodes = material.node_tree.nodes
        self.link = material.node_tree.links.new
        self.shader = self.nodes["Principled BSDF"].inputs

    def node(self, kind, name, x, y):
        node = self.nodes.get(name) or self.nodes.new("ShaderNode" + kind)
        node.name = node.label = name
        node.location = (x, y)
        return node

    def field(self, name, x, y, channel="Fac"):
        node = self.node("Attribute", name, x, y)
        node.attribute_name = name
        return node.outputs[channel]

    def math(self, name, op, x, y, *args):
        node = self.node("Math", name, x, y)
        node.operation = op
        for socket, value in zip(node.inputs, args):
            if isinstance(value, float):
                socket.default_value = value
            else:
                self.link(value, socket)
        return node.outputs[0]

    def groove(self, name, source, x, y, floor, rim):
        # Soft walls avoid hard rings around subpixel depressions.
        node = self.node("ValToRGB", name, x, y)
        ramp = node.color_ramp
        ramp.interpolation = "EASE"
        ramp.elements[0].position = floor
        ramp.elements[0].color = (1., 1., 1., 1.)
        ramp.elements[1].position = rim
        ramp.elements[1].color = (0., 0., 0., 1.)
        self.link(source, node.inputs[0])
        return node.outputs[0]


def apply(mesh, skin_mat, lip_mat):
    """Layer facial relief over the existing close-up materials in place."""
    _fields(mesh)
    g = _Graph(skin_mat)
    face = g.field("Facial coverage", -2040, 1220)
    # Leave the hand and body inputs unchanged. On the face the vascular
    # field supplies colour and the existing regional oil map sets gloss.
    pigment = g.math("Body pigment grain", "MULTIPLY_ADD", -1770, 1220, face, -.21, .21)
    g.link(pigment, g.nodes["Local color variation"].inputs[0])
    grain = g.math("Body roughness grain", "MULTIPLY_ADD", -1770, 1020, face, -.15, .15)
    g.link(grain, g.nodes["Pore roughness"].inputs[1])

    cells = g.node("TexVoronoi", "Pore centres", -2040, -2470)
    cells.inputs["Scale"].default_value = 1030.
    g.link(g.nodes["Rest metres"].outputs[0], cells.inputs["Vector"])
    radius = g.field("Pore radius", -2040, -2910)
    distance = g.math("Pore profile", "DIVIDE", -1780, -2470, cells.outputs["Distance"], radius)
    pits = g.groove("Recessed pores", distance, -1550, -2470, .05, 1.)
    pits = g.math("Facial pores", "MULTIPLY", -1200, -2470, pits, face)

    flow = g.field("Fold direction", -2040, -3130, "Vector")
    lines = g.node("TexNoise", "Orbital and forehead lines", -1780, -3130)
    lines.inputs["Scale"].default_value = 790.
    lines.inputs["Detail"].default_value = 1.4
    lines.inputs["Distortion"].default_value = .23
    g.link(flow, lines.inputs["Vector"])
    folds = g.groove("Fine folds", lines.outputs["Fac"], -1550, -3130, .31, .51)
    depth = g.field("Fold depth", -1480, -3410)
    creases = g.math("Fold relief", "MULTIPLY", -1200, -3130, folds, depth)
    # The existing bump spans ~104 microns at full strength. Blend shallow
    # irregular grain with pits up to 40 microns below the local surface.
    relief = g.math("Skin cavities", "MULTIPLY_ADD", -980, -2780, pits, .38, creases)
    fade = g.math("Surface grain", "MULTIPLY_ADD", -980, -2510, face, -.39, 1.)
    base = g.math("Fine ridges", "MULTIPLY", -740, -2510, g.nodes["Pores"].outputs["Fac"], fade)
    height = g.math("Skin height", "SUBTRACT", -530, -2670, base, relief)
    g.link(height, g.nodes["Relief"].inputs["Height"])
    rough = g.math("Pore walls", "MULTIPLY_ADD", -780, -3020,
                   pits, .11, g.nodes["Surface roughness"].outputs[0])
    g.link(rough, g.shader["Roughness"])
    g.link(g.field("Surface film", -520, -3200), g.shader["Coat Weight"])
    g.shader["Coat Roughness"].default_value = .255
    g.shader["Coat IOR"].default_value = 1.43
    g.link(g.nodes["Relief"].outputs["Normal"], g.shader["Coat Normal"])

    g = _Graph(lip_mat)
    grain = g.nodes["Fibers"].outputs["Fac"]
    furrows = g.groove("Lip furrows", grain, -370, -1100, .31, .47)
    height = g.math("Lip height", "MULTIPLY_ADD", -60, -1100, furrows, -.43, grain)
    g.link(height, g.nodes["Relief"].inputs["Height"])
    wet = g.field("Lip moisture", -650, -1480)
    roll = g.math("Lip relief", "MULTIPLY_ADD", -430, -1480, wet, .27, .075)
    g.link(roll, g.nodes["Relief"].inputs["Strength"])
    g.nodes["Relief"].inputs["Distance"].default_value = .00030
    g.nodes["Local color variation"].inputs[0].default_value = .23
    gloss = g.math("Moist centre", "MULTIPLY_ADD", -210, -1480, wet, -.09, .655)
    g.link(gloss, g.nodes["Vermilion roughness"].inputs[2])

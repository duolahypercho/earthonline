"""Bind-space skin detail for Rowan's articulated fingers."""

import math
from mathutils import Vector


def _axes(rig, joints):
    wrists = {side: joints.index(side + "Hand") for side in ("Left", "Right")}
    axes = {}
    for side, wrist in wrists.items():
        bone = rig.data.bones[joints[wrist]]
        # The mesh is in armature space. Bone.vector is parent-relative.
        along = (bone.tail_local - bone.head_local).normalized()
        across = Vector((0., -1., 0.))
        back = across.cross(along).normalized()
        if side == "Right":
            back.negate()
        axes[side] = along, across, back
    return wrists, axes


def recoordinate(mesh, rig, joints):
    """Measure the hand coordinates again from the current bind, for the
    vertices prepare() sampled (after original_refit moves the bones)."""
    coords = mesh.attributes["Hand coordinates"].data
    pivots = [rig.data.bones[name].head_local.copy() for name in joints]
    wrists, axes = _axes(rig, joints)
    count = 0
    for i, c in enumerate(coords):
        if c.vector.length_squared == 0.:
            continue
        point = mesh.vertices[i].co
        side = "Left" if point.x > 0. else "Right"
        offset = point - pivots[wrists[side]]
        c.vector = tuple(offset.dot(axis) for axis in axes[side])
        count += 1
    return count


def prepare(mesh, rig, joints):
    # Place texture coordinates along the length of each hand, in metres.
    # The three axes stay attached to the mesh through all finger rotations.
    mesh.attributes.new("Hand coordinates", "FLOAT_VECTOR", "POINT")
    mesh.attributes.new("Hand skin", "FLOAT", "POINT")
    mesh.attributes.new("Joint creases", "FLOAT", "POINT")
    coords = mesh.attributes["Hand coordinates"].data
    coverage = mesh.attributes["Hand skin"].data
    folds = mesh.attributes["Joint creases"].data
    pivots = [rig.data.bones[name].head_local.copy() for name in joints]
    wrists, axes = _axes(rig, joints)

    def sample(i, gain):
        point = mesh.vertices[i].co
        side = "Left" if point.x > 0. else "Right"
        wrist = wrists[side]
        offset = point - pivots[wrist]
        length, width, depth = (offset.dot(axis) for axis in axes[side])
        coords[i].vector = (length, width, depth)
        if gain > 1.05:
            # The thin distal edge lacks the red of the underlying nail bed.
            if gain > 1.15:
                return (1.27, 1.49, 1.68), 0.31
            return (1.04, 0.87, 0.98), 0.27

        # Measure against the closest anatomical pivot, independent of which
        # two joints currently share a vertex's skinning weights.
        j = min(range(wrist + 1, wrist + 16), key=lambda k: (point - pivots[k]).length_squared)
        delta = point - pivots[j]
        distance = delta.length
        base = (j - wrist - 1) % 3 == 0
        axial = delta.dot(axes[side][0])
        warm = math.exp(-(distance / (0.021 if base else 0.013))**2)
        fold = math.exp(-(axial / (0.007 if base else 0.0055))**2)
        weight = min(1., max(0., length / 0.035))
        coverage[i].value = weight
        folds[i].value = min(1., 1.9 * warm * fold) * weight
        # Colour rolls off into the valleys on either side of each knuckle.
        shade = (1. - 0.06 * weight + 0.031 * warm,
                 1. - 0.105 * weight - 0.18 * warm,
                 1. - 0.12 * weight - 0.15 * warm)
        return shade, 0.49 - 0.11 * warm

    return sample


def skin_surface(node, link, base, normal, shader):
    """Add fine transverse relief and lower-frequency pigment to the hands."""
    def field(name, x, y, socket="Fac"):
        attr = node("Attribute", name, x, y)
        attr.attribute_name = name
        return attr.outputs[socket]

    coords = field("Hand coordinates", -1320, -1610, "Vector")
    skin = field("Hand skin", -750, -1440)
    folds = field("Joint creases", -740, -2160)
    pigment = node("TexNoise", "Hand pigmentation", -1030, -1490)
    pigment.inputs["Scale"].default_value = 245.
    pigment.inputs["Detail"].default_value = 3.5
    link(coords, pigment.inputs["Vector"])
    mottling = node("ValToRGB", "Vascular tint", -705, -1640)
    ramp = mottling.color_ramp
    ramp.elements[0].position = 0.29
    ramp.elements[0].color = (0.91, 0.82, 0.75, 1)
    ramp.elements[1].position = 0.70
    ramp.elements[1].color = (1.05, 1.08, 1.10, 1)
    ramp.elements.new(0.48).color = (0.99, 0.98, 0.96, 1)
    link(pigment.outputs["Fac"], mottling.inputs[0])
    tint = node("MixRGB", "Hand complexion", -360, -1420)
    tint.blend_type = "MULTIPLY"
    link(skin, tint.inputs[0])
    link(base, tint.inputs[1])
    link(mottling.outputs[0], tint.inputs[2])

    stretch = node("VectorMath", "Across the knuckles", -1080, -1880)
    stretch.operation = "MULTIPLY"
    stretch.inputs[1].default_value = (6.8, 1.0, 1.45)
    link(coords, stretch.inputs[0])
    relief = node("TexNoise", "Skin folds", -840, -1880)
    relief.inputs["Scale"].default_value = 181.
    relief.inputs["Detail"].default_value = 1.8
    relief.inputs["Distortion"].default_value = 0.21
    link(stretch.outputs[0], relief.inputs["Vector"])
    furrows = node("ValToRGB", "Fine creases", -510, -1850)
    ramp = furrows.color_ramp
    ramp.elements[0].position = 0.35
    ramp.elements[0].color = (1., 1., 1., 1.)
    ramp.elements[1].position = 0.51
    ramp.elements[1].color = (0., 0., 0., 1.)
    link(relief.outputs["Fac"], furrows.inputs[0])
    crease = node("Math", "Crease depth", -160, -1870)
    crease.operation = "MULTIPLY"
    link(folds, crease.inputs[0])
    link(furrows.outputs[0], crease.inputs[1])
    bump = node("Bump", "Knuckle relief", 80, -1810)
    bump.invert = True
    bump.inputs["Strength"].default_value = 0.43
    bump.inputs["Distance"].default_value = 0.00020
    link(crease.outputs[0], bump.inputs["Height"])
    link(normal, bump.inputs["Normal"])
    link(bump.outputs[0], shader.inputs["Normal"])
    flushed = node("MixRGB", "Fold colour", 45, -1420)
    flushed.blend_type = "MULTIPLY"
    flushed.inputs[2].default_value = (0.78, 0.66, 0.58, 1.)
    link(crease.outputs[0], flushed.inputs[0])
    link(tint.outputs[0], flushed.inputs[1])
    link(flushed.outputs[0], shader.inputs["Base Color"])

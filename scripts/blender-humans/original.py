"""Turn the game's original mesh into a skinned, editable character and GLB.

Run the original_human example first. See native/README.md, Generated people.
"""
import json
import hashlib
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import original_rig
import original_hair
import original_hands
import original_eyes
import original_skin
import original_body
import original_pose

out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
body_only = "--body-only" in sys.argv
training = "--training" in sys.argv
# (--shared-skeleton) the crowd's bind and clips; needs the original_human
# example's refit.json and motion.json from its --shared-skeleton export.
shared = "--shared-skeleton" in sys.argv and "--no-shared-skeleton" not in sys.argv
if shared:
    import original_refit
    refit, crowd_motion = original_refit.load(out)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

def profile_scale(appearance, vertices, mesh=None):
    # The source uses Y up. A refitted Blender mesh uses Z up.
    def up(i):
        return vertices[i][0][1] if mesh is None else mesh.vertices[i].co.z

    crown = max(up(i) for i, v in enumerate(vertices) if v[2] == "head" and v[3] == "Skin")
    sole = min(up(i) for i, v in enumerate(vertices) if v[2] == "shoes")
    height = appearance["build"]["height_m"]
    span = crown - sole
    if not (1.48 <= height <= 2.05 and math.isfinite(span) and span > 0):
        raise ValueError("Invalid character profile height")
    if mesh is not None:
        return height / span
    scale = appearance["object_scale"]
    if not (math.isclose(span, appearance["bind_height_m"], rel_tol=1e-6)
            and math.isclose(scale * span, height, rel_tol=1e-6)):
        raise ValueError("Appearance scale does not match the source mesh")
    return scale


source = out / "source.json"
source_bytes = source.read_bytes()
vertices, indices = json.loads(source_bytes)
closeup = any(v[2].startswith("iris.limbus.") for v in vertices)
palette = source.with_suffix(".appearance.json")
appearance = {}
if palette.is_file():
    metadata = json.loads(palette.read_text())
    if closeup or "build" in metadata:
        if metadata["source_sha256"] != hashlib.sha256(source_bytes).hexdigest():
            raise ValueError("Appearance and source come from different character exports")
        appearance = metadata
del source_bytes
profile = appearance.get("build")
object_scale = profile_scale(appearance, vertices) if "build" in appearance else 1.0
cast_cut = bool(appearance.get("index"))
hair_guides = original_hair.fit_cut(vertices, cast=cast_cut, sheets=appearance.get("hair_sheets"))
sculpted_mouth = any(v[2] == "enamel" for v in vertices)
if closeup:
    original_eyes.fit_orbits(vertices)
    brow_rings = original_eyes.smooth_hairs(vertices, indices, "brow.")
    lash_rings = original_eyes.smooth_hairs(vertices, indices, "eyelid.")
fitted_seal = closeup and original_skin.fitted_seal(vertices)
lip_radius = (max(abs(p[0]) for p, _, part, *_ in vertices if part == "lip.T")
              if fitted_seal else 0.0272)
dental_arch = any(v[2] == "enamel.lower" for v in vertices)
with_atlas = closeup and "--skin-atlas" in sys.argv and "--no-skin-atlas" not in sys.argv
sculpted_eyes = any(v[2].startswith("eyelid.B.wet.") for v in vertices)
canthal = closeup and any(v[2].startswith(original_eyes.CANTHAL) for v in vertices)
tear_line = closeup and any(".wet.tear." in v[2] for v in vertices)

# Fit the lash band over the moving iris. Widen the oral commissures with
# their supporting skin so that the lip edge stays attached in profile.
for p, _, part, *_ in vertices:
    x, y, z = p
    if fitted_seal and not dental_arch and part == "mouth":
        # The lining closes behind the shared corners. A free edge
        # coincident with their skin can break through during speech.
        lateral = min(1., max(0., (abs(x)-0.012)/0.014))
        p[2] -= 0.0018*lateral*lateral*(3.-2.*lateral)
    if fitted_seal and not dental_arch and part == "enamel":
        # Place the incisors on the fixed upper arch. Their incisal
        # edges should not trace the moving upper lip or its bow.
        a = abs(x)
        height = 0.0048 if a < 0.00818 else 0.0042 if a < 0.01465 else 0.0035
        edge = 1.58335 + 0.00063*(a/0.0197)**2
        p[1] += edge + height - original_skin.lip_seal(x/0.0272) - math.copysign(0.00014, x)
    if not sculpted_eyes and part.startswith("eyelid."):
        u = (abs(x) - 0.034) / 0.0155
        p[2] += 0.00086 * max(0., 1 - u*u) * math.exp(-((y-1.659)/0.008)**2)
    if not sculpted_mouth and part in ("head", "mouth", "lip.T", "lip.B") and z > 0.06:
        influence = math.exp(-((y - 1.585) / 0.018)**2 - (x / 0.037)**4)
        p[0] += x * 0.116 * influence
        p[1] -= 0.00185 * (x/0.026)**2 * influence
joined_throat = sculpted_mouth and any(vertices[i][2] == "neck" and vertices[i+1][2] == "head"
                                       for i in range(len(vertices)-1))
stubble = appearance.get("stubble", True)
if stubble:
    original_hair.stubble(vertices, indices)
rig = original_rig.build_armature()
rig.name = "Rowan • FK and IK"
rig.show_in_front = True

skin_dir = Path(__file__).resolve().parents[2] / "public" / "assets" / "characters" / "rowan"
skin_file = skin_dir / "skin.png"
skin_info = json.loads((skin_dir / "skin.provenance.json").read_text())
if hashlib.sha256(skin_file.read_bytes()).hexdigest() != skin_info["sha256"]:
    raise ValueError("Rowan skin SHA-256 mismatch")
complexion = bpy.data.images.load(str(skin_file))
if cast_cut:
    import original_maps
    plate = original_maps.fit_complexion(complexion, appearance, out)
    complexion = bpy.data.images.load(str(plate))
complexion.pack()
ocular = original_eyes.ocular_pigment(appearance.get("index", 0)) if closeup else None


def linear(srgb):
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055)**2.4 for v in srgb)


def rgb(code):
    return linear(tuple(x / 255 for x in bytes.fromhex(code)))


def xyz(p):
    return (p[0], -p[2], p[1])


def surface(slot, color):
    mat = bpy.data.materials.new(slot)
    mat.use_nodes = True
    mat.diffuse_color = (*color, 1)
    tree = mat.node_tree
    shader = tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = {
        "Hair": 0.68, "Skin": 0.53, "Iris": 0.18, "Lips": 0.43, "Solid": 0.56
    }.get(slot, 0.76)
    if slot in ("Solid","Iris"):
        shader.inputs["Specular IOR Level"].default_value = 0.20
    if sculpted_eyes:
        original_eyes.wet_surface(shader, slot, closeup)
    if slot == "Enamel":
        shader.inputs["Roughness"].default_value = .32
        shader.inputs["IOR"].default_value = 1.57
        shader.inputs["Subsurface Weight"].default_value = .20
        shader.inputs["Subsurface Scale"].default_value = .00085
        shader.inputs["Coat Weight"].default_value = .22
        shader.inputs["Coat Roughness"].default_value = .18
    if slot == "Hair":
        shader.inputs["Specular IOR Level"].default_value = 0.16
        if closeup:
            original_eyes.link_brow_finish(tree, shader, brow_table)
    if slot == "Skin":
        shader.inputs["Subsurface Weight"].default_value = 0.30
        shader.inputs["Subsurface Scale"].default_value = 0.003
        shader.inputs["Specular IOR Level"].default_value = 0.26
    if slot in ("Top", "Bottom", "Hair"):
        shader.inputs["Sheen Weight"].default_value = 0.115

    def node(kind, label, x, y):
        n = tree.nodes.new("ShaderNode" + kind)
        n.location = (x, y)
        n.name = n.label = label
        return n

    attr = node("VertexColor", "Detail", -530, -120)
    attr.layer_name = "Detail"
    mix = node("MixRGB", "Tint and shading", -220, 220)
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    tree.links.new(attr.outputs["Color"], mix.inputs[2])
    tree.links.new(mix.outputs[0], shader.inputs["Base Color"])
    dye = node("RGB", slot + " color", -1070, 325)
    dye.outputs[0].default_value = (*color, 1)
    tint = dye.outputs[0]
    if slot == "Skin":
        source = node("TexImage", "Complexion", -1130, 80)
        source.image = complexion
        # White is the unmodified pigment. The skin image already encodes the
        # complexion, so a color control scales it exactly once.
        dye.outputs[0].default_value = (1, 1, 1, 1)
        pigment = node("MixRGB", "Pigment", -690, 295)
        pigment.blend_type = 'MULTIPLY'
        pigment.inputs[0].default_value = 1.
        tree.links.new(dye.outputs[0], pigment.inputs[1])
        albedo = source.outputs["Color"]
        if closeup:
            # Compress the contrast of the painted highlights before lighting.
            # Preserve neutral pigment at the edge of the facial projection.
            blend = node("MixRGB", "Diffuse complexion", -910, 80)
            blend.inputs[0].default_value = 0.784
            blend.inputs[1].default_value = (*color, 1)
            tree.links.new(albedo, blend.inputs[2])
            albedo = blend.outputs[0]
        tree.links.new(albedo, pigment.inputs[2])
        tint = pigment.outputs[0]
    if slot in ("Hair", "Top", "Bottom"):
        alt = node("RGB", "Tips" if slot == "Hair" else "Accent", -1070, 115)
        alt.outputs[0].default_value = (*rgb({"Hair":"744631", "Top":"be672f", "Bottom":"72412c"}[slot]), 1)
        if slot == "Hair" and cast_cut:
            alt.outputs[0].default_value = (*(min(1., v*2.1) for v in color), 1)
        pattern = node("MixRGB", "Color blend", -460, 330)
        tree.links.new(tint, pattern.inputs[1])
        tree.links.new(alt.outputs[0], pattern.inputs[2])
        fac = node("Value", "Tip strength" if slot == "Hair" else "Palette mix", -820, 620)
        fac.outputs[0].default_value = 0.56 if slot == "Hair" else 0.0
        scale = node("Math", "Strength", -630, 545)
        scale.operation = 'MULTIPLY'
        tree.links.new(fac.outputs[0], scale.inputs[0])
        if slot == "Hair":
            tree.links.new(attr.outputs["Alpha"], scale.inputs[1])
        else:
            scale.inputs[1].default_value = 1.0
        tree.links.new(scale.outputs[0], pattern.inputs[0])
        tint = pattern.outputs[0]
    if closeup and slot in ("Iris", "Tear film"):
        tissue = node("TexImage", "Ocular pigment", -1060, 88)
        tissue.image = ocular[slot]
        tissue.extension = 'EXTEND'
        # Preserve the editable iris colour under the fine structures.
        pigment = node("MixRGB", "Eye pigment", -650, 180)
        pigment.blend_type = 'MULTIPLY'
        pigment.inputs[0].default_value = 1.
        tree.links.new(tint, pigment.inputs[1])
        tree.links.new(tissue.outputs["Color"], pigment.inputs[2])
        tint = pigment.outputs[0]
        if slot == "Iris":
            # The clear coat follows the actual corneal dome. For light
            # reaching the iris beneath, undo its convex slope and allow a
            # shallow inward tilt. UVs travel with the eye during gaze.
            uv = node("UVMap", "Paired eye coordinates", -1410, -255)
            uv.uv_map = "Complexion"
            pair = node("VectorMath", "Two projections", -1210, -255)
            pair.operation = 'MULTIPLY'
            pair.inputs[1].default_value = (2., 1., 0.)
            tree.links.new(uv.outputs[0], pair.inputs[0])
            local = node("VectorMath", "Eye coordinates", -1010, -255)
            local.operation = 'FRACTION'
            tree.links.new(pair.outputs[0], local.inputs[0])
            delta = node("VectorMath", "Offset in 16 mm units", -810, -255)
            delta.operation = 'MULTIPLY_ADD'
            delta.inputs[1].default_value = (2., 1., 0.)
            delta.inputs[2].default_value = (-1., -0.5, 0.)
            tree.links.new(local.outputs[0], delta.inputs[0])
            sag = node("VectorMath", "Iris bowl", -610, -255)
            sag.operation = 'DOT_PRODUCT'
            tree.links.new(delta.outputs[0], sag.inputs[0])
            tree.links.new(delta.outputs[0], sag.inputs[1])
            iris = node("Bump", "Stroma orientation", -410, -255)
            # r²/(2R) over an 8.5 mm cap needs about 15 mm of scale.
            iris.inputs["Distance"].default_value = 0.018
            iris.inputs["Strength"].default_value = 1.0
            tree.links.new(sag.outputs["Value"], iris.inputs["Height"])
            tree.links.new(iris.outputs["Normal"], shader.inputs["Normal"])
            dome = node("NewGeometry", "Clear cornea", -185, -470)
            tree.links.new(dome.outputs["Normal"], shader.inputs["Coat Normal"])
            # Let the conjunctiva show through the peripheral cornea.
            # Squared bind-space radius follows both gaze and iris size.
            rim = node("MapRange", "Limbal transition", -185, -650)
            rim.interpolation_type = "SMOOTHSTEP"
            rim.inputs["From Min"].default_value = ((original_eyes.LIMBUS - .32) / 16.) ** 2
            rim.inputs["From Max"].default_value = (original_eyes.LIMBUS / 16.) ** 2
            rim.inputs["To Min"].default_value = 1.
            rim.inputs["To Max"].default_value = 0.
            tree.links.new(sag.outputs["Value"], rim.inputs["Value"])
            tree.links.new(rim.outputs["Result"], shader.inputs["Alpha"])
    tree.links.new(tint, mix.inputs[1])
    if slot in {"Hair", "Top", "Bottom", "Skin", "Lips"}:
        noise = node("TexNoise", "Fibers" if slot != "Skin" else "Pores", -850, -370)
        noise.inputs["Scale"].default_value = 355 if slot != "Skin" else 560
        noise.inputs["Detail"].default_value = 2.0
        tex = node("TexCoord", "Surface", -1100, -350)
        tree.links.new(tex.outputs["Generated"], noise.inputs["Vector"])
        bump = node("Bump", "Relief", -290, -240)
        bump.inputs["Strength"].default_value = 0.26 if slot == "Skin" else 0.17
        bump.inputs["Distance"].default_value = 0.00065
        tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])
        if closeup and slot == "Hair":
            # The shared scalp bump is several times a lash diameter.
            # Keep the strand highlights and suppress the broad fuzz lobe.
            lash = node("Attribute", "Lash", -1060, -800)
            lash.attribute_name = "Lash"
            for j, (socket, value) in enumerate(((bump.inputs["Strength"], 0.),
                                                 (shader.inputs["Sheen Weight"], .025))):
                level = node("MapRange", socket.name, -710+j*235, -830)
                level.inputs["To Min"].default_value = socket.default_value
                level.inputs["To Max"].default_value = value
                tree.links.new(lash.outputs["Fac"], level.inputs["Value"])
                tree.links.new(level.outputs["Result"], socket)
            # Only the lashes transmit light. Use the same attenuation
            # for camera rays and the shadow falling on the rolled lid.
            through = node("Attribute", "Lash transmission", -1060, -1050)
            through.attribute_name = "Lash transmission"
            opacity = node("Math", "Fibre opacity", -715, -1090)
            opacity.operation = 'SUBTRACT'
            opacity.inputs[0].default_value = 1.
            tree.links.new(through.outputs["Fac"], opacity.inputs[1])
            tree.links.new(opacity.outputs[0], shader.inputs["Alpha"])
        variation = node("MixRGB", "Local color variation", -25, 440)
        variation.blend_type = 'OVERLAY'
        variation.inputs[0].default_value = 0.31 if slot == "Skin" else 0.25
        tree.links.new(mix.outputs[0], variation.inputs[1])
        tree.links.new(noise.outputs["Fac"], variation.inputs[2])
        tree.links.new(variation.outputs[0], shader.inputs["Base Color"])
        if slot == "Lips":
            # Short vertical furrows move with the surface through expressions.
            scale = node("VectorMath", "Vermilion folds", -1100, -640)
            scale.operation = 'MULTIPLY'
            scale.inputs[1].default_value = (1.65, 0.36, 0.60)
            tree.links.new(tex.outputs["Generated"], scale.inputs[0])
            tree.links.new(scale.outputs[0], noise.inputs["Vector"])
            noise.inputs["Scale"].default_value = 586
            bump.inputs["Strength"].default_value = 0.31
            bump.inputs["Distance"].default_value = 0.00029
            shader.inputs["Subsurface Weight"].default_value = 0.26
            shader.inputs["Subsurface Scale"].default_value = 0.002
            if closeup:
                # Fine vertical folds divide the moist lip surface. Break up
                # the reflected band and keep the furrows slightly darker.
                scale.inputs[1].default_value = (1.46, 0.15, 0.42)
                noise.inputs["Scale"].default_value = 820.
                noise.inputs["Distortion"].default_value = 0.38
                bump.inputs["Distance"].default_value = 0.00049
                bump.inputs["Strength"].default_value = 0.45
                variation.inputs[0].default_value = 0.43
                gloss = node("Math", "Vermilion roughness", -535, -745)
                gloss.operation = "MULTIPLY_ADD"
                gloss.inputs[1].default_value = -0.31
                gloss.inputs[2].default_value = 0.614
                tree.links.new(noise.outputs["Fac"], gloss.inputs[0])
                tree.links.new(gloss.outputs[0], shader.inputs["Roughness"])
                shader.inputs["Specular IOR Level"].default_value = 0.29
                shader.subsurface_method = "BURLEY"
                shader.inputs["Subsurface Radius"].default_value = (1., .45, .24)
                shader.inputs["Subsurface Scale"].default_value = 0.00112
        if slot in ("Top", "Bottom"):
            # Crossed yarn directions in the rest mesh keep the weave
            # attached during elbow flexion and torso twists.
            warp = node("TexWave", "Warp", -1110, -820)
            weft = node("TexWave", "Weft", -850, -820)
            for n, axis, freq in [(warp, 'X', 475), (weft, 'Z', 548)]:
                n.bands_direction = axis
                n.inputs["Scale"].default_value = freq
                n.inputs["Distortion"].default_value = 1.8
                tree.links.new(tex.outputs["Generated"], n.inputs["Vector"])
            thread = node("MixRGB", "Woven twill", -593, -800)
            thread.blend_type = 'MULTIPLY'
            thread.inputs[0].default_value = 0.74
            tree.links.new(warp.outputs["Color"], thread.inputs[1])
            tree.links.new(weft.outputs["Color"], thread.inputs[2])
            tree.links.new(thread.outputs[0], bump.inputs["Height"])
            bump.inputs["Distance"].default_value = 0.00023
            bump.inputs["Strength"].default_value = 0.28
            shader.inputs["Roughness"].default_value = 0.66 if slot == "Top" else 0.76
        if slot == "Skin" and sculpted_mouth:
            # Local sebum changes the spread of the reflected light.
            # Read a bind-space field so highlights stay attached in a turn.
            region = node("Attribute", "Regional roughness", -260, -940)
            region.attribute_name = "Skin roughness"
            grain = node("Math", "Pore roughness", -20, -920)
            grain.operation = 'MULTIPLY_ADD'
            grain.inputs[1].default_value = 0.14
            tree.links.new(noise.outputs["Fac"], grain.inputs[0])
            tree.links.new(region.outputs["Fac"], grain.inputs[2])
            tree.links.new(grain.outputs[0], shader.inputs["Roughness"])
            # Generated coordinates use a different range along each axis.
            # Compensate for the A-pose extents before sampling the pores.
            unit = node("VectorMath", "Rest metres", -1060, -520)
            unit.operation = 'MULTIPLY'
            unit.inputs[1].default_value = (1.46, 0.35, 1.81)
            tree.links.new(tex.outputs["Generated"], unit.inputs[0])
            tree.links.new(unit.outputs[0], noise.inputs["Vector"])
            noise.inputs["Scale"].default_value = 1380.
            bump.inputs["Strength"].default_value = 0.23
            bump.inputs["Distance"].default_value = 0.00024
            variation.inputs[0].default_value = 0.12
            shader.inputs["Subsurface Weight"].default_value = 0.37
            shader.inputs["Subsurface Scale"].default_value = 0.0025
            shader.inputs["Specular IOR Level"].default_value = 0.32
            if closeup:
                # Variation at two physical scales. Recessed pores sit in
                # broader, uneven patches of oil that follow the resting skin.
                oil = node("TexNoise", "Oil patches", -820, -1210)
                oil.inputs["Scale"].default_value = 154.
                oil.inputs["Detail"].default_value = 3.
                tree.links.new(unit.outputs[0], oil.inputs["Vector"])
                spread = node("Math", "Oil coverage", -470, -1170)
                spread.operation = "MULTIPLY_ADD"
                tree.links.new(oil.outputs["Fac"], spread.inputs[0])
                spread.inputs[1].default_value = 0.18
                spread.inputs[2].default_value = -0.09
                rough = node("Math", "Surface roughness", 190, -1070)
                rough.operation = "ADD"
                tree.links.new(grain.outputs[0], rough.inputs[0])
                tree.links.new(spread.outputs[0], rough.inputs[1])
                tree.links.new(rough.outputs[0], shader.inputs["Roughness"])
                grain.inputs[1].default_value = 0.15
                # Continue soft vascular colour across unmapped areas such
                # as the eyelids, jaw and temples. No UV seam at the border.
                flush = node("TexNoise", "Capillary beds", -1290, 765)
                flush.inputs["Scale"].default_value = 128.
                flush.inputs["Detail"].default_value = 4.5
                flush.inputs["Distortion"].default_value = 0.35
                tree.links.new(unit.outputs[0], flush.inputs["Vector"])
                tone = node("ValToRGB", "Local blood flow", -1000, 765)
                ramp = tone.color_ramp
                ramp.elements[0].position = 0.30
                ramp.elements[0].color = (0.945, 0.817, 0.791, 1)
                ramp.elements[1].position = 0.70
                ramp.elements[1].color = (1.05, 1.129, 1.148, 1)
                tree.links.new(flush.outputs["Fac"], tone.inputs[0])
                mottling = node("MixRGB", "Dermal pigment", -570, 680)
                mottling.blend_type = "MULTIPLY"
                mottling.inputs[0].default_value = 1.
                tree.links.new(mix.outputs[0], mottling.inputs[1])
                tree.links.new(tone.outputs[0], mottling.inputs[2])
                tree.links.new(mottling.outputs[0], variation.inputs[1])
                noise.inputs["Scale"].default_value = 1110.
                variation.inputs[0].default_value = 0.21
                bump.inputs["Strength"].default_value = 0.36
                bump.inputs["Distance"].default_value = 0.00029
                # Random walks leak through the thin, open eyelid margin
                # into the underlying orbit. Use surface diffusion here.
                shader.subsurface_method = "BURLEY"
                shader.inputs["Subsurface Weight"].default_value = 0.34
                shader.inputs["Subsurface Radius"].default_value = (1., 0.45, 0.24)
                shader.inputs["Subsurface Scale"].default_value = 0.00142
                shader.inputs["Specular IOR Level"].default_value = 0.30
        if slot == "Skin":
            follicles = node("TexVoronoi", "Follicles", -800, -770)
            follicles.inputs["Scale"].default_value = 1080
            tree.links.new(unit.outputs[0] if sculpted_mouth else tex.outputs["Generated"], follicles.inputs["Vector"])
            density = node("ValToRGB", "Stubble", -560, -780)
            ramp = density.color_ramp
            ramp.elements[0].color = (0.027,0.020,0.018,1)
            ramp.elements[0].position = 0.065
            ramp.elements[1].position = 0.265
            tree.links.new(follicles.outputs["Distance"], density.inputs[0])
            strength = node("Math", "Beard density", -350, -660)
            strength.operation = "MULTIPLY"
            tree.links.new(attr.outputs["Alpha"], strength.inputs[0])
            strength.inputs[1].default_value = 0.55
            layer = node("MixRGB", "Shaved beard", 160, 480)
            layer.blend_type = "MULTIPLY"
            tree.links.new(strength.outputs[0], layer.inputs[0])
            tree.links.new(variation.outputs[0], layer.inputs[1])
            tree.links.new(density.outputs[0], layer.inputs[2])
            if closeup:
                original_hands.skin_surface(node, tree.links.new, layer.outputs[0],
                                            bump.outputs["Normal"], shader)
            else:
                tree.links.new(layer.outputs[0], shader.inputs["Base Color"])
    if slot in ("Canthal tissue", "Tear line"):
        original_eyes.canthal_surface(mat, slot)
    if closeup and slot == "Lid meniscus":
        original_eyes.margin_surface(mat)
    return mat


colors = {"Skin": rgb("c1896c"), "Hair": rgb("2d201b"), "Top": rgb("334c55"),
          "Bottom": rgb("303540"), "Shoes": rgb("764431"), "Solid": (1,1,1),
          "Iris": rgb("605c43"), "Lips": rgb("ae645e")}
if training:
    colors.update(Top=rgb("263f5b"), Bottom=rgb("495566"), Shoes=rgb("ede9de"))
if sculpted_eyes:
    colors["Tear film"] = (1, 1, 1)
    if closeup:
        colors["Lid meniscus"] = (1, 1, 1)
        colors["Iris"] = rgb("5b503b")
if dental_arch:
    colors["Enamel"] = (1, 1, 1)
# New slots follow the existing ones, which keep their material indices.
if canthal:
    colors["Canthal tissue"] = (1, 1, 1)
if tear_line:
    colors["Tear line"] = (1, 1, 1)
if appearance:
    for slot in ("Skin", "Iris", "Hair"):
        colors[slot] = linear(appearance[slot.lower()])
if closeup:
    brow_table, hair_samples = original_eyes.hair_finish(brow_rings, lash_rings, appearance.get("index", 0))
materials = {name: surface(name, color) for name, color in colors.items()}
mesh = bpy.data.meshes.new("Rowan • fitted layers")
if appearance:
    mesh["Character index"] = appearance["index"]
if fitted_seal:
    mesh["Fitted seal"] = True
    mesh["Lip radius"] = lip_radius
mesh.from_pydata([xyz(v[0]) for v in vertices], [], [indices[i:i+3] for i in range(0, len(indices),3)])
mesh.update()
body = bpy.data.objects.new("Rowan • facial and body controls", mesh)
scene.collection.objects.link(body)
body.parent = rig
for mat in materials.values():
    mesh.materials.append(mat)
groups = [body.vertex_groups.new(name=name) for name in original_rig.JOINT_NAMES]
if sculpted_mouth:
    roughness = mesh.attributes.new("Skin roughness", "FLOAT", "POINT")
    values = []
    for (x, y, z), *_ in vertices:
        forehead = math.exp(-((y - 1.697) / 0.032)**2 - (x / 0.047)**2)
        nose = math.exp(-((y - 1.632) / 0.046)**2 - (x / 0.020)**2)
        front = max(0., min(1., (z - 0.052) / 0.048))
        if closeup:
            orbit = math.exp(-((y-1.656)/0.015)**2 - ((abs(x)-0.033)/0.022)**2)
            cheek = math.exp(-((y-1.628)/0.023)**2 - ((abs(x)-0.047)/0.025)**2)
            chin = math.exp(-((y-1.562)/0.019)**2 - (x/0.029)**2)
            values.append(0.448 - front * (0.096*forehead + 0.136*nose
                                             + 0.092*orbit + 0.051*cheek + 0.065*chin))
        else:
            values.append(0.505 - (0.083*forehead + 0.123*nose)*front)
    roughness.data.foreach_set("value", values)
# Tint the vermilion relative to this person's skin, in linear light.
# The thinner lower roll retains a little more vascular colour.
lip_tones = {}
if fitted_seal:
    for upper, tint, exponent in ((True, "8d4742", .95), (False, "af6359", .86)):
        lip_tones[upper] = tuple(min(1., c * (tone / reference)**exponent)
                                 for c, tone, reference in zip(rgb(tint), colors["Skin"], rgb("c1896c")))
detail = mesh.color_attributes.new(name="Detail", type="FLOAT_COLOR", domain="POINT")
slots = []
if closeup:
    hand_sample = original_hands.prepare(mesh, rig, original_rig.JOINT_NAMES)
    roughness = mesh.attributes["Skin roughness"]
    detail = mesh.color_attributes["Detail"]
for i, ((x,y,z), (a,b,t), part, slot, gain, c) in enumerate(vertices):
    if part.startswith("iris."):
        if sculpted_eyes or 0.19 < max(c) < 0.78:
            slot = "Iris"
    wet_lid = part.startswith(("eyelid.B.wet.", "eyelid.T.wet."))
    if canthal and part.startswith(original_eyes.CANTHAL):
        slot = "Canthal tissue"
    elif tear_line and ".wet.tear." in part:
        slot = "Tear line"
    elif sculpted_eyes and (wet_lid or part.startswith("eye.")):
        slot = "Lid meniscus" if closeup and wet_lid else "Tear film"
    if part.startswith("lip."):
        slot = "Lips"
    if dental_arch and part in ("enamel", "enamel.lower"):
        slot = "Enamel"
    if a == b or t <= 0:
        groups[a].add([i], 1., 'REPLACE')
    else:
        if t < 1:
            groups[a].add([i], 1.-t, 'REPLACE')
        groups[b].add([i], t, 'REPLACE')
    shade = (linear(c) if slot in ("Solid", "Tear film", "Lid meniscus", "Enamel", "Canthal tissue", "Tear line")
             else (max(0.01, gain)**2,)*3)
    mask = 0.
    if slot == "Lips":
        # Feather the outer vermilion edge and keep a darker moist contact.
        u = x / 0.028
        line = 1.5848 - 0.0009*u*u + 0.00044*u - 0.00056*math.exp(-16*u*u)
        if sculpted_mouth:
            u = x / lip_radius
            line = (1.5856 - 0.0023*u*u + 0.00062*u - 0.00081*math.exp(-(u*4.7)**2)
                    + 0.00037*math.exp(-((abs(u)-0.31)*5.8)**2))
        if fitted_seal:
            line = original_skin.lip_seal(u)
        dist = abs(y-line)
        rim = min(1., dist / 0.0066 + abs(u)**2)
        pigment = rgb("9c5850" if part == "lip.T" else "b56962")
        target = Vector(pigment).lerp(Vector(colors["Skin"]), 0.92 * rim**2)
        closure = (1.0 - 0.53 * math.exp(-(dist/0.00086)**2)) * (1-0.25*u*u)
        if sculpted_mouth:
            pigment = rgb("8e4841" if part == "lip.T" else "a45a53")
            target = Vector(pigment).lerp(Vector(colors["Skin"]), 0.83 * rim**2.2)
            closure = (1. - 0.33*math.exp(-(dist/0.00055)**2)) * (1-0.15*u*u)
        if closeup:
            # Warm transition into the surrounding skin, with cooler
            # vermilion at the moist centre. Preserve lip colour at the bow.
            upper = part == "lip.T"
            pigment = rgb("934e48" if upper else "b2655d")
            border = dist / (0.0083 if upper else 0.0101) + u*u
            if fitted_seal:
                border = original_skin.lip_border(u, dist, .0088 if upper else .0105)
                # The peaks retain pigment farther up the philtrum than
                # the dip between them. The lower pads fade separately.
                if upper:
                    bow = math.exp(-((u-.20)/.16)**2) + .86*math.exp(-((u+.26)/.18)**2)
                    border += .055*math.exp(-((u+.02)/.13)**2) - .088*bow
                else:
                    border -= .035*math.exp(-((abs(u)-.33)/.23)**2)
                pigment = lip_tones[upper]
            edge = min(1., max(0., (border - 0.40) / 0.56))
            # The lower margin turns into the shaded sublabial crease.
            # Keep the dry border close to the surrounding skin tone.
            skin = Vector(colors["Skin"]) * (0.89 if upper else 0.78)
            if fitted_seal:
                edge = min(1., max(0., (border - (.46 if upper else .40)) / .46))
                skin = Vector(colors["Skin"]) * .985
            target = Vector(pigment).lerp(skin, edge**2 * (3. - 2.*edge))
            fold = math.exp(-((abs(u) - 0.87) / 0.135)**2 - (dist / 0.0016)**2)
            seal = math.exp(-(dist / (0.00078 if upper else 0.00066))**2)
            closure = (1. - 0.41 * seal) * (1. - 0.29 * fold)
            if fitted_seal:
                # The central tubercle covers a broader region of the
                # lower roll than the paired lateral peaks.
                pad = math.exp(-((u+.03)/.17)**2)
                groove = math.exp(-((abs(u)-.54)/.19)**2)
                width = .00048 + .00043*pad + .00032*groove
                seam = math.exp(-(dist/width)**2)
                closure = 1. - (.18 + .19*pad + .07*groove)*seam*(1.-u*u) - .11*fold
        shade = tuple(closure * a / b for a, b in zip(target, colors["Lips"]))
    if not closeup and part.startswith("eye."):
        occlusion = 1.0 - 0.29 * min(1., max(0., (y-1.657) / 0.005))
        shade = tuple(v * occlusion for v in shade)
    if part.startswith("brow."):
        # The near mesh contains separate, tapered shafts.
        amount = 0.65 + 0.3 * math.sin(abs(x) * 4257 + y * 2375)
        if slot == "Hair":
            # The close-up fibres carry a wider range of pigment at the roots.
            value = 1.85*hair_samples[i][1] if closeup else 1.6 + amount
            shade = tuple(v * value for v in shade)
        else:
            blend = 0.40 if closeup else 0.55
            shade = tuple(v + blend * (1. - v) for v in shade)
    if slot == "Iris" and sculpted_eyes:
        shade = original_eyes.iris_pigment(x, y, closeup)
    elif slot == "Iris":
        dx, dy = abs(x)-0.034, y-1.65855
        angle = math.atan2(dy, dx)
        depth = min(1., math.hypot(dx, dy)/0.0057)
        radial = 0.88 + 0.28*math.sin(17*angle) + 0.20*math.cos(13*angle+depth)
        outer = (1-0.58*depth**5)*(1-0.23*dy/0.0057)
        shade = tuple((radial+v*(1-depth))*outer for v in (1.2,0.33,0.04))
    if closeup and part == "hands" and slot == "Skin":
        shade, roughness.data[i].value = hand_sample(i, gain)
    if slot == "Skin" and y > 1.53 and z > 0:
        def zone_color(cx, cy, sx, sy):
            return math.exp(-((abs(x)-cx)/sx)**2-((y-cy)/sy)**2)
        cheek = zone_color(.052,1.624,.030,.023) * (0.59 if sculpted_mouth else 1.)
        nose = zone_color(0,1.620,.018,.017)
        socket = zone_color(.034,1.656,.024,.013)
        chin = min(1.,max(0.,(1.593-y+abs(x)*0.54)/.024))
        shadow = chin * min(1.,max(0.,(z-.003)/.060))
        lip = zone_color(.011,1.599,.016,.005)
        mask = max(0.,min(1., 0.94*shadow+0.64*lip)) if stubble else 0.
        if fitted_seal and abs(x) < .036 and 1.566 < y < 1.603 and z > .062:
            # Fade follicles towards the dry vermilion edge. The beard
            # shadow continues through the surrounding supporting loops.
            u = x / lip_radius
            seal = original_skin.lip_seal(u)
            border = original_skin.lip_border(u, abs(y-seal), .0088 if y > seal else .0105)
            feather = min(1., max(0., (border - .95) / .41))
            mask *= feather * feather * (3. - 2. * feather)
        shade = tuple(c*f for c,f in zip(shade, (
            1.0+.025*cheek-.20*socket-.09*mask,
            1.0-.07*cheek-.12*nose-.26*socket-.08*mask,
            1.0-.06*cheek-.08*nose-.21*socket-.055*mask)))
        if closeup:
            rim = zone_color(.031, 1.643, .022, .007)
            temple = zone_color(.058, 1.659, .021, .019)
            flush = .050*nose + .042*cheek + .049*socket + .040*rim + .038*temple
            shade = tuple(c*f for c, f in zip(shade, (
                1. - .12*rim - .11*socket - .065*temple,
                1. - .13*rim - .10*socket - flush,
                1. - .065*rim - .06*socket - .33*flush)))
    if fitted_seal and slot in ("Skin", "Lips") and 1.575 < y < 1.592 and z > .08:
        # Carry the colour of the folded corner onto the adjacent skin.
        # The crease broadens where the rolls turn inward together.
        lateral = abs(x) - lip_radius
        corner_y = original_skin.lip_seal(math.copysign(1., x)) - .19*lateral
        pocket = math.exp(-((lateral+.0012)/.0029)**2 - ((y-corner_y)/.00128)**2)
        shade = tuple(c*(1.-k*pocket) for c, k in zip(shade, (.24,.34,.32)))
    if part.startswith(("eye.", "eyelid.", "brow.")):
        pigment_slot = "Solid" if slot in ("Tear film", "Lid meniscus", "Canthal tissue", "Tear line") else slot
        shade = original_eyes.shade(part, pigment_slot, x, y, z, shade, closeup)
    if closeup and slot == "Hair" and part.startswith(("brow.", "eyelid.")):
        # Match the darker brow and lash roots in the native swatches.
        limit = .22 if part.startswith("brow.") else .15
        root = min(1., linear((limit,))[0] / max(colors["Hair"]))
        if part.startswith("eyelid."):
            root *= hair_samples[i][1] * (1.26 if part.startswith("eyelid.B.") else 1.)
        shade = tuple(c * root for c in shade)
    detail.data[i].color = (*shade, min(1, max(0, (y-1.690)/0.134)) if slot == "Hair" else mask if slot == "Skin" else 1.)
    slots.append(list(colors).index(slot))

# Use bind coordinates at each face corner so the map moves with the skin.
# Behind the temples and on separate features, sample the neutral border.
face_uv = mesh.uv_layers.new(name="Complexion")
for poly in mesh.polygons:
    if (slots[poly.vertices[0]] == list(colors).index("Skin")
            or (with_atlas and slots[poly.vertices[0]] == list(colors).index("Lips"))):
        front = all((vertices[i][2] in {"head", "nose"}
                     or (with_atlas and vertices[i][2].startswith("lip."))
                     or (closeup and vertices[i][2].startswith(("eyelid.", "brow."))))
                    and vertices[i][0][2] > 0.023
                    for i in poly.vertices)
        for loop in poly.loop_indices:
            x, y, z = vertices[mesh.loops[loop].vertex_index][0]
            # Carry the neutral border around the curved jaw and temple
            # instead of ending the stubble abruptly at a polygon boundary.
            side = min(1., max(0., (0.077 - z) / 0.049))
            x = math.copysign(abs(x) + max(0., 0.084-abs(x)) * side**2 * (3.-2.*side), x)
            face_uv.data[loop].uv = ((x + 0.094) / 0.188, min(0.998, (y - 1.523) / 0.220)) if front else (0.002, 0.002)
    elif closeup and poly.vertices[0] in hair_samples:
        for loop in poly.loop_indices:
            face_uv.data[loop].uv = hair_samples[mesh.loops[loop].vertex_index][0]
    elif closeup and vertices[poly.vertices[0]][2].startswith(("eye.", "iris.")):
        for loop in poly.loop_indices:
            x, y, _ = vertices[mesh.loops[loop].vertex_index][0]
            face_uv.data[loop].uv = original_eyes.ocular_uv(x, y)
    poly.material_index = slots[poly.vertices[0]]
    poly.use_smooth = True
if with_atlas:
    import original_surface
    atlas, maps = original_surface.prepare(
        mesh, vertices, complexion, out, force="--no-skin-atlas-cache" in sys.argv)
modifier = body.modifiers.new("55 joint deformation", "ARMATURE")
modifier.object = rig
modifier.use_deform_preserve_volume = True
body.shape_key_add(name="Basis")
keys = mesh.shape_keys.key_blocks


def clamp(x):
    return min(1., max(0., x))


def zone(x, low, high, feather):
    return clamp((x - low) / feather) * clamp((high - x) / feather)


def smile_motion(x, y, z):
    """Carry the commissures, lining, cheek and stubble in one field."""
    side = 1 if x > 0 else -1
    a = abs(x)
    u = min(1., a / lip_radius)
    front = clamp((z - 0.045) / 0.046)
    # The pull rises toward the mouth corner and spreads into the cheek.
    seam = 1.5856 - 0.0023*u*u + 0.00062*side*u
    if fitted_seal:
        seam = original_skin.lip_seal(side*u)
    corner = u**1.58 * math.exp(-((y - seam)/0.016)**2
                                - (max(a - lip_radius, 0.)/0.015)**2)
    # Cheek bunching is strongest outside the nasolabial fold. Keep the
    # dental arch stationary and fade out before reaching the lower lid.
    malar = math.exp(-((a - 0.038)/0.018)**2 - ((y - 1.613)/0.023)**2)
    fold = 0.019 + 0.46*(1.617-y)
    crease = math.exp(-((a - fold)/0.0045)**2 - ((y - 1.603)/0.014)**2)
    if fitted_seal:
        # The higher commissure leads the pull slightly. Apply the same
        # displacement to the lining, lip rims, cheek and lower eyelid.
        corner *= 1. + 0.046*side*u
    envelope = front * min(1., a/0.011)
    return (side * envelope * (0.0048*corner + 0.0014*malar),
            envelope * (0.0077*corner + 0.0034*malar),
            envelope * (-0.0019*corner + 0.0021*malar - 0.0010*crease))


def expression(p, part):
    """Move the feature and its supporting skin in the same local frame."""
    x, y, z = p
    a = abs(x)
    sign = 1 if x > 0 else -1
    side = ".L" if x > 0 else ".R"
    front = clamp((z - 0.015) / 0.044)
    lateral = clamp(a / 0.010) * front
    skin = part in ("head", "nose", "nostril", "beard") or (joined_throat and part == "neck")
    lip = part in ("mouth", "lip.T", "lip.B", "mucosa")
    lid = part.startswith("eyelid.")
    if skin or part.startswith("brow."):
        brow = zone(y, 1.661, 1.704, 0.014) * lateral
        inner = brow * zone(a, 0.002, 0.043, 0.017)
        outer = brow * zone(a, 0.030, 0.077, 0.019)
        yield "Inner brow" + side, (-sign * 0.002 * inner, 0.008 * inner, 0.001 * inner)
        yield "Outer brow" + side, (sign * 0.001 * outer, 0.007 * outer, 0.0)
    if closeup and lid:
        # The lower lid travels over the globe. The eye and pupil keep
        # their shape, while the outer edge follows the cheek below.
        upper = part.startswith("eyelid.T.")
        u, d = original_eyes._margin(x, y, upper)
        weight = (1. - u*u) * math.exp(-(max(0., d - 1.) / 4.9)**2)
        rise = (-0.8 if upper else 3.1) * weight
        roll = original_eyes._lid_roll(x, y, upper, rise, weight)
        yield "Squint" + side, (0, rise * 0.001, roll * 0.001)
    elif not closeup and (lid or part.startswith(("eye.", "iris."))):
        # Bring the rims closer from below, keeping the glint on the iris.
        arc = clamp(1 - ((a - 0.034) / 0.0155) ** 2)
        amount = arc * clamp((1.666 - y) / 0.013)
        yield "Squint" + side, (0, 0.0038 * amount, 0.0005 * amount if lid else 0)
    if skin or lid:
        malar = zone(a, 0.013, 0.080, 0.024) * zone(y, 1.596, 1.655, 0.022) * lateral
        yield "Cheek lift" + side, (sign * 0.001 * malar, 0.005 * malar, 0.002 * malar)
        ala = zone(a, 0.002, 0.025, 0.008) * zone(y, 1.603, 1.637, 0.014) * front
        yield "Nostril flare" + side, (sign * 0.003 * ala, 0.0009 * ala, 0.0006 * ala)
    if skin or lip:
        muzzle = zone(y, 1.552, 1.610, 0.021) * clamp((0.050 - a) / 0.026) * front
        if fitted_seal:
            # Carry the entire fissure before fading the shift across the
            # cheek. A clamp inside the crease can invert a narrow strip.
            fade = clamp((.056-a)/(.056-lip_radius))
            muzzle = zone(y, 1.552, 1.610, .018) * fade*fade*(3.-2.*fade) * front
        yield "Mouth shift", (0.006 * muzzle, 0, -sign * 0.001 * muzzle)
        crease = zone(a, 0.012, 0.044, 0.016) * zone(y, 1.570, 1.603, 0.014) * lateral
        if fitted_seal:
            # A smooth falloff across the small welded commissure cells.
            crease = math.exp(-((a-lip_radius)/.012)**2 - ((y-1.586)/.011)**2) * lateral
        yield "Dimple" + side, (sign * 0.0035 * crease, 0.0015 * crease, -0.002 * crease)
        lift = zone(y, 1.581, 1.626, 0.014) * zone(a, 0.001, 0.032, 0.013) * front
        if part == "lip.B":
            lift = 0.
        yield "Sneer" + side, (0, 0.0055 * lift, 0.001 * lift)
        lower = zone(y, 1.553, 1.590, 0.016) * zone(a, 0.001, 0.030, 0.012) * front
        if part == "lip.T":
            lower = 0.
        yield "Lower lip down" + side, (sign * 0.0015 * lower, -0.0055 * lower, 0.0006 * lower)
        jaw = clamp((1.591 - y) / 0.024) * clamp((z + 0.04) / 0.10)
        if joined_throat:
            jaw *= original_body.jaw_influence(y, z)
        yield "Jaw shift", (0.0065 * jaw, 0, -0.001 * sign * jaw)
        if skin:
            if sculpted_mouth:
                # Move the oral lining and the surrounding skin together. A
                # broad falloff carries the smile into the cheek and dimple.
                u = min(1., a/lip_radius)
                corner = u**1.7 * zone(a, 0., 0.029, 0.024) * zone(y,1.576,1.593,0.026) * front
                cheek = zone(a,0.022,0.049,0.020)*zone(y,1.605,1.632,0.023)*front
                if closeup:
                    yield "Smile"+side, smile_motion(x, y, z)
                else:
                    yield "Smile"+side, (sign*0.004*corner,0.006*corner+0.0027*cheek,
                                         0.0015*cheek-0.001*corner)
                connect = zone(a,0.,0.028,0.022)*zone(y,1.577,1.593,0.016)*front
                yield "Mouth width", (x*0.19*connect,0,-0.001*corner)
                yield "Pucker", (-x*0.28*connect,0,0.005*(1-u*u)*connect)
                jaw += (1.-jaw)*connect*(1-u**1.7)*clamp((1.587-y)/0.007)
            yield "Jaw open", (0, -0.009 * jaw, -0.0025 * jaw)
    if lip:
        seal = clamp(1 - (a / (lip_radius if fitted_seal else 0.026)) ** 2)
        line = original_skin.lip_seal(sign*min(1., a/lip_radius)) if fitted_seal else 1.585
        yield "Lip press", (0, (line - y) * 0.57 * seal, -0.0007 * seal)


def morphs(p, part):
    x,y,z = p
    a = abs(x)
    side = part[-1]
    sign = 1 if x > 0 else -1
    yield from expression(p, part)
    yield from original_body.morphs(p, part)
    if (part in ("head","beard","nose","nostril","mouth","lip.T","lip.B","mucosa",
                 "gingiva.T","gingiva.B","enamel.lower","tongue")
            or (dental_arch and part == "enamel") or part.startswith("ear.")
            or (joined_throat and part == "neck")):
        attach = original_body.jaw_influence(y, z) if joined_throat else 1.
        jaw = clamp((1.647-y)/0.086) * attach
        yield "Jaw width", (x*0.24*jaw,0,0)
        yield "Chin length", (0,-0.017*clamp((1.60-y)/0.055)*attach,0)
        cheek = zone(y,1.561,1.650,0.032)*clamp((a-0.022)/0.055)*attach
        yield "Cheek fullness", (x*0.10*cheek,0,z*0.048*cheek)
    if part in ("nose", "nostril"):
        taper=zone(y,1.600,1.678,0.012)*clamp((0.026-a)/0.010)
        tip=clamp((1.665-y)/0.046)*taper
        yield "Nose width", (0.32*x*tip,0,0)
        yield "Nose bridge", (0,0,0.48*(z-0.122)*taper)
        yield "Nose length", (0,-0.007*tip,0)
    if part.startswith("ear."):
        yield "Ear size", ((x-sign*0.085)*0.39,(y-1.639)*0.40,(z-0.02)*0.30)
    if part.startswith(("eye.","iris.","eyelid.","brow.")):
        center = original_eyes.orbit.pivot*.001 if closeup else .034
        yield "Eye spacing", (0.005*sign,0,-0.002*abs(x)/center)
        if part.startswith("brow."):
            yield "Brow lift."+side, (0,0.011,0)
            yield "Brow angle."+side, (0,0.007*(a-center)/0.026,0)
            yield "Brow weight", (0,(y-1.678)*0.36,0.0009)
        else:
            yield "Eye size", ((x-sign*center)*0.20,(y-1.658)*0.25,-0.07*(a-center))
            if sculpted_eyes:
                yield from original_eyes.lid_motion(x, y, part, closeup)
                return
            # Close both lid rims and compress the visible eye behind them.
            lid = part.startswith("eyelid.")
            yield "Blink."+side, (0,(1.657-y)*(0.86 if lid else 0.999),0.001 if lid else -0.007)
        if part.startswith("iris."):
            # Tangent of the eye cap at each iris sample, including the
            # limbus. Rigid translation lets it disappear on the far side.
            slope = -0.315 - 43.0 * (a - 0.034)
            yield "Gaze horizontal", (0.004,0,0.004*slope*sign)
            yield "Gaze vertical", (0,0.0035,0.00027)
            yield "Iris size", ((x-sign*0.034)*0.27,(y-1.6586)*0.27,0)
    if part in ("enamel.lower", "gingiva.B", "tongue"):
        # The exported shape keys can be used without a jaw animation.
        # Rotate the lower arch rigidly around the existing mandible pivot.
        angle = .066
        dy, dz = y - 1.615, z - .013
        yield "Jaw open", (0, dy*(math.cos(angle)-1.) - dz*math.sin(angle),
                          dy*math.sin(angle) + dz*(math.cos(angle)-1.))
        yield "Jaw shift", (.0065, 0, -.001 * sign)
    if part in ("mouth","lip.T","lip.B","mucosa"):
        corner=clamp(a/(lip_radius if sculpted_mouth else 0.026))**1.7
        line = original_skin.lip_seal(sign*min(1., a/lip_radius)) if fitted_seal else 1.585
        pull = smile_motion(x, y, z) if closeup else (sign*0.004*corner,0.006*corner,-0.001*corner)
        yield "Smile."+("L" if x>0 else "R"), pull
        yield "Mouth width", (x*0.19,0,-0.001*corner)
        yield "Pucker", (-x*0.28,0,0.005*(1-corner))
        if part == "mucosa":
            yield "Jaw open", (0, 0, -0.002 * (1.-corner))
        elif part == "mouth":
            if dental_arch:
                # The recessed wall stays behind the descending arch.
                yield "Jaw open", (0, -.003*clamp((line-y)/.010), 0)
            elif fitted_seal:
                # Carry the lower lining with the jaw. Recess the wet
                # seal behind the fixed incisors as the lips separate.
                follow = clamp(0.55 + (line-y)/0.0032)
                yield "Jaw open", (0, -0.007*follow*(1.-corner), -0.012*(1.-0.65*corner))
            else:
                yield "Jaw open", (0,-0.006*clamp((1.589-y)/0.006),0.0006)
        elif part == "lip.B":
            yield "Jaw open", (0,-0.007*(1-corner),0)
            yield "Lower lip", (0,(y-line)*0.48,0.001)
        else:
            yield "Upper lip", (0,(y-line)*0.48,0.001)
    if part.startswith("hair"):
        mass = clamp((y-1.666)/0.13)
        if hair_guides and "roots" in hair_guides:
            mass *= clamp((y-1.718)/0.05)
        yield "Hair volume", (x*mass*0.29,0.042*mass,(z-0.02)*mass*0.25)
        yield "Hair sweep", (0.037*mass*mass,0,-0.012*mass)


for i, (pos, _, part, *_) in enumerate(vertices):
    for name, delta in morphs(pos, part):
        if name not in keys:
            key = body.shape_key_add(name=name, from_mix=False)
            key.value = 0.0
            if not name.startswith(("Blink.", "Pucker", "Jaw open", "Hair volume", "Lip press", "Squint.")):
                key.slider_min = -0.7
        keys[name].data[i].co += Vector(xyz(delta))

if closeup:
    if sculpted_eyes:
        original_eyes.margin_dryness(mesh, vertices)
    # Fit to the smoothed loop frames and the finished expression deltas.
    original_eyes.blend_margins(mesh, vertices, mesh.color_attributes["Detail"], lash_rings, smile_motion)
    original_eyes.anchor_brow_motion(mesh, vertices)
    original_eyes.anchor_lash_motion(mesh, vertices, lash_rings)

if shared:
    # Everything above is authored in the generated rest frame. Carry it
    # onto the crowd's bind as the game's cook does (original_refit).
    moved = original_refit.warp(body, vertices, refit)
    original_refit.bones(rig, refit)
    original_refit.keep_stance(rig, crowd_motion)
    if closeup:
        original_hands.recoordinate(mesh, rig, original_rig.JOINT_NAMES)
    print("SHARED", refit["crowd_bind"], "largest vertex move mm", round(moved * 1000, 1))


if profile is not None:
    # Apply the scale once, after fitting. The mesh and head-bone groom
    # inherit it, while skin weights, shape keys and IK stay in bind units.
    if shared:
        object_scale = profile_scale(appearance, vertices, mesh)
    rig.scale = (object_scale,) * 3
    rig["Height (m)"] = profile["height_m"]
    bpy.context.view_layer.update()


def choose():
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    bpy.context.view_layer.objects.active = body


# Bake the default tint into vertex colours for interchange. Blender keeps
# the original shader inputs and mask for adjusting the palette.
choose()
rig.select_set(True)
export_materials = []
for slot, mat in materials.items():
    simple = bpy.data.materials.new("GLB " + slot)
    simple.use_nodes = True
    tree = simple.node_tree
    node = tree.nodes.get("Principled BSDF")
    node.inputs["Roughness"].default_value = mat.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value
    if sculpted_eyes:
        original_eyes.wet_surface(node, slot, closeup)
    if slot == "Tear line":
        # Interchange carries the film as a nearly clear, glossy blend.
        node.inputs["Alpha"].default_value = .08
        simple.surface_render_method = "BLENDED"
    if closeup and slot == "Hair":
        original_eyes.link_brow_finish(tree, node, brow_table)
    attr = tree.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "Display"
    if slot == "Skin" or (closeup and slot in ("Iris", "Tear film")):
        source = tree.nodes.new("ShaderNodeTexImage")
        source.image = complexion if slot == "Skin" else ocular[slot]
        mult = tree.nodes.new("ShaderNodeMixRGB")
        mult.blend_type = "MULTIPLY"
        mult.inputs[0].default_value = 1
        tree.links.new(source.outputs[0], mult.inputs[1])
        tree.links.new(attr.outputs[0], mult.inputs[2])
        tree.links.new(mult.outputs[0], node.inputs["Base Color"])
    else:
        tree.links.new(attr.outputs[0], node.inputs["Base Color"])
    export_materials.append(simple)
display = mesh.color_attributes.new(name="Display", type="FLOAT_COLOR", domain="POINT")
detail = mesh.color_attributes["Detail"]
for i, slot_id in enumerate(slots):
    slot = list(colors)[slot_id]
    r, g, b, alpha = detail.data[i].color
    c = Vector((1,1,1) if slot == "Skin" else colors[slot])
    if slot == "Hair":
        c = c.lerp(Vector(materials["Hair"].node_tree.nodes["Tips"].outputs[0].default_value[:3]), alpha * 0.56)
    display.data[i].color = (r*c.x, g*c.y, b*c.z, 1)
for i, mat in enumerate(export_materials):
    mesh.materials[i] = mat
mesh.color_attributes.active_color = display
if with_atlas:
    export_materials.append(original_surface.separate(mesh, vertices, slots, colors, atlas, maps, out))
bpy.ops.export_scene.gltf(filepath=str(out / "Rowan.glb"),use_selection=True,
                          export_format="GLB",export_animations=False,export_skins=True,
                          export_vertex_color='NAME', export_vertex_color_name="Head tint" if with_atlas else "Display",
                          export_all_vertex_colors=False,
                          export_morph=True,export_morph_normal=False,export_def_bones=True,
                          export_rest_position_armature=True)
if with_atlas:
    original_surface.embed(out / "Rowan.glb", maps)
if "--glb-only" in sys.argv:
    sys.exit(0)
for i, mat in enumerate(materials.values()):
    mesh.materials[i] = mat
mesh.color_attributes.remove(display)
choose()
if closeup and "--skin-relief" in sys.argv and "--no-skin-relief" not in sys.argv:
    original_skin.apply(mesh, materials["Skin"], materials["Lips"])
if with_atlas:
    original_surface.install(mesh, materials, maps)
for mat in export_materials:
    bpy.data.materials.remove(mat)
original_rig.rest_pose(rig)
hair = original_hair.style_hair(body, rig, hair_guides)
if shared:
    original_refit.hair(hair, refit)
face = original_refit.face_offset(rig) if shared else Vector()

# Studio objects are excluded from the game asset above.
def aim(obj, where):
    obj.rotation_euler = (Vector(where)-obj.location).to_track_quat("-Z","Y").to_euler()


def light(name, loc, color, energy, radius):
    lamp = bpy.data.lights.new(name, 'AREA')
    lamp.energy = energy
    lamp.color = color
    lamp.shape = "DISK"
    lamp.size = radius
    ob = bpy.data.objects.new(name, lamp)
    scene.collection.objects.link(ob)
    ob.location = loc
    aim(ob, (0,0,1.22))


light("Key", (-2.3,-3.2,4.2), (1.0,0.84,0.75), 226, 1.5)
light("Fill", (2.7,-2.0,2.25), (0.66,0.79,1.0), 101, 2.7)
light("Hair rim", (0.5,1.75,3.1), (1.,0.84,0.69), 107, 1.75)
world = bpy.data.worlds.new("Sky")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.26,0.35,0.47,1.)
scene.world = world
curve = [(-12,0),(1,0)] + [(1+2*math.sin(i*math.pi/64),2-2*math.cos(i*math.pi/64)) for i in range(1,33)] + [(3,12)]
sweep = bpy.data.meshes.new("Backdrop")
sweep.from_pydata([(x,y,z) for y,z in curve for x in (-12.,12.)], [],
                   [(i,i+1,i+3,i+2) for i in range(0,len(curve)*2-2,2)])
for face in sweep.polygons:
    face.use_smooth = True
floor = bpy.data.objects.new("Studio", sweep)
scene.collection.objects.link(floor)
floor.name = "Studio floor"
mat = bpy.data.materials.new("Blue slate")
mat.use_nodes = True
mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.074,0.101,0.139,1)
floor.data.materials.append(mat)
bpy.ops.object.camera_add()
camera = bpy.context.object
scene.camera = camera
camera.data.lens = 75
scene.render.engine = 'CYCLES'
scene.cycles.samples = 24
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 4
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.render.film_transparent = False
scene.render.threads_mode = "FIXED"
scene.render.threads = 6


def frame(full):
    if full:
        camera.location = Vector((1.33,-4.28,1.41)) * object_scale
        aim(camera, Vector((0.037,0,0.937)) * object_scale)
        scene.render.resolution_x, scene.render.resolution_y = 800,1152
    else:
        camera.location = (Vector((-0.26,-1.105,1.681)) + face) * object_scale
        aim(camera, (Vector((0.034,-0.012,1.603)) + face) * object_scale)
        scene.render.resolution_x, scene.render.resolution_y = 960,1024


def render(name,full=False):
    if body_only and name != "full":
        return
    frame(full)
    scene.render.filepath = str(out / (name+".png"))
    bpy.ops.render.render(write_still=True)


def style(settings):
    for key in list(keys)[1:]:
        key.value = settings.get(key.name,0.)
    bpy.context.view_layer.update()


def tint(name, code):
    mat = materials[name]
    mat.node_tree.nodes[name+" color"].outputs[0].default_value = (*rgb(code),1)
    mat.diffuse_color = (*rgb(code),1)


def accent(slot, amount):
    materials[slot].node_tree.nodes["Palette mix"].outputs[0].default_value = amount


choose()
frame(True)
body.active_shape_key_index = keys.find("Waist")
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.overlay.show_overlays = False
            space.region_3d.view_perspective = 'CAMERA'
            space.shading.type = 'MATERIAL'
        if area.type == "PROPERTIES":
            area.spaces.active.context = 'DATA'
scene.render.filepath = "//Rowan.png"
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(out / "Rowan.blend"))
print("ORIGINAL",len(mesh.vertices),"vertices,",len(mesh.polygons),"faces,",len(keys)-1,"morph targets")
if "--scene-only" in sys.argv:
    sys.exit(0)
original_pose.relax(rig)
snapshots = []


def snapshot(x, angle):
    # Freeze each evaluated setting into a display copy for a single comparison
    # render. Only the editable character is saved in the authoring file.
    bpy.context.view_layer.update()
    posed = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    geom = bpy.data.meshes.new_from_object(posed)
    for i, mat in enumerate(geom.materials):
        geom.materials[i] = mat.copy()
    copy = bpy.data.objects.new("Fitting",geom)
    scene.collection.objects.link(copy)
    copy.location.x = x - 0.03
    if profile is not None:
        copy.scale = (object_scale,) * 3
    copy.rotation_euler.z = math.radians(angle)
    copy.hide_render = True
    bpy.context.view_layer.update()
    strand = original_hair.snapshot_hair(hair, copy)
    if profile is not None:
        # The groom's world matrix already includes the rig scale.
        strand.matrix_world = copy.matrix_world @ body.matrix_world.inverted() @ hair.matrix_world
    snapshots.extend([copy, strand])


def group_portrait(name, location, target, size):
    body.hide_render = hair.hide_render = True
    for obj in snapshots:
        obj.hide_render = False
    scene.render.resolution_x, scene.render.resolution_y = size
    camera.location = location
    if profile is not None:
        camera.location.z *= object_scale
        target = Vector(target) * object_scale
    aim(camera, target)
    scene.render.filepath = str(out / (name + ".png"))
    bpy.ops.render.render(write_still=True)
    body.hide_render = hair.hide_render = False
    for obj in snapshots:
        obj.hide_render = True
    snapshots.clear()


if not body_only:
    style({"Inner brow.L":0.7, "Inner brow.R":0.58, "Outer brow.L":-0.26,
           "Gaze horizontal":-0.46, "Jaw open":0.43, "Lower lip down.R":0.14,
           "Smile.L":-0.44, "Smile.R":-0.26})
    snapshot(-0.296, 4)
    style({"Squint.R":0.62, "Squint.L":0.34, "Inner brow.L":-0.68, "Inner brow.R":-0.63,
           "Outer brow.L":0.36, "Nostril flare.L":0.68, "Sneer.L":0.42, "Lip press":0.32,
           "Mouth shift":0.4, "Jaw shift":0.25, "Gaze horizontal":0.36})
    snapshot(0, -6)
    style({"Squint.L":0.40, "Squint.R":0.30, "Cheek lift.L":0.64, "Cheek lift.R":0.56,
           "Dimple.L":0.43, "Smile.L":0.81, "Smile.R":0.72, "Outer brow.R":0.5,
           "Brow lift.R":0.19, "Gaze horizontal":-0.54})
    snapshot(0.296, 5)
    group_portrait("expressions", Vector((0.002, -2.16, 1.68)) + face, Vector((0.002, 0, 1.675)) + face, (1780, 680))
style({})
snapshot(0, 7)
style({"Smile.L":0.22,"Smile.R":0.15,"Gaze horizontal":0.02,"Cheek lift.L":0.21,"Dimple.L":0.1,
       "Brow lift.R":0.16,"Brow angle.L":-0.08,"Eye size":-0.16})
render("portrait")
render("full",True)
style({"Smile.L":0.38, "Smile.R":0.24, "Brow lift.L":0.12, "Brow angle.L":0.1,
       "Chest":0.20, "Shoulders":0.31, "Upper back":0.29, "Waist":0.22,
       "Leg build":0.24, "Arm build":0.21, "Body fat":0.92,
       "Hip width":0.36, "Seat":0.26, "Calves":0.23})
tint("Hair","563120")
tint("Top","265b5f" if training else "76503d")
render("expression")
render("broad",True)
snapshot(-0.78, 22)
style({"Gaze horizontal":0.22, "Brow lift.R":0.11, "Brow angle.L":-0.1,
       "Shoulders":-0.38, "Waist":-0.43, "Chest":-0.26, "Leg build":-0.34,
       "Body fat":-0.54, "Hip width":-0.12, "Arm build":-0.31, "Lean muscle":0.15})
tint("Hair","262332")
tint("Top","474e63")
accent("Bottom",0.36)
render("lean",True)
snapshot(0.78, -24)
group_portrait("variations", (0,-5.95,1.36), (0,0,0.94), (1536,1152))

# Matched angles expose the chest depth, posture and seat in a single fitting.
style({"Lean muscle":0.64, "Upper back":0.15, "Body fat":-0.26, "Calves":0.18})
tint("Top","263f5b" if training else "485650")
accent("Bottom",0.)
for x, angle in ((-0.8, 7), (0., 91), (0.8, 173)):
    snapshot(x, angle)
group_portrait("body-turns", (0,-5.95,1.12), (0,0,0.94), (1800,1350))

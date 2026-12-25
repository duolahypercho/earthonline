"""Shared materials. Every builder takes materials from here so the parts merge without duplicates.

    import mats
    mats.get("VehicleTrimBlack")                 the plain role
    mats.get("VehicleInteriorTrim | seat shell", base=(.05,.06,.07), rough=.55)   role + words for its own colour
    mats.paint()                                 VehiclePaint with the paint scheme preview ("silver-red" by default)
    mats.set_scheme("wings")                     repaint the preview; custom: set_scheme("silver-red", a="#00aa55")
The text before " | " must be a game role from CONTRACT.md. Game export uses the plain Principled values.
"""
import json
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
LIV = json.loads((ROOT / "liveries.json").read_text())

# role: base colour (linear), roughness, metallic, extra
R = {
    "VehiclePaint": ((.38, .41, .43), .34, .35, {"Coat Weight": .7, "Coat Roughness": .12}),
    "VehicleWindshield": ((.012, .018, .016), .02, 0, {"glass": .22}), "VehicleGlass": ((.012, .018, .016), .03, 0, {"glass": .48}), "VehicleGlassTint": ((.010, .013, .013), .03, 0, {"glass": .68}),
    "VehicleInstrumentGlass": ((.9, .9, .9), .03, 0, {"glass": .06}),
    "VehicleHeadlampLens": ((.92, .94, .95), .04, 0, {"glass": .06}), "VehicleTaillampLens": ((.55, .015, .015), .08, 0, {"glass": .45}), "VehicleIndicatorLens": ((.90, .28, .02), .08, 0, {"glass": .45}), "VehicleReverseLens": ((.9, .9, .9), .08, 0, {"glass": .2}),
    "VehicleHeadlamp": ((.9, .92, 1), .2, 0, {"emit": 1.0}), "VehicleDRL": ((.9, .95, 1), .2, 0, {"emit": 1.0}), "VehicleTaillamp": ((.5, .01, .01), .3, 0, {"emit": .25}), "VehicleBrakeLamp": ((.55, .01, .01), .3, 0, {"emit": .1}),
    "VehicleIndicator": ((.9, .3, .02), .3, 0, {"emit": .15}), "VehicleReverse": ((.85, .85, .85), .3, 0, {"emit": .05}), "VehicleSignLED": ((1, .5, .06), .4, 0, {"emit": 2.0}), "VehicleScreen": ((.02, .05, .06), .2, 0, {"emit": .3}),
    "VehicleLampReflector": ((.86, .87, .88), .08, 1, {}), "VehicleMirror": ((.92, .93, .94), .02, 1, {}),
    "VehicleTyre": ((.018, .018, .018), .82, 0, {}), "VehicleAlloy": ((.72, .73, .74), .18, 1, {}), "VehicleRimLip": ((.75, .76, .77), .22, 1, {}), "VehicleWheelSteel": ((.45, .46, .47), .45, 1, {}), "VehicleBrakeDisc": ((.28, .26, .25), .5, 1, {}), "VehicleCaliper": ((.12, .12, .12), .55, .6, {}),
    "VehicleMetalCast": ((.20, .20, .20), .6, .8, {}), "VehicleMetalDark": ((.07, .07, .075), .5, .7, {}), "VehicleSteel": ((.50, .51, .52), .35, 1, {}), "VehicleBrushed": ((.62, .63, .64), .32, 1, {}), "VehicleChrome": ((.80, .81, .82), .08, 1, {}),
    "VehicleUnderbody": ((.02, .02, .02), .85, 0, {}), "VehicleTrimBlack": ((.022, .022, .024), .6, 0, {}), "VehicleTrimGloss": ((.012, .012, .014), .12, 0, {}), "VehicleTrimSatin": ((.055, .056, .06), .42, 0, {}), "VehicleRubberSeal": ((.015, .015, .015), .75, 0, {}),
    "VehicleInterior": ((.11, .12, .13), .6, 0, {}), "VehicleInteriorTrim": ((.30, .31, .32), .55, 0, {}), "VehicleSeatFabric": ((.05, .07, .10), .9, 0, {}), "VehicleSeatInsert": ((.10, .13, .17), .85, 0, {}), "VehicleLeather": ((.03, .03, .032), .5, 0, {}),
    "VehicleFloor": ((.055, .057, .06), .75, 0, {}), "VehicleHeadliner": ((.62, .61, .57), .8, 0, {}), "VehicleBelt": ((.03, .03, .03), .8, 0, {}), "VehicleGrille": ((.03, .03, .03), .5, 0, {}), "VehicleMesh": ((.03, .03, .03), .5, .3, {}), "VehicleVent": ((.04, .04, .042), .55, 0, {}), "VehicleSpeaker": ((.03, .03, .03), .7, 0, {}),
    "VehicleLiveryYellow": ((.80, .50, .03), .45, 0, {}), "VehicleLiveryWhite": ((.80, .80, .78), .45, 0, {}), "VehicleLiveryDark": ((.06, .06, .065), .45, 0, {}),
}


def _bsdf(m):
    return next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")


def srgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in c)


def get(name, base=None, rough=None, metal=None):
    role = name.split(" | ")[0]
    if role not in R:
        raise ValueError(f"{role} is not a shared role; see CONTRACT.md")
    m = bpy.data.materials.get(name)
    if m:
        return m
    b0, r0, m0, x = R[role]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = _bsdf(m)
    b.inputs["Base Color"].default_value = (*(base or b0), 1)
    b.inputs["Roughness"].default_value = r0 if rough is None else rough
    b.inputs["Metallic"].default_value = m0 if metal is None else metal
    for k, v in x.items():
        if k == "glass":
            b.inputs["Alpha"].default_value = v
            m.surface_render_method = "BLENDED"
        elif k == "emit":
            b.inputs["Emission Color"].default_value = (*(base or b0), 1)
            b.inputs["Emission Strength"].default_value = v
        else:
            b.inputs[k].default_value = v
    m.diffuse_color = (*(base or b0), 1)
    return m


def refresh(*roles):
    """Give the plain role materials that came in from saved parts the current table values."""
    for name in roles:
        f = bpy.data.materials.get(name)
        if f:
            b0, r0, m0, x = R[name]
            b = _bsdf(f)
            b.inputs["Base Color"].default_value = (*b0, 1)
            b.inputs["Roughness"].default_value = r0
            b.inputs["Metallic"].default_value = m0
            if "glass" in x:
                b.inputs["Alpha"].default_value = x["glass"]


def paint():
    m = bpy.data.materials.get("VehiclePaint")
    if not m:
        m = get("VehiclePaint")
        set_scheme(LIV["default"])
    return m


def set_scheme(name, **custom):
    """Preview only: colours the paint by position, the way the game's shader does."""
    s = LIV["schemes"][name]
    col = {**s["colors"], **custom}
    m = get("VehiclePaint")
    t = m.node_tree
    b = _bsdf(m)
    for n in list(t.nodes):
        if n.type not in ("BSDF_PRINCIPLED", "OUTPUT_MATERIAL"):
            t.nodes.remove(n)
    N = t.nodes.new
    geo = N("ShaderNodeNewGeometry")
    sep = N("ShaderNodeSeparateXYZ")
    t.links.new(geo.outputs["Position"], sep.inputs[0])

    def math(op, a, c):
        n = N("ShaderNodeMath")
        n.operation = op
        for i, v in enumerate((a, c)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                t.links.new(v, n.inputs[i])
        return n.outputs[0]

    X, Y, Z = sep.outputs
    XX = math("MULTIPLY", X, X)
    out = N("ShaderNodeRGB")
    out.outputs[0].default_value = (*srgb(col["base"]), 1)
    cur, metal = out.outputs[0], (.45 if "base" in s["metallic"] else 0)
    for z in s["zones"]:
        yy = math("SUBTRACT", Y, math("MULTIPLY", math("SUBTRACT", Z, z["z"][0]), z.get("slant", 0)))
        zz = math("SUBTRACT", Z, math("ADD", math("MULTIPLY", Y, z.get("shear", 0)), math("MULTIPLY", XX, z.get("bow", 0))))
        k = math("MULTIPLY", math("MULTIPLY", math("GREATER_THAN", yy, z["y"][0]), math("LESS_THAN", yy, z["y"][1])),
                 math("MULTIPLY", math("GREATER_THAN", zz, z["z"][0]), math("LESS_THAN", zz, z["z"][1])))
        mix = N("ShaderNodeMix")
        mix.data_type = "RGBA"
        t.links.new(k, mix.inputs["Factor"])
        ca = [i for i in mix.inputs if i.type == "RGBA"]
        t.links.new(cur, ca[0])
        ca[1].default_value = (*srgb(col[z["color"]]), 1)
        cur = next(o for o in mix.outputs if o.type == "RGBA")
        metal = math("ADD", math("MULTIPLY", metal, math("SUBTRACT", 1, k)), math("MULTIPLY", k, .45 if z["color"] in s["metallic"] else 0))
    b = _bsdf(m)
    t.links.new(cur, b.inputs["Base Color"])
    if isinstance(metal, (int, float)):
        b.inputs["Metallic"].default_value = metal
    else:
        t.links.new(metal, b.inputs["Metallic"])
    f = bpy.data.materials.get("VehicleBrushed | window frame")
    if f:  # bare aluminium, or painted in one of the scheme's colours
        bare = s["frames"] == "aluminium"
        fb = _bsdf(f)
        fb.inputs["Base Color"].default_value = (*(R["VehicleBrushed"][0] if bare else srgb(col[s["frames"]])), 1)
        fb.inputs["Metallic"].default_value = 1 if bare else 0
    return m

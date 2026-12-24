"""The rooms people work and shop in, behind the windows of towers and streets: offices (0 to 7), tower
lobbies (16, 17) and shops (19 to 23). Read by build-furnished-rooms.py, whose helpers it builds with:

  blender -b --factory-startup --python scripts/assets/build-furnished-rooms.py -- --room 1 --out DIR --view

From the street an office is mostly its ceiling, so that is built as ceilings are: a 2 ft tee grid, 4000 lm
troffers, slot and cone diffusers, sprinklers. Lamps are given in lumens, and `lux` prints what they give the
working height, to hold against EN 12464-1: 500 lx on a desk, 300 in a shop, 100 in an entrance hall.
Sources: external/cc0 (rooms-2026-12-23.json, rooms-textures-2026-12-23.json, rooms-work-2026-12-24.json) and
external/cc0/rooms-work-drawn, where draw.py draws the screens, boards and labels. No real brand anywhere.
"""
import contextlib
import math
import os

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

c = None  # build-furnished-rooms.py itself: `rooms` sets it

# as rooms.wgsl frames them, at their middle depth: an office's two 1.5 m panes under a 2.75 m ceiling
# (`rm_office_floor`), a 4.2 x 3.0 m ground floor pane of a lobby
OFFICE = dict(rw=5.7, rh=2.97, depth=8.1)
LOBBY = dict(rw=8.2, rh=4.07, depth=9.5)
# the panes those rooms are seen through, by the room's width: sill, middle to side, head (`rm_office_floor`, `rm_hybrid_room`)
PANES = {5.7: (0.75, 1.5, 2.65), 8.2: (0.12, 2.1, 3.12), 5.3: (0.25, 2.1, 3.25)}
NEAR, MID, FAR = 0.14, 0.42, 0.72  # the three cards, over the depth
FOOT = 0.3048
G = 2 * FOOT  # a ceiling's or a carpet's tile
# the pictures' watts a lumen: `night_lm` in v1 is made for walls this bright (0.7 to 0.8 of its range at 500 lx)
WATT = 20.0 / 683.0
SCREEN = 250.0 / 1768.0  # a monitor's white, 250 cd/m2, over the lens the shader takes for 1 (`RW_LENS_CD`)
DRAWN = '../rooms-work-drawn/'
BLACK = (0.02, 0.02, 0.022)


# ---- surfaces, each made the first time a room asks for it

_means = {}


def tone(name, folder, metres, rgb, even=0.0, **k):
    """A measured surface whose mean colour is `rgb` (linear reflectance), its own pattern kept, or `even` of it taken out."""
    m = c.surface(name, folder, metres, **k)
    mix = next(n for n in m.node_tree.nodes if n.type == 'MIX')
    a, tint = [s for s in mix.inputs if s.type == 'RGBA'][:2]
    if folder not in _means:
        im = a.links[0].from_node.image
        px = np.empty(len(im.pixels), dtype=np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(-1, im.channels)[::97, :3]
        _means[folder] = np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4).mean(0)
    tint.default_value = tuple(float(q / max(p, 1e-3)) for q, p in zip(rgb, _means[folder])) + (1.0,)
    if even:
        nt = m.node_tree
        less = nt.nodes.new('ShaderNodeMix')
        less.data_type, less.inputs[0].default_value = 'RGBA', even
        p, q = [s for s in less.inputs if s.type == 'RGBA'][:2]
        q.default_value = tuple(float(v) for v in _means[folder]) + (1.0,)
        nt.links.new(a.links[0].from_socket, p)
        nt.links.new(next(s for s in less.outputs if s.type == 'RGBA'), a)
    return m


def lit(name, rgb, strength, share, rough=0.5):
    """Something that shines: `share` of the shader's lens (1768 cd/m2) goes into the picture."""
    m = c.plain(name, rgb, rough, glow=strength)
    for n in m.node_tree.nodes:
        if n.type == 'OUTPUT_AOV' and n.aov_name == 'emit_aov':
            n.inputs['Value'].default_value = share
    return m


def drawn(name, file, cell=(0, 0, 1, 1), rough=0.75, shine=0.0):
    """Printed matter from rooms-work-drawn, or with `shine` a lit screen of it."""
    m = c.printed(name, DRAWN + file, cell, rough)
    if shine:
        nt = m.node_tree
        p, t = c.principled(m), next(n for n in nt.nodes if n.type == 'TEX_IMAGE')
        nt.links.new(t.outputs[0], p.inputs['Emission Color'])
        p.inputs['Emission Strength'].default_value = 1768.0 * shine * WATT
        for n in nt.nodes:
            if n.type == 'OUTPUT_AOV' and n.aov_name == 'emit_aov':
                grey = nt.nodes.new('ShaderNodeRGBToBW')
                k = nt.nodes.new('ShaderNodeMath')
                k.operation, k.inputs[1].default_value = 'MULTIPLY', shine
                nt.links.new(t.outputs[0], grey.inputs[0])
                nt.links.new(grey.outputs[0], k.inputs[0])
                nt.links.new(k.outputs[0], n.inputs['Value'])
    return m


def mottled(name, dark, light, size, rough=0.7):
    """Crust, cheese, stone: two colours mixed by noise with grains of `size` metres."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    p = c.principled(m)
    at, no, mx = nt.nodes.new('ShaderNodeTexCoord'), nt.nodes.new('ShaderNodeTexNoise'), nt.nodes.new('ShaderNodeMix')
    no.inputs['Scale'].default_value, no.inputs['Detail'].default_value = 1.0 / size, 4.0
    mx.data_type = 'RGBA'
    a, b = [s for s in mx.inputs if s.type == 'RGBA'][:2]
    a.default_value, b.default_value = tuple(dark) + (1.0,), tuple(light) + (1.0,)
    ramp = nt.nodes.new('ShaderNodeMapRange')
    ramp.inputs['From Min'].default_value, ramp.inputs['From Max'].default_value = 0.36, 0.64
    nt.links.new(at.outputs['Object'], no.inputs['Vector'])
    nt.links.new(no.outputs[0], ramp.inputs['Value'])
    nt.links.new(ramp.outputs[0], mx.inputs[0])
    out = next(s for s in mx.outputs if s.type == 'RGBA')
    nt.links.new(out, p.inputs['Base Color'])
    p.inputs['Roughness'].default_value = rough
    c.aov(m, out, rough)
    return m


def screen(i, name='screens.png', shine=SCREEN):
    return drawn(f'screen{i}', name, (i % 4 / 4, 1 - (i // 4 + 1) / 4, (i % 4 + 1) / 4, 1 - i // 4 / 4), 0.35, shine)


# reflectances after EN 12464-1 (ceiling 0.7 to 0.9, walls 0.5 to 0.8, floor 0.1 to 0.6) and paint makers' light values
MAKE = {
    'tile_a': lambda: tone('ceiling tile', 'painted_plaster_wall', 1.2, (0.79, 0.79, 0.775), 0.85, bump=0.15),
    'tile_b': lambda: tone('ceiling tile, older', 'painted_plaster_wall', 1.2, (0.77, 0.767, 0.748), 0.85, bump=0.15),
    'tile_c': lambda: tone('ceiling tile, newer', 'painted_plaster_wall', 1.2, (0.81, 0.81, 0.797), 0.85, bump=0.15),
    'tile_d': lambda: tone('ceiling tile, stained', 'painted_plaster_wall', 1.2, (0.74, 0.725, 0.685), 0.85, bump=0.15),
    'board': lambda: tone('ceiling board', 'painted_plaster_wall', 2.0, (0.80, 0.79, 0.77), 0.9, bump=0.08),
    'wall': lambda: tone('wall', 'painted_plaster_wall', 2.0, (0.70, 0.69, 0.66), 0.7, bump=0.15),
    'wall_warm': lambda: tone('wall, warm', 'painted_plaster_wall', 2.0, (0.70, 0.65, 0.57), 0.7, bump=0.15),
    'wall_blue': lambda: tone('wall, blue grey', 'painted_plaster_wall', 2.0, (0.105, 0.16, 0.20), 0.7, bump=0.15),
    'wall_green': lambda: tone('wall, green', 'painted_plaster_wall', 2.0, (0.085, 0.12, 0.10), 0.7, bump=0.15),
    'wall_dark': lambda: tone('wall, dark', 'painted_plaster_wall', 2.0, (0.045, 0.05, 0.058), 0.7, bump=0.15),
    'brick': lambda: c.surface('brick', 'brick_wall_006', 2.6),
    'brick_white': lambda: tone('brick, painted', 'brick_wall_006', 2.6, (0.60, 0.58, 0.54)),
    'slab': lambda: tone('concrete', 'concrete_wall_008', 3.0, (0.34, 0.33, 0.31)),
    'carpet_a': lambda: tone('carpet', 'ambientcg/Carpet012', 0.9, (0.060, 0.068, 0.080)),
    'carpet_b': lambda: tone('carpet, next', 'ambientcg/Carpet012', 0.9, (0.080, 0.088, 0.100)),
    'carpet_c': lambda: tone('carpet, warm', 'ambientcg/Carpet014', 0.6, (0.17, 0.155, 0.135), 0.4, bump=0.4),
    'carpet_d': lambda: tone('carpet, warm, next', 'ambientcg/Carpet014', 0.6, (0.21, 0.19, 0.165), 0.4, bump=0.4),
    'concrete': lambda: tone('concrete floor', 'concrete_floor_worn_001', 3.0, (0.25, 0.24, 0.225), rough_add=-0.25),
    'boards': lambda: c.surface('boards', 'laminate_floor_02', 1.7, turn=math.pi / 2),
    'oak': lambda: c.surface('oak', 'oak_veneer_01', 1.83, turn=math.pi / 2),  # the picture's grain runs up, the walnut's along
    'oak_up': lambda: c.surface('oak_up', 'oak_veneer_01', 1.83),
    'walnut': lambda: tone('walnut', 'american_walnut_veneer', 1.0, (0.165, 0.100, 0.060)),
    'walnut_up': lambda: tone('walnut_up', 'american_walnut_veneer', 1.0, (0.165, 0.100, 0.060), turn=math.pi / 2),
    'mahogany': lambda: tone('mahogany', 'american_walnut_veneer', 1.0, (0.085, 0.030, 0.016), rough_add=-0.15, turn=math.pi / 2),
    'white_top': lambda: c.plain('white laminate', (0.74, 0.74, 0.73), 0.35),
    'white': lambda: c.plain('white enamel', (0.76, 0.76, 0.75), 0.4),
    'tee': lambda: c.plain('tee', (0.82, 0.82, 0.81), 0.45),
    'reveal': lambda: c.plain('reveal', (0.36, 0.36, 0.35), 0.8),  # estimate: the shaded step of a tegular tile's edge
    'grey': lambda: c.plain('grey plastic', (0.30, 0.31, 0.32), 0.5),
    'steel_grey': lambda: c.plain('grey enamel', (0.42, 0.43, 0.43), 0.42),
    'black': lambda: c.plain('black', BLACK, 0.42),
    'dark': lambda: c.plain('gap', (0.012, 0.012, 0.013), 0.9),
    'rubber': lambda: c.plain('rubber', (0.03, 0.03, 0.032), 0.75),
    'chrome': lambda: c.plain('chrome', (0.62, 0.61, 0.60), 0.16, 1.0),
    'steel': lambda: c.plain('steel', (0.52, 0.52, 0.51), 0.33, 1.0),
    'galv': lambda: c.plain('galv', (0.52, 0.52, 0.50), 0.38, 0.6),
    'brass': lambda: c.plain('brass', (0.58, 0.40, 0.17), 0.28, 1.0),
    'red': lambda: c.plain('red enamel', (0.42, 0.02, 0.02), 0.32),
    'paper': lambda: c.plain('paper', (0.80, 0.79, 0.76), 0.85),
    'china': lambda: c.plain('china', (0.76, 0.74, 0.70), 0.22),
    'china_blue': lambda: c.plain('china, blue', (0.10, 0.17, 0.22), 0.3),
    'glass': lambda: c.plain('clear glass', (0.75, 0.80, 0.78), 0.05, glass=True),
    'pane': lambda: c.plain('inside of the panes', (0.14, 0.145, 0.14), 0.5),
    'frost': lambda: c.plain('frosted band', (0.80, 0.83, 0.82), 0.6),
    'mesh': lambda: tone('chair mesh', 'ambientcg/Fabric061', 0.12, (0.035, 0.036, 0.04)),
    'mesh_grey': lambda: tone('chair mesh, grey', 'ambientcg/Fabric061', 0.12, (0.17, 0.18, 0.19)),
    'seat': lambda: tone('seat cloth', 'jogging_melange', 0.27, (0.05, 0.052, 0.058)),
    'seat_blue': lambda: tone('seat cloth, blue', 'jogging_melange', 0.27, (0.045, 0.085, 0.15)),
    'felt': lambda: tone('felt', 'jogging_melange', 0.27, (0.20, 0.235, 0.24)),
    'felt_ochre': lambda: tone('felt, ochre', 'jogging_melange', 0.27, (0.40, 0.245, 0.075)),
    'cloth_grey': lambda: tone('sofa cloth', 'ambientcg/Fabric061', 0.3, (0.21, 0.205, 0.19)),
    'leather': lambda: tone('black leather', 'fabric_leather_02', 0.5, (0.030, 0.028, 0.027)),
    'leather_tan': lambda: c.surface('leather, tan', 'brown_leather', 0.4, tint=(0.95, 0.80, 0.68)),
    'lens': lambda: lit('lens', (0.96, 0.98, 1.0), 5.0, 1.0),
    'wing': lambda: lit('lit reflector', (0.92, 0.94, 0.95), 2.2, 0.42),
    'bulb': lambda: lit('bulb', (1.0, 0.95, 0.86), 14.0, 1.0),
    'shade': lambda: lit('lamp shade', (0.92, 0.84, 0.70), 2.6, 0.55, 0.8),
    'exit': lambda: drawn('exit', 'exit.png', shine=0.05),
    'whiteboard': lambda: drawn('whiteboard', 'whiteboard.png', rough=0.25),
    'directory': lambda: drawn('directory', 'directory.png', rough=0.4),
    'pinboard': lambda: drawn('pinboard', 'pinboard.png', rough=0.9),
    'slide': lambda: drawn('slide', 'slide.png', rough=0.3, shine=0.2),
    # the lobbies and the other offices
    'travertine': lambda: tone('travertine', 'ambientcg/Travertine009', 2.4, (0.50, 0.42, 0.33), rough_add=-0.1, bump=0.4),
    'stone_dark': lambda: tone('dark marble', 'ambientcg/Marble016', 2.0, (0.030, 0.030, 0.032), rough_add=-0.15, bump=0.2),
    'stone_green': lambda: tone('green marble', 'ambientcg/Marble016', 1.6, (0.028, 0.060, 0.046), rough_add=-0.15, bump=0.2),
    'stone_cream': lambda: tone('cream marble', 'ambientcg/Marble012', 1.6, (0.52, 0.42, 0.29), rough_add=-0.15, bump=0.2),
    'terrazzo_dark': lambda: tone('grey terrazzo', 'ambientcg/Terrazzo005', 1.6, (0.26, 0.255, 0.25), 0.4, rough_add=-0.2),
    'steel_door': lambda: c.plain('lift door', (0.50, 0.50, 0.49), 0.28, 1.0),
    'brass_dull': lambda: c.plain('aged brass', (0.42, 0.29, 0.12), 0.36, 1.0),
    'cove': lambda: lit('cove', (1.0, 0.93, 0.82), 2.0, 0.55),
    'cloth_sand': lambda: tone('sofa cloth, sand', 'ambientcg/Fabric061', 0.3, (0.46, 0.40, 0.32)),
    'rug': lambda: tone('rug', 'ambientcg/Carpet014', 0.8, (0.17, 0.165, 0.16)),
    'rug_red': lambda: tone('rug, red', 'ambientcg/Carpet014', 0.8, (0.095, 0.020, 0.017), 0.4, bump=0.3),
    'ply': lambda: c.surface('birch ply', 'ash_veneer', 1.5),
    'card': lambda: c.plain('grey board', (0.52, 0.50, 0.46), 0.85),
    'law_tan': lambda: c.plain('law reports, tan', (0.36, 0.235, 0.115), 0.6),
    'law_red': lambda: c.plain('law reports, red', (0.20, 0.018, 0.018), 0.55),
    'law_navy': lambda: c.plain('law reports, blue', (0.022, 0.034, 0.075), 0.55),
    'law_green': lambda: c.plain('law reports, green', (0.020, 0.055, 0.032), 0.55),
    'green_shade': lambda: lit('green glass shade', (0.020, 0.16, 0.060), 0.35, 0.05, 0.12),
    # the shops
    'mahogany_flat': lambda: tone('mahogany, lying', 'american_walnut_veneer', 1.0, (0.10, 0.035, 0.018), rough_add=-0.2),
    'plank': lambda: tone('old planks', 'wooden_floor_02', 2.0, (0.10, 0.058, 0.032)),
    'joist': lambda: tone('joists, painted dark', 'wooden_floor_02', 2.0, (0.030, 0.029, 0.030)),
    'plank_floor': lambda: tone('worn plank floor', 'wooden_floor_02', 2.0, (0.125, 0.070, 0.038), rough_add=-0.1, turn=math.pi / 2),
    'tin': lambda: c.plain('pressed tin, painted', (0.40, 0.33, 0.22), 0.55),
    'tin_white': lambda: c.plain('pressed tin, white', (0.74, 0.72, 0.67), 0.4),
    'wall_ochre': lambda: tone('wall, ochre', 'painted_plaster_wall', 2.0, (0.44, 0.27, 0.11), 0.5, bump=0.2),
    'wall_white': lambda: tone('wall, white', 'plastered_wall_04', 3.2, (0.76, 0.745, 0.71), 0.65, bump=0.4),
    'wall_rose': lambda: tone('wall, clay', 'plastered_wall_04', 3.2, (0.50, 0.35, 0.28), 0.5, bump=0.4),
    'wall_wine': lambda: tone('wall, wine', 'plastered_wall_04', 3.2, (0.13, 0.045, 0.042), 0.4, bump=0.4),
    'tiles': lambda: c.surface('white tiles', 'long_white_tiles', 1.27),
    'terrazzo': lambda: tone('terrazzo', 'ambientcg/Terrazzo005', 1.5, (0.52, 0.50, 0.46), 0.35, rough_add=-0.1),
    'marble': lambda: c.surface('marble', 'ambientcg/Marble012', 1.3, tint=(1.45, 1.42, 1.33), rough_add=-0.1, bump=0.3),
    'mirror': lambda: c.plain('mirror', (0.80, 0.82, 0.81), 0.04, 1.0),
    'g_green': lambda: c.plain('bottle, green', (0.012, 0.030, 0.014), 0.08),
    'g_brown': lambda: c.plain('bottle, brown', (0.030, 0.013, 0.005), 0.08),
    'g_whisky': lambda: c.plain('bottle, whisky', (0.36, 0.125, 0.018), 0.08),
    'g_clear': lambda: c.plain('bottle, clear', (0.42, 0.46, 0.45), 0.06),
    'g_red': lambda: c.plain('bottle, red', (0.30, 0.012, 0.012), 0.08),
    'g_straw': lambda: c.plain('bottle, straw', (0.42, 0.36, 0.13), 0.08),
    'g_blue': lambda: c.plain('bottle, blue', (0.02, 0.07, 0.20), 0.08),
    'cork': lambda: c.plain('cork', (0.42, 0.27, 0.15), 0.9),
    'opal': lambda: lit('opal glass', (1.0, 0.93, 0.80), 2.4, 1.0, 0.3),
    'edison': lambda: lit('bulb, clear', (1.0, 0.72, 0.36), 30.0, 1.0, 0.2),
    'strip': lambda: lit('shelf light', (1.0, 0.88, 0.70), 2.0, 0.75),
    'cooler': lambda: lit('cooler light', (0.92, 0.97, 1.0), 2.0, 0.6),
    'crust': lambda: mottled('crust', (0.18, 0.065, 0.018), (0.52, 0.27, 0.095), 0.045, 0.6),
    'crust_dark': lambda: mottled('dark crust', (0.055, 0.022, 0.010), (0.26, 0.11, 0.040), 0.04, 0.6),
    'flour': lambda: mottled('floured crust', (0.42, 0.24, 0.11), (0.78, 0.68, 0.54), 0.03, 0.85),
    'glaze': lambda: mottled('glaze', (0.32, 0.13, 0.035), (0.60, 0.33, 0.12), 0.02, 0.25),
    'choc': lambda: c.plain('chocolate', (0.040, 0.018, 0.010), 0.35),
    'icing': lambda: c.plain('icing', (0.76, 0.70, 0.64), 0.4),
    'pink': lambda: c.plain('pink icing', (0.66, 0.24, 0.27), 0.4),
    'cheese': lambda: mottled('cheese', (0.58, 0.37, 0.11), (0.68, 0.48, 0.18), 0.05, 0.5),
    'cheese_pale': lambda: mottled('pale cheese', (0.66, 0.57, 0.36), (0.74, 0.67, 0.48), 0.04, 0.5),
    'rind': lambda: mottled('rind', (0.24, 0.17, 0.09), (0.46, 0.36, 0.22), 0.03, 0.85),
    'wax': lambda: c.plain('red wax', (0.36, 0.022, 0.016), 0.35),
    'ham': lambda: mottled('ham', (0.34, 0.075, 0.055), (0.62, 0.32, 0.26), 0.035, 0.4),
    'salami': lambda: mottled('salami', (0.30, 0.20, 0.17), (0.62, 0.55, 0.50), 0.03, 0.8),
    'leaf': lambda: mottled('greens', (0.035, 0.085, 0.015), (0.13, 0.24, 0.045), 0.03, 0.6),
    'pickle': lambda: c.plain('pickles', (0.17, 0.19, 0.030), 0.3),
    'tomato': lambda: c.plain('sauce', (0.36, 0.035, 0.015), 0.3),
    'kraft': lambda: c.plain('kraft paper', (0.42, 0.29, 0.18), 0.8),
    'chalk_deli': lambda: drawn('chalk deli', 'chalk-deli.png', rough=0.9),
    'chalk_window': lambda: drawn('chalk window', 'chalk-window.png', rough=0.9),
    'chalk_wine': lambda: drawn('chalk wine', 'chalk-wine.png', rough=0.9),
    'chalk_bar': lambda: drawn('chalk bar', 'chalk-bar.png', rough=0.9),
    'c_navy': lambda: tone('cloth, navy', 'terlenka', 0.4, (0.022, 0.030, 0.060)),
    'c_black': lambda: tone('cloth, black', 'terlenka', 0.4, (0.022, 0.022, 0.024)),
    'c_camel': lambda: tone('cloth, camel', 'wool_boucle', 0.3, (0.40, 0.25, 0.12)),
    'c_cream': lambda: tone('cloth, cream', 'rough_linen', 0.3, (0.64, 0.58, 0.48)),
    'c_white': lambda: tone('cloth, white', 'rough_linen', 0.3, (0.74, 0.73, 0.70)),
    'c_rust': lambda: tone('cloth, rust', 'jogging_melange', 0.27, (0.33, 0.095, 0.035)),
    'c_olive': lambda: tone('cloth, olive', 'rough_linen', 0.3, (0.12, 0.125, 0.055)),
    'c_denim': lambda: c.surface('denim', 'denim_fabric_04', 0.4),
    'c_rose': lambda: tone('cloth, rose', 'jogging_melange', 0.27, (0.50, 0.24, 0.22)),
    'c_grey': lambda: tone('cloth, grey', 'jogging_melange', 0.27, (0.24, 0.245, 0.25)),
    'c_teal': lambda: tone('cloth, teal', 'rough_linen', 0.3, (0.025, 0.12, 0.125)),
    'velvet': lambda: tone('velvet', 'jogging_melange', 0.27, (0.16, 0.030, 0.035)),
    'rattan': lambda: tone('rattan', 'rough_linen', 0.25, (0.40, 0.26, 0.13)),
    'beans': lambda: c.plain('beans', (0.055, 0.026, 0.013), 0.45),
}
MAKE.update({f'screen{i}': (lambda i=i: screen(i)) for i in range(16)})
MAKE.update({f'print{i}': (lambda i=i: drawn(f'print{i}', 'prints.png', (i / 6 + 0.002, 0, (i + 1) / 6 - 0.002, 1), 0.4)) for i in range(6)})


MAKE.update({f'label{i}': (lambda i=i: drawn(f'label{i}', 'wine-labels.png', (i % 4 / 4, 1 - (i // 4 + 1) / 2, (i % 4 + 1) / 4, 1 - i // 4 / 2), 0.7)) for i in range(8)})


class Paint(dict):
    def __missing__(self, k):
        self[k] = v = MAKE[k]()
        return v


# ---- shapes the shared Room lacks

@contextlib.contextmanager
def placed(b, at, turn=0.0, scale=1.0):
    """What is built inside is built round (0, 0, 0) with its front to the street, and stands at `at`, turned."""
    n = {k: len(v) for k, v in b.groups.items()}
    yield
    place = Matrix.Translation(at) @ Matrix.Rotation(turn, 4, 'Z') @ Matrix.Scale(scale, 4)
    for k, v in b.groups.items():
        for o in v[n[k]:]:
            o.matrix_basis = place @ o.matrix_basis


def skin(b, group, f, nu, nv, mat, thick=0.0, ring=False):
    """A bent sheet: `f(u, v)`, both 0 to 1, is a point of it. `ring` joins its two sides. UVs in metres."""
    bm = bmesh.new()
    at = [[Vector(f(i / nu, j / nv)) for i in range(nu + 1)] for j in range(nv + 1)]
    vs = [[bm.verts.new(p) for p in (row[:-1] if ring else row)] for row in at]
    m, unit = bm.loops.layers.uv.new('m'), bm.loops.layers.uv.new('unit')
    mid, half = at[(nv + 1) // 2], nu // 2
    wide = sum((q - p).length for p, q in zip(mid, mid[1:]))
    high = sum((at[j + 1][half] - at[j][half]).length for j in range(nv))
    for j in range(nv):
        for i in range(nu):
            k = (i + 1) % nu if ring else i + 1
            face = bm.faces.new((vs[j][i], vs[j][k], vs[j + 1][k], vs[j + 1][i]))
            face.smooth = True
            for l, (p, q) in zip(face.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))):
                l[m].uv, l[unit].uv = (p / nu * wide, q / nv * high), (p / nu, q / nv)
    if thick:
        bm.normal_update()
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=thick)
    return keep_mesh(b, group, bm, [mat], 'skin')


def keep_mesh(b, group, bm, mats, name):
    me = bpy.data.meshes.new(b._next_name(name))
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    me.set_sharp_from_angle(angle=math.radians(50))
    return b._keep(group, bpy.data.objects.new(me.name, me))


def cushion(b, group, size, at, mat, puff=0.3, turn=0.0, tilt=0.0, cuts=6):
    """A padded or baked block round `at`: a box of `size` drawn towards a ball by `puff`."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
    bm.normal_update()
    half = Vector(size) / 2
    m = bm.loops.layers.uv.new('m')
    flat = {v: v.co.copy() for v in bm.verts}
    for f in bm.faces:
        n = f.normal
        k = max(range(3), key=lambda i: abs(n[i]))
        i, j = [(1, 2), (0, 2), (0, 1)][k]
        f.smooth = True
        for l in f.loops:
            p = flat[l.vert]
            l[m].uv = (p[i] * half[i], p[j] * half[j])
    for v, p in flat.items():
        x, y, z = (q * q for q in p)
        ball = Vector((p.x * math.sqrt(1 - y / 2 - z / 2 + y * z / 3), p.y * math.sqrt(1 - x / 2 - z / 2 + x * z / 3), p.z * math.sqrt(1 - x / 2 - y / 2 + x * y / 3)))
        v.co = Vector(a * h for a, h in zip(p.lerp(ball, puff), half))
    o = keep_mesh(b, group, bm, [mat], 'cushion')
    o.location, o.rotation_euler = at, (tilt, 0, turn)
    return o


def slabs(b, group, cells, z, mats, weights, up=True, turned=False):
    """Tiles or carpet squares over `cells` (x0, x1, y0, y1), one mesh: each its own piece and shade of the surface."""
    bm = bmesh.new()
    m, unit = bm.loops.layers.uv.new('m'), bm.loops.layers.uv.new('unit')
    for i, (x0, x1, y0, y1) in enumerate(cells):
        ps = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        f = bm.faces.new([bm.verts.new((*p, z)) for p in (ps if up else ps[::-1])])
        f.material_index = b.rng.choices(range(len(mats)), weights)[0]
        sx, sy = b.rng.random() * 3, b.rng.random() * 3
        for l in f.loops:
            x, y = l.vert.co.x, l.vert.co.y
            l[m].uv = (sx + y, sy + x) if turned and (round(x0 / G) + round(y0 / G)) % 2 else (sx + x, sy + y)
            l[unit].uv = (0.5, 0.5)
    return keep_mesh(b, group, bm, mats, 'tiles')


def rest(o, at, turn=0.0, tilt=0.0):
    """Moves one made thing: stands it at `at`, turned about the upright and tipped back by `tilt`."""
    o.location, o.rotation_euler = at, (tilt, 0, turn)
    return o


# ---- light

def panel_light(b, at, sx, sy, lumens):
    """A flat lamp facing down, as wide as it is."""
    b.add_area_light(at, sx, sy, lumens * WATT)
    b.lamps.append((Vector(at), None, lumens / math.pi, 0.0))


def spot_light(b, at, to, lumens, beam, size=0.05):
    """An aimed lamp: all its lumens inside `beam` degrees."""
    cd = lumens / (math.tau * (1 - math.cos(math.radians(beam) / 2)))
    b.spot(at, to, 4 * math.pi * cd * WATT, min(beam * 1.3, 175), size)
    b.lamps.append((Vector(at), (Vector(to) - Vector(at)).normalized(), cd, math.cos(math.radians(beam) / 2)))


def globe_light(b, at, lumens, size=0.12):
    b.add_point_light(at, lumens * WATT, size)
    b.lamps.append((Vector(at), 'all', lumens / (4 * math.pi), 0.0))


def lux(b, what, z=0.75, inset=0.6):
    """Prints the direct light on a level at `z`, no walls and no shadows counted, to hold against the standard."""
    hw, n, got = b.rw / 2 - inset, 24, []
    for i in range(n):
        for j in range(n):
            p, e = Vector((-hw + 2 * hw * i / (n - 1), inset + (b.depth - 2 * inset) * j / (n - 1), z)), 0.0
            for at, to, cd, edge in b.lamps:
                d = p - at
                r, down = d.length, max(-d.normalized().z, 0.0)
                e += cd * down / (r * r) * (down if to is None else 1.0 if to == 'all' else float(d.normalized().dot(to) > edge))
            got.append(e)
    got.sort()
    print(f'[lux] {what} at {z} m, direct light alone: mean {sum(got) / len(got):.0f}, tenth to ninetieth part {got[len(got) // 10]:.0f} to {got[-len(got) // 10]:.0f} lx', flush=True)


# ---- the shell

def walls(b, back, left, right, base=None, high=0.1):
    hw, d, rh = b.rw / 2, b.depth, b.rh
    b.wall('back', [(-hw, d, 0), (hw, d, 0), (hw, d, rh), (-hw, d, rh)], back)
    b.wall('left', [(-hw, 0, 0), (-hw, d, 0), (-hw, d, rh), (-hw, 0, rh)], left)
    b.wall('right', [(hw, d, 0), (hw, 0, 0), (hw, 0, rh), (hw, d, rh)], right)
    if base is not None:
        for g, x, y in (('back', (-hw, hw), (d - 0.012, d)), ('left', (-hw, -hw + 0.012), (0, d)), ('right', (hw - 0.012, hw), (0, d))):
            b.box(g, x, y, (0, high), base, bevel=0.003)


def street_wall(b, paint, pane):
    """The wall the window is in. No camera sees it, but it throws the room's light back on all that faces the
    street, which without it stood before open night: its paint, and clear double glazing, which returns 14 % of
    the light (visible reflectance, ASHRAE Handbook of Fundamentals, 6 mm clear pair)."""
    hw, rh, (z0, w, z1) = b.rw / 2, b.rh, PANES[b.rw]
    b.groups.setdefault('front', [])
    for x0, x1, a, e, mat in ((-hw, hw, 0, z0, paint), (-hw, hw, z1, rh, paint), (-hw, -w, z0, z1, paint), (w, hw, z0, z1, paint), (-w, w, z0, z1, pane)):
        b.wall('front', [(x1, -0.03, a), (x0, -0.03, a), (x0, -0.03, e), (x1, -0.03, e)], mat).visible_camera = False


def floor(b, mat):
    hw, d = b.rw / 2, b.depth
    b.wall('floor', [(-hw, 0, 0), (hw, 0, 0), (hw, d, 0), (-hw, d, 0)], mat)


def carpet(b, mats, weights):
    hw, d = b.rw / 2, b.depth
    xs = [-hw] + [k * G for k in range(math.ceil(-hw / G), math.ceil(hw / G))] + [hw]
    ys = [j * G for j in range(int(d / G) + 1)] + [d]
    slabs(b, 'floor', [(*x, *y) for x in zip(xs, xs[1:]) for y in zip(ys, ys[1:]) if x[1] > x[0] and y[1] > y[0]], 0.0, mats, weights, turned=True)


class Grid:
    """A lay-in ceiling: 2 ft mineral tiles in a tee grid from `y0` on, cut at the walls. Cell (0, 0) lies right
    of the room's middle, next to `y0`; `take` keeps cells for a lamp or a grille and gives their middle."""

    def __init__(self, b, m, y0=0.30):
        self.b, self.m, self.y0, self.taken = b, m, y0, {}  # each cell a lamp or a grille holds, and the first cell of that one

    def take(self, i, j, ni=1, nj=1):
        self.taken.update({(i + p, j + q): (i, j) for p in range(ni) for q in range(nj)})
        return (i + ni / 2) * G, self.y0 + (j + nj / 2) * G

    def middle(self, i, j):
        return (i + 0.5) * G, self.y0 + (j + 0.5) * G

    def lay(self, tee='tee', tiles=('tile_a', 'tile_b', 'tile_c', 'tile_d'), weights=(70, 16, 12, 2)):
        b, m, z = self.b, self.m, self.b.rh
        hw, d, y0 = b.rw / 2, b.depth, self.y0
        ni, nj = math.ceil(hw / G), math.ceil((d - y0) / G)
        cells = [(max(i * G, -hw), min((i + 1) * G, hw), y0 + j * G, min(y0 + (j + 1) * G, d)) for i in range(-ni, ni) for j in range(nj) if (i, j) not in self.taken]
        slabs(b, 'ceil', cells, z, [m[k] for k in tiles], weights, up=False)
        inside = lambda i, j, di, dj: (i, j) in self.taken and self.taken[i, j] == self.taken.get((i + di, j + dj))
        for i in range(-ni + 1, ni):  # a tee stops where a lamp or a grille spans two cells
            for j in range(nj):
                if not inside(i - 1, j, 1, 0):
                    for w, t, mat in ((0.012, 0.010, tee), (0.018, 0.003, 'reveal')): b.box('ceil', (i * G - w, i * G + w), (y0 + j * G, min(y0 + (j + 1) * G, d)), (z - t, z - 0.001), m[mat], bevel=0)
        for j in range(1, nj):
            for i in range(-ni, ni):
                if not inside(i, j - 1, 0, 1):
                    for w, t, mat in ((0.012, 0.0098, tee), (0.018, 0.0028, 'reveal')): b.box('ceil', (max(i * G, -hw), min((i + 1) * G, hw)), (y0 + j * G - w, y0 + j * G + w), (z - t, z - 0.001), m[mat], bevel=0)
        for x, y in (((-hw, -hw + 0.022), (y0, d)), ((hw - 0.022, hw), (y0, d)), ((-hw, hw), (d - 0.022, d)), ((-hw, hw), (y0 - 0.004, y0 + 0.022))):
            b.box('ceil', x, y, (z - 0.010, z - 0.001), m[tee], bevel=0)


def window_head(b, m, y0=0.30, slot=0.17):
    """The board over the glass that a grid stops at, with the long slot diffuser that washes the window with air."""
    hw, z = b.rw / 2, b.rh
    b.wall('ceil', [(-hw, 0, z), (-hw, y0, z), (hw, y0, z), (hw, 0, z)], m['board'])
    b.box('ceil', (-hw, hw), (slot - 0.055, slot + 0.055), (z - 0.006, z), m['white'], bevel=0.001)
    for k in (-0.024, 0.024):
        b.box('ceil', (-hw, hw), (slot + k - 0.0125, slot + k + 0.0125), (z - 0.0075, z), m['dark'], bevel=0)


def troffer(b, grid, i, j, m, along=True, kind='basket', lumens=4000):
    """A 2 x 4 ft recessed LED luminaire, 4000 lm: the long side into the room (`along`) or along the glass."""
    x, y = grid.take(i, j, *((1, 2) if along else (2, 1)))
    z, (sx, sy) = b.rh, ((G, 2 * G) if along else (2 * G, G))
    hx, hy = sx / 2 - 0.012, sy / 2 - 0.012
    for q in (((x - hx, x - hx + 0.02), (y - hy, y + hy)), ((x + hx - 0.02, x + hx), (y - hy, y + hy)), ((x - hx, x + hx), (y - hy, y - hy + 0.02)), ((x - hx, x + hx), (y + hy - 0.02, y + hy))):
        b.box('ceil', *q, (z - 0.008, z), m['white'], bevel=0)
    hx, hy = hx - 0.02, hy - 0.02
    if kind == 'panel':
        b.box('ceil', (x - hx, x + hx), (y - hy, y + hy), (z - 0.004, z), m['lens'], bevel=0)
    elif kind == 'basket':  # a lens down the middle, a curved white reflector on both sides of it
        w = 0.085
        for s in (-1, 1):
            f = (lambda u, v, s=s: (x + s * (w + u * (hx - w)), y + (2 * v - 1) * hy, z + 0.055 * math.sin(math.pi * (0.15 + 0.7 * u)) - 0.03)) if along else (lambda u, v, s=s: (x + (2 * v - 1) * hx, y + s * (w + u * (hy - w)), z + 0.055 * math.sin(math.pi * (0.15 + 0.7 * u)) - 0.03))
            skin(b, 'ceil', f, 6, 1, m['wing'])
        for s in (-1, 1):
            b.box('ceil', *(((x - hx, x + hx), tuple(sorted((y + s * hy, y + s * (hy + 0.004))))) if along else (tuple(sorted((x + s * hx, x + s * (hx + 0.004)))), (y - hy, y + hy))), (z - 0.008, z + 0.04), m['wing'], bevel=0)
        b.box('ceil', *(((x - w, x + w), (y - hy, y + hy)) if along else ((x - hx, x + hx), (y - w, y + w))), (z - 0.02, z + 0.02), m['lens'], bevel=0.008)
    else:  # a deep-cell louvre: three lamps seen between bright blades
        b.box('ceil', (x - hx, x + hx), (y - hy, y + hy), (z + 0.02, z + 0.03), m['wing'], bevel=0)
        long, across = (hy, hx) if along else (hx, hy)
        for k in (-1, 0, 1):
            r = ((x + k * hx * 0.66 - 0.02, x + k * hx * 0.66 + 0.02), (y - hy, y + hy)) if along else ((x - hx, x + hx), (y + k * hy * 0.66 - 0.02, y + k * hy * 0.66 + 0.02))
            b.box('ceil', *r, (z + 0.0, z + 0.015), m['lens'], bevel=0)
        for k in range(1, 6):
            q = -long + 2 * long * k / 6
            b.box('ceil', *(((x - hx, x + hx), (y + q - 0.004, y + q + 0.004)) if along else ((x + q - 0.004, x + q + 0.004), (y - hy, y + hy))), (z - 0.03, z), m['chrome'], bevel=0)
        for k in (-1, 1):
            q = k * across / 3
            b.box('ceil', *(((x + q - 0.004, x + q + 0.004), (y - hy, y + hy)) if along else ((x - hx, x + hx), (y + q - 0.004, y + q + 0.004))), (z - 0.03, z), m['chrome'], bevel=0)
    panel_light(b, (x, y, z - 0.05), 2 * hx, 2 * hy, lumens)


def panel_2x2(b, grid, i, j, m, lumens=3200):
    """A 2 ft square LED panel, flush with the tiles."""
    x, y = grid.take(i, j)
    z = b.rh
    b.box('ceil', (x - 0.293, x + 0.293), (y - 0.293, y + 0.293), (z - 0.009, z), m['white'], bevel=0)
    b.box('ceil', (x - 0.275, x + 0.275), (y - 0.275, y + 0.275), (z - 0.0105, z - 0.008), m['lens'], bevel=0)
    panel_light(b, (x, y, z - 0.05), 0.55, 0.55, lumens)


def downlight(b, x, y, m, lumens=1000, beam=70, z=None, r=0.075, trim='white'):
    """A recessed round downlight: its ring, its cone, the lens up in it."""
    z = b.rh if z is None else z
    b.lathe('ceil', (x, y, z - 0.006), [(r + 0.016, 0.006), (r + 0.016, 0.001), (r, 0.0), (r * 0.72, 0.030)], m[trim], sides=32)
    b.lathe('ceil', (x, y, z - 0.002), [(0, 0), (r * 0.86, 0)], m['lens'], sides=32)
    spot_light(b, (x, y, z - 0.05), (x, y, 0), lumens, beam, 0.06)


def linear(b, g, x0, x1, y, z, m, lumens, w=0.075, h=0.07, body='white'):
    """A suspended linear luminaire on steel wires, its lens below."""
    b.box(g, (x0, x1), (y - w / 2, y + w / 2), (z, z + h), m[body], bevel=0.003)
    b.box(g, (x0 + 0.01, x1 - 0.01), (y - w / 2 + 0.008, y + w / 2 - 0.008), (z - 0.004, z + 0.001), m['lens'], bevel=0)
    for x in (x0 + 0.25, x1 - 0.25):
        b.tube(g, [(x, y, z + h), (x, y, b.rh)], 0.0015, m['steel'])
        b.lathe(g, (x, y, b.rh - 0.02), [(0, 0), (0.03, 0), (0.03, 0.02)], m[body], sides=20)
    panel_light(b, ((x0 + x1) / 2, y, z - 0.02), x1 - x0, w, lumens)


def diffuser(b, x, y, m):
    """A 2 ft supply air diffuser: square cones, one in the other."""
    z = b.rh
    b.box('ceil', (x - 0.29, x + 0.29), (y - 0.29, y + 0.29), (z - 0.002, z), m['dark'], bevel=0)
    for r in (0.29, 0.225, 0.16, 0.095):
        o = b.lathe('ceil', (x, y, z - 0.028), [(r * 1.414, 0.024), ((r - 0.045) * 1.414, 0.0), ((r - 0.05) * 1.414, 0.004)], m['white'], sides=4)
        o.rotation_euler = (0, 0, math.pi / 4)


def grille(b, x, y, m):
    """A 2 ft return air grille of thin blades."""
    z = b.rh
    b.box('ceil', (x - 0.29, x + 0.29), (y - 0.29, y + 0.29), (z - 0.003, z), m['dark'], bevel=0)
    for k in range(13):
        b.box('ceil', (x - 0.27, x + 0.27), (y - 0.262 + k * 0.0415, y - 0.236 + k * 0.0415), (z - 0.010, z - 0.003), m['steel_grey'], bevel=0)
    for q in (((x - 0.295, x - 0.27), (y - 0.295, y + 0.295)), ((x + 0.27, x + 0.295), (y - 0.295, y + 0.295)), ((x - 0.295, x + 0.295), (y - 0.295, y - 0.27)), ((x - 0.295, x + 0.295), (y + 0.27, y + 0.295))):
        b.box('ceil', *q, (z - 0.012, z), m['white'], bevel=0)


def sprinkler(b, x, y, m, z=None):
    z = b.rh if z is None else z
    b.lathe('ceil', (x, y, z - 0.012), [(0.0, 0.0), (0.03, 0.0), (0.041, 0.006), (0.041, 0.012)], m['chrome'], sides=24)
    b.tube('ceil', [(x, y, z), (x, y, z - 0.045)], 0.008, m['chrome'])
    b.lathe('ceil', (x, y, z - 0.052), [(0.0, 0.0), (0.017, 0.0), (0.017, 0.003), (0.0, 0.003)], m['chrome'], sides=16)


def ceiling_disc(b, x, y, r, h, mat, z=None):
    """A smoke detector (0.055), a speaker (0.10), a sensor's dome."""
    z = b.rh if z is None else z
    b.lathe('ceil', (x, y, z - h), [(0.0, 0.0), (r * 0.7, 0.0), (r, h * 0.55), (r, h)], mat, sides=28)


def ceiling_things(b, grid, m, sprinklers, discs=(), points=()):
    """What hangs from the tiles: pendent sprinklers no more than 15 ft apart (NFPA 13, light hazard), detectors, speakers, an access point."""
    for i, j in sprinklers:
        sprinkler(b, *grid.middle(i, j), m)
    for (i, j), r in discs:
        ceiling_disc(b, *grid.middle(i, j), r, 0.045 if r < 0.08 else 0.008, m['white'] if r < 0.08 else m['steel_grey'])
    for i, j in points:
        x, y = grid.middle(i, j)
        b.box('ceil', (x - 0.1, x + 0.1), (y - 0.1, y + 0.1), (b.rh - 0.035, b.rh - 0.004), m['white'], bevel=0.012)


def exit_sign(b, g, x, y, z, m, wall=True):
    b.box(g, (x - 0.16, x + 0.16), (y - 0.045, y), (z, z + 0.19), m['white'], bevel=0.006, front=m['exit'])
    if not wall:
        b.tube(g, [(x, y - 0.02, z + 0.19), (x, y - 0.02, b.rh)], 0.008, m['white'])


def extinguisher(b, g, x, y, m, z=0.75):
    """A 5 lb extinguisher on its hook."""
    b.lathe(g, (x, y, z), [(0, 0), (0.06, 0), (0.064, 0.01), (0.064, 0.32), (0.045, 0.37), (0.02, 0.385), (0.02, 0.41), (0, 0.41)], m['red'], sides=28)
    b.box(g, (x - 0.014, x + 0.014), (y - 0.06, y + 0.05), (z + 0.41, z + 0.44), m['black'], bevel=0.004)
    b.tube(g, [(x, y + 0.03, z + 0.40), (x, y + 0.085, z + 0.30), (x, y + 0.078, z + 0.08)], 0.010, m['black'])


def door(b, g, x, y, m, leaf='walnut_up', frame='steel_grey', w=0.915, h=2.13, light=False, plate=True):
    """A 3 x 7 ft door in its frame, seen from its pull side; `light` a narrow pane in it."""
    for s in (-1, 1):
        b.box(g, tuple(sorted((x + s * (w / 2), x + s * (w / 2 + 0.05)))), (y - 0.03, y), (0, h + 0.05), m[frame], bevel=0.003)
    b.box(g, (x - w / 2 - 0.05, x + w / 2 + 0.05), (y - 0.03, y), (h, h + 0.05), m[frame], bevel=0.003)
    b.box(g, (x - w / 2 + 0.003, x + w / 2 - 0.003), (y - 0.016, y), (0.008, h - 0.003), m[leaf], bevel=0.002)
    if light:
        b.box(g, (x + w / 2 - 0.27, x + w / 2 - 0.15), (y - 0.02, y), (1.0, 1.95), m['dark'], bevel=0.002)
        b.box(g, (x + w / 2 - 0.26, x + w / 2 - 0.16), (y - 0.024, y - 0.02), (1.01, 1.94), m['glass'], bevel=0)
    hx = x - w / 2 + 0.07
    b.lathe(g, (hx, y - 0.024, 1.0), [(0, -0.026), (0.026, -0.026), (0.026, 0.026), (0, 0.026)], m['chrome'], sides=20).rotation_euler = (math.pi / 2, 0, 0)
    b.tube(g, [(hx, y - 0.02, 1.0), (hx, y - 0.065, 1.0), (hx + 0.12, y - 0.065, 1.0)], 0.009, m['chrome'])
    b.box(g, (x + w / 2 - 0.30, x + w / 2 - 0.05), (y - 0.075, y - 0.016), (h - 0.08, h - 0.02), m['steel'], bevel=0.006)
    if plate:
        b.box(g, (x - w / 2 - 0.30, x - w / 2 - 0.12), (y - 0.012, y), (1.42, 1.60), m['black'], bevel=0.002)


def picture(b, g, wall, u, z, w, h, mat, m, frame='black', at=0.0):
    """A framed print on the `back`, `left` or `right` wall, its middle `u` along it, its foot at `z`."""
    hw, d = b.rw / 2, b.depth
    where, turn = {'back': ((u, d - at - 0.012, 0), 0), 'left': ((-hw + at + 0.012, u, 0), math.pi / 2), 'right': ((hw - at - 0.012, u, 0), -math.pi / 2)}[wall]
    with placed(b, where, turn):
        b.box(g, (-w / 2, w / 2), (-0.012, 0.012), (z, z + h), m[frame], bevel=0.003)
        b.box(g, (-w / 2 + 0.018, w / 2 - 0.018), (-0.016, -0.010), (z + 0.018, z + h - 0.018), m['paper'], bevel=0, front=mat)


def wall_screen(b, g, wall, u, z, w, mat, m):
    """A flat display on a wall, 16:9, `w` wide."""
    picture(b, g, wall, u, z, w, w * 9 / 16, mat, m, 'black', at=0.05)


# ---- what an office is full of

def task_chair(b, g, m, seat='seat', back='mesh', frame='black', arms=True, high=0.46):
    """A swivel chair with a mesh back: five feet, 0.66 m across, the seat 0.46 m high, the back to 1.0 m. Its back is towards +y."""
    k = m[frame]
    for i in range(5):
        a = math.tau * i / 5 + 0.3
        x, y = math.cos(a), math.sin(a)
        b.tube(g, [(0.02 * x, 0.02 * y, 0.115), (0.17 * x, 0.17 * y, 0.098), (0.30 * x, 0.30 * y, 0.066)], 0.017, k)
        b.tube(g, [(0.30 * x - 0.024 * y, 0.30 * y + 0.024 * x, 0.028), (0.30 * x + 0.024 * y, 0.30 * y - 0.024 * x, 0.028)], 0.027, m['rubber'])
    b.lathe(g, (0, 0, 0.08), [(0, 0), (0.038, 0), (0.034, 0.08), (0.026, 0.09), (0.026, 0.2), (0.016, 0.205), (0.016, high - 0.15), (0, high - 0.15)], k, sides=20)
    b.box(g, (-0.11, 0.11), (-0.10, 0.14), (high - 0.085, high - 0.045), k, bevel=0.012)
    cushion(b, g, (0.50, 0.48, 0.075), (0, -0.01, high - 0.018), m[seat], 0.24)

    def shell(u, v, out=0.0):
        s = 2 * u - 1
        wide = 0.235 * (1 - 0.18 * max(v - 0.55, 0) / 0.45) * (1 - 0.10 * max(0.25 - v, 0) / 0.25)
        corner = 1 - 0.10 * abs(s) ** 6 * (abs(2 * v - 1) ** 8)
        return (s * wide * corner, 0.225 + 0.085 * v - 0.045 * s * s - 0.030 * math.exp(-((v - 0.30) / 0.2) ** 2) + out, high + 0.065 + 0.50 * v)
    skin(b, g, shell, 12, 12, m[back], 0.006)
    edge = [(0, v / 6) for v in range(7)] + [(u / 6, 1) for u in range(1, 7)] + [(1, 1 - v / 6) for v in range(1, 7)] + [(1 - u / 6, 0) for u in range(1, 7)]
    b.tube(g, [shell(*q) for q in edge], 0.011, k)
    b.tube(g, [(0, 0.10, high - 0.06), (0, 0.27, high - 0.04), (0, 0.285, high + 0.10), (0, 0.262, high + 0.30)], 0.021, k)
    if arms:
        for s in (-1, 1):
            b.tube(g, [(s * 0.12, 0.05, high - 0.06), (s * 0.29, 0.05, high - 0.03), (s * 0.30, 0.05, high + 0.18)], 0.015, k)
            b.box(g, (s * 0.30 - 0.042, s * 0.30 + 0.042), (-0.11, 0.14), (high + 0.18, high + 0.205), k, bevel=0.010)


def padded_chair(b, g, m, skin_of='leather', high=0.46, tall=0.62):
    """A meeting chair: padded seat and ribbed back on a polished star foot, loop arms. Its back is towards +y."""
    k = m['chrome']
    for i in range(5):
        a = math.tau * i / 5 + 0.3
        x, y = math.cos(a), math.sin(a)
        b.tube(g, [(0.02 * x, 0.02 * y, 0.105), (0.17 * x, 0.17 * y, 0.085), (0.30 * x, 0.30 * y, 0.062)], 0.014, k)
        b.tube(g, [(0.30 * x - 0.022 * y, 0.30 * y + 0.022 * x, 0.026), (0.30 * x + 0.022 * y, 0.30 * y - 0.022 * x, 0.026)], 0.025, m['rubber'])
    b.lathe(g, (0, 0, 0.08), [(0, 0), (0.034, 0), (0.028, 0.10), (0.018, 0.12), (0.018, high - 0.13), (0, high - 0.13)], k, sides=20)
    cushion(b, g, (0.52, 0.50, 0.06), (0, 0, high - 0.02), m[skin_of], 0.2)
    for i in range(7):  # the ribs
        v = (i + 0.5) / 7
        cushion(b, g, (0.50 - 0.05 * v, 0.045, tall / 7 * 1.04), (0, 0.245 + 0.10 * v ** 1.3, high + 0.05 + tall * v), m[skin_of], 0.16, tilt=-0.16 * v, cuts=4)
    for s in (-1, 1):
        b.tube(g, [(s * 0.25, -0.08, high - 0.03), (s * 0.285, -0.10, high + 0.09), (s * 0.285, -0.02, high + 0.20), (s * 0.285, 0.15, high + 0.21), (s * 0.25, 0.26, high + 0.16)], 0.012, k)


def guest_chair(b, g, m, cloth='seat_blue', frame='chrome'):
    """A visitor's chair: seat and back on one bent steel tube a side. Its back is towards +y."""
    for s in (-1, 1):
        b.tube(g, [(s * 0.23, 0.20, 0.44), (s * 0.24, -0.20, 0.435), (s * 0.245, -0.25, 0.40), (s * 0.25, -0.255, 0.06), (s * 0.25, -0.23, 0.015), (s * 0.25, 0.24, 0.015)], 0.0125, m[frame])
        b.tube(g, [(s * 0.23, 0.20, 0.44), (s * 0.235, 0.24, 0.48), (s * 0.235, 0.31, 0.84)], 0.0125, m[frame])
    b.tube(g, [(-0.25, 0.24, 0.015), (0.25, 0.24, 0.015)], 0.0125, m[frame])
    cushion(b, g, (0.46, 0.46, 0.06), (0, -0.02, 0.47), m[cloth], 0.18)
    cushion(b, g, (0.46, 0.045, 0.36), (0, 0.27, 0.70), m[cloth], 0.15, tilt=-0.19)


def monitor(b, g, x, y, z, mat, m, turn=0.0, w=0.61, lift=0.12, arm=False, body='black', upright=False):
    """A 27 inch display, 0.61 x 0.36 m, facing the street before `turn`, on its foot or a clamped arm."""
    h = w * 0.575
    if upright:
        w, h = h, w
    with placed(b, (x, y, z), turn):
        b.box(g, (-w / 2, w / 2), (-0.012, 0.012), (lift, lift + h), m[body], bevel=0.004)
        b.box(g, (-w / 2 + 0.008, w / 2 - 0.008), (-0.0135, -0.011), (lift + 0.012, lift + h - 0.008), m[body], bevel=0, front=mat)
        b.box(g, (-w * 0.3, w * 0.3), (0.010, 0.034), (lift + h * 0.2, lift + h * 0.8), m[body], bevel=0.010)
        if arm:
            b.tube(g, [(0, 0.03, lift + h * 0.5), (0.05, 0.10, lift + h * 0.42), (0.0, 0.16, lift + h * 0.30), (0.0, 0.16, 0.0)], 0.016, m['steel_grey'])
        else:
            b.box(g, (-0.028, 0.028), (0.03, 0.046), (0.0, lift + h * 0.5), m[body], bevel=0.004)
            b.box(g, (-0.12, 0.12), (-0.06, 0.12), (0.0, 0.010), m[body], bevel=0.004)


def laptop(b, g, x, y, z, mat, m, turn=0.0, body='steel_grey'):
    """An open 14 inch laptop, 0.32 x 0.22 m, its screen to the street before `turn`."""
    with placed(b, (x, y, z), turn):
        b.box(g, (-0.16, 0.16), (-0.22, 0.0), (0.0, 0.014), m[body], bevel=0.004)
        b.box(g, (-0.14, 0.14), (-0.125, -0.02), (0.0135, 0.0155), m['black'], bevel=0)
        rest(b.box(g, (-0.16, 0.16), (-0.004, 0.004), (-0.11, 0.11), m[body], bevel=0.002, front=m['black']), (0, 0.037, 0.118), 0, -0.32)
        rest(b.box(g, (-0.152, 0.152), (-0.001, 0.001), (-0.10, 0.10), m['black'], bevel=0, front=mat), (0, 0.032, 0.12), 0, -0.32)


def keyboard(b, g, x, y, z, m, turn=0.0, body='black'):
    with placed(b, (x, y, z), turn):
        b.box(g, (-0.215, 0.215), (-0.062, 0.062), (0.0, 0.016), m[body], bevel=0.005)
        for r in range(5):
            b.box(g, (-0.205, 0.205), (-0.054 + r * 0.022, -0.036 + r * 0.022), (0.014, 0.022), m['grey' if body == 'black' else 'steel_grey'], bevel=0.003)
        cushion(b, g, (0.062, 0.105, 0.034), (0.30, 0.0, 0.015), m[body], 0.45, cuts=4)


def papers(b, g, x, y, z, m, sheets=3, turn=None):
    """A slipped pile of letter paper."""
    for k in range(sheets):
        t = (b.rng.uniform(-0.3, 0.3) if turn is None else turn) + b.rng.uniform(-0.12, 0.12)
        b.box(g, (x - 0.108 + b.rng.uniform(-0.02, 0.02), x + 0.108), (y - 0.14, y + 0.14), (z + k * 0.004, z + k * 0.004 + 0.0035), m['paper'], bevel=0, turn=t)


def books_flat(b, g, x, y, z, n, turn=0.0):
    for _ in range(n):
        t, w = b.rng.uniform(0.018, 0.04), b.rng.uniform(0.15, 0.2)
        b.box(g, (x - w / 2, x + w / 2), (y - 0.12, y + 0.12), (z, z + t), spine(b), bevel=0.002, turn=turn + b.rng.uniform(-0.2, 0.2))
        z += t
    return z


SPINES = ((0.62, 0.56, 0.45), (0.10, 0.15, 0.20), (0.32, 0.07, 0.05), (0.09, 0.13, 0.09), (0.05, 0.05, 0.055), (0.45, 0.30, 0.12), (0.60, 0.58, 0.54), (0.06, 0.20, 0.33), (0.55, 0.16, 0.05), (0.13, 0.10, 0.20))


def spine(b):
    if not hasattr(b, 'spines'):
        b.spines = [c.plain(f'spine{i}', [q * k for q in p], 0.65) for i, (p, k) in enumerate((p, k) for p in SPINES for k in (0.55, 1.0))]
    return b.rng.choice(b.spines)


def binders(b, g, x0, x1, y, z, m, fill=0.8):
    """Lever arch files on a shelf, 0.32 m high, their labelled backs to the street."""
    x, colour = x0, b.rng.choice((((0.05, 0.10, 0.24),), ((0.02, 0.02, 0.022),), ((0.62, 0.61, 0.58), (0.30, 0.03, 0.03), (0.03, 0.12, 0.10))))
    kept = [c.plain('binder', q, 0.5) for q in colour]
    while x < x1 - 0.08:
        if b.rng.random() > fill:
            x += b.rng.uniform(0.05, 0.25)
            continue
        w = b.rng.choice((0.05, 0.075, 0.075))
        b.box(g, (x, x + w), (y, y + 0.27), (z, z + 0.315), b.rng.choice(kept), bevel=0.003)
        b.box(g, (x + 0.012, x + w - 0.012), (y - 0.001, y + 0.002), (z + 0.13, z + 0.25), m['paper'], bevel=0)
        x += w + 0.002


def books(b, g, x0, x1, y, z, high=0.3, deep=0.2, fill=0.92):
    """A row of standing books of mixed height, a gap or a leaning pile now and then."""
    x = x0
    while x < x1 - 0.035:
        if b.rng.random() > fill:
            if b.rng.random() < 0.5 and x < x1 - 0.24:
                books_flat(b, g, x + 0.12, y + 0.12, z, b.rng.randint(2, 4))
            x += b.rng.uniform(0.10, 0.24)
            continue
        t, h = b.rng.uniform(0.014, 0.042), high * b.rng.uniform(0.66, 0.96)
        b.box(g, (x, x + t), (y + b.rng.uniform(0, 0.02), y + deep), (z, z + h), spine(b), bevel=0.0015)
        x += t + 0.001


def shelf_case(b, g, w, h, d, n, m, wood='white', back=None):
    """An open case round its middle, its back at y = 0: gives the shelves' heights and the clear height between them."""
    t = 0.022
    for s in (-1, 1):
        b.box(g, tuple(sorted((s * w / 2, s * (w / 2 - t)))), (-d, 0), (0, h), m[wood], bevel=0.002)
    b.box(g, (-w / 2, w / 2), (-0.008, 0), (0.05, h), m[back or wood], bevel=0)
    zs = [0.06 + (h - 0.06 - t) * i / n for i in range(n + 1)]
    for z in zs:
        b.box(g, (-w / 2 + t, w / 2 - t), (-d + 0.004, -0.008), (z, z + t), m[wood], bevel=0.002)
    b.box(g, (-w / 2 + t, w / 2 - t), (-d + 0.02, -d + 0.03), (0, 0.06), m[wood], bevel=0)
    return [z + t for z in zs[:-1]], (h - 0.06 - t) / n - t


def lateral_file(b, g, x, y, m, n=2, w=0.914, colour='white', top=None):
    """A lateral file, 0.91 x 0.47 m, its drawers with long pulls."""
    h = 0.05 + n * 0.32
    b.box(g, (x - w / 2, x + w / 2), (y - 0.45, y), (0.03, h), m[colour], bevel=0.004)
    b.box(g, (x - w / 2 + 0.02, x + w / 2 - 0.02), (y - 0.43, y), (0, 0.03), m['dark'], bevel=0)
    for k in range(n):
        z = 0.045 + k * 0.32
        b.box(g, (x - w / 2 + 0.006, x + w / 2 - 0.006), (y - 0.468, y - 0.45), (z, z + 0.31), m[colour], bevel=0.003)
        b.box(g, (x - 0.09, x + 0.09), (y - 0.478, y - 0.466), (z + 0.255, z + 0.275), m['steel'], bevel=0.003)
    if top:
        b.box(g, (x - w / 2 - 0.01, x + w / 2 + 0.01), (y - 0.48, y), (h, h + 0.025), m[top], bevel=0.003)
        h += 0.025
    return h


def pedestal(b, g, x, y, m, colour='white', pad='felt'):
    """A drawer pedestal on castors with a cushion, 0.39 x 0.5 m, fronts to the street."""
    b.box(g, (x - 0.195, x + 0.195), (y - 0.25, y + 0.25), (0.05, 0.54), m[colour], bevel=0.004)
    for z, h in ((0.055, 0.29), (0.35, 0.185)):
        b.box(g, (x - 0.19, x + 0.19), (y - 0.265, y - 0.25), (z, z + h - 0.006), m[colour], bevel=0.003)
        b.box(g, (x - 0.06, x + 0.06), (y - 0.272, y - 0.263), (z + h - 0.04, z + h - 0.025), m['steel'], bevel=0.002)
    cushion(b, g, (0.39, 0.50, 0.055), (x, y, 0.568), m[pad], 0.15, cuts=4)


def bin_(b, g, x, y, m, colour='black'):
    b.lathe(g, (x, y, 0), [(0, 0.004), (0.115, 0.004), (0.145, 0.31), (0.139, 0.31), (0.11, 0.012), (0, 0.012)], m[colour], sides=28)


def bottle_of_water(b, g, x, y, z, m, colour='steel'):
    b.lathe(g, (x, y, z), [(0, 0), (0.035, 0), (0.036, 0.17), (0.022, 0.20), (0.022, 0.235), (0, 0.24)], m[colour], sides=20)


def headset(b, g, x, y, z, m):
    b.tube(g, [(x + 0.085 * math.cos(a), y, z + 0.07 + 0.10 * math.sin(a)) for a in (math.pi * k / 8 for k in range(9))], 0.007, m['black'])
    for s in (-1, 1):
        cushion(b, g, (0.03, 0.065, 0.075), (x + s * 0.085, y, z + 0.055), m['black'], 0.6, cuts=4)


def telephone(b, g, x, y, z, m, turn=0.0):
    with placed(b, (x, y, z), turn):
        rest(b.box(g, (-0.10, 0.10), (-0.10, 0.10), (-0.016, 0.016), m['black'], bevel=0.008), (0, 0, 0.055), 0, 0.42)
        rest(b.box(g, (-0.02, 0.085), (-0.002, 0.03), (-0.002, 0.002), m['grey'], bevel=0), (0, 0.03, 0.09), 0, 0.42)
        rest(b.box(g, (-0.095, -0.05), (-0.10, 0.10), (-0.014, 0.014), m['black'], bevel=0.012), (0, 0.0, 0.085), 0, 0.42)
        b.box(g, (-0.08, 0.08), (0.02, 0.09), (0.0, 0.07), m['black'], bevel=0.004)


def jacket(b, g, m, cloth):
    """A coat over a chair's back: hung on the chair of `task_chair`, sagging to the seat."""
    def f(u, v):
        s = 2 * u - 1
        fold = 0.014 * math.sin(u * 19) * (1 - v) + 0.008 * math.sin(u * 43 + 1)
        return (s * (0.235 + 0.035 * (1 - v)), 0.345 + 0.02 * v + fold - 0.04 * s * s, 0.50 + 0.53 * v - 0.03 * abs(s) ** 3 * v)
    skin(b, g, f, 26, 8, m[cloth], 0.012)
    skin(b, g, lambda u, v: ((2 * u - 1) * 0.225, 0.26 + 0.10 * v - 0.03 * (2 * u - 1) ** 2, 1.035 + 0.012 * math.sin(math.pi * v) - 0.03 * abs(2 * u - 1) ** 3), 12, 4, m[cloth], 0.012)
    for s in (-1, 1):  # sleeves
        b.tube(g, [(s * 0.21, 0.30, 1.0), (s * 0.27, 0.34, 0.85), (s * 0.285, 0.35, 0.62), (s * 0.27, 0.34, 0.46)], 0.042, m[cloth])


def backpack(b, g, x, y, m, turn=0.0, cloth='seat_blue'):
    with placed(b, (x, y, 0), turn):
        cushion(b, g, (0.31, 0.17, 0.44), (0, 0, 0.22), m[cloth], 0.45)
        cushion(b, g, (0.24, 0.08, 0.20), (0, -0.09, 0.14), m[cloth], 0.4)
        b.tube(g, [(-0.05, 0.02, 0.42), (0, 0.03, 0.48), (0.05, 0.02, 0.42)], 0.009, m['black'])


def pot(b, g, x, y, z, r, h, mat):
    b.lathe(g, (x, y, z), [(0, 0), (r * 0.78, 0), (r, h), (r * 0.93, h), (r * 0.88, h * 0.88), (0, h * 0.88)], mat, sides=36)


def tall_plant(b, g, x, y, m, which='b', scale=1.15, colour='white', turn=1.0):
    """A money tree in a floor pot: 1.2 to 2.2 m with it."""
    pot(b, g, x, y, 0, 0.19, 0.38, m[colour])
    b.plant(g, 'pachira_aquatica_01', which, (x, y, 0.33), turn, scale)


def plant_stand(b, g, x, y, m, high=1.1, scale=0.9, wood='oak', colour='china'):
    """A fern on a turned stand."""
    for i in (-1, 1):
        for j in (-1, 1): b.tube(g, [(x + i * 0.10, y + j * 0.10, high), (x + i * 0.12, y + j * 0.12, high * 0.5), (x + i * 0.17, y + j * 0.17, 0)], 0.013, m[wood])
    for z, r in ((high, 0.18), (high * 0.35, 0.15)): b.lathe(g, (x, y, z), [(0, 0), (r, 0), (r + 0.004, 0.01), (r, 0.02), (0, 0.02)], m[wood], sides=36)
    pot(b, g, x, y, high + 0.02, 0.13, 0.20, m[colour])
    b.model(g, 'fern_02', (x, y, high + 0.19), turn=0.7, scale=scale, only='_b')


def leafy(b, g, x, y, z, m, scale=0.34, colour='china'):
    """A small potted calathea."""
    pot(b, g, x, y, z, 0.066 * scale / 0.34, 0.1 * scale / 0.34, m[colour])
    b.model(g, 'calathea_orbifolia_01', (x, y, z + 0.075 * scale / 0.34), turn=b.rng.uniform(0, 6), scale=scale, only='_' + b.rng.choice('abc'))


def desk(b, g, m, w=1.52, d=0.76, h=0.737, top='white_top', leg='white'):
    """A height-adjustable desk, 60 x 30 inches, on two C legs, its cables in a tray. Middle of its top at (0, 0)."""
    b.box(g, (-w / 2, w / 2), (-d / 2, d / 2), (h - 0.028, h), m[top], bevel=0.004)
    for s in (-1, 1):
        x = s * (w / 2 - 0.16)
        b.box(g, (x - 0.035, x + 0.035), (0.02, 0.10), (0.03, h - 0.05), m[leg], bevel=0.004)
        b.box(g, (x - 0.035, x + 0.035), (-0.32, 0.32), (0.0, 0.028), m[leg], bevel=0.008)
        b.box(g, (x - 0.03, x + 0.03), (-0.28, 0.28), (h - 0.055, h - 0.028), m[leg], bevel=0.003)
    b.box(g, (-w / 2 + 0.2, w / 2 - 0.2), (0.03, 0.09), (h - 0.075, h - 0.035), m[leg], bevel=0.003)
    b.box(g, (-w / 2 + 0.25, w / 2 - 0.25), (0.18, 0.30), (h - 0.16, h - 0.10), m['grey'], bevel=0.004)
    for _ in range(3):  # cables down to the floor box
        x = b.rng.uniform(-0.3, 0.3)
        b.tube(g, [(x, 0.24, h - 0.13), (x + 0.05, 0.27, h - 0.33), (x * 0.4, 0.25, 0.25), (x * 0.3, 0.24, 0.0)], 0.0045, m['black'])


def work_place(b, g, m, shows, w=1.52, h=0.737, two=None, chair=True, person=None, top='white_top', leg='white', arm=None):
    """One desk in use, whoever sits at it with the back to the street: its lit screens, and what its owner keeps there."""
    R = b.rng
    desk(b, g, m, w, h=h, top=top, leg=leg)
    two = R.random() < 0.6 if two is None else two
    arm = R.random() < 0.5 if arm is None else arm
    if two:
        for s, i in zip((-1, 1), shows):
            monitor(b, g, s * 0.315, 0.13 + 0.02 * s, h, m[f'screen{i}'], m, turn=s * 0.16 + R.uniform(-0.04, 0.04), arm=arm)
    else:
        monitor(b, g, R.uniform(-0.1, 0.1), 0.13, h, m[f'screen{shows[0]}'], m, turn=R.uniform(-0.1, 0.1), arm=arm, w=R.choice((0.61, 0.71)))
        laptop(b, g, R.choice((-0.5, 0.5)), 0.06, h, m[f'screen{shows[1]}'], m, turn=R.uniform(-0.4, 0.4))
    keyboard(b, g, R.uniform(-0.06, 0.02), -0.17, h, m, R.uniform(-0.05, 0.05), R.choice(('black', 'white')))
    for x in R.sample((-0.66, -0.52, 0.5, 0.64), 3):
        k, y = R.choice(('mug', 'papers', 'plant', 'water', 'phone', 'notes', 'cup', 'books', 'headset', 'frame', 'tissue')), R.uniform(-0.12, 0.16)
        if k == 'mug': c.mug(b, g, (x, y, h), m[R.choice(('china', 'china_blue', 'white', 'red'))], turn=R.uniform(0, 6))
        elif k == 'papers': papers(b, g, x, -0.12, h, m, R.randint(2, 7))
        elif k == 'plant': leafy(b, g, x, 0.2, h, m, 0.28, R.choice(('china', 'china_blue')))
        elif k == 'water': bottle_of_water(b, g, x, y, h, m, R.choice(('steel', 'china_blue', 'red')))
        elif k == 'phone': telephone(b, g, x, y, h, m, R.uniform(-0.3, 0.3))
        elif k == 'notes': b.model(g, 'office_notepads', (x, y, h), turn=R.uniform(-0.3, 0.3), only=R.choice(('yellow_pad', 'a4_stack', 'note_stack')))
        elif k == 'cup': b.model(g, 'stationery_supplies', (x, y, h), only='pencilcup')
        elif k == 'books': books_flat(b, g, x, 0.1, h, R.randint(2, 5))
        elif k == 'headset': headset(b, g, x, 0.2, h, m)
        elif k == 'frame': b.model(g, 'standing_picture_frame_01', (x, 0.22, h), turn=R.uniform(-0.4, 0.4), scale=0.8)
        else: b.box(g, (x - 0.06, x + 0.06), (y - 0.06, y + 0.06), (h, h + 0.12), m['felt'], bevel=0.006); cushion(b, g, (0.05, 0.05, 0.07), (x, y, h + 0.14), m['paper'], 0.3, cuts=3)
    if R.random() < 0.55: pedestal(b, g, R.choice((-1, 1)) * (w / 2 - 0.42), 0.02, m, leg)
    if R.random() < 0.5: bin_(b, g, R.choice((-1, 1)) * (w / 2 - 0.1), -0.05, m)
    if chair:
        with placed(b, (R.uniform(-0.12, 0.12), -0.62 + R.uniform(-0.12, 0.06), 0), math.pi + R.uniform(-0.55, 0.55)):
            task_chair(b, g, m, seat=R.choice(('seat', 'seat', 'seat_blue')), back=R.choice(('mesh', 'mesh', 'mesh_grey')))
            if person: jacket(b, g, m, person)


def bench(b, g, y, m, xs, shows, w=1.52, screen_cloth='felt', coats=(), top='white_top', leg='white'):
    """Two facing rows of desks along the glass with a felt screen between them, `y` the screen's line."""
    for k, x in enumerate(xs):
        with placed(b, (x, y - 0.40, 0)):
            work_place(b, g, m, shows[k % len(shows)], w, person=coats[k] if k < len(coats) else None, top=top, leg=leg)
        with placed(b, (x, y + 0.40, 0), math.pi):
            work_place(b, g, m, shows[(k + 2) % len(shows)], w, top=top, leg=leg)
        b.box(g, (x - w / 2 + 0.02, x + w / 2 - 0.02), (y - 0.013, y + 0.013), (0.70, 1.13), m[screen_cloth], bevel=0.004)
        b.box(g, (x - w / 2 + 0.015, x + w / 2 - 0.015), (y - 0.016, y + 0.016), (1.128, 1.14), m['steel'], bevel=0.002)


# from the street below only what stands over 1.5 m by the glass shows: these, and the tall plants

def coat_stand(b, g, x, y, m, cloths):
    """A bentwood stand of 1.8 m with coats on its hooks."""
    b.lathe(g, (x, y, 0.05), [(0, 0), (0.022, 0), (0.022, 1.70), (0.03, 1.74), (0, 1.77)], m['oak'], sides=20)
    for k in range(4):
        a = 0.5 + k * math.pi / 2
        b.tube(g, [(x, y, 0.30), (x + 0.12 * math.cos(a), y + 0.12 * math.sin(a), 0.16), (x + 0.25 * math.cos(a), y + 0.25 * math.sin(a), 0.01)], 0.013, m['oak'])
        b.tube(g, [(x, y, 1.55), (x + 0.10 * math.cos(a), y + 0.10 * math.sin(a), 1.56), (x + 0.14 * math.cos(a), y + 0.14 * math.sin(a), 1.68)], 0.010, m['oak'])
    for k, cloth in enumerate(cloths):
        a = 0.5 + (k * 2 + 1) * math.pi / 2 - math.pi / 2
        garment(b, g, m, 'coat', cloth, (x + 0.12 * math.cos(a), y + 0.12 * math.sin(a), 1.66), 0.5 + 2.2 * k)


def screen_cart(b, g, x, y, m, mat):
    """A 55 inch display on a wheeled stand, its face into the room, its back and cables to the glass."""
    b.box(g, (x - 0.62, x + 0.62), (y - 0.03, y + 0.03), (1.18, 1.89), m['black'], bevel=0.008)
    b.box(g, (x - 0.40, x + 0.40), (y - 0.055, y - 0.03), (1.26, 1.62), m['grey'], bevel=0.012)
    b.box(g, (x - 0.61, x + 0.61), (y + 0.03, y + 0.032), (1.19, 1.88), mat, bevel=0)
    for s in (-1, 1):
        b.box(g, (x + s * 0.22 - 0.025, x + s * 0.22 + 0.025), (y - 0.09, y - 0.05), (0.08, 1.55), m['steel_grey'], bevel=0.004)
        b.box(g, (x + s * 0.36 - 0.03, x + s * 0.36 + 0.03), (y - 0.36, y + 0.30), (0.06, 0.10), m['steel_grey'], bevel=0.006)
    b.box(g, (x - 0.36, x + 0.36), (y - 0.09, y - 0.05), (0.06, 0.10), m['steel_grey'], bevel=0.006)
    b.tube(g, [(x + 0.1, y - 0.06, 1.30), (x + 0.16, y - 0.10, 0.8), (x + 0.05, y - 0.08, 0.10)], 0.007, m['black'])


def drawing_rolls(b, g, x, y, m):
    """A bin of rolled drawings, up to 1.4 m tall."""
    b.lathe(g, (x, y, 0), [(0, 0), (0.20, 0), (0.21, 0.50), (0.20, 0.50), (0.19, 0.02), (0, 0.02)], m['galv'], sides=40)
    for k in range(11):
        a, q = k * 2.4, 0.05 + 0.10 * math.sqrt(k / 11)
        top = b.rng.uniform(0.85, 1.4)
        b.tube(g, [(x + q * math.cos(a), y + q * math.sin(a), 0.03), (x + 1.6 * q * math.cos(a), y + 1.6 * q * math.sin(a), top)], b.rng.uniform(0.018, 0.034), m[('paper', 'paper', 'kraft', 'white')[k % 4]])


def copier(b, g, x, y, m):
    """A floor copier, 0.6 x 0.65 x 1.15 m: paper drawers, a feeder on top, a lit panel."""
    b.box(g, (x - 0.30, x + 0.30), (y - 0.64, y), (0.03, 0.86), m['white'], bevel=0.012)
    for k in range(4):
        b.box(g, (x - 0.29, x + 0.29), (y - 0.65, y - 0.64), (0.06 + k * 0.14, 0.19 + k * 0.14), m['steel_grey'], bevel=0.004)
    b.box(g, (x - 0.26, x + 0.26), (y - 0.60, y - 0.1), (0.86, 0.94), m['dark'], bevel=0)
    b.box(g, (x - 0.30, x + 0.30), (y - 0.62, y), (0.94, 1.02), m['white'], bevel=0.012)
    b.box(g, (x - 0.29, x + 0.24), (y - 0.55, y - 0.02), (1.02, 1.14), m['grey'], bevel=0.02)
    rest(b.box(g, (-0.11, 0.11), (-0.008, 0.008), (-0.07, 0.07), m['black'], bevel=0.004, front=m['screen10']), (x + 0.2, y - 0.66, 1.05), 0, -0.6)


# ---- 1: an open-plan office

def open_plan(b):
    """Benches of sit-stand desks under a lay-in ceiling; a whiteboard wall, the core's door and files at the back."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['wall'], m['pane'])
    walls(b, m['wall_blue'], m['wall'], m['wall'], m['rubber'])
    carpet(b, [m['carpet_a'], m['carpet_b']], (3, 2))
    window_head(b, m)
    grid = Grid(b, m)
    for i in (-3, 2):
        for j in (1, 4, 7, 10):
            troffer(b, grid, i, j, m)
    for i, j in ((-1, 2), (-1, 8)):
        diffuser(b, *grid.take(i, j), m)
    grille(b, *grid.take(0, 5), m)
    grille(b, *grid.take(-5, 11), m)
    grid.lay()
    ceiling_things(b, grid, m, [(-1, 0), (3, 3), (-4, 3), (0, 7), (-4, 9), (4, 9)], [((0, 3), 0.055), ((-1, 5), 0.10), ((1, 10), 0.10), ((-2, 11), 0.055)], [(0, 9)])
    lux(b, 'open-plan office')

    # back: the core, a door, files with plants on them, a clock, the exit sign
    door(b, 'back', 1.55, d, m, light=True)
    exit_sign(b, 'back', 1.55, d, 2.36, m)
    b.model('back', 'fire_alarm', (0.92, d - 0.03, 1.2))
    b.model('back', 'wall_clock', (0.55, d - 0.04, 2.15))
    for k, x in enumerate((-2.33, -1.41, -0.49)):
        h = lateral_file(b, 'back', x, d - 0.01, m, 3, top='oak')
        if k == 0: leafy(b, 'back', x - 0.15, d - 0.25, h, m, 0.55); papers(b, 'back', x + 0.25, d - 0.25, h, m, 6)
        if k == 1: binders(b, 'back', x - 0.4, x + 0.35, d - 0.34, h, m, 0.9)
        if k == 2: b.model('back', 'cardboard_box_01', (x - 0.1, d - 0.25, h), turn=0.2, scale=0.8)
    picture(b, 'back', 'back', -1.9, 1.62, 0.6, 0.9, m['print2'], m)
    picture(b, 'back', 'back', -1.15, 1.62, 0.6, 0.9, m['print3'], m)
    # left: a whiteboard, coats; right: a pin board, a column, a display
    with placed(b, (-hw + 0.012, 3.1, 0), math.pi / 2):
        b.box('left', (-1.2, 1.2), (-0.012, 0.012), (0.95, 2.15), m['steel'], bevel=0.004, front=m['whiteboard'])
        b.box('left', (-0.7, 0.7), (-0.075, -0.012), (0.93, 0.945), m['steel'], bevel=0.003)
        for q in range(4): b.tube('left', [(-0.4 + q * 0.17, -0.05, 0.955), (-0.28 + q * 0.17, -0.05, 0.955)], 0.009, m[('red', 'black', 'china_blue', 'black')[q]])
    picture(b, 'left', 'left', 5.6, 1.15, 1.2, 1.2, m['pinboard'], m, 'oak')
    b.box('right', (hw - 0.30, hw), (4.05, 4.65), (0, rh), m['wall'], bevel=0.004)
    b.box('right', (hw - 0.312, hw), (4.04, 4.66), (0, 0.1), m['rubber'], bevel=0.002)
    wall_screen(b, 'right', 'right', 2.4, 1.25, 1.24, m['screen3'], m)
    picture(b, 'right', 'right', 6.0, 1.3, 0.7, 1.05, m['print4'], m, 'oak')
    extinguisher(b, 'right', hw - 0.10, 4.95, m)

    # by the glass: a tall plant, a low cabinet with what gathers on a sill
    y = d * NEAR
    h = lateral_file(b, 'card0', 1.30, y + 0.2, m, 2, top='white_top')
    leafy(b, 'card0', 1.0, y, h, m, 0.5)
    books_flat(b, 'card0', 1.35, y, h, 5)
    b.model('card0', 'cardboard_box_01', (1.60, y, h), turn=-0.2, scale=0.75)
    coat_stand(b, 'card0', 2.30, y - 0.05, m, ('c_grey', 'c_navy'))
    # two benches, chairs drawn out, a coat on one
    bench(b, 'card1', d * MID, m, (-1.36, 0.20, 1.76), ((0, 2), (1, 5), (4, 6), (3, 8)), coats=(None, 'seat', None))
    bench(b, 'card2', d * FAR, m, (-1.55, 0.01, 1.57), ((9, 1), (7, 4), (2, 0), (5, 3)), coats=('cloth_grey', None, None))
    backpack(b, 'card1', -0.45, d * MID - 0.75, m, 0.4)
    b.model('card2', 'potted_plant_01', (2.5, d * FAR - 0.1, 0), turn=2.0)


# ---- 2: a conference room

def glass_of_water(b, g, x, y, z, m):
    b.lathe(g, (x, y, z), [(0, 0.004), (0.030, 0.004), (0.036, 0.11)], m['glass'], sides=24)


def conference(b):
    """Twelve at a walnut table under a lowered middle and a line of light; the wall display is on."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['wall'], m['pane'])
    walls(b, m['wall'], m['wall_warm'], m['wall'], m['walnut'], 0.12)
    carpet(b, [m['carpet_c'], m['carpet_d']], (3, 2))
    window_head(b, m, 0.55)
    # the ceiling: a board border with downlights round a field of tiles two feet inside it
    grid = Grid(b, m, 0.55)
    diffuser(b, *grid.take(-2, 2), m)
    diffuser(b, *grid.take(1, 9), m)
    grille(b, *grid.take(-2, 9), m)
    for j in (1, 4, 7, 10):
        troffer(b, grid, -3, j, m, True, 'louvre', 3600)
        troffer(b, grid, 2, j, m, True, 'louvre', 3600)
    grid.lay()
    ceiling_things(b, grid, m, [(-4, 0), (3, 0), (-4, 6), (3, 6), (-1, 11)], [((0, 1), 0.055), ((-1, 6), 0.10), ((0, 9), 0.10)], [(0, 6)])
    for y in (d * MID - 0.32, d * MID + 0.32):
        linear(b, 'card1', -1.85, 1.85, y, 2.28, m, 3400)
    lux(b, 'conference room')

    # back: walnut panels, the display, the camera under it, a long low cabinet
    for k in range(6):
        b.box('back', (-1.83 + k * 0.61, -1.225 + k * 0.61), (d - 0.03, d), (0.12, rh), m['walnut_up'], bevel=0.003)
    wall_screen(b, 'back', 'back', 0.0, 1.02, 2.1, m['slide'], m)
    b.box('back', (-0.35, 0.35), (d - 0.14, d - 0.05), (0.90, 0.965), m['black'], bevel=0.012)
    b.box('back', (-1.75, 1.75), (d - 0.48, d - 0.03), (0.08, 0.72), m['walnut'], bevel=0.004)
    for k in range(6):
        b.box('back', (-1.74 + k * 0.58, -1.17 + k * 0.58), (d - 0.50, d - 0.48), (0.10, 0.70), m['walnut_up'], bevel=0.003)
        b.tube('back', [(-1.20 + k * 0.58, d - 0.515, 0.50), (-1.20 + k * 0.58, d - 0.515, 0.64)], 0.005, m['black'])
    b.box('back', (-1.77, 1.77), (d - 0.505, d - 0.02), (0.72, 0.745), m['white_top'], bevel=0.003)
    leafy(b, 'back', -1.5, d - 0.27, 0.745, m, 0.42)
    b.model('back', 'ceramic_vase_02', (1.45, d - 0.27, 0.745), scale=0.8)
    door(b, 'back', 2.33, d, m, 'walnut_up', 'black', light=True, plate=False)
    exit_sign(b, 'back', 2.33, d, 2.36, m)
    b.box('back', (-2.70, -2.0), (d - 0.012, d), (0.12, rh), m['felt'], bevel=0.003)
    b.model('back', 'wall_clock', (-2.33, d - 0.05, 2.1))
    # left: a glass board; right: felt panels that keep the sound down, two prints
    with placed(b, (-hw + 0.02, 3.6, 0), math.pi / 2):
        b.box('left', (-1.35, 1.35), (-0.012, 0.012), (0.85, 2.05), m['steel'], bevel=0.003, front=m['whiteboard'])
        b.box('left', (-0.5, 0.5), (-0.08, -0.012), (0.82, 0.835), m['steel'], bevel=0.003)
        for q in range(5): b.tube('left', [(-0.4 + q * 0.17, -0.05, 0.845), (-0.28 + q * 0.17, -0.05, 0.845)], 0.009, m[('red', 'black', 'china_blue', 'black', 'red')[q]])
    for k in range(5):
        b.box('right', (hw - 0.03, hw), (1.2 + k * 1.22, 2.40 + k * 1.22), (0.75, 2.15), m['felt_ochre' if k in (1, 3) else 'felt'], bevel=0.006)
    b.box('right', (hw - 0.05, hw - 0.03), (3.35, 3.50), (1.15, 1.27), m['black'], bevel=0.003)
    picture(b, 'left', 'left', 6.2, 1.15, 0.7, 1.05, m['print0'], m, 'oak')

    # the table: a boat-shaped top on two plinths, its chairs, what a meeting leaves on it
    y, h = d * MID, 0.74
    top = lambda u, v: ((2 * u - 1) * 1.95, y + (2 * v - 1) * (0.68 - 0.13 * (2 * u - 1) ** 4), h)
    skin(b, 'card1', top, 24, 2, m['walnut'], 0.034)
    for s in (-1, 1):
        b.box('card1', tuple(sorted((s * 0.8, s * 1.25))), (y - 0.30, y + 0.30), (0, h - 0.03), m['walnut_up'], bevel=0.004)
    b.box('card1', (-0.22, 0.22), (y - 0.07, y + 0.07), (h, h + 0.006), m['black'], bevel=0.002)
    b.lathe('card1', (0.0, y, h), [(0, 0), (0.12, 0), (0.12, 0.03), (0.05, 0.05), (0, 0.05)], m['black'], sides=32)
    for k, x in enumerate((-1.55, -0.78, 0.0, 0.78, 1.55)):
        with placed(b, (x + R.uniform(-0.06, 0.06), y - 1.0 + R.uniform(-0.12, 0.05), 0), math.pi + R.uniform(-0.35, 0.35)): padded_chair(b, 'card1', m)
        with placed(b, (x + R.uniform(-0.06, 0.06), y + 1.0 + R.uniform(-0.05, 0.1), 0), R.uniform(-0.3, 0.3)): padded_chair(b, 'card1', m)
        for s in (-1, 1):
            k = R.choice(('laptop', 'paper', 'pad', 'none', 'mug'))
            if k == 'laptop': laptop(b, 'card1', x, y + s * 0.38, h, m[f'screen{R.choice((0, 2, 4, 6))}'], m, 0 if s < 0 else math.pi)
            if k == 'paper': papers(b, 'card1', x, y + s * 0.38, h, m, 4)
            if k == 'pad': b.model('card1', 'office_notepads', (x, y + s * 0.38, h), turn=R.uniform(-0.3, 0.3), only='yellow_pad')
            if k in ('mug', 'paper'): c.mug(b, 'card1', (x + 0.22, y + s * 0.30, h), m['china'], turn=R.uniform(0, 6))
            else: glass_of_water(b, 'card1', x + 0.24, y + s * 0.30, h, m)
    # by the glass: a low cabinet with the coffee; behind the table two spare chairs and a tall plant
    y = d * NEAR
    cab = lateral_file(b, 'card0', 1.55, y + 0.22, m, 2, 1.1, 'walnut', 'white_top')
    b.model('card0', 'plastic_thermos', (1.25, y, cab), turn=0.6)
    b.lathe('card0', (1.75, y, cab), [(0, 0), (0.20, 0), (0.205, 0.012), (0, 0.012)], m['steel'], sides=40)
    for k in range(6): glass_of_water(b, 'card0', 1.66 + 0.09 * (k % 3), y - 0.05 + 0.1 * (k // 3), cab + 0.012, m)
    tall_plant(b, 'card0', -2.0, y, m, 'd', 0.95, 'black', 0.9)
    y = d * FAR
    for x, t in ((-2.35, 0.5), (2.0, -0.4)):
        with placed(b, (x, y, 0), t): padded_chair(b, 'card2', m)
    tall_plant(b, 'card2', -1.6, y + 0.1, m, 'b', 1.1, 'white', 2.2)


# ---- 3: an office with a glass wall to the corridor

def glazed_wall(b, g, y, m, xs, frame='black', band=True, h=None, door_at=None):
    """A partition of full-height panes in thin metal, mullions at `xs`, a frosted band at eye height."""
    h = b.rh if h is None else h
    b.box(g, (xs[0], xs[-1]), (y - 0.025, y + 0.025), (0, 0.06), m[frame], bevel=0.002)
    b.box(g, (xs[0], xs[-1]), (y - 0.025, y + 0.025), (h - 0.06, h), m[frame], bevel=0.002)
    for x in xs:
        b.box(g, (x - 0.02, x + 0.02), (y - 0.025, y + 0.025), (0.06, h - 0.06), m[frame], bevel=0.002)
    for i, (x0, x1) in enumerate(zip(xs, xs[1:])):
        b.box(g, (x0 + 0.02, x1 - 0.02), (y - 0.005, y + 0.005), (0.06, h - 0.06), m['glass'], bevel=0)
        if band:  # lines of dots and bars, the warning a glass wall needs
            for z, t in ((0.92, 0.10), (1.05, 0.02), (1.10, 0.20), (1.33, 0.02), (1.38, 0.10)):
                b.box(g, (x0 + 0.02, x1 - 0.02), (y - 0.007, y - 0.005), (z, z + t), m['frost'], bevel=0)
        if i == door_at:
            b.box(g, (x0 + 0.02, x1 - 0.02), (y - 0.03, y + 0.03), (2.14, 2.20), m[frame], bevel=0.002)
            b.tube(g, [(x1 - 0.12, y - 0.06, 0.85), (x1 - 0.12, y - 0.06, 1.35)], 0.013, m['steel'])
            for z in (0.9, 1.3): b.tube(g, [(x1 - 0.12, y - 0.06, z), (x1 - 0.12, y, z)], 0.008, m['steel'])


def glass_partition(b):
    """A manager's office: the desk, a round table to talk at, and through the glass the corridor behind."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['wall_green'], m['pane'])
    walls(b, m['wall'], m['wall'], m['wall_green'], m['rubber'])
    carpet(b, [m['carpet_a'], m['carpet_b']], (1, 5))
    window_head(b, m)
    grid = Grid(b, m)
    for i in (-4, -1, 2):
        for j in (1, 4, 7, 11):
            panel_2x2(b, grid, i, j, m)
    diffuser(b, *grid.take(-3, 3), m)
    diffuser(b, *grid.take(1, 6), m)
    grille(b, *grid.take(3, 9), m)
    grid.lay(weights=(60, 5, 33, 2))
    ceiling_things(b, grid, m, [(-3, 0), (1, 0), (-3, 6), (3, 6), (0, 11)], [((0, 3), 0.055), ((1, 10), 0.10)], [(-1, 9)])
    lux(b, 'office with a glass wall')

    # the corridor's far wall, through the glass
    door(b, 'back', -1.75, d, m, 'oak_up', 'black')
    door(b, 'back', 1.95, d, m, 'oak_up', 'black')
    exit_sign(b, 'back', -1.75, d, 2.36, m)
    for k, x in enumerate((-0.55, 0.35)):
        picture(b, 'back', 'back', x, 1.2, 0.7, 1.05, m[('print1', 'print5')[k]], m, 'oak')
    b.model('back', 'fire_alarm', (1.12, d - 0.03, 1.2))
    # left: shelves; right: a display, a print
    with placed(b, (-hw, 3.0, 0), math.pi / 2):
        zs, clear = shelf_case(b, 'left', 2.4, 2.1, 0.34, 5, m, 'oak')
        for k, z in enumerate(zs):
            if k in (0, 1): binders(b, 'left', -1.15, 1.15, -0.32, z, m, 0.85)
            elif k == 2: books(b, 'left', -1.15, 0.2, -0.26, z, clear); b.model('left', 'standing_picture_frame_02', (0.75, -0.18, z), turn=0.2)
            elif k == 3: books(b, 'left', -0.4, 1.15, -0.26, z, clear); leafy(b, 'left', -0.8, -0.18, z, m, 0.34)
            else: books(b, 'left', -1.15, 1.15, -0.26, z, clear, fill=0.75)
    wall_screen(b, 'right', 'right', 2.8, 1.15, 1.24, m['screen9'], m)
    picture(b, 'right', 'right', 4.7, 1.2, 0.7, 1.05, m['print3'], m, 'oak')
    with placed(b, (hw - 0.012, 1.4, 0), -math.pi / 2):
        b.tube('right', [(-0.3, -0.03, 1.72), (0.3, -0.03, 1.72)], 0.01, m['black'])
        for x in (-0.2, 0.2): b.tube('right', [(x, -0.03, 1.72), (x, -0.08, 1.70), (x, -0.08, 1.74)], 0.007, m['black'])

    # the glass wall, a door in it
    glazed_wall(b, 'card2', d * FAR, m, [-hw, -1.55, -0.50, 0.95, hw], door_at=1)
    # the desk with its chair behind it, a return with files, and the round table
    y = d * MID
    with placed(b, (-1.25, y, 0), math.pi):  # sits facing into the room, screens' backs to the wall behind
        desk(b, 'card1', m, 1.83, 0.76, top='oak', leg='black')
        monitor(b, 'card1', -0.34, 0.12, 0.737, m['screen4'], m, 0.14, arm=True)
        monitor(b, 'card1', 0.34, 0.12, 0.737, m['screen0'], m, -0.14, arm=True)
        keyboard(b, 'card1', 0, -0.17, 0.737, m)
        papers(b, 'card1', 0.62, -0.1, 0.737, m, 6)
        telephone(b, 'card1', -0.72, -0.05, 0.737, m, 0.3)
        b.model('card1', 'desk_lamp_arm_01', (0.78, 0.2, 0.737), turn=2.4)
        c.mug(b, 'card1', (0.42, -0.2, 0.737), m['china_blue'])
        with placed(b, (0.05, -0.68, 0), math.pi + 0.35): task_chair(b, 'card1', m, back='mesh_grey')
        for x, t in ((-0.45, 0.2), (0.45, -0.25)):
            with placed(b, (x, 0.95, 0), t): guest_chair(b, 'card1', m)
    pedestal(b, 'card1', -2.35, y + 0.1, m, 'white', 'felt_ochre')
    b.lathe('card1', (1.45, y, 0), [(0, 0), (0.30, 0), (0.30, 0.015), (0.04, 0.03), (0.035, 0.70), (0.2, 0.715), (0.2, 0.72)], m['black'], sides=48)
    b.lathe('card1', (1.45, y, 0.72), [(0, 0), (0.535, 0), (0.545, 0.008), (0.545, 0.022), (0.54, 0.026), (0, 0.026)], m['white_top'], sides=64)
    for a in (0.6, 2.5, 4.4):
        with placed(b, (1.45 + 0.82 * math.cos(a), y + 0.5 * math.sin(a), 0), a - math.pi / 2): guest_chair(b, 'card1', m, 'seat', 'black')
    laptop(b, 'card1', 1.3, y - 0.1, 0.746, m['screen2'], m, 0.3)
    leafy(b, 'card1', 1.68, y + 0.15, 0.746, m, 0.3)
    papers(b, 'card1', 1.62, y - 0.22, 0.746, m, 3)
    # by the glass
    y = d * NEAR
    h = lateral_file(b, 'card0', -1.7, y + 0.2, m, 2, top='oak')
    b.model('card0', 'chess_set', (-1.75, y, h), turn=0.2, scale=0.8)
    leafy(b, 'card0', -1.35, y, h, m, 0.45)
    plant_stand(b, 'card0', 1.55, y, m)


# ---- what shops are full of

def stock(b, g, key, make, at, turn=0.0, scale=1.0, tilt=0.0):
    """One of many alike: `make` builds the first, at (0, 0, 0); the rest are the same meshes, placed."""
    if not hasattr(b, 'stocked'):
        b.stocked = {}
    if key not in b.stocked:
        n = len(b.groups[g])
        make()
        first = b.groups[g][n:]
        del b.groups[g][n:]
        b.stocked[key] = [(o.data, o.matrix_basis.copy()) for o in first]
        for o in first:
            bpy.data.objects.remove(o)
    place = Matrix.Translation(at) @ Matrix.Rotation(turn, 4, 'Z') @ Matrix.Rotation(tilt, 4, 'X') @ Matrix.Scale(scale, 4)
    for d, w in b.stocked[key]:
        o = bpy.data.objects.new(d.name, d)
        o.matrix_basis = place @ w
        b._keep(g, o)


BOTTLES = {  # (radius, height) up the side; where the label is
    'claret': ([(0, 0.004), (0.034, 0), (0.0375, 0.004), (0.0375, 0.185), (0.033, 0.205), (0.0155, 0.232), (0.0145, 0.29), (0.0155, 0.291), (0.0155, 0.30), (0, 0.30)], (0.045, 0.145)),
    'pinot': ([(0, 0.004), (0.038, 0), (0.041, 0.004), (0.041, 0.15), (0.035, 0.18), (0.019, 0.225), (0.0145, 0.25), (0.0145, 0.29), (0.0155, 0.291), (0.0155, 0.30), (0, 0.30)], (0.035, 0.12)),
    'sparkling': ([(0, 0.004), (0.041, 0), (0.044, 0.004), (0.044, 0.155), (0.038, 0.19), (0.021, 0.235), (0.018, 0.25), (0.018, 0.30), (0.02, 0.305), (0.018, 0.32), (0, 0.322)], (0.04, 0.12)),
    'spirit': ([(0, 0.004), (0.036, 0), (0.040, 0.004), (0.040, 0.19), (0.036, 0.205), (0.016, 0.225), (0.0145, 0.27), (0.018, 0.272), (0.018, 0.30), (0, 0.30)], (0.05, 0.14)),
    'squat': ([(0, 0.004), (0.047, 0), (0.052, 0.005), (0.052, 0.13), (0.046, 0.15), (0.018, 0.17), (0.016, 0.21), (0.022, 0.212), (0.022, 0.245), (0, 0.245)], (0.03, 0.105)),
    'beer': ([(0, 0.004), (0.028, 0), (0.0305, 0.003), (0.0305, 0.13), (0.026, 0.155), (0.0135, 0.20), (0.0125, 0.225), (0.0145, 0.226), (0.0145, 0.232), (0, 0.232)], (0.04, 0.10)),
}


def bottle(b, g, m, kind, at, glass='g_green', label=0, turn=0.0, tilt=0.0):
    side, (z0, z1) = BOTTLES[kind]

    def make():
        b.lathe(g, (0, 0, 0), side, m[glass], sides=20)
        r = side[2][0] + 0.0006
        skin(b, g, lambda u, v: (r * math.sin((2 * u - 1) * 1.05), -r * math.cos((2 * u - 1) * 1.05), z0 + (z1 - z0) * v), 6, 1, m[f'label{label}'] if isinstance(label, int) else m[label])
        top = side[-2][1]
        b.lathe(g, (0, 0, 0), [(side[-3][0] + 0.001, top - 0.055), (side[-2][0] + 0.001, top + 0.0006), (0, top + 0.0008)], m[('red', 'black', 'brass', 'cork')[(label if isinstance(label, int) else 2) % 4]], sides=16)
    stock(b, g, ('bottle', kind, glass, label), make, at, turn, tilt=tilt)


def wine_glass(b, g, m, at, hung=False):
    stock(b, g, 'wine glass', lambda: b.lathe(g, (0, 0, 0), [(0, 0), (0.034, 0.0), (0.033, 0.003), (0.004, 0.008), (0.0035, 0.09), (0.022, 0.11), (0.038, 0.145), (0.036, 0.18), (0.031, 0.205)], m['glass'], sides=20), at, tilt=math.pi if hung else 0.0)


def tumbler(b, g, m, at):
    stock(b, g, 'tumbler', lambda: b.lathe(g, (0, 0, 0), [(0, 0.004), (0.032, 0.0), (0.040, 0.10), (0.037, 0.10), (0.03, 0.008), (0, 0.008)], m['glass'], sides=20), at)


def bottles(b, g, m, x0, x1, y, z, kinds, step=(0.085, 0.10), fill=0.95, deep=1):
    """A shelf of bottles: runs of the same one, as stock stands."""
    R, x = b.rng, x0 + 0.045
    kind, glass, label = R.choice(kinds)
    while x < x1 - 0.04:
        if R.random() < 0.38: kind, glass, label = R.choice(kinds)
        if R.random() < fill:
            for k in range(deep):
                bottle(b, g, m, kind, (x + R.uniform(-0.004, 0.004), y + k * 0.09 + R.uniform(-0.006, 0.006), z), glass, label, R.uniform(-0.35, 0.35))
        x += R.uniform(*step) + (0.02 if kind == 'squat' else 0)


WINES = [('claret', 'g_green', i) for i in range(6)] + [('pinot', 'g_green', i) for i in (0, 1, 3, 6)] + [('pinot', 'g_straw', i) for i in (1, 5)] + [('claret', 'g_straw', 5), ('sparkling', 'g_green', 7)]
SPIRITS = [('spirit', 'g_whisky', 0), ('spirit', 'g_whisky', 2), ('spirit', 'g_clear', 3), ('spirit', 'g_clear', 7), ('squat', 'g_whisky', 4), ('squat', 'g_brown', 2), ('squat', 'g_red', 6), ('spirit', 'g_red', 1), ('claret', 'g_green', 5), ('spirit', 'g_blue', 7), ('squat', 'g_clear', 1), ('spirit', 'g_brown', 6), ('spirit', 'g_straw', 5)]


def globe(b, g, x, y, z, m, lumens=800, r=0.11, cord='black', top=None):
    """An opal globe on its cord: 800 lm from a ball 22 cm across is 1700 cd/m2."""
    b.lathe(g, (x, y, z - r), [(r * math.sin(math.pi * k / 14), r * (1 - math.cos(math.pi * k / 14))) for k in range(15)], m['opal'], sides=36, smooth=60)
    b.lathe(g, (x, y, z + r * 0.9), [(r * 0.42, 0), (r * 0.42, 0.03), (0.012, 0.06), (0.012, 0.10)], m['brass'], sides=24)
    b.tube(g, [(x, y, z + r), (x, y, b.rh if top is None else top)], 0.004, m[cord])
    globe_light(b, (x, y, z - r - 0.02), lumens, r)


def cone_pendant(b, g, x, y, z, m, lumens=900, r=0.17, colour='black', inside='white'):
    """A spun metal shade on a cord, its bulb showing below: z its lower edge."""
    b.lathe(g, (x, y, z), [(r, 0), (r * 0.96, 0.02), (r * 0.42, r * 0.95), (r * 0.25, r * 1.15), (r * 0.22, r * 1.5), (0.012, r * 1.62)], m[colour], sides=40)
    b.lathe(g, (x, y, z), [(r * 0.985, 0.001), (r * 0.94, 0.02), (r * 0.40, r * 0.93), (0, r * 0.95)], m[inside], sides=40)
    b.lathe(g, (x, y, z + 0.015), [(0, 0), (0.02, 0.006), (0.03, 0.03), (0.022, 0.06), (0.014, 0.085)], m['bulb'], sides=20, smooth=60)
    b.tube(g, [(x, y, z + r * 1.6), (x, y, b.rh)], 0.004, m['black'])
    spot_light(b, (x, y, z + 0.03), (x, y, 0), lumens, 125, 0.03)


def track(b, x0, x1, y, m, aims, lumens=2000, beam=36, z=None, colour='black'):
    """A lighting track across the shop, a head for each point in `aims`: 2000 lm in 36 degrees, a usual shop spot."""
    z = b.rh if z is None else z
    b.box('ceil', (x0, x1), (y - 0.018, y + 0.018), (z - 0.022, z - 0.001), m[colour], bevel=0.002)
    for k, to in enumerate(aims):
        x = x0 + (x1 - x0) * (k + 0.5) / len(aims)
        at = Vector((x, y, z - 0.14))
        way = (Vector(to) - at).normalized()
        b.tube('ceil', [(x, y, z - 0.02), (x, y, z - 0.09)], 0.008, m[colour])
        n = len(b.groups['ceil'])
        b.lathe('ceil', (0, 0, 0), [(0, -0.07), (0.036, -0.07), (0.042, 0.07), (0.037, 0.07), (0.034, 0.03)], m[colour], sides=24)
        b.lathe('ceil', (0, 0, 0.032), [(0.034, 0), (0, 0.0001)], m['lens'], sides=24)
        for o in b.groups['ceil'][n:]:
            o.matrix_basis = Matrix.Translation(at) @ way.to_track_quat('Z', 'Y').to_matrix().to_4x4() @ o.matrix_basis
        spot_light(b, at + way * 0.09, to, lumens, beam, 0.04)


def tin_ceiling(b, m, mat, size=0.61, relief=0.022):
    """A ceiling of pressed metal panels, a raised square in each."""
    n = 10
    ni, nj = round(b.rw / size), round(b.depth / size)

    def f(u, v):
        s, t = (u * ni) % 1.0 if u < 1 else 1.0, (v * nj) % 1.0 if v < 1 else 1.0
        e = min(s, 1 - s, t, 1 - t)
        up = 0.0 if e < 0.05 else 1.0 if e < 0.14 else 0.35 if e < 0.26 else 0.9
        return (b.rw * (0.5 - u), v * b.depth, b.rh - relief * (1 - up))
    return skin(b, 'ceil', f, ni * n, nj * n, m[mat])


def bread(b, g, m, kind, at, turn=0.0):
    def make():
        R = b.rng
        if kind == 'loaf': cushion(b, g, (0.30, 0.13, 0.11), (0, 0, 0.05), m['crust'], 0.6)
        elif kind == 'round': cushion(b, g, (0.25, 0.25, 0.13), (0, 0, 0.06), m['flour'], 0.85)
        elif kind == 'rye': cushion(b, g, (0.28, 0.13, 0.10), (0, 0, 0.05), m['crust_dark'], 0.7)
        elif kind == 'tin': cushion(b, g, (0.24, 0.11, 0.12), (0, 0, 0.06), m['crust'], 0.3)
        elif kind == 'baguette': cushion(b, g, (0.62, 0.065, 0.055), (0, 0, 0.027), m['crust'], 0.55, cuts=8)
        for k in range({'loaf': 3, 'round': 2, 'rye': 4, 'tin': 1, 'baguette': 6}[kind]):  # the baker's cuts
            n, long = {'loaf': 3, 'round': 2, 'rye': 4, 'tin': 1, 'baguette': 6}[kind], {'baguette': 0.5}.get(kind, 0.2)
            cushion(b, g, (0.10 if kind != 'round' else 0.18, 0.014, 0.012), (long * ((k + 0.5) / n - 0.5) * (kind != 'round'), 0.03 * (kind == 'round') * (2 * k - 1), {'loaf': 0.103, 'round': 0.122, 'rye': 0.098, 'tin': 0.119, 'baguette': 0.053}[kind]), m['flour'], 0.7, turn=0.6 * (kind != 'tin'), cuts=2)
    stock(b, g, ('bread', kind), make, at, turn)


def tray_of(b, g, m, x, y, z, w, d, what):
    """A shop tray: pastries or cakes in rows on steel or board."""
    R = b.rng
    b.box(g, (x - w / 2, x + w / 2), (y - d / 2, y + d / 2), (z, z + 0.008), m['steel' if what != 'cookie' else 'oak'], bevel=0.002)
    step = {'cookie': 0.085, 'muffin': 0.085, 'eclair': 0.075, 'croissant': 0.15, 'bun': 0.105, 'tart': 0.095, 'slice': 0.09, 'donut': 0.10}[what]

    def make():
        if what == 'cookie':
            cushion(b, g, (0.078, 0.078, 0.02), (0, 0, 0.01), m['crust'], 0.8, cuts=4)
            for q in range(5):
                cushion(b, g, (0.012, 0.012, 0.01), (0.022 * math.cos(q * 1.3), 0.022 * math.sin(q * 1.3), 0.018), m['choc'], 0.7, cuts=1)
        if what == 'muffin': b.lathe(g, (0, 0, 0), [(0, 0), (0.024, 0), (0.032, 0.035)], m['choc'], sides=20); cushion(b, g, (0.078, 0.078, 0.05), (0, 0, 0.045), m['glaze'], 0.9, cuts=4)
        if what == 'eclair': cushion(b, g, (0.055, 0.14, 0.04), (0, 0, 0.02), m['glaze'], 0.6, cuts=4); cushion(b, g, (0.045, 0.12, 0.012), (0, 0, 0.04), m['choc'], 0.6, cuts=3)
        if what == 'bun': cushion(b, g, (0.10, 0.10, 0.055), (0, 0, 0.027), m['glaze'], 0.85, cuts=4)
        if what == 'tart':
            b.lathe(g, (0, 0, 0), [(0, 0), (0.034, 0), (0.042, 0.022), (0.038, 0.022), (0, 0.018)], m['crust'], sides=20)
            for q in range(5):
                cushion(b, g, (0.02, 0.02, 0.014), (0.018 * math.cos(q * 1.25), 0.018 * math.sin(q * 1.25), 0.024), m['wax'], 0.9, cuts=2)
        if what == 'slice': b.box(g, (-0.035, 0.035), (-0.05, 0.05), (0, 0.055), m['choc'], bevel=0.004); b.box(g, (-0.036, 0.036), (-0.051, 0.051), (0.055, 0.068), m['icing'], bevel=0.004)
        if what == 'donut': skin(b, g, lambda u, v: ((0.030 + 0.018 * math.cos(math.tau * v)) * math.cos(math.tau * u), (0.030 + 0.018 * math.cos(math.tau * v)) * math.sin(math.tau * u), 0.018 + 0.017 * math.sin(math.tau * v)), 16, 8, m['pink'])
    for i in range(int(w / step)):
        for j in range(max(int(d / (step if what != 'eclair' else 0.15)), 1)):
            if R.random() < 0.93:
                q = (x - w / 2 + (i + 0.5) * w / int(w / step), y - d / 2 + (j + 0.5) * d / max(int(d / (step if what != 'eclair' else 0.15)), 1), z + 0.008)
                if what == 'croissant': b.model(g, 'croissant', q, turn=R.uniform(-0.4, 0.4))
                else: stock(b, g, ('pastry', what), make, q, R.uniform(-0.3, 0.3))


def basket(b, g, m, x, y, z, w, d, h):
    """An oval bread basket of woven strands."""
    f = lambda k: (lambda u, v: ((w / 2 * (0.86 + 0.14 * v) + 0.004 * math.sin(28 * math.tau * u + k)) * math.cos(math.tau * u) + x, (d / 2 * (0.86 + 0.14 * v) + 0.004 * math.sin(28 * math.tau * u + k)) * math.sin(math.tau * u) + y, z + h * v))
    skin(b, g, f(0), 112, 6, m['rattan'], 0.006, ring=True)
    b.lathe(g, (x, y, z), [(0, 0.004), (min(w, d) * 0.43, 0.004)], m['rattan'], sides=30)
    b.tube(g, [f(0)(k / 24, 1.0) for k in range(25)], 0.009, m['rattan'])


def glazed_case(b, g, m, x0, x1, y, levels, fill, front='tiles', h=1.28, deep=0.75):
    """A chilled counter: a base, lit glass shelves, a bent front pane. `fill(level, x0, x1, y, z)` stocks a shelf."""
    b.box(g, (x0, x1), (y - deep / 2 + 0.05, y + deep / 2), (0.0, 0.10), m['black'], bevel=0.004)
    b.box(g, (x0, x1), (y - deep / 2, y + deep / 2), (0.10, 0.46), m[front], bevel=0.006)
    b.box(g, (x0, x1), (y - deep / 2 - 0.012, y - deep / 2 + 0.03), (0.46, 0.52), m['steel'], bevel=0.006)
    b.box(g, (x0, x1), (y + deep / 2 - 0.04, y + deep / 2), (0.46, h), m['steel_grey'], bevel=0.003)
    b.box(g, (x0, x1), (y - 0.05, y + deep / 2), (h, h + 0.035), m['steel'], bevel=0.006)
    b.box(g, (x0 + 0.03, x1 - 0.03), (y - 0.04, y + 0.0), (h - 0.03, h - 0.004), m['cooler'], bevel=0.004)
    pane = lambda u, v: (x0 + (x1 - x0) * u, y - deep / 2 + 0.01 + (deep / 2 - 0.06) * max(0.0, (v - 0.55) / 0.45) ** 2.2, 0.52 + (h - 0.52) * (v if v < 0.55 else 0.55 + 0.45 * math.sin((v - 0.55) / 0.45 * math.pi / 2)))
    skin(b, g, pane, 1, 16, m['glass'])
    for x in (x0, x1):
        b.box(g, (x - 0.012, x + 0.012), (y - deep / 2 + 0.02, y + deep / 2), (0.46, h), m['glass'] if x == x0 else m['steel'], bevel=0.002)
    b.box(g, (x0 + 0.02, x1 - 0.02), (y - deep / 2 + 0.03, y + deep / 2 - 0.05), (0.47, 0.50), m['white'], bevel=0.002)
    fill(0, x0 + 0.05, x1 - 0.05, y - 0.03, 0.50)
    for k in range(1, levels):
        z = 0.50 + (h - 0.54) * k / levels
        b.box(g, (x0 + 0.02, x1 - 0.02), (y - deep / 2 + 0.12 + 0.05 * k, y + deep / 2 - 0.05), (z, z + 0.008), m['glass'], bevel=0.001)
        b.box(g, (x0 + 0.02, x1 - 0.02), (y - deep / 2 + 0.115 + 0.05 * k, y - deep / 2 + 0.125 + 0.05 * k), (z - 0.012, z + 0.010), m['cooler'], bevel=0.001)
        fill(k, x0 + 0.05, x1 - 0.05, y + 0.03 * k, z + 0.009)
    panel_light(b, ((x0 + x1) / 2, y - 0.02, h - 0.035), x1 - x0 - 0.1, 0.04, 900 * (x1 - x0))


def till(b, g, m, x, y, z, turn=0.0):
    """A tablet till on its stand, its face to who serves, a card reader before it."""
    with placed(b, (x, y, z), turn):
        b.box(g, (-0.09, 0.09), (-0.08, 0.08), (0, 0.012), m['white'], bevel=0.004)
        b.tube(g, [(0, 0.02, 0.01), (0, 0.03, 0.10), (0, -0.02, 0.17)], 0.014, m['white'])
        rest(b.box(g, (-0.135, 0.135), (-0.006, 0.006), (-0.095, 0.095), m['white'], bevel=0.004), (0, -0.02, 0.22), 0, 0.5)
        b.box(g, (0.16, 0.24), (-0.12, 0.02), (0, 0.03), m['black'], bevel=0.008)


def garment(b, g, m, kind, cloth, at, turn=0.0):
    """Something on a hanger, its front to the street before `turn`; the rail is at `at`, 0.09 m over the shoulders."""
    long, hem, waist, chest, sleeve = {'shirt': (0.72, 0.245, 0.23, 0.225, 0.56), 'tee': (0.66, 0.24, 0.235, 0.23, 0.20), 'dress': (1.06, 0.33, 0.165, 0.19, 0.0), 'coat': (1.02, 0.29, 0.25, 0.245, 0.60), 'skirt': (0.62, 0.30, 0.14, 0.14, 0.0), 'trousers': (0.62, 0.15, 0.15, 0.15, 0.0)}[kind]
    thick = 0.055 if kind == 'coat' else 0.035
    ph = b.rng.uniform(0, 6)

    def make():
        def f(u, v):
            a = math.tau * u
            w = hem + (waist - hem) * min(v / 0.55, 1) if v < 0.55 else waist + (chest - waist) * min((v - 0.55) / 0.25, 1)
            neck = 0.075 if kind not in ('skirt', 'trousers') else chest
            if v > 0.90: w = chest + (neck - chest) * ((v - 0.90) / 0.10) ** 0.8
            z = -0.09 - 0.05 - (long - 0.05) * (1 - v / 0.90) if v <= 0.90 else -0.09 - 0.05 * (1 - (v - 0.90) / 0.10)
            t = thick * (0.6 + 0.7 * (1 - v)) * (0.5 if v > 0.95 else 1)
            x = w * math.copysign(abs(math.cos(a)) ** 0.7, math.cos(a))
            return (x, t * math.sin(a) + (0.020 if kind in ('dress', 'skirt', 'coat') else 0.009) * math.sin(x * 46 + ph) * (1 - v) ** 0.8, z)
        skin(b, g, f, 40, 20, m[cloth], ring=True)
        if sleeve:
            for s in (-1, 1):
                r = 0.062 if kind == 'coat' else 0.052
                skin(b, g, lambda u, v: (s * (chest - 0.035 + 0.075 * v ** 0.7) + r * (1 - 0.3 * v) * math.cos(math.tau * u), 0.8 * r * (1 - 0.35 * v) * math.sin(math.tau * u) + 0.02 * v, -0.15 - sleeve * v + 0.05 * (1 - v) * -s * math.cos(math.tau * u)), 14, 8, m[cloth], ring=True)
        b.tube(g, [(-chest * 0.9, 0, -0.125), (0, 0, -0.075), (chest * 0.9, 0, -0.125)], 0.007, m['oak'])
        b.tube(g, [(0, 0, -0.075), (0, 0, -0.03), (0.018, 0, -0.012), (0.014, 0, 0.012), (-0.008, 0, 0.012)], 0.0022, m['steel'])
    stock(b, g, ('garment', kind, cloth), make, at, turn)


CLOTHS = ('c_navy', 'c_black', 'c_camel', 'c_cream', 'c_white', 'c_rust', 'c_olive', 'c_denim', 'c_rose', 'c_grey', 'c_teal')


def rail(b, g, m, x0, x1, y, z, kinds, legs=True, step=0.055, metal='black'):
    """A garment rail along the glass, its clothes edge on, a few alike together."""
    R = b.rng
    b.tube(g, [(x0, y, z), (x1, y, z)], 0.013, m[metal])
    if legs:
        for x in (x0 + 0.02, x1 - 0.02):
            b.tube(g, [(x, y, z), (x, y, 0.06)], 0.013, m[metal])
            b.box(g, (x - 0.016, x + 0.016), (y - 0.26, y + 0.26), (0.03, 0.06), m[metal], bevel=0.006)
        b.box(g, (x0 + 0.02, x1 - 0.02), (y - 0.013, y + 0.013), (0.14, 0.166), m[metal], bevel=0.004)
    x, kind, cloth = x0 + 0.09, R.choice(kinds), R.choice(CLOTHS)
    while x < x1 - 0.07:
        if R.random() < 0.3: kind, cloth = R.choice(kinds), R.choice(CLOTHS)
        garment(b, g, m, kind, cloth, (x, y, z), math.pi / 2 + R.uniform(-0.2, 0.2))
        x += R.uniform(step * 0.8, step * 1.35) + (0.09 if R.random() < 0.06 else 0)


def folded(b, g, m, x, y, z, n, cloth=None):
    for k in range(n):
        cushion(b, g, (0.30 * b.rng.uniform(0.94, 1.05), 0.25, 0.042), (x + b.rng.uniform(-0.012, 0.012), y + b.rng.uniform(-0.008, 0.008), z + 0.018 + k * 0.034), m[cloth or b.rng.choice(CLOTHS)], 0.24, b.rng.uniform(-0.03, 0.03), cuts=4)


def shoe(b, g, m, at, leather, turn=0.0, boot=False):
    def make():
        def f(u, v):
            a, y = math.tau * u, 0.28 * (v - 0.5)
            w = 0.040 * (0.72 + 0.38 * math.sin(math.pi * min(max(1 - v, 0.0), 1.0)) ** 0.8) * (0.25 if v in (0.0, 1.0) else 1.0)
            h = (0.045 + 0.055 * max(0.0, (v - 0.35) / 0.65) ** 0.8) * (0.5 if v in (0.0, 1.0) else 1.0)
            return (w * math.cos(a), y, 0.012 + max(h * (0.5 + 0.5 * math.sin(a)), 0.0))
        skin(b, g, f, 16, 14, m[leather], ring=True)
        b.box(g, (-0.040, 0.040), (-0.137, 0.137), (0, 0.016), m['rubber'], bevel=0.007)
        if boot: skin(b, g, lambda u, v: (0.045 * math.cos(math.tau * u), 0.075 + 0.055 * math.sin(math.tau * u), 0.07 + 0.17 * v), 16, 4, m[leather], 0.004, ring=True)
    for s in (-0.05, 0.05):
        stock(b, g, ('shoe', leather, boot), make, (at[0] + s * math.cos(turn), at[1] + s * math.sin(turn), at[2]), turn + s)


def handbag(b, g, m, at, leather, turn=0.0, w=0.28):
    with placed(b, at, turn):
        cushion(b, g, (w, 0.11, w * 0.72), (0, 0, w * 0.36), m[leather], 0.22)
        b.tube(g, [(-w * 0.26, 0, w * 0.68), (-w * 0.22, 0, w * 1.02), (0, 0, w * 1.12), (w * 0.22, 0, w * 1.02), (w * 0.26, 0, w * 0.68)], 0.007, m[leather])
        b.box(g, (-0.018, 0.018), (-0.062, -0.052), (w * 0.38, w * 0.46), m['brass'], bevel=0.003)


def dress_form(b, g, m, x, y, cloth, skirt=0.19, turn=0.0, long=0.76):
    """A tailor's bust on a turned stand, dressed."""
    with placed(b, (x, y, 0), turn):
        b.lathe(g, (0, 0, 0), [(0, 0), (0.15, 0), (0.15, 0.012), (0.03, 0.035), (0.014, 0.06), (0.014, 0.86), (0, 0.86)], m['oak'], sides=36)
        body = ((0.86, 0.150, 0.105), (0.95, 0.172, 0.118), (1.08, 0.128, 0.092), (1.20, 0.142, 0.104), (1.30, 0.160, 0.112), (1.40, 0.172, 0.082), (1.445, 0.110, 0.066), (1.47, 0.056, 0.052), (1.55, 0.050, 0.050))
        zs, ws, ds = zip(*body)
        at_ = lambda z, k: float(np.interp(z, zs, k))
        ring = lambda z, out, u, wide=0.0: ((at_(z, ws) + out + wide) * math.copysign(abs(math.cos(math.tau * u)) ** 0.85, math.cos(math.tau * u)), (at_(z, ds) + out + wide * 0.8) * math.sin(math.tau * u), z)
        skin(b, g, lambda u, v: ring(0.86 + 0.69 * v, 0.0, u), 28, 22, m['c_cream'], ring=True)
        b.lathe(g, (0, 0, 1.55), [(0.05, 0), (0.05, 0.012), (0.012, 0.03), (0.016, 0.05), (0, 0.06)], m['oak'], sides=24)

        def dress(u, v):
            z = 1.42 - (0.34 + long) * v
            wide = max(0.0, (1.08 - z) / long) ** 0.9 * skirt * 0.62
            p = ring(max(z, 0.95), 0.009, u, wide)
            fold = min(wide * 12, 1) * (0.016 * math.sin(9 * math.tau * u + 1.3 * v) + 0.009 * math.sin(16 * math.tau * u + 2))
            return (p[0] * (1 + fold / 0.2), p[1] * (1 + fold / 0.2), z)
        skin(b, g, dress, 88, 26, m[cloth], ring=True)
        b.tube(g, [ring(1.09, 0.016, k / 24) for k in range(25)], 0.009, m['leather_tan'])


def curtain(b, g, m, x0, x1, y, z0, z1, cloth, folds=11):
    skin(b, g, lambda u, v: (x0 + (x1 - x0) * u, y + 0.035 * math.sin(folds * math.tau * u) * (0.6 + 0.4 * (1 - v)), z0 + (z1 - z0) * v), folds * 10, 6, m[cloth], 0.004)
    b.tube(g, [(x0 - 0.05, y, z1 + 0.02), (x1 + 0.05, y, z1 + 0.02)], 0.012, m['brass'])


# ---- 19: a clothes shop

def boutique(b):
    """White walls, an oak floor, rails of clothes, a table of folded ones; the fitting room's curtain at the back."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['wall_rose'], m['pane'])
    walls(b, m['wall_white'], m['wall_white'], m['wall_rose'], m['white'], 0.12)
    floor(b, m['boards'])
    b.wall('ceil', [(-hw, 0, rh), (-hw, d, rh), (hw, d, rh), (hw, 0, rh)], m['board'])
    for y, aims in ((1.5, ((-1.6, 0.94, 1.2), (0.2, 0.94, 0.6), (1.7, 0.94, 1.0), (hw, 2.0, 1.4))), (3.4, ((-hw, 2.6, 1.6), (-0.6, 2.81, 0.8), (0.6, 2.81, 0.8), (hw, 3.6, 1.4))), (5.2, ((-1.9, d, 1.5), (-0.6, 4.82, 1.3), (0.7, d, 1.7), (1.9, d, 1.5)))):
        track(b, -2.1, 2.1, y, m, aims, 2200, 44)
    for x, y in ((-1.3, 0.55), (1.3, 0.55), (-1.3, 4.3), (1.3, 4.3)):
        sprinkler(b, x, y + 0.4, m)
        downlight(b, x, y, m, 1100, 80)
    panel_light(b, (0, d / 2, rh - 0.02), 3.5, 5.0, 2600)  # what the walls send back that the pictures' few bounces lose
    lux(b, 'clothes shop', 0.85)
    b.box('ceil', (-0.45, 0.45), (3.85, 4.05), (rh - 0.012, rh), m['white'], bevel=0.002)
    for k in range(6): b.box('ceil', (-0.43, 0.43), (3.87 + k * 0.03, 3.885 + k * 0.03), (rh - 0.015, rh - 0.011), m['dark'], bevel=0)

    # back: the fitting room behind its curtain, a mirror, the counter
    b.box('back', (-2.35, -0.75), (d - 0.05, d), (0, 2.45), m['wall_rose'], bevel=0.003)
    b.box('back', (-2.25, -0.85), (d - 0.06, d - 0.045), (0, 2.35), m['dark'], bevel=0.002)
    curtain(b, 'back', m, -2.2, -1.15, d - 0.12, 0.04, 2.25, 'c_cream')
    b.box('back', (-0.45, 0.30), (d - 0.04, d - 0.01), (0.15, 2.05), m['oak_up'], bevel=0.006)
    b.box('back', (-0.41, 0.26), (d - 0.045, d - 0.035), (0.19, 2.01), m['mirror'], bevel=0.001)
    b.box('back', (0.70, 2.45), (d - 0.60, d - 0.05), (0, 0.98), m['oak_up'], bevel=0.004)
    b.box('back', (0.66, 2.49), (d - 0.64, d - 0.02), (0.98, 1.02), m['marble'], bevel=0.004)
    till(b, 'back', m, 1.25, d - 0.35, 1.02, math.pi)
    b.model('back', 'ceramic_vase_01', (2.15, d - 0.32, 1.02), scale=0.9)
    for k in range(3): folded(b, 'back', m, 1.7, d - 0.30, 1.02 + 0.0, 2)
    for z in (1.55, 2.0):
        b.box('back', (0.75, 2.4), (d - 0.27, d), (z, z + 0.03), m['oak'], bevel=0.003)
    for k, x in enumerate((0.95, 1.32, 1.70, 2.12)):
        handbag(b, 'back', m, (x, d - 0.14, 1.58), ('leather_tan', 'black', 'red', 'leather_tan')[k], R.uniform(-0.2, 0.2), 0.27)
        folded(b, 'back', m, x, d - 0.14, 2.03, R.randint(2, 5)) if k % 2 else b.model('back', 'fishermans_hat', (x, d - 0.14, 2.03), turn=R.uniform(0, 6))
    # left: shelves of knitwear and shoes; right: a rail, bags over it
    with placed(b, (-hw + 0.005, 2.6, 0), math.pi / 2):
        for z in (0.35, 0.80, 1.25, 1.70, 2.15):
            b.box('left', (-1.5, 1.5), (-0.33, 0), (z, z + 0.03), m['oak'], bevel=0.003)
        for x in (-1.5, -0.5, 0.5, 1.5):
            b.box('left', (x - 0.012, x + 0.012), (-0.03, 0), (0.1, 2.45), m['black'], bevel=0.002)
        for k, z in enumerate((0.38, 0.83, 1.28, 1.73, 2.18)):
            x = -1.32
            while x < 1.4:
                if k == 0: shoe(b, 'left', m, (x, -0.17, z), R.choice(('leather_tan', 'black', 'leather')), R.uniform(-0.2, 0.2), R.random() < 0.6); x += 0.27
                elif k == 1 and R.random() < 0.7: shoe(b, 'left', m, (x, -0.17, z), R.choice(('leather_tan', 'black', 'white', 'c_navy')), R.uniform(-0.2, 0.2)); x += 0.25
                elif k == 4 and R.random() < 0.5: handbag(b, 'left', m, (x, -0.16, z), R.choice(('leather_tan', 'black', 'leather')), R.uniform(-0.3, 0.3), 0.25); x += 0.37
                else: folded(b, 'left', m, x, -0.16, z, R.randint(3, 8), R.choice(CLOTHS)); x += 0.335
    with placed(b, (hw - 0.30, 2.9, 0), -math.pi / 2):
        rail(b, 'right', m, -1.7, 0.9, 0.0, 1.62, ('shirt', 'coat', 'dress', 'tee'), legs=False, metal='brass')
        for x in (-1.65, -0.4, 0.85): b.tube('right', [(x, 0.0, 1.62), (x, 0.29, 1.62)], 0.012, m['brass'])
        b.box('right', (-1.75, 0.95), (0.02, 0.29), (1.95, 1.98), m['oak'], bevel=0.003)
        for k, x in enumerate((-1.5, -1.05, -0.2, 0.3, 0.7)): (handbag(b, 'right', m, (x, 0.15, 1.98), R.choice(('leather_tan', 'black')), 0.1, 0.28) if k % 2 else folded(b, 'right', m, x, 0.15, 1.98, 5))
    picture(b, 'right', 'right', 5.2, 1.25, 0.62, 0.93, m['print1'], m, 'oak')

    # by the glass: two dressed busts, a low plinth with shoes, a plant
    y = d * NEAR
    dress_form(b, 'card0', m, -1.55, y, 'c_teal', 0.18, 0.25, 0.80)
    dress_form(b, 'card0', m, -0.80, y + 0.05, 'c_rust', 0.11, -0.3, 0.66)
    b.box('card0', (0.75, 1.75), (y - 0.25, y + 0.25), (0, 0.42), m['oak_up'], bevel=0.004)
    shoe(b, 'card0', m, (1.0, y - 0.05, 0.42), 'leather_tan', 0.5, True)
    handbag(b, 'card0', m, (1.42, y, 0.42), 'black', -0.2, 0.30)
    # the table, and a round rail beside it
    y = d * MID
    b.box('card1', (-1.35, 0.55), (y - 0.45, y + 0.45), (0.78, 0.82), m['oak'], bevel=0.005)
    for x in (-1.28, 0.48):
        for s in (-1, 1): b.box('card1', (x - 0.03, x + 0.03), (y + s * 0.39 - 0.03, y + s * 0.39 + 0.03), (0, 0.78), m['oak_up'], bevel=0.004)
    b.box('card1', (-1.28, 0.48), (y - 0.38, y + 0.38), (0.24, 0.27), m['oak'], bevel=0.003)
    for k in range(5): folded(b, 'card1', m, -1.13 + k * 0.36, y - 0.22, 0.82, R.randint(3, 7), CLOTHS[(k * 3) % 11]); folded(b, 'card1', m, -1.13 + k * 0.36, y + 0.15, 0.82, R.randint(2, 6), CLOTHS[(k * 5 + 2) % 11])
    for k in range(4): folded(b, 'card1', m, -1.0 + k * 0.42, y - 0.1, 0.27, R.randint(4, 8), 'c_denim')
    rail(b, 'card1', m, 0.80, 1.85, y, 1.42, ('dress', 'skirt', 'shirt'), metal='brass')
    # a long rail at the back, a chair to wait on
    y = d * FAR
    rail(b, 'card2', m, -1.9, 0.35, y, 1.55, ('coat', 'shirt', 'trousers', 'dress'))
    b.model('card2', 'GreenChair_01', (1.35, y, 0), turn=-0.3)


# ---- 20: a neighbourhood bar

def bar_front(b, g, m, x0, x1, y, h, wood, top, panels=6, rail_=True, deep=0.62):
    """A panelled counter, its overhanging top, a brass foot rail."""
    b.box(g, (x0, x1), (y, y + deep), (0, h - 0.05), m[wood], bevel=0.004)
    b.box(g, (x0, x1), (y - 0.02, y), (0, 0.16), m[wood], bevel=0.006)
    b.box(g, (x0, x1), (y - 0.03, y), (h - 0.16, h - 0.05), m[wood], bevel=0.012)
    w = (x1 - x0) / panels
    for k in range(panels):
        for q in ((x0 + k * w, x0 + k * w + 0.07), (x0 + (k + 1) * w - 0.07, x0 + (k + 1) * w)):
            b.box(g, q, (y - 0.018, y), (0.16, h - 0.16), m[wood], bevel=0.004)
        b.box(g, (x0 + k * w + 0.12, x0 + (k + 1) * w - 0.12), (y - 0.014, y), (0.24, h - 0.24), m[wood], bevel=0.012)
    b.box(g, (x0 - 0.05, x1 + 0.05), (y - 0.20, y + deep + 0.04), (h - 0.05, h), m[top], bevel=0.016)
    if rail_:
        b.tube(g, [(x0, y - 0.17, 0.19), (x1, y - 0.17, 0.19)], 0.022, m['brass'])
        for k in range(panels + 1):
            b.tube(g, [(x0 + 0.03 + k * (x1 - x0 - 0.06) / panels, y - 0.17, 0.19), (x0 + 0.03 + k * (x1 - x0 - 0.06) / panels, y - 0.02, 0.14)], 0.011, m['brass'])


def stool(b, g, m, x, y, seat='leather_tan', h=0.76, frame='black'):
    def make():
        b.lathe(g, (0, 0, h - 0.07), [(0, 0), (0.165, 0), (0.18, 0.02), (0.18, 0.05), (0.16, 0.07), (0, 0.075)], m[seat], sides=36)
        for k in range(4):
            a = math.pi / 4 + k * math.pi / 2
            b.tube(g, [(0.10 * math.cos(a), 0.10 * math.sin(a), h - 0.07), (0.21 * math.cos(a), 0.21 * math.sin(a), 0.0)], 0.013, m[frame])
        b.tube(g, [(0.175 * math.cos(math.tau * k / 16), 0.175 * math.sin(math.tau * k / 16), 0.24) for k in range(17)], 0.010, m[frame])
    stock(b, g, ('stool', seat, h, frame), make, (x, y, 0), b.rng.uniform(0, 1.5))


def beer_taps(b, g, m, x, y, z, n=6):
    """A tap column across the bar: the tower's arch, the taps, their turned handles."""
    w = 0.11 * n
    for s in (-1, 1): b.tube(g, [(x + s * w / 2, y, z), (x + s * w / 2, y, z + 0.34)], 0.032, m['brass'])
    b.tube(g, [(x - w / 2 - 0.03, y, z + 0.34), (x + w / 2 + 0.03, y, z + 0.34)], 0.042, m['brass'])
    for k in range(n):
        q = x - w / 2 + (k + 0.5) * w / n
        b.tube(g, [(q, y - 0.03, z + 0.34), (q, y - 0.10, z + 0.335), (q, y - 0.115, z + 0.27)], 0.010, m['chrome'])
        b.lathe(g, (q, y - 0.075, z + 0.36), [(0.008, 0), (0.012, 0.03), (0.020, 0.09), (0.018, 0.15), (0, 0.17)], m[('black', 'red', 'oak', 'china_blue', 'white', 'c_olive')[k % 6]], sides=16)


def bar_room(b):
    """An old corner bar: a mahogany back bar with mirrors and lit bottles, stools, a pressed tin ceiling."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['wall_ochre'], m['pane'])
    walls(b, m['wall_ochre'], m['brick'], m['wall_ochre'])
    floor(b, m['plank_floor'])
    tin_ceiling(b, m, 'tin')
    for x, y in ((-1.5, 1.2), (1.5, 1.2), (0, 3.4), (-1.5, 5.4), (1.5, 5.4)): sprinkler(b, x, y, m)
    # wainscot, a picture rail, many small frames
    for g, wall_, long, at in (('right', 'right', d, hw), ('left', 'left', d, -hw)):
        s = 1 if g == 'right' else -1
        b.box(g, tuple(sorted((at, at - s * 0.03))), (0, d), (0, 1.15), m['mahogany'], bevel=0.003)
        for k in range(9): b.box(g, tuple(sorted((at - s * 0.03, at - s * 0.045))), (0.10 + k * 0.74, 0.70 + k * 0.74), (0.22, 1.0), m['mahogany'], bevel=0.012)
        b.box(g, tuple(sorted((at, at - s * 0.06))), (0, d), (1.15, 1.20), m['mahogany'], bevel=0.008)
        b.box(g, tuple(sorted((at, at - s * 0.035))), (0, d), (2.95, 3.03), m['mahogany'], bevel=0.008)
        u = 0.5
        while u < 4.4:
            w = R.choice((0.24, 0.30, 0.42)); h = w * 1.5 if R.random() < 0.6 else w * 0.8
            picture(b, g, wall_, u + w / 2, 1.5 + R.uniform(0, 0.25), w, min(h, 0.6), m[f'print{R.randrange(6)}'], m, R.choice(('black', 'mahogany', 'brass')))
            if R.random() < 0.6: picture(b, g, wall_, u + w / 2, 2.25 + R.uniform(0, 0.1), w * 0.9, 0.34, m[f'print{R.randrange(6)}'], m, R.choice(('black', 'brass')))
            u += w + R.uniform(0.08, 0.2)
        for y in (1.15, 3.55): b.model(g, 'industrial_wall_sconce', (at - s * 0.12, y, 2.05), turn=-s * math.pi / 2); globe_light(b, (at - s * 0.24, y, 2.1), 420, 0.05)

    # the back bar
    b.box('back', (-2.45, 2.45), (d - 0.50, d), (0, 0.96), m['mahogany'], bevel=0.004)
    for k in range(7): b.box('back', (-2.42 + k * 0.70, -1.80 + k * 0.70), (d - 0.515, d - 0.50), (0.12, 0.88), m['mahogany'], bevel=0.010); b.lathe('back', (-1.86 + k * 0.70, d - 0.525, 0.55), [(0, 0), (0.012, 0.004), (0.012, 0.016), (0, 0.02)], m['brass'], sides=12)
    b.box('back', (-2.5, 2.5), (d - 0.55, d), (0.96, 1.0), m['mahogany_flat'], bevel=0.008)
    b.box('back', (-2.45, 2.45), (d - 0.06, d - 0.02), (1.0, 3.0), m['mirror'], bevel=0.001)
    for k in range(4):  # columns that part the mirror in three
        x = (-2.38, -0.85, 0.85, 2.38)[k]
        b.lathe('back', (x, d - 0.20, 1.0), [(0.075, 0), (0.075, 0.05), (0.055, 0.08), (0.060, 0.4), (0.048, 1.55), (0.06, 1.60), (0.078, 1.66), (0.078, 1.72), (0, 1.72)], m['mahogany'], sides=28)
        b.box('back', (x - 0.09, x + 0.09), (d - 0.30, d - 0.02), (2.72, 3.0), m['mahogany'], bevel=0.008)
    b.box('back', (-2.55, 2.55), (d - 0.36, d), (3.0, 3.10), m['mahogany_flat'], bevel=0.02)
    b.box('back', (-2.48, 2.48), (d - 0.28, d), (2.86, 3.0), m['mahogany_flat'], bevel=0.01)
    b.box('back', (-1.2, 1.2), (d - 0.20, d), (3.10, 3.42), m['mahogany_flat'], bevel=0.02)
    for x0, x1 in ((-2.28, -0.95), (-0.75, 0.75), (0.95, 2.28)):
        for z in (1.38, 1.80, 2.22):
            b.box('back', (x0, x1), (d - 0.30, d - 0.07), (z, z + 0.022), m['mahogany_flat'], bevel=0.003)
            b.box('back', (x0, x1), (d - 0.31, d - 0.295), (z - 0.012, z + 0.006), m['strip'], bevel=0.002)
            bottles(b, 'back', m, x0, x1, d - 0.19, z + 0.022, SPIRITS, (0.088, 0.105), 0.94)
        panel_light(b, ((x0 + x1) / 2, d - 0.29, 2.60), x1 - x0, 0.03, 700)
        bottles(b, 'back', m, x0, x1, d - 0.26, 1.0, SPIRITS + WINES, (0.09, 0.13), 0.7)
    b.box('back', (-0.95, 0.95), (d - 0.23, d - 0.205), (3.13, 3.39), m['mahogany_flat'], bevel=0.004, front=m['black'])
    # the bar with its taps, glasses, stools
    y = d * FAR
    bar_front(b, 'card2', m, -2.3, 2.3, y, 1.08, 'mahogany', 'mahogany_flat', 7)
    beer_taps(b, 'card2', m, -0.55, y + 0.35, 1.08)
    for k in range(14): tumbler(b, 'card2', m, (0.55 + 0.09 * (k % 7), y + 0.40 + 0.09 * (k // 7), 1.08))
    b.box('card2', (1.45, 1.75), (y + 0.25, y + 0.45), (1.08, 1.12), m['black'], bevel=0.006)
    for x in (1.5, 1.6, 1.7): b.model('card2', 'food_lime_01', (x, y + 0.34, 1.12), turn=x * 7)
    till(b, 'card2', m, 1.98, y + 0.4, 1.08, math.pi)
    for x in (-1.85, -1.35, 0.25): tumbler(b, 'card2', m, (x, y + 0.02, 1.08)); b.box('card2', (x - 0.05, x + 0.05), (y - 0.03, y + 0.07), (1.08, 1.083), m['paper'], bevel=0)
    for k in range(6): stool(b, 'card2', m, -2.0 + k * 0.80 + R.uniform(-0.06, 0.06), y - 0.48)
    for x in (-1.6, 0.0, 1.6): globe(b, 'card2', x, y + 0.1, 2.42, m, 700, 0.10)
    # two high tables, a booth's back, lamps over them
    y = d * MID
    for x in (-1.55, 1.45):
        b.lathe('card1', (x, y, 0), [(0, 0), (0.24, 0), (0.24, 0.02), (0.05, 0.05), (0.035, 0.12), (0.035, 0.98), (0.16, 1.01), (0, 1.01)], m['black'], sides=40)
        b.lathe('card1', (x, y, 1.01), [(0, 0), (0.31, 0), (0.33, 0.012), (0.33, 0.03), (0.32, 0.04), (0, 0.04)], m['mahogany_flat'], sides=56)
        for a in (0.4, 2.3, 4.2): stool(b, 'card1', m, x + 0.52 * math.cos(a), y + 0.4 * math.sin(a))
        tumbler(b, 'card1', m, (x - 0.12, y - 0.05, 1.05)); tumbler(b, 'card1', m, (x + 0.14, y + 0.04, 1.05))
        b.lathe('card1', (x, y, 1.05), [(0, 0), (0.035, 0), (0.04, 0.06), (0.03, 0.075)], m['g_red'], sides=20)
        cone_pendant(b, 'card1', x, y, 2.25, m, 750, 0.17, 'c_olive', 'white')
    # a ledge along the glass, stools under it
    y = d * NEAR
    b.box('card0', (-1.9, 1.9), (y - 0.15, y + 0.15), (1.02, 1.06), m['mahogany_flat'], bevel=0.008)
    for x in (-1.75, 0.0, 1.75): b.tube('card0', [(x, y + 0.1, 0), (x, y + 0.1, 1.02)], 0.018, m['black'])
    for x in (-1.4, -0.65, 0.7, 1.45): stool(b, 'card0', m, x, y + 0.25)
    tumbler(b, 'card0', m, (-0.9, y, 1.06)); tumbler(b, 'card0', m, (0.6, y + 0.02, 1.06))
    globe(b, 'card0', -1.25, y, 2.75, m, 500, 0.09); globe(b, 'card0', 1.25, y, 2.75, m, 500, 0.09)
    lux(b, 'bar', 1.05)


# ---- 21: a bakery with a deli counter

def plain_grid(b, m, y0=0.02):
    """A tile ceiling right up to the shop's glass."""
    b.wall('ceil', [(-b.rw / 2, 0, b.rh), (-b.rw / 2, y0, b.rh), (b.rw / 2, y0, b.rh), (b.rw / 2, 0, b.rh)], m['board'])
    return Grid(b, m, y0)


def bakery(b):
    """Loaves on racks behind the counter, cakes and cold meats in the chilled cases, the prices in chalk."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['wall_ochre'], m['pane'])
    walls(b, m['wall_white'], m['wall_white'], m['wall_ochre'], m['rubber'])
    floor(b, m['terrazzo'])
    grid = plain_grid(b, m)
    for i in (-3, 1):
        for j in (1, 5, 9): troffer(b, grid, i, j, m, False, 'panel', 4000)
    diffuser(b, *grid.take(0, 3), m)
    grille(b, *grid.take(-2, 7), m)
    grid.lay(weights=(50, 26, 18, 6))
    ceiling_things(b, grid, m, [(-1, 1), (2, 4), (-2, 6), (2, 8)], [((0, 6), 0.055)])

    # back: white tiles, the bread racks, the board of prices, a pass to the ovens
    b.box('back', (-hw, hw), (d - 0.012, d), (0, 2.5), m['tiles'], bevel=0)
    b.box('back', (-2.55, 1.45), (d - 0.62, d - 0.012), (0, 0.88), m['oak_up'], bevel=0.004)
    b.box('back', (-2.58, 1.48), (d - 0.65, d - 0.012), (0.88, 0.92), m['steel'], bevel=0.004)
    kinds = ('loaf', 'round', 'rye', 'tin')
    for k, z in enumerate((1.18, 1.55, 1.92)):
        rest(b.box('back', (-2.0, 2.0), (-0.21, 0.21), (-0.012, 0.012), m['oak'], bevel=0.003), (-0.55, d - 0.24, z), 0, 0.22)
        b.box('back', (-2.55, 1.45), (d - 0.47, d - 0.455), (z - 0.06, z - 0.02), m['oak'], bevel=0.003)
        x = -2.42
        while x < 1.35:
            kind = R.choice(kinds)
            for _ in range(R.randint(2, 4)):
                if x > 1.35: break
                turn = math.pi / 2 + R.uniform(-0.15, 0.15) if kind != 'round' else R.uniform(0, 3)
                bread(b, 'back', m, kind, (x, d - 0.27, z + 0.012), turn)
                x += {'loaf': 0.145, 'round': 0.255, 'rye': 0.145, 'tin': 0.125}[kind]
            x += 0.05
    for x in (-2.55, -1.22, 0.12, 1.45): b.box('back', (x - 0.015, x + 0.015), (d - 0.46, d - 0.012), (0.92, 2.15), m['black'], bevel=0.003)
    basket(b, 'back', m, -2.15, d - 0.33, 0.92, 0.5, 0.40, 0.2)
    for k in range(5): bread(b, 'back', m, 'baguette', (-2.15 + R.uniform(-0.12, 0.12), d - 0.33 + 0.04 * (k - 2), 1.12 + 0.03 * (k % 2)), R.uniform(-0.2, 0.2))
    b.model('back', 'CashRegister_01', (0.2, d - 0.34, 0.92), turn=0.1, scale=0.85)
    for k in range(3): c.jar(b, 'back', (-1.2 + 0.16 * k, d - 0.30, 0.92), 0.06, 0.2, m[('pickle', 'tomato', 'cheese')[k]], m)
    b.box('back', (-1.55, 1.05), (d - 0.05, d - 0.012), (2.36, 3.34), m['oak'], bevel=0.005, front=m['chalk_deli'])
    door(b, 'back', 2.02, d - 0.012, m, 'steel', 'steel', light=True, plate=False)
    exit_sign(b, 'back', 2.02, d - 0.012, 2.36, m)
    # hams and sausages on a rail before it
    b.tube('back', [(-2.6, d - 0.55, 2.30), (-1.62, d - 0.55, 2.30)], 0.012, m['steel'])
    for k in range(9):
        x = -2.52 + k * 0.105
        if k in (2, 6): b.lathe('back', (x, d - 0.55, 1.62), [(0, 0), (0.05, 0.02), (0.085, 0.12), (0.095, 0.25), (0.06, 0.42), (0.022, 0.54), (0.015, 0.60), (0, 0.61)], m['ham'], sides=24, smooth=60)
        else: b.lathe('back', (x, d - 0.55, 1.82), [(0, 0), (0.022, 0.01), (0.031, 0.06), (0.029, 0.36), (0.012, 0.40), (0, 0.41)], m['salami' if k % 2 else 'wax'], sides=16, smooth=60)
        b.tube('back', [(x, d - 0.55, 2.21), (x, d - 0.55, 2.31)], 0.002, m['paper'])
    # left: a cold cabinet of drinks; right: shelves of jars, tins, oil
    with placed(b, (-hw, 2.7, 0), math.pi / 2):
        b.box('left', (-0.62, 0.62), (-0.10, 0), (0, 2.1), m['steel_grey'], bevel=0.006)
        b.box('left', (-0.56, 0.56), (-0.105, -0.095), (0.24, 1.94), m['white'], bevel=0.001)
        for q in (-0.57, 0.57): b.box('left', tuple(sorted((q, q - math.copysign(0.02, q)))), (-0.125, -0.10), (0.24, 1.94), m['cooler'], bevel=0.002)
        for z in (0.26, 0.60, 0.94, 1.28, 1.62):
            b.box('left', (-0.55, 0.55), (-0.16, -0.10), (z, z + 0.012), m['steel'], bevel=0.001)
            bottles(b, 'left', m, -0.53, 0.53, -0.13, z + 0.012, [('beer', g, l) for g, l in (('g_brown', 0), ('g_green', 1), ('g_clear', 3), ('g_red', 6), ('g_straw', 5), ('g_blue', 7))], (0.068, 0.074), 0.96)
        b.box('left', (-0.02, 0.02), (-0.20, -0.17), (0.2, 1.98), m['black'], bevel=0.004)
        for s in (-1, 1): b.box('left', tuple(sorted((s * 0.03, s * 0.58))), (-0.185, -0.18), (0.24, 1.94), m['glass'], bevel=0); b.tube('left', [(s * 0.07, -0.22, 0.95), (s * 0.07, -0.22, 1.35)], 0.010, m['chrome'])
        panel_light(b, (-hw + 0.25, 2.7, 1.96), 0.1, 1.1, 900)
    with placed(b, (hw, 2.6, 0), -math.pi / 2):
        zs, clear = shelf_case(b, 'right', 2.6, 2.25, 0.30, 5, m, 'oak')
        for k, z in enumerate(zs):
            x = -1.2
            while x < 1.15:
                what = R.choice(('jar', 'jar', 'tin', 'oil', 'box'))
                for _ in range(R.randint(2, 5)):
                    if x > 1.15: break
                    if what == 'jar': stock(b, 'right', ('jar', k % 3), lambda: c.jar(b, 'right', (0, 0, 0), 0.045, 0.13, m[('pickle', 'tomato', 'cheese')[k % 3]], m), (x, -0.15, z)); x += 0.105
                    elif what == 'tin': b.model('right', 'long_life_food', (x, -0.15, z), only=R.choice(('tomatoes', 'beans'))); x += 0.09
                    elif what == 'oil': bottle(b, 'right', m, 'claret', (x, -0.15, z), R.choice(('g_straw', 'g_green')), R.randrange(6), R.uniform(-0.3, 0.3)); x += 0.09
                    else: b.box('right', (x - 0.05, x + 0.05), (-0.18, -0.12), (z, z + R.uniform(0.17, 0.23)), m[R.choice(('kraft', 'china_blue', 'c_rust', 'cheese_pale'))], bevel=0.003); x += 0.115
                x += 0.03
    picture(b, 'right', 'right', 4.9, 1.4, 0.7, 1.05, m['print5'], m, 'oak')

    # the counter: cakes on one side, cheese and cold meat on the other
    y = d * FAR

    def cakes(level, x0, x1, y, z):
        row, x = (('slice', 'tart', 'eclair', 'donut'), ('croissant', 'muffin', 'bun'), ('cookie', 'donut', 'tart'))[level], x0
        for k, w in enumerate((0.40,) * int((x1 - x0) / 0.42)): tray_of(b, 'card2', m, x0 + 0.21 + k * 0.42, y, z, 0.39, 0.34, row[k % len(row)])

    def cold(level, x0, x1, y, z):
        x = x0 + 0.1
        while x < x1 - 0.1:
            k = R.choice(('ham', 'ham', 'wheel', 'wedge', 'bowl', 'salami')) if level < 2 else R.choice(('wheel', 'wedge', 'wedge'))
            if k == 'ham': cushion(b, 'card2', (0.17, 0.30, 0.13), (x + 0.03, y, z + 0.065), m[R.choice(('ham', 'ham', 'crust'))], 0.5); x += 0.22
            elif k == 'salami':
                for q in range(4): b.tube('card2', [(x - 0.03 + 0.05 * q, y - 0.15, z + 0.03), (x - 0.03 + 0.05 * q, y + 0.15, z + 0.03)], 0.028, m['salami'])
                x += 0.23
            elif k == 'wheel': b.lathe('card2', (x + 0.04, y, z), [(0, 0), (0.12, 0), (0.125, 0.02), (0.125, 0.07), (0.12, 0.09), (0, 0.09)], m[R.choice(('wax', 'rind', 'cheese'))], sides=40); x += 0.29
            elif k == 'wedge':
                for q in range(R.randint(1, 3)): cushion(b, 'card2', (0.12, 0.20, 0.08), (x, y, z + 0.04 + q * 0.081), m[R.choice(('cheese', 'cheese_pale'))], 0.05, R.uniform(-0.2, 0.2), cuts=2)
                x += 0.15
            else: b.lathe('card2', (x + 0.03, y, z), [(0, 0.004), (0.07, 0), (0.11, 0.075), (0.105, 0.075), (0, 0.06)], m['steel'], sides=32); cushion(b, 'card2', (0.20, 0.20, 0.05), (x + 0.03, y, z + 0.07), m[R.choice(('leaf', 'pickle', 'tomato', 'cheese_pale'))], 0.9); x += 0.26
        for q in range(int((x1 - x0) / 0.24)): b.box('card2', (x0 + 0.1 + q * 0.24, x0 + 0.17 + q * 0.24), (y - 0.235, y - 0.23), (z + 0.004, z + 0.05), m['paper'], bevel=0)
    glazed_case(b, 'card2', m, -2.45, -0.55, y, 3, cakes, 'tiles')
    glazed_case(b, 'card2', m, 0.55, 2.45, y, 3, cold, 'tiles')
    b.box('card2', (-0.53, 0.53), (y - 0.36, y + 0.38), (0, 0.90), m['oak_up'], bevel=0.004)
    b.box('card2', (-0.55, 0.55), (y - 0.40, y + 0.40), (0.90, 0.94), m['marble'], bevel=0.004)
    till(b, 'card2', m, -0.22, y + 0.12, 0.94, math.pi)
    for k in range(2):
        q = (0.18 + k * 0.24, y - 0.1 + 0.2 * k, 0.94)
        b.lathe('card2', q, [(0, 0), (0.07, 0), (0.012, 0.03), (0.012, 0.09), (0.12, 0.10), (0.12, 0.112), (0, 0.112)], m['china'], sides=40)
        for n in range(7): stock(b, 'card2', ('pastry', 'cookie'), lambda: cushion(b, 'card2', (0.078, 0.078, 0.02), (0, 0, 0.01), m['crust'], 0.8, cuts=4), (q[0] + R.uniform(-0.05, 0.05), q[1] + R.uniform(-0.05, 0.05), q[2] + 0.112 + 0.02 * (n // 3)))
        b.lathe('card2', (q[0], q[1], q[2] + 0.114), [(0.112, 0), (0.112, 0.06), (0.09, 0.115), (0.05, 0.14), (0, 0.147), ], m['glass'], sides=40)
        b.lathe('card2', (q[0], q[1], q[2] + 0.26), [(0, 0), (0.012, 0.004), (0.014, 0.016), (0, 0.026)], m['glass'], sides=16)
    for x, n in ((-2.2, 9), (-2.06, 12), (-1.92, 7)):
        for k in range(n): stock(b, 'card2', 'cup', lambda: b.lathe('card2', (0, 0, 0), [(0, 0), (0.030, 0), (0.041, 0.10), (0.043, 0.103)], m['white'], sides=20), (x, y + 0.18, 1.315 + 0.012 * k))
    b.box('card2', (1.1, 1.5), (y + 0.02, y + 0.32), (1.315, 1.36), m['steel'], bevel=0.006)
    b.box('card2', (1.12, 1.2), (y + 0.05, y + 0.30), (1.36, 1.62), m['steel'], bevel=0.012)
    b.lathe('card2', (1.33, y + 0.17, 1.40), [(0, 0), (0.13, 0.0), (0.13, 0.006), (0, 0.006)], m['chrome'], sides=40)
    basket(b, 'card2', m, 2.05, y + 0.15, 1.315, 0.42, 0.28, 0.12)
    for k in range(6): bread(b, 'card2', m, 'round' if k > 3 else 'tin', (1.95 + 0.09 * (k % 3), y + 0.15, 1.40 + 0.05 * (k // 3)), k)
    for x in (-1.95, 1.4): cone_pendant(b, 'card2', x, y - 0.1, 2.42, m, 900, 0.16, 'black')
    # a bread table and two small tables; bread in the window
    y = d * MID
    b.box('card1', (-1.55, 0.05), (y - 0.38, y + 0.38), (0.72, 0.76), m['oak'], bevel=0.006)
    for x in (-1.48, -0.02):
        for q in (-1, 1): b.box('card1', (x - 0.035, x + 0.035), (y + q * 0.33 - 0.035, y + q * 0.33 + 0.035), (0, 0.72), m['oak_up'], bevel=0.004)
    b.box('card1', (-1.45, -0.05), (y - 0.02, y + 0.34), (0.76, 0.98), m['oak'], bevel=0.004)
    for k, (x, z, q) in enumerate(((-1.2, 0.76, -0.2), (-0.72, 0.76, -0.2), (-0.25, 0.76, -0.2), (-1.1, 0.98, 0.16), (-0.42, 0.98, 0.16))):
        basket(b, 'card1', m, x, y + q, z, 0.44, 0.32, 0.12)
        for n in range(7): bread(b, 'card1', m, ('round', 'loaf', 'rye', 'tin', 'loaf')[k], (x + (n % 3 - 1) * 0.11, y + q + 0.05 * (n % 2), z + 0.06 + 0.06 * (n // 3)), R.uniform(0, 3))
    c.bistro_table(b, 'card1', 1.35, y, {'marble_top': m['marble'], 'black': m['black']})
    for a in (0.3, 2.9): stool(b, 'card1', m, 1.35 + 0.56 * math.cos(a), y + 0.2 * math.sin(a), 'oak', 0.46)
    c.mug(b, 'card1', (1.28, y - 0.08, 0.74), m['china']); c.saucer(b, 'card1', (1.48, y + 0.05, 0.74), m['china'], 0.085)
    b.model('card1', 'croissant', (1.48, y + 0.05, 0.752), turn=0.5)
    y = d * NEAR
    b.box('card0', (-2.2, -0.7), (y - 0.26, y + 0.26), (0.0, 0.52), m['oak_up'], bevel=0.005)
    basket(b, 'card0', m, -1.85, y, 0.52, 0.42, 0.36, 0.42)
    for k in range(11): stock(b, 'card0', 'standing baguette', lambda: cushion(b, 'card0', (0.062, 0.062, 0.62), (0, 0, 0.31), m['crust'], 0.5, cuts=8), (-1.85 + 0.075 * (k % 4 - 1.5), y - 0.07 + 0.07 * (k // 4), 0.60), k, 1.0, 0.10 * (k % 3 - 1))
    basket(b, 'card0', m, -1.15, y, 0.52, 0.56, 0.40, 0.14)
    for n in range(9): bread(b, 'card0', m, 'round' if n < 5 else 'loaf', (-1.15 + (n % 3 - 1) * 0.15, y + 0.06 * (n % 2), 0.59 + 0.08 * (n // 3)), n)
    with placed(b, (1.75, y, 0), 0.2):  # a board that stands folded
        for s in (-1, 1):
            rest(b.box('card0', (-0.33, 0.33), (-0.012, 0.012), (-0.56, 0.56), m['oak_up'], bevel=0.004, front=m['chalk_window'] if s < 0 else None), (0, s * 0.125, 0.55), 0, s * 0.21)
    lux(b, 'bakery', 0.9)


# ---- 22: a bookshop

COVERS = '../polyhaven/decorative_book_set_01/'
NAMED = ('hardcover_29', 'hardcover_34', 'hardcover_54', 'hardcover_65', 'hardcover_68')  # real names or products on them


def covers(b):
    """The library's printed covers (CC0, made-up titles), each back, spine and front in one picture: (front, spine)."""
    if not hasattr(b, 'covers'):
        d = os.path.join(c.CC0, 'polyhaven', 'decorative_book_set_01')
        files = [f for f in sorted(os.listdir(d)) if f.startswith(('book_hardcover', 'book_softcover')) and f.endswith('.jpg') and not any(n in f for n in NAMED)]
        b.covers = [(c.printed(f'cover {k}', COVERS + f, (0.575, 0.045, 0.955, 0.955), 0.4), c.printed(f'spine {k}', COVERS + f, (0.485, 0.045, 0.535, 0.955), 0.45)) for k, f in enumerate(files[::2])]
    return b.covers


def shop_books(b, g, m, x0, x1, y, z, clear, face=0.10):
    """A shelf as a bookshop keeps it: tight spines, now and then a title turned to its front."""
    R, x, cs = b.rng, x0, covers(b)
    while x < x1 - 0.03:
        if R.random() < face and x < x1 - 0.18:
            for k in range(3): b.box(g, (x + 0.005, x + 0.155), (y + 0.02 * k, y + 0.02 * k + 0.016), (z, z + min(0.225, clear - 0.02)), m['paper'], bevel=0.001, front=R.choice(cs)[0] if k == 0 else None)
            x += 0.17
            continue
        t, h = R.choice((0.018, 0.022, 0.028, 0.035)), min(R.uniform(0.18, 0.25), clear - 0.02)
        b.box(g, (x, x + t), (y + R.uniform(0.0, 0.025), y + 0.17), (z, z + h), spine(b), bevel=0.001, front=R.choice(cs)[1] if R.random() < 0.55 else None)
        x += t + 0.0008


def pile(b, g, m, x, y, z, n, turn=0.0):
    """Copies of one title lying in a pile, the cover up."""
    front, back = b.rng.choice(covers(b))
    for k in range(n):
        t = 0.024
        o = b.box(g, (-0.075, 0.075), (-t / 2, t / 2), (-0.112, 0.112), m['paper'], bevel=0.001, front=front)
        rest(o, (x + b.rng.uniform(-0.004, 0.004), y, z + t * (k + 0.5)), turn + b.rng.uniform(-0.05, 0.05), -math.pi / 2)
        b.box(g, (x - 0.076, x + 0.076), (y - 0.1125, y - 0.1115), (z + t * k + 0.001, z + t * (k + 1) - 0.001), spine(b), bevel=0)


def spinner(b, g, m, x, y):
    """A turning rack of paperbacks, 1.75 m."""
    b.lathe(g, (x, y, 0), [(0, 0), (0.26, 0), (0.26, 0.012), (0.03, 0.03), (0.016, 0.05), (0.016, 1.72), (0.03, 1.74), (0, 1.76)], m['black'], sides=36)
    cs = covers(b)
    for k in range(4):
        with placed(b, (x, y, 0), 0.35 + k * math.pi / 2):
            for j in range(6):
                z = 0.28 + 0.24 * j
                b.box(g, (-0.135, 0.135), (-0.185, -0.130), (z - 0.006, z), m['black'], bevel=0)
                b.box(g, (-0.135, 0.135), (-0.187, -0.184), (z, z + 0.03), m['black'], bevel=0)
                for q in (-0.066, 0.066):
                    if b.rng.random() < 0.92: b.box(g, (q - 0.057, q + 0.057), (-0.180, -0.180 + b.rng.uniform(0.012, 0.045)), (z, z + 0.178), m['paper'], bevel=0.001, front=b.rng.choice(cs)[0])


def bookshop(b):
    """Cases to the ceiling on three walls, tables of new books, a lamp and a chair by the free-standing case."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['wall_green'], m['pane'])
    walls(b, m['wall_green'], m['wall_green'], m['wall_green'], m['oak_up'])
    floor(b, m['plank_floor'])
    b.wall('ceil', [(-hw, 0, rh), (-hw, d, rh), (hw, d, rh), (hw, 0, rh)], m['board'])
    for k in range(5):  # beams across, painted with it
        y = 0.75 + k * 1.35
        b.box('ceil', (-hw, hw), (y - 0.08, y + 0.08), (rh - 0.16, rh), m['white'], bevel=0.006)
    for x, y in ((-1.4, 1.45), (1.4, 1.45), (-1.4, 4.1), (1.4, 4.1)): sprinkler(b, x, y, m)
    track(b, -2.2, 2.2, 2.05, m, ((-hw, 1.6, 1.5), (-0.6, d * MID, 0.8), (0.7, d * MID, 0.8), (hw, 1.6, 1.5)), 1900, 50, rh - 0.17)
    track(b, -2.2, 2.2, 4.75, m, ((-hw, 4.2, 1.5), (-1.3, d, 1.5), (1.3, d, 1.5), (hw, 4.2, 1.5)), 1900, 50, rh - 0.17)
    panel_light(b, (0, d / 2, rh - 0.02), 3.5, 5.0, 1800)

    # the walls of books, and signs over them that say nothing readable from the street
    for g, at, turn, w in (('back', (0.15, d, 0), 0.0, 4.6), ('left', (-hw, 3.1, 0), math.pi / 2, 5.6), ('right', (hw, 3.1, 0), -math.pi / 2, 5.6)):
        with placed(b, at, turn):
            n = round(w / 0.92)
            for k in range(n):
                x = -w / 2 + (k + 0.5) * w / n
                with placed(b, (x, 0, 0)):
                    zs, clear = shelf_case(b, g, w / n - 0.004, 2.62, 0.29, 8, m, 'oak_up')
                    for z in zs: shop_books(b, g, m, -w / n / 2 + 0.026, w / n / 2 - 0.026, -0.25, z, clear, 0.13)
            b.box(g, (-w / 2 - 0.03, w / 2 + 0.03), (-0.33, 0), (2.62, 2.70), m['oak'], bevel=0.012)
            x = -w / 2 + 0.2
            while x < w / 2 - 0.3:
                k = R.choice(('books', 'pile', 'gap', 'globe', 'plant'))
                if k == 'books': shop_books(b, g, m, x, x + 0.6, -0.26, 2.70, 0.3, 0.0); x += 0.62
                elif k == 'pile': books_flat(b, g, x + 0.1, -0.16, 2.70, R.randint(3, 6)); x += 0.3
                elif k == 'plant': b.model(g, 'fern_02', (x + 0.15, -0.16, 2.70), scale=0.35, only='_a'); x += 0.4
                elif k == 'globe': b.lathe(g, (x + 0.12, -0.16, 2.70), [(0, 0), (0.07, 0), (0.015, 0.03), (0.015, 0.05), (0.07, 0.08), (0.11, 0.15), (0.11, 0.18), (0.07, 0.25), (0, 0.27)], m['china_blue'], sides=28, smooth=60); x += 0.35
                else: x += 0.3
    b.tube('left', [(-hw + 0.35, 0.4, 2.45), (-hw + 0.35, 5.8, 2.45)], 0.013, m['brass'])  # a ladder on its rail
    for q in (4.35, 4.75): b.tube('left', [(-hw + 0.38, q, 2.50), (-hw + 0.80, q, 0.02)], 0.018, m['oak'])
    for k in range(8): b.box('left', (-hw + 0.42 + 0.048 * k, -hw + 0.50 + 0.048 * k), (4.35, 4.75), (2.18 - 0.28 * k, 2.20 - 0.28 * k), m['oak'], bevel=0.002)

    # the window: a sloped stand of covers
    y = d * NEAR
    b.box('card0', (-1.9, 0.6), (y - 0.20, y + 0.30), (0, 0.50), m['oak_up'], bevel=0.004)
    for row in range(2):
        for k in range(11):
            o = b.box('card0', (-0.080, 0.080), (-0.012, 0.012), (-0.118, 0.118), m['paper'], bevel=0.001, front=covers(b)[(k * 3 + row * 7) % len(covers(b))][0])
            rest(o, (-1.76 + k * 0.226, y - 0.08 + 0.22 * row, 0.63 + 0.27 * row), R.uniform(-0.08, 0.08), -0.22)
        b.box('card0', (-1.88, 0.58), (y - 0.17 + 0.22 * row, y + 0.30), (0.50 + 0.26 * row - 0.02 * (row == 0), 0.51 + 0.26 * row), m['oak'], bevel=0.002)
    b.box('card0', (-1.88, 0.58), (y + 0.08, y + 0.30), (0.50, 0.76), m['oak_up'], bevel=0.003)
    spinner(b, 'card0', m, 1.70, y)
    globe(b, 'card0', -0.65, y, 2.72, m, 650, 0.13)
    # the tables
    y = d * MID
    for x0, x1 in ((-1.62, -0.12), (0.32, 1.72)):
        b.box('card1', (x0, x1), (y - 0.45, y + 0.45), (0.74, 0.78), m['oak'], bevel=0.006)
        for x in (x0 + 0.06, x1 - 0.06):
            for q in (-1, 1): b.lathe('card1', (x, y + q * 0.38, 0), [(0, 0), (0.020, 0), (0.032, 0.10), (0.024, 0.18), (0.038, 0.45), (0.038, 0.74)], m['oak_up'], sides=20)
        b.box('card1', (x0 + 0.05, x1 - 0.05), (y - 0.42, y - 0.40), (0.64, 0.74), m['oak'], bevel=0.003)
        k = 0
        for x in np.arange(x0 + 0.12, x1 - 0.08, 0.185):
            for q in range(3): pile(b, 'card1', m, float(x), y - 0.30 + q * 0.27, 0.78, R.randint(2, 9) + (2 if q == 2 else 0))
        for x in (x0 + 0.3, x1 - 0.35):
            o = b.box('card1', (-0.085, 0.085), (-0.012, 0.012), (-0.12, 0.12), m['paper'], bevel=0.001, front=R.choice(covers(b))[0])
            rest(o, (x, y + 0.05, 1.16), R.uniform(-0.2, 0.2), -0.2)
    globe(b, 'card1', -0.87, y, 2.62, m, 900, 0.15); globe(b, 'card1', 1.02, y, 2.62, m, 900, 0.15)
    # a low case both sides can use, an armchair with a lamp
    y = d * FAR
    with placed(b, (-1.0, y + 0.15, 0)):
        zs, clear = shelf_case(b, 'card2', 1.9, 1.42, 0.30, 4, m, 'oak_up')
        for z in zs: shop_books(b, 'card2', m, -0.92, 0.92, -0.26, z, clear, 0.22)
        for x in (-0.7, -0.25, 0.2, 0.65):
            o = b.box('card2', (-0.085, 0.085), (-0.012, 0.012), (-0.12, 0.12), m['paper'], bevel=0.001, front=R.choice(covers(b))[0])
            rest(o, (x, -0.14, 1.55), R.uniform(-0.25, 0.25), -0.2)
    b.model('card2', 'GreenChair_01', (1.05, y, 0), turn=0.35)
    b.lathe('card2', (1.95, y + 0.1, 0), [(0, 0), (0.14, 0), (0.14, 0.015), (0.012, 0.03), (0.012, 1.48), (0, 1.48)], m['brass'], sides=36)
    b.lathe('card2', (1.95, y + 0.1, 1.40), [(0.21, 0), (0.13, 0.26)], m['shade'], sides=40)
    globe_light(b, (1.95, y + 0.1, 1.36), 750, 0.10)
    pile(b, 'card2', m, 1.55, y - 0.15, 0.0, 9, 0.4)
    lux(b, 'bookshop', 0.85)


# ---- 23: a wine bar

def barrel(b, g, m, x, y, top=True):
    f = lambda u, v: ((0.265 + 0.075 * math.sin(math.pi * v)) * math.cos(math.tau * u) + x, (0.265 + 0.075 * math.sin(math.pi * v)) * math.sin(math.tau * u) + y, 0.88 * v)
    skin(b, g, f, 40, 14, m['oak_up'], ring=True)
    for v in (0.05, 0.18, 0.34, 0.66, 0.82, 0.95):
        b.tube(g, [f(k / 28, v) for k in range(29)], 0.011, m['galv'])
    b.lathe(g, (x, y, 0.88), [(0, 0), (0.36, 0), (0.37, 0.012), (0.37, 0.035), (0.36, 0.045), (0, 0.045)] if top else [(0, 0), (0.26, 0)], m['mahogany_flat'], sides=56)


def wine_bar(b):
    """A narrow wine bar: bottles laid in a rack from floor to ceiling, a marble bar, barrels to stand at, low lamps."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['brick'], m['pane'])
    walls(b, m['wall_wine'], m['wall_wine'], m['brick'], m['mahogany'])
    floor(b, m['concrete'])
    # dark joists, boards over them, a round duct between
    b.wall('ceil', [(-hw, 0, rh), (-hw, d, rh), (hw, d, rh), (hw, 0, rh)], m['joist'])
    for k in range(14): b.box('ceil', (-hw, hw), (0.20 + k * 0.48, 0.25 + k * 0.48), (rh - 0.26, rh), m['joist'], bevel=0.003)
    for x, y in ((-1.6, 1.0), (1.6, 1.0), (-1.6, 4.0), (1.6, 4.0)): sprinkler(b, x, y, m, rh - 0.27)
    b.tube('ceil', [(-2.05, 0.0, rh - 0.42), (-2.05, d, rh - 0.42)], 0.15, m['galv'])
    for k in range(7): b.lathe('ceil', (-2.05, 0.5 + k, rh - 0.42), [(0.155, -0.02), (0.162, 0), (0.155, 0.02)], m['galv'], sides=36).rotation_euler = (math.pi / 2, 0, 0)

    # the rack: cells with lying bottles, two shelves of open ones, a light over
    b.box('back', (-2.5, 2.5), (d - 0.06, d), (0, 3.2), m['mahogany'], bevel=0.002)
    for k in range(27): b.box('back', (-2.5 + k * 0.1923 - 0.008, -2.5 + k * 0.1923 + 0.008), (d - 0.34, d - 0.05), (0.12, 3.12), m['mahogany'], bevel=0.002)
    for k in range(16): b.box('back', (-2.5, 2.5), (d - 0.34, d - 0.05), (0.12 + k * 0.20 - 0.007, 0.12 + k * 0.20 + 0.007), m['mahogany'], bevel=0.002)
    for i in range(26):
        for j in range(15):
            if 4 <= j <= 6 and 5 <= i <= 20 or R.random() < 0.07: continue
            for q in range(R.choice((1, 2, 3, 3))):
                kind, glass, label = R.choice(WINES)
                bottle(b, 'back', m, kind, (-2.5 + (i + 0.5) * 0.1923 + (0.046 if q == 1 else -0.046 if q == 0 else 0), d - 0.07, 0.12 + j * 0.20 + 0.052 + (0.070 if q == 2 else 0)), glass, label, R.uniform(-0.03, 0.03), math.pi / 2)
    b.box('back', (-1.55, 1.55), (d - 0.36, d - 0.05), (0.90, 1.54), m['dark'], bevel=0.002)
    b.box('back', (-1.55, 1.55), (d - 0.37, d - 0.05), (0.89, 0.93), m['marble'], bevel=0.003)
    b.box('back', (-1.52, 1.52), (d - 0.33, d - 0.31), (1.515, 1.535), m['strip'], bevel=0.002)
    bottles(b, 'back', m, -1.5, 1.5, d - 0.42, 0.93, WINES, (0.10, 0.14), 0.85)
    panel_light(b, (0, d - 0.36, 1.50), 3.0, 0.03, 900)
    for x in (-1.7, -0.55, 0.55, 1.7): spot_light(b, (x, d - 1.1, rh - 0.35), (x, d, 2.0), 700, 60)
    b.box('back', (-2.55, 2.55), (d - 0.38, d), (3.12, 3.22), m['mahogany_flat'], bevel=0.012)
    # left: the board, a ledge, lamps; right: brick, two shelves, crates' ends
    with placed(b, (-hw + 0.012, 3.0, 0), math.pi / 2):
        b.box('left', (-1.15, 1.15), (-0.018, 0.018), (1.45, 2.32), m['oak'], bevel=0.004, front=m['chalk_wine'])
        b.box('left', (-1.9, 1.9), (-0.26, 0.0), (1.04, 1.08), m['mahogany_flat'], bevel=0.005)
        for x in (-0.7, 0.7): spot_light(b, (-hw + 0.8, 3.0 + x, 3.0), (-hw, 3.0 + x, 1.9), 700, 70)
        for x in (-1.5, -0.2, 1.1): wine_glass(b, 'left', m, (x, -0.13, 1.08))
    with placed(b, (hw, 2.9, 0), -math.pi / 2):
        for z in (1.45, 1.90, 2.35):
            b.box('right', (-1.8, 1.8), (-0.24, 0), (z, z + 0.035), m['oak'], bevel=0.003)
            for x in (-1.6, 0, 1.6): b.tube('right', [(x, -0.01, z - 0.12), (x, -0.22, z)], 0.008, m['black'])
            bottles(b, 'right', m, -1.75, 1.75, -0.12, z + 0.035, WINES, (0.09, 0.115), 0.86)
        for k, x in enumerate((-1.4, -0.75, 0.95)): b.model('right', 'wooden_crate_01', (x, -0.25, 0.0), turn=0.05 * k, scale=0.7)
    for y in (1.2, 4.6): b.model('right', 'industrial_wall_sconce', (hw - 0.12, y, 2.62), turn=-math.pi / 2); globe_light(b, (hw - 0.26, y, 2.66), 700, 0.05)

    # the bar: marble, a rack of glasses over it, stools
    y = d * FAR
    bar_front(b, 'card2', m, -1.95, 1.95, y, 1.06, 'mahogany', 'marble', 6)
    b.box('card2', (-1.7, 1.7), (y + 0.12, y + 0.52), (2.18, 2.21), m['mahogany_flat'], bevel=0.004)
    for x in (-1.65, 0, 1.65): b.tube('card2', [(x, y + 0.32, 2.20), (x, y + 0.32, rh)], 0.008, m['brass'])
    for i in range(26):
        for q in (0.2, 0.42):
            if R.random() < 0.9: wine_glass(b, 'card2', m, (-1.6 + i * 0.128, y + q, 2.17), True)
    bottles(b, 'card2', m, -1.5, 1.5, y + 0.32, 2.21, WINES, (0.11, 0.16), 0.7)
    for x in (-1.45, -1.33, -0.35, 0.65, 0.78): wine_glass(b, 'card2', m, (x, y + 0.02, 1.06))
    for x, k in ((-1.15, 0), (-0.9, 3), (1.15, 5)): bottle(b, 'card2', m, 'claret', (x, y + 0.2, 1.06), 'g_green', k)
    b.lathe('card2', (0.15, y + 0.1, 1.06), [(0, 0), (0.17, 0), (0.17, 0.018), (0, 0.018)], m['oak'], sides=44)
    for k in range(4): cushion(b, 'card2', (0.09, 0.07, 0.04), (0.15 + 0.08 * math.cos(k * 1.6), y + 0.1 + 0.08 * math.sin(k * 1.6), 1.098), m[('cheese', 'cheese_pale', 'rind', 'ham')[k]], 0.15, k, cuts=2)
    for k in range(5): stool(b, 'card2', m, -1.6 + k * 0.8 + R.uniform(-0.05, 0.05), y - 0.45, 'velvet', 0.74, 'brass')
    for x in (-1.3, 0.0, 1.3): cone_pendant(b, 'card2', x, y - 0.05, 2.52, m, 800, 0.12, 'brass', 'brass')
    # barrels and a small table
    y = d * MID
    for x, k in ((-1.45, 1), (1.55, 6)):
        barrel(b, 'card1', m, x, y)
        bottle(b, 'card1', m, 'pinot', (x + 0.05, y, 0.925), 'g_green', k)
        wine_glass(b, 'card1', m, (x - 0.14, y - 0.05, 0.925)); wine_glass(b, 'card1', m, (x + 0.18, y + 0.04, 0.925))
        for a in (0.2, 2.9): stool(b, 'card1', m, x + 0.62 * math.cos(a), y + 0.2 * math.sin(a), 'velvet', 0.70)
        globe(b, 'card1', x, y, 2.45, m, 800, 0.10)
    # by the glass: a pair of low chairs and a table
    y = d * NEAR
    for x, t in ((-1.55, 0.7), (-0.25, -0.7)): b.model('card0', 'modern_arm_chair_01', (x, y + 0.05, 0), turn=t, scale=0.95)
    b.lathe('card0', (-0.9, y, 0), [(0, 0), (0.17, 0), (0.17, 0.012), (0.02, 0.03), (0.02, 0.50), (0.27, 0.515), (0.28, 0.53), (0, 0.535)], m['brass'], sides=44)
    wine_glass(b, 'card0', m, (-0.98, y, 0.535)); wine_glass(b, 'card0', m, (-0.80, y + 0.03, 0.535))
    globe(b, 'card0', -0.9, y, 2.30, m, 800, 0.10)
    b.model('card0', 'wine_barrel_01', (1.75, y, 0), turn=0.4)
    leafy(b, 'card0', 1.75, y, 0.90, m, 0.55, 'china')
    lux(b, 'wine bar', 1.0)


# ---- 16 and 17: the ground floors of towers

def lift(b, x, m, leaf='steel_door', frame='stone_dark', w=1.07, h=2.40, lit_up=False):
    """A pair of lift doors in their stone frame, the lantern over them, the call plate beside."""
    d = b.depth
    for s in (-1, 1):
        b.box('back', tuple(sorted((x + s * w / 2, x + s * (w / 2 + 0.14)))), (d - 0.09, d), (0, h + 0.14), m[frame], bevel=0.004)
        b.box('back', tuple(sorted((x + s * 0.002, x + s * w / 2))), (d - 0.03, d), (0, h), m[leaf], bevel=0.002)
    b.box('back', (x - w / 2 - 0.14, x + w / 2 + 0.14), (d - 0.09, d), (h, h + 0.14), m[frame], bevel=0.004)
    b.box('back', (x - 0.16, x + 0.16), (d - 0.10, d - 0.085), (h + 0.035, h + 0.10), m['black'], bevel=0.003)
    b.box('back', (x - 0.03, x + 0.03), (d - 0.104, d - 0.098), (h + 0.045, h + 0.09), m['bulb' if lit_up else 'grey'], bevel=0.002)


def sofa(b, g, m, x, y, w, cloth, turn=0.0, legs='black'):
    """A low lobby sofa: seat and back pads on a plinth; its back is towards +y."""
    with placed(b, (x, y, 0), turn):
        b.box(g, (-w / 2, w / 2), (-0.36, 0.38), (0.10, 0.22), m[cloth], bevel=0.02)
        for s in (-1, 1):
            cushion(b, g, (0.16, 0.78, 0.44), (s * (w / 2 - 0.08), 0, 0.36), m[cloth], 0.12)
            for q in (-0.3, 0.32): b.box(g, (s * (w / 2 - 0.1) - 0.02, s * (w / 2 - 0.1) + 0.02), (q - 0.02, q + 0.02), (0, 0.11), m[legs], bevel=0.003)
        n = max(round((w - 0.32) / 0.75), 1)
        for k in range(n):
            q = -w / 2 + 0.16 + (k + 0.5) * (w - 0.32) / n
            cushion(b, g, ((w - 0.32) / n - 0.01, 0.62, 0.19), (q, -0.05, 0.31), m[cloth], 0.14)
            cushion(b, g, ((w - 0.32) / n - 0.01, 0.20, 0.44), (q, 0.27, 0.56), m[cloth], 0.18, tilt=-0.14)


def speed_gate(b, g, m, x, y, n):
    """Entrance gates: slim steel cabinets, glass wings between, a green light on each."""
    for k in range(n + 1):
        q = x + k * 0.78
        b.box(g, (q - 0.08, q + 0.08), (y - 0.7, y + 0.7), (0, 0.98), m['steel'], bevel=0.02)
        b.box(g, (q - 0.075, q + 0.075), (y - 0.68, y + 0.68), (0.98, 1.0), m['black'], bevel=0.004)
        b.box(g, (q - 0.03, q + 0.03), (y - 0.704, y - 0.698), (0.72, 0.78), m['exit'], bevel=0.002)
        if k < n:
            for a, e in ((q + 0.085, q + 0.375), (q + 0.405, q + 0.695)): b.box(g, (a, e), (y - 0.008, y + 0.008), (0.18, 1.35), m['glass'], bevel=0.002)


def big_planter(b, g, m, x, y, colour, which='b', scale=1.5, r=0.34, h=0.62, turn=0.0):
    """A floor pot with a money tree in ferns, or with one great fern."""
    pot(b, g, x, y, 0, r, h, m[colour])
    b.lathe(g, (x, y, h * 0.86), [(0, 0.02), (r * 0.88, 0.0)], m['beans'], sides=30)
    if not which: return b.model(g, 'fern_02', (x, y, h * 0.86), turn=turn, scale=scale, only='_b')
    b.plant(g, 'pachira_aquatica_01', which, (x, y, h * 0.86), turn, scale)
    for k in range(5): b.model(g, 'fern_02', (x + r * 0.55 * math.cos(k * 1.26), y + r * 0.45 * math.sin(k * 1.26), h * 0.88), turn=k * 2.0, scale=0.32, only='_' + 'abcd'[k % 4])


def lobby(b):
    """Travertine and terrazzo, a slatted oak ceiling over the desk, gates to the lifts."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['travertine'], m['pane'])
    walls(b, m['travertine'], m['travertine'], m['oak_up'], m['steel'], 0.10)
    floor(b, m['terrazzo_dark'])
    for x in (-2.05, 0.0, 2.05): b.box('floor', (x - 0.004, x + 0.004), (0, d), (0, 0.0015), m['brass'], bevel=0)
    for k in range(1, 5): b.box('floor', (-hw, hw), (k * 2.05 - 0.004, k * 2.05 + 0.004), (0, 0.0015), m['brass'], bevel=0)
    b.box('floor', (-1.9, 1.9), (0.0, 1.5), (0, 0.006), m['rubber'], bevel=0.002)  # the mat inside the doors
    # stone in slabs with open joints
    for z in (1.02, 2.04, 3.06):
        b.box('back', (-hw, hw), (d - 0.002, d), (z - 0.003, z + 0.003), m['dark'], bevel=0)
        b.box('left', (-hw, -hw + 0.002), (0, d), (z - 0.003, z + 0.003), m['dark'], bevel=0)
    for k in range(1, 8): b.box('left', (-hw, -hw + 0.002), (k * 1.2 - 0.003, k * 1.2 + 0.003), (0, rh), m['dark'], bevel=0)
    # the ceiling: a white board, light lines into the depth, oak slats over the back half
    b.wall('ceil', [(-hw, 0, rh), (-hw, d, rh), (hw, d, rh), (hw, 0, rh)], m['board'])
    for x in (-2.7, -0.9, 0.9, 2.7):
        b.box('ceil', (x - 0.05, x + 0.05), (0.7, 4.3), (rh - 0.004, rh), m['lens'], bevel=0)
        b.box('ceil', (x - 0.065, x - 0.05), (0.7, 4.3), (rh - 0.012, rh), m['white'], bevel=0); b.box('ceil', (x + 0.05, x + 0.065), (0.7, 4.3), (rh - 0.012, rh), m['white'], bevel=0)
        panel_light(b, (x, 2.5, rh - 0.03), 0.1, 3.6, 5200)
    b.box('ceil', (-hw, hw), (4.75, d), (rh - 0.012, rh - 0.002), m['dark'], bevel=0)
    for k in range(48): b.box('ceil', (-hw + 0.05 + k * 0.171, -hw + 0.11 + k * 0.171), (4.75, d), (rh - 0.13, rh - 0.02), m['oak_up'], bevel=0.003)
    for i in range(4):
        for j in range(3): downlight(b, (-2.92, -1.04, 0.85, 2.73)[i], (5.5, 7.0, 8.6)[j], m, 1500, 60, rh - 0.13, trim='black')
    b.box('ceil', (-hw, hw), (0.18, 0.32), (rh - 0.008, rh), m['white'], bevel=0.001)
    for k in (-0.03, 0.03): b.box('ceil', (-hw, hw), (0.25 + k - 0.014, 0.25 + k + 0.014), (rh - 0.010, rh), m['dark'], bevel=0)
    for x in (-1.8, 1.8):
        for y in (1.6, 4.2): sprinkler(b, x, y, m)
    ceiling_disc(b, 0.0, 1.4, 0.055, 0.045, m['white']); ceiling_disc(b, 0.0, 3.4, 0.10, 0.008, m['steel_grey'])

    # back: four lifts, the directory between them
    for k, x in enumerate((-2.95, -1.35, 1.35, 2.95)): lift(b, x, m, lit_up=k == 1)
    b.box('back', (-0.36, 0.36), (d - 0.05, d), (1.0, 2.08), m['steel'], bevel=0.004, front=m['directory'])
    for x in (-2.15, 2.15): b.box('back', (x - 0.05, x + 0.05), (d - 0.02, d), (0.95, 1.25), m['steel'], bevel=0.003); b.lathe('back', (x, d - 0.024, 1.12), [(0, 0), (0.014, 0), (0.014, 0.006), (0, 0.006)], m['bulb'], sides=16)
    exit_sign(b, 'back', 0.0, d, 2.62, m)
    # left: one large work in oils' colours; right: slats, a long display
    picture(b, 'left', 'left', 3.2, 0.95, 1.7, 2.35, m['print3'], m, 'oak')
    b.box('right', (hw - 0.006, hw), (0, d), (0.10, rh), m['dark'], bevel=0)
    for k in range(79): b.box('right', (hw - 0.045, hw), (0.02 + k * 0.12, 0.10 + k * 0.12), (0.10, rh), m['oak_up'], bevel=0.003)
    wall_screen(b, 'right', 'right', 3.0, 1.35, 1.9, m['screen11'], m)

    # the desk: stone, a white top, screens and flowers, the light in its foot
    y = d * FAR
    b.box('card2', (-3.6, -0.55), (y - 0.30, y + 0.45), (0.10, 1.08), m['stone_cream'], bevel=0.004)
    b.box('card2', (-3.5, -0.65), (y - 0.24, y + 0.40), (0, 0.10), m['dark'], bevel=0)
    b.box('card2', (-3.5, -0.65), (y - 0.29, y - 0.27), (0.075, 0.098), m['cove'], bevel=0.002)
    b.box('card2', (-3.66, -0.49), (y - 0.36, y + 0.10), (1.08, 1.12), m['walnut'], bevel=0.004)
    b.box('card2', (-3.6, -0.55), (y + 0.10, y + 0.80), (0.72, 0.76), m['walnut'], bevel=0.004)
    for x in (-2.85, -1.45): monitor(b, 'card2', x, y + 0.45, 0.76, m['screen11'], m, math.pi, 0.55, 0.12)
    for x in (-2.7, -1.35):
        with placed(b, (x, y + 0.95, 0), 0.2): task_chair(b, 'card2', m, 'seat', 'mesh', arms=False, high=0.55)
    b.model('card2', 'ceramic_vase_02', (-3.25, y - 0.15, 1.12), scale=0.9)
    b.model('card2', 'anthurium_botany_01', (-3.25, y - 0.15, 1.35), scale=0.8, only='01_a')
    b.box('card2', (-1.02, -0.80), (y - 0.25, y - 0.05), (1.12, 1.135), m['paper'], bevel=0.001)
    speed_gate(b, 'card2', m, 0.45, y, 4)
    # where people wait
    y = d * MID
    b.box('card1', (-3.3, 0.4), (y - 1.0, y + 1.0), (0, 0.012), m['rug'], bevel=0.004)
    sofa(b, 'card1', m, -1.45, y + 0.55, 2.2, 'cloth_sand')
    for x, t in ((-2.95, 1.2), (0.05, -1.2)): b.model('card1', 'mid_century_lounge_chair', (x, y - 0.05, 0), turn=t)
    b.lathe('card1', (-1.45, y - 0.35, 0), [(0, 0), (0.40, 0), (0.42, 0.02), (0.42, 0.30), (0.40, 0.33), (0, 0.33)], m['stone_dark'], sides=64)
    books_flat(b, 'card1', -1.35, y - 0.35, 0.33, 3); b.model('card1', 'wooden_bowl_02', (-1.65, y - 0.35, 0.33), scale=0.8)
    big_planter(b, 'card1', m, 2.35, y, 'china', 'd', 1.6)
    # by the glass
    y = d * NEAR
    big_planter(b, 'card0', m, -3.35, y, 'black', 'b', 1.45, turn=0.8)
    big_planter(b, 'card0', m, 3.2, y, 'black', None, 1.2, 0.42, 0.42, 2.2)
    lux(b, 'lobby', 0.05)


def old_lobby(b):
    """The lobby of a tower of the twenties: dark marble, brass lift doors, a coffered ceiling, a chandelier."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['stone_cream'], m['pane'])
    walls(b, m['stone_cream'], m['stone_cream'], m['stone_cream'], m['stone_dark'], 0.22)
    # a floor of white and black squares with a border
    n = 14
    cells = [(-hw + i * b.rw / n, -hw + (i + 1) * b.rw / n, j * d / 16, (j + 1) * d / 16) for j in range(16) for i in range(n)]
    slabs(b, 'floor', [q for k, q in enumerate(cells) if (k // n + k) % 2], 0.0, [m['stone_cream']], (1,))
    slabs(b, 'floor', [q for k, q in enumerate(cells) if (k // n + k + 1) % 2], 0.0, [m['stone_dark']], (1,))
    b.box('floor', (-1.0, 1.0), (0.0, 6.0), (0, 0.010), m['rug_red'], bevel=0.003)
    # coffers: beams both ways with a stepped edge, light round the middle fields
    b.wall('ceil', [(-hw, 0, rh), (-hw, d, rh), (hw, d, rh), (hw, 0, rh)], m['tin_white'])
    xs, ys = (-3.95, -2.05, 0.0, 2.05, 3.95), (0.15, 2.45, 4.75, 7.05, 9.35)
    for x in xs: b.box('ceil', (x - 0.15, x + 0.15), (0, d), (rh - 0.24, rh), m['tin_white'], bevel=0.02); b.box('ceil', (x - 0.09, x + 0.09), (0, d), (rh - 0.27, rh - 0.23), m['brass_dull'], bevel=0.01)
    for y in ys: b.box('ceil', (-hw, hw), (y - 0.148, y + 0.148), (rh - 0.238, rh), m['tin_white'], bevel=0.02); b.box('ceil', (-hw, hw), (y - 0.088, y + 0.088), (rh - 0.267, rh - 0.232), m['brass_dull'], bevel=0.01)
    for x0, x1 in zip(xs, xs[1:]):
        for y0, y1 in zip(ys, ys[1:]):
            a, e, p, q = x0 + 0.15, x1 - 0.15, y0 + 0.15, y1 - 0.15
            for r in ((a, e, p, p + 0.06), (a, e, q - 0.06, q), (a, a + 0.06, p, q), (e - 0.06, e, p, q)): b.box('ceil', r[:2], r[2:], (rh - 0.10, rh - 0.06), m['cove'], bevel=0.003)
            b.lathe('ceil', ((a + e) / 2, (p + q) / 2, rh - 0.03), [(0, 0), (0.05, 0.0), (0.12, 0.012), (0.16, 0.03)], m['brass_dull'], sides=32)
            panel_light(b, ((a + e) / 2, (p + q) / 2, rh - 0.11), e - a, q - p, 1300)
            if (x0 < -2.5 or x0 > 1.5) and y0 < 5: sprinkler(b, (a + e) / 2 + 0.3, (p + q) / 2, m)
    # walls: dark dado and pilasters with brass caps
    for g, s in (('left', -1), ('right', 1)):
        at = s * hw
        b.box(g, tuple(sorted((at, at - s * 0.04))), (0, d), (0, 1.0), m['stone_green'], bevel=0.004)
        b.box(g, tuple(sorted((at, at - s * 0.07))), (0, d), (1.0, 1.06), m['brass_dull'], bevel=0.008)
        for y in (0.6, 2.9, 5.2, 7.5):
            b.box(g, tuple(sorted((at, at - s * 0.12))), (y - 0.22, y + 0.22), (0, rh - 0.24), m['stone_green'], bevel=0.008)
            b.box(g, tuple(sorted((at, at - s * 0.17))), (y - 0.27, y + 0.27), (rh - 0.52, rh - 0.24), m['brass_dull'], bevel=0.02)
        for y in (1.75, 4.05):
            for k in range(3): b.box(g, tuple(sorted((at - s * 0.02, at - s * (0.12 - 0.03 * k)))), (y - 0.10 + 0.03 * k, y + 0.10 - 0.03 * k), (1.75 - 0.10 * k, 2.35 + 0.10 * k), m['cove' if k == 1 else 'brass_dull'], bevel=0.006)
            globe_light(b, (at - s * 0.25, y, 2.1), 900, 0.10)
    # back: three brass lifts, the floor dial over each, a clock
    for k in range(4): b.box('back', (-3.15 + k * 2.1 - 0.16, -3.15 + k * 2.1 + 0.16), (d - 0.14, d), (0, rh - 0.24), m['stone_green'], bevel=0.008); b.box('back', (-3.15 + k * 2.1 - 0.21, -3.15 + k * 2.1 + 0.21), (d - 0.19, d), (rh - 0.52, rh - 0.24), m['brass_dull'], bevel=0.02)
    for x in (-2.1, 0.0, 2.1):
        lift(b, x, m, 'brass_dull', 'stone_dark', 1.10, 2.35, x == 0)
        for s in (-1, 1):  # raised fans on the doors
            for q in range(5): b.box('back', tuple(sorted((x + s * (0.06 + q * 0.095), x + s * (0.115 + q * 0.095)))), (d - 0.042, d - 0.03), (0.35 + 0.05 * abs(q - 2), 2.05 - 0.16 * q), m['brass'], bevel=0.006)
        b.lathe('back', (x, d - 0.06, 2.78), [(0, -0.02), (0.20, -0.02), (0.20, 0.0), (0.17, 0.01), (0, 0.01)], m['brass'], sides=48).rotation_euler = (math.pi / 2, 0, 0)
        b.lathe('back', (x, d - 0.075, 2.78), [(0, 0), (0.155, 0)], m['paper'], sides=40).rotation_euler = (math.pi / 2, 0, 0)
        b.box('back', (x - 0.006, x + 0.006), (d - 0.085, d - 0.078), (2.78, 2.90), m['black'], bevel=0)

    # the porter's desk, a lamp on it; a runner of brass posts
    y = d * FAR
    bar_front(b, 'card2', m, -3.3, -0.9, y - 0.25, 1.10, 'mahogany', 'stone_dark', 4, rail_=False, deep=0.65)
    b.lathe('card2', (-3.0, y, 1.10), [(0, 0), (0.09, 0), (0.09, 0.015), (0.015, 0.04), (0.015, 0.34), (0, 0.34)], m['brass'], sides=28)
    b.lathe('card2', (-3.0, y, 1.38), [(0.16, 0), (0.09, 0.18)], m['shade'], sides=32); globe_light(b, (-3.0, y, 1.36), 450, 0.08)
    b.model('card2', 'brass_vase_01', (-1.25, y, 1.10), scale=0.8)
    b.box('card2', (-2.35, -1.75), (y - 0.1, y + 0.1), (1.10, 1.13), m['leather'], bevel=0.006)
    for k in range(4): b.lathe('card2', (0.9 + k * 0.85, y, 0), [(0, 0), (0.15, 0), (0.15, 0.02), (0.025, 0.05), (0.022, 0.90), (0.04, 0.93), (0.03, 0.98), (0, 1.0)], m['brass'], sides=28)
    for k in range(3): b.tube('card2', [(0.9 + k * 0.85, y, 0.88), (1.325 + k * 0.85, y, 0.70), (1.75 + k * 0.85, y, 0.88)], 0.018, m['velvet'])
    # chairs round a table under the chandelier
    y = d * MID
    b.model('card1', 'Chandelier_03', (0, y, rh - 0.24), stand=False); globe_light(b, (0, y, rh - 1.1), 3200, 0.25)
    sofa(b, 'card1', m, -2.35, y, 1.9, 'leather_tan', 0.0, 'brass')
    for x, t in ((1.65, 0.5), (3.05, -0.5)): b.model('card1', 'ArmChair_01', (x, y, 0), turn=t)
    b.model('card1', 'side_table_01', (2.35, y - 0.1, 0)); b.model('card1', 'brass_vase_03', (2.35, y - 0.1, 0.55), scale=0.6)
    # a bust and tall plants by the doors
    y = d * NEAR
    for x in (-3.35, 3.35): big_planter(b, 'card0', m, x, y, 'stone_green', None, 1.25, 0.30, 0.95, x)
    b.box('card0', (-2.35, -1.95), (y - 0.2, y + 0.2), (0, 1.05), m['stone_dark'], bevel=0.008)
    b.model('card0', 'marble_bust_01', (-2.15, y, 1.05), turn=0.3, scale=1.0)
    lux(b, 'old lobby', 0.05)


# ---- 0: an executive's office

def executive(b):
    """Walnut to the ceiling behind, a wide desk, two chairs before it; a plaster ceiling with a lit cove and downlights."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['wall_warm'], m['pane'])
    walls(b, m['walnut_up'], m['wall_warm'], m['wall_warm'], m['walnut'], 0.12)
    carpet(b, [m['carpet_c'], m['carpet_d']], (1, 1))
    window_head(b, m, 0.40)
    b.wall('ceil', [(-hw, 0.40, rh), (-hw, d, rh), (hw, d, rh), (hw, 0.40, rh)], m['board'])
    # a dropped border, light behind its lip
    for x, y in (((-hw, -1.75), (0.40, d)), ((1.75, hw), (0.40, d)), ((-1.75, 1.75), (0.40, 1.25)), ((-1.75, 1.75), (6.9, d))): b.box('ceil', x, y, (rh - 0.14, rh + 0.02), m['board'], bevel=0.003)
    for x, y in (((-1.75, -1.69), (1.25, 6.9)), ((1.69, 1.75), (1.25, 6.9)), ((-1.75, 1.75), (1.25, 1.31)), ((-1.75, 1.75), (6.84, 6.9))): b.box('ceil', x, y, (rh - 0.05, rh - 0.01), m['cove'], bevel=0.002)
    panel_light(b, (0, 4.07, rh - 0.03), 3.3, 5.4, 9000)
    for x in (-2.3, 2.3):
        for y in (0.95, 2.6, 4.25, 5.9, 7.4): downlight(b, x, y, m, 1400, 75, rh - 0.14)
    for x in (-0.9, 0.9): downlight(b, x, 0.85, m, 1400, 75, rh - 0.14); downlight(b, x, 7.4, m, 1400, 75, rh - 0.14)
    for x in (-1.0, 1.0): b.box('ceil', (x - 0.6, x + 0.6), (1.06, 1.12), (rh - 0.146, rh - 0.138), m['dark'], bevel=0)
    for x, y in ((0, 0.85), (-2.3, 3.4), (2.3, 3.4), (-2.3, 6.6), (2.3, 6.6)): sprinkler(b, x, y, m, rh - 0.14)
    ceiling_disc(b, 0.45, 0.85, 0.055, 0.045, m['white'], rh - 0.14)
    lux(b, "executive's office")

    # back: built-in shelves with a lit niche, doors below
    for k in range(3):
        x0 = -2.55 + k * 1.72
        b.box('back', (x0, x0 + 1.66), (d - 0.03, d - 0.01), (0.85, 2.55), m['dark' if k == 1 else 'walnut'], bevel=0.002)
        for z in (0.85, 1.42, 1.99, 2.55): b.box('back', (x0, x0 + 1.66), (d - 0.33, d - 0.01), (z - 0.015, z + 0.015), m['walnut'], bevel=0.003)
        for x in (x0, x0 + 1.66): b.box('back', (x - 0.015, x + 0.015), (d - 0.34, d - 0.01), (0, rh), m['walnut_up'], bevel=0.003)
        for z in (1.40, 1.97, 2.53): b.box('back', (x0 + 0.05, x0 + 1.61), (d - 0.30, d - 0.285), (z - 0.022, z - 0.012), m['strip'], bevel=0.002)
        for q in (0, 1): b.box('back', (x0 + 0.02 + q * 0.83, x0 + 0.82 + q * 0.83), (d - 0.36, d - 0.34), (0.10, 0.83), m['walnut_up'], bevel=0.004)
        for j, z in enumerate((0.866, 1.436, 2.006)):
            if (k + j) % 3 == 0: books(b, 'back', x0 + 0.06, x0 + 1.0, d - 0.27, z, 0.33); b.model('back', ('brass_vase_03', 'bronze_whale_statue', 'antique_ceramic_vase_01')[j], (x0 + 1.33, d - 0.17, z), scale=(0.9, 0.25, 0.8)[j])
            elif (k + j) % 3 == 1: b.model('back', 'standing_picture_frame_02', (x0 + 0.35, d - 0.17, z), turn=0.2); books(b, 'back', x0 + 0.75, x0 + 1.6, d - 0.27, z, 0.33)
            else: books_flat(b, 'back', x0 + 0.3, d - 0.17, z, 4); b.model('back', 'chess_set', (x0 + 1.0, d - 0.17, z), scale=0.6)
    with placed(b, (hw - 0.01, 6.1, 0), -math.pi / 2): door(b, 'right', 0, 0, m, 'walnut_up', 'walnut_up', plate=False)
    picture(b, 'left', 'left', 3.2, 1.0, 1.9, 1.35, m['print3'], m, 'brass')
    picture(b, 'right', 'right', 2.2, 1.15, 0.8, 1.2, m['print0'], m, 'walnut'); picture(b, 'right', 'right', 3.4, 1.15, 0.8, 1.2, m['print1'], m, 'walnut')

    y = d * MID
    b.box('card1', (-1.5, 1.5), (y - 1.0, y + 1.1), (0, 0.010), m['rug'], bevel=0.003)
    b.box('card1', (-1.05, 1.05), (y - 0.46, y + 0.46), (0.71, 0.76), m['walnut'], bevel=0.008)
    for s in (-1, 1): b.box('card1', tuple(sorted((s * 0.55, s * 1.0))), (y - 0.40, y + 0.40), (0.04, 0.71), m['walnut_up'], bevel=0.005)
    b.box('card1', (-0.55, 0.55), (y - 0.36, y - 0.34), (0.20, 0.71), m['walnut_up'], bevel=0.003)
    monitor(b, 'card1', -0.45, y + 0.05, 0.76, m['screen10'], m, math.pi - 0.3, 0.61, 0.13, body='steel_grey')
    b.model('card1', 'desk_lamp_arm_01', (0.85, y + 0.1, 0.76), turn=2.2)
    b.box('card1', (-0.35, 0.35), (y + 0.0, y + 0.42), (0.76, 0.765), m['leather'], bevel=0.002)
    papers(b, 'card1', 0.55, y - 0.15, 0.76, m, 5); b.model('card1', 'standing_picture_frame_01', (-0.9, y - 0.1, 0.76), turn=2.8, scale=0.8); telephone(b, 'card1', 0.72, y + 0.2, 0.76, m, math.pi)
    with placed(b, (0.05, y + 0.95, 0), 0.15): padded_chair(b, 'card1', m, 'leather', 0.48, 0.78)
    for x, t in ((-0.65, 0.25), (0.65, -0.25)): b.model('card1', 'modern_arm_chair_01', (x, y - 1.15, 0), turn=math.pi + t, scale=0.92)
    y = d * NEAR
    b.box('card0', (0.6, 2.4), (y - 0.22, y + 0.22), (0.08, 0.64), m['walnut'], bevel=0.005)
    for q in range(3): b.box('card0', (0.61 + q * 0.6, 1.19 + q * 0.6), (y - 0.235, y - 0.22), (0.10, 0.62), m['walnut_up'], bevel=0.003)
    b.model('card0', 'ceramic_vase_01', (0.95, y, 0.64)); books_flat(b, 'card0', 1.55, y, 0.64, 4); leafy(b, 'card0', 2.1, y, 0.64, m, 0.5)
    b.box('card0', (-1.86, -1.54), (y - 0.16, y + 0.16), (0, 0.80), m['black'], bevel=0.004)
    b.model('card0', 'anthurium_botany_01', (-1.7, y, 0.78), turn=0.4, scale=1.1, only='01_a')
    y = d * FAR
    sofa(b, 'card2', m, -1.55, y + 0.1, 1.95, 'leather', 0.0)
    b.model('card2', 'modern_coffee_table_01', (-1.55, y - 0.6, 0), scale=0.85)
    b.lathe('card2', (-0.35, y + 0.2, 0), [(0, 0), (0.14, 0), (0.14, 0.015), (0.011, 0.03), (0.011, 1.50), (0, 1.50)], m['brass'], sides=36)
    b.lathe('card2', (-0.35, y + 0.2, 1.40), [(0.20, 0), (0.17, 0.27)], m['shade'], sides=40); globe_light(b, (-0.35, y + 0.2, 1.36), 700, 0.1)
    b.lathe('card2', (1.65, y, 0), [(0, 0), (0.26, 0), (0.26, 0.015), (0.04, 0.03), (0.04, 0.70), (0, 0.70)], m['black'], sides=44); b.lathe('card2', (1.65, y, 0.70), [(0, 0), (0.48, 0), (0.49, 0.01), (0.49, 0.03), (0, 0.035)], m['walnut'], sides=60)
    for a in (0.3, 2.8):
        with placed(b, (1.65 + 0.72 * math.cos(a), y + 0.2 * math.sin(a), 0), a - math.pi / 2): guest_chair(b, 'card2', m, 'leather')


# ---- 4: an architects' studio

def bare_ceiling(b, m, slab_mat, ducts=True):
    """No ceiling: the slab, a sprinkler main with its branches, cable tray, ducts along the room."""
    hw, d, rh = b.rw / 2, b.depth, b.rh
    b.wall('ceil', [(-hw, 0, rh), (-hw, d, rh), (hw, d, rh), (hw, 0, rh)], m[slab_mat])
    if ducts:
        x, z = -1.95, rh - 0.26
        b.tube('ceil', [(x, 0.45, z), (x, d, z)], 0.18, m['galv'])
        for k in range(8): b.lathe('ceil', (x, 0.55 + k * 1.0, z), [(0.183, -0.025), (0.192, 0), (0.183, 0.025)], m['galv'], sides=40).rotation_euler = (math.pi / 2, 0, 0)
        for y in (1.6, 4.0, 6.4):
            b.box('ceil', (x - 0.02, x + 0.24), (y - 0.30, y + 0.30), (z - 0.19, z - 0.06), m['steel_grey'], bevel=0.004)
            for q in range(9): b.box('ceil', (x + 0.0, x + 0.22), (y - 0.27 + q * 0.06, y - 0.235 + q * 0.06), (z - 0.194, z - 0.19), m['dark'], bevel=0)
        for y in (1.0, 3.0, 5.0, 7.0):
            for s in (-1, 1): b.tube('ceil', [(x + s * 0.19, y, z), (x + s * 0.19, y, rh)], 0.004, m['steel'])
        b.box('ceil', (2.05, 2.35), (0.3, d), (rh - 0.20, rh - 0.19), m['galv'], bevel=0.001)  # the tray and its cables
        for q in (2.05, 2.345): b.box('ceil', (q, q + 0.006), (0.3, d), (rh - 0.20, rh - 0.14), m['galv'], bevel=0)
        for q in range(7): b.tube('ceil', [(2.09 + q * 0.035, 0.3, rh - 0.18), (2.09 + q * 0.035, d * 0.5, rh - 0.178), (2.09 + q * 0.035, d, rh - 0.18)], 0.010, m[('black', 'china_blue', 'grey')[q % 3]])
    b.tube('ceil', [(0.95, 0.35, rh - 0.12), (0.95, d, rh - 0.12)], 0.028, m['red'])
    for y in (1.3, 4.2, 7.1):
        b.tube('ceil', [(-1.4, y, rh - 0.12), (2.6, y, rh - 0.12)], 0.017, m['red'])
        for x in (-1.2, 2.55): b.tube('ceil', [(x, y, rh - 0.12), (x, y, rh - 0.17)], 0.010, m['red']); sprinkler(b, x, y, m, rh - 0.16)


def studio(b):
    """Architects at work under a bare slab: models on the tables, drawings on the wall, lines of light on wires."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['wall_white'], m['pane'])
    walls(b, m['wall_white'], m['wall_white'], m['wall_white'], m['steel_grey'], 0.08)
    floor(b, m['concrete'])
    bare_ceiling(b, m, 'slab')
    for y, g in ((d * NEAR, 'card0'), (d * MID, 'card1'), (d * FAR, 'card2')):
        linear(b, g, -1.35, 1.85, y, 2.42, m, 5000, 0.09, 0.08, 'black')
    for y in (2.3, 4.6, 7.0): linear(b, 'ceil', -1.35, 1.85, y, 2.42, m, 5000, 0.09, 0.08, 'black')
    lux(b, "architects' studio")
    # back: pinned drawings over a counter of flat files and models
    b.box('back', (-2.6, 1.3), (d - 0.03, d), (1.05, 2.45), m['felt'], bevel=0.003)
    for i in range(9):
        for j in range(2):
            if R.random() < 0.9:
                x, z, w, h = -2.45 + i * 0.42, 1.12 + j * 0.66, R.choice((0.28, 0.38)), R.choice((0.42, 0.56))
                b.box('back', (x, x + w), (d - 0.034, d - 0.03), (z, z + h), m['paper'], bevel=0, front=m[R.choice(('screen7', 'paper', 'print4', 'paper', 'screen7', 'print2'))])
    b.box('back', (-2.6, 1.3), (d - 0.75, d - 0.03), (0.06, 0.90), m['white'], bevel=0.004)
    for i in range(3):
        for j in range(8): b.box('back', (-2.58 + i * 1.3, -1.32 + i * 1.3), (d - 0.765, d - 0.75), (0.08 + j * 0.10, 0.17 + j * 0.10), m['white'], bevel=0.003); b.box('back', (-2.05 + i * 1.3, -1.85 + i * 1.3), (d - 0.775, d - 0.763), (0.115 + j * 0.10, 0.13 + j * 0.10), m['steel'], bevel=0.002)
    b.box('back', (-2.62, 1.32), (d - 0.78, d - 0.02), (0.90, 0.93), m['ply'], bevel=0.003)
    door(b, 'back', 2.1, d, m, 'oak_up', 'black', light=True, plate=False)

    def model_town(g, x, y, z, w, n):
        """A massing model: blocks of white board on a grey base."""
        b.box(g, (x - w / 2, x + w / 2), (y - w * 0.32, y + w * 0.32), (z, z + 0.02), m['card'], bevel=0.002)
        for k in range(n):
            q, r = R.uniform(-w * 0.42, w * 0.40), R.uniform(-w * 0.26, w * 0.24)
            a, e, h = R.uniform(0.03, 0.08), R.uniform(0.03, 0.08), R.choice((0.04, 0.06, 0.09, 0.14, 0.24))
            b.box(g, (x + q, x + q + a), (y + r, y + r + e), (z + 0.02, z + 0.02 + h), m['white_top' if k else 'felt_ochre'], bevel=0.001)
    model_town('back', -1.7, d - 0.4, 0.93, 0.8, 18); model_town('back', 0.3, d - 0.4, 0.93, 0.7, 14)
    with placed(b, (-hw, 3.4, 0), math.pi / 2):
        zs, clear = shelf_case(b, 'left', 3.6, 1.6, 0.36, 4, m, 'ply')
        for k, z in enumerate(zs):
            if k < 2: binders(b, 'left', -1.75, 1.75, -0.33, z, m, 0.88)
            else:
                books(b, 'left', -1.75, 0.4, -0.28, z, clear, 0.22)
                for q in (0.55, 0.88, 1.21):
                    b.box('left', (q, q + 0.28), (-0.33, -0.03), (z, z + 0.2), m['card'], bevel=0.003)
        for x in (-1.2, 0.5, 1.3): b.tube('left', [(x, -0.2, 1.62), (x + 0.7, -0.16, 1.66)], 0.035, m['paper'])
        b.model('left', 'fern_02', (-0.4, -0.2, 1.62), scale=0.5, only='_b')
    picture(b, 'right', 'right', 3.0, 0.95, 2.4, 1.2, m['whiteboard'], m, 'steel')
    picture(b, 'right', 'right', 5.6, 1.0, 0.9, 1.35, m['print1'], m, 'black')
    y = d * NEAR
    b.box('card0', (-1.9, 0.5), (y - 0.45, y + 0.45), (0.72, 0.755), m['ply'], bevel=0.004)
    for x in (-1.7, 0.3):
        for q in (-0.14, 0.14):
            b.tube('card0', [(x + q, y - 0.35, 0), (x, y - 0.1, 0.72)], 0.016, m['black'])
    model_town('card0', -1.25, y, 0.755, 0.95, 26); b.model('card0', 'office_notepads', (-0.3, y - 0.1, 0.755), only='a4_stack'); b.model('card0', 'stationery_supplies', (0.15, y, 0.755), only='pencilcup')
    stool(b, 'card0', m, -0.1, y + 0.3, 'oak', 0.62)
    b.box('card0', (-1.62, -1.46), (y - 0.08, y + 0.08), (0.77, 1.72), m['white_top'], bevel=0.002)  # a tower's model
    b.box('card0', (-1.45, -1.33), (y - 0.06, y + 0.06), (0.77, 1.38), m['white_top'], bevel=0.002)
    drawing_rolls(b, 'card0', 1.75, y, m)
    bench(b, 'card1', d * MID, m, (-1.36, 0.20, 1.76), ((7, 7), (9, 7), (7, 5)), top='ply', leg='black', screen_cloth='felt_ochre')
    bench(b, 'card2', d * FAR, m, (-1.36, 0.20, 1.76), ((7, 2), (7, 0), (4, 7)), top='ply', leg='black', screen_cloth='felt_ochre', coats=(None, 'c_camel', None))


# ---- 5: a law library

def law_sets(b, g, m, x0, x1, y, z, clear):
    """Long sets of one binding, bands of label on their backs, as reports stand."""
    R, x = b.rng, x0
    while x < x1 - 0.06:
        cloth, n, t, h = R.choice(('law_tan', 'law_tan', 'law_red', 'law_navy', 'law_green', 'black')), R.randint(6, 16), R.uniform(0.042, 0.058), min(R.uniform(0.235, 0.265), clear - 0.02)
        for _ in range(n):
            if x > x1 - t: break
            if R.random() < 0.03: x += t; continue
            dy = R.uniform(0, 0.012)
            b.box(g, (x, x + t - 0.001), (y + dy, y + 0.18), (z, z + h), m[cloth], bevel=0.003)
            for q, k in ((0.70, 'law_red' if cloth == 'law_tan' else 'brass'), (0.52, 'black' if cloth == 'law_tan' else 'brass')): b.box(g, (x + 0.004, x + t - 0.005), (y + dy - 0.0012, y + dy + 0.001), (z + h * q, z + h * (q + (0.10 if cloth == 'law_tan' else 0.02))), m[k], bevel=0)
            x += t


def law_library(b):
    """A firm's library: cases of reports, a long table with green lamps, louvred lights over it."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['wall_warm'], m['pane'])
    walls(b, m['wall_warm'], m['wall_warm'], m['wall_warm'], m['mahogany'], 0.14)
    carpet(b, [m['rug_red']], (1,))
    window_head(b, m)
    grid = Grid(b, m)
    for i in (-3, 1):
        for j in (1, 3, 5, 7, 9, 11): troffer(b, grid, i, j, m, False, 'louvre', 3000)
    diffuser(b, *grid.take(-1, 2), m); diffuser(b, *grid.take(-1, 8), m); grille(b, *grid.take(0, 6), m)
    grid.lay(weights=(40, 34, 20, 6))
    ceiling_things(b, grid, m, [(-1, 0), (3, 2), (-4, 2), (-1, 5), (3, 8), (-4, 8)], [((0, 3), 0.055), ((0, 9), 0.10)])
    lux(b, 'law library')
    for g, at, turn, w in (('back', (0, d, 0), 0.0, 5.55), ('left', (-hw, 4.2, 0), math.pi / 2, 7.2), ('right', (hw, 4.2, 0), -math.pi / 2, 7.2)):
        with placed(b, at, turn):
            n = round(w / 0.92)
            for k in range(n):
                with placed(b, (-w / 2 + (k + 0.5) * w / n, 0, 0)):
                    zs, clear = shelf_case(b, g, w / n - 0.004, 2.40, 0.30, 7, m, 'mahogany')
                    for z in zs: law_sets(b, g, m, -w / n / 2 + 0.026, w / n / 2 - 0.026, -0.25, z, clear)
            b.box(g, (-w / 2 - 0.03, w / 2 + 0.03), (-0.35, 0), (2.40, 2.50), m['mahogany_flat'], bevel=0.016)

    def table(g, y, x0, x1, chairs):
        b.box(g, (x0, x1), (y - 0.55, y + 0.55), (0.72, 0.765), m['mahogany_flat'], bevel=0.010)
        b.box(g, (x0 + 0.06, x1 - 0.06), (y - 0.48, y - 0.45), (0.61, 0.72), m['mahogany'], bevel=0.004)
        for x in (x0 + 0.10, x1 - 0.10):
            for q in (-0.44, 0.44):
                b.lathe(g, (x, y + q, 0), [(0, 0), (0.028, 0), (0.045, 0.05), (0.032, 0.12), (0.048, 0.35), (0.036, 0.55), (0.05, 0.62), (0.05, 0.72)], m['mahogany'], sides=24)
        for x in np.linspace(x0 + 0.55, x1 - 0.55, chairs):
            x = float(x)
            b.lathe(g, (x, y, 0.765), [(0, 0), (0.09, 0), (0.09, 0.012), (0.012, 0.03), (0.012, 0.30), (0, 0.30)], m['brass'], sides=28)
            skin(b, g, lambda u, v: (x - 0.15 + 0.30 * u, y + 0.085 * math.cos(math.pi * v), 1.055 + 0.085 * math.sin(math.pi * v)), 1, 14, m['green_shade'], 0.004)
            panel_light(b, (x, y, 1.05), 0.24, 0.05, 450)
            for q in (-1, 1):
                k = R.random()
                if k < 0.35: b.box(g, (x + q * 0.28 - 0.10, x + q * 0.28 + 0.10), (y - 0.32, y - 0.06), (0.765, 0.785), m['paper'], bevel=0.003, turn=0.1 * q); b.box(g, (x + q * 0.28 - 0.21, x + q * 0.28 + 0.21), (y - 0.33, y - 0.05), (0.765, 0.770), m['law_tan'], bevel=0.001, turn=0.1 * q)
                elif k < 0.7:
                    z = 0.765
                    for _ in range(R.randint(2, 5)): b.box(g, (x + q * 0.30 - 0.09, x + q * 0.30 + 0.09), (y - 0.25, y + 0.01), (z, z + 0.05), m[R.choice(('law_tan', 'law_red', 'law_navy'))], bevel=0.003, turn=R.uniform(-0.2, 0.2)); z += 0.05
                else: b.model(g, 'office_notepads', (x + q * 0.28, y - 0.2, 0.765), turn=0.2 * q, only='yellow_pad')
            with placed(b, (x, y - 0.92, 0), math.pi + R.uniform(-0.3, 0.3)): padded_chair(b, g, m, 'leather', 0.46, 0.50)
            with placed(b, (x, y + 0.92, 0), R.uniform(-0.3, 0.3)): padded_chair(b, g, m, 'leather', 0.46, 0.50)
    table('card1', d * MID, -1.9, 1.9, 3)
    table('card2', d * FAR, -1.7, 1.7, 3)
    y = d * NEAR
    with placed(b, (-0.95, y + 0.17, 0)):
        zs, clear = shelf_case(b, 'card0', 2.3, 1.02, 0.32, 3, m, 'mahogany')
        for z in zs: law_sets(b, 'card0', m, -1.12, 1.12, -0.27, z, clear)
        b.box('card0', (-1.18, 1.18), (-0.35, 0.02), (1.02, 1.05), m['mahogany_flat'], bevel=0.008)
        b.model('card0', 'brass_vase_01', (0.8, -0.16, 1.05), scale=0.7); books_flat(b, 'card0', 0.2, -0.16, 1.05, 4)
    b.model('card0', 'potted_plant_02', (-1.75, y, 1.05), turn=0.5, scale=0.75)


# ---- 6: an office in a loft

def loft(b):
    """A young firm in an old warehouse: brick, timber joists, a spiral duct, spun lamps over oak desks."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['brick'], m['pane'])
    walls(b, m['brick'], m['brick_white'], m['brick'], None)
    floor(b, m['boards'])
    b.wall('ceil', [(-hw, 0, rh + 0.02), (-hw, d, rh + 0.02), (hw, d, rh + 0.02), (hw, 0, rh + 0.02)], m['plank'])
    for k in range(20): b.box('ceil', (-hw, hw), (0.18 + k * 0.406, 0.24 + k * 0.406), (rh - 0.20, rh + 0.02), m['plank'], bevel=0.004)
    for y in (2.55, 5.6): b.box('ceil', (-hw, hw), (y - 0.13, y + 0.13), (rh - 0.42, rh - 0.18), m['plank'], bevel=0.008)
    b.tube('ceil', [(2.05, 0.2, rh - 0.38), (2.05, d, rh - 0.38)], 0.16, m['galv'])
    for k in range(9): b.lathe('ceil', (2.05, 0.4 + k * 0.9, rh - 0.38), [(0.163, -0.02), (0.172, 0), (0.163, 0.02)], m['galv'], sides=36).rotation_euler = (math.pi / 2, 0, 0)
    for y in (1.5, 4.0, 6.8): sprinkler(b, -1.9, y, m, rh - 0.21); sprinkler(b, 0.7, y, m, rh - 0.21)
    b.tube('ceil', [(-1.9, 0.2, rh - 0.17), (-1.9, d, rh - 0.17)], 0.02, m['black'])
    for g, y, xs in (('card0', d * NEAR, (-1.4, 0.6)), ('card1', d * MID, (-1.75, -0.35, 1.05)), ('card2', d * FAR, (-1.75, -0.35, 1.05))):
        for x in xs: cone_pendant(b, g, x, y, 1.98, m, 1700, 0.20, ('china_blue' if g == 'card1' else 'black'), 'white')
    for x, y in ((-1.3, 2.3), (1.0, 2.3), (-1.3, 4.7), (1.0, 4.7), (0.0, 7.3)):
        b.tube('ceil', [(x, y, rh - 0.18), (x, y, rh - 0.32)], 0.010, m['black']); b.lathe('ceil', (x, y, rh - 0.52), [(0, 0), (0.055, 0), (0.062, 0.02), (0.062, 0.20), (0, 0.20)], m['black'], sides=28)
        b.lathe('ceil', (x, y, rh - 0.521), [(0, 0), (0.048, 0)], m['lens'], sides=28); spot_light(b, (x, y, rh - 0.55), (x, y, 0), 2000, 80)
    lux(b, 'office in a loft')
    # back: a kitchen counter with shelves; the lift's sliding door
    b.box('back', (-2.7, 0.5), (d - 0.62, d - 0.01), (0.08, 0.88), m['china_blue'], bevel=0.004)
    for k in range(5): b.box('back', (-2.69 + k * 0.638, -2.06 + k * 0.638), (d - 0.64, d - 0.62), (0.10, 0.86), m['china_blue'], bevel=0.003); b.tube('back', [(-2.45 + k * 0.638, d - 0.655, 0.78), (-2.30 + k * 0.638, d - 0.655, 0.78)], 0.007, m['brass'])
    b.box('back', (-2.72, 0.52), (d - 0.66, d - 0.01), (0.88, 0.92), m['oak'], bevel=0.004)
    c.espresso_machine(b, 'back', -1.9, d - 0.34, 0.92, {'steel': m['chrome'], 'black': m['black'], 'enamel': m['red'], 'china': m['china']})
    for z in (1.45, 1.85):
        b.box('back', (-2.6, 0.4), (d - 0.26, d - 0.01), (z, z + 0.035), m['oak'], bevel=0.003)
        x = -2.45
        while x < 0.3:
            k = R.choice(('mug', 'mug', 'jar', 'glass', 'plant'))
            if k == 'mug': c.mug(b, 'back', (x, d - 0.14, z + 0.036), m[R.choice(('china', 'china_blue', 'red'))], turn=R.uniform(0, 6)); x += 0.13
            elif k == 'jar': c.jar(b, 'back', (x, d - 0.14, z + 0.036), 0.055, 0.18, m['beans'], m); x += 0.14
            elif k == 'glass': tumbler(b, 'back', m, (x, d - 0.14, z + 0.036)); x += 0.10
            else: leafy(b, 'back', x + 0.05, d - 0.14, z + 0.036, m, 0.34); x += 0.26
    b.box('back', (0.95, 2.65), (d - 0.10, d - 0.04), (0.02, 2.35), m['steel_grey'], bevel=0.004)
    for z in (0.10, 0.80, 1.50, 2.20): b.box('back', (0.95, 2.65), (d - 0.115, d - 0.10), (z, z + 0.06), m['black'], bevel=0.003)
    b.box('back', (0.6, 2.8), (d - 0.13, d - 0.09), (2.42, 2.50), m['black'], bevel=0.003)
    picture(b, 'left', 'left', 2.4, 1.0, 2.2, 1.1, m['whiteboard'], m, 'black'); picture(b, 'left', 'left', 4.6, 0.95, 1.0, 1.5, m['print0'], m, 'oak'); picture(b, 'right', 'right', 3.0, 0.95, 1.0, 1.5, m['print5'], m, 'black')
    # a lounge by the windows, the desks behind
    y = d * NEAR
    sofa(b, 'card0', m, -1.25, y, 1.9, 'felt_ochre', math.pi)
    b.model('card0', 'industrial_coffee_table', (0.55, y, 0), scale=0.8); books_flat(b, 'card0', 0.55, y, 0.36, 3)
    tall_plant(b, 'card0', 1.75, y, m, 'c', 1.6, 'kraft', 1.0)
    bench(b, 'card1', d * MID, m, (-1.40, 0.16, 1.72), ((5, 1), (1, 2), (3, 6)), top='oak', leg='black', screen_cloth='c_rust', coats=(None, None, 'c_denim'))
    backpack(b, 'card1', 1.0, d * MID - 0.8, m, 0.3, 'c_olive')
    bench(b, 'card2', d * FAR, m, (-1.40, 0.16, 1.72), ((1, 5), (2, 9), (1, 0)), top='oak', leg='black', screen_cloth='c_rust')


# ---- 7: a trading floor

def trading_floor(b):
    """Rows of desks two screens high, a wall of prices, clocks of four cities, light turned down for the screens."""
    b.lamps = []
    m, hw, d, rh, R = Paint(), b.rw / 2, b.depth, b.rh, b.rng
    street_wall(b, m['wall'], m['pane'])
    walls(b, m['wall_dark'], m['wall'], m['wall'], m['rubber'])
    carpet(b, [m['carpet_a'], m['carpet_b']], (5, 1))
    window_head(b, m)
    grid = Grid(b, m)
    for i in (-4, -2, 0, 2):
        for j in (1, 4, 7, 10): troffer(b, grid, i, j, m, True, 'louvre', 2400)
    for i, j in ((-1, 3), (1, 9), (-3, 6)): diffuser(b, *grid.take(i, j), m)
    grille(b, *grid.take(3, 6), m)
    grid.lay()
    ceiling_things(b, grid, m, [(-1, 0), (3, 3), (-3, 3), (1, 6), (-3, 9), (3, 9)], [((1, 3), 0.055), ((-1, 9), 0.10), ((1, 12), 0.10)], [(-1, 6)])
    lux(b, 'trading floor')
    # the wall of screens, a strip of prices under it, the clocks over it
    for i in range(4):
        for j in range(2):
            x, z = -2.62 + i * 1.32, 1.05 + j * 0.76
            b.box('back', (x, x + 1.31), (d - 0.09, d - 0.02), (z, z + 0.75), m['black'], bevel=0.004)
            b.box('back', (x + 0.008, x + 1.302), (d - 0.093, d - 0.088), (z + 0.008, z + 0.742), m['black'], bevel=0, front=m[f'screen{(12, 13, 14, 12, 14, 12, 13, 9)[i + 4 * j]}'])
    b.box('back', (-2.62, 2.65), (d - 0.08, d - 0.02), (0.84, 1.0), m['black'], bevel=0.004, front=m['screen13'])
    for x in (-1.95, -0.65, 0.65, 1.95): b.model('back', 'wall_clock', (x, d - 0.06, 2.62), scale=0.8)
    picture(b, 'left', 'left', 3.4, 1.0, 2.6, 1.3, m['whiteboard'], m, 'steel'); wall_screen(b, 'left', 'left', 6.2, 1.3, 1.5, m['screen12'], m)
    wall_screen(b, 'right', 'right', 2.6, 1.3, 1.5, m['screen14'], m); wall_screen(b, 'right', 'right', 5.0, 1.3, 1.5, m['screen13'], m)

    def row(g, y, seats, turned):
        """A trading desk 1.4 m a seat: two rows of screens on arms, a turret phone, two keyboards."""
        for k, x in enumerate(seats):
            with placed(b, (x, y, 0), math.pi if turned else 0.0):
                desk(b, g, m, 1.40, 0.90, top='grey', leg='steel_grey')
                b.box(g, (-0.70, 0.70), (0.42, 0.45), (0.05, 0.73), m['steel_grey'], bevel=0.003)
                for q in range(3):
                    for up in range(2 if R.random() < 0.85 else 1):
                        monitor(b, g, (q - 1) * 0.50, 0.20 + 0.02 * (q == 1), 0.737, m[f'screen{R.choice((12, 13, 14, 15, 0, 2, 9, 3, 12, 13))}'], m, -(q - 1) * 0.16, 0.50, 0.10 + 0.31 * up, arm=False)
                b.tube(g, [(-0.62, 0.30, 0.74), (0.62, 0.30, 0.74)], 0.02, m['steel_grey'])
                keyboard(b, g, -0.12, -0.18, 0.737, m); telephone(b, g, 0.52, -0.18, 0.737, m); telephone(b, g, -0.55, -0.20, 0.737, m)
                if R.random() < 0.6: c.mug(b, g, (0.30, -0.30, 0.737), m[R.choice(('china', 'red', 'china_blue'))], turn=1.0)
                papers(b, g, R.uniform(-0.35, 0.3), -0.32, 0.737, m, R.randint(1, 5))
                with placed(b, (R.uniform(-0.1, 0.1), -0.72, 0), math.pi + R.uniform(-0.5, 0.5)):
                    task_chair(b, g, m)
                    if R.random() < 0.4: jacket(b, g, m, R.choice(('c_navy', 'c_black', 'c_grey')))
    row('card1', d * MID - 0.46, (-2.10, -0.68, 0.74, 2.16), False); row('card1', d * MID + 0.46, (-2.10, -0.68, 0.74, 2.16), True)
    row('card2', d * FAR - 0.46, (-2.10, -0.68, 0.74, 2.16), False); row('card2', d * FAR + 0.46, (-2.10, -0.68, 0.74, 2.16), True)
    y = d * NEAR
    h = lateral_file(b, 'card0', -1.4, y + 0.2, m, 2, top='grey'); h = lateral_file(b, 'card0', -0.48, y + 0.2, m, 2, top='grey')
    b.model('card0', 'cardboard_box_01', (-1.5, y, h), turn=0.2, scale=0.75); books_flat(b, 'card0', -0.7, y, h, 5); leafy(b, 'card0', -0.25, y, h, m, 0.45)
    copier(b, 'card0', 2.35, y + 0.3, m)
    screen_cart(b, 'card0', 1.25, y, m, m['screen14'])
    coat_stand(b, 'card0', -2.3, y - 0.2, m, ('c_black', 'c_navy'))


def rooms(ctx):
    global c
    c = ctx
    return {0: (executive, OFFICE), 1: (open_plan, OFFICE), 2: (conference, OFFICE), 3: (glass_partition, OFFICE), 4: (studio, OFFICE),
            5: (law_library, OFFICE), 6: (loft, OFFICE), 7: (trading_floor, OFFICE), 16: (lobby, LOBBY), 17: (old_lobby, LOBBY),
            19: (boutique, c.SHOP), 20: (bar_room, c.SHOP), 21: (bakery, c.SHOP), 22: (bookshop, c.SHOP), 23: (wine_bar, c.SHOP)}

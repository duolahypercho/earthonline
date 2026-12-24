"""Renders of the exported GLBs: Cycles on the processor, soft daylight, plain wall and ground.
blender -b ... --python render.py -- front [samples]        one orthographic view of everything, same scale
blender -b ... --python render.py -- close [item ...]       each item from 1 m
blender -b ... --python render.py -- open                   the gate and door part way open"""
import bpy, math, os, sys
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
FRONT = os.path.dirname(HERE)
OUT, R = os.path.join(FRONT, 'out'), os.path.join(FRONT, 'renders')
WALL_Y = 0.07

# item -> (x, y, z) on the contact wall
LAY = {'garage_door': (0.0, 0.0, 0.0), 'entry_gate': (2.02, 0.0, 0.0), 'rail_level': (3.20, 0.0, 0.0), 'rail_slope': (4.45, 0.0, 0.0),
       'rail_post': (5.20, 0.0, 0.0), 'gas_meter': (5.72, WALL_Y, 0.0), 'downpipe': (6.30, WALL_Y, 1.33), 'porch_light': (6.85, WALL_Y, 2.02),
       'vent_square': (6.85, WALL_Y, 1.55), 'vent_round': (6.85, WALL_Y, 1.17), 'dryer_vent': (6.85, WALL_Y, 0.76), 'hose_bib': (6.85, WALL_Y, 0.36),
       'coping_stucco': (6.60, -0.06, 3.25), 'coping_metal': (6.60, -0.06, 2.80),
       'garage_door_plain': (0.0, 0.0, 2.65), 'garage_door_glazed': (2.95, 0.0, 2.65), 'entry_gate_b': (5.20, 0.0, 2.65),
       'porch_light_b': (6.45, WALL_Y, 4.35), 'house_number_plate': (6.45, WALL_Y, 3.85)}
# close views: target in the item's Blender frame (z up, front -y), direction to the camera, lens mm
CLOSE = {'garage_door': [((0.80, 0.0, 0.24), (-0.25, -1, 0.35), 38), ((0.12, 0.0, 0.78), (0.45, -1, 0.15), 38)],
         'entry_gate': [((0.18, 0.0, 1.05), (-0.3, -1, 0.2), 38), ((0.0, 0.0, 0.25), (0.3, -1, 0.45), 38)],
         'rail_level': [((0.0, 0.0, 0.55), (0.35, -1, 0.35), 38)],
         'rail_slope': [((0.0, 0.0, 0.75), (-0.2, -1, 0.3), 30)],
         'rail_post': [((0.0, 0.0, 0.50), (0.4, -1, 0.35), 34)],
         'porch_light': [((0.0, -0.10, 0.0), (0.55, -1, 0.05), 90)],
         'downpipe': [((0.0, -0.04, -1.02), (0.55, -1, 0.3), 55)],
         'gas_meter': [((-0.05, -0.12, 0.55), (0.25, -1, 0.18), 42)],
         'dryer_vent': [((0.0, -0.03, -0.01), (0.55, -1, 0.15), 100)],
         'vent_round': [((0.0, 0.0, 0.0), (0.4, -1, 0.15), 130)],
         'vent_square': [((0.0, 0.0, 0.0), (0.4, -1, 0.15), 110)],
         'hose_bib': [((0.0, -0.09, -0.005), (0.85, -1, 0.3), 130)],
         'coping_stucco': [((0.36, 0.0, 0.06), (-0.45, -1, 0.55), 45)],
         'coping_metal': [((-0.38, 0.0, 0.05), (0.45, -1, 0.55), 45)],
         'garage_door_plain': [((-0.55, 0.0, 0.33), (0.25, -1, 0.3), 36)],
         'garage_door_glazed': [((0.6, 0.0, 1.73), (-0.3, -1, 0.05), 36)],
         'entry_gate_b': [((0.12, 0.0, 1.10), (-0.3, -1, 0.15), 34), ((0.0, 0.0, 0.30), (0.3, -1, 0.4), 38)],
         'porch_light_b': [((0.0, -0.09, 0.0), (0.6, -1, 0.05), 90)],
         'house_number_plate': [((0.0, 0.0, 0.0), (0.35, -1, 0.1), 115)]}


def mat(name, rgb, rough, grain=0.0, scale=40.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*rgb, 1)
    b.inputs['Roughness'].default_value = rough
    return m


def plane(pts, m):
    me = bpy.data.meshes.new('p')
    me.from_pydata(pts, [], [(0, 1, 2, 3)])
    me.materials.append(m)
    o = bpy.data.objects.new('p', me)
    bpy.context.scene.collection.objects.link(o)


def scene(samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.threads_mode = 'FIXED'
    sc.render.threads = 8
    sc.view_settings.view_transform = 'AgX'
    sc.render.image_settings.file_format = 'PNG'
    w = bpy.data.worlds.new('sky')
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes['Background']
    bg.inputs[0].default_value = (0.62, 0.72, 0.88, 1)
    bg.inputs[1].default_value = 0.75
    sun = bpy.data.lights.new('sun', 'SUN')
    sun.energy, sun.angle, sun.color = 2.6, math.radians(6), (1.0, 0.94, 0.85)
    o = bpy.data.objects.new('sun', sun)
    sc.collection.objects.link(o)
    o.rotation_euler = Vector((0.45, 0.62, -0.64)).to_track_quat('-Z', 'Y').to_euler()
    cam = bpy.data.cameras.new('c')
    cam.clip_start = 0.02
    co = bpy.data.objects.new('c', cam)
    sc.collection.objects.link(co)
    sc.camera = co
    return sc, cam, co


def load(item, at):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(OUT, item, item + '.glb'))
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        if o.parent is None:
            o.location = o.location + Vector(at)
    bpy.context.view_layer.update()
    return new


def shoot(sc, co, eye, target, path, res):
    co.location = eye
    co.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat('-Z', 'Y').to_euler()
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print('RENDERED', path, flush=True)


def front(samples):
    sc, cam, co = scene(samples)
    for item, at in LAY.items():
        if os.path.exists(os.path.join(OUT, item, item + '.glb')):
            load(item, at)
    plane([(-6, WALL_Y, 0), (12, WALL_Y, 0), (12, WALL_Y, 7), (-6, WALL_Y, 7)], mat('wall', (0.40, 0.37, 0.31), 0.9))
    plane([(-6, -5, -0.001), (12, -5, -0.001), (12, 5, -0.001), (-6, 5, -0.001)], mat('ground', (0.20, 0.19, 0.175), 0.85))
    cam.type = 'ORTHO'
    cam.ortho_scale = 8.9
    cx = 2.90
    shoot(sc, co, (cx, -12, 3.60), (cx, 0, 2.55), os.path.join(R, 'front.png'), (3400, 2040))


def close(items, samples=28):
    for item in items:
        for k, (tgt, d, lens) in enumerate(CLOSE[item]):
            sc, cam, co = scene(samples)
            # things on a wall get it behind them; things that stand get ground
            wall_item = item in ('porch_light_b', 'house_number_plate', 'porch_light', 'downpipe', 'dryer_vent', 'vent_round', 'vent_square', 'hose_bib', 'gas_meter')
            low = {'porch_light': -1.6, 'porch_light_b': -1.6, 'house_number_plate': -1.4, 'downpipe': -1.32, 'dryer_vent': -0.9, 'vent_round': -0.9, 'vent_square': -0.9, 'hose_bib': -0.45}.get(item, 0.0)
            load(item, (0, 0, 0))
            if wall_item:
                y = 0.0004
                plane([(-3, y, low), (3, y, low), (3, y, 3), (-3, y, 3)], mat('wall', (0.40, 0.37, 0.31), 0.9))
            elif not item.startswith('coping'):
                plane([(-3, 0.09, 0), (3, 0.09, 0), (3, 0.09, 3), (-3, 0.09, 3)], mat('wall', (0.40, 0.37, 0.31), 0.9))
            else:
                plane([(-3, 0.10, -0.6), (3, 0.10, -0.6), (3, 0.10, 0.008), (-3, 0.10, 0.008)], mat('wall', (0.40, 0.37, 0.31), 0.9))
                low = -0.6
            plane([(-3, -3, low - 0.001), (3, -3, low - 0.001), (3, 3, low - 0.001), (-3, 3, low - 0.001)], mat('ground', (0.20, 0.19, 0.175), 0.85))
            cam.lens = lens
            eye = Vector(tgt) + Vector(d).normalized() * 1.0
            shoot(sc, co, eye, tgt, os.path.join(R, f'close_{item}_{k}.png'), (900, 900))


def opened():
    sc, cam, co = scene(20)
    for item, part, move in (('garage_door', 'door', Matrix.Translation((0, 0.031, 1.05))),
                             ('entry_gate', 'leaf', Matrix.Translation((-0.464, -0.022, 0)) @ Matrix.Rotation(math.radians(55), 4, 'Z') @ Matrix.Translation((0.464, 0.022, 0)))):
        at = {'garage_door': (0, 0, 0), 'entry_gate': (2.02, 0, 0)}[item]
        new = load(item, at)
        o = next(o for o in new if o.name.split('.')[0] == part)
        T = Matrix.Translation(at)
        o.matrix_world = T @ move @ T.inverted() @ o.matrix_world
    plane([(-6, -5, -0.001), (8, -5, -0.001), (8, 5, -0.001), (-6, 5, -0.001)], mat('ground', (0.20, 0.19, 0.175), 0.85))
    cam.lens = 45
    shoot(sc, co, (-1.6, -5.2, 2.1), (0.75, 0, 1.05), os.path.join(R, 'open.png'), (1400, 900))


args = sys.argv[sys.argv.index('--') + 1:]
os.makedirs(R, exist_ok=True)
if args[0] == 'front':
    front(int(args[1]) if len(args) > 1 else 24)
elif args[0] == 'close':
    close(args[1:] or list(CLOSE))
else:
    opened()

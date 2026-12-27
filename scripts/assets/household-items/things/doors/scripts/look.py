"""sh blender.sh look.py <tag> <item> [face:light:view ...]   Cycles on the processor.
faces k (knuckle) and f; lights window, dim; views full (1.6 m), knob (0.6 m), foot (0.6 m). item 'slab32' is the old state."""
import bpy, math, os, sys
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T, H = 0.035, 2.015
WIDTH = dict(room_door_32=0.807, room_door_28=0.705, slab32=0.807, slab28=0.705)
lin = lambda r, g, b: tuple(((v / 255 + 0.055) / 1.055) ** 2.4 for v in (r, g, b))


def mat(name, colour, rough):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*colour, 1); b.inputs['Roughness'].default_value = rough
    return m


def box(name, lo, hi, m, bevel=0.0):
    x0, y0, z0 = lo; x1, y1, z1 = hi
    P = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new(name); me.from_pydata(P, [], F); me.materials.append(m)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    if bevel:
        md = o.modifiers.new('b', 'BEVEL'); md.width = bevel; md.segments = 3
    return o


def scene(item):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    base = item.split('_lod')[0]
    W = WIDTH[base]
    if item.startswith('slab'):
        box('slab', (-W / 2, -T, 0), (W / 2, 0, H), mat('slab', (0.6, 0.6, 0.58), 0.5))
    else:
        bpy.ops.import_scene.gltf(filepath=os.path.join(ROOT, 'out', base, f'{item}.glb'))
    wall = mat('wall', lin(176, 164, 140), 0.9); trim = mat('trim', lin(196, 188, 164), 0.42)
    a, top = W / 2 + 0.0035, H + 0.006
    for s in (-1, 1):
        x0, x1 = sorted((s * a, s * 2.6))
        box('wall', (x0, -0.12, 0), (x1, 0.0 - 0.001, 2.75), wall)
        for y0, y1 in ((-0.001, 0.014), (-0.135, -0.12)):
            u, v = sorted((s * (a + 0.006), s * (a + 0.096)))
            box('casing', (u, y0, 0), (v, y1, top + 0.096), trim, 0.004)
    box('over', (-a, -0.12, top), (a, -0.001, 2.75), wall)
    for y0, y1 in ((-0.001, 0.014), (-0.135, -0.12)):
        box('head', (-a - 0.006, y0, top + 0.006), (a + 0.006, y1, top + 0.096), trim, 0.004)
    box('stop_l', (-a, -T - 0.014, 0), (-a + 0.012, -T - 0.002, top), trim, 0.002)
    box('stop_r', (a - 0.012, -T - 0.014, 0), (a, -T - 0.002, top), trim, 0.002)
    box('floor', (-2.6, -3, -0.05), (2.6, 3, -0.004), mat('floor', lin(112, 82, 56), 0.45))
    return W


def light(sgn, kind):
    sc = bpy.context.scene
    for o in [o for o in sc.collection.objects if o.type == 'LIGHT']:
        bpy.data.objects.remove(o)
    w = sc.world or bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes['Background']

    def area(at, aim, size, watts, colour):
        d = bpy.data.lights.new('a', 'AREA'); d.size = size; d.energy = watts; d.color = colour
        o = bpy.data.objects.new('a', d); sc.collection.objects.link(o); o.location = at
        o.rotation_euler = (Vector(aim) - Vector(at)).to_track_quat('-Z', 'Y').to_euler()
    face = 0.0 if sgn > 0 else -T
    if kind == 'window':          # one window well to the side: soft, raking
        bg.inputs['Color'].default_value = (0.80, 0.82, 0.86, 1); bg.inputs['Strength'].default_value = 0.20
        area((1.9 * sgn, face + sgn * 0.75, 1.65), (0, face, 0.95), 0.9, 62, (1.0, 0.96, 0.91))
    else:                         # an evening hall: weak, from all round
        bg.inputs['Color'].default_value = (0.82, 0.80, 0.76, 1); bg.inputs['Strength'].default_value = 0.22
        area((0.1, face + sgn * 1.3, 2.7), (0, face, 0.9), 2.2, 11, (1.0, 0.88, 0.74))


def shoot(W, sgn, view, path):
    sc = bpy.context.scene
    cam = bpy.data.cameras.new('c'); o = bpy.data.objects.new('c', cam); sc.collection.objects.link(o); sc.camera = o
    face = 0.0 if sgn > 0 else -T
    kx = W / 2 - 0.064
    leaf = bpy.data.objects.get('leaf')
    if leaf:            # the leaf's own origin is the hinge axis: turning it about up is what the game does
        leaf.rotation_mode = 'XYZ'; leaf.rotation_euler = (0, 0, math.radians(92 if view == 'open' else 0))
    if view == 'open':
        pos, aim, fov, res = (0.75, 1.7, 1.7), (-0.2, 0.9), 68, (640, 1060)
    elif view == 'full':
        pos, aim, fov, res = (0.22 * sgn, 1.6, 1.52), (0.0, 1.02), 70, (640, 1060)
    elif view == 'knob':
        pos, aim, fov, res = (kx - 0.20, 0.6, 1.24), (kx - 0.09, 0.95), 46, (800, 800)
    else:
        pos, aim, fov, res = (W / 2 - 0.30, 0.6, 0.62), (W / 2 - 0.17, 0.19), 46, (800, 800)
    o.location = (pos[0], face + sgn * pos[1], pos[2])
    o.rotation_euler = (Vector((aim[0], face, aim[1])) - o.location).to_track_quat('-Z', 'Y').to_euler()
    cam.sensor_fit = 'VERTICAL'; cam.angle_y = math.radians(fov); cam.clip_start = 0.05
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 40; sc.cycles.use_denoising = True
    sc.render.threads_mode = 'FIXED'; sc.render.threads = 6
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.view_settings.view_transform = 'Standard'
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(o)


args = sys.argv[sys.argv.index('--') + 1:]
tag, jobs = args[0], args[1:]
cur = None
for job in jobs:
    item, face, kind, view = job.split(':')
    if item != cur:
        W, cur = scene(item), item
    sgn = 1 if face == 'k' else -1
    light(sgn, kind)
    shoot(W, sgn, view, os.path.join(ROOT, 'renders', f'{tag}_{item}_{face}_{kind}_{view}.png'))

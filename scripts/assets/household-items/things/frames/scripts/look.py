"""sh blender.sh look.py <tag> <item>:<face>:<light>:<view>[:lod] ...   Cycles on the processor.
faces F (front wall face, the room the leaf swings into) and B; lights window, dim; views far (1.6 m), latch, hinge, foot, head (0.4 m), open."""
import bpy, math, os, sys
from mathutils import Vector
sys.dont_write_bytecode = True

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOORS = os.path.join(os.path.dirname(ROOT), 'doors', 'out')
WALL, H = 0.12, 2.030
W_ = dict(door_frame_081_a=0.813, door_frame_081_b=0.813, door_frame_071=0.711, door_frame_092=0.920, door_frame_100=1.0, door_frame_180=1.8)
LEAF = dict(door_frame_081_a='room_door_32', door_frame_081_b='room_door_32', door_frame_071='room_door_28')
lin = lambda r, g, b: tuple(((v / 255 + 0.055) / 1.055) ** 2.4 for v in (r, g, b))


def mat(name, colour, rough):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*colour, 1); b.inputs['Roughness'].default_value = rough
    return m


def box(name, lo, hi, m):
    x0, y0, z0 = lo; x1, y1, z1 = hi
    P = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new(name); me.from_pydata(P, [], F); me.materials.append(m)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    return o


def scene(item, lod):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    W = W_[item]
    bpy.ops.import_scene.gltf(filepath=os.path.join(ROOT, 'out', item, item + ('_' + lod if lod else '') + '.glb'))
    wall = mat('wall', lin(176, 164, 140), 0.9); skirt = mat('skirt', lin(188, 180, 158), 0.4)
    a = W / 2
    for s in (-1, 1):
        x0, x1 = sorted((s * a, s * 2.6))
        box('wall', (x0, -WALL, 0), (x1, 0.0, 2.75), wall)
        u, v = sorted((s * (a + 0.030), s * 2.6))
        box('skirt', (u, 0.0, 0), (v, 0.018, 0.083), skirt)
        box('skirt', (u, -WALL - 0.018, 0), (v, -WALL, 0.083), skirt)
    box('over', (-a, -WALL, H), (a, 0.0, 2.75), wall)
    box('floor', (-3, -3, -0.05), (3, 3, -0.0005), mat('floor', lin(112, 82, 56), 0.45))
    box('far', (-3, -2.6, 0), (3, -2.55, 2.75), mat('far', lin(150, 140, 120), 0.9))
    leaf = LEAF.get(item)
    if leaf:
        before = set(bpy.data.objects)
        for part in ('leaf', 'hinges'):
            bpy.ops.import_scene.gltf(filepath=os.path.join(DOORS, leaf, f'{leaf}__{part}.glb'))
        for o in set(bpy.data.objects) - before:
            o.name = 'door_' + o.name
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
    face = 0.0 if sgn > 0 else -WALL
    if kind == 'window':
        bg.inputs['Color'].default_value = (0.80, 0.82, 0.86, 1); bg.inputs['Strength'].default_value = 0.20
        area((-1.9, face + sgn * 0.85, 1.65), (0, face, 0.95), 0.9, 62, (1.0, 0.96, 0.91))
    else:
        bg.inputs['Color'].default_value = (0.82, 0.80, 0.76, 1); bg.inputs['Strength'].default_value = 0.22
        area((0.1, face + sgn * 1.3, 2.7), (0, face, 0.9), 2.2, 11, (1.0, 0.88, 0.74))


def shoot(W, sgn, view, path):
    sc = bpy.context.scene
    cam = bpy.data.cameras.new('c'); o = bpy.data.objects.new('c', cam); sc.collection.objects.link(o); sc.camera = o
    face = 0.0 if sgn > 0 else -WALL
    leaf = bpy.data.objects.get('door_leaf')
    if leaf:                       # the leaf's origin is the hinge axis
        leaf.rotation_mode = 'XYZ'; leaf.rotation_euler = (0, 0, math.radians(92 if view in ('open', 'strike') else 0))
    s = sgn                        # +x of the item is on the viewer's left from the front
    res = (640, 640)
    if view == 'far':
        dist = 1.6 if W < 1.2 else 2.35
        pos, aim, fov, res = (0.15, dist, 1.55), (0.0, 0.0, 1.07), 74 if W < 1.2 else 62, (640, 1000) if W < 1.2 else (1000, 1000)
    elif view == 'open':
        pos, aim, fov, res = (0.75, 1.7, 1.7), (-0.2, 0.0, 0.9), 70, (640, 1000)
    elif view == 'latch':
        pos, aim, fov = (W / 2 - 0.27, 0.34, 1.22), (W / 2 + 0.005, -0.02, 0.98), 52
    elif view == 'strike':
        pos, aim, fov = (W / 2 - 0.34, 0.20, 1.12), (W / 2, -0.030, 0.93), 30
    elif view == 'hinge':
        pos, aim, fov = (-W / 2 + 0.26, 0.34, 1.20), (-W / 2 - 0.01, 0.0, 1.05), 50
    elif view == 'foot':
        pos, aim, fov = (W / 2 - 0.24, 0.36, 0.40), (W / 2 + 0.01, -0.01, 0.10), 50
    else:
        pos, aim, fov = (W / 2 - 0.20, 0.36, 1.82), (W / 2 + 0.015, 0.0, 2.04), 46
    o.location = (pos[0], face + sgn * pos[1], pos[2])
    o.rotation_euler = (Vector((aim[0], face + sgn * aim[1], aim[2])) - o.location).to_track_quat('-Z', 'Y').to_euler()
    cam.sensor_fit = 'VERTICAL'; cam.angle_y = math.radians(fov); cam.clip_start = 0.02
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 32; sc.cycles.use_denoising = True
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
    item, face, kind, view, *lod = job.split(':')
    lod = lod[0] if lod else ''
    if (item, lod) != cur:
        W, cur = scene(item, lod), (item, lod)
    sgn = 1 if face == 'F' else -1
    light(sgn, 'dim' if view == 'strike' else kind)
    shoot(W, sgn, view, os.path.join(ROOT, 'renders', f'{tag}_{item}{"_" + lod if lod else ""}_{face}_{kind}_{view}.png'))

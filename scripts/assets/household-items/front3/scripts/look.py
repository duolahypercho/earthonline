"""blender -b ... --python look.py -- <tag> <item> [view:colour ...]
views: full (street, 1.6 m), hall (1.6 m), lock, foot, ilock. colours: red, cream, green. Cycles on the processor, sky only, under a porch."""
import bpy, math, os, sys
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
F3 = os.path.dirname(HERE)
tag, item, jobs = (lambda a: (a[0], a[1], a[2:]))(sys.argv[sys.argv.index('--') + 1:])
lin = lambda r, g, b: tuple(((v / 255 + 0.055) / 1.055) ** 2.4 for v in (r, g, b))
COL = dict(red=(0.09, 0.02, 0.02), cream=lin(226, 214, 182), green=(0.022, 0.060, 0.038))
CASING = os.path.join(F3, 'out', 'front_door_casing', 'front_door_casing.glb')


def plain(name, colour, pts, rough=0.85):
    me = bpy.data.meshes.new(name)
    me.from_pydata(pts, [], [tuple(range(len(pts)))])
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*colour, 1); b.inputs['Roughness'].default_value = rough
    me.materials.append(m)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, me))


def load(path, colour, at):
    before = set(bpy.data.objects)
    mats = set(bpy.data.materials)
    bpy.ops.import_scene.gltf(filepath=path)
    for o in set(bpy.data.objects) - before:
        if o.parent is None:
            o.location += Vector(at)
    for m in set(bpy.data.materials) - mats:
        nt = m.node_tree
        b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
        if 'clear-glass' in m.name:
            b.inputs['Alpha'].default_value = 0.22
            continue
        if not m.name.startswith('paint:') or not b.inputs['Base Color'].is_linked:
            continue
        src = b.inputs['Base Color'].links[0].from_socket
        n = nt.nodes.new('ShaderNodeVectorMath'); n.operation = 'MULTIPLY'
        nt.links.new(src, n.inputs[0]); n.inputs[1].default_value = colour
        nt.links.new(n.outputs[0], b.inputs['Base Color'])


def render(view, colour, path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    casing = os.path.exists(CASING)
    X0, Z0 = -0.47, 0.02
    load(os.path.join(F3, 'out', item, f'{item}.glb'), COL[colour], (X0, 0, Z0))
    wall, trim = lin(196, 178, 158), lin(206, 199, 180)
    if casing:
        load(CASING, lin(228, 220, 196), (0, 0, 0))
    y = -0.05
    for sx in (-1, 1):
        plain('board', trim, [(sx * 0.48, y, 0), (sx * 0.76, y, 0), (sx * 0.76, y, 2.132), (sx * 0.48, y, 2.132)])
        plain('wall', wall, [(sx * 0.76, y, 0), (sx * 2.5, y, 0), (sx * 2.5, y, 2.7), (sx * 0.76, y, 2.7)])
        plain('hallwall', lin(186, 180, 166), [(sx * 0.48, 0.05, 0), (sx * 2.5, 0.05, 0), (sx * 2.5, 0.05, 2.7), (sx * 0.48, 0.05, 2.7)])
    plain('head', trim, [(-0.48, y, 2.062), (0.48, y, 2.062), (0.48, y, 2.132), (-0.48, y, 2.132)])
    plain('hallhead', lin(186, 180, 166), [(-0.48, 0.05, 1.98), (0.48, 0.05, 1.98), (0.48, 0.05, 2.7), (-0.48, 0.05, 2.7)])
    plain('over', wall, [(-0.76, y, 2.132), (0.76, y, 2.132), (0.76, y, 2.7), (-0.76, y, 2.7)])
    plain('landing', lin(150, 140, 128), [(-2.5, -2.6, -0.001), (2.5, -2.6, -0.001), (2.5, -0.02, -0.001), (-2.5, -0.02, -0.001)])
    plain('floor', lin(120, 90, 62), [(-2.5, -0.02, -0.001), (2.5, -0.02, -0.001), (2.5, 2.6, -0.001), (-2.5, 2.6, -0.001)], 0.6)
    inside = view in ('hall', 'ilock')
    if inside:          # a room: ceiling and a window's worth of light from one side
        plain('ceil', lin(200, 196, 188), [(-2.5, 0.05, 2.7), (2.5, 0.05, 2.7), (2.5, 1.2, 2.7), (-2.5, 1.2, 2.7)])
    else:               # porch roof: soft shade
        plain('dim', (0.02, 0.018, 0.015), [(-0.7, 0.45, 0), (0.7, 0.45, 0), (0.7, 0.45, 2.3), (-0.7, 0.45, 2.3)])
        plain('porch', lin(180, 170, 152), [(-1.3, -0.9, 2.5), (1.3, -0.9, 2.5), (1.3, -0.05, 2.5), (-1.3, -0.05, 2.5)])
    w = bpy.data.worlds.new('sky'); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = (0.78, 0.85, 1.0, 1)
    bg.inputs['Strength'].default_value = 0.85
    # one broad soft source from the upper left, as the open sky beside a porch gives
    a = bpy.data.lights.new('a', 'AREA'); a.size = 1.6; a.energy = 30; a.color = (1.0, 0.96, 0.9)
    lo = bpy.data.objects.new('a', a); sc.collection.objects.link(lo)
    lo.location = (-1.8, 1.7 if inside else -1.7, 2.1)
    lo.rotation_euler = (Vector((0, 0, 0.9)) - lo.location).to_track_quat('-Z', 'Y').to_euler()
    cam = bpy.data.cameras.new('c'); o = bpy.data.objects.new('c', cam); sc.collection.objects.link(o); sc.camera = o
    side = 1 if inside else -1
    res = (760, 1240)
    if view in ('full', 'hall'):
        pos, aim, fov = (0.25, side * 1.6, 1.50), (0.0, 0, 1.03), 68
    elif view == 'lock':
        pos, aim, fov, res = (0.12, -0.72, 1.30), (0.29, 0, 0.98), 46, (900, 900)
    elif view == 'ilock':
        pos, aim, fov, res = (0.12, 0.72, 1.30), (0.20, 0, 0.98), 52, (900, 900)
    else:
        pos, aim, fov, res = (-0.1, -0.85, 0.75), (0.05, 0, 0.22), 48, (900, 900)
    o.location = pos
    o.rotation_euler = (Vector(aim) - o.location).to_track_quat('-Z', 'Y').to_euler()
    cam.sensor_fit = 'VERTICAL'; cam.angle_y = math.radians(fov)
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 48; sc.cycles.use_denoising = True
    sc.render.threads_mode = 'FIXED'; sc.render.threads = 6
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.view_settings.view_transform = 'Standard'
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


for job in jobs:
    view, colour = job.split(':')
    render(view, colour, os.path.join(F3, 'renders', f'{tag}_{item}_{view}_{colour}.png'))

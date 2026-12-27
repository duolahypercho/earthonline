"""Level 1, old (installed) beside new, soft shade (sky, no sun), processor Cycles.
blender -b ... --python look.py -- <tag> <lamps|rail|close>"""
import bpy, bmesh, math, os, sys
from mathutils import Vector

F4 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = os.path.join(os.path.dirname(F4), 'front', 'out')
NEW = os.path.join(F4, 'out')
tag, what = sys.argv[sys.argv.index('--') + 1:][:2]


def flat(name, rgb, rough=0.9):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*rgb, 1)
    b.inputs['Roughness'].default_value = rough
    return m


def quad(pts, m):
    me = bpy.data.meshes.new('p')
    me.from_pydata(pts, [], [(0, 1, 2, 3)])
    me.materials.append(m)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new('p', me))


def scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 32
    sc.cycles.use_denoising = True
    sc.render.threads_mode = 'FIXED'
    sc.render.threads = 6
    sc.view_settings.view_transform = 'AgX'
    w = bpy.data.worlds.new('sky')
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes['Background']
    bg.inputs[0].default_value = (0.66, 0.74, 0.9, 1)
    bg.inputs[1].default_value = 1.15
    return sc


def put(path, at, clip=None):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    bpy.context.view_layer.update()
    for o in new:
        if o.type != 'MESH':
            continue
        o.data.transform(o.matrix_world)
        o.parent = None
        o.matrix_world.identity()
        if clip:                              # as the game cuts a run's piece
            bm = bmesh.new()
            bm.from_mesh(o.data)
            for x, n, outer in ((-clip, -1, True), (clip, 1, True)):
                bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(x, 0, 0), plane_no=(n, 0, 0), clear_outer=outer)
            bm.to_mesh(o.data)
            bm.free()
        o.location = at


def shoot(name, eye, to, fov, w, h):
    sc = bpy.context.scene
    cam = bpy.data.cameras.new('c')
    cam.angle = math.radians(fov)
    o = bpy.data.objects.new('c', cam)
    sc.collection.objects.link(o)
    o.location = eye
    o.rotation_euler = (Vector(to) - Vector(eye)).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = o
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.filepath = os.path.join(F4, 'renders', f'{tag}_{name}.png')
    bpy.ops.render.render(write_still=True)


def path(root, item):
    return os.path.join(root, item, f'{item}_lod1.glb')


for age, root in (('old', OLD), ('new', NEW)):
    if what == 'rail':
        scene()
        stucco, conc = flat('s', (0.45, 0.30, 0.24)), flat('t', (0.22, 0.21, 0.19))
        S, P = 0.713740458, 1.048
        for i in range(5):
            put(path(root, 'rail_slope'), (i * P, 0, i * P * S), clip=0.524)
        put(path(root, 'rail_post'), (-0.524, 0, 0))
        put(path(root, 'rail_post'), (4.5 * P, 0, 5 * P * S))
        for i in range(20):                       # treads under the rail
            x0 = -0.524 + i * 0.262
            z = i * 0.187                    # the tread's front edge is on the rail's line
            quad([(x0, -0.06, z), (x0 + 0.262, -0.06, z), (x0 + 0.262, 0.7, z), (x0, 0.7, z)], conc)
            quad([(x0, -0.06, z - 0.187), (x0, 0.7, z - 0.187), (x0, 0.7, z), (x0, -0.06, z)], conc)
            quad([(x0, -0.06, -0.3), (x0 + 0.262, -0.06, -0.3), (x0 + 0.262, -0.06, z), (x0, -0.06, z)], conc)
        quad([(-3, 0.7, -1), (8, 0.7, -1), (8, 0.7, 7), (-3, 0.7, 7)], stucco)
        quad([(-4, -5, -0.3), (9, -5, -0.3), (9, 0.7, -0.3), (-4, 0.7, -0.3)], conc)
        shoot(f'rail4m_{age}', (2.1, -4.6, 2.9), (2.1, 0, 2.35), 66, 1200, 900)
        shoot(f'rail2m_{age}', (1.0, -1.75, 2.0), (1.55, 0, 1.75), 55, 1200, 900)
        shoot(f'raild_{age}', (0.75, -0.75, 1.55), (1.15, 0, 1.3), 48, 900, 900)
    else:
        for item in ('porch_light', 'porch_light_b'):
            scene()
            quad([(-2, 0, -2), (2, 0, -2), (2, 0, 2), (-2, 0, 2)], flat('s', (0.45, 0.30, 0.24)))
            quad([(-3, -5, -1.6), (3, -5, -1.6), (3, 0, -1.6), (-3, 0, -1.6)], flat('g', (0.2, 0.19, 0.17)))
            put(path(root, item), (0, 0, 0))
            # fov chosen so the lamp fills the frame: a crop of what stands at 2 m and 4 m
            shoot(f'{item}_2m_{age}', (0.75, -1.83, -0.35), (0, -0.09, 0), 13, 600, 700)
            shoot(f'{item}_4m_{age}', (-1.2, -3.75, -0.9), (0, -0.09, 0), 9, 300, 350)

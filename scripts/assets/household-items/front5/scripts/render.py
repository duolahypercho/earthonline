"""15 steps of level 1 laid as the game will, between two plain pinkish walls, soft shade from the front.
sh blender.sh render.py <tag> [terrazzo|concrete] ...   -> ../renders/<tag>_<kind>_{street,up,close}.png and <tag>_<kind>_sheet.jpg"""
import bpy, math, os, sys
import numpy as np
from mathutils import Vector

F5 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(F5, 'renders')
argv = sys.argv[sys.argv.index('--') + 1:]
tag, kinds = argv[0], argv[1:] or ['terrazzo', 'concrete']
RISE, GOING, WIDTH, N = 0.185, 0.264, 1.54, 15
lin = lambda c: tuple(((v / 255 + 0.055) / 1.055) ** 2.4 for v in c)


def flat(name, colour, rough=0.8):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*colour, 1); b.inputs['Roughness'].default_value = rough
    return m


def box(lo, hi, m):
    x0, y0, z0 = lo; x1, y1, z1 = hi
    v = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me = bpy.data.meshes.new('b'); me.from_pydata(v, [], f); me.materials.append(m)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new('b', me))


def scene(kind):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    item = f'front_step_{kind}'
    bpy.ops.import_scene.gltf(filepath=f'{F5}/out/{item}/{item}_lod1.glb')
    src = next(o for o in bpy.data.objects if o.type == 'MESH')
    base = src.matrix_world.copy()
    slides = np.random.default_rng(5).uniform(-0.52, 0.52, N)
    under = flat('under', lin((150, 143, 128)))
    for i in range(N):
        o = src.copy()
        sc.collection.objects.link(o)
        o.matrix_world = base
        o.location = Vector((float(slides[i]), GOING * i, RISE * (i + 1))) + base.translation
        box((-WIDTH / 2, GOING * i, -0.02), (WIDTH / 2, GOING * i + GOING + 0.01, RISE * (i + 1) - 0.0005), under)
    bpy.data.objects.remove(src)
    wall = flat('wall', lin((0xcd, 0xb3, 0xa8)), 0.9)
    top = GOING * N
    for s in (-1, 1):
        box((min(s * WIDTH / 2, s * 1.7), -0.05, 0), (max(s * WIDTH / 2, s * 1.7), top + 1.4, 4.6), wall)
    box((-WIDTH / 2, top, -0.02), (WIDTH / 2, top + 1.2, RISE * N - 0.001), under)
    box((-WIDTH / 2, top + 1.2, 0), (WIDTH / 2, top + 1.3, 5.4), flat('frame', lin((205, 198, 182))))
    box((-0.45, top + 1.18, RISE * N), (0.45, top + 1.2, RISE * N + 2.05), flat('door', lin((105, 40, 36)), 0.45))
    box((-9, -9, -0.1), (9, 0, -0.002), flat('walk', lin((138, 135, 128))))
    w = bpy.data.worlds.new('sky'); sc.world = w; w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes['Background']
    tc = nt.nodes.new('ShaderNodeTexCoord'); sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(tc.outputs['Generated'], sep.inputs[0])
    mr = nt.nodes.new('ShaderNodeMapRange'); nt.links.new(sep.outputs['Y'], mr.inputs['Value'])
    mr.inputs['From Min'].default_value, mr.inputs['From Max'].default_value = -1, 1
    mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'
    nt.links.new(mr.outputs[0], mix.inputs[0])
    mix.inputs[6].default_value = (1.5, 1.55, 1.65, 1); mix.inputs[7].default_value = (0.55, 0.56, 0.6, 1)   # brighter toward the street
    nt.links.new(mix.outputs[2], bg.inputs['Color'])
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 40; sc.cycles.use_denoising = True
    sc.render.threads_mode = 'FIXED'; sc.render.threads = 6
    sc.view_settings.view_transform = 'Standard'
    sc.view_settings.exposure = 0.15
    cam = bpy.data.cameras.new('c'); c = bpy.data.objects.new('c', cam); sc.collection.objects.link(c); sc.camera = c
    return sc, c


VIEWS = {'street': ((0.12, -3.0, 1.6), (0.0, 1.4, 1.15), 40, (900, 1100)),
         'up': ((-0.05, GOING * 5.5, RISE * 7 + 1.6), (0.02, GOING * 10.2, RISE * 10), 30, (900, 1100)),
         'close': ((0.22, -0.55, 1.28), (0.0, GOING * 2.2, RISE * 3), 40, (900, 1100))}


def read(path, height):
    im = bpy.data.images.load(path)
    im.colorspace_settings.name = 'Non-Color'
    w, h = im.size
    nw = int(round(w * height / h))
    im.scale(nw, height)
    a = np.empty(nw * height * 4, np.float32); im.pixels.foreach_get(a)
    return a.reshape(height, nw, 4)


def sheet(paths, out, height=1100):
    parts = []
    for p in paths:
        parts += [read(p, height), np.ones((height, 10, 4), np.float32)]
    a = np.concatenate(parts[:-1], 1)
    im = bpy.data.images.new('s', a.shape[1], a.shape[0], alpha=True)
    im.pixels.foreach_set(a.astype(np.float32).ravel())
    im.filepath_raw = out; im.file_format = 'JPEG'
    im.save()
    print('SHEET', out)


for kind in kinds:
    for view, (eye, at, lens, res) in VIEWS.items():
        sc, c = scene(kind)
        c.data.lens = lens
        c.location = eye
        c.rotation_euler = (Vector(at) - c.location).to_track_quat('-Z', 'Y').to_euler()
        sc.render.resolution_x, sc.render.resolution_y = res
        sc.render.filepath = f'{R}/{tag}_{kind}_{view}.png'
        bpy.ops.render.render(write_still=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    real = f'{F5}/refs/ref_006.jpg' if kind == 'terrazzo' else f'{F5}/refs/ref_026.jpg'
    sheet([f'{R}/{tag}_{kind}_{v}.png' for v in VIEWS] + [real], f'{R}/{tag}_{kind}_sheet.jpg')

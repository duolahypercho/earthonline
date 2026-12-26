"""Cycles on the processor, 4 threads: the living floor from 1.6 m with a window at its front end, a plan view,
a close view from 0.5 m, and one view beside the reference photo at the same board size. render.py [view ...]"""
import bpy, os, sys, math, json
import numpy as np
from mathutils import Vector
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

meta = json.load(open(f'{OUT}/floor_oak_living/floor_oak_living.meta.json'))
_r = meta['parts_plan_xy']['living']
WD, LN = _r[2] - _r[0], _r[3] - _r[1]

def scene(res, samples=48):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=f'{OUT}/floor_oak_living/floor_oak_living.glb')
    S = bpy.context.scene
    S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = samples; S.cycles.use_denoising = True
    S.render.threads_mode = 'FIXED'; S.render.threads = 4
    S.render.resolution_x, S.render.resolution_y = res
    S.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True
    bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND')
    bg.inputs[0].default_value = (0.55, 0.62, 0.75, 1); bg.inputs[1].default_value = 0.25
    return S

def plain(name, rgb, rough=0.9):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*rgb, 1); b.inputs['Roughness'].default_value = rough
    return m

def box(x0, x1, y0, y1, z0, z1, mat):
    bpy.ops.mesh.primitive_cube_add(location=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    o = bpy.context.object; o.scale = ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)
    o.data.materials.append(mat)

def room():
    """bare walls in the plan's paint, the front one open where the window is."""
    wall = plain('wall', (0.53, 0.52, 0.50)); base = plain('base', (0.6, 0.58, 0.53), 0.45)
    a, b = WD / 2 + 0.001, LN / 2 + 0.001
    box(-a - 0.1, -a, -b - 0.1, b + 0.1, 0, 2.67, wall); box(a, a + 0.1, -b - 0.1, b + 0.1, 0, 2.67, wall)
    box(-a, a, b, b + 0.1, 0, 2.67, wall)
    box(-a, -0.9, -b - 0.1, -b, 0, 2.67, wall); box(0.9, a, -b - 0.1, -b, 0, 2.67, wall)
    box(-0.9, 0.9, -b - 0.1, -b, 0, 0.55, wall); box(-0.9, 0.9, -b - 0.1, -b, 2.55, 2.67, wall)
    box(-a, a, -b, b, 2.67, 2.75, wall)
    for q in ((-a, -a + 0.016, -b, b), (a - 0.016, a, -b, b), (-a, a, b - 0.016, b), (-a, a, -b, -b + 0.016)):
        box(*q, 0, 0.083, base)

def area(loc, at, sx, sy, power, color):
    L = bpy.data.lights.new('a', 'AREA'); L.shape = 'RECTANGLE'; L.size = sx; L.size_y = sy; L.energy = power; L.color = color
    o = bpy.data.objects.new('a', L); bpy.context.scene.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()

def window():
    area((0, -LN / 2 - 0.06, 1.55), (0, 0, 0.6), 1.75, 1.95, 95, (1.0, 0.93, 0.84))     # late afternoon through the bay
    area((0.3, 0.6, 2.6), (0.3, 0.6, 0), 1.6, 1.6, 12, (1.0, 0.96, 0.92))               # what the room throws back

def camera(loc, at, lens):
    c = bpy.data.cameras.new('c'); c.lens = lens; c.clip_start = 0.02
    o = bpy.data.objects.new('c', c); bpy.context.scene.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.camera = o
    return o

def shot(path):
    bpy.context.scene.render.image_settings.file_format = 'JPEG'
    bpy.context.scene.render.image_settings.quality = 93
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)

os.makedirs(R, exist_ok=True)
want = args() or ['eye', 'plan', 'close', 'ref']
if 'eye' in want:
    scene((1800, 1125)); room(); window()
    camera((1.55, 2.35, 1.6), (-0.35, -0.6, 0.0), 22); shot(f'{R}/living_eye.jpg')
if 'plan' in want:
    S = scene((1200, 1320), 16)
    area((-2.0, -2.0, 3.0), (0, 0, 0), 3, 3, 90, (1, 0.97, 0.94)); area((2.0, 2.0, 3.0), (0, 0, 0), 3, 3, 70, (0.94, 0.96, 1))
    cam = camera((0, 0, 5), (0, 0, 0), 50); cam.rotation_euler = (0, 0, 0)
    cam.data.type = 'ORTHO'; cam.data.ortho_scale = LN * 1.02; shot(f'{R}/living_plan.jpg')
if 'close' in want:
    scene((1600, 1000), 64); room(); window()
    at = Vector((-0.95, 0.9, 0.002))                                  # on the walked way in
    d = Vector((0.22, 0.66, 0.72)).normalized()
    camera(at + d * 0.5, at, 30); shot(f'{R}/living_close_05m.jpg')
if 'ref' in want:
    scene((1600, 1200), 64); room()
    area((1.9, -0.6, 2.0), (-0.3, 0.4, 0), 1.2, 1.2, 60, (1.0, 0.92, 0.82)); area((-1.2, 1.8, 2.4), (0, 0.5, 0), 1.6, 1.6, 32, (0.97, 0.97, 1.0))
    # the photo: about 57 mm board = 60 px of 1600 (slant 1.5 m), boards running up and to the left
    eye = Vector((0.0, -0.4, 0.98)); yaw = math.radians(-27); pitch = math.radians(33)
    fwd = Vector((math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), -math.sin(pitch)))
    camera(eye, eye + fwd, 35); shot(f'{W}/ref_render.jpg')
    ref = load(os.path.join(ROOT, 'refs', 'photos', 'g_kitchen', 'c8267168.jpg'))
    mine = load(f'{W}/ref_render.jpg')
    a = ref[600:1200, 0:700]; b = mine[600:1200, 0:700]
    both = np.ones((600, 1412, 3), np.float32); both[:, :700] = a; both[:, 712:] = b
    save(f'{R}/beside_reference.jpg', resize(both, 2118, 900), 93)
    print('mean sRGB of floor: photo', np.round(a[250:, :500].mean((0, 1)) * 255), 'render', np.round(b[250:, :500].mean((0, 1)) * 255))
if 'eye' in want:
    # the first round's picture and this one, same camera and light: old on the left
    old = load(f'{R}/round1/living_eye.jpg'); new = load(f'{R}/living_eye.jpg')
    h, w = old.shape[:2]
    pair = np.ones((h, 2 * w + 16, 3), np.float32); pair[:, :w] = old; pair[:, w + 16:] = new
    save(f'{R}/living_eye_old_new.jpg', resize(pair, (2 * w + 16) * 2 // 3, h * 2 // 3), 93)
print('RENDERED', want)

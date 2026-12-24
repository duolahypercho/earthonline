"""bl.sh look.py <item> <round> [samples] : the item on a stand-in of its furniture, from standing height and near,
beside a real photograph.  Writes work/look/<item>_r<round>.jpg"""
import bpy, math, os, sys, json
import numpy as np
from mathutils import Vector
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import klib
from klib import build

a = sys.argv[sys.argv.index('--') + 1:]
item, rnd = a[0], a[1]
samples = int(a[2]) if len(a) > 2 else 48
KIT = klib.KIT; TEAM = klib.TEAM
PH = TEAM + '/refs/photos/g_kitchen/'
# (photo, crop x0 y0 x1 y1 as shares)
REF = dict(things_counter_back=(PH + 'l141614110.jpg', (0.42, 0.40, 0.66, 0.56)),
           toaster_two_slot=(PH + 'l141614110.jpg', (0.45, 0.40, 0.68, 0.55)),
           things_sink_side=(PH + 'l141614100.jpg', (0.50, 0.15, 0.80, 0.45)),
           things_beside_stove=(PH + 'c25480823.jpg', (0.66, 0.40, 0.90, 0.62)),
           things_cutting_board=(KIT + '/work/refs/toaster_1.jpg', (0, 0, 1, 1)),
           papers_magnets_panel=(PH + 'c25480823.jpg', (0.0, 0.22, 0.12, 0.85)),
           bin_swing_top=(PH + 'c33633769.jpg', (0.40, 0.45, 0.75, 1.0)),
           mat_woven_small=(PH + 'c9612857.jpg', (0.55, 0.65, 1.0, 1.0)))

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
meta = json.load(open(f'{klib.OUT}/{item}/{item}.meta.json'))


def mat(name, col, rough, metal=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal
    return m


def box(lo, hi, m, bevel=0.003):
    x0, y0, z0 = lo; x1, y1, z1 = hi
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new('b'); me.from_pydata(v, [], f); me.materials.append(m)
    o = bpy.data.objects.new('b', me); sc.collection.objects.link(o)
    md = o.modifiers.new('bv', 'BEVEL'); md.width = bevel; md.segments = 2
    return o


mount = meta['mount']
counter = item not in ('bin_swing_top', 'mat_woven_small', 'papers_magnets_panel')
floor_m = mat('floor', (0.17, 0.14, 0.11), 0.5)
wall_m = mat('wall', (0.55, 0.50, 0.38), 0.7)
box((-3, -3, -0.05), (3, 3, 0.0), floor_m)
bpy.ops.import_scene.gltf(filepath=f'{klib.OUT}/{item}/{item}.glb')
objs = [o for o in bpy.context.selected_objects if o.type == 'MESH']
size = meta['size_m']
if counter:
    top = 0.914
    box((-1.2, -0.33, top - 0.038), (1.2, 0.305, top), mat('laminate', (0.52, 0.49, 0.41), 0.34))
    box((-1.2, 0.287, top), (1.2, 0.305, top + 0.10), mat('splash', (0.52, 0.49, 0.41), 0.34))
    box((-1.2, -0.30, 0.0), (1.2, 0.30, top - 0.038), mat('cab', (0.10, 0.05, 0.022), 0.45))
    box((-1.5, 0.305, 0.0), (1.5, 0.35, 2.4), wall_m)
    y = 0.287 - 0.004 - meta['bounds_max_model'][1]
    if item == 'things_cutting_board':
        y = -0.08
        bpy.ops.import_scene.gltf(filepath=f'{klib.ITEMS}/cutting_board_wood/cutting_board_wood.glb')
        for o in bpy.context.selected_objects:
            if o.parent is None: o.location = o.location + Vector((0, y, top))
        top += 0.037
    if item == 'toaster_two_slot': y = 0.305 - 0.14
    at = Vector((0, y, top))
elif mount == 'wall':
    at = Vector((0, 0, 1.15))
    box((-0.45, 0.0, 0.0), (0.45, 0.6, 1.75), mat('fridge', (0.62, 0.62, 0.58), 0.28))
else:
    at = Vector((0, 0, 0))
    box((-1.5, 0.35, 0.0), (1.5, 0.4, 2.4), wall_m)
    box((0.78, -0.25, 0.0), (1.4, 0.35, 0.876), mat('cab', (0.10, 0.05, 0.022), 0.45))
for o in bpy.context.scene.objects:
    if o in objs and o.parent is None:
        o.location = o.location + at

sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = samples; sc.cycles.use_denoising = True
sc.render.threads_mode = 'FIXED'; sc.render.threads = 4
sc.view_settings.view_transform = 'AgX'
w = bpy.data.worlds.new('sky'); sc.world = w; w.use_nodes = True
bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.62, 0.66, 0.72, 1); bg.inputs[1].default_value = 0.55
sun = bpy.data.lights.new('sun', 'SUN'); sun.energy = 2.2; sun.angle = math.radians(4); sun.color = (1.0, 0.86, 0.66)
o = bpy.data.objects.new('sun', sun); sc.collection.objects.link(o); o.rotation_euler = (math.radians(55), 0, math.radians(-48))
al = bpy.data.lights.new('win', 'AREA'); al.energy = 30; al.size = 0.55; al.color = (0.85, 0.9, 1.0)
o = bpy.data.objects.new('win', al); sc.collection.objects.link(o); o.location = (-1.1, -1.25, 1.75)
o.rotation_euler = (Vector((0, 0, 0.9)) - Vector((-1.1, -1.25, 1.75))).to_track_quat('-Z', 'Y').to_euler()


def shot(path, target, eye, fov, res):
    cam = bpy.data.cameras.new('c'); cam.angle = math.radians(fov); cam.clip_start = 0.02
    o = bpy.data.objects.new('c', cam); sc.collection.objects.link(o); o.location = eye
    o.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = o; sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(o)


c = at + Vector((0, 0, size['height'] * 0.4 if mount != 'wall' else 0))
tmp = f'{klib.WORK}/look/_{item}'
if mount == 'wall':
    shot(tmp + '_eye.png', c, Vector((0.55, -1.45, 1.60)), 50, (960, 960))
    shot(tmp + '_near.png', c + Vector((0, 0, 0.17)), c + Vector((0.28, -0.6, 0.32)), 50, (960, 960))
else:
    eye = Vector((0.45, at.y - 1.25, 1.60))
    shot(tmp + '_eye.png', c, eye, 50, (960, 960))
    dist = max(0.6, max(size['x'], size['y']) * 1.25, size['height'] * 1.8)
    shot(tmp + '_near.png', c, c + Vector((0.22, -0.74, 0.63)).normalized() * dist, 50, (960, 960))


def fit(p, W, H, crop=(0, 0, 1, 1)):
    im = build.load_px(p)[..., :3]
    h, w = im.shape[:2]
    im = im[int(crop[1] * h):int(crop[3] * h), int(crop[0] * w):int(crop[2] * w)]
    h, w = im.shape[:2]
    k = min(W / w, H / h)
    nw, nh = int(w * k), int(h * k)
    xs = np.clip((np.arange(nw) + 0.5) / k - 0.5, 0, w - 1); ys = np.clip((np.arange(nh) + 0.5) / k - 0.5, 0, h - 1)
    x0 = xs.astype(int); y0 = ys.astype(int); x1 = np.minimum(x0 + 1, w - 1); y1 = np.minimum(y0 + 1, h - 1)
    fx = (xs - x0)[None, :, None]; fy = (ys - y0)[:, None, None]
    r = (im[y0][:, x0] * (1 - fx) + im[y0][:, x1] * fx) * (1 - fy) + (im[y1][:, x0] * (1 - fx) + im[y1][:, x1] * fx) * fy
    canvas = np.full((H, W, 3), 0.12, np.float32)
    canvas[(H - nh) // 2:(H - nh) // 2 + nh, (W - nw) // 2:(W - nw) // 2 + nw] = r
    return canvas


photo, crop = REF[item]
top_row = np.concatenate([fit(tmp + '_near.png', 960, 960), fit(tmp + '_eye.png', 960, 960)], 1)
zoom = fit(tmp + '_eye.png', 960, 640, (0.25, 0.3, 0.75, 0.72))
low = np.concatenate([fit(photo, 960, 640, crop), zoom], 1)
sheet = np.concatenate([top_row, low], 0)
out = f'{klib.WORK}/look/{item}_r{rnd}.jpg'
open(out, 'wb').write(build.jpg_bytes(sheet, 90))
print('LOOK', out)

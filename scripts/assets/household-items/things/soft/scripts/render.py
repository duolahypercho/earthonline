"""Cycles on the processor: item GLBs on a stand-in (floor, wall, afternoon window light), seen from standing height and near.
render.py OUTPNG PHOTO|- GLB[@x,y,z[,turn_deg]] ... [--near dist] [--aim x,y,z] [--eye dist] [--wall y] [--samples n] [--az deg]
Writes OUTPNG = photo | eye view | near view side by side."""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
a = args(); opt = dict(near=0.6, eye=1.6, wall=None, samples=48, az=-18, aim=None, nearaim=None, hang=None, h=1.6)
files = []; i = 2
while i < len(a):
    if a[i].startswith('--'): opt[a[i][2:]] = a[i + 1]; i += 2
    else: files.append(a[i]); i += 1
out, photo = a[0], a[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
items = []
for spec in files:
    path, _, pos = spec.partition('@')
    before = set(S.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in S.objects if o not in before]
    v = [float(x) for x in pos.split(',')] if pos else [0, 0, 0]
    root = bpy.data.objects.new('r', None); S.collection.objects.link(root)
    for o in new:
        if not o.parent: o.parent = root
    root.location = v[:3]; root.rotation_euler.z = math.radians(v[3]) if len(v) > 3 else 0
    if 'chair_wood' not in path and '/items/' not in path: items += [o for o in new if o.type == 'MESH']
bpy.context.view_layer.update()
pts = np.array([(o.matrix_world @ Vector(c))[:] for o in items for c in o.bound_box]); lo, hi = pts.min(0), pts.max(0)
c = (lo + hi) / 2
def mat(col, rough=.6):
    m = bpy.data.materials.new('s'); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough; return m
def plane(loc, rot, col, size=12, rough=.6):
    bpy.ops.mesh.primitive_plane_add(size=size, location=loc, rotation=rot); bpy.context.object.data.materials.append(mat(col, rough))
floor_z = float(opt['hang']) if opt['hang'] else 0.0
plane((0, 0, floor_z - 0.0005), (0, 0, 0), (.16, .10, .06), rough=.45)
wall = float(opt['wall']) if opt['wall'] is not None else max(hi[1], 0) + 0.25
plane((0, wall + 0.0005, 2), (math.radians(90), 0, 0), (.55, .52, .45), rough=.85)
wd = bpy.data.worlds.new('w'); S.world = wd; wd.use_nodes = True
bg = next(n for n in wd.node_tree.nodes if n.type == 'BACKGROUND'); bg.inputs[0].default_value = (.82, .84, .9, 1); bg.inputs[1].default_value = .42
def area(loc, size, watts, at, col=(1, 1, 1)):
    l = bpy.data.lights.new('a', 'AREA'); l.size = size; l.energy = watts; l.color = col; o = bpy.data.objects.new('a', l); S.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
area((-2.4, -1.4, floor_z + 2.0), 0.9, 75, tuple(c), (1.0, .93, .82))
area((1.8, -2.2, floor_z + 2.3), 2.0, 18, tuple(c))
S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = int(opt['samples']); S.cycles.use_denoising = True
S.render.threads_mode = 'FIXED'; S.render.threads = 4; S.render.resolution_x, S.render.resolution_y = 720, 720
S.view_settings.view_transform = 'AgX'; S.view_settings.look = 'AgX - Medium High Contrast'
cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); S.collection.objects.link(cam); S.camera = cam; cam.data.clip_start = .02
cam.data.angle = math.radians(50)
def shot(name, loc, at):
    cam.location = loc; cam.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    S.render.filepath = f'{W}/{name}.png'; bpy.ops.render.render(write_still=True); return load(f'{W}/{name}.png')
az = math.radians(float(opt['az']))
aim = np.array([float(x) for x in opt['aim'].split(',')]) if opt['aim'] else c
d = float(opt['eye']); eyeh = floor_z + float(opt['h'])
e = shot('eye', (aim[0] + d * math.sin(az), aim[1] - d * math.cos(az), eyeh), tuple(aim))
na = np.array([float(x) for x in opt['nearaim'].split(',')]) if opt['nearaim'] else aim
nd = float(opt['near']); dirv = np.array((math.sin(az + 0.25), -math.cos(az + 0.25), 0.62)); dirv /= np.linalg.norm(dirv)
n = shot('near', tuple(na + dirv * nd), tuple(na))
parts = [e, n]
if photo != '-':
    p = load(photo); h, w = p.shape[:2]; k = min(720 / h, 960 / w); p = resize(p, int(w * k), int(h * k))
    box = np.ones((720, p.shape[1], 4), np.float32); y = (720 - p.shape[0]) // 2; box[y:y + p.shape[0]] = p; parts.insert(0, box)
gap = np.ones((720, 8, 4), np.float32)
row = []
for q in parts: row += [q, gap]
img = np.concatenate(row[:-1], 1); img[..., 3] = 1
save(img[..., :3], out, 'JPEG', 90)
print('SHEET', out, 'bounds', np.round(lo, 3), np.round(hi, 3))

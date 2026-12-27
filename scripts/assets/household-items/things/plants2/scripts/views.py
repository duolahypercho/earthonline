"""Picture sheets: photograph | installed | new, from 1.5 m and 3 m, in window light and in shade, and close-ups.
sh blender.sh views.py {tall|small} {main|close} <out.jpg>"""
import bpy, os, sys, json, math
import numpy as np
from mathutils import Vector
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lib import load, save, resize, args
P2 = os.path.dirname(HERE)
E = os.environ['EO_HOUSEHOLD_ITEMS_ROOT']
key, mode, out = args()[:3]
name = dict(tall='plant_leafy_tall', small='plant_broadleaf_small')[key]
photo = dict(tall='Fikus_guli.jpg', small='Aspidistra_ref.jpg')[key]

def scene(glb, sun):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    S = bpy.context.scene
    S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = 40; S.cycles.use_denoising = True
    S.cycles.max_bounces = 6; S.cycles.transparent_max_bounces = 8
    w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True
    bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.75, 0.78, 0.82, 1); bg.inputs[1].default_value = 0.55 if sun else 0.75
    def mat(c, r):
        m = bpy.data.materials.new('m'); m.use_nodes = True
        b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*c, 1); b.inputs['Roughness'].default_value = r
        return m
    def quad(v, m):
        me = bpy.data.meshes.new('q'); me.from_pydata(v, [], [(0, 1, 2, 3)]); me.materials.append(m)
        o = bpy.data.objects.new('q', me); S.collection.objects.link(o)
    quad([(-4, -4, -0.001), (4, -4, -0.001), (4, 4, -0.001), (-4, 4, -0.001)], mat((0.16, 0.075, 0.030), 0.45))
    quad([(-4, 0.75, 0), (4, 0.75, 0), (4, 0.75, 3), (-4, 0.75, 3)], mat((0.52, 0.53, 0.55), 0.9))
    if sun:
        a = bpy.data.lights.new('a', 'AREA'); a.shape = 'RECTANGLE'; a.size = 1.4; a.size_y = 1.3; a.energy = 55; a.color = (1.0, 0.95, 0.88)
        o = bpy.data.objects.new('a', a); S.collection.objects.link(o); o.location = (-1.6, -0.35, 1.7)
        o.rotation_euler = (Vector((0, 0, 0.7)) - o.location).to_track_quat('-Z', 'Y').to_euler()
    S.view_settings.view_transform = 'AgX'
    S.view_settings.exposure = 0.15
    return S

def shot(S, eye, at, fov, size, path):
    cam = bpy.data.cameras.new('c'); cam.sensor_fit = 'VERTICAL'; cam.angle_y = math.radians(fov); cam.clip_start = 0.02
    o = bpy.data.objects.new('c', cam); S.collection.objects.link(o); o.location = eye
    o.rotation_euler = (Vector(at) - Vector(eye)).to_track_quat('-Z', 'Y').to_euler()
    S.camera = o; S.render.resolution_x, S.render.resolution_y = size
    S.render.image_settings.file_format = 'PNG'; S.render.filepath = path
    bpy.ops.render.render(write_still=True)
    return load(path)[..., :3]

def fitted(path, size):
    w, h = size
    if not os.path.exists(path): return np.zeros((h, w, 3), np.float32) + 0.5
    a = load(path)[..., :3]; H, Wd = a.shape[:2]
    k = min(w / Wd, h / H); b = resize(a, int(Wd * k), int(H * k))
    c = np.ones((h, w, 3), np.float32); c[(h - b.shape[0]) // 2:(h - b.shape[0]) // 2 + b.shape[0], (w - b.shape[1]) // 2:(w - b.shape[1]) // 2 + b.shape[1]] = b
    return c

old = f'{E}/{name}/{name}.glb'; new = f'{P2}/out/{name}/{name}.glb'
tmp = f'{P2}/work/_shot_{key}.png'
bar = lambda h: np.zeros((h, 6, 3), np.float32) + 1
rows = []
if mode == 'main':
    size = (420, 600)
    top = 1.35 if key == 'tall' else 0.85
    mid = top * 0.5
    for dist, fov, sun in ((1.5, 52 if key == 'tall' else 40, True), (1.5, 52 if key == 'tall' else 40, False), (3.0, 34 if key == 'tall' else 24, True), (3.0, 34 if key == 'tall' else 24, False)):
        cells = [fitted(f'{P2}/refs/{photo}', size)]
        for glb in (old, new):
            S = scene(glb, sun)
            cells.append(shot(S, (0.0, -dist, 1.6), (0, 0, mid), fov, size, tmp))
        rows.append(np.concatenate([cells[0], bar(600), cells[1], bar(600), cells[2]], 1))
    a = np.concatenate([np.concatenate([rows[0], bar(600), rows[1]], 1), np.ones((6, rows[0].shape[1] * 2 + 6, 3), np.float32), np.concatenate([rows[2], bar(600), rows[3]], 1)], 0)
else:
    size = (420, 420)
    pts = json.load(open(f'{P2}/work/{name}_points.json'))
    b = lambda p: Vector((p[0], -p[2], p[1]))
    def look(at, off, fov, glb, sun=True):
        S = scene(glb, sun)
        return shot(S, tuple(Vector(at) + Vector(off)), tuple(at), fov, size, tmp)
    cells = [look(b(pts['base']), (-0.12, -0.20, 0.10), 40, new), look(b(pts['edge']), (-0.06, -0.20, 0.09), 36, new), look(b(pts['rim']), (-0.12, -0.34, 0.22), 40, new)]
    cells2 = [look(b(pts['soil']), (0.02, -0.34, 0.36), 44, new), look(b(pts['mid']), (0.45, -0.75, 0.35), 38, new), look(b(pts['mid']), (-0.25, -0.25, 1.1), 40, new)]
    a = np.concatenate([np.concatenate([cells[0], bar(420), cells[1], bar(420), cells[2]], 1), np.ones((6, 1272, 3), np.float32), np.concatenate([cells2[0], bar(420), cells2[1], bar(420), cells2[2]], 1)], 0)
save(a.astype(np.float32), out, 'JPEG', 90)
os.remove(tmp)
print('SHEET', out, a.shape)

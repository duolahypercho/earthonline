"""Cycles on the processor: old, new and a photograph side by side under soft window light from the side.
views.py OUTPNG SET PHOTO OLDGLB NEWGLB ; SET = gathered | drawn | bed"""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tx import *
out, what, photo, old, new = args()[:5]
only = args()[5:]
def mat(col, rough=0.9):
    m = bpy.data.materials.new('s'); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough; return m
def plane(loc, size, rot, col):
    bpy.ops.mesh.primitive_plane_add(size=1, location=loc, rotation=rot); o = bpy.context.object; o.scale = (size[0], size[1], 1); o.data.materials.append(mat(col)); return o
def area(loc, at, w, h, power, col):
    l = bpy.data.lights.new('a', 'AREA'); l.shape = 'RECTANGLE'; l.size = w; l.size_y = h; l.energy = power; l.color = col
    o = bpy.data.objects.new('a', l); bpy.context.scene.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
def build(glb):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    S = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=glb)
    for o in list(S.objects):
        if o.type == 'MESH':
            for m in o.data.materials: m.use_backface_culling = False
    if what != 'bed':
        before = set(S.objects)
        rod, _ = installed('curtain_rod_long'); bpy.ops.import_scene.gltf(filepath=rod)
        for o in set(S.objects) - before:
            if o.parent is None: o.location.z += 2.236; o.location.x += 1.80 if what == 'gathered' else -1.55
        plane((0, 0.13, 1.4), (6, 2.9), (math.radians(90), 0, 0), (0.55, 0.52, 0.46))
        area((-1.9, -0.9, 1.7), (0, 0, 1.2), 1.0, 1.4, 38, (0.93, 0.96, 1.0))
    else:
        plane((0, 1.02, 1.3), (6, 2.7), (math.radians(90), 0, 0), (0.55, 0.52, 0.46))
        area((-2.3, -0.3, 1.8), (0, 0, 0.5), 1.1, 1.0, 55, (0.93, 0.96, 1.0))
    plane((0, -1, -0.001), (12, 12), (0, 0, 0), (0.16, 0.09, 0.045))
    wd = bpy.data.worlds.new('w'); S.world = wd; wd.use_nodes = True
    bg = next(n for n in wd.node_tree.nodes if n.type == 'BACKGROUND'); bg.inputs[0].default_value = (0.75, 0.74, 0.72, 1); bg.inputs[1].default_value = 0.32
    S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = 24; S.cycles.use_denoising = True
    S.render.threads_mode = 'FIXED'; S.render.threads = 4
    S.view_settings.view_transform = 'AgX'; S.view_settings.look = 'AgX - Medium High Contrast'
    cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); S.collection.objects.link(cam); S.camera = cam; cam.data.clip_start = 0.02
    return cam
SHOTS = dict(
    gathered=[('1.5m', (0.35, -1.45, 1.55), (0, 0, 1.4), 62, (480, 840)), ('3m', (0.5, -2.95, 1.6), (0, 0, 1.15), 44, (480, 840)), ('top', (0.2, -0.72, 1.9), (0, 0, 2.08), 46, (640, 560)), ('hem', (0.3, -0.85, 0.75), (0, 0, 0.3), 46, (640, 560))],
    drawn=[('1.5m', (-0.35, -1.55, 1.55), (0, 0, 1.3), 68, (640, 840)), ('3m', (-0.6, -2.95, 1.6), (0, 0, 1.15), 44, (640, 840)), ('top', (-0.2, -0.95, 1.85), (-0.1, 0, 2.08), 50, (800, 560)), ('hem', (-0.5, -0.95, 0.75), (-0.25, 0, 0.3), 50, (800, 560))],
    bed=[('1.5m', (-1.25, -1.35, 1.6), (0.05, 0.05, 0.55), 66, (960, 680)), ('3m', (-1.7, -2.75, 1.7), (0, 0, 0.5), 42, (960, 680)), ('pillows', (-0.55, -0.45, 1.45), (0.05, 0.65, 0.62), 52, (960, 640)), ('foot', (1.55, -1.75, 1.25), (0.3, -0.45, 0.5), 50, (960, 640))])[what]
if only: SHOTS = [s for s in SHOTS if s[0] in only]
pics = {}
for tag, glb in (('old', old), ('new', new)):
    cam = build(glb)
    for nm, loc, at, fov, res in SHOTS:
        S = bpy.context.scene; S.render.resolution_x, S.render.resolution_y = res
        cam.data.angle = math.radians(fov); cam.location = loc; cam.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
        S.render.filepath = f'{W}/v_{what}_{tag}_{nm}.png'; bpy.ops.render.render(write_still=True)
        pics[tag, nm] = load(S.render.filepath)[..., :3]
ref = load(photo)[..., :3]
if 'venster' in photo: ref = ref[30:660, 140:350]          # the hanging linen curtain itself
rows = []
for nm, *_ in SHOTS:
    l, r = pics['old', nm], pics['new', nm]
    h, w = l.shape[:2]
    k = min(w / ref.shape[1], h / ref.shape[0]); small = resize(ref, int(ref.shape[1] * k), int(ref.shape[0] * k))
    third = np.ones((h, w, 3), np.float32) * 0.5; third[:small.shape[0], :small.shape[1]] = small
    gap = np.ones((h, 8, 3), np.float32)
    rows.append(np.concatenate([l, gap, r, gap, third], 1))
width = max(r.shape[1] for r in rows)
rows = [np.pad(r, ((0, 8), (0, width - r.shape[1]), (0, 0)), constant_values=1) for r in rows]
save(np.concatenate(rows, 0), out, 'JPEG', 90); print('SHEET', out)

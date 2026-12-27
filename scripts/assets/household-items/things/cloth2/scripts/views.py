"""Cycles on the processor, small: old and new side by side in low afternoon sun.
views.py laundry|jacket OUTPNG OLDGLB NEWGLB [CHAIRGLB]"""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
a = args(); what, out, old, new = a[:4]
def mat(col, rough=0.9):
    m = bpy.data.materials.new('s'); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough; return m
def build(glb):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    S = bpy.context.scene
    for p in [glb] + a[4:]: bpy.ops.import_scene.gltf(filepath=p)
    for o in S.objects:
        if o.type == 'MESH':
            for m in o.data.materials: m.use_backface_culling = False
    bpy.ops.mesh.primitive_plane_add(size=30); bpy.context.object.data.materials.append(mat((0.12, 0.09, 0.055) if what == 'laundry' else (0.16, 0.09, 0.04), 0.8))
    bpy.context.object.location.z = -0.001
    wy = 4.6 if what == 'laundry' else 0.7
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, wy, 0.9 if what == 'laundry' else 1.5), rotation=(math.radians(90), 0, 0))
    w = bpy.context.object; w.scale = (14, 1.8 if what == 'laundry' else 3, 1); w.data.materials.append(mat((0.10, 0.065, 0.045) if what == 'laundry' else (0.55, 0.52, 0.45)))
    wd = bpy.data.worlds.new('w'); S.world = wd; wd.use_nodes = True
    bg = next(n for n in wd.node_tree.nodes if n.type == 'BACKGROUND'); bg.inputs[0].default_value = (0.55, 0.68, 0.9, 1); bg.inputs[1].default_value = 0.75 if what == 'laundry' else 0.6
    l = bpy.data.lights.new('sun', 'SUN'); l.energy = 4.0; l.color = (1.0, 0.88, 0.68); l.angle = math.radians(0.53)
    s = bpy.data.objects.new('sun', l); S.collection.objects.link(s)
    el, azs = math.radians(24), math.radians(-55 if what == 'laundry' else -35)
    s.rotation_euler = Vector((-math.cos(el) * math.sin(azs), math.cos(el) * math.cos(azs), -math.sin(el))).to_track_quat('-Z', 'Y').to_euler()
    S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = 32; S.cycles.use_denoising = True
    S.render.threads_mode = 'FIXED'; S.render.threads = 4
    S.view_settings.view_transform = 'AgX'; S.view_settings.look = 'AgX - Medium High Contrast'
    cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); S.collection.objects.link(cam); S.camera = cam; cam.data.clip_start = 0.02
    return cam
if what == 'laundry':
    SHOTS = [('eye5', (-0.9, -4.9, 1.6), (0, 0, 1.25), 42, (960, 620)), ('above', (1.6, -3.6, 2.5), (0, 0, 1.15), 48, (960, 620)),
             ('behind', (0.9, 3.4, 1.6), (0, 0, 1.3), 48, (960, 620)), ('near', (-0.55, -1.7, 1.7), (-0.25, -0.2, 1.45), 55, (960, 620))]
else:
    SHOTS = [('eye', (-1.25, -2.15, 1.6), (0, 0.1, 0.65), 34, (640, 760)), ('back', (1.3, 2.1, 1.6), (0, 0.15, 0.68), 34, (640, 760)),
             ('side', (-2.4, -0.25, 1.35), (0, 0.1, 0.65), 32, (640, 760)), ('near', (-0.6, -0.75, 1.35), (0, 0.15, 0.82), 45, (640, 760))]
pics = {}
for tag, glb in (('old', old), ('new', new)):
    cam = build(glb)
    for name, loc, at, fov, res in SHOTS:
        S = bpy.context.scene
        S.render.resolution_x, S.render.resolution_y = res
        cam.data.angle = math.radians(fov)
        w = bpy.context.scene
        for o in w.objects:       # the back wall must not stand between a rear camera and the item
            if o.type == 'MESH' and o.name.startswith('Plane.001'): o.hide_render = loc[1] > 0
        cam.location = loc; cam.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
        S.render.filepath = f'{W}/v_{what}_{tag}_{name}.png'; bpy.ops.render.render(write_still=True)
        pics[tag, name] = load(S.render.filepath)
rows = []
for name, *_ in SHOTS:
    l, r = pics['old', name], pics['new', name]
    rows += [np.concatenate([l, np.ones((l.shape[0], 10, 4), np.float32), r], 1)]
    rows += [np.ones((10, rows[-1].shape[1], 4), np.float32)]
img = np.concatenate(rows[:-1], 0)
save(img[..., :3], out, 'JPEG', 90); print('SHEET', out)

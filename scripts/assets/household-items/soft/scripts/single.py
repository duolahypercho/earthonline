"""one item from its exported GLB, seen from the front (+Z of the file) and close. single.py ITEM OUTDIR"""
import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
name, out = args()[:2]
views = None
bpy.ops.wm.read_factory_settings(use_empty=True)
S = cpu(48)
bpy.ops.import_scene.gltf(filepath=f'{OUT}/{name}/{name}.glb')
def mat(n, col):
    m = bpy.data.materials.new(n); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = .8; return m
if name == 'coat_on_hook':
    bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0.002, -0.4), rotation=(math.radians(90), 0, 0)); bpy.context.object.data.materials.append(mat('wall', (.62, .6, .55)))
else:
    bpy.ops.mesh.primitive_plane_add(size=20); bpy.context.object.data.materials.append(mat('floor', (.32, .3, .27)))
w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (.75, .85, 1, 1); bg.inputs[1].default_value = .45
for loc, size, watts in (((-2.4, -2.0, 2.2), 1.4, 130), ((2.2, -1.2, 1.4), 1.0, 40)):
    l = bpy.data.lights.new('a', 'AREA'); l.size = size; l.energy = watts; o = bpy.data.objects.new('a', l); S.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector((0, 0, .4)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
c = bpy.data.cameras.new('c'); cam = bpy.data.objects.new('c', c); S.collection.objects.link(cam); S.camera = cam; c.clip_start = .02
VIEWS = {'bed_double_slept_in': (('front', (2.0, -2.3, 1.75), (0, 0.0, 0.4), 40), ('side', (-2.5, -0.5, 1.45), (0, 0.05, 0.4), 40), ('near', (0.95, -0.15, 1.35), (0.0, 0.45, 0.6), 35)),
         'coat_on_hook': (('front', (0.0, -1.35, -0.33), (0, 0, -0.41), 34), ('left', (-1.05, -0.85, -0.25), (0, -0.05, -0.41), 34), ('right', (1.05, -0.85, -0.25), (0, -0.05, -0.41), 34))}
for n, loc, at, mm in VIEWS.get(name, (('front', (0.9, -2.1, 1.4), (0, 0, .45), 45), ('near', (0.35, -0.75, 1.0), (0.05, -0.05, .5), 35))):
    cam.location = loc; c.lens = mm; cam.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); S.render.filepath = f'{out}/{n}.png'; bpy.ops.render.render(write_still=True)

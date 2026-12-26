"""The curtain rod on its wall, one end and the middle. rodview.py OUTDIR"""
import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
out = args()[0]
bpy.ops.wm.read_factory_settings(use_empty=True)
S = cpu(48, (1100, 620))
bpy.ops.import_scene.gltf(filepath=f'{OUT}/curtain_rod_long/curtain_rod_long.glb')
m = bpy.data.materials.new('wall'); m.use_nodes = True; m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.6, .58, .52, 1)
bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0.1165, 0), rotation=(math.radians(90), 0, 0)); bpy.context.object.data.materials.append(m)
w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[1].default_value = .4
l = bpy.data.lights.new('a', 'AREA'); l.size = .8; l.energy = 40; o = bpy.data.objects.new('a', l); S.collection.objects.link(o); o.location = (-1.0, -1.6, .9)
o.rotation_euler = (Vector((0, 0, 0)) - o.location).to_track_quat('-Z', 'Y').to_euler()
c = bpy.data.cameras.new('c'); cam = bpy.data.objects.new('c', c); S.collection.objects.link(cam); S.camera = cam; c.clip_start = .02; c.lens = 50
for n, loc, at in (('rod_end', (-1.80, -.42, -.12), (-2.03, .04, .02)), ('rod_middle', (.30, -.45, -.12), (0, .04, .02))):
    cam.location = loc; cam.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); S.render.filepath = f'{out}/{n}.png'; bpy.ops.render.render(write_still=True)

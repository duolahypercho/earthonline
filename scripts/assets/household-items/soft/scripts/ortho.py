"""Orthographic clay views with known scale, for reading seam positions. ortho.py BLEND OUTPREFIX"""
import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from mathutils import Vector
blend, pre = args()
bpy.ops.wm.open_mainfile(filepath=blend)
S = cpu(16, (2400, 1200))
m = bpy.data.materials.new('clay'); m.use_nodes = True
b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (.5, .5, .5, 1); b.inputs['Roughness'].default_value = .8
for o in [o for o in S.objects if o.type == 'MESH']: o.data.materials.clear(); o.data.materials.append(m)
w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = .25
sun = bpy.data.lights.new('s', 'SUN'); sun.energy = 2.5; so = bpy.data.objects.new('s', sun); S.collection.objects.link(so)
c = bpy.data.cameras.new('c'); c.type = 'ORTHO'; c.ortho_scale = 2.4; cam = bpy.data.objects.new('c', c); S.collection.objects.link(cam); S.camera = cam
# name: (camera direction from centre, sun rotation)
for name, d, sr in [('front', (0, -1, 0), (55, 0, -35)), ('back', (0, 1, 0), (55, 0, 145)), ('top', (0, 0, 1), (40, 0, -35)), ('right', (1, 0, 0), (55, 0, 55)), ('left', (-1, 0, 0), (55, 0, -55))]:
    d = Vector(d); at = Vector((0, 0, .42))
    cam.location = at + d * 4
    cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
    so.rotation_euler = [math.radians(a) for a in sr]
    S.render.filepath = f'{pre}_{name}.png'; bpy.ops.render.render(write_still=True)

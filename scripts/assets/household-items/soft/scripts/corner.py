import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
blend, out = args()
bpy.ops.wm.open_mainfile(filepath=blend)
S = cpu(24, (900, 900))
m = bpy.data.materials.new('clay'); m.use_nodes = True
for o in [o for o in S.objects if o.type == 'MESH']: o.data.materials.clear(); o.data.materials.append(m)
w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs[1].default_value = .3; bg.inputs[0].default_value = (1,1,1,1)
sun = bpy.data.lights.new('s', 'SUN'); sun.energy = 2.5; so = bpy.data.objects.new('s', sun); S.collection.objects.link(so); so.rotation_euler = (math.radians(50), 0, math.radians(60))
c = bpy.data.cameras.new('c'); c.lens = 50; cam = bpy.data.objects.new('c', c); S.collection.objects.link(cam); S.camera = cam
at = Vector((0.98, 0.3, .62)); cam.location = at + Vector((0.75, -0.55, 0.55)); cam.rotation_euler = (at - cam.location).to_track_quat('-Z', 'Y').to_euler()
S.render.filepath = out; bpy.ops.render.render(write_still=True)

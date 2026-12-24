"""look at the repository's double-bed piece (read only): parts, sizes, a picture."""
import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
src = args()[0]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
keep = [o for o in bpy.data.objects if o.type == 'MESH' and o.name.startswith('double-bed')]
for o in list(bpy.data.objects):
    if o not in keep and o.type == 'MESH': bpy.data.objects.remove(o)
pts = []
for o in keep:
    p = [o.matrix_world @ v.co for v in o.data.vertices]; pts += p
    print('PART', o.name, len(o.data.polygons), [round(min(q[i] for q in p), 3) for i in range(3)], [round(max(q[i] for q in p), 3) for i in range(3)])
lo = Vector([min(q[i] for q in pts) for i in range(3)]); hi = Vector([max(q[i] for q in pts) for i in range(3)]); c = (lo + hi) / 2
print('SIZE', [round(v, 3) for v in hi - lo])
S = cpu(16, (1200, 800))
w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = .5
sun = bpy.data.lights.new('s', 'SUN'); sun.energy = 2.5; so = bpy.data.objects.new('s', sun); S.collection.objects.link(so); so.rotation_euler = (math.radians(45), 0, math.radians(40))
cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); S.collection.objects.link(cam); S.camera = cam; cam.data.lens = 45
cam.location = c + Vector((3.0, -2.6, 2.2)); cam.rotation_euler = (c - cam.location).to_track_quat('-Z', 'Y').to_euler()
S.render.filepath = W + '/bed/repo_bed.png'; bpy.ops.render.render(write_still=True)

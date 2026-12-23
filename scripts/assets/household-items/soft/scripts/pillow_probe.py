import bpy, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=ROOT + '/pieces/models/throw_pillows_01/throw_pillows_01_2k.gltf')
for o in bpy.data.objects:
    if o.type == 'MESH':
        p = [o.matrix_world @ Vector(c) for c in o.bound_box]
        print(o.name, len(o.data.polygons), [round(max(q[i] for q in p) - min(q[i] for q in p), 3) for i in range(3)], [round(sum(q[i] for q in p) / 8, 3) for i in range(3)], [m.name for m in o.data.materials])

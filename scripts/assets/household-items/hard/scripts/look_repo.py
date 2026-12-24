"""Renders repository GLBs (read only) to judge what can be reused: run.sh look_repo.py out_dir glb..."""
import bpy, sys, math, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import render
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]
for f in a[1:]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=f)
    bpy.context.view_layer.update()
    ms = [o for o in bpy.data.objects if o.type == 'MESH']
    pts = [o.matrix_world @ v.co for o in ms for v in o.data.vertices]
    lo = Vector([min(p[k] for p in pts) for k in range(3)]); hi = Vector([max(p[k] for p in pts) for k in range(3)])
    name = os.path.basename(f)[:-4]
    print(name, [round(x, 3) for x in hi - lo], sum(len(p.vertices) - 2 for o in ms for p in o.data.polygons))
    render.studio({'samples': 16}, lo, hi)
    cam = bpy.data.cameras.new('c'); cam.lens = 50
    co = bpy.data.objects.new('c', cam); bpy.context.scene.collection.objects.link(co); bpy.context.scene.camera = co
    c = (lo + hi) / 2
    co.location = c + Vector((-0.55, -1.0, 0.62)).normalized() * max(hi - lo) * 2.3
    co.rotation_euler = (c - co.location).to_track_quat('-Z', 'Y').to_euler()
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = 600, 600
    sc.render.filepath = f'{a[0]}/{name}.png'
    bpy.ops.render.render(write_still=True)

"""Open a source scan (glTF, FBX or OBJ) and keep the objects one item uses."""
import bpy, glob, os, math
from mathutils import Matrix, Vector
import config

def open_item(name):
    c = config.ITEMS[name]; d = os.path.join(config.MODELS, c['src'])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for ext, op in (('gltf', lambda f: bpy.ops.import_scene.gltf(filepath=f)), ('fbx', lambda f: bpy.ops.import_scene.fbx(filepath=f)), ('obj', lambda f: bpy.ops.wm.obj_import(filepath=f))):
        f = glob.glob(f'{d}/*.{ext}')
        if f:
            op(f[0]); break
    nodes = c.get('nodes')
    if c.get('add'):                     # a second scan screwed in under the first (a bulb into its socket), flipped base-up
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=glob.glob(os.path.join(config.MODELS, c['add']) + '/*.gltf')[0])
        new = [o for o in bpy.data.objects if o not in before]
        bpy.context.view_layer.update()
        top = max((o.matrix_world @ Vector(v)).z for o in new for v in o.bound_box)
        low = min((o.matrix_world @ Vector(v)).z for o in bpy.data.objects if o in before and o.type == 'MESH' and not o.name.endswith('_chain') for v in o.bound_box)
        mid = (top + min((o.matrix_world @ Vector(v)).z for o in new for v in o.bound_box)) / 2
        for o in new:                    # half turn about X, base 18 mm up into the socket (chosen)
            o.matrix_world = Matrix.Translation((0, 0, low + 0.018)) @ Matrix.Rotation(math.pi, 4, 'X') @ Matrix.Translation((0, 0, 0.017)) @ o.matrix_world
        bpy.context.view_layer.update()
    objs = [o for o in bpy.data.objects if o.type == 'MESH' and (nodes is None or o.name in nodes)]
    assert objs and (nodes is None or len(objs) == len(nodes)), (name, [o.name for o in objs])
    for o in objs:                       # keep world pose when parents go
        m = o.matrix_world.copy(); o.parent = None; o.matrix_world = m
    for o in list(bpy.data.objects):
        if o not in objs:
            bpy.data.objects.remove(o)
    bpy.context.view_layer.update()
    if c.get('pair'):                    # a lineup pair, moved side by side
        xs = sorted(objs, key=lambda o: o.matrix_world.translation.x)
        mid = sum(o.matrix_world.translation.x for o in xs) / 2
        for k, o in enumerate(xs):
            o.location.x += mid + (k - 0.5) * c['pair'] - o.matrix_world.translation.x
        bpy.context.view_layer.update()
    return objs

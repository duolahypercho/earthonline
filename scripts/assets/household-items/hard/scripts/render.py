"""Re-import an exported item and render it in soft window light. Cycles on the processor only.

blender -b ... --python render.py -- <item> <views json>
views: [{"name":..., "amounts":{part:0..1}, "eye":[x,y,z], "target":[x,y,z], "lens":mm, "res":[w,h]}]
Camera and part positions are in the model frame (z up, front -y), which is Blender's own.
"""
import bpy, json, math, os, sys
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import lib


def mat(name, rgb, rough=0.9):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*rgb, 1)
    b.inputs['Roughness'].default_value = rough
    return m


def plane(verts, m):
    me = bpy.data.meshes.new('p')
    me.from_pydata(verts, [], [(0, 1, 2, 3)])
    me.materials.append(m)
    o = bpy.data.objects.new('p', me)
    bpy.context.scene.collection.objects.link(o)
    return o


def studio(cfg, lo, hi):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = cfg.get('samples', 28)
    sc.cycles.use_denoising = True
    sc.render.threads_mode = 'FIXED'
    sc.render.threads = 8
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.exposure = cfg.get('exposure', 0.0)
    w = bpy.data.worlds.new('room')
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes['Background']
    bg.inputs[0].default_value = (0.8, 0.77, 0.72, 1)
    bg.inputs[1].default_value = cfg.get('fill', 0.32)
    size = max(hi - lo)
    c = (lo + hi) / 2
    # one window: a broad soft source to the front left, above head height
    li = bpy.data.lights.new('window', 'AREA')
    li.shape = 'RECTANGLE'
    li.size, li.size_y = 1.4, 1.1
    d = 1.6 + size
    li.energy = 26 * d * d / 4 * cfg.get('light', 1.0)
    li.color = (0.96, 0.98, 1.0)
    o = bpy.data.objects.new('window', li)
    sc.collection.objects.link(o)
    o.location = c + Vector((-0.75, -0.62, 0.45)).normalized() * d
    o.rotation_euler = (c - o.location).to_track_quat('-Z', 'Y').to_euler()
    wallm = mat('wall', (0.62, 0.59, 0.52), 0.85)
    floorm = mat('floor', (0.17, 0.15, 0.12), 0.6)
    z = cfg.get('floor_z', 0.0) - 0.0005
    plane([(-4, -4, z), (4, -4, z), (4, 4, z), (-4, 4, z)], floorm)
    if cfg.get('wall_y') is not None:
        y = cfg['wall_y'] + 0.0005
        plane([(-4, y, z), (4, y, z), (4, y, 3.2), (-4, y, 3.2)], wallm)


def main():
    args = sys.argv[sys.argv.index('--') + 1:]
    item = args[0]
    cfg = json.load(open(args[1]))
    out = os.path.join(lib.HARD, 'renders', item)
    os.makedirs(out, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.join(lib.OUT, item, f'{item}.glb'))
    bpy.context.view_layer.update()
    parts = json.load(open(os.path.join(lib.OUT, item, 'parts.json')))['parts']
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    rest = {o.name: o.matrix_world.copy() for o in meshes}
    print('IMPORTED', item, len(meshes), 'nodes', sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in meshes), 'tris')
    pts = [o.matrix_world @ v.co for o in meshes for v in o.data.vertices]
    lo = Vector([min(p[k] for p in pts) for k in range(3)])
    hi = Vector([max(p[k] for p in pts) for k in range(3)])
    print('BOUNDS', [round(x, 4) for x in lo], [round(x, 4) for x in hi])
    for p in parts:
        for n in p['nodes']:
            assert n in rest, f'part node {n} missing from the GLB'
    studio(cfg, lo, hi)
    byid = {p['id']: p for p in parts}
    cam = bpy.data.cameras.new('c')
    cam.clip_start = 0.02
    co = bpy.data.objects.new('c', cam)
    sc = bpy.context.scene
    sc.collection.objects.link(co)
    sc.camera = co
    for view in cfg['views']:
        for o in meshes:
            o.matrix_world = rest[o.name].copy()
        amounts = dict(view.get('amounts', {}))
        for pid, t in list(amounts.items()):
            for d in byid[pid].get('drives', []):
                if d in byid:
                    amounts.setdefault(d, t)
        for pid, t in amounts.items():
            p = byid[pid]
            for i, n in enumerate(p['nodes']):
                R, d = lib.moved(p['motion'], t, i)
                M = Matrix([[*R[0], d[0]], [*R[1], d[1]], [*R[2], d[2]], [0, 0, 0, 1]])
                ob = bpy.data.objects[n]
                ob.matrix_world = M @ ob.matrix_world
        cam.lens = view.get('lens', 50)
        co.location = view['eye']
        co.rotation_euler = (Vector(view['target']) - Vector(view['eye'])).to_track_quat('-Z', 'Y').to_euler()
        sc.render.resolution_x, sc.render.resolution_y = view.get('res', [900, 900])
        sc.render.filepath = os.path.join(out, view['name'] + '.png')
        bpy.ops.render.render(write_still=True)
        print('RENDERED', sc.render.filepath, flush=True)


if __name__ == "__main__":
    main()

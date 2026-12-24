"""Every item seen straight from +Z (orthographic, Blender -Y), named, on grey -> renders/front_<k>.png."""
import bpy, sys, os, json, math
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, rlib, sheets_lib
R = os.path.join(config.ROOT, 'items', 'renders')
names = [a for a in sys.argv[sys.argv.index('--') + 1:]] or list(config.ITEMS)
files = []
os.makedirs(f'{R}/front', exist_ok=True)
for n in names:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=f'{config.OUT}/{n}/{n}.glb')
    objs = [o for o in bpy.data.objects if o.type == 'MESH']
    lo, hi = rlib.world_bbox(objs)
    f = rlib.setup(10); bpy.data.objects.remove(f)
    sc = bpy.context.scene
    size = max(hi.x - lo.x, hi.z - lo.z) * 1.25
    cam = bpy.data.cameras.new('c'); cam.type = 'ORTHO'; cam.ortho_scale = size
    o = bpy.data.objects.new('c', cam); sc.collection.objects.link(o); sc.camera = o
    o.location = ((lo.x + hi.x) / 2, lo.y - 4, (lo.z + hi.z) / 2); o.rotation_euler = (math.radians(90), 0, 0)
    t = bpy.data.curves.new('t', 'FONT'); t.body = f'{n}\nfront: {config.FRONT[n]}'; t.size = size * 0.052; t.align_x = 'CENTER'
    to = bpy.data.objects.new('t', t); sc.collection.objects.link(to)
    to.location = ((lo.x + hi.x) / 2, lo.y - 1, (lo.z + hi.z) / 2 - size * 0.40); to.rotation_euler = (math.radians(90), 0, 0)
    m = bpy.data.materials.new('ink'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    e = nt.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value = (0, 0, 0, 1); out = nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(e.outputs[0], out.inputs[0]); t.materials.append(m)
    sc.render.resolution_x = sc.render.resolution_y = 320
    sc.render.filepath = f'{R}/front/{n}.png'; bpy.ops.render.render(write_still=True)
    files.append(sc.render.filepath)
for k in range(0, len(files), 30):
    sheets_lib.montage(f'{R}/front_{k // 30 + 1}.png', 6, files[k:k + 30], step=1)

"""Review renders on a stand-in of the furniture, processor only.  render.py ITEM [--final] [views]"""
import bpy, math, os, sys
from mathutils import Vector
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); LIVING = os.path.dirname(HERE)
a = sys.argv[sys.argv.index('--') + 1:]
item = a[0]; final = '--final' in a
CFG = dict(
    things_coffee_table=dict(kind='table', h=0.533, w=0.916, d=0.44),
    things_cabinet_top=dict(kind='table', h=0.55, w=0.70, d=0.38, wall=True),
    bookcase_low_filled=dict(kind='floor', wall=0.155),
    slippers_cloth_pair=dict(kind='floor'),
    cord_extension_floor=dict(kind='floor', wall=0.0, along=True),
    frames_wall_mixed=dict(kind='wall', h=1.55))[item]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=f'{LIVING}/out/{item}/{item}.glb')
objs = [o for o in sc.objects if o.type == 'MESH']

def mat(col, rough):
    m = bpy.data.materials.new('s'); m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough
    return m

def box(lo, hi, m):
    x0, y0, z0 = lo; x1, y1, z1 = hi
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new('b'); me.from_pydata(v, [], f); me.materials.append(m)
    o = bpy.data.objects.new('b', me); sc.collection.objects.link(o); return o

wood = mat((0.085, 0.042, 0.020), 0.42); floor = mat((0.11, 0.045, 0.022), 0.45); wall = mat((0.55, 0.54, 0.50), 0.8)
h = CFG.get('h', 0.0)
if CFG['kind'] == 'table':
    import json
    off = json.load(open(f'{LIVING}/out/{item}/{item}.meta.json')).get('table_offset_m', [0, 0, 0])
    for o in objs: o.location = (off[0], -off[2], h)
    w, d = CFG['w'], CFG['d']
    box((-w / 2, -d / 2, h - 0.025), (w / 2, d / 2, h - 0.0002), wood)
    for sx in (-1, 1):
        for sy in (-1, 1):
            box((sx * (w / 2 - 0.02) - 0.02, sy * (d / 2 - 0.02) - 0.02, 0), (sx * (w / 2 - 0.02) + 0.02, sy * (d / 2 - 0.02) + 0.02, h - 0.025), wood)
    wy = d / 2 + (0.02 if CFG.get('wall') else 0.9)
elif CFG['kind'] == 'wall':
    for o in objs: o.location.z += h
    wy = 0.0005
else:
    wy = CFG.get('wall', 0.9) if 'wall' in CFG else 1.2
box((-3, -3, -0.05), (3, 3, -0.0002), floor)
box((-3, wy, 0), (3, wy + 0.1, 2.6), wall)

sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'
sc.cycles.samples = 96 if final else 40; sc.cycles.use_denoising = True
sc.render.threads_mode = 'FIXED'; sc.render.threads = 4
sc.view_settings.view_transform = 'AgX'
w_ = bpy.data.worlds.new('w'); sc.world = w_; w_.use_nodes = True
bg = w_.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.55, 0.60, 0.68, 1); bg.inputs[1].default_value = 0.55
def area(loc, energy, size, col, target):
    l = bpy.data.lights.new('a', 'AREA'); l.energy = energy; l.size = size; l.color = col
    o = bpy.data.objects.new('a', l); sc.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
area((-1.8, -0.8, 1.9), 55, 0.9, (1.0, 0.93, 0.82), (0, 0, h))     # a window on the left, late afternoon
area((0.6, -1.6, 2.3), 14, 1.6, (0.92, 0.94, 1.0), (0, 0, h))

bpy.context.view_layer.update()
pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
lo = Vector([min(p[i] for p in pts) for i in range(3)]); hi = Vector([max(p[i] for p in pts) for i in range(3)])
c = (lo + hi) / 2

def shot(name, eye, target, fov, res):
    cam = bpy.data.cameras.new('c'); cam.angle = math.radians(fov); cam.clip_start = 0.02
    o = bpy.data.objects.new('c', cam); sc.collection.objects.link(o); o.location = eye
    o.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = o; sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.filepath = f'{LIVING}/renders/{item}_{name}.png'
    bpy.ops.render.render(write_still=True)

views = [v for v in a[1:] if not v.startswith('--')] or ['stand', 'near']
res = (960, 540)
if 'stand' in views:
    if CFG.get('along'):
        shot('stand', Vector((c.x - 0.5, -1.3, 1.6)), c, 50, res)
    elif CFG['kind'] == 'wall':
        shot('stand', Vector((c.x + 0.35, -1.9, 1.6)), c, 50, res)
    else:
        dist = 1.75 if CFG['kind'] == 'floor' and hi.z > 0.5 else 1.25
        shot('stand', Vector((c.x + 0.30, lo.y - dist * 0.85, 1.6)), (c.x, c.y, c.z - 0.02), 50, res)
if 'near' in views:
    size = max(hi - lo)
    p = Vector((c.x - (hi.x - lo.x) * 0.12, c.y, lo.z + (hi.z - lo.z) * 0.6))
    d = Vector((0.15, -0.72, 0.68 if CFG['kind'] != 'wall' else 0.12)).normalized()
    if CFG.get('along'): p.x = hi.x - 0.17
    if CFG['kind'] == 'floor' and hi.z > 0.5: d = Vector((0.3, -0.85, 0.42)).normalized(); p.z = lo.z + (hi.z - lo.z) * 0.72
    shot('near', p + d * 0.6, p, 55, res)
if 'top' in views:
    shot('top', Vector((c.x, c.y - 0.02, hi.z + max(hi.x - lo.x, (hi.y - lo.y) * 1.7) * 1.15)), c, 50, res)

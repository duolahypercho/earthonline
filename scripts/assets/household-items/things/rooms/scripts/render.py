"""Review renders, processor only: wall, ceiling or table stand-in, daylight from one side.  bl.sh render.py ITEM"""
import bpy, math, os, sys
from mathutils import Vector
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
item = sys.argv[sys.argv.index('--') + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=f'{ROOT}/out/{item}/{item}.glb')
objs = [o for o in sc.objects if o.type == 'MESH']

def lin(c):
    return tuple(((v / 255 + 0.055) / 1.055) ** 2.4 for v in c)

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

wall = mat(lin((194, 192, 188)), 0.8); floor = mat(lin((140, 80, 40)), 0.4); wood = mat(lin((130, 60, 32)), 0.35); trim = mat(lin((226, 221, 208)), 0.5)

def shot(name, eye, target, fov, res=(960, 720)):
    cam = bpy.data.cameras.new('c'); cam.angle = math.radians(fov); cam.clip_start = 0.02
    o = bpy.data.objects.new('c', cam); sc.collection.objects.link(o); o.location = eye
    o.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = o; sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.filepath = f'{ROOT}/renders/{item}_{name}.png'
    bpy.ops.render.render(write_still=True)

def area(loc, energy, size, col, target):
    l = bpy.data.lights.new('a', 'AREA'); l.energy = energy; l.size = size; l.color = col
    o = bpy.data.objects.new('a', l); sc.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()

# shots: (name, eye, target, fov); "stand" is about the game crop's distance and angle
if item == 'ceiling_light_dining':
    h = 2.67
    for o in objs: o.location.z += h
    box((-3, -3, h + 0.0002), (3, 3, h + 0.1), wall); box((-3, 1.6, 0), (3, 1.7, h), wall); box((-3, -3, -0.05), (3, 3, 0), floor)
    c = Vector((0, 0, h - 0.07))
    shots = [('stand', (0.3, -2.4, 1.6), (0, 0, h - 0.35), 55), ('near', (0.22, -0.62, h - 0.42), c, 45)]
elif item == 'papers_table_pile':
    h = 0.80
    for o in objs: o.location.z += h
    box((-0.353, -0.567, h - 0.03), (0.353, 0.567, h - 0.0002), wood); box((-3, -3, -0.05), (3, 3, 0), floor); box((-3, 1.2, 0), (3, 1.3, 2.6), wall)
    c = Vector((0, 0, h + 0.02))
    shots = [('stand', (0.15, -1.5, 1.6), (0, 0.05, h - 0.05), 45), ('near', (0.08, -0.42, h + 0.45), c, 50), ('low', (-0.12, -0.55, h + 0.16), (0, -0.03, h), 40)]
else:
    h = {'outlet_plate_with_plug_cord': 0.319, 'wall_calendar_paper': 1.50, 'picture_nails_and_marks': 1.55, 'picture_frame_thin_print': 1.50}[item]
    for o in objs: o.location.z += h
    box((-3, 0.0002, -0.05), (3, 0.1, 2.67), wall); box((-3, -3, -0.05), (3, 0, 0.005), floor)
    if item == 'outlet_plate_with_plug_cord':
        box((-3, -0.0143, 0.005), (3, 0, 0.083), trim)
        shots = [('stand', (0.5, -1.7, 1.6), (0.25, 0, 0.18), 40), ('near', (0.42, -0.60, 0.55), (0.14, 0, 0.14), 45)]
    else:
        shots = [('stand', (0.7, -2.2, 1.6), (0, 0, h - 0.05), 45), ('near', (0.22, -0.62, h + 0.05), (0, 0, h), 45)]

sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'
sc.cycles.samples = 64; sc.cycles.use_denoising = True
sc.render.threads_mode = 'FIXED'; sc.render.threads = 4
sc.view_settings.view_transform = 'AgX'
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.55, 0.60, 0.68, 1); bg.inputs[1].default_value = 0.55
tz = h
area((-1.8, -1.0, 1.9), 55, 0.9, (1.0, 0.93, 0.82), (0, 0, tz))
area((0.8, -1.8, 1.2), 12, 1.6, (0.92, 0.94, 1.0), (0, 0, tz))
for s in shots:
    shot(*s)

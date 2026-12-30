"""Review renders on a painted window ledge, processor only.  sh blender.sh render.py TAG [samples] [views]"""
import bpy, math, os, sys
from mathutils import Vector
L = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
a = sys.argv[sys.argv.index('--') + 1:]
tag = a[0]; samples = int(a[1]) if len(a) > 1 else 48; views = a[2:] or ['stand', 'near']
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=f'{L}/out/things_window_ledge/things_window_ledge.glb')
for m in bpy.data.materials:      # review only: a real glass shader, as the engine's clear-glass surface reflects and refracts
    if 'clear-glass' in m.name:
        b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        b.inputs['Alpha'].default_value = 1.0; b.inputs['Transmission Weight'].default_value = 1.0; b.inputs['Roughness'].default_value = 0.04
        b.inputs['IOR'].default_value = 1.5; b.inputs['Base Color'].default_value = (0.93, 0.96, 0.94, 1)
H = 0.524   # ledge top over the floor (measured, the home's plan)
for o in sc.objects:
    if o.type == 'MESH': o.location.z += H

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

paint = mat((0.56, 0.55, 0.51), 0.42); wall = mat((0.52, 0.48, 0.40), 0.85); floor = mat((0.12, 0.06, 0.03), 0.5); frame = mat((0.60, 0.58, 0.53), 0.45)
cloth = mat((0.30, 0.22, 0.13), 0.95)
# model y = -GLB z: wall face 0, ledge edge -0.046, glass 0.75
box((-1.95, -0.046, H - 0.05), (1.95, 0.75, H - 0.0002), paint)
box((-1.95, 0.0, 0), (1.95, 0.75, H - 0.05), wall)
box((-3.2, -6, -0.05), (3.2, 0.9, 0), floor)
box((-3.2, 0.0, 0), (-1.95, 0.9, 2.7), wall); box((1.95, 0.0, 0), (3.2, 0.9, 2.7), wall); box((-1.95, 0.0, 2.3), (1.95, 0.9, 2.7), wall)
for x in (-1.95, -0.68, 0.63, 1.905):
    box((x, 0.75, H), (x + 0.045, 0.80, 2.3), frame)
box((-1.95, 0.75, H), (1.95, 0.80, H + 0.05), frame); box((-1.95, 0.75, 1.65), (1.95, 0.80, 1.69), frame)

def curtain(x0, x1):      # stand-in folds, just in front of the wall's face
    n = 60
    xs = [x0 + (x1 - x0) * i / n for i in range(n + 1)]
    v = [(x, -0.075 + 0.022 * math.sin(x * 48), z) for z in (0.04, 2.35) for x in xs]
    me = bpy.data.meshes.new('c'); me.from_pydata(v, [], [(i, i + 1, i + n + 2, i + n + 1) for i in range(n)]); me.materials.append(cloth)
    sc.collection.objects.link(bpy.data.objects.new('c', me))

curtain(-2.05, -1.06); curtain(1.59, 2.05)

sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'
sc.cycles.samples = samples; sc.cycles.use_denoising = True
sc.render.threads_mode = 'FIXED'; sc.render.threads = 6
sc.view_settings.view_transform = 'AgX'
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.42, 0.55, 0.78, 1); bg.inputs[1].default_value = 0.9
sun = bpy.data.lights.new('sun', 'SUN'); sun.energy = 3.2; sun.color = (1.0, 0.87, 0.68); sun.angle = math.radians(0.6)
o = bpy.data.objects.new('sun', sun); sc.collection.objects.link(o)
o.rotation_euler = Vector((0.55, -0.55, -0.63)).to_track_quat('-Z', 'Y').to_euler()     # late afternoon, in through the window
def area(loc, energy, size, col, target):
    l = bpy.data.lights.new('a', 'AREA'); l.energy = energy; l.size = size; l.color = col
    o = bpy.data.objects.new('a', l); sc.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    o.visible_camera = False
area((0.0, 0.9, 1.45), 26, 1.6, (0.85, 0.91, 1.0), (0, 0, H))        # the sky in the window
area((-0.8, -2.8, 2.0), 30, 2.0, (1.0, 0.93, 0.84), (0, 0, H))        # the room behind the viewer

def shot(name, eye, target, fov, res):
    cam = bpy.data.cameras.new('c'); cam.angle = math.radians(fov); cam.clip_start = 0.02
    o = bpy.data.objects.new('c', cam); sc.collection.objects.link(o); o.location = eye
    o.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = o; sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.filepath = f'{L}/work/{tag}_{name}.png'
    bpy.ops.render.render(write_still=True)

# eye 1.6 m over the floor; distances are from the group, out into the room
if 'far' in views: shot('far', (0.9, -3.8, 1.6), (-0.2, 0.2, H + 0.05), 45, (1280, 720))
if 'stand' in views: shot('stand', (0.15, -2.3, 1.6), (0.05, 0.2, H + 0.06), 62, (1280, 720))
if 'high' in views: shot('high', (0.1, -1.3, 1.6), (0.05, 0.22, H), 84, (1280, 720))
if 'near' in views: shot('near', (-0.62, -0.62, H + 0.60), (-0.62, 0.22, H + 0.06), 60, (1280, 720))
if 'near2' in views: shot('near2', (0.55, -0.60, H + 0.60), (0.58, 0.22, H + 0.05), 62, (1280, 720))

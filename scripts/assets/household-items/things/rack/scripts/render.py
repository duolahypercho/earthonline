"""Cycles on the CPU: a rack GLB on a plain white counter from the two game cameras, plus a front and an end view.
  sh blender.sh render.py <glb> <tag> [views]"""
import json, math, os, sys
import bpy
from mathutils import Matrix, Vector
here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[sys.argv.index('--') + 1:]
glb, tag = args[0], args[1]
views = args[2].split(',') if len(args) > 2 else ['counter', 'hall', 'front', 'end']
work = os.path.join(here, '..', 'work')
cams = json.load(open(os.path.join(work, 'cams.json')))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=glb)
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 64; sc.cycles.use_denoising = True
sc.cycles.seed = 3
sc.view_settings.view_transform = 'AgX'

def plane(name, verts, col, rough):
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], [list(range(4))]); me.update()
    o = bpy.data.objects.new(name, me); sc.collection.objects.link(o)
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough
    me.materials.append(m)

plane('counter', [(-.9, -.30, 0), (.9, -.30, 0), (.9, .26, 0), (-.9, .26, 0)], (.62, .60, .55), .35)
plane('wall', [(-.9, .26, 0), (.9, .26, 0), (.9, .26, .9), (-.9, .26, .9)], (.55, .52, .46), .8)
wd = bpy.data.worlds.new('w'); sc.world = wd; wd.use_nodes = True
bg = next(n for n in wd.node_tree.nodes if n.type == 'BACKGROUND')
bg.inputs['Color'].default_value = (.55, .50, .44, 1); bg.inputs['Strength'].default_value = .55

def area(name, at, power, size, col):
    l = bpy.data.lights.new(name, 'AREA'); l.energy = power; l.size = size; l.color = col
    o = bpy.data.objects.new(name, l); sc.collection.objects.link(o); o.location = at
    o.rotation_euler = (Vector((0, 0, .1)) - Vector(at)).to_track_quat('-Z', 'Y').to_euler()

area('window', (1.1, -.05, .75), 9, .5, (1.0, .97, .93))       # kitchen window side
area('room', (-.6, -1.3, 1.5), 7, 1.0, (1.0, .92, .82))

cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co

def place(eye, s, u, f):
    s, u, f = Vector(s), Vector(u), Vector(f)
    co.matrix_world = Matrix(((s.x, u.x, -f.x, eye[0]), (s.y, u.y, -f.y, eye[1]), (s.z, u.z, -f.z, eye[2]), (0, 0, 0, 1)))

for v in views:
    r = sc.render
    if v in ('counter', 'hall'):
        c = cams[v]; place(c['eye'], c['right'], c['up'], c['forward'])
        cam.type = 'PERSP'; cam.sensor_fit = 'VERTICAL'; cam.angle_y = math.radians(42.55)
        r.resolution_x, r.resolution_y = 1920, 1080
        cx, cy = c['centre']
        w, h = (500, 420) if v == 'counter' else (200, 168)
        cy -= 45 if v == 'counter' else 18
        r.use_border = r.use_crop_to_border = True
        r.border_min_x, r.border_max_x = (cx - w / 2) / 1920, (cx + w / 2) / 1920
        r.border_min_y, r.border_max_y = 1 - (cy + h / 2) / 1080, 1 - (cy - h / 2) / 1080
    else:
        r.use_border = r.use_crop_to_border = False
        cam.type = 'ORTHO'; cam.ortho_scale = .52
        r.resolution_x, r.resolution_y = 640, 440
        if v == 'front':
            place((0, -1.5, .14), (1, 0, 0), (0, 0, 1), (0, 1, 0))
        elif v == 'end':
            place((-1.5, 0, .14), (0, -1, 0), (0, 0, 1), (1, 0, 0))
        else:
            place((0, 0, 1.5), (1, 0, 0), (0, 1, 0), (0, 0, -1))
    r.filepath = os.path.join(work, f'{tag}_{v}.png')
    bpy.ops.render.render(write_still=True)
    print('RENDERED', r.filepath)

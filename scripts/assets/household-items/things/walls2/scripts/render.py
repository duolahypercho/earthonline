"""Old and new in the same room light, CPU Cycles. blender.sh render.py walls|jacket|lamp [only-new]
A window to the left (an area light and, for the sheen, a bright pane), a soft room around."""
import bpy, os, sys, math
import numpy as np
from mathutils import Vector
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

R = f'{C.WORK}/renders'; os.makedirs(R, exist_ok=True)

def B(p): return Vector((p[0], -p[2], p[1]))                 # glTF point -> Blender

def mat(name, color, rough=0.8, emit=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*color, 1); b.inputs['Roughness'].default_value = rough
    if emit:
        b.inputs['Emission Color'].default_value = (*color, 1); b.inputs['Emission Strength'].default_value = emit
    return m

def plane(corners, m):
    me = bpy.data.meshes.new('p'); me.from_pydata([B(c) for c in corners], [], [(0, 1, 2, 3)]); me.materials.append(m)
    o = bpy.data.objects.new('p', me); bpy.context.scene.collection.objects.link(o); return o

def reset(samples=48):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    S = bpy.context.scene
    S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = samples; S.cycles.use_denoising = True
    S.view_settings.view_transform = 'AgX'
    w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True
    bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.55, 0.56, 0.60, 1); bg.inputs[1].default_value = 0.75
    return S

def window(centre, size, towards, power):
    """a pane that shows in reflections, with an area light just before it."""
    c = Vector(B(centre)); t = Vector(B(towards))
    d = (t - c).normalized()
    right = d.cross(Vector((0, 0, 1))).normalized(); up = right.cross(d).normalized()
    w, h = size
    me = bpy.data.meshes.new('win'); vs = [c + right * sx * w / 2 + up * sy * h / 2 for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    me.from_pydata(vs, [], [(0, 1, 2, 3)]); me.materials.append(mat('sky', (0.75, 0.82, 0.95), 1.0, 2.2))
    o = bpy.data.objects.new('win', me); bpy.context.scene.collection.objects.link(o)
    o.visible_diffuse = False; o.visible_shadow = False
    for k in (-1, 1):                                                        # its bars
        bar = bpy.data.meshes.new('bar'); q = c + d * 0.004 + right * k * w / 6
        bar.from_pydata([q + right * sx * 0.018 + up * sy * h / 2 for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [], [(0, 1, 2, 3)])
        bar.materials.append(mat('bar', (0.08, 0.08, 0.08), 0.6))
        b = bpy.data.objects.new('bar', bar); bpy.context.scene.collection.objects.link(b); b.visible_diffuse = False
    l = bpy.data.lights.new('a', 'AREA'); l.shape = 'RECTANGLE'; l.size = w; l.size_y = h; l.energy = power; l.color = (1.0, 0.95, 0.88)
    lo = bpy.data.objects.new('a', l); bpy.context.scene.collection.objects.link(lo); lo.location = c + d * 0.02
    lo.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler(); lo.visible_glossy = False

def bring(path, at=(0, 0, 0), yaw=0.0):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        if o.parent is None:
            o.rotation_mode = 'XYZ'; o.location = Vector(o.location) + B(at); o.rotation_euler.z += yaw
    return new

def shot(path, eye, look, lens, res=(900, 675)):
    S = bpy.context.scene
    cam = bpy.data.cameras.new('c'); cam.lens = lens; cam.sensor_width = 36
    o = bpy.data.objects.new('c', cam); S.collection.objects.link(o); o.location = B(eye)
    o.rotation_euler = (B(look) - B(eye)).to_track_quat('-Z', 'Y').to_euler()
    S.camera = o; S.render.resolution_x, S.render.resolution_y = res; S.render.filepath = path
    S.render.image_settings.file_format = 'PNG'
    bpy.ops.render.render(write_still=True)

WALL = (0.44, 0.47, 0.49)
def paths(item, which):
    if which == 'old': return [f'{C.INSTALLED}/{f}' for f in C.OLD[item]]
    return [f'{C.OUT}/{item}/{os.path.basename(f).replace("-8e834c42", "")}' for f in C.OLD[item]]

def walls(which_list, only):
    # the room's three items on one wall, laid out so one view takes them all
    place = dict(frames_wall_mixed=(-0.55, 1.55, 0), picture_frame_white_wide=(0.62, 1.58, 0), picture_frame_thin_print=(1.45, 1.50, 0))
    for which in which_list:
        reset()
        for item, at in place.items():
            for p in paths(item, which): bring(p, at)
        plane([(-3, 0, -0.001), (3, 0, -0.001), (3, 2.8, -0.001), (-3, 2.8, -0.001)], mat('wall', WALL, 0.85))
        plane([(-3, 0, 0), (-3, 0, 4), (3, 0, 4), (3, 0, 0)], mat('floor', (0.16, 0.08, 0.04), 0.5))
        window((-2.3, 1.55, 1.25), (1.3, 1.4), (0.2, 1.4, 0.3), 85)
        shot(f'{R}/walls_{which}_3m.png', (0.35, 1.6, 3.0), (0.35, 1.5, 0), 45)
        shot(f'{R}/walls_{which}_1m5.png', (-0.15, 1.55, 1.5), (-0.4, 1.52, 0), 35)
        shot(f'{R}/walls_{which}_single.png', (1.2, 1.55, 1.5), (1.0, 1.52, 0), 35)
        shot(f'{R}/walls_{which}_close1.png', (-0.66, 1.66, 0.75), (-0.8, 1.55, 0), 40)
        shot(f'{R}/walls_{which}_close2.png', (-0.35, 1.45, 0.75), (-0.45, 1.40, 0), 40)
        shot(f'{R}/walls_{which}_close3.png', (-0.05, 1.62, 0.8), (-0.2, 1.55, 0), 38)
        # seen across the window, where the sheen shows
        shot(f'{R}/walls_{which}_glare.png', (2.0, 1.55, 1.35), (-0.25, 1.52, 0), 45)

def jacket(which_list, only):
    for which in which_list:
        reset()
        bring(C.CHAIR)
        for p in paths('jacket_over_chair', which): bring(p)
        plane([(-3, 0, -2.2), (-3, 0, 3.6), (3, 0, 3.6), (3, 0, -2.2)], mat('floor', (0.16, 0.08, 0.04), 0.5))
        plane([(-3, 0, -2.2), (3, 0, -2.2), (3, 2.8, -2.2), (-3, 2.8, -2.2)], mat('wall', WALL, 0.85))
        window((-2.2, 1.45, 0.3), (1.2, 1.4), (0, 0.7, -0.1), 55)
        def at(dist, az, height, look=(0, 0.66, -0.1)):
            return (look[0] + dist * math.sin(az), height, look[2] + dist * math.cos(az))
        v = dict(front_1m5=(at(1.5, 0.5, 1.5), 55), back_1m5=(at(1.5, math.pi - 0.55, 1.5), 55), front_3m=(at(3.0, 0.45, 1.6), 55), side=(at(1.5, -math.pi / 2, 1.05), 60),
                 side_r=(at(1.5, math.pi / 2, 1.05), 60), back=(at(1.5, math.pi, 1.1), 60), close_top=((0.45, 1.35, 0.25), 60), close_back=((-0.35, 1.2, -0.95), 50), close_pocket=((0.3, 0.95, -0.95), 60))
        for n, (eye, lens) in v.items():
            if only and n not in only: continue
            look = (0.05, 0.7, -0.3) if n == 'close_pocket' else (0.02, 0.86, -0.22) if n.startswith('close') else (0, 0.66, -0.1)
            shot(f'{R}/jacket_{which}_{n}.png', eye, look, lens, (700, 800))

def lamp(which_list, only):
    for which in which_list:
        reset()
        for p in paths('table_lamp_cloth_shade', which): bring(p, (0, 0.55, 0))
        plane([(-0.35, 0.55, -0.3), (-0.35, 0.55, 0.3), (0.35, 0.55, 0.3), (0.35, 0.55, -0.3)], mat('table', (0.07, 0.04, 0.025), 0.4))
        plane([(-3, 0, -0.42), (3, 0, -0.42), (3, 2.8, -0.42), (-3, 2.8, -0.42)], mat('wall', WALL, 0.85))
        window((-2.0, 1.5, 0.5), (1.2, 1.4), (0, 1.0, 0), 45)
        shot(f'{R}/lamp_{which}_1m5.png', (0.3, 1.4, 1.47), (0, 0.97, 0), 70, (700, 700))
        shot(f'{R}/lamp_{which}_3m.png', (0.5, 1.6, 2.95), (0, 0.9, 0), 70, (700, 700))
        shot(f'{R}/lamp_{which}_close.png', (0.18, 1.3, 0.85), (0, 1.05, 0), 60, (700, 700))
        shot(f'{R}/lamp_{which}_back.png', (-0.25, 1.3, -0.40), (0, 1.05, 0), 30, (700, 700))

if __name__ == '__main__':
    a = C.args()
    which = ['new'] if 'only-new' in a else ['old', 'new']
    only = [x for x in a[1:] if x != 'only-new']
    dict(walls=walls, jacket=jacket, lamp=lamp)[a[0]](which, only)

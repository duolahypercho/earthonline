"""Each floor from its door at 1.62 m, soft light from its window's side, plain stand-in boxes where the plan's
fixtures stand (not items); then side by side with the nearest reference photo (looking only).
render.py ROUND [kitchen bath bedroom]   -> out/rounds/<round>/*.jpg and out/compare_*.jpg"""
import bpy, os, sys, math, json
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ITEMS = {'kitchen': ('floor_vinyl_kitchen', 'floor_threshold_oak_081', 'g_kitchen/l141614110.jpg'),
         'bath': ('floor_tile_bath', 'floor_threshold_oak_081', 'h_interior/c149648646.jpg'),
         'bedroom': ('floor_fir_bedroom', 'floor_threshold_oak_081', 'g_kitchen/c8267168.jpg')}

def plain(name, rgb, rough=0.9):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*rgb, 1); b.inputs['Roughness'].default_value = rough
    return m

def box(x0, x1, y0, y1, z0, z1, mat):
    bpy.ops.mesh.primitive_cube_add(location=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    o = bpy.context.object; o.scale = ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)
    o.data.materials.append(mat)
    return o

def put(item, x, y, yaw=0):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f'{OUT}/{item}/{item}.glb')
    for o in set(bpy.data.objects) - before:
        if o.parent is None:
            o.location = (x, y, 0); o.rotation_mode = 'XYZ'; o.rotation_euler.z += math.radians(yaw)

def area(loc, at, sx, sy, power, color):
    L = bpy.data.lights.new('a', 'AREA'); L.shape = 'RECTANGLE'; L.size = sx; L.size_y = sy; L.energy = power; L.color = color
    o = bpy.data.objects.new('a', L); bpy.context.scene.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()

def camera(loc, at, lens):
    c = bpy.data.cameras.new('c'); c.lens = lens; c.clip_start = 0.02
    o = bpy.data.objects.new('c', c); bpy.context.scene.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.camera = o

def shot(path, res, samples):
    S = bpy.context.scene
    S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = samples; S.cycles.use_denoising = True
    S.render.threads_mode = 'FIXED'; S.render.threads = 4
    S.render.resolution_x, S.render.resolution_y = res
    S.render.image_settings.file_format = 'JPEG'; S.render.image_settings.quality = 93
    S.render.filepath = path
    bpy.ops.render.render(write_still=True)

def scene(which):
    """the room in plan metres; returns the camera's place and aim."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    S = bpy.context.scene; S.view_settings.view_transform = 'AgX'; S.view_settings.exposure = 0.25
    w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True
    bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND')
    bg.inputs[0].default_value = (0.6, 0.65, 0.75, 1); bg.inputs[1].default_value = 0.15
    floor_item, sill, _ = ITEMS[which]
    x0, y0, x1, y1 = rect(floor_item)
    put(floor_item, (x0 + x1) / 2, (y0 + y1) / 2)
    wall = plain('wall', (0.53, 0.52, 0.50)); base = plain('base', (0.56, 0.54, 0.49), 0.45)
    wood = plain('lam', (0.085, 0.042, 0.018), 0.45); white = plain('white', (0.62, 0.62, 0.60), 0.3)
    top = plain('top', (0.55, 0.54, 0.52), 0.4); cloth = plain('cloth', (0.25, 0.23, 0.22))
    hall = plain('hall', (0.10, 0.055, 0.025), 0.55)
    H = plan.LIVING_H; t = PART
    door = DOORS[0][f'{which}_door']; dx, dy = door['at']; dw = door['width_m']
    put(sill, dx, dy, 90 if door['axis'] == 'x' else 0)
    box(x0 - 0.1, x1 + 0.1, y0 - 0.1, y1 + 0.1, H, H + 0.1, wall)
    def wall_x(yy0, yy1, holes=()):            # a wall along x at y yy0..yy1
        a = x0 - t
        for h0, h1, z0, z1 in holes:
            box(a, h0, yy0, yy1, 0, H, wall)
            if z0 > 0: box(h0, h1, yy0, yy1, 0, z0, wall)
            box(h0, h1, yy0, yy1, z1, H, wall); a = h1
        box(a, x1 + t, yy0, yy1, 0, H, wall)
    def wall_y(xx0, xx1, holes=()):
        a = y0
        for h0, h1, z0, z1 in holes:
            box(xx0, xx1, a, h0, 0, H, wall); box(xx0, xx1, h0, h1, z1, H, wall); a = h1
        box(xx0, xx1, a, y1, 0, H, wall)
    window = None
    if which == 'bath':
        wall_x(y0 - t, y0); wall_x(y1, y1 + t); wall_y(x0 - t, x0)
        wall_y(x1, x1 + t, [(dy - dw / 2, dy + dw / 2, 0, 2.03)])
        box(x1 + t, x1 + 1.0, y0, y1, -0.05, 0.001, hall)
    else:
        win = next(q for q in LEVEL[0]['windows'] if q['id'] == f'{which}_window')
        wx = win['at'][0] if isinstance(win['at'][0], float) else win['at'][0][0]
        hw = win['width_m'] / 2
        wall_x(y0 - t, y0, [(dx - dw / 2, dx + dw / 2, 0, 2.03)])
        wall_x(y1, y1 + t, [(wx - hw, wx + hw, win['sill_m'], win['head_m'])])
        wall_y(x0 - t, x0); wall_y(x1, x1 + t)
        box(x0, x1, y0 - 1.2, y0 - t, -0.05, 0.001, hall)
        window = (wx, hw, win['sill_m'], win['head_m'])
    bb = plan.BASEBOARD; e = 0.014
    for a, b, c, d in ((x0, x0 + e, y0, y1), (x1 - e, x1, y0, y1), (x0, x1, y1 - e, y1), (x0, x1, y0, y0 + e)):
        if which != 'bath' and c == y0 and d == y0 + e:
            box(a, dx - dw / 2, c, d, 0, bb, base); box(dx + dw / 2, b, c, d, 0, bb, base); continue
        if which == 'bath' and a == x1 - e:
            box(a, b, c, dy - dw / 2, 0, bb, base); box(a, b, dy + dw / 2, d, 0, bb, base); continue
        box(a, b, c, d, 0, bb, base)
    if window:
        wx, hw, z0, z1 = window
        area((wx, y1 - 0.02, (z0 + z1) / 2), (wx - 0.1, y1 - 2.0, 0.3), 2 * hw, z1 - z0, 55, (0.93, 0.96, 1.0))
        area(((x0 + x1) / 2, (y0 + y1) / 2, H - 0.05), ((x0 + x1) / 2, (y0 + y1) / 2, 0), 1.6, 1.6, 16, (1.0, 0.92, 0.82))
    else:
        area((x0 + 0.95, y0 + 1.05, H - 0.45), (x0 + 1.0, y0 + 1.1, 0), 0.35, 0.35, 26, (1.0, 0.86, 0.68))
        area((x0 + 0.1, y0 + 1.6, 1.9), (x1, y0 + 1.0, 0.2), 0.8, 0.9, 12, (0.92, 0.95, 1.0))
    if which == 'kitchen':
        toe = y1 - 0.639
        box(plan.RUN_X0, x1, toe + 0.075, y1, 0, 0.10, hall)
        box(plan.RUN_X0, x1, toe, y1, 0.10, 0.876, wood); box(plan.RUN_X0, x1, toe - 0.02, y1, 0.876, 0.914, top)
        box(x1 - 0.68, x1, y0 + 0.87, y0 + 1.63, 0, 0.91, white)                        # range
        box(x1 - 0.61, x1, y0 + 1.64, y0 + 2.10, 0, 0.876, wood); box(x1 - 0.635, x1, y0 + 1.64, y0 + 2.10, 0.876, 0.914, top)
        box(x0 + 0.02, x0 + 0.82, y0 + 0.06, y0 + 0.82, 0.02, 1.70, white)              # fridge
    elif which == 'bath':
        tl, tw, th = plan.SIZES['bathtub_alcove']
        box(x1 - tl, x1, y1 - tw, y1 - tw + 0.09, 0, th, white); box(x1 - tl, x1, y1 - 0.09, y1, 0, th, white)
        box(x1 - tl, x1 - tl + 0.1, y1 - tw, y1, 0, th, white); box(x1 - 0.1, x1, y1 - tw, y1, 0, th, white)
        box(x0 + 0.02, x0 + 0.22, y0 + 0.99, y0 + 1.44, 0.37, 0.73, white)              # toilet tank, bowl, foot
        box(x0 + 0.24, x0 + 0.70, y0 + 1.04, y0 + 1.39, 0.30, 0.40, white); box(x0 + 0.20, x0 + 0.52, y0 + 1.12, y0 + 1.31, 0, 0.30, white)
        box(x0, x0 + 0.44, y0 + 0.18, y0 + 0.74, 0.70, 0.86, white); box(x0 + 0.10, x0 + 0.28, y0 + 0.38, y0 + 0.54, 0, 0.70, white)
    else:
        by = y1 - 1.42
        for lx in (x1 - 1.95, x1 - 0.12):
            for ly in (by - 0.78, by + 0.72): box(lx, lx + 0.06, ly, ly + 0.06, 0, 0.3, wood)
        box(x1 - 1.97, x1 - 0.02, by - 0.80, by + 0.80, 0.28, 0.55, cloth)
        box(x1 - 0.56, x1 - 0.05, y1 - 0.55, y1 - 0.04, 0, 0.616, wood)
    if which == 'kitchen': return (dx + 0.05, y0 - 0.10, 1.62), (dx - 0.55, y0 + 1.9, 0.0), 21
    if which == 'bedroom': return (dx + 0.05, y0 - 0.10, 1.62), (dx + 0.45, y0 + 1.9, 0.0), 21
    return (x1 + 0.10, dy - 0.02, 1.62), (x0 + 0.55, dy + 0.55, 0.0), 19

a = args(); rnd = a[0]; want = a[1:] or list(ITEMS)
R = os.path.join(OUT, '..', 'out', 'rounds', rnd)
os.makedirs(R, exist_ok=True)
for which in want:
    eye, at, lens = scene(which)
    camera(eye, at, lens); shot(f'{R}/{which}_door.jpg', (1400, 1050), 48)
    # a second look, nearer: standing in the room, looking down at the worn place
    x0, y0, x1, y1 = rect(ITEMS[which][0])
    spot = {'kitchen': (plan.SINK_X - 0.35, y1 - 0.95), 'bath': (x0 + 0.85, y0 + 1.15), 'bedroom': (x0 + 0.65, y0 + 1.3)}[which]
    camera((spot[0] + 0.25, spot[1] - 0.75, 1.62 if which != 'bath' else 1.3), (spot[0], spot[1], 0.0), 40)
    shot(f'{R}/{which}_down.jpg', (900, 700), 48)
    ref = load(os.path.join(ROOT, 'refs', 'photos', ITEMS[which][2]))
    mine = load(f'{R}/{which}_door.jpg')
    H_ = 600
    rw = int(ref.shape[1] * H_ / ref.shape[0]); mw = int(mine.shape[1] * H_ / mine.shape[0])
    both = np.ones((H_, rw + mw + 10, 3), np.float32)
    both[:, :mw] = resize(mine, mw, H_); both[:, mw + 10:] = resize(ref, rw, H_)
    if both.shape[1] > 1600: both = resize(both, 1600, int(H_ * 1600 / both.shape[1]))
    save(f'{R}/compare_{which}.jpg', np.ascontiguousarray(both, np.float32), 92)
    save(f'{OUT}/compare_{which}.jpg', np.ascontiguousarray(both, np.float32), 92)
    print('RENDERED', which)

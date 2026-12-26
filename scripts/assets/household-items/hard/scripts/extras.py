"""Hall furnace grille, dish rack with dishes, kettle, mail pile, book stack. run.sh extras.py [item ...]
Frame: x right, y back, z up; front -y (+Z in the GLB). Counter-top items: origin at the centre of the
footprint on the underside. The grille is a wall item: origin in the middle of its back, on the wall.
No normal or height detail is generated here: relief comes from the scanned sets and the geometry.
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import lib
from lib import V, Surf, srgb8, sstep

IN = 0.0254


def circle(r, n):
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def run(item, make, surfs, paint, res, box, note, sizes, **kw):
    lib.export(item, make, surfs, paint, res, [], box, note, sizes, 'extras.py', seed=sum(map(ord, item)), **kw)


# ------------------------------------------------------------ wall furnace grille
# 16 x 65-3/4 in: the overall unit of a current top-vent wall furnace (Williams Monterey 2509622A, retailer listings).
# A drawing of the old grille face itself was not found, so the face takes that size; 25 mm projection chosen.
def grille():
    W, H, D = 16 * IN, 65.75 * IN, 0.025
    hw, hh = W / 2, H / 2
    paint_m, dark_m = 'face:painted-metal:interior', 'cavity:metal:interior'
    surfs = {'face': Surf('Paint001', 0.45, srgb8(203, 192, 164), contrast=0.12, rough=0.42, rough_var=0.4, bump=0.3),
             'cavity': Surf('Metal032', 0.25, srgb8(40, 36, 31), contrast=0.6, rough=0.65, bump=0.5),
             'screw': Surf('Metal049A', 0.20, srgb8(150, 140, 120), contrast=0.5, rough=0.4, bump=0.4, metal=1.0)}
    fields = [(hh - 0.075 - 0.42, hh - 0.075), (-hh + 0.085, -hh + 0.085 + 0.33)]      # warm air out above, return air below
    fx = hw - 0.040

    def make(m):
        kw = dict(bevel=0.0035, grain='z')
        m.box('frame_L', (-hw, -D, -hh), (-fx, 0, hh), paint_m, skip='+y', **kw)
        m.box('frame_R', (fx, -D, -hh), (hw, 0, hh), paint_m, skip='+y', **kw)
        edges = [-hh, fields[1][0], fields[1][1], fields[0][0], fields[0][1], hh]
        for tag, z0, z1 in (('foot', edges[0], edges[1]), ('mid', edges[2], edges[3]), ('head', edges[4], edges[5])):
            m.box(f'panel_{tag}', (-fx, -D + 0.002, z0), (fx, -D + 0.008, z1), paint_m, bevel=0.001, skip='+y -x +x', grain='x')
        for f, (z0, z1) in enumerate(fields):
            m.box(f'back_{f}', (-fx, -0.002, z0), (fx, 0.0, z1), dark_m, bevel=0.0, skip='+y -x +x +z -z')
            n = int((z1 - z0) / 0.024)
            for i in range(n):
                z = z0 + (i + 0.5) * (z1 - z0) / n
                droop = -0.004 if (f == 0 and i == 6) else 0.0        # one bent louvre
                path = [V(-fx, -0.014, z), V(-0.02, -0.014, z + droop * 0.4), V(0.03, -0.014, z + droop), V(fx, -0.014, z)]
                sec = [(u * math.cos(0.75) - v * math.sin(0.75), u * math.sin(0.75) + v * math.cos(0.75))
                       for u, v in ((-0.0095, -0.0008), (0.0095, -0.0008), (0.0095, 0.0008), (-0.0095, 0.0008))]
                m.sweep(f'louvre_{f}_{i}', path, sec, paint_m, caps=False, up=(0, 0, 1), smooth=30.0, detail=1 if i % 2 else 0, collide=False)
            for k, x in enumerate((-fx / 3, fx / 3)):
                m.box(f'rib_{f}_{k}', (x - 0.004, -D + 0.001, z0), (x + 0.004, -D + 0.006, z1), paint_m, bevel=0.0012, skip='-z +z +y', detail=1)
        # the little access flap for the pilot, with its turn catch
        m.box('flap', (-0.085, -D - 0.001, -0.16), (0.085, -D + 0.002, -0.05), paint_m, bevel=0.0008, skip='+y', grain='x', detail=1)
        m.lathe('catch', (0.055, -D - 0.001, -0.105), (0, -1, 0), [(0.011, 0.0), (0.010, 0.006), (0.006, 0.008), (0.0, 0.0085)], paint_m, segs=20, detail=1)
        for k, (x, z) in enumerate(((-hw + 0.02, hh - 0.022), (hw - 0.02, hh - 0.022), (-hw + 0.02, -hh + 0.022), (hw - 0.02, -hh + 0.022))):
            m.lathe(f'screw_{k}', (x, -D, z), (0, -1, 0), [(0.0055, 0.0), (0.0045, 0.0018), (0.0, 0.0024)], 'screw:metal:interior', segs=14, detail=1)

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        if c.mat.startswith('face'):
            c.alb *= (1 + (c.noise(0.35, 3, 2)[..., None] - 0.5) * 0.08)
            top = fields[0][1]
            # heat has browned the enamel over the warm-air louvres
            c.mix(np.exp(-(((z - top - 0.02) / 0.05) ** 2)) * np.exp(-((x / 0.17) ** 4)) * 0.55, srgb8(150, 112, 62))
            c.mix(sstep(fields[0][0], top, z) * (z < top) * 0.18, srgb8(166, 128, 72))
            up = sstep(0.3, 0.85, c.N[..., 2])
            c.mix(up * (0.35 + 0.3 * c.noise(0.12, 7)), srgb8(118, 108, 90), rough=0.85)
            low = 1 - sstep(-hh + 0.04, -hh + 0.20, z)
            c.mix(sstep(0.68, 0.78, c.noise(0.008, 9, 3, (0.2, 1, 1))) * low * 0.5, srgb8(96, 86, 70), rough=0.6)
            chip = sstep(0.78, 0.83, c.noise(0.007, 11, 2)) * (1 - sstep(0.002, 0.007, c.edge()))
            c.mix(chip * c.of('frame', 'panel', 'flap'), srgb8(92, 66, 46), rough=0.55)
        elif c.mat.startswith('cavity'):
            c.mix(sstep(0.4, 0.8, c.noise(0.04, 13)) * 0.5, srgb8(92, 82, 66), rough=0.9)
    run('furnace_grille', make, surfs, paint, 4096, [((-hw, -D, -hh), (hw, 0, hh))],
        'old wall-furnace face modelled from scratch: louvred outlet and return, pilot flap; heat browning, dust, scuffs, chips, one bent louvre',
        {'face': '0.406 x 1.670 m: overall unit of a current top-vent wall furnace (Williams Monterey 2509622A listings); face drawing not found',
         'not_found': '25 mm projection, louvre pitch 24 mm, frame width: not found, chosen', 'mount': 'bottom about 0.1 m above the floor: chosen'},
        anchor='middle of the back, on the wall; front +Z in the GLB')


# ------------------------------------------------------------ dish rack with dishes
# 13.81 x 17.62 in wire drainer (Rubbermaid, retailer listing doitbest 625050), 6 in high (listing of the same range).
def dish_rack():
    W, D, H = 17.62 * IN, 13.81 * IN, 6.0 * IN
    hw, hd = W / 2, D / 2
    wire_m, tray_m, plate_m, cup_m = 'wire:stainless:interior', 'tray:plastic:interior', 'plate:plaza:interior', 'cup:painted-metal:interior'
    cup_m, plate_m = 'cup:interior', 'plate:interior'
    surfs = {'wire': Surf('Metal049A', 0.20, srgb8(186, 186, 184), contrast=0.3, rough=0.24, rough_var=0.3, bump=0.2, metal=1.0),
             'tray': Surf('Plastic013B', 0.30, srgb8(206, 204, 196), contrast=0.3, rough=0.4, bump=0.3),
             'plate': Surf('Porcelain002', 0.35, srgb8(226, 222, 210), contrast=0.08, rough=0.12, rough_var=0.15, bump=0.06),
             'cup': Surf('Porcelain002', 0.25, srgb8(74, 102, 128), contrast=0.1, rough=0.14, rough_var=0.15, bump=0.06)}
    plates = [(-0.130, 0.127, 0.0), (-0.088, 0.127, 0.05), (-0.044, 0.102, -0.04)]     # x, radius, lean
    floor_z = 0.030

    def make(m):
        r = 0.0032
        for tag, z, inset in (('rim', H - r, 0.0), ('base', floor_z, 0.012)):
            ring = m.rrect(0, 0, W - 2 * inset - 2 * r, D - 2 * inset - 2 * r, 0.040, z, 6)
            m.tube(f'{tag}', ring + [ring[0]], r, wire_m, segs=10, caps=False, smooth=60.0, collide=False)
        for k, (x, y) in enumerate([(sx * (hw - 0.04), sy * (hd - r)) for sx in (-1, 0, 1) for sy in (-1, 1)] + [(sx * (hw - r), 0.0) for sx in (-1, 1)]):
            m.tube(f'post_{k}', [V(x * 0.975, y * 0.972, floor_z), V(x, y, H - r)], 0.0026, wire_m, segs=8, detail=1, collide=False)
        for k in range(8):      # floor wires, front to back
            x = -hw + 0.045 + k * (W - 0.09) / 7
            m.tube(f'bar_{k}', [V(x, -hd + 0.014, floor_z), V(x, hd - 0.014, floor_z)], 0.0022, wire_m, segs=8, detail=1, collide=False)
        for i in range(6):      # plate dividers: two rows of small loops
            x = -0.151 + i * 0.043
            for j, y in enumerate((-0.075, 0.075)):
                path = [V(x, y - 0.012, floor_z), V(x, y - 0.010, floor_z + 0.052), V(x, y, floor_z + 0.066), V(x, y + 0.010, floor_z + 0.052), V(x, y + 0.012, floor_z)]
                m.tube(f'loop_{i}_{j}', lib.spline(path, 5 if m.lod == 0 else 2), 0.0022, wire_m, segs=8, detail=1, collide=False)
        for k, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
            m.lathe(f'foot_{k}', (sx * (hw - 0.045), sy * (hd - 0.040), 0.0), (0, 0, 1), [(0.0, 0.0), (0.009, 0.0), (0.009, 0.008), (0.004, floor_z - 0.001)],
                    tray_m, segs=14, detail=1, collide=False)
        rr = lambda i, z: m.rrect(0, 0, W - 0.020 - 2 * i, D - 0.020 - 2 * i, 0.034, z, 6)
        m.loft('tray', [rr(0.0, 0.016), rr(0.001, 0.019), rr(0.004, 0.019), rr(0.008, 0.009), rr(0.014, 0.0075)], tray_m, cap=(0, 0, 1), smooth=50.0)
        for k, (x, rad, lean) in enumerate(plates):
            # profile from the middle of the face, round the lip, to the middle of the back
            prof = [(0.0, 0.0050), (rad * 0.62, 0.0052), (rad * 0.76, 0.0100), (rad * 0.97, 0.0180), (rad, 0.0165), (rad * 0.97, 0.0135),
                    (rad * 0.74, 0.0050), (rad * 0.62, 0.0022), (rad * 0.58, 0.0), (rad * 0.52, 0.0), (rad * 0.50, 0.0018), (0.0, 0.0016)]
            zc = floor_z + 0.0024 + rad
            axis = V(math.cos(lean), 0, math.sin(lean))
            m.lathe(f'plate_{k}', V(x, 0.006 * (k - 1), zc), axis, list(reversed(prof)), plate_m, segs=56, smooth=50.0, collide=False)
        # one cup upside down on the right
        cx, cy, z0 = 0.128, -0.040, floor_z + 0.0024
        cup = [(0.0, 0.088), (0.024, 0.090), (0.030, 0.092), (0.034, 0.088), (0.0395, 0.010), (0.041, 0.0), (0.0435, 0.001), (0.044, 0.008),
               (0.039, 0.092), (0.035, 0.097), (0.0, 0.096)]
        m.lathe('cup', (cx, cy, z0), (0, 0, 1), cup, cup_m, segs=44, smooth=50.0, collide=False)
        loop = [V(cx + 0.040, cy, z0 + 0.078), V(cx + 0.060, cy, z0 + 0.072), V(cx + 0.069, cy, z0 + 0.052), V(cx + 0.062, cy, z0 + 0.030), V(cx + 0.042, cy, z0 + 0.024)]
        m.tube('cup_handle', lib.spline(loop, 6 if m.lod == 0 else 2), 0.0052, cup_m, segs=14, detail=1, smooth=60.0, collide=False)

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        if c.mat.startswith('wire'):
            c.mix(sstep(0.45, 0.75, c.noise(0.03, 3)) * (1 - sstep(floor_z, floor_z + 0.05, z)) * 0.6, srgb8(176, 166, 138), rough=0.6, metal=0.2)
            c.mix(sstep(0.72, 0.80, c.noise(0.006, 5, 2)) * 0.5, srgb8(120, 84, 48), rough=0.6, metal=0.3)
        elif c.mat.startswith('tray'):
            c.mix(sstep(0.5, 0.8, c.noise(0.07, 7)) * 0.35, srgb8(172, 160, 126), rough=0.25)
            c.mix(np.exp(-((np.hypot(x - 0.06, y - 0.03) - 0.055) / 0.006) ** 2) * 0.45, srgb8(160, 148, 112), rough=0.2)
        elif c.mat.startswith('plate'):
            k = int(c.name.split('_')[1].split('.')[0])
            x0, rad, _ = plates[k]
            r = np.hypot(y - 0.006 * (k - 1), z - (floor_z + 0.0024 + rad))
            c.mix(np.exp(-((r - rad * 0.86) / 0.0022) ** 2) * (0.85 if k < 2 else 0.0), srgb8(96, 118, 140), rough=0.14)
            scratch = sstep(0.70, 0.76, c.noise(0.004, 11 + k, 3, (1, 0.12, 1))) * (r < rad * 0.6)
            c.mix(scratch * 0.18, srgb8(150, 148, 140), rough=0.3)
        else:
            chip = 1 - sstep(0.004, 0.0062, np.linalg.norm(c.P - np.array((0.128 - 0.02, -0.040 - 0.037, floor_z + 0.006), np.float32), axis=-1))
            c.mix(chip, srgb8(204, 196, 178), rough=0.6)
    run('dish_rack', make, surfs, paint, 2048, [((-hw, -hd, 0), (hw, hd, H)), ((-0.14, -0.127, H), (-0.03, 0.127, 0.29))],
        'wire drainer with drip tray, two dinner plates, a side plate and a cup, modelled from scratch; limescale, rust freckles, wear',
        {'rack': '0.448 x 0.351 x 0.152 m: retailer listings for a large wire drainer', 'not_found': 'plate diameters 0.254 / 0.204, cup 0.088 x 0.097, wire 6.4 mm: chosen'})


# ------------------------------------------------------------ kettle
# 9 in high, 9 in across: Primula Avalon 2.5 qt whistling kettle (republicoftea.com listing). Taken as the overall size.
def kettle():
    S = 9 * IN
    steel_m, black_m = 'steel:stainless:interior', 'grip:plastic:interior'
    surfs = {'steel': Surf('Metal049A', 0.30, srgb8(188, 186, 180), contrast=0.15, rough=0.24, rough_var=0.35, bump=0.12, metal=1.0),
             'grip': Surf('Plastic010', 0.20, srgb8(34, 32, 30), contrast=0.3, rough=0.36, bump=0.3)}
    bx = 0.016           # body centre sits right of the footprint centre, the spout reaching left
    R = 0.096

    def make(m):
        prof = [(0.0, 0.0015), (R - 0.014, 0.0), (R - 0.004, 0.004), (R, 0.018), (R * 0.985, 0.048), (R * 0.93, 0.085), (R * 0.82, 0.112),
                (R * 0.64, 0.132), (R * 0.50, 0.140), (R * 0.47, 0.143)]
        m.lathe('body', (bx, 0, 0), (0, 0, 1), prof, steel_m, segs=64, smooth=50.0, collide=False)
        m.lathe('lid', (bx, 0, 0.143), (0, 0, 1), [(R * 0.49, -0.001), (R * 0.49, 0.003), (R * 0.40, 0.012), (R * 0.20, 0.018), (0.0, 0.020)], steel_m, segs=56, smooth=50.0, collide=False)
        m.lathe('knob', (bx, 0, 0.162), (0, 0, 1), [(0.008, 0.0), (0.007, 0.006), (0.016, 0.012), (0.017, 0.022), (0.011, 0.028), (0.0, 0.029)], black_m, segs=36, smooth=50.0, collide=False)
        spout = [V(bx - R * 0.86, 0, 0.066), V(bx - R - 0.010, 0, 0.094), V(-S / 2 + 0.022, 0, 0.130), V(-S / 2 + 0.010, 0, 0.142)]
        fine = lib.spline(spout, 8 if m.lod == 0 else 3)
        m.sweep('spout', fine, circle(0.019, m.segs(32)), steel_m, scale=list(np.linspace(1.15, 0.66, len(fine))), smooth=60.0, caps=False, collide=False)
        d = fine[-1] - fine[-2]; d = d / np.linalg.norm(d)
        m.lathe('whistle', fine[-1] - d * 0.006, d, [(0.0138, 0.0), (0.0150, 0.002), (0.0150, 0.014), (0.0105, 0.018), (0.0, 0.019)], black_m, segs=32, detail=1, collide=False)
        arch = [V(bx - 0.062, 0, 0.132), V(bx - 0.070, 0, 0.180), V(bx - 0.040, 0, 0.212), V(bx, 0, S - 0.011), V(bx + 0.040, 0, 0.212),
                V(bx + 0.070, 0, 0.180), V(bx + 0.062, 0, 0.132)]
        for k, x in enumerate((-0.062, 0.062)):
            m.box(f'ear_{k}', (bx + x - 0.006, -0.012, 0.112), (bx + x + 0.006, 0.012, 0.136), steel_m, bevel=0.003, detail=1, collide=False)
        fine = lib.spline(arch, 8 if m.lod == 0 else 3)
        n = m.segs(28)
        m.sweep('handle', fine, [(0.015 * math.cos(2 * math.pi * k / n), 0.0085 * math.sin(2 * math.pi * k / n)) for k in range(n)], black_m, up=(0, 1, 0), smooth=60.0, collide=False)

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        if c.mat.startswith('steel'):
            # flame tint and baked film climb from the base; water marks and fingerprints above
            low = 1 - sstep(0.008, 0.055, z + (c.noise(0.05, 3) - 0.5) * 0.02)
            c.mix(low * 0.65, srgb8(128, 92, 48), rough=0.4, metal=0.85)
            c.mix((1 - sstep(0.004, 0.016, z)) * 0.6, srgb8(66, 50, 36), rough=0.55, metal=0.5)
            c.mix(sstep(0.66, 0.74, c.noise(0.006, 5, 2)) * sstep(0.07, 0.12, z) * 0.20, srgb8(196, 194, 182), rough=0.45, metal=0.7)
            for k, (px, pz) in enumerate(((0.05, 0.085), (-0.02, 0.10))):
                c.mix((1 - sstep(0.4, 1.0, np.hypot((x - px) / 0.012, (z - pz) / 0.017))) * (y < 0) * 0.3, srgb8(172, 164, 144), rough=0.42, metal=0.75)
        else:
            c.mix(np.exp(-(((x - bx) / 0.04) ** 2)) * sstep(0.19, 0.21, z) * 0.35, srgb8(72, 62, 52), rough=0.2)
    run('kettle', make, surfs, paint, 2048, [((-S / 2, -R, 0), (bx + R, R, 0.165)), ((bx - 0.08, -0.016, 0.165), (bx + 0.08, 0.016, S))],
        'stainless whistling kettle modelled from scratch; flame tint, water marks, finger prints',
        {'overall': '0.229 high, 0.229 across: Primula Avalon 2.5 qt listing', 'not_found': 'body diameter 0.192, spout and handle shape: chosen'})


# ------------------------------------------------------------ mail
# #10 envelope 4-1/8 x 9-1/2 in and A2 4-3/8 x 5-3/4 in (stationers' listings); flyer: a letter sheet folded once.
# Every name, firm, place and offer below is invented. No street, number or person that could be real.
MAIL = [  # name, w, h, thick, x, y, turn (deg), paper, lifted corner (sx, sy), lift
    ('flyer', 11 * IN, 8.5 * IN * 0.5, 0.0006, 0.000, 0.082, -6.0, (226, 206, 112), (1, 1), 0.010),
    ('manila', 9.5 * IN, 4.125 * IN, 0.0022, 0.075, 0.022, -15.0, (188, 152, 102), (1, 1), 0.007),
    ('card', 5.75 * IN, 4.375 * IN, 0.0018, -0.105, 0.012, 21.0, (214, 196, 176), (-1, 1), 0.009),
    ('torn', 9.5 * IN, 4.125 * IN, 0.0020, -0.012, 0.004, 9.0, (232, 230, 222), (-1, -1), 0.010),
    ('window', 9.5 * IN, 4.125 * IN, 0.0014, 0.050, -0.062, -5.0, (230, 229, 222), (1, -1), 0.008),
    ('plain', 9.5 * IN, 4.125 * IN, 0.0012, -0.112, -0.112, 8.0, (196, 199, 200), (-1, -1), 0.012),
]


def local_of(i, x, y):
    _, w, h, t, px, py, turn = MAIL[i][:7]
    a = math.radians(turn)
    dx, dy = x - px, y - py
    return dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)


def rest(i, x, y):
    """height of the underside of item i at (x, y): draped over whatever lies below it, with its own lifted corner."""
    base = 0.0
    for j in range(i):
        u, v = local_of(j, x, y)
        if abs(u) < MAIL[j][1] / 2 + 0.013 and abs(v) < MAIL[j][2] / 2 + 0.013:      # a grid cell of margin
            base = max(base, rest(j, x, y) + MAIL[j][3] + 0.0007)
    w, h = MAIL[i][1], MAIL[i][2]
    sx, sy = MAIL[i][8]
    u, v = local_of(i, x, y)
    d = math.hypot(u - sx * w / 2, v - sy * h / 2)
    return base + MAIL[i][9] * max(0.0, 1 - d / 0.06) ** 2


def tear(u, w):
    """how much of the top edge has been ripped away at u."""
    k = (u / w + 0.5) * 31
    r = lambda n: (math.sin(n * 91.7) * 43758.5) % 1
    f = k - math.floor(k)
    jag = r(math.floor(k)) * (1 - f) + r(math.floor(k) + 1) * f
    return 0.0015 + 0.0050 * jag + 0.0036 * r(int(k * 3.7) + 57) ** 3


def mail_pile():
    surfs = {n: Surf('Paper001', 0.25, srgb8(*e[0]), contrast=0.7, rough=0.82, rough_var=0.6, bump=0.8) for n, *e in [(m[0], m[7]) for m in MAIL]}
    surfs['letter'] = Surf('Paper001', 0.25, srgb8(236, 235, 228), contrast=0.5, rough=0.8, bump=0.6)

    def make(m):
        for i, (name, w, h, t, px, py, turn, *_) in enumerate(MAIL):
            a = math.radians(turn)
            nx, ny = (28, 12) if m.lod == 0 else (6, 3)
            if name == 'torn' and m.lod == 0:
                nx = 62
            world = lambda u, v: (px + u * math.cos(a) - v * math.sin(a), py + u * math.sin(a) + v * math.cos(a))
            vmax = lambda u: h / 2 - (tear(u, w) if name == 'torn' else 0.0)

            def point(u, v, dz):
                x, y = world(u, v)
                return V(x, y, rest(i, x, y) + dz)
            us = [-w / 2 + w * k / nx for k in range(nx + 1)]
            top = [[point(u, -h / 2 + (vmax(u) + h / 2) * j / ny, t) for u in us] for j in range(ny + 1)]
            under = [[point(u, -h / 2 + (vmax(u) + h / 2) * j / ny, 0.0001) for u in us] for j in range(ny + 1)]
            m.patch(f'top_{name}', top, f'{name}:interior', k=4.0)
            m.patch(f'under_{name}', under, f'{name}:interior', flip=True)
            # the edges, going round: bottom edge, right, top, left (the torn edge is left open)
            path = [(j, 0) for j in []]
            lower = [(r, k) for r, k in [(0, k) for k in range(nx + 1)] + [(j, nx) for j in range(1, ny + 1)]]
            upper = [(ny, k) for k in range(nx - 1, -1, -1)]
            left = [(j, 0) for j in range(ny - 1, -1, -1)]
            runs = [lower + upper + left] if name != 'torn' else [[(j, 0) for j in range(ny, -1, -1)] + lower[1:]]
            for n, run_ in enumerate(runs):
                rows = [[under[j][k] for j, k in run_], [top[j][k] for j, k in run_]]
                m.patch(f'edge_{name}{n}', rows, f'{name}:interior', detail=1)
            if name == 'torn':      # the letter half pulled out of the torn side
                lw = w - 0.020
                lrows = [[point(-lw / 2 + lw * k / 24 + 0.004, h / 2 - 0.030 + 0.045 * j / 6 + 0.0012 * k / 24 * j / 6, t * 0.55) for k in range(25)] for j in range(7)]
                m.patch('letter', lrows, 'letter:interior', k=3.0, detail=1)

    def paint(c):
        if c.name == 'letter':
            lx, ly = c.s - c.w / 2, c.t - c.ht / 2
            marks = sum(lib.ink(lx, ly, lib.typeset('EBGaramond.ttf', line, 0.0, 0.016 - k * 0.0052, 0.0042, width=0.19))
                        for k, line in enumerate(('Dear Neighbor,', 'The water will be off on Thursday morning while', 'the old valve at the corner is changed.')))
            c.mix(np.clip(marks, 0, 1) * 0.9, srgb8(40, 38, 40), rough=0.5)
            return
        kind, name = c.name.split('_')[0], c.name.split('_')[1].rstrip('0123456789').split('.')[0]
        i = [e[0] for e in MAIL].index(name)
        _, w, h = MAIL[i][:3]
        c.mix(sstep(0.55, 0.85, c.noise(0.06, 3)) * 0.14, srgb8(150, 130, 96))
        if kind == 'edge':
            c.mix(np.full(c.s.shape, 0.25), srgb8(150, 140, 118))
            return
        if kind != 'top':
            return
        lx, ly = c.s - c.w / 2, c.t - c.ht / 2
        hw, hh = w / 2, h / 2
        rect = lambda x0, y0, x1, y1: ((lx > x0) & (lx < x1) & (ly > y0) & (ly < y1)).astype(np.float32)

        def show(tris, colour, rough=0.45, a=0.95):
            bold = np.concatenate([tris, tris + (0.00013, 0.0), tris + (0.0, 0.00011)])
            c.mix(lib.ink(lx, ly, bold) * (0.9 + 0.1 * c.noise(0.002, 9)) * a, srgb8(*colour), rough=rough)

        def left(font, lines, x, y, size, colour, lead=1.3):
            for k, line in enumerate(lines):
                t, adv = lib.word_tris(font, line, size)
                show(t + (x, y - k * size * lead), colour)

        def centre(font, line, x, y, size, colour, width=None):
            show(lib.typeset(font, line, x, y, size, width), colour)

        def stamp(cx, cy):
            """a small invented view: sun over two hills and water, with a perforated white edge."""
            sw, sh = 0.0105, 0.0125
            paper = rect(cx - sw, cy - sh, cx + sw, cy + sh)
            for k in range(-5, 6):
                for px, py in ((cx + k * 0.0021, cy - sh), (cx + k * 0.0021, cy + sh), (cx - sw, cy + k * 0.0023), (cx + sw, cy + k * 0.0023)):
                    paper *= 1 - (np.hypot(lx - px, ly - py) < 0.00072)
            c.mix(paper, srgb8(240, 236, 224))
            art = rect(cx - sw + 0.0016, cy - sh + 0.0016, cx + sw - 0.0016, cy + sh - 0.0016)
            c.mix(art, srgb8(142, 176, 190), rough=0.4)
            c.mix(art * (np.hypot(lx - cx - 0.0028, ly - cy - 0.0035) < 0.0026), srgb8(232, 178, 82))
            far = cy - 0.0004 + 0.0040 * np.exp(-((lx - cx + 0.004) / 0.0042) ** 2)
            c.mix(art * (ly < far), srgb8(92, 120, 96))
            near = cy - 0.0034 + 0.0034 * np.exp(-((lx - cx - 0.005) / 0.0048) ** 2)
            c.mix(art * (ly < near), srgb8(58, 88, 70))
            c.mix(art * (ly < cy - 0.0062), srgb8(70, 104, 128))
            centre('Oswald.ttf', 'POSTAGE 30', cx, cy - sh + 0.0026, 0.0030, (240, 236, 224))
            r = np.hypot(lx - cx + 0.016, ly - cy + 0.001)
            c.mix(np.exp(-((r - 0.0105) / 0.0004) ** 2) * 0.55, srgb8(52, 54, 62))
            for k in range(3):
                c.mix(np.exp(-((ly - cy + 0.006 - k * 0.0045 - 0.0009 * np.sin((lx - cx) * 900)) / 0.00035) ** 2) * rect(cx - 0.050, cy - 0.012, cx - 0.027, cy + 0.012) * 0.5, srgb8(52, 54, 62))
            centre('LibreFranklin.ttf', 'QUILL HOLLOW', cx - 0.016, cy - 0.0005, 0.0028, (52, 54, 62))

        ink_black = (38, 36, 38)
        if name == 'window':
            left('LibreFranklin.ttf', ['Tillerby Water District', 'Box 000', 'Marrow Flats'], -hw + 0.010, hh - 0.012, 0.0042, (30, 62, 104))
            c.mix(rect(-hw + 0.022, -hh + 0.014, -hw + 0.124, -hh + 0.046), srgb8(214, 218, 214), rough=0.12)
            left('LibreFranklin.ttf', ['THE RESIDENT', 'UNIT B, REAR STAIR', 'MARROW FLATS'], -hw + 0.030, -hh + 0.036, 0.0045, ink_black)
            centre('Oswald.ttf', 'BILLING STATEMENT ENCLOSED', hw - 0.060, -hh + 0.016, 0.0040, (30, 62, 104))
            c.mix(rect(hw - 0.050, hh - 0.026, hw - 0.012, hh - 0.010) * (1 - rect(hw - 0.0494, hh - 0.0254, hw - 0.0126, hh - 0.0106)), srgb8(90, 90, 96))
            centre('LibreFranklin.ttf', 'PREPAID', hw - 0.031, hh - 0.020, 0.0042, (90, 90, 96))
        elif name == 'manila':
            left('EBGaramond.ttf', ['Lanternwick Print Shop', 'Box 00, Quill Hollow'], -hw + 0.010, hh - 0.012, 0.0046, ink_black)
            centre('Oswald.ttf', 'PHOTOS  \u00b7  DO NOT BEND', 0.010, -0.004, 0.0100, (150, 40, 32), 0.15)
        elif name == 'card':
            stamp(hw - 0.020, hh - 0.022)
            show(lib.lettering('Caveat.ttf', ['Happy birthday', 'from all of us'], -0.055, 0.006, 0.0135, 41), (40, 36, 34))
        elif name in ('torn', 'plain'):
            stamp(hw - 0.021, hh - (0.026 if name == 'torn' else 0.021))
            who = ['Harrow & Finch Seed Co.', 'Box 000, Tillerby'] if name == 'plain' else ['Orrin Vale Library Friends', 'Box 0, Marrow Flats']
            left('EBGaramond.ttf', who, -hw + 0.010, hh - 0.018, 0.0044, ink_black)
            if name == 'plain':
                left('LibreFranklin.ttf', ['To the Occupant', 'The blue door, upstairs', 'Quill Hollow'], -0.030, 0.002, 0.0050, ink_black)
            else:
                show(lib.lettering('ReenieBeanie.ttf', ['for upstairs', 'thank you!'], -0.040, 0.008, 0.015, 12), (44, 50, 110))
            top_edge = hh - np.array([tear(u, w) for u in lx[0]], np.float32)[None, :] if name == 'torn' else None
            if name == 'torn':      # torn fibres show white along the rip
                c.mix(((top_edge - ly) < 0.0012).astype(np.float32) * 0.9, srgb8(244, 243, 238), rough=0.9)
        else:       # the flyer
            c.mix(rect(-hw + 0.006, hh - 0.040, hw - 0.006, hh - 0.006), srgb8(36, 74, 96))
            centre('Oswald.ttf', 'BRIGHT HOUSE CLEANING & REPAIRS', 0.0, hh - 0.024, 0.0165, (244, 238, 214), w - 0.03)
            centre('LibreFranklin.ttf', 'free estimates  \u00b7  no job too small', 0.0, hh - 0.035, 0.0068, (244, 238, 214), w - 0.04)
            for k, (price, what) in enumerate((('$45', 'gutters cleared'), ('20% OFF', 'first deep clean'), ('$30', 'screens mended'))):
                x = -0.080 + 0.080 * k
                c.mix(rect(x - 0.035, -0.030, x + 0.035, 0.016) * (1 - rect(x - 0.0342, -0.0292, x + 0.0342, 0.0152)), srgb8(40, 36, 30))
                centre('Oswald.ttf', price, x, -0.006, 0.0190, (164, 44, 34), 0.062)
                centre('LibreFranklin.ttf', what, x, -0.022, 0.0068, (40, 36, 30), 0.062)
            centre('LibreFranklin.ttf', 'Leave this card in your window and we will knock', 0.0, -0.048, 0.0072, (40, 36, 30), w - 0.04)
        if name in ('flyer', 'window'):
            c.mix(np.exp(-((lx - 0.02) / 0.0012) ** 2) * 0.22, srgb8(250, 248, 238))
    run('mail_pile', make, surfs, paint, 2048, [((-0.24, -0.17, 0), (0.21, 0.14, 0.018))],
        'five envelopes and a folded flyer modelled from scratch; invented firms, places and offers set in OFL fonts; bent corners, one torn open',
        {'envelopes': '#10 0.241 x 0.105, A2 0.146 x 0.111 m: stationers listings', 'flyer': 'letter sheet folded once 0.279 x 0.108 m', 'not_found': 'thicknesses, stamp size 21 x 25 mm: chosen'},
        fonts=('caveat', 'reeniebeanie', 'ebgaramond', 'librefranklin', 'oswald'))


# ------------------------------------------------------------ books
# 6 x 9 and 5.5 x 8.5 in trade sizes (KDP trim size help); 4.25 x 6.87 in mass-market size recalled. Thickness chosen.
# spine: font, author, title, imprint mark, faded. All invented.
SPINES = {'a': ('EBGaramond.ttf', 'MARROWBY', 'THE LONG ORCHARD', 'Q&H', False), 'b': ('Oswald.ttf', 'VELLACOTT', 'TIDES AND TIMETABLES', 'FINCH', False),
          'c': ('EBGaramond.ttf', 'H. T. ASHGROVE', '', '', False), 'd': ('EBGaramond.ttf', 'Ines Prathwick', 'A Small Winter', 'Q&H', False),
          'e': ('Oswald.ttf', 'O. QUIST', 'NIGHT FERRY WEST', '', False), 'f': ('LibreFranklin.ttf', 'DUNLEVY', 'THE SALT ROAD', '', True)}
BOOKS = [  # name, width (spine length), depth, thick, turn, dx, dy, cover, ink, title, hard
    ('a', 9 * IN, 6 * IN, 0.038, 2.0, 0.000, 0.000, (112, 44, 38), (206, 176, 112), 'THE LONG ORCHARD', True),
    ('b', 9 * IN, 6 * IN, 0.027, -6.0, 0.008, 0.004, (46, 70, 74), (214, 208, 188), 'Tides & Timetables', False),
    ('c', 8.5 * IN, 5.5 * IN, 0.031, 4.5, -0.006, -0.002, (178, 148, 92), (52, 40, 30), '', True),
    ('d', 8.5 * IN, 5.5 * IN, 0.019, -3.0, 0.012, 0.006, (206, 198, 178), (110, 40, 34), 'A Small Winter', False),
    ('e', 6.87 * IN, 4.25 * IN, 0.026, 11.0, -0.014, 0.000, (40, 38, 52), (206, 150, 70), 'NIGHT FERRY WEST', False),
    ('f', 6.87 * IN, 4.25 * IN, 0.018, -9.0, 0.004, -0.004, (150, 92, 52), (232, 222, 196), '', False),
]


def books_stack():
    surfs = {}
    for name, *_, cover, ink_c, title, hard in BOOKS:
        surfs[f'cover{name}'] = Surf('Fabric030', 0.25, srgb8(*cover), contrast=0.55, rough=0.8, bump=0.7) if hard else \
            Surf('Paper001', 0.25, srgb8(*cover), contrast=0.5, rough=0.5, bump=0.5)
    surfs['pages'] = Surf('Paper001', 0.20, srgb8(214, 201, 166), contrast=0.5, rough=0.88, bump=0.6)
    z = 0.0
    base = []
    for b in BOOKS:
        base.append(z)
        z += b[3] + 0.0003

    def make(m):
        for (name, w, d, t, turn, dx, dy, cover, ink_c, title, hard), z0 in zip(BOOKS, base):
            board = 0.0028 if hard else 0.0007
            over = 0.003 if hard else 0.0
            mat = f'cover{name}:fabric:interior' if hard else f'cover{name}:interior'
            x0, x1, y0, y1 = dx - w / 2, dx + w / 2, dy - d / 2, dy + d / 2
            made = [m.box(f'bottom_{name}', (x0, y0 + 0.006, z0), (x1, y1, z0 + board), mat, bevel=board * 0.4, grain='x'),
                    m.box(f'top_{name}', (x0, y0 + 0.006, z0 + t - board), (x1, y1, z0 + t), mat, bevel=board * 0.4, grain='x'),
                    m.box(f'pages_{name}', (x0 + over, y0 + 0.006, z0 + board), (x1 - over, y1 - over, z0 + t - board), 'pages:interior', bevel=0.0, skip='-y -z +z', grain='x')]
            # rounded spine across the front
            n = 10 if m.lod == 0 else 3
            rows = []
            for j in range(n + 1):
                a = -math.pi / 2 + math.pi * j / n
                y = y0 + 0.006 - 0.006 * math.cos(a) ** 0.6 if 0 < j < n else y0 + 0.006
                zz = z0 + t / 2 + t / 2 * math.sin(a)
                rows.append([V(x0 + (x1 - x0) * i / 2, y, zz) for i in range(3)])
            made.append(m.patch(f'spine_{name}', rows, mat, k=4.0))
            for i, x in enumerate((x0, x1)):
                ring = [r[0 if i == 0 else 2] for r in rows]
                s = m._solid(f'end_{name}{i}', mat, 'body', 1)
                if s in m.solids:
                    m._cap(s, 'cap', ring, (-1 if i == 0 else 1, 0, 0))
                    s.normal_mode = 1.0
                    m._done(s)
                    made.append(s)
            for s in made:
                if s in m.solids:
                    m.turn(s, (0, 0, 1), turn, (dx, dy, z0))

    def paint(c):
        kind, name = c.name.split('_')[0], c.name.split('_')[1][0]
        k = 'abcdef'.index(name)
        _, w, d, t, turn, dx, dy, cover, ink_c, title, hard = BOOKS[k]
        lx, ly, lz = c.local[..., 0] - dx, c.local[..., 1] - dy, c.local[..., 2] - base[k]
        if kind == 'pages':
            leaves = c.noise(0.0006, 3 + k, 2, (0.02, 0.02, 1))
            c.mix(sstep(0.45, 0.75, leaves) * 0.45, srgb8(150, 134, 100))
            c.mix(sstep(0.5, 0.8, c.noise(0.05, 9 + k)) * 0.35, srgb8(166, 132, 80))
            return
        c.mix(sstep(0.45, 0.8, c.noise(0.11, 13 + k)) * 0.16, srgb8(150, 140, 118))
        ex = w / 2 - np.abs(lx)
        ey = d / 2 - np.abs(ly)
        if kind == 'spine':
            sx, sy = c.s - c.w / 2, c.t - c.ht / 2
            font, author, title, mark, fade = SPINES[name]
            cap = t * 0.40
            marks = np.zeros(sx.shape, np.float32)
            line = -cap * 0.34
            if title:
                marks += lib.ink(sx, sy, lib.typeset(font, title, w * 0.02, line, cap, width=w * 0.46))
            if author:
                alone = not title
                marks += lib.ink(sx, sy, lib.typeset(font, author, 0.0 if alone else -w * 0.33, line * (1.0 if alone else 0.72), cap * (0.8 if alone else 0.62), width=w * (0.5 if alone else 0.20)))
            if mark:
                marks += lib.ink(sx, sy, lib.typeset('EBGaramond.ttf', mark, w * 0.37, line * 0.62, cap * 0.52, width=w * 0.14))
            for q in (-0.455, 0.455) if hard else ():
                marks += (np.abs(sx - q * w) < 0.0007).astype(np.float32)
            worn = 1 - 0.55 * sstep(0.56, 0.68, c.noise(0.0022, 19 + k))          # foil or ink rubbed in spots
            marks = np.clip(marks, 0, 1) * worn
            if fade:      # sun has taken nearly all of it
                marks = marks * 0.16 * sstep(0.3, 0.7, c.noise(0.02, 29))
                c.mix(np.full(sx.shape, 0.35), srgb8(176, 160, 132))
            c.mix(marks, srgb8(*ink_c), rough=0.3 if hard else 0.45, metal=0.85 if hard else 0.0)
            if not hard:      # fine creases down a read paperback
                c.mix(sstep(0.74, 0.80, c.noise(0.0018, 23 + k, 2, (1, 0.1, 0.1))) * 0.18, srgb8(170, 158, 136))
        # board showing only at the very corners, a few nicks along the spine ends
        jag = (c.noise(0.0028, 31 + k) - 0.5) * 0.006
        corner = np.hypot(ex, ey) + jag
        rub = 1 - sstep(0.0026, 0.0034, corner)
        nick = (1 - sstep(0.0007, 0.0011, ex + jag * 0.25)) * sstep(0.60, 0.66, c.noise(0.0035, 37 + k))
        c.mix(np.maximum(rub, nick if kind == 'spine' else nick * 0.6) * 0.9, srgb8(182, 166, 136), rough=0.8)

    run('books_stack', make, surfs, paint, 2048, [((-0.125, -0.09, 0), (0.125, 0.09, z))],
        'six used books modelled from scratch: invented authors and titles in OFL type, one author-only, one faded, rubbed corners, creased spines, browned page edges',
        {'trade': '6 x 9 and 5.5 x 8.5 in: KDP trim sizes', 'mass_market': '4.25 x 6.87 in: recalled', 'not_found': 'thicknesses and board stock: chosen'},
        fonts=('ebgaramond', 'oswald', 'librefranklin'))


ITEMS = dict(furnace_grille=grille, dish_rack=dish_rack, kettle=kettle, mail_pile=mail_pile, books_stack=books_stack)
if __name__ == '__main__':
    want = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    for item in want or ITEMS:
        ITEMS[item]()

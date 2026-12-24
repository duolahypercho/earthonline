"""Top-freezer refrigerator. run.sh fridge.py
Frame: x right, y back, z up; front -y. Origin: centre of the footprint on the floor. Hinges on the right.
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import lib
from lib import V, Surf, srgb8, sstep

# 0.76 w x 1.68 h m, depth about 0.77 m: pieces/PIECES.md section 6 row 3 (18 cu ft top-freezer listings, search summary)
W, H, D = 0.762, 1.680, 0.770
DOOR = 0.063                        # door with liner, not found: chosen
GASKET = 0.007
YD0 = -D / 2                        # door front
YD1 = YD0 + DOOR                    # door back
YB = YD1 + GASKET                   # cabinet front
WALL = 0.048
SPLIT = 1.150                       # gap between the doors, after the photo's freezer:fresh ratio
XI = W / 2 - WALL

SURFS = {
    'skin': Surf('Paint001', 0.45, srgb8(224, 219, 201), contrast=0.12, rough=0.34, rough_var=0.4, bump=0.35),
    'liner': Surf('Plastic010', 0.30, srgb8(226, 227, 222), contrast=0.2, rough=0.28, bump=0.15),
    'gasket': Surf('Rubber004', 0.75, srgb8(186, 182, 168), contrast=0.25, rough=0.62, bump=0.3),
    'handle': Surf('Plastic010', 0.20, srgb8(220, 208, 168), contrast=0.15, rough=0.34, rough_var=0.3, bump=0.12),
    'wire': Surf('Plastic010', 0.10, srgb8(214, 214, 208), contrast=0.3, rough=0.35, bump=0.2),
    'dark': Surf('Plastic013B', 0.30, srgb8(46, 43, 40), contrast=0.5, rough=0.55, bump=0.4),
    'paper': Surf('Paper001', 0.30, srgb8(232, 229, 218), contrast=0.6, rough=0.85, bump=0.6),
    'magnet': Surf('Plastic010', 0.08, srgb8(150, 50, 44), contrast=0.3, rough=0.3, bump=0.3),
    'bulb': Surf('Plastic010', 0.10, srgb8(240, 220, 170), contrast=0.1, rough=0.2, bump=0.0),
}
M = {k: f'{k}:plastic:interior' for k in SURFS}
M.update(skin='skin:painted-metal:interior', paper='paper:interior', bulb='bulb:glass')

PAPERS = [  # name, x centre, z centre, width, height, turn (deg), node
    ('list', -0.075, 0.925, 0.108, 0.198, 2.6, 'door_fresh'),
    ('note', 0.095, 0.749, 0.130, 0.120, -4.1, 'door_fresh'),
    ('card', 0.060, 1.420, 0.150, 0.108, 1.4, 'door_freezer'),
]
MAGNETS = [  # x, z, radius, colour, node
    (-0.072, 1.010, 0.017, (156, 46, 40), 'door_fresh'), (0.052, 0.805, 0.011, (44, 92, 120), 'door_fresh'),
    (0.146, 0.803, 0.010, (206, 168, 52), 'door_fresh'), (0.064, 1.476, 0.016, (70, 110, 66), 'door_freezer'),
    (-0.165, 1.335, 0.016, (210, 204, 190), 'door_freezer'), (0.215, 0.985, 0.022, (188, 96, 48), 'door_fresh'),
]
DENTS = [(-0.21, 0.42, 0.026, 0.0011), (0.19, 0.31, 0.016, 0.0007), (0.11, 1.29, 0.034, 0.0009), (-0.30, 0.64, 0.012, 0.0006)]

# invented notes in three different hands (OFL fonts, fonts/manifest.csv)
HANDS = {'list': ('Caveat.ttf', 0.0245, (32, 46, 112)), 'note': ('ReenieBeanie.ttf', 0.0245, (66, 66, 72)), 'card': ('GochiHand-Regular.ttf', 0.0195, (34, 30, 28))}
TEXT = {
    'list': ['milk', 'eggs', 'seed bread', 'onions', 'dish soap', 'foil', 'limes x4'],
    'note': ['plumber Thurs', 'between 2 and 4', 'leave side gate', 'open please!'],
    'card': ['Spring Fair', 'Sat. 10 to 4', 'bring cups'],
}
TOPM = {'list': 0.024, 'note': 0.018, 'card': 0.026}
CURL = {'list': (1, 0.011), 'note': (-1, 0.008), 'card': (1, 0.005)}        # which lower corner lifts, and how far


def note_paper(m, name, px, pz, w, h, turn, node):
    side, lift = CURL[name]
    nx, nz = (12, 16) if m.lod == 0 else (3, 4)
    rows, back = [], []
    for j in range(nz + 1):
        z = pz - h / 2 + h * j / nz
        row = []
        for i in range(nx + 1):
            x = px - w / 2 + w * i / nx
            d = math.hypot(x - (px + side * w / 2), z - (pz - h / 2))
            row.append(V(x, YD0 - 0.0006 - lift * max(0.0, 1 - d / 0.055) ** 2 - 0.0004 * math.sin(math.pi * i / nx) * (j / nz), z))
        rows.append(row)
        back.append([p + V(0, 0.00025, 0) for p in row])
    s = m.patch(f'paper_{name}', rows, M['paper'], node=node, detail=1, k=4.0)
    b = m.patch(f'paperback_{name}', back, M['paper'], node=node, detail=1, flip=True)
    for o in (s, b):
        m.turn(o, (0, 1, 0), turn, (px, YD0, pz))


def rrsec(a, b, r, n=3):
    pts = []
    for qx, qy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for k in range(n + 1):
            t = math.radians(a0 + 90 * k / n)
            pts.append((qx * (a / 2 - r) + r * math.cos(t), qy * (b / 2 - r) + r * math.sin(t)))
    return pts


def handle(m, name, z0, z1, node):
    """the long moulded grip with cranked ends, beside the left edge."""
    x = -W / 2 + 0.040
    y = YD0
    out = 0.045
    path = [V(x, y + 0.001, z0), V(x, y - out * 0.55, z0 + 0.004), V(x, y - out, z0 + 0.028), V(x, y - out, z0 + 0.070),
            V(x, y - out * 0.82, (z0 + z1) / 2), V(x, y - out, z1 - 0.070), V(x, y - out, z1 - 0.028),
            V(x, y - out * 0.55, z1 - 0.004), V(x, y + 0.001, z1)]
    m.sweep(f'handle_{name}', path, rrsec(0.034, 0.016, 0.006), M['handle'], node=node, up=(0, 1, 0), smooth=50.0, collide=False)
    for k, z in enumerate((z0, z1)):
        m.box(f'foot_{name}{k}', (x - 0.020, y - 0.007, z - 0.017), (x + 0.020, y, z + 0.017), M['handle'], bevel=0.003, skip='+y', node=node)


def door(m, name, z0, z1, bins):
    node = m.node(f'door_{name}', (W / 2, YD0, z0))
    x = W / 2
    m.box(f'door_{name}', (-x, YD0, z0), (x, YD1 - 0.010, z1), M['skin'], bevel=0.010, node=node, skip='+y')
    m.box(f'back_{name}', (-x + 0.004, YD1 - 0.010, z0 + 0.004), (x - 0.004, YD1, z1 - 0.004), M['liner'], bevel=0.003, node=node, skip='-y')
    g = 0.022
    gx, ga, gb = x - 0.012, z0 + 0.012, z1 - 0.012
    for tag, lo, hi in (('t', (-gx, gb - g), (gx, gb)), ('b', (-gx, ga), (gx, ga + g)), ('l', (-gx, ga + g), (-gx + g, gb - g)), ('r', (gx - g, ga + g), (gx, gb - g))):
        m.box(f'seal_{name}_{tag}', (lo[0], YD1, lo[1]), (hi[0], YB, hi[1]), M['gasket'], bevel=0.0025, skip='-y', node=node, collide=False)
    # raised liner inside the seal, with its shelves
    m.box(f'liner_{name}', (-0.300, YD1, z0 + 0.045), (0.270, YD1 + 0.014, z1 - 0.052), M['liner'], bevel=0.006, skip='-y', node=node)
    for k, z in enumerate(bins):
        a, b = -0.280, 0.250
        y0, y1 = YD1 + 0.014, YD1 + 0.098
        m.box(f'bin_{name}{k}_floor', (a, y0, z), (b, y1, z + 0.006), M['liner'], bevel=0.0015, skip='-y', node=node, grain='x', detail=1)
        m.box(f'bin_{name}{k}_lip', (a, y1 - 0.006, z + 0.006), (b, y1, z + 0.055), M['liner'], bevel=0.002, skip='-z', node=node, grain='x', detail=1)
        for tag, x0 in (('l', a), ('r', b - 0.007)):
            m.box(f'bin_{name}{k}_{tag}', (x0, y0, z + 0.006), (x0 + 0.007, y1 - 0.006, z + 0.085), M['liner'], bevel=0.0015, skip='-z -y', node=node, detail=1)


def wire_shelf(m, name, z, y0, y1):
    x = XI - 0.004
    r = 0.0035
    for tag, a, b in (('f', (-x, y0, z), (x, y0, z)), ('b', (-x, y1, z), (x, y1, z))):
        m.rod(f'{name}_{tag}', a, b, 0.0055, M['wire'], segs=8, detail=1, collide=False)
    n = 15
    for k in range(n):
        xx = -x + 0.012 + k * (2 * x - 0.024) / (n - 1)
        m.rod(f'{name}_rod{k}', (xx, y0, z + 0.007), (xx, y1, z + 0.007), r, M['wire'], segs=6, detail=1, collide=False)
    for tag, xx in (('l', -x), ('r', x)):
        m.box(f'{name}_clip_{tag}', (xx - 0.004, y0, z - 0.012), (xx + 0.004, y1, z - 0.004), M['liner'], bevel=0.001, detail=1)
    m.boxes_extra = True


def make(m):
    x = W / 2
    ym = D / 2
    lin = M['liner']
    # cabinet: walls, back, top, divider, floor
    for sx, tag in ((-1, 'L'), (1, 'R')):
        a, b = sorted((sx * XI, sx * x))
        m.box(f'wall_{tag}', (a, YB, 0.025), (b, ym, H), M['skin'], bevel=0.006, fmat={'+x' if sx < 0 else '-x': lin})
    m.box('top', (-XI, YB, H - WALL), (XI, ym, H), M['skin'], bevel=0.0012, skip='-x +x', fmat={'-z': lin})
    m.box('back', (-XI, ym - WALL, 0.105), (XI, ym, H - WALL), M['skin'], bevel=0.0, skip='-x +x +z -z', fmat={'-y': lin})
    m.box('divider', (-XI, YB, SPLIT - 0.032), (XI, ym - WALL, SPLIT + 0.032), lin, bevel=0.003, skip='-x +x +y', grain='x')
    m.box('floor', (-XI, YB, 0.105), (XI, ym - WALL, 0.150), lin, bevel=0.002, skip='-x +x +y', grain='x')
    # kick grille and rollers
    m.box('grille_back', (-XI, YB + 0.030, 0.025), (XI, YB + 0.040, 0.105), M['dark'], bevel=0.0, skip='-x +x +y -z +z')
    for k in range(5):
        z = 0.032 + k * 0.0145
        m.box(f'slat_{k}', (-XI, YB + 0.002, z), (XI, YB + 0.014, z + 0.008), M['dark'], bevel=0.002, skip='-x +x', grain='x', detail=1, collide=False)
    for k, (xx, yy) in enumerate(((-0.33, YB + 0.05), (0.33, YB + 0.05), (-0.33, ym - 0.06), (0.33, ym - 0.06))):
        m.box(f'foot{k}', (xx - 0.020, yy - 0.020, 0.0), (xx + 0.020, yy + 0.020, 0.025), M['dark'], bevel=0.003, skip='+z', detail=1, collide=False)
    # inside: shelves and two drawers
    y_front = YB + 0.125
    wire_shelf(m, 'shelf_a', 0.520, y_front, ym - WALL - 0.004)
    wire_shelf(m, 'shelf_b', 0.790, y_front, ym - WALL - 0.004)
    wire_shelf(m, 'shelf_f', 1.385, y_front, ym - WALL - 0.004)
    for tag, a, b in (('L', -XI + 0.008, -0.004), ('R', 0.004, XI - 0.008)):
        m.box(f'crisper_{tag}', (a, y_front, 0.152), (b, ym - WALL - 0.01, 0.335), lin, bevel=0.012, skip='+y -z', grain='x')
        m.box(f'crisper_grip_{tag}', (a + 0.06, y_front - 0.010, 0.292), (b - 0.06, y_front, 0.312), M['handle'], bevel=0.003, skip='+y', grain='x', detail=1)
    m.box('crisper_lid', (-XI, y_front - 0.012, 0.337), (XI, ym - WALL, 0.349), lin, bevel=0.0025, skip='-x +x +y', grain='x')
    # the bulb on the back wall
    by = ym - WALL
    m.box('lamp_base', (-0.045, by - 0.012, 1.035), (0.045, by, 1.080), lin, bevel=0.004, skip='+y', detail=1)
    prof = [(0.012, 0.0), (0.014, 0.012), (0.021, 0.030), (0.020, 0.043), (0.012, 0.054), (0.0, 0.057)]
    m.lathe('bulb', (0.0, by - 0.012, 1.0575), (0, -1, 0), prof, M['bulb'], segs=14, detail=1, collide=False)

    door(m, 'fresh', 0.110, SPLIT - 0.004, (0.200, 0.480, 0.760))
    door(m, 'freezer', SPLIT + 0.004, H, (1.230, 1.420))
    handle(m, 'fresh', 0.700, SPLIT - 0.045, 'door_fresh')
    handle(m, 'freezer', SPLIT + 0.040, 1.520, 'door_freezer')
    # hinge caps
    for tag, z in (('low', 0.092), ('mid', SPLIT - 0.0035), ('top', H + 0.001)):
        m.box(f'hinge_{tag}', (x - 0.060, YB, z), (x - 0.012, YB + 0.050, z + (0.016 if tag != 'mid' else 0.007)), M['skin'],
              bevel=0.002, detail=1, collide=False) if tag != 'mid' else None
    m.box('hinge_low_arm', (x - 0.050, YD0 + 0.018, 0.096), (x - 0.016, YB, 0.106), M['dark'], bevel=0.0012, detail=1, collide=False)

    for spec in PAPERS:
        note_paper(m, *spec)
    for k, (px, pz, r, col, node) in enumerate(MAGNETS):
        prof = [(r, 0.0), (r * 0.98, 0.0035), (r * 0.82, 0.0058), (r * 0.45, 0.0068), (0.0, 0.0070)]
        m.lathe(f'magnet_{k}', (px, YD0 - 0.0007, pz), (0, -1, 0), prof, M['magnet'], segs=16, node=node, detail=1, collide=False)


def paint(c):
    x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
    front = c.face == '-y'
    if c.name.startswith('magnet'):
        col = MAGNETS[int(c.name.split('_')[1].split('.')[0])][3]
        c.alb[:] = srgb8(*col) * (0.9 + 0.2 * c.noise(0.004, 3))[..., None]
        c.mix(sstep(0.6, 0.75, c.noise(0.003, 5)) * 0.3, srgb8(190, 185, 170), rough=0.5)
        return
    if c.name.startswith('paper'):
        name = c.name.split('_')[1].split('.')[0]
        _, px, pz, w, h, turn, _ = next(p for p in PAPERS if p[0] == name)
        lx, lz = c.local[..., 0], c.local[..., 2]
        c.mix(sstep(0.5, 0.85, c.noise(0.05, 7)) * 0.18, srgb8(208, 188, 140))
        if c.name.startswith('paperback'):
            return
        font, size, colour = HANDS[name]
        if name == 'card':
            c.mix((lz > pz + h / 2 - 0.022).astype(np.float32), srgb8(196, 122, 72))
            c.mix((lz < pz - h / 2 + 0.014).astype(np.float32), srgb8(96, 128, 118))
        if name == 'list':   # ruled pad
            rule = (np.abs(((pz + h / 2 - TOPM[name] - size * 0.92 - lz) % (size * 1.05))) < 0.00035).astype(np.float32)
            c.mix(rule * 0.4, srgb8(130, 160, 190))
        tris = lib.lettering(font, TEXT[name], px - w / 2 + 0.008, pz + h / 2 - TOPM[name], size, 40 + len(name) * 7 + ord(name[0]), width=w - 0.014)
        marks = lib.ink(lx, lz, np.concatenate([tris, tris + (0.00028, 0.0), tris + (0.0, 0.00022)]))      # a pen line has width
        if name == 'list':   # two things already bought, struck through with the same pen
            for k in (1, 3):
                zz = pz + h / 2 - TOPM[name] - size * 0.50 - k * size * 1.05 + (lx - px) * 0.05
                marks = np.maximum(marks, ((np.abs(lz - zz) < 0.0005) & (lx > px - w / 2 + 0.006) & (lx < px - w / 2 + 0.040)).astype(np.float32))
        if name == 'note':   # soft pencil: grainy and a little shiny
            marks = marks * (0.55 + 0.45 * sstep(0.25, 0.7, c.noise(0.0007, 13, 2)))
        else:
            marks = marks * (0.8 + 0.2 * c.noise(0.004, 13))
        c.mix(marks * 0.95, srgb8(*colour), rough=0.35 if name == 'note' else 0.55)
        return
    if c.mat.startswith('skin'):
        # age: uneven almond yellowing, then finger grease near the grips, streaks, scuffs, dust
        c.mix(sstep(0.35, 0.8, c.noise(0.45, 21, 2)) * 0.28, srgb8(214, 198, 152))
        c.rough += ((c.noise(0.09, 22) - 0.5) * 0.10).astype(np.float32)
        for zz in (0.93, 1.28):    # a few finger marks on the enamel just inside each grip
            for k, (dx, dz, ang) in enumerate(((0.072, 0.032, 0.5), (0.080, 0.006, 0.3), (0.076, -0.022, 0.15), (0.066, -0.046, -0.1))):
                u = (x + W / 2 - dx) * math.cos(ang) + (z - zz - dz) * math.sin(ang)
                v = -(x + W / 2 - dx) * math.sin(ang) + (z - zz - dz) * math.cos(ang)
                oval = 1 - sstep(0.3, 1.1, np.sqrt((u / 0.014) ** 2 + (v / 0.0085) ** 2))
                c.mix(oval * (0.20 if y.mean() < YD0 + 0.02 else 0.0), srgb8(140, 116, 80), rough=0.17)
        if front:
            run = sstep(0.66, 0.80, c.noise(0.009, 25, 3, (1, 1, 0.04))) * sstep(0.45, 0.6, c.noise(0.16, 26))
            c.mix(run * 0.20, srgb8(152, 134, 100), rough=0.2)
            for dx, dz, r, depth in DENTS:
                d2 = ((x - dx) ** 2 + ((z - dz) * 0.8) ** 2) / r ** 2
                c.h -= (np.exp(-d2 * 1.7) * depth).astype(np.float32)
                c.mix(np.exp(-((x - dx - r * 0.15) ** 2 + (z - dz) ** 2) / (r * 0.16) ** 2) * 0.6, srgb8(110, 104, 92), rough=0.5)
        low = 1 - sstep(0.12, 0.34, z)
        c.mix(sstep(0.64, 0.74, c.noise(0.007, 27, 3, (0.4, 1, 1))) * low * 0.35, srgb8(118, 108, 92), rough=0.6)
        up = sstep(0.8, 0.95, c.N[..., 2])
        if z.mean() > H - 0.02:
            c.mix(up * (0.45 + 0.4 * c.noise(0.07, 28)), srgb8(140, 130, 110), rough=0.9)
        chip = sstep(0.83, 0.88, c.noise(0.006, 29, 2)) * (1 - sstep(0.004, 0.012, c.edge()))
        c.mix(chip * 0.9, srgb8(96, 78, 62), rough=0.55, metal=0.0)
    if c.mat.startswith('handle'):
        c.alb *= (1 + (c.noise(0.35, 31, 2)[..., None] - 0.5) * 0.06)
        # grime only where a hand goes: fingers hook behind the grip, a thumb rests on the front
        zc = 0.93 if z.mean() < SPLIT else 1.28
        hooked = sstep(-0.15, 0.7, c.N[..., 1] + 0.6 * c.N[..., 0])
        reach = np.exp(-(((z - zc) / 0.085) ** 4))
        c.mix(reach * sstep(-0.15, 0.7, c.N[..., 0] + 0.5 * c.N[..., 1]) * 0.55, srgb8(146, 112, 66), rough=0.18)
        for k in range(4):
            tip = np.exp(-(((z - (zc - 0.038 + 0.025 * k)) / 0.0085) ** 2)) * sstep(0.2, 0.8, c.N[..., 1])
            c.mix(tip * 0.5, srgb8(112, 88, 56), rough=0.16)
        thumb = np.exp(-(((z - zc - 0.01) / 0.022) ** 2)) * sstep(0.5, 0.95, -c.N[..., 1])
        c.mix(thumb * 0.42, srgb8(152, 120, 74), rough=0.16)
    if c.mat.startswith('gasket'):
        c.mix(sstep(0.6, 0.78, c.noise(0.012, 35)) * 0.6, srgb8(92, 84, 68))
        c.mix((1 - sstep(0.15, 0.32, z)) * sstep(0.45, 0.65, c.noise(0.008, 36)) * 0.7, srgb8(60, 52, 42))
        d = np.minimum(np.abs(x), 1)   # a moulded groove down the middle of the strip
        edge = c.edge()
        c.h -= (np.exp(-((edge - 0.0085) / 0.0014) ** 2) * 0.0012 * (d >= 0)).astype(np.float32)
    if c.mat.startswith(('liner', 'wire')):
        c.mix(sstep(0.62, 0.8, c.noise(0.05, 37)) * 0.20, srgb8(186, 168, 128))
        up = sstep(0.8, 0.95, c.N[..., 2])
        ring = sstep(0.66, 0.70, c.noise(0.03, 38, 2)) * (1 - sstep(0.70, 0.74, c.noise(0.03, 38, 2)))
        c.mix(ring * up * 0.5, srgb8(132, 96, 54), rough=0.2)
        c.mix(sstep(0.80, 0.85, c.noise(0.004, 39, 2)) * up * 0.6, srgb8(98, 76, 50))
    if c.mat.startswith('dark'):
        c.mix(sstep(0.4, 0.75, c.noise(0.012, 41)) * 0.6, srgb8(128, 118, 100), rough=0.9)


if __name__ == '__main__':
    parts = []
    for name, z0, z1, hz, prompt in (('fresh', 0.110, SPLIT - 0.004, 0.93, 'Open fridge'), ('freezer', SPLIT + 0.004, H, 1.30, 'Open freezer')):
        parts.append(dict(id=f'door_{name}', motion=dict(type='hinge', pivot=lib.r4((W / 2, YD0, z0)), axis=[0, 0, 1], open_deg=105.0),
                          nodes=[f'door_{name}'], handle=lib.r4((-W / 2 + 0.040, YD0 - 0.04, hz)), prompt=prompt, seconds=0.8,
                          collider=True, drives=['fridge_bulb'] if name == 'fresh' else [], opened_by='hand', locked=False))
    lamps = [dict(id='fridge_bulb', at=[0.0, lib.r4([D / 2 - WALL - 0.05])[0], 1.0575], color=[1.0, 0.72, 0.45], candela=6.0,
                  radius_m=0.02, belongs_to='door_fresh')]
    x, y = W / 2, D / 2
    boxes = [((-x, YB, 0), (-XI, y, H)), ((XI, YB, 0), (x, y, H)), ((-XI, y - WALL, 0), (XI, y, H)),
             ((-XI, YB, H - WALL), (XI, y - WALL, H)), ((-XI, YB, SPLIT - 0.032), (XI, y - WALL, SPLIT + 0.032)), ((-XI, YB, 0), (XI, y - WALL, 0.15))]
    sizes = {
        'overall': '0.762 w x 1.680 h x 0.770 d m: pieces/PIECES.md row 3 (search summary); handles add 0.053 m in front',
        'not_found': 'door 0.063 thick, walls 0.048, freezer split at 1.150, shelf heights: not found, taken from photo proportions',
        'lamp': 'appliance bulb output: not found; 6 cd chosen as a dim point; color warm incandescent, chosen',
    }
    note = ('modelled from scratch after the almond top-freezer in refs/photos/g_kitchen; scanned paint, plastic, rubber and paper; '
            'painted yellowing, grip grease, dents, drips, scuffs, dust; notes and magnets with invented text')
    lib.export('fridge', make, SURFS, paint, 4096, parts, boxes, note, sizes, 'fridge.py', lamps=lamps,
               fonts=('caveat', 'reeniebeanie', 'gochihand'))

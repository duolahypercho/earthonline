"""Freestanding four-burner gas range. run.sh range.py
Frame: x right, y back, z up; front -y. Origin: centre of the footprint on the floor.
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import lib
from lib import V, Surf, srgb8, sstep

# 0.76 w, cooktop 0.914, overall about 1.17 m: pieces/PIECES.md section 6 row 4 (maker listings, search summary).
# Depth: not found; 0.66 m including the handles, chosen to sit with the 0.635 counter.
W, TOP, ALL = 0.762, 0.914, 1.170
YF, YB = -0.300, 0.330              # door face, back
YFR = -0.263                        # body front frame behind the door
SIDE = 0.020
BURNERS = [(-0.185, -0.135, 1.08), (-0.185, 0.130, 0.92), (0.185, -0.135, 0.94), (0.185, 0.130, 1.06)]
KNOBS = [-0.300, -0.215, 0.0, 0.215, 0.300]
KZ = 0.842

SURFS = {
    'enamel': Surf('Plastic010', 0.45, srgb8(231, 230, 223), contrast=0.12, rough=0.17, rough_var=0.4, bump=0.12),
    'black': Surf('Plastic010', 0.20, srgb8(30, 29, 28), contrast=0.3, rough=0.22, bump=0.15),
    'grate': Surf('Metal032', 0.20, srgb8(38, 36, 34), contrast=0.5, rough=0.5, rough_var=0.8, bump=0.8),
    'alu': Surf('Metal049A', 0.25, srgb8(168, 164, 154), contrast=0.6, rough=0.45, bump=0.6, metal=1.0),
    'chrome': Surf('Metal049A', 0.30, srgb8(205, 204, 198), contrast=0.35, rough=0.24, bump=0.3, metal=1.0),
    'oven': Surf('Porcelain002', 0.30, srgb8(52, 56, 66), contrast=0.7, rough=0.26, bump=0.35),
    'knob': Surf('Plastic010', 0.08, srgb8(34, 32, 30), contrast=0.3, rough=0.34, bump=0.3),
}
M = {k: f'{k}:painted-metal:interior' for k in SURFS}
M.update(alu='alu:aluminum:interior', chrome='chrome:chrome:interior', knob='knob:plastic:interior')


def ring_path(cx, cy, z, r, n):
    return [V(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n), z) for k in range(n + 1)]


def burner(m, i, cx, cy, size):
    z = TOP
    r = 0.046 * size
    prof = [(r + 0.040, 0.0), (r + 0.038, 0.0030), (r + 0.030, 0.0034), (r + 0.022, 0.0012)]
    m.lathe(f'well_{i}', (cx, cy, z), (0, 0, 1), prof, M['enamel'], segs=28, collide=False)
    m.lathe(f'head_{i}', (cx, cy, z), (0, 0, 1), [(r + 0.022, 0.0012), (r * 0.80, 0.002), (r * 0.78, 0.016), (r * 0.55, 0.017)],
            M['alu'], segs=28, collide=False)
    m.lathe(f'cap_{i}', (cx, cy, z), (0, 0, 1), [(r * 0.55, 0.016), (r * 0.74, 0.0185), (r * 0.70, 0.0225), (r * 0.35, 0.0248), (0.0, 0.0252)],
            M['grate'], segs=28, collide=False)
    # one-piece grate: a square of bar on four feet, four fingers reaching in
    h = z + 0.040
    sq = [(-0.004, -0.0045), (0.004, -0.0045), (0.0045, 0.0030), (0.0025, 0.0045), (-0.0025, 0.0045), (-0.0045, 0.0030)]
    spin = math.radians(45) + (0.03, -0.05, 0.06, -0.02)[i]
    at = lambda rad, a, zz: V(cx + rad * math.cos(a), cy + rad * math.sin(a), zz)
    # a cast star: a ring over the flame and four arms running out to feet on the cooktop
    m.sweep(f'grate_{i}', ring_path(cx, cy, h - 0.004, r + 0.012, m.segs(24)), sq, M['grate'], caps=False, smooth=45.0, collide=False)
    for k in range(4):
        a = spin + k * math.pi / 2
        pts = [at(0.022, a, h + 0.002), at(r + 0.012, a, h + 0.001), at(0.098, a, h - 0.001), at(0.112, a, h - 0.012), at(0.116, a, z + 0.002)]
        m.sweep(f'finger_{i}_{k}', pts, sq, M['grate'], smooth=45.0, collide=False, up=(-math.sin(a), math.cos(a), 0))


def rack(m, name, z):
    x, y0, y1 = 0.292, -0.235, 0.236
    for tag, a, b in (('f', (-x, y0, z), (x, y0, z)), ('b', (-x, y1, z), (x, y1, z)), ('l', (-x, y0, z), (-x, y1, z)), ('r', (x, y0, z), (x, y1, z))):
        m.rod(f'{name}_{tag}', a, b, 0.0040, M['chrome'], segs=6, detail=1, collide=False)
    for k in range(13):
        xx = -x + 0.022 + k * (2 * x - 0.044) / 12
        m.rod(f'{name}_w{k}', (xx, y0, z + 0.003), (xx, y1, z + 0.003), 0.0028, M['chrome'], segs=6, detail=1, collide=False)
    for tag, sx in (('l', -1), ('r', 1)):
        a, b = sorted((sx * 0.300, sx * 0.2925))
        m.box(f'{name}_guide_{tag}', (a, y0, z - 0.012), (b, y1, z - 0.004), M['oven'], bevel=0.0015, detail=1, collide=False)


def make(m):
    x = W / 2
    en = M['enamel']
    xi = x - SIDE
    for sx, tag in ((-1, 'L'), (1, 'R')):
        a, b = sorted((sx * xi, sx * x))
        m.box(f'side_{tag}', (a, YFR, 0.035), (b, YB, TOP - 0.028), en, bevel=0.0030)
        for k, yy in enumerate((-0.235, 0.285)):
            m.lathe(f'leg_{tag}{k}', (sx * (x - 0.045), yy, 0.0), (0, 0, 1), [(0.0, 0.0), (0.017, 0.0), (0.017, 0.006), (0.009, 0.008), (0.009, 0.052)],
                    M['black'], segs=10, detail=1, collide=False)
    m.box('rear', (-xi, YB - 0.016, 0.050), (xi, YB, TOP - 0.028), en, bevel=0.0, skip='-x +x +z')
    # front frame around the oven mouth, then the cavity behind it
    ox, oz0, oz1 = 0.300, 0.292, 0.742
    m.box('jamb_L', (-xi, YFR, 0.215), (-ox, YFR + 0.020, 0.800), en, bevel=0.0012, skip='-x +y')
    m.box('jamb_R', (ox, YFR, 0.215), (xi, YFR + 0.020, 0.800), en, bevel=0.0012, skip='+x +y')
    m.box('jamb_B', (-ox, YFR, 0.215), (ox, YFR + 0.020, oz0), en, bevel=0.0012, skip='-x +x +y')
    m.box('jamb_T', (-ox, YFR, oz1), (ox, YFR + 0.020, 0.800), en, bevel=0.0012, skip='-x +x +y')
    ov = M['oven']
    y0, y1 = YFR + 0.020, 0.250
    m.box('cav_floor', (-ox, y0, oz0 - 0.012), (ox, y1, oz0), ov, bevel=0.0, skip='-z -x +x +y -y')
    m.box('cav_roof', (-ox, y0, oz1), (ox, y1, oz1 + 0.012), ov, bevel=0.0, skip='+z -x +x +y -y')
    m.box('cav_back', (-ox, y1, oz0), (ox, y1 + 0.012, oz1), ov, bevel=0.0, skip='+y -x +x +z -z')
    m.box('cav_L', (-ox - 0.012, y0, oz0), (-ox, y1, oz1), ov, bevel=0.0, skip='-x -y +y -z +z')
    m.box('cav_R', (ox, y0, oz0), (ox + 0.012, y1, oz1), ov, bevel=0.0, skip='+x -y +y -z +z')
    rack(m, 'rack_a', 0.405)
    rack(m, 'rack_b', 0.570)
    m.lathe('oven_bulb', (0.190, y1, 0.690), (0, -1, 0), [(0.016, 0.0), (0.016, 0.014), (0.019, 0.030), (0.012, 0.042), (0.0, 0.044)],
            M['chrome'], segs=12, detail=1, collide=False)
    # control strip and knobs
    m.box('panel', (-xi, -0.296, 0.800), (xi, YFR + 0.020, TOP - 0.028), M['black'], bevel=0.0025, skip='+y')
    for k, kx in enumerate(KNOBS):
        node = m.node(f'knob_{k}', (kx, -0.296, KZ))
        r = 0.024 if k == 2 else 0.021
        prof = [(r, 0.0), (r, 0.004), (r * 0.82, 0.007), (r * 0.76, 0.022), (r * 0.60, 0.025), (0.0, 0.026)]
        m.lathe(f'knob_{k}', (kx, -0.296, KZ), (0, -1, 0), prof, M['knob'], segs=20, node=node, collide=False)
        m.box(f'grip_{k}', (kx - 0.0045, -0.332, KZ - r * 0.78), (kx + 0.0045, -0.320, KZ + r * 0.78), M['knob'], bevel=0.0022, skip='+y', node=node, collide=False)
    # cooktop
    m.box('cooktop', (-x, -0.305, TOP - 0.028), (x, YB, TOP), en, bevel=0.007, skip='-z')
    m.box('cooktop_under', (-x + 0.007, -0.298, TOP - 0.029), (x - 0.007, YFR, TOP - 0.028), en, bevel=0.0, skip='+z -x +x -y +y', collide=False)
    for i, b in enumerate(BURNERS):
        burner(m, i, *b)
    # backguard
    m.box('guard', (-x, 0.268, TOP), (x, YB, ALL), en, bevel=0.010, skip='-z')
    m.box('vent', (-0.150, 0.2665, TOP + 0.060), (0.150, 0.268, TOP + 0.082), M['black'], bevel=0.0006, skip='+y', collide=False, detail=1)
    for sx, tag in ((-1, 'L'), (1, 'R')):
        a, b = sorted((sx * (x - 0.012), sx * x))
        m.box(f'guard_trim_{tag}', (a, 0.262, TOP), (b, 0.268, ALL - 0.010), M['black'], bevel=0.0015, skip='+y -z', detail=1, collide=False)

    m.box('sill', (-xi, YFR, 0.205), (xi, YFR + 0.020, 0.215), en, bevel=0.0012, skip='+y')
    # oven door, hinged at the bottom
    node = m.node('oven_door', (0.0, -0.280, 0.235))
    dx = x - 0.004
    m.box('door_skin', (-dx, YF, 0.245), (dx, YF + 0.022, 0.795), en, bevel=0.006, node=node, skip='+y')
    m.box('door_in', (-dx + 0.006, YF + 0.022, 0.251), (dx - 0.006, YF + 0.026, 0.789), en, bevel=0.001, node=node, skip='-y')
    m.box('door_plug', (-ox + 0.012, YF + 0.026, oz0 + 0.010), (ox - 0.012, YF + 0.0355, oz1 - 0.010), ov, bevel=0.004, node=node, skip='-y')
    hz = 0.752
    for sx in (-1, 1):
        m.box(f'standoff{sx}', (sx * 0.320 - 0.014, YF - 0.030, hz - 0.012), (sx * 0.320 + 0.014, YF, hz + 0.012), M['black'], bevel=0.004, skip='+y', node=node)
    bar = lambda n: [(n * 0.5 * math.cos(2 * math.pi * k / m.segs(14)), 0.66 * n * 0.5 * math.sin(2 * math.pi * k / m.segs(14))) for k in range(m.segs(14))]
    m.sweep('oven_handle', [(-0.348, YF - 0.036, hz), (0.348, YF - 0.036, hz)], bar(0.028), M['black'], node=node, up=(0, 0, 1))

    # drawer
    dnode = m.node('drawer', (0.0, YF, 0.045))
    m.box('drawer_front', (-dx, YF, 0.045), (dx, -0.272, 0.212), en, bevel=0.006, node=dnode, grain='x')
    for sx in (-1, 1):
        m.box(f'pull_foot{sx}', (sx * 0.215 - 0.012, YF - 0.016, 0.165), (sx * 0.215 + 0.012, YF, 0.183), M['chrome'], bevel=0.0025, skip='+y', node=dnode)
    m.box('pull_bar', (-0.245, YF - 0.022, 0.163), (0.245, YF - 0.016, 0.185), M['chrome'], bevel=0.0025, node=dnode, grain='x')
    tx = 0.335
    m.box('tray_floor', (-tx, -0.272, 0.062), (tx, 0.245, 0.068), M['black'], bevel=0.0, node=dnode, skip='-y', detail=1)
    for tag, a, b, sk in (('l', (-tx, -0.272, 0.068), (-tx + 0.008, 0.245, 0.175), '-z -y'), ('r', (tx - 0.008, -0.272, 0.068), (tx, 0.245, 0.175), '-z -y'),
                          ('b', (-tx + 0.008, 0.237, 0.068), (tx - 0.008, 0.245, 0.175), '-z -x +x')):
        m.box(f'tray_{tag}', a, b, M['black'], bevel=0.0012, skip=sk, node=dnode, detail=1)


def paint(c):
    x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
    nz = c.N[..., 2]
    up = sstep(0.7, 0.95, nz)
    if c.mat.startswith('enamel'):
        c.alb *= (1 + (c.noise(0.3, 3, 2)[..., None] - 0.5) * 0.05)
        c.rough += ((c.noise(0.06, 7) - 0.5) * 0.14).astype(np.float32)
        if c.of('cooktop', 'well'):
            for i, (bx, by, size) in enumerate(BURNERS):
                r = np.hypot(x - bx, y - by)
                base = 0.046 * size + 0.030
                wob = (c.noise(0.018, 11 + i) - 0.5) * 0.026 + (c.noise(0.004, 17) - 0.5) * 0.007
                # baked ring hugging the burner, then thinning brown spatter outward
                baked = np.exp(-((r - base - wob) / 0.010) ** 2) * sstep(0.25, 0.6, c.noise(0.03, 13 + i))
                c.mix(baked * 0.96, srgb8(74, 40, 12), rough=0.22)
                c.mix(np.exp(-((r - base - 0.012 - wob) / 0.028) ** 2) * sstep(0.3, 0.7, c.noise(0.012, 19 + i)) * 0.28, srgb8(170, 118, 40), rough=0.18)
                halo = 1 - sstep(0.07, 0.17, r)
                c.mix(sstep(0.76, 0.82, c.noise(0.0045, 23 + i, 2)) * halo * 0.9, srgb8(58, 34, 16), rough=0.45)
                c.mix((1 - sstep(base - 0.018, base - 0.006, r + wob)) * 0.55, srgb8(62, 50, 36), rough=0.5)
            c.mix(sstep(0.83, 0.87, c.noise(0.003, 29, 2)) * up * 0.5, srgb8(108, 74, 36))
        if c.of('door_skin'):
            run = sstep(0.62, 0.76, c.noise(0.010, 31, 3, (1, 1, 0.05))) * sstep(0.42, 0.6, c.noise(0.14, 33)) * sstep(0.35, 0.79, z)
            c.mix(run * 0.35, srgb8(166, 124, 56), rough=0.15)
            c.mix(c.near((0.03, YF, 0.73), 0.20, 0.6, 35, (0.6, 1, 1.4)) * 0.22, srgb8(150, 134, 108), rough=0.3)
        if c.of('door_in'):
            # plain enamel: a dark line where the seal bears, and runs that collected at the hinge edge
            seal = np.maximum(np.abs(x) - 0.300, np.maximum(0.292 - z, z - 0.742))
            c.mix(np.exp(-((seal - 0.006) / 0.004) ** 2) * sstep(0.3, 0.6, c.noise(0.09, 37)) * 0.6, srgb8(128, 86, 34), rough=0.2)
            run = sstep(0.60, 0.74, c.noise(0.012, 38, 3, (1, 1, 0.08))) * (1 - sstep(0.27, 0.36, z))
            c.mix(run * 0.65, srgb8(134, 88, 30), rough=0.14)
        low = 1 - sstep(0.06, 0.30, z)
        c.mix(sstep(0.70, 0.80, c.noise(0.008, 39, 3, (0.3, 1, 1))) * low * 0.3, srgb8(112, 104, 90), rough=0.5)
        # chips to the black base coat at exposed edges and around the pan supports
        chip = sstep(0.80, 0.84, c.noise(0.007, 41, 2)) * (1 - sstep(0.003, 0.010, c.edge()))
        c.mix(chip, srgb8(28, 24, 22), rough=0.45)
        c.h -= (chip * 0.0003).astype(np.float32)
        if c.of('guard') and c.face == '+z':
            c.mix(up * 0.55, srgb8(146, 134, 108), rough=0.75)
        if c.of('guard') and c.face == '-y':
            # where a cloth reaches, the middle and low part is wiped clean and a little glossier
            wiped = (1 - sstep(0.10, 0.17, np.abs(x + 0.02) + (c.noise(0.05, 42) - 0.5) * 0.06)) * (1 - sstep(TOP + 0.035, TOP + 0.075, z))
            # fat thrown up and back from each rear burner: drops, dense low down and thinning upward
            for k, bx in enumerate((-0.185, 0.185)):
                cone = np.exp(-((x - bx) / (0.055 + 0.35 * np.maximum(z - TOP, 0))) ** 2) * (1 - sstep(TOP + 0.02, TOP + 0.15, z))
                drop = sstep(0.73, 0.79, c.noise(0.0045, 43 + k, 2)) + 0.7 * sstep(0.80, 0.85, c.noise(0.0018, 45 + k, 2))
                c.mix(np.clip(drop, 0, 1) * cone * (1 - 0.85 * wiped) * 0.85, srgb8(142, 94, 34), rough=0.2)
                c.mix(cone ** 2 * (1 - sstep(TOP, TOP + 0.07, z)) * (1 - wiped) * 0.18, srgb8(186, 146, 70), rough=0.14)
            # condensed grease running down from the vent slot
            below = (np.abs(x) < 0.146) * sstep(TOP + 0.004, TOP + 0.050, z) * (1 - sstep(TOP + 0.058, TOP + 0.062, z))
            run = sstep(0.62, 0.72, c.noise(0.0075, 47, 2, (1, 1, 0.03)))
            c.mix(run * below * (1 - 0.7 * wiped) * 0.6, srgb8(146, 102, 40), rough=0.14)
            c.rough -= (wiped * 0.05).astype(np.float32)
    if c.mat.startswith('black') and c.of('panel', 'oven_handle'):
        c.mix(sstep(0.45, 0.8, c.noise(0.03, 51)) * 0.3, srgb8(92, 78, 56), rough=0.4)
        if c.of('panel'):
            # printed dial marks, partly rubbed away
            for k, kx in enumerate(KNOBS):
                dx, dz = x - kx, z - KZ
                r = np.hypot(dx, dz)
                a = np.degrees(np.arctan2(dx, dz))
                tick = ((np.abs(r - 0.031) < 0.0026) & (np.abs(((a + 15) % 45) - 15) < 2.6) & (np.abs(a) < 140)).astype(np.float32)
                c.mix(tick * sstep(0.3, 0.5, c.noise(0.006, 53)) * 0.85, srgb8(208, 204, 190), rough=0.4)
    if c.mat.startswith('knob'):
        k = int(c.name.split('_')[1].split('.')[0])
        mark = ((np.abs(x - KNOBS[k]) < 0.0012) & (z > KZ + 0.004) & (y < -0.329)).astype(np.float32)
        c.mix(mark * 0.9, srgb8(220, 216, 200), rough=0.4)
        c.mix(sstep(0.5, 0.8, c.noise(0.006, 55 + k)) * 0.35, srgb8(96, 78, 52), rough=0.55)
    if c.mat.startswith('grate'):
        c.mix(sstep(0.45, 0.8, c.noise(0.012, 61)) * 0.55, srgb8(72, 52, 34), rough=0.7)
        c.mix(sstep(0.7, 0.82, c.noise(0.004, 63, 2)) * 0.45, srgb8(128, 122, 112), rough=0.35)
    if c.mat.startswith('alu'):
        c.mix(sstep(0.3, 0.75, c.noise(0.015, 65)) * 0.7, srgb8(112, 80, 44), rough=0.65, metal=0.4)
        ang = np.arctan2(y - np.where(y < 0, -0.135, 0.130), np.abs(x) - 0.185)
        ports = (np.abs(np.sin(ang * 18)) < 0.35) & (z > TOP + 0.009) & (z < TOP + 0.013)
        c.mix(ports.astype(np.float32), srgb8(24, 20, 18), rough=0.7, metal=0.0)
        c.h -= (ports * 0.0006).astype(np.float32)
    if c.mat.startswith('oven'):
        c.mix(sstep(0.80, 0.84, c.noise(0.0035, 71, 2)) * 0.5, srgb8(170, 176, 186))
        c.mix(sstep(0.45, 0.75, c.noise(0.07, 73)) * 0.55 * np.where(up > 0.5, 1.0, 0.5), srgb8(74, 44, 18), rough=0.38)
    if c.mat.startswith('chrome'):
        c.mix(sstep(0.4, 0.75, c.noise(0.03, 75)) * 0.4, srgb8(120, 96, 62), rough=0.45, metal=0.6)


if __name__ == '__main__':
    hinge = (0.0, -0.280, 0.235)
    parts = [dict(id='oven_door', motion=dict(type='hinge', pivot=list(hinge), axis=[1, 0, 0], open_deg=90.0), nodes=['oven_door'],
                  handle=[0.0, -0.336, 0.752], prompt='Open oven', seconds=0.9, collider=True, drives=[], opened_by='hand', locked=False),
             dict(id='drawer', motion=dict(type='slide', offset=[0, -0.360, 0]), nodes=['drawer'], handle=[0.0, -0.322, 0.174],
                  prompt='Open drawer', seconds=0.6, collider=True, drives=[], opened_by='hand', locked=False)]
    fx = ['effect:burner_front_left', 'effect:burner_rear_left', 'effect:oven', 'effect:burner_front_right', 'effect:burner_rear_right']
    for k, kx in enumerate(KNOBS):
        # counter-clockwise seen from the front opens the gas
        parts.append(dict(id=f'knob_{k}', motion=dict(type='turn', pivot=lib.r4((kx, -0.296, KZ)), axis=[0, -1, 0], open_deg=90.0),
                          nodes=[f'knob_{k}'], handle=lib.r4((kx, -0.335, KZ)), prompt='Turn knob', seconds=0.35, collider=False,
                          drives=[fx[k]], opened_by='hand', locked=False))
    x = W / 2
    boxes = [((-x, YFR, 0.035), (x, YB, TOP)), ((-x, YF, 0.045), (x, YFR, 0.80)), ((-x, 0.268, TOP), (x, YB, ALL)), ((-x, -0.305, 0.80), (x, YFR, TOP))]
    sizes = {
        'overall': '0.762 w, cooktop 0.914, top 1.170 m: pieces/PIECES.md row 4 (search summary)',
        'depth': 'not found; 0.66 m with handles chosen',
        'not_found': 'burner spacing, grate size 0.216, knob size, oven mouth 0.60 x 0.45: not found, taken from photo proportions',
    }
    note = ('modelled from scratch after the white freestanding range in refs/photos/g_kitchen; scanned enamel, metal and plastic; '
            'painted baked grease, drips, spatter, edge chips, soot, rubbed dial marks')
    lib.export('range', make, SURFS, paint, 4096, parts, boxes, note, sizes, 'range.py')

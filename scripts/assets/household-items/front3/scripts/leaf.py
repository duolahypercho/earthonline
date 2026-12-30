"""Two painted front-door leaves. blender -b ... --python leaf.py
Model frame: x from the hinge edge (0) to the latch edge (W), y toward the hall (street face at -T/2), z up from the foot.
In the GLB that is +X along the leaf, +Y up, +Z to the street."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import *
from lib import norm

W, H = 0.94, 2.032         # the two sizes to change: 80 in tall, the kit's standard leaf (eo-kit DOOR_LEAF_M)
T = 0.044
SIZE_NOTE = dict(leaf='%.3f x %.3f x %.3f m, set by the task' % (W, H, T))

P_, WOOD, BRASS, IRON, DARK, GLASS = ('paint|paint:wood', 'wood|hardware:brass', 'brass|hardware:brass', 'iron|hardware:brass',
                                      'dark|hardware:brass', 'glass|glass:clear-glass')
S.update({
    'paint': Surf('wood', 1.0, srgb8(189, 189, 186), contrast=0.13, rough=0.46, bump=0.55),
    'wood':  Surf('oak', 0.6, srgb8(128, 104, 78), contrast=0.3, rough=0.66, bump=0.8),
    'brass': Surf('bare', 0.5, srgb8(152, 126, 78), contrast=0.7, rough=0.36, bump=0.5, metal=1.0),
    'iron':  Surf('steel', 2.5, srgb8(46, 43, 40), contrast=0.25, rough=0.46, bump=0.9),
    'dark':  Surf('paint', 0.6, srgb8(36, 32, 28), contrast=0.4, rough=0.7, bump=0.3),
    'glass': Surf('paint', 0.6, srgb8(196, 200, 196), contrast=0.1, rough=0.07, bump=0.5),
})

XS0, XS1 = 0.115, W - 0.115                 # inner edges of the two stiles
MID = W / 2


def layout(kind):
    """openings (x0, x1, z0, z1, type), rails [(z0, z1)], mullions [(x0, x1, z0, z1)]"""
    k = H / 1.95
    two = [(XS0, MID - 0.052), (MID + 0.052, XS1)]
    if kind == 'panelled':
        zr = [(0.0, 0.232 * k), (0.832 * k, 1.026 * k), (1.492 * k, 1.592 * k), (1.828 * k, H)]
        rows = [(zr[0][1], zr[1][0]), (zr[1][1], zr[2][0]), (zr[2][1], zr[3][0])]
        op = [(a, b, z0, z1, 'panel') for z0, z1 in rows for a, b in two]
        mu = [(two[0][1], two[1][0], z0, z1) for z0, z1 in rows]
    else:
        zr = [(0.0, 0.245 * k), (1.228 * k, 1.425 * k), (1.815 * k, H)]
        op = [(a, b, zr[0][1], zr[1][0], 'panel') for a, b in two]
        mu = [(two[0][1], two[1][0], zr[0][1], zr[1][0])]
        lw, bar = 0.182, (XS1 - XS0 - 3 * 0.182) / 2
        for i in range(3):
            a = XS0 + i * (lw + bar)
            op.append((a, a + lw, zr[1][1], zr[2][0], 'lite'))
            if i < 2:
                mu.append((a + lw, a + lw + bar, zr[1][1], zr[2][0]))
    return op, zr, mu


# sticking and raised field: (inset from the opening edge, depth below the face)
PROF = {0: [(0, 0), (0.0022, -0.0030), (0.0065, -0.0048), (0.0110, -0.0036), (0.0138, 0.0004), (0.0150, 0.0040), (0.0185, 0.0078),
            (0.0235, 0.0106), (0.0360, 0.0112), (0.0385, 0.0105), (0.0560, 0.0040), (0.0590, 0.0030), (0.0610, 0.0031)],
        1: [(0, 0), (0.0065, -0.0048), (0.0138, 0.0004), (0.0235, 0.0106), (0.0360, 0.0112), (0.0610, 0.0031)],
        2: [(0, 0), (0.0110, -0.0036), (0.0235, 0.0106), (0.0610, 0.0031)]}
LITE = {0: [(0, 0), (0.0020, -0.0028), (0.0060, -0.0042), (0.0100, -0.0030), (0.0125, 0.0010), (0.0138, 0.0062), (0.0165, 0.0095),
            (0.0190, 0.0125), (0.0196, 0.0219)],
        1: [(0, 0), (0.0060, -0.0042), (0.0125, 0.0010), (0.0190, 0.0125), (0.0196, 0.0219)],
        2: [(0, 0), (0.0100, -0.0030), (0.0196, 0.0219)]}
EDGE = 0.0028


def rect(m, name, sgn, x0, x1, z0, z1, mat, grain, depth=0.0, detail=0):
    """a flat piece of one face. sgn -1 street, +1 hall."""
    s = m._solid(name, mat, 'leaf', detail)
    y = sgn * (T / 2 - depth)
    w, h = x1 - x0, z1 - z0
    ax = x0 if sgn < 0 else x1
    d = 1.0 if sgn < 0 else -1.0

    def fn(ss, tt):
        P = np.stack([ax + d * ss, np.full(ss.shape, y), z0 + tt], -1)
        return P, np.broadcast_to(V(0, sgn, 0), ss.shape + (3,))
    key = m._chart(s, 'f', w, h, fn, grain)
    nx = 1 if w < h else {0: 6, 1: 3, 2: 1}[m.lod]
    nz = 1 if h <= w else {0: 8, 1: 4, 2: 1}[m.lod]
    for i in range(nx):
        for j in range(nz):
            q = [(w * (i + a) / nx, h * (j + b) / nz) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
            for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                s.tri.append([V(ax + d * u, y, z0 + v) for u, v in tri])
                s.st.append(list(tri)); s.ch.append(key); s.mats.append(mat)
    s.normal_mode = 30.0
    return m._done(s)


def sides(x0, x1, z0, z1, u, v):
    """point at fraction v along each side of the rectangle inset by u, counter-clockwise from the street."""
    return dict(b=(x0 + u + (x1 - x0 - 2 * u) * v, z0 + u), r=(x1 - u, z0 + u + (z1 - z0 - 2 * u) * v),
                t=(x1 - u - (x1 - x0 - 2 * u) * v, z1 - u), l=(x0 + u, z1 - u - (z1 - z0 - 2 * u) * v))


def frame(m, name, sgn, x0, x1, z0, z1, prof, mat=P_):
    for side in 'brtl':
        length = (x1 - x0) if side in 'bt' else (z1 - z0)
        n = max(1, int(length / {0: 0.16, 1: 0.34, 2: 9}[m.lod]))
        rings = []
        for u, dep in prof:
            row = []
            for j in range(n + 1):
                x, z = sides(x0, x1, z0, z1, u, j / n)[side]
                row.append((x, sgn * (T / 2 - dep), z))
            rings.append(row)
        s = m._solid(f'{name}_{side}', mat, 'leaf', 0)
        m._grid(s, 'p', rings, flip=sgn > 0, wrap=False, smooth=50.0)
        m._done(s)


def perimeter(m):
    h = T / 2
    prof = [(EDGE, -h), (0.0009, -h + 0.0008), (0, -h + EDGE), (0, h - EDGE), (0.0009, h - 0.0008), (EDGE, h)]
    for side in 'brtl':
        length = W if side in 'bt' else H
        n = max(1, int(length / {0: 0.16, 1: 0.34, 2: 9}[m.lod]))
        rings = [[(sides(0, W, 0, H, u, j / n)[side][0], y, sides(0, W, 0, H, u, j / n)[side][1]) for j in range(n + 1)] for u, y in prof]
        mat = WOOD if side == 'b' else P_
        s = m._solid(f'edge_{side}', mat, 'leaf', 0)
        m._grid(s, 'p', rings, flip=True, wrap=False, smooth=55.0)
        m._done(s)


def leaf_body(m, kind):
    op, rails, mull = layout(kind)
    for sgn, tag in ((-1, 'ext'), (1, 'int')):
        for nm, a, b in (('stileH', EDGE, XS0), ('stileL', XS1, W - EDGE)):
            rect(m, f'{nm}_{tag}', sgn, a, b, EDGE, H - EDGE, P_, 't')
        for i, (z0, z1) in enumerate(rails):
            rect(m, f'rail{i}_{tag}', sgn, XS0, XS1, max(z0, EDGE), min(z1, H - EDGE), P_, 's')
        for i, (a, b, z0, z1) in enumerate(mull):
            rect(m, f'mull{i}_{tag}', sgn, a, b, z0, z1, P_, 't')
        for i, (a, b, z0, z1, typ) in enumerate(op):
            prof = (PROF if typ == 'panel' else LITE)[m.lod]
            frame(m, f'mould{i}_{tag}', sgn, a, b, z0, z1, prof)
            if typ == 'panel':
                u, dep = prof[-1]
                rect(m, f'field{i}_{tag}', sgn, a + u, b - u, z0 + u, z1 - u, P_, 't', depth=dep)
    lites = [o for o in op if o[4] == 'lite']
    if lites:
        m.node('glass', (0, 0, 0))
        for i, (a, b, z0, z1, _) in enumerate(lites):
            g = rect(m, f'pane{i}', -1, a + 0.0192, b - 0.0192, z0 + 0.0192, z1 - 0.0192, GLASS, 't', depth=T / 2)
            g.node = 'glass'
    perimeter(m)


def turned(m, name, at, prof, mat, face=-1, segs=20, detail=0):
    return m.lathe(name, at, (0, face, 0), prof, mat, segs=segs, node='leaf', detail=detail, smooth=45.0, collide=False)


def plate(m, name, cx, cz, w, h, face, thick, mat, bevel=0.0018, lift=0.0, detail=0):
    y0, y1 = face * (T / 2 + lift), face * (T / 2 + lift + thick)
    return m.box(name, (cx - w / 2, min(y0, y1), cz - h / 2), (cx + w / 2, max(y0, y1), cz + h / 2), mat, bevel=bevel, node='leaf',
                 collide=False, detail=detail)


def screw(m, x, z, face, mat, off=0.0):
    dome(m, 'screw', (x, face * (T / 2 + off), z), 0.0042, mat, axis=(0, face, 0), node='leaf', segs=7)
    a = 0.7 + (x * 37 + z * 91) % 1.9
    ca, sa = math.cos(a) * 0.003, math.sin(a) * 0.003
    y = face * (T / 2 + off + 0.0027)
    m.bar('slot', [(x - ca, y, z - sa), (x + ca, y, z + sa)], 0.0008, 0.0008, DARK, node='leaf', detail=2, collide=False, caps=False)


KNOB = [(0.0, 0), (0.0125, 0.0), (0.0105, 0.012), (0.0100, 0.026), (0.0150, 0.031), (0.0240, 0.037), (0.0282, 0.046), (0.0268, 0.055),
        (0.0205, 0.061), (0.0095, 0.0645), (0.0, 0.065)]
ROSE = [(0.033, 0), (0.0325, 0.003), (0.029, 0.0065), (0.020, 0.0085), (0.013, 0.010), (0.0, 0.010)]


def deadbolt(m, x, z):
    turned(m, 'dbrose', (x, -T / 2, z), [(0.031, 0), (0.0305, 0.006), (0.027, 0.011), (0.0175, 0.013), (0.0, 0.013)], BRASS)
    turned(m, 'dbcyl', (x + 0.0007, -T / 2 - 0.012, z), [(0.0145, 0), (0.0138, 0.007), (0.011, 0.009), (0.0, 0.009)], BRASS, segs=16)
    m.box('keyway', (x - 0.0004, -T / 2 - 0.0214, z - 0.0062), (x + 0.0016, -T / 2 - 0.0206, z + 0.0062), DARK, bevel=0, node='leaf', collide=False, detail=1)
    turned(m, 'dbrose_i', (x, T / 2, z), [(0.029, 0), (0.0285, 0.007), (0.023, 0.011), (0.015, 0.012), (0.0, 0.012)], BRASS, face=1)
    turned(m, 'dbcyl_i', (x - 0.0005, T / 2 + 0.011, z), [(0.0135, 0), (0.013, 0.006), (0.010, 0.008), (0.0, 0.008)], BRASS, face=1, segs=16)
    m.box('keyway_i', (x - 0.0015, T / 2 + 0.0186, z - 0.006), (x + 0.0005, T / 2 + 0.0194, z + 0.0064), DARK, bevel=0, node='leaf', collide=False, detail=1)


def peephole(m, x, z):
    for face in (-1, 1):
        turned(m, 'peep', (x, face * T / 2, z), [(0.0125, 0), (0.012, 0.0035), (0.0085, 0.0055), (0.0065, 0.004)], BRASS, face=face, segs=16)
        turned(m, 'peeplens', (x, face * T / 2, z), [(0.0068, 0.0035), (0.005, 0.0048), (0.0, 0.0052)], DARK, face=face, segs=14)


def hinges(m):
    m.node('hinges', (0, 0, 0))
    for i, zc in enumerate((0.27, H * 0.53, H - 0.22)):
        x, y = -0.0035, T / 2 + 0.0045
        prof = [(0.0, -0.052), (0.004, -0.050), (0.0062, -0.0455), (0.0068, -0.045), (0.0068, -0.016), (0.0058, -0.0155), (0.0068, -0.015),
                (0.0068, 0.015), (0.0058, 0.0155), (0.0068, 0.016), (0.0068, 0.045), (0.0062, 0.0455), (0.004, 0.050), (0.0, 0.052)]
        m.lathe('knuckle', (x, y, zc), (0, 0, 1), prof, IRON, segs=12, node='hinges', collide=False, smooth=35.0)
        m.box('hleaf', (-0.0009, -0.012, zc - 0.0445), (0.0004, T / 2 + 0.002, zc + 0.0445), IRON, bevel=0.0003, node='leaf', collide=False, detail=1)


def latch_edge(m, kz, dz):
    for nm, z, h in (('face_latch', kz, 0.057), ('face_bolt', dz, 0.057)):
        m.box(nm, (W - 0.0008, -0.0135, z - h / 2), (W + 0.0004, 0.0125, z + h / 2), BRASS, bevel=0.0004, node='leaf', collide=False, detail=1)


def mailslot(m, cx, cz):
    w, h, ow, oh = 0.29, 0.092, 0.232, 0.042
    bw, bh = (w - ow) / 2, (h - oh) / 2
    for nm, x, z, a, b in (('mtop', cx, cz + oh / 2 + bh / 2, w, bh), ('mbot', cx, cz - oh / 2 - bh / 2, w, bh),
                           ('mleft', cx - ow / 2 - bw / 2, cz, bw, oh + 0.003), ('mright', cx + ow / 2 + bw / 2, cz, bw, oh + 0.003)):
        plate(m, nm, x, z, a, b, -1, 0.0075, BRASS, bevel=0.0028)
    plate(m, 'mhole', cx, cz, ow + 0.004, oh + 0.004, -1, 0.0012, DARK, bevel=0)
    f = plate(m, 'mflap', cx, cz - 0.0015, ow - 0.006, oh - 0.006, -1, 0.0028, BRASS, bevel=0.0012, lift=0.0035)
    m.turn(f, (1, 0, 0), 4.0, (cx, -T / 2 - 0.004, cz + oh / 2))
    m.tube('mpin', [(cx - ow / 2 + 0.004, -T / 2 - 0.0062, cz + oh / 2 - 0.003), (cx + ow / 2 - 0.004, -T / 2 - 0.0062, cz + oh / 2 - 0.003)], 0.0032, BRASS,
           node='leaf', segs=8, collide=False, detail=1)
    for sx in (-1, 1):
        screw(m, cx + sx * (w / 2 - 0.013), cz + 0.001 * sx, -1, BRASS, off=0.0075)
    for nm, x, z, a_, b_ in (('itop', cx, cz + 0.030, 0.272, 0.019), ('ibot', cx, cz - 0.031, 0.272, 0.019),
                             ('ileft', cx - 0.124, cz, 0.024, 0.044), ('iright', cx + 0.124, cz, 0.024, 0.044)):
        plate(m, nm, x + 0.002, z - 0.001, a_, b_, 1, 0.0065, BRASS, bevel=0.0024)
    plate(m, 'ihole', cx + 0.002, cz - 0.001, 0.226, 0.044, 1, 0.0012, DARK, bevel=0)
    plate(m, 'mbflap', cx + 0.002, cz - 0.004, 0.220, 0.039, 1, 0.003, BRASS, bevel=0.0012, lift=0.0032)
    for sx in (-1, 1):
        screw(m, cx + 0.002 + sx * 0.124, cz - 0.001 - 0.001 * sx, 1, BRASS, off=0.0065)


def sag(P):
    """the latch corner has dropped 3 mm and the leaf has a 2.5 mm wind in it."""
    Q = P.copy()
    x, z = P[..., 0], P[..., 2]
    u = np.clip(x / W, 0, 1)
    Q[..., 2] = z * (H - 0.003 * np.clip(u, 0, 1)) / H
    Q[..., 1] = P[..., 1] + 0.0025 * u * ((z / H) ** 2) - 0.0008 * np.sin(np.pi * z / H) * u
    return Q


HARD = dict(panelled=dict(knob=(W - 0.060, 0.928), bolt=(W - 0.061, 1.072)), lite=dict(knob=(W - 0.060, 0.985), bolt=(W - 0.060, 1.135)))


def make(kind):
    def f(m):
        m.node('leaf', (0, 0, 0))
        leaf_body(m, kind)
        (kx, kz), (bx, bz) = HARD[kind]['knob'], HARD[kind]['bolt']
        deadbolt(m, bx, bz)
        hinges(m)
        latch_edge(m, kz, bz)
        if kind == 'panelled':
            for face in (-1, 1):
                if face < 0:
                    turned(m, 'rose', (kx, -T / 2, kz), ROSE, BRASS)
                else:
                    plate(m, 'iplate', kx, kz - 0.028, 0.055, 0.15, 1, 0.005, BRASS, bevel=0.002)
                    screw(m, kx, kz - 0.09, 1, BRASS, off=0.005)
                    screw(m, kx + 0.001, kz + 0.034, 1, BRASS, off=0.005)
                turned(m, 'knob', (kx, face * (T / 2 + 0.006), kz), KNOB, BRASS, face=face, segs=24)
            peephole(m, MID + 0.001, H - 0.425)
            mailslot(m, MID - 0.004, 0.927 * H / 1.95)
        else:
            y = -T / 2
            # thumb-latch set: two back plates, the grip between them, the thumb piece above
            plate(m, 'gtop', kx, kz + 0.012, 0.052, 0.105, -1, 0.007, IRON, bevel=0.003)
            turned(m, 'gtopcap', (kx, y - 0.006, kz + 0.012), [(0.019, 0), (0.017, 0.006), (0.009, 0.010), (0.0, 0.011)], IRON, segs=16)
            plate(m, 'gbot', kx, kz - 0.205, 0.040, 0.070, -1, 0.006, IRON, bevel=0.0025)
            m.tube('grip', [(kx, y - 0.012, kz + 0.004), (kx, y - 0.038, kz - 0.022), (kx, y - 0.052, kz - 0.065), (kx, y - 0.054, kz - 0.115),
                            (kx, y - 0.043, kz - 0.162), (kx, y - 0.022, kz - 0.190), (kx, y - 0.008, kz - 0.200)], 0.0095, IRON, node='leaf', segs=10, collide=False)
            m.bar('thumb', [(kx, y - 0.012, kz + 0.032), (kx, y - 0.028, kz + 0.035), (kx, y - 0.042, kz + 0.048)], 0.020, 0.0065, IRON, node='leaf', collide=False, r=0.0025)
            for z in (kz + 0.052, kz - 0.030, kz - 0.228):
                screw(m, kx, z, -1, IRON, off=0.007)
            turned(m, 'rose_i', (kx, T / 2, kz), ROSE, BRASS, face=1)
            turned(m, 'knob_i', (kx, T / 2 + 0.006, kz), KNOB, BRASS, face=1, segs=24)
            # the shelf under the lights, street side only
            z = 1.375 * H / 1.95
            for nm, a, b, z0, z1, out, bev in (('shelf', 0.088, W - 0.090, z, z + 0.026, 0.032, 0.006), ('bed', 0.100, W - 0.102, z - 0.020, z + 0.001, 0.014, 0.006)):
                m.box(nm, (a, y - out, z0), (b, y + 0.001, z1), P_, bevel=bev, grain='x', node='leaf', collide=False)
            for i, cx in enumerate((XS0 + 0.012, MID - 0.004, XS1 - 0.010)):
                m.box('corbel', (cx - 0.016, y - 0.022, z - 0.062 - 0.002 * i), (cx + 0.016, y + 0.001, z - 0.019), P_, bevel=0.005, node='leaf', collide=False, detail=1)
        m.warp(sag)
    return f


def painter(kind, seed):
    (kx, kz), (bx, bz) = HARD[kind]['knob'], HARD[kind]['bolt']
    op, rails, mull = layout(kind)

    def paint(c):
        x, y, z = xyz(c)
        ext = y < 0
        front = ext.astype(np.float32)
        kind_ = c.mat.split('|')[0]
        if kind_ == 'glass':
            c.h += (c.noise(0.05, seed + 3, 2, (1, 1, 0.35)) * 0.0006).astype(np.float32)
            edge = (1 - sstep(0.002, 0.026, np.minimum(np.minimum(c.s, c.w - c.s), c.t * 0.45) + (c.noise(0.03, seed + 4) - 0.5) * 0.03)) * sstep(0.3, 0.65, c.noise(0.07, seed + 6))
            c.mix(edge * 0.7, srgb8(128, 116, 94), rough=0.55)
            c.mix(sstep(0.62, 0.8, c.noise(0.035, seed + 5, 3)) * 0.35, srgb8(170, 168, 158), rough=0.3)
            return
        if kind_ != 'paint':
            tarn = c.noise(0.018, seed + 60, 3)
            if kind_ == 'brass':
                tarn = c.noise(0.07, seed + 60, 3)
                c.mix(sstep(0.3, 0.8, tarn) * 0.4, srgb8(98, 80, 50), rough=0.5)
                c.mix(np.clip((0.9 - c.ao) * 1.8, 0, 1) * 0.75, srgb8(62, 52, 34), rough=0.6)
                c.mix(sstep(0.72, 0.8, c.noise(0.0035, seed + 61, 2)) * 0.45, srgb8(66, 66, 46), rough=0.65)
                if c.of('knob', 'thumb'):                      # the crown a hand turns stays bright
                    out = sstep(0.040, 0.058, np.abs(y) - T / 2)
                    c.mix(out * sstep(0.3, 0.6, c.noise(0.01, seed + 62)) * 0.8, srgb8(184, 156, 100), rough=0.24)
                if c.of('mflap'):
                    c.mix(sstep(0.5, 0.75, c.noise(0.008, seed + 63, 3, (0.2, 1, 1))) * 0.5, srgb8(176, 150, 98), rough=0.3)
            elif kind_ == 'iron':
                c.mix(sstep(0.55, 0.72, tarn) * 0.5, srgb8(78, 58, 40), rough=0.6, metal=0.2)
                if c.of('grip', 'thumb'):
                    c.mix(sstep(0.35, 0.65, c.noise(0.02, seed + 64)) * 0.8, srgb8(112, 100, 86), rough=0.28, metal=0.8)
                c.mix(sstep(0.45, 0.9, c.N[..., 2]) * 0.4, srgb8(128, 118, 100), rough=0.8, metal=0.0)
            elif kind_ == 'wood':
                c.mix(sstep(0.3, 0.7, c.noise(0.07, seed + 65, 3)) * 0.6, srgb8(62, 50, 38), rough=0.8)
            return

        name = c.name
        horiz = name.startswith(('rail', 'edge_b', 'edge_t', 'shelf', 'bed')) or (name.startswith('mould') and name.split('.')[0].endswith(('_b', '_t')))
        st = (0.045, 1, 1) if horiz else (1, 1, 0.045)
        tag = seed + (0 if ext.mean() > 0.5 else 500)
        # brush: bristle furrows along the member, broad passes, orange-peel between
        br = c.noise(0.0042, tag + 1, 2, st)
        br2 = c.noise(0.0120, tag + 2, 2, st)
        lap = c.noise(0.055, tag + 3, 2, st)
        c.h += (((br - 0.5) * 0.00022 + (br2 - 0.5) * 0.00030 + (c.noise(0.0028, tag + 4, 2) - 0.5) * 0.00006)).astype(np.float32)
        c.alb *= (1 + (br2 - 0.5) * 0.05 + (lap - 0.5) * 0.07)[..., None].astype(np.float32)
        c.rough += ((br - 0.5) * 0.10 + (c.noise(0.13, tag + 5, 3) - 0.5) * 0.30).astype(np.float32)
        # sun and weather on the street face: chalky and paler, most near the top, patchy
        chalk = (0.35 + 0.65 * front) * sstep(0.34, 0.68, c.noise(0.19, seed + 6, 3)) * sstep(0.2, 1.7, z)
        c.mix(chalk * 0.42, srgb8(212, 210, 204), rough=0.66)
        c.mix(front * sstep(0.45, 0.75, c.noise(0.09, seed + 7, 3, (1, 1, 0.3))) * 0.14, srgb8(150, 146, 136), rough=0.55)
        # water marks down the street face
        for i, (sx, sz, wd, ln) in enumerate(((0.21, rails[-1][0], 0.010, 0.30), (0.63, rails[-1][0] - 0.004, 0.006, 0.42), (0.47, rails[1][0], 0.008, 0.22))):
            c.mix(streak(c, sx, sz, wd, ln, seed + 20 + i, across=x) * front * 0.22, srgb8(128, 122, 108), rough=0.6)
        # a few runs where the brush left too much: a raised tear with a bead at its end
        for i, (sx, sz, ln) in enumerate(((0.262, rails[1][0] - 0.004, 0.085), (0.705, rails[0][1] + 0.16, 0.055), (0.55, rails[1][1] + 0.01, 0.04),
                                          (0.885, 1.47, 0.11))):
            face = front if i < 3 else 1 - front
            run = streak(c, sx, sz, 0.0042, ln, seed + 30 + i, across=x)
            bead = 1 - sstep(0.3, 1.0, np.hypot((x - sx) / 0.0048, (z - (sz - ln * 0.62)) / 0.0085))
            c.h += ((run * 0.00045 + bead * 0.0006) * face).astype(np.float32)
        # hairlines where stile and rail have moved under the paint
        for xj in (XS0, XS1):
            for zz0, zz1 in rails:
                zj = 0.5 * (zz0 + zz1)
                crack = (1 - sstep(0.0005, 0.0022, np.abs(x - xj - 0.3 * 0 + (c.noise(0.006, seed + 8) - 0.5) * 0.002))) * (np.abs(z - zj) < (zz1 - zz0) * 0.5)
                k = crack * sstep(0.46, 0.68, c.noise(0.05, tag + 9))
                c.mix(k * 0.45, srgb8(104, 96, 84), rough=0.8)
                c.h -= (k * 0.00035).astype(np.float32)
        # chips and knocks along the edges, the foot and the moulding noses
        rim = (1 - sstep(0.004, 0.022, np.minimum(x, W - x))) * sstep(0.12, 0.25, z)
        where = rim * sstep(0.42, 0.62, c.noise(0.11, seed + 10))
        chips(c, where, old=srgb8(146, 138, 120), size=0.009, seed=seed + 11, deep=False)
        chips(c, where * sstep(0.56, 0.66, c.noise(0.05, seed + 12)), old=srgb8(92, 80, 64), size=0.004, seed=seed + 13, deep=False)
        # hands: brown grease round the knob and lock, glossy; heavier on the hall side along the latch edge
        warp_ = (c.noise(0.06, tag + 16, 2) - 0.5) * 0.45
        d = np.hypot((x - kx + 0.012) / 0.085, (z - kz - 0.05) / 0.135) + warp_
        grease = (1 - sstep(0.1, 1.25, d)) * (0.75 + 0.35 * sstep(0.3, 0.7, c.noise(0.011, tag + 17, 2)))
        c.mix(np.clip(grease, 0, 1) * 0.62, srgb8(112, 96, 70), rough=0.22)
        push = (1 - sstep(0.3, 1.1, np.hypot((x - (W - 0.08)) / 0.11, (z - 1.33) / 0.17) + warp_)) * (0.4 + 0.6 * (1 - front))
        c.mix(push * (0.6 + 0.4 * c.noise(0.011, tag + 18, 2, (1, 1, 0.4))) * 0.20, srgb8(128, 114, 92), rough=0.28)
        # key ring and knuckle scratches round the two locks, street side
        for cx, cz, r0 in ((bx, bz, 0.046), (kx, kz, 0.05)):
            rr = np.hypot(x - cx, z - cz)
            zone = (1 - sstep(r0 * 0.7, r0 * 1.45, rr)) * sstep(r0 * 0.62, r0 * 0.72, rr) * (0.45 + 0.55 * front)
            sc = sstep(0.62, 0.70, c.noise(0.0022, seed + 19, 2, (0.14, 1, 1))) + sstep(0.64, 0.72, c.noise(0.0022, seed + 20, 2, (1, 1, 0.14)))
            c.mix(np.clip(sc, 0, 1) * zone * 0.55, srgb8(216, 213, 204), rough=0.55)
            c.mix((1 - sstep(0.001, 0.007, np.abs(rr - r0 * 0.70))) * 0.30 * sstep(0.3, 0.7, c.noise(0.01, seed + 21)), srgb8(116, 104, 82), rough=0.4)
        # foot: a soft splash veil, deepest in the lowest 5 cm and the corners, a few runs, fine shoe scuffs
        h = 0.175 + (c.noise(0.22, seed + 28, 2) - 0.5) * 0.07
        veil = (1 - np.clip(z / h, 0, 1)) ** 1.5
        mott = 0.82 + 0.36 * c.noise(0.07, seed + 27, 3)
        side = np.exp(-np.minimum(x, W - x) / 0.075) * (1 - sstep(0.02, 0.19, z))
        amount = (0.66 * veil + 0.40 * (1 - sstep(0.0, 0.055, z)) + 0.36 * side) * mott * (0.65 + 0.35 * front)
        c.mix(np.clip(amount, 0, 0.8), srgb8(122, 111, 94), rough=0.82)
        for i, (sx, top, wd) in enumerate(((0.13, 0.15, 0.0030), (0.34, 0.09, 0.0022), (0.66, 0.175, 0.0026), (0.83, 0.11, 0.0035))):
            run = streak(c, sx + (0.05 if tag != seed else 0), top + 0.01, wd, top, seed + 80 + i, across=x)
            c.mix(run * 0.20 * (0.4 + 0.6 * front), srgb8(112, 101, 84), rough=0.75)
        shoe = np.exp(-((x - 0.66) / 0.17) ** 2 - ((z - 0.085) / 0.06) ** 2)
        for i, sc_ in enumerate((0.0036, 0.0055)):
            line = sstep(0.66, 0.78, c.noise(sc_, tag + 23 + i, 2, (0.07, 1, 1)))
            c.mix(line * shoe * 0.42, srgb8(84, 78, 68), rough=0.6)
        # corners the rag never reaches
        c.mix(np.clip((0.86 - c.ao) * 1.9, 0, 1) * (0.25 + 0.75 * sstep(0.35, 0.72, c.noise(0.045, tag + 29, 3))) * 0.55, srgb8(112, 102, 84), rough=0.7)
        # dust lies on the tops of the mouldings and the shelf
        up = sstep(0.25, 0.8, c.N[..., 2])
        c.mix(up * (0.35 + 0.3 * sstep(0.3, 0.7, c.noise(0.05, tag + 30, 2))), srgb8(206, 203, 196), rough=0.9)
        c.mix(up * sstep(0.68, 0.8, c.noise(0.004, tag + 31, 2)) * 0.35, srgb8(120, 112, 100), rough=0.9)
    return paint


def part(nodes, kind):
    k = HARD[kind]['knob']
    return [dict(id='leaf', nodes=nodes, motion=dict(type='hinge', pivot=[0.0, 0.0, 0.0], axis=[0, 0, 1], open_deg=90.0),
                 handle=[round(k[0], 3), -0.07, k[1]], prompt='Front door', seconds=1.6, collider=True, drives=[], opened_by='hand')]


BOX = [((0.0, -T / 2, 0.0), (W, T / 2, H))]
ANCHOR = 'hinge edge (x 0), foot, middle of the leaf thickness; the leaf runs to +X, street face +Z'
NOTE_SIZE = dict(SIZE_NOTE, hardware='knob at 0.93 to 0.99 m, deadbolt 0.145 to 0.15 m above it, peephole at H - 0.425 m, three 90 mm hinges: chosen, common trade practice recalled, not read',
                 layout='rail and stile widths chosen by eye from the photographs in refs/refs.csv; not measured')
EXTRA = dict(tint='paint:wood is neutral pale (albedo about 189/255 sRGB before wear); multiply the house colour into paint:wood only',
             motion_note='hinge line modelled at the middle of the thickness as asked; the knuckles stand on the hall face, so it swings into the hall (+90 deg about up)')
BENT = dict(latch_corner_drop_mm=3, wind_mm=2.5)

if __name__ == '__main__':
    specs = []
    for item, kind, seed, nodes, note in (
            ('front_door_panelled', 'panelled', 4100, ['leaf', 'hinges'], 'modelled from scratch: painted six-panel front door with raised fields, mail slot, knob, deadbolt, peephole'),
            ('front_door_lite', 'lite', 7300, ['leaf', 'glass', 'hinges'], 'modelled from scratch: painted door with three small lights over a shelf and two tall panels, thumb-latch set and deadbolt')):
        specs.append(spec(item, make(kind), painter(kind, seed), BOX, note, NOTE_SIZE, BENT, 'leaf.py', ANCHOR, parts=part(nodes, kind), extra=EXTRA))
    # one atlas of 2048 for each door
    for s in specs:
        run(s['item'], [s])

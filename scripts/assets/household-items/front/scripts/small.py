"""Porch lantern, two wall vents, dryer hood, hose bib (one texture set). Wall items: origin at the middle of the
back, wall plane y = 0 (model frame), the item projects to -y. blender -b ... --python small.py"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import *

I, G, BU, Z, V_, K, BR, P = ('iron:painted-metal', 'glass:clear-glass', 'bulb:glass', 'zinc:metal', 'vent:painted-metal',
                             'dark:painted-metal', 'brass:metal', 'pipe:metal')
A = 'centre of the back face on the wall; projects to +Z in GLB'

# ---------------------------------------------------------------- porch lantern
LC = (0.0, -0.118)               # lantern axis (x, y)
BULB = (0.0, -0.118, -0.002)


def ring4(m, half, z, r=0.008):
    return [V(p[0], p[1] + LC[1], p[2]) for p in m.rrect(LC[0], 0, 2 * half, 2 * half, min(r, half * 0.6), z, 2)]


def make_light(m):
    m.node('glass', (0, LC[1], 0))
    m.node('bulb', (0, LC[1], 0.052))
    back = [V(p[0], -p[2], p[1]) for p in m.rrect(0, 0.0, 0.118, 0.205, 0.025, 0.0, 4)]
    face = [V(p[0], -p[2], p[1]) for p in m.rrect(0, 0.0, 0.110, 0.197, 0.022, 0.014, 4)]
    top = [V(p[0], -p[2], p[1]) for p in m.rrect(0, 0.0, 0.094, 0.181, 0.018, 0.019, 4)]
    m.loft('backplate', [back, face, top], I, cap=(0, -1, 0), flip=False)
    for z in (-0.078, 0.078):
        dome(m, 'platescrew', (0.001, -0.019, z), 0.007, I)
    m.bar('arm', [(0, -0.018, 0.035), (0, -0.040, 0.085), (0, -0.065, 0.135), (0, -0.095, 0.146), (0, LC[1], 0.128)], 0.016, 0.012, I, r=0.004, steps=4)
    m.bar('brace', [(0, -0.018, -0.05), (0, -0.045, -0.03), (0, -0.050, 0.02), (0, -0.038, 0.035), (0, -0.030, 0.018)], 0.010, 0.007, I, r=0.0025, steps=4, collide=False)
    # roof: two pitches, a lip and a finial
    m.loft('roof', [ring4(m, 0.094, 0.070), ring4(m, 0.093, 0.078), ring4(m, 0.060, 0.100), ring4(m, 0.028, 0.114), ring4(m, 0.020, 0.122)], I, cap=(0, 0, 1))
    m.loft('soffit', [ring4(m, 0.094, 0.070), ring4(m, 0.078, 0.066)], I, cap=(0, 0, -1), flip=True)
    m.lathe('finial', (0, LC[1], 0.120), (0, 0, 1), [(0.016, 0), (0.009, 0.006), (0.012, 0.014), (0.006, 0.022), (0, 0.024)], I, segs=14, collide=False)
    top_h, bot_h = 0.072, 0.052
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.bar('corner', [(sx * bot_h, LC[1] + sy * bot_h, -0.098), (sx * top_h, LC[1] + sy * top_h, 0.068)], 0.009, 0.009, I, r=0.002, n=1, up=(0, 1, 0))
    for half, z, name in ((top_h, 0.062, 'toprim'), (bot_h + 0.001, -0.095, 'botrim')):
        for a, b in (((-1, -1), (1, -1)), ((1, -1), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1))):
            m.bar(name, [(a[0] * half, LC[1] + a[1] * half, z), (b[0] * half, LC[1] + b[1] * half, z)], 0.008, 0.010, I, r=0.002, n=1, collide=False)
    m.loft('base', [ring4(m, 0.056, -0.098), ring4(m, 0.052, -0.106), ring4(m, 0.030, -0.116), ring4(m, 0.014, -0.120)], I, cap=(0, 0, -1), flip=True)
    m.loft('basetop', [ring4(m, 0.056, -0.098), ring4(m, 0.030, -0.096)], I, cap=(0, 0, 1))
    m.lathe('drop', (0, LC[1], -0.120), (0, 0, -1), [(0.010, 0), (0.006, 0.008), (0.011, 0.017), (0, 0.026)], I, segs=12, collide=False)
    # four panes, leaning with the corners; one has slipped a little
    for k, (nx, ny) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0))):
        tx, ty = -ny, nx
        grid = []
        for z, half in ((-0.093, bot_h), (0.060, top_h - 0.001)):
            z2 = z - (0.004 if k == 1 else 0.0)
            grid.append([V(LC[0] + nx * (half - 0.002) + tx * s * (half - 0.004), LC[1] + ny * (half - 0.002) + ty * s * (half - 0.004), z2)
                         for s in (-1, -0.33, 0.33, 1)])
        s = m._solid(f'pane{k}', G, 'glass', 0)
        m._grid(s, 'side', grid, wrap=False, smooth=20.0)
        m._done(s)
    # socket and an A-shaped bulb hanging from it (60 mm across)
    m.lathe('socket', (0, LC[1], 0.066), (0, 0, -1), [(0.022, 0), (0.021, 0.012), (0.017, 0.016), (0.017, 0.030), (0, 0.030)], K, segs=16, collide=False)
    m.lathe('screwbase', (0, LC[1], 0.040), (0, 0, -1), [(0.0130, 0), (0.0135, 0.005), (0.0122, 0.008), (0.0135, 0.011), (0.0122, 0.014), (0.0132, 0.017)], Z, segs=16, node='bulb', collide=False)
    z = BULB[2]
    m.lathe('globe', (0, LC[1], z), (0, 0, 1), [(0.0, -0.034), (0.012, -0.032), (0.022, -0.024), (0.029, -0.010), (0.030, 0.0), (0.027, 0.012), (0.019, 0.021), (0.0135, 0.027), (0.0132, 0.029)], BU, segs=20, node='bulb')
    lean = lambda P: P + np.stack([np.zeros(P.shape[:-1]), np.zeros(P.shape[:-1]), (P[..., 0]) * 0.022], -1)    # lantern hangs 1.3 degrees off level
    m.warp(lean, [s for s in m.solids if not s.name.startswith(('backplate', 'platescrew'))])


def paint_light(c):
    x, y, z = xyz(c)
    if c.mat.startswith('bulb'):
        c.mix(sstep(0.3, 0.9, c.noise(0.02, 3)) * 0.12, DUST, rough=0.5)
        c.mix(np.clip(c.N[..., 2], 0, 1) * 0.4, DUST, rough=0.6)
        return
    if c.mat.startswith('glass'):
        d = (1 - sstep(-0.09, -0.04, z)) * 0.7 + sstep(0.55, 0.75, c.noise(0.012, 4)) * 0.35
        c.mix(np.clip(d, 0, 1), DUST, rough=0.7)
        return
    if c.mat.startswith('zinc'):
        return
    fade(c, 0.2, 0.08)
    brushed_coat(c, 0.6)
    dust(c, 0.35)
    for i, sx in enumerate((-0.04, 0.035)):
        c.mix(streak(c, sx, 0.072, 0.004, 0.09, 5 + i) * 0.35, DUST)
    c.h += (sstep(0.6, 0.64, c.noise(0.005, 8, 3)) * 0.0002).astype(np.float32)
    water = sstep(0.55, 0.9, -c.N[..., 2]) + (1 - sstep(-0.12, -0.085, z))
    chips(c, np.clip(water, 0, 1) + c.near((0, -0.20, 0.072), 0.05, 0.5, 9), old=srgb8(110, 100, 82), size=0.004)
    rustbloom(c, c.near((0, -0.019, -0.085), 0.022, 0.5, 10) + c.near((0.05, -0.17, -0.098), 0.03, 0.6, 11), size=0.005)


# ---------------------------------------------------------------- vents
R_V = 0.082


def circle(r, y, n=24, cx=0.0, cz=0.0):
    return [V(cx + r * math.cos(t), y, cz + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def make_round(m):
    n = m.segs(28)
    prof = [(0.083, 0.0), (0.0815, -0.006), (0.075, -0.011), (0.069, -0.010), (0.064, -0.004), (0.063, -0.001)]
    m.loft('flange', [circle(r, y, n) for r, y in prof], V_, smooth=50.0)
    m.loft('well', [circle(0.063, -0.001, n), circle(0.02, -0.0008, n)], K, cap=(0, -1, 0))
    for i in range(6):
        zc = -0.047 + i * 0.0188
        half = math.sqrt(max(0.064 ** 2 - zc ** 2, 0)) - 0.001
        s = m.box(f'louvre{i}', (-half, -0.0105, zc - 0.0016), (half, -0.0012, zc + 0.0016), V_, bevel=0.0011, collide=False)
        m.turn(s, (1, 0, 0), 34.0 + (9.0 if i == 2 else (i % 3) - 1), (0, -0.006, zc))
    for t in (0.55, 0.55 + math.pi):
        dome(m, 'screw', (0.073 * math.cos(t), -0.010, 0.073 * math.sin(t)), 0.0042, V_)


SQ = 0.105


def make_square(m):
    for nm, lo, hi in (('top', (-SQ, SQ - 0.022), (SQ, SQ)), ('bot', (-SQ, -SQ), (SQ, -SQ + 0.022)),
                       ('left', (-SQ, -SQ + 0.021), (-SQ + 0.022, SQ - 0.021)), ('right', (SQ - 0.022, -SQ + 0.021), (SQ, SQ - 0.021))):
        m.box(nm, (lo[0], -0.012 - (0.0004 if nm in ('left', 'right') else 0), lo[1]), (hi[0], 0.0, hi[1]), V_, bevel=0.0035)
    m.box('back', (-SQ + 0.018, -0.0016, -SQ + 0.018), (SQ - 0.018, -0.0006, SQ - 0.018), K, bevel=0, collide=False)
    for i in range(7):
        zc = -0.069 + i * 0.023
        s = m.bar(f'slat{i}', [(-SQ + 0.022, -0.007, zc), (SQ - 0.022, -0.007, zc)], 0.0150, 0.0026, V_, r=0.0011, n=1, steps=8,
                  bend=(0.0055 if i == 2 else 0.0008), bend_dir=(0, 0.3, -1), collide=False)
        m.turn(s, (1, 0, 0), 36.0, (0, -0.007, zc))
    for x, z in ((-0.094, 0.094), (0.094, 0.094), (-0.094, -0.094), (0.094, -0.094)):
        dome(m, 'screw', (x, -0.0122, z), 0.0042, V_)


def paint_vent(c):
    x, y, z = xyz(c)
    if c.of('well', 'back'):
        c.mix(sstep(0.5, 0.75, c.noise(0.006, 3)) * 0.4, DUST * 0.6)
        return
    if c.mat.startswith('zinc'):
        rustbloom(c, 0.7 * sstep(0.4, 0.7, c.noise(0.02, 4)), size=0.004)
        return
    fade(c, 0.10, 0.09)
    dust(c, 0.85)
    c.mix(sstep(0.35, 0.95, -c.N[..., 2]) * 0.3, DIRT)
    c.mix((1 - sstep(-0.075, -0.02, z)) * 0.30 * c.noise(0.02, 5), DIRT)
    c.h += (sstep(0.62, 0.63, c.noise(0.016, 6, 3)) * 0.00012).astype(np.float32)
    chips(c, (1 - sstep(-0.10, -0.06, z)) * sstep(0.45, 0.7, c.noise(0.03, 7)), size=0.004)
    rustbloom(c, c.near((0.035, -0.01, -0.085), 0.03, 0.6, 8), size=0.005)


# ---------------------------------------------------------------- dryer hood
def make_dryer(m):
    m.box('flange', (-0.092, -0.008, -0.105), (0.092, 0.0, 0.105), V_, bevel=0.0028)
    for x in (-0.078, 0.078):
        for z in (-0.090, 0.090):
            dome(m, 'screw', (x, -0.008, z), 0.0042, V_)
    # hood: a sloping top and two cheeks, open in front; 102 x 152 mm (4 x 6 in)
    hw = 0.079
    top = m.box('hoodtop', (-hw, -0.079, 0.048), (hw, -0.006, 0.0535), V_, bevel=0.0022)
    m.turn(top, (1, 0, 0), 14.0, (0, -0.006, 0.05))
    for side in (-1, 1):
        x = side * (hw - 0.0035)
        out = [(0.006, -0.056), (0.006, 0.047), (0.076, 0.031), (0.076, 0.014), (0.030, -0.052)]
        rings = [[V(x + side * d, -a, b) for a, b in out] for d in (-0.0025, 0.0025)]
        s = m._solid(f'cheek{side + 1}', V_, 'body', 0)
        m._grid(s, 'side', rings, flip=side < 0, smooth=20.0)
        m._cap(s, 'in', rings[0], (-1, 0, 0))
        m._cap(s, 'out', rings[1], (1, 0, 0))
        m._done(s)
    m.box('duct', (-0.070, -0.012, -0.052), (0.070, -0.007, 0.044), K, bevel=0, collide=False)
    for i, (z, ang) in enumerate(((0.040, 24.0), (0.006, 37.0), (-0.028, 18.0))):
        s = m.box(f'flap{i}', (-0.069, -0.029 - 0.004 * (2 - i) - 0.0030, z - 0.036), (0.069, -0.029 - 0.004 * (2 - i), z), V_, bevel=0.0010, collide=False)
        m.turn(s, (1, 0, 0), -ang - (3.0 if i == 1 else 0), (0, -0.030 - 0.004 * (2 - i), z))
        if i == 1:
            m.turn(s, (0, 1, 0), 1.6, (0, -0.034, z))
        m.bar(f'pin{i}', [(-0.072, -0.030 - 0.004 * (2 - i), z), (0.072, -0.030 - 0.004 * (2 - i), z)], 0.004, 0.004, V_, collide=False, detail=1)


def paint_dryer(c):
    x, y, z = xyz(c)
    if c.of('duct'):
        return
    if c.mat.startswith('zinc'):
        return
    fade(c, 0.10, 0.1)
    dust(c, 0.9)
    c.mix(sstep(0.45, 0.6, c.noise(0.035, 12)) * 0.3, srgb8(172, 164, 138), rough=0.55)     # yellowed paint
    lint = sstep(0.56, 0.74, c.noise(0.009, 3, 3)) * (1 - sstep(-0.045, 0.02, z))
    c.mix(lint * 0.45, srgb8(150, 142, 130), rough=0.9)
    c.h += (lint * 0.0005).astype(np.float32)
    c.mix((1 - sstep(-0.10, -0.01, z)) * 0.30 * c.noise(0.02, 4), DIRT)
    for i, sx in enumerate((-0.07, 0.074)):
        c.mix(streak(c, sx, 0.048, 0.006, 0.13, 5 + i) * 0.35, DIRT)
    chips(c, c.near((0.05, -0.075, 0.035), 0.04, 0.6, 7) + (1 - sstep(-0.11, -0.085, z)), old=srgb8(160, 160, 156), size=0.004, deep=False)
    rustbloom(c, c.near((0.078, -0.009, -0.092), 0.02, 0.5, 8) + c.near((-0.078, -0.009, -0.09), 0.012, 0.5, 9), size=0.004)


# ---------------------------------------------------------------- hose bib
def make_bib(m):
    od = 0.0267 / 2                     # 3/4 in pipe
    m.lathe('escutcheon', (0, 0, 0), (0, -1, 0), [(0.036, 0.0), (0.034, 0.005), (0.022, 0.010), (0.016, 0.012)], P, segs=20)
    m.tube('nipple', [(0, -0.004, 0), (0, -0.046, -0.0006), (0, -0.082, -0.0018)], od, P, segs=14)
    for k, yy in enumerate((-0.014, -0.0165, -0.019)):
        m.lathe(f'thread{k}', (0, yy, -0.0002), (0, -1, 0), [(od, 0), (od + 0.0008, 0.0009), (od, 0.0018)], P, segs=14, collide=False, detail=2)
    m.lathe('coupler', (0, -0.070, -0.0016), (0, -1, 0), [(0.0165, 0), (0.0185, 0.003), (0.0185, 0.020), (0.0165, 0.023)], BR, segs=6, smooth=20.0)
    m.lathe('body', (0, -0.090, -0.002), (0, -1, 0), [(0.0145, 0), (0.018, 0.008), (0.019, 0.024), (0.015, 0.034), (0.009, 0.038), (0, 0.038)], BR, segs=18)
    m.tube('spout', [(0, -0.112, -0.004), (0, -0.130, -0.010), (0, -0.140, -0.024), (0, -0.144, -0.046)], 0.0115, BR, segs=14)
    for k in range(4):
        m.lathe(f'hosethread{k}', (0, -0.1438, -0.040 - 0.0036 * k), (0, -0.08, -1), [(0.0115, 0), (0.0136, 0.0012), (0.0115, 0.0026)], BR, segs=14, collide=False, detail=1)
    axis = V(0, -0.45, 0.89)
    a0 = V(0, -0.103, 0.012)
    m.lathe('bonnet', tuple(a0), tuple(axis), [(0.0135, 0), (0.0135, 0.008), (0.0105, 0.012), (0.0105, 0.020), (0.0045, 0.022), (0.0045, 0.040)], BR, segs=6, smooth=20.0, collide=False)
    c = a0 + axis / np.linalg.norm(axis) * 0.040
    u, w = V(1, 0, 0), np.cross(axis / np.linalg.norm(axis), V(1, 0, 0))
    pts = [tuple(c + (u * math.cos(t) + w * math.sin(t)) * (0.031 + 0.0035 * math.cos(5 * t))) for t in np.linspace(0, 2 * math.pi, 31)]
    m.tube('wheel', pts, 0.0048, I, segs=8, caps=False)
    for i in range(5):
        t = 2 * math.pi * i / 5
        m.tube(f'spoke{i}', [tuple(c), tuple(c + (u * math.cos(t) + w * math.sin(t)) * 0.033)], 0.0036, I, segs=6, collide=False)
    dome(m, 'wheelnut', tuple(c + axis * 0.003), 0.008, Z, axis=tuple(axis), segs=6)


def paint_bib(c):
    x, y, z = xyz(c)
    if c.mat.startswith('brass'):
        t = sstep(0.3, 0.75, c.noise(0.012, 3))
        c.mix(t * 0.65, srgb8(86, 74, 52), rough=0.6, metal=0.5)
        c.mix(sstep(0.66, 0.74, c.noise(0.006, 4)) * 0.6, srgb8(92, 128, 108), rough=0.75, metal=0.0)    # green where it weeps
        c.mix(sstep(0.56, 0.68, c.noise(0.004, 5)) * (1 - sstep(-0.07, -0.03, z)) * 0.6, srgb8(178, 174, 160), rough=0.65)     # lime
        return
    if c.of('wheel', 'spoke'):
        c.alb[:] = srgb8(124, 50, 40)
        fade(c, 0.22, 0.03)
        chips(c, c.near((0.0, -0.121, 0.048), 0.075, 0.2, 6), old=BARE, size=0.004, deep=False)
        rustbloom(c, sstep(0.5, 0.7, c.noise(0.02, 7)), size=0.004)
        dust(c, 0.4)
        return
    if c.mat.startswith('zinc'):
        rustbloom(c, np.ones_like(x) * 0.8, size=0.003)
        return
    fade(c, 0.12, 0.04)
    c.mix(sstep(0.45, 0.7, c.noise(0.02, 8)) * 0.35, DIRT)
    rustbloom(c, c.near((0, -0.018, -0.008), 0.028, 0.6, 9) + c.near((0, -0.07, -0.012), 0.022, 0.6, 10), size=0.004)
    dust(c, 0.5)


run('wall_fittings', [
    spec('porch_light', make_light, paint_light, [((-0.059, -0.019, -0.103), (0.059, 0.0, 0.103)), ((-0.094, -0.212, -0.148), (0.094, -0.019, 0.150))],
         'modelled from scratch: square wall lantern, scrolled arm, four panes (one slipped), socket and A-shaped bulb; black paint chalked, dust on the top',
         dict(size='0.19 wide x 0.30 tall x 0.21 deep: not found, chosen; no licensed photo of a porch light on disk', bulb='A19, 60 mm across: recalled, not read'),
         dict(hangs_off_level_deg=1.3, pane_slipped_mm=4), 'small.py', A, extra=dict(bulb=[BULB[0], BULB[2], -BULB[1]]), scans=['rust']),
    spec('vent_round', make_round, paint_vent, [((-0.083, -0.013, -0.083), (0.083, 0.0, 0.083))],
         'modelled from scratch: stamped round wall vent, six louvres, two screws', dict(diameter='0.166 m: not found, chosen'),
         dict(one_louvre_extra_deg=9), 'small.py', A, scans=['rust']),
    spec('vent_square', make_square, paint_vent, [((-SQ, -0.014, -SQ), (SQ, 0.0, SQ))],
         'modelled from scratch: square louvred wall vent, seven slats one bent', dict(side='0.21 m: not found, chosen'),
         dict(bent_slat_mm=5.5), 'small.py', A, scans=['rust']),
    spec('dryer_vent', make_dryer, paint_dryer, [((-0.092, -0.008, -0.105), (0.092, 0.0, 0.105)), ((-0.08, -0.085, -0.058), (0.08, -0.008, 0.056))],
         'modelled from scratch: louvred dryer hood with three flaps resting at different angles, lint under them',
         dict(hood='about 0.102 x 0.152 m (4 x 6 in hood, Ferguson listing of the Deflecto louvred hood, search summary)', flange='0.184 x 0.21 m: not found'),
         dict(flap_deg=[24, 40, 18], flap_skew_deg=1.6), 'small.py', A, scans=['rust']),
    spec('hose_bib', make_bib, paint_bib, [((-0.037, -0.16, -0.062), (0.037, 0.0, 0.066))],
         'modelled from scratch: escutcheon, short 3/4 in pipe, brass valve, threaded spout, five-lobed wheel painted red',
         dict(pipe='26.7 mm outside (3/4 in nominal pipe size, https://en.wikipedia.org/wiki/Nominal_Pipe_Size)', wheel='0.066 m: not found'),
         dict(nipple_droop_mm=1.8), 'small.py', A, scans=['rust']),
])

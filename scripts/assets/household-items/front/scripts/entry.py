"""Drum porch lamp and a blank number-tile holder (one texture set). Wall items, wall plane y = 0 (model).
blender -b ... --python entry.py"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import *

I, F, BU, Z, K, T, H = 'iron:painted-metal', 'frost:clear-glass', 'bulb:glass', 'zinc:metal', 'dark:painted-metal', 'tile:ceramic', 'door:painted-metal'
A = 'centre of the back face on the wall; projects to +Z in GLB'
AY = -0.088
BULB = (0.0, AY, 0.0)


def make_light(m):
    m.node('glass', (0, AY, 0))
    m.node('bulb', (0, AY, 0.06))
    back = lambda w, h, d: [V(p[0], -p[2], p[1]) for p in m.rrect(0, 0, w, h, 0.012, d, 3)]
    m.loft('backplate', [back(0.092, 0.230, 0.0), back(0.086, 0.224, 0.016), back(0.070, 0.208, 0.020)], I, cap=(0, -1, 0))
    for z, up in ((0.112, 1), (-0.112, -1)):
        zz = lambda d: z + up * d
        prof = [(0.0, 0.028), (0.050, 0.027), (0.072, 0.018), (0.076, 0.010), (0.076, -0.006), (0.070, -0.008), (0.066, -0.008)]
        m.lathe('captop' if up > 0 else 'capbot', (0, AY, z), (0, 0, up), list(reversed(prof)), I, segs=28, collide=False)
        m.box('yoke', (-0.022, AY + 0.055, z - 0.010), (0.022, -0.016, z + 0.010), I, bevel=0.003, collide=False)
    # frosted drum, and a thin band across its middle
    s = m._solid('drum', F, 'glass', 0)
    n = m.segs(32)
    grid = [[V(0.067 * math.cos(2 * math.pi * k / n), AY + 0.067 * math.sin(2 * math.pi * k / n), z) for k in range(n)] for z in np.linspace(-0.106, 0.106, 3)]
    m._grid(s, 'side', grid, smooth=40.0)
    m._done(s)
    for z in (0.062, -0.062):
        m.tube('band', [(0.0695 * math.cos(t), AY + 0.0695 * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, 29)], 0.0036, I, segs=6, caps=False, collide=False)
    m.lathe('socket', (0, AY, 0.108), (0, 0, -1), [(0.022, 0), (0.021, 0.014), (0.017, 0.018), (0.017, 0.040), (0, 0.040)], K, segs=14, collide=False)
    m.lathe('screwbase', (0, AY, 0.068), (0, 0, -1), [(0.013, 0), (0.0135, 0.006), (0.012, 0.009), (0.0135, 0.012), (0.013, 0.040)], Z, segs=14, node='bulb', collide=False)
    m.lathe('globe', (0, AY, BULB[2]), (0, 0, 1), [(0.0, -0.034), (0.012, -0.032), (0.022, -0.024), (0.029, -0.010), (0.030, 0.0), (0.027, 0.012), (0.019, 0.021), (0.0135, 0.030)], BU, segs=18, node='bulb')
    lean = lambda P: P + np.stack([P[..., 2] * -0.012, np.zeros(P.shape[:-1]), np.zeros(P.shape[:-1])], -1)
    m.warp(lean, [s for s in m.solids if not s.name.startswith(('backplate', 'yoke'))])


def paint_light(c):
    x, y, z = xyz(c)
    if c.mat.startswith('bulb'):
        c.mix(np.clip(c.N[..., 2], 0, 1) * 0.4, DUST, rough=0.6)
        return
    if c.mat.startswith('frost'):
        d = (1 - sstep(-0.10, -0.055, z)) * 0.8 + sstep(0.58, 0.74, c.noise(0.015, 4)) * 0.25
        c.mix(np.clip(d, 0, 1), DUST * 0.8, rough=0.75)
        c.mix(c.near((0.02, AY - 0.067, -0.100), 0.014, 0.9, 5) * sstep(0.55, 0.7, c.noise(0.003, 9)) * 0.7, srgb8(70, 60, 48))      # dead insects in the bottom
        return
    if c.mat.startswith('zinc'):
        return
    fade(c, 0.18, 0.07)
    brushed_coat(c, 0.5)
    dust(c, 0.6)
    chips(c, c.near((0.0, AY - 0.076, 0.112), 0.05, 0.5, 6) + (1 - sstep(-0.135, -0.115, z)), old=srgb8(120, 112, 98), size=0.004)
    rustbloom(c, c.near((0.04, AY - 0.06, -0.116), 0.016, 0.7, 7) + c.near((0, -0.02, -0.10), 0.014, 0.7, 8), size=0.004)


# ---------------------------------------------------------------- number plate: a tile holder with a small peak
PW_, PH_ = 0.250, 0.118
FIELD = (0.208, 0.072, -0.006)        # width, height, centre z of the tile field


def outline(inset, y):
    w, h = PW_ / 2 - inset, PH_ / 2 - inset
    pts = [(-w, -h + 0.008), (-w + 0.008, -h), (w - 0.008, -h), (w, -h + 0.008), (w, h - 0.026), (w - 0.012, h - 0.018),
           (0.040, h - 0.018), (0.022, h - 0.004), (0.0, h + 0.0), (-0.022, h - 0.004), (-0.040, h - 0.018), (-w + 0.012, h - 0.018), (-w, h - 0.026)]
    return [V(p[0], y, p[1]) for p in pts]


def make_plate(m):
    m.loft('holder', [outline(0.0, 0.0), outline(0.0005, -0.009), outline(0.004, -0.013), outline(0.009, -0.0125)], H, smooth=45.0)
    m.planar('bed', [(p[0], p[2]) for p in outline(0.009, 0)], H, (0, -0.0125, 0), (1, 0, 0), (0, 0, 1))
    fw, fh, fz = FIELD
    tw = fw / 4
    for i in range(4):
        x = -fw / 2 + tw * i
        jit = (0.0006, -0.0004, 0.0009, -0.0007)[i]
        s = m.box(f'tile{i}', (x + 0.0009, -0.0165, fz - fh / 2 + jit), (x + tw - 0.0009, -0.012, fz + fh / 2 + jit), T, bevel=0.0016)
        m.turn(s, (0, 1, 0), (0.4, -0.7, 0.2, 0.9)[i], (x + tw / 2, -0.015, fz + jit))
    for side in (-1, 1):
        dome(m, 'screw', (side * 0.114, -0.0128, fz + 0.001 * side), 0.0046, Z, segs=8)


def paint_plate(c):
    x, y, z = xyz(c)
    if c.mat.startswith('zinc'):
        rustbloom(c, np.ones_like(x) * 0.7, size=0.002)
        return
    fw, fh, fz = FIELD
    edge = sstep(0.55, 0.95, np.maximum(np.abs(x) / (PW_ / 2), np.abs(z) / (PH_ / 2)))
    if c.of('tile'):
        fx = ((x + fw / 2) % (fw / 4)) / (fw / 4)
        near = sstep(0.36, 0.49, np.maximum(np.abs(fx - 0.5), np.abs((z - fz) / fh)))
        c.mix(near * 0.35, DIRT, rough=0.5)
        craze = (1 - sstep(0.004, 0.012, np.abs(c.noise(0.012, 3) - 0.5))) * sstep(0.5, 0.65, c.noise(0.04, 4))
        c.mix(craze * 0.3, DIRT)
        return
    fade(c, 0.06, 0.08)
    dust(c, 0.8)
    c.mix(edge * 0.25 * c.noise(0.02, 5), DIRT)
    for side in (-1, 1):
        c.mix(streak(c, side * 0.114, fz - 0.004, 0.004, 0.04, 6 + side) * 0.6, srgb8(130, 84, 48))
    chips(c, edge * sstep(0.5, 0.7, c.noise(0.03, 7)), size=0.004)


run('entry_fittings', [
    spec('porch_light_b', make_light, paint_light, [((-0.046, -0.02, -0.115), (0.046, 0.0, 0.115)), ((-0.077, -0.166, -0.142), (0.077, -0.02, 0.142))],
         'modelled from scratch: drum wall lamp, frosted cylinder with two thin bands between metal caps, bulb inside',
         dict(size='0.155 wide x 0.28 tall x 0.165 deep: manufacturer size not found, chosen; form after refs a_fronts c21271414 (look only)', bulb='A19, 60 mm across: recalled, not read'),
         dict(hangs_off_plumb_deg=0.7), 'entry.py', A, extra=dict(bulb=[BULB[0], BULB[2], -BULB[1]]), scans=['rust']),
    spec('house_number_plate', make_plate, paint_plate, [((-PW_ / 2, -0.017, -PH_ / 2), (PW_ / 2, 0.0, PH_ / 2))],
         'modelled from scratch: painted holder with a small peak and four blank glazed tiles; no digits (added by code)',
         dict(size='0.25 x 0.118 m, measured on refs a_fronts lR2 (CC0) against its 2.13 m garage door; manufacturer size not found'),
         dict(tile_turn_deg=[0.4, -0.7, 0.2, 0.9]), 'entry.py', A,
         extra=dict(digit_field=dict(centre=[0.0, FIELD[2], 0.0166], width=FIELD[0], height=FIELD[1], cells=4, axes='GLB x right, y up, z out'),
                    tint='holder paint is neutral pale; tiles are off-white'), scans=['rust']),
])

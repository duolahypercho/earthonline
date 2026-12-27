"""Two porch lanterns, one texture set each. Metalwork from front/scripts (same origin and size); the lamp glass is opaque opal.
blender -b ... --python lamps.py"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import *

I, O = 'iron:painted-metal', 'opal:painted-metal'   # opaque satin: no blended or glass material
A = 'centre of the back face on the wall; projects to +Z in GLB'
AY = -0.088
LC = (0.0, -0.118)               # lantern axis (x, y)
BULB = (0.0, -0.118, -0.002)


def ring4(m, half, z, r=0.008):
    return [V(p[0], p[1] + LC[1], p[2]) for p in m.rrect(LC[0], 0, 2 * half, 2 * half, min(r, half * 0.6), z, 2)]


def make_square_lamp(m):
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
    # one closed opal skin just inside the corner bars
    rings = [ring4(m, bot_h + (top_h - bot_h) * t - 0.0025, -0.0945 + 0.157 * t, r=0.004) for t in np.linspace(0, 1, 4)]
    s = m._solid('pane', O, 'body', 0)
    m._grid(s, 'side', rings, smooth=20.0)
    m._cap(s, 'lo', rings[0], (0, 0, -1))
    m._cap(s, 'hi', rings[-1], (0, 0, 1))
    m._done(s)
    lean = lambda P: P + np.stack([np.zeros(P.shape[:-1]), np.zeros(P.shape[:-1]), (P[..., 0]) * 0.022], -1)    # lantern hangs 1.3 degrees off level
    m.warp(lean, [s for s in m.solids if not s.name.startswith(('backplate', 'platescrew'))])


def make_drum_lamp(m):
    back = lambda w, h, d: [V(p[0], -p[2], p[1]) for p in m.rrect(0, 0, w, h, 0.012, d, 3)]
    m.loft('backplate', [back(0.092, 0.230, 0.0), back(0.086, 0.224, 0.016), back(0.070, 0.208, 0.020)], I, cap=(0, -1, 0))
    for z, up in ((0.112, 1), (-0.112, -1)):
        zz = lambda d: z + up * d
        prof = [(0.0, 0.028), (0.050, 0.027), (0.072, 0.018), (0.076, 0.010), (0.076, -0.006), (0.070, -0.008), (0.066, -0.008)]
        m.lathe('captop' if up > 0 else 'capbot', (0, AY, z), (0, 0, up), list(reversed(prof)), I, segs=28, collide=False)
        m.box('yoke', (-0.022, AY + 0.055, z - 0.010), (0.022, -0.016, z + 0.010), I, bevel=0.003, collide=False)
    # frosted drum, and a thin band across its middle
    s = m._solid('drum', O, 'body', 0)
    n = m.segs(32)
    grid = [[V(0.067 * math.cos(2 * math.pi * k / n), AY + 0.067 * math.sin(2 * math.pi * k / n), z) for k in range(n)] for z in np.linspace(-0.106, 0.106, 4)]
    m._grid(s, 'side', grid, smooth=40.0)
    m._cap(s, 'lo', grid[0], (0, 0, -1))
    m._cap(s, 'hi', grid[-1], (0, 0, 1))
    m._done(s)
    for z in (0.062, -0.062):
        m.tube('band', [(0.0695 * math.cos(t), AY + 0.0695 * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, 29)], 0.0036, I, segs=6, caps=False, collide=False)
    lean = lambda P: P + np.stack([P[..., 2] * -0.012, np.zeros(P.shape[:-1]), np.zeros(P.shape[:-1])], -1)
    m.warp(lean, [s for s in m.solids if not s.name.startswith(('backplate', 'yoke'))])


# thumb screws that hold the drum's caps (seen on real drum lamps; inside the outer size)
_drum = make_drum_lamp


def make_drum_lamp(m):
    _drum(m)
    for z in (0.107, -0.107):
        for t in (-math.pi / 2 - 0.9, -math.pi / 2 + 0.9):
            dome(m, 'thumb', (0.0725 * math.cos(t), AY + 0.0725 * math.sin(t), z), 0.0055, I, axis=(math.cos(t), math.sin(t), 0), segs=8, detail=1)


def bugs(c, spots, size, seed):
    """a few dead insects lying in the bottom: small dark irregular bodies."""
    rng = np.random.default_rng(seed)
    for x, y, z in spots:
        for _ in range(3):
            p = np.array((x, y, z)) + rng.uniform(-0.006, 0.006, 3) * (1, 1, 0.5)
            m = c.near(tuple(p), size * rng.uniform(0.7, 1.3), 0.8, int(rng.integers(100)), stretch=(1, 1, 1.9))
            c.mix(m * 0.9, srgb8(48, 39, 30), rough=0.8)


def inside(c, ay, zb):
    """the bulb and socket seen dimly through opal: a soft, slightly darker shape in the colour itself."""
    x, y, z = xyz(c)
    u = np.where(np.abs(c.N[..., 1]) >= np.abs(c.N[..., 0]), x, y - ay)
    side = 1 - sstep(0.75, 0.95, np.abs(c.N[..., 2]))
    bulb = 1 - sstep(0.55, 1.5, np.sqrt((u / 0.030) ** 2 + ((z - zb) / 0.037) ** 2))
    sock = (1 - sstep(0.012, 0.030, np.abs(u))) * sstep(zb + 0.018, zb + 0.040, z) * (1 - sstep(zb + 0.075, zb + 0.10, z))
    c.mix(np.maximum(bulb * 0.30, sock * 0.42) * side, srgb8(104, 94, 74))


def pane(c, z0, seeded, bug_spots):
    x, y, z = xyz(c)
    if seeded:                       # seeded glass: small bubbles stand proud and catch light
        for k, (size, lim, hi) in enumerate(((0.0042, 0.76, 0.0004), (0.0022, 0.78, 0.0002))):
            b = sstep(lim, lim + 0.07, c.noise(size, 31 + k, 1, (1, 1, 0.7)))
            c.h += (b * hi).astype(np.float32)
            c.mix(b * 0.22, srgb8(196, 198, 190))
    else:                            # acid-satin face: fine grain
        c.h += ((c.noise(0.0022, 33, 2) - 0.5) * 0.00012).astype(np.float32)
        c.alb *= (1 + (c.noise(0.05, 34, 3) - 0.5) * 0.10)[..., None].astype(np.float32)
    up = z - z0                      # height above the bottom of the glass
    silt = (1 - sstep(0.004, 0.030 + 0.025 * c.noise(0.02, 35), up))
    c.mix(silt * 0.92, srgb8(92, 80, 58), rough=0.85)
    tide = np.exp(-((up - 0.034 - 0.012 * c.noise(0.018, 36)) / 0.0025) ** 2)
    c.mix(tide * 0.6, srgb8(120, 108, 86), rough=0.8)
    run = sstep(0.62, 0.74, c.noise(0.006, 37, 2, (1, 1, 0.07))) * sstep(0.03, 0.16, up)
    c.mix(run * 0.45, srgb8(110, 100, 80), rough=0.75)
    c.mix(sstep(0.48, 0.74, c.noise(0.028, 38, 3)) * 0.5, DUST, rough=0.78)
    c.mix(sstep(0.70, 0.78, c.noise(0.0028, 48, 2)) * 0.45, DIRT, rough=0.8)      # specks and flyspots
    c.mix((1 - sstep(0.0, 0.05, 0.215 - up)) * 0.3, DIRT)
    bugs(c, bug_spots, 0.0062, 39)
    c.rough[:] = np.clip(0.47 + (c.rough - 0.64) * 0.4, 0.40, 0.55)
    c.metal[:] = 0.0


def old_metal(c, hot, wet):
    fade(c, 0.22, 0.06)
    brushed_coat(c, 0.9)
    c.h += ((c.noise(0.004, 44, 2) - 0.5) * 0.00016).astype(np.float32)
    dust(c, 0.75)
    chips(c, np.clip(wet * (0.5 + sstep(0.4, 0.7, c.noise(0.03, 45))), 0, 1), old=srgb8(118, 108, 92), size=0.0045)
    chips(c, sstep(0.45, 0.62, c.noise(0.035, 46)), old=srgb8(100, 96, 88), size=0.0025, seed=47, deep=False)
    rustbloom(c, hot, size=0.0045)
    rustbloom(c, sstep(0.4, 0.9, c.N[..., 2]) * sstep(0.56, 0.72, c.noise(0.025, 49)) * 0.8, size=0.004, seed=67)
    c.alb[c.metal < 0.5] *= 0.82


def paint_square(c):
    x, y, z = xyz(c)
    if c.mat.startswith('opal'):
        inside(c, LC[1], -0.004)
        return pane(c, -0.094, True, [(0.018, LC[1] - 0.049, -0.085), (-0.030, LC[1] - 0.050, -0.089), (-0.050, LC[1] + 0.01, -0.087)])
    water = sstep(0.55, 0.9, -c.N[..., 2]) + (1 - sstep(-0.12, -0.085, z))
    old_metal(c, c.near((0, -0.019, -0.085), 0.026, 0.6, 10) + c.near((0.05, -0.17, -0.098), 0.034, 0.7, 11) + c.near((-0.06, -0.19, 0.072), 0.03, 0.7, 12) + c.near((0, -0.02, 0.08), 0.014, 0.6, 13),
              water + c.near((0, -0.20, 0.072), 0.06, 0.5, 9))
    for i, sx in enumerate((-0.04, 0.035)):
        c.mix(streak(c, sx, 0.072, 0.004, 0.09, 5 + i) * 0.35, DUST)


def paint_drum(c):
    x, y, z = xyz(c)
    if c.mat.startswith('opal'):
        inside(c, AY, 0.0)
        return pane(c, -0.104, False, [(0.020, AY - 0.064, -0.096), (-0.034, AY - 0.058, -0.099)])
    old_metal(c, c.near((0.04, AY - 0.06, -0.116), 0.022, 0.7, 7) + c.near((0, -0.02, -0.10), 0.018, 0.7, 8) + c.near((-0.06, AY - 0.035, 0.114), 0.018, 0.8, 14) + c.near((0.02, AY - 0.072, -0.122), 0.014, 0.8, 15),
              c.near((0.0, AY - 0.076, 0.112), 0.06, 0.5, 6) + (1 - sstep(-0.135, -0.110, z)))


S['opal'] = Surf('paint', 0.6, srgb8(166, 170, 156), contrast=0.12, rough=0.64, bump=0.08)

run('porch_light_fittings', [
    spec('porch_light', make_square_lamp, paint_square, [((-0.059, -0.019, -0.103), (0.059, 0.0, 0.103)), ((-0.094, -0.212, -0.148), (0.094, -0.019, 0.150))],
         'modelled from scratch: square wall lantern with one opaque seeded satin skin with the bulb and socket shown as a soft darker shape; old black paint chipped and rusted; switched off',
         dict(size='as the replaced item (not found, chosen)', glass='opaque, seeded, roughness 0.40 to 0.55, metalness 0'),
         dict(hangs_off_level_deg=1.3), 'lamps.py', A, extra=dict(bulb=[0.0, -0.002, 0.118]), scans=['rust']),
])
S['opal'] = Surf('paint', 0.6, srgb8(180, 174, 152), contrast=0.12, rough=0.64, bump=0.1)

run('porch_light_b_fittings', [
    spec('porch_light_b', make_drum_lamp, paint_drum, [((-0.046, -0.02, -0.115), (0.046, 0.0, 0.115)), ((-0.077, -0.166, -0.142), (0.077, -0.02, 0.142))],
         'modelled from scratch: drum wall lamp, closed opaque opal cylinder with the bulb shown as a soft darker shape, two bands, thumb screws; old black paint chipped and rusted; switched off',
         dict(size='as the replaced item (not found, chosen)', glass='opaque opal satin, roughness 0.40 to 0.55, metalness 0'),
         dict(lean_mm_per_m=12), 'lamps.py', A, extra=dict(bulb=[0.0, 0.0, 0.088]), scans=['rust']),
])

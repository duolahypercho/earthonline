"""One metre of parapet top, two kinds: the wall's stucco carried over, and a thin galvanised cap.
blender -b ... --python coping.py"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import *

ST, SM = 'cap:stone', 'sheetzinc:metal'
ZC = 0.05
# stucco: a trowelled round-over, the two faces dropping 100 mm over the wall (open underneath)
PROF_S = [(-0.118, -0.0), (-0.1225, 0.004), (-0.124, 0.03), (-0.124, 0.062), (-0.119, 0.080), (-0.105, 0.092), (-0.082, 0.098), (-0.04, 0.103),
          (0.0, 0.105), (0.04, 0.102), (0.080, 0.095), (0.104, 0.087), (0.118, 0.075), (0.123, 0.058), (0.123, 0.03), (0.122, 0.004), (0.118, 0.0)]
# sheet metal, outer skin then back along the inner skin: hemmed drip edges kicked out, a top that falls to the back
OUT_M = [(-0.133, 0.001), (-0.137, -0.002), (-0.139, 0.002), (-0.128, 0.014), (-0.127, 0.070), (-0.124, 0.0745), (0.0, 0.068), (0.124, 0.0615),
         (0.127, 0.057), (0.128, 0.014), (0.139, 0.002), (0.137, -0.002), (0.133, 0.001)]
IN_M = [(y * 0.978, z - 0.0018 if 0.03 < z else z + 0.0015) for y, z in reversed(OUT_M)]
PROF_M = OUT_M + IN_M


def xs_for(m, lod_n):
    return np.concatenate([[-0.5, -0.4965, -0.492], np.linspace(-0.47, 0.47, lod_n), [0.492, 0.4965, 0.5]])


def run_along(m, name, prof, xs, mat, smooth, scale=None, collide=True, dz=0.0):
    sec = [(y, z - ZC) for y, z in prof]
    return m.sweep(name, np.stack([xs, xs * 0, xs * 0 + ZC + dz], -1), sec, mat, smooth=smooth, scale=scale, caps=False, collide=collide)


def lumps(P):
    """hand floated: uneven, periodic in x over 1 m."""
    Q = np.array(P, float)
    x, y, z = Q[..., 0], Q[..., 1], Q[..., 2]
    t = 2 * math.pi * x
    up = np.clip((z - 0.03) / 0.06, 0, 1)
    Q[..., 2] = z + up * (0.0034 * np.sin(t + 0.6 + 7 * y) + 0.0022 * np.sin(3 * t + 2.1 - 23 * y) + 0.0012 * np.sin(9 * t + 31 * y))
    face = np.clip((np.abs(y) - 0.08) / 0.04, 0, 1) * np.sign(y)
    Q[..., 1] = y + face * (0.003 * np.sin(2 * t + 0.4 + 25 * z) + 0.0016 * np.sin(5 * t + 3 + 60 * z))
    return Q


def waves(P):
    """thin metal: oil-canning and a lifted drip edge, periodic over 1 m."""
    Q = np.array(P, float)
    x, y, z = Q[..., 0], Q[..., 1], Q[..., 2]
    t = 2 * math.pi * x
    Q[..., 2] = z + 0.0017 * np.sin(3 * t + 11 * y) * np.clip(z / 0.05, 0, 1) + 0.0012 * np.sin(2 * t + 1.0) + 0.0022 * np.sin(4 * t + 40 * y) * np.clip((0.02 - z) / 0.02, 0, 1)
    Q[..., 1] = y + np.sign(y) * 0.0016 * np.sin(5 * t + 2.0 + 30 * z)
    return Q


def make_stucco(m):
    prof = PROF_S if m.lod == 0 else [p for i, p in enumerate(PROF_S) if i % 2 == 0]
    xs = xs_for(m, (60, 22, 8)[m.lod])
    scale = [0.972 if i in (0, len(xs) - 1) else 0.996 if i in (1, len(xs) - 2) else 1.0 for i in range(len(xs))]   # a tooled joint
    run_along(m, 'cap', prof, xs, ST, 55.0, scale=scale)
    m.warp(lumps)


def make_metal(m):
    prof = PROF_M if m.lod == 0 else [p for i, p in enumerate(PROF_M) if i not in (1, 11, 14, 24)]
    xs = xs_for(m, (44, 18, 8)[m.lod])
    run_along(m, 'cap', prof, xs, SM, 32.0)
    # the next length laps over this end: a second skin 55 mm long, with its seam and two screws
    lap = [(y * 1.010, z + 0.0012) for y, z in OUT_M[2:11]] + [(y * 0.996, z + 0.0001) for y, z in reversed(OUT_M[2:11])]
    run_along(m, 'lap', lap, np.linspace(-0.4995, -0.443, 4), SM, 32.0, collide=False)
    for y in (-0.07, 0.072):
        dome(m, 'screw', (-0.465, y, 0.0742 - (y + 0.124) * 0.052), 0.0062, SM, axis=(0, 0, 1), detail=1, segs=8)
    m.warp(waves)


def periodic(c):
    """noise read round a circle, so nothing shows a seam after one metre."""
    x, y, z = xyz(c)
    t = 2 * math.pi * x
    Q = np.stack([np.cos(t) / (2 * math.pi), np.sin(t) / (2 * math.pi) + y * 0.9, z * 1.4 - y * 0.6], -1).astype(np.float32)
    return lambda scale, seed, st=(1, 1, 1): lib.fbm(Q, scale, seed, 3, st)


def paint_stucco(c):
    x, y, z = xyz(c)
    n = periodic(c)
    c.alb *= (1 + (n(0.11, 4) - 0.5) * 0.07)[..., None].astype(np.float32)
    up = sstep(0.35, 0.95, c.N[..., 2])
    c.mix(up * sstep(0.34, 0.70, n(0.07, 5)) * 0.55, srgb8(118, 110, 96), rough=0.88)          # dirt lying on the top
    c.mix(up * sstep(0.62, 0.74, n(0.012, 6)) * 0.4, srgb8(96, 90, 78))
    crack = np.zeros_like(x)
    for k, (cx, lean, lo) in enumerate(((-0.27, 0.22, -1.0), (0.085, -0.13, 0.04), (0.31, 0.06, -1.0))):     # hairline cracks across the cap
        line = cx + lean * y + (c.noise(0.022, 60 + k) - 0.5) * 0.020 + (c.noise(0.004, 63 + k) - 0.5) * 0.004
        crack = np.maximum(crack, (1 - sstep(0.0004, 0.0012, np.abs(x - line))) * (y > lo) * sstep(0.30, 0.45, c.noise(0.05, 66 + k)))
    c.mix(crack * 0.65, srgb8(96, 90, 80))
    c.h -= (crack * 0.0006).astype(np.float32)
    # runs down the faces: heavy under the joint at both ends, light elsewhere
    joint = np.maximum(1 - sstep(0.012, 0.09, x + 0.5), 1 - sstep(0.012, 0.075, 0.5 - x))
    run = sstep(0.42, 0.68, n(0.02, 8, (1, 1, 0.08))) * (1 - up)
    c.mix(run * (0.22 + 0.55 * joint) * (0.35 + 0.65 * sstep(0.0, 0.07, z)), DIRT, rough=0.8)
    c.mix((1 - sstep(0.001, 0.012, 0.5 - np.abs(x))) * 0.6, DIRT * 0.8)


def paint_metal(c):
    x, y, z = xyz(c)
    n = periodic(c)
    c.alb *= (1 + (n(0.13, 4) - 0.5) * 0.16)[..., None].astype(np.float32)
    up = sstep(0.4, 0.95, c.N[..., 2])
    c.mix(sstep(0.48, 0.72, n(0.06, 5)) * 0.45, srgb8(172, 174, 170), rough=0.62, metal=0.4)      # white oxide
    c.mix(up * sstep(0.40, 0.72, n(0.08, 6)) * 0.5, srgb8(112, 104, 90), rough=0.8, metal=0.15)   # dirt
    lapline = np.exp(-((x + 0.440) / 0.006) ** 2)
    c.mix(lapline * 0.7, DIRT * 0.8, rough=0.75, metal=0.1)
    c.mix((1 - up) * sstep(0.50, 0.72, n(0.018, 8, (1, 1, 0.1))) * (0.2 + 0.4 * np.exp(-((x + 0.44) / 0.04) ** 2)), DIRT, rough=0.7, metal=0.2)
    edge = (1 - sstep(0.004, 0.016, z))
    rustbloom(c, edge * sstep(0.62, 0.74, n(0.05, 11)) + c.near((-0.465, 0.07, 0.066), 0.014, 0.5, 12), size=0.006)
    if c.of('screw'):
        c.mix(np.full(x.shape, 0.4), DIRT, rough=0.6, metal=0.3)


common = dict(length='1.000 m, repeats end to end')
run('coping_stucco', [spec('coping_stucco', make_stucco, paint_stucco, [((-0.5, -0.124, 0.0), (0.5, 0.124, 0.108))],
    'modelled from scratch: one metre of stucco carried over a parapet, hand floated, hairline cracks, dirt on top, a tooled joint with runs below it',
    dict(common, section='0.247 wide, faces drop 0.10 m, open underneath: standard size not found, chosen'),
    dict(top_mm=[3.4, 2.2, 1.2], faces_mm=[3.0, 1.6]), 'coping.py',
    'bottom centre: z = 0 at the foot of the two faces, the wall top sits about 0.09 m above', extra=dict(repeat_m=1.0, wall_width_under_m=0.23, tint='neutral pale; multiply by the house paint'), scans=['rust'])])
run('coping_metal', [spec('coping_metal', make_metal, paint_metal, [((-0.5, -0.139, 0.0), (0.5, 0.139, 0.077))],
    'modelled from scratch: one metre of thin galvanised parapet cap, hemmed drip edges, lapped joint with two screws, slightly wavy',
    dict(common, section='0.278 wide x 0.076 high, 1.8 mm shown thickness: manufacturer profile not found, chosen', lap='55 mm: not found, chosen'),
    dict(wave_mm=[1.7, 1.2], drip_edge_mm=2.2), 'coping.py',
    'bottom centre: z = 0 at the drip edges, the wall top sits about 0.066 m above', extra=dict(repeat_m=1.0, wall_width_under_m=0.245), scans=['rust'])])

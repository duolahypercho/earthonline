"""Wrought iron: 1 m level rail, stair rail, end post (one texture set). blender -b ... --python rails.py"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import *

M = 'iron:painted-metal'
HR = 0.900                       # top of the flat hand rail above the walking / nosing line
RISER, TREAD = 0.187, 0.262      # inside the given 178-196 and 254-270 mm
SLOPE = RISER / TREAD
RUN = 4 * TREAD


def panel(m, run, slope, n, seed):
    """balusters and rails over x in [-run/2, run/2]; the walking line is z = slope * (x + run/2)."""
    rng = np.random.default_rng(seed)
    line = lambda x: slope * (x + run / 2)
    a, b = -run / 2, run / 2
    cos = 1 / math.hypot(1, slope)
    m.bar('handrail', [(a, 0, line(a) + HR - 0.007), (b, 0, line(b) + HR - 0.007)], 0.046, 0.013, M, r=0.0045, n=3, steps=12,
          bend=0.0035, bend_dir=(0, 0.6, -0.8))
    m.bar('toprail', [(a, 0, line(a) + HR - 0.075), (b, 0, line(b) + HR - 0.075)], 0.012, 0.026, M, r=0.002, steps=10, bend=0.0018, bend_dir=(0, 1, -0.5))
    m.bar('botrail', [(a, 0, line(a) + 0.105), (b, 0, line(b) + 0.105)], 0.014, 0.026, M, r=0.002, steps=10, bend=0.0025, bend_dir=(0, -1, -0.4))
    step = run / n
    for i in range(n):
        x = a + step * (i + 0.5)
        z0, z1 = line(x) + 0.100, line(x) + HR - 0.070
        j = rng.uniform(-0.0018, 0.0018)
        bow = rng.uniform(-0.0032, 0.0032)
        if i == 6:
            bow = 0.011
        if i % 2:
            mid = (z0 + z1) / 2
            m.bar(f'bal{i}', [(x, 0, z0), (x + j, 0, mid - 0.12)], 0.0125, 0.0125, M, r=0.0022, n=1, steps=2, caps=False, collide=False)
            m.bar(f'twist{i}', [(x + j, 0, mid - 0.12), (x - j, 0, mid + 0.12)], 0.0125, 0.0125, M, r=0.0022, n=1, steps=14, twist=8.0, collide=False, detail=0)
            m.bar(f'balb{i}', [(x - j, 0, mid + 0.12), (x, 0, z1)], 0.0125, 0.0125, M, r=0.0022, n=1, steps=2, caps=False, collide=False)
        else:
            m.bar(f'bal{i}', [(x + j, 0, z0), (x - j, 0, z1)], 0.0125, 0.0125, M, r=0.0022, n=1, steps=8, bend=bow, bend_dir=(1, 0.4, 0), caps=False, collide=False)
        # a small collar round each plain bar
        if i % 2 == 0:
            m.box('collar', (x - 0.010, -0.010, z1 - 0.030), (x + 0.010, 0.010, z1 - 0.008), M, bevel=0.002, detail=2, collide=False)
        # the short upright between top rail and hand rail
        if i % 3 == 1:
            m.bar('lug', [(x, 0, line(x) + HR - 0.064), (x, 0, line(x) + HR - 0.012)], 0.012, 0.012, M, r=0.002, n=1, caps=False, collide=False, detail=1)
    for x in (-run / 2 + 0.03, run / 2 - 0.03):
        m.bar('lugend', [(x, 0, line(x) + HR - 0.064), (x, 0, line(x) + HR - 0.012)], 0.012, 0.012, M, r=0.002, n=1, caps=False, collide=False, detail=1)


def foot(m, x, top, floor):
    m.bar('foot', [(x, 0, floor + 0.006), (x, 0, top)], 0.016, 0.016, M, r=0.003, collide=False)
    m.box('footplate', (x - 0.032, -0.026, floor), (x + 0.032, 0.026, floor + 0.007), M, bevel=0.0018)
    for dx in (-0.021, 0.021):
        dome(m, 'footbolt', (x + dx, 0, floor + 0.007), 0.0065, M, axis=(0, 0, 1), detail=1, segs=6)


def make_level(m):
    panel(m, 1.0, 0.0, 9, 3)
    foot(m, 0.0, 0.100, 0.0)


def make_slope(m):
    panel(m, RUN, SLOPE, 9, 4)
    x = -RUN / 2 + 2 * TREAD + 0.02
    foot(m, x, SLOPE * (x + RUN / 2) + 0.100, SLOPE * 2 * TREAD - 0.0)


def make_post(m):
    m.bar('post', [(0, 0, 0.006), (0.004, -0.002, 0.945)], 0.034, 0.034, M, r=0.0045, n=3, steps=10, bend=0.002, bend_dir=(1, 0, 0))
    m.box('base', (-0.047, -0.047, 0.0), (0.047, 0.047, 0.009), M, bevel=0.002)
    for dx in (-0.033, 0.033):
        for dy in (-0.033, 0.033):
            dome(m, 'bolt', (dx, dy, 0.009), 0.0085, M, axis=(0, 0, 1), detail=1, segs=6)
    m.tube('weldbead', [(0.0185 * math.cos(t), 0.0185 * math.sin(t), 0.012) for t in np.linspace(0, 2 * math.pi, 17)], 0.004, M, segs=6, detail=1, collide=False, caps=False)
    m.lathe('neck', (0.004, -0.002, 0.945), (0, 0, 1), [(0.017, -0.004), (0.026, 0.006), (0.024, 0.014), (0.014, 0.020), (0.012, 0.030)], M, segs=18, collide=False)
    m.lathe('ball', (0.004, -0.002, 0.973), (0, 0, 1), [(0.012, 0.0), (0.028, 0.012), (0.034, 0.030), (0.028, 0.048), (0.012, 0.059), (0.0, 0.061)], M, segs=20)


def painter(slope, run, post=False):
    def paint(c):
        x, y, z = xyz(c)
        floor = 0.0 * x if post else slope * (x + run / 2)
        if c.of('footplate', 'footbolt', 'foot') and slope:
            floor = np.full_like(x, slope * 2 * TREAD)
        h = z - floor
        fade(c, 0.18, 0.2)
        brushed_coat(c, 1.2)
        sunchalk(c, 1.0)
        if c.of('bal4'):
            c.alb[:] = srgb8(24, 32, 30)
            c.rough[:] = 0.22
        c.h += ((c.noise(0.0035, 6, 2, (3, 3, 0.3)) - 0.5) * 0.00014).astype(np.float32)
        c.h += (sstep(0.60, 0.64, c.noise(0.006, 7, 3, (1.3, 1.3, 0.5))) * 0.0002).astype(np.float32)
        c.h += (sstep(0.56, 0.57, c.noise(0.012, 8, 3)) * 0.0002).astype(np.float32)          # old flakes painted over
        dust(c, 0.45)
        grime(c, 0.6, 0.12, floor=floor)
        if post:
            hand = c.near((0.004, 0, 1.005), 0.06, 0.6, 9)
        else:
            hand = sstep(HR - 0.022, HR - 0.004, h) * (0.55 + 0.45 * sstep(0.3, 0.7, c.noise(0.16, 10)))
        # hands: smooth, a little greasy, worn through on the edges
        c.mix(hand * 0.30, srgb8(78, 70, 60), rough=0.20)
        chips(c, hand * sstep(0.45, 0.7, c.noise(0.07, 11)), old=BARE, size=0.005, deep=False)
        if c.of('handrail'):    # years of palms: the top of the flat rail is through to brown steel, bright at the edges
            top = sstep(0.55, 0.95, c.N[..., 2]) * sstep(0.30, 0.52, c.noise(0.09, 15, 3, (1, 3, 3)))
            c.mix(top, srgb8(104, 82, 66), rough=0.34, metal=0.75)
            c.mix(top * sstep(0.46, 0.66, c.noise(0.035, 16, 3, (1, 3, 3))), srgb8(150, 140, 128), rough=0.24, metal=1.0)
        feet = 1 - sstep(0.015, 0.15, h)
        chips(c, feet, old=srgb8(108, 84, 64), size=0.007, seed=25)
        rustbloom(c, (1 - sstep(0.0, 0.075 + 0.08 * c.noise(0.05, 12), h)) * (0.45 + 0.55 * sstep(0.3, 0.6, c.noise(0.04, 13))), size=0.009)
        # water sits where the uprights meet the bottom rail
        if not post:
            rustbloom(c, np.exp(-((h - 0.122) / 0.012) ** 2) * sstep(0.52, 0.70, c.noise(0.055, 14)), size=0.006, seed=64)
    return paint


ang = math.degrees(math.atan(SLOPE))
common = dict(height='hand rail top 0.90 m above the walking or nosing line (0.864-0.965 m, refs/REFS.md [B])',
              spacing='clear opening under 0.102 m (refs/REFS.md [B])', sections='hand rail 46 x 13 mm, bars 12.5 mm: not found')


def cbox(run_, slope):
    out = []
    for i in range(4):
        a = -run_ / 2 + run_ * i / 4
        b = a + run_ / 4
        out.append(((a, -0.025, slope * (a + run_ / 2)), (b, 0.025, slope * (b + run_ / 2) + HR)))
    return out


run('wrought_iron', [
    spec('rail_level', make_level, painter(0.0, 1.0), [((-0.5, -0.025, 0.0), (0.5, 0.025, HR))],
         'modelled from scratch: wrought iron, flat hand rail, alternate twisted bars, one foot; black paint, chipped, rust at the feet',
         dict(common, length='1.000 m, repeats end to end'), dict(hand_rail_mm=3.5, rails_mm=[1.8, 2.5], bar_bow_mm_max=3.2),
         'rails.py', 'floor centre: walking surface under the middle of the piece', scans=['rust']),
    spec('rail_slope', make_slope, painter(SLOPE, RUN), cbox(RUN, SLOPE),
         'modelled from scratch: the same rail pitched for a stair, four treads long, one foot on the second nosing',
         dict(common, pitch=f'riser {RISER} m, tread {TREAD} m (given range), {ang:.1f} degrees', length=f'{RUN:.3f} m run, {RISER * 4:.3f} m rise; repeat by that step'),
         dict(hand_rail_mm=3.5, rails_mm=[1.8, 2.5], bar_bow_mm_max=3.2),
         'rails.py', 'x, z centre of the run, at the height of the nosing line at its low end (+X goes up)',
         extra=dict(riser_m=RISER, tread_m=TREAD, rise_per_piece_m=round(RISER * 4, 4), run_per_piece_m=round(RUN, 4)), scans=['rust']),
    spec('rail_post', make_post, painter(0.0, 1.0, post=True), [((-0.047, -0.047, 0.0), (0.047, 0.047, 1.035))],
         'modelled from scratch: square post, bolted base plate, weld bead, ball cap',
         dict(common, post='34 mm square, 1.03 m to the top of the ball: not found'), dict(lean_mm=4.5, bow_mm=2),
         'rails.py', 'floor centre of the base plate', scans=['rust']),
])

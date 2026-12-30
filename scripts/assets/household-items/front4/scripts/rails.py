"""Welded iron stair rail, level rail, end post (one texture set). Pipe hand rail 42.2 mm, 15.8 mm square balusters,
24 mm square posts with foot plates. The game cuts each piece at its ends, so rails run past with upright cuts.
blender -b ... --python rails.py"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import *

M = 'iron:painted-metal'
HR = 0.900
RISER, TREAD = 0.187, 0.262
SLOPE = RISER / TREAD                 # 0.713740458
RUN = 4 * TREAD                       # 1.048
R = 0.0422 / 2                        # 1 1/4 in pipe, 42.2 mm outside


def stick(m, name, x0, x1, zc, sec, k, period, mat=M, stations=14, wob=0.0, sag=0.0):
    """a rail whose sections stand upright (x = const), so two pieces meet face to face. k: 1 / cos(pitch)."""
    s = m._solid(name, mat, 'body', 0)
    rings = []
    for x in np.linspace(x0, x1, stations if m.lod < 2 else 3):
        ph = 2 * math.pi * x / period
        g = 1 + wob * (math.sin(2 * ph + 1.3) + 0.6 * math.sin(5 * ph))
        dz = -sag * (1 + math.cos(ph)) / 2
        rings.append([V(x, a * g, zc(x) + b * g * k + dz) for a, b in sec])
    m._grid(s, 'side', rings, smooth=50.0)
    return m._done(s)


def panel(m, x0, x1, slope, P, n, seed, post_i, floor):
    rng = np.random.default_rng(seed)
    k = math.hypot(1, slope)
    line = lambda x: slope * (x + P / 2)
    a = -P / 2
    sides = (18, 14, 10)[m.lod]
    pipe = [(R * math.cos(2 * math.pi * i / sides), R * math.sin(2 * math.pi * i / sides)) for i in range(sides)]
    top = lambda x: line(x) + HR - R * k
    stick(m, 'handrail', x0, x1, top, pipe, k, P, wob=0.012)
    flat = [(p[0], p[1]) for p in m.rrect(0, 0, 0.030, 0.010, 0.003, 0, 2)]
    bot = lambda x: line(x) + 0.105
    stick(m, 'botrail', x0, x1, bot, flat, k, P, stations=9, sag=0.0015)
    step = P / n
    for i in range(n):
        x = a + step * (i + 0.5)
        j = rng.uniform(-0.0022, 0.0022)
        bow = rng.uniform(-0.0016, 0.0016)          # a marked bend would show again in every piece
        z1 = line(x) + HR - R * k - 0.006
        is_post = i == post_i
        w = 0.024 if is_post else 0.0158
        z0 = floor + 0.006 if is_post else line(x) + 0.105
        xa, xb = (x, x) if is_post else (x + j, x - j)
        m.bar('post' if is_post else f'bal{i}', [(xa, 0, z0), (xb, 0, z1)], w, w, M, r=0.0026 if is_post else 0.0018, n=1,
              steps=1 if is_post or m.lod == 2 else 5, bend=0.0 if is_post else bow, bend_dir=(1, 0.35, 0), caps=False, collide=False)
        # weld fillets where a bar meets the rails, never two alike
        for z, up, px in ((line(x) + HR - 2 * R * k + 0.004, -1, xb), (line(x) + 0.105 + 0.004 * k, 1, xa)):
            g = rng.uniform(0.85, 1.25) * (w / 0.0158)
            m.lathe('weld', (px, 0, z), (0, 0, up), [(0.0118 * g, -0.004), (0.0108 * g, 0.001), (0.0080 * g, 0.007)], M, segs=9, detail=1, collide=False, smooth=60.0)
        if is_post:
            m.box('footplate', (x - 0.036, -0.026, floor), (x + 0.036, 0.026, floor + 0.007), M, bevel=0.002)
            m.lathe('footweld', (x, 0, floor + 0.007), (0, 0, 1), [(0.019, 0), (0.016, 0.004), (0.012, 0.012)], M, segs=10, detail=1, collide=False)
            for dx in (-0.025, 0.025):
                dome(m, 'footbolt', (x + dx, 0, floor + 0.007), 0.0068, M, axis=(0, 0, 1), detail=1, segs=6)


def make_level(m):
    panel(m, -0.5, 0.5, 0.0, 1.0, 9, 3, 4, 0.0)


def make_slope(m):
    # the game keeps x in [-0.524, 0.524]: run 7 mm past it so the cut is clean
    panel(m, -0.5311, 0.5311, SLOPE, RUN, 10, 4, 5, SLOPE * 2 * TREAD)


def make_post(m):
    m.bar('post', [(0, 0, 0.006), (0.004, -0.002, 0.945)], 0.0445, 0.0445, M, r=0.005, n=3, steps=10, bend=0.002, bend_dir=(1, 0, 0))
    m.box('base', (-0.047, -0.047, 0.0), (0.047, 0.047, 0.009), M, bevel=0.0022)
    for dx in (-0.034, 0.034):
        for dy in (-0.034, 0.034):
            dome(m, 'bolt', (dx, dy, 0.009), 0.0085, M, axis=(0, 0, 1), detail=1, segs=6)
    m.tube('weldbead', [(0.0245 * math.cos(t), 0.0245 * math.sin(t), 0.012) for t in np.linspace(0, 2 * math.pi, 17)], 0.0042, M, segs=6, detail=1, collide=False, caps=False)
    m.lathe('neck', (0.004, -0.002, 0.945), (0, 0, 1), [(0.0245, -0.003), (0.027, 0.004), (0.020, 0.012), (0.013, 0.018), (0.012, 0.030)], M, segs=18, collide=False)
    m.lathe('ball', (0.004, -0.002, 0.973), (0, 0, 1), [(0.012, 0.0), (0.028, 0.012), (0.034, 0.030), (0.028, 0.048), (0.012, 0.059), (0.0, 0.061)], M, segs=20)


def painter(slope, P, post=False, foot=0.0):
    def paint(c):
        x, y, z = xyz(c)
        floor = np.zeros_like(x) if post else np.full_like(x, foot)
        lineh = z if post else z - slope * (x + P / 2)
        h_floor = z - floor
        up = c.N[..., 2].copy()
        name = c.name
        upright = c.of('bal', 'post', 'weld', 'foot', 'base', 'bolt', 'neck', 'ball')
        if not post:        # noise taken on a ring of one period: a piece meets the next with the same paint
            rad, ang = P / (2 * math.pi), 2 * math.pi * x / P
            c.P = np.stack([(rad + y) * np.cos(ang), (rad + y) * np.sin(ang), lineh], -1).astype(np.float32)
        fade(c, 0.20, 0.13)
        c.rough += ((c.noise(0.045, 77, 3, (1, 1, 0.3)) - 0.56) * 0.5).astype(np.float32)
        # coat on coat: soft lumps, brush ridges, old flakes painted over
        c.h += ((c.noise(0.014, 6, 3) - 0.5) * 0.00045).astype(np.float32)
        c.h += (sstep(0.59, 0.63, c.noise(0.007, 7, 3)) * 0.00025).astype(np.float32)
        c.h += (sstep(0.555, 0.57, c.noise(0.016, 8, 3)) * 0.00022).astype(np.float32)
        brushed_coat(c, 0.8)
        if upright:                                   # runs that set as they fell
            run = sstep(0.58, 0.68, c.noise(0.0075, 93, 2, (1, 1, 0.06)))
            c.h += (run * 0.0008).astype(np.float32)
            c.mix(run * 0.55, srgb8(18, 18, 20), rough=0.18)
        dust(c, 0.5)
        if post:
            hand = c.near((0.004, 0, 1.005), 0.07, 0.6, 9)
        else:
            hand = sstep(HR - 0.050, HR - 0.020, lineh) * (0.4 + 0.6 * sstep(0.35, 0.65, c.noise(0.13, 10)))
        c.mix(hand * 0.32, srgb8(74, 66, 56), rough=0.22)
        topface = sstep(0.45, 0.9, up) * hand
        # hands: the paint is through to brown steel along the crown, bright in the middle of the worst places
        worn = topface * sstep(0.44, 0.60, c.noise(0.055, 15, 3))
        c.mix(worn * 0.9, srgb8(98, 74, 58), rough=0.36, metal=0.6)
        c.mix(worn * sstep(0.56, 0.68, c.noise(0.022, 16, 3)), srgb8(146, 134, 120), rough=0.28, metal=1.0)
        chips(c, hand * sstep(0.45, 0.68, c.noise(0.06, 11)), old=srgb8(116, 80, 54), size=0.0055)
        # knocks anywhere
        chips(c, sstep(0.60, 0.72, c.noise(0.09, 17)), old=srgb8(96, 92, 84), size=0.004, seed=19, deep=False)
        water = 1 - sstep(0.012, 0.13, h_floor)
        chips(c, water, old=srgb8(112, 80, 56), size=0.007, seed=25)
        rustbloom(c, (1 - sstep(0.0, 0.06 + 0.09 * c.noise(0.05, 12), h_floor)) * (0.55 + 0.45 * sstep(0.3, 0.6, c.noise(0.04, 13))), size=0.009)
        c.mix((1 - sstep(0.0, 0.05, h_floor)) * 0.45, DIRT, rough=0.82)
        if not post:                                  # water stands at the welds of the bottom rail
            joint = np.exp(-((lineh - 0.114) / 0.011) ** 2)
            rustbloom(c, joint * 0.7 * sstep(0.52, 0.70, c.noise(0.05, 14)), size=0.005, seed=64)
            rustbloom(c, sstep(0.3, 0.9, -up) * sstep(0.60, 0.74, c.noise(0.06, 18)) * 0.8, size=0.006, seed=65)
    return paint


common = dict(height='hand rail top 0.90 m above the walking or nosing line (CBC 1014.2: 34 to 38 in)',
              grip='42.2 mm round (1 1/4 in pipe); a circular grip must be 1 1/4 to 2 in, 32 to 51 mm (CBC 1014.3.1, CRC R311.7.8.3)',
              spacing='clear opening under 0.102 m', sections='balusters 15.8 mm (5/8 in) square, posts 24 mm square: chosen')


def cbox(run_, slope):
    out = []
    for i in range(4):
        a = -run_ / 2 + run_ * i / 4
        b = a + run_ / 4
        out.append(((a, -0.026, slope * (a + run_ / 2)), (b, 0.026, slope * (b + run_ / 2) + HR)))
    return out


S['iron'] = Surf('steel', 2.5, srgb8(27, 27, 28), contrast=0.10, rough=0.33, bump=0.7)

run('wrought_iron', [
    spec('rail_level', make_level, painter(0.0, 1.0), [((-0.5, -0.026, 0.0), (0.5, 0.026, HR))],
         'modelled from scratch: welded iron rail, 42 mm pipe hand rail, square balusters, one post with foot plate; thick black paint, runs, chips, rust',
         dict(common, length='1.000 m, repeats end to end'), dict(bar_bow_mm_max=1.6, rail_wobble_pct=2), 'rails.py',
         'floor centre: walking surface under the middle of the piece', scans=['rust']),
    spec('rail_slope', make_slope, painter(SLOPE, RUN, foot=SLOPE * 2 * TREAD), cbox(RUN, SLOPE),
         'modelled from scratch: the same rail pitched for a stair; repeats every 1.048 m, post on the second tread',
         dict(common, pitch=f'riser {RISER} m, tread {TREAD} m', length='slice x -0.524..0.524 repeats; model runs 7 mm past each end'),
         dict(bar_bow_mm_max=1.6, rail_wobble_pct=2), 'rails.py', 'x, z centre of the run, at the height of the nosing line at its low end (+X goes up)',
         extra=dict(riser_m=RISER, tread_m=TREAD, rise_per_piece_m=round(RISER * 4, 4), run_per_piece_m=round(RUN, 4)), scans=['rust']),
    spec('rail_post', make_post, painter(0.0, 1.0, post=True), [((-0.047, -0.047, 0.0), (0.047, 0.047, 1.035))],
         'modelled from scratch: 44 mm square newel post, bolted base plate, weld bead, ball cap',
         dict(common, post='44.5 mm square, 1.03 m to the top of the ball: chosen'), dict(lean_mm=4.5, bow_mm=2), 'rails.py',
         'floor centre of the base plate', scans=['rust']),
])

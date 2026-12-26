"""Five unlike frames on one wall, none level. bl.sh frames_wall_mixed.py"""
import math, os, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit, lib
from kit import Thing, Print, Scan, lin, V, export, roty
from lib import sstep, fbm, vnoise
from common import *

T = Thing('frames_wall_mixed', wall=True)

def moulding(name, ring, profile, painter, surf, closed, smooth=35.0):
    """ring(inset) -> outline points (x, z), counter-clockwise seen from the front; profile = [(inset, proud)] outer to inner."""
    made = []
    rings = [[(x, -p, z) for x, z in ring(s)] for s, p in profile]
    G = np.array(rings)
    if closed:
        parts = [(name, G, True)]
    else:
        parts = [(f'{name}{k}', G[:, [k, (k + 1) % 4]], False) for k in range(4)]
    for nm, g, wrap in parts:
        s = T._solid(nm, surf, 'body', 0)
        T._grid(s, 'side', g, flip=False, wrap=wrap, smooth=smooth)
        made.append(T.paint(T._done(s), painter))
    return made

def rect_ring(w, h):
    return lambda s: [(-w / 2 + s, -h / 2 + s), (w / 2 - s, -h / 2 + s), (w / 2 - s, h / 2 - s), (-w / 2 + s, h / 2 - s)]

def oval_ring(a, b, n=40):
    return lambda s: [((a - s) * math.cos(2 * math.pi * k / n), (b - s) * math.sin(2 * math.pi * k / n)) for k in range(n)]

def profile(width, depth, back):
    w, d = width, depth
    return [(0.0, 0.0005), (0.0, d * 0.78), (w * 0.10, d * 0.96), (w * 0.26, d), (w * 0.55, d * 0.72), (w * 0.72, d * 0.70), (w * 0.84, d * 0.84), (w * 0.94, d * 0.74), (w, back)]

def print_painter(pid, window, open_w, open_h, mat_w, mat_col, gray=0.0, sepia=False, fade=0.12, oval=None, seed=1):
    def f(c):
        x, z = c.local[..., 0], c.local[..., 2]
        c.alb[:] = mat_col * (1 + (fbm(c.local, 0.09, seed) - 0.5) * 0.09)[..., None]
        c.n2 *= 0.15
        pw, ph = open_w - 2 * mat_w, open_h - 2 * mat_w * 1.12
        if oval is None:
            inner = (np.abs(x) < pw / 2) & (np.abs(z - mat_w * 0.12) < ph / 2)
            edge = (np.abs(x) < pw / 2 + 0.0022) & (np.abs(z - mat_w * 0.12) < ph / 2 + 0.0022) & ~inner
        else:
            a, b = pw / 2, ph / 2
            r = np.sqrt((x / a) ** 2 + (z / b) ** 2)
            inner = r < 1; edge = (r >= 1) & (r < 1.03)
        if mat_w > 0:
            c.alb[edge] = lin((222, 216, 202))               # the cut bevel of the mount
        u, v = (x + pw / 2) / pw, (ph / 2 - (z - mat_w * 0.12)) / ph
        col = Print(pid).at(np.clip(u, 0, 1), np.clip(v, 0, 1), window, pw / ph, fade, gray)
        if sepia:
            L = (col @ kit.LUMA)[..., None]
            col = np.clip(L * np.array((1.16, 1.0, 0.76), np.float32) + 0.01, 0.04, 0.7)
        c.alb[inner] = col[inner]
        c.alb *= (1 - 0.10 * sstep(0.6, 0.85, fbm(c.local, 0.11, seed + 5)) * 0.6)[..., None]     # foxing and age
        c.mix((vnoise(c.local / 0.0035, seed + 2) > 0.94) * sstep(0.55, 0.8, fbm(c.local, 0.08, seed + 3)) * 0.35, lin((140, 100, 60)))
        c.rough[:] = 0.08 + sstep(0.55, 0.8, fbm(c.local, 0.06, seed + 9)) * 0.14                   # glazing, with wiped smears
    return f

def glass_rect(name, w, h, y, painter):
    s = T.planar(name, [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], 'paper', (0, -y, 0), (1, 0, 0), (0, 0, 1))
    return T.paint(s, painter)

def from_scan(item, w, h, depth, tint=1.0, rough_add=0.0):
    sc = Scan(item).fit((-w / 2, -depth, -h / 2), (w / 2, 0.0, h / 2))
    base = scanned(sc)
    def f(c):
        base(c, tint)
        c.rough[:] = np.clip(c.rough + rough_add, 0.3, 0.95)
        rub = (1 - sstep(0.0, 0.02, np.abs(np.abs(c.local[..., 0]) - w / 2) + np.abs(np.abs(c.local[..., 2]) - h / 2))) * sstep(0.4, 0.7, fbm(c.local, 0.008, 3))
        c.mix(rub * 0.45, lin((130, 112, 88)), 0.7)
        c.dust(0.7)
    return f

def hang(name, x, z, tilt, build):
    with T.group(name) as g:
        build()
        T.move(g.solids, R=roty(tilt), T=(x, 0, z))

# 1. wide white, scanned paint
def f1():
    w, h, d, mw = 0.455, 0.318, 0.026, 0.042
    moulding('white', rect_ring(w, h), profile(mw, d, 0.008), from_scan('picture_frame_white_wide', w, h, d, 0.92), 'card', False)
    glass_rect('p1', w - 2 * mw + 0.001, h - 2 * mw + 0.001, 0.008, print_painter('alps_field', (0.385, 0.33, 0.25), w - 2 * mw, h - 2 * mw, 0.024, lin((204, 198, 182)), fade=0.04, seed=3))
hang('white', -0.375, 0.215, 0.9, f1)

# 2. oval, scanned dark wood
def f2():
    a, b, d, mw = 0.138, 0.180, 0.028, 0.046
    moulding('oval', oval_ring(a, b), profile(mw, d, 0.008), from_scan('picture_frame_oval', 2 * a, 2 * b, d), 'wood', True, 60.0)
    pts = oval_ring(a - mw + 0.0008, b - mw + 0.0008)(0.0)
    s = T.planar('p2', pts, 'paper', (0, -0.008, 0), (1, 0, 0), (0, 0, 1))
    T.paint(s, print_painter('lake_pier', (0.56, 0.31, 0.11), 2 * (a - mw), 2 * (b - mw), 0.0, lin((190, 180, 160)), sepia=True, fade=0.18, oval=True, seed=7))
hang('oval', 0.025, 0.190, -0.6, f2)

# 3. tall, thin black, wide mount
def f3():
    w, h, d, mw = 0.305, 0.425, 0.017, 0.014
    paint_black = from_scan('picture_frame_tall_poster', w, h, d, 0.45)
    moulding('black', rect_ring(w, h), [(0.0, 0.0005), (0.0, d * 0.93), (0.0012, d), (mw - 0.002, d), (mw - 0.0008, d * 0.9), (mw, 0.0065)], paint_black, 'plastic_s', False, 50.0)
    glass_rect('p3', w - 2 * mw + 0.001, h - 2 * mw + 0.001, 0.0065, print_painter('meadow_2', (0.735, 0.285, 0.115), w - 2 * mw, h - 2 * mw, 0.048, lin((212, 208, 196)), fade=0.0, seed=11))
hang('black', 0.412, 0.060, 1.4, f3)

# 4. small gilt, rubbed to the red ground
def gilt(c):
    x, z = c.local[..., 0], c.local[..., 2]
    c.alb[:] = lin((160, 130, 78)) * (1 + (fbm(c.local, 0.05, 4) - 0.5) * 0.12)[..., None]
    c.rough[:] = 0.46 + (fbm(c.local, 0.04, 2) - 0.5) * 0.12
    c.metal[:] = 1.0
    c.mix(sstep(0.52, 0.85, fbm(c.local, 0.025, 9)) * 0.22, lin((96, 78, 52)), 0.6, 0.5)     # tarnish
    corner = np.hypot(np.abs(x) - 0.114, np.abs(z) - 0.138) / 0.016 + (fbm(c.local, 0.004, 41) - 0.5) * 1.6
    c.mix((1 - sstep(0.5, 1.1, corner)) * 0.7, lin((112, 66, 46)), 0.65, 0.0)                # red ground at the corners
    c.h += (np.sin((x + z) * 900) * 0.00005) * (np.abs(c.local[..., 1] + 0.017) < 0.004)
    c.dust(0.45)

def f4():
    w, h, d, mw = 0.228, 0.276, 0.024, 0.036
    moulding('gilt', rect_ring(w, h), profile(mw, d, 0.008), gilt, 'brass', False)
    glass_rect('p4', w - 2 * mw + 0.001, h - 2 * mw + 0.001, 0.008, print_painter('flower_road', (0.60, 0.33, 0.13), w - 2 * mw, h - 2 * mw, 0.0, lin((190, 180, 160)), fade=0.12, seed=13))
hang('gilt', -0.455, -0.178, -1.3, f4)

# 5. plain walnut, landscape
def walnut(c):
    x, z = c.local[..., 0], c.local[..., 2]
    grain = c.alb / np.maximum(c.alb.mean((0, 1)), 1e-3)                  # the scanned wood's own grain, quiet
    c.alb[:] = lin((66, 44, 30)) * np.clip(grain, 0.7, 1.35) ** 0.5
    c.alb *= (1 + (fbm(c.local, 0.08, 51) - 0.5) * 0.12)[..., None]
    c.rough[:] = 0.40 + (fbm(c.local, 0.04, 52) - 0.5) * 0.16
    ragged = (fbm(c.local, 0.004, 9) - 0.5) * 1.6
    for sx in (-1, 1):
        for sz, r in ((-1, 0.016), (1, 0.010)):
            d = np.hypot(x - sx * 0.194, z - sz * 0.142) / (r * (1.0 if sx < 0 else 0.7)) + ragged
            c.mix((1 - sstep(0.5, 1.1, d)) * 0.8, lin((124, 94, 66)), 0.62)  # rubbed corners
    for px, pz, r in ((0.062, -0.135, 0.0036), (-0.183, 0.035, 0.0030), (0.118, 0.131, 0.0022)):
        d = np.hypot((x - px) * 0.7, z - pz) / r + ragged * 0.4
        dent = 1 - sstep(0.4, 1.1, d)
        c.mix(dent * 0.55, lin((34, 22, 14)), 0.75)
        c.h -= dent * 0.0007
    c.dust(0.4)

def f5():
    w, h, d, mw = 0.388, 0.284, 0.021, 0.027
    moulding('walnut', rect_ring(w, h), [(0.0, 0.0005), (0.0, d * 0.9), (0.002, d), (mw * 0.7, d), (mw * 0.85, d * 0.7), (mw, 0.007)], walnut, 'wood', False, 40.0)
    glass_rect('p5', w - 2 * mw + 0.001, h - 2 * mw + 0.001, 0.007, print_painter('kloofendal_48d_partly_cloudy', (0.20, 0.27, 0.27), w - 2 * mw, h - 2 * mw, 0.034, lin((192, 182, 158)), fade=0.03, seed=17))
hang('walnut', -0.075, -0.160, 0.5, f5)

P = np.concatenate([np.array(s.tri).reshape(-1, 3) for s in T.solids])
lo, hi = P.min(0), P.max(0)
T.move(T.solids, T=(-(lo[0] + hi[0]) / 2, 0, -(lo[2] + hi[2]) / 2))
print('extent', hi - lo)

export(T, 'five frames hung on a wall',
       ['five frames modelled by script; three take their moulding colour and normals by projection from scanned frames, gilt and walnut painted by script; prints are CC0 panoramas cropped, faded or sepia-toned; glazing is roughness on the print; tilts +0.9, -0.6, +1.4, -1.3, +0.5 degrees'],
       ['refs/photos/f_living/c9885181.jpg (frames on a living room wall)', 'refs/photos/f_living/c19176245.jpg (small frames with mounts)'],
       dict(frames='0.23 to 0.46 m, sizes chosen; scanned frames resized from items/out', layout='1.25 x 0.85 m from the brief'),
       limit=6000, fonts=())

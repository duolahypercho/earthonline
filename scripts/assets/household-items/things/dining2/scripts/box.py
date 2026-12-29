"""cardboard_box_taped: a used shipping box of 4 mm corrugated board: front top flap standing a little open over the
flutes of its cut edge, the old tape slit along the seam and coming off one end, a crushed corner, a water mark.
Origin: floor at the centre of the body footprint. blender.sh box.py"""
import math, os, sys, json, hashlib
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import kit, lib
from kit import Thing, lin, V, export
from lib import sstep, fbm, vnoise

ITEM = 'cardboard_box_taped'
CC0 = os.path.expanduser('~') + '/Code/earth/earth-online/external/cc0/ambientcg/Cardboard004/x'
kit.SURFS['corr'] = kit.S(CC0, 0.45, lin((164, 128, 88)), 0.75, 0.80, 0.8, 0.9)
kit.SURFS['tape'] = kit.S('Plastic010', 0.2, lin((122, 78, 36)), 0.25, 0.24, 0.6, 0.25)

T = Thing(ITEM)
W, D, H = 0.505, 0.378, 0.311      # outer, at the top edge of the walls (before the sag and the flap)
C = 0.0045                          # the fold's round

def smooth(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a))); return t * t * (3 - 2 * t)

def Fv(P):
    """everything the box has been through, applied to every part alike. P: (..., 3)."""
    P = np.asarray(P, np.float64)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    u, w, h = x / W + 0.5, y / D + 0.5, z / H
    sm = lambda a, b, t: (lambda k: k * k * (3 - 2 * k))(np.clip((t - a) / (b - a), 0, 1))
    # walls belly out under the load, one panel more than the next
    bx = np.sin(np.pi * np.clip(u, 0, 1)) * np.sin(np.pi * np.clip(h, 0, 1))
    bz = np.sin(np.pi * np.clip(w, 0, 1)) * np.sin(np.pi * np.clip(h, 0, 1))
    ny = y + np.where(np.abs(y) > D / 2 - 0.012, 0.0042 * bx * np.sign(y), 0.0)
    nx = x + np.where(np.abs(x) > W / 2 - 0.012, 0.0034 * bz * np.sign(x), 0.0)
    nz = z + 0.0
    # the front right top corner took a knock: flat facets with sharp folds between
    dx, dy, dz = np.maximum(0, W / 2 - x), np.maximum(0, y + D / 2), np.maximum(0, H - z)
    a = np.maximum(0.0, 1 - (dx / 0.135 + dy / 0.105 + dz / 0.125))
    b = np.maximum(0.0, 1 - (dx / 0.055 + dy / 0.060 + dz / 0.230))
    nx = nx - 0.036 * a - 0.010 * b
    ny = ny + 0.030 * a + 0.014 * b
    nz = nz - 0.040 * a
    # a long crease running down the front from the crushed corner
    d = np.abs((x - 0.205) + (z - 0.20) * 0.55)
    cr = (y < -D / 2 + 0.012) & (z < 0.27) & (z > 0.04)
    ny = ny + np.where(cr, 0.0055 * np.maximum(0.0, 1 - d / 0.022) * sm(0.04, 0.12, z), 0.0)
    # the back left stands a touch lower, the box is not square
    nz = nz - 0.004 * sm(0.2, 1.0, h) * (1 - u) * w
    nx = nx + 0.0035 * h * (w - 0.5)
    return np.stack([nx, ny, np.maximum(0.0, nz)], -1)

def F(p):
    return Fv(p)

def unF(P):
    """where a point of the finished box was before the knocks, so wear follows the creases."""
    q = P.astype(np.float64).copy()
    for _ in range(5):
        q += (P - Fv(q)) * 0.85
    return q.astype(np.float32)

def steps(a, b, fine_from, coarse, fine):
    """positions from a to b, finer past fine_from (towards b)."""
    out = [a]
    while out[-1] < b - 1e-6:
        x = out[-1]; s = fine if x >= fine_from else coarse
        out.append(min(b, x + s))
    if len(out) > 2 and out[-1] - out[-2] < fine * 0.4: out.pop(-2)
    return out

# ---- walls: one ring after another, the folds rounded
def ring(z, inset, hw=W / 2, hd=D / 2):
    xs = steps(-hw + C, hw - C, hw - 0.15, 0.034, 0.0075)
    ys = [-v for v in steps(-hd + C, hd - C, hd - 0.12, 0.034, 0.0085)][::-1]      # fine towards the front
    hw_, hd_ = hw - inset, hd - inset
    k = lambda ang: (math.cos(math.radians(ang)) * C, math.sin(math.radians(ang)) * C)
    pts = []
    cl = lambda v, m: max(-m, min(m, v))
    pts += [(cl(x, hw_ - C), -hd_) for x in xs]
    pts += [(hw_ - C + k(-45)[0], -hd_ + C + k(-45)[1])]
    pts += [(hw_, cl(y, hd_ - C)) for y in ys]
    pts += [(hw_ - C + k(45)[0], hd_ - C + k(45)[1])]
    pts += [(cl(x, hw_ - C), hd_) for x in xs[::-1]]
    pts += [(-hw_ + C + k(135)[0], hd_ - C + k(135)[1])]
    pts += [(-hw_, cl(y, hd_ - C)) for y in ys[::-1]]
    pts += [(-hw_ + C + k(225)[0], -hd_ + C + k(225)[1])]
    return [F(V(x, y, z)) for x, y in pts]

def solid(name, rows, mat='corr', paint=None, flip=False, sm=24.0, k=1.0, wrap=False):
    s = T._solid(name, mat, 'body', 0)
    T._grid(s, 'side', rows, flip=flip, wrap=wrap, smooth=sm)
    T.charts[f'{s.name}|side'].k = k
    T._done(s)
    T.paint(s, paint)
    return s

zs = [0.0, C] + steps(C, H - C, H - 0.13, 0.030, 0.0085)[1:]
walls = [ring(0.0, C)] + [ring(z, 0.0) for z in zs[1:]] + [ring(H, C)]
def board(c):
    q0 = unF(c.local)
    x, y, z = q0[..., 0], q0[..., 1], q0[..., 2]
    tone = fbm(c.P, 0.16, 3)
    c.alb *= (0.84 + 0.34 * tone)[..., None]
    # folds and corners wear to pale fibre
    ex = np.abs(np.abs(x) - W / 2); ey = np.abs(np.abs(y) - D / 2); ez = np.minimum(np.abs(z - H), np.abs(z))
    fold = np.sort(np.stack([ex, ey, ez]), 0)[1]
    worn = (1 - sstep(0.002, 0.011, fold)) * sstep(0.42, 0.68, fbm(c.P, 0.028, 7))
    c.mix(worn * 0.55, lin((184, 152, 112)), 0.9)
    # scuffs and dents from being shoved along floors
    low = (1 - sstep(0.0, 0.055, z)) * sstep(0.3, 0.65, fbm(c.P, 0.035, 9))
    c.mix(low * 0.55, lin((92, 74, 56)), 0.9)
    q = np.stack([x * 0.8 + z * 0.6, y, z * 0.8 - x * 0.6], -1)
    sc = (vnoise(q / np.array((0.04, 0.04, 0.0016), np.float32), 11) > 0.93) & (fbm(c.P, 0.07, 13) > 0.62)
    c.mix(sc * 0.18, lin((180, 152, 116)), 0.9)
    # soiled patches, a corner of an old label torn off, and where an earlier tape pulled the face liner away
    c.mix(sstep(0.56, 0.74, fbm(c.P, 0.085, 71, 4)) * 0.45, lin((106, 82, 58)), 0.9)
    c.mix(sstep(0.62, 0.8, fbm(c.P, 0.03, 73)) * 0.3, lin((190, 160, 122)))
    # what is left of a shipping label: a square-cut corner, torn away diagonally, its print faded to bars
    yf = y < -D / 2 + 0.02
    rag = (fbm(c.P, 0.010, 75) - 0.5) * 0.012
    label = yf & (x > -0.222) & (z < 0.268) & (z + rag > 0.198 + (x + 0.222) * 0.45) & (x + rag < -0.128)
    c.mix(label * 0.9, lin((188, 180, 158)), 0.62)
    bars = label & (np.mod(z, 0.0095) < 0.0024) & (x > -0.213) & (x < -0.150) & (z < 0.258)
    c.mix(bars * 0.45, lin((86, 80, 74)))
    c.mix(label * sstep(0.45, 0.75, fbm(c.P, 0.025, 77)) * 0.4, lin((150, 130, 100)))
    pulled = (x < -W / 2 + 0.02) & (np.abs(y - 0.01) < 0.024 + rag) & (z > 0.09 + rag * 2) & (z < 0.215 + rag * 3)
    c.mix(pulled * 0.3, lin((176, 146, 108)), 0.95)
    c.h -= pulled * 0.00025
    c.mix((1 - sstep(0.0, 0.12, z)) * 0.22 * (0.5 + fbm(c.P, 0.05, 79)), lin((84, 66, 48)))
    for px_, pz_, ang in ((0.12, 0.09, 0.5), (-0.06, 0.24, -0.25)):          # old panel creases
        t = (x - px_) * math.cos(ang) + (z - pz_) * math.sin(ang)
        n = -(x - px_) * math.sin(ang) + (z - pz_) * math.cos(ang)
        ln = np.exp(-(n / 0.0013) ** 2) * np.clip(1 - np.abs(t) / 0.075, 0, 1) * (y < -D / 2 + 0.02)
        c.mix(ln * 0.5, lin((190, 160, 120)), 0.9)
        c.h -= 0.0005 * ln
    # the fluting telegraphs through the face liner
    c.h += 0.000075 * np.sin((x + y) * 2 * math.pi / 0.0078) * (0.3 + sstep(0.35, 0.75, fbm(c.P, 0.09, 15)))
    # creases where it was knocked: broken fibres
    dx, dy, dz = np.maximum(0, W / 2 - x), np.maximum(0, y + D / 2), np.maximum(0, H - z)
    for t, wd in ((dx / 0.135 + dy / 0.105 + dz / 0.125, 0.035), (dx / 0.055 + dy / 0.060 + dz / 0.230, 0.05)):
        line = (1 - sstep(0.0, wd, np.abs(t - 1))) * (0.5 + fbm(c.P, 0.008, 17))
        c.mix(np.clip(line, 0, 1) * 0.3, lin((178, 148, 110)), 0.9)
        c.h -= 0.00035 * np.clip(line, 0, 1)
    d = np.abs((x - 0.205) + (z - 0.20) * 0.55)
    cr = (y < -D / 2 + 0.014) & (z > 0.06) & (z < 0.27)
    c.mix(cr * (1 - sstep(0.0005, 0.0035, d)) * 0.35, lin((184, 154, 116)), 0.9)
    # an old water mark: the front, low on the left, with its tide line
    front = (y < -D / 2 + 0.02)
    side = (x < -W / 2 + 0.02)
    u = np.where(side, -W / 2 - (y + D / 2), x)
    r = np.hypot((u + 0.165) / 1.35, z - 0.015) + (fbm(c.P, 0.045, 21, 4) - 0.5) * 0.085 + (fbm(c.P, 0.011, 22) - 0.5) * 0.012
    on = (front | side)
    c.mix(on * (1 - sstep(0.093, 0.097, r)) * 0.34, lin((86, 62, 40)), 0.9)
    c.mix(on * np.exp(-((r - 0.096) / 0.0024) ** 2) * 0.82, lin((66, 45, 28)), 0.75)
    c.mix(on * np.exp(-((r - 0.066) / 0.0018) ** 2) * sstep(0.4, 0.6, fbm(c.P, 0.03, 23)) * 0.5, lin((82, 58, 38)))
    c.rough += on * (1 - sstep(0.09, 0.10, r)) * 0.08
    # marker on the front, written by whoever packed it
    fm = y < -D / 2 + 0.02
    if fm.any():
        c.ink(MARK, lin((28, 26, 30)), 0.88, u=x, v=z)

MARK = np.concatenate([lib.typeset('ReenieBeanie.ttf', 'BOOKS + MISC', -0.035, 0.150, 0.056), lib.typeset('ReenieBeanie.ttf', 'dining rm', -0.020, 0.107, 0.033)])
solid('walls', walls, paint=board, wrap=True, sm=23.0)
# the bottom, closed
def plate(name, x0, x1, y0, y1, fz, nx, ny, mat='corr', paint=None, down=False, k=1.0, under=None):
    if under is None:
        rows = [[F(V(x, y, fz(x, y))) for x in np.linspace(x0, x1, nx)] for y in np.linspace(y0, y1, ny)]
    else:
        rows = [[F(V(x, y, H)) - V(0, 0, under(x, y)) for x in np.linspace(x0, x1, nx)] for y in np.linspace(y0, y1, ny)]
    return solid(name, rows, mat, paint, flip=down, k=k)
plate('bottom', -W / 2 + C, W / 2 - C, -D / 2 + C, D / 2 - C, lambda x, y: 0.0, 3, 3, paint=board, down=True, k=0.2)

def inside(c):
    board(c)
    c.alb *= 0.62
def shaded(c):
    c.alb *= 0.45
    c.rough[:] = 0.9

# ---- under the top flaps: the two short flaps, and the dark inside between them
for sx, name in ((-1, 'minor_l'), (1, 'minor_r')):
    xa, xb = sorted((sx * (W / 2 - 0.004), sx * 0.070))
    plate(name, xa, xb, -D / 2 + 0.006, D / 2 - 0.006, None, 12, 17, paint=inside, k=0.6,
          under=lambda x, y: 0.0062 + 0.004 * max(0, 1 - (abs(x) - 0.07) / 0.1) + 0.012 * max(0.0, 1 - (max(0, W / 2 - x) / 0.20 + max(0, y + D / 2) / 0.17)))
    solid(name + '_edge', [[F(V(sx * 0.070, y, H - 0.0132)) for y in np.linspace(-D / 2 + 0.006, D / 2 - 0.006, 13)], [F(V(sx * 0.070, y, H - 0.0092)) for y in np.linspace(-D / 2 + 0.006, D / 2 - 0.006, 13)]],
          paint=None, flip=sx > 0, k=0.5)

def newsprint(c):
    c.alb[:] = lin((150, 145, 132)) * (0.8 + 0.4 * fbm(c.P, 0.02, 31))[..., None]
    x, y = c.local[..., 0], c.local[..., 1]
    col = np.floor((x + 1) / 0.045)
    text = (np.mod(y, 0.0052) < 0.0022) & (np.mod(x + 1, 0.045) > 0.006) & (vnoise(c.local / np.array((0.0022, 0.006, 1), np.float32), 33) > 0.38)
    c.mix(text * 0.6, lin((60, 58, 56)))
    c.rough[:] = 0.9
def crumple(x, y):
    n = lambda s, k: float(fbm(np.array((x, y, 0.0), np.float32)[None], s, k)[0])
    return H - 0.072 + 0.062 * (n(0.055, 41) - 0.5) + 0.028 * (n(0.022, 43) - 0.5)
s = plate('wrap', -0.14, 0.075, -D / 2 + 0.012, 0.06, crumple, 17, 15, paint=newsprint, k=0.6)
for name, rows, flip in (('in_front', [[F(V(x, -D / 2 + 0.005, z)) for x in np.linspace(-W / 2 + 0.006, 0.085, 7)] for z in (H - 0.11, H - 0.006)], True),):
    solid(name, rows, paint=inside, flip=flip, k=0.35)

# ---- the two long flaps
def back_z(x, y):
    return H - 0.0032 * math.sin(math.pi * (x / W + 0.5)) * (1 + y / (D / 2)) + 0.0005
xs_flap = steps(-W / 2 + C, W / 2 - C, W / 2 - 0.15, 0.034, 0.0075)
Y_CLOSED = [y for y in [-v for v in steps(-D / 2 + C, D / 2 - C, D / 2 - 0.12, 0.034, 0.0085)][::-1] if y < -0.008] + [-0.0015]
def flap_back(off):
    return [[F(V(x, y, back_z(x, y) - off)) for x in xs_flap] for y in Y_CLOSED]
solid('back_top', flap_back(0.0), paint=board)
rows = flap_back(0.0)[0], flap_back(0.004)[0]
rows = flap_back(0.0)[-1], flap_back(0.004)[-1]
solid('back_cut', [rows[1], rows[0]], paint=lambda c: c.mix(np.abs(c.local[..., 2] - (H - 0.0030)) < 0.0012, lin((92, 70, 48))), k=2.0)

def lift(x, v):
    """how far the front flap stands up: v 0 at its fold, 1 at its free edge."""
    u = x / W + 0.5
    return (0.041 - 0.019 * u) * v ** 1.35 * (1.0 - 0.30 * smooth(0.86, 1.0, u))
FV = D / 2 - C - 0.002
def FP(x, v, w, extra=0.0):
    """a point of the front flap: v along it, w depth below its top face."""
    y = D / 2 - C - v * FV
    return F(V(x, y, H + lift(x, v) - w + extra))
vs = [0.0, 0.08, 0.2, 0.36, 0.52, 0.68, 0.82, 0.93, 0.965, 1.0]
solid('front_top', [[FP(x, v, 0.0) for x in xs_flap] for v in vs], paint=board, sm=40.0, flip=True)
solid('front_under', [[FP(x, v, 0.0040) for x in xs_flap] for v in vs[:-2] + [0.964]], paint=inside, sm=40.0, k=0.3)
for side_x, flip in ((xs_flap[0], False), (xs_flap[-1], True)):
    solid('flap_end', [[FP(side_x, v, w) for v in vs] for w in (0.004, 0.0)], paint=lambda c: c.mix(np.full(c.s.shape, 0.55), lin((104, 80, 54))), flip=flip, k=1.5)
# the cut edge: two liners and the wave between them
TL = 0.0007
def liner(c): c.alb *= 1.18; c.rough[:] = 0.88
for name, wa, wb in (('liner_top', TL, 0.0), ('liner_low', 0.004, 0.004 - TL)):
    solid(name, [[FP(x, 1.0, wa) for x in xs_flap], [FP(x, 1.0, wb) for x in xs_flap]], paint=liner, k=2.5, flip=True)
VR = 1.0 - 0.009 / FV
solid('lip_top', [[FP(x, VR, TL) for x in xs_flap], [FP(x, 1.0, TL) for x in xs_flap]], paint=shaded, k=0.6)
solid('lip_low', [[FP(x, VR, 0.004 - TL) for x in xs_flap], [FP(x, 1.0, 0.004 - TL) for x in xs_flap]], paint=shaded, flip=True, k=0.6)
solid('core', [[FP(x, VR, 0.004 - TL) for x in xs_flap], [FP(x, VR, TL) for x in xs_flap]], paint=shaded, k=0.6, flip=True)
PITCH, THICK = 0.0078, 0.00045
x0, x1 = xs_flap[0] + 0.001, xs_flap[-1] - 0.001
n = int((x1 - x0) / PITCH * 6)
wx = np.linspace(x0, x1, n)
wave = lambda x, i: 0.002 + (0.00128 - THICK / 2) * math.sin(2 * math.pi * (x - x0) / PITCH) + (0.00012 * math.sin(i * 2.7) if x > 0.12 else 0)
def flute(c): c.alb *= 1.05; c.rough[:] = 0.9
ve = 1.0 - 0.0004 / FV
solid('flute_edge', [[FP(x, ve, wave(x, i) + THICK / 2) for i, x in enumerate(wx)], [FP(x, ve, wave(x, i) - THICK / 2) for i, x in enumerate(wx)]], paint=flute, sm=50.0, k=2.0, flip=True)
solid('flute_top', [[FP(x, VR, wave(x, i) - THICK / 2) for i, x in enumerate(wx)], [FP(x, ve, wave(x, i) - THICK / 2) for i, x in enumerate(wx)]], paint=flute, sm=50.0, k=0.6)

# ---- brown tape, slit along the seam when the box was opened
TW = 0.048
def tape(c):
    x, y, z = c.local[..., 0], c.local[..., 1], c.local[..., 2]
    c.alb *= (0.86 + 0.3 * fbm(c.P, 0.06, 51))[..., None]
    across = np.abs(y - 0.0005)
    c.mix(sstep(0.019, 0.0235, across) * 0.45, lin((92, 66, 38)), 0.45)          # dirt held by the glue at the edges
    bub = sstep(0.60, 0.72, fbm(c.P, 0.014, 53))
    c.mix(bub * 0.3, lin((178, 140, 92)), 0.22)
    c.mix((vnoise(c.P / 0.0012, 55) > 0.975) * 0.6, lin((70, 52, 34)))
    q = x + y * 0.35 + (fbm(c.P, 0.03, 57) - 0.5) * 0.03
    c.h += 0.00022 * np.sin(q * 2 * math.pi / 0.021) * sstep(0.45, 0.7, fbm(c.P, 0.05, 59))
def tape_back(c):
    c.alb[:] = lin((150, 124, 86)) * (0.8 + 0.4 * fbm(c.P, 0.01, 61))[..., None]
    c.rough[:] = 0.55
def ragged(x, k): return 0.0016 * math.sin(x * 190 + k) * math.sin(x * 47 + 2 * k) + 0.0007 * math.sin(x * 610)
LIFT = 0.00045
# on the closed front flap
solid('tape_back_half', [[F(V(x, y, back_z(x, y) + LIFT)) for x in xs_flap] for y in [-TW / 2, -0.012, -0.0027]], 'tape', tape)
# on the lifted flap, ending where it tore
xt = [x for x in xs_flap if x <= 0.19]
solid('tape_front_half', [[FP(x, 1.0 - d / FV, 0.0, LIFT) for x in xt] for d in (0.0008, 0.012, TW / 2)], 'tape', tape, sm=40.0)
# down the left side, still stuck
def side_x(sx, z, out=LIFT): return sx * (W / 2 + out)
ty = np.linspace(-TW / 2, TW / 2, 4)
def tape_side(name, sx, zlist, offs, mat='tape', paint=tape, flip=False, back=False):
    rows = [[F(V(side_x(sx, z, o), y + (0.0012 if back else 0) * 0, z)) for y in ty] for z, o in zip(zlist, offs)]
    return solid(name, rows, mat, paint, flip=flip, sm=50.0)
zl = [H - 0.085, H - 0.07, H - 0.04, H - 0.015, H - C]
rows = [[F(V(-W / 2 - LIFT, y, z + (ragged(y * 3, 2.0) if i == 0 else 0))) for y in ty[::-1]] for i, z in enumerate(zl)]
rows += [[F(V(-W / 2 + C, y, H + LIFT)) for y in ty[::-1]]]
solid('tape_left', rows, 'tape', tape, sm=50.0)
# the right end has let go and curls off the wall
zr = [H - 0.078, H - 0.074, H - 0.066, H - 0.056, H - 0.045, H - 0.032, H - 0.015, H - C]
off = [0.0088, 0.0120, 0.0102, 0.0068, 0.0032, 0.0008, LIFT, LIFT]
skew = [0.006, 0.005, 0.0035, 0.0022, 0.0012, 0.0004, 0.0, 0.0]
def right(back):
    rows = [[F(V(W / 2 + o - back, y + sk, z + (sk * y * 8))) for y in ty] for z, o, sk in zip(zr, off, skew)]
    rows.append([F(V(W / 2 - C, y, H + LIFT - back)) for y in ty])
    return rows
solid('tape_right', right(0.0), 'tape', tape, sm=50.0)
solid('tape_right_back', right(0.0002)[:6], 'tape', tape_back, flip=True, sm=50.0, k=0.6)

# origin: the middle of the footprint of the walls, on the floor
boxes = [((-W / 2 - 0.004, -D / 2 - 0.004, 0.0), (W / 2 + 0.004, D / 2 + 0.004, H + 0.004))]
P_ = np.concatenate([np.array(q.tri).reshape(-1, 3) for q in T.solids if q.tri])
mid_ = (P_.min(0) + P_.max(0)) / 2
T.move(T.solids, T=(-mid_[0], -mid_[1], 0.0))
boxes = [((a[0] - mid_[0], a[1] - mid_[1], a[2]), (b[0] - mid_[0], b[1] - mid_[1], b[2])) for a, b in boxes]
print('recentred by', np.round(mid_[:2], 4))
def density(c):
    n = c.solid.name
    return 0.25 if n.startswith('bottom') else 0.45 if n.startswith(('minor', 'in_front', 'front_under', 'wrap')) else 1.0
export(T, 'used corrugated shipping box, front flap standing open, slit brown tape',
       ['modelled by script from 4 mm corrugated board: rounded folds, bellied walls, crushed corner, front flap lifted, flutes on its cut edge, slit and peeling tape',
        'CC0 scanned cardboard; water mark, wear and marker lettering (OFL font) painted by script'],
       ['no single photograph followed'], dict(size='outer size kept from the replaced scan item (0.516 x 0.342 x 0.387 m); flute pitch 7.8 mm and wall 4 mm: C flute, recalled standard; tape 48 mm'),
       collision=boxes, limit=15000, res=2048, fonts=('reeniebeanie',), density=density, seed=5)

out = os.path.join(kit.OUT, ITEM)
p = json.load(open(f'{out}/{ITEM}.provenance.json'))
man = next(a for a in json.load(open(os.path.expanduser('~') + '/Code/earth/earth-online/native/assets/cc0-manifest.json'))['assets'] if a['id'] == 'Cardboard004')
for f in man['files']:
    if f.get('role') in ('albedo', 'normal', 'roughness'):
        q = os.path.expanduser('~') + '/Code/earth/earth-online/external/cc0/' + f['path']
        assert kit.sha_file(q) == f['sha256']
        p['sourceFiles'].append(dict(file=os.path.basename(q), page=man['page'], author='ambientCG', licence=man['licence'], url=man['files'][0]['url'], sha256=f['sha256'], bytes=f['bytes']))
p['version'] = 'things-cardboard_box_taped-v2'
p['generator']['scripts']['box.py'] = kit.sha_file(os.path.join(HERE, 'box.py'))
json.dump(p, open(f'{out}/{ITEM}.provenance.json', 'w'), indent=1)
m = json.load(open(f'{out}/{ITEM}.meta.json'))
m.update(front_is='long-side')
json.dump(m, open(f'{out}/{ITEM}.meta.json', 'w'), indent=1)

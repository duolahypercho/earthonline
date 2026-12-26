"""A pair of worn cloth slippers, heels trodden flat, one turned away. bl.sh slippers_cloth_pair.py"""
import math, os, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit, lib
from mathutils import Vector
from mathutils.kdtree import KDTree
from kit import Thing, lin, V, export, rotz
from lib import sstep, fbm, vnoise, norm
from common import *

T = Thing('slippers_cloth_pair')
rng = np.random.default_rng(41)
L = 0.276
# half widths along the foot (y from heel -L/2 to toe +L/2): (station 0..1, inner side, outer side)
OUT = [(0.000, 0.004, 0.004), (0.020, 0.022, 0.022), (0.070, 0.033, 0.033), (0.160, 0.0385, 0.0385), (0.300, 0.0355, 0.040), (0.430, 0.035, 0.044),
       (0.560, 0.042, 0.050), (0.700, 0.053, 0.053), (0.820, 0.052, 0.050), (0.910, 0.043, 0.040), (0.970, 0.028, 0.025), (1.000, 0.006, 0.006)]

def half(v, side, mirror):
    k = 1 if (side < 0) != mirror else 2
    return float(np.interp(v, [o[0] for o in OUT], [o[k] for o in OUT]))

def edge(v, side, mirror, inset=0.0):
    return side * max(half(v, side, mirror) - inset, 0.001), -L / 2 + v * L

def outline(mirror, inset=0.0, n=21):
    vs = (1 - np.cos(np.linspace(0, math.pi, n))) / 2
    ky = 1 - 2 * inset / L
    pts = [(edge(v, 1, mirror, inset)[0], edge(v, 1, mirror)[1] * ky) for v in vs]          # right side heel->toe
    pts += [(edge(v, -1, mirror, inset)[0], edge(v, -1, mirror)[1] * ky) for v in vs[::-1][1:-1]]
    return pts

def grid(name, G, painter, surf='fibre', wrap=False, flip=False, smooth=65.0):
    s = T._solid(name, surf, 'body', 0)
    T._grid(s, 'side', np.asarray(G), flip=flip, wrap=wrap, smooth=smooth)
    return T.paint(T._done(s), painter)

def plaid(c, u, v):
    """faded brushed check."""
    c.alb[:] = lin((112, 62, 58))
    def band(q, at, w): return (np.abs((q % 0.052) - at) < w).astype(np.float32)
    for q in (u, v):
        c.mix(band(q, 0.012, 0.0085) * 0.55, lin((52, 50, 62)), None)
        c.mix(band(q, 0.031, 0.0022) * 0.7, lin((168, 150, 118)))
        c.mix(band(q, 0.041, 0.0012) * 0.6, lin((66, 82, 70)))

class Cloth:
    """the cloth's own coordinates over a sewn piece: metres across and along the surface, so the check stays square."""
    def __init__(self, G, sub=8):
        G = np.asarray(G, float)
        def fine(A, n, axis):
            old = np.arange(A.shape[axis]); new = np.linspace(0, A.shape[axis] - 1, (A.shape[axis] - 1) * n + 1)
            return np.apply_along_axis(lambda a: np.interp(new, old, a), axis, A)
        F = fine(fine(G, sub, 0), sub, 1)
        across = np.concatenate([np.zeros((F.shape[0], 1)), np.cumsum(np.linalg.norm(np.diff(F, axis=1), axis=2), 1)], 1)
        across -= across[:, F.shape[1] // 2:F.shape[1] // 2 + 1]
        mid = F[:, F.shape[1] // 2]
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))][:, None] * np.ones((1, F.shape[1]))
        self.uv = np.stack([across, along], -1).reshape(-1, 2)
        self.kd = KDTree(len(self.uv))
        for i, q in enumerate(F.reshape(-1, 3)):
            self.kd.insert(Vector(q), i)
        self.kd.balance()

    def at(self, P):
        flat = P.reshape(-1, 3)
        idx = np.fromiter((self.kd.find(Vector(q))[1] for q in flat.tolist()), np.int64, len(flat))
        uv = self.uv[idx].reshape(P.shape[:2] + (2,))
        return uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32)

def outer_paint(mirror, cloth):
    def f(c):
        x, y, z = c.local[..., 0], c.local[..., 1], c.local[..., 2]
        twill = c.alb / np.maximum(c.alb.mean((0, 1)), 1e-3)
        plaid(c, *cloth.at(c.local))
        c.alb *= np.clip(twill, 0.6, 1.5) ** 0.7
        c.alb *= (1 + (fbm(c.local, 0.004, 3) - 0.5) * 0.5 + (fbm(c.local, 0.05, 4) - 0.5) * 0.25)[..., None]
        c.mix(sstep(0.02, 0.055, z) * 0.28, lin((150, 130, 118)), None)                    # sun and rubbing on top
        c.mix(np.exp(-((y - L * 0.47) / 0.02) ** 2) * sstep(0.45, 0.7, fbm(c.local, 0.008, 9)) * 0.7, lin((150, 130, 112)), 0.95)
        pill = vnoise(c.local / 0.0017, 7) > 0.83
        c.alb += (pill * 0.035)[..., None]; c.h += pill * 0.00018 + (fbm(c.local, 0.02, 12) - 0.5) * 0.0016
        c.rough[:] = 0.93
        c.dust(0.5)
    return f

def lining_paint(mirror, wear=True):
    def f(c):
        x, y, z = c.local[..., 0], c.local[..., 1], c.local[..., 2]
        pile = fbm(c.local, 0.0026, 5, 3)
        c.alb[:] = lin((178, 164, 140)) * (0.72 + 0.56 * pile)[..., None]
        c.rough[:] = 0.94
        c.h += (pile - 0.5) * 0.0016
        if wear:
            heel = np.exp(-(((x) / 0.026) ** 2 + ((y + L * 0.33) / 0.040) ** 2))
            ball = np.exp(-(((x) / 0.033) ** 2 + ((y - L * 0.16) / 0.030) ** 2))
            toes = sum(np.exp(-(((x - a) / 0.011) ** 2 + ((y - L * b) / 0.014) ** 2)) for a, b in ((-0.026, 0.30), (-0.004, 0.33), (0.018, 0.31)))
            m = np.clip(heel + ball + 0.8 * toes, 0, 1) * (0.6 + 0.8 * fbm(c.local, 0.012, 8))
            c.mix(m * 0.8, lin((106, 88, 68)), 0.82)
            c.h *= 1 - 0.7 * np.clip(m, 0, 1)                                             # pile pressed flat
    return f

def sole_paint(c):
    z = c.local[..., 2]
    c.alb[:] = lin((90, 70, 52)) * (1 + (fbm(c.local, 0.012, 15) - 0.5) * 0.35)[..., None]
    c.rough[:] = 0.8
    c.fill((np.abs(z - 0.0118) < 0.0007).astype(np.float32), lin((150, 132, 100)), 0.85)         # welt stitching
    c.mix((z < 0.005) * sstep(0.35, 0.7, fbm(c.local, 0.006, 16)) * 0.6, lin((128, 116, 100)), 0.92)
    c.dust(0.4)

def slipper(tag, mirror):
    # sole with a soft rounded edge, and the footbed on top of it
    rings = []
    for z, ins in ((0.0006, 0.0035), (0.0035, 0.0004), (0.0095, 0.0), (0.0130, 0.0012), (0.0140, 0.0045)):
        rings.append([(x, y, z) for x, y in outline(mirror, ins)])
    grid(tag + 'sole', rings, sole_paint, 'rubber', wrap=True, smooth=60.0)
    top = outline(mirror, 0.0045)
    bed = T.planar(tag + 'bed', top, 'fibre', (0, 0, 0.014), (1, 0, 0), (0, 1, 0))
    T.paint(bed, lining_paint(mirror))
    # the upper: an arch from one edge of the sole to the other, open behind v0
    nu, nv = 17, 10
    def arch(v, inset, lift, height_k):
        xl = edge(v, -1, mirror, inset)[0] - 0.0012 * (inset == 0); xr = edge(v, 1, mirror, inset)[0] + 0.0012 * (inset == 0)
        hmax = float(np.interp(v, [0.42, 0.55, 0.68, 0.80, 0.90, 0.965, 0.99, 1.0], [0.046, 0.052, 0.047, 0.037, 0.027, 0.016, 0.005, 0.0012])) * height_k
        pts = []
        for i in range(nu):
            u = i / (nu - 1)
            ang = math.pi * (1 - u)
            cx, sz = math.cos(ang), math.sin(ang)
            x = (xl + xr) / 2 + (xr - xl) / 2 * np.sign(cx) * abs(cx) ** 0.75
            sag = 1.0 - 0.10 * math.exp(-((u - (0.62 if mirror else 0.38)) / 0.16) ** 2) * (v < 0.75)
            z = 0.0125 + lift + max(sz, 0.0) ** 0.72 * hmax * sag
            # creases where the foot bends
            z += 0.0022 * math.sin(v * 46 + u * 4) * sz * math.exp(-((v - 0.66) / 0.10) ** 2) if inset == 0 else 0.0
            y = -L / 2 + v * L - 0.012 * sz * math.exp(-((v - 0.42) / 0.05) ** 2)          # the throat dips forward
            pts.append((x, y, z))
        return pts
    vs = [0.43, 0.47, 0.54, 0.62, 0.70, 0.79, 0.88, 0.95, 0.985, 0.998]
    outer = np.array([arch(v, 0.0, 0.0, 1.0) for v in vs])
    inner = np.array([arch(min(v, 0.975), 0.0048, 0.0008, 0.86) for v in vs])
    grid(tag + 'vamp', outer, outer_paint(mirror, Cloth(outer)))
    grid(tag + 'lining', inner, lining_paint(mirror, False), flip=True)
    # fleece cuff rolled over the opening
    path = 0.5 * (outer[0] + inner[0])
    path = np.concatenate([[path[0] + (0, 0, -0.001)], path, [path[-1] + (0, 0, -0.001)]])
    r = T.tube(tag + 'cuff', lib.spline(path, 1), 0.0052, 'fibre', segs=8, caps=False, up=(0, 1, 0), smooth=70.0)
    T.paint(r, lining_paint(mirror, False))
    # the heel counter, folded in and trodden flat on the footbed, rumpled
    ns = 29
    rim, fold = [], []
    for k, a in enumerate(np.linspace(0, 1, ns)):
        side = -1 if a < 0.5 else 1
        t = abs(a - 0.5) * 2                        # 0 at the back of the heel, 1 at the sides
        round_ = math.sqrt(t * t + 0.02) - 0.1414 * (1 - t)
        v = 0.012 + 0.414 * round_ ** 1.7
        x = 0.0 if abs(a - 0.5) < 1e-6 else edge(v, side, mirror, 0.0035)[0] * min(1.0, t * 3.0) ** 0.6
        y = -L / 2 + max(v * L, 0.0035)
        rim.append(V(x, y, 0.0142))
        inw = 0.031 * (1 - 0.75 * t ** 2) + 0.004
        soft = math.sin(a * 9.0 + (1.3 if mirror else 0.0))
        fold.append(V(x * (1 - inw / 0.05), y + inw * (1 - t) + 0.0016 * soft * (1 - t), 0.0166 + 0.0012 * soft * (1 - t * t)))
    rim, fold = np.array(rim), np.array(fold)
    mid = (rim + fold) / 2 + (0, 0, 0.0062)
    mid[[0, -1], 2] = 0.0165
    rows_ = [rim + (mid - rim) * f + (rim - 2 * mid + fold) * 0.0 for f in (0.0,)]
    bez = lambda s: (1 - s) ** 2 * rim + 2 * s * (1 - s) * (mid + (0, 0, 0.002)) + s ** 2 * fold
    G = np.array([bez(s) for s in (0.0, 0.2, 0.45, 0.72, 1.0)])
    grid(tag + 'counter', G, outer_paint(mirror, Cloth(G)), smooth=75.0, flip=False)
    b = T.tube(tag + 'binding', lib.spline(fold, 1), 0.0023, 'fibre', segs=6, up=(0, 0, 1), smooth=70.0)
    T.paint(b, lambda c: (plaid(c, c.local[..., 0] * 0 + 0.012, c.local[..., 1] * 0), c.rough.__setitem__(slice(None), 0.9)))

with T.group('left') as g:
    slipper('a', False)
    g.place(-0.072, 0.012, 9.0)
with T.group('right') as g:
    slipper('b', True)
    g.place(0.086, -0.030, -141.0)

P = np.concatenate([np.array(s.tri).reshape(-1, 3) for s in T.solids])
lo, hi = P.min(0), P.max(0)
off = V(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, 0)
T.move(T.solids, T=off)

export(T, 'a pair of worn cloth slippers',
       ['two slippers modelled by script: rubber sole, fleece footbed with worn foot print, checked brushed-cloth vamp, heel counters trodden flat; all colour painted by script over CC0 scans'],
       ['things/living/refs_extra/slippers_floor.jpg (Commons, look only: how a pair lies)', 'refs/photos/h_interior/c141465074.jpg (worn footwear: creases, heel wear)'],
       dict(length='0.276 m, adult size about EU 43 (recalled)', width='0.106 m (guessed)'),
       collision=(), res=2048, limit=5000, fonts=())

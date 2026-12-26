"""a small flat-woven cotton mat, faded stripes, fringed ends, one corner turned up.
Follows refs/photos/g_kitchen/c9612857 (striped flat-woven mat on a kitchen floor beside the cabinets)."""
import math
import numpy as np
import klib, lib, common
from lib import V, sstep, fbm
from klib import lin, rot
from common import Surf

W, H, T = 0.730, 0.450, 0.006      # woven body; the fringe brings it to 0.76
SURFS = dict(weave=Surf('Fabric030', 0.11, lin(0.34, 0.27, 0.17), contrast=0.8, rough=0.93, bump=1.6),
             under=Surf('Fabric030', 0.11, lin(0.27, 0.22, 0.14), contrast=0.9, rough=0.93, bump=1.8),
             fringe=Surf('Fabric030', 0.05, lin(0.46, 0.40, 0.27), contrast=0.8, rough=0.92, bump=1.0))


def pt(u, v, top=True):
    """u, v in 0..1 over the woven body."""
    x = (u - 0.5) * W; y = (v - 0.5) * H
    # not quite a rectangle any more
    x += 0.0045 * math.sin(v * 5.1 + 0.6) * (abs(u - 0.5) * 2) ** 3
    y += 0.0060 * math.sin(u * 4.3 + 2.0) * (abs(v - 0.5) * 2) ** 3
    z = T + 0.0009 * math.sin(x * 37 + y * 11) * math.sin(y * 29 - x * 8)
    # the front right corner stands up
    d = ((x - W / 2) * 0.62 - (y + H / 2) * 0.78) + 0.150
    lift = max(0.0, d) ** 2 * 1.9
    wave = 0.0022 * math.exp(-((d + 0.02) / 0.03) ** 2)
    z += lift + wave
    k = lift * 0.45
    x -= k * 0.62; y += k * 0.78
    if not top:
        z -= T - 0.0004
        z = max(z, 0.0)
    return V(x, y, z)


def edge_u():
    # denser toward the lifted corner
    return [0, 0.04, 0.10, 0.17, 0.24, 0.31, 0.38, 0.45, 0.52, 0.59, 0.66, 0.72, 0.775, 0.825, 0.87, 0.91, 0.945, 0.975, 1.0]


def edge_v():
    return [0, 0.04, 0.09, 0.15, 0.22, 0.31, 0.40, 0.50, 0.60, 0.70, 0.80, 0.89, 0.95, 1.0]


def make(m):
    us, vs = edge_u(), edge_v()
    m.patch('top', [[pt(u, v) for u in us] for v in vs], 'weave')
    # the turned corner shows its underside
    m.patch('back', [[pt(u, v, False) + V(0, 0, 0.0002) for u in us[-8:]] for v in vs[:8]], 'under', flip=True)
    loop = [(u, 0) for u in us] + [(1, v) for v in vs[1:]] + [(u, 1) for u in us[::-1][1:]] + [(0, v) for v in vs[::-1][1:]]
    lo, mid, hi = [], [], []
    for u, v in loop:
        a = pt(u, v, False); b = pt(u, v)
        out = lib.norm(V((u - 0.5) if u in (0, 1) else 0.0, (v - 0.5) if v in (0, 1) else 0.0, 0))
        lo.append(a); mid.append((a + b) / 2 + out * 0.0022); hi.append(b)
    n = len(loop)
    for k in range(5):                                  # in lengths, so that the atlas stays dense
        i0, i1 = k * (n - 1) // 5, (k + 1) * (n - 1) // 5 + 1
        m.patch(f'side{k}', [lo[i0:i1], mid[i0:i1], hi[i0:i1]], 'weave')
    rng = np.random.default_rng(4)
    for end, u in ((-1, 0.0), (1, 1.0)):
        for i in range(34):
            v = (i + 0.5) / 34 + rng.uniform(-0.006, 0.006)
            base = pt(u, v, False) + V(0, 0, 0.0022)
            L = rng.uniform(0.010, 0.020)
            d = lib.norm(V(end, rng.uniform(-0.4, 0.4), 0))
            side = V(-d[1], d[0], 0) * 0.0021
            z1 = max(0.0009, base[2] - 0.004)
            tip = base + d * L + V(0, 0, z1 - base[2])
            tip[2] = max(0.0006, tip[2] if end < 0 or v > 0.3 else base[2] - 0.006)
            rows = [[base - side, base + side], [tip - side * 0.45, tip + side * 0.45]]
            if np.cross(rows[0][1] - rows[0][0], rows[1][0] - rows[0][0])[2] < 0:
                rows = [r[::-1] for r in rows]
            m.patch(f'fringe{end}', rows, 'fringe')


def paint(c):
    x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
    if c.of('top', 'back', 'side'):
        # stripes woven across the short way, unevenly spaced, the dye faded
        bands = [(-0.335, 0.022, (0.075, 0.105, 0.155)), (-0.298, 0.006, (0.075, 0.105, 0.155)), (-0.238, 0.030, (0.26, 0.085, 0.045)),
                 (-0.122, 0.010, (0.10, 0.075, 0.045)), (-0.060, 0.048, (0.085, 0.125, 0.17)), (0.012, 0.007, (0.55, 0.50, 0.37)),
                 (0.085, 0.012, (0.30, 0.18, 0.05)), (0.176, 0.036, (0.26, 0.085, 0.045)), (0.212, 0.005, (0.10, 0.075, 0.045)),
                 (0.290, 0.026, (0.085, 0.125, 0.17)), (0.333, 0.008, (0.30, 0.18, 0.05))]
        xx = x + 0.0035 * np.sin(y * 23 + 1) + 0.0016 * (fbm(c.P, 0.008, 2, 2) - 0.5)
        for bx, bw, col in bands:
            k = sstep(bw / 2 + 0.0012, bw / 2 - 0.0012, np.abs(xx - bx))
            c.mix((k * 0.74).astype(np.float32), lin(*col))
        # weft ribs and the slubs of thick yarn
        rib = np.sin(xx * 2 * math.pi / 0.0052)
        yarn = fbm(np.stack([x * 40, y * 3, x * 0], -1).astype(np.float32), 0.19, 7, 2)
        chk = np.sin(y * 2 * math.pi / 0.0075 + np.floor(xx / 0.0052) * math.pi)
        c.h += (rib * 0.00055 + chk * 0.00028).astype(np.float32)
        c.alb *= (0.90 + 0.08 * rib + 0.07 * chk + 0.35 * (yarn - 0.5))[..., None].astype(np.float32)
        # trodden: a dull path through the middle, a spill, grit
        tread = sstep(1.0, 0.25, np.hypot((x + 0.05) / 0.28, y / 0.19) + 0.7 * (fbm(c.P, 0.07, 8, 4) - 0.5))
        grey = (c.alb @ np.float32((0.2126, 0.7152, 0.0722)))[..., None] * np.float32((0.95, 0.84, 0.66))
        c.alb += (grey - c.alb) * (tread * 0.55)[..., None].astype(np.float32)
        stain = sstep(0.050, 0.035, np.hypot(x - 0.16, (y - 0.07) * 1.3) + 0.04 * (fbm(c.P, 0.03, 9, 3) - 0.5))
        c.mix((stain * 0.4).astype(np.float32), lin(0.12, 0.07, 0.025))
        grit = sstep(0.76, 0.81, fbm(c.P, 0.0022, 10, 2))
        c.mix((grit * 0.7).astype(np.float32), lin(0.08, 0.06, 0.04))
    else:
        c.alb *= (0.7 + 0.6 * fbm(c.P, 0.02, 11, 3))[..., None]
        c.mix((np.sin((x * 0.3 + y) * 2 * math.pi / 0.0016) * 0.12 + 0.12).astype(np.float32), lin(0.2, 0.16, 0.1))


SPEC = dict(make=make, surfs=SURFS, paint=paint, res=2048, limit=1500, box=(0.775, 0.47, None), seed=81,
            notes='flat-woven striped cotton mat with fringed ends and one corner turned up, modelled by script',
            sizes='0.76 x 0.46 m, 6 mm thick as the brief asks (fringe included in the length)')

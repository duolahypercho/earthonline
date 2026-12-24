"""a plastic kitchen bin with a swing flap, kicked and dripped on, the bag's edge hanging out under the lid.
Follows refs/photos/g_kitchen/c33633769 (a pale bin with a liner spilling over its rim, on a kitchen floor)."""
import math
import numpy as np
import klib, lib, common
from lib import V, sstep, fbm
from klib import lin, rot
from common import Surf

SURFS = dict(common.SURFS,
             body=Surf('Plastic010', 0.35, lin(0.50, 0.47, 0.37), rough=0.42, bump=0.6),
             lid=Surf('Plastic013B', 0.4, lin(0.145, 0.165, 0.17), rough=0.40, bump=0.35),
             bag=Surf('Plastic010', 0.2, lin(0.040, 0.043, 0.048), rough=0.33, bump=1.2),
             hole=Surf('Plastic010', 0.3, lin(0.035, 0.033, 0.03), rough=0.7, bump=0.4))


def make(m):
    def rr(w, h, r, z, segs=10):
        return m.rrect(0, 0, w * 0.981, h * 0.981, r, z * 0.996, segs=segs)
    m.loft('body', [rr(*a) for a in ((0.248, 0.200, 0.040, 0.0), (0.258, 0.210, 0.045, 0.006), (0.259, 0.211, 0.045, 0.030), (0.266, 0.218, 0.047, 0.036),
                                     (0.276, 0.228, 0.050, 0.250), (0.288, 0.238, 0.053, 0.458), (0.286, 0.236, 0.052, 0.484))], 'body', smooth=50)
    m.loft('lid', [rr(*a, segs=12) for a in ((0.2905, 0.2405, 0.062, 0.462), (0.299, 0.249, 0.066, 0.466), (0.300, 0.250, 0.068, 0.496),
                                             (0.292, 0.242, 0.072, 0.508), (0.278, 0.224, 0.082, 0.545), (0.256, 0.194, 0.078, 0.578),
                                             (0.234, 0.170, 0.066, 0.594), (0.214, 0.150, 0.052, 0.600))], 'lid', smooth=55)
    outer = [(p[0], p[1]) for p in rr(0.214, 0.150, 0.052, 0.600, segs=12)]
    hole = [(p[0], p[1]) for p in rr(0.184, 0.120, 0.022, 0.600, segs=4)]
    m.planar('deck', outer, 'lid', (0, 0, 0.5976), (1, 0, 0), (0, 1, 0), holes=[hole])
    m.loft('well', [rr(0.184, 0.120, 0.022, 0.600, segs=4), rr(0.180, 0.116, 0.020, 0.578, segs=4)], 'hole', cap=(0, 0, 1), smooth=40)
    # the flap, left a little tipped by the last thing pushed in
    tip = rot(10, 'x')

    def flap(w, h, r, z):
        return [tip @ (p - V(0, 0, 0.6)) + V(0, 0, 0.6035) for p in rr(w, h, r, z, segs=4)]
    m.loft('flap', [flap(0.176, 0.112, 0.020, 0.592), flap(0.178, 0.114, 0.021, 0.601), flap(0.170, 0.106, 0.019, 0.607),
                    flap(0.110, 0.064, 0.018, 0.6125), flap(0.050, 0.026, 0.010, 0.614)], 'lid', cap=(0, 0, 1), smooth=50)
    for sx in (-1, 1):                                             # the flap's hinge pins
        m.rod(f'pin{sx}', (sx * 0.0840, 0, 0.5995), (sx * 0.0912, 0, 0.5972), 0.0032, 'hole', segs=8)
    # the bag: pulled over the rim and left hanging unevenly under the lid
    ringpts = rr(0.2905, 0.2410, 0.062, 0.0, segs=14)
    n = len(ringpts)
    dense = []
    for i in range(n):
        a, b = ringpts[i], ringpts[(i + 1) % n]
        steps = max(1, int(np.linalg.norm(b - a) / 0.016))
        dense += [a + (b - a) * k / steps for k in range(steps)]
    n = len(dense)
    rng = np.random.default_rng(3)
    drop = np.convolve(np.tile(rng.uniform(0.0, 1.0, n), 3), np.ones(11) / 11, "same")[n:2 * n]
    drop = (drop - drop.min()) / (drop.max() - drop.min())
    rows = []
    for j in range(4):
        v = j / 3                  # 0 = the hanging edge, 1 = under the lid
        row = []
        for i in range(n + 1):
            p = dense[i % n]
            out = lib.norm(V(p[0], p[1], 0))
            s = i % n
            low = 0.466 - 0.008 - 0.034 * drop[s] ** 1.6 - (0.024 * math.exp(-((s / n - 0.80) / 0.05) ** 2))
            z = low + (0.4685 - low) * v
            fold = 0.0033 * math.sin(s * 1.9 + j * 0.7) + 0.0022 * math.sin(s * 3.7 - j * 1.9)
            puff = (0.0045 + fold) * math.sin(math.pi * min(v * 1.15, 1.0)) + 0.0012 * (1 - v)
            inset = 0.0028 * (1 - v)                    # the body tapers in below the rim
            row.append(V(p[0], p[1], z) + out * (max(puff, -0.001) - inset))
        rows.append(row)
    m.patch('bag', rows, 'bag')


def paint(c):
    x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
    if c.of('body', 'lid', 'deck', 'flap'):
        c.alb *= (0.88 + 0.22 * fbm(c.P, 0.12, 3, 4))[..., None]
        # kicks and scuffs low down, drips from the flap, a yellowed hand patch
        kick = sstep(0.60, 0.70, fbm(c.P, 0.022, 4, 4, (0.45, 0.45, 1.6))) * sstep(0.30, 0.02, z)
        c.mix((kick * 0.55).astype(np.float32), lin(0.07, 0.06, 0.05), 0.66)
        under = sstep(0.33, 0.45, z) * (z < 0.462)
        low = sstep(0.24, 0.08, z)
        where = np.clip(under + 0.7 * low, 0, 1)
        streak = sstep(0.69, 0.75, fbm(c.P, 0.008, 5, 3, (1.0, 1.0, 0.09))) * where
        c.mix((streak * 0.6).astype(np.float32), lin(0.17, 0.085, 0.022), 0.3)
        line = sstep(0.74, 0.80, fbm(c.P, 0.009, 6, 3, (0.12, 0.12, 1.0))) * sstep(0.30, 0.08, z)
        c.mix((line * 0.4).astype(np.float32), lin(0.11, 0.10, 0.09), 0.7)
        speck = sstep(0.755, 0.81, fbm(c.P, 0.0032, 7, 2)) * (y < 0) * where
        c.mix((speck * 0.65).astype(np.float32), lin(0.15, 0.075, 0.025), 0.4)
        foot = sstep(0.060, 0.0, z + 0.04 * (fbm(c.P, 0.03, 8, 3) - 0.5))
        c.mix((foot * 0.65).astype(np.float32), lin(0.11, 0.085, 0.055), 0.72)
        hand = np.zeros(z.shape, np.float32)
        hand = np.maximum(hand, sstep(0.085, 0.02, np.linalg.norm(c.P - np.float32((0.0, -0.05, 0.605)), axis=-1) + 0.03 * (fbm(c.P, 0.02, 9, 3) - 0.5)).astype(np.float32))
        c.mix(hand * 0.6, lin(0.13, 0.10, 0.06), 0.56)
        klib.dust(c, 0.8, 0.49)
        groove = sstep(0.0012, 0.0004, np.abs(z - 0.4815)) * c.of('lid')
        c.h -= (groove * 0.0006).astype(np.float32)
    elif c.of('bag'):
        cr = fbm(c.P, 0.011, 11, 4, (1.6, 1.6, 0.6))
        c.h += ((cr - 0.5) * 0.0065).astype(np.float32)
        c.rough += ((fbm(c.P, 0.02, 12, 3) - 0.5) * 0.25).astype(np.float32)
    elif c.of('well'):
        c.mix((sstep(0.45, 0.7, fbm(c.P, 0.02, 13, 3)) * 0.6).astype(np.float32), lin(0.09, 0.065, 0.03), 0.5)


SPEC = dict(make=make, surfs=SURFS, paint=paint, res=2048, limit=3000, box=(0.30, 0.25, 0.62), seed=71,
            collision=[((-0.150, -0.125, 0.0), (0.150, 0.125, 0.618))],
            notes='swing-top kitchen bin with a liner, modelled by script; scuffs, drips and hand dirt painted',
            sizes='0.30 x 0.25 x 0.62 m as the brief asks')

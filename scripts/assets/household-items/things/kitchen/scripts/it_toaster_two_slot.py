"""a brushed steel two-slot toaster, used: scorched top, fingered sides, crumbs, its cord up to the wall behind.
Follows refs/photos/g_kitchen/l141614110 (steel body, black base, knobs on a counter against the wall) and
work/refs/toaster_1.jpg (two-slot proportions, lever at one end)."""
import math, os
import numpy as np
import klib, lib, common
from lib import V, sstep, fbm, spline
from klib import lin
from common import Surf

CX = -0.012       # body centre: the lever and knob stick out on the right
TOP = 0.181
SLOTS = (-0.030, 0.030)
SURFS = dict(common.SURFS,
             brushed=Surf('Metal032', 0.3, lin(0.56, 0.55, 0.52), contrast=0.0, rough=0.33, rough_var=0.0, metal=1.0, bump=0.0),
             inner=Surf('Metal032', 0.2, lin(0.09, 0.07, 0.05), contrast=1.0, rough=0.55, metal=1.0, bump=0.4),
             crumb=Surf('Paper001', 0.03, lin(0.36, 0.21, 0.08), contrast=2.0, rough=0.85, bump=1.6))


def make(m):
    body = [(0.220, 0.142, 0.030, 0.0165), (0.226, 0.149, 0.033, 0.021), (0.229, 0.153, 0.035, 0.060), (0.229, 0.153, 0.035, 0.152),
            (0.227, 0.150, 0.034, 0.165), (0.222, 0.143, 0.031, 0.174), (0.212, 0.133, 0.027, 0.1795), (0.202, 0.124, 0.023, TOP)]
    m.loft('shell', [m.rrect(CX, 0, w, h, r, z, segs=6) for w, h, r, z in body], 'brushed', smooth=50)
    outer = [(p[0], p[1]) for p in m.rrect(CX, 0, 0.202, 0.124, 0.023, TOP, segs=6)]
    holes = [[(p[0], p[1]) for p in m.rrect(CX - 0.004, y, 0.146, 0.033, 0.010, TOP, segs=3)] for y in SLOTS]
    m.planar('lid', outer, 'brushed', (0, 0, TOP), (1, 0, 0), (0, 1, 0), holes=holes)
    for i, y in enumerate(SLOTS):
        m.loft(f'slot{i}', [m.rrect(CX - 0.004, y, w, h, r, z, segs=3) for w, h, r, z in
                            ((0.146, 0.033, 0.010, TOP), (0.141, 0.028, 0.0085, TOP - 0.0035), (0.139, 0.027, 0.008, 0.105))],
               'inner', cap=(0, 0, 1), smooth=50)
        for side in (-0.0095, 0.0095):
            for x in (-0.045, -0.005, 0.035):
                m.rod(f'wire{i}', (CX + x, y + side, 0.105), (CX + x + 0.01, y + side, 0.174), 0.0007, 'steel', segs=4, caps=False)
    # black base with feet
    m.loft('base', [m.rrect(CX, 0, w, h, r, z, segs=6) for w, h, r, z in
                    ((0.214, 0.138, 0.028, 0.004), (0.226, 0.150, 0.033, 0.0065), (0.228, 0.152, 0.034, 0.016), (0.221, 0.143, 0.030, 0.0185))],
           'plastic_black', smooth=50)
    for sx in (-0.085, 0.085):
        for sy in (-0.052, 0.052):
            m.lathe('foot', (CX + sx, sy, 0), (0, 0, 1), [(0.0085, 0.0), (0.0095, 0.0015), (0.0095, 0.0048)], 'plastic_black', segs=10)
    # right end: black cheek, lever slot, lever, browning knob, cancel button
    end = CX + 0.2290 / 2
    m.box('cheek', (end - 0.004, -0.040, 0.030), (end + 0.0035, 0.040, 0.160), 'plastic_black', bevel=0.0016)
    m.box('track', (end + 0.0034, -0.0045, 0.078), (end + 0.0040, 0.0045, 0.150), 'inner', bevel=0.0002, skip='-x')
    m.box('lever_stem', (end + 0.0035, -0.0028, 0.130), (end + 0.012, 0.0028, 0.136), 'steel', bevel=0.0006, skip='-x')
    m.box('lever', (end + 0.0115, -0.022, 0.1255), (end + 0.0255, 0.022, 0.1405), 'plastic_black', bevel=0.0038)
    kx, ky = CX + 0.050, -0.153 / 2
    m.lathe('knob_skirt', (kx, ky + 0.0012, 0.058), (0, -1, 0), [(0.0172, 0.0), (0.0172, 0.0030), (0.0160, 0.0042), (0.0, 0.0042)], 'steel', segs=24)
    m.lathe('knob', (kx, ky - 0.0028, 0.058), (0, -1, 0), [(0.0128, 0.0), (0.0130, 0.0015), (0.0120, 0.0115), (0.0104, 0.0133), (0.0, 0.0135)], 'plastic_black', segs=20)
    m.box('knob_mark', (kx - 0.0012, ky - 0.0172, 0.0615), (kx + 0.0012, ky - 0.0158, 0.0690), 'plastic_white', bevel=0.0003, skip='+y')
    m.lathe('cancel', (kx - 0.040, ky + 0.0010, 0.047), (0, -1, 0), [(0.0075, 0.0), (0.0075, 0.0040), (0.0064, 0.0052), (0.0, 0.0054)], 'plastic_black', segs=16)
    # cord: out of the back of the base, a lazy loop on the counter, up the splashback to the plug
    path = spline([(CX + 0.060, 0.072, 0.0115), (CX + 0.064, 0.090, 0.0060), (CX + 0.055, 0.108, 0.0033), (CX + 0.015, 0.104, 0.0033),
                   (CX - 0.030, 0.088, 0.0033), (CX - 0.072, 0.092, 0.0033), (CX - 0.090, 0.108, 0.0050), (CX - 0.086, 0.116, 0.030),
                   (CX - 0.074, 0.117, 0.070), (CX - 0.062, 0.117, 0.112), (CX - 0.052, 0.124, 0.140), (CX - 0.048, 0.129, 0.172), (CX - 0.048, 0.1295, 0.190)], 5)
    m.tube('cord', path, 0.0033, 'plastic_black', segs=7, smooth=60)
    px = CX - 0.048
    m.box('plug', (px - 0.012, 0.119, 0.188), (px + 0.012, 0.1400, 0.214), 'plastic_black', bevel=0.004, skip='+y')
    # crumbs on the counter and a few on the lid
    rng = np.random.default_rng(5)
    spots = [(rng.uniform(-0.12, 0.10), -0.079 - abs(rng.normal(0, 0.011))) for _ in range(16)] + [(rng.normal(-0.11, 0.008), rng.normal(-0.075, 0.008)) for _ in range(9)]
    spots += [(CX + rng.uniform(-0.085, 0.07), rng.choice((-1, 1)) * rng.uniform(0.0, 0.006)) for _ in range(9)]
    spots += [(CX + rng.uniform(-0.11, 0.115), -0.076 - abs(rng.normal(0.004, 0.006))) for _ in range(18)]
    spots += [(rng.normal(0.104, 0.006), rng.uniform(-0.085, -0.02)) for _ in range(6)]
    for i, (x, y) in enumerate(spots):
        z0 = TOP if abs(y) < 0.02 else 0.0
        r = float(rng.uniform(0.0010, 0.0026)) * (1.5 if i % 7 == 0 else 1.0)
        a = rng.uniform(0, 6.28)
        pts = [V(x + r * math.cos(a + k * 2.1) * rng.uniform(0.7, 1.4), y + r * math.sin(a + k * 2.1) * rng.uniform(0.7, 1.4), z0) for k in range(3)]
        apex = V(x, y, z0 + r * rng.uniform(0.55, 0.9))
        _tet(m, f'crumb{i}', pts, apex)


def _tet(m, name, base, apex):
    s = m._solid(name, 'crumb', 'body', 0)
    s.normal_mode = 1.0
    for k in range(3):
        a, b = base[k], base[(k + 1) % 3]
        tri = [a, b, apex]
        if np.cross(b - a, apex - a) @ ((a + b + apex) / 3 - (sum(base) + apex) / 4) < 0:
            tri = [b, a, apex]
        key = f'{s.name}|{k}'
        e = tri[1] - tri[0]; S = lib.norm(e); n = lib.norm(np.cross(e, tri[2] - tri[0])); T = np.cross(n, S)
        st = [((p - tri[0]) @ S, (p - tri[0]) @ T) for p in tri]
        lo = np.min(st, 0); st = [(p[0] - lo[0], p[1] - lo[1]) for p in st]
        w, h = np.max(st, 0)
        o = tri[0] + lo[0] * S + lo[1] * T

        def fn(ss, tt, o=o, S=S, T=T, n=n):
            return o + ss[..., None] * S + tt[..., None] * T, np.broadcast_to(n, ss.shape + (3,))
        m.charts[key] = lib.Chart(key, s, max(w, 1e-4), max(h, 1e-4), fn)
        s.tri.append(tri); s.st.append(st); s.ch.append(key); s.mats.append('crumb')
    m._done(s)


_cv = {}
TEAM = klib.TEAM
EXT = os.path.join(klib.KIT, 'refs_c1', 'surfaces')     # copies of CC0 scans, logged in refs_c1/sources.tsv
# file, metres the picture covers (Metal009: front/surfaces/manifest.csv; the two masks: chosen, a print is about 18 mm wide)
SCAN = dict(grain=(os.path.join(TEAM, 'front', 'surfaces', 'Metal009', 'Metal009_4K-JPG_Roughness.jpg'), 0.5),
            finger=(os.path.join(EXT, 'Fingerprints002_1K-PNG_Opacity.png'), 0.20),
            smear=(os.path.join(EXT, 'SurfaceImperfections002_1K-JPG_Opacity.jpg'), 0.30))
_img = {}


def take(key, s, t, off=(0.0, 0.0)):
    """the scan's grey at metres (s along the picture's rows, t up), wrapping."""
    path, size = SCAN[key]
    if key not in _img:
        a = klib.build.load_px(path)[..., 0]
        k = max(1, a.shape[0] // 2048)
        _img[key] = a.reshape(a.shape[0] // k, k, a.shape[1] // k, k).mean((1, 3))[..., None]
    return lib.bilinear(_img[key], s / size + off[0], t / size + off[1])[..., 0]


def paint(c):
    x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
    if c.of('shell', 'lid'):
        if 'front' not in _cv:
            items = [('Oswald.ttf', 'CANCEL', 0.030, 0.006, 0.0084, 0.036)]
            for k, a in enumerate((225, 270, 315, 45, 90, 135)):
                items.append(('Oswald.ttf', str(k + 1), 0.070 + 0.0245 * math.sin(math.radians(a)), 0.030 - 0.003 + 0.0245 * math.cos(math.radians(a)), 0.0098, 0.015))
            _cv['front'] = klib.canvas(0.100, 0.058, items, 8000)
        ink = klib.stamp(_cv['front'], x - (CX + 0.050 - 0.070), z - 0.028) * (c.N[..., 1] < -0.9)
        # straight brush grain, along s (round the body and along the lid): the scan's own lines
        g = take('grain', c.s, c.t) - 0.0
        g = g - float(_img['grain'].mean())
        c.rough += np.clip(g * 0.85, -0.09, 0.09).astype(np.float32)
        c.alb *= (1.0 + np.clip(g * 0.22, -0.035, 0.035))[..., None]
        c.h += np.clip(g * 0.00004, -0.000006, 0.000006).astype(np.float32)
        # fingerprints where a hand goes (lever end, knob, top front edge, the long sides): roughness only
        near = np.zeros(z.shape, np.float32)
        for p, r in (((0.102, -0.02, 0.135), 0.055), ((0.060, -0.077, 0.095), 0.045), ((0.01, -0.077, 0.150), 0.040),
                     ((-0.080, -0.077, 0.100), 0.040), ((-0.112, 0.0, 0.110), 0.045), ((0.02, 0.077, 0.130), 0.050)):
            d = np.linalg.norm(c.P - np.float32(p), axis=-1)
            near = np.maximum(near, sstep(r, r * 0.35, d).astype(np.float32))
        fp = sstep(0.16, 0.62, take('finger', c.s, c.t, (0.13, 0.41)))
        c.rough += (0.20 * fp * near * (1.0 - 0.6 * sstep(0.165, 0.178, z))).astype(np.float32)
        # wiped smears and splashes over everything, lower sides more: roughness only
        sm = take('smear', c.s, c.t, (0.37, 0.11))
        c.rough += (np.clip(sm * 1.3, 0, 1) * (0.07 + 0.06 * sstep(0.09, 0.02, z))).astype(np.float32)
        grease = sstep(0.42, 0.72, fbm(c.P, 0.03, 21, 4)) * sstep(0.07, 0.02, z)
        c.rough += (0.10 * grease).astype(np.float32)
        c.mix((grease * 0.14).astype(np.float32), lin(0.21, 0.13, 0.045), None, 0.6)
        # browned round the slots: thin straw film, darker only at the hot ends of the openings
        d = np.full(z.shape, 1.0, np.float32)
        for sy in SLOTS:
            q = np.maximum(np.abs(x - (CX - 0.004)) - 0.062, 0)
            d = np.minimum(d, np.sqrt(q * q + (y - sy) ** 2))
        heat = sstep(0.040, 0.016, d + (fbm(c.P, 0.016, 31, 4) - 0.5) * 0.022) * sstep(TOP - 0.010, TOP - 0.001, z)
        c.mix((heat * 0.62).astype(np.float32), lin(0.30, 0.16, 0.045), 0.40, 0.8)
        burnt = sstep(0.023, 0.017, d + (fbm(c.P, 0.006, 32, 3) - 0.5) * 0.012) * sstep(TOP - 0.003, TOP, z) * sstep(-0.05, 0.05, x)
        c.mix((burnt * 0.75).astype(np.float32), lin(0.085, 0.047, 0.022), 0.55, 0.5)
        klib.dust(c, 0.2, 0.17)
        c.mix((ink * 0.85).astype(np.float32), lin(0.05, 0.045, 0.04), 0.5, 0.0)
        seam = sstep(0.0011, 0.0004, np.abs(z - 0.160)) * (c.N[..., 2] < 0.6)
        c.h -= (seam * 0.0004).astype(np.float32)
    elif c.of('slot'):
        c.mix(sstep(0.17, 0.11, z) * 0.7, lin(0.035, 0.025, 0.016), 0.75, 0.3)
        c.mix(sstep(0.6, 0.75, fbm(c.P, 0.005, 33, 3)) * 0.6, lin(0.13, 0.07, 0.025), 0.7, 0.0)
    elif c.of('wire'):
        c.mix(np.full(z.shape, 0.6, np.float32), lin(0.12, 0.09, 0.06), 0.5)
    elif c.of('base', 'cheek', 'foot', 'lever', 'knob', 'cancel', 'plug', 'cord'):
        dull = sstep(0.4, 0.65, fbm(c.P, 0.02, 41, 4))
        c.mix(dull.astype(np.float32) * 0.18, lin(0.09, 0.08, 0.065), 0.65)
        if c.of('knob_skirt'):
            c.metal[:] = 1.0
        if c.of('lever') and c.name != 'lever_stem':
            c.rough -= 0.16 * sstep(0.02, 0.006, np.abs(y)).astype(np.float32)          # polished by the thumb
        if False:
            if 'dial' not in _cv:
                items = [('Oswald.ttf', 'CANCEL', 0.040, 0.047, 0.0062, 0.04)]
                for k, a in enumerate((215, 270, 325, 35, 90, 145)):
                    items.append(('Oswald.ttf', str(k + 1), 0.040 + 0.0215 * math.sin(math.radians(a)), 0.026 - 0.003 + 0.0215 * math.cos(math.radians(a)), 0.0068, 0.01))
                _cv['dial'] = klib.canvas(0.080, 0.056, items, 8000)
            ink = klib.stamp(_cv['dial'], y + 0.040, z - 0.030) * (c.N[..., 0] > 0.9)
            c.mix(ink * 0.8, lin(0.45, 0.44, 0.4), 0.55)
        klib.dust(c, 0.8)
    elif c.of('crumb'):
        h = fbm(c.P, 0.006, 51, 2)
        c.alb *= (0.55 + 0.9 * h)[..., None]


SPEC = dict(make=make, surfs=SURFS, paint=paint, res=2048, limit=4000, box=(0.26, None, None), seed=21, fonts=('oswald',),
            notes='two-slot brushed steel toaster modelled by script: slots with guard wires, black base, lever, browning knob, cord and plug, crumbs; brush grain, fingerprints and smears from CC0 scans as roughness, browning at the slots painted',
            sizes='body 0.229 x 0.153 x 0.181 m, chosen to fit the 0.26 x 0.18 x 0.20 limit (usual two-slot size, not measured); cord ends 0.14 behind the middle, 0.20 above the counter as the brief asks')

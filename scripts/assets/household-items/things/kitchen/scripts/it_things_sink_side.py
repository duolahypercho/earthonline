"""beside the sink: washing-up liquid, hand soap pump, a sponge worn thin, a dish brush, a wrung cloth.
Follows refs/photos/g_kitchen/l141614100 (soap pump and wooden brush behind the basin), c25480823 (bottle and soap at
the sink, cloth over the edge) and c33633769 (bottles crowded by the basin)."""
import math
import numpy as np
import klib, lib, common
from lib import V, sstep, fbm, spline
from klib import lin, rot
from common import Surf, ring

DET = (0.031, 0.088); DYAW = 21.0; SOAP = (-0.040, 0.174); SPONGE = (0.027, -0.035); SYAW = 76.0
SURFS = dict(common.SURFS,
             det=Surf('Plastic010', 0.3, lin(0.36, 0.40, 0.055), rough=0.34, bump=0.5),
             detcap=Surf('Plastic010', 0.3, lin(0.60, 0.58, 0.50), rough=0.42, bump=0.5),
             soap=Surf('Porcelain002', 0.25, lin(0.48, 0.44, 0.35), contrast=0.6, rough=0.29, bump=0.3),
             sponge=Surf('Ground054', 0.09, lin(0.50, 0.32, 0.045), contrast=0.8, rough=0.85, bump=1.6),
             bristle=Surf('fine_grained_wood', 0.12, lin(0.40, 0.29, 0.14), contrast=1.6, rough=0.7, bump=0.8),
             cloth=Surf('Fabric030', 0.11, lin(0.30, 0.34, 0.36), contrast=0.9, rough=0.9, bump=1.4))


def turned(p, c, yaw):
    r = rot(yaw)
    return [V(c[0], c[1], 0) + r @ q for q in p]


def make(m):
    # washing-up liquid: an oval squeeze bottle
    prof = [(0.036, 0.022, 0.0), (0.0405, 0.0255, 0.006), (0.0415, 0.026, 0.045), (0.035, 0.0235, 0.095), (0.0385, 0.0245, 0.135),
            (0.0395, 0.025, 0.163), (0.033, 0.022, 0.186), (0.018, 0.0165, 0.203), (0.0125, 0.0125, 0.209), (0.0125, 0.0125, 0.214)]
    m.loft('det_body', [turned(ring(24, a, b, z), DET, DYAW) for a, b, z in prof], 'det', smooth=55)
    m.lathe('det_cap', (*DET, 0.212), (0, 0, 1), [(0.0126, 0.0), (0.0150, 0.0015), (0.0142, 0.018), (0.0120, 0.022), (0.0052, 0.0225), (0.0046, 0.031), (0.0032, 0.033), (0.0, 0.0332)], 'detcap', segs=18)
    # hand soap with a pump, spout toward the basin and a little to the front
    m.lathe('soap_body', (*SOAP, 0), (0, 0, 1), [(0.0300, 0.0), (0.0338, 0.004), (0.0348, 0.05), (0.0336, 0.108), (0.0300, 0.122),
            (0.0185, 0.132), (0.0150, 0.136), (0.0150, 0.141)], 'soap', segs=26, smooth=50)
    m.lathe('pump_collar', (*SOAP, 0.139), (0, 0, 1), [(0.0151, 0.0), (0.0176, 0.0015), (0.0176, 0.015), (0.0158, 0.0175), (0.0055, 0.018), (0.0050, 0.040), (0.0, 0.0402)], 'steel', segs=18)
    d = V(math.cos(math.radians(-28)), math.sin(math.radians(-28)), 0)
    top = V(*SOAP, 0.179)
    m.lathe('pump_head', tuple(top), (0, 0, 1), [(0.0062, 0.0), (0.0100, 0.0015), (0.0105, 0.0105), (0.0086, 0.013), (0.0, 0.0132)], 'steel', segs=16)
    m.tube('pump_spout', spline([top + V(0, 0, 0.0065), top + d * 0.024 + V(0, 0, 0.0070), top + d * 0.040 + V(0, 0, 0.0045), top + d * 0.046 + V(0, 0, -0.004)], 4),
           0.0034, 'steel', segs=8, smooth=60)
    # sponge worn thin, scouring side up, one corner torn and the middle dished
    rings = []
    rng = np.random.default_rng(3)
    for i, (w, h, r, z) in enumerate(((0.090, 0.058, 0.010, 0.0), (0.095, 0.063, 0.012, 0.003), (0.096, 0.064, 0.012, 0.011),
                                      (0.095, 0.063, 0.012, 0.0125), (0.094, 0.062, 0.012, 0.0172), (0.089, 0.057, 0.011, 0.0196), (0.060, 0.036, 0.008, 0.0180))):
        pts = m.rrect(0, 0, w, h, r, z, segs=5)
        out = []
        for p in pts:
            bite = math.exp(-((p[0] - 0.048) ** 2 + (p[1] - 0.032) ** 2) / 0.00022)
            wav = 0.0016 * math.sin(p[0] * 190 + 1.3) * math.cos(p[1] * 230)
            q = V(p[0] * (1 - 0.14 * bite), p[1] * (1 - 0.22 * bite), p[2] + (wav if 0 < i else 0) * (z > 0.004) - 0.004 * bite * (z > 0.004))
            out.append(q)
        rings.append(turned(out, SPONGE, SYAW))
    m.loft('sponge', rings, 'sponge', cap=(0, 0, 1), smooth=55)
    # dish brush, bristles down
    head = V(-0.040, 0.066, 0.0); hd = lib.norm(V(0.10, -1.0, 0))
    m.lathe('brush_head', tuple(head + V(0, 0, 0.0185)), (0, 0, 1), [(0.020, 0.0), (0.0305, 0.002), (0.0325, 0.008), (0.0308, 0.0145), (0.024, 0.018), (0.0, 0.0195)], 'wood', segs=22, smooth=55)
    m.lathe('brush_band', tuple(head + V(0, 0, 0.0235)), (0, 0, 1), [(0.0327, 0.0), (0.0334, 0.001), (0.0330, 0.006), (0.0320, 0.0068)], 'steel', segs=22)
    path = spline([head + hd * 0.028 + V(0, 0, 0.0275), head + hd * 0.060 + V(0, 0, 0.0250), head + hd * 0.100 + V(0, 0, 0.0165), head + hd * 0.150 + V(0, 0, 0.0080)], 4)
    sec = [(0.0105 * math.cos(2 * math.pi * k / 10), 0.0068 * math.sin(2 * math.pi * k / 10)) for k in range(10)]
    n = len(path)
    m.sweep('brush_handle', path, sec, 'wood', scale=[0.72 + 0.34 * sstep(0.35, 0.9, i / (n - 1)) - 0.25 * sstep(0.93, 1.0, i / (n - 1)) for i in range(n)], smooth=60)
    under = list(range(70))
    for k in under:
        a = k * 2.39996; rr = 0.0285 * math.sqrt((k + 0.5) / 70)
        base = head + V(rr * math.cos(a), rr * math.sin(a), 0.0195)
        splay = 0.3 + 1.0 * (rr / 0.0285) ** 2 + rng.uniform(-0.12, 0.3)
        tip = V(base[0] + math.cos(a + rng.uniform(-0.3, 0.3)) * 0.016 * splay, base[1] + math.sin(a + rng.uniform(-0.3, 0.3)) * 0.016 * splay, 0.0 if splay < 1.15 else rng.uniform(0.0, 0.004))
        m.sweep(f'tuft', [base, base * 0.45 + tip * 0.55 + V(0, 0, -0.0015), tip],
                [(0.0021 * math.cos(2 * math.pi * j / 3), 0.0021 * math.sin(2 * math.pi * j / 3)) for j in range(3)], 'bristle', caps=False, scale=[1.0, 0.8, 0.28], up=(1, 0, 0), smooth=60)
    # the cloth, wrung and put down: a twisted roll with one loose end lying flat
    path = spline([V(-0.054, -0.157, 0), V(-0.028, -0.176, 0), V(0.004, -0.175, 0), V(0.032, -0.160, 0), V(0.053, -0.153, 0)], 8)
    n = len(path); rings = []
    for i, p in enumerate(path):
        t = lib.norm(path[min(i + 1, n - 1)] - path[max(i - 1, 0)])
        side = lib.norm(np.cross(V(0, 0, 1), t))
        s = i / (n - 1)
        R = 0.0205 * (0.5 + 0.5 * math.sin(math.pi * (0.06 + 0.86 * s)) ** 0.5) * (1 + 0.09 * math.sin(s * 13))
        pts = []
        for k in range(20):
            th = 2 * math.pi * k / 20
            lobe = 1 + 0.25 * math.sin(3 * th + s * 10.5) + 0.07 * math.sin(5 * th - s * 11 + 2)
            a = R * 1.12 * lobe * math.cos(th); b = R * 0.80 * lobe * math.sin(th)
            pts.append(p + side * a + V(0, 0, max(R * 0.74 + b, 0.0)))
        rings.append(pts)
    m.loft('cloth_roll', rings, 'cloth', flip=False, cap=tuple(lib.norm(path[-1] - path[-2])), smooth=55)
    m._cap(m.solids[-1], 'cap0', rings[0], tuple(-lib.norm(path[1] - path[0])))
    m._done(m.solids[-1])
    flap = []
    for i in range(7):
        v = i / 6
        row = []
        for j in range(8):
            u = j / 7
            x = -0.074 + 0.052 * u + 0.012 * v - 0.006 * math.sin(v * 3)
            y = -0.160 + 0.010 * u - 0.060 * v + 0.0025 * math.sin(u * 9 + v * 4)
            z = 0.0016 + max(0.0, 0.016 * (1 - v * 2.6)) + 0.0035 * max(0.0, math.sin(u * 8 + v * 5)) * min(1, v * 2) + 0.006 * sstep(0.8, 1.0, v) * sstep(0.65, 1.0, u)
            row.append(V(x, y, z))
        flap.append(row)
    m.patch('cloth_flap', flap, 'cloth', flip=True)


_cv = {}


def paint(c):
    x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
    if c.of('det_body'):
        if 'det' not in _cv:
            _cv['det'] = klib.canvas(0.062, 0.084, [('LibreFranklin.ttf', 'SUNNY', 0.031, 0.060, 0.0210, 0.058), ('EBGaramond.ttf', 'dish liquid', 0.031, 0.044, 0.0140, 0.058),
                                    ('LibreFranklin.ttf', 'lemon  cuts grease', 0.031, 0.028, 0.0076, 0.058), ('LibreFranklin.ttf', '709 ml', 0.031, 0.009, 0.0062, 0.04)])
        r = rot(-DYAW)
        q = (c.P - np.float32((*DET, 0))) @ r.T.astype(np.float32)
        lx = q[..., 0] + 0.031; lz = z - 0.042
        inside = (np.minimum(np.minimum(lx, 0.062 - lx), np.minimum(lz, 0.084 - lz)) > 0.0) & (q[..., 1] < -0.006)
        white = lin(0.62, 0.60, 0.50) * (0.92 + 0.14 * fbm(c.P, 0.02, 3, 3)[..., None])
        ell = ((lx - 0.031) / 0.040) ** 2 + ((lz - 0.092) / 0.030) ** 2
        col = np.where(((ell < 1.0))[..., None], lin(0.62, 0.45, 0.04), white)
        ink = klib.stamp(_cv['det'], lx, lz)
        col = col + (lin(0.033, 0.07, 0.035) - col) * ink[..., None]
        c.alb = np.where(inside[..., None], col, c.alb).astype(np.float32)
        c.rough = np.where(inside, 0.45, c.rough).astype(np.float32)
        c.h += inside * 0.00012
        level = sstep(0.088, 0.086, z + 0.001 * fbm(c.P, 0.01, 4, 2))
        c.alb *= (1 - 0.12 * level * (~inside))[..., None]
        peel = sstep(0.57, 0.68, fbm(c.P, 0.007, 5, 4)) * inside * (sstep(0.058, 0.044, z) + sstep(0.11, 0.124, z))
        c.mix(np.clip(peel, 0, 1).astype(np.float32), lin(0.45, 0.40, 0.28), 0.8)
        drip = sstep(0.66, 0.74, fbm(c.P, 0.008, 6, 3, (1, 1, 0.14))) * sstep(0.12, 0.17, z)
        c.mix(drip.astype(np.float32) * 0.6, lin(0.30, 0.30, 0.04), 0.26)
        c.mix((sstep(0.5, 0.72, fbm(c.P, 0.022, 41, 4)) * 0.45).astype(np.float32), lin(0.19, 0.16, 0.06), 0.56)
        klib.dust(c, 1.6, 0.17)
        klib.grime_foot(c, 0.0, 1.2)
    elif c.of('det_cap'):
        c.mix(sstep(0.222, 0.232, z) * 0.7, lin(0.34, 0.33, 0.07), 0.3)           # dried soap at the spout
        c.mix(sstep(0.55, 0.75, fbm(c.P, 0.006, 8, 3)) * 0.4, lin(0.25, 0.2, 0.11), 0.55)
    elif c.of('soap_body'):
        c.mix(sstep(0.74, 0.8, fbm(c.P, 0.002, 9, 2)).astype(np.float32) * 0.6, lin(0.12, 0.08, 0.05), 0.5)
        scum = (1 - sstep(0.004, 0.03, z + 0.02 * (fbm(c.P, 0.014, 10, 3) - 0.5)))
        c.mix(scum.astype(np.float32) * 0.6, lin(0.33, 0.29, 0.2), 0.6)
        smear = sstep(0.5, 0.72, fbm(c.P, 0.016, 11, 4)) * sstep(0.07, 0.12, z)
        c.rough += 0.22 * smear.astype(np.float32)
        band = (sstep(0.040, 0.0412, z) - sstep(0.0435, 0.0447, z)) + (sstep(0.094, 0.0952, z) - sstep(0.0975, 0.0987, z))
        c.mix(np.clip(band, 0, 1).astype(np.float32), lin(0.07, 0.10, 0.17))
    elif c.of('pump'):
        c.mix(sstep(0.45, 0.72, fbm(c.P, 0.006, 12, 3)).astype(np.float32) * 0.55, lin(0.45, 0.43, 0.36), 0.62, 0.15)   # lime scale
    elif c.of('sponge'):
        pore = sstep(0.62, 0.72, fbm(c.P, 0.0028, 13, 2))
        green = sstep(0.0119, 0.0124, z - 0.0016 * np.sin(x * 40))
        yellow = 1 - green
        c.mix((pore * yellow * 0.75).astype(np.float32), lin(0.17, 0.09, 0.012), 0.9)
        c.h -= (pore * 0.0005).astype(np.float32)
        pad = lin(0.040, 0.095, 0.045) * (0.6 + 0.9 * fbm(c.P, 0.0011, 14, 2)[..., None])
        c.alb = np.where(green[..., None] > 0.5, pad, c.alb).astype(np.float32)
        c.rough = np.where(green > 0.5, 0.9, c.rough).astype(np.float32)
        c.h += ((fbm(c.P, 0.0011, 14, 2) - 0.5) * 0.0005 * green).astype(np.float32)
        d = np.hypot(x - SPONGE[0], y - SPONGE[1])
        c.mix((sstep(0.034, 0.012, d + 0.02 * (fbm(c.P, 0.012, 15, 3) - 0.5)) * green * 0.55).astype(np.float32), lin(0.11, 0.115, 0.07))    # worn pale middle
        c.mix((sstep(0.45, 0.7, fbm(c.P, 0.02, 16, 4)) * 0.45).astype(np.float32), lin(0.17, 0.11, 0.045))        # old food colour
    elif c.of('brush_head', 'brush_handle'):
        c.mix((sstep(0.42, 0.68, fbm(c.P, 0.018, 17, 4)) * 0.55).astype(np.float32), lin(0.08, 0.055, 0.032), 0.5)
        c.mix((sstep(0.70, 0.78, fbm(c.P, 0.0025, 18, 3)) * 0.6).astype(np.float32), lin(0.03, 0.022, 0.015), 0.7)
    elif c.of('brush_band'):
        c.mix((sstep(0.4, 0.7, fbm(c.P, 0.005, 19, 3)) * 0.7).astype(np.float32), lin(0.20, 0.13, 0.06), 0.6, 0.5)
    elif c.of('tuft'):
        c.alb *= (0.6 + 0.8 * fbm(c.P, 0.004, 20, 2))[..., None]
        c.mix(sstep(0.009, 0.0, z).astype(np.float32) * 0.5, lin(0.16, 0.10, 0.045), 0.6)
    elif c.of('cloth'):
        u = x * 0.94 + y * 0.34; v = y * 0.94 - x * 0.34
        if c.of('cloth_roll'):                  # the weave goes round with the twist
            u = c.t + c.s * 0.75; v = c.s - c.t * 0.45
            twist = np.sin((c.s - c.t * 0.85) * 2 * math.pi / 0.031)
            c.h += (twist * 0.0016).astype(np.float32)
            c.alb *= (1 - 0.16 * sstep(-0.3, -0.95, twist))[..., None]
        stripe = lambda a: ((np.mod(a, 0.021) < 0.0036).astype(np.float32) + 0.6 * ((np.mod(a - 0.0065, 0.021) < 0.0014)))
        k = np.clip(stripe(u) + stripe(v + 0.35 * z), 0, 1)
        c.mix(k * 0.65, lin(0.33, 0.085, 0.06))
        c.alb *= (0.82 + 0.3 * fbm(c.P, 0.03, 22, 4))[..., None]
        c.mix((sstep(0.56, 0.68, fbm(c.P, 0.014, 23, 4)) * 0.55).astype(np.float32), lin(0.17, 0.12, 0.055))
        c.h += ((fbm(c.P, 0.004, 24, 3) - 0.5) * 0.0012).astype(np.float32)


SPEC = dict(make=make, surfs=SURFS, paint=paint, res=2048, limit=5000, box=(0.16, 0.45, None), seed=31, fonts=('librefranklin', 'ebgaramond'),
            notes='washing-up liquid, soap pump, worn sponge, wooden dish brush and a wrung checked cloth, modelled by script; invented label',
            sizes='liquid bottle 0.083 x 0.245 m, soap bottle 0.07 x 0.192 m, sponge 0.096 x 0.064 x 0.02 m, brush 0.18 m: usual retail sizes, chosen (not measured)')

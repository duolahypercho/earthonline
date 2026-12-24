"""on a cutting board: the end of a loaf, one slice off it, a bread knife, crumbs, half an onion and its skins.
Follows refs/photos/g_kitchen/c9612857 (worn butcher block: how a used board reads) and work/refs/toaster_1.jpg
(the crumb and crust of a cut slice)."""
import math
import numpy as np
import klib, lib, common
from lib import V, sstep, fbm, spline
from klib import lin, rot
from common import Surf
from it_toaster_two_slot import _tet

LOAF = (-0.176, 0.026); LYAW = -20.0; LL = 0.100; LW = 0.112; LH = 0.078
SLICE = (0.012, 0.030); SYAW = 24.0
ONION = (0.122, 0.031); TILT = 34.0
SURFS = dict(common.SURFS,
             crust=Surf('Ground054', 0.14, lin(0.36, 0.17, 0.045), contrast=0.8, rough=0.68, bump=0.7),
             crumbface=Surf('Fabric030', 0.09, lin(0.70, 0.55, 0.29), contrast=0.35, rough=0.88, bump=0.8),
             crumb=Surf('Paper001', 0.03, lin(0.55, 0.36, 0.15), contrast=2.0, rough=0.86, bump=1.6),
             onion=Surf('Porcelain002', 0.2, lin(0.62, 0.60, 0.44), contrast=0.3, rough=0.36, bump=0.3),
             skin=Surf('Paper001', 0.06, lin(0.33, 0.15, 0.045), contrast=3.0, rough=0.45, bump=1.4))


def section(n=30, w=LW, h=LH):
    """the loaf's cross section (across, up), flat underneath, domed and a little overhanging on top."""
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n - math.pi / 2
        c, s = math.cos(t), math.sin(t)
        y = w / 2 * math.copysign(abs(c) ** 0.68, c)
        z = h * (0.40 + (0.60 if s > 0 else 0.40) * math.copysign(abs(s) ** (0.78 if s > 0 else 0.45), s))
        if 0.0 < z / h < 0.42:
            y *= 0.93 + 0.07 * sstep(0.26, 0.42, z / h)
        pts.append((y, z))
    return pts


SEC = section()


def loaf_frame(p):
    return V(*LOAF, 0) + rot(LYAW) @ V(*p)


def make(m):
    rng = np.random.default_rng(7)
    rings = []
    for k, (x, sy, sz) in enumerate(((0.0, 0.30, 0.42), (0.004, 0.55, 0.62), (0.012, 0.75, 0.79), (0.025, 0.89, 0.91), (0.045, 0.98, 0.99),
                                     (0.066, 1.0, 1.0), (0.085, 0.985, 0.975), (0.097, 0.975, 0.965), (LL, 0.945, 0.945))):
        pts = []
        for i, (y, z) in enumerate(SEC):
            lump = 1 + (0.035 * math.sin(i * 1.7 + k * 2.3) + 0.03 * math.sin(i * 0.6 - k * 1.1) if 0 < k < 7 else 0)
            zz = LH * 0.40 + (z - LH * 0.40) * sz * lump
            pts.append(loaf_frame((x, y * sy * lump, max(zz, 0.0) if z > 0.008 else 0.0)))
        rings.append(pts)
    m.loft('loaf', rings, 'crust', cap=None, smooth=60)
    for nm, r, d in (('loaf_tip', rings[0], -1), ('loaf_face', rings[-1], 1)):
        s = m._solid(nm, 'crust' if d < 0 else 'crumbface', 'body', 0)
        m._cap(s, 'cap', r, tuple(rot(LYAW) @ V(d, 0, 0)))
        s.normal_mode = 1.0; m._done(s)
    # one slice lying flat beside it
    out = [(x, y - LH * 0.46) for x, y in [(a, b) for a, b in SEC]]
    R = rot(SYAW)

    def slab(k, z):
        pts = []
        for i, (a, b) in enumerate(out):
            w = 1 + 0.030 * math.sin(i * 1.9) * math.sin(i * 0.55 + 1) + 0.014 * math.sin(i * 3.3)
            pts.append(V(*SLICE, 0) + R @ V(a * k * w * 0.92, b * k * w * 0.92, z + (0.0016 * sstep(0.0, 0.05, a) * (z > 0.002))))
        return pts
    m.loft('slice_edge', [slab(0.985, 0.0), slab(1.0, 0.002), slab(1.0, 0.0112), slab(0.993, 0.0122)], 'crust', smooth=55)
    s = m._solid('slice_top', 'crumbface', 'body', 0)
    m._cap(s, 'cap', slab(0.993, 0.0122), (0, 0, 1))
    s.normal_mode = 1.0; m._done(s)
    # bread knife lying along the front: blade out to the left, wooden handle to the right
    a = math.radians(4.5); A = V(math.cos(a), math.sin(a), 0); B = V(-math.sin(a), math.cos(a), 0)
    tip = V(-0.150, -0.072, 0.0)

    def kp(u, v, z):
        return tip + A * u + B * v + V(0, 0, z)
    zb = lambda u: 0.0006 + 0.0078 * u / 0.200
    spine = [(0.004, 0.004), (0.014, 0.012), (0.032, 0.0158), (0.100, 0.0165), (0.200, 0.0165)]
    edge = [(0.200, -0.0165)]
    u = 0.196
    while u > 0.030:
        edge += [(u - 0.0035, -0.0142), (u - 0.0070, -0.0165)]
        u -= 0.0105
    edge += [(0.016, -0.0125), (0.004, -0.004), (0.0, 0.0)]
    outline = spine + edge
    slope = lib.norm(A + V(0, 0, 0.0078 / 0.200))
    m.planar('blade', outline, 'steel', tuple(kp(0, 0, zb(0) + 0.0008)), tuple(slope), tuple(B))
    low = [kp(p[0], p[1], zb(p[0]) - 0.0008) for p in outline]
    high = [kp(p[0], p[1], zb(p[0]) + 0.0008) for p in outline]
    m.loft('blade_edge', [low, high], 'steel', smooth=30, flip=True)
    sec = [(0.0142 * math.copysign(abs(math.cos(t)) ** 0.7, math.cos(t)), 0.0090 * math.copysign(abs(math.sin(t)) ** 0.7, math.sin(t))) for t in (2 * math.pi * k / 14 for k in range(14))]
    path = [kp(0.198, 0, 0.0092), kp(0.204, 0, 0.0092), kp(0.235, 0, 0.0092), kp(0.270, -0.0008, 0.0092), kp(0.305, -0.0016, 0.0092), kp(0.314, -0.0018, 0.0092)]
    m.sweep('handle', path, sec, 'wood_dark', scale=[0.82, 0.94, 0.88, 0.96, 1.02, 0.78], smooth=55)
    for i, u in enumerate((0.222, 0.257, 0.291)):
        m.lathe(f'rivet{i}', tuple(kp(u, -0.0006, 0.0160)), (0, 0, 1), [(0.0038, 0.0), (0.0038, 0.0022), (0.0030, 0.0031), (0.0, 0.0032)], 'alu', segs=10)
    # half an onion, cut face up and tipped toward the room
    ax = lib.norm(rot(28) @ V(0, -math.sin(math.radians(TILT)), math.cos(math.radians(TILT))))
    prof = [(0.006, -0.0005), (0.019, 0.003), (0.030, 0.011), (0.0358, 0.022), (0.0372, 0.034)]
    e1 = lib.norm(np.cross(V(1, 0, 0), ax)); e2 = np.cross(ax, e1)
    zmin = min((ax * h + (e1 * math.cos(t) + e2 * math.sin(t)) * r)[2] for r, h in prof for t in np.linspace(0, 6.283, 60))
    origin = V(*ONION, -zmin)
    m.lathe('onion_skin', tuple(origin), tuple(ax), prof + [(0.0352, 0.0355)], 'skin', segs=32, smooth=55)
    m.lathe('onion_cut', tuple(origin), tuple(ax), [(0.0352, 0.0355), (0.022, 0.0362), (0.010, 0.0368), (0.0, 0.0372)], 'onion', segs=32, smooth=60)
    # pressed out of round under the knife
    for s in [q for q in m.solids if q.name.startswith(('onion_skin', 'onion_cut'))]:
        def press(P, o=origin):
            d = P - o
            u, v = d @ e1, d @ e2
            wob = 0.035 * np.sin(3 * np.arctan2(v, u) + 1.0)
            return P + np.multiply.outer(u * (0.07 + wob), e1) + np.multiply.outer(v * (-0.05 + wob), e2)
        s.tri = [list(press(np.array(t))) for t in s.tri]
        pts = np.array(s.tri).reshape(-1, 3)
        s.lo, s.hi = pts.min(0), pts.max(0)
        for key, ch in m.charts.items():
            if ch.solid is s:
                def fn(ss, tt, f=ch.fn, press=press):
                    P, N = f(ss, tt)
                    return press(P), N
                ch.fn = fn
        s.pressed = True
    for nm, h0, pts in (('tuft', 0.0355, [(0, 0, 0), (0.004, 0.002, 0.006), (0.010, 0.004, 0.009)]),):
        base = origin + ax * h0 + e1 * 0.030
        m.sweep(nm, [base + ax * p[2] + e1 * p[0] + e2 * p[1] for p in pts], [(0.0016, 0), (0, 0.0012), (-0.0016, 0), (0, -0.0012)], 'skin', scale=[1.3, 0.8, 0.2], smooth=50, up=tuple(e2))
    ONION_F.update(o=origin + ax * 0.036, ax=ax, e1=e1, e2=e2)
    # skins pulled off and left: thin curled flakes
    for i, (cx, cy, yaw, w, h) in enumerate(((0.164, -0.030, 25, 0.034, 0.024), (0.076, -0.018, -40, 0.026, 0.017), (0.168, 0.062, 80, 0.022, 0.030))):
        R = rot(yaw)
        rows = []
        for j in range(5):
            v = j / 4
            row = []
            for k in range(6):
                u = k / 5
                taper = 1 - 0.55 * abs(v - 0.5) * 2 * u
                z = 0.0004 + 0.010 * max(0.0, u - 0.35) ** 2 + 0.006 * (v - 0.5) ** 2 + 0.0008 * math.sin(u * 9 + v * 7) ** 2
                row.append(V(cx, cy, 0) + R @ V((u - 0.5) * w, (v - 0.5) * h * taper, z))
            rows.append(row)
        m.patch(f'flake{i}', rows, 'skin')
    # crumbs, thick where the knife went through
    spots = [(rng.normal(-0.052, 0.018), rng.normal(0.000, 0.020)) for _ in range(34)] + [(rng.uniform(-0.17, 0.17), rng.uniform(-0.092, 0.085)) for _ in range(26)]
    k = 0
    for x, y in spots:
        if (abs(x - SLICE[0]) < 0.046 and abs(y - SLICE[1]) < 0.040) or math.hypot(x - ONION[0], y - ONION[1]) < 0.040 or abs(x) > 0.186 or abs(y) > 0.092:
            continue
        if x < -0.075 and y > -0.035:
            continue
        r = float(rng.uniform(0.0008, 0.0024)) * (1.8 if k % 9 == 0 else 1.0)
        a0 = rng.uniform(0, 6.28)
        pts = [V(x + r * math.cos(a0 + j * 2.1) * rng.uniform(0.7, 1.4), y + r * math.sin(a0 + j * 2.1) * rng.uniform(0.7, 1.4), 0.0) for j in range(3)]
        _tet(m, f'crumb{k}', pts, V(x, y, r * rng.uniform(0.6, 1.0)))
        k += 1


ONION_F = {}


def holes(c, y, z):
    """open crumb: small and a few big holes."""
    q = np.stack([y, z, y * 0], -1).astype(np.float32)
    small = sstep(0.56, 0.66, fbm(q, 0.0030, 101, 2))
    big = sstep(0.66, 0.71, fbm(q * np.float32((1.0, 1.5, 1.0)), 0.0100, 102, 3))
    return np.clip(small * 0.55 + big, 0, 1).astype(np.float32)


def crumb_face(c, u, v, d, skin=1.0):
    """u, v across the face; d = distance in from the crust."""
    h = holes(c, u, v)
    c.mix(h * 0.75, lin(0.34, 0.21, 0.08), 0.9)
    c.h -= (h * 0.0022).astype(np.float32)
    c.mix((sstep(0.5, 0.75, fbm(c.P, 0.02, 131, 3)) * 0.3).astype(np.float32), lin(0.74, 0.62, 0.36))
    c.h += ((fbm(c.P, 0.0022, 103, 3) - 0.5) * 0.0006).astype(np.float32)
    d = d / skin
    golden = sstep(0.011, 0.003, d)
    c.mix((golden * 0.55).astype(np.float32), lin(0.45, 0.27, 0.09))
    crust = sstep(0.0042, 0.0024, d + 0.0022 * (fbm(c.P, 0.006, 104, 3) - 0.5))
    c.mix(crust.astype(np.float32), lin(0.21, 0.085, 0.022), 0.62)


def inset(y, z, sec):
    d = np.full(y.shape, 9.0, np.float32)
    for (ay, az), (by, bz) in zip(sec, sec[1:] + sec[:1]):
        ey, ez = by - ay, bz - az
        t = np.clip(((y - ay) * ey + (z - az) * ez) / max(ey * ey + ez * ez, 1e-12), 0, 1)
        d = np.minimum(d, np.hypot(y - ay - t * ey, z - az - t * ez))
    return d.astype(np.float32)


def paint(c):
    x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
    if c.name in ('loaf', 'loaf_tip', 'slice_edge'):
        c.alb *= (0.55 + 0.95 * fbm(c.P, 0.032, 105, 4))[..., None]
        dark = sstep(0.050, 0.078, z) if c.name != 'slice_edge' else 0 * z
        c.mix((dark * 0.55).astype(np.float32), lin(0.19, 0.075, 0.018), 0.55)
        flour = sstep(0.55, 0.74, fbm(c.P, 0.009, 106, 4)) * sstep(0.048, 0.072, z) * sstep(0.62, 0.72, fbm(c.P, 0.0014, 107, 2) + 0.12)
        c.mix((flour * 0.85).astype(np.float32), lin(0.66, 0.60, 0.46), 0.95)
        pale = sstep(0.028, 0.006, z)
        c.mix((pale * 0.5).astype(np.float32), lin(0.55, 0.36, 0.14))
        q = (c.P - np.float32(loaf_frame((0, 0, 0)))) @ rot(LYAW).astype(np.float32)
        ear = np.exp(-((q[..., 1] - 0.012 + 0.22 * q[..., 0]) / 0.0055) ** 2) * sstep(0.055, 0.068, z) * (c.name == 'loaf')
        c.mix((ear * 0.75).astype(np.float32), lin(0.52, 0.33, 0.12), 0.82)
        blister = sstep(0.62, 0.74, fbm(c.P, 0.0042, 132, 3))
        c.mix((blister * 0.45).astype(np.float32), lin(0.16, 0.06, 0.012), 0.5)
        burn = sstep(0.55, 0.70, fbm(c.P, 0.017, 133, 4)) * sstep(0.028, 0.062, z)
        c.mix((burn * 0.6).astype(np.float32), lin(0.12, 0.045, 0.012), 0.6)
        crack = sstep(0.035, 0.0, np.abs(fbm(c.P, 0.014, 134, 3) - 0.5)) * sstep(0.04, 0.066, z)
        c.mix((crack * 0.5).astype(np.float32), lin(0.55, 0.36, 0.14), 0.85)
        c.h += ((fbm(c.P, 0.011, 108, 4) - 0.5) * 0.0042 + blister * 0.0006 - crack * 0.0008 - ear * 0.0022).astype(np.float32)
    elif c.name == 'loaf_face':
        q = (c.P - np.float32(loaf_frame((LL, 0, 0)))) @ rot(LYAW).astype(np.float32)
        u, v = q[..., 1], q[..., 2]
        sec = [(a * 0.945, LH * 0.40 + (b - LH * 0.40) * 0.945 if b > 0.008 else 0.0) for a, b in SEC]
        crumb_face(c, u, v, inset(u, v, sec))
    elif c.name == 'slice_top':
        q = (c.P - np.float32((*SLICE, 0))) @ rot(SYAW).astype(np.float32)
        u, v = q[..., 0], q[..., 1]
        sec = [(a * 0.904, (b - LH * 0.46) * 0.904) for a, b in SEC]
        uneven = (fbm(c.P, 0.011, 181, 3) - 0.5) * 0.0026 + (fbm(c.P, 0.0035, 182, 2) - 0.5) * 0.0014
        crumb_face(c, u + 0.3, v, np.maximum(inset(u, v, sec) + uneven, 0) * 1.0, 0.52)
    elif c.of('crumb'):
        c.alb *= (0.55 + 0.9 * fbm(c.P, 0.006, 51, 2))[..., None]
    elif c.of('blade'):
        brush = fbm(c.P, 0.0016, 111, 3, (0.05, 1.0, 1.0))
        c.rough += ((brush - 0.5) * 0.2).astype(np.float32)
        c.mix((sstep(0.62, 0.74, fbm(c.P, 0.009, 112, 4)) * 0.55).astype(np.float32), lin(0.22, 0.17, 0.09), 0.55, 0.3)
        c.mix((sstep(0.74, 0.8, fbm(c.P, 0.0028, 113, 3)) * 0.6).astype(np.float32), lin(0.5, 0.36, 0.16), 0.8, 0.0)   # crumbs stuck
    elif c.of('handle'):
        c.mix((sstep(0.4, 0.68, fbm(c.P, 0.022, 114, 4)) * 0.55).astype(np.float32), lin(0.26, 0.14, 0.06), 0.66)     # grey-brown where washed
        c.mix((sstep(0.72, 0.8, fbm(c.P, 0.0025, 115, 3, (0.3, 1, 1))) * 0.5).astype(np.float32), lin(0.04, 0.025, 0.015), 0.6)
    elif c.of('rivet'):
        c.mix((sstep(0.4, 0.7, fbm(c.P, 0.003, 116, 3)) * 0.6).astype(np.float32), lin(0.22, 0.17, 0.09), 0.55, 0.5)
    elif c.of('onion_cut'):
        q = c.P - np.float32(ONION_F['o'])
        u = q @ np.float32(ONION_F['e1']); v = q @ np.float32(ONION_F['e2'])
        th = np.arctan2(v, u)
        rim = 0.0352 * (1 + 0.035 * np.sin(3 * th + 1.0))
        ue, ve = u / 1.07, v / 0.95
        c.mix(np.ones(u.shape, np.float32), lin(0.66, 0.64, 0.45), 0.30)                      # the wet pale flesh
        c.alb *= (0.90 + 0.18 * fbm(c.P, 0.006, 136, 3))[..., None]
        # five boundaries, so six layers, the outer ones thickest; each line is broken and pressed its own way
        for i, (k, ox, oy, sq) in enumerate(((0.30, 0.0062, 0.0030, 0.24), (0.43, 0.0042, 0.0022, -0.14), (0.57, 0.0030, -0.0006, 0.10),
                                             (0.72, 0.0006, 0.0012, -0.06), (0.86, 0.0, 0.0, 0.02))):
            r = np.hypot((ue - ox) * (1 + sq), (ve - oy) * (1 - sq))
            wave = (fbm(c.P, 0.017, 150 + i, 2) - 0.5) * 0.0032
            d = r + wave - k * rim
            width = 0.00050 + 0.0012 * fbm(c.P, 0.010, 160 + i, 2) ** 2
            line = np.exp(-(d / width) ** 2)
            strength = np.clip((fbm(c.P, 0.008, 170 + i, 3) - 0.24) * 3.2, 0.12, 1)
            c.mix((line * strength).astype(np.float32), lin(0.33, 0.35, 0.17), 0.34)
            c.h -= (line * strength * 0.00035).astype(np.float32)
            # each layer has its own milkiness
            c.alb *= (1 + (0.07 if i % 2 else -0.05) * sstep(width, -width, d) * fbm(c.P, 0.014, 190 + i, 2))[..., None].astype(np.float32)
        # two growing points at the heart, not a bullseye
        for hx, hy, hr, st in ((0.0085, 0.0052, 0.0042, 0.8), (0.0020, -0.0004, 0.0031, 0.6)):
            d = np.hypot((ue - hx) * 1.25, ve - hy) + (fbm(c.P, 0.006, 195, 2) - 0.5) * 0.0016
            c.mix((sstep(hr, hr * 0.45, d) * 0.45).astype(np.float32), lin(0.50, 0.50, 0.21))
            c.mix((np.exp(-((d - hr) / 0.0005) ** 2) * st * 0.6).astype(np.float32), lin(0.38, 0.40, 0.22), 0.34)
        # fibres running out from the root
        fib = fbm(np.stack([th * 0.012, np.hypot(ue, ve) * 0.12, th * 0], -1).astype(np.float32), 0.0016, 196, 2)
        c.alb *= (0.93 + 0.14 * fib)[..., None].astype(np.float32)
        c.mix(sstep(rim - 0.0022, rim - 0.0006, np.hypot(ue, ve)).astype(np.float32), lin(0.30, 0.13, 0.05), 0.55)
        c.mix((sstep(0.5, 0.75, fbm(c.P, 0.016, 123, 4)) * 0.3).astype(np.float32), lin(0.52, 0.43, 0.22), 0.5)    # drying patches
        c.rough += 0.14 * sstep(0.45, 0.7, fbm(c.P, 0.009, 124, 3)).astype(np.float32)
    elif c.of('onion_skin', 'flake', 'tuft'):
        q = c.P - np.float32(ONION_F['o'])
        u = q @ np.float32(ONION_F['e1']); v = q @ np.float32(ONION_F['e2'])
        a = np.arctan2(v, u)
        streak = fbm(np.stack([a * 0.035, z * 0.12, a * 0], -1).astype(np.float32), 0.0022, 124, 3)
        c.alb *= (0.45 + 1.15 * streak)[..., None]
        c.mix((sstep(0.62, 0.74, fbm(c.P, 0.012, 125, 3)) * 0.6).astype(np.float32), lin(0.56, 0.42, 0.18), 0.42)
        c.h += ((streak - 0.5) * 0.0006).astype(np.float32)


SPEC = dict(make=make, surfs=SURFS, paint=paint, res=2048, limit=3000, box=(0.38, 0.19, None), seed=61,
            notes='cut loaf end and one slice, serrated bread knife with a riveted wooden handle, crumbs, half an onion and its skins, all modelled by script',
            sizes='loaf 0.10 long x 0.11 x 0.08 m, knife 0.31 m, onion 0.074 m: chosen as common sizes (not measured); origin at the height of the board top')

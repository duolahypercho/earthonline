"""Downpipe and gas meter (one texture set). Wall plane y = 0 (model frame). blender -b ... --python services.py"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import *

D, P, Z, BR, K, F, G, ME = ('paintmetal:painted-metal', 'pipe:metal', 'zinc:metal', 'brass:metal', 'dark:painted-metal',
                            'face:painted-metal', 'glass:clear-glass', 'paintmetal:painted-metal')

# ---------------------------------------------------------------- downpipe, 2 x 3 in
DW, DD, DY = 0.076, 0.051, -0.040


def dsec(m, w, d, r=0.008):
    """rounded rectangle with two shallow flutes on the front and back faces. a = depth, b = width."""
    base = [(p[0], p[1]) for p in m.rrect(0, 0, d, w, r, 0, 2)]
    out = []
    for i, a in enumerate(base):
        b = base[(i + 1) % len(base)]
        out.append(a)
        if abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) > w * 0.5 and m.lod == 0:
            s = 1 if a[0] > 0 else -1
            for t, dep in ((0.20, 0), (0.27, 0.0028), (0.34, 0), (0.66, 0), (0.73, 0.0028), (0.80, 0)):
                out.append((a[0] - s * dep, a[1] + (b[1] - a[1]) * t))
    return out


def dense(path, n=6):
    P_ = [V(*p) for p in path]
    out = []
    for a, b in zip(P_[:-1], P_[1:]):
        out += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[:-1]]
    return np.array(out + [P_[-1]])


def make_pipe(m):
    sec = dsec(m, DW, DD)
    stem = dense([(0, DY, -1.165), (0.002, DY, -0.35), (-0.002, DY, 0.45), (0.001, DY, 1.02)], 9)
    m.sweep('pipe', stem, sec, D, up=(0, 1, 0), smooth=50.0)
    big = dsec(m, DW + 0.005, DD + 0.005, 0.010)
    # top: an offset of two bends to the gutter under the eave
    m.sweep('elbow', dense([(0.001, DY, 0.985), (0.001, DY, 1.06), (0.001, -0.052, 1.10), (0.001, -0.135, 1.205), (0.001, -0.158, 1.245), (0.001, -0.16, 1.30)], 2), big, D, up=(0, 1, 0), smooth=50.0)
    # shoe: kicks the water out at the foot
    m.sweep('shoe', dense([(0, DY, -1.13), (0, DY, -1.20), (0, -0.050, -1.232), (0, -0.098, -1.268), (0, -0.132, -1.282)], 3), big, D, up=(0, 1, 0), smooth=50.0, caps=False)
    m.sweep('shoein', dense([(0, -0.132, -1.282), (0, -0.098, -1.268)], 1), dsec(m, DW - 0.004, DD - 0.004), K, up=(0, 1, 0), caps=True, collide=False)
    for z, nm in ((-0.34, 'seam'), (0.985, 'seamtop')):
        m.sweep(nm, [(0, DY, z), (0, DY, z + 0.045)], big, D, up=(0, 1, 0), smooth=50.0, collide=False)
        for x in (-0.02, 0.022):
            dome(m, 'rivet', (x, DY - DD / 2 - 0.0026, z + 0.022), 0.0038, Z)
    for k, (z, tilt) in enumerate(((0.62, 0.8), (-0.78, -1.7))):
        front = DY - DD / 2 - 0.0016
        s0 = m.box('strapfront', (-DW / 2 - 0.006, front - 0.0022, z - 0.013), (DW / 2 + 0.006, front, z + 0.013), Z, bevel=0.0008)
        m.turn(s0, (0, 1, 0), tilt, (0, front, z))
        for side in (-1, 1):
            x = side * (DW / 2 + 0.0035)
            m.box('strapside', (x - 0.0016, front - 0.002, z - 0.013 + side * tilt * 0.0007), (x + 0.0016, -0.003, z + 0.013 + side * tilt * 0.0007), Z, bevel=0.0007)
            m.box('strapear', (x - 0.001, -0.004, z - 0.013 + side * tilt * 0.0007), (x + side * 0.024, -0.0005, z + 0.013 + side * tilt * 0.0007), Z, bevel=0.0009)
            dome(m, 'strapscrew', (x + side * 0.014, -0.004, z + side * tilt * 0.0007), 0.006, Z, segs=8)

    def knock(Q):
        R = np.array(Q, float)
        y, z, x = R[..., 1], R[..., 2], R[..., 0]
        front = np.clip((DY - y) / (DD / 2), 0, 1)
        R[..., 1] = y + 0.012 * front * np.exp(-((z + 0.98) / 0.055) ** 2) * np.exp(-((x - 0.012) / 0.03) ** 2)
        return R
    m.warp(knock, [s for s in m.solids if s.name.startswith('pipe')])


def paint_pipe(c):
    x, y, z = xyz(c)
    if c.mat.startswith('dark'):
        return
    if c.mat.startswith('zinc'):
        c.mix(sstep(0.4, 0.75, c.noise(0.012, 3)) * 0.55, DIRT, rough=0.65, metal=0.3)
        rustbloom(c, 0.8 * sstep(0.35, 0.65, c.noise(0.03, 4)), size=0.006)
        return
    c.alb[:] = np.asarray(c.alb) * np.float32(1.08)          # painted like a pale wall
    fade(c, 0.13, 0.25)
    dust(c, 0.85)
    c.mix(sstep(0.3, 0.9, c.noise(0.05, 5, 3, (1.5, 1.5, 0.15))) * 0.22, DIRT)    # rain tracks
    grime(c, 1.3, 0.40, floor=-1.30)
    for zz, i in ((0.62, 0), (-0.78, 1), (-0.34, 2), (0.985, 3)):
        c.mix(streak(c, (-0.04, 0.044, 0.01, -0.02)[i], zz - 0.012, 0.007, 0.16, 7 + i) * 0.45, srgb8(108, 84, 60))
    c.h += (sstep(0.57, 0.585, c.noise(0.014, 11, 3)) * 0.0002).astype(np.float32)
    dent = c.near((0.012, DY - DD / 2, -0.98), 0.055, 0.6, 12)
    chips(c, dent + (1 - sstep(-1.28, -1.16, z)), old=srgb8(150, 152, 148), size=0.007)
    rustbloom(c, (1 - sstep(-1.285, -1.23, z)) * 0.9 + dent * 0.25, size=0.007)


# ---------------------------------------------------------------- gas meter
MX, MY = 0.0, -0.150
OD = 0.0334                      # 1 in pipe
RX = -0.235                      # supply riser


def make_meter(m):
    def rr(w, h, r, y, cz=0.53, cx=0.0):
        return [V(p[0], y, p[1]) for p in m.rrect(cx, cz, w, h, r, 0, 4)]
    # body: two die-cast halves with a flange, 0.28 x 0.34, measured against the 1 in pipe
    m.loft('case', [rr(0.262, 0.318, 0.050, MY + 0.092), rr(0.272, 0.330, 0.056, MY + 0.010), rr(0.296, 0.352, 0.060, MY + 0.008),
                    rr(0.296, 0.352, 0.060, MY - 0.008), rr(0.272, 0.330, 0.056, MY - 0.010), rr(0.262, 0.320, 0.052, MY - 0.062), rr(0.228, 0.288, 0.042, MY - 0.078)],
           D, cap=(0, -1, 0), flip=False, smooth=45.0)
    m.loft('caseback', [rr(0.262, 0.318, 0.050, MY + 0.092), rr(0.10, 0.12, 0.03, MY + 0.093)], D, cap=(0, 1, 0), flip=True)
    for x, z in ((-0.137, 0.53), (0.137, 0.53), (-0.11, 0.69), (0.11, 0.69), (-0.11, 0.37), (0.11, 0.37)):
        dome(m, 'casebolt', (x, MY - 0.008, z), 0.0095, Z)
    m.box('plate', (-0.072, MY - 0.0815, 0.425), (0.052, MY - 0.078, 0.490), Z, bevel=0.0012, collide=False)
    for x in (-0.062, 0.042):
        dome(m, 'platepin', (x, MY - 0.0815, 0.457), 0.004, K)
    # index box and its clear cover
    yi = MY - 0.078
    m.loft('indexbox', [rr(0.236, 0.158, 0.028, yi, 0.615), rr(0.232, 0.154, 0.028, yi - 0.030, 0.615), rr(0.214, 0.136, 0.020, yi - 0.033, 0.615)], D, cap=(0, -1, 0))
    m.box('face', (-0.098, yi - 0.0355, 0.557), (0.098, yi - 0.033, 0.673), F, bevel=0.0012, collide=False)
    for k, (cx, cz, r) in enumerate(DIALS):
        m.lathe(f'boss{k}', (cx, yi - 0.0355, cz), (0, -1, 0), [(0.0042, 0), (0.0035, 0.004), (0, 0.0045)], K, segs=10, collide=False, detail=1)
        a = DIAL_AT[k]
        nd = m.box(f'needle{k}', (cx - 0.0010, yi - 0.0392, cz - 0.003), (cx + 0.0010, yi - 0.0378, cz + r * 0.85), K, bevel=0.0003, collide=False, detail=1)
        m.turn(nd, (0, 1, 0), a, (cx, yi - 0.0385, cz))
    m.loft('cover', [rr(0.228, 0.150, 0.026, yi - 0.030, 0.615), rr(0.222, 0.144, 0.026, yi - 0.052, 0.615), rr(0.200, 0.124, 0.018, yi - 0.058, 0.615)], G, cap=(0, -1, 0))
    for x in (-0.105, 0.105):
        m.lathe('seal', (x, yi - 0.030, 0.680), (0, -1, 0), [(0.010, 0), (0.009, 0.006), (0, 0.007)], 'brass:metal', segs=10, collide=False)

    def pipe(name, path, mat=P, r=OD / 2):
        m.tube(name, dense(path, 3), r, mat, segs=12)

    def union(name, at, axis, r=0.028, h=0.034):
        a = V(*at); d = V(*axis)
        m.lathe(name, tuple(a - d * h / 2), tuple(d), [(r * 0.75, 0), (r, 0.004), (r, h - 0.004), (r * 0.75, h)], P, segs=6, smooth=20.0, collide=False)
    # supply: out of the ground, valve, regulator, over into the left boss
    pipe('riser', [(RX, MY, 0.0), (RX + 0.003, MY, 0.20), (RX, MY, 0.36)])
    union('u0', (RX, MY, 0.20), (0, 0, 1))
    m.lathe('valve', (RX, MY, 0.355), (0, 0, 1), [(0.020, 0), (0.030, 0.012), (0.030, 0.048), (0.020, 0.062)], P, segs=14)
    wing = m.box('wing', (RX - 0.035, MY - 0.052, 0.376), (RX + 0.035, MY - 0.040, 0.394), P, bevel=0.003)
    m.turn(wing, (0, 1, 0), 68.0, (RX, MY - 0.046, 0.385))
    m.lathe('wingstem', (RX, MY - 0.026, 0.385), (0, -1, 0), [(0.012, 0), (0.012, 0.016), (0, 0.017)], P, segs=8, collide=False)
    pipe('toreg', [(RX, MY, 0.415), (RX, MY, 0.62)])
    union('u1', (RX, MY, 0.45), (0, 0, 1))
    m.lathe('regulator', (RX, MY - 0.028, 0.655), (0, -1, 0), [(0.030, -0.028), (0.066, -0.008), (0.078, 0.004), (0.078, 0.018), (0.070, 0.022), (0.052, 0.042), (0.026, 0.050), (0.0, 0.052)], D, segs=28)
    for i in range(6):
        t = 2 * math.pi * i / 6 + 0.3
        dome(m, 'regbolt', (RX + 0.071 * math.cos(t), MY - 0.050, 0.655 + 0.071 * math.sin(t)), 0.0065, Z, segs=6)
    m.tube('regvent', [(RX - 0.045, MY - 0.052, 0.625), (RX - 0.052, MY - 0.070, 0.612), (RX - 0.052, MY - 0.072, 0.585)], 0.0075, P, segs=8, collide=False)
    pipe('overin', [(RX, MY, 0.685), (RX, MY, 0.755), (RX + 0.018, MY, 0.773), (-0.095, MY, 0.775), (-0.078, MY, 0.757), (-0.076, MY, 0.70)])
    union('u2', (-0.076, MY, 0.726), (0, 0, 1), 0.034, 0.042)
    # outlet: up from the right boss and back through the wall
    pipe('out', [(0.076, MY, 0.70), (0.076, MY, 0.83), (0.076, MY + 0.015, 0.858), (0.076, MY + 0.04, 0.866), (0.076, -0.004, 0.866)])
    union('u3', (0.076, MY, 0.726), (0, 0, 1), 0.034, 0.042)
    m.lathe('wallring', (0.076, 0.0, 0.866), (0, -1, 0), [(0.040, 0), (0.036, 0.006), (0.019, 0.010)], Z, segs=18)
    for x in (-0.076, 0.076):
        m.lathe('neck', (x, MY, 0.688), (0, 0, 1), [(0.030, 0), (0.028, 0.020), (0.022, 0.024)], D, segs=16, collide=False)
    # conduit beside it, two clips and a box
    cx = 0.215
    m.tube('conduit', dense([(cx, -0.016, 0.0), (cx + 0.004, -0.016, 0.60), (cx, -0.016, 1.10), (cx - 0.012, -0.016, 1.135), (cx - 0.012, -0.003, 1.155)], 5), 0.0107, P, segs=10)
    for z in (0.28, 0.92):
        m.box('clip', (cx - 0.024, -0.031, z - 0.008), (cx + 0.028, -0.027, z + 0.008), Z, bevel=0.001, collide=False)
        dome(m, 'clipscrew', (cx + 0.022, -0.031, z), 0.0048, Z)
        m.box('clipfoot', (cx + 0.016, -0.030, z - 0.008), (cx + 0.028, -0.0005, z + 0.008), Z, bevel=0.001, collide=False)
    m.box('jbox', (cx - 0.033, -0.046, 0.50), (cx + 0.040, -0.001, 0.595), D, bevel=0.006)
    m.tube('wire', dense([(cx, -0.035, 0.515), (cx - 0.03, -0.07, 0.44), (0.10, MY - 0.02, 0.33), (0.02, MY - 0.085, 0.385), (0.0, MY - 0.079, 0.43)], 5), 0.0038, K, segs=6, collide=False)


DIALS = [(-0.062, 0.643, 0.019), (-0.021, 0.643, 0.019), (0.020, 0.643, 0.019), (0.061, 0.643, 0.019), (-0.045, 0.590, 0.017), (0.0, 0.590, 0.017)]
DIAL_AT = [68.0, -22.0, 112.0, 201.0, -8.0, 92.0]


def paint_meter(c):
    x, y, z = xyz(c)
    if c.of('face'):
        for k, (cx, cz, r) in enumerate(DIALS):
            d = np.hypot(x - cx, z - cz)
            ang = np.arctan2(z - cz, x - cx)
            ring = 1 - sstep(0.0004, 0.0009, np.abs(d - r))
            tick = (1 - sstep(0.05, 0.09, np.abs(((ang / (2 * math.pi) * 10) % 1) - 0.5))) * (d > r * 0.72) * (d < r)
            c.mix(np.maximum(ring, tick) * 0.9, srgb8(30, 30, 30))
        c.mix(sstep(0.5, 0.8, c.noise(0.03, 3)) * 0.25, srgb8(196, 182, 140))
        c.mix((1 - sstep(0.557, 0.575, z)) * 0.4, DUST)
        return
    if c.mat.startswith('glass'):
        c.mix(np.clip(sstep(0.62, 0.8, c.noise(0.01, 4)) * 0.5 + (1 - sstep(0.54, 0.57, z)) * 0.6 + np.clip(c.N[..., 2], 0, 1) * 0.7, 0, 1), DUST, rough=0.6)
        return
    if c.of('needle', 'boss', 'wire'):
        return
    if c.mat.startswith('brass'):
        c.alb[:] = srgb8(140, 44, 36)          # tamper seals
        return
    pipe = c.mat.startswith('pipe')
    fade(c, 0.14, 0.12)
    dust(c, 0.95)
    c.mix(sstep(0.35, 0.95, c.noise(0.05, 5, 3, (1.4, 1.4, 0.2))) * 0.2, DIRT)
    c.h += (sstep(0.57, 0.6, c.noise(0.009, 6, 3)) * 0.00025).astype(np.float32)
    grime(c, 1.2, 0.26)
    if pipe or c.mat.startswith('zinc'):
        unions = sum(c.near((ux, MY, uz), 0.045, 0.7, 20 + i) for i, (ux, uz) in enumerate(((RX, 0.20), (RX, 0.385), (RX, 0.45), (-0.076, 0.726), (0.076, 0.726))))
        foot = 1 - sstep(0.02, 0.13, z)
        chips(c, unions + foot + 0.35 * sstep(0.5, 0.7, c.noise(0.05, 7)), old=srgb8(120, 112, 96), size=0.008)
        rustbloom(c, unions * 0.8 + foot, size=0.008)
    else:
        chips(c, (1 - sstep(0.355, 0.40, z)) + c.near((0.13, MY - 0.06, 0.69), 0.05, 0.6, 8), size=0.006)
        rustbloom(c, c.near((-0.11, MY - 0.01, 0.37), 0.035, 0.6, 9) + c.near((0.11, MY - 0.01, 0.37), 0.022, 0.6, 10), size=0.006)
        for i, (bx, bz) in enumerate(((-0.137, 0.53), (0.137, 0.53), (-0.11, 0.37))):
            c.mix(streak(c, bx, bz - 0.01, 0.006, 0.09, 11 + i) * 0.45, srgb8(116, 82, 54))


box_pipe = [((-0.05, -0.171, -1.30), (0.05, 0.0, 1.30))]
box_meter = [((-0.32, -0.25, 0.0), (0.155, -0.05, 0.80)), ((0.19, -0.05, 0.0), (0.256, 0.0, 1.16)), ((0.055, -0.17, 0.80), (0.10, 0.0, 0.89))]

run('wall_services', [
    spec('downpipe', make_pipe, paint_pipe, box_pipe,
         'modelled from scratch: fluted rectangular downpipe with a top offset elbow, a shoe, two screwed straps, a dent at foot height; painted like a wall',
         dict(section='2 x 3 in (76 x 51 mm), https://ameristainroofing.com/2x3-downspout-versus-3x4-downspout-size-capacity-uses/ (search summary)',
              length='2.58 m drop: the storey heights in refs/REFS.md [A] are 2.59-2.74 m'),
         dict(run_out_of_plumb_mm=2, dent_mm=12, strap_tilt_deg=[0.8, -1.7]), 'services.py', 'centre of the back on the wall plane, mid height', scans=['rust']),
    spec('gas_meter', make_meter, paint_meter, box_meter,
         'modelled from scratch: residential diaphragm meter with index box and clear cover, riser with valve and regulator, outlet into the wall, conduit, clips and a box; no printing',
         dict(body='0.296 x 0.352 m, measured on refs c_details c46569758 (CC BY-SA 3.0, look only) against its pipe taken as 1 in',
              pipe='33.4 mm outside (1 in nominal pipe size, https://en.wikipedia.org/wiki/Nominal_Pipe_Size)', regulator='0.156 m: not found'),
         dict(riser_out_of_plumb_mm=3, conduit_out_of_plumb_mm=4), 'services.py', 'ground level on the wall plane, under the middle of the meter', scans=['rust']),
])

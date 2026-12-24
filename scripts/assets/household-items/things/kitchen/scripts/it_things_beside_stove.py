"""beside the stove: a stoneware crock of utensils, salt shaker and pepper mill, two spice jars, a stained spoon rest
with a wooden spoon on it, a quilted pot holder with a burnt corner.
Follows refs/photos/g_kitchen/c25480823 (utensil pot and things crowded beside the range) and l141614110 (shakers
and mills beside the burners)."""
import math
import numpy as np
import klib, lib, common
from lib import V, sstep, fbm, spline
from klib import lin, rot
from common import Surf, ring, spoon

CROCK = (-0.092, 0.118); SALT = (0.040, 0.168); PEP = (0.122, 0.150); J1 = (0.138, 0.062); J2 = (0.068, 0.070)
REST = (0.082, -0.098); RYAW = 74.0; HOLD = (-0.084, -0.122); HYAW = 13.0
SURFS = dict(common.SURFS,
             crock=Surf('Porcelain002', 0.25, lin(0.052, 0.105, 0.125), contrast=1.0, rough=0.27, bump=0.6),
             white=Surf('Porcelain002', 0.25, lin(0.58, 0.55, 0.46), contrast=0.7, rough=0.28, bump=0.3),
             paprika=Surf('Ground054', 0.05, lin(0.17, 0.035, 0.010), contrast=0.7, rough=0.29, bump=0.5),
             herb=Surf('Ground054', 0.05, lin(0.065, 0.085, 0.022), contrast=1.0, rough=0.29, bump=0.7),
             pad=Surf('Fabric030', 0.11, lin(0.155, 0.045, 0.030), contrast=0.9, rough=0.93, bump=1.5),
             binding=Surf('Fabric030', 0.07, lin(0.21, 0.17, 0.11), contrast=0.9, rough=0.9, bump=1.2))


def along(origin, zdir, roll):
    """frame whose +z runs along zdir, turned about it by roll degrees."""
    z = lib.norm(zdir)
    x = lib.norm(np.cross(V(0, 1, 0), z)); y = np.cross(z, x)
    a = math.radians(roll)
    x, y = x * math.cos(a) + y * math.sin(a), y * math.cos(a) - x * math.sin(a)
    return lambda p: origin + x * p[0] + y * p[1] + z * p[2]


def standing(yaw, lean, inner=0.030):
    """foot on the crock's floor, opposite the side it leans to."""
    d = V(math.sin(math.radians(yaw)), -math.cos(math.radians(yaw)), 0)
    foot = V(*CROCK, 0.0125) - d * inner
    axis = d * math.sin(math.radians(lean)) + V(0, 0, math.cos(math.radians(lean)))
    return foot, axis


def make(m):
    common.lathe(m, 'crock', (*CROCK, 0), [(0.056, 0.0), (0.062, 0.005), (0.0665, 0.050), (0.0660, 0.110), (0.0625, 0.140), (0.0645, 0.148),
            (0.0668, 0.1545), (0.0645, 0.1590), (0.0590, 0.1575), (0.0560, 0.148), (0.0590, 0.060), (0.0, 0.012)], 'crock', front=32, back=24, smooth=45)
    # two wooden spoons, bowls up
    for i, (yaw, lean, length, roll, bowl) in enumerate(((-68, 17, 0.300, -20, (0.029, 0.042)), (62, 15, 0.272, 35, (0.024, 0.038)))):
        foot, axis = standing(yaw, lean)
        spoon(m, f'wspoon{i}', along(foot + axis * length, -axis, roll), length=length, bowl=bowl, mat='wood' if i == 0 else 'wood_dark',
              thick=0.0062, deep=0.0085, handle_w=0.0088, seg=7, bseg=24)
    # ladle
    foot, axis = standing(104, 21)
    f = along(foot, axis, 38)
    m.sweep('ladle_handle', [f((0, 0, 0)), f((0, 0, 0.09)), f((0, 0.001, 0.18)), f((0, -0.006, 0.232)), f((0, -0.020, 0.262))],
            [(0.0075 * math.cos(2 * math.pi * k / 8), 0.0018 * math.sin(2 * math.pi * k / 8)) for k in range(8)], 'steel', up=tuple(f((0, 1, 0)) - f((0, 0, 0))), smooth=60)
    bowl_axis = lib.norm((f((0, -0.75, 0.66)) - f((0, 0, 0))))
    centre = f((0, 0.0072, 0.2932))
    m.lathe('ladle_bowl', tuple(centre - bowl_axis * 0.024), tuple(bowl_axis), [(0.012, 0.0005), (0.033, 0.0085), (0.0432, 0.027), (0.0420, 0.0285),
            (0.0405, 0.027), (0.030, 0.0095), (0.0, 0.0032)], 'steel', segs=32, smooth=55, collide=False)
    # slotted turner, blade up
    foot, axis = standing(-168, 12)
    f = along(foot, axis, 55)
    m.sweep('turner_handle', [f((0, 0, 0)), f((0, 0, 0.07)), f((0, 0, 0.14))],
            [(0.0095 * math.cos(2 * math.pi * k / 10), 0.0060 * math.sin(2 * math.pi * k / 10)) for k in range(10)], 'plastic_black', up=tuple(f((0, 1, 0)) - f((0, 0, 0))), smooth=60)
    m.sweep('turner_neck', [f((0, 0, 0.138)), f((0, 0, 0.19)), f((0, -0.008, 0.224))],
            [(0.0058, -0.0011), (0.0058, 0.0011), (-0.0058, 0.0011), (-0.0058, -0.0011)], 'steel', up=tuple(f((0, 1, 0)) - f((0, 0, 0))), smooth=30)
    blade = [(-0.022, 0.222), (0.022, 0.222), (0.036, 0.245), (0.040, 0.300), (0.032, 0.311), (-0.032, 0.311), (-0.040, 0.300), (-0.036, 0.245)]
    rings = [[f((x * k, -0.008 + dy, 0.266 + (z - 0.266) * k)) for x, z in blade] for dy, k in ((-0.0011, 0.97), (-0.0006, 1.0), (0.0006, 1.0), (0.0011, 0.97))]
    m.loft('turner_blade', rings, 'steel', smooth=30, flip=True)
    for nm, r, s in (('turner_face', rings[0], -1), ('turner_back', rings[-1], 1)):
        m._cap(m._solid(nm, 'steel', 'body', 0), 'cap', r, tuple(f((0, s, 0)) - f((0, 0, 0))))
        m.solids[-1].normal_mode = 1.0; m._done(m.solids[-1])
    # salt shaker: white stoneware with a screwed steel top
    m.lathe('salt_body', (*SALT, 0), (0, 0, 1), [(0.0245, 0.0), (0.0270, 0.004), (0.0262, 0.035), (0.0222, 0.066), (0.0208, 0.082), (0.0200, 0.085)], 'white', segs=24, smooth=50)
    m.lathe('salt_top', (*SALT, 0.0835), (0, 0, 1), [(0.0212, 0.0), (0.0218, 0.0015), (0.0212, 0.012), (0.0170, 0.018), (0.0, 0.0200)], 'steel', segs=18)
    # pepper mill: turned wood, steel knob
    common.lathe(m, 'pep_body', (*PEP, 0), [(0.0270, 0.0), (0.0295, 0.004), (0.0290, 0.030), (0.0215, 0.062), (0.0205, 0.080), (0.0262, 0.112),
            (0.0268, 0.124), (0.0215, 0.130), (0.0208, 0.134), (0.0262, 0.140), (0.0270, 0.155), (0.0200, 0.170), (0.0055, 0.174)], 'wood_dark', front=24, back=12, smooth=45)
    m.lathe('pep_knob', (*PEP, 0.1725), (0, 0, 1), [(0.0056, 0.0012), (0.0044, 0.005), (0.0090, 0.008), (0.0095, 0.014), (0.0060, 0.019), (0.0, 0.020)], 'steel', segs=12)
    for i, (c, mat, h) in enumerate(((J1, 'paprika', 0.092), (J2, 'herb', 0.092))):
        m.lathe(f'jar{i}', (*c, 0), (0, 0, 1), [(0.0195, 0.0), (0.0222, 0.0035), (0.0222, h - 0.020), (0.0200, h - 0.012), (0.0178, h - 0.008), (0.0178, h)], mat, segs=24, smooth=50)
        m.lathe(f'lid{i}', (*c, h - 0.004), (0, 0, 1), [(0.0188, 0.0), (0.0198, 0.0012), (0.0198, 0.017), (0.0184, 0.019), (0.0, 0.0195)], 'alu' if i == 0 else 'plastic_black', segs=18)
    # spoon rest: a shallow oval dish with a neck for the handle
    def oval(a, b, z, k=1.0):
        pts = []
        for i in range(56):
            t = 2 * math.pi * i / 56
            x, y = a * math.cos(t), b * math.sin(t)
            y *= 1.0 - 0.24 * ((1 - math.cos(t)) / 2) ** 1.5       # narrower toward the handle end
            pts.append(V(*REST, 0) + rot(RYAW) @ V(x, y, z))
        return pts
    m.loft('rest', [oval(0.098, 0.040, 0.0), oval(0.112, 0.049, 0.010), oval(0.1125, 0.0495, 0.0155), oval(0.106, 0.045, 0.0158),
                    oval(0.082, 0.030, 0.0062), oval(0.050, 0.018, 0.0050)], 'white', cap=(0, 0, 1), smooth=50)
    # a used wooden spoon lying in it, its handle propped on the rim
    d = rot(RYAW) @ V(1, 0, 0)
    bowl = V(*REST, 0) + d * 0.052 + V(0, 0, 0.0052)
    end = V(*REST, 0) - d * 0.150 + V(0, 0.0, 0.0215)
    z = lib.norm(end - bowl)
    x = lib.norm(np.cross(z, V(0, 0, 1))); y = np.cross(z, x)
    if y[2] > 0: x, y = -x, -y                                  # the hollow (-y) looks up
    f = lambda p: bowl + x * p[0] + y * p[1] + z * p[2] - V(0, 0, 0)
    spoon(m, 'rspoon', lambda p: f(p) + V(0, 0, 0.0062), length=float(np.linalg.norm(end - bowl)), bowl=(0.022, 0.033), mat='wood',
          thick=0.0058, deep=0.0062, handle_w=0.0072, seg=7, bseg=24)
    # pot holder: two quilted layers, bound edge, a hanging loop at one corner
    R = rot(HYAW); o = V(*HOLD, 0); n = 20; W = 0.176
    def top(u, v):
        x, y = (u - 0.5) * W, (v - 0.5) * W
        cr = 0.022
        qx, qy = max(abs(x) - (W / 2 - cr), 0), max(abs(y) - (W / 2 - cr), 0)
        r = math.hypot(qx, qy)
        if r > cr:
            x -= math.copysign(qx - qx * cr / r, x); y -= math.copysign(qy - qy * cr / r, y)
        a, b = (x + y) / 0.043, (x - y) / 0.043
        puff = abs(math.sin(math.pi * a) * math.sin(math.pi * b)) ** 0.45
        edge = min(1.0, min(W / 2 - abs(x), W / 2 - abs(y)) / 0.016)
        lift = 0.010 * sstep(0.72, 1.0, u) * sstep(0.72, 1.0, v)
        z = 0.0062 + 0.0068 * puff * max(edge, 0.0) + 0.0012 * math.sin(x * 61 + 2) * math.sin(y * 47) + lift
        return o + R @ V(x, y, z)
    m.patch('pad', [[top(j / n, i / n) for j in range(n + 1)] for i in range(n + 1)], 'pad')
    border = [(j / n, 0) for j in range(n)] + [(1, i / n) for i in range(n)] + [(1 - j / n, 1) for j in range(n)] + [(0, 1 - i / n) for i in range(n + 1)]
    path = []
    for u, v in border[::2]:
        p = top(u, v); lift = 0.010 * sstep(0.72, 1.0, u) * sstep(0.72, 1.0, v)
        path.append(V(p[0], p[1], 0.0040 + lift))
    path.append(path[0])
    m.tube('bind', path, 0.0042, 'binding', segs=5, smooth=60)
    c = top(0.0, 1.0); out = R @ lib.norm(V(-1, 1, 0))
    loop = spline([V(c[0], c[1], 0.004) - out * 0.002 + R @ V(0.009, 0.004, 0), V(c[0], c[1], 0.003) + out * 0.022 + R @ V(0.006, 0.006, 0),
                   V(c[0], c[1], 0.003) + out * 0.032, V(c[0], c[1], 0.003) + out * 0.020 - R @ V(0.006, 0.006, 0), V(c[0], c[1], 0.004) - out * 0.002 - R @ V(0.004, 0.009, 0)], 4)
    m.tube('loop', loop, 0.0028, 'binding', segs=4, smooth=60)


_cv = {}


def jar_paint(c, centre, i):
    z = c.P[..., 2]
    if i not in _cv:
        name = ('PAPRIKA', 'OREGANO')[i]
        _cv[i] = klib.canvas(0.070, 0.042, [('Oswald.ttf', name, 0.035, 0.022, 0.0112, 0.05), ('EBGaramond.ttf', ('sweet ground', 'dried leaves')[i], 0.035, 0.010, 0.0068, 0.05)], 8000)
    inside, ink, d = common.label_text(c, centre, (14, -22)[i], 0.0222, 0.020, 0.070, 0.042, _cv[i])
    empty = sstep(0.063, 0.066, z + 0.004 * fbm(c.P, 0.012, 71 + i, 3))       # the glass above what is left
    c.mix(empty.astype(np.float32) * 0.75, lin(0.14, 0.13, 0.11), 0.27)
    paper = lin(0.56, 0.51, 0.37) * (0.86 + 0.24 * fbm(c.P, 0.018, 73, 3)[..., None])
    c.alb = np.where(inside[..., None] > 0.5, paper, c.alb).astype(np.float32)
    c.rough = np.where(inside > 0.5, 0.74, c.rough).astype(np.float32)
    c.mix(ink, lin(0.06, 0.038, 0.03))
    c.h += inside * 0.00012
    c.rough += 0.2 * sstep(0.5, 0.7, fbm(c.P, 0.012, 75 + i, 4)).astype(np.float32)


def paint(c):
    x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
    if c.of('crock'):
        rad = np.hypot(x - CROCK[0], y - CROCK[1])
        run = fbm(c.P, 0.022, 3, 4, (1, 1, 0.3))
        c.alb *= (0.62 + 0.9 * run)[..., None]
        c.mix((sstep(0.70, 0.79, fbm(c.P, 0.0026, 4, 2)) * 0.75).astype(np.float32), lin(0.03, 0.022, 0.018))
        dip = sstep(0.020, 0.024, z + 0.009 * (fbm(c.P, 0.022, 5, 3) - 0.5))
        c.mix((1 - dip).astype(np.float32), lin(0.23, 0.14, 0.075), 0.85)
        lip = sstep(0.1505, 0.156, z)
        c.mix(lip.astype(np.float32) * 0.7, lin(0.26, 0.17, 0.09), 0.45)
        chip = 1 - sstep(0.004, 0.0075, np.linalg.norm(c.P - np.float32((CROCK[0] + 0.030, CROCK[1] - 0.059, 0.156)), axis=-1) + 0.004 * fbm(c.P, 0.004, 6))
        c.mix(chip.astype(np.float32), lin(0.36, 0.29, 0.19), 0.85)
        inner = (rad < 0.0595) & (z < 0.152)
        c.mix((inner * sstep(0.15, 0.04, z) * 0.6).astype(np.float32), lin(0.03, 0.022, 0.015), 0.6)
        front = (y < CROCK[1]) & (rad > 0.06)
        c.mix((sstep(0.55, 0.72, fbm(c.P, 0.016, 7, 4)) * sstep(0.06, 0.12, z) * front * 0.4).astype(np.float32), lin(0.16, 0.11, 0.05), 0.42)
        klib.grime_foot(c, 0.0, 1.0)
    elif c.of('wspoon', 'rspoon'):
        tip = sstep(0.25, 0.30, z) if c.of('wspoon') else sstep(0.02, -0.03, (y - REST[1]) * -1)
        c.mix((sstep(0.35, 0.65, fbm(c.P, 0.035, 8, 4)) * 0.6).astype(np.float32), lin(0.11, 0.055, 0.022), 0.48)
        c.mix((tip * sstep(0.35, 0.62, fbm(c.P, 0.018, 9, 3)) * 0.75).astype(np.float32), lin(0.13, 0.035, 0.010), 0.42)
        c.mix((sstep(0.72, 0.8, fbm(c.P, 0.002, 10, 2, (1, 1, 0.3))) * 0.5).astype(np.float32), lin(0.04, 0.025, 0.012), 0.7)
    elif c.of('ladle', 'turner_neck', 'turner_face', 'turner_back', 'turner_blade'):
        c.rough += 0.2 * sstep(0.48, 0.72, fbm(c.P, 0.014, 11, 4)).astype(np.float32)
        c.mix((sstep(0.58, 0.72, fbm(c.P, 0.02, 12, 4)) * 0.5).astype(np.float32), lin(0.22, 0.13, 0.045), 0.42, 0.4)
        if c.of('ladle_bowl'):
            c.mix((sstep(0.42, 0.7, fbm(c.P, 0.03, 31, 4)) * 0.55).astype(np.float32), lin(0.16, 0.09, 0.03), 0.5, 0.35)
        if c.of('turner_face', 'turner_back'):
            c0 = c.P.reshape(-1, 3).mean(0)
            fr = along(*standing(-168, 12), 55)
            ax = lib.norm(fr((1, 0, 0)) - fr((0, 0, 0))).astype(np.float32); az = lib.norm(fr((0, 0, 1)) - fr((0, 0, 0))).astype(np.float32)
            q = c.P - fr((0, -0.008, 0)).astype(np.float32)
            u = q @ ax; w = q @ az
            slot = np.zeros(u.shape, np.float32)
            for s in (-0.019, 0.0, 0.019):
                dist = np.hypot(u - s, np.maximum(np.abs(w - 0.272) - 0.022, 0))
                slot = np.maximum(slot, sstep(0.0042, 0.0032, dist).astype(np.float32))
            c.mix(slot, lin(0.032, 0.028, 0.024), 0.75, 0.0)
            c.h -= slot * 0.0012
    elif c.of('turner_handle'):
        c.mix((sstep(0.45, 0.7, fbm(c.P, 0.014, 13, 4)) * 0.3).astype(np.float32), lin(0.11, 0.09, 0.07), 0.66)
    elif c.of('salt_body'):
        c.mix((sstep(0.72, 0.8, fbm(c.P, 0.0022, 14, 2)) * 0.7).astype(np.float32), lin(0.09, 0.06, 0.04))
        band = (sstep(0.020, 0.0212, z) - sstep(0.0265, 0.0277, z))
        c.mix(np.clip(band, 0, 1).astype(np.float32), lin(0.04, 0.07, 0.14))
        c.mix((sstep(0.45, 0.7, fbm(c.P, 0.011, 15, 4)) * sstep(0.03, 0.06, z) * 0.45).astype(np.float32), lin(0.22, 0.16, 0.08), 0.45)
        klib.grime_foot(c, 0.0, 1.0)
    elif c.of('salt_top'):
        rr = np.hypot(x - SALT[0], y - SALT[1])
        a = np.arctan2(y - SALT[1], x - SALT[0])
        holes = np.zeros(z.shape, np.float32)
        for k in range(7):
            hx, hy = (0, 0) if k == 6 else (0.0075 * math.cos(k * math.pi / 3), 0.0075 * math.sin(k * math.pi / 3))
            holes = np.maximum(holes, sstep(0.0017, 0.0011, np.hypot(x - SALT[0] - hx, y - SALT[1] - hy)).astype(np.float32) * (z > 0.097))
        c.mix(holes, lin(0.032, 0.03, 0.028), 0.8, 0.0)
        c.mix((sstep(0.5, 0.7, fbm(c.P, 0.004, 16, 3)) * 0.5).astype(np.float32), lin(0.4, 0.38, 0.3), 0.65, 0.2)
    elif c.of('pep_body'):
        grip = sstep(0.11, 0.135, z)
        c.mix((grip * sstep(0.35, 0.65, fbm(c.P, 0.014, 17, 4)) * 0.45).astype(np.float32), lin(0.22, 0.12, 0.05), 0.34)     # worn where it is turned
        for g in (0.038, 0.098):
            c.h -= (sstep(0.0016, 0.0004, np.abs(z - g)) * 0.001).astype(np.float32)
        klib.dust(c, 1.0, 0.1)
    elif c.of('jar0'):
        jar_paint(c, J1, 0)
    elif c.of('jar1'):
        jar_paint(c, J2, 1)
    elif c.of('lid', 'pep_knob'):
        klib.dust(c, 1.4)
        c.mix((sstep(0.55, 0.75, fbm(c.P, 0.007, 18, 3)) * 0.4).astype(np.float32), lin(0.19, 0.11, 0.04), 0.45, 0.3)
    elif c.of('rest'):
        q = (c.P - np.float32((*REST, 0))) @ rot(RYAW).astype(np.float32)
        d = np.hypot((q[..., 0] - 0.040) / 1.6, q[..., 1]) + 0.014 * (fbm(c.P, 0.016, 19, 4) - 0.5)
        wet = sstep(0.024, 0.014, d) * (z < 0.0145)
        c.mix((wet * 0.85).astype(np.float32), lin(0.21, 0.045, 0.012), 0.34)
        ringm = np.clip(sstep(0.028, 0.0255, d) - sstep(0.023, 0.021, d), 0, 1) * (z < 0.0145)
        c.mix((ringm * 0.8).astype(np.float32), lin(0.11, 0.022, 0.008), 0.55)
        c.mix((sstep(0.73, 0.8, fbm(c.P, 0.0035, 20, 3)) * sstep(0.075, 0.03, d) * 0.7).astype(np.float32), lin(0.17, 0.06, 0.012), 0.45)
        rim = sstep(0.0142, 0.0152, z) * (1 - sstep(0.0157, 0.0162, z))
        c.mix(rim.astype(np.float32) * 0.8, lin(0.05, 0.08, 0.15))
    elif c.of('pad', 'bind', 'loop'):
        if c.of('pad'):
            q = (c.P - np.float32((*HOLD, 0))) @ rot(HYAW).astype(np.float32)
            a, b = (q[..., 0] + q[..., 1]) / 0.043, (q[..., 0] - q[..., 1]) / 0.043
            da = np.abs(a - np.round(a)) * 0.043; db = np.abs(b - np.round(b)) * 0.043
            stitch = sstep(0.0011, 0.0005, np.minimum(da, db)) * (np.mod((a + b) * 0.043, 0.0052) < 0.0034)
            c.mix(stitch.astype(np.float32) * 0.8, lin(0.36, 0.30, 0.19))
            c.alb *= (0.8 + 0.35 * fbm(c.P, 0.05, 21, 4))[..., None]
        c.mix((sstep(0.52, 0.68, fbm(c.P, 0.022, 22, 4)) * 0.55).astype(np.float32), lin(0.085, 0.050, 0.022), 0.75)
        corner = V(*HOLD, 0) + rot(HYAW) @ V(-0.086, -0.086, 0)
        d = np.hypot(x - corner[0], y - corner[1]) + 0.030 * (fbm(c.P, 0.018, 23, 4) - 0.5)
        c.mix(sstep(0.075, 0.042, d).astype(np.float32) * 0.8, lin(0.13, 0.065, 0.018), 0.8)
        c.mix(sstep(0.048, 0.030, d).astype(np.float32), lin(0.033, 0.026, 0.021), 0.6)
        c.h += ((fbm(c.P, 0.003, 24, 3) - 0.5) * 0.0010).astype(np.float32)


SPEC = dict(make=make, surfs=SURFS, paint=paint, res=2048, limit=6000, box=(0.38, 0.46, None), seed=41, fonts=('oswald', 'ebgaramond'),
            notes='stoneware crock with two wooden spoons, a ladle and a slotted turner; salt shaker, pepper mill, two spice jars with invented labels, a stained spoon rest with a wooden spoon, a quilted pot holder with a scorched corner; all modelled by script',
            sizes='crock 0.134 x 0.159 m, utensils 0.27-0.31 m, mill 0.19 m, jars 0.044 x 0.107 m, pot holder 0.176 m square (7 in): usual retail sizes, chosen (not measured)')

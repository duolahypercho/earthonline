"""What is left on a deep painted window ledge. sh blender.sh things_window_ledge.py

Model frame: x along the ledge, y toward the window, z up; metres. All shapes are made here.
"""
import math, os, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit, lib
from kit import Thing, lin, V, S, SURFS
from lib import norm, sstep, fbm, vnoise
from common import *

CC0 = os.path.realpath(os.path.join(lib.TEAM, '..', 'earth-online', 'external', 'cc0'))
SURFS.update(
    leaf=S(f'{CC0}/ambientcg/Leather026', 0.07, lin((76, 108, 50)), 0.25, 0.46, 0.5, 0.25),
    clay=S(f'{CC0}/polyhaven/plastered_wall_02', 0.45, lin((146, 104, 82)), 0.55, 0.82, 0.6, 0.7),
    stone=S(f'{CC0}/polyhaven/seaside_rock', 0.35, lin((122, 116, 106)), 0.75, 0.72, 0.7, 0.7),
    soil=S('Ground054', 0.16, lin((66, 49, 35)), 1.0, 0.93, 0.4, 1.0),
    glass=S('Porcelain002', 0.3, lin((200, 205, 200)), 0.0, 0.06, 0.0, 0.0),
)

T = Thing('things_window_ledge')
rng = np.random.default_rng(12)
UP = V(0, 0, 1)

def R(a, b):
    return float(rng.uniform(a, b))

# ------------------------------------------------------------ leaves and stems
def blade(name, spine, up, halfw, thick, fold=0.0, cup=0.0, wave=0.0, painter=None, surf='leaf', across=2):
    """one closed thin leaf along `spine`; fold lifts the edges, so the midrib is a real crease."""
    spine = np.asarray(spine, float)
    n = len(spine)
    d = norm(np.gradient(spine, axis=0))
    up = np.broadcast_to(np.asarray(up, float), (n, 3))
    up = norm(up - d * (up * d).sum(1)[:, None])
    side = np.cross(d, up)
    a_top = np.linspace(-1, 1, 2 * across + 1) if across > 1 else np.array((-1.0, 0.0, 1.0))
    ph = R(0, 6.28)
    rings = []
    for i in range(n):
        u = i / (n - 1)
        w, t = max(float(halfw[i]), 0.0004), max(float(thick[i]), 0.00018)
        ring = []
        for k, sign in [(a, 1) for a in a_top] + [(a, -1) for a in a_top[::-1][1:-1]]:
            lift = fold * w * abs(k) + cup * w * k * k + wave * w * math.sin(u * 11 + ph + k * 2.0) * k * k
            ring.append(spine[i] + side[i] * (k * w) + up[i] * (lift + sign * 0.5 * t * max(1 - k * k, 0.0) ** 0.7))
        rings.append(ring)
    s = T._solid(name, surf, 'body', 0)
    T._grid(s, 'side', rings, flip=False, smooth=75.0)
    T.paint(s, painter)
    return T._done(s)

def stem(name, pts, r0, r1, painter, segs=5, surf='leaf', per=2):
    path = lib.spline(pts, per) if len(pts) > 2 else np.asarray(pts, float)
    sec = [(math.cos(2 * math.pi * k / segs), math.sin(2 * math.pi * k / segs)) for k in range(segs)]
    s = T.sweep(name, path, sec, surf, scale=np.linspace(r0, r1, len(path)), smooth=60.0, collide=False)
    return T.paint(s, painter)

def along(c):
    """leaf coordinates of a chart: u base..tip, a across -1..1, top side."""
    q = c.s / max(c.w, 1e-9)
    top = q <= 0.5
    a = np.where(top, 4 * q - 1, 3 - 4 * q)
    return c.t / max(c.ht, 1e-9), a, top

def blotch(c, scale, seed, lo, hi):
    return sstep(lo, hi, fbm(c.P, scale, seed, 4))

def plain(rgb, rough, var=0.18, scale=0.012, dust=0.2):
    def f(c):
        c.alb[:] = lin(rgb) * (1 + (fbm(c.P, scale, 5) - 0.5) * 2 * var)[..., None]
        c.rough[:] = rough
        c.dust(dust)
    return f

def leaf_paint(kind, seed, age=0.0):
    """kind: jade | spider | pothos. age 0 healthy, 0.5 yellowing, 1 dead and dry."""
    k = R(0.86, 1.12)
    def f(c):
        u, a, top = along(c)
        grain = np.clip(c.alb / np.maximum(c.alb.mean((0, 1)), 1e-3), 0.8, 1.2)
        mot = (fbm(c.P, 0.011, seed, 4) - 0.5)
        if kind == 'jade':
            col = lin((92, 118, 62)) * k
            c.alb[:] = col * (1 + mot * 0.45)[..., None]
            edge = sstep(0.55, 1.0, np.abs(a)) * sstep(0.35, 0.9, u)
            c.mix(edge * 0.55 * blotch(c, 0.02, seed + 1, 0.4, 0.65), lin((146, 74, 50)))
            c.mix((vnoise(c.P / 0.0017, seed + 2) > 0.90) * 0.35, lin((150, 165, 112)))
            c.rough[:] = 0.40 + mot * 0.25
        elif kind == 'spider':
            c.alb[:] = lin((80, 114, 50)) * k * (1 + mot * 0.35)[..., None]
            wob = (vnoise(np.stack([u * 9, a * 0 + seed, a * 0], -1), seed) - 0.5) * 0.18
            mid = 1 - sstep(0.30, 0.46, np.abs(a + wob))
            c.mix(mid * 0.85, lin((188, 190, 138)))
            veins = (np.abs(((a * 7.0) % 1.0) - 0.5) < 0.12).astype(np.float32)
            c.mix(veins * 0.22, lin((150, 162, 98)))
            tip = sstep(0.0, 0.035, u - (1 - (0.05 + 0.17 * ((seed * 37) % 100) / 100.0)) + (fbm(c.P, 0.006, seed + 3) - 0.5) * 0.12)
            c.mix(np.clip(1 - np.abs(tip - 0.45) * 2.2, 0, 1), lin((180, 156, 70)))
            c.mix(sstep(0.5, 0.9, tip), lin((138, 100, 60)), 0.8)
            c.rough[:] = 0.48 + mot * 0.2
        else:
            c.alb[:] = lin((66, 100, 40)) * k * (1 + mot * 0.35)[..., None]
            marb = blotch(c, 0.017, seed + 4, 0.55, 0.64) * sstep(0.05, 0.35, np.abs(a) + mot)
            c.mix(marb * 0.85, lin((172, 176, 88)))
            c.rough[:] = 0.36 + mot * 0.22
        rib = np.exp(-(a / 0.055) ** 2) * (1 - u * 0.7)
        c.mix(rib * (0.45 if kind != 'jade' else 0.0), lin((138, 160, 82)))
        if kind == 'pothos':
            v = np.abs((((u - np.abs(a) * 0.22) * 6.0) % 1.0) - 0.5) < 0.05
            c.mix(v * (np.abs(a) < 0.85) * 0.30, lin((140, 162, 88)))
            c.h += rib * -0.00025 + v * -0.0001
        if age > 0.0:
            patch = sstep(0.62 - 0.55 * age, 0.72 - 0.45 * age, fbm(c.P, 0.016, seed + 7, 4) * 0.65 + np.maximum(u, np.abs(a) * 0.7) * 0.35)
            c.mix(patch, lin((184, 156, 62)))
            if age > 0.75:
                c.alb[:] = lin((148, 122, 84)) * (1 + (fbm(c.P, 0.006, seed + 8) - 0.5) * 0.6)[..., None]
                c.mix(blotch(c, 0.018, seed + 9, 0.46, 0.70) * 0.6, lin((104, 80, 56)))
                c.mix((np.abs(((a * 5.0) % 1.0) - 0.5) < 0.08) * 0.3, lin((190, 164, 116)))
                c.rough[:] = 0.82
            else:
                c.mix(patch * sstep(0.7, 1.0, u + (fbm(c.P, 0.005, seed + 10) - 0.5)), lin((126, 88, 50)), 0.75)
        c.alb *= grain
        c.dust(0.22 if age < 0.75 else 0.35)
    return f

# ------------------------------------------------------------ pots, saucers, soil
def saucer(name, r, h, surf, painter):
    prof = [(0.0, 0.0012), (r - 0.012, 0.0012), (r - 0.010, 0.0), (r - 0.004, 0.0), (r, 0.004), (r + 0.004, h), (r + 0.002, h + 0.0015), (r - 0.004, h - 0.001), (r - 0.009, 0.0062), (0.0, 0.0058)]
    return T.paint(T.lathe(name, (0, 0, 0), (0, 0, 1), prof, surf, segs=26, smooth=45.0), painter)

def pot(name, rb, rt, h, surf, painter, rim_w=0.004, rim_h=0.016, wall=0.006, soil_drop=0.014):
    prof = [(0.0, 0.003), (rb - 0.008, 0.003), (rb - 0.006, 0.0), (rb - 0.002, 0.0), (rb, 0.004), (rt - 0.0015, h - rim_h), (rt + rim_w, h - rim_h + 0.0015),
            (rt + rim_w + 0.0005, h - 0.002), (rt + rim_w - 0.0015, h), (rt - wall, h - 0.0008), (rt - wall - 0.0012, h - soil_drop - 0.008)]
    s = T.paint(T.lathe(name, (0, 0, 0), (0, 0, 1), prof, surf, segs=24, smooth=40.0), painter)
    zs, ri = h - soil_drop, rt - wall - 0.0006
    s2 = T.lathe(name + '_soil', (0, 0, 0), (0, 0, 1), [(ri, zs - 0.004), (ri * 0.72, zs + 0.001), (ri * 0.4, zs + 0.0035), (0.0, zs + 0.004)], 'soil', segs=16, smooth=80.0)
    s2.tri = [[p + UP * (lib.fbm(np.array(p, np.float32)[None, None], 0.012, 31)[0, 0] - 0.5) * 0.009 if np.hypot(p[0], p[1]) < ri * 0.9 else p for p in np.array(t)] for t in s2.tri]
    T.paint(s2, soil_paint)
    return s, s2

def soil_paint(c):
    g = vnoise(c.P / 0.0035, 41)
    c.mix((g > 0.84) * 0.7, lin((150, 134, 110)))
    c.mix(blotch(c, 0.02, 43, 0.5, 0.65) * 0.5, lin((40, 29, 20)))

def clay_paint(z_top, seed, is_saucer=False):
    def f(c):
        z = c.local[..., 2]
        rad = np.hypot(c.local[..., 0], c.local[..., 1])
        n = fbm(c.local, 0.022, seed, 4)
        c.alb *= (1 + (fbm(c.local, 0.06, seed + 1) - 0.5) * 0.35)[..., None]
        if is_saucer:
            floor = (z < 0.008) & (rad > 0.001)
            ring = np.exp(-((rad - 0.064 - (n - 0.5) * 0.018) / 0.0035) ** 2)
            c.mix(floor * sstep(0.35, 0.6, fbm(c.local, 0.03, seed + 2)) * 0.5, lin((104, 66, 46)), 0.5)
            c.mix(ring * 0.8, lin((200, 182, 160)), 0.92)
            c.mix(np.exp(-((z - 0.004) / 0.004) ** 2) * sstep(0.5, 0.66, n) * 0.55, lin((196, 178, 160)), 0.9)
        else:
            salt = sstep(0.50, 0.70, n) * (1 - sstep(0.012, z_top * 0.75, z + (n - 0.5) * 0.05))
            c.mix(salt * 0.65, lin((198, 182, 164)), 0.92)
            c.mix((1 - sstep(0.012, 0.03, z + (fbm(c.local, 0.012, seed + 3) - 0.5) * 0.02)) * 0.45, lin((96, 62, 44)))
            drip = sstep(0.55, 0.75, fbm(c.local, 0.02, seed + 4, 3, (1, 1, 6))) * sstep(z_top * 0.4, z_top, z)
            c.mix(drip * 0.35, lin((196, 160, 132)))
        c.mix((vnoise(c.local / 0.0022, seed + 5) > 0.91) * 0.4, lin((110, 66, 46)))
        c.dust(0.25)
    return f

def glaze(body, seed, ring=None, dip=None, chip=None):
    def f(c):
        z = c.local[..., 2]
        rad = np.hypot(c.local[..., 0], c.local[..., 1])
        ang = np.arctan2(c.local[..., 1], c.local[..., 0])
        c.alb[:] = lin(body) * (1 + (fbm(c.local, 0.04, seed) - 0.5) * 0.22)[..., None]
        c.rough[:] = 0.22 + (fbm(c.local, 0.02, seed + 1) - 0.5) * 0.16
        if dip is not None:
            line = dip[0] + (fbm(c.local, 0.025, seed + 2) - 0.5) * 0.035
            c.mix((z > line).astype(np.float32) * 0.92, lin(dip[1]), 0.18)
            c.mix((z < 0.022 + (fbm(c.local, 0.02, seed + 3) - 0.5) * 0.012).astype(np.float32), lin((160, 134, 104)), 0.78)
        c.mix((vnoise(c.local / 0.0014, seed + 4) > 0.93) * 0.45, lin((86, 68, 48)))
        if ring is not None:                                            # saucer: dried water and lime
            n = fbm(c.local, 0.018, seed + 5, 4)
            floor = (z < 0.0085) & (rad > 0.001)
            c.mix(floor * sstep(0.42, 0.62, fbm(c.local, 0.035, seed + 6)) * 0.55, lin((168, 134, 88)), 0.55)
            for rr, w_, a, col in ((ring, 0.0028, 0.85, (146, 110, 66)), (ring - 0.011, 0.0018, 0.55, (164, 134, 94)), (ring + 0.007, 0.0016, 0.5, (222, 214, 198))):
                c.mix(floor * np.exp(-((rad - rr - (n - 0.5) * 0.016) / w_) ** 2) * a, lin(col), 0.65)
        c.mix((1 - sstep(0.0004, 0.005, np.abs(z - 0.001))) * 0.4, lin((110, 96, 76)))
        if chip is not None:
            p = np.array(chip)
            dd = np.linalg.norm(c.local - p, axis=-1) + (fbm(c.local, 0.003, seed + 7) - 0.5) * 0.004
            c.mix((dd < 0.0045).astype(np.float32), lin((176, 156, 128)), 0.8)
        c.dust(0.22)
    return f

def potted(tag, at, rot, sauce, body):
    """saucer dropped on the ledge, pot dropped into it; returns soil height."""
    with T.group(tag + '_saucer') as g:
        sauce()
        g.place(at[0] + R(-0.004, 0.004), at[1], R(0, 360), settle=False)
    with T.group(tag + '_pot') as g:
        s, s2 = body()
        g.place(at[0], at[1], rot, settle=False)
    return float(s2.T[2])

def lay(g, x, y, rot, on=()):
    """set a loose thing down on the ledge (or on the named groups), never on the leaves above it."""
    under = [s for name, a, b in T.groups if name in on for s in T.solids[a:b]]
    g.place(x, y, rot, drop=False)
    T.drop(g.solids, under=under)

# ------------------------------------------------------------ jade plant (Crassula ovata), terracotta
JX, JY = -1.09, 0.035
base = potted('jade', (JX, JY), 40.0,
              lambda: saucer('jade_saucer', 0.078, 0.018, 'clay', clay_paint(0.018, 61, True)),
              lambda: pot('jade_pot', 0.046, 0.064, 0.112, 'clay', clay_paint(0.112, 63)))
zs = base + 0.112 - 0.012
C = V(JX, JY, zs - 0.006)
wood = plain((118, 100, 76), 0.8, 0.3, 0.006)
young = plain((96, 104, 60), 0.6, 0.25, 0.008)

def jade_leaf(p, axis, out, size, age=0.0, name='jade_leaf'):
    d = norm(axis * 0.45 + out)
    L = size
    u = np.linspace(0, 1, 5)
    spine = [p + d * (L * t) + UP * (L * 0.16 * t * t) for t in u]
    w = L * 0.40 * np.array((0.20, 0.62, 0.98, 0.92, 0.22))
    th = L * 0.21 * np.array((0.6, 0.85, 1.0, 0.9, 0.3))
    nrm = norm(np.cross(np.cross(d, axis), d) + UP * 0.35 + V(R(-.5, .5), R(-.8, .2), 0))
    blade(name, spine, nrm, w, th if age < 0.75 else th * 0.3, cup=0.20 if age < 0.75 else 0.5, wave=0.0 if age < 0.75 else 0.18,
          painter=leaf_paint('jade', int(rng.integers(1, 9999)), age))

def jade_tip(p, axis, n_pairs=4):
    e = norm(np.cross(axis, V(0.31, 0.77, 0.2)))
    f = np.cross(axis, e)
    a0 = R(0, 3.14)
    for j in range(n_pairs):
        q = p - axis * (0.0115 * (n_pairs - 1 - j))
        a = a0 + j * math.pi / 2
        for k in (0, 1):
            out = e * math.cos(a + k * math.pi) + f * math.sin(a + k * math.pi)
            size = R(0.032, 0.048) * (1.0 if j < n_pairs - 1 else 0.66)
            jade_leaf(q, axis, out * (1.0 if j < n_pairs - 1 else 0.55), size)

fork = C + V(0.006, -0.004, 0.062)
stem('jade_trunk', [C, C + V(-0.004, 0.002, 0.030), fork], 0.0105, 0.0082, wood, segs=8)
for bi, (tip, sub) in enumerate((((-0.072, -0.020, 0.072), (-0.040, 0.030, 0.108)), ((0.064, -0.034, 0.088), (0.082, 0.028, 0.052)),
                                  ((0.006, 0.020, 0.150), (-0.018, -0.040, 0.128)), ((0.040, 0.046, 0.104), None))):
    end = fork + V(*tip) * 0.82
    mid = fork + V(*tip) * 0.45 + V(0, 0, 0.012)
    stem(f'jade_br{bi}', [fork, mid, end], 0.0062, 0.0028, wood, segs=6)
    jade_tip(end, norm(end - mid + UP * 0.02))
    if sub is not None:
        e2 = fork + V(*sub) * 0.95
        stem(f'jade_tw{bi}', [mid, (mid + e2) / 2 + V(0, 0, 0.010), e2], 0.0036, 0.0022, young, segs=5)
        jade_tip(e2, norm(e2 - mid + UP * 0.03), 3)
def enlarge(solids, about, k):
    """scale finished solids about a point; charts grow with them, painters keep their leaf coordinates."""
    for s in solids:
        s.tri = [[about + (p - about) * k for p in np.array(t)] for t in s.tri]
        s.st = [[(a * k, b * k) for a, b in st] for st in s.st]
        T._done(s)
        for ch in T.charts.values():
            if ch.solid is s:
                def fn(ss, tt, f=ch.fn):
                    P, N = f(ss / k, tt / k)
                    return about + (P - about) * k, N
                ch.fn, ch.w, ch.h = fn, ch.w * k, ch.h * k

enlarge([s for s in T.solids if s.name.startswith(('jade_trunk', 'jade_br', 'jade_tw', 'jade_leaf'))], C, 1.2)
for k, (dx, dy, rot, age) in enumerate(((0.064, -0.038, 20, 0.55), (0.103, -0.060, 140, 1.0), (-0.012, -0.068, 250, 1.0))):
    with T.group(f'jade_fallen{k}') as g:
        jade_leaf(V(0, 0, 0), V(1, 0, 0), V(1, 0, 0), 0.036 - 0.004 * k, age, f'jade_fall{k}')
        lay(g, JX + dx, JY + dy, rot, ('jade_saucer',))

# ------------------------------------------------------------ spider plant (Chlorophytum comosum), cream pot, stained saucer
SX, SY = -0.40, 0.025
base = potted('spider', (SX, SY), 0.0,
              lambda: saucer('spider_saucer', 0.098, 0.022, 'glaze', glaze((198, 190, 170), 71, ring=0.079)),
              lambda: pot('spider_pot', 0.052, 0.076, 0.125, 'glaze', glaze((190, 180, 156), 73, chip=(0.0, -0.080, 0.124)), rim_w=0.006, rim_h=0.022))
zs = base + 0.125 - 0.012
RIM, RS = base + 0.125, 0.098

def floor_z(p, axis_xy):
    r = math.hypot(p[0] - axis_xy[0], p[1] - axis_xy[1])
    return RIM + 0.004 if r < 0.087 else (0.028 if r < 0.108 else 0.0022)

def arch(start, az, e0, e1, length, axis_xy, n=10, twist=0.0):
    pts, p = [start], start.copy()
    for i in range(1, n):
        u = i / (n - 1)
        e = e0 + (e1 - e0) * u ** 1.25
        a = az + twist * u
        p = p + V(math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)) * (length / (n - 1))
        q = p.copy()
        q[2] = max(q[2], floor_z(q, axis_xy))
        q[1] = min(max(q[1], -0.170), 0.190)       # the window glass behind, the ledge's front clear
        p = q
        pts.append(q)
    return np.array(pts)

def strap(name, spine, w, age, fold=0.45, wave=0.06):
    n = len(spine)
    u = np.linspace(0, 1, n)
    hw = w * np.clip(np.minimum(0.55 + u * 2.2, 1.0) * (1 - np.clip((u - 0.55) / 0.45, 0, 1) ** 1.6 * 0.94), 0, 1)
    up = norm(np.tile(UP, (n, 1)) + V(R(-.3, .3), R(-.3, .3), 0))
    blade(name, spine, up, hw, np.full(n, 0.0007), fold=fold, wave=wave, painter=leaf_paint('spider', int(rng.integers(1, 9999)), age), across=1)

def crinkle(pts, amp):
    q = pts.copy()
    for i in range(2, len(q)):
        q[i] += V(R(-amp, amp), R(-amp, amp), R(0, amp))
    return q

axis = (SX, SY)
crown = V(SX, SY, zs - 0.002)
for i in range(44):
    az = i * 2.39996 + R(-0.25, 0.25)
    inner = i % 4 == 3
    e0 = R(1.05, 1.42) if inner else R(0.62, 1.2)
    e1 = R(-0.1, 0.5) if inner else R(-1.45, -0.55)
    L = R(0.11, 0.18) if inner else R(0.21, 0.34)
    start = crown + V(math.cos(az), math.sin(az), 0) * R(0.004, 0.030)
    age = 0.5 if i % 13 == 5 else 0.0
    strap(f'spider{i}', crinkle(arch(start, az, e0, e1, L, axis, n=10, twist=R(-0.9, 0.9)), 0.0035 if i % 3 == 0 else 0.0012), R(0.0050, 0.0100), age, wave=R(0.02, 0.14))
for i, az in enumerate((3.9, 5.3, 0.35, 4.6)):      # dry ones hanging over the rim to the ledge
    start = crown + V(math.cos(az), math.sin(az), 0) * 0.04
    strap(f'spider_dead{i}', crinkle(arch(start, az, 0.45, -1.5, R(0.20, 0.30), axis, n=12, twist=R(-1.4, 1.4)), 0.006), R(0.0032, 0.0048), 1.0, fold=1.0, wave=0.5)
with T.group('spider_shed') as g:
    pts = np.array([(t * 0.13, 0.018 * math.sin(t * 4.0), 0.004 + 0.006 * math.sin(t * 7) ** 2) for t in np.linspace(0, 1, 10)])
    strap('spider_shed', pts, 0.0058, 1.0, fold=0.7, wave=0.35)
    lay(g, SX + 0.075, -0.125, -24.0)

# ------------------------------------------------------------ an empty glass with the last of the water dried in it
def limescale(c):
    c.alb[:] = lin((196, 190, 170)) * (0.7 + 0.5 * fbm(c.P, 0.008, 5))[..., None]
    c.rough[:] = 0.75

with T.group('glass') as g:
    prof = [(0.0, 0.0012), (0.027, 0.0012), (0.029, 0.0), (0.0315, 0.003), (0.0362, 0.130), (0.0356, 0.1318), (0.0344, 0.131), (0.0338, 0.128), (0.0292, 0.0125), (0.0, 0.0115)]
    T.lathe('tumbler', (0, 0, 0), (0, 0, 1), prof, 'glass', segs=22, smooth=55.0)
    T.paint(T.lathe('residue', (0, 0, 0), (0, 0, 1), [(0.0, 0.0118), (0.012, 0.0119), (0.0205, 0.0121)], 'glaze', segs=18, smooth=80.0), lambda c: (
        c.alb.__setitem__(slice(None), lin((172, 160, 134))), c.rough.__setitem__(slice(None), 0.6)))
    T.paint(T.lathe('tideline', (0, 0, 0), (0, 0, 1), [(0.02985, 0.0225), (0.02998, 0.0240)], 'glaze', segs=22, smooth=80.0), limescale)
    g.place(0.015, -0.105, 0.0, settle=False)

# ------------------------------------------------------------ a folded road map gone yellow, weighted with a beach stone
def mapface(c):
    x, y = c.local[..., 0], c.local[..., 1]
    paper = np.clip(c.alb / np.maximum(c.alb.mean((0, 1)), 1e-3), 0.85, 1.15)
    c.alb[:] = lin((206, 188, 140)) * paper
    sea = x < -0.028 + (fbm(c.local, 0.045, 81, 4) - 0.5) * 0.07
    c.mix(sea * 0.75, lin((152, 172, 160)))
    c.mix((~sea) * sstep(0.5, 0.62, fbm(c.local, 0.04, 83, 4)) * 0.6, lin((158, 168, 112)))
    for seed, scale, width, col in ((85, 0.075, 0.010, (150, 70, 48)), (87, 0.045, 0.008, (140, 100, 60)), (89, 0.028, 0.012, (112, 104, 88)), (91, 0.018, 0.010, (128, 118, 100))):
        road = np.abs(fbm(c.local, scale, seed, 2) - 0.5) < width
        c.mix(road * (~sea) * 0.8, lin(col))
    towns = vnoise(c.local / 0.011, 93) > 0.93
    c.mix(towns * (~sea) * 0.7, lin((70, 52, 40)))
    panel = (y > 0.062) & (np.abs(x) < 0.052)
    c.mix(panel.astype(np.float32), lin((128, 62, 44)))
    c.ink(words(F_COND, [('ROAD MAP', 0.0, 0.086, 0.019, 0.095)]), lin((218, 202, 160)))
    c.ink(words(F_SANS, [('NORTH COAST & VALLEYS', 0.0, 0.070, 0.0062, 0.096)]), lin((218, 202, 160)))
    for yy in (-0.0385, 0.0385):
        fold = np.exp(-((y - yy) / 0.0018) ** 2)
        c.mix(fold * 0.55, lin((226, 214, 182)))
        c.h += fold * 0.0006
    sun = sstep(-0.02, 0.09, y + (fbm(c.local, 0.05, 95) - 0.5) * 0.08)
    c.mix(sun * 0.22, lin((200, 166, 96)))
    paper_wear(c, 0.059, 0.115, 0.35)
    c.dust(0.3)

def mapside(c):
    c.alb[:] = lin((182, 162, 118)); c.rough[:] = 0.88
    page_edges(c, 0.0012, 0.4)

with T.group('map') as g:
    sheet(T, 'map', 0.118, 0.230, 0.0075, 0.395, -0.010, 71.0, 'paper', top=mapface, side=mapside, curl=(0.0, 0.010, 0.004, 0.0), nx=8, ny=12, seed=5, wave=0.002)

def stone(name, rx, ry, rz, painter, seed):
    n, m = 18, 10
    rings = []
    q = np.random.default_rng(seed)
    bumps = [(norm(q.normal(size=3)), q.uniform(-0.14, 0.14)) for _ in range(9)]
    for i in range(m + 1):
        th = math.pi * (i + 0.04) / (m + 0.08)
        ring = []
        for k in range(n):
            ph = 2 * math.pi * k / n
            d = V(math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), -math.cos(th))
            r = 1 + sum(a * max(0.0, float(d @ b)) ** 3 for b, a in bumps)
            ring.append(V(d[0] * rx, d[1] * ry, (max(d[2], -0.72) + 0.72) * rz) * V(r, r, 1 + (r - 1) * 0.5))
        rings.append(ring)
    s = T._solid(name, 'stone', 'body', 0)
    T._grid(s, 'side', rings, flip=False, smooth=65.0)
    T.paint(s, painter)
    return T._done(s)

def stone_paint(rgb, seed, band=False):
    def f(c):
        tex = c.alb / max(float(lin((122, 116, 106)) @ kit.LUMA), 1e-3)
        lum = np.clip(tex @ kit.LUMA, 0.5, 1.6)[..., None]
        c.alb[:] = lin(rgb) * lum ** 0.6
        c.mix((vnoise(c.local / 0.0016, seed) > 0.86) * 0.5, lin((168, 160, 146)))
        c.mix(blotch(c, 0.025, seed + 1, 0.5, 0.66) * 0.35, lin((124, 96, 70)))
        if band:
            z = c.local[..., 0] * 0.6 + c.local[..., 2] + (fbm(c.local, 0.02, seed + 2) - 0.5) * 0.008
            c.mix(np.exp(-((z - 0.016) / 0.0022) ** 2) * 0.85, lin((196, 190, 176)))
        c.dust(0.25)
    return f

with T.group('stone_on_map') as g:
    stone('stone_a', 0.043, 0.031, 0.022, stone_paint((110, 106, 100), 101, True), 7)
    g.place(0.425, -0.012, 33.0)
with T.group('stone_small') as g:
    stone('stone_b', 0.031, 0.022, 0.011, stone_paint((134, 132, 126), 103, True), 11)
    g.place(-0.865, -0.085, 120.0)

# ------------------------------------------------------------ a whelk shell
def shell_paint(c):
    u, v = c.s / max(c.w, 1e-9), c.t / max(c.ht, 1e-9)
    c.alb[:] = lin((190, 176, 150)) * (1 + (fbm(c.P, 0.02, 111) - 0.5) * 0.25)[..., None]
    streak = sstep(0.54, 0.66, vnoise(np.stack([v * 85 + np.sin(u * 9) * 0.8, u * 2.0, v * 0], -1), 113))
    c.mix(streak * 0.55, lin((140, 98, 70)))
    lines = (np.abs(((v * 150 + fbm(c.P, 0.02, 115) * 3) % 1.0) - 0.5) < 0.14).astype(np.float32)
    c.mix(lines * 0.22, lin((126, 106, 82)))
    c.mix(blotch(c, 0.009, 119, 0.55, 0.70) * 0.4, lin((110, 96, 80)), 0.85)
    cords = (np.abs(((u * 26) % 1.0) - 0.5) < 0.17).astype(np.float32)
    c.h += cords * 0.00035 + lines * 0.0003
    c.mix(blotch(c, 0.03, 117, 0.48, 0.66) * 0.45, lin((176, 168, 150)), 0.8)
    inner = sstep(0.945, 0.975, v)
    c.mix(inner * 0.85, lin((200, 138, 116)), 0.25)
    c.mix(sstep(0.975, 0.995, v) * 0.6, lin((86, 52, 40)))
    band = np.abs(((u * 3.0 + 0.2) % 1.0) - 0.5) < 0.09
    c.mix(band * 0.35 * (1 - inner), lin((140, 100, 72)))
    c.rough[:] = np.clip(c.rough + 0.30, 0, 0.8)
    c.dust(0.2)

with T.group('shell') as g:
    turns, per, m = 4.4, 18, 16
    n = int(turns * per)
    rings = []
    for i in range(n + 1):
        th = 2 * math.pi * i / per
        grow = 1.85 ** (th / (2 * math.pi) - turns)                                # each whorl 1.85 times the last
        rt = 0.033 * grow
        cen = V(rt * 0.72 * math.cos(th), rt * 0.72 * math.sin(th), 0.084 * (1 - grow))
        rad = V(math.cos(th), math.sin(th), 0)
        ring = []
        for k in range(m):
            a = 2 * math.pi * k / m
            low = max(0.0, -math.sin(a))
            stretch = 1 + 1.25 * low ** 2                                          # the lower side runs out into the canal
            pinch = 1 - 0.45 * low ** 3
            shoulder = max(0.0, math.cos(a - 0.80)) ** 16
            knob = 1 + 0.22 * shoulder * max(0.0, math.cos(th * 8.0)) ** 3
            ring.append(cen + rad * (rt * math.cos(a) * knob * pinch) + UP * (rt * math.sin(a) * stretch * knob))
        rings.append(ring)
    last = np.array(rings[-1]); cm = last.mean(0)
    back = V(math.sin(turns * 2 * math.pi), -math.cos(turns * 2 * math.pi), 0)
    rings.append(list(cm + (last - cm) * 0.90 - back * 0.0012))               # a thick rolled lip, then the throat
    rings.append(list(cm + (last - cm) * 0.78 + back * 0.003))
    rings.append(list(cm + (last - cm) * 0.62 + back * 0.022))
    rings.append(list(cm + (last - cm) * 0.30 + back * 0.030))
    s = T._solid('whelk', 'glaze', 'body', 0)
    T._grid(s, 'side', rings, flip=False, smooth=70.0)
    T.paint(s, shell_paint)
    T._done(s)
    T.move(g.solids, R=kit.roty(101.0))          # lying on its side
    g.place(-0.760, -0.070, -28.0, settle=False)

# ------------------------------------------------------------ a ball of garden twine
def twine(c):
    c.alb *= (1 + (vnoise(c.P / 0.0009, 121) - 0.5) * 0.55)[..., None]
    c.rough[:] = 0.93
    c.dust(0.3)

def twine_core(c):
    twine(c)
    d = c.local - np.array((0.0, 0.0, 0.036))
    band = np.floor((d[..., 2] + d[..., 0]) / 0.02)
    ang = band * 1.9
    q = (d[..., 0] * np.cos(ang) + d[..., 1] * np.sin(ang) * 0.8 + d[..., 2] * 0.5) / 0.0034
    c.alb *= (0.62 + 0.55 * np.abs((q % 1.0) - 0.5) * 2)[..., None]
    c.h += np.abs((q % 1.0) - 0.5) * 0.0012

SURFS['twine'] = S('Fabric030', 0.05, lin((166, 138, 96)), 0.8, 0.93, 0.5, 1.0)
with T.group('twine') as g:
    cz, rr = 0.036, 0.037
    T.paint(T.lathe('ball', (0, 0, 0), (0, 0, 1), [(0.0, 0.0005), (0.016, 0.001), (0.028, 0.009), (rr - 0.001, 0.027), (rr, 0.040), (0.031, 0.059), (0.018, 0.069), (0.0, 0.072)], 'twine', segs=20, smooth=80.0), twine_core)
    for i in range(11):
        ax = norm(V(R(-1, 1), R(-1, 1), R(-0.25, 1)))
        e = norm(np.cross(ax, V(0.3, 0.2, 0.9)))
        f = np.cross(ax, e)
        off = R(-0.012, 0.012)
        r2 = math.sqrt(rr ** 2 - off ** 2) + 0.0003
        pts = []
        for k in range(19):
            a = 2 * math.pi * k / 18.35            # a wrap's two ends never share a ring
            p = V(0, 0, cz) + ax * off + (e * math.cos(a) + f * math.sin(a)) * r2
            p[2] = min(max(p[2], 0.0022), 0.0725)
            pts.append(p)
        stem(f'wrap{i}', pts, 0.00135, 0.00135, twine, segs=4, surf='twine', per=1)
    g.place(0.615, 0.065, 10.0, settle=False)
stem('twine_tail', [V(0.647, 0.050, 0.030), V(0.668, 0.030, 0.0042), V(0.700, -0.022, 0.0016), V(0.668, -0.070, 0.0016), V(0.615, -0.082, 0.0016), V(0.585, -0.118, 0.0016), V(0.618, -0.142, 0.0016)], 0.00155, 0.0015, twine, segs=4, surf='twine', per=5)

# ------------------------------------------------------------ pothos (Epipremnum aureum), brown dipped pot, one vine along the ledge
PX, PY = 1.02, 0.045
base = potted('pothos', (PX, PY), 0.0,
              lambda: saucer('pothos_saucer', 0.080, 0.017, 'glaze', glaze((118, 82, 50), 131, ring=0.062)),
              lambda: pot('pothos_pot', 0.050, 0.064, 0.105, 'glaze', glaze((168, 150, 118), 133, dip=(0.062, (112, 70, 38))), rim_w=0.003, rim_h=0.012))
zs = base + 0.105 - 0.012
RIM = base + 0.105
axis = (PX, PY)
stalk = plain((110, 128, 62), 0.55, 0.3, 0.01)

def heart(name, at, aim, face, L, age=0.0, droop=0.25):
    """blade from the petiole joint `at` toward `aim`, its upper side toward `face`; lobes reach back past the joint."""
    aim = norm(aim)
    us = np.array((0.0, 0.07, 0.15, 0.25, 0.37, 0.50, 0.63, 0.75, 0.85, 0.93, 1.0))
    hw = L * 0.36 * np.interp(us, (0.0, 0.10, 0.24, 0.42, 0.62, 0.80, 0.93, 1.0), (0.50, 0.86, 1.0, 0.95, 0.74, 0.44, 0.17, 0.02))
    spine = [at + aim * (L * (u - 0.06)) - UP * (L * droop * u * u) for u in us]
    spine = [V(p[0], min(p[1], 0.215), max(p[2], 0.0035)) for p in spine]
    s = blade(name, spine, face, hw, np.full(len(us), 0.0009), fold=0.22 if age < 0.75 else 0.3, cup=0.05 if age < 0.75 else 0.22, wave=0.05 if age < 0.75 else 0.22,
              painter=leaf_paint('pothos', int(rng.integers(1, 9999)), age))
    # pull the two basal edges back into lobes and dip the joint between them
    base_ids = {tuple(np.round(p, 6)): p for p in np.array(s.tri).reshape(-1, 3)}
    moved = {}
    b0 = spine[0]
    for k, p in base_ids.items():
        d = p - b0
        across = np.linalg.norm(d - aim * (d @ aim))
        near = max(0.0, 1 - max(float(d @ aim), 0.0) / (L * 0.16))
        q = p - aim * (L * 0.15 * near * min(across / (hw[0] + 1e-9), 1.0) ** 1.4)
        q[2] = max(q[2], 0.0012)
        moved[k] = q
    s.tri = [[moved[tuple(np.round(p, 6))] for p in np.array(t)] for t in s.tri]

def node_leaf(name, joint, out, size, age=0.0, rise=0.035):
    out = norm(out)
    tip = joint + out * R(0.018, 0.032) + UP * rise
    tip[2] = max(tip[2], 0.006)
    tip[1] = min(tip[1], 0.20)
    stem(name + '_pet', [joint, (joint + tip) / 2 + UP * 0.010, tip], 0.0019, 0.0013, stalk, segs=4)
    face = norm(UP * R(0.55, 1.0) + V(R(-0.35, 0.35), R(-0.55, 0.35), 0))
    heart(name, tip, out + V(R(-.4, .4), R(-.4, .4), R(-.5, 0.05)), face, size, age)

crown = V(PX, PY, zs - 0.004)
# upright growth in the pot
for i, (dx, dy, h) in enumerate(((-0.045, -0.015, 0.075), (0.030, 0.028, 0.110), (0.012, -0.035, 0.055), (-0.014, 0.040, 0.088))):
    mid = crown + V(dx * 0.6, dy * 0.6, h * 0.7)
    top = crown + V(dx * 1.4, dy * 1.4, h)
    stem(f'up{i}', [crown + V(dx * 0.2, dy * 0.2, 0), mid, top], 0.0028, 0.0017, stalk)
    node_leaf(f'ph_u{i}a', mid, V(-dy, dx, 0.1), R(0.055, 0.072), rise=0.022)
    node_leaf(f'ph_u{i}b', top, V(dx, dy, 0), R(0.062, 0.088), rise=0.018)
    if i % 2 == 0:
        node_leaf(f'ph_u{i}c', top, V(dy, -dx, 0), R(0.040, 0.052), rise=0.026)
for i, az in enumerate((0.4, 2.0, 3.4, 4.4, 5.4)):
    j = crown + V(math.cos(az), math.sin(az), 0) * 0.038 + UP * 0.012
    node_leaf(f'ph_c{i}', j, V(math.cos(az), math.sin(az), 0), R(0.058, 0.085), 0.55 if i == 3 else 0.0, rise=R(0.008, 0.035))
# the long vine: over the rim, down, and along the ledge toward the viewer's right
vine = [crown + V(0.02, -0.01, 0), V(PX + 0.062, PY - 0.035, RIM + 0.014), V(PX + 0.092, PY - 0.058, 0.060), V(PX + 0.118, PY - 0.078, 0.0032),
        V(PX + 0.175, PY - 0.118, 0.0026), V(PX + 0.248, PY - 0.104, 0.0024), V(PX + 0.300, PY - 0.130, 0.0019), V(PX + 0.352, PY - 0.150, 0.0016)]
stem('vine', vine, 0.0030, 0.0016, stalk, per=3)
for i, (k, side, sz, age) in enumerate(((1, -1, 0.072, 0.0), (2, 1, 0.078, 0.0), (3, -1, 0.050, 0.0), (4, 1, 0.070, 0.0), (5, -1, 0.062, 0.55), (6, 1, 0.052, 0.0), (7, -1, 0.034, 0.0))):
    j = vine[k]
    d = norm(vine[min(k + 1, 7)] - vine[k - 1])
    out = norm(np.cross(UP, d)) * side + d * 0.5
    node_leaf(f'ph_v{i}', j, out, sz, age, rise=0.014 if k > 2 else 0.028)
with T.group('pothos_fallen') as g:
    heart('ph_dead', V(0, 0, 0.012), V(1, 0, 0), UP, 0.072, 1.0, droop=0.12)
    dry = g.solids[0]
    def crumple(p):
        a = p[0] * 190 + p[1] * 70
        b = p[1] * 230 - p[0] * 90
        return p + V(0.0015 * math.sin(b), 0.0012 * math.sin(a * 1.3), 0.0042 * math.sin(a) * math.sin(b) + 3.6 * p[1] * p[1])
    dry.tri = [[crumple(p) for p in np.array(tri)] for tri in dry.tri]
    T._done(dry)
    stem('ph_dead_stalk', [V(-0.004, 0, 0.013), V(-0.016, 0.003, 0.008), V(-0.030, 0.012, 0.007)], 0.0013, 0.0009, plain((128, 100, 66), 0.85, 0.3, 0.004), segs=4)
    lay(g, PX - 0.135, PY - 0.150, 160.0)

# nothing may dip into the ledge (a leaf's waved edge would, and would lift everything else off it): a soft, order-keeping floor
H = 0.0006
for s in T.solids:
    if s.tri and np.array(s.tri)[..., 2].min() < -1e-5:
        print('floored', s.name, round(float(np.array(s.tri)[..., 2].min()) * 1000, 2), 'mm')
        s.tri = [[p if p[2] >= H else V(p[0], p[1], H * math.exp((p[2] - H) / H)) for p in np.array(tri)] for tri in s.tri]
        T._done(s)

# ------------------------------------------------------------ as it was left: two clumps, a long bare stretch, a glass on its own
# Everything above is built in a workshop row; each thing is now carried, turned by its own angle, to where it lies.
# Seen from the room the wide curtain covers x -2.05..-1.06, a floor plant hides about -0.92..-0.18 and the gathered
# curtain starts at 1.59, so the main clump is right of the middle.
# x is the final GLB x, y the depth from the wall's inner face (GLB z = -y).
solids = [s for s in T.solids if s.tri]

def pick(*prefixes):
    return [s for s in solids if s.name.startswith(prefixes)]

def mid(ss):
    p = np.concatenate([np.array(s.tri).reshape(-1, 3) for s in ss])
    return (p.min(0) + p.max(0)) / 2

def carry(ss, anchor, to, turn):
    Rz = kit.rotz(turn)
    a = V(anchor[0], anchor[1], 0.0)
    T.move(ss, R=Rz, T=V(to[0], to[1], 0.0) - Rz @ a)

dry = pick('ph_dead')
jade, spider = pick('jade'), pick('spider')
pothos = [s for s in pick('pothos', 'ph_', 'up', 'vine') if s not in dry]
twine_all = pick('ball', 'wrap', 'twine_tail')
JA, SA, PA = mid(pick('jade_saucer')), mid(pick('spider_saucer')), mid(pick('pothos_saucer'))
J, Sp, Po = (0.975, 0.322), (0.655, 0.186), (-0.845, 0.243)
carry(jade, JA, J, 68.0)                                               # near the glass
carry(spider, SA, Sp, -17.0)                                           # nearer the room, leaves into the jade's
carry(pothos, PA, Po, 200.0)                                           # its vine runs off behind the left curtain
carry(pick('whelk'), mid(pick('whelk')), (1.040, 0.188), 74.0)        # pushed in by the jade's saucer
carry(pick('stone_b'), mid(pick('stone_b')), (0.952, 0.214), -52.0)
carry(dry, mid(dry), (-0.490, 0.172), -63.0)                           # the one thing in the bare stretch
paper = pick('map', 'stone_a')
carry(paper, mid(pick('map')), (-0.012, 0.248), 152.0)
carry(twine_all, mid(pick('ball')), (0.168, 0.305), -28.0)             # the ball at the back, its tail trailing forward
carry(pick('tumbler', 'residue', 'tideline'), mid(pick('tumbler')), (-0.168, 0.074), 0.0)      # off on its own, near the front

# dry soil knocked out beside the spider's saucer: real crumbs, opaque
crumb_rng = np.random.default_rng(77)
def crumb_paint(c):
    soil_paint(c)
    c.alb[:] = c.alb * 0.35 + lin((126, 98, 70)) * 0.75        # dry, so paler than the soil in the pot
for i in range(46):
    d = abs(float(crumb_rng.normal(0, 0.022)))
    ang = float(crumb_rng.normal(-1.05, 0.34))
    r = float(crumb_rng.uniform(0.0016, 0.0048)) * (1.0 - min(d, 0.07) * 6)
    x = Sp[0] + math.cos(ang) * (0.108 + d)
    y = max(Sp[1] + math.sin(ang) * (0.108 + d), 0.038)
    q = T.lathe(f'crumb{i}', (x, y, 0.0), (0, 0, 1), [(r * 0.75, 0.0), (r, r * 0.45), (r * 0.6, r * 0.85), (r * 0.18, r)], 'soil', segs=5, smooth=50.0, collide=False)
    T.paint(q, crumb_paint)
solids = [s for s in T.solids if s.tri]

# leaves stay off the glass side and off the room side: an order-keeping squeeze at both ends of the depth
def squeeze(y, lo_=0.033, hi_=0.416, k=0.022):
    if y > hi_ - k: return hi_ - k + k * (1 - math.exp(-(y - (hi_ - k)) / k))
    if y < lo_ + k: return lo_ + k - k * (1 - math.exp(-((lo_ + k) - y) / k))
    return y

for s in solids:
    p = np.array(s.tri)
    if p[..., 1].min() < 0.055 or p[..., 1].max() > 0.394:
        s.tri = [[V(q[0], squeeze(q[1]), q[2]) for q in np.array(tri)] for tri in s.tri]
        T._done(s)

P = np.concatenate([np.array(s.tri).reshape(-1, 3) for s in solids])
lo, hi = P.min(0), P.max(0)
off = V(0, 0, -lo[2])
print('bounds x', np.round([lo[0], hi[0]], 4), 'y', np.round([lo[1], hi[1]], 4), 'z', np.round([lo[2], hi[2]], 4))
for nm, ss in (('jade', jade), ('spider', spider), ('pothos', pothos), ('paper', paper), ('twine', twine_all), ('dry', dry)):
    q = np.concatenate([np.array(s.tri).reshape(-1, 3) for s in ss])
    print('cluster', nm, 'x', np.round([q[:, 0].min(), q[:, 0].max()], 3), 'y', np.round([q[:, 1].min(), q[:, 1].max()], 3))
assert lo[0] >= -1.35 and hi[0] <= 1.30 and lo[1] >= 0.03 and hi[1] <= 0.42 and lo[2] >= -0.0002 and hi[2] - lo[2] <= 0.3556, 'outside the bounds'
print('footprint', hi - lo, 'offset', off, 'tris', sum(len(s.tri) for s in T.solids))
T.move([s for s in T.solids if s.tri], T=off)

kit.export(T, 'things left on a window ledge',
    ['jade plant in terracotta with saucer, spider plant in a chipped cream pot with a water-stained saucer and dry leaves, pothos in a dipped pot with a vine along the ledge, whelk shell, two beach stones, folded yellowed road map (invented title), empty tumbler with dried water, ball of garden twine, a little spilled dry soil, laid unevenly in clumps with bare stretches: all modelled by script; finishes from CC0 scans; colours chosen'],
    ['photo-refs/photos/house-inside-and-yard/kitchen-ca/154380084.jpg (spider plant in a pot: strap leaves arching and hanging, mixed lengths)',
     'photo-refs/photos/house-inside-and-yard/kitchen-ca/141614100.jpg (things left by a window over a sink: spaced, unaligned)'],
    dict(jade='leaves 3.8-5.8 cm, plant 35 cm with pot (not found, chosen; a small indoor specimen)', spider_plant='leaf length 11-34 cm, width 11-19 mm, within 20-45 cm and 6-25 mm (en.wikipedia.org/wiki/Chlorophytum_comosum)',
         pothos='leaves 3.4-8.8 cm, under the 10 cm of trailing potted stems (en.wikipedia.org/wiki/Epipremnum_aureum)',
         pots='rim diameter x height 13.6 x 11.2, 16.4 x 12.5, 13.4 x 10.5 cm; saucers 16.4, 20.4, 16.8 cm (not found, chosen: usual 5-6 in shop pots)',
         tumbler='7.2 cm rim, 13.2 cm high (not found, chosen)', road_map='11.8 x 23 cm folded (not found, chosen; recalled US folded map about 4 x 9 in)',
         whelk='about 12 cm long (not found, chosen)', stones='8.6 and 6.2 cm (not found, chosen)', twine='7.4 cm ball, 3 mm twine (not found, chosen)'),
    collision=(), limit=25000, res=2048, fonts=['oswald', 'librefranklin'],
    extra=dict(origin='inner face of the front wall, at the ledge top, middle of the window; +Z faces the room, everything stands behind (z < 0)',
               ledge_fit_m=dict(ledge_front_z=0.046, glass_z=-0.75, window_width=3.9, open_x=[-1.05, 1.55], ledge_top_over_floor=0.524)))

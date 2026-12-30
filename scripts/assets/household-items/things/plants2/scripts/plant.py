"""plant_leafy_tall (rubber plant, Ficus elastica, glazed pot) and plant_broadleaf_small (cast-iron plant,
Aspidistra elatior, terracotta pot), all real geometry, no alpha. Built straight in glTF space (+Y up, +Z front;
the window side is -Z). Every leaf is one closed thin shell with its own place in the leaf atlas.
sh blender.sh plant.py [tall|small ...]"""
import bpy, os, sys, json, math, hashlib, datetime, struct
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import glbw, uvlib
from lib import load, save, resize, dilate, lin, srgb, sm, args
P2 = os.path.dirname(HERE); W = f'{P2}/work'; OUT = f'{P2}/out'
ROOT = os.path.dirname(os.path.dirname(P2))
SURF = f'{ROOT}/hard/surfaces'
UP = np.array((0.0, 1.0, 0.0))
F32 = np.float32

def nz(v): return v / max(np.linalg.norm(v), 1e-12)
def col(*c): return np.array(c, F32)
def mix(a, c, t): return a + (c - a) * np.clip(t, 0, 1)[..., None]

# ---------------- noise in metres ----------------
def _hash(i, j, k, seed):
    h = (i * 374761393 + j * 668265263 + k * 2147483647 + seed * 1442695041) & 0x7fffffff
    h = ((h ^ (h >> 13)) * 1274126177) & 0x7fffffff
    return ((h ^ (h >> 16)) & 0xffff) / 65535.0

def noise(x, y, z, cell, seed):
    x, y, z = np.broadcast_arrays(np.asarray(x) / cell, np.asarray(y) / cell, np.asarray(z) / cell)
    ix, iy, iz = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64), np.floor(z).astype(np.int64)
    fx, fy, fz = x - ix, y - iy, z - iz
    fx, fy, fz = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy), fz * fz * (3 - 2 * fz)
    out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                out = out + _hash(ix + a, iy + b, iz + c, seed) * (fx if a else 1 - fx) * (fy if b else 1 - fy) * (fz if c else 1 - fz)
    return out.astype(F32)

def fbm(x, y, z, cell, seed): return 0.6 * noise(x, y, z, cell, seed) + 0.28 * noise(x, y, z, cell / 2.7, seed + 1) + 0.12 * noise(x, y, z, cell / 7, seed + 2)

def crazing(x, y, z, cell, seed):
    """distance to the nearest border of a 3D cell pattern, in cells (small on a crack)."""
    px, py, pz = x / cell, y / cell, z / cell
    ix, iy, iz = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64), np.floor(pz).astype(np.int64)
    d1 = np.full(px.shape, 9.0); d2 = np.full(px.shape, 9.0)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                i, j, k = ix + a, iy + b, iz + c
                d = np.sqrt((i + _hash(i, j, k, seed) - px) ** 2 + (j + _hash(i, j, k, seed + 1) - py) ** 2 + (k + _hash(i, j, k, seed + 2) - pz) ** 2)
                m = d < d1
                d2 = np.where(m, d1, np.minimum(d2, d)); d1 = np.where(m, d, d1)
    return d2 - d1

# ---------------- geometry collector ----------------
class Geo:
    def __init__(self): self.parts = {}
    def add(self, mat, V, F, UV):
        """V (n,3), F (m,3) int, UV (m,3,2) v up. Smooth normals over the shared vertices of this part."""
        V = np.asarray(V, float); F = np.asarray(F, int); UV = np.asarray(UV, float)
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        N = np.zeros_like(V)
        for k in range(3): np.add.at(N, F[:, k], fn)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
        self.parts.setdefault(mat, []).append((V[F], N[F], UV))
    def count(self): return sum(len(p[0]) for ps in self.parts.values() for p in ps)

def shelf_pack(sizes, side, pad):
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i][1])
    def attempt(k):
        x = y = row = 0; out = [None] * len(sizes)
        for i in order:
            w, h = int(math.ceil(sizes[i][0] * k)) + 2 * pad, int(math.ceil(sizes[i][1] * k)) + 2 * pad
            if x + w > side: x = 0; y += row; row = 0
            if x + w > side or y + h > side: return None
            out[i] = (x, y, w, h); x += w; row = max(row, h)
        return out
    lo, hi = 10.0, 20000.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if attempt(mid): lo = mid
        else: hi = mid
    return attempt(lo), lo

# ---------------- a leaf ----------------
FICUS_S = [0, .035, .09, .17, .27, .38, .49, .60, .70, .79, .86, .915, .95, .975, 1.0]
FICUS_W = [0, .40, .64, .84, .96, 1.0, .99, .93, .82, .66, .47, .28, .14, .065, 0]
ASPI_S = [0, .03, .08, .15, .23, .32, .42, .52, .62, .71, .79, .86, .92, .965, 1.0]
ASPI_W = [0, .085, .16, .33, .55, .79, .95, 1.0, .95, .83, .66, .47, .29, .14, 0]
COLS = np.array([-1, -0.55, 0, 0.55, 1.0])
FICUS_R = [0, .015, .036, .065, .1, .145, .195, .25, .31, .37, .44, .51, .58, .65, .72, .785, .845, .895, .932, .958, .975, .989, 1.0]
ASPI_R = [0, .025, .055, .09, .13, .175, .225, .28, .335, .39, .45, .51, .57, .63, .69, .745, .8, .85, .895, .93, .958, .981, 1.0]

def smooth(s, S, Wt):
    """catmull-rom through the outline table."""
    S = np.array(S); Wt = np.array(Wt)
    s = np.clip(np.asarray(s, float), 0, 1)
    i = np.clip(np.searchsorted(S, s, 'right') - 1, 0, len(S) - 2)
    m = np.gradient(Wt, S)
    h = S[i + 1] - S[i]; t = (s - S[i]) / h
    return np.maximum((2 * t ** 3 - 3 * t ** 2 + 1) * Wt[i] + (t ** 3 - 2 * t ** 2 + t) * h * m[i] + (-2 * t ** 3 + 3 * t ** 2) * Wt[i + 1] + (t ** 3 - t ** 2) * h * m[i + 1], 0)

class Leaf:
    """one blade: frame along an arched midrib, closed thin shell. Spec in metres and radians."""
    def __init__(self, kind, base, az, e0, L, Wm, droop, roll=0.0, twist=0.0, fold=0.1, wave=0.003, waves=2.5, phase=0.0,
                 side_bend=0.0, tear=None, hole=None, age=0.0, tip=0.0, dust=0.3, young=0.0, seed=1, dead=False, midrib=1.0):
        self.__dict__.update({k: v for k, v in locals().items() if k != 'self'})
        S, Wt = (FICUS_S, FICUS_W) if kind == 'ficus' else (ASPI_S, ASPI_W)
        rows = list(FICUS_R if kind == 'ficus' else ASPI_R)
        if tear:
            st = tear[0]
            rows = sorted([r for r in rows if abs(r - st) > 0.03] + [st - 0.022, st, st + 0.012])
        if hole:
            rows = sorted(set(rows))
        self.rows = np.array(rows)
        self.width = lambda s: smooth(s, S, Wt) * Wm
        # midrib: integrate a falling elevation
        fine = np.linspace(0, 1, 201)
        el = e0 - droop * fine ** 1.5
        a = az + side_bend * fine ** 2
        d = np.stack([np.cos(el) * np.sin(a), np.sin(el), np.cos(el) * np.cos(a)], 1)
        pts = np.concatenate([[np.zeros(3)], np.cumsum((d[1:] + d[:-1]) / 2 * (L / 200), axis=0)]) + base
        self.fine, self.pts, self.dirs, self.az_f = fine, pts, d, a

    def frame(self, s):
        p = np.array([np.interp(s, self.fine, self.pts[:, k]) for k in range(3)])
        T = nz(np.array([np.interp(s, self.fine, self.dirs[:, k]) for k in range(3)]))
        a = np.interp(s, self.fine, self.az_f)
        h = np.array((math.sin(a), 0, math.cos(a)))
        S = nz(np.cross(UP, h)); N = nz(np.cross(T, S))
        r = self.roll + self.twist * s
        return p, T, S * math.cos(r) + N * math.sin(r), N * math.cos(r) - S * math.sin(r)

    def us(self, i):
        """lateral positions (-1..1) of the columns in row i: a tear pulls one side in."""
        u = COLS.copy()
        if self.tear:
            st, sg, depth = self.tear
            if abs(self.rows[i] - st) < 1e-9: u[np.sign(u) == sg] *= (1 - depth)
        return u

    def point(self, s, u, face, inner=False):
        p, T, S, N = self.frame(s)
        w = float(self.width(s))
        au = abs(u)
        z = self.fold * au ** 1.3 * w
        z += self.wave * au ** 2 * math.sin(2 * math.pi * self.waves * s + self.phase + (1.9 if u > 0 else 0)) * math.sin(math.pi * s) ** 0.3
        rib = self.midrib * (1 - s) ** 0.6
        if au < 0.01: z += -0.0009 * rib if face > 0 else -0.0022 * rib
        if not inner and au < 0.99 and 0 < s < 1:
            z += face * 0.00045 * (1 - au ** 4)
        return p + S * (u * w) + N * z

    def build(self):
        """returns (V, F, uvflat) per face side: uvflat are (along, across) in metres, per corner."""
        R = self.rows; n = len(R)
        sides = []
        for face in (1, -1):
            V = []; F = []; Q = []; idx = {}
            def vert(key, pos, q):
                if key not in idx:
                    idx[key] = len(V); V.append(pos); Q.append(q)
                return idx[key]
            def g(i, j):
                if i == 0: return vert(('base',), self.point(0, 0, face), (0, 0))
                if i == n - 1: return vert(('tip',), self.point(1, 0, face), (self.L, 0))
                u = self.us(i)[j]; s = R[i]
                return vert((i, j), self.point(s, u, face), (s * self.L, face * u * float(self.width(s))))
            def tri(a, b, c):
                if len({a, b, c}) == 3:
                    F.append((a, b, c) if face > 0 else (a, c, b))
            hole = self.hole
            for i in range(n - 1):
                for j in range(4):
                    a, b, c, d = (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)
                    if i == 0: tri(g(*a), g(*b), g(*c)); continue
                    if i == n - 2: tri(g(*a), g(*b), g(*d)); continue
                    q = [g(*a), g(*b), g(*c), g(*d)]
                    if hole and i == hole[0] and j == hole[1]:
                        rng = np.random.default_rng(self.seed + 99)
                        u0, u1 = COLS[j], COLS[j + 1]; s0, s1 = R[i], R[i + 1]
                        inner = []
                        for k, (fs, fu) in enumerate(((0.28, 0.36), (0.50, 0.27), (0.74, 0.40), (0.68, 0.66), (0.47, 0.74), (0.33, 0.60))):
                            fs += rng.uniform(-0.07, 0.07); fu += rng.uniform(-0.07, 0.07)
                            sh = s0 + (s1 - s0) * fs; u = u0 + (u1 - u0) * fu
                            inner.append(vert(('h', k), self.point(sh, u, face, inner=True), (sh * self.L, face * u * float(self.width(sh)))))
                        self.hole_at = ((s0 + s1) / 2 * self.L, (u0 + u1) / 2 * float(self.width((s0 + s1) / 2)))
                        a_, b_, c_, d_ = q; k0, k1, k2, k3, k4, k5 = inner
                        for t_ in ((a_, k1, k0), (a_, b_, k1), (b_, k2, k1), (b_, c_, k3), (b_, k3, k2), (c_, k4, k3), (c_, d_, k4), (d_, k5, k4), (d_, a_, k0), (d_, k0, k5)):
                            tri(*t_)
                        continue
                    tri(q[0], q[1], q[2]); tri(q[0], q[2], q[3])
            F = np.array(F)
            Q = np.array(Q, float)
            sides.append((np.array(V), F, Q[F]))
        return sides

    def samples(self):
        return np.array([self.point(s, u, 1) for s in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0) for u in (-0.9, -0.3, 0.3, 0.9)])

# ---------------- tubes (stem, petioles, spikes) ----------------
def bez(p0, p1, p2, p3, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3

def tube(path, rad, sides):
    """closed tube with pointed ends. Returns V, F, flat uv (length m, circumference m) per corner, total length."""
    n = len(path); V = []; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    prev = None
    for i in range(n):
        d = nz(path[min(i + 1, n - 1)] - path[max(i - 1, 0)])
        e = np.cross(d, (1.0, 0, 0) if abs(d[0]) < 0.8 else (0, 0, 1.0)) if prev is None else prev - d * (prev @ d)
        e = nz(e); prev = e; f = np.cross(d, e)
        for s in range(sides):
            a = 2 * math.pi * s / sides
            V.append(path[i] + (e * math.cos(a) + f * math.sin(a)) * rad[i])
    c0 = len(V); V.append(path[0] - nz(path[1] - path[0]) * rad[0] * 0.5)
    c1 = len(V); V.append(path[-1] + nz(path[-1] - path[-2]) * rad[-1] * 0.8)
    C = 2 * math.pi * float(rad.max())
    F = []; Q = []
    pad = float(rad.max()) * 1.2
    for i in range(n - 1):
        for s in range(sides):
            a, b = i * sides + s, i * sides + (s + 1) % sides
            y0, y1 = C * s / sides, C * (s + 1) / sides
            F.append((a, b, b + sides)); Q.append(((l[i] + pad, y0), (l[i] + pad, y1), (l[i + 1] + pad, y1)))
            F.append((a, b + sides, a + sides)); Q.append(((l[i] + pad, y0), (l[i + 1] + pad, y1), (l[i + 1] + pad, y0)))
    for s in range(sides):
        y0, y1 = C * s / sides, C * (s + 1) / sides
        F.append((c0, (s + 1) % sides, s)); Q.append(((0.0, (y0 + y1) / 2), (pad, y1), (pad, y0)))
        k = (n - 1) * sides
        F.append((c1, k + s, k + (s + 1) % sides)); Q.append(((l[-1] + 2 * pad, (y0 + y1) / 2), (l[-1] + pad, y0), (l[-1] + pad, y1)))
    return np.array(V), np.array(F), np.array(Q), (float(l[-1] + 2 * pad), C)

# ---------------- lathe (pot, saucer) ----------------
def lathe(profile, seg, warp=None):
    """profile [(r, y)] from the bottom centre round to the inner centre. flat uv = (turn 0..1, arclength m)."""
    pr = np.array(profile, float)
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]
    V = []; ids = []
    for k, (r, y) in enumerate(pr):
        if r == 0:
            ids.append([len(V)] * (seg + 1)); V.append((0, y, 0)); continue
        row = []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            rr, yy = (warp(k, a, r, y) if warp else (r, y))
            row.append(len(V)); V.append((rr * math.cos(a), yy, rr * math.sin(a)))
        ids.append(row + [row[0]])
    F = []; Q = []
    for k in range(len(pr) - 1):
        for i in range(seg):
            a, b, c, d = ids[k][i], ids[k + 1][i], ids[k + 1][i + 1], ids[k][i + 1]
            qa, qb, qc, qd = (i / seg, l[k]), (i / seg, l[k + 1]), ((i + 1) / seg, l[k + 1]), ((i + 1) / seg, l[k])
            if pr[k][0] == 0: F.append((a, b, c)); Q.append((((i + .5) / seg, l[k]), qb, qc))
            elif pr[k + 1][0] == 0: F.append((a, b, d)); Q.append((qa, ((i + .5) / seg, l[k + 1]), qd))
            else: F += [(a, b, c), (a, c, d)]; Q += [(qa, qb, qc), (qa, qc, qd)]
    return np.array(V, float), np.array(F), np.array(Q, float), l

# ---------------- pictures ----------------
class Atlas:
    def __init__(self, n, base=(0.1, 0.1, 0.1), rough=0.7):
        self.n = n
        self.a = np.zeros((n, n, 3), F32) + col(*base)
        self.nm = np.zeros((n, n, 3), F32) + col(0.5, 0.5, 1.0)
        self.o = np.zeros((n, n, 3), F32) + col(1.0, rough, 0.0)
        self.done = np.zeros((n, n), bool)
    def put(self, x, y, a, rough, h=None, px=None, ao=None, nm=None):
        """a linear colour (h,w,3), rough (h,w), height in metres with its pixel size (mx, my)."""
        hh, ww = a.shape[:2]
        self.a[y:y + hh, x:x + ww] = a
        self.o[y:y + hh, x:x + ww, 1] = rough
        if ao is not None: self.o[y:y + hh, x:x + ww, 0] = ao
        if h is not None:
            mx, my = px
            gx = np.gradient(h, axis=1) / mx; gy = np.gradient(h, axis=0) / my
            v = np.stack([-gx, gy, np.ones_like(h)], -1); v /= np.linalg.norm(v, axis=-1, keepdims=True)
            self.nm[y:y + hh, x:x + ww] = v * 0.5 + 0.5
        if nm is not None: self.nm[y:y + hh, x:x + ww] = nm
        self.done[y:y + hh, x:x + ww] = True
    def files(self, stem):
        a = srgb(np.clip(self.a, 0.012, 0.80)).astype(F32)
        a = dilate(a, self.done, 6); o = dilate(self.o, self.done, 6); n = dilate(self.nm, self.done, 6)
        out = {}
        for k, v, q in (('albedo', a, 93), ('normal', n, 92), ('orm', o, 90)):
            p = f'{W}/{stem}_{k}.jpg'; save(v.astype(F32), p, 'JPEG', q); out[k] = p
        return out

def paint_leaf(atlas, rect, k, pad, lf, face):
    """the whole rectangle, as a function of place on the flat blade (metres): X along the midrib, Y across."""
    x, y, w, h = rect
    L, Wm = lf.L, lf.Wm
    X = ((np.arange(w) + 0.5 - pad) / k)[None, :] * np.ones((h, 1))
    Y = (Wm * 1.06 - (np.arange(h) + 0.5 - pad) / k)[:, None] * np.ones((1, w))
    Yg = Y * face        # the blade's own lateral coordinate
    s = np.clip(X / L, 0, 1)
    wd = np.maximum(lf.width(s), 1e-4)
    rel = Yg / wd; ar = np.abs(rel)
    Z = np.full_like(X, 0.37 * lf.seed)
    sd = lf.seed * 7
    big = fbm(X, Yg, Z, 0.045, sd); mid = fbm(X, Yg, Z, 0.012, sd + 3); fine = noise(X, Yg, Z, 0.0012, sd + 5)
    ficus = lf.kind == 'ficus'
    if ficus:
        base = col(0.033, 0.078, 0.022) if face > 0 else col(0.080, 0.135, 0.038)
        if lf.young and face > 0: base = mix(base[None], col(0.085, 0.052, 0.022)[None], np.array([lf.young]))[0]
        veincol = col(0.070, 0.135, 0.040) if face > 0 else col(0.13, 0.19, 0.070)
        ribcol = col(0.16, 0.21, 0.060) if face > 0 else col(0.20, 0.22, 0.075)
        if lf.young: ribcol = col(0.20, 0.070, 0.035)
    else:
        base = col(0.033, 0.077, 0.025) if face > 0 else col(0.060, 0.112, 0.040)
        if lf.young and face > 0: base = col(0.052, 0.118, 0.030)
        veincol = col(0.055, 0.118, 0.036) if face > 0 else col(0.095, 0.160, 0.060)
        ribcol = col(0.11, 0.17, 0.052) if face > 0 else col(0.14, 0.20, 0.070)
    a = base * (0.80 + 0.40 * big[..., None]) * (0.93 + 0.14 * mid[..., None]) * (0.96 + 0.08 * fine[..., None])
    ribw = (0.0024 if ficus else 0.0017) * (1 - 0.8 * s) * lf.midrib + 0.00035
    rib = np.exp(-(Yg / ribw) ** 2)
    hgt = np.zeros_like(X)
    if ficus:
        t = X - np.abs(Yg) * 0.32 - 0.0025 * np.sin(ar * 2.6) + 0.0012 * (mid - 0.5)
        ph = (t / 0.0062) % 1.0
        vein = np.exp(-((ph - 0.5) / 0.11) ** 2) * sm(1 - ar, 0.04, 0.16) * (0.5 + 0.8 * noise(np.floor(t / 0.0062) * 0.01, Yg * 0, Z, 0.01, sd + 9))
        coll = np.exp(-((ar - 0.93) / 0.018) ** 2)
        hgt += 0.00010 * vein + 0.00006 * coll
        a = mix(a, veincol, 0.55 * vein + 0.3 * coll)
        a = mix(a, col(0.11, 0.14, 0.035), 0.7 * sm(ar, 0.965, 0.995))
    else:
        t = Yg / (wd / Wm) ** 0.85 + 0.0006 * (big - 0.5)
        ph = (np.abs(t) / 0.0047) % 1.0
        vein = np.exp(-((ph - 0.5) / 0.13) ** 2)
        strong = np.exp(-((np.abs(t) - 0.0165) / 0.0012) ** 2) + np.exp(-((np.abs(t) - 0.031) / 0.0012) ** 2)
        hgt += 0.00013 * vein + 0.00030 * strong
        a = mix(a, veincol, 0.28 * vein + 0.34 * strong * (0.5 + mid))
    a = mix(a, ribcol, 0.92 * rib)
    hgt += (0.00045 if face > 0 else 0.00070) * np.exp(-(Yg / (ribw * 1.6)) ** 2) + 0.00005 * (mid - 0.5) + 0.000025 * fine
    rough = (0.31 if ficus else 0.40) + 0.10 * (mid - 0.5) + 0.06 * (fine - 0.5) if face > 0 else 0.66 + 0.1 * (mid - 0.5)
    rough = rough * np.ones_like(X)
    dry = np.zeros_like(X)
    if not lf.dead:
        # old age: yellow from the edge and the tip inward, the veins stay green longest
        if lf.age > 0:
            f = 0.55 * sm(ar, 0.25, 1.0) + 0.55 * sm(s, 0.35, 1.0) + 1.1 * (fbm(X, Yg, Z, 0.035, sd + 11) - 0.5)
            yel = sm(f, 1.12 - 1.15 * lf.age, 1.42 - 1.15 * lf.age)
            ycol = col(0.23, 0.175, 0.030) if face > 0 else col(0.30, 0.25, 0.055)
            turning = sm(f, 0.85 - 1.15 * lf.age, 1.30 - 1.15 * lf.age)
            a = mix(a, col(0.115, 0.155, 0.022) * (0.8 + 0.4 * mid[..., None]), turning)
            a = mix(a, ycol * (0.8 + 0.4 * mid[..., None]), yel * (0.55 + 0.45 * fbm(X, Yg, Z, 0.009, sd + 12)) * (1 - 0.45 * vein - 0.3 * rib))
            spot = sm(fbm(X, Yg, Z, 0.0055, sd + 13), 0.72, 0.80) * yel
            a = mix(a, col(0.10, 0.052, 0.018), spot); dry = np.maximum(dry, spot)
        # brown, dry tip with a yellow border
        if lf.tip > 0:
            edge = X - (L - lf.tip) + 0.016 * (fbm(X, Yg, Z, 0.014, sd + 15) - 0.5) * 2 - 0.35 * lf.tip * sm(ar, 0.5, 1.0)
            halo = sm(edge, -0.016, -0.002); br = sm(edge, -0.0015, 0.0015)
            a = mix(a, col(0.33, 0.24, 0.030), halo * 0.85 * (1 - 0.3 * vein))
            bc = mix(col(0.085, 0.043, 0.017) * np.ones_like(a), col(0.24, 0.155, 0.068), sm(fbm(X * 0.35, Yg * 2.5, Z, 0.008, sd + 17), 0.42, 0.62))
            a = mix(a, bc, br)
            a = mix(a, col(0.045, 0.022, 0.010), np.exp(-(edge / 0.0012) ** 2))
            dry = np.maximum(dry, br); hgt += br * 0.00035 * (fbm(X, Yg, Z, 0.006, sd + 19) - 0.5)
        if lf.tear:
            st, sg, depth = lf.tear
            d = np.hypot(X - st * L, (Yg * sg - lf.width(st) * (1 - depth * 0.5)) * 0.55) + 0.006 * (mid - 0.5)
            br = sm(-d, -0.011, -0.006) * sm(ar, (1 - depth) - 0.08, 1 - depth + 0.08)
            a = mix(a, col(0.11, 0.062, 0.022), br); dry = np.maximum(dry, br)
        if lf.hole and hasattr(lf, 'hole_at'):
            hx, hy = lf.hole_at
            d = np.hypot(X - hx, Yg - hy) + 0.005 * (mid - 0.5)
            a = mix(a, col(0.20, 0.16, 0.030), sm(-d, -0.017, -0.010) * 0.6)
            a = mix(a, col(0.095, 0.050, 0.018), sm(-d, -0.011, -0.0085))
        # a few scars and old specks
        sp = sm(noise(X, Yg, Z, 0.0032, sd + 21), 0.84, 0.90) * sm(noise(X, Yg, Z, 0.03, sd + 22), 0.55, 0.75)
        a = mix(a, col(0.14, 0.095, 0.032), sp * 0.8)
    else:
        base = col(0.20, 0.125, 0.045) if face > 0 else col(0.26, 0.19, 0.085)
        a = base * (0.55 + 0.9 * big[..., None]) * (0.85 + 0.3 * mid[..., None])
        a = mix(a, col(0.07, 0.035, 0.014), sm(fbm(X, Yg, Z, 0.022, sd + 23), 0.5, 0.68))
        a = mix(a, col(0.34, 0.25, 0.09), rib * 0.8 + 0.3 * vein)
        a = mix(a, col(0.09, 0.045, 0.018), sm(ar, 0.82, 1.0))
        dry = np.ones_like(X)
        hgt += 0.0007 * (fbm(X, Yg, Z, 0.009, sd + 25) - 0.5) + 0.0002 * vein
    if face > 0 and lf.dust > 0:
        du = lf.dust * np.clip(0.10 + 0.55 * sm(fbm(X, Yg, Z, 0.05, sd + 31), 0.35, 0.8) + 0.25 * rib + 0.25 * sm(ar, 0.1, 0.0)
                               + 0.35 * sm(noise(X, Yg, Z, 0.0009, sd + 33), 0.66, 0.9), 0, 1)
        wipe = sm(np.abs((X * 0.6 + Yg * 0.8 + 0.01 * big) % 0.09 - 0.045), 0.010, 0.022)
        du = du * (0.6 + 0.4 * wipe)
        a = mix(a, col(0.18, 0.17, 0.13), du * 0.28)
        rough = rough + du * 0.42
        drop = sm(noise(X, Yg, Z, 0.0045, sd + 35), 0.86, 0.89) * sm(noise(X, Yg, Z, 0.04, sd + 36), 0.55, 0.7)
        a = mix(a, col(0.24, 0.24, 0.20), drop * 0.5 * lf.dust); rough += 0.2 * drop
    rough = np.clip(np.where(dry > 0, rough * (1 - dry) + 0.78 * dry, rough), 0.27, 0.92)
    atlas.put(x, y, a.astype(F32), rough.astype(F32), h=hgt, px=(1 / k, 1 / k))

def paint_strip(atlas, rect, k, pad, size, fn):
    """a tube's rectangle: fn(L along, C around) -> colour, rough, height."""
    x, y, w, h = rect
    L = ((np.arange(w) + 0.5 - pad) / k)[None, :] * np.ones((h, 1))
    C = ((np.arange(h - 1, -1, -1) + 0.5 - pad) / k)[:, None] * np.ones((1, w))
    ang = C / max(size[1], 1e-6) * 2 * math.pi
    a, r, hg = fn(L, size[1] / (2 * math.pi) * np.cos(ang), size[1] / (2 * math.pi) * np.sin(ang), C)
    atlas.put(x, y, a.astype(F32), r.astype(F32), h=hg, px=(1 / k, 1 / k))

def rect_uv(rect, k, pad, n, X, Y):
    """X right, Y up in metres inside the rectangle's content -> atlas uv (v up)."""
    x, y, w, h = rect
    u = (x + pad + X * k) / n
    v = 1 - (y + h - pad - Y * k) / n
    return np.stack([u, v], -1)

# ---------------- leaf atlas and its geometry ----------------
def leaf_material(geo, mat, leaves, tubes, stem_name):
    """leaves [Leaf], tubes [(V,F,Q,size, colourfn)] all on the leaf atlas."""
    n = 2048; pad = 4
    under = 0.62
    sizes = []
    for lf in leaves:
        sizes.append((lf.L, lf.Wm * 2.12))
        sizes.append((lf.L * under, lf.Wm * 2.12 * under))
    for t in tubes: sizes.append(t[3])
    rects, k = shelf_pack(sizes, n, pad)
    print(stem_name, 'leaf atlas texels/m top', round(k))
    atlas = Atlas(n, (0.04, 0.08, 0.025), 0.5)
    built = [lf.build() for lf in leaves]
    for i, lf in enumerate(leaves):
        for fi, face in enumerate((1, -1)):
            r = rects[2 * i + fi]; kk = k * (1 if face > 0 else under)
            V, F, Q = built[i][fi]
            # flat blade: X along, Y across (mirrored for the underside so both sides wind the same way)
            uv = rect_uv(r, kk, pad, n, Q[..., 0], Q[..., 1] + lf.Wm * 1.06)
            geo.add(mat, V, F, uv)
            paint_leaf(atlas, r, kk, pad, lf, face)
    for j, (V, F, Q, size, fn) in enumerate(tubes):
        r = rects[2 * len(leaves) + j]
        geo.add(mat, V, F, rect_uv(r, k, pad, n, Q[..., 0], Q[..., 1]))
        paint_strip(atlas, r, k, pad, size, fn)
    return atlas.files(stem_name + '_leaf')

def petiole_paint(c0, c1, seed, rough=0.5):
    def fn(L, cx, cz, C):
        t = np.clip(L / max(float(L.max()), 1e-6), 0, 1)
        a = mix(col(*c0) * np.ones(L.shape + (3,), F32), col(*c1), t)
        a = a * (0.75 + 0.5 * fbm(L, cx, cz, 0.006, seed))[..., None]
        a = mix(a, col(0.11, 0.065, 0.028), sm(fbm(L, cx, cz, 0.004, seed + 4), 0.66, 0.76))
        r = rough + 0.15 * (noise(L, cx, cz, 0.003, seed + 1) - 0.5)
        return a, r * np.ones_like(L), 0.0001 * noise(L, cx * 3, cz * 3, 0.0015, seed + 2)
    return fn

# ---------------- soil ----------------
class Soil:
    def __init__(self, r, y, seed):
        self.r, self.y, self.seed = r, y, seed
    def h(self, x, z):
        d = np.hypot(x, z) / self.r
        return self.y + 0.016 * (fbm(x, z, 0 * x, 0.06, self.seed) - 0.5) + 0.007 * (noise(x, z, 0 * x, 0.014, self.seed + 4) - 0.5) - 0.006 * sm(d, 0.75, 1.0)

def soil_and_stems(geo, mat, name, soil, crumbs, stems):
    """one 1024 atlas: soil planar in the lower square, crumbs in small cells beside it, stem strips above."""
    n = 1024
    atlas = Atlas(n, (0.04, 0.028, 0.018), 0.92)
    R = soil.r
    seg = 44; rings = 9
    V = [(0, float(soil.h(np.array(0.0), np.array(0.0))), 0)]
    for k in range(1, rings + 1):
        for i in range(seg):
            a = 2 * math.pi * (i + 0.5 * (k % 2)) / seg
            x, z = R * k / rings * math.cos(a), R * k / rings * math.sin(a)
            V.append((x, float(soil.h(np.array(x), np.array(z))), z))
    V = np.array(V); F = []
    for i in range(seg): F.append((0, 1 + (i + 1) % seg, 1 + i))
    for k in range(rings - 1):
        for i in range(seg):
            a, b = 1 + k * seg + i, 1 + k * seg + (i + 1) % seg
            F += [(a, b, b + seg), (a, b + seg, a + seg)]
    F = np.array(F)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = fn[:, 1] < 0; F[flip] = F[flip][:, ::-1]
    S = 0.60
    uvmap = lambda p: np.stack([S / 2 + p[..., 0] / R * S / 2 * 0.98, S / 2 - p[..., 2] / R * S / 2 * 0.98], -1)
    geo.add(mat, V, F, uvmap(V[F]))
    m = int(S * n)
    px = R / (S / 2 * 0.98) / n
    X = ((np.arange(m) + 0.5) / n - S / 2) / (S / 2 * 0.98) * R
    Z = -((1 - (np.arange(n - m, n) + 0.5) / n) - S / 2) / (S / 2 * 0.98) * R
    XX, ZZ = np.meshgrid(X, Z)
    src = {k: load(f'{SURF}/Ground054/Ground054_1K-JPG_{f}.jpg')[..., :3] for k, f in (('c', 'Color'), ('n', 'NormalGL'), ('o', 'AmbientOcclusion'))}
    crop = {k: resize(v[100:660, 200:760], m, m) for k, v in src.items()}
    lum = lin(crop['c']) @ col(0.21, 0.72, 0.07)
    lum = lum / lum.mean()
    a = col(0.040, 0.027, 0.018) * np.clip(lum, 0.25, 2.6)[..., None] * (0.7 + 0.6 * fbm(XX, ZZ, 0 * XX, 0.05, 5))[..., None]
    a = mix(a, col(0.11, 0.085, 0.058), sm(fbm(XX, ZZ, 0 * XX, 0.035, 9), 0.55, 0.75) * 0.6)      # dried crust
    perl = sm(noise(XX, ZZ, 0 * XX, 0.0035, 11), 0.87, 0.91) * sm(noise(XX, ZZ, 0 * XX, 0.02, 12), 0.45, 0.6)
    a = mix(a, col(0.36, 0.34, 0.28), perl)
    a = mix(a, col(0.14, 0.085, 0.040), sm(noise(XX * 0.3, ZZ, 0 * XX, 0.003, 13), 0.80, 0.86))  # bark bits
    atlas.put(0, n - m, a.astype(F32), (0.90 * np.ones((m, m))).astype(F32), nm=crop['n'], ao=np.clip(0.35 + 0.65 * crop['o'][..., 0], 0, 1))
    # crumbs
    t = (1 + 5 ** 0.5) / 2
    I = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    I /= np.linalg.norm(I, axis=1, keepdims=True)
    IF = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    rng = np.random.default_rng(soil.seed + 7)
    cell = 16; per = int((n - m - 8) // cell)
    for c in range(crumbs):
        rr = math.sqrt(rng.random()) * R * 0.90; a_ = rng.random() * 2 * math.pi
        x, z = rr * math.cos(a_), rr * math.sin(a_)
        size = rng.uniform(0.0022, 0.0065)
        v = I * size * np.array((1.2, 0.65, 1.0)) * rng.uniform(0.6, 1.35, (12, 1)) + (x, float(soil.h(np.array(x), np.array(z))) + size * 0.2, z)
        uv = []
        for fi in range(20):
            q = c * 20 + fi
            cx, cy = m + 4 + (q % per) * cell, n - m + 4 + (q // per) * cell
            uv.append([((cx + 2) / n, 1 - (cy + cell - 3) / n), ((cx + cell - 3) / n, 1 - (cy + cell - 3) / n), ((cx + cell / 2) / n, 1 - (cy + 2) / n)])
            tone = col(0.045, 0.030, 0.020) * rng.uniform(0.6, 1.8)
            if rng.random() < 0.015: tone = col(0.30, 0.28, 0.23)
            atlas.put(cx, cy, np.zeros((cell, cell, 3), F32) + tone, np.zeros((cell, cell), F32) + 0.9)
        geo.add(mat, v, np.array(IF), np.array(uv))
    # stems
    if stems:
        top = n - m - 8
        longest = max(s[3][0] for s in stems)
        k = (n - 8) / longest
        k = min(k, top / sum(s[3][1] + 8 / k for s in stems))
        y = 4
        for V, F, Q, size, fn in stems:
            rect = (0, y - 4 if y >= 4 else 0, int(size[0] * k) + 8, int(size[1] * k) + 8)
            geo.add(mat, V, F, rect_uv(rect, k, 4, n, Q[..., 0], Q[..., 1]))
            paint_strip(atlas, rect, k, 4, size, fn)
            y += rect[3]
        print(name, 'stem texels/m', round(k))
    return atlas.files(name + '_wood')

# ---------------- pots ----------------
def pot_material(geo, mat, name, pot, saucer, paint):
    """pot and saucer on one 1024 atlas; u = turn, v = profile arclength (pot above, saucer below)."""
    n = 1024
    atlas = Atlas(n, (0.2, 0.1, 0.06), 0.8)
    lp, ls = pot[3][-1], saucer[3][-1]
    hp = int((n - 24) * lp / (lp + ls)); hs = n - 24 - hp
    for (V, F, Q, l), y0, h, which in ((pot, 0, hp, 'pot'), (saucer, hp + 16, hs, 'saucer')):
        uv = np.zeros(Q.shape)
        uv[..., 0] = (4 + Q[..., 0] * (n - 8)) / n
        uv[..., 1] = 1 - (y0 + 4 + (1 - Q[..., 1] / l[-1]) * (h - 8)) / n
        geo.add(mat, V, F, uv)
        turn = (np.arange(n) + 0.5 - 4) / (n - 8)
        s = np.clip(1 - (np.arange(h) + 0.5 - 4) / (h - 8), 0, 1) * l[-1]
        TT, SS = np.meshgrid(turn, s)
        prof = paint.profile[which]
        r = np.interp(SS, l, prof[:, 0]); yy = np.interp(SS, l, prof[:, 1])
        k_ = np.interp(SS, l, np.arange(len(l)))
        X = r * np.cos(2 * math.pi * TT); Z = r * np.sin(2 * math.pi * TT)
        a, ro, hg, ao = paint(which, X, yy, Z, TT % 1.0, k_, r)
        px = (2 * math.pi * float(prof[:, 0].max()) / (n - 8), l[-1] / (h - 8))
        atlas.put(0, y0, a.astype(F32), np.clip(ro, 0.06, 0.95).astype(F32), h=hg, px=px, ao=ao.astype(F32))
    return atlas.files(name + '_pot')

def ang_dist(t, c): return np.abs((t - c + 0.5) % 1.0 - 0.5)

class Glazed:
    """dull green-grey glaze on buff stoneware: crazing, a thicker run or two, bare foot, a stain in the saucer."""
    def __init__(self, pot, saucer): self.profile = dict(pot=np.array(pot), saucer=np.array(saucer))
    def __call__(self, which, X, Y, Z, T, k, R):
        body = col(0.27, 0.175, 0.105)
        a = col(0.135, 0.190, 0.140) * (0.82 + 0.36 * fbm(X, Y, Z, 0.09, 201))[..., None] * (0.95 + 0.1 * noise(X, Y, Z, 0.002, 202))[..., None]
        ro = 0.20 + 0.08 * fbm(X, Y, Z, 0.04, 203)
        cr = crazing(X + 0.01 * fbm(X, Y, Z, 0.02, 220), Y + 0.01 * fbm(X, Y, Z, 0.02, 221), Z + 0.01 * fbm(X, Y, Z, 0.02, 222), 0.034, 210)
        crack = sm(-cr, -0.028, -0.006) * sm(noise(X, Y, Z, 0.06, 204), 0.45, 0.75)
        a = mix(a, col(0.070, 0.085, 0.055), crack * 0.45)
        hg = -0.00006 * crack + 0.00025 * (fbm(X, Y, Z, 0.03, 205) - 0.5)
        ao = np.ones_like(X)
        outer = which == 'pot'
        yt = self.profile['pot'][:, 1].max()
        if outer:
            run = np.zeros_like(X)
            for c, length, wdt in ((0.16, 0.13, 0.009), (0.21, 0.065, 0.006), (0.63, 0.085, 0.011), (0.86, 0.04, 0.008)):
                d = ang_dist(T, c + 0.008 * (noise(X, Y, Z, 0.03, 206) - 0.5)) * 2 * math.pi * R
                end = yt - 0.03 - length
                rise = np.clip((Y - end) / length, 0, 1)
                tongue = sm(wdt * (0.85 - 0.5 * rise + 0.8 * np.exp(-((Y - end) / 0.010) ** 2)) - d - 0.004 * (noise(X, Y, Z, 0.012, 230) - 0.5), -0.003, 0.004) * sm(Y, end - 0.006, end + 0.006) * (1 - 0.55 * rise)
                run = np.maximum(run, tongue * sm(R, 0.08, 0.10) * (k < 8.5))
            a = mix(a, col(0.040, 0.085, 0.058), run * (0.75 + 0.5 * fbm(X, Y, Z, 0.015, 231))); hg += 0.0007 * run
            thin = np.exp(-((Y - yt) / 0.004) ** 2) + np.exp(-((Y - (yt - 0.03)) / 0.0025) ** 2) * 0.6
            a = mix(a, col(0.26, 0.21, 0.13), thin * (0.5 + 0.5 * noise(X, Y, Z, 0.012, 207)))
            foot = sm(0.016 + 0.006 * (noise(X, Y, Z, 0.025, 208) - 0.5) - Y, -0.001, 0.001) * (R > 0.06)
            a = mix(a, body * (0.7 + 0.6 * fbm(X, Y, Z, 0.01, 209))[..., None], foot); ro = ro + foot * 0.6
            inside = (k > 11.5) * sm(yt - 0.012 - Y, 0, 0.02)
            a = mix(a, col(0.075, 0.050, 0.030), inside * 0.9); ro = ro + inside * 0.6
            ao = np.clip(1 - 0.5 * inside, 0, 1)
            chip = sm(fbm(X, Y * 1.6, Z, 0.011, 215), 0.64, 0.66) * np.exp(-((Y - yt) / 0.008) ** 2)
            a = mix(a, body, chip); ro = ro + chip * 0.6; hg -= 0.0006 * chip
        else:
            ring = np.exp(-((R - 0.118 - 0.006 * (fbm(X, Y, Z, 0.05, 211) - 0.5)) / 0.0035) ** 2) * sm(Y, 0.0, 0.006)
            a = mix(a, col(0.13, 0.095, 0.050), ring * 0.8); ro = ro + 0.45 * ring
            pud = sm(0.11 - R + 0.03 * (fbm(X, Y, Z, 0.05, 212) - 0.5), 0, 0.02) * (k > 5)
            a = mix(a, col(0.10, 0.085, 0.050), pud * 0.45); ro = ro + 0.3 * pud
        grime = sm(fbm(X, Y, Z, 0.05, 213), 0.45, 0.75) * (sm(0.07 - Y, 0, 0.06))
        a = mix(a, col(0.085, 0.070, 0.048), grime * 0.45); ro = ro + 0.35 * grime
        dust = sm(noise(X, Y, Z, 0.0015, 214), 0.6, 0.85) * (np.exp(-((Y - yt) / 0.006) ** 2) if outer else 1) * 0.5
        a = mix(a, col(0.24, 0.22, 0.18), dust * 0.6); ro = ro + 0.4 * dust
        return a, ro, hg, ao

class Terracotta:
    """old unglazed clay: dull, lime bloom that crept up from the saucer with a tide line, white under the rim,
    chips showing fresh clay, a ringed saucer."""
    def __init__(self, pot, saucer, chips): self.profile = dict(pot=np.array(pot), saucer=np.array(saucer)); self.chips = chips
    def __call__(self, which, X, Y, Z, T, k, R):
        big = fbm(X, Y, Z, 0.11, 301); mid = fbm(X, Y, Z, 0.025, 302); fine = noise(X, Y, Z, 0.0016, 303)
        a = mix(col(0.215, 0.092, 0.050) * np.ones(X.shape + (3,), F32), col(0.165, 0.078, 0.048), sm(big, 0.35, 0.65))
        a = a * (0.86 + 0.28 * mid)[..., None] * (0.90 + 0.20 * fine)[..., None]
        a = mix(a, col(0.38, 0.20, 0.12), sm(noise(X, Y, Z, 0.0028, 304), 0.82, 0.90))
        ro = 0.86 + 0.08 * (mid - 0.5)
        hg = 0.00018 * (fine - 0.5) + 0.0005 * (fbm(X, Y, Z, 0.012, 305) - 0.5) + 0.00004 * np.sin(Y * 2 * math.pi / 0.006)
        ao = np.ones_like(X)
        lime = col(0.38, 0.32, 0.25)
        yt = self.profile['pot'][:, 1].max()
        if which == 'pot':
            tide = 0.066 + 0.020 * (fbm(X, Y, Z, 0.08, 306) - 0.5) * 2
            below = sm(tide - Y, -0.001, 0.004) * (R > 0.06)
            a = mix(a, a * col(0.66, 0.62, 0.60), below * 0.8)
            line = np.exp(-((Y - tide) / 0.0035) ** 2) * sm(noise(X, Y, Z, 0.03, 307), 0.2, 0.6) * (R > 0.06)
            a = mix(a, lime, line * 0.85 * (0.5 + noise(X, Y, Z, 0.006, 317)))
            bloom = sm(fbm(X, Y * 0.7, Z, 0.045, 308) + 0.28 * np.exp(-((Y - tide + 0.012) / 0.022) ** 2) + 0.22 * np.exp(-((Y - (yt - 0.048)) / 0.014) ** 2), 0.64, 0.92)
            bloom = bloom * (0.55 + 0.45 * sm(noise(X, Y, Z, 0.004, 309), 0.25, 0.7)) * (k < 9.5)
            a = mix(a, lime * (0.85 + 0.3 * fine)[..., None], bloom * 0.72 * (0.5 + fbm(X, Y, Z, 0.012, 316))); ro = ro + 0.05 * bloom
            algae = sm(fbm(X, Y, Z, 0.04, 310), 0.56, 0.72) * sm(0.05 - Y, 0, 0.03)
            a = mix(a, col(0.050, 0.055, 0.028), algae * 0.6)
            drip = sm(noise(X * 1.0, Y * 0.08, Z * 1.0, 0.012, 311), 0.66, 0.78) * sm(yt - 0.04 - Y, 0, 0.01) * sm(Y, 0.07, 0.15) * (k < 9.5)
            a = mix(a, a * col(0.62, 0.58, 0.55), drip * 0.55)
            for c, wdt in self.chips:
                d = np.hypot(ang_dist(T, c) * 2 * math.pi * R / wdt, (Y - yt) / (wdt * 0.6)) + 0.7 * (noise(X, Y, Z, 0.006, 312) - 0.5)
                ch = sm(1 - d, -0.05, 0.1)
                a = mix(a, col(0.31, 0.135, 0.068) * (0.8 + 0.4 * fine)[..., None], ch); hg -= 0.0004 * ch
            inside = (k > 11.5) * sm(yt - 0.012 - Y, 0, 0.02)
            a = mix(a, col(0.07, 0.042, 0.025), inside * 0.75); ao = np.clip(1 - 0.5 * inside, 0, 1)
        else:
            floor = (R < 0.128) & (k > 4)
            a = mix(a, a * col(0.55, 0.52, 0.50), floor * 0.8)
            for rad, st in ((0.116, 0.45), (0.101, 0.22)):
                ring = np.exp(-((R - rad - 0.007 * (fbm(X, Y, Z, 0.06, 313) - 0.5)) / 0.0030) ** 2) * (k > 4)
                a = mix(a, lime, ring * st * sm(noise(X, Y, Z, 0.035, 318), 0.2, 0.7))
            a = mix(a, lime, sm(fbm(X, Y, Z, 0.03, 314), 0.55, 0.75) * 0.3)
        dust = sm(noise(X, Y, Z, 0.0018, 315), 0.62, 0.86) * np.exp(-((Y - yt) / 0.006) ** 2)
        a = mix(a, col(0.26, 0.21, 0.16), dust * 0.5)
        return a, ro, hg, ao

# ---------------- the two plants ----------------
def clear_of(lf, placed, env, potr, poty):
    P = lf.samples()
    pen = 0.0
    if len(placed):
        d = np.sqrt(((P[:, None, :] - placed[None, :, :]) ** 2).sum(-1)).min(1)
        pen += np.maximum(0, 0.035 - d).sum() * 10
    lo, hi = env
    pen += np.maximum(0, lo - P).sum() * 60 + np.maximum(0, P - hi).sum() * 60
    r = np.hypot(P[:, 0], P[:, 2])
    pen += np.where((r < potr) & (P[:, 1] < poty + 0.02), poty + 0.02 - P[:, 1], 0).sum() * 40
    return pen

def fit(make, tries, placed, env, potr, poty):
    best = None
    for t in range(tries):
        lf = make(t)
        p = clear_of(lf, placed, env, potr, poty) + 0.0006 * t
        if best is None or p < best[0]: best = (p, lf)
        if best[0] < 0.001: break
    return best

def fallen_on(lf_args, soil, pos, yaw, seed):
    """a dead blade curled on the soil: built flat round the middle, then set down until it rests."""
    a = dict(lf_args)
    a.update(base=np.zeros(3), az=yaw, e0=0.16, droop=0.34, roll=0.12, twist=0.35, fold=0.34, wave=0.008, waves=1.7, dead=True, dust=0.0, tip=0, age=0, seed=seed, midrib=0.6)
    lf = Leaf(**a)
    mid = (lf.pts[0] + lf.pts[-1]) / 2
    off = np.array((pos[0], 0, pos[1])) - mid * (1, 0, 1)
    lf.pts = lf.pts + off
    pts = np.array([lf.point(s, u, -1) for s in lf.rows for u in COLS])
    gap = (pts[:, 1] - soil.h(pts[:, 0], pts[:, 2])).min()
    lf.pts[:, 1] -= gap + 0.0012
    return lf

def build_tall():
    name = 'plant_leafy_tall'
    rng = np.random.default_rng(int(os.environ.get('SEED', 5)))
    geo = Geo()
    # glazed pot 28 cm across on a 30 cm saucer
    pot = [(0, 0.017), (0.088, 0.017), (0.103, 0.018), (0.107, 0.024), (0.110, 0.037), (0.123, 0.108), (0.134, 0.205), (0.139, 0.246), (0.146, 0.252),
           (0.149, 0.277), (0.145, 0.283), (0.135, 0.283), (0.131, 0.277), (0.128, 0.243), (0.121, 0.14), (0.093, 0.13), (0, 0.13)]
    sau = [(0, 0.0), (0.141, 0.0), (0.150, 0.004), (0.159, 0.023), (0.159, 0.030), (0.154, 0.032), (0.150, 0.028), (0.141, 0.013), (0.113, 0.0112), (0, 0.0112)]
    soil = Soil(0.1295, 0.252, 17)
    env = (np.array((-0.335, 0.0, -0.372)), np.array((0.262, 1.35, 0.322)))
    lean = math.tan(math.radians(6))
    def stem_at(y):
        d = y - soil.y
        return np.array((0.010 * math.sin(d * 5.1 + 1) - 0.014 - 0.018 * min(max(d, 0), 1), y, 0.012 - lean * max(d, 0) + 0.008 * math.sin(d * 8.3)))
    ys = np.linspace(soil.y - 0.03, 1.215, 46)
    path = np.array([stem_at(y) for y in ys])
    rad = np.interp(ys, [0.2, 0.3, 0.55, 0.9, 1.15, 1.215], [0.0125, 0.0112, 0.0090, 0.0068, 0.0048, 0.0036])
    scars = [0.305, 0.343, 0.378, 0.415, 0.450]
    for sc in scars: rad = rad + 0.0014 * np.exp(-((ys - sc) / 0.007) ** 2)
    def bark(L, cx, cz, C):
        y = soil.y - 0.03 + L
        green = sm(y, 0.62, 1.05)
        a = mix(col(0.130, 0.098, 0.062) * np.ones(L.shape + (3,), F32), col(0.085, 0.120, 0.040), green)
        a = a * (0.65 + 0.7 * fbm(L, cx, cz, 0.012, 41))[..., None]
        a = mix(a, col(0.23, 0.19, 0.13), sm(noise(L * 3, cx, cz, 0.004, 42), 0.74, 0.82) * (1 - green))     # lenticels
        hg = 0.0004 * (fbm(L * 2.5, cx, cz, 0.004, 43) - 0.5)
        ring = np.zeros_like(L)
        for i, sc in enumerate(scars + [0.51, 0.57, 0.64, 0.70, 0.76, 0.83, 0.89, 0.95, 1.02, 1.08, 1.14]):
            ring = np.maximum(ring, np.exp(-((y - sc - 0.010) / 0.0016) ** 2))
            if i < len(scars):
                th = i * 2.4
                d = np.hypot((np.angle(np.exp(1j * (np.arctan2(cz, cx) - th)))) * 0.010 / 0.009, (y - sc) / 0.006)
                pale = sm(1 - d, 0, 0.15)
                a = mix(a, col(0.27, 0.20, 0.11), pale)
                a = mix(a, col(0.055, 0.032, 0.016), np.exp(-((d - 1) / 0.16) ** 2))
                a = mix(a, col(0.07, 0.04, 0.02), sm(1 - np.hypot(d * 2.6, 0), 0, 0.5))
                hg -= 0.0007 * pale
        a = mix(a, col(0.070, 0.048, 0.028), ring * 0.8); hg += 0.0004 * ring
        return a, 0.78 - 0.2 * green, hg
    sv, sf, sq, ss = tube(path, rad, 9)
    stems = [(sv, sf, sq, ss, bark)]
    # leaves: height on the stem, blade length, petiole lift, blade lift at the base, droop, age
    spec = [  # y      L     pet  e0     droop  age  tip    dust
        (0.475, 0.190, 22, -14, 46, 0.76, 0.020, 0.75),
        (0.505, 0.235, 30, 2, 50, 0.0, 0.0, 0.8),
        (0.555, 0.250, 35, 6, 44, 0.42, 0.030, 0.7),
        (0.600, 0.245, 36, 8, 46, 0.0, 0.0, 0.65),
        (0.645, 0.265, 38, 12, 42, 0.0, 0.0, 0.6),
        (0.690, 0.240, 40, 10, 40, 0.0, 0.022, 0.6),
        (0.730, 0.270, 42, 18, 44, 0.0, 0.0, 0.55),
        (0.775, 0.255, 42, 20, 40, 0.0, 0.0, 0.5),
        (0.820, 0.265, 45, 22, 40, 0.0, 0.0, 0.5),
        (0.860, 0.240, 46, 20, 34, 0.0, 0.0, 0.45),
        (0.900, 0.255, 48, 28, 38, 0.0, 0.0, 0.45),
        (0.940, 0.235, 50, 30, 36, 0.0, 0.012, 0.4),
        (0.985, 0.240, 52, 34, 36, 0.0, 0.0, 0.35),
        (1.025, 0.220, 55, 36, 30, 0.0, 0.0, 0.3),
        (1.065, 0.215, 58, 44, 34, 0.0, 0.0, 0.25),
        (1.100, 0.200, 62, 48, 30, 0.0, 0.0, 0.2),
        (1.135, 0.190, 66, 56, 30, 0.0, 0.0, 0.15),
        (1.165, 0.175, 72, 62, 24, 0.0, 0.0, 0.1),
        (1.190, 0.150, 78, 72, 18, 0.0, 0.0, 0.0),
    ]
    leaves = []; tubes = []; placed = np.zeros((0, 3))
    az0 = math.radians(20)
    for i, (y, L, pet, e0, droop, age, tip, dust) in enumerate(spec):
        root = stem_at(y - 0.012)
        az = az0 + i * math.radians(137.5)
        def make(t, i=i, L=L, root=root, az=az, pet=pet, e0=e0, droop=droop, age=age, tip=tip, dust=dust):
            r = np.random.default_rng(1000 + i * 101 + t)
            a = az + math.radians(r.uniform(-12, 12) + (r.uniform(-45, 45) if t > 3 else 0))
            a += 0.16 * math.sin(a)          # toward the window at -z (azimuth pi)
            ll = L * 1.07 * r.uniform(0.95, 1.04) * (1 - 0.006 * max(0, t - 10))
            pl = r.uniform(0.038, 0.062) * (1.0 if i < 16 else 0.6)
            pe = math.radians(pet + r.uniform(-8, 8))
            h = np.array((math.sin(a), 0, math.cos(a)))
            base = root + h * math.cos(pe) * pl + UP * math.sin(pe) * pl
            lf = Leaf('ficus', base, a, math.radians(e0 + r.uniform(-8, 10) + (0.7 * max(0, t - 6) if i > 8 else 0)), ll, ll * r.uniform(0.27, 0.295), math.radians(droop + r.uniform(-8, 10)),
                      roll=math.radians(r.uniform(-34, 34)), twist=math.radians(r.uniform(-16, 16)), fold=r.uniform(0.07, 0.2), wave=r.uniform(0.0015, 0.0042), waves=r.uniform(1.8, 3.2),
                      phase=r.uniform(0, 6), side_bend=r.uniform(-0.22, 0.22), age=age, tip=tip, dust=dust, seed=i + 2,
                      young=1.0 if i == 18 else (0.45 if i == 17 else 0.0),
                      tear=(0.58, 1, 0.62) if i == 3 else ((0.42, -1, 0.34) if i == 6 else None),
                      hole=(8, 1) if i == 9 else None)
            lf.root, lf.pe, lf.h = root, pe, h
            return lf
        pen, lf = fit(make, 40, placed, env, 0.162, 0.283)
        leaves.append(lf); placed = np.concatenate([placed, lf.samples()])
    # a second, shorter shoot from the same soil
    p2 = bez(np.array((0.028, soil.y - 0.03, -0.012)), np.array((0.055, 0.40, -0.010)), np.array((0.040, 0.55, -0.040)), np.array((0.050, 0.740, -0.062)), 22)
    r2 = np.interp(np.linspace(0, 1, 22), [0, 0.4, 1], [0.0078, 0.0058, 0.0030])
    v, f, q, size = tube(p2, r2, 7)
    stems.append((v, f, q, size, bark))
    at2 = lambda y: np.array([np.interp(y, p2[:, 1], p2[:, k]) for k in range(3)])
    for j, (y, L, pet, e0, droop) in enumerate(((0.47, 0.19, 30, 6, 44), (0.53, 0.21, 38, 12, 40), (0.59, 0.20, 44, 20, 40), (0.65, 0.185, 52, 30, 34), (0.70, 0.165, 62, 45, 30), (0.735, 0.13, 75, 66, 20))):
        root = at2(y - 0.01)
        def make(t, j=j, L=L, root=root, pet=pet, e0=e0, droop=droop, y=y):
            r = np.random.default_rng(7000 + j * 101 + t)
            a = 1.4 + j * math.radians(137.5) + r.uniform(-0.3, 0.3) + (r.uniform(-0.9, 0.9) if t > 3 else 0)
            h = np.array((math.sin(a), 0, math.cos(a)))
            pe = math.radians(pet + r.uniform(-8, 8)); pl = r.uniform(0.032, 0.05)
            ll = L * r.uniform(0.94, 1.05) * (1 - 0.007 * max(0, t - 10))
            lf = Leaf('ficus', root + h * math.cos(pe) * pl + UP * math.sin(pe) * pl, a, math.radians(e0 + r.uniform(-8, 12)), ll, ll * r.uniform(0.265, 0.29),
                      math.radians(droop + r.uniform(-8, 10)), roll=math.radians(r.uniform(-34, 34)), twist=math.radians(r.uniform(-16, 16)), fold=r.uniform(0.07, 0.2),
                      wave=r.uniform(0.0015, 0.004), waves=r.uniform(1.8, 3.2), phase=r.uniform(0, 6), side_bend=r.uniform(-0.22, 0.22),
                      tip=0.016 if j == 1 else 0.0, dust=0.5 - 0.07 * j, seed=60 + j, young=0.6 if j == 5 else 0.0)
            lf.root, lf.pe, lf.h = root, pe, h
            return lf
        pen, lf = fit(make, 40, placed, env, 0.162, 0.283)
        leaves.append(lf); placed = np.concatenate([placed, lf.samples()])
    # petioles: from inside the stem to the blade, running on under the midrib
    for i, lf in enumerate(leaves):
        p0 = lf.root; p3 = lf.pts[0]
        T = nz(lf.dirs[0])
        out = lf.h * math.cos(lf.pe) + UP * math.sin(lf.pe)
        ln = np.linalg.norm(p3 - p0)
        pts = bez(p0, p0 + out * ln * 0.45, p3 - T * ln * 0.35, p3, 6)
        r = np.array((0.0045, 0.0040, 0.0036, 0.0033, 0.0032, 0.0030, 0.0022, 0.0015, 0.0007)) * (0.75 + lf.L * 1.2)
        inpts = [lf.frame(s)[0] - lf.frame(s)[3] * (r[6 + k] + 0.0009 * (1 - s) ** 0.6 + 0.0002) for k, s in enumerate((0.10, 0.28, 0.52))]
        pts = np.concatenate([pts, inpts])
        v, f, q, size = tube(pts, r, 5)
        colr = ((0.085, 0.105, 0.035), (0.14, 0.17, 0.055)) if lf.young < 0.5 else ((0.10, 0.075, 0.030), (0.20, 0.065, 0.035))
        tubes.append((v, f, q, size, petiole_paint(colr[0], colr[1], 60 + i)))
    # the sheath spike at the growing tip, and one shed husk lower down
    top = stem_at(1.212)
    v, f, q, size = tube(bez(top, top + (0.002, 0.04, -0.008), top + (0.008, 0.085, -0.012), top + (0.018, 0.125, -0.006), 9),
                         np.array((0.0038, 0.0052, 0.0055, 0.0050, 0.0042, 0.0033, 0.0024, 0.0015, 0.0006)), 7)
    tubes.append((v, f, q, size, petiole_paint((0.24, 0.040, 0.030), (0.16, 0.025, 0.028), 90, 0.38)))
    # fallen leaf on the soil
    old = dict(kind='ficus', base=None, az=0, e0=0, L=0.135, Wm=0.037, droop=0)
    leaves.append(fallen_on(old, soil, (0.030, 0.045), math.radians(112), 77))
    print(name, 'top of leaves', max(l.samples()[:, 1].max() for l in leaves))
    lm = leaf_material(geo, 'leaf', leaves, tubes, name)
    points(name, leaves[4:14], 0.283, 0.149, soil, 0.75)
    wm = soil_and_stems(geo, 'wood', name, soil, 34, stems)
    paint = Glazed(pot, sau)
    seg = 48
    pm = pot_material(geo, 'stone', name, lathe(pot, seg), lathe(sau, seg), paint)
    return finish(name, geo, dict(leaf=lm, wood=wm, stone=pm), 'Rubber plant in a glazed pot', 0.283)

def build_small():
    name = 'plant_broadleaf_small'
    geo = Geo()
    # a 26 cm terracotta pot with a collar rim, on a 29 cm saucer
    pot = [(0, 0.014), (0.070, 0.014), (0.086, 0.015), (0.089, 0.020), (0.095, 0.05), (0.107, 0.11), (0.117, 0.168), (0.128, 0.171),
           (0.133, 0.214), (0.130, 0.219), (0.118, 0.219), (0.114, 0.214), (0.112, 0.168), (0.103, 0.10), (0.08, 0.09), (0, 0.09)]
    sau = [(0, 0.0), (0.128, 0.0), (0.137, 0.004), (0.146, 0.026), (0.144, 0.030), (0.136, 0.030), (0.133, 0.025), (0.127, 0.0095), (0.10, 0.009), (0, 0.009)]
    soil = Soil(0.1135, 0.190, 29)
    env = (np.array((-0.402, 0.0, -0.438)), np.array((0.332, 0.852, 0.272)))
    lean = math.sin(math.radians(6))
    rng = np.random.default_rng(int(os.environ.get('SEED', 3)))
    leaves = []; tubes = []; placed = np.zeros((0, 3))
    n = 18
    for i in range(n):
        # oldest first: outer, lower, more bent; youngest in the middle, upright
        age_t = i / (n - 1)
        def make(t, i=i, age_t=age_t):
            r = np.random.default_rng(3000 + i * 131 + t)
            az = i * 2.39996 + r.uniform(-0.3, 0.3) + (r.uniform(-0.8, 0.8) if t > 3 else 0)
            az += 0.22 * math.sin(az)
            h = np.array((math.sin(az), 0, math.cos(az)))
            rr = (1 - 0.6 * age_t) * r.uniform(0.045, 0.082)
            x0 = h * rr + np.array((r.uniform(-0.012, 0.012), 0, r.uniform(-0.012, 0.012)))
            root = np.array((x0[0], float(soil.h(np.array(x0[0]), np.array(x0[2]))) - 0.02, x0[2]))
            pl = np.interp(age_t, [0, 0.4, 1], [0.16, 0.26, 0.30]) * r.uniform(0.82, 1.15)
            tiltp = np.interp(age_t, [0, 0.5, 1], [27, 15, 6]) * math.pi / 180 + r.uniform(-0.07, 0.07)
            base = root + h * math.sin(tiltp) * pl + UP * math.cos(tiltp) * pl + np.array((0, 0, -lean * pl))
            L = float(np.interp(age_t, [0, 0.25, 0.7, 1], [0.34, 0.42, 0.41, 0.34])) * r.uniform(0.92, 1.07) * (1 - 0.006 * max(0, t - 12))
            e0 = math.radians(float(np.interp(age_t, [0, 0.45, 1], [42, 62, 80])) + r.uniform(-7, 7) + 0.6 * max(0, t - 10))
            droop = math.radians(float(np.interp(age_t, [0, 0.45, 1], [112, 88, 30])) + r.uniform(-14, 14))
            lf = Leaf('aspi', base, az, e0, L, L * r.uniform(0.132, 0.155), droop,
                      roll=r.uniform(-0.45, 0.45), twist=r.uniform(-0.7, 0.7), fold=r.uniform(0.10, 0.30), wave=r.uniform(0.004, 0.009), waves=r.uniform(1.4, 2.8),
                      phase=r.uniform(0, 6), side_bend=r.uniform(-0.35, 0.35), seed=i + 31, midrib=0.85,
                      age=(0.88 if i == 1 else (0.45 if i == 4 else 0.0)), tip={0: 0.075, 1: 0.05, 3: 0.035, 6: 0.022, 9: 0.012}.get(i, 0.0),
                      dust=float(np.interp(age_t, [0, 0.6, 1], [0.8, 0.55, 0.05])), young=1.0 if i >= n - 2 else 0.0,
                      tear=(0.62, -1, 0.7) if i == 5 else ((0.45, 1, 0.35) if i == 2 else None),
                      hole=(9, 2) if i == 7 else None)
            lf.root = root
            return lf
        pen, lf = fit(make, 40, placed, env, 0.15, 0.222)
        leaves.append(lf); placed = np.concatenate([placed, lf.samples()])
    for i, lf in enumerate(leaves):
        p0, p3 = lf.root, lf.pts[0]
        T = nz(lf.dirs[0]); ln = np.linalg.norm(p3 - p0)
        pts = bez(p0, p0 + UP * ln * 0.45, p3 - T * ln * 0.35, p3, 7)
        r = np.array((0.0056, 0.0046, 0.0038, 0.0034, 0.0031, 0.0030, 0.0028, 0.0024, 0.0016, 0.0007))
        inpts = [lf.frame(s)[0] - lf.frame(s)[3] * (r[7 + k] + 0.0008 * (1 - s) ** 0.6 + 0.0002) for k, s in enumerate((0.07, 0.17, 0.30))]
        pts = np.concatenate([pts, inpts])
        v, f, q, size = tube(pts, r, 5)
        tubes.append((v, f, q, size, petiole_paint((0.17, 0.13, 0.055), (0.075, 0.125, 0.038), 60 + i)))
    # papery sheaths at the foot, a new rolled spike, an old cut stub
    rs = np.random.default_rng(9)
    for k in range(5):
        a = k * 2.2 + 0.4; rr = rs.uniform(0.012, 0.055)
        p = np.array((rr * math.sin(a), 0, rr * math.cos(a))); p[1] = float(soil.h(np.array(p[0]), np.array(p[2]))) - 0.012
        d = np.array((math.sin(a) * 0.2, 1, math.cos(a) * 0.2)); ln = (0.085, 0.045, 0.065, 0.13, 0.05)[k]
        v, f, q, size = tube(bez(p, p + d * ln * 0.3, p + d * ln * 0.66, p + d * ln, 5), np.array((0.0075, 0.0068, 0.0052, 0.0032, 0.0008)), 5)
        paint = petiole_paint((0.15, 0.085, 0.045), (0.22, 0.15, 0.075), 120 + k, 0.7) if k != 3 else petiole_paint((0.12, 0.085, 0.045), (0.080, 0.140, 0.040), 123, 0.45)
        tubes.append((v, f, q, size, paint))
    old = dict(kind='aspi', base=None, az=0, e0=0, L=0.19, Wm=0.022, droop=0)
    leaves.append(fallen_on(old, soil, (-0.028, 0.060), math.radians(48), 78))
    print(name, 'top of leaves', max(l.samples()[:, 1].max() for l in leaves))
    lm = leaf_material(geo, 'leaf', leaves, tubes, name)
    points(name, leaves[3:12], 0.219, 0.133, soil, 0.45)
    wm = soil_and_stems(geo, 'wood', name, soil, 34, [])
    chips = [(0.22, 0.020), (0.315, 0.008), (0.78, 0.012)]
    def warp(k, a, r, y):
        t = (a / (2 * math.pi)) % 1.0
        wob = 1 + 0.004 * math.sin(2 * a + 1) + 0.003 * math.sin(3 * a)
        r *= wob
        if 7 < k < 11:
            for c, wdt in chips:
                d = abs((t - c + 0.5) % 1.0 - 0.5) * 2 * math.pi * 0.13 / wdt
                if d < 1:
                    cut = (1 - d * d) * wdt * 0.45
                    y -= cut; r = r - cut * 0.25 if k <= 9 else r
        return r, y
    paint = Terracotta(pot, sau, chips)
    seg = 44
    pm = pot_material(geo, 'stone', name, lathe(pot, seg, warp), lathe(sau, seg), paint)
    return finish(name, geo, dict(leaf=lm, wood=wm, stone=pm), 'Cast-iron plant in an old terracotta pot', 0.219)

# ---------------- write ----------------
def points(name, some, rimy, rimr, soil, midy):
    lf = max(some, key=lambda l: l.frame(0.3)[0][2] + 0.5 * l.frame(0.3)[3][2])
    json.dump(dict(base=list(lf.pts[0]), edge=list(lf.point(0.55, 1.0, 1)), rim=[0.0, rimy, rimr], soil=[0.0, soil.y, 0.02], mid=[0.0, midy, 0.0]), open(f'{W}/{name}_points.json', 'w'))
SOURCES = []
def finish(name, geo, maps, title, rim):
    odir = f'{OUT}/{name}'; os.makedirs(odir, exist_ok=True)
    P, N, U, M = [], [], [], []
    names = dict(leaf=f'{name}:leaf:interior', stone=f'{name}:stone:interior', wood=f'{name}:wood:interior')
    for key, parts in geo.parts.items():
        for p, nn, uv in parts:
            P.append(p); N.append(nn); U.append(np.stack([uv[..., 0], 1 - uv[..., 1]], -1)); M += [names[key]] * len(p)
    g = dict(P=np.concatenate(P), N=np.concatenate(N), U=np.concatenate(U), M=np.array(M))
    log = []
    g = glbw.clean(g, log)
    images = {}; mats = {}
    for key, m in maps.items():
        for k, p in m.items(): images[f'{key}_{k}'] = open(p, 'rb').read()
        mats[names[key]] = dict(name=names[key], metal=0.0, rough=1.0, albedo=f'{key}_albedo', normal=f'{key}_normal', orm=f'{key}_orm', doubleSided=False)
    b = glbw.write_glb(f'{odir}/{name}.glb', [('body', np.zeros(3), g)], mats, images, dict(item=name, license='CC0-1.0'))
    sha = hashlib.sha256(b).hexdigest()
    lo, hi = glbw.bounds(g['P'])
    size = glbw.r4(hi - lo)
    old = f'{ROOT}/r33/public/assets/items/{name}'
    coll = open(f'{old}/collision.json').read()
    open(f'{odir}/collision.json', 'w').write(coll)
    topo = glbw.topology(g['P'])[0]
    bymat = {names[k]: int((g['M'] == names[k]).sum()) for k in names}
    uv = {m: uvlib.stats(g['U'][g['M'] == m], g['P'][g['M'] == m], res=2048, texres=2048 if ':leaf:' in m else 1024) for m in names.values()}
    changes = [('a rubber plant (Ficus elastica): a woody stem and a shorter second shoot, leaning 6 degrees to the window side, a bare foot with five leaf scars, 25 blades and a red sheath at the tip'
                if name == 'plant_leafy_tall' else
                'a cast-iron plant (Aspidistra elatior): 18 arched blades on their own stalks from the soil, papery sheaths, a new spike'),
               'every leaf is geometry: a closed thin shell with outline, midrib, arch, twist and wavy edge; no alpha mask, no cards',
               'yellowed, brown-tipped, torn and holed leaves, dust on the upper faces, one dead leaf on the soil',
               'pot, saucer and dry soil made new, with wear'] + log
    meta = dict(item=name, size_m=size, bounds_min=glbw.r4(lo), bounds_max=glbw.r4(hi), triangles=len(g['M']), triangles_by_material=bymat,
                loader='prop', front='+Z', window_side='-Z', mount='floor', origin='floor, middle of the saucer', rim_height_m=rim,
                materials=list(names.values()), texture_px=dict(leaf=2048, stone=1024, wood=1024), uv=uv, topology=topo,
                colliders=json.loads(coll)['boxes'], files={f'{name}.glb': dict(sha256=sha, bytes=len(b), triangles=len(g['M']))}, changes=changes)
    json.dump(meta, open(f'{odir}/{name}.meta.json', 'w'), indent=1)
    def src(path, author, page, url):
        d = open(path, 'rb').read()
        return dict(file=os.path.basename(path), author=author, page=page, url=url, licence='CC0-1.0', sha256=hashlib.sha256(d).hexdigest(), bytes=len(d))
    zipurl = 'https://ambientcg.com/get?file=Ground054_1K-JPG.zip'
    sources = [src(f'{SURF}/Ground054/Ground054_1K-JPG_{f}.jpg', 'Lennart Demes (ambientCG)', 'https://ambientcg.com/a/Ground054', zipurl)
               for f in ('Color', 'NormalGL', 'AmbientOcclusion')]
    prov = dict(version=f'items-{name}-v2', title=title, author='made by script; soil scan by Lennart Demes (ambientCG)', page='https://ambientcg.com/a/Ground054',
                licence='CC0-1.0', aiGenerated=False, front='+Z', changes=changes, pivotAnchor='floor, middle of the saucer; the window side is -Z',
                assets={name: dict(path=f'public/assets/items/{name}/{name}.glb', sha256=sha, bytes=len(b), triangles=len(g['M']), dimensionsM=size)},
                sourceFiles=sources,
                generator=dict(scripts={f: hashlib.sha256(open(f'{HERE}/{f}', 'rb').read()).hexdigest() for f in ('plant.py', 'lib.py', 'glbw.py', 'uvlib.py')},
                               blender=bpy.app.version_string, date=datetime.date.today().isoformat()))
    json.dump(prov, open(f'{odir}/{name}.provenance.json', 'w'), indent=1)
    print('BUILT', name, 'tris', len(g['M']), bymat, 'min', meta['bounds_min'], 'max', glbw.r4(hi), 'bytes', len(b), topo, {m.split(':')[1]: (u['overlap_pct'], u['zero_uv_area_tris'], u['px_per_m_p50']) for m, u in uv.items()})

which = args() or ['tall', 'small']
os.makedirs(W, exist_ok=True)
for w in which:
    dict(tall=build_tall, small=build_small)[w]()

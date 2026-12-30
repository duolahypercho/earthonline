"""Front step skins (terrazzo, painted concrete): one 2.6 m piece laid over a step's box.
sh blender.sh steps.py [terrazzo] [concrete]

Model frame here IS the GLB frame: x along the step, y up (0 = box top), z toward the street (0 = box front).
The atlas is two 1.3 m rows of the unrolled profile (back of tread -> nose -> riser foot) plus a strip
for the loose grit. Colour is painted from each texel's (x, arc length), so the row split
does not show. No light is painted into the colour; ORM red carries a faint occlusion under the nose."""
import csv, hashlib, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
F5 = os.path.dirname(HERE)
TEAM = os.path.dirname(F5)
CC0 = os.path.join(TEAM, '..', 'earth-online', 'external', 'cc0')
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import lib
from lib import build, check, uvlib, srgb8, sstep, fbm, norm, bilinear

RES, PAD, D = 2048, 8, 1550.0
HALF = 1.3
R_NOSE, ZC, YC = 0.012, 0.016, -0.009          # nose radius; its centre: front at z = 0.028, 23 mm proud of the riser


def arc(cz, cy, r, a0, a1, n):
    return [(cz + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n + 1)]


def profile(lod):
    """[(z, y)] from the back of the tread down to the foot of the riser; also which points belong to the nose."""
    tread = {0: [-0.32, -0.262, -0.23, -0.19, -0.14, -0.09, -0.05, -0.022, -0.004],
             1: [-0.32, -0.25, -0.19, -0.02], 2: [-0.32, -0.20, -0.08]}[lod]
    top = arc(ZC, YC, R_NOSE, 90, 0, {0: 6, 1: 3, 2: 2}[lod])
    under = arc(ZC + 0.006, -0.026, 0.006, 0, -90, {0: 3, 1: 2, 2: 1}[lod])
    rest = [(0.009, -0.032), (0.005, -0.036)]
    low = {0: [-0.07, -0.12, -0.17, -0.19, -0.215], 1: [-0.17, -0.215], 2: [-0.215]}[lod]
    if lod == 2:
        under, rest = [(0.028, -0.026), (0.022, -0.032)], [(0.005, -0.036)]
    pts = [(z, 0.003) for z in tread] + top + under + rest + [(0.005, y) for y in low]
    return np.array(pts)


def arclen(p):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


FINE = profile(0)
FS = arclen(FINE)
LEN = float(FS[-1])
S_EDGE = float(FS[np.argmin(np.abs(FINE[:, 0] - (ZC + R_NOSE * 0.707)) + np.abs(FINE[:, 1] - (YC + R_NOSE * 0.707)))])
S_NOSE0 = float(FS[list(map(tuple, FINE.round(6))).index((ZC, 0.003))])
S_UNDER = float(FS[np.argmin(np.abs(FINE[:, 1] + 0.032) + np.abs(FINE[:, 0] - 0.022))])
S_RISER = float(FS[np.argmin(np.abs(FINE[:, 1] + 0.036))])


def s_of(p):
    """arc length on the fine profile of any coarser profile's points, so every level samples the same texels."""
    out, last = [], 0.0
    for q in p:
        a, b = FINE[:-1], FINE[1:]
        t = np.clip(((q - a) * (b - a)).sum(1) / np.maximum(((b - a) ** 2).sum(1), 1e-12), 0, 1)
        d = np.linalg.norm(a + (b - a) * t[:, None] - q, axis=1)
        d = d + np.where(FS[:-1] + 1e-9 < last - 0.004, 1.0, 0)
        i = int(np.argmin(d))
        last = float(FS[i] + t[i] * (FS[i + 1] - FS[i]))
        out.append(last)
    return np.array(out)


def chiplist():
    """small breaks off the nose at uneven spacing: (x, half width, depth, how far round the nose)."""
    rng = np.random.default_rng(41)
    out, x = [], -1.27
    while True:
        x += rng.uniform(0.10, 0.48)
        if x > 1.27:
            return out
        out.append((x, rng.uniform(0.008, 0.024), rng.uniform(0.003, 0.0065), rng.uniform(-0.004, 0.005)))


CHIPS = chiplist()


def chip_field(x, s):
    """0..1 how deep inside a break, on the unrolled surface (ragged outline)."""
    P = np.stack([x, s, np.zeros_like(x)], -1).astype(np.float32)
    rag = fbm(P, 0.007, 7, 3) - 0.5
    m = np.zeros(x.shape, np.float32)
    for cx, hw, depth, off in CHIPS:
        near = np.abs(x - cx) < hw * 2.5
        if not near.any():
            continue
        r = np.hypot((x - cx) / hw, (s - (S_EDGE + off)) / (depth * 2.2)) + rag * 1.6
        m = np.maximum(m, np.where(near, 1 - sstep(0.65, 1.0, r), 0).astype(np.float32))
    return m


def walk(x):
    """how trodden: broad, strongest about the middle."""
    x = np.asarray(x, float)
    return np.exp(-np.abs((x - 0.02) / 0.36) ** 3) * (0.90 + 0.10 * np.sin(x * 7.3 + 1.0))


def displaced(lod):
    """columns x, profile (z, y) per column, arc length per profile point."""
    base = profile(lod)
    S = s_of(base)
    cols = set()
    if lod == 0:
        cols |= set(np.round(np.linspace(-HALF, HALF, 40), 5))
        for cx, hw, _, _ in CHIPS:
            cols |= {round(cx + k * hw, 5) for k in (-1.2, -0.45, 0.35, 1.2)}
    elif lod == 1:
        keep = sorted(CHIPS, key=lambda c: -c[1] * c[2])[:7]
        for cx, hw, _, _ in keep:
            cols |= {round(cx - hw * 1.1, 5), round(cx, 5), round(cx + hw * 1.1, 5)}
        for g in (-1.3, -0.975, -0.65, -0.325, 0.0, 0.325, 0.65, 0.975, 1.3):
            if all(abs(g - c) > 0.03 for c in cols) or abs(g) in (0.0, 1.3):
                cols.add(g)
    else:
        cols = set(np.round(np.linspace(-HALF, HALF, 11), 5))
    cols.add(0.0)
    X = np.array(sorted(c for c in cols if -HALF <= c <= HALF))
    X = X[np.concatenate([[True], np.diff(X) > 0.004])]
    P = np.repeat(base[None], len(X), 0)          # (cols, points, zy)
    z, y = P[..., 0], P[..., 1]
    xx = np.repeat(X[:, None], len(base), 1)
    # worn walking line: the tread sinks up to 1.8 mm
    sink = 0.0018 * walk(xx) * np.clip((y - 0.0029) / 0.0001, 0, 1) * sstep(-0.29, -0.20, z)
    y -= sink
    # nose arc dips with it
    nose = (z >= ZC - 1e-6) & (y > YC)
    y -= np.where(nose & (z < ZC + 0.004), 0.0012 * walk(xx), 0)
    # breaks: pull nose points toward the nose's centre
    for cx, hw, depth, off in CHIPS:
        k = np.clip(1 - np.abs(X - cx) / (hw * 1.05), 0, 1) ** 0.6
        for j, s in enumerate(S):
            w = max(0.0, 1 - abs(s - (S_EDGE + off)) / 0.011)
            if w <= 0 or not (ZC - 1e-4 <= base[j, 0]):
                continue
            v = np.array((base[j, 0] - ZC, base[j, 1] - YC))
            n = np.linalg.norm(v)
            if n > 1e-4:
                d = k * depth * w * (0.75 + 0.25 * np.sin(X * 900 + j))
                z[:, j] -= v[0] / n * d
                y[:, j] -= v[1] / n * d
    # nothing is dead straight: under 1 mm of wave in riser and nose
    front = np.clip((z - 0.0) / 0.006, 0, 1)
    z += front * (0.0009 * np.sin(xx * 4.1 + 0.7) + 0.0005 * np.sin(xx * 13.0))
    return X, P, S


def litter():
    """grit at the back of the tread: uneven clumps with stretches of none. Same places on every level.
    No leaves: the game repeats this piece on every step."""
    rng = np.random.default_rng(77)
    grit = []
    for cx, n, spread in ((-1.13, 9, 0.05), (-0.71, 16, 0.085), (-0.12, 4, 0.03), (0.47, 6, 0.05), (0.66, 12, 0.045), (1.12, 8, 0.07)):
        for _ in range(n):
            grit.append(dict(x=float(np.clip(cx + rng.normal(0, spread), -1.28, 1.28)), z=float(-0.250 + abs(rng.normal(0, 0.013))),
                             r=float(0.0012 + 0.0030 * rng.random() ** 2), a=rng.uniform(0, 6.283), tone=rng.uniform(0.6, 1.25)))
    rng.shuffle(grit)
    return [], grit


LEAVES, GRIT = litter()
LEAF_CELL, GRIT_CELL = (84, 48), 20


def strip_cells():
    """atlas cells below the two rows."""
    y0 = 2 * (int(math.ceil(LEN * D)) + 2 * PAD) + 4
    per = RES // LEAF_CELL[0]
    lc = [(PAD // 2 + (i % per) * LEAF_CELL[0], y0 + (i // per) * LEAF_CELL[1]) for i in range(len(LEAVES))]
    y1 = y0 + (len(LEAVES) - 1) // per * LEAF_CELL[1] + LEAF_CELL[1] + 2
    pg = RES // GRIT_CELL
    gc = [((i % pg) * GRIT_CELL, y1 + (i // pg) * GRIT_CELL) for i in range(len(GRIT))]
    assert gc[-1][1] + GRIT_CELL <= RES, 'strip overflows'
    return lc, gc


def leaf_outline(lf, n):
    """pointed oval with an uneven margin, local (u along, v across) in metres, counter-clockwise."""
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    u = np.cos(t) * lf['L'] / 2
    v = np.sin(t) * lf['W'] / 2 * (1 - 0.35 * np.clip(np.cos(t), 0, 1) ** 2) * (1 + 0.16 * np.sin(3 * t + lf['phase']) * (n > 6))
    return np.stack([u, v], -1)


def mesh(lod):
    X, P, S = displaced(lod)
    rows = int(math.ceil(LEN * D)) + 2 * PAD
    tris, uvs = [], []

    def uv(x, s):
        r = 0 if x < 0 else 1
        # which half a triangle belongs to is decided by its middle, so the seam at x = 0 is a clean cut
        return r

    for i in range(len(X) - 1):
        r = 0 if (X[i] + X[i + 1]) < 0 else 1
        U = lambda ii, j: ((PAD + (X[ii] - (-HALF + r * HALF)) * D) / RES, (r * rows + PAD + S[j] * D) / RES)
        V = lambda ii, j: (X[ii], P[ii, j, 1], P[ii, j, 0])
        for j in range(len(S) - 1):
            q = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
            for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                tris.append([V(*a) for a in t])
                uvs.append([U(*a) for a in t])
    n_skin = len(tris)
    skin = np.array(tris)
    fn = np.cross(skin[:, 1] - skin[:, 0], skin[:, 2] - skin[:, 0])
    if fn[0, 1] < 0:       # the first tread triangle must face up
        tris = [[t[0], t[2], t[1]] for t in tris]
        uvs = [[t[0], t[2], t[1]] for t in uvs]
    lc, gc = strip_cells()
    loose = []
    if lod < 2:
        nl = 10 if lod == 0 else 6
        keep = LEAVES if lod == 0 else sorted(LEAVES, key=lambda l: -l['L'])[:14]
        for k, lf in enumerate(LEAVES):
            if lf not in keep:
                continue
            o = leaf_outline(lf, nl)
            c, s = math.cos(lf['a']), math.sin(lf['a'])

            def pt(u, v, lf=lf, c=c, s=s):
                y = 0.0034 + lf['lift'] * (0.5 + u / lf['L']) + lf['curl'] * ((2 * v / lf['W']) ** 2 * 0.6 + (2 * u / lf['L']) ** 2 * 0.4)
                return (lf['x'] + u * c - v * s, min(y, 0.0148), lf['z'] + u * s + v * c)

            def tuv(u, v, lf=lf, k=k):
                return ((lc[k][0] + LEAF_CELL[0] / 2 + u * D) / RES, (lc[k][1] + LEAF_CELL[1] / 2 + v * D * 0.9) / RES)
            ring = [(u, v) for u, v in o]
            for a in range(nl):
                t = [(0.0, 0.0), ring[(a + 1) % nl], ring[a]]
                p = [pt(*q) for q in t]
                if np.cross(np.subtract(p[1], p[0]), np.subtract(p[2], p[0]))[1] < 0:
                    t = [t[0], t[2], t[1]]
                    p = [pt(*q) for q in t]
                loose.append((p, [tuv(*q) for q in t], 'leaf'))
        for k, g in enumerate(GRIT if lod == 0 else GRIT[:44]):
            r = g['r'] * (1 if lod == 0 else 1.2)
            base = [(g['x'] + r * math.cos(g['a'] + m * 2.094), 0.0028, g['z'] + r * math.sin(g['a'] + m * 2.094) * 0.8) for m in range(3)]
            top = (g['x'] + r * 0.1, 0.003 + r * 0.9, g['z'])
            cx, cy = gc[k][0] + GRIT_CELL / 2, gc[k][1] + GRIT_CELL / 2
            f = (GRIT_CELL / 2 - 2) / 0.0058
            for m in range(3):
                p = [base[m], base[(m + 1) % 3], top]
                if np.cross(np.subtract(p[1], p[0]), np.subtract(p[2], p[0]))[1] < 0:
                    p = [p[1], p[0], p[2]]
                loose.append((p, [((cx + (q[0] - g['x']) * f) / RES, (cy + (q[2] - g['z']) * f) / RES) for q in p], 'grit'))
    T = np.array(tris + [l[0] for l in loose], float)
    UV = np.array(uvs + [l[1] for l in loose], float)
    fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ok = np.linalg.norm(fn, axis=1) > 2e-9
    fnu = norm(fn)
    # smooth normals inside the skin (crease 50 deg), flat for loose bits
    N = np.repeat(fnu[:, None], 3, 1)
    keys = [tuple(v) for v in np.round(T[:n_skin].reshape(-1, 3) / 2e-5).astype(np.int64)]
    at = {}
    for i, k in enumerate(keys):
        at.setdefault(k, []).append(i // 3)
    for i, k in enumerate(keys):
        t = i // 3
        v = sum((fn[j] for j in at[k] if fnu[j] @ fnu[t] > 0.62), np.zeros(3))
        N[t, i % 3] = norm(v)
    return T[ok], N[ok], UV[ok]


# ---------------------------------------------------------------- painting
def load(path, linear=False):
    a = build.load_px(path)[..., :3]
    return build.lin(a).astype(np.float32) if linear else a.astype(np.float32)


class Con:
    """concrete_floor_02, 2 m tile: fine grain, mottle, relief and roughness."""

    def __init__(self):
        d = os.path.join(F5, '..', 'front', 'surfaces', 'concrete')
        col = load(f'{d}/concrete_floor_02_diff_2k.jpg', True)
        lum = col @ build.LUMA.astype(np.float32)
        self.ratio = (lum / lum.mean()).astype(np.float32)
        self.nrm = load(f'{d}/concrete_floor_02_nor_gl_2k.jpg')[..., :2] * 2 - 1
        arm = load(f'{d}/concrete_floor_02_arm_2k.jpg')
        self.rough = arm[..., 1] - arm[..., 1].mean()

    def at(self, x, s):
        u, v = x / 2.0 + 0.13, -s / 2.0 + 0.37
        return bilinear(self.ratio, u, v), bilinear(self.nrm, u, v), bilinear(self.rough, u, v)


def cells(x, s, cell, seed):
    """jittered Voronoi: (distance to the border between the two nearest seeds, m; random per seed x 3)."""
    wob = np.stack([x, s, np.zeros_like(x)], -1).astype(np.float32)
    x = x + (fbm(wob, cell * 0.7, seed + 3, 2) - 0.5) * cell * 0.55
    s = s + (fbm(wob, cell * 0.7, seed + 9, 2) - 0.5) * cell * 0.55
    qx, qs = x / cell, s / cell
    ix, iy = np.floor(qx).astype(np.int64), np.floor(qs).astype(np.int64)
    d1 = np.full(x.shape, 1e9, np.float32); d2 = d1.copy()
    r1 = np.zeros(x.shape, np.float32); r2 = r1.copy(); r3 = r1.copy()
    zero = np.zeros_like(ix)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            a, b = ix + dx, iy + dy
            h = [lib._hash(a, b, zero, seed + k) for k in range(5)]
            d = np.hypot(qx - (a + h[0]), qs - (b + h[1])).astype(np.float32)
            near = d < d1
            d2 = np.where(near, d1, np.minimum(d2, d))
            d1 = np.where(near, d, d1)
            r1 = np.where(near, h[2], r1); r2 = np.where(near, h[3], r2); r3 = np.where(near, h[4], r3)
    return (d2 - d1) * cell / 2, r1, r2, r3


CHIP_COL = [(214, 208, 192), (150, 146, 134), (70, 66, 59), (170, 132, 90), (138, 96, 78), (104, 110, 100)]
CHIP_P = np.cumsum([0.30, 0.25, 0.19, 0.17, 0.05, 0.04])


class Paint:
    def __init__(self, x, s, kind, con):
        self.x, self.s, self.kind = x, s, kind
        self.P = np.stack([x, s, np.zeros_like(x)], -1).astype(np.float32)
        self.z = np.interp(s, FS, FINE[:, 0]).astype(np.float32)
        self.y = np.interp(s, FS, FINE[:, 1]).astype(np.float32)
        self.ratio, self.nxy, self.rv = con.at(x, s)

    def n(self, scale, seed, octaves=3, stretch=(1, 1, 1)):
        return fbm(self.P, scale, seed, octaves, stretch)

    def mix(self, m, color=None, rough=None):
        m = np.clip(m, 0, 1).astype(np.float32)
        if color is not None:
            self.alb += (np.asarray(color, np.float32) - self.alb) * m[..., None]
        if rough is not None:
            self.rough += (rough - self.rough) * m

    def terrazzo(self):
        x, s = self.x, self.s
        self.alb = srgb8(170, 153, 123) * (self.ratio ** (0.45 - 0.33 * sstep(S_UNDER - 0.004, S_RISER, s)))[..., None]
        self.h = np.zeros(x.shape, np.float32)
        self.rough = (0.56 + self.rv * 0.6).astype(np.float32)
        chip = np.zeros(x.shape, np.float32)
        for cell, fill, gap, seed in ((0.0038, 0.55, 0.00035, 100), (0.0072, 0.36, 0.0006, 200), (0.014, 0.05, 0.0012, 300)):
            border, a, b, c = cells(x, s, cell, seed)
            m = (sstep(gap, gap + 0.0006, border) * (a < fill)).astype(np.float32)
            kind = np.searchsorted(CHIP_P, b)
            col = np.array([srgb8(*k) for k in CHIP_COL] + [srgb8(*CHIP_COL[-1])])[np.minimum(kind, 6)]
            col = col * (0.82 + 0.36 * c)[..., None] * (0.94 + 0.12 * self.n(0.0016, seed + 5, 2))[..., None]
            keep = (1 - 0.62 * sstep(S_UNDER - 0.004, S_RISER, s)) * (1 - 0.22 * walk(x) * (self.z > -0.2) * (s < S_NOSE0))
            self.alb += (col - self.alb) * (m * (0.50 + 0.22 * self.n(0.21, 17)) * keep.astype(np.float32))[..., None]     # old ground surface, dulled
            self.rough -= m * 0.07
            self.h += m * ((a < 0.07) * -0.00022 + 0.00004)           # a few chips have fallen out
            chip = np.maximum(chip, m)
        self.nxy = self.nxy * (1 - 0.5 * sstep(S_UNDER, S_RISER, s))[..., None]
        pit = sstep(0.76, 0.82, self.n(0.0035, 8, 2))
        self.mix(pit * 0.7, srgb8(84, 76, 62), 0.8)
        self.h -= pit * 0.00025
        # worn walking line: ground smoother and a touch paler, grey traffic film at its edges
        w = walk(x).astype(np.float32) * sstep(-0.24, -0.15, self.z) * (self.y > -0.012)
        self.mix(w * 0.10, srgb8(132, 116, 88))
        self.rough -= w * (0.06 + 0.08 * (self.n(0.09, 61) - 0.5))

    def concrete(self):
        x, s = self.x, self.s
        sub = srgb8(116, 110, 98) * (self.ratio ** 0.9)[..., None]
        self.alb = srgb8(122, 128, 120) * (self.ratio ** 0.16)[..., None]        # grey deck paint
        self.rough = (0.52 + self.rv * 0.25 + 0.14 * (self.n(0.12, 12) - 0.5)).astype(np.float32)
        self.h = np.zeros(x.shape, np.float32)
        self.alb *= (1 + (self.n(0.19, 4) - 0.5) * 0.20 + (self.n(0.025, 5) - 0.5) * 0.10)[..., None]
        brush = (self.n(0.006, 6, 3, (0.06, 1, 1)) - 0.5) * (1 - 0.75 * sstep(S_UNDER, S_RISER, s))   # brush marks along the step
        self.h += brush * 0.00022
        self.alb *= (1 + brush * 0.07)[..., None]
        w = walk(x).astype(np.float32)
        tread = sstep(-0.235, -0.13, self.z) * (self.y > -0.006)
        noseb = np.exp(-((s - S_EDGE - 0.001) / (0.0045 + 0.004 * self.n(0.11, 14))) ** 2)
        n = self.n(0.024, 21, 4, (1, 1.6, 1)) + 0.14 * (self.n(0.19, 22) - 0.5) + 0.14 * (self.n(0.008, 23) - 0.5)
        wear = np.clip(noseb * (0.55 + 0.30 * w) + tread * w * 0.40 * sstep(-0.11, -0.01, self.z)
                       + tread * w * 0.24 + 0.05 * (self.y > -0.02), 0, 1)
        under = sstep(0.80 - wear * 0.42, 0.815 - wear * 0.42, n)                 # old red-brown coat shows first
        bare = sstep(0.845 - wear * 0.42, 0.86 - wear * 0.42, n)
        self.mix(under, srgb8(112, 86, 72), 0.58)
        self.alb += (sub - self.alb) * bare[..., None]
        self.rough += (0.82 - self.rough) * bare
        self.h -= under * 0.00018 + bare * 0.00015
        # thinned film where feet pass
        self.mix(tread * w * 0.22 * sstep(0.35, 0.7, self.n(0.05, 24)), srgb8(154, 147, 133), 0.66)
        pop = sstep(0.79, 0.83, self.n(0.0045, 25, 2)) * sstep(0.5, 0.7, self.n(0.2, 26))
        self.alb += (sub * 0.8 - self.alb) * pop[..., None]
        self.h -= pop * 0.0003

    def weather(self):
        x, s, z, y = self.x, self.s, self.z, self.y
        tread = (s < S_NOSE0 + 0.01).astype(np.float32)
        riser = (s > S_RISER - 0.004).astype(np.float32)
        dirt, soil = srgb8(96, 85, 66), srgb8(62, 54, 42)
        fine = self.n(0.004, 31, 2)
        lumps = self.n(0.035, 32)
        broad = self.n(0.33, 33)
        trod = tread * walk(x).astype(np.float32) * sstep(-0.23, -0.15, z)
        self.alb *= (1 - trod * (0.15 + 0.05 * self.n(0.07, 62)))[..., None]
        self.rough -= trod * 0.16
        self.h *= 1 - 0.7 * trod
        self.nxy = self.nxy * (1 - 0.65 * trod)[..., None]
        # broad uneven soiling, never a single mark
        self.mix(sstep(0.42, 0.72, self.n(0.14, 34)) * (0.17 - 0.10 * riser), dirt, 0.75)
        self.mix(sstep(0.47, 0.70, self.n(0.045, 35)) * 0.13 * (1 - 0.7 * trod), dirt)
        # the back of the tread: dust, then the soft dirt line under the next riser
        zz = z + (lumps - 0.5) * 0.04
        self.mix(tread * (1 - sstep(-0.232, -0.11, zz)) * (0.25 + 0.55 * broad), dirt, 0.82)
        self.mix(sstep(0.36, 0.70, self.n(0.075, 52, 4)) * (0.14 - 0.08 * riser), srgb8(136, 112, 76), 0.7)     # brown patina
        self.mix(riser * (0.16 + 0.07 * sstep(0.30, 0.75, self.n(0.16, 53, 3))), dirt, 0.78)
        line = np.exp(-((z + 0.255 + (lumps - 0.5) * 0.028) / (0.015 + 0.016 * broad)) ** 2)
        self.mix(tread * line * (0.55 + 0.45 * sstep(0.3, 0.7, self.n(0.09, 36))), soil, 0.9)
        # specks of grit and seed husks, thick at the back, a few anywhere
        sp = sstep(0.70, 0.76, self.n(0.0032, 37, 2))
        where = tread * (0.04 + 0.9 * (1 - sstep(-0.235, -0.19, zz)) * sstep(0.46, 0.66, self.n(0.17, 38)))
        self.mix(sp * where, soil * (0.6 + 1.6 * fine)[..., None] if False else soil, 0.85)
        self.mix(sstep(0.78, 0.82, self.n(0.0045, 39, 2)) * where * 0.7, srgb8(176, 160, 128))
        lint = np.exp(-((z + 0.243 + (lumps - 0.5) * 0.02) / 0.011) ** 2) * sstep(0.50, 0.70, self.n(0.13, 56)) * sstep(0.35, 0.75, self.n(0.012, 57))
        self.mix(tread * lint * 0.55, srgb8(150, 140, 120), 0.95)
        # riser: splash and shoe scuffs, drips from under the nose, dirt at its foot
        self.mix(riser * sstep(0.40, 0.72, self.n(0.06, 42, 3, (1, 0.6, 1))) * 0.10, dirt, 0.72)
        drip = sstep(0.60, 0.72, self.n(0.011, 43, 3, (1, 0.14, 1))) * sstep(0.40, 0.65, self.n(0.17, 44))
        self.mix(riser * drip * (1 - sstep(S_RISER + 0.03, S_RISER + 0.14, s)) * 0.20, dirt, 0.7)
        self.mix(riser * (1 - sstep(S_RISER - 0.002, S_RISER + 0.008 + 0.012 * lumps, s)) * 0.45, dirt, 0.8)
        grad = sstep(-0.095, -0.200, y + (self.n(0.09, 58) - 0.5) * 0.05)
        self.mix(riser * grad * (0.30 + 0.22 * broad), srgb8(100, 80, 50), 0.85)
        runs = sstep(0.57, 0.70, self.n(0.028, 59, 3, (1, 0.16, 1))) * sstep(0.44, 0.62, self.n(0.21, 60))
        self.mix(riser * runs * (1 - sstep(S_RISER + 0.04, S_RISER + 0.16, s)) * 0.20, srgb8(92, 72, 46), 0.65)
        foot = sstep(-0.150, -0.188, y + (lumps - 0.5) * 0.03)
        self.mix(riser * foot * (0.28 + 0.50 * sstep(0.3, 0.7, self.n(0.08, 45))), dirt, 0.85)
        scuff = sstep(0.64, 0.70, self.n(0.007, 46, 3, (0.18, 1, 1))) * sstep(0.52, 0.66, self.n(0.13, 47))
        self.mix(riser * scuff * sstep(S_RISER + 0.04, S_RISER + 0.10, s) * 0.25, srgb8(58, 54, 48), 0.6)
        spl = sstep(0.73, 0.78, self.n(0.0055, 48, 2))
        self.mix(riser * spl * sstep(-0.09, -0.19, y) * 0.65, soil)
        # lichen-grey old gum and spots, rare and small
        self.mix(sstep(0.80, 0.83, self.n(0.011, 49, 2)) * sstep(0.55, 0.68, self.n(0.28, 50)) * 0.6, srgb8(74, 70, 62), 0.6)
        # shoe black on the nose front
        nosef = np.exp(-((s - S_EDGE - 0.012) / 0.006) ** 2)
        self.mix(nosef * sstep(0.55, 0.72, self.n(0.02, 51, 3, (0.3, 1, 1))) * 0.35, srgb8(60, 56, 50))
        arris = np.exp(-((s - S_EDGE + 0.002) / 0.006) ** 2) * (0.4 + 0.6 * walk(x).astype(np.float32))
        self.mix(arris * sstep(0.30, 0.65, self.n(0.045, 54)) * 0.30, srgb8(196, 186, 164) if self.kind == 'terrazzo' else srgb8(168, 163, 150), 0.45)
        # under side of the nose stays dirty
        self.mix(((s > S_UNDER - 0.006) & (s < S_RISER + 0.002)) * 0.35, dirt, 0.85)

    def breaks(self):
        m = chip_field(self.x, self.s)
        fresh = srgb8(150, 139, 118) if self.kind == 'terrazzo' else srgb8(150, 142, 126)
        grain = self.n(0.0022, 55, 2)
        col = fresh * (0.55 + 0.9 * grain)[..., None]
        self.alb += (col - self.alb) * (m * 0.92)[..., None]
        self.rough += (0.85 - self.rough) * m
        self.h -= m * (0.0008 + 0.0012 * grain)


def skin_maps(kind, con, row):
    w = int(math.ceil(HALF * D)) + 2 * PAD
    h = int(math.ceil(LEN * D)) + 2 * PAD
    x = (np.arange(w) + 0.5 - PAD) / D + (-HALF + row * HALF)
    s = (np.arange(h) + 0.5 - PAD) / D
    xx, ss = np.meshgrid(x.astype(np.float32), np.clip(s, 0, LEN).astype(np.float32))
    c = Paint(xx, ss, kind, con)
    getattr(c, kind)()
    c.weather()
    c.breaks()
    ao = np.ones(xx.shape, np.float32)
    below = np.clip((ss - S_RISER) / 0.028, 0, 1)
    ao -= np.where(ss > S_RISER, 0.30 * (1 - below), 0)
    ao -= np.where((ss > S_UNDER - 0.004) & (ss <= S_RISER), 0.35, 0)
    ao -= 0.15 * np.exp(-((c.z + 0.275) / 0.025) ** 2) * (ss < S_NOSE0)
    return c, ao


def normals(h, nxy, bump):
    n2 = nxy * bump
    dhds = np.gradient(h, axis=1) * D
    dhdt = -np.gradient(h, axis=0) * D
    nz = np.sqrt(np.clip(1 - (n2 ** 2).sum(-1), 0.05, 1))
    nn = norm(np.stack([n2[..., 0] / nz - dhds, n2[..., 1] / nz - dhdt, np.ones_like(nz)], -1))
    return (nn * 0.5 + 0.5).astype(np.float32)


TARGET = {'terrazzo': 0.340, 'concrete': 0.255}
LEAF_TONE = [(126, 90, 54), (92, 70, 46), (140, 118, 80), (74, 62, 44)]


def atlas(kind, con):
    alb = np.zeros((RES, RES, 3), np.float32); alb[:] = TARGET[kind]
    nrm = np.zeros((RES, RES, 3), np.float32); nrm[:] = (0.5, 0.5, 1.0)
    orm = np.zeros((RES, RES, 3), np.float32); orm[:] = (1.0, 0.75, 0.0)
    rows = [skin_maps(kind, con, r) for r in (0, 1)]
    mean = np.mean([c.alb[PAD:-PAD, PAD:-PAD] @ build.LUMA.astype(np.float32) for c, _ in rows])
    gain = TARGET[kind] / mean
    h, w = rows[0][1].shape
    for r, (c, ao) in enumerate(rows):
        alb[r * h:(r + 1) * h, :w] = np.clip(c.alb * gain, 0.02, 0.84)
        nrm[r * h:(r + 1) * h, :w] = normals(c.h, c.nxy, 0.25 if kind == 'terrazzo' else 0.45)
        orm[r * h:(r + 1) * h, :w] = np.stack([ao, np.clip(c.rough, 0.3, 0.95), np.zeros_like(ao)], -1)
    final = float(np.mean([alb[r * h + PAD:(r + 1) * h - PAD, PAD:w - PAD] @ build.LUMA.astype(np.float32) for r in (0, 1)]))
    lc, gc = strip_cells()
    rng = np.random.default_rng(3)
    for k, g in enumerate(GRIT):
        x0, y0 = gc[k]
        base = srgb8(96, 86, 68) * g['tone']
        noise = rng.random((GRIT_CELL, GRIT_CELL)).astype(np.float32)
        alb[y0:y0 + GRIT_CELL, x0:x0 + GRIT_CELL] = np.clip(base * (0.7 + 0.6 * noise)[..., None], 0.02, 0.6)
        orm[y0:y0 + GRIT_CELL, x0:x0 + GRIT_CELL] = (1.0, 0.85, 0.0)
    return build.srgb(np.clip(alb, 0.0, 0.84)).astype(np.float32), nrm, orm, final


# ---------------------------------------------------------------- export
def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


SOURCES = [
    ('front/surfaces/concrete/concrete_floor_02_diff_2k.jpg', 'concrete_floor_02', 'Rob Tuytel', 'https://polyhaven.com/a/concrete_floor_02'),
    ('front/surfaces/concrete/concrete_floor_02_nor_gl_2k.jpg', 'concrete_floor_02', 'Rob Tuytel', 'https://polyhaven.com/a/concrete_floor_02'),
    ('front/surfaces/concrete/concrete_floor_02_arm_2k.jpg', 'concrete_floor_02', 'Rob Tuytel', 'https://polyhaven.com/a/concrete_floor_02'),
]

ITEMS = {'terrazzo': ('front_step_terrazzo', 'step:stone'), 'concrete': ('front_step_concrete', 'step:concrete')}
NOTES = {'terrazzo': 'old dirty cream terrazzo: chips made by script (jittered Voronoi, three sizes about 2-17 mm, sizes read off looking-only photographs), grain and relief from a CC0 concrete scan',
         'concrete': 'old concrete under worn grey deck paint over an older red-brown coat; wear at the nose and walking line'}


def make(kind, con):
    item, mat = ITEMS[kind]
    out = os.path.join(F5, 'out', item)
    os.makedirs(out, exist_ok=True)
    a, n, o, mean = atlas(kind, con)
    images = {f'{item}_{k}': build.jpg_bytes(m, 92) for k, m in zip(('albedo', 'normal', 'orm'), (a, n, o))}
    mats = {mat: dict(name=mat, metal=1.0, rough=1.0, albedo=f'{item}_albedo', normal=f'{item}_normal', orm=f'{item}_orm')}
    extras = dict(item=item, license='CC0-1.0', source='original model, this project; CC0 scan grain (see provenance)', front='+Z')
    files, bounds = {}, None
    for lod in (0, 1, 2):
        P, N, U = mesh(lod)
        geo = dict(P=P, N=N, U=U, M=np.array([mat] * len(P)))
        fn = f'{item}.glb' if lod == 0 else f'{item}_lod{lod}.glb'
        b = lib.with_tangents(f'{out}/{fn}', build.write_glb(f'{out}/{fn}', [('body', np.zeros(3), geo)], mats, images, extras))
        files[fn] = dict(sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), triangles=int(len(P)))
        assert len(P) <= (5000, 1000, 300)[lod], (item, lod, len(P))
        if lod == 0:
            bounds = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
    lo, hi = bounds
    r4 = lambda v: [round(float(q), 4) for q in v]
    size = r4(hi - lo)
    anchor = "origin at the step box's top front edge: y = 0 box top, z = 0 box front face, +Z street, +Y up; x -1.30 to 1.30, ends square"
    json.dump(dict(item=item, front='+Z', size_m=size, bounds_min=r4(lo), bounds_max=r4(hi), anchor=anchor, texture_set=item, atlas_px=RES,
                   texel_density_px_per_m=int(D), nodes=['body'], size_notes=dict(length='2.60 m (brief)', nose='radius 12 mm, 23 mm proud of the riser (brief range 10-14, 20-25)', riser='face at z = +5 mm, foot y = -0.215'),
                   bent=dict(nose_wave_mm=1.4, walking_line_wear_mm=1.8, nose_breaks=len(CHIPS)), files=files, moving_parts=0, motion_collisions={},
                   mean_albedo_linear=round(mean, 3), materials=[mat]), open(f'{out}/{item}.meta.json', 'w'), indent=1)
    json.dump(dict(item=item, front='+Z', frame='GLB axes: +Y up, +Z front, same origin',
                   boxes=[dict(min=[-1.3, -0.215, 0.002], max=[1.3, 0.003, 0.029])]), open(f'{out}/collision.json', 'w'), indent=1)
    meas = {fn: check.measure(f'{out}/{fn}') for fn in files}
    json.dump(dict(item=item, front='+Z', files=meas), open(f'{out}/check.json', 'w'), indent=1)
    srcs = [dict(file=os.path.basename(f), asset=i, author=au, page=pg, licence='CC0-1.0', sha256=sha(os.path.join(TEAM, f)), bytes=os.path.getsize(os.path.join(TEAM, f))) for f, i, au, pg in SOURCES]
    json.dump(dict(version=f'front-{item}-v1', title=item, author='this project', page='not published: original model', licence='CC0-1.0', front='+Z',
                   changes=[NOTES[kind], 'geometry and all marks made by script; no image generator, no AI-made map'], pivotAnchor=anchor,
                   assets={fn[:-4]: dict(path=f'public/assets/items/{item}/{fn}', sha256=f['sha256'], bytes=f['bytes'], triangles=f['triangles'],
                                         **({'dimensionsM': size} if fn == f'{item}.glb' else {})) for fn, f in files.items()},
                   sourceFiles=srcs, generator=dict(scripts={f: sha(os.path.join(HERE, f)) for f in ('steps.py', 'lib.py')})),
              open(f'{out}/{item}.provenance.json', 'w'), indent=1)
    for fn, m in meas.items():
        u = m['uv'][mat]
        P = check.read_glb(f'{out}/{fn}')[0]['P'].reshape(-1, 3)
        print('BUILT', fn, 'tris', m['triangles'], 'overlap', u['overlap_pct'], 'px/m', u['px_per_m_p05'], u['px_per_m_p50'], 'zeroA', m['zero_area'], 'zeroUV', u['zero_uv_area_tris'],
              'badN', m['bad_normals'], 'against', m['normals_against_face_pct'], 'ymax', round(float(P[:, 1].max()), 4), 'zmax', round(float(P[:, 2].max()), 4), 'albedo', round(mean, 3), files[fn]['sha256'][:12])


if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:] or ['terrazzo', 'concrete']
    con = Con()
    for k in args:
        make(k, con)

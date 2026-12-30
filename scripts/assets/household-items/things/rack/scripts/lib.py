"""Hand modelling, atlas painting and export for hard-surface household items.

Model frame (also the PartSpec frame of parts.json): x right, y toward the item's back
(front faces -y), z up, metres, origin at the centre of the footprint on the item's base.
The GLB is written in glTF space (+Y up, +Z front) by the ITEMS writer (items/src-scripts/build.py).

Every surface is a "chart": a flat or parametric patch with its own (s, t) metres. Charts are
packed at one texel density, so there is no UV overlap by construction, and each chart is painted
from its own 3D positions out of scanned CC0 sets.
"""
import hashlib, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HARD = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import build, uvlib, check  # ITEMS' writer, detail and measuring code (imported, never edited)

OUT = os.path.join(HARD, 'out')
SURF = os.path.join(HARD, 'work', 'surfaces')
V = lambda *a: np.array(a, np.float64)

FACES = {'-x': (V(-1, 0, 0), V(0, -1, 0), V(0, 0, 1)), '+x': (V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)),
         '-y': (V(0, -1, 0), V(1, 0, 0), V(0, 0, 1)), '+y': (V(0, 1, 0), V(-1, 0, 0), V(0, 0, 1)),
         '-z': (V(0, 0, -1), V(1, 0, 0), V(0, -1, 0)), '+z': (V(0, 0, 1), V(1, 0, 0), V(0, 1, 0))}
PRIORITY = ['-y', '+z', '-x', '+x', '-z', '+y']


def norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)


class Chart:
    def __init__(self, key, solid, w, h, fn, grain='s'):
        self.key, self.solid, self.w, self.h, self.fn, self.grain = key, solid, w, h, fn, grain
        self.k = 1.0


class Solid:
    def __init__(self, name, mat, node, detail):
        self.name, self.mat, self.node, self.detail = name, mat, node, detail
        self.tri, self.st, self.ch, self.mats = [], [], [], []
        self.boxes = []          # rest-pose collision proxies (lo, hi), for the motion check
        self.lo = self.hi = None


class Model:
    """One level of detail of one item."""

    def __init__(self, lod=0):
        self.lod = lod
        self.solids, self.charts, self.nodes = [], {}, {'body': V(0, 0, 0)}
        self.names = {}

    def node(self, name, pivot):
        self.nodes[name] = V(*pivot)
        return name

    def _solid(self, name, mat, node, detail):
        n = self.names.get(name, 0)
        self.names[name] = n + 1
        if n:
            name = f'{name}.{n}'
        s = Solid(name, mat, node, detail)
        if detail <= 2 - self.lod:
            self.solids.append(s)
        return s

    def _chart(self, solid, sub, w, h, fn, grain='s'):
        key = f'{solid.name}|{sub}'
        self.charts[key] = Chart(key, solid, max(w, 1e-4), max(h, 1e-4), fn, grain)
        return key

    def _done(self, s):
        if s.tri:
            p = np.array(s.tri).reshape(-1, 3)
            s.lo, s.hi = p.min(0), p.max(0)
        return s

    def turn(self, solid, axis, deg, pivot):
        """rigidly tilt one finished solid (a door that hangs unevenly)."""
        x, y, z = norm(V(*axis))
        a = math.radians(deg)
        sn, cs = math.sin(a), math.cos(a); q = 1 - cs
        R = np.array([[q*x*x+cs, q*x*y-sn*z, q*x*z+sn*y], [q*x*y+sn*z, q*y*y+cs, q*y*z-sn*x], [q*x*z-sn*y, q*y*z+sn*x, q*z*z+cs]])
        p = V(*pivot)
        move = lambda P: (P - p) @ R.T + p
        solid.tri = [list(move(np.array(t))) for t in solid.tri]
        solid.local_lo, solid.local_hi = solid.lo, solid.hi
        solid.xf = (R, p)
        moved_pts = np.array(solid.tri).reshape(-1, 3)
        solid.lo, solid.hi = moved_pts.min(0), moved_pts.max(0)
        for key, c in self.charts.items():
            if c.solid is solid:
                def fn(ss, tt, f=c.fn, R=R, p=p):
                    P, N = f(ss, tt)
                    return (P - p) @ R.T + p, N @ R.T
                c.fn = fn
        solid.boxes = [(move(np.array([a_, b_])).min(0), move(np.array([a_, b_])).max(0)) for a_, b_ in solid.boxes]
        return solid

    # ---- chamfered box ----
    def box(self, name, lo, hi, mat, bevel=0.001, skip='', grain='z', node='body', detail=0, fmat=None, collide=True):
        s = self._solid(name, mat, node, detail)
        lo, hi = V(*lo), V(*hi)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        size = hi - lo
        b = 0.0 if self.lod else min(bevel, 0.45 * float(size.min()))
        skip = set(skip.split())
        fmat = fmat or {}
        gax = 'xyz'.index(grain)
        keys = {}
        for f, (n, S, T) in FACES.items():
            if f in skip:
                continue
            w, h = float(abs(S) @ size), float(abs(T) @ size)
            origin = np.where(n > 0, hi, lo).astype(float)
            origin = np.where(S > 0, lo, np.where(S < 0, hi, origin))
            origin = np.where(T > 0, lo, np.where(T < 0, hi, origin))
            g = 't' if abs(T[gax]) > 0.5 else 's'

            def fn(ss, tt, o=origin, S=S, T=T, n=n):
                return o + ss[..., None] * S + tt[..., None] * T, np.broadcast_to(n, ss.shape + (3,))
            keys[f] = (self._chart(s, f, w, h, fn, g), origin, S, T, n)
        if not keys:
            return s
        ax = 'xyz'

        def vert(sig, face_axis):
            p = np.where(np.array(sig) > 0, hi, lo).astype(float)
            for k in range(3):
                if k != face_axis:
                    p[k] -= sig[k] * b
            return p

        def emit(poly, faces):
            owner = next((f for f in PRIORITY if f in faces and f in keys), None)
            if owner is None:
                return
            key, origin, S, T, _ = keys[owner]
            c = (lo + hi) / 2
            poly = [np.asarray(p, float) for p in poly]
            for i in range(1, len(poly) - 1):
                t = [poly[0], poly[i], poly[i + 1]]
                fnrm = np.cross(t[1] - t[0], t[2] - t[0])
                if np.linalg.norm(fnrm) < 1e-12:
                    continue
                if fnrm @ (np.mean(t, 0) - c) < 0:
                    t = [t[0], t[2], t[1]]
                s.tri.append(t)
                s.st.append([((p - origin) @ S, (p - origin) @ T) for p in t])
                s.ch.append(key)
                s.mats.append(fmat.get(owner, mat))

        for k in range(3):
            for d in (-1, 1):
                f = ('-' if d < 0 else '+') + ax[k]
                if f not in keys:
                    continue
                i, j = [a for a in range(3) if a != k]
                quad = []
                for di, dj in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    sig = [0, 0, 0]; sig[k] = d; sig[i] = di; sig[j] = dj
                    quad.append(vert(sig, k))
                emit(quad, [f])
        if b > 0:
            for k in range(3):   # edges along axis k
                i, j = [a for a in range(3) if a != k]
                for di in (-1, 1):
                    for dj in (-1, 1):
                        a = [0, 0, 0]; a[i] = di; a[j] = dj; a[k] = -1
                        c = list(a); c[k] = 1
                        quad = [vert(a, i), vert(c, i), vert(c, j), vert(a, j)]
                        emit(quad, [('-' if di < 0 else '+') + ax[i], ('-' if dj < 0 else '+') + ax[j]])
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        sig = [sx, sy, sz]
                        emit([vert(sig, 0), vert(sig, 1), vert(sig, 2)],
                             [('-' if sig[k] < 0 else '+') + ax[k] for k in range(3)])
        s.normal_mode = 'chamfer'
        if collide:
            s.boxes.append((lo, hi))
        return self._done(s)

    # ---- parametric grid patch (used by lathe, sweep and loft) ----
    def _grid(self, s, sub, grid, flip=False, grain='s', smooth=40.0, wrap=True):
        """grid[i][j]: ring i, point j. s runs along j (ring), t along i."""
        G = np.asarray(grid, float)
        ni, nj = G.shape[:2]
        jj = nj + 1 if wrap else nj
        Gw = G[:, np.arange(jj) % nj]
        seg = np.linalg.norm(np.diff(Gw, axis=1), axis=2)
        along = np.concatenate([np.zeros((ni, 1)), np.cumsum(seg, 1)], 1)
        w = float(along[:, -1].max())
        rows = np.linalg.norm(np.diff(Gw, axis=0), axis=2).max(1)
        t = np.concatenate([[0], np.cumsum(rows)])
        h = float(t[-1])
        U = along / np.maximum(along[:, -1:], 1e-12) * w
        du = np.gradient(Gw, axis=1); dv = np.gradient(Gw, axis=0)
        N = norm(np.cross(du, dv))
        if flip:
            N = -N
        frac = np.linspace(0, 1, jj)

        def fn(ss, tt, Gw=Gw, N=N, t=t, U=U):
            P = np.zeros(ss.shape + (3,)); Q = np.zeros(ss.shape + (3,))
            index = np.arange(jj)
            for r in range(ss.shape[0]):        # one row of texels shares one t
                i = int(np.clip(np.searchsorted(t, tt[r, 0], 'right') - 1, 0, ni - 2))
                fi = float(np.clip((tt[r, 0] - t[i]) / max(t[i + 1] - t[i], 1e-9), 0, 1))
                a = np.interp(ss[r], U[i] * (1 - fi) + U[i + 1] * fi, index)
                j = np.clip(a.astype(int), 0, jj - 2)
                fj = (a - j)[:, None]
                for out, A in ((P, Gw), (Q, N)):
                    out[r] = (A[i, j] * (1 - fj) + A[i, j + 1] * fj) * (1 - fi) + (A[i + 1, j] * (1 - fj) + A[i + 1, j + 1] * fj) * fi
            return P, norm(Q)
        key = self._chart(s, sub, w, h, fn, grain)
        for i in range(ni - 1):
            for j in range(jj - 1):
                c = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
                for tri in ((c[0], c[1], c[2]), (c[0], c[2], c[3])):
                    if flip:
                        tri = (tri[0], tri[2], tri[1])
                    p = [Gw[a, b] for a, b in tri]
                    if np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) < 1e-12:
                        continue
                    s.tri.append(p)
                    s.st.append([(U[a, b], t[a]) for a, b in tri])
                    s.ch.append(key)
                    s.mats.append(s.mat)
        s.normal_mode = smooth

    def _cap(self, s, sub, ring, normal):
        """flat fan cap over a convex ring."""
        ring = np.asarray(ring, float)
        c = ring.mean(0)
        n = norm(V(*normal))
        S = norm(np.cross(V(0, 0, 1) if abs(n[2]) < 0.9 else V(0, 1, 0), n))
        T = np.cross(n, S)
        a = (ring - c) @ S; b = (ring - c) @ T
        o = c + a.min() * S + b.min() * T

        def fn(ss, tt, o=o, S=S, T=T, n=n):
            return o + ss[..., None] * S + tt[..., None] * T, np.broadcast_to(n, ss.shape + (3,))
        key = self._chart(s, sub, float(np.ptp(a)), float(np.ptp(b)), fn)
        for i in range(len(ring)):
            p = [c, ring[i], ring[(i + 1) % len(ring)]]
            f = np.cross(p[1] - p[0], p[2] - p[0])
            if np.linalg.norm(f) < 1e-12:
                continue
            if f @ n < 0:
                p = [p[0], p[2], p[1]]
            s.tri.append(p)
            s.st.append([((q - o) @ S, (q - o) @ T) for q in p])
            s.ch.append(key)
            s.mats.append(s.mat)

    def patch(self, name, rows, mat, node='body', detail=0, k=1.0, flip=False):
        """an open sheet: rows[i][j], bottom row first, left to right; faces (along x) x (along rows)."""
        s = self._solid(name, mat, node, detail)
        self._grid(s, 'side', rows, flip=flip, wrap=False, smooth=60.0)
        self.charts[f'{s.name}|side'].k = k
        return self._done(s)

    def segs(self, n):
        return n if self.lod == 0 else min(n, max(5, n // 2)) if self.lod == 1 else min(n, max(4, n // 4))

    def lathe(self, name, origin, axis, profile, mat, segs=20, node='body', detail=0, smooth=40.0, collide=True):
        """profile: [(radius, height along axis)], from the base up; radius 0 closes an end."""
        s = self._solid(name, mat, node, detail)
        o, a = V(*origin), norm(V(*axis))
        e1 = norm(np.cross(V(0, 0, 1) if abs(a[2]) < 0.9 else V(1, 0, 0), a))
        e2 = np.cross(a, e1)
        n = self.segs(segs)
        grid = []
        for r, z in profile:
            grid.append([o + a * z + (e1 * math.cos(2 * math.pi * k / n) + e2 * math.sin(2 * math.pi * k / n)) * max(r, 1e-5) for k in range(n)])
        self._grid(s, 'side', grid, flip=False, smooth=smooth)
        if collide:
            r = max(p[0] for p in profile)
            z0, z1 = min(p[1] for p in profile), max(p[1] for p in profile)
            pts = [o + a * z + e * r for z in (z0, z1) for e in (e1, -e1, e2, -e2)]
            s.boxes.append((np.min(pts, 0), np.max(pts, 0)))
        return self._done(s)

    def sweep(self, name, path, section, mat, node='body', detail=0, caps=True, up=(0, 0, 1), smooth=40.0, scale=None, collide=True):
        """section: [(a, b)] counter-clockwise, swept along path with parallel transport."""
        s = self._solid(name, mat, node, detail)
        P = np.asarray(path, float)
        T = norm(np.gradient(P, axis=0))
        ref = V(*up)
        A = norm(np.cross(ref, T[0]))
        if np.linalg.norm(np.cross(ref, T[0])) < 1e-6:
            A = norm(np.cross(V(1, 0, 0), T[0]))
        rings = []
        for i in range(len(P)):
            A = norm(A - T[i] * (A @ T[i]))
            B = np.cross(T[i], A)
            k = 1.0 if scale is None else scale[i]
            rings.append([P[i] + (A * a + B * b) * k for a, b in section])
        self._grid(s, 'side', rings, flip=False, smooth=smooth)
        if caps:
            self._cap(s, 'c0', rings[0], -T[0])
            self._cap(s, 'c1', rings[-1], T[-1])
        if collide:
            step = max(1, (len(P) - 1) // 6)
            for i in range(0, len(P) - 1, step):
                q = np.array(rings[i:i + step + 1]).reshape(-1, 3)
                s.boxes.append((q.min(0), q.max(0)))
        return self._done(s)

    def rod(self, name, a, b, r, mat, segs=10, **kw):
        sec = [(r * math.cos(2 * math.pi * k / self.segs(segs)), r * math.sin(2 * math.pi * k / self.segs(segs))) for k in range(self.segs(segs))]
        return self.sweep(name, [a, b], sec, mat, **kw)

    def tube(self, name, path, r, mat, segs=10, **kw):
        sec = [(r * math.cos(2 * math.pi * k / self.segs(segs)), r * math.sin(2 * math.pi * k / self.segs(segs))) for k in range(self.segs(segs))]
        return self.sweep(name, path, sec, mat, **kw)

    def loft(self, name, rings, mat, flip=False, cap=None, node='body', detail=0, smooth=40.0, boxes=()):
        """rings of equal length, outermost first; cap=normal closes the last ring."""
        s = self._solid(name, mat, node, detail)
        self._grid(s, 'side', rings, flip=flip, smooth=smooth)
        if cap is not None:
            self._cap(s, 'cap', rings[-1], cap)
        s.boxes += [(V(*a), V(*b)) for a, b in boxes]
        return self._done(s)

    def planar(self, name, outer, mat, origin, S, T, holes=(), node='body', detail=0, grain='t', inside=None):
        """flat face from 2D outline(s) in the plane origin + a*S + b*T; faces S x T."""
        from mathutils.geometry import delaunay_2d_cdt
        from mathutils import Vector as MV
        s = self._solid(name, mat, node, detail)
        o, S, T = V(*origin), norm(V(*S)), norm(V(*T))
        n = np.cross(S, T)
        verts, edges = [], []
        for loop in [outer, *holes]:
            k = len(verts)
            verts += [MV((float(a), float(b))) for a, b in loop]
            edges += [(k + i, k + (i + 1) % len(loop)) for i in range(len(loop))]
        cv, _, cf, *_ = delaunay_2d_cdt(verts, edges, [], 0, 1e-7)
        q = np.array([(v.x, v.y) for v in cv])
        o2 = q.min(0); wh = q.max(0) - o2

        def within(p, loop):
            x, y = p; inside_ = False
            for i in range(len(loop)):
                (x1, y1), (x2, y2) = loop[i], loop[(i + 1) % len(loop)]
                if (y1 > y) != (y2 > y) and x < x1 + (y - y1) / (y2 - y1) * (x2 - x1):
                    inside_ = not inside_
            return inside_
        base = o + o2[0] * S + o2[1] * T

        def fn(ss, tt, base=base, S=S, T=T, n=n):
            return base + ss[..., None] * S + tt[..., None] * T, np.broadcast_to(n, ss.shape + (3,))
        key = self._chart(s, 'face', float(wh[0]), float(wh[1]), fn, grain)
        for f in cf:
            tri = q[list(f)]
            c = tri.mean(0)
            if not within(c, outer) or any(within(c, h) for h in holes):
                continue
            a, b = tri[1] - tri[0], tri[2] - tri[0]
            area = a[0] * b[1] - a[1] * b[0]
            if abs(area) < 1e-10:
                continue
            if area < 0:
                tri = tri[[0, 2, 1]]
            s.tri.append([o + x * S + y * T for x, y in tri])
            s.st.append([tuple(p - o2) for p in tri])
            s.ch.append(key)
            s.mats.append(mat)
        s.normal_mode = 1.0
        return self._done(s)

    def rrect(self, cx, cy, w, h, r, z, segs=5):
        """rounded rectangle ring in the xy plane, counter-clockwise, same point count for any size."""
        n = segs if self.lod == 0 else max(1, segs // (2 if self.lod == 1 else 4))
        pts = []
        for qx, qy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
            for k in range(n + 1):
                a = math.radians(a0 + 90 * k / n)
                pts.append(V(cx + qx * (w / 2 - r) + r * math.cos(a), cy + qy * (h / 2 - r) + r * math.sin(a), z))
        return pts


def corner_normals(s):
    tri = np.array(s.tri)
    f = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(f, axis=1)
    fn = f / np.maximum(area[:, None], 1e-20)
    keys = [tuple(v) for v in np.round(tri.reshape(-1, 3) / 2e-5).astype(np.int64)]
    at = {}
    for i, k in enumerate(keys):
        at.setdefault(k, []).append(i // 3)
    N = np.zeros_like(tri)
    mode = s.normal_mode
    for i, k in enumerate(keys):
        t, c = i // 3, i % 3
        adj = at[k]
        if mode == 'chamfer':
            big = max(adj, key=lambda j: area[j])
            v = fn[big] if fn[big] @ fn[t] > 0.3 else fn[t]
        else:
            cos = math.cos(math.radians(mode))
            v = sum((fn[j] * area[j] for j in adj if fn[j] @ fn[t] >= cos), np.zeros(3))
        N[t, c] = v
    return norm(N)


# ---------------------------------------------------------------- noise
def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.uint32) * np.uint32(374761393)) ^ (iy.astype(np.uint32) * np.uint32(668265263)) ^ (iz.astype(np.uint32) * np.uint32(2147483647)) ^ np.uint32((seed * 2654435761) & 0xffffffff)
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    return (h ^ (h >> np.uint32(16))).astype(np.float32) / np.float32(4294967295)


def vnoise(p, seed=0):
    i = np.floor(p).astype(np.int64)
    f = (p - i).astype(np.float32)
    f = f * f * (3 - 2 * f)
    r = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * (f[..., 2] if dz else 1 - f[..., 2])
                r = r + w * _hash(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz, seed)
    return r


def fbm(p, scale, seed=0, octaves=3, stretch=(1, 1, 1)):
    q = p * (np.array(stretch, np.float32) / scale)
    r, a, tot = 0, 1.0, 0.0
    for o in range(octaves):
        r = r + a * vnoise(q * (2 ** o), seed + o * 17)
        tot += a
        a *= 0.55
    return r / tot


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- scans
_cache = {}


def scan(sid):
    """(albedo linear, normal xy, roughness, metal or None) of a fetched set, top row first."""
    if sid in _cache:
        return _cache[sid]
    d = os.path.join(SURF, sid)
    files = os.listdir(d)
    pick = lambda *k: next((os.path.join(d, f) for f in files if any(x in f for x in k)), None)
    col = build.load_px(pick('_Color', '_diff', '_col_'))[..., :3]
    nrm = build.load_px(pick('_NormalGL', '_nor_gl'))[..., :3]
    if pick('_arm'):
        arm = build.load_px(pick('_arm'))
        rough, metal = arm[..., 1], None
    else:
        rough = build.load_px(pick('_Roughness'))[..., 0]
        m = pick('_Metalness')
        metal = build.load_px(m)[..., 0] if m else None
    col = build.lin(col).astype(np.float32)
    mean = col.reshape(-1, 3).mean(0)
    _cache[sid] = (col, (nrm[..., :2] * 2 - 1).astype(np.float32), rough.astype(np.float32), metal, mean, float(rough.mean()))
    return _cache[sid]


def bilinear(img, u, v):
    """u to the right, v up, in tiles."""
    H, W = img.shape[:2]
    x = (u % 1.0) * W - 0.5
    y = ((-v) % 1.0) * H - 0.5
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    fx = (x - x0).astype(np.float32); fy = (y - y0).astype(np.float32)
    if img.ndim == 3:
        fx = fx[..., None]; fy = fy[..., None]
    g = lambda a, b: img[b % H, a % W]
    return (g(x0, y0) * (1 - fx) + g(x0 + 1, y0) * fx) * (1 - fy) + (g(x0, y0 + 1) * (1 - fx) + g(x0 + 1, y0 + 1) * fx) * fy


def srgb8(r, g, b):
    return build.lin(np.array((r, g, b)) / 255.0).astype(np.float32)


class Surf:
    """a finish: a scan at its true size, recoloured to a measured or chosen mean."""

    def __init__(self, sid, tile, color, contrast=1.0, rough=0.5, rough_var=1.0, bump=1.0, metal=0.0, rot=False, hue_var=0.0):
        self.__dict__.update(sid=sid, tile=tile, color=color, contrast=contrast, rough=rough, rough_var=rough_var, bump=bump, metal=metal, rot=rot, hue_var=hue_var)


class Ctx:
    """one chart's texels, handed to the item's painter."""

    def of(self, *prefixes):
        return any(self.name.startswith(p) for p in prefixes)

    def mix(self, mask, color=None, rough=None, metal=None):
        m = np.clip(mask, 0, 1).astype(np.float32)
        if color is not None:
            self.alb += (np.asarray(color, np.float32) - self.alb) * m[..., None]
        if rough is not None:
            self.rough += (rough - self.rough) * m
        if metal is not None:
            self.metal += (metal - self.metal) * m

    def noise(self, scale, seed=0, octaves=3, stretch=(1, 1, 1)):
        return fbm(self.P, scale, seed, octaves, stretch)

    def edge(self):
        """distance to the nearest edge of the solid's box."""
        d = np.sort(np.minimum(np.abs(self.local - self.lo), np.abs(self.hi - self.local)), axis=-1)
        return d[..., 1]

    def near(self, point, radius, ragged=0.35, seed=5, stretch=(1, 1, 1)):
        d = np.linalg.norm((self.P - np.asarray(point)) * np.asarray(stretch), axis=-1) / radius
        d = d + (self.noise(radius * 0.5, seed) - 0.5) * 2 * ragged
        return 1 - sstep(0.35, 1.0, d)


def shade(chart, surfs, D, pad, paint, seed):
    D = D * chart.k
    wpx = int(math.ceil(chart.w * D)) + 2 * pad
    hpx = int(math.ceil(chart.h * D)) + 2 * pad
    s = (np.arange(wpx, dtype=np.float32) + 0.5 - pad) / D
    t = (hpx - pad - (np.arange(hpx, dtype=np.float32) + 0.5)) / D   # row 0 is the top
    ss, tt = np.meshgrid(s, t)
    cs, ct = np.clip(ss, 0, chart.w), np.clip(tt, 0, chart.h)
    P, N = chart.fn(cs, ct)
    P = P.astype(np.float32)
    mat = chart.solid.mats[chart.solid.ch.index(chart.key)]
    sf = surfs[mat.split(':')[0]]
    col, nxy, rgh, met, mean, rmean = scan(sf.sid)
    h = int(hashlib.md5(f'{seed}|{chart.solid.name}'.encode()).hexdigest()[:8], 16)
    off = ((h % 997) / 997.0, (h // 997 % 991) / 991.0)
    along_t = chart.grain == 't'
    # scans keep their grain vertical; turn them when the board runs along s
    turn = (not along_t) != sf.rot
    a, b = (tt, -ss) if turn else (ss, tt)
    u, v = a / sf.tile + off[0], b / sf.tile + off[1]
    c = Ctx()
    base = bilinear(col, u, v)
    ratio = np.clip(base / np.maximum(mean, 1e-4), 0.05, 6.0)
    # recolour from luminance, keeping only a little of the scan's own hue shifts
    lum = np.clip((base @ build.LUMA.astype(np.float32)) / max(float(mean @ build.LUMA), 1e-4), 0.05, 6.0)[..., None]
    ratio = lum * (ratio / np.maximum(lum, 0.05)) ** 0.3
    c.alb = np.asarray(sf.color, np.float32) * ratio ** sf.contrast
    if sf.hue_var:
        k = ((h // 7 % 101) / 101.0 - 0.5) * 2 * sf.hue_var
        c.alb *= np.float32(1 + k)
    c.rough = np.clip(sf.rough + (bilinear(rgh, u, v) - rmean) * sf.rough_var, 0.05, 0.97).astype(np.float32)
    c.metal = np.full(ss.shape, sf.metal, np.float32)
    n2 = bilinear(nxy, u, v) * sf.bump
    if turn:
        n2 = np.stack([-n2[..., 1], n2[..., 0]], -1)
    c.h = np.zeros(ss.shape, np.float32)
    c.ao = np.ones(ss.shape, np.float32)
    c.P, c.N, c.s, c.t, c.w, c.ht = P, N, cs, ct, chart.w, chart.h
    c.name, c.mat, c.face, c.lo, c.hi, c.seed = chart.solid.name, mat, chart.key.split('|')[1], chart.solid.lo, chart.solid.hi, seed + h % 100000
    xf = getattr(chart.solid, 'xf', None)
    c.local = P if xf is None else ((P - xf[1]) @ xf[0] + xf[1]).astype(np.float32)
    if xf is not None:
        c.lo, c.hi = chart.solid.local_lo, chart.solid.local_hi
    if paint:
        paint(c)
    # height -> tangent normal (s right, t up: OpenGL convention)
    dhds = np.gradient(c.h, axis=1) * D
    dhdt = -np.gradient(c.h, axis=0) * D
    nz = np.sqrt(np.clip(1 - (n2 ** 2).sum(-1), 0.05, 1))
    nx = n2[..., 0] / nz - dhds
    ny = n2[..., 1] / nz - dhdt
    nn = norm(np.stack([nx, ny, np.ones_like(nx)], -1))
    alb = build.srgb(np.clip(c.alb, 0.031, 0.84))
    orm = np.stack([c.ao, np.clip(c.rough, 0.05, 0.97), np.clip(c.metal, 0, 1)], -1)
    return alb.astype(np.float32), (nn * 0.5 + 0.5).astype(np.float32), orm.astype(np.float32)


def pack(charts, res, pad):
    """shelf packing at the largest common density that fits."""
    items = list(charts.values())

    def attempt(D):
        sizes = sorted(((int(math.ceil(c.h * D * c.k)) + 2 * pad, int(math.ceil(c.w * D * c.k)) + 2 * pad, c.key) for c in items), reverse=True)
        shelves, y, pos = [], 0, {}
        for h, w, key in sizes:
            if w > res:
                return None
            for sh in shelves:
                if sh[1] >= h and sh[2] + w <= res:
                    pos[key] = (sh[2], sh[0]); sh[2] += w
                    break
            else:
                if y + h > res:
                    return None
                shelves.append([y, h, w]); pos[key] = (0, y); y += h
        return pos
    lo, hi = 20.0, 40000.0
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        if attempt(mid):
            lo = mid
        else:
            hi = mid
    return lo, attempt(lo)


def geometry(model, place, charts, D, pad, res):
    """per node: ITEMS geom dict in glTF space."""
    nodes = {}
    for s in model.solids:
        if not s.tri:
            continue
        N = corner_normals(s)
        tri = np.array(s.tri)
        U = np.zeros((len(tri), 3, 2))
        for i, (st, key) in enumerate(zip(s.st, s.ch)):
            if key not in place:
                U[i] = 0.5
                continue
            c = charts[key]; x, y = place[key]
            dk = D * c.k
            hpx = int(math.ceil(c.h * dk)) + 2 * pad
            for k in range(3):
                U[i, k] = ((x + pad + min(max(st[k][0], 0), c.w) * dk) / res, (y + hpx - pad - min(max(st[k][1], 0), c.h) * dk) / res)
        conv = lambda a: np.stack([a[..., 0], a[..., 2], -a[..., 1]], -1)
        g = dict(P=conv(tri), N=conv(N), U=U, M=np.array(s.mats))
        nodes.setdefault(s.node, []).append(g)
    return {k: build.concat(v) for k, v in nodes.items()}


def r4(v):
    return [round(float(x), 4) for x in v]


def export(item, make, surfs, paint, res, parts, collision, sources_note, size_notes, script, lamps=None, extra=None, seed=1, pad=None, shift=(0, 0, 0), part_px=None, fonts=(), density=None, anchor='floor centre of footprint; front -Y in model frame, +Z in glTF'):
    """make(model) builds the geometry; called once per level of detail."""
    out = os.path.join(OUT, item)
    os.makedirs(out, exist_ok=True)
    pad = pad or (4 if res >= 4096 else 3)
    models = []
    for lod in (0, 1, 2):
        m = Model(lod)
        make(m)
        models.append(m)
    base = models[0]
    used = {k for s in base.solids for k in s.ch}
    charts = {k: c for k, c in base.charts.items() if k in used and 'clear-glass' not in c.solid.mat}
    for c in charts.values():
        if density:
            c.k = density(c) or c.k
    D, place = pack(charts, res, pad)
    atlas = [np.zeros((res, res, 3), np.float32) for _ in range(3)]
    atlas[0][:] = 0.4
    atlas[1][:] = (0.5, 0.5, 1.0)
    atlas[2][:] = (1.0, 0.6, 0.0)
    for key, c in charts.items():
        maps = shade(c, surfs, D, pad, paint, seed)
        x, y = place[key]
        h, w = maps[0].shape[:2]
        for a, m in zip(atlas, maps):
            a[y:y + h, x:x + w] = m[:res - y, :res - x]
    images = {f'{item}_{k}': build.jpg_bytes(a, 93) for k, a in zip(('albedo', 'normal', 'orm'), atlas)}
    mats = {}
    for m in models:
        for s in m.solids:
            for name in s.mats:
                mats[name] = dict(name=name, metal=1.0, rough=1.0, albedo=f'{item}_albedo', normal=f'{item}_normal', orm=f'{item}_orm')
    for name, d in mats.items():
        sf = surfs[name.split(':')[0]]
        if sf.metal == 0.0:
            d['metal'] = 0.0
    for name in [n for n in mats if 'clear-glass' in n]:
        mats[name] = dict(name=name, metal=0.0, rough=0.06, color=[1.0, 1.0, 1.0, 0.10], blend=True)
    shift = V(*shift)
    if np.any(shift):
        add = lambda p: r4(V(*p) + shift)
        for m in models:
            for s in m.solids:
                s.tri = [list(np.array(t) + shift) for t in s.tri]
                s.boxes = [(a + shift, b + shift) for a, b in s.boxes]
            m.nodes = {n: p + shift for n, p in m.nodes.items()}
        parts = [dict(p, handle=add(p['handle']), motion=dict(p['motion'], **({'pivot': add(p['motion']['pivot'])} if 'pivot' in p['motion'] else {}))) for p in parts]
        lamps = [dict(l, at=add(l['at'])) for l in lamps] if lamps else lamps
        collision = [(V(*a) + shift, V(*b) + shift) for a, b in collision]
    files = {}
    extras = dict(item=item, license='CC0-1.0', source='original model, this project; scanned CC0 surfaces (see provenance)')
    for lod, m in enumerate(models):
        missing = {k for s in m.solids for k in s.ch if 'clear-glass' not in s.mat} - set(place)
        assert not missing, f'lod{lod} charts not in the atlas: {sorted(missing)[:5]}'
        geo = geometry(m, place, charts, D, pad, res)
        if lod == 0:
            groups = [(n, V(*conv_pt(m.nodes[n])), geo[n]) for n in m.nodes if n in geo]
            fn = f'{item}.glb'
        else:
            groups = [(n, V(*conv_pt(m.nodes[n])), geo[n]) for n in m.nodes if n in geo] if lod == 1 else [('body', np.zeros(3), build.concat(list(geo.values())))]
            fn = f'{item}_lod{lod}.glb'
        b = build.write_glb(f'{out}/{fn}', groups, mats, images, extras)
        files[fn] = dict(sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), triangles=int(sum(len(g[2]['M']) for g in groups)))
        if lod == 0 and parts:       # one file per node in the same frame, since the hero loader drops node names
            small = images
            if part_px and part_px < res:
                k = res // part_px
                shrink = lambda a: a.reshape(part_px, k, part_px, k, 3).mean((1, 3))
                small = {f'{item}_{n}': build.jpg_bytes(shrink(a), 90) for n, a in zip(('albedo', 'normal', 'orm'), atlas)}
            for name, tr, g in groups:
                fn = f'{item}__{name}.glb'
                used_m = {k: v for k, v in mats.items() if k in set(g['M'])}
                b = build.write_glb(f'{out}/{fn}', [(name, tr, g)], used_m, small, extras)
                files[fn] = dict(sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), triangles=int(len(g['M'])))
    json.dump(dict(item=item, front='+Z', units='m; plan axes x right, y back (away from the front), up; same origin as the GLB, where plan (x, y, up) is GLB (x, up, -y)',
                   parts=parts), open(f'{out}/parts.json', 'w'), indent=1)
    if lamps:
        json.dump(dict(item=item, front='+Z', units='as parts.json; PlanLamp fields', lamps=lamps), open(f'{out}/lamps.json', 'w'), indent=1)
    glb = [(conv_pt(a), conv_pt(b)) for a, b in collision]
    boxes = [dict(min=r4(np.minimum(a, b)), max=r4(np.maximum(a, b))) for a, b in glb]
    json.dump(dict(item=item, front='+Z', frame='GLB axes: +Y up, +Z front, same origin', boxes=boxes), open(f'{out}/collision.json', 'w'), indent=1)
    meas = {fn: check.measure(f'{out}/{fn}') for fn in files}
    collide = motion_check(base, parts)
    a, b = build.bounds(np.concatenate([np.array(s.tri).reshape(-1, 3) for s in base.solids if s.tri]).reshape(-1, 3, 3))
    meta = dict(item=item, front='+Z', size_m=[round(float(b[0] - a[0]), 4), round(float(b[2] - a[2]), 4), round(float(b[1] - a[1]), 4)], bounds_min=r4(a), bounds_max=r4(b), atlas_px=res, texel_density_px_per_m=round(D),
                size_notes=size_notes, files=files, moving_parts=len(parts), motion_collisions=collide, **(extra or {}))
    json.dump(meta, open(f'{out}/{item}.meta.json', 'w'), indent=1)
    json.dump(dict(item=item, front='+Z', files=meas), open(f'{out}/check.json', 'w'), indent=1)
    man = [l for l in __import__('csv').DictReader(open(f'{SURF}/manifest.csv'))]
    sids = sorted({sf.sid for sf in surfs.values()})
    prov = dict(version=f'hard-{item}-v3', title=item, author='this project', page='not published: original model', licence='CC0-1.0', front='+Z',
                changes=[sources_note], pivotAnchor=anchor,
                assets={fn[:-4]: dict(path=f'public/assets/items/{item}/{fn}', sha256=f['sha256'], bytes=f['bytes'], triangles=f['triangles'],
                                      **({'dimensionsM': meta['size_m']} if fn == f'{item}.glb' else {})) for fn, f in files.items()},
                sourceFiles=[dict(file=r['file'], page=r['page'], author=r['author'], licence=r['licence'], url=r['download_url'], sha256=r['sha256'], bytes=int(r['bytes'])) for r in man if r['id'] in sids],
                sourceFilesChecked=all(hashlib.sha256(open(f'{SURF}/{r["id"]}/{r["file"]}', 'rb').read()).hexdigest() == r['sha256'] for r in man if r['id'] in sids),
                fonts=[r for r in (__import__('csv').DictReader(open(f'{HARD}/fonts/manifest.csv')) if fonts else []) if r['id'] in fonts],
                generator=dict(scripts={f: hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest() for f in ('lib.py', script)}))
    json.dump(prov, open(f'{out}/{item}.provenance.json', 'w'), indent=1)
    # parts.json against the GLB: every listed node exists, and a turning part's pivot is that node's origin
    j = check.read_glb(f'{out}/{item}.glb')[2]
    at = {n['name']: n['translation'] for n in j['nodes']}
    for p in parts:
        for n in p['nodes']:
            assert n in at, (item, p['id'], 'missing node', n)
        if 'pivot' in p['motion']:
            d = np.abs(np.array(conv_pt(p['motion']['pivot'])) - np.array(at[p['nodes'][0]])).max()
            assert d < 2e-4, (item, p['id'], 'pivot is not the node origin', d)
    u = meas[f'{item}.glb']['uv']
    print('BUILT', item, meta['size_m'], 'D', round(D), {f: v['triangles'] for f, v in files.items()},
          'overlap%', max(x['overlap_pct'] for x in u.values()), 'collisions', collide,
          'bad_n', meas[f'{item}.glb']['bad_normals'], 'against', meas[f'{item}.glb']['normals_against_face_pct'],
          'zeroA', meas[f'{item}.glb']['zero_area'], flush=True)


def conv_pt(p):
    return (p[0], p[2], -p[1])


# ---------------------------------------------------------------- motion
def moved(motion, t, fold=0, n=1):
    """rotation matrix and shift of PartSpec::transforms (native/eo-kit/src/house_plans.rs)."""
    R, d = np.eye(3), np.zeros(3)
    k = motion['type']
    if k in ('hinge', 'turn'):
        x, y, z = norm(V(*motion.get('axis', [0, 0, 1])))
        a = math.radians(motion.get('open_deg', 360.0) * t)
        s, c = math.sin(a), math.cos(a); q = 1 - c
        R = np.array([[q*x*x+c, q*x*y-s*z, q*x*z+s*y], [q*x*y+s*z, q*y*y+c, q*y*z-s*x], [q*x*z-s*y, q*y*z+s*x, q*z*z+c]])
        p = V(*motion['pivot'])
        d = p - R @ p
    elif k in ('slide', 'press'):
        d = V(*motion['offset']) * t
    elif k == 'raise':
        folds, h, stack = motion['folds'], motion['height_m'], motion['stack_m']
        pitch = h / folds
        low = h - t * (h - folds * stack)
        rest = (fold + 0.5) * pitch
        gathered = low - (folds - fold - 0.5) * stack
        d = V(0, 0, rest - min(rest, gathered))
    return R, d


def obb_hit(c1, h1, R1, c2, h2, R2, tol=3e-4):
    """separating axis test of two oriented boxes; touching is not a hit."""
    h1 = np.maximum(h1 - tol, 1e-5); h2 = np.maximum(h2 - tol, 1e-5)
    axes = [R1[:, i] for i in range(3)] + [R2[:, i] for i in range(3)]
    axes += [np.cross(R1[:, i], R2[:, j]) for i in range(3) for j in range(3)]
    d = c2 - c1
    for a in axes:
        L = np.linalg.norm(a)
        if L < 1e-9:
            continue
        a = a / L
        if abs(d @ a) > np.abs(R1.T @ a) @ h1 + np.abs(R2.T @ a) @ h2:
            return False
    return True


def motion_check(model, parts, steps=12):
    """drive every part alone (and what it drives) through its range against everything else at rest."""
    hits = {}
    byid = {p['id']: p for p in parts}
    for p in parts:
        group = [p] + [byid[d] for d in p.get('drives', []) if d in byid]
        moving = {n for q in group for n in q['nodes']}
        for step in range(steps + 1):
            t = step / steps
            mv = []
            for q in group:
                for i, node in enumerate(q['nodes']):
                    R, d = moved(q['motion'], t, i, len(q['nodes']))
                    for s in model.solids:
                        if s.node == node:
                            for lo, hi in s.boxes:
                                c = (lo + hi) / 2
                                mv.append((s.name, R @ c + d, (hi - lo) / 2, R, node))
            for s in model.solids:
                if s.node in moving:
                    continue
                for lo, hi in s.boxes:
                    for name, c, h, R, node in mv:
                        if obb_hit(c, h, R, (lo + hi) / 2, (hi - lo) / 2, np.eye(3)):
                            hits.setdefault(f'{p["id"]}: {name} x {s.name}', round(t, 2))
    return hits


# ---------------------------------------------------------------- lettering with real (OFL) fonts
_fonts, _words = {}, {}


def word_tris(font, text, size):
    """triangles (n, 3, 2) of one word set in a font, metres, baseline at 0; and its advance."""
    import bpy
    key = (font, text, size)
    if key not in _words:
        if font not in _fonts:
            _fonts[font] = bpy.data.fonts.load(os.path.join(HARD, 'fonts', font))
        cu = bpy.data.curves.new('w', 'FONT')
        cu.body, cu.font, cu.size, cu.resolution_u = text, _fonts[font], size, 5
        ob = bpy.data.objects.new('w', cu)
        bpy.context.scene.collection.objects.link(ob)
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        me.calc_loop_triangles()
        v = np.array([p.co[:2] for p in me.vertices])
        t = np.array([[v[i] for i in f.vertices] for f in me.loop_triangles])
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
        _words[key] = (t, float(v[:, 0].max()))
    return _words[key]


def lettering(font, lines, left, top, size, seed, leading=1.05, slope=0.035, wobble=0.07, width=None):
    """hand-set lines: each word sits and leans a little differently. Returns (n, 3, 2) triangles in the sheet's (x, z)."""
    rng = np.random.default_rng(seed)
    out = []
    for i, line in enumerate(lines):
        x = left + rng.uniform(-0.12, 0.3) * size
        z = top - size * 0.75 - i * size * leading + rng.uniform(-0.08, 0.08) * size
        tilt = rng.uniform(-slope, slope)
        words = [word_tris(font, w, size) for w in line.split(' ')]
        gap = size * 0.30
        total = sum(a for _, a in words) + gap * (len(words) - 1)
        k = min(1.0, width / total) if width else 1.0
        x0 = x
        for t, adv in words:
            lean = rng.uniform(-slope, slope)
            p = t * k * rng.uniform(0.95, 1.05)
            q = np.stack([x + p[..., 0], z + tilt * (x - x0) + rng.uniform(-wobble, wobble) * size + p[..., 1] + lean * p[..., 0]], -1)
            out.append(q)
            x += (adv + gap * rng.uniform(0.75, 1.35)) * k
    return np.concatenate(out)


def ink(x, z, tris, samples=3):
    """coverage 0..1 of triangles on a regular texel grid (x rising along columns, z falling along rows)."""
    out = np.zeros(x.shape, np.float32)
    xs = np.median(x, 0)
    zs = -np.median(z, 1)
    step = max(float(np.median(np.diff(xs))), 1e-7)
    offs = (np.arange(samples) + 0.5) / samples - 0.5
    acc = np.zeros(x.shape + (samples * samples,), bool)
    for t in tris:
        lo, hi = t.min(0), t.max(0)
        i0, i1 = np.searchsorted(xs, lo[0] - step), np.searchsorted(xs, hi[0] + step)
        j0, j1 = np.searchsorted(zs, -hi[1] - step), np.searchsorted(zs, -lo[1] + step)
        if i1 <= i0 or j1 <= j0:
            continue
        X, Z = x[j0:j1, i0:i1], z[j0:j1, i0:i1]
        (ax, ay), (bx, by), (cx, cy) = t
        d = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(d) < 1e-14:
            continue
        n = 0
        for du in offs:
            for dv in offs:
                px, pz = X + du * step, Z + dv * step
                w0 = ((bx - px) * (cy - pz) - (by - pz) * (cx - px)) / d
                w1 = ((cx - px) * (ay - pz) - (cy - pz) * (ax - px)) / d
                acc[j0:j1, i0:i1, n] |= (w0 >= 0) & (w1 >= 0) & (1 - w0 - w1 >= 0)
                n += 1
    out[:] = acc.mean(-1)
    return out


def spline(points, per=6):
    """Catmull-Rom through the points, so bent tubes curve instead of kinking."""
    P = np.asarray(points, float)
    E = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]])
    out = []
    for i in range(1, len(E) - 2):
        p0, p1, p2, p3 = E[i - 1:i + 3]
        for k in range(per):
            t = k / per
            out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    out.append(P[-1])
    return np.array(out)


def typeset(font, text, cx, cz, size, width=None):
    """one printed line, centred on (cx, cz = baseline), no hand jitter. (n, 3, 2) triangles."""
    t, adv = word_tris(font, text, size)
    k = min(1.0, width / adv) if width else 1.0
    return t * (k, 1.0) + (cx - adv * k / 2, cz)

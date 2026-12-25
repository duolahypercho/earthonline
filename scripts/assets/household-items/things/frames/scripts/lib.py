"""Hand modelling, atlas painting and export for building-front hardware.
Copied from hard/scripts/lib.py (same layout and writers), with: per-chart texel density, bending,
bevelled bars and dented sheets, scanned rust, several items sharing one texture set, per-node files.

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
HARD = os.path.dirname(HERE)          # this maker's folder
TEAM = os.environ.get('ITEMS_ROOT') or os.path.dirname(os.path.dirname(HARD))   # the folder that holds items/ and front3/
sys.path.insert(0, os.path.join(TEAM, 'items', 'src-scripts'))
sys.dont_write_bytecode = True
import build, uvlib, check  # ITEMS' writer, detail and measuring code (imported, never edited)
import ao as aobake

OUT = os.path.join(HARD, 'out')
SURF = os.path.join(TEAM, 'front3', 'surfaces')   # read only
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
        self.k = solid.k


class Solid:
    def __init__(self, name, mat, node, detail):
        self.name, self.mat, self.node, self.detail = name, mat, node, detail
        self.tri, self.st, self.ch, self.mats = [], [], [], []
        self.boxes = []          # rest-pose collision proxies (lo, hi), for the motion check
        self.lo = self.hi = None
        self.k = 1.0             # texel density factor (hidden faces get less)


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

    def warp(self, f, solids=None):
        """bend finished solids: f maps points (..., 3) to points. Charts and colliders follow."""
        for s in (self.solids if solids is None else solids):
            if not s.tri:
                continue
            s.tri = [list(t) for t in f(np.array(s.tri))]
            for c in self.charts.values():
                if c.solid is s:
                    def fn(ss, tt, g=c.fn):
                        P, N = g(ss, tt)
                        return f(P), N
                    c.fn = fn
            s.boxes = [(f(np.array([a, b])).min(0), f(np.array([a, b])).max(0)) for a, b in s.boxes]
            p = np.array(s.tri).reshape(-1, 3)
            s.lo, s.hi = p.min(0), p.max(0)

    def bar(self, name, path, w, h, mat, r=None, n=2, steps=1, node='body', detail=0, up=(0, 0, 1), bend=0.0, bend_dir=None,
            twist=0.0, collide=True, k=1.0, caps=True):
        """a bevelled rectangular bar along a polyline; `steps` subdivides it so it can bow by `bend` metres."""
        P = [V(*p) for p in path]
        if steps > 1:
            Q = []
            for a, b in zip(P[:-1], P[1:]):
                Q += [a + (b - a) * t for t in np.linspace(0, 1, steps + 1)[:-1]]
            P = Q + [P[-1]]
        P = np.array(P)
        if bend:
            d = V(*bend_dir) if bend_dir is not None else V(0, 1, 0)
            L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            P = P + d * (np.sin(np.pi * L / L[-1]) * bend)[:, None]
        r = min(w, h) * 0.18 if r is None else r
        sec = [(p[0], p[1]) for p in self.rrect(0, 0, w, h, r, 0, n)]
        tw = None
        if twist:
            # a twisted square bar: the section turns along the path
            s = self._solid(name, mat, node, detail); s.k = k
            L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            T = norm(np.gradient(P, axis=0))
            A = norm(np.cross(V(1, 0, 0), T[0]))
            rings = []
            for i in range(len(P)):
                A = norm(A - T[i] * (A @ T[i])); B = np.cross(T[i], A)
                an = twist * L[i] * 2 * math.pi
                A2, B2 = A * math.cos(an) + B * math.sin(an), B * math.cos(an) - A * math.sin(an)
                rings.append([P[i] + A2 * a + B2 * b for a, b in sec])
            self._grid(s, 'side', rings, smooth=40.0)
            if collide:
                s.boxes.append((P.min(0) - w / 2, P.max(0) + w / 2))
            return self._done(s)
        s = self.sweep(name, P, sec, mat, node=node, detail=detail, up=up, caps=caps, collide=collide, smooth=50.0)
        if k != 1.0:
            s.k = k
            for c in self.charts.values():
                if c.solid is s:
                    c.k = k
        return s

    def sheet(self, name, xs, zs, depth, mat, node='body', detail=0, k=1.0, collide=False, smooth=42.0, back=False, uvmap=None):
        """a pressed sheet facing -y: a grid at lines xs x zs, y = depth(x, z). back=True faces +y."""
        s = self._solid(name, mat, node, detail); s.k = k
        xs, zs = np.asarray(xs, float), np.asarray(zs, float)
        if self.lod and uvmap is None:
            keep = lambda a: np.unique(np.concatenate([a[::1 + self.lod], a[-1:]]))
            if len(xs) > 12: xs = keep(xs)
        X, Z = np.meshgrid(xs, zs)
        G = np.stack([X, depth(X, Z), Z], -1)
        if back:
            G = G[:, ::-1]
        self._grid(s, 'face', G, wrap=False, smooth=smooth)
        if uvmap is not None:
            # (s, t) depend only on (x, z), the same at every level: a coarser mesh samples the same texels
            fs, ft = uvmap
            x0, x1, z0, z1 = xs[0], xs[-1], zs[0], zs[-1]
            xf, zf = np.linspace(x0, x1, 40001), np.linspace(z0, z1, 8001)
            sf, tf = fs(xf) - fs(np.array(x0)), ft(zf) - ft(np.array(z0))
            s.st = [[(float(fs(np.array(p[0])) - fs(np.array(x0))), float(ft(np.array(p[2])) - ft(np.array(z0)))) for p in t] for t in s.tri]

            def fn(ss, tt):
                X, Z = np.interp(ss, sf, xf), np.interp(tt, tf, zf)
                e = 0.0008
                dx = (depth(X + e, Z) - depth(X - e, Z)) / (2 * e)
                dz = (depth(X, Z + e) - depth(X, Z - e)) / (2 * e)
                return np.stack([X, depth(X, Z), Z], -1), norm(np.stack([dx, -np.ones_like(X), dz], -1))
            self._chart(s, 'face', float(sf[-1]), float(tf[-1]), fn)
        if collide:
            p = G.reshape(-1, 3)
            s.boxes.append((p.min(0), p.max(0)))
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
    col = build.load_px(pick('_Color', '_diff'))[..., :3]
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

    def rust(self, mask, tone=1.0, lift=0.0):
        """lay the scanned rust (its colour, roughness and relief at true size) where mask is."""
        m = np.clip(mask, 0, 1).astype(np.float32)
        if not m.any():
            return
        col, nxy, rgh = scan('rust')[:3]
        u, v = self.s / 1.443 + self.seed % 89 / 89.0, self.t / 2.886 + self.seed % 83 / 83.0
        c = bilinear(col, u, v) * tone
        self.alb += (c - self.alb) * m[..., None]
        self.rough += (bilinear(rgh, u, v) - self.rough) * m
        self.metal += (0.15 - self.metal) * m
        self.n2 += (bilinear(nxy, u, v) - self.n2) * m[..., None]
        self.h += m * lift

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


def shade(chart, surfs, D, pad, paint, seed, occ=None):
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
    sf = surfs[mat.split('|')[0]]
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
    c.n2 = n2
    c.h = np.zeros(ss.shape, np.float32)
    c.ao = np.ones(ss.shape, np.float32) if occ is None else occ.astype(np.float32).copy()
    c.P, c.N, c.s, c.t, c.w, c.ht = P, N, cs, ct, chart.w, chart.h
    c.name, c.mat, c.face, c.lo, c.hi, c.seed = chart.solid.name, mat, chart.key.split('|')[1], chart.solid.lo, chart.solid.hi, seed + h % 100000
    xf = getattr(chart.solid, 'xf', None)
    c.local = P if xf is None else ((P - xf[1]) @ xf[0] + xf[1]).astype(np.float32)
    if xf is not None:
        c.lo, c.hi = chart.solid.local_lo, chart.solid.local_hi
    if paint:
        paint(c)
    n2 = c.n2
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
    items = list(charts.items())

    def attempt(D):
        sizes = sorted(((int(math.ceil(c.h * D * c.k)) + 2 * pad, int(math.ceil(c.w * D * c.k)) + 2 * pad, key) for key, c in items), reverse=True)
        sky, pos = np.zeros(res, np.int64), {}          # the lowest free row of every column
        for h, w, key in sizes:
            if w > res:
                return None
            starts = np.unique(np.concatenate([[0], np.flatnonzero(np.diff(sky)) + 1]))
            starts = starts[starts + w <= res]
            ends = np.clip(starts + w, 0, res)
            y, x = min((int(sky[x:e].max()), int(x)) for x, e in zip(starts, ends))
            if y + h > res:
                return None
            pos[key] = (x, y); sky[x:x + w] = y + h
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
            c = charts[key]; x, y = place[key]
            Dc = D * c.k
            hpx = int(math.ceil(c.h * Dc)) + 2 * pad
            for k in range(3):
                U[i, k] = ((x + pad + min(max(st[k][0], 0), c.w) * Dc) / res, (y + hpx - pad - min(max(st[k][1], 0), c.h) * Dc) / res)
        conv = lambda a: np.stack([a[..., 0], a[..., 2], -a[..., 1]], -1)
        g = dict(P=conv(tri), N=conv(N), U=U, M=np.array([x.split('|')[-1] for x in s.mats]))
        nodes.setdefault(s.node, []).append(g)
    return {k: build.concat(v) for k, v in nodes.items()}


def r4(v):
    return [round(float(x), 4) for x in v]


def export(set_name, items, surfs, res=2048, seed=1, pad=None):
    """items: [dict(item, make, paint, parts, collision, note, sizes, script, anchor, extra, bend_mm)].
    All items of a set are packed into one atlas and carry the same three images."""
    pad = pad or 4
    built, charts = [], {}
    for it in items:
        models = []
        for lod in (0, 1, 2):
            m = Model(lod)
            it['make'](m)
            models.append(m)
        base = models[0]
        used = {k for s in base.solids for k in s.ch}
        for k, c in base.charts.items():
            if k in used:
                charts[f"{it['item']}/{k}"] = c
        built.append((it, models))
    D, place = pack(charts, res, pad)
    atlas = [np.zeros((res, res, 3), np.float32) for _ in range(3)]
    atlas[0][:] = 0.4
    atlas[1][:] = (0.5, 0.5, 1.0)
    atlas[2][:] = (1.0, 0.6, 0.0)
    for it, models in built:
        pre = it['item'] + '/'
        mine = {k[len(pre):]: c for k, c in charts.items() if k.startswith(pre)}
        spot = {k[len(pre):]: p for k, p in place.items() if k.startswith(pre)}
        rects = [(*place[k], int(math.ceil(c.w * D * c.k)) + 2 * pad, int(math.ceil(c.h * D * c.k)) + 2 * pad) for k, c in charts.items() if k.startswith(pre)]
        solid = Model(0)          # screw and rivet heads (level 0 only) must not print dots on coarser levels
        solid.nodes, solid.solids = models[0].nodes, [s for s in models[0].solids if s.detail < 2]
        occ = aobake.bake(list(geometry(solid, spot, mine, D, pad, res).values()), rects, res)
        for key, c in charts.items():
            if not key.startswith(it['item'] + '/'):
                continue
            x, y = place[key]
            hh, ww = int(math.ceil(c.h * D * c.k)) + 2 * pad, int(math.ceil(c.w * D * c.k)) + 2 * pad
            maps = shade(c, surfs, D, pad, it['paint'], seed, occ[y:y + hh, x:x + ww])
            h, w = maps[0].shape[:2]
            for a, m in zip(atlas, maps):
                a[y:y + h, x:x + w] = m[:res - y, :res - x]
    images = {f'{set_name}_{k}': build.jpg_bytes(a, 92) for k, a in zip(('albedo', 'normal', 'orm'), atlas)}
    for it, models in built:
        write_item(set_name, it, models, charts, place, images, surfs, D, pad, res)


def write_item(set_name, it, models, charts, place, images, surfs, D, pad, res):
    item = it['item']
    out = os.path.join(OUT, item)
    os.makedirs(out, exist_ok=True)
    pre = item + '/'
    mine = {k[len(pre):]: c for k, c in charts.items() if k.startswith(pre)}
    spot = {k[len(pre):]: p for k, p in place.items() if k.startswith(pre)}
    parts = it.get('parts', [])
    mats = {}
    for m in models:
        for s in m.solids:
            for name in [x.split('|')[-1] for x in s.mats]:
                d = dict(name=name, metal=1.0, rough=1.0, albedo=f'{set_name}_albedo', normal=f'{set_name}_normal', orm=f'{set_name}_orm')
                if 'clear-glass' in name:
                    d = dict(d, blend=True, color=[1.0, 1.0, 1.0, 0.62 if name.startswith('frost') else 0.22], doubleSided=True)
                mats[name] = d
    files = {}
    extras = dict(item=item, license='CC0-1.0', source='original model, this project; scanned CC0 surfaces (see provenance)', front='+Z')
    nodes = []
    for lod, m in enumerate(models):
        missing = {k for s in m.solids for k in s.ch} - set(spot)
        assert not missing, f'{item} lod{lod} charts not in the atlas: {sorted(missing)[:5]}'
        geo = geometry(m, spot, mine, D, pad, res)
        groups = [(n, V(*conv_pt(m.nodes[n])), geo[n]) for n in m.nodes if n in geo]
        if lod == 2:
            groups = [('body', np.zeros(3), build.concat(list(geo.values())))]
        fn = f'{item}.glb' if lod == 0 else f'{item}_lod{lod}.glb'
        b = with_tangents(f'{out}/{fn}', build.write_glb(f'{out}/{fn}', groups, mats, images, extras))
        files[fn] = dict(sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), triangles=int(sum(len(g[2]['M']) for g in groups)))
        if lod == 0 and len(groups) > 1:
            nodes = [n for n, _, _ in groups]
            for name, tr, g in groups:
                fn = f'{item}__{name}.glb'
                used_m = {k: v for k, v in mats.items() if k in set(g['M'])}
                b = with_tangents(f'{out}/{fn}', build.write_glb(f'{out}/{fn}', [(name, tr, g)], used_m, images, extras))
                files[fn] = dict(sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), triangles=int(len(g['M'])))
    base = models[0]
    json.dump(dict(item=item, front='+Z', units='m; plan axes x right, y back (away from the front), up; same origin as the GLB, where plan (x, y, up) is GLB (x, up, -y)',
                   parts=parts), open(f'{out}/parts.json', 'w'), indent=1)
    boxes = [dict(min=r4(np.minimum(conv_pt(a), conv_pt(b))), max=r4(np.maximum(conv_pt(a), conv_pt(b)))) for a, b in it['collision']]
    json.dump(dict(item=item, front='+Z', frame='GLB axes: +Y up, +Z front, same origin', boxes=boxes, **({} if boxes else dict(collision='none', reason='the wall has its own'))), open(f'{out}/collision.json', 'w'), indent=1)
    meas = {fn: check.measure(f'{out}/{fn}') for fn in files}
    collide = motion_check(base, parts)
    a, b = build.bounds(np.concatenate([np.array(s.tri).reshape(-1, 3) for s in base.solids if s.tri]).reshape(-1, 3, 3))
    meta = dict(item=item, front='+Z', size_m=[round(float(b[0] - a[0]), 4), round(float(b[2] - a[2]), 4), round(float(b[1] - a[1]), 4)],
                bounds_min=r4(np.minimum(conv_pt(a), conv_pt(b))), bounds_max=r4(np.maximum(conv_pt(a), conv_pt(b))),
                anchor=it['anchor'], texture_set=set_name, atlas_px=res, texel_density_px_per_m=round(D), nodes=nodes or ['body'],
                size_notes=it['sizes'], bent=it['bend'], files=files, moving_parts=len(parts), motion_collisions=collide, **it.get('extra', {}))
    json.dump(meta, open(f'{out}/{item}.meta.json', 'w'), indent=1)
    json.dump(dict(item=item, front='+Z', files=meas), open(f'{out}/check.json', 'w'), indent=1)
    man = [l for l in __import__('csv').DictReader(open(f'{SURF}/manifest.csv'))]
    sids = sorted({surfs[x.split('|')[0]].sid for s_ in base.solids for x in s_.mats} | set(it.get('scans', [])))
    rows = [r for r in man if r['id'] in sids]
    prov = dict(version=f'frames-{item}-v1', title=item, author='this project', page='not published: original model', licence='CC0-1.0', front='+Z',
                changes=[it['note'], 'The texture set %s is shared by every item that names it; it was painted from all the sources listed for that set.' % set_name],
                pivotAnchor=it['anchor'],
                assets={fn[:-4]: dict(path=f'public/assets/items/{item}/{fn}', sha256=f['sha256'], bytes=f['bytes'], triangles=f['triangles'],
                                      **({'dimensionsM': meta['size_m']} if fn == f'{item}.glb' else {})) for fn, f in files.items()},
                sourceFiles=[dict(file=r['file'], asset=r['asset'], page=r['page'], author=r['author'], licence=r['licence'], url=r['download_url'],
                                  sha256=r['sha256'], source_sha256=r['source_sha256'], bytes=int(r['bytes'])) for r in rows],
                sourceFilesChecked=all(hashlib.sha256(open(f'{SURF}/{r["id"]}/{r["file"]}', 'rb').read()).hexdigest() == r['sha256'] for r in rows),
                generator=dict(scripts={f: hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest() for f in ('lib.py', 'common.py', 'ao.py', it['script'])}))
    json.dump(prov, open(f'{out}/{item}.provenance.json', 'w'), indent=1)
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


def with_tangents(path, data):
    """add TANGENT (vec4, bitangent toward the image's up, as the OpenGL normal maps expect) to every primitive."""
    import struct
    jl = struct.unpack_from('<I', data, 12)[0]
    j = json.loads(data[20:20 + jl])
    blob = bytearray(data[28 + jl:])

    def get(i):
        a = j['accessors'][i]
        v = j['bufferViews'][a['bufferView']]
        n = {'VEC3': 3, 'VEC2': 2, 'SCALAR': 1}[a['type']]
        t = {5126: np.float32, 5125: np.uint32}[a['componentType']]
        return np.frombuffer(bytes(blob), t, a['count'] * n, v.get('byteOffset', 0)).reshape(a['count'], n)
    for mesh in j['meshes']:
        for p in mesh['primitives']:
            at = p['attributes']
            P, N, U = (get(at[k]).astype(np.float64) for k in ('POSITION', 'NORMAL', 'TEXCOORD_0'))
            I = get(p['indices']).reshape(-1, 3).astype(np.int64)
            e1, e2 = P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]
            d1, d2 = U[I[:, 1]] - U[I[:, 0]], U[I[:, 2]] - U[I[:, 0]]
            det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
            r = np.where(np.abs(det) > 1e-14, 1.0 / np.where(det == 0, 1, det), 0.0)[:, None]
            tu = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r
            tv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
            area = np.linalg.norm(np.cross(e1, e2), axis=1)[:, None]
            unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-20)
            T = np.zeros_like(P); B = np.zeros_like(P)
            for k in range(3):
                np.add.at(T, I[:, k], unit(tu) * area)
                np.add.at(B, I[:, k], unit(tv) * area)
            T = T - N * (T * N).sum(1, keepdims=True)
            bad = np.linalg.norm(T, axis=1) < 1e-12
            other = np.where(np.abs(N[:, :1]) < 0.9, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
            T[bad] = (other - N * (other * N).sum(1, keepdims=True))[bad]
            T = unit(T)
            w = np.where((np.cross(N, T) * -B).sum(1) < 0, -1.0, 1.0)
            t4 = np.concatenate([T, w[:, None]], 1).astype(np.float32)
            while len(blob) % 4:
                blob.append(0)
            j['bufferViews'].append(dict(buffer=0, byteOffset=len(blob), byteLength=t4.nbytes, target=34962))
            blob.extend(t4.tobytes())
            j['accessors'].append(dict(bufferView=len(j['bufferViews']) - 1, componentType=5126, count=len(t4), type='VEC4'))
            at['TANGENT'] = len(j['accessors']) - 1
    while len(blob) % 4:
        blob.append(0)
    j['buffers'][0]['byteLength'] = len(blob)
    js = json.dumps(j, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4)
    out = struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(blob)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(blob), b'BIN\0') + bytes(blob)
    open(path, 'wb').write(out)
    return out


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

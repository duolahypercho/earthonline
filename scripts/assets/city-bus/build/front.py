"""front: nose mask with cap, hood, windshield, sign glass and board, headlamps, markers, bumper, wipers.

Blender -b --factory-startup --python build/front.py [-- shots...]

How it is made. The nose skin (skin.front_y, the roof line and rounded corners) is sampled once as a chart:
U = arc length from the centre line toward the side, V = height up the nose and then back over the cap. Every
outline was traced in photos A, B, C and D and carried to the chart. Each panel is a constrained triangulation of
the chart with its own edge rolls, returns, recesses and creases as extra loops, lifted off the skin along the
normal. So the shape between the features is the smooth skin itself and its normals are exact.
"""
import math
import sys
import warnings
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import skin  # noqa: E402
import stage  # noqa: E402

warnings.filterwarnings("ignore", message=".*matmul.*")  # false alarms of the Mac maths library
HW = skin.HW
MM = .001
stage.new()
COL = bpy.data.collections.new("front")
bpy.context.scene.collection.children.link(COL)

PAINT = mats.paint()
RUBBER = mats.get("VehicleRubberSeal")
BLACK = mats.get("VehicleTrimBlack")
GLOSS = mats.get("VehicleTrimGloss")
SATIN = mats.get("VehicleTrimSatin")
INNER = mats.get("VehicleInterior | nose liner", base=(.03, .03, .032), rough=.7)
BUMPER = mats.get("VehicleTrimBlack | bumper", base=(.024, .025, .027), rough=.52)
CHROME = mats.get("VehicleLampReflector")
STEEL = mats.get("VehicleSteel")


# ---------------------------------------------------------------- small numeric helpers
def gauss(p, sigma_pts, closed=False, pad="edge"):
    """Gaussian smoothing of a polyline sampled at even steps."""
    r = int(4 * sigma_pts) + 1
    k = np.exp(-.5 * (np.arange(-r, r + 1) / sigma_pts) ** 2)
    k /= k.sum()
    if closed:
        q = np.vstack([p[-r:], p, p[:r]])
    else:  # extend the ends in a straight line so they do not move
        q = np.vstack([2 * p[0] - p[r:0:-1], p, 2 * p[-1] - p[-2:-r - 2:-1]])
    return np.column_stack([np.convolve(q[:, i], k, "valid") for i in range(q.shape[1])])


def even(p, step, closed=False):
    """Resample a polyline at even arc length."""
    p = np.asarray(p, float)
    if closed:
        p = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(3, int(round(s[-1] / step)))
    t = np.linspace(0, s[-1], n + 1)
    if closed:
        t = t[:-1]
    return np.column_stack([np.interp(t, s, p[:, i]) for i in range(p.shape[1])])


def pick(p, turn=9.0, longest=.07, closed=False, keep=()):
    """Thin a dense polyline: a point where it has turned by `turn` degrees or run `longest` metres."""
    p = np.asarray(p, float)
    d = np.diff(np.vstack([p, p[:1]]) if closed else p, axis=0)
    a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    L = np.linalg.norm(d, axis=1)
    out, ref, run = [0], a[0], 0.0
    keep = set(keep)
    n = len(p)
    for i in range(1, n if closed else n - 1):
        run += L[i - 1]
        if abs(a[min(i, len(a) - 1)] - ref) > math.radians(turn) or run >= longest or i in keep:
            out.append(i)
            ref, run = a[min(i, len(a) - 1)], 0.0
    if closed:
        if np.linalg.norm(p[out[-1]] - p[0]) < .003:
            out.pop()
    else:
        if len(out) > 1 and np.linalg.norm(p[out[-1]] - p[-1]) < .003:
            out.pop()
        out.append(n - 1)
    return p[out]


def rounded(pts, radii, n=6):
    """Open polyline with its inner corners replaced by arcs (quadratic, close to a circle)."""
    pts = [np.asarray(p, float) for p in pts]
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        r = radii[i - 1]
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        if r <= 0:
            out.append(b)
            continue
        u, v = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        half = math.acos(np.clip(u @ v, -1, 1)) / 2
        t = min(r / math.tan(half), .48 * np.linalg.norm(a - b), .48 * np.linalg.norm(c - b))
        r = t * math.tan(half)
        m = (u + v) / np.linalg.norm(u + v)
        o = b + m * r / math.sin(half)
        p0, p1 = b + u * t, b + v * t
        a0, a1 = math.atan2(*(p0 - o)[::-1]), math.atan2(*(p1 - o)[::-1])
        d = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        for k in range(n + 1):
            w = a0 + d * k / n
            out.append(o + r * np.array([math.cos(w), math.sin(w)]))
    out.append(pts[-1])
    return np.array(out)


def offset(p, d, closed=False):
    """Move a polyline sideways: + is to the left of its direction. Mitred, for offsets small against the bends."""
    p = np.asarray(p, float)
    if closed:
        a, b = p - np.roll(p, 1, 0), np.roll(p, -1, 0) - p
    else:
        a = np.vstack([p[1] - p[0], p[1:] - p[:-1]])
        b = np.vstack([p[1:] - p[:-1], p[-1] - p[-2]])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    na, nb = np.column_stack([-a[:, 1], a[:, 0]]), np.column_stack([-b[:, 1], b[:, 0]])
    m = na + nb
    m /= np.maximum((m * na).sum(1, keepdims=True), .5)
    d = np.asarray(d, float)
    return p + m * (d if d.ndim == 0 else d[:, None])


def inset(p, d):
    """A dense closed anticlockwise loop moved inward by d. Points that fold over in tight corners are dropped."""
    if abs(d) < 1e-9:
        return p
    q = offset(p, d, True)
    e, _, _ = seg_dist(q, p, np.roll(p, -1, 0))
    q = q[e > abs(d) - .00025]
    q = even(q, .002, True)
    return gauss(q, 1.2, True)


def inside(poly, q):
    """Even-odd test of points q in the closed polygon."""
    x, y = q[:, 0], q[:, 1]
    r = np.zeros(len(q), bool)
    a, b = np.asarray(poly), np.roll(poly, -1, 0)
    for (x0, y0), (x1, y1) in zip(a, b):
        if y0 == y1:
            continue
        c = (y0 > y) != (y1 > y)
        r ^= c & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return r


def seg_dist(q, a, b):
    """Distance of points q to the segments a-b: smallest, and index and parameter of the nearest one."""
    best, idx, par = np.full(len(q), 9e9), np.zeros(len(q), int), np.zeros(len(q))
    for i, (p0, p1) in enumerate(zip(a, b)):
        d = p1 - p0
        t = np.clip(((q - p0) @ d) / max(d @ d, 1e-18), 0, 1)
        e = np.linalg.norm(q - p0 - t[:, None] * d, axis=1)
        m = e < best
        best[m], idx[m], par[m] = e[m], i, t[m]
    return best, idx, par


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- the seam to the sides
SEAM_Z = [1.45, 1.60, 1.73, 1.87, 2.00, 2.11, 2.23, 2.36, 2.44, 2.59, 2.667, 2.717, 2.758, 2.789, 2.815, 2.83]
SEAM_Y = [-5.832, -5.820, -5.807, -5.791, -5.775, -5.758, -5.735, -5.706, -5.680, -5.626, -5.586, -5.553, -5.509, -5.465, -5.418, -5.38]
_seam = skin._mono(SEAM_Z, SEAM_Y)
CAP_END = -4.952
BAND = 2.832  # the cap stands on the side panels, which end at 2.83


def seam_y(z):
    return np.where(np.asarray(z) <= 1.45, -5.832, _seam(z))


# ---------------------------------------------------------------- the chart
class Chart:
    """U, V <-> the nose skin. V = z - 0.28 up to Z0 (level sections), then sections fan about the point (QY, Z0)."""
    Z0, QY, STEP, UMAX = 2.42, CAP_END, .004, 1.86

    def __init__(self):
        z = np.linspace(.10, 3.0, 5800)
        y2 = np.linspace(-5.42, -4.4, 2041)[1:]
        p = np.vstack([np.column_stack([skin.nose_line(z), z]), np.column_stack([y2, skin.roof_line(y2)])])
        p = even(p, .0005)
        soft, softer = gauss(p, 30), gauss(p, 110)  # 15 mm, and 55 mm where the cap rolls over
        w = smooth((p[:, 1] - 2.60) / .2)[:, None]
        p = soft * (1 - w) + softer * w
        p = gauss(p, 24)
        self.p = p
        t = np.gradient(p, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        self.n = np.column_stack([-t[:, 1], t[:, 0]])
        i0 = int(np.searchsorted(p[:4000 + 2000, 1], self.Z0))
        i1 = int(np.searchsorted(p[:, 0][i0:], self.QY)) + i0
        self.i0, self.i1 = i0, i1
        self.vq = self.Z0 - .28
        self.vmax = self.vq + (i1 - i0) * .0005
        self.V = np.arange(0, self.vmax + self.STEP, self.STEP)
        self._build()
        self._bvh()

    def _build(self):
        V, p, n = self.V, self.p, self.n
        nv = len(V)
        low = V < self.vq
        ci = np.clip(self.i0 + (V - self.vq) / .0005, 0, len(p) - 1)
        cp = np.column_stack([np.interp(ci, np.arange(len(p)), p[:, k]) for k in (0, 1)])
        O = np.where(low[:, None], np.column_stack([np.full(nv, self.QY), V + .28]), [[self.QY, self.Z0]])
        e = cp - O
        e[low] = (-1, 0)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        # side point of the seam in every section, and how deep it lies under the shifted profile
        zz = np.r_[np.linspace(.28, 2.83, 1200), np.full(600, 2.83)]
        yy = np.r_[seam_y(zz[:1200]), np.linspace(float(seam_y(2.83)), self.QY, 601)[1:]]
        ang = np.arctan2(zz - self.Z0, -(yy - self.QY))
        th = np.arctan2(e[:, 1], -e[:, 0])
        up = zz > self.Z0
        sy = np.where(low, seam_y(V + .28), np.interp(th, ang[up], yy[up]))
        sz = np.where(low, V + .28, np.interp(th, ang[up], zz[up]))
        self.seam = np.column_stack([sy, sz])
        q = p[::10] + [float(skin.bow(HW)), 0]
        deep = np.array([np.hypot(q[:, 0] - a, q[:, 1] - b).min() for a, b in self.seam])
        grow = smooth((V + .28 - 2.30) / .55)
        a = np.minimum(.046 + grow * .26, deep - .004)
        a = np.maximum(a, .03)
        b = .075 + grow * .225
        self.a, self.b = a, b
        # one section: flat of the bow, corner arc, side
        x0 = HW - b
        m, k = 330, 60
        w = np.linspace(0, np.pi / 2, k + 1)[1:]
        X = np.concatenate([np.linspace(0, 1, m)[None] * x0[:, None], x0[:, None] + b[:, None] * np.sin(w)[None]], 1)
        D = np.concatenate([np.zeros((nv, m)), a[:, None] * (1 - np.cos(w))[None]], 1)
        bow = skin.bow(X)
        lo, hi = np.zeros_like(X), np.full_like(X, len(p) - 1.0)
        base = np.arange(len(p))
        for _ in range(34):
            t = (lo + hi) / 2
            gy = np.interp(t, base, p[:, 0]) - np.interp(t, base, n[:, 0]) * D + bow
            gz = np.interp(t, base, p[:, 1]) - np.interp(t, base, n[:, 1]) * D
            f = (gy - O[:, :1]) * e[:, 1:] - (gz - O[:, 1:]) * e[:, :1]
            lo, hi = np.where(f < 0, t, lo), np.where(f < 0, hi, t)
        rho = (gy - O[:, :1]) * e[:, :1] + (gz - O[:, 1:]) * e[:, 1:]
        # the last part of the cap runs into skin.roof_z
        wr = smooth((np.degrees(th) - 48) / 40)
        r0, r1 = np.zeros_like(X), np.full_like(X, 2.0)
        for _ in range(34):
            r = (r0 + r1) / 2
            g = O[:, 1:] + r * e[:, 1:] - skin.roof_z(X, O[:, :1] + r * e[:, :1])
            r0, r1 = np.where(g < 0, r, r0), np.where(g < 0, r1, r)
        rho = np.where(wr[:, None] > 0, rho * (1 - wr[:, None]) + r * wr[:, None], rho)
        # side: straight on toward the hub of the section
        X = np.concatenate([X, np.full((nv, 1), HW)], 1)
        rho = np.concatenate([rho, rho[:, -1:] - .75], 1)
        Y, Z = O[:, :1] + rho * e[:, :1], O[:, 1:] + rho * e[:, 1:]
        U = np.arange(0, self.UMAX, self.STEP)
        P = np.zeros((nv, len(U), 3))
        for j in range(nv):
            c = np.column_stack([X[j], Y[j], Z[j]])
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
            for i in range(3):
                P[j, :, i] = np.interp(U, s, c[:, i])
        self.U, self.P = U, P
        Pm = np.concatenate([P[:, 3:0:-1] * [-1, 1, 1], P], 1)  # mirror so the centre line has an exact normal
        du = np.gradient(Pm, axis=1)[:, 3:]
        dv = np.gradient(P, axis=0)
        N = np.cross(du, dv)
        N /= np.linalg.norm(N, axis=2, keepdims=True)
        self.N = N

    def _bvh(self):
        s = 2
        P = self.P[::s, ::s]
        self.gs, self.gn = s, P.shape[1]
        nv, nu = P.shape[:2]
        i = np.arange(nv * nu).reshape(nv, nu)
        a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
        self.tri = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
        self.pts = P.reshape(-1, 3)
        self.bvh = BVHTree.FromPolygons(self.pts.tolist(), self.tri.tolist())

    def _uv(self, loc, f):
        t = self.tri[f]
        A, B, C = self.pts[t]
        v0, v1, v2 = B - A, C - A, np.array(loc) - A
        d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
        q = d00 * d11 - d01 * d01
        v, w = (d11 * d20 - d01 * d21) / q, (d00 * d21 - d01 * d20) / q
        uv = np.column_stack([t % self.gn, t // self.gn]) * self.gs * self.STEP
        return uv[0] * (1 - v - w) + uv[1] * v + uv[2] * w

    def near(self, p):
        """Points in space (x >= 0) -> U, V of the nearest skin point."""
        out = []
        for q in np.atleast_2d(p):
            loc, _, f, _ = self.bvh.find_nearest(Vector(q))
            out.append(self._uv(loc, f))
        return np.array(out)

    def front(self, xz):
        """Points of the front view (x >= 0, z) -> U, V."""
        out = []
        for x, z in np.atleast_2d(xz):
            loc, _, f, _ = self.bvh.ray_cast(Vector((max(x, 1e-6), -9, z)), Vector((0, 1, 0)))
            out.append(self._uv(loc, f))
        return np.array(out)

    def _get(self, G, uv):
        uv = np.atleast_2d(uv)
        s = np.sign(uv[:, 0]) + (uv[:, 0] == 0)
        u, v = np.clip(np.abs(uv[:, 0]) / self.STEP, 0, len(self.U) - 1.001), np.clip(uv[:, 1] / self.STEP, 0, len(self.V) - 1.001)
        i, j = u.astype(int), v.astype(int)
        a, b = (u - i)[:, None], (v - j)[:, None]
        r = (G[j, i] * (1 - a) + G[j, i + 1] * a) * (1 - b) + (G[j + 1, i] * (1 - a) + G[j + 1, i + 1] * a) * b
        r[:, 0] *= s
        return r

    def pos(self, uv, d=0.0):
        n = self.nor(uv)
        return self._get(self.P, uv) + n * np.broadcast_to(np.asarray(d, float), len(n))[:, None]

    def nor(self, uv):
        n = self._get(self.N, uv)
        return n / np.linalg.norm(n, axis=1, keepdims=True)


C = Chart()
print("chart", len(C.U), "x", len(C.V), "vmax", round(C.vmax, 3), flush=True)


# ---------------------------------------------------------------- mesh output
def corner_normals(co, faces, angle, fixed=None):
    """Area-weighted normals, split where faces turn by more than `angle`. fixed: {vertex: normal} kept as given."""
    fn, fa = [], []
    for f in faces:
        q = co[list(f)]
        m = np.zeros(3)
        for i in range(1, len(f) - 1):
            m += np.cross(q[i] - q[0], q[i + 1] - q[0])
        a = np.linalg.norm(m)
        fn.append(m / a if a > 0 else m)
        fa.append(a)
    fn, fa = np.array(fn), np.array(fa)
    at = [[] for _ in range(len(co))]
    for i, f in enumerate(faces):
        for v in f:
            at[v].append(i)
    c = math.cos(math.radians(angle))
    out = []
    for i, f in enumerate(faces):
        for v in f:
            if fixed is not None and v in fixed and fixed[v] @ fn[i] > .35:
                out.append(fixed[v])
                continue
            k = np.array(at[v])
            k = k[fn[k] @ fn[i] >= c]
            s = (fn[k] * fa[k, None]).sum(0)
            out.append(s / np.linalg.norm(s))
    return np.array(out)


def mirrored(co, faces, uv=None):
    return co * [-1, 1, 1], [tuple(reversed(f)) for f in faces]


def add(name, co, faces, mat, slots=None, angle=38, fixed=None, uv=None, origin=None, normals=None):
    """One mesh object. mat: one material or a list with `slots` giving the index of every face."""
    co = np.asarray(co, float)
    if normals is None:
        normals = corner_normals(co, faces, angle, fixed)
    if origin is not None:
        co = co - np.asarray(origin, float)
    me = bpy.data.meshes.new(name)
    me.from_pydata(co.tolist(), [], [tuple(int(i) for i in f) for f in faces])
    for m in mat if isinstance(mat, (list, tuple)) else [mat]:
        me.materials.append(m)
    if slots is not None:
        me.polygons.foreach_set("material_index", np.asarray(slots, int))
    me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    lay = me.uv_layers.new(name="UVMap")
    if uv is not None:
        idx = np.concatenate([np.asarray(f) for f in faces]).astype(int)
        lay.data.foreach_set("uv", np.asarray(uv, float)[idx].astype(np.float32).ravel())
    me.normals_split_custom_set([tuple(n) for n in normals])
    me.update()
    o = bpy.data.objects.new(name, me)
    if origin is not None:
        o.location = origin
    COL.objects.link(o)
    if uv is None:
        o["_unwrap"] = 1
    return o


class Soup:
    """Collects pieces that become one object."""

    def __init__(self):
        self.co, self.f, self.m, self.k = [], [], [], 0

    def put(self, co, faces, slot=0):
        self.co.append(np.asarray(co, float))
        self.f += [tuple(i + self.k for i in f) for f in faces]
        self.m += [slot] * len(faces)
        self.k += len(co)
        return self

    def mirror(self):
        s = Soup()
        s.co, s.k, s.m = [c * [-1, 1, 1] for c in self.co], self.k, list(self.m)
        s.f = [tuple(reversed(f)) for f in self.f]
        return s

    def both(self):
        m = self.mirror()
        s = Soup()
        s.co, s.f = self.co + m.co, self.f + [tuple(i + self.k for i in f) for f in m.f]
        s.m, s.k = self.m + m.m, 2 * self.k
        return s

    def add(self, name, mat, **kw):
        return add(name, np.vstack(self.co), self.f, mat, slots=self.m if isinstance(mat, (list, tuple)) else None, **kw)


def grid_faces(rows, cols, close_rows=False, close_cols=False, flip=False):
    f = []
    for i in range(rows if close_rows else rows - 1):
        for j in range(cols if close_cols else cols - 1):
            a, b = i * cols + j, i * cols + (j + 1) % cols
            c, d = ((i + 1) % rows) * cols + (j + 1) % cols, ((i + 1) % rows) * cols + j
            f.append((a, d, c, b) if flip else (a, b, c, d))
    return f


def ribbon(path, rows, closed=False, flip=False):
    """Strip that follows a chart path. rows: (sideways offset, height off the skin). Returns co, faces."""
    n = len(path)
    co = np.vstack([C.pos(offset(path, o, closed), d) for o, d in rows])
    return co, grid_faces(len(rows), n, close_cols=closed, flip=flip)


def rbox(size, r=.002, seg=1, face="all"):
    """Rounded box about the origin: co, faces."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
    es = bm.edges[:]
    if face == "top":  # leave the four edges of the back alone
        es = [e for e in es if not all(v.co.z < 0 for v in e.verts)]
    if r > 0:
        bmesh.ops.bevel(bm, geom=es, offset=r, segments=seg, profile=.5, affect="EDGES")
    bm.verts.index_update()
    co, f = np.array([v.co[:] for v in bm.verts]), [tuple(v.index for v in p.verts) for p in bm.faces]
    bm.free()
    return co, f


def place(co, origin, ex, ey, ez):
    """Local x, y, z -> world along the three given directions."""
    return np.asarray(origin) + co[:, :1] * np.asarray(ex) + co[:, 1:2] * np.asarray(ey) + co[:, 2:3] * np.asarray(ez)


def frame(z, x=(1, 0, 0)):
    """Right-handed frame with the given z; x as near as possible to the hint."""
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.asarray(x, float) - (np.asarray(x, float) @ z) * z
    x /= np.linalg.norm(x)
    return x, np.cross(z, x), z


def lathe(prof, n, origin, axis, hint=(1, 0, 0), sx=1.0, sy=1.0, e=1.0):
    """Turned part: prof = (radius, height along the axis) from outside to inside. Radius 0 closes to a point."""
    ex, ey, ez = frame(axis, hint)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    ca, sa = np.sign(ca) * np.abs(ca) ** e, np.sign(sa) * np.abs(sa) ** e
    co, f, last = [], [], None
    for r, h in prof:
        if r == 0:
            co.append(np.array([[0, 0, h]]))
            ring = [sum(map(len, co)) - 1]
        else:
            k = sum(map(len, co))
            co.append(np.column_stack([r * sx * ca, r * sy * sa, np.full(n, h)]))
            ring = list(range(k, k + n))
        if last is not None:
            if len(ring) == 1:
                f += [(last[i], last[(i + 1) % n], ring[0]) for i in range(n)]
            elif len(last) == 1:
                f += [(last[0], ring[(i + 1) % n], ring[i]) for i in range(n)]
            else:
                f += [(last[i], last[(i + 1) % n], ring[(i + 1) % n], ring[i]) for i in range(n)]
        last = ring
    return place(np.vstack(co), origin, ex, ey, ez), f


def tube(path, radii, n=8, cap=True, squash=None, up=(0, -1, 0)):
    """Round (or w x h, with squash = [(w, h), ...]) bar along a 3D path."""
    path = np.asarray(path, float)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) + (np.pi / n if n == 4 else 0)
    co = []
    for i, p in enumerate(path):
        t = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
        ez, ex, ey = (lambda q: (q[2], q[0], q[1]))(frame(t, up))
        c, s = np.cos(a), np.sin(a)
        if squash is not None:
            w, h = squash[i]
            e = .42  # squarish section
            c, s = np.sign(c) * np.abs(c) ** e * h / 2, np.sign(s) * np.abs(s) ** e * w / 2
        else:
            c, s = c * radii[i], s * radii[i]
        co.append(p + c[:, None] * ex + s[:, None] * ey)
    f = grid_faces(len(path), n, close_cols=True)
    if cap:
        f += [tuple(range(n - 1, -1, -1)), tuple(range((len(path) - 1) * n, len(path) * n))]
    return np.vstack(co), f


def web(rows, hole=False, grid=None, dgrid=0.0, clear=.016):
    """Surface over nested chart loops [(loop, height), ...] from the outside in, any point counts.
    hole: leave the inside of the last loop open. grid: spacing of free points at height dgrid."""
    P = np.vstack([r for r, _ in rows])
    D = np.concatenate([np.full(len(r), d) for r, d in rows])
    seg, k = [], 0
    for r, _ in rows:
        seg += [(k + i, k + (i + 1) % len(r)) for i in range(len(r))]
        k += len(r)
    if grid:
        last = rows[-1][0]
        lo, hi = last.min(0), last.max(0)
        g = np.array([(u, v) for u in np.arange(lo[0] + grid / 2, hi[0], grid) for v in np.arange(lo[1] + grid / 2, hi[1], grid)])
        g = g[inside(last, g)]
        g = g[seg_dist(g, last, np.roll(last, -1, 0))[0] > clear]
        P, D = np.vstack([P, g]), np.r_[D, np.full(len(g), dgrid)]
    r = delaunay_2d_cdt([Vector(q) for q in P], seg, [], 0, 1e-7, True)
    V, T = np.array([v[:] for v in r[0]]), np.array([list(t) for t in r[2]])
    d = np.array([D[o[0]] if o else D[int(np.linalg.norm(P - V[i], axis=1).argmin())] for i, o in enumerate(r[3])])
    c = V[T].mean(1)
    m = inside(rows[0][0], c)
    if hole:
        m &= ~inside(rows[-1][0], c)
    T = T[m]
    use = np.unique(T)
    to = np.full(len(V), -1)
    to[use] = np.arange(len(use))
    return C.pos(V[use], d[use]), [tuple(int(i) for i in to[t]) for t in T]


# ---------------------------------------------------------------- panels: triangulated chart regions
ROLL = [(4.2 * MM, 0), (2.4 * MM, -.45 * MM), (1.0 * MM, -1.5 * MM), (.2 * MM, -3.2 * MM), (-.2 * MM, None)]


class Panel:
    """A region of the chart (right half, U >= 0) that is lifted, given depth at its edges and mirrored."""

    def __init__(self):
        self.pts, self.d, self.flat, self.seg, self.outer, self.holes = [], [], [], [], [], []
        self.dark, self.void = [], []
        self.n = 0

    def row(self, uv, d, closed=False, flat=None, dark=False):
        uv = np.array(uv, float)
        uv[:, 0] = np.where(np.abs(uv[:, 0]) < 2e-4, 0, uv[:, 0])
        d = np.broadcast_to(np.asarray(d, float), len(uv))
        i = np.arange(self.n, self.n + len(uv))
        self.pts.append(uv)
        self.d.append(d)
        self.flat.append((d == 0) if flat is None else np.full(len(uv), flat))
        self.dark.append(np.full(len(uv), dark))
        self.seg += [(a, b) for a, b in zip(i[:-1], i[1:])] + ([(i[-1], i[0])] if closed else [])
        self.n += len(uv)
        return i

    def edge(self, path, ret, side=1, closed=False, rows=ROLL):
        """Rolled edge. side: +1 when the panel lies to the left of the path. Returns the outermost loop."""
        for o, d in rows:
            q = offset(path, side * o, closed)
            if not closed:  # ends that sit on the centre line stay there
                for e in (0, -1):
                    if abs(path[e][0]) < 1e-6:
                        q[e, 0] = 0
            self.row(q, -ret if d is None else d, closed, dark=d is None)
        return q

    def build(self, name, spacing, soft=None, mat=None, us=None, vs=None, clear=.011, extra=None, warp=None):
        """warp: (u, stretched u) table. Triangles are chosen in stretched u, so none reaches across a tight bend."""
        P = np.vstack(self.pts)
        D = np.concatenate(self.d)
        F = np.concatenate(self.flat)
        K = np.concatenate(self.dark)
        a, b = P[[s[0] for s in self.seg]], P[[s[1] for s in self.seg]]
        # free points inside
        lo, hi = P.min(0), P.max(0)
        us = np.arange(0, hi[0], spacing) if us is None else us
        vs = np.arange(lo[1], hi[1], spacing) if vs is None else vs
        g = np.array([(u, v) for v in vs for u in us if lo[1] < v < hi[1]])
        if extra is not None:
            g = np.vstack([g, extra])
        g = g[self.keep(g)]
        dist, _, _ = seg_dist(g, a, b)
        g = g[dist > clear]
        for q in self.void:
            g = g[~inside(q, g)]
        n0 = len(P)
        P = np.vstack([P, g])
        D, F, K = np.r_[D, np.zeros(len(g))], np.r_[F, np.ones(len(g), bool)], np.r_[K, np.zeros(len(g), bool)]
        W = P if warp is None else np.column_stack([np.interp(P[:, 0], *warp), P[:, 1]])
        r = delaunay_2d_cdt([Vector(p) for p in W], [tuple(map(int, s)) for s in self.seg], [], 0, 1e-7, True)
        V, T, src = np.array([v[:] for v in r[0]]), [tuple(f) for f in r[2]], r[3]
        if warp is not None:
            V[:, 0] = np.interp(V[:, 0], warp[1], warp[0])
            for i, s in enumerate(src):
                if s:
                    V[i] = P[s[0]]
        d, fl, dk = np.zeros(len(V)), np.zeros(len(V), bool), np.zeros(len(V), bool)
        new = 0
        for i, s in enumerate(src):
            if s:
                d[i], fl[i], dk[i] = D[s[0]], F[s[0]], K[s[0]]
            else:  # two rows crossed: take the nearest given point
                j = int(np.linalg.norm(P - V[i], axis=1).argmin())
                d[i], fl[i], dk[i], new = D[j], False, K[j], new + 1
        T = np.array(T)
        c = V[T].mean(1)
        T = T[self.keep(c)]
        A = V[T]
        area = ((A[:, 1, 0] - A[:, 0, 0]) * (A[:, 2, 1] - A[:, 0, 1]) - (A[:, 1, 1] - A[:, 0, 1]) * (A[:, 2, 0] - A[:, 0, 0])) / 2
        T = T[np.abs(area) > 1e-9]
        used = np.unique(T)
        m = np.full(len(V), -1)
        m[used] = np.arange(len(used))
        V, d, fl, dk, T = V[used], d[used], fl[used], dk[used], m[T]
        s = soft(V) if soft else 0
        co = C.pos(V, d + s)
        nf = C.nor(V) if soft is None else self._soft_normal(V, soft)
        E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        E = E[fl[E].all(1)]
        mid_n, mid_v = nf[E].sum(1), V[E].mean(1)
        mid_n /= np.linalg.norm(mid_n, axis=1, keepdims=True)
        err = np.degrees(np.arccos(np.clip((mid_n * (C.nor(mid_v) if soft is None else self._soft_normal(mid_v, soft))).sum(1), -1, 1)))
        w = err.argmax()
        print(name, f'shading error deg: median {np.median(err):.2f} p95 {np.percentile(err, 95):.2f} max {err[w]:.1f} at', C.pos(mid_v[[w]])[0].round(3).tolist(), 'over 3 deg:', int((err > 3).sum()), 'of', len(err), flush=True)
        if name == 'Nose_Mask':
            q = C.pos(mid_v)
            for lo_, hi_ in ((.70, 1.30), (1.30, 2.40), (2.40, 2.83)):
                m_ = (mid_v[:, 0] > 1.19) & (mid_v[:, 0] < 1.46) & (q[:, 2] > lo_) & (q[:, 2] < hi_)
                j = np.nonzero(m_)[0][err[m_].argmax()]
                print(f'  corner z {lo_}-{hi_} shading error p95 {np.percentile(err[m_], 95):.2f} max {err[j]:.1f} at', q[j].round(3).tolist(), 'over 3 deg:', int((err[m_] > 3).sum()), 'of', int(m_.sum()), flush=True)
        # mirror, weld on the centre line
        k = len(V)
        mid = V[:, 0] < 1e-6
        mi = np.where(mid, np.arange(k), k + np.cumsum(~mid) - 1)
        co2 = np.vstack([co, co[~mid] * [-1, 1, 1]])
        co2[:k][mid, 0] = 0
        uv = np.vstack([V, V[~mid] * [-1, 1]])
        T2 = [tuple(t) for t in T] + [tuple(mi[t][::-1]) for t in T]
        fixed = {int(i): nf[i] for i in np.nonzero(fl)[0]}
        fixed.update({int(mi[i]): nf[i] * [-1, 1, 1] for i in np.nonzero(fl & ~mid)[0]})
        dk = np.r_[dk, dk[~mid]]
        slots = [int(dk[list(t)].any()) for t in T2]
        print(name, "tris", len(T2), "crossings", new, "free points", len(g), "rows", n0, flush=True)
        return add(name, co2, T2, mat or PAINT, slots=slots, angle=30, fixed=fixed, uv=(uv + [2, 0]) / 4)

    def keep(self, q):
        r = inside(self.outer, q)
        for h in self.holes:
            r &= ~inside(h, q)
        return r

    @staticmethod
    def _soft_normal(V, soft):
        e = .0012
        q = []
        for du, dv in ((e, 0), (-e, 0), (0, e), (0, -e)):
            w = V + [du, dv]
            q.append(C.pos(w, soft(w)))
        n = np.cross(q[0] - q[1], q[2] - q[3])
        return n / np.linalg.norm(n, axis=1, keepdims=True)


def front_path(xz, sigma=.012, step=.002, closed=False):
    """Traced front-view points (x, z) -> dense smooth chart path. A path that starts or ends at x = 0 crosses it square."""
    return chart_path(C.front(xz), sigma, step, closed, xz[0][0] == 0, xz[-1][0] == 0)


def chart_path(uv, sigma=.012, step=.002, closed=False, m0=False, m1=False):
    p = even(uv, step, closed)
    n = len(p)
    a = p[1:201][::-1] * [-1, 1] if m0 else p[:0]
    b = p[-201:-1][::-1] * [-1, 1] if m1 else p[:0]
    q = gauss(np.vstack([a, p, b]), sigma / step, closed)[len(a):len(a) + n]
    if m0:
        q[0, 0] = 0
    if m1:
        q[-1, 0] = 0
    return q


# ---------------------------------------------------------------- traced outlines (front view x, z)
# outer edge of the black windshield rubber, bottom centre to top centre
RUB = np.vstack([
    C.front([(0, 1.277), (.25, 1.279), (.5, 1.284), (.735, 1.290), (1.0, 1.304), (1.10, 1.312), (1.165, 1.3215), (1.205, 1.333), (1.235, 1.349), (1.257, 1.369), (1.274, 1.400), (1.286, 1.447)]),
    C.near([(HW, -5.893, 1.53), (HW, -5.880, 1.60), (HW, -5.861, 1.73), (HW, -5.846, 1.85), (HW, -5.833, 1.96), (HW, -5.814, 2.08), (HW, -5.793, 2.22), (HW, -5.768, 2.35), (1.297, -5.748, 2.45), (1.290, -5.738, 2.53), (1.279, -5.727, 2.59)]),
    C.near([(x, float(skin.front_y(x, z)), z) for x, z in [(1.262, 2.638), (1.242, 2.675), (1.214, 2.705), (1.175, 2.732), (1.122, 2.752), (1.04, 2.766), (.88, 2.775), (.68, 2.783), (.4, 2.789), (0, 2.792)]])])
RUB[0, 0] = RUB[-1, 0] = 0
RUB = chart_path(RUB, .016, .002, m0=True, m1=True)
OPEN = offset(RUB, 9 * MM)  # the hole in the mask, hidden under the rubber
OPEN[[0, -1], 0] = 0

LAMP = front_path([(1.281, 1.012), (1.276, 1.034), (1.262, 1.046), (1.240, 1.049), (1.200, 1.038), (1.160, 1.028), (1.085, 1.007), (1.000, .977), (.920, .945), (.870, .918), (.832, .880), (.807, .840), (.792, .806), (.792, .787), (.805, .777), (.830, .775), (.900, .776), (.990, .781), (1.080, .790), (1.145, .804), (1.205, .828), (1.243, .862), (1.266, .918), (1.278, .975)], .009, closed=True)
print("lamp loop runs", "left" if np.sum(LAMP[:, 0] * np.roll(LAMP[:, 1], -1) - np.roll(LAMP[:, 0], -1) * LAMP[:, 1]) > 0 else "right")

# lower edge of the mask above the bumper
ZB = skin._mono([0, .285, .74, .92, 1.17, 1.298], [.608, .613, .628, .642, .660, .667])
HOODTOP, SHOULDER = 1.2535, None
HOOD = rounded([(0, 1.2535), (.384, 1.2535), (.479, 1.0765), (.556, 1.0765), (.685, 1.0885), (.785, 1.1020), (.8715, 1.1135), (.808, .980), (.762, .880), (.7255, .787), (.693, .680), (.672, .610)], [.020, .026, .3, .3, .3, .024, .5, .5, .5, .5], 8)
HOOD = C.front(HOOD)
HOOD[0, 0] = 0
HOOD = chart_path(HOOD, .003, .002, m0=True)
z_end = float(ZB(C.pos(HOOD[-1:])[0, 0]))
HOOD = HOOD[HOOD[:, 1] > z_end - .28 + .001]
GAP = 2.5 * MM

# the crease from the windshield corner to the hood shoulder, then over the hood
BROW_OUT = front_path([(.868, 1.1185), (.92, 1.1265), (.99, 1.1415), (1.06, 1.1555), (1.13, 1.1725), (1.172, 1.186), (1.197, 1.206), (1.216, 1.235), (1.232, 1.270), (1.243, 1.300)], .010)
BROW_IN = front_path([(0, 1.0595), (.2, 1.0605), (.35, 1.066), (.455, 1.0765)], .010)
i0 = int(np.argmin(np.linalg.norm(HOOD - C.front([(.486, 1.084)])[0], axis=1)))
i1 = int(np.argmin(np.linalg.norm(HOOD - C.front([(.846, 1.106)])[0], axis=1)))
BROW = even(np.vstack([BROW_IN, HOOD[i0:i1], BROW_OUT]), .012)
BROW_S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(BROW, axis=0), axis=1))]
TRAP = pick(HOOD[:i0 + 1], 6, .03)
TRAP_S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(TRAP, axis=0), axis=1))]


def soft(uv):
    """Broad shaping: the shelf above the crease, and the soft dish around the top of the hood panel."""
    uv = np.asarray(uv, float) * [1, 1]
    q = np.column_stack([np.abs(uv[:, 0]), uv[:, 1]])
    out = np.zeros(len(q))
    m = (q[:, 1] < 1.06) & (q[:, 1] > .74)
    if not m.any():
        return out
    p = q[m]
    e, i, t = seg_dist(p, BROW[:-1], BROW[1:])
    d = BROW[i + 1] - BROW[i]
    side = d[:, 0] * (p[:, 1] - BROW[i, 1]) - d[:, 1] * (p[:, 0] - BROW[i, 0])
    s = np.where(side > 0, e, -e)
    along = BROW_S[i] + t * (BROW_S[i + 1] - BROW_S[i])
    hi = 6.0 * MM * (1 - smooth((along - (BROW_S[-1] - .075)) / .07))
    on_hood = 1 - smooth((along - .42) / .06)
    half = 2.6 * MM + 5 * MM * on_hood  # crisp on the mask, softer on the hood
    up = smooth((s + half) / (2 * half)) * (1 - smooth((s - .01) / .19))
    h = hi * up
    e, i, t = seg_dist(p, TRAP[:-1], TRAP[1:])
    d = TRAP[i + 1] - TRAP[i]
    side = d[:, 0] * (p[:, 1] - TRAP[i, 1]) - d[:, 1] * (p[:, 0] - TRAP[i, 0])
    along = TRAP_S[i] + t * (TRAP_S[i + 1] - TRAP_S[i])
    f = along / TRAP_S[-1]
    w = np.where(f < .62, .014, .014 + .018 * smooth((f - .62) / .12))
    amp = 4.0 * MM * (1 - smooth((f - .80) / .2))
    h -= np.where(side > 0, amp * (1 - smooth(e / w)), 0)
    out[m] = h
    return out


# ---------------------------------------------------------------- recess helpers
def wedge(panel, top, deep, low):
    """A notch with two flat faces: from the crisp edge `top` in to the line `deep`, then a floor that comes back out
    at `low`. Chart paths with the same number of points; deep is (path, depths)."""
    dp, dd = deep
    dd = np.asarray(dd)
    on = dd > 1e-6
    panel.row(offset(top, 1.5 * MM), 0)
    panel.row(top, -.6 * MM * on)
    panel.row(dp, -dd)
    panel.row(dp * .30 + low * .70, -dd * .27)
    panel.row(low, 0)
    panel.row(low * 1.10 - dp * .10, 0)
    panel.void.append(np.vstack([top, low[::-1]]))


# ================================================================ 1. the mask
def lift(p3):
    return C.near(p3)


import os  # noqa: E402
WARP = float(os.environ.get('BUS_WARP', 5))  # how much closer the nose corner's columns count when triangles are chosen
us = np.r_[np.arange(0, 1.14, .095), np.arange(1.165, 1.40, .013), np.arange(1.42, 1.9, .05)]
mask = Panel()
# --- outer loop, one closed run from the hood gap at the bumper round the body to the hood gap at the top centre
xs = np.linspace(C.pos(HOOD[-1:])[0, 0] + .004, 1.285, 60)
bottom = C.near([(x, float(skin.front_y(min(x, 1.25), .64)), float(ZB(x))) for x in xs])
bottom = np.array([C.front([(x, float(ZB(x)))])[0] for x in xs])
STRIP_Y = -5.886
strip_top = C.near([(1.2975, STRIP_Y, .667)])[0]
strip_bot = C.near([(1.2975, STRIP_Y, .287)])[0]
seam_z = np.r_[.287, np.linspace(.6, 1.4, 7), np.linspace(1.45, 2.825, 70)]
seam = C.near([(HW, float(seam_y(z)), z) for z in seam_z])
back = C.near([(HW, y, BAND) for y in np.linspace(float(seam_y(2.83)) + .02, CAP_END - .03, 8)])
vend = C.vmax - .0005
u_end = C.near([(HW, CAP_END, BAND)])[0][0]
rear = np.column_stack([np.linspace(u_end, 0, 40), np.full(40, vend)])
g_out = offset(HOOD, GAP)  # mask side of the hood gap (left of the path, which runs from the centre down)
g_out[0, 0] = 0
body = rounded(np.vstack([bottom, strip_top, strip_bot, seam[0]]), [0] * 59 + [.006, .004], 4)
side = chart_path(np.vstack([seam[1:], back]), .010, .004)
corner_uv = np.array([u_end, vend])
run1 = np.vstack([pick(g_out, 9, .05)[::-1]])  # from the bumper up to the centre
FINE = float(os.environ.get('BUS_FINE', .03))
run2 = np.vstack([pick(body, 5, .06), pick(side, 4, FINE), rounded([side[-1], corner_uv, rear[4]], [.006], 4)[1:-1], pick(rear[3:], 4, .075)])
# hood gap edge: panel is to its left when it runs up; the outer run also has the panel to its left
gap_edge = np.vstack([pick(g_out, 9, .05)[::-1]])


def join_edges(p, a_path, b_path, ret, rows=ROLL):
    """Two rolled runs that meet in one corner (hood gap down to the bumper edge, then on round the body)."""
    whole = np.vstack([a_path, b_path])
    return p.edge(whole, ret, 1, False, rows)


gap_down = pick(g_out, 9, .05)            # centre -> bumper; the mask lies on its left (outside the hood)
loop_out = join_edges(mask, gap_down, run2, .021)
# the edge of the opening: closer points where it runs up the corner
op = np.vstack([[q for q in pick(OPEN, 9, .09) if q[0] < 1.18], [q for q in pick(OPEN, 9, FINE) if q[0] >= 1.18]])
op = op[np.argsort([np.linalg.norm(OPEN - q, axis=1).argmin() for q in op])]
loop_open = mask.edge(op, .024, side=-1, rows=[(0, 0), (-.3 * MM, None)])   # the panel lies outside the opening
mask.outer = np.vstack([loop_out, [[-.2, loop_out[-1][1]]], [[-.2, loop_out[0][1]]]])
mask.holes.append(np.vstack([loop_open, [[-.2, loop_open[-1][1]]], [[-.2, loop_open[0][1]]]]))
lp = pick(LAMP, 6.5, .04, closed=True)
loop_lamp = mask.edge(lp, .026, side=-1, closed=True)
mask.holes.append(loop_lamp)

# crease rows
brow = pick(BROW_OUT[5:-8], 6, .035)
for o in (-7, -2.6, 0, 2.6, 7):
    mask.row(offset(brow, o * MM), 0)
# dish round the hood top
dish = pick(HOOD[:i0 - 25], 8, .04)
f = np.linspace(0, 1, len(dish))
arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dish, axis=0), axis=1))] / TRAP_S[-1]
for k in (.5, 1):
    w = np.where(arc < .62, .0115, .0115 + .0195 * smooth((arc - .62) / .12))
    q = offset(dish, GAP + 4.4 * MM + (w - GAP - 4.4 * MM) * k)
    q[0, 0] = 0
    mask.row(q, 0)

# blade recess over the lamp
bt = np.array([(1.170, 1.150), (1.165, 1.1492), (1.12, 1.1405), (1.07, 1.130), (1.01, 1.116), (.962, 1.1035), (.944, 1.0935), (.930, 1.074), (.912, 1.048), (.895, 1.022), (.880, 1.000)])
bd = np.array([(1.162, 1.128), (1.158, 1.126), (1.115, 1.1125), (1.066, 1.099), (1.008, 1.084), (.962, 1.0725), (.942, 1.0655), (.924, 1.053), (.905, 1.034), (.889, 1.013), (.8785, .998)])
bl = np.array([(1.156, 1.106), (1.150, 1.100), (1.112, 1.082), (1.062, 1.066), (1.004, 1.049), (.960, 1.034), (.940, 1.0255), (.920, 1.016), (.900, 1.006), (.885, .9995), (.877, .996)])
depth = np.array([0, 12, 15, 18, 20.5, 22, 20.5, 15.5, 10, 5, 0]) * MM
wedge(mask, C.front(bt)[::-1], (C.front(bd)[::-1], depth[::-1]), C.front(bl)[::-1])


def pocket(panel, centre, half, r, tilt, depth_fn, n=4):
    """Rounded recess with a floor. Returns nothing; the floor depth comes from depth_fn(local x, y)."""
    a, b = half
    q = []
    for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for k in range(n + 1):
            w = math.radians(a0 + 90 * k / n)
            q.append((sx * (a - r) + r * math.cos(w), sy * (b - r) + r * math.sin(w)))
    q = np.array(q)
    c, s = math.cos(tilt), math.sin(tilt)
    R = np.array([[c, s], [-s, c]])
    rows = [(0, 0), (-2.2, -.7), (-3.6, -3.4)]
    for o, d in rows:
        w = offset(q, -o * MM, True)
        panel.row(centre + w @ R, d * MM, True)
    w = offset(q, 4.0 * MM, True)
    panel.row(centre + w @ R, [-depth_fn(*p) for p in w], True)
    panel.void.append(centre + w @ R)
    return centre + w @ R


def on_skin(x, z):
    return C.near([(x, float(skin.front_y(x, z)), z)])[0]


MARKS = []
for x, z in ((0, 2.8305), (.156, 2.8305), (1.087, 2.8035)):
    c0 = on_skin(x, z)
    a, b = on_skin(max(x - .03, 0), z if x < 1 else z + .0035), on_skin(x + .03, z if x < 1 else z - .0045)
    t = math.atan2(b[1] - a[1], b[0] - a[0])
    MARKS.append((c0, t))


def mark_floor(x, y):
    return (7 + 9 * np.clip((.030 - y) / .06, 0, 1)) * MM


half_mark = (.0615, .0335)
for c0, t in MARKS:
    if c0[0] < .01:  # the middle lamp crosses the centre line: only its right half
        q = rounded([(0, .0335), (.0615, .0335), (.0615, -.0335), (0, -.0335)], [.007, .007], 4)[::-1]
        for o, d in [(0, 0), (2.2, -.7), (3.6, -3.4)]:
            w = offset(q, o * MM)
            w[[0, -1], 0] = 0
            mask.row(c0 * [0, 1] + w, d * MM)
        w = offset(q, 4.0 * MM)
        w[[0, -1], 0] = 0
        mask.row(c0 * [0, 1] + w, [-mark_floor(*p) for p in w])
        mask.void.append(c0 * [0, 1] + w)
    else:
        pocket(mask, c0, half_mark, .007, t, mark_floor)
# long slots
sl = [on_skin(x, z) for x, z in ((.333, 2.8325), (.62, 2.8285), (.935, 2.8165))]
sl_mid = chart_path(np.array(sl), .05, .004)
SLOT = pick(sl_mid, 2, .075)
hb = .0245


def slot_loop(o):
    a, b = offset(SLOT, hb - o), offset(SLOT, -(hb - o))
    d0, d1 = SLOT[0] - SLOT[1], SLOT[-1] - SLOT[-2]
    d0, d1 = d0 / np.linalg.norm(d0), d1 / np.linalg.norm(d1)
    a[0], b[0], a[-1], b[-1] = a[0] - d0 * o, b[0] - d0 * o, a[-1] - d1 * o, b[-1] - d1 * o
    lp = np.vstack([b, a[::-1]])
    n = len(b)
    r = .008
    out = [*rounded([lp[-1], lp[0], lp[1]], [r], 3)[1:-1], *lp[1:n - 1], *rounded([lp[n - 2], lp[n - 1], lp[n]], [r], 3)[1:-1], *rounded([lp[n - 1], lp[n], lp[n + 1]], [r], 3)[1:-1], *lp[n + 1:-1], *rounded([lp[-2], lp[-1], lp[0]], [r], 3)[1:-1]]
    return np.array(out)


for o, d in [(0, 0), (2.2, -.7), (3.6, -3.4), (4.0, -24)]:
    mask.row(slot_loop(o * MM), d * MM, True, dark=d < -20)
mask.void.append(slot_loop(4 * MM))

vs = np.r_[np.arange(.02, 2.0, .09), np.arange(2.03, 2.34, .045), np.arange(2.36, 2.80, .034), np.arange(2.84, C.vmax, .06)]
uu = np.linspace(-.3, 2.2, 2501)
stretch = 1 + WARP * smooth((uu - 1.165) / .05) * (1 - smooth((uu - 1.40) / .05))
mask.build("Nose_Mask", .09, soft, [PAINT, BLACK], us, vs, warp=(uu, np.r_[0, np.cumsum((stretch[1:] + stretch[:-1]) / 2 * np.diff(uu))] + uu[0]))

# ================================================================ 2. the hood panel
hood = Panel()
g_in = offset(HOOD, -GAP)
g_in[0, 0] = 0
hb_x = np.linspace(0, C.pos(g_in[-1:])[0, 0] - .003, 30)
hbot = C.front([(x, float(ZB(x))) for x in hb_x])
hbot[0, 0] = 0
run = np.vstack([pick(hbot, 4, .08), pick(g_in, 9, .05)[::-1]])
BIG = [(7 * MM, 0), (4.4 * MM, -.6 * MM), (2.2 * MM, -2.0 * MM), (.6 * MM, -4.4 * MM), (-.2 * MM, None)]
lo = hood.edge(run, .021, 1, False, BIG)
hood.outer = np.vstack([lo, [[-.2, lo[-1][1]]], [[-.2, lo[0][1]]]])
bi = pick(BROW_IN[:-6], 6, .06)
for o in (-13, -4, 4, 13):
    q = offset(bi, o * MM)
    q[0, 0] = 0
    hood.row(q, 0)
# the long smile-shaped groove
xt = np.array([0, .09, .18, .28, .37, .45, .52, .58, .622, .640])
zt = np.array([.7645, .7650, .7665, .7735, .7825, .7915, .8010, .8105, .8175, .8200])
zd = np.array([.7500, .7505, .7520, .7570, .7640, .7730, .7835, .7970, .8110, .8190])
xl = np.array([0, .09, .18, .28, .37, .45, .52, .575, .606, .624])
zl = np.array([.7310, .7312, .7325, .7360, .7410, .7480, .7565, .7690, .7870, .8060])
dp = np.array([15, 15, 15, 15, 14.5, 14, 13, 10, 4, 0]) * MM
t_ = C.front(np.column_stack([xt, zt]))[::-1]
d_ = C.front(np.column_stack([xt * .998, zd]))[::-1]
l_ = C.front(np.column_stack([xl, zl]))[::-1]
for q in (t_, d_, l_):
    q[-1, 0] = 0
wedge(hood, t_, (d_, dp[::-1]), l_)
hood.build("Nose_Hood", .09, lambda q: soft(q) + 1.6 * MM, [PAINT, BLACK], np.arange(0, .95, .095), np.arange(.33, 1.0, .08))

# dark backing in the gap round the hood, and behind the joint to the bumper
s = Soup()
s.put(*ribbon(pick(HOOD, 9, .06), [(16 * MM, -17 * MM), (-16 * MM, -17 * MM)], flip=True))
xs = np.linspace(0, 1.27, 26)
top = np.array([C.front([(x, float(ZB(x)) + .02)])[0] for x in xs])
co = np.vstack([C.pos(top, -.016), C.pos(top - [0, .10], -.016)])
s.put(co, grid_faces(2, 26, flip=True))
s.both().add("Nose_GapBacking", BLACK)

# ================================================================ 3. windshield rubber, glass, rail, post
pr = pick(RUB, 6, .10)
rub_rows = [(-1.0, -.6), (.4, 3.6), (4.5, 7.0), (16, 8.4), (17.4, 6.0), (19.4, 6.0), (20.8, 8.2), (31, 6.4), (37.5, -4.6)]
co, f = ribbon(pr, [(a * MM, b * MM) for a, b in rub_rows], flip=True)
co[np.arange(len(co)) % len(pr) == 0, 0] = 0
co[np.arange(len(co)) % len(pr) == len(pr) - 1, 0] = 0
s = Soup().put(co, f)
s.both().add("Windshield_Rubber", RUBBER, angle=60)

RAIL_Z = 2.384
GLASS = offset(RUB, 26 * MM)
GLASS[[0, -1], 0] = 0
FRONT_D, BACK_D = -5 * MM, -11.5 * MM


def slab(name, loop, mat, band, sp=.10, mirror=False, weld=False):
    """Glass pane: front, back and ground edge, with the printed black band as a second material.
    loop: closed chart polygon, anticlockwise. band: inner edge of the print, a chart path across the pane."""
    lo, hi = loop.min(0), loop.max(0)
    us_ = np.r_[np.arange(.05, 1.14, sp), np.arange(1.17, 1.38, .022)]
    g = np.array([(u, v) for v in np.arange(lo[1] + sp * .6, hi[1], sp) for u in us_ if lo[0] < u < hi[0]])
    g = g[inside(loop, g)]
    n, nb = len(loop), len(band)
    a, b = np.vstack([loop, band[:-1]]), np.vstack([np.roll(loop, -1, 0), band[1:]])
    g = g[seg_dist(g, a, b)[0] > .018]
    P = np.vstack([loop, band, g])
    seg = [(i, (i + 1) % n) for i in range(n)] + [(n + i, n + i + 1) for i in range(nb - 1)]
    r = delaunay_2d_cdt([Vector(p) for p in P], seg, [], 1, 1e-7, True)
    V, T = np.array([v[:] for v in r[0]]), [tuple(t) for t in r[2]]
    src = {o[0]: i for i, o in enumerate(r[3]) if o}
    ring = [src[i] for i in range(n)]
    k = len(V)
    f0, b0 = C.pos(V, FRONT_D), C.pos(V, BACK_D)
    nn = C.nor(V)
    c = V[[list(t) for t in T]].mean(1)
    clear = inside(np.vstack([band, [[band[-1][0], band[-1][1]]]]) if weld is None else CLEAR[weld], c)
    slot = [int(not q) for q in clear]
    edge = [(i, (i + 1) % n) for i in range(n) if not (weld and loop[i][0] < 1e-6 and loop[(i + 1) % n][0] < 1e-6)]
    co = np.vstack([f0, b0, f0[ring], b0[ring]])
    F = T + [tuple(i + k for i in reversed(t)) for t in T] + [(2 * k + i, 2 * k + n + i, 2 * k + n + j, 2 * k + j) for i, j in edge]
    slot = slot + slot + [1] * len(edge)
    fixed = {i: nn[i] for i in range(k)}
    fixed.update({k + i: -nn[i] for i in range(k)})
    uv = np.vstack([V + [.02, 0], V + [1.42, 0], V[ring] + [.02, 0], V[ring] + [1.42, 0]]) / 3.0
    if weld:
        m = len(co)
        on = np.array([abs(p[0]) < 1e-5 for p in co])
        to = np.where(on, np.arange(m), m + np.cumsum(~on) - 1)
        co[on, 0] = 0
        F = F + [tuple(int(to[i]) for i in reversed(f)) for f in F]
        slot = slot * 2
        fixed.update({int(to[i]): v * [-1, 1, 1] for i, v in list(fixed.items()) if not on[i]})
        co = np.vstack([co, co[~on] * [-1, 1, 1]])
        uv = uv * .5 + [.5, 0]
        uv = np.vstack([uv, [1, 0] - uv[~on] * [1, -1]])
    if mirror:
        co, F = mirrored(co, F)
        fixed = {i: v * [-1, 1, 1] for i, v in fixed.items()}
    return add(name, co, F, [mat, FRIT], slots=slot, fixed=fixed, uv=uv)


FRIT = mats.get("VehicleLiveryDark | glass print", base=(.008, .008, .009), rough=.08)      # the game draws a livery slot lacquered, in our own colour, and it never fades
BAND_IN = offset(RUB, 46 * MM)
BAND_IN[[0, -1], 0] = 0
CLEAR = {}
vr = RAIL_Z - .28
gl = pick(GLASS, 7, .11)
low = gl[gl[:, 1] < vr - .012]
high = gl[gl[:, 1] > vr + .012]
cut = lambda v: np.interp(v, GLASS[:, 1], GLASS[:, 0])  # noqa: E731  (V rises all along this path)
e0 = np.array([cut(vr - .004), vr - .004])
e1 = np.array([cut(vr + .004), vr + .004])
rail_us = np.arange(.12, 1.15, .11)
low[0, 0] = .003
pane = np.vstack([low, e0, [[u, vr - .004] for u in rail_us[::-1]], [.003, vr - .004]])
bi_low = pick(BAND_IN[BAND_IN[:, 1] < vr - .008], 10, .12)
bi_low[0, 0] = .003
bi_low = np.vstack([bi_low, [np.interp(vr - .004, BAND_IN[:, 1], BAND_IN[:, 0]), vr - .004]])
CLEAR[False] = np.vstack([bi_low, [0, vr - .004], [0, bi_low[0][1]]])
slab("Windshield_L", pane, mats.get("VehicleWindshield"), bi_low)
slab("Windshield_R", pane, mats.get("VehicleWindshield"), bi_low, mirror=True)
pane = np.vstack([[[0, vr + .004]], [[u, vr + .004] for u in rail_us], e1, high])
bi_up = pick(BAND_IN[BAND_IN[:, 1] > vr + .008], 10, .12)
bi_up[-1, 0] = 0
bi_up = np.vstack([[np.interp(vr + .004, BAND_IN[:, 1], BAND_IN[:, 0]), vr + .004], bi_up])
CLEAR[True] = np.vstack([[-.1, vr + .004], bi_up, [-.1, bi_up[-1][1]]])
slab("DestSign_Glass", pane, mats.get("VehicleGlassTint | sign glass", base=(.045, .05, .056)), bi_up, weld=True)

# rail between the windshield and the sign glass: rides over the rubber at both ends
ru = np.r_[np.arange(0, 1.13, .14), np.arange(1.16, 1.29, .022)]
u_rub = float(np.interp(vr, RUB[:, 1], RUB[:, 0]))
ru = np.r_[ru[ru < u_rub - .05], np.linspace(u_rub - .045, u_rub - .006, 4)]
lift_ = np.where(ru > u_rub - .042, 6.5 * MM, 0) + 0
rp = np.column_stack([ru, np.full(len(ru), vr)])
prof = [(-19, -6), (-18.6, 5), (-14.5, 9), (-5, 11), (5, 11), (14.5, 9), (18.6, 5), (19, -6)]
co = []
for o, d in prof:
    w = rp + [0, o * MM]
    co.append(C.pos(w, d * MM + lift_ * (d > 0)))
co = np.vstack(co)
n = len(ru)
f = grid_faces(len(prof), n)
end = [i * n + n - 1 for i in range(len(prof))]
f.append(tuple(end))
co[np.arange(len(co)) % n == 0, 0] = 0
Soup().put(co, f).both().add("Windshield_Rail", BLACK, angle=48)

# centre joint
vb = float(offset(RUB, .034)[0, 1])
pv = np.linspace(vb - .004, vr - .012, 9)
prof = [(-15.5, -6), (-15, 1.5), (-12.5, 3.6), (-3.2, 4.4), (-1.6, 2.6), (1.6, 2.6), (3.2, 4.4), (12.5, 3.6), (15, 1.5), (15.5, -6)]
co = np.vstack([C.pos(np.column_stack([np.full(9, u * MM), pv]), d * MM) for u, d in prof])
s = Soup().put(co, grid_faces(len(prof), 9, flip=True))
back_ = np.vstack([C.pos(np.column_stack([np.full(9, u * MM), pv]), -13 * MM) for u in (15.5, -15.5)])
s.put(back_, grid_faces(2, 9, flip=True))
s.add("Windshield_Post", RUBBER, angle=50)

# ================================================================ 4. destination sign: board in a black housing
bx, bz0, bz1 = .905, 2.418, 2.728


def board_y(z, dy=0.0):
    return -5.735 + (z - 2.728) * .40 + dy


def quad_sheet(x0, x1, z0, z1, dy, uv=True):
    return np.array([(x, board_y(z, dy), z) for z in (z0, z1) for x in (x0, x1)])


board = add("DestSign_Board", quad_sheet(-.875, .875, 2.475, 2.716, .004), [(0, 1, 3, 2)], mats.get("VehicleInterior | front sign board", base=(.012, .013, .014), rough=.55), uv=[(0, 0), (1, 0), (0, 1), (1, 1)])
s = Soup()
# frame round the board
o_ = [(-bx, bz0), (bx, bz0), (bx, bz1), (-bx, bz1)]
i_ = [(-.875, 2.475), (.875, 2.475), (.875, 2.716), (-.875, 2.716)]
co = np.array([(x, board_y(z, -.010), z) for x, z in o_] + [(x, board_y(z, -.010), z) for x, z in i_] + [(x, board_y(z, .0055), z) for x, z in i_])
f = [(k, (k + 1) % 4, 4 + (k + 1) % 4, 4 + k) for k in range(4)] + [(4 + k, 4 + (k + 1) % 4, 8 + (k + 1) % 4, 8 + k) for k in range(4)]
s.put(co, f)
# shroud from the glass border to the frame
hs = np.vstack([[[0, vr + .010]], [[u, vr + .010] for u in rail_us], [[cut(vr + .010) - .012, vr + .010]], offset(high, .010)])
hs = pick(even(hs, .004), 12, .16)
hs[[0, -1], 0] = 0
A = C.pos(hs, -.0135)
ang = np.linspace(0, 1, len(hs))
half_o = even(np.array([(0, bz0), (bx, bz0), (bx, bz1), (0, bz1)]), .001)
# match the points by direction from the middle of the sign
ca = np.arctan2(A[:, 2] - 2.57, A[:, 0] / 3)
cb = np.arctan2(half_o[:, 1] - 2.57, half_o[:, 0] / 3)
B = np.array([half_o[int(np.abs(cb - a).argmin())] for a in ca])
B[0], B[-1] = (0, bz0), (0, bz1)
Bc = np.array([(x, board_y(z, -.010), z) for x, z in B])
sh = Soup().put(np.vstack([A, Bc]), [q for q in grid_faces(2, len(hs), flip=False)])
sh = sh.both()
s.put(np.vstack(sh.co), sh.f)
s.add("DestSign_Housing", mats.get("VehicleInterior | front sign housing", base=(.010, .010, .011), rough=.75), angle=30)

# ================================================================ 5. marker lamps and slot fins
LENS_A, IND = mats.get("VehicleIndicatorLens"), mats.get("VehicleIndicator")
lens, base = Soup(), Soup()


def marker(c0, t, sgn):
    p = C.pos(c0[None])[0]
    n = C.nor(c0[None])[0]
    e = C.pos(c0[None] + [[math.cos(t) * .01, math.sin(t) * .01]])[0] - C.pos(c0[None] - [[math.cos(t) * .01, math.sin(t) * .01]])[0]
    n = n + np.array([0, -.30, 0])
    ex, ey, ez = frame(n, e)
    M = np.array([sgn, 1, 1])
    for sz, z, r, sg, tgt in ((np.array([.106, .050, .022]), -.001, .004, 2, lens), (np.array([.098, .042, .010]), -.0045, .002, 1, base), (np.array([.050, .013, .006]), .0045, .002, 1, base)):
        co, f = rbox(sz, r, sg, "top")
        w = place(co + [0, 0, z], p, ex, ey, ez) * M
        tgt.put(w, f if sgn > 0 else [tuple(reversed(q)) for q in f])
    # black foot
    co, f = rbox(np.array([.110, .054, .010]), .002, 1, "top")
    w = place(co + [0, 0, -.0155], p, ex, ey, ez) * M
    base.put(w, f if sgn > 0 else [tuple(reversed(q)) for q in f], 1)


for c0, t in MARKS:
    marker(c0, t, 1)
    if c0[0] > .01:
        marker(c0, t, -1)
# side marker under each lamp, and the upright reflector on the edge of the mask
FLAT_A = mats.get("VehicleIndicator | reflector", base=(.78, .13, .006), rough=.34)
refl = Soup()
for x, z, w, h, hint in ((1.172, .716, .106, .041, None),):
    uv0 = C.front([(x, z)])
    p, n = C.pos(uv0)[0], C.nor(uv0)[0]
    ex, ey, ez = frame(n, (1, 0, 0))
    co, f = rbox(np.array([w, h, .010]), .0022, 1, "top")
    refl.put(place(co + [0, 0, .0012], p, ex, ey, ez), f)
co, f = rbox(np.array([.033, .112, .008]), .0018, 1, "top")
refl.put(place(co + [0, 0, .001], (HW, -5.8535, .738), (0, 1, 0), (0, 0, 1), (1, 0, 0)), f)
lens.add("Nose_MarkerLens", LENS_A, angle=40)
base.add("Nose_MarkerLamps", [IND, BLACK], angle=40)
refl.both().add("Nose_SideMarkers", FLAT_A, angle=40)
# fins inside the slots
s = Soup()
fp = pick(sl_mid[2:-2], 2, .10)
co = np.vstack([C.pos(fp + [0, o * MM], d * MM) for o, d in ((-6, -20), (1.0, -7.5), (2.2, -6.4), (4.4, -6.6), (5.2, -8), (0, -21))])
s.put(co, grid_faces(6, len(fp)))
s.both().add("Nose_SlotFins", BLACK, angle=40)

# ================================================================ 6. headlamps
LENS, BEAM = mats.get("VehicleHeadlampLens"), mats.get("VehicleHeadlamp")
RIM = mats.get("VehicleBrushed | lamp rim", base=(.42, .43, .44), rough=.35)
SILVER = mats.get("VehicleLampReflector | silvered plate", base=(.74, .75, .76), rough=.34)
CELL = mats.get("VehicleIndicator | lamp cells", base=(.62, .30, .11), rough=.30)
lp = pick(LAMP, 6.5, .04, closed=True)
xz = C.pos(LAMP)[:, [0, 2]]


def y_skin(x, z):
    return C.pos(C.front(np.column_stack([np.atleast_1d(x), np.atleast_1d(z)])))[:, 1]


def lamp(sgn, tag):
    M = lambda s_: s_ if sgn > 0 else s_.mirror()  # noqa: E731
    # dark channel between mask and lamp
    g = Soup().put(*ribbon(lp, [(.3 * MM, -8.4 * MM), (11.6 * MM, -8.4 * MM), (12.6 * MM, -13 * MM)], True, flip=True))
    M(g).add(f"Headlamp_{tag}_Gasket", RUBBER, angle=60)
    # clear cover: a slight crown, a rolled rim
    R = lambda d_, t=9, m_=.045: pick(inset(LAMP, d_ * MM), t, m_, closed=True)  # noqa: E731
    M(Soup().put(*web([(R(10.0), -14 * MM), (R(10.2), -4 * MM), (R(10.9), -1.3 * MM), (R(13.2), -.1 * MM), (R(17.5), .5 * MM)], grid=.055, dgrid=2.2 * MM))).add(f"Headlamp_{tag}_Cover", LENS, angle=60)
    # light rim, black line, chrome wall
    b = Soup()
    b.put(*ribbon(lp, [(10.6 * MM, -12 * MM), (11.0 * MM, -4.2 * MM), (13.0 * MM, -3.0 * MM), (15.6 * MM, -3.4 * MM), (16.4 * MM, -6 * MM)], True, flip=True), slot=1)
    b.put(*web([(R(15.8), -5.2 * MM), (R(21.4), -5.8 * MM)], hole=True), slot=2)
    w0 = R(21.2, 8)
    a0, a1 = C.pos(w0, -5.4 * MM), C.pos(w0, 0)
    a1[:, 1] = np.maximum(a1[:, 1] + .070, a0[:, 1] + .03)
    n = len(w0)
    b.put(np.vstack([a0, a1]), grid_faces(2, n, close_cols=True, flip=True), slot=4)
    # fluted reflector between the lower and the upper line of the housing
    e = C.pos(inset(LAMP, 20.6 * MM))[:, [0, 2]]
    xi, xo = e[:, 0].min() + .004, e[:, 0].max() - .004
    ia, ib = int(e[:, 0].argmin()), int(e[:, 0].argmax())
    arc = lambda i, j: e[i:j + 1] if i <= j else np.vstack([e[i:], e[:j + 1]])  # noqa: E731
    p1, p2 = arc(ia, ib), arc(ib, ia)[::-1]
    lower, upper = (p1, p2) if p1[:, 1].mean() < p2[:, 1].mean() else (p2, p1)
    zl_, zu_ = (lambda x: np.interp(x, lower[:, 0], lower[:, 1])), (lambda x: np.interp(x, upper[:, 0], upper[:, 1]))
    # One smooth bowl, hollow from the lower to the upper line, dimpled with rounded facets: four rows, upright beside the
    # round bowl and leaning toward the inboard tip, and a rounded divider between the two, as in photos D and A.
    F0, F1, N = .9750, 1.0810, 6
    pitch = (F1 - F0) / N
    LEAN = 5                 # leaning columns between the tip and the flutes
    cell = np.array([0, .15, .5, .85])
    xs = np.r_[np.concatenate([xi + (F0 - xi) / LEAN * (k + cell) for k in range(LEAN)]), np.concatenate([F0 + pitch * (k + np.array([0, .16, .5, .84])) for k in range(N)]),
               F1, 1.0842, 1.0875, 1.0908, 1.0940, 1.115, 1.165, xo]
    V = np.r_[np.concatenate([(k + cell) / 4 for k in range(4)]), 1.0]
    inb = xs < 1.0941
    hollow = np.where(inb, .040 + .022 * np.sin(math.pi * V[:, None]) ** .7, .058)
    dome = lambda f: np.sin(math.pi * (f % 1)) ** .6  # noqa: E731
    row = dome(V * 4)[:, None]
    flute = np.where((xs > F0 + 1e-6) & (xs < F1 - 1e-6), .0052 * dome((xs - F0) / pitch) * (.35 + .65 * row), 0)
    rib = np.interp(xs, [1.0810, 1.0842, 1.0875, 1.0908, 1.0940], [0, -.012, -.015, -.012, 0], left=0, right=0)
    # the grid itself leans, so that the edges of the leaning facets stay straight
    X = xs + .030 * (.5 - V[:, None]) * np.where(xs < F0, np.sin(math.pi * np.clip((xs - xi) / (F0 - xi), 0, 1)), 0)
    Z = zl_(X) * (1 - V[:, None]) + zu_(X) * V[:, None]
    wide = np.where(xs < F0 - 1e-6, .0060 * dome(np.clip(xs - xi, 0, None) / (F0 - xi) * LEAN) * (.25 + .75 * row), 0) * smooth(np.clip((xs - xi) / .05, 0, 1))
    Y = y_skin(X.ravel(), Z.ravel()).reshape(Z.shape) + hollow * (.45 + .55 * smooth(np.clip((xs - xi) / .085, 0, 1))) + wide + flute + rib * (.35 + .65 * np.sin(math.pi * V[:, None]) ** .3)
    faces = grid_faces(len(V), len(xs))
    split = [0 if xs[i % (len(xs) - 1)] < 1.0939 else 4 for i in range(len(faces))]
    co = np.stack([X, Y, Z], axis=2).reshape(-1, 3)
    for slot in (0, 4):
        pick_f = [f for f, m_ in zip(faces, split) if m_ == slot]
        used = sorted({i for f in pick_f for i in f})
        new = {i: k for k, i in enumerate(used)}
        b.put(co[used], [tuple(new[i] for i in f) for f in pick_f], slot=slot)
    # the big round bowl with its two lenses
    ax = np.array([math.sin(math.radians(13)), -math.cos(math.radians(13)), 0])
    cx, cz = 1.1675, .9335
    cy = float(y_skin(cx, cz)[0])
    c0 = np.array([cx, cy, cz]) - ax * .020
    b.put(*lathe([(.0735, -.055), (.0735, -.004), (.0715, .0010), (.0680, 0), (.0655, -.005), (.054, -.030), (.030, -.040), (0, -.042)], 32, c0, ax), slot=3)
    ex, ey, ez = frame(ax)
    co, f = rbox(np.array([.130, .0052, .034]), .0014, 1)
    b.put(place(co, c0 - ez * .021, ex, ey, ez), f)
    # high beam: small round projector on top
    up_ = c0 + ey * .0335
    b.put(*lathe([(.0315, -.034), (.0315, -.002), (.0300, 0), (.0285, -.001), (.0275, -.010)], 28, up_, ax))
    lo_ = c0 - ey * .0300
    b.put(*lathe([(.0300, -.034), (.0300, -.004), (.0290, -.002), (.0275, -.003), (.0262, -.012)], 28, lo_, ax, sx=1.60, sy=.80, e=.62))
    M(b).add(f"Headlamp_{tag}_Housing", [CHROME, RIM, BLACK, CHROME, SILVER], angle=32)
    # inner lenses and the lit parts behind them
    q = Soup()
    q.put(*lathe([(.0280, -.008), (.0260, -.002), (.0200, .0035), (.0110, .0068), (0, .0080)], 24, up_, ax))
    q.put(*lathe([(.0268, -.010), (.0250, -.005), (.0180, -.0005), (.0090, .0018), (0, .0025)], 28, lo_, ax, sx=1.60, sy=.80, e=.62))
    lens_q = q  # added at the end, with the lens of the turn lamp
    q = Soup()
    q.put(*lathe([(.0235, -.013), (.0150, -.0085), (0, -.007)], 20, up_, ax))
    # the low beam has upright bars
    for i in range(6):
        w_ = .0115
        h_ = .037 - .006 * (abs(i - 2.5) > 2)
        co, f = rbox(np.array([w_, h_, .008]), .003, 1, "top")
        q.put(place(co, lo_ + ex * (i - 2.5) * .0133 - ez * .013, ex, ey, ez), f)
    M(q).add(f"Headlamp_{tag}_Beams", BEAM, angle=60)
    # turn strip along the lower edge: a chrome tray with eight amber cells
    st = front_path([(1.216, .872), (1.19, .8585), (1.15, .8475), (1.10, .8385), (1.05, .832), (1.0, .8265), (.955, .8225)], .012)
    sp = pick(st, 5, .03)
    k = Soup()
    k.put(*ribbon(sp, [(17 * MM, -30 * MM), (15.5 * MM, -13 * MM), (13.6 * MM, -12.4 * MM), (12.6 * MM, -16 * MM), (-12.6 * MM, -16 * MM), (-14 * MM, -13 * MM), (-18 * MM, -14 * MM)], flip=False))
    S_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(st, axis=0), axis=1))]
    for i in range(1, 8):  # thin bright walls between the cells of the turn lamp
        a_ = np.array([np.interp(i / 8 * S_[-1] + h, S_, st[:, j]) for h in (-.003, .003) for j in (0, 1)]).reshape(2, 2)
        e_ = C.pos(a_[1:])[0] - C.pos(a_[:1])[0]
        co, f = rbox(np.array([.0022, .0170, .0060]), .0006, 1, "top")
        k.put(place(co, C.pos(a_.mean(0)[None], -13.0 * MM)[0], *frame(C.nor(a_.mean(0)[None])[0], e_)), f)
    M(k).add(f"Headlamp_{tag}_Tray", CHROME, angle=35)
    # one unbroken amber lamp in the tray, under one clear lens with fine upright ribs (photos A, B and D)
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(st, axis=0), axis=1))]
    ribs = int(S[-1] / .0125)

    def strip(m_, rows):
        """Rows of (sideways offset, height) swept along the turn strip at the lengths m_. rows: (n, len(m_)) each."""
        q = np.column_stack([np.interp(m_, S, st[:, j]) for j in (0, 1)])
        nn = C.nor(q)
        co = np.vstack([np.vstack([C.pos(offset(q, o if np.isscalar(o) else o[i]))[i] + nn[i] * d[i] for i in range(len(q))]) for o, d in rows])
        return co, grid_faces(len(rows), len(q))

    m_ = np.linspace(.007, S[-1] - .007, 17)
    one = np.ones(len(m_))
    k = Soup().put(*strip(m_, [(o * MM, d * MM * one) for o, d in ((4.2, -15.8), (3.0, -13.2), (0, -12.2), (-3.0, -13.2), (-4.2, -15.8))]))
    M(k).add(f"Headlamp_{tag}_Turn", CELL, angle=60)
    m_ = np.linspace(0, S[-1], 2 * ribs + 1)
    t_ = np.clip(np.minimum(m_, S[-1] - m_) / .012, .15, 1)  # the lens sinks into the tray at both ends
    crest = np.where(np.arange(len(m_)) % 2, 1.0, 0.0)
    k = Soup().put(*strip(m_, [(o * MM * np.sqrt(t_), (-15.2 + h * t_ + c * crest * t_) * MM) for o, h, c in ((10.5, 0, 0), (9.0, 3.6, 2.2), (3.5, 5.4, 3.6), (-3.5, 5.4, 3.6), (-9.0, 3.6, 2.2), (-10.5, 0, 0))]))
    lens_q.put(np.vstack(k.co), k.f)
    M(lens_q).add(f"Headlamp_{tag}_Lenses", LENS, angle=32)


lamp(1, "L")
lamp(-1, "R")

# ================================================================ 7. bumper
BP = np.array([(0, -6.245), (.20, -6.2435), (.35, -6.238), (.55, -6.226), (.75, -6.2105), (.95, -6.1905), (1.08, -6.172), (1.15, -6.157), (1.197, -6.135), (1.232, -6.102), (1.252, -6.062), (1.268, -6.005), (1.281, -5.95), (1.2965, -5.892)])
BP = even(BP, .002)
m = BP[1:200][::-1] * [-1, 1]
BP = gauss(np.vstack([m, BP]), 9)[len(m):]
BP[0, 0] = 0
bt_ = np.gradient(BP, axis=0)
bt_ /= np.linalg.norm(bt_, axis=1, keepdims=True)
BN = np.column_stack([bt_[:, 1], -bt_[:, 0]])  # outward
bi_ = np.arange(len(BP))
CREST = skin._mono([0, .30, .60, .80, .93, 1.04, 1.12, 1.18, 1.215, 1.245, 1.262, 1.275, 1.285, 1.297], [.512, .513, .519, .527, .5385, .550, .559, .566, .574, .586, .600, .618, .634, .649])
BOT = skin._mono([0, .60, .75, 1.0, 1.2, 1.297], [.328, .326, .318, .303, .292, .286])
JX = skin._mono([.286, .33, .39, .52, .62], [.556, .562, .577, .637, .660])


def bp(i, k):
    """Plan point and outward normal at float index i."""
    q = np.column_stack([np.interp(i, bi_, BP[:, 0]), np.interp(i, bi_, BP[:, 1])])
    n_ = np.column_stack([np.interp(i, bi_, BN[:, 0]), np.interp(i, bi_, BN[:, 1])])
    return q - n_ * np.asarray(k)[:, None]


# inner edge of the shelf: the mask's own outline at its lower edge, paired with the outer line
_x = np.linspace(0, 1.297, 900)
_m = C._get(C.P, np.column_stack([C.U, np.full(len(C.U), .652 - .28)]))[:, :2]
_m = _m[: int(np.searchsorted(-(_m[:, 1] < -5.892).astype(int), 0))]
MP = np.vstack([_m, [[1.2965, -5.892]]])
_im = int(np.searchsorted(MP[:, 0], .95))
_io = int(np.searchsorted(BP[:, 0], .95))


def _frac(q):
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return t / t[-1]


_fm, _fo = _frac(MP[_im:]), _frac(BP[_io:])


def inner(i):
    """Point of the mask outline that belongs to the outer plan point with index i."""
    if i <= _io:
        x = float(np.interp(i, bi_, BP[:, 0]))
        return np.array([x, np.interp(x, MP[:_im + 1, 0], MP[:_im + 1, 1])])
    f = np.interp(i, bi_[_io:], _fo)
    return np.array([np.interp(f, _fm, MP[_im:, k]) for k in (0, 1)])


def section(x):
    """Rows of the bumper at half-width x as (kind, amount, z), from the hidden top lip to the inside.
    kind 1: part of the way from the outer line to the mask; kind 0: metres behind the outer face."""
    zc, zb = float(CREST(x)), float(BOT(x))
    zi = float(ZB(min(x, HW))) - .013
    i = float(np.interp(x, BP[:, 0], bi_))
    Q = max(float(np.linalg.norm(inner(i) - bp([i], [0])[0])), .004)
    k = min(1, Q / .055)
    rise = zi - zc
    return [(1, 1 + .016 / max(Q, .02), zi - .016), (1, 1 + .004 / max(Q, .02), zi - .004 * k), (1, 1 - .10 * k, zi - .001), (1, .52, zc + rise * .60 + .006 * k), (0, .022 * k, zc + min(.013, rise * .45) + .001), (0, .0095 * k, zc + min(.006, rise * .2)), (0, .0022 * k, zc - .003), (0, 0, zc - .014),
            (0, .0006, .455), (0, .0014, .4005), (0, .0030, .3945), (0, .0088, .3905), (0, .0098, .3800), (0, .0030, .3755), (0, -.0008, .3725), (0, -.0022, .3660),
            (0, -.0012, zb + .024), (0, .0035, zb + .0095), (0, .0125, zb + .0015), (0, .030, zb), (0, .070, zb + .004), (0, .072, zb + .10)]


NR = len(section(0))


def on_bumper(i, row, more=0.0):
    k, a, z = row
    if k:
        o, m = bp([i], [more])[0], inner(i)
        q = o + (m - o) * a
        return q[0], q[1], z
    q = bp([i], [a + more])[0]
    return q[0], q[1], z


def bumper_piece(ts, middle):
    """middle: from the centre line to the joint; else from the joint to the end cap."""
    rows = []
    for t in ts:
        q = []
        for r in range(NR):
            # the joint leans, so every row has its own place along the bumper
            x = .3 if middle else 1.0
            for _ in range(3):
                sec = section(x)
                ij = float(np.interp(float(JX(np.clip(sec[r][2], .286, .62))), BP[:, 0], bi_))
                i = t[0] * (ij - .9) if middle else ij + .9 + t[0] * (len(BP) - 1 - ij - .9)
                x = float(np.interp(i, bi_, BP[:, 0]))
            q.append(on_bumper(i, section(x)[r], t[1]))
        rows.append(q)
    return np.array(rows).reshape(-1, 3), grid_faces(len(ts), NR, flip=False)


mid = [(t, 0) for t in np.linspace(0, .985, 7)] + [(.9935, 0), (.9985, .0012), (1.0, .0040), (1.0005, .022)]
out = [(-.0005, .022), (0, .0040), (.0015, .0012), (.0065, 0)] + [(t, 0) for t in (.12, .26, .40, .50, .57, .62, .66, .70, .74, .79, .86, .94)] + [(.994, 0), (.9985, .001), (1.0, .0035)]
s = Soup()
co, f = bumper_piece(mid, True)
co[:NR, 0] = 0
s.put(co, f)
co, f = bumper_piece(out, False)
f.append(tuple(reversed([(len(out) - 1) * NR + r for r in range(NR)])))
s.put(co, f)
s = s.both()
# keep the outside out: check one face on the front
c_ = np.vstack(s.co)
q = c_[list(s.f[8])]
if np.cross(q[1] - q[0], q[2] - q[0])[1] > 0:
    s.f = [tuple(reversed(f)) for f in s.f]
s.add("Bumper_Front", BUMPER, angle=42)

# backing behind the bumper joints and the valance under it
s = Soup()
co = []
for x in (.53, .605, .69):
    i = float(np.interp(x, BP[:, 0], bi_))
    co.append([on_bumper(i, (k, d, z - (.007 if j < 6 else 0)), .010) for j, (k, d, z) in enumerate(section(x)) if 1 < j < 19 and j not in (10, 11, 12, 13)])
s.put(np.vstack(co), grid_faces(3, len(co[0])))
xs = np.r_[np.linspace(0, 1.1, 8), 1.2, 1.262]
ya = np.interp(xs, BP[:, 0], BP[:, 1]) + .070
rows = [(ya, [float(BOT(x)) + .02 for x in xs]), (ya, [float(BOT(x)) - .004 for x in xs]), (ya + .004, np.full(10, .262)), (ya + .012, np.full(10, .256)), (np.maximum(ya + .03, -5.99), np.full(10, .256)), (np.full(10, -5.834), np.full(10, .292))]
co = np.vstack([np.column_stack([xs, np.minimum(y, -5.834), z]) for y, z in rows])
s.put(co, grid_faces(6, 10))
s = s.both()
c_ = np.vstack(s.co)
s.add("Nose_Valance", mats.get("VehicleUnderbody"), angle=40)

# The steel tow lip is tucked flat under the valance, behind its front corner: the photos show a clean lower edge.
s = Soup()
xs = np.r_[np.linspace(.70, 1.10, 5), 1.17, 1.215, 1.245, 1.262]
ya = np.interp(xs, BP[:, 0], BP[:, 1]) + .070
rows = [(ya + .014, .2562), (ya + .015, .2538), (ya + .027, .2538), (ya + .028, .2562)]
co = np.vstack([np.column_stack([xs, y, np.full(9, z)]) for y, z in rows])
f = grid_faces(4, 9, close_rows=True)
f += [(0, 9, 18, 27), (35, 26, 17, 8)]
c_, q = co.mean(0), co[list(f[0])]
if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), q.mean(0) - c_) < 0:
    f = [tuple(reversed(x)) for x in f]
s.put(co, f)
s.both().add("Nose_LowerLip", mats.get("VehicleSteel | lip", base=(.30, .27, .24), rough=.5), angle=40)

# ================================================================ 8. plate, locks
# the front plate and its Plate_Front empty are in build/outfit.py
from mathutils import Matrix  # noqa: E402

s = Soup()
u0 = C.front([(.588, .788)])
p, n_ = C.pos(u0, -6 * MM)[0], C.nor(u0)[0]
s.put(*lathe([(.0175, -.004), (.0175, .0075), (.0160, .0092), (.0130, .0092), (.0122, .0064), (0, .0064)], 18, p, n_))
co, f = rbox(np.array([.017, .0042, .004]), .0008, 1)
a_, b_, c_ = frame(n_, (1, .0, .55))
s.put(place(co + [0, 0, .0072], p, a_, b_, c_), f)
s.both().add("Nose_Locks", mats.get("VehicleChrome | lock", base=(.62, .62, .62), rough=.22), angle=32)

# ================================================================ 9. wipers, parked as in photo D
ARM = mats.get("VehicleTrimBlack | wiper", base=(.020, .020, .022), rough=.45)


def skin_y(x, z):
    return float(skin.front_y(x, z))


def wiper(name, sx, base_x, base2_x, pin_x, pin2_x, blade_x, blade2_x, zt_, zb_, zp):
    s = Soup()
    S = lambda x, z, off: np.array([x, skin_y(x, z) - off, z])  # noqa: E731
    A0, A1 = S(base_x, 1.125, .050), S(base2_x, 1.137, .044)
    B0, B1 = S(pin_x, zp, .066), S(pin2_x, zp, .064)
    ax = (0, -1, .03)
    # spindles through the hood
    s.put(*lathe([(.031, -.006), (.031, .002), (.028, .006), (.0225, .008), (.0225, .032), (.025, .034), (.025, .052), (.0225, .059), (.012, .063), (0, .064)], 16, S(base_x, 1.125, .0), ax))
    s.put(*lathe([(.018, -.006), (.018, .004), (.0125, .006), (.0125, .046), (.0105, .051), (0, .053)], 10, S(base2_x, 1.137, .0), ax))
    d = (B0 - A0) / np.linalg.norm(B0 - A0)
    L_ = np.linalg.norm(B0 - A0)
    # main arm: a cast head that tapers into a flat bar
    ts = [-.020, .0, .05, .13, .19, .215]
    wd = [(.030, .020), (.040, .025), (.036, .026), (.028, .021), (.021, .015), (.017, .010)]
    s.put(*tube([A0 + d * t for t in ts], None, 8, True, wd))
    s.put(*tube([A0 + d * t for t in (.205, L_ * .6, L_ - .012, L_ + .004)], None, 8, True, [(.0145, .0085), (.0125, .0075), (.0125, .0075), (.011, .006)]))
    # second arm: thin rod with a longer sleeve and an adjuster nut
    d2 = (B1 - A1) / np.linalg.norm(B1 - A1)
    L2 = np.linalg.norm(B1 - A1)
    s.put(*tube([A1 - d2 * .010, A1 + d2 * .012, A1 + d2 * .15, A1 + d2 * .158], [.0085, .0095, .0085, .0062], 8))
    s.put(*tube([A1 + d2 * .15, A1 + d2 * (L2 + .003)], [.0050, .0050], 6))
    s.put(*tube([A1 + d2 * .160, A1 + d2 * .176], [.0088, .0088], 6), 2)
    # carrier with its two pins
    m0, m1 = (B0, B1) if abs(B0[0]) > abs(B1[0]) else (B1, B0)
    u = (m1 - m0) / np.linalg.norm(m1 - m0)
    s.put(*tube([m0 - u * .014, m0 - u * .010, m1 + u * .010, m1 + u * .014], None, 8, True, [(.012, .006), (.018, .010), (.018, .010), (.012, .006)]))
    for q in (B0, B1):
        s.put(*lathe([(.0072, .003), (.0072, .010), (.0060, .0125), (0, .0135)], 8, q, ax), 2)
    # blade
    zz = np.linspace(zb_, zt_, 6)
    xx = np.interp(zz, [zb_, zt_], [blade2_x, blade_x])
    gl_ = np.array([[x, skin_y(x, z) + .0052, z] for x, z in zip(xx, zz)])
    out_ = np.array([0, -1, 0])
    secs = [(.0008, .0), (.0014, .009), (.0040, .0105), (.0040, .0150), (.0065, .0165), (.0072, .0200), (.0072, .0285), (.0052, .0320), (0, .0330)]
    prof_ = [(w, h) for w, h in secs] + [(-w, h) for w, h in secs[-2::-1]]
    np_ = len(prof_)
    co = np.vstack([gl_ + [w, 0, 0] + out_ * h for w, h in prof_])
    f = grid_faces(np_, 6, close_rows=True, flip=True)
    f += [tuple(i * 6 for i in range(np_)), tuple(i * 6 + 5 for i in reversed(range(np_)))]
    s.put(co, f, 1)
    # end clips and the centre clamp
    for z in (zb_ + .008, zt_ - .008):
        x = float(np.interp(z, [zb_, zt_], [blade2_x, blade_x]))
        co, f = rbox(np.array([.0175, .020, .020]), .003, 1)
        s.put(place(co, (x, skin_y(x, z) - .021, z), (1, 0, 0), (0, 1, 0), (0, 0, 1)), f)
    for z, w in ((zp, .060), ((zp + zt_) / 2, .022), ((zp + zb_) / 2, .022)):
        x = float(np.interp(z, [zb_, zt_], [blade2_x, blade_x]))
        co, f = rbox(np.array([.0205, .024, w]), .003, 1)
        s.put(place(co, (x, skin_y(x, z) - .0255, z), (1, 0, 0), (0, 1, 0), (0, 0, 1)), f)
    # link from the carrier to the clamp
    x = float(np.interp(zp, [zb_, zt_], [blade2_x, blade_x]))
    e_ = np.array([x, skin_y(x, zp) - .034, zp])
    m_ = min((m0, m1), key=lambda q: abs(q[0] - x))
    s.put(*tube([m_ + (m1 - m0) * 0, e_], None, 8, True, [(.018, .010), (.022, .012)]))
    s.add(name, [ARM, RUBBER, STEEL], angle=40, origin=S(base_x, 1.125, .0))


wiper("Wiper_R", -1, -.645, -.588, -.168, -.108, -.180, -.194, 2.182, 1.522, 1.858)
wiper("Wiper_L", 1, .643, .578, .176, .114, .147, .153, 2.190, 1.528, 1.866)

# ================================================================ 10. inside of the shell
s = Soup()


def liner(poly, holes, sp, d):
    lo, hi = poly.min(0), poly.max(0)
    g = np.array([(u, v) for v in np.arange(lo[1] + .03, hi[1], sp) for u in np.r_[np.arange(0, 1.1, sp), np.arange(1.15, hi[0], .05)]])
    k = inside(np.vstack([poly, [[-.2, poly[-1][1]]], [[-.2, poly[0][1]]]]), g)
    for h in holes:
        k &= ~inside(h, g)
    g = g[k]
    pts, seg, n0 = [poly], [(i, i + 1) for i in range(len(poly) - 1)], len(poly)
    for h in holes:
        pts.append(h)
        seg += [(n0 + i, n0 + (i + 1) % len(h)) for i in range(len(h))]
        n0 += len(h)
    e = np.vstack(pts)
    a, b = e[[i for i, _ in seg]], e[[j for _, j in seg]]
    g = g[seg_dist(g, a, b)[0] > .02]
    P = np.vstack([e, g])
    r = delaunay_2d_cdt([Vector(p) for p in P], seg, [], 0, 1e-7, False)
    V = np.array([v[:] for v in r[0]])
    T = np.array([list(t) for t in r[2]])
    c = V[T].mean(1)
    k = inside(np.vstack([poly, [[-.2, poly[-1][1]]], [[-.2, poly[0][1]]]]), c)
    for h in holes:
        k &= ~inside(h, c)
    T = T[k]
    us_ = np.unique(T)
    mp = np.full(len(V), -1)
    mp[us_] = np.arange(len(us_))
    co = C.pos(V[us_], d)
    co[V[us_][:, 0] < 1e-6, 0] = 0
    return co, [tuple(mp[t][::-1]) for t in T]


lamp_hole = offset(pick(LAMP, 14, .09, closed=True), -8 * MM, True)
side_in = pick(np.vstack([[[C.near([(HW, -5.850, .30)])[0][0], .012]], seam[1:] - [.018, 0], back - [0, 0]]), 6, .10)
lower_poly = np.vstack([[[0, .33]], [[u, .34] for u in (.3, .6, .9, 1.15)], C.near([(HW, -5.875, .60), (HW, -5.872, .30), (HW, -5.852, .30)]), seam[1:3] - [.02, 0], [q - [.02, 0] for q in seam if .5 < q[1] < 1.30][2:]])
cutv = lower_poly[-1][1]
ow = offset(OPEN, -10 * MM)
ow[[0, -1], 0] = 0
iu = int(np.argmin(np.abs(ow[:, 1] - cutv)))
wrap = pick(ow, 12, .11)
full = np.vstack([lower_poly, [q - [.02, 0] for q in seam if 1.32 < q[1] < 2.5][::6], [q - [.0, .03] for q in back[::3]], [[u_end - .02, vend - .02]], [[u, vend - .02] for u in (1.1, .8, .5, .2, 0)]])
co, f = liner(full, [np.vstack([wrap, [[-.1, wrap[-1][1]]], [[-.1, wrap[0][1]]]]) * [1, 1], lamp_hole], .20, -.027)
s.put(co, f)
# can behind the lamp
n = len(lamp_hole)
r0, r1 = C.pos(lamp_hole, -.027), C.pos(lamp_hole, 0)
r1[:, 1] = np.minimum(np.maximum(r1[:, 1] + .10, r0[:, 1] + .02), -5.842)  # ahead of the door jamb
s.put(np.vstack([r0, r1]), grid_faces(2, n, close_cols=True, flip=False) + [])
r = delaunay_2d_cdt([Vector((p[0], p[2])) for p in r1], [(i, (i + 1) % n) for i in range(n)], [], 1, 1e-7, False)
s.put(r1, [tuple(reversed(t)) for t in r[2]])
s.both().add("Nose_Liner", INNER, angle=40)


# ================================================================ sign dots: one small colour picture
def dot_texture():
    out_ = ROOT / "parts/tex/front/sign_dots.png"
    nx, ny, k = 116, 16, 16
    yy, xx = np.mgrid[0:ny * k, 0:nx * k]
    r = np.hypot((xx + .5) % k - k / 2, (yy + .5) % k - k / 2)
    a = np.clip(3.9 - r, 0, 1)
    img = np.ones((ny * k, nx * k, 4), np.float32)
    dark, dot = np.array([.17, .19, .22]), np.array([.88, .90, .88])
    img[..., :3] = dark + (dot - dark) * a[..., None]
    im = bpy.data.images.new("front_sign_dots", nx * k, ny * k)
    im.pixels.foreach_set(img.ravel())
    out_.parent.mkdir(parents=True, exist_ok=True)
    im.filepath_raw, im.file_format = str(out_), "PNG"
    im.save()
    mt = board.data.materials[0]
    t = mt.node_tree
    nd = t.nodes.new("ShaderNodeTexImage")
    nd.image = im
    t.links.new(nd.outputs[0], next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"])
    im.pack()


dot_texture()


# ---------------------------------------------------------------- UVs for the parts without a chart map
def unwrap():
    for o in COL.objects:
        if o.type != "MESH" or not o.get("_unwrap"):
            continue
        nn = [tuple(c.vector) for c in o.data.corner_normals]
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(62), island_margin=.003, area_weight=0, correct_aspect=True, scale_to_bounds=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        o.data.normals_split_custom_set(nn)
        del o["_unwrap"]


unwrap()
for o in COL.objects:
    if o.type == "MESH":
        o.data.calc_loop_triangles()
        print(f"  {o.name:28s} {len(o.data.loop_triangles):6d}")
stage.save_part("front")

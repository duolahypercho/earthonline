"""City bus, part `tail`: rear corners, engine doors, header grille and sign, lamps, bumper, plate, engine bay.

    Blender -b --factory-startup --python build/tail.py

How it works. Every painted panel is a sheet cut out of one smooth surface, `Body`, by plain 2D outlines.
A point on that surface is q = (s, v): s runs around the tail in plan (0 on the centre line, + to the street
side, round the corner and forward along the side wall), v is the height, and above the roof edge v rolls over
the top. `panel()` triangulates an outline with its holes, lifts it onto the surface and gives every edge a
rolled lip and a return flange, with exact surface normals. The bumper is the same trick on its own surface.
Measured numbers come from photo E through tools/photocam.py; see reports/tail.md.
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import delaunay_2d_cdt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import skin  # noqa: E402
import stage  # noqa: E402

HW = skin.HW
SEAM_Y = 5.59            # joint with the side walls above z 1.38 (contract)
LOW_Y = 5.898            # joint with the side access panels below z 1.38 (photos E, A, C)
CURB_VENT = "slots"      # "slots": photo E. "mesh": the single screened window of buses 8628 and 8630 (photos A, B)

stage.new()
COL = bpy.data.collections.new("tail")
bpy.context.scene.collection.children.link(COL)
rad, pi = math.radians, math.pi

# ------------------------------------------------------------------ the body surface

# corner radius in plan. Photos E, C and B agree on 0.135 low down growing to about 0.26 at the roof edge; the shared skin says
# 0.13 there, and the roof is built to it, so the growth is held back and brought in again above z 2.6 (reports/tail.md)
_R = skin._mono([.4, 1.6, 2.0, 2.41, 2.60, 2.72, 2.82, 3.0], [.133, .135, .152, .172, .170, .152, .130, .130])
hw_upper = skin._mono([1.695, 2.0, 2.3, 2.41, 2.56, 2.75, 2.84], [.897, .915, .934, .945, .955, .967, .977])   # upper door seam
hw_lower = skin._mono([.77, .82, .90, 1.0, 1.13, 1.30, 1.50, 1.695], [.926, .937, .957, .976, .992, 1.003, 1.010, 1.012])   # lower door seam
M = .035                 # slope of the rear face where the corner radius starts
ROLL = rad(78)
LIP = .034


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _plan(a, z):
    """Plan point (x, y) at arc length a >= 0 and height z."""
    r = _R(z)
    xt = HW - r + r * M
    yt = skin.rear_y(xt, z)
    cy = yt - r
    th = np.clip((a - xt) / r + M, M, pi / 2)
    over = np.maximum(0, a - xt - r * (pi / 2 - M))
    rear = a < xt
    x = np.where(rear, a, HW - r + r * np.sin(th))
    y = np.where(rear, skin.rear_y(np.minimum(a, xt), z), cy + r * np.cos(th) - over)
    return x, y


def side_s(Y, z):
    """The s of the point at station Y on the flat side wall."""
    r = _R(z)
    xt = HW - r + r * M
    return xt + r * (pi / 2 - M) + skin.rear_y(xt, z) - r - Y


def _base(s, z):
    x, y = _plan(np.abs(s), z)
    return np.stack([np.sign(s) * x, y, z], -1)


def _unit(a):
    return a / np.maximum(1e-12, np.linalg.norm(a, axis=-1, keepdims=True))


def _top_xy(s):
    return _plan(np.abs(np.asarray(s, float)), np.full_like(np.asarray(s, float), 2.86))


def edge_v(s):
    """v where the roll over the roof edge starts, and the radius of the roll. The lip laps the roof skin by a few millimetres."""
    x, y = _top_xy(s)
    rt = .040 - .028 * smooth((x - .78) / .24)
    return skin.roof_z(x, y - .5 * rt) + .0065 - rt * math.sin(ROLL), rt


def lip_v(s):
    ze, rt = edge_v(s)
    return ze + rt * ROLL + LIP


class Body:
    """q = (s, v) -> metres. `push` adds a displacement along +Y (pressings, the lamp pod)."""

    def __init__(self, push=None):
        self.push = push

    def pos(self, q):
        q = np.asarray(q, float)
        s, v = q[:, 0], q[:, 1]
        ze, rt = edge_v(s)
        z = np.minimum(v, ze)
        p = _base(s, z)
        if self.push:
            p[:, 1] += self.push(s, v)
        up = v > ze
        if up.any():
            e = 1e-4
            b, u, w = _base(s, ze), _unit(_base(s, ze) - _base(s, ze - e)), _unit(_base(s + e, ze) - _base(s - e, ze))
            n = np.cross(u, w)
            a = np.clip((v - ze) / rt, 0, ROLL)[:, None]
            x = np.maximum(0, v - ze - rt * ROLL)[:, None]
            r = rt[:, None]
            roll = b + r * (u * np.sin(a) - n * (1 - np.cos(a))) - x * n
            # past the roll the lip comes down to rest on the roof skin
            k = np.clip(x / LIP, 0, 1)
            roll[:, 2:] = roll[:, 2:] * (1 - k) + k * (skin.roof_z(roll[:, :1], roll[:, 1:2]) + .0015)
            p = np.where(up[:, None], roll, p)
        return p


class Bumper:
    """q = (s, t): s around the plan, t down the profile from the shelf behind to the bottom return."""
    X0, YB, RC, Y0 = 1.284, 6.168, .058, 5.905
    PROF = [(.092, .774), (.066, .771), (.043, .760), (.023, .741), (.008, .713), (.001, .680), (.0, .645), (.0, .60), (.0, .565), (.001, .530), (.007, .505), (.022, .490), (.045, .486), (.085, .486)]

    def __init__(self):
        p = np.array(self.PROF)
        k = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        self.t = k
        self.d, self.z = skin._mono(k, p[:, 0]), skin._mono(k, p[:, 1])

    def t_of_z(self, z):
        t = np.linspace(0, self.t[-1], 800)
        return float(t[np.abs(self.z(t) - z).argmin()])

    def plan(self, s):
        a, X, r = np.abs(s), self.X0, self.RC
        c = X - r
        bow = lambda x: self.YB - .010 * (x / 1.18) ** 2.4
        th = np.clip((a - c) / r, 0, pi / 2)
        over = np.maximum(0, a - c - r * pi / 2)
        x = np.where(a < c, a, c + r * np.sin(th))
        y = np.where(a < c, bow(np.minimum(a, c)), bow(c) - r + r * np.cos(th) - over)
        return np.stack([np.sign(s) * x, y], -1)

    def side_s(self, Y):
        c = self.X0 - self.RC
        return c + self.RC * pi / 2 + (self.YB - .010 * (c / 1.18) ** 2.4) - self.RC - Y

    def pos(self, q):
        q = np.asarray(q, float)
        s, t = q[:, 0], q[:, 1]
        z, d = self.z(t), self.d(t)
        # the lower lip stands 6 mm proud between its two rounded ends (bright line in photo E)
        lip = box_sdf(s, z, -.890, .890, -1, .583, .048)
        d = d - .006 * smooth(lip / .007)
        o = self.plan(s)
        # the shoulder is deep along the back and shallow round the flat ends
        x = o[:, 0] * (self.X0 - .38 * d) / self.X0
        y = self.Y0 + (o[:, 1] - self.Y0) * (self.YB - self.Y0 - d) / (self.YB - self.Y0)
        side = smooth((6.10 - o[:, 1]) / .20)
        z = z - .030 * side * smooth((.62 - z) / .13)
        return np.column_stack([x, y, z])


def box_sdf(x, z, x0, x1, z0, z1, r):
    """Distance inside a rounded box (positive inside)."""
    cx, cz, hx, hz = (x0 + x1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, (z1 - z0) / 2
    a, b = np.abs(x - cx) - hx + r, np.abs(z - cz) - hz + r
    return -(np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r)


def frames(surf, q):
    """Position, outward normal and the two parameter directions, by central differences."""
    q = np.asarray(q, float)
    e = 4e-4
    ds = (surf.pos(q + [e, 0]) - surf.pos(q - [e, 0])) / (2 * e)
    dv = (surf.pos(q + [0, e]) - surf.pos(q - [0, e])) / (2 * e)
    n = _unit(np.cross(dv, ds))
    if isinstance(surf, Bumper):
        n = -n
    return surf.pos(q), n, ds, dv


# ------------------------------------------------------------------ outlines in 2D

def area2(p):
    x, y = np.asarray(p).T
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2


def ccw(p):
    p = np.asarray(p, float)
    return p if area2(p) > 0 else p[::-1]


def rounded(pts, seg=4):
    """Closed outline from (x, y, corner radius) triples."""
    n, out = len(pts), []
    for i, (x, y, r) in enumerate(pts):
        p = np.array([x, y], float)
        if r <= 0:
            out.append(p)
            continue
        a, b = _unit(np.array(pts[i - 1][:2]) - p), _unit(np.array(pts[(i + 1) % n][:2]) - p)
        half = math.acos(np.clip(a @ b, -1, 1)) / 2
        d = r / math.tan(half)
        c = p + _unit(a + b) * r / math.sin(half)
        u, w = p + a * d - c, p + b * d - c
        t0, t1 = math.atan2(u[1], u[0]), math.atan2(w[1], w[0])
        dt = (t1 - t0 + pi) % (2 * pi) - pi
        k = max(1, round(seg * abs(dt) / (pi / 2)))
        out += [c + r * np.array([math.cos(t0 + dt * j / k), math.sin(t0 + dt * j / k)]) for j in range(k + 1)]
    out = np.array(out)
    keep = np.linalg.norm(out - np.roll(out, 1, 0), axis=1) > 1e-5
    return out[keep]


def circle(x, y, r, n=32):
    t = np.arange(n) * 2 * pi / n + pi / n
    return np.column_stack([x + r * np.cos(t), y + r * np.sin(t)])


def offset(p, d):
    """Shrink (d > 0) or grow a counter-clockwise closed outline."""
    a, b = _unit(p - np.roll(p, 1, 0)), _unit(np.roll(p, -1, 0) - p)
    na, nb = np.column_stack([-a[:, 1], a[:, 0]]), np.column_stack([-b[:, 1], b[:, 0]])
    m = _unit(na + nb)
    return p + m * (d / np.maximum(.35, (m * na).sum(1)))[:, None]


def dense(p, step):
    """Split the long edges of a closed outline; step(middle, direction) gives the longest edge allowed there."""
    out = []
    for a, b in zip(p, np.roll(p, -1, 0)):
        d = np.linalg.norm(b - a)
        k = max(1, math.ceil(d / step((a + b) / 2, np.abs(b - a) / max(d, 1e-9)) - 1e-6))
        out += [a + (b - a) * j / k for j in range(k)]
    return np.array(out)


def inside(pts, loop):
    x, y = np.asarray(pts, float).T[:, :, None]
    a, b = loop, np.roll(loop, -1, 0)
    c = ((a[:, 1] > y) != (b[:, 1] > y)) & (x < (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / np.where(b[:, 1] == a[:, 1], 1e-30, b[:, 1] - a[:, 1]) + a[:, 0])
    return c.sum(1) % 2 == 1


def gap_to(pts, loops):
    """Distance from points to the nearest outline."""
    pts, best = np.asarray(pts, float), np.full(len(pts), 9e9)
    for l in loops:
        a, d = l, np.roll(l, -1, 0) - l
        w = pts[:, None] - a[None]
        t = np.clip((w * d).sum(-1) / np.maximum(1e-18, (d * d).sum(-1)), 0, 1)
        best = np.minimum(best, np.linalg.norm(w - t[..., None] * d, axis=-1).min(1))
    return best


# ------------------------------------------------------------------ mesh assembly

class Mesh:
    def __init__(self):
        self.v, self.n, self.f, self.m, self.mats = [], [], [], [], []

    def slot(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    def add(self, v, f, mat, n=None, xf=None):
        """Points, faces, material; n = exact normals (faces turn to follow them), else they are worked out later."""
        v = np.asarray(v, float).reshape(-1, 3)
        n = None if n is None else np.asarray(n, float).reshape(-1, 3)
        if xf is not None:
            A = np.array(xf)
            v = v @ A[:3, :3].T + A[:3, 3]
            n = None if n is None else n @ A[:3, :3].T
        k, s = len(self.v), self.slot(mat)
        if n is not None:
            g = []
            for c in f:
                a, b, e = v[c[0]], v[c[1]], v[c[2]]
                x = np.cross(b - a, e - a)
                if len(c) == 4:
                    x = x + np.cross(e - a, v[c[3]] - a)
                g.append(tuple(c) if x @ n[list(c)].sum(0) >= 0 else tuple(c)[::-1])
            f = g
        self.v += list(v)
        self.n += [None] * len(v) if n is None else list(n)
        self.f += [tuple(i + k for i in c) for c in f]
        self.m += [s] * len(f)
        return self

    def obj(self, name, xf=None, sharp=40, uv=True):
        me = bpy.data.meshes.new(name)
        V = np.array(self.v)
        me.from_pydata([tuple(p) for p in V], [], self.f)
        for m in self.mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.m)
        me.polygons.foreach_set("use_smooth", [True] * len(self.f))
        o = bpy.data.objects.new(name, me)
        COL.objects.link(o)
        if uv:
            unwrap(o)
        # normals: exact where known, else area weighted over faces that meet at less than `sharp` degrees
        fn, ar = np.zeros((len(self.f), 3)), np.zeros(len(self.f))
        at = [[] for _ in V]
        for i, c in enumerate(self.f):
            x = sum((np.cross(V[c[j]] - V[c[0]], V[c[j + 1]] - V[c[0]]) for j in range(1, len(c) - 1)), np.zeros(3))
            ar[i] = np.linalg.norm(x)
            fn[i] = x / max(1e-20, ar[i])
            for j in c:
                at[j].append(i)
        lim, out = math.cos(rad(sharp)), []
        for i, c in enumerate(self.f):
            for j in c:
                if self.n[j] is not None:
                    out.append(self.n[j])
                    continue
                k = np.array(at[j])
                k = k[fn[k] @ fn[i] > lim]
                x = (fn[k] * ar[k, None]).sum(0) if len(k) else fn[i]
                out.append(x if x @ x > 1e-20 else fn[i])
        me.normals_split_custom_set([tuple(_unit(np.asarray(x))) for x in out])
        me.validate()
        if xf is not None:
            o.matrix_world = xf
        return o


def again(o, name, xf):
    """Another copy of the same mesh datablock."""
    c = bpy.data.objects.new(name, o.data)
    COL.objects.link(c)
    c.matrix_world = xf
    return c


def unwrap(o):
    o.data.uv_layers.new(name="UVMap")
    vl = bpy.context.view_layer
    vl.objects.active = o
    o.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=rad(60), island_margin=.003, area_weight=0, correct_aspect=False, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    o.select_set(False)


def panel(mesh, surf, mat, outer, holes=(), lines=(), r=.003, ret=.020, seg=1, hole_r=None, hole_ret=None, step=None, clear=.007):
    """One sheet of bodywork: outline and holes in q space, each edge rolled with radius r and returned `ret` deep.
    `lines` are inner polylines the triangles must follow (bends, pressings)."""
    step = step or (lambda q, d: .16)
    hr = r if hole_r is None else hole_r
    hd = ret if hole_ret is None else hole_ret
    loops = [dense(offset(ccw(outer), r), step)] + [dense(offset(ccw(h), -hr), step)[::-1] for h in holes]
    pts, edges = [], []
    for l in loops:
        k = len(pts)
        pts += list(l)
        edges += [(k + i, k + (i + 1) % len(l)) for i in range(len(l))]
    nb = len(pts)

    def ok(p):
        p = np.atleast_2d(p)
        g = inside(p, loops[0]) & (gap_to(p, loops) > clear)
        for h in loops[1:]:
            g &= ~inside(p, h)
        return g

    for ln in lines:
        ln = np.asarray(ln, float)
        g = ok(ln)
        mid = ok((ln[1:] + ln[:-1]) / 2)
        idx = {}
        for i in np.flatnonzero(g):
            idx[i] = len(pts)
            pts.append(ln[i])
        edges += [(idx[i], idx[i + 1]) for i in range(len(ln) - 1) if g[i] and g[i + 1] and mid[i]]
    cv, _, cf, ov, _, _ = delaunay_2d_cdt([Vector(p) for p in pts], edges, [], 0, 1e-7)
    q = np.array([tuple(p) for p in cv])
    new = {}
    for i, src in enumerate(ov):
        for j in src:
            new[j] = i
    c = np.array([q[list(f)].mean(0) for f in cf])
    keep = inside(c, loops[0])
    for h in loops[1:]:
        keep &= ~inside(c, h)
    tris = [tuple(f) for f, k in zip(cf, keep) if k]
    used = sorted({i for t in tris for i in t})
    re = {j: i for i, j in enumerate(used)}
    q = q[used]
    p, n, _, _ = frames(surf, q)
    V, N, F = list(p), list(n), [tuple(re[i] for i in t) for t in tris]
    k = 0
    for li, l in enumerate(loops):
        rr, dd = (r, ret) if li == 0 else (hr, hd)
        ids = [re[new[k + i]] for i in range(len(l))]
        k += len(l)
        if dd <= 0:
            continue
        a, b = _unit(l - np.roll(l, 1, 0)), _unit(np.roll(l, -1, 0) - l)
        na, nb2 = np.column_stack([a[:, 1], -a[:, 0]]), np.column_stack([b[:, 1], -b[:, 0]])   # away from the sheet
        m = _unit(na + nb2)
        m = m / np.maximum(.35, (m * na).sum(1))[:, None]
        prev = ids
        for j in list(range(1, seg + 1)) + ["ret"]:
            an = pi / 2 if j == "ret" else pi / 2 * j / seg
            dep = dd if j == "ret" else rr * (1 - math.cos(an))
            P, NN, ds, dv = frames(surf, l + m * rr * math.sin(an))
            out = _unit(ds * m[:, :1] + dv * m[:, 1:])
            out = _unit(out - NN * (out * NN).sum(1, keepdims=True))
            cur = list(range(len(V), len(V) + len(l)))
            V += list(P - NN * dep)
            N += list(out * math.sin(an) + NN * math.cos(an))
            F += [(prev[i], prev[(i + 1) % len(l)], cur[(i + 1) % len(l)], cur[i]) for i in range(len(l))]
            prev = cur
    mesh.add(np.array(V), F, mat, np.array(N))
    return mesh


def lathe(mesh, mat, prof, n=32, xf=None, normals=True, arc=(0, 2 * pi)):
    """Turned part: (radius, height) pairs, outer edge first, turned about local z. Smooth where the profile bends gently."""
    p = np.array(prof, float)
    full = abs(arc[1] - arc[0] - 2 * pi) < 1e-6
    t = arc[0] + np.arange(n if full else n + 1) * (arc[1] - arc[0]) / n
    v, f, m = [], [], len(t)
    for r, z in p:
        v += [(r * math.cos(a), r * math.sin(a), z) for a in (t if r > 1e-7 else t[:1])]
    k = 0
    for (r0, _), (r1, _) in zip(p[:-1], p[1:]):
        a, b = m if r0 > 1e-7 else 1, m if r1 > 1e-7 else 1
        for i in range(n):
            j = (i + 1) % m
            if a == 1:
                f.append((k, k + 1 + i, k + 1 + j))
            elif b == 1:
                f.append((k + j, k + i, k + a))
            else:
                f.append((k + i, k + a + i, k + a + j, k + j))
        k += a
    mesh.add(v, f, mat, None, xf)
    return mesh


def box(mesh, mat, size, bev=.002, seg=2, xf=None, taper=None):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
        if taper and v.co.z > 0:
            v.co.x *= taper[0]
            v.co.y *= taper[1]
    if bev:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bev, segments=seg, profile=.5, affect="EDGES")
    bm.verts.index_update()
    mesh.add([tuple(v.co) for v in bm.verts], [tuple(v.index for v in f.verts) for f in bm.faces], mat, None, xf)
    bm.free()
    return mesh


def tube(mesh, mat, path, r, n=10, cap=True):
    """Round bar along a polyline."""
    P = np.array(path, float)
    T = _unit(np.gradient(P, axis=0))
    v, f = [], []
    u = _unit(np.cross(T[0], [0, 0, 1] if abs(T[0][2]) < .9 else [1, 0, 0]))
    for p, t in zip(P, T):
        u = _unit(u - t * (u @ t))
        w = np.cross(t, u)
        v += [p + r * (u * math.cos(a) + w * math.sin(a)) for a in np.arange(n) * 2 * pi / n]
    for i in range(len(P) - 1):
        f += [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for j in range(n)]
    if cap:
        f += [tuple(range(n))[::-1], tuple(range((len(P) - 1) * n, len(P) * n))]
    mesh.add(v, f, mat)
    return mesh


def seat(surf, s, v, lift=0, spin=0):
    """Frame on the surface: local z out, local y up, local x to the right as seen from behind."""
    p, n, _, dv = (a[0] for a in frames(surf, [[s, v]]))
    y = _unit(dv - n * (dv @ n))
    x = np.cross(y, n)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, n, p + n * lift
    return Matrix(m.tolist()) @ Matrix.Rotation(spin, 4, "Z")


# ------------------------------------------------------------------ materials

PAINT = mats.paint()
RUBBER, BLACK, GLOSS, SATIN = (mats.get("Vehicle" + n) for n in ("RubberSeal", "TrimBlack", "TrimGloss", "TrimSatin"))
BUMP = mats.get("VehicleTrimSatin | rear bumper", base=(.0150, .0160, .0195), rough=.52)
CHROME, STEEL, REFL = (mats.get("Vehicle" + n) for n in ("Chrome", "Steel", "LampReflector"))
def cover(name, base, alpha, rough=.06):
    m = mats.get(name, base=base, rough=rough)
    next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Alpha"].default_value = alpha
    return m


RED = cover("VehicleTaillampLens | tail cover", (.21, .002, .005), .60, .05)
AMBER = cover("VehicleIndicatorLens | tail cover", (.30, .072, .004), .50, .05)
BARRED = cover("VehicleTaillampLens | stop bar", (.085, .003, .009), .80, .12)
CLEAR = mats.get("VehicleReverseLens")
REDBASE = mats.get("VehicleTaillampLens | inner moulding", base=(.045, .0008, .0015), rough=.35)
AMBASE = mats.get("VehicleIndicatorLens | inner moulding", base=(.060, .014, .0015), rough=.35)
GROMMET = mats.get("VehicleRubberSeal | lamp grommet", base=(.0085, .0085, .009), rough=.55)
SEAL = mats.get("VehicleRubberSeal | grey door seal", base=(.105, .098, .088), rough=.8)
for q in (REDBASE, AMBASE):
    q.surface_render_method = "DITHERED"
    next(n for n in q.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Alpha"].default_value = 1
E_TAIL, E_STOP, E_TURN, E_REV = (mats.get("Vehicle" + n) for n in ("Taillamp", "BrakeLamp", "Indicator", "Reverse"))
DARK, CAST, VENT = (mats.get("Vehicle" + n) for n in ("Underbody", "MetalCast", "Vent"))
MESHM = mats.get("VehicleMesh")
REFLEX = mats.get("VehicleTaillampLens | reflector", base=(.115, .005, .009), rough=.22)
REFLEX.surface_render_method = "DITHERED"
next(n for n in REFLEX.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Alpha"].default_value = 1

G = .0030                # half of a door gap


def step_body(q, d):
    """Longest outline edge: short round the corner, and short going up over the roof edge."""
    a = .045 if 1.13 < abs(q[0]) < 1.40 and d[0] > .3 else .16
    ze, rt = edge_v(np.array([q[0]]))
    return min(a, max(.010, .45 * rt[0])) if q[1] > ze[0] - .004 and d[1] > .5 else a


def bend_lines(s0, s1, v0, v1, roll=True, pitch=.12):
    """Lines the triangles follow so the corner and the roof edge stay round."""
    out = []
    vs = np.arange(v0, v1 + .06, pitch)
    c = np.arange(1.150, 1.40, .036)
    for s in np.concatenate([c, -c]):
        if s0 < s < s1:
            out.append(np.column_stack([np.full(len(vs), s), vs]))
    if roll:
        ss = np.arange(s0, s1 + .001, .06)
        ze, rt = edge_v(ss)
        for a in (0, .5, 1.0, ROLL):
            out.append(np.column_stack([ss, ze + rt * a]))
    return out


# ------------------------------------------------------------------ upper corners

LIP_END = 1.300          # s where the header strip runs out against the roof rail


def top_seam(n=9):
    """Joint between the header and the corner: up the door line, round the top corner, then along just below the roof edge."""
    p = [(float(hw_upper(z)), z) for z in (2.62, 2.70, 2.78, 2.825)]
    p += [(.981, 2.850), (.990, 2.869), (1.003, 2.883), (1.020, 2.892), (1.040, 2.897)]
    s = np.linspace(1.075, LIP_END, n)
    x, y = _top_xy(s)
    return np.array(p + list(zip(s, np.maximum(2.8285, skin.roof_z(x, y) - .0185))))


def vent_line(k, z):
    """s of louvre slot k = 0..3 (4 = where the last blade ends) at height z; slots 0 and 3 are read off photo E."""
    zz = [1.771, 2.095, 2.412, 2.722]
    a, b = np.interp(z, zz, [1.3500, 1.3375, 1.3205, 1.3060]), np.interp(z, zz, [1.4735, 1.4640, 1.4430, 1.4285])
    return a + (b - a) * (k / 3 if k <= 3 else 1.19)


VENT_Z = [(1.770, 2.090), (2.108, 2.404), (2.422, 2.730)]
CAPS = [(1.066, 2.473), (1.071, 2.303), (1.076, 2.140), (1.081, 1.980)]
SLOT = .0085             # open width beside each blade
body = Body()


def blades(m, side):
    """Louvres: 2.4 mm sheet, aft edge just under the skin, front edge 8 mm deeper, an open slot in front of each."""
    for z0, z1 in VENT_Z:
        for k in range(4):
            q, dep = [], []
            for z in (z0 - .004, (z0 + z1) / 2, z1 + .004):
                a, b = vent_line(k, z) + SLOT / 2, vent_line(k + 1, z) + (.004 if k == 3 else -SLOT / 2 + .003)
                q += [(side * a, z), (side * b, z), (side * b, z), (side * a, z)]
                e = .006 if k == 3 else .0085
                dep += [.0012, e, e + .0024, .0036]
            p, n, _, _ = frames(body, np.array(q))
            p = p - n * np.array(dep)[:, None]
            f = [(r * 4 + i, r * 4 + (i + 1) % 4, r * 4 + 4 + (i + 1) % 4, r * 4 + 4 + i) for r in (0, 1) for i in range(4)]
            m.add(p, [c[::-1] for c in f] if side > 0 else f, PAINT)


def corner_upper(side):
    m = Mesh()
    a = offset_open(top_seam(), -G)
    zs = np.linspace(2.60, 1.7005, 7)
    inner = np.vstack([a[::-1], [(float(hw_upper(z)) + G, z) for z in zs]])      # from the roof edge down to the lower joint
    s1 = float(side_s(SEAM_Y + .0025, 2.8285))
    out = [(float(side_s(SEAM_Y + .0025, z)), z) for z in np.linspace(1.7005, 2.8285, 8)]
    top = [(s, 2.8285) for s in np.linspace(s1, a[-1][0], 6)[1:-1]]
    outer = np.vstack([inner, out, top])
    holes, lines = [], bend_lines(.95, 1.80, 1.76, 2.80, roll=False, pitch=.16)
    slots = side > 0 or CURB_VENT == "slots"
    if slots:
        for z0, z1 in VENT_Z:
            a, b = SLOT / 2, 0
            holes.append(rounded([(vent_line(0, z0) - a, z0, .006), (vent_line(4, z0), z0, .006), (vent_line(4, z1), z1, .006), (vent_line(0, z1) - a, z1, .006)], 2))
    else:
        holes.append(rounded([(side_s(5.845, 2.52), 2.52, .008), (side_s(5.615, 2.52), 2.52, .008), (side_s(5.615, 2.77), 2.77, .008), (side_s(5.845, 2.77), 2.77, .008)], 3))
    caps = [circle(s, z, .0595, 24) for s, z in CAPS] if side > 0 else []
    f = np.array([side, 1])
    panel(m, body, PAINT, outer * f, [h * f for h in holes] + [c * f for c in caps], [l * f for l in lines], step=step_body, hole_r=.003, hole_ret=.014, clear=.005)
    if slots:
        blades(m, side)
    m.obj("tail_corner_upper_" + "RL"[side > 0])
    v = Mesh()
    if slots:      # screen behind the slots
        for z0, z1 in VENT_Z:
            q = np.array([(side * (vent_line(k, z) + e), z) for z in (z0 - .01, z1 + .01) for k, e in ((0, -.018), (1, 0), (3, 0), (4, .012))])
            p, n, _, _ = frames(body, q)
            v.add(p - n * .036, [(j, j + 1, j + 5, j + 4) for j in range(3)], MESHM, n)
    else:
        q = np.array([[side * side_s(Y, zz), zz] for zz in (2.51, 2.78) for Y in (5.86, 5.80, 5.70, 5.60)])
        p, n, _, _ = frames(body, q)
        v.add(p - n * .013, [(j, j + 1, j + 5, j + 4) for j in range(3)], mats.get("VehicleMesh | corner screen", base=(.10, .105, .10), rough=.6, metal=0), n)
    v.obj("tail_corner_screen_" + "RL"[side > 0])


def offset_open(p, d):
    """Shift an open polyline sideways (d > 0 to its left)."""
    t = _unit(np.gradient(p, axis=0))
    return p + np.column_stack([-t[:, 1], t[:, 0]]) * d


# ------------------------------------------------------------------ lower corners with the lamp pod

POD = np.array([(1.0, 1.640), (1.018, 1.660), (1.045, 1.668), (1.130, 1.669), (1.190, 1.651), (1.230, 1.613), (1.257, 1.550), (1.272, 1.450), (1.273, 1.330), (1.264, 1.200), (1.246, 1.065),
                (1.218, .931), (1.180, .855), (1.140, .824), (1.084, .807), (.985, .800), (.962, .806), (.957, .822)])
LAMPS = [("Turn", 1.135, 1.549), ("TailStop", 1.125, 1.340), ("Stop", 1.112, 1.130), ("Reverse", 1.090, .916)]
LAMP_R = .0985
DISH_R = .1010


def spline(p, n, closed=True):
    """Even points along a smooth curve through p."""
    p = np.asarray(p, float)
    q = np.vstack([p[-1:], p, p[:2]])
    out = []
    for i in range(len(p)):
        a, b, c, d = q[i], q[i + 1], q[i + 2], q[(i + 3) % len(q)] if i + 3 < len(q) else p[2]
        for t in np.linspace(0, 1, 12, endpoint=False):
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    out = np.array(out + [out[0]])
    k = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))])
    t = np.linspace(0, k[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, k, out[:, i]) for i in (0, 1)])


def pod_loop(n=64):
    p = POD.copy()
    lo = p[:, 1] < 1.65
    inner = np.array([(float(hw_lower(z)) + .0135, z) for z in np.linspace(.84, 1.62, 6)])
    ring = np.vstack([inner, p[1:-1]])
    return ccw(spline(ring, n))


POD_L = pod_loop(150)


def pod_push(s, v):
    """The lamp panel stands proud of the skin and stays nearly flat while the corner behind it turns away."""
    a = np.abs(s)
    q = np.column_stack([a, v])
    near = (a > .9) & (a < 1.33) & (v < 1.72)
    out = np.zeros(len(a))
    if near.any():
        d = gap_to(q[near], [POD_L]) * np.where(inside(q[near], POD_L), 1, -1)
        x, y = _plan(a[near], np.minimum(v[near], 1.6))
        y0 = _plan(np.full(near.sum(), 1.05), np.minimum(v[near], 1.6))[1]
        flat = np.where(x < 1.05, y, y0 - .030 * (x - 1.05) - .21 * (x - 1.05) ** 2) + .005
        # a crisp 6 mm step all round; inside it the panel flattens out to carry the lamps
        rise = .006 * smooth((d + .0025) / .0065)
        out[near] = rise + (flat - .005 - y) * smooth((d - .002) / .050) * (d > 0)
    return out


body_low = Body(pod_push)


def corner_lower(side):
    m = Mesh()
    zi = np.concatenate([np.linspace(1.6895, .79, 14)])
    zb = lambda s: .788  # noqa: E731
    inner = [(float(hw_lower(z)) + G, z) for z in zi]
    y1, zt = LOW_Y + .0025, 1.3755
    outer = np.array(inner + [(float(side_s(y1, .79)), .790)] + [(float(side_s(y1, z)), z) for z in (.95, 1.15, 1.36)] + [(float(side_s(y1, zt)), zt), (float(side_s(SEAM_Y + .0025, zt)), zt), (float(side_s(SEAM_Y + .0025, 1.53)), 1.53), (float(side_s(SEAM_Y + .0025, 1.6895)), 1.6895)])
    holes = [circle(s, z, DISH_R if n == "Reverse" else LAMP_R, 44) for n, s, z in LAMPS]
    lines = bend_lines(1.24, 1.8, .84, 1.69, roll=False, pitch=.14)
    for k, n in ((-.0026, 38), (.0042, 38), (.022, 30)):
        l = offset(pod_loop(n), k)
        lines.append(np.vstack([l, l[:1]]))
    f = np.array([side, 1])
    step = lambda q, d: .042 if 1.13 < abs(q[0]) < 1.42 and d[0] > .3 else .12  # noqa: E731
    panel(m, body_low, PAINT, outer * f, [h * f for h in holes], [l * f for l in lines], step=step, hole_r=.003, hole_ret=.020, seg=1, clear=.006)
    m.obj("tail_corner_lower_" + "RL"[side > 0])


# ------------------------------------------------------------------ header: grille, sign window, roof edge

SIGN = dict(x0=-.862, x1=-.240, z0=2.606)


def top_open(x, below):
    """v of a line `below` metres under the roof edge, for the openings that follow the crown."""
    ze, rt = edge_v(np.asarray(x, float))
    drop = below - rt * math.sin(ROLL)
    return np.where(drop >= 0, ze - drop, ze + rt * np.arcsin(np.clip(-drop / rt, 0, 1)))


def grille_holes():
    out = []
    for z0, z1 in ((2.641, 2.703), (2.722, 2.784), (2.804, 2.862)):
        out.append(rounded([(.256, z0, .024), (.846, z0, .026), (.846, z1, .012), (.256, z1, .012)], 3))
        out.append(rounded([(-.214, z0, .024), (.222, z0, .026), (.222, z1, .012), (-.214, z1, .012)], 3))
    xs = np.linspace(.838, .256, 7)
    top = [(x, float(top_open(np.array([x]), .044)[0]) - .016 * max(0, (x - .60) / .238) ** 2, 0) for x in xs]
    top[0], top[-1] = (*top[0][:2], .009), (*top[-1][:2], .010)
    out.append(rounded([(.256, 2.886, .024), (.838, 2.886, .008)] + top, 3))
    return out


HEAD = Body(lambda s, v: .0035 * smooth((2.80 - v) / .12))


def header():
    m = Mesh()
    xs = np.linspace(-.955 + G, .955 - G, 15)
    bot = lambda s: 2.590 - .025 * (s / .955) ** 2  # noqa: E731
    low = np.column_stack([xs, bot(xs) + .0035])
    t = offset_open(top_seam(), G)
    ss = np.linspace(t[-1][0], -t[-1][0], 26)
    lip = np.column_stack([ss, lip_v(ss)])
    outer = np.vstack([low, t, lip, (t * [-1, 1])[::-1]])
    xs = np.linspace(SIGN["x1"], SIGN["x0"], 6)
    top = [(x, float(top_open(np.array([x]), .026 + .008 * k / 5)[0]), 0) for k, x in enumerate(xs)]
    top[0], top[-1] = (*top[0][:2], .022), (*top[-1][:2], .022)
    sign = rounded([(SIGN["x0"], SIGN["z0"], .030), (SIGN["x1"], SIGN["z0"], .030)] + top, 3)
    def step(q, d):
        if abs(q[0]) < 1.0 and q[1] < 2.62:
            return .16
        return step_body(q, d)
    panel(m, HEAD, PAINT, outer, grille_holes() + [sign], bend_lines(-1.29, 1.29, 2.62, 2.80), r=.004, ret=.024, hole_r=.0055, hole_ret=.032, step=step, clear=.005)
    m.obj("tail_header")
    # grey rubber that shows in the wide joint over the door
    s = Mesh()
    xs = np.linspace(-.957, .957, 9)
    q = np.array([(x, bot(x) + d) for d in (-.026, .020) for x in xs])
    p, n, _, _ = frames(body, q)
    s.add(p - n * .0095, [(i, i + 1, i + 10, i + 9) for i in range(8)], SEAL, n)
    s.obj("tail_header_seal")
    # blades: each hangs from the top of its opening and leans in, with a dark slot below it
    b = Mesh()
    for h in grille_holes():
        s0, s1, z0 = h[:, 0].min() - .004, h[:, 0].max() + .004, h[:, 1].min()
        xs = np.linspace(s0, s1, 6)
        up = []
        for x in xs:
            x, a, c = np.clip(x, s0 + .012, s1 - .012), h, np.roll(h, -1, 0)
            k = (a[:, 0] - x) * (c[:, 0] - x) <= 0
            w = (x - a[k, 0]) / np.where(c[k, 0] == a[k, 0], 1e-9, c[k, 0] - a[k, 0])
            up.append(float((a[k, 1] + np.clip(w, 0, 1) * (c[k, 1] - a[k, 1])).max()))
        rows = [(1.0, .006, .012), (0.0, .019, .040), (0.0, .0165, .0445), (0.0, .0145, .043)]
        P, Q = [], []
        for (k, dz, dep) in rows:
            q = np.array([[x, u + dz if k else z0 + dz] for x, u in zip(xs, up)])
            p, n, _, _ = frames(HEAD, q)
            y = p.copy()
            y[:, 1] -= dep
            P += list(y)
        F = [(r * 6 + i, r * 6 + i + 1, (r + 1) * 6 + i + 1, (r + 1) * 6 + i) for r in range(3) for i in range(5)]
        b.add(P, F, PAINT)
    b.obj("tail_grille_blades")


# ------------------------------------------------------------------ doors

def door_upper():
    m = Mesh()
    zs = np.linspace(1.7010, 2.52, 7)
    xs = np.linspace(-1, 1, 13)
    top = [(x * (.955 - G), 2.590 - .025 * x * x - .0075) for x in xs]
    r = [(float(hw_upper(z)) - G, z) for z in zs]
    outer = np.vstack([r, top[::-1], [(-a, b) for a, b in r[::-1]]])
    lines = [np.column_stack([np.linspace(-.9, .9, 13), np.full(13, z)]) for z in (1.85, 2.05, 2.25, 2.42)]
    panel(m, body, PAINT, outer, [], lines, r=.0035, ret=.040)
    m.obj("tail_door_upper")


SCOOP = dict(w=.846, z=1.566, r=.105, d=.038, t=.060)
PLATE = (.017, .997)


def door_push(s, v):
    d = box_sdf(s, v, -SCOOP["w"], SCOOP["w"], SCOOP["z"], 2.4, SCOOP["r"])
    u = np.clip(d / SCOOP["t"], 0, 1)
    out = -SCOOP["d"] * (.45 * smooth(u) + .55 * u * (2 - u)) * smooth(d / .006)
    fade = np.clip(1 - (np.abs(s) / .92) ** 8, 0, 1)
    return out - .009 * fade * smooth((.880 - v) / .085) ** 1.0


def door_lower():
    m = Mesh()
    surf = Body(door_push)
    zs = np.array([.788, .82, .88, .96, 1.06, 1.18, 1.32, 1.46, 1.60, 1.6895])
    r = [(float(hw_lower(z)) - G, z) for z in zs]
    w = SCOOP["w"]
    tx = [.92, w, w - .006, w - .020, w - .038, w - .060, .45, .15]
    top = [(x, 1.6895) for x in tx + [-x for x in tx[::-1]]]
    bx = np.linspace(-.9, .9, 13)
    notch = [(-.012, .788), (-.012, .806), (.062, .806), (.062, .788)]
    bot = [(x, .788) for x in bx if x < -.02] + notch + [(x, .788) for x in bx if x > .07]
    outer = np.vstack([bot, r, top, [(-a, b) for a, b in r[::-1]]])
    keep = np.linalg.norm(outer - np.roll(outer, 1, 0), axis=1) > 1e-4
    outer = outer[keep]
    lines = []
    for k in (0, .006, .020, .038, .060):
        c = rounded([(-w + k, 1.9, 0), (-w + k, SCOOP["z"] + k, SCOOP["r"] - k), (w - k, SCOOP["z"] + k, SCOOP["r"] - k), (w - k, 1.9, 0)], 6)
        c = dense(c, lambda q, d: .28)
        i = int(np.argmax((c[:, 0] < -w + k + 1e-6) & (c[:, 1] > 1.89)))
        lines.append(np.roll(c, -i, 0)[:-1])
    for z in (.885, .862, .836, .808):
        lines.append(np.column_stack([np.linspace(-.9, .9, 9), np.full(9, z)]))
    for z in (1.02, 1.25, 1.45):
        lines.append(np.column_stack([np.linspace(-.93, .93, 7), np.full(7, z)]))
    x, z = PLATE
    rec = rounded([(x - .176, z - .092, .016), (x + .176, z - .092, .016), (x + .176, z + .092, .016), (x - .176, z + .092, .016)], 3)
    panel(m, surf, PAINT, outer, [rec], lines, r=.0035, ret=.022, hole_r=.004, hole_ret=.011, step=lambda q, d: .17)
    p, n, _, _ = frames(surf, offset(ccw(rec), -.002))
    c = len(p)
    pf = np.vstack([p - n * .0105])
    m.add(pf, [tuple(range(c))[::-1]], PAINT, n)
    m.obj("tail_door_lower")
    return surf


# ------------------------------------------------------------------ lamps

def led_spots():
    out = [(0, 0)]
    for k, rr in ((6, .024), (11, .046), (16, .0675)):
        out += [(rr * math.cos(2 * pi * i / k + k), rr * math.sin(2 * pi * i / k + k)) for i in range(k)]
    return out


def grommet(m, r0=LAMP_R):
    lathe(m, GROMMET, [(r0 + .0030, -.020), (r0 + .0006, .0010), (r0 - .0032, .0046), (r0 - .0085, .0042), (.0822, -.0032), (.0815, -.0130)], 44)


def lens(m, mat, r=.0814, n=40):
    lathe(m, mat, [(r, -.0045), (r - .0065, .0016), (r * .60, .0060), (0, .0075)], n)


def lamp_led(name, spots):
    """7 inch LED lamp in a rubber grommet: chrome cups with a diode in each, behind a tinted cover."""
    m = Mesh()
    grommet(m)
    lathe(m, REDBASE, [(.0816, -.0050), (.0770, -.0125), (0, -.0110)], 32)
    for i, (x, y) in enumerate(led_spots()):
        xf = Matrix.Translation((x, y, -.0120))
        lathe(m, REFL, [(.0072, .0000), (.0028, .0060)], 5, xf)
        lathe(m, spots(i), [(.0028, .0060), (0, .0070)], 5, xf)
    lens(m, RED)
    return m


def lamp_turn():
    """Amber lamp with a ribbed cover: fine cross ribs in the moulding and the bright bar of the light source behind."""
    m = Mesh()
    grommet(m)
    lathe(m, AMBASE, [(.0816, -.0050), (.0780, -.0130), (0, -.0225)], 32)
    k, r = 14, .0775
    for i in range(k):
        y0, y1 = -r + 2 * r * i / k, -r + 2 * r * (i + 1) / k
        ym = y0 + (y1 - y0) * .72
        row = []
        for y, z in ((y0, -.0062), (ym, -.0018), (y1, -.0062)):
            hx = math.sqrt(max(1e-6, r * r - min(abs(y), r * .995) ** 2))
            row.append([(-hx, y, z - .0010), (0, y, z), (hx, y, z - .0010)])
        P = [p for a in row for p in a]
        m.add(P, [(a * 3 + j, a * 3 + j + 1, a * 3 + j + 4, a * 3 + j + 3) for a in (0, 1) for j in range(2)], AMBER)
    box(m, REFL, (.128, .022, .004), 0, 1, Matrix.Translation((0, 0, -.0150)))
    box(m, E_TURN, (.122, .0130, .005), 0, 1, Matrix.Translation((0, 0, -.0112)))
    lens(m, AMBER)
    return m


def lamp_reverse():
    """Clear lamp set deep in a painted dish: black ring, ribbed clear cover, white source."""
    m = Mesh()
    d = -.021
    lathe(m, PAINT, [(DISH_R - .0002, -.004), (.0985, -.0060), (.0915, -.0145), (.0800, -.0210), (.0685, d - .003)], 44)
    lathe(m, GROMMET, [(.0700, d - .004), (.0692, d + .0052), (.0660, d + .0070), (.0570, d + .0052), (.0550, d - .010)], 40)
    lathe(m, GLOSS, [(.0552, d - .009), (0, d - .013)], 28)
    for i in range(9):
        x = (i - 4) * .0108
        h = math.sqrt(.0525 ** 2 - x * x)
        P = []
        for y in (-h, h):
            P += [(x - .0030, y, d - .0085), (x - .0013, y, d - .0022), (x + .0013, y, d - .0022), (x + .0030, y, d - .0085)]
        m.add(P, [(j, j + 1, j + 5, j + 4) for j in range(3)], E_REV)
    lathe(m, CLEAR, [(.0553, d - .006), (.0545, d + .0015), (.034, d + .0058), (0, d + .0072)], 32)
    return m


def lamps():
    low = {}
    for name, m in (("Turn", lamp_turn()), ("TailStop", lamp_led("", lambda i: E_TAIL if i % 2 else E_STOP)), ("Stop", lamp_led("", lambda i: E_STOP)), ("Reverse", lamp_reverse())):
        low[name] = m
    for name, s, z in LAMPS:
        o = low[name].obj(f"Lamp_{name}_RL", seat(body_low, s, z))
        again(o, f"Lamp_{name}_RR", seat(body_low, -s, z))


def markers():
    m = Mesh()
    box(m, GROMMET, (.112, .050, .007), 0, 1, Matrix.Translation((0, 0, .0015)))
    box(m, RED, (.110, .048, .0125), .0045, 1, Matrix.Translation((0, 0, .0112)), taper=(.97, .91))
    box(m, REDBASE, (.102, .038, .002), 0, 1, Matrix.Translation((0, 0, .0080)))
    star = [(0, .013), (.0042, .0042), (.017, 0), (.0042, -.0042), (0, -.013), (-.0042, -.0042), (-.017, 0), (-.0042, .0042)]
    m.add([(0, 0, .0150)] + [(x, y, .0096) for x, y in star], [(0, (i + 1) % 8 + 1, i + 1) for i in range(8)], REFL)
    lathe(m, E_TAIL, [(.0040, .0142), (0, .0160)], 5)
    hs = HEAD
    o = None
    for i, (srf, s, z, rot) in enumerate(((hs, .149, 2.9085, 0), (hs, -.011, 2.9105, 0), (hs, -.170, 2.9080, 0), (body, 1.052, 2.733, 0), (body, -1.080, 2.733, 0))):
        xf = seat(srf, s, z)
        name = ("Marker_Rear_1", "Marker_Rear_2", "Marker_Rear_3", "Marker_Rear_L", "Marker_Rear_R")[i]
        o = m.obj(name, xf) if o is None else again(o, name, xf)


def stop_bar():
    """The long thin lamp low on the upper door: the high centre stop lamp, which stands off the door like a pull bar."""
    m = Mesh()
    box(m, BLACK, (.486, .024, .022), .004, 1, Matrix.Translation((0, 0, .015)))
    box(m, BLACK, (.030, .020, .012), 0, 1, Matrix.Translation((-.225, 0, .001)))
    box(m, BLACK, (.030, .020, .012), 0, 1, Matrix.Translation((.225, 0, .001)))
    box(m, REDBASE, (.456, .013, .004), 0, 1, Matrix.Translation((-.006, .0008, .0272)))
    box(m, BARRED, (.462, .0185, .014), .004, 2, Matrix.Translation((-.006, .0008, .0268)))
    for i in range(14):
        x, y = -.006 + (i - 6.5) * .0325, .0008
        m.add([(x - .008, y, .0290), (x, y - .005, .0290), (x + .008, y, .0290), (x, y + .005, .0290), (x, y, .0312)], [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], E_STOP)
    m.obj("StopLamp_High", seat(body, .017, 1.762))


# ------------------------------------------------------------------ sign

SIGNBOX = mats.get("VehicleInterior | rear sign housing", base=(.0115, .0122, .0145), rough=.60)


def sign():
    x0, x1, z0 = SIGN["x0"], SIGN["x1"], SIGN["z0"]
    cx, w = (x0 + x1) / 2, x1 - x0
    # the housing hangs upright behind the window
    yb = float(skin.rear_y(cx, 2.80)) - .030
    lean = rad(4)
    M0 = Matrix.Translation((cx, yb, 2.785)) @ Matrix.Rotation(lean, 4, "X") @ Matrix(((-1, 0, 0, 0), (0, 0, 1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
    h = Mesh()
    H = .366
    # frame around the board, built as one ring with a stepped inner edge
    def ring(hw, hh, r, z):
        p = rounded([(-hw, -hh, r), (hw, -hh, r), (hw, hh, r), (-hw, hh, r)], 3)
        return np.column_stack([p, np.full(len(p), z)])
    bh, bw, by = .118, .268, .020
    rr = [ring(w / 2 + .014, H / 2 + .010, .03, -.010), ring(w / 2 + .010, H / 2 + .006, .03, .0), ring(bw + .012, bh + .012, .008, .001), ring(bw + .004, bh + .004, .006, -.004), ring(bw, bh, .005, -.016)]
    n = len(rr[0])
    V = np.vstack(rr)
    V[2 * n:, 1] += by
    # the top of the housing follows the crown, 14 mm under the roof
    for i in range(2 * n):
        c = M0 @ Vector(V[i])
        V[i, 1] -= max(0, c.z - (float(skin.roof_z(c.x, c.y)) - (.014 if i < n else .017)))
    h.add(V, [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(len(rr) - 1) for i in range(n)], SIGNBOX)
    # sloping sill below the board, with two screws
    q = [(-H / 2 - .006, .028), (-H / 2 + .012, .031), (-H / 2 + .062, .010), (-H / 2 + .066, .004), (-H / 2 + .066, -.004), (-H / 2 - .006, -.004)]
    hx = w / 2 - .010
    P = [(-hx, y, z) for y, z in q] + [(hx, y, z) for y, z in q]
    k = len(q)
    h.add(P, [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)] + [tuple(range(k))[::-1], tuple(range(k, 2 * k))], SIGNBOX)
    for x in (-.19, .16):
        a = math.atan2(.021, .050)
        lathe(h, CHROME, [(.0050, -.001), (.0045, .0018), (0, .0026)], 8, Matrix.Translation((x, -H / 2 + .036, .0205)) @ Matrix.Rotation(-a, 4, "X"))
    h.obj("sign_rear_housing", M0)
    b = Mesh()
    b.add([(-bw, -bh, 0), (bw, -bh, 0), (bw, bh, 0), (-bw, bh, 0)], [(0, 1, 2, 3)], mats.get("VehicleInterior | sign board, diodes off", base=(.016, .0135, .0095), rough=.5))
    o = b.obj("DestSign_Rear", M0 @ Matrix.Translation((0, by, -.0150)), uv=False)
    uv = o.data.uv_layers.new(name="UVMap")
    for i, c in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        uv.data[i].uv = c
    # a black mask just in front of the board leaves one small square per diode, so any text the game draws shows as dots
    d = Mesh()
    nx, ny, w2 = 44, 18, .0021
    px, py = 2 * bw / nx, 2 * bh / ny
    for i in range(nx + 1):
        x = -bw + i * px
        d.add([(x - w2, -bh, 0), (x + w2, -bh, 0), (x + w2, bh, 0), (x - w2, bh, 0)], [(0, 1, 2, 3)], GLOSS)
    for j in range(ny + 1):
        y = -bh + j * py
        d.add([(-bw, y - w2, .0010), (bw, y - w2, .0010), (bw, y + w2, .0010), (-bw, y + w2, .0010)], [(0, 1, 2, 3)], GLOSS)
    d.obj("sign_rear_mask", M0 @ Matrix.Translation((0, by, -.0135)))
    g = Mesh()
    g.add([(-bw, -bh, 0), (bw, -bh, 0), (bw, bh, 0), (-bw, bh, 0)], [(0, 1, 2, 3)], mats.get("VehicleGlass | sign cover", base=(.05, .05, .055), rough=.05))
    g.obj("sign_rear_glass", M0 @ Matrix.Translation((0, by, -.0050)))


# ------------------------------------------------------------------ small hardware

def hardware(low):
    # quarter-turn locks
    m = Mesh()
    lathe(m, CHROME, [(.0155, -.002), (.0149, .0024), (.0112, .0028), (.0102, .0002)], 12)
    lathe(m, GROMMET, [(.0103, .0004), (.0040, .0004)], 8)
    lathe(m, STEEL, [(.0062, .0002), (.0057, .0020), (0, .0022)], 8)
    o = None
    for name, srf, s, z in (("UL", body, 1.040, 2.653), ("UR", body, -1.046, 2.653), ("ML", body, .998, 1.820), ("MR", body, -.990, 1.820), ("LL", low, .930, .998), ("LR", low, -.922, .996)):
        xf = seat(srf, s, z, spin=.6)
        o = m.obj("lock_" + name, xf) if o is None else again(o, "lock_" + name, xf)
    # blank covers in the four unused lamp holes (street side only, photo E)
    m = Mesh()
    lathe(m, PAINT, [(.0600, -.0135), (.0555, -.0130), (.0530, -.0112), (0, -.0100)], 20)
    o = None
    for i, (s, z) in enumerate(CAPS):
        xf = seat(body, s, z)
        o = m.obj(f"blank_cover_{i + 1}", xf) if o is None else again(o, f"blank_cover_{i + 1}", xf)
    # red reflectors
    m = Mesh()
    box(m, REFLEX, (.038, .106, .006), .0016, 1, Matrix.Translation((0, 0, .0022)))
    o = None
    for i, (s, z) in enumerate(((1.196, 1.006), (-1.196, 1.006), (float(side_s(5.921, .853)), .853), (-float(side_s(5.921, .853)), .853))):
        xf = seat(body_low, s, z)
        name = ("reflector_rear_L", "reflector_rear_R", "reflector_side_L", "reflector_side_R")[i]
        o = m.obj(name, xf) if o is None else again(o, name, xf)
    # plate: blank white, pressed edge, two bolts
    x, z = PLATE
    xf = seat(low, x, z, lift=-.0100)
    m = Mesh()
    W = mats.get("VehicleLiveryWhite | plate blank", base=(.74, .75, .74), rough=.35)
    def ring(d, zz):
        hw, hh = .1525 - d, .0765 - d
        p = rounded([(-hw, -hh, .012 - d), (hw, -hh, .012 - d), (hw, hh, .012 - d), (-hw, hh, .012 - d)], 3)
        return np.column_stack([p, np.full(len(p), zz)])
    rr = [ring(0, .0015), ring(.0001, .0032), ring(.0030, .0044), ring(.0060, .0032)]
    n = len(rr[0])
    m.add(np.vstack(rr), [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(3) for i in range(n)] + [tuple(range(3 * n, 4 * n))], W)
    for bx in (-.089, .089):
        lathe(m, STEEL, [(.0062, .0030), (.0058, .0062), (.0030, .0070), (0, .0070)], 8, Matrix.Translation((bx, .058, 0)))
    m.obj("plate_rear_blank", xf)
    e = bpy.data.objects.new("Plate_Rear", None)
    COL.objects.link(e)
    e.empty_display_size = .1
    p = xf @ Vector((0, 0, .0036))
    e.matrix_world = Matrix.Translation(p)
    # lamp hood over the plate
    m = Mesh()
    P, nu, nw = [], 11, 4
    pw = lambda t, k: math.copysign(abs(t) ** k, t)  # noqa: E731
    for j in range(nw):
        w = (pi / 2) * j / (nw - 1)
        k, dep = math.cos(w) ** .55 if j < nw - 1 else 0.0, math.sin(w) ** .75
        k = .30 + .70 * k
        for i in range(nu):
            u = pi * i / (nu - 1)
            P.append((.066 * pw(math.cos(u), .55) * k, .064 * pw(math.sin(u), .60) * k * (1 - .10 * dep), .054 * dep))
    F = [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nw - 1) for i in range(nu - 1)]
    k = len(P)
    P.append((0, .0, .054))
    F += [(k - nu + i, k - nu + i + 1, k) for i in range(nu - 1)]
    m.add(P, F, BLACK)
    box(m, CLEAR, (.070, .008, .026), .002, 1, Matrix.Translation((0, .006, .026)))
    box(m, BLACK, (.112, .006, .046), .001, 1, Matrix.Translation((0, .012, .024)))
    m.obj("plate_lamp_hood", seat(low, x + .004, 1.0935))
    # rubber pull latch at the foot of the lower door
    m = Mesh()
    box(m, BLACK, (.062, .017, .020), .003, 1, Matrix.Translation((.025, 6.074, .7965)) @ Matrix.Rotation(pi / 2, 4, "X"))
    box(m, RUBBER, (.052, .008, .062), .003, 1, Matrix.Translation((.030, 6.108, .779)) @ Matrix.Rotation(rad(70), 4, "X"))
    m.obj("door_latch")


# ------------------------------------------------------------------ bumper

def bumper():
    b = Bumper()
    T = b.t[-1]
    ts = [b.t_of_z(z) for z in (.766, .752, .733, .708, .680, .53, .508, .495, .487)]
    end = b.side_s(5.905)

    def joint(sg, n=12):
        """Upright cut between the middle and the end cap."""
        return np.column_stack([np.full(n, sg * .735), np.linspace(.004, T, n)])

    ze = [b.t_of_z(z) for z in (.584, .580, .575)]
    a = b.X0 - b.RC
    half = [.25, .5, .7, .728, .742, .79, .842, .90, 1.05, 1.18] + list(np.linspace(a, a + b.RC * pi / 2, 4)) + [1.36, 1.45, 1.53]
    xs = np.array([-x for x in half[::-1]] + [0] + half)
    lines = [np.column_stack([xs, np.full(len(xs), t)]) for t in ts]
    lip = xs[np.abs(xs) < .8425]
    lines += [np.column_stack([lip, np.full(len(lip), t)]) for t in ze]
    for s in np.linspace(a, a + b.RC * pi / 2, 4):
        for g in (1, -1):
            lines.append(np.column_stack([np.full(6, g * s), np.linspace(0, T, 6)]))
    # rounded ends of the lower lip
    for k in (0, .0035, .007):
        zz = np.concatenate([np.linspace(.50, .53, 3), .535 + (.048 - k) * np.sin(np.linspace(0, pi / 2, 6))])
        xx = np.concatenate([np.full(3, .89 - k), .89 - .048 + (.048 - k) * np.cos(np.linspace(0, pi / 2, 6))])
        for g in (1, -1):
            lines.append(np.column_stack([g * xx, [b.t_of_z(z) for z in zz]]))
    g = .0018
    jl, jr = joint(1), joint(-1)
    st = lambda q, d: (.032 if a - .02 < abs(q[0]) < a + .11 else .2) if d[0] > .5 else (.017 if q[1] < b.t_of_z(.69) or q[1] > b.t_of_z(.53) else .06)  # noqa: E731
    bot = np.column_stack([np.linspace(jl[-1, 0] - g, jr[-1, 0] + g, 9), np.full(9, T)])
    top = np.column_stack([np.linspace(jr[0, 0] + g, jl[0, 0] - g, 9), np.full(9, .004)])
    mid = np.vstack([jl - [g, 0], bot[1:-1], (jr + [g, 0])[::-1], top[1:-1]])
    m = Mesh()
    panel(m, b, BUMP, mid, [], lines, r=.0022, ret=.014, seg=1, step=st, clear=.005)
    m.obj("tail_bumper_middle")
    for sg, n in ((1, "L"), (-1, "R")):
        o = np.vstack([(joint(1) + [g, 0]), [(s, T) for s in np.linspace(.90, end, 6)], [(end, t) for t in np.linspace(T, .004, 9)[1:-1]], [(s, .004) for s in np.linspace(end, .90, 6)]])
        m = Mesh()
        panel(m, b, BUMP, o * [sg, 1], [], lines, r=.0035, ret=.030, step=st, clear=.005)
        p, nn, _, dv = frames(b, [[sg * b.side_s(5.975), b.t_of_z(.535)]])
        xf = np.eye(4)
        xf[:3, 2], xf[:3, 1] = nn[0], _unit(-dv[0])
        xf[:3, 0], xf[:3, 3] = np.cross(xf[:3, 1], nn[0]), p[0]
        lathe(m, STEEL, [(.0085, -.001), (.0080, .0022), (.0045, .0034), (0, .0034)], 10, Matrix(xf.tolist()))
        m.obj("tail_bumper_end_" + n)


# ------------------------------------------------------------------ what lies behind the grilles

def bay():
    m = Mesh()
    def quad(a, b, c, d, mat=DARK):
        m.add([a, b, c, d], [(0, 1, 2, 3)], mat)
    X, y0, y1 = 1.215, 5.615, 6.035
    z0, z1 = .500, 2.80
    # closed dark box, faces inward
    quad((-X, y0, z0), (-X, y0, z1), (X, y0, z1), (X, y0, z0))
    xs = np.linspace(-1.20, 1.20, 9)
    P = [(x, y, float(skin.roof_z(x, y)) - .030) for y in (y0, y1 - .085) for x in xs]
    m.add(P, [(i, i + 9, i + 10, i + 1) for i in range(8)], DARK)
    P = [(x, y0, z) for z in (z1 - .02, 0) for x in xs]
    P[9:] = [(x, y0, float(skin.roof_z(x, y0)) - .030) for x in xs]
    m.add(P, [(i, i + 9, i + 10, i + 1) for i in range(8)], DARK)
    # floor pan, two sided: seen from the road and from inside
    box(m, DARK, (2 * X, y1 - y0 + .06, .012), .002, 1, Matrix.Translation((0, (y0 + y1) / 2 + .03, .497)))
    # flat backing behind the lower door, so the gaps stay dark
    box(m, DARK, (2.05, .010, .980), 0, 1, Matrix.Translation((0, 5.990, 1.265)))
    # strips behind the open joints of the corner panels
    for sg in (1, -1):
        s2 = float(side_s(5.600, 1.7))
        for S, Z in (((.99, 1.16, 1.24, 1.32, 1.42, s2), (1.655, 1.740)), ((float(side_s(5.935, 1.1)), float(side_s(5.865, 1.1))), (.80, 1.40)), ((float(side_s(5.90, 1.37)), s2), (1.340, 1.405))):
            q = np.array([(sg * s, z) for z in Z for s in S])
            P, N, _, _ = frames(body, q)
            k = len(S)
            m.add(P - N * .030, [(i, i + 1, i + 1 + k, i + k) for i in range(k - 1)], DARK, N)
    box(m, DARK, (2.30, .050, .012), 0, 1, Matrix.Translation((0, 6.020, .772)))
    m.obj("engine_bay_box")
    c = Mesh()
    CORE = mats.get("VehicleMetalCast | radiator core", base=(.085, .083, .078), rough=.62)
    # radiator behind the header: tanks, tubes and fins
    yc = 5.930
    box(c, CORE, (1.12, .016, .34), 0, 1, Matrix.Translation((.33, yc - .016, 2.745)))
    for i in range(13):
        x = -.20 + i * .085
        box(c, CORE, (.0065, .012, .34), 0, 1, Matrix.Translation((x, yc - .003, 2.745)))
    box(c, CAST, (1.18, .05, .035), .006, 1, Matrix.Translation((.33, yc - .010, 2.593)))
    # fan shroud and fan seen through the lower slots
    xf = Matrix.Translation((.33, yc + .004, 2.735)) @ Matrix.Rotation(-pi / 2, 4, "X")
    lathe(c, BLACK, [(.158, -.002), (.155, .018), (.147, .004)], 18, xf)
    lathe(c, BLACK, [(.036, -.002), (.034, .014), (0, .018)], 9, xf)
    for i in range(7):
        a = 2 * pi * i / 7
        R = xf @ Matrix.Rotation(a, 4, "Z")
        c.add([(.032, -.018, .004), (.146, -.030, .003), (.146, .026, .013), (.032, .016, .013)], [(0, 1, 2, 3)], BLACK, None, R)
    # pipes
    tube(c, RUBBER, [(-.30, 5.80, 2.62), (-.26, 5.88, 2.62), (-.18, 5.905, 2.60), (.05, 5.905, 2.595), (.30, 5.91, 2.60)], .021, 6)
    tube(c, STEEL, [(.98, 5.75, 2.55), (.93, 5.90, 2.62), (.90, 5.93, 2.72), (.905, 5.93, 2.86)], .013, 6)
    tube(c, RUBBER, [(1.02, 5.80, 2.40), (.985, 5.90, 2.50), (.955, 5.94, 2.64), (.95, 5.94, 2.84)], .018, 6)
    c.obj("engine_bay_radiator")


# ------------------------------------------------------------------ build

for sd in (1, -1):
    corner_upper(sd)
    corner_lower(sd)
header()
door_upper()
LOW = door_lower()
lamps()
markers()
stop_bar()
sign()
hardware(LOW)
bumper()
bay()
print("OBJECT TRIANGLES")
for o in sorted(COL.objects, key=lambda o: o.name):
    if o.type == "MESH":
        o.data.calc_loop_triangles()
        print(f"  {len(o.data.loop_triangles):6d} {o.name}")
stage.save_part("tail")

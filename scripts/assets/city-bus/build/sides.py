"""Both side walls of the bus: skins with real joints, windows, arches, wells, grille, skirts, hatches, lamps, underbody.

Everything on a wall is drawn in "wall space" (y along the bus, z up, d out of the wall in metres, 0 = X 1.298) and is made
of three things: panels (triangulated sheets with rolled edges), sweeps (a profile run along a path) and caps.
A profile is a list of (t, d): t runs from the path to its inside, d is the height off the wall. Millimetres in profiles.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import skin  # noqa: E402
import stage  # noqa: E402

L = skin.L
HW = skin.HW
UV = 1 / 8.0  # one UV unit is 8 m, the same on every mesh
SMOOTH = math.radians(42)

FRONT, TAIL = -5.83, 5.59
ENGINE_END = 5.8965  # the engine side doors reach round to here below DOOR_TOP (photos E, A, C; same line as build/tail.py)
OUTFIT_HAS_IT = True  # `outfit` also builds the front and middle band lamps, the kneel lamp, both door switches and the round cover
BELT, RAIL_LOW, RAIL_TOP, TOP = 1.2465, 2.396, 2.432, 2.83
WIN_D = -.002  # the window band sits 2 mm inside the lower panels
TRANSOM = L["windows"]["transom_centre_z"]
D_F, D_R = L["doors"]["front"], L["doors"]["rear"]
# the joint with the nose mask leans back above the belt (measured by `front` in photos A, B and C; same table as build/front.py)
_seam = skin._mono([1.45, 1.60, 1.73, 1.87, 2.00, 2.11, 2.23, 2.36, 2.44, 2.59, 2.667, 2.717, 2.758, 2.789, 2.815, 2.83],
                   [-5.832, -5.820, -5.807, -5.791, -5.775, -5.758, -5.735, -5.706, -5.680, -5.626, -5.586, -5.553, -5.509, -5.465, -5.418, -5.38])


def nose(zs, gap=.0035):
    return [(float(_seam(z)) + gap if z > 1.45 else -5.832 + gap, float(z)) for z in zs]



stage.new()
COL = bpy.data.collections.new("sides")
bpy.context.scene.collection.children.link(COL)

ALU = lambda: mats.get("VehicleBrushed | window frame", rough=.46)  # noqa: E731
RUB = lambda: mats.get("VehicleRubberSeal")  # noqa: E731
BLK = lambda: mats.get("VehicleTrimBlack")  # noqa: E731
UND = lambda: mats.get("VehicleUnderbody")  # noqa: E731
PAINT = mats.paint
STEEL = lambda: mats.get("VehicleSteel")  # noqa: E731


def skirt(y):
    r = L["skirt"]["rise"]
    return np.interp(y, [FRONT, *[p[0] for p in r]], [L["ends"]["skirt_z"], *[p[1] for p in r]])


# ---------------------------------------------------------------- mesh builder
class Mesh:
    """Collects patches. Each patch keeps its own vertices, normals and flat UVs; vertices are welded at the end."""

    def __init__(self, name, wall=1, local=None):
        self.name, self.s, self.local, self.p = name, wall, local, []

    def world(self, q, n):
        q, n = np.asarray(q, float), np.asarray(n, float)
        if self.local is not None:  # a shared window: X = d, Y = local y, Z = z
            return np.column_stack([q[:, 2], q[:, 0], q[:, 1]]), np.column_stack([n[:, 2], n[:, 0], n[:, 1]])
        return np.column_stack([self.s * (HW + q[:, 2]), q[:, 0], q[:, 1]]), np.column_stack([self.s * n[:, 2], n[:, 0], n[:, 1]])

    def add(self, q, n, uv, faces, mat, world=False):
        if world:
            v, n = np.asarray(q, float), np.asarray(n, float)
        else:
            v, n = self.world(q, n)
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        self.p.append((v, n, np.asarray(uv, float), [tuple(f) for f in faces], mat))

    def build(self, location=(0, 0, 0), turn=False):
        # shelves of patches, sorted by height, so no two overlap
        box = [(uv.min(0), np.ptp(uv, axis=0)) for _, _, uv, _, _ in self.p]
        area = sum(float(s[0] * s[1]) for _, s in box)
        width = max(max(float(s[0]) for _, s in box), math.sqrt(area) * 1.1)
        at, x, y, high = {}, 0.0, 0.0, 0.0
        for i in sorted(range(len(box)), key=lambda i: -box[i][1][1]):
            w, h = box[i][1]
            if x + w > width + 1e-6 and x > 0:
                x, y, high = 0.0, y + high + .012, 0.0
            at[i] = np.array([x, y]) - box[i][0]
            x += w + .012
            high = max(high, h)
        index, verts, faces, fmat, ln, luv, slots = {}, [], [], [], [], [], []
        for i, (v, n, uv, fs, mat) in enumerate(self.p):
            if mat not in slots:
                slots.append(mat)
            ids = []
            for p in v:
                k = tuple(np.round(p * 2e5).astype(int))
                if k not in index:
                    index[k] = len(verts)
                    verts.append(tuple(map(float, p)))
                ids.append(index[k])
            uv = (uv + at[i]) * UV
            for f in fs:
                g = [ids[j] for j in f]
                keep = [j for j in range(len(g)) if g[j] != g[j - 1]]
                if len(set(g[j] for j in keep)) < 3:
                    continue
                f = [f[j] for j in keep]
                a, b, c = v[f[0]], v[f[1]], v[f[2]]
                m = np.cross(b - a, c - a) if len(f) == 3 else np.cross(v[f[2]] - a, v[f[3]] - b)
                if np.linalg.norm(m) < 2e-9:
                    continue
                if m @ n[f].sum(0) < 0:
                    f = f[::-1]
                faces.append([ids[j] for j in f])
                fmat.append(slots.index(mat))
                ln.extend(n[j] for j in f)
                luv.extend(uv[j] for j in f)
        used = sorted({i for f in faces for i in f})
        new = {o: k for k, o in enumerate(used)}
        me = bpy.data.meshes.new(self.name)
        me.from_pydata([verts[i] for i in used], [], [[new[i] for i in f] for f in faces])
        for m in slots:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", fmat)
        me.polygons.foreach_set("use_smooth", [True] * len(faces))
        lay = me.uv_layers.new(name="UVMap")
        lay.data.foreach_set("uv", np.asarray(luv, "f").ravel())
        me.normals_split_custom_set([tuple(map(float, v)) for v in ln])
        me.update()
        return place(self.name, me, location, turn)


def place(name, me, location=(0, 0, 0), turn=False):
    o = bpy.data.objects.new(name, me)
    o.location = location
    if turn:
        o.rotation_euler = (0, 0, math.pi)
    COL.objects.link(o)
    return o


# ---------------------------------------------------------------- paths
def rounded(pts, radii, seg=10):
    """Polygon or polyline with its corners turned into arcs. radii: one number or one per point (0 keeps it sharp)."""
    pts = [np.array(p, float) for p in pts]
    radii = [radii] * len(pts) if isinstance(radii, (int, float)) else radii
    out = []
    for i, (p, r) in enumerate(zip(pts, radii)):
        if not r:
            out.append(p)
            continue
        a, b = pts[i - 1] - p, pts[(i + 1) % len(pts)] - p
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        half = math.acos(np.clip(a @ b, -1, 1)) / 2
        c = p + (a + b) / np.linalg.norm(a + b) * r / math.sin(half)
        p0, p1 = p + a * r / math.tan(half), p + b * r / math.tan(half)
        t0, t1 = math.atan2(*(p0 - c)[::-1]), math.atan2(*(p1 - c)[::-1])
        d = (t1 - t0 + math.pi) % (2 * math.pi) - math.pi
        k = max(2, round(seg * abs(d) / (math.pi / 2)))
        out += [c + r * np.array([math.cos(t0 + d * j / k), math.sin(t0 + d * j / k)]) for j in range(k + 1)]
    return out


class Path2:
    """Points with an inside. at(t) moves every point t to the inside; corners sharper than SMOOTH get mitred, hard-shaded edges."""

    def __init__(self, pts, closed=True, step=None):
        p = [np.array(q, float) for q in pts]
        p = [q for i, q in enumerate(p) if i == 0 or np.linalg.norm(q - p[i - 1]) > 1e-6]
        if closed and np.linalg.norm(p[0] - p[-1]) < 1e-6:
            p.pop()
        if closed:
            q = np.array(p)
            if (q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum() < 0:
                p = p[::-1]
        if step:
            r = []
            for i in range(len(p) - (0 if closed else 1)):
                a, b = p[i], p[(i + 1) % len(p)]
                k = max(1, math.ceil(np.linalg.norm(b - a) / step - .01))
                r += [a + (b - a) * j / k for j in range(k)]
            p = r + ([] if closed else [p[-1]])
        self.closed, self.a = closed, np.array(p)
        n = len(p)
        e = np.roll(self.a, -1, 0) - self.a
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        out = np.column_stack([e[:, 1], -e[:, 0]])  # normal of the segment that leaves each point, to the outside
        prev = np.roll(out, 1, 0)
        if not closed:
            prev[0], out[-1] = out[0], out[-2]
        dot = np.clip((prev * out).sum(1), -1, 1)
        self.b = (prev + out) / np.maximum(1 + dot, .2)[:, None]
        soft = np.arccos(dot) < SMOOTH
        mid = (prev + out) / np.maximum(np.linalg.norm(prev + out, axis=1, keepdims=True), 1e-9)
        self.n_in = np.where(soft[:, None], mid, prev)
        self.n_out = np.where(soft[:, None], mid, out)
        self.n = n
        self.len = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(self.a, -1, 0) - self.a, axis=1))])

    def at(self, t):
        return self.a - t * self.b

    def segs(self):
        return [(i, (i + 1) % self.n) for i in range(self.n if self.closed else self.n - 1)]


def sweep(m, path, prof, mat, mm=True, d0=0.0):
    """Run a profile along a path. prof: [(t, d), ...]. Points turning less than SMOOTH shade as one curve."""
    q = np.array(prof, float) * (.001 if mm else 1)
    e = np.diff(q, axis=0)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    k = len(e)
    nn = np.column_stack([-e[:, 1], e[:, 0]])  # (inside, out) parts of each strip's normal; a rising edge faces outside
    a, b = nn.copy(), nn.copy()
    for i in range(k - 1):
        if math.acos(np.clip(nn[i] @ nn[i + 1], -1, 1)) < SMOOTH:
            v = nn[i] + nn[i + 1]
            b[i] = a[i + 1] = v / np.linalg.norm(v)
    vl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    rows = [path.at(t) for t, _ in q]
    P, N, T, F = [], [], [], []
    for i in range(k):
        for j, (u, w) in enumerate(path.segs()):
            c = len(P)
            for (r, nv), (idx, nh, ul) in (((i, a[i]), (u, path.n_out[u], path.len[j])), ((i, a[i]), (w, path.n_in[w], path.len[j + 1])),
                                           ((i + 1, b[i]), (w, path.n_in[w], path.len[j + 1])), ((i + 1, b[i]), (u, path.n_out[u], path.len[j]))):
                P.append((*rows[r][idx], q[r, 1] + d0))
                N.append((-nv[0] * nh[0], -nv[0] * nh[1], nv[1]))
                T.append((ul, vl[r]))
            F.append((c, c + 1, c + 2, c + 3))
    m.add(P, N, T, F, mat)


def cap(m, path, t, d, mat, face=1, dome=0.0):
    """Close a convex path at inside offset t and height d. dome lifts the centre."""
    p = path.at(t)
    n = len(p)
    if not dome:
        m.add(np.column_stack([p, np.full(n, d)]), [(0, 0, face)] * n, p, [(0, i, i + 1) for i in range(1, n - 1)], mat)
        return
    c = p.mean(0)
    rings, r = [(1, 0), (.72, .52), (.38, .87)], np.linalg.norm(p - c, axis=1).mean()
    P, N, T, F = [], [], [], []
    for s, h in rings:
        for q, b in zip(p, path.n_out):
            P.append((*(c + (q - c) * s), d + dome * h))
            k = 2 * dome * s / r
            N.append((b[0] * k, b[1] * k, 1))
            T.append(c + (q - c) * s)
    P.append((*c, d + dome))
    N.append((0, 0, 1))
    T.append(c)
    for i in range(len(rings) - 1):
        F += [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for j in range(n)]
    F += [(2 * n + j, 2 * n + (j + 1) % n, 3 * n) for j in range(n)]
    m.add(P, N, T, F, mat)


# ---------------------------------------------------------------- sheets
rng = np.random.default_rng(8628)
_k = [(2 * math.pi / w * math.cos(a), 2 * math.pi / w * math.sin(a), f) for w, a, f in zip(rng.uniform(.42, 1.5, 9), rng.uniform(-.9, .9, 9) + (rng.integers(0, 2, 9) * math.pi / 2), rng.uniform(0, 6.28, 9))]


def wave(y, z, amp):
    """The slight oil-canning of a big bonded sheet: under half a millimetre, with its exact slope."""
    w = gy = gz = 0
    for a, b, f in _k:
        w = w + np.sin(a * y + b * z + f)
        gy, gz = gy + a * np.cos(a * y + b * z + f), gz + b * np.cos(a * y + b * z + f)
    return amp * w / 9, amp * gy / 9, amp * gz / 9


def inside(p, loops):
    r = np.zeros(len(p), bool)
    for q in loops:
        a, b = q, np.roll(q, -1, 0)
        for (y0, z0), (y1, z1) in zip(a, b):
            hit = (z0 > p[:, 1]) != (z1 > p[:, 1])
            with np.errstate(divide="ignore", invalid="ignore"):
                r ^= hit & (p[:, 0] < (y1 - y0) * (p[:, 1] - z0) / (z1 - z0) + y0)
    return r


def clear(p, loops, d):
    ok = np.ones(len(p), bool)
    for q in loops:
        for a, b in zip(q, np.roll(q, -1, 0)):
            e = b - a
            t = np.clip(((p - a) @ e) / max(e @ e, 1e-12), 0, 1)
            ok &= np.linalg.norm(p - a - t[:, None] * e, axis=1) > d
    return ok


def panel(m, outer, holes=(), d=0.0, amp=.0011, bev=.0015, ret=.013, mat=None, grid=.27, slope=None, edges=True):
    """A sheet with rolled edges. outer and holes are point lists. slope = (y0, d0, y1, d1) tilts the sheet along the bus."""
    mat = mat or PAINT()
    loops = [Path2(outer, step=.32)] + [Path2(h, step=.32) for h in holes]
    into = [1] + [-1] * len(holes)  # the metal is inside the outline and outside the holes
    flat = [p.at(bev * s) if edges else p.a for p, s in zip(loops, into)]

    def lift(p):
        w, gy, gz = wave(p[:, 0], p[:, 1], amp)
        h = d + w
        if slope:
            y0, d0, y1, d1 = slope
            h = h + d0 + (d1 - d0) * (p[:, 0] - y0) / (y1 - y0)
            gy = gy + (d1 - d0) / (y1 - y0)
        return h, np.column_stack([-gy, -gz, np.ones(len(p))])

    lo, hi = flat[0].min(0), flat[0].max(0)
    ny, nz = max(1, round((hi[0] - lo[0]) / grid)), max(1, round((hi[1] - lo[1]) / grid))
    g = np.array([(lo[0] + (hi[0] - lo[0]) * (i + .5) / ny, lo[1] + (hi[1] - lo[1]) * (j + .5) / nz) for i in range(ny) for j in range(nz)])
    g = g[inside(g, flat)]
    g = g[clear(g, flat, grid * .33)] if len(g) and amp else g[:0]
    pts, con, base = [], [], 0
    for q in flat:
        pts += [Vector(v) for v in q]
        con += [(base + i, base + (i + 1) % len(q)) for i in range(len(q))]
        base += len(q)
    pts += [Vector(v) for v in g]
    v, _, tri, *_ = delaunay_2d_cdt(pts, con, [], 0, 1e-7)
    v = np.array([tuple(p) for p in v])
    tri = np.array(tri)
    tri = tri[inside(v[tri].mean(1), flat)]
    h, n = lift(v)
    m.add(np.column_stack([v, h]), n, v, tri, mat)
    if not edges:
        return
    for p, s in zip(loops, into):
        prof = [(bev, 0, 0), (0, -bev, 1), (0, -ret, 1)]
        rows = []
        for t, dd, out in prof:
            q = p.at(t * s)
            hh, nn = lift(q)
            rows.append((q, hh + dd, nn, out))
        P, N, T, F = [], [], [], []
        vl = [0, bev * 1.5, bev * .5 + ret]
        for i in range(2):
            for j, (u, w) in enumerate(p.segs()):
                c = len(P)
                for r, k, nh, ul in ((i, u, p.n_out[u], p.len[j]), (i, w, p.n_in[w], p.len[j + 1]), (i + 1, w, p.n_in[w], p.len[j + 1]), (i + 1, u, p.n_out[u], p.len[j])):
                    q, hh, nn, out = rows[r]
                    P.append((*q[k], hh[k]))
                    e = np.array([*(s * nh), 0.0])
                    f = nn[k] / np.linalg.norm(nn[k])
                    N.append(e * out + f * math.sqrt(max(0, 1 - out * out)))
                    T.append((ul, vl[r]))
                F.append((c, c + 1, c + 2, c + 3))
        m.add(P, N, T, F, mat)


def rect(y0, y1, z0, z1):
    return [(y0, z0), (y1, z0), (y1, z1), (y0, z1)]


# ---------------------------------------------------------------- solids in bus space
def solid(m, x, y, z, mat, skip=()):
    """Plain box. skip: faces to leave out, of "x-", "x+", "y-", ..."""
    lo, hi = np.array([x[0], y[0], z[0]], float), np.array([x[1], y[1], z[1]], float)
    for ax in range(3):
        for s, w in ((-1, lo), (1, hi)):
            if "xyz"[ax] + "-+"[s > 0] in skip:
                continue
            u, v = [i for i in range(3) if i != ax]
            P, T = [], []
            for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                p = np.empty(3)
                p[ax], p[u], p[v] = w[ax], (lo, hi)[a][u], (lo, hi)[b][v]
                P.append(p)
                T.append((p[u], p[v]))
            n = np.zeros(3)
            n[ax] = s
            m.add(P, [n] * 4, T, [(0, 1, 2, 3)], mat, world=True)


def tube(m, p0, p1, r, mat, n=16, ends=True, chamfer=.0):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    a = (p1 - p0) / np.linalg.norm(p1 - p0)
    u = np.cross(a, [0, 0, 1] if abs(a[2]) < .9 else [1, 0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(a, u)
    t = np.linspace(0, 2 * math.pi, n + 1)
    c = np.outer(np.cos(t), u) + np.outer(np.sin(t), w)
    e = a * chamfer
    P = np.vstack([p0 + e + c * r, p1 - e + c * r])
    h = np.linalg.norm(p1 - p0) - 2 * chamfer
    m.add(P, np.vstack([c, c]), np.vstack([np.column_stack([t * r, 0 * t]), np.column_stack([t * r, 0 * t + h])]), [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)], mat, world=True)
    for q, s in ((p0, -1), (p1, 1)):
        k = r - chamfer
        if chamfer:
            nn = c * .7071 + a * s * .7071
            m.add(np.vstack([q - e * s + c * r, q + c * k]), np.vstack([nn, nn]), np.vstack([np.column_stack([t * r, 0 * t]), np.column_stack([t * r, 0 * t + chamfer * 1.41])]), [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)], mat, world=True)
        if ends:
            m.add(q + c[:-1] * k, [a * s] * n, np.column_stack([np.cos(t[:-1]), np.sin(t[:-1])]) * k, [(0, i, i + 1) for i in range(1, n - 1)], mat, world=True)


# ---------------------------------------------------------------- windows
# profile of the main frame: a broad band, a groove, a raised lip beside the glass (photo A corner of R1, 5713 corner of L1)
BAND = [(0, -2), (0, 6.4), (2.4, 9.2), (14, 10.2), (28.4, 9.6), (29.6, 5.4)]
GROOVE = [(29.6, 5.4), (32.8, 5.4)]
LIP = [(32.8, 5.4), (34.2, 10.6), (38.5, 12.6), (43.6, 11.8), (46.6, 8.4), (47, 3)]
GASKET = [(47, 4.4), (51, 4.4), (53, 1)]
SASH = [(35.5, -1), (35.5, 7.4), (37.4, 10.4), (46, 10.8), (47.4, 6.6), (49.8, 6.6), (51.4, 11.6), (56, 12.6), (61, 9.8), (62, 3)]
SASH_GASKET = [(62, 4.4), (65.6, 4.4), (67.6, 1)]
PANE = [(0, -12), (0, -1.4), (1.4, 0), (13, 0), (14.4, -2.2), (20.5, -2.2), (22, -5.5)]
PANE_GASKET = [(22, -4.8), (25.2, -7)]
GLASS_D, GLASS_T, INNER_D = .0015, .006, -.060
JOINT = .0008


def shift(prof, dt=0.0, dd=0.0):
    return [(t + dt, d + dd) for t, d in prof]


def window_mesh(key, poly, radii, sash=False, slide=None, flip=False):
    """One window in its own space (y from its centre, z real). slide = (gap at the low-y end, gap at the high-y end)."""
    fr, gl = Mesh(f"Window_{key}_Frame", local=1), Mesh(f"Window_{key}_Glass", local=1)
    alu, rub, blk, glass = ALU(), RUB(), BLK(), mats.get("VehicleGlass")
    P = np.array(poly, float)
    y0, y1, z0, z1 = P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()
    J = 1.990  # the frame extrusion is made of two halves that meet here
    r = .11
    up = Path2(rounded([(y1, J + JOINT), (y1, z1), (y0, z1), (y0, J + JOINT)], [0, r, r, 0]), closed=False)
    low = [p for p in poly if p[1] < J - .2 or (p[1] < J and p[0] in (y0, y1) and p[1] != z0)]
    lowr = [radii[poly.index(p)] for p in low]
    # the low half runs from the low-y jamb round the bottom to the high-y jamb
    order = sorted(range(len(low)), key=lambda i: (low[i][0], low[i][1] if low[i][0] > 0 else -low[i][1]))
    low, lowr = [low[i] for i in order], [lowr[i] for i in order]
    down_pts = [(y0, J - JOINT), *low, (y1, J - JOINT)]
    down = Path2(rounded(down_pts, [0, *lowr, 0]), closed=False)

    def glass_pane(path_pts, d=GLASS_D):
        q = Path2(path_pts)
        cap(gl, q, 0, d, glass, 1)
        cap(gl, q, 0, d - GLASS_T, glass, -1)

    def clip(t, za, zb):
        """The window outline moved t inside, cut to a height range."""
        full = Path2(rounded(poly, radii))
        q = list(full.at(t))
        for lim, s in ((za, 1), (zb, -1)):
            out = []
            for a, b in zip(q, q[1:] + q[:1]):
                ia, ib = s * (a[1] - lim) >= 0, s * (b[1] - lim) >= 0
                if ia:
                    out.append(a)
                if ia != ib:
                    out.append(a + (b - a) * (lim - a[1]) / (b[1] - a[1]))
            q = out
        return q

    # --- upper half
    sweep(fr, up, BAND, alu)
    sweep(fr, up, GROOVE, rub)
    if slide is None:
        sweep(fr, up, LIP, alu)
        sweep(fr, up, GASKET, rub)
        sweep(fr, up, [(52.5, -3), (52.5, INNER_D * 1e3)], blk)
        glass_pane(clip(.050, 2.016, z1))
    else:
        sweep(fr, up, LIP[:-1] + [(47, 3), (48, -40)], alu)
        sweep(fr, up, [(48, -40), (48, INNER_D * 1e3)], blk)
    # --- lower half
    sweep(fr, down, BAND, alu)
    if sash:
        sweep(fr, down, [(29.6, 5.4), (30, .5), (36, .5)], rub)
    else:
        sweep(fr, down, GROOVE, rub)
        sweep(fr, down, LIP, alu)
        sweep(fr, down, GASKET, rub)
        sweep(fr, down, [(52.5, -3), (52.5, INNER_D * 1e3)], blk)
        glass_pane(clip(.050, z0, 1.960))
    # the dark filler under the joint of the two halves
    for a, b in ((y0 + .001, y0 + .046), (y1 - .046, y1 - .001)):
        cap(fr, Path2(rect(a, b, J - .004, J + .004)), 0, .004, rub)

    # --- transom
    a, b = y0 + .0465, y1 - .0465
    bar = Path2([(a, 0), (b, 0)], closed=False)  # inside is up; heights are given as real z below

    def rail(prof, mat):
        sweep(fr, bar, [(z * 1e3, d) for z, d in prof], mat)

    sill = 10 if slide is None else 9
    if slide is None:
        rail([(2.0205, 1), (2.019, 4), (2.0155, 4.4), (2.014, 3)][::-1], rub)
    if sash:
        rail([(1.9875, -2), (1.9885, 7), (1.991, sill), (2.009, sill), (2.0125, 7.5), (2.014, 2)], alu)
        rail([(1.983, 0), (1.9875, 0)], rub)
    else:
        rail([(1.9595, 1), (1.961, 3.6), (1.964, 3.4)], rub)
        rail([(1.964, 2), (1.965, 7), (1.968, 9.6), (1.984, 10), (1.9868, 5), (1.9908, 5), (1.993, sill), (2.009, sill), (2.0125, 7.5), (2.014, 2)], alu)
        if slide is None:
            rail([(1.963, -3), (1.963, INNER_D * 1e3)][::-1], blk)
            rail([(2.0165, -3), (2.0165, INNER_D * 1e3)], blk)
    if sash:
        q = [(y, z) for y, z in [(y0, 1.986 + .0355), *low, (y1, 1.986 + .0355)]]
        rr = [0, *lowr, 0]
        lp = Path2(rounded(q, rr))
        sweep(fr, lp, SASH, alu)
        sweep(fr, lp, SASH_GASKET, rub)
        sweep(fr, lp, [(67, -3), (67, INNER_D * 1e3)], blk)
        glass_pane(lp.at(.0645))
        # weep covers on the bottom rail
        for c in (-.33, -.28, .30, .35):
            cy = (y0 + y1) / 2 + c * (y1 - y0)
            w = Path2(rect(cy - .016, cy + .016, z0 + .0305, z0 + .0345))
            sweep(fr, w, [(0, .5), (0, 5.6), (.8, 6.4)], alu)
            cap(fr, w, .0008, .0064, alu)

    # --- sliding panes
    if slide is not None:
        lo_gap, hi_gap = slide
        ya, yb, zt, zb = y0 + .0485, y1 - .0485, z1 - .0485, 2.0165
        rail([(2.014, 2), (2.0145, -7), (2.0185, -7.6), (2.0185, -9), (2.0145, -9.6), (2.0145, -40)][::1], alu)
        rail([(2.0145, -40), (2.0145, INNER_D * 1e3)], blk)
        mid = (ya + yb) / 2
        half = (yb - ya) / 2 + .013
        rc = r - .0485
        fwd = (ya + lo_gap, ya + lo_gap + half)
        aft = (yb - hi_gap - half, yb - hi_gap)
        for (p0, p1), face, corner in ((fwd, -.010, 0), (aft, -.0235, 1)):
            q = [(p0, zb), (p1, zb), (p1, zt), (p0, zt)]
            pp = Path2(rounded(q, [0, 0, rc if corner else 0, 0 if corner else rc]))
            sweep(fr, pp, PANE, alu, d0=face)
            sweep(fr, pp, PANE_GASKET, rub, d0=face)
            sweep(fr, Path2(pp.a), [(22, -12.0), (0, -12.0)], alu, d0=face)
            glass_pane(pp.at(.0236), face - .006)
            # finger latch in the low outer corner
            c = p0 + .011 if not corner else p1 - .011
            w = Path2(rounded(rect(c - .007, c + .007, zb + .012, zb + .046), .003, 2))
            sweep(fr, w, [(0, 0), (0, 4.5), (1.5, 6)], blk, d0=face)
            cap(fr, w, .0015, face + .006, blk)
    return fr, gl


def driver_mesh(key, poly):
    """The driver's window: two tall sliding panes with a vertical meeting stile and a grip (photo C, bus 5713)."""
    fr, gl = Mesh(f"Window_{key}_Frame", local=1), Mesh(f"Window_{key}_Glass", local=1)
    alu, rub, blk, glass = ALU(), RUB(), BLK(), mats.get("VehicleGlass")
    P = np.array(poly)
    y0, y1, z0, z1 = P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()
    full = Path2(rounded(poly, .13, 11))
    sweep(fr, full, BAND, alu)
    sweep(fr, full, GROOVE, rub)
    sweep(fr, full, LIP[:-1] + [(47, 3), (48, -44)], alu)
    sweep(fr, full, [(48, -44), (48, INNER_D * 1e3)], blk)
    ya, yb, za, zb = y0 + .0485, y1 - .0485, z0 + .0485, z1 - .0485
    split, rc = ya + .575 * (yb - ya), .13 - .0485
    pro = [(0, -14), (0, -1.6), (1.6, 0), (15, 0), (16.5, -1.8), (25, -1.8), (26.5, -6)]
    lean = np.array([P[3] - P[0]])[0] / np.linalg.norm(P[3] - P[0])  # up the front edge
    edge = lambda z: float((P[0] + .0485 * np.array([lean[1], -lean[0]]) + lean * (z - P[0, 1] + .0485 * lean[0]) / lean[1])[0])  # noqa: E731
    for (p0, p1), face, corner in (((ya, split + .014), -.009, 0), ((split - .014, yb), -.025, 1)):
        q = [(p0, za), (p1, za), (p1, zb), (p0, zb)] if corner else [(edge(za), za), (p1, za), (p1, zb), (edge(zb), zb)]
        pp = Path2(rounded(q, [0, rc, rc, 0] if corner else [rc, 0, 0, rc]))
        sweep(fr, pp, pro, alu, d0=face)
        sweep(fr, pp, [(26.5, -5), (29, -5), (29.6, -8)], rub, d0=face)
        sweep(fr, Path2(pp.a), [(26.5, -14), (0, -14)], alu, d0=face)
        g = Path2(pp.at(.028))
        cap(gl, g, 0, face - .007, glass, 1)
        cap(gl, g, 0, face - .007 - GLASS_T, glass, -1)
    # grip: a riveted plate on the stile with a folded lip
    zc = 1.795
    w = Path2(rounded(rect(split - .010, split + .018, zc - .042, zc + .042), .003, 2))
    sweep(fr, w, [(0, 0), (0, 1.6), (.6, 2.2)], alu, d0=-.009)
    cap(fr, w, .0006, -.0068, alu)
    w = Path2(rounded(rect(split + .013, split + .018, zc - .036, zc + .036), .0015, 2))
    sweep(fr, w, [(0, 0), (0, 15), (1, 16)], alu, d0=-.0068)
    cap(fr, w, .001, .0092, alu)
    for dz in (-.032, -.018, .018, .032):
        w = Path2([(split + .003 * math.cos(a), zc + dz + .003 * math.sin(a)) for a in np.arange(6) * math.pi / 3])
        sweep(fr, w, [(0, 0), (.6, 1.3)], alu, d0=-.0068)
        cap(fr, w, .0006, -.0055, alu)
    # weep slots in the sill
    for c in (-.30, -.16, -.02, .08, .18, .30):
        cy = c * (y1 - y0)
        w = Path2(rect(cy - .019, cy + .019, z0 + .0308, z0 + .0332))
        cap(fr, w, 0, .0078, blk)
    return fr, gl


LEAN = .104  # the front edge of the driver's window follows the nose joint: this much further back at its top (photo C, bus 5713)


def outline(w):
    a, b = w["y"]
    z0, z1 = w["z"]
    if w["id"] == "LD":
        return [(a, z0), (b, z0), (b, z1), (a + LEAN, z1)]
    if "slant_from_z" in w:
        return [(a, z0), (w["slant_bottom_y"], z0), (b, w["slant_from_z"]), (b, z1), (a, z1)]
    return [(a, z0), (b, z0), (b, z1), (a, z1)]


WIN = {w["id"]: w for side in ("street", "curb") for w in L["windows"][side]}
# which bottom panes are push-out sashes, and how far the sliders stand open (photos A, B, C and bus 5713)
SASHES = {"L1", "L2", "L4", "R2", "R3"}
OPEN = {"L3": (.09, .10), "L4": (0, 0), "R3": (0, 0), "L5": (.105, 0), "R4": (.105, 0), "L6": (.10, 0), "R5": (.105, 0)}
SHARE = {"R2": "L2", "R4": "L5"}


def windows():
    made = {}
    for k, w in WIN.items():
        curb = k[0] == "R"
        c = (w["y"][0] + w["y"][1]) / 2
        src = SHARE.get(k)
        if not src:
            poly = [(-(y - c), z) if curb else (y - c, z) for y, z in outline(w)]
            if curb:
                poly = poly[::-1]
            poly = [(float(y), float(z)) for y, z in poly]
            if k == "LD":
                fr, gl = driver_mesh(k, poly)
            else:
                fr, gl = window_mesh(k, poly, [.11] * len(poly), k in SASHES, OPEN.get(k))
            loc = ((-1 if curb else 1) * (HW + WIN_D), c, 0)
            made[k] = [fr.build(loc, curb).data, gl.build(loc, curb).data]
        else:
            loc = (-(HW + WIN_D), c, 0)
            for me, part in zip(made[src], ("Frame", "Glass")):
                place(f"Window_{k}_{part}", me, loc, True)
    # route sign boards behind the upper glass of L2 and R2
    w = WIN["L2"]
    m = Mesh("Sign_Side_Street", local=1)
    h = (w["y"][1] - w["y"][0]) / 2 - .075
    p = Path2(rounded(rect(-h, h, 2.045, 2.318), .012, 3))
    sweep(m, p, [(0, -34), (0, -1.5), (1.5, 0), (11, 0), (13, -4)], BLK(), d0=-.022)
    cap(m, p, .013, -.026, mats.get("VehicleInterior | side sign board", base=(.010, .010, .011), rough=.35))
    cap(m, p, 0, -.056, BLK(), -1)
    c = sum(w["y"]) / 2
    o = m.build((HW + WIN_D, c, 0))
    place("Sign_Side_Curb", o.data, (-(HW + WIN_D), c, 0), True)


# ---------------------------------------------------------------- arches
ARCH = {}
for k in ("front", "rear"):
    a = L["arches"][k]
    o0, o1 = a["trim_outer_y"]
    i0, i1 = a["opening_y"]
    ro = (o1 - o0) / 2
    ARCH[k] = {"c": (o0 + o1) / 2, "ro": ro, "cz": a["trim_outer_top_z"] - ro, "ri": (i1 - i0) / 2, "w": ro - (i1 - i0) / 2}


def arch_line(k, r, n=20, low=0.0, cz=None, c=None):
    """The arch from the skirt at its rear foot, over the wheel, to its front foot (or reversed): an upright foot, a half circle, a foot."""
    A = ARCH[k]
    c, cz = c or A["c"], cz or A["cz"]
    t = np.linspace(0, math.pi, n + 1)
    top = [(c + r * math.cos(x), cz + r * math.sin(x)) for x in t]
    return [(c + r, float(skirt(c + r)) + low), *top, (c - r, float(skirt(c - r)) + low)]


HOLE = .024  # the wall is cut this far inside the outer edge of the trim
TRIM_N, WELL_N = 52, 40  # segments over the wheel: the trim is seen in outline, the well behind it in shadow


def arches(side, s):
    under = mats.get("VehicleUnderbody | wheel well", base=(.030, .028, .026), rough=.92)
    for k in ("front", "rear"):
        A = ARCH[k]
        name = f"Arch_{k.title()}_{side}"
        m = Mesh(name, s)
        w = A["w"] * 1e3
        p = Path2(arch_line(k, A["ro"], TRIM_N), closed=False)
        # a thin outer bead, a broad land that rises to the wheel, a rounded lip that turns in
        sweep(m, p, [(0, -1), (0, 4), (1.8, 6.2), (7, 6.4), (8.5, 8.6), (30, 13), (w - 13, 16.6), (w - 5, 16.6), (w - .5, 11.5), (w + .5, -20)], mats.get("VehicleTrimBlack | arch trim", base=(.030, .031, .033), rough=.55))
        for e, f in ((A["c"] + A["ro"], -1), (A["c"] - A["ro"], 1)):  # close the two feet
            z = float(skirt(e))
            q = [(0, -1), (0, 4), (8.5, 8.6), (28, 12.5), (w - 6, 17), (w, 8.5), (w, -20)]
            P = [(e + f * t * 1e-3, z, d * 1e-3) for t, d in q]
            m.add(P, [(0, -1, 0)] * len(P), [(t * 1e-3, d * 1e-3) for t, d in q], [(0, i, i + 1) for i in range(1, len(q) - 1)], mats.get("VehicleTrimBlack | arch trim"))
        # the well: a lip behind the trim, then a pressed liner over the tyre, then the inner wall
        rl, zl = (.585, .447) if k == "front" else (.552, .482)
        cy = L["axles"][k + "_y"]
        deep = HW - (.615 if k == "front" else .585)  # front: clears the tyre at 45 degrees
        a = np.array(arch_line(k, A["ri"] - .0005, WELL_N))
        rows = [(a, -.020), (a, -.040)]
        for d, dr in ((-.064, .0), (-.19, 0), (-.20, -.009), (-.27, -.009), (-.28, 0), (-deep, 0)):
            q = np.array(arch_line(k, rl + dr, WELL_N, cz=zl, c=cy))
            q[[0, -1], 1] = .30
            rows.append((q, d))
        P, N, T, F = [], [], [], []
        for i in range(len(rows) - 1):
            (qa, da), (qb, db) = rows[i], rows[i + 1]
            pa, pb = Path2(qa, closed=False), Path2(qb, closed=False)
            for j, (u, v) in enumerate(pa.segs()):
                c0 = len(P)
                for pp, dd, q, nh, ul in ((pa, da, u, pa.n_out[u], j), (pa, da, v, pa.n_in[v], j + 1), (pb, db, v, pb.n_in[v], j + 1), (pb, db, u, pb.n_out[u], j)):
                    P.append((*pp.a[q], dd))
                    N.append((-nh[0], -nh[1], (qa[WELL_N // 2 + 1, 1] - qb[WELL_N // 2 + 1, 1]) / abs(db - da)))
                    T.append((pp.len[ul], -dd))
                F.append((c0, c0 + 1, c0 + 2, c0 + 3))
        m.add(P, N, T, F, under)
        q = rows[-1][0]
        m.add([(*v, -deep) for v in q], [(0, 0, 1)] * len(q), q, [(0, i, i + 1) for i in range(1, len(q) - 1)], under)
        m.build()


def mudflaps():
    rub = mats.get("VehicleRubberSeal | mudflap", base=(.017, .017, .017), rough=.8)
    for k, x0, x1 in (("Front", .80, 1.272), ("Rear", .62, 1.272)):
        A = ARCH[k.lower()]
        y = A["c"] + A["ri"] + .012
        m = Mesh(f"Mudflap_{k}", local=1)
        half, cx = (x1 - x0) / 2, (x0 + x1) / 2
        zz = np.linspace(.47, .135, 7)
        yy = .010 + .016 * ((.47 - zz) / .335) ** 2.2
        ny = np.gradient(yy, zz)
        for s in (-1, 1):  # front and back faces
            P, N, T, F = [], [], [], []
            for z, yq, g in zip(zz, yy, ny):
                for x in (-half, half):
                    P.append((x, yq + s * .004, z))
                    N.append((0, s, -s * g))
                    T.append((x, z))
            F = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(6)]
            m.add(P, N, T, F, rub, world=True)
        for s in (-1, 1):  # side edges
            P = [(s * half, yq + e * .004, z) for z, yq in zip(zz, yy) for e in (-1, 1)]
            m.add(P, [(s, 0, 0)] * len(P), [(p[2], p[1]) for p in P], [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(6)], rub, world=True)
        P = [(x, yy[-1] + e * .004, zz[-1]) for x in (-half, half) for e in (-1, 1)]
        m.add(P, [(0, 0, -1)] * 4, [(p[0], p[1]) for p in P], [(0, 1, 3, 2)], rub, world=True)
        solid(m, (-half + .01, half - .01), (.0145, .0195), (.305, .345), STEEL())  # clamp bar on the back
        solid(m, (-half + .01, half - .01), (-.0005, .0055), (.305, .345), STEEL())
        for i in range(4):
            x = (-half + .05) + i * (2 * half - .1) / 3
            tube(m, (x, -.007, .325), (x, 0, .325), .008, STEEL(), 6)
        o = m.build((cx, y, 0))
        o.name = f"Mudflap_{k}_Street"
        place(f"Mudflap_{k}_Curb", o.data, (-cx, y, 0))


# ---------------------------------------------------------------- the skins
GAP = .0036
DRIVER = L["side_details"]["driver_panel_street"]
GRILLE = [(4.765, .405), (4.90, .410), (5.80, .535), (5.80, 1.285), (4.765, 1.285)]
DOOR_TOP = 1.3735  # top joint of the engine side doors


def win_hole(w, t=.018):
    return [tuple(p) for p in Path2(rounded(outline(w), .11, 5)).at(t)]


def last_window(w):
    """The slanted last window lies on the joint between the window band and the tail quarter panel.
    Returns its cut edge as two lines from the low rear corner to the top rear corner: round the front, and up the slant."""
    q = np.array(win_hole(w))
    lo = np.array([w["slant_bottom_y"] + .082, w["z"][0] + .080])
    i = int(np.linalg.norm(q - lo, axis=1).argmin())
    top = np.array([w["y"][1] - .13, w["z"][1]])
    j = int(np.linalg.norm(q - top, axis=1).argmin())
    n = len(q)
    up = [q[(i + k) % n] for k in range((j - i) % n + 1)]  # outline runs anticlockwise: up the slant first
    back = [q[(i - k) % n] for k in range((i - j) % n + 1)]
    return back, up


def belt_curve(w):
    """The bonded belt joint leaves the level at Y 4.36 and climbs to the slanted window (photos B, C, E)."""
    end = last_window(w)[0][0]
    return rounded([(4.10, BELT), (4.415, BELT), (float(end[0]), float(end[1]))], [0, .14, 0], 7)[1:]


def skirt_pts(y0, y1):
    """Skirt line from y0 to y1, with its bends."""
    k = [p[0] for p in L["skirt"]["rise"] if min(y0, y1) + .01 < p[0] < max(y0, y1) - .01]
    ys = [min(y0, y1), *k, max(y0, y1)]
    q = [(y, float(skirt(y))) for y in ys]
    return q if y0 < y1 else q[::-1]


def skins(side, s):
    street = s > 0
    m = Mesh(f"Side_Skin_{side}", s)
    g = GAP / 2
    af, ar = ARCH["front"], ARCH["rear"]
    fa = arch_line("front", af["ro"] - HOLE, 22)[::-1]  # front foot to rear foot
    ra = arch_line("rear", ar["ro"] - HOLE, 22)[::-1]
    WL = "L" if street else "R"
    last = WIN["L6" if street else "R5"]
    back, up = last_window(last)
    curve = belt_curve(last)

    # ---- upper band: cap joint, body joint, tail joint. The rear length stands 9 mm proud of the front one at the body joint
    seam = L["side_details"]["band_seam_y"]
    zt, zb = TOP - .001, RAIL_LOW + .004
    lead = nose([zb, 2.46, 2.52, 2.58, 2.63, 2.67, 2.70, 2.73, 2.755, 2.777, 2.797, 2.814, zt])
    panel(m, [*lead, (seam - .004, zt), (seam - .004, zb)], slope=(-5.6, 0, seam, -.004), amp=.0010)
    panel(m, rect(seam + .001, TAIL - .0015, zb, zt), slope=(seam, .005, TAIL, 0), amp=.0010, bev=.0028)

    # ---- window band
    zt = 2.386
    names = [w["id"] for w in L["windows"]["street" if street else "curb"]][:-1]
    tail_y = float(back[-1][0])
    end = [*[tuple(p) for p in curve], *[tuple(p) for p in back[1:]], (tail_y, zt)]
    if street:
        panel(m, [(FRONT + .0015, BELT), *end, *nose([1.46, 1.70, 1.90, 2.06, 2.20, 2.31, zt])[::-1]], [win_hole(WIN[n]) for n in names], d=WIN_D, amp=.0007)
    else:
        panel(m, rect(D_F["opening_y"][1] + .004, -.002, BELT, zt), [win_hole(WIN[n]) for n in ("R1", "R2", "R3")], d=WIN_D, amp=.0007)
        # the door pocket cover ahead of the rear door stands proud (photos A and B show its front edge)
        panel(m, rect(.003, D_R["opening_y"][0] - .004, BELT + .006, 2.372), d=.0055, amp=.0004, bev=.003, ret=.019)
        panel(m, [(D_R["opening_y"][1] + .004, BELT), *end, (D_R["opening_y"][1] + .004, zt)], [win_hole(WIN["R4"])], d=WIN_D, amp=.0007)

    # ---- lower panels
    quarter = [(TAIL - .0015, DOOR_TOP + g), (TAIL - .0015, zt), (tail_y, zt), *[tuple(p) for p in up[::-1]], *[tuple(p) for p in curve[-2::-1]]]
    if street:
        y0, y1 = DRIVER["y"]
        z1 = DRIVER["z"][1]
        cut = -4.0
        over = [p for p in fa if y1 + g + .004 < p[0] < cut - .02]
        # frame round the driver's access panel, to the joint over the wheel
        panel(m, [(FRONT + .0015, float(skirt(FRONT))), (y0 - g, float(skirt(y0))), (y0 - g, z1 + g), (y1 + g, z1 + g), (y1 + g, over[0][1] - .03),
                  *over, (cut - .0008, arch_z(af, cut)), (cut - .0008, BELT), (FRONT + .0015, BELT)], amp=.0006)
        kick = .386
        panel(m, [*skirt_pts(y0 + g, y1 - g), (y1 - g, kick - .001), (y0 + g, kick - .001)], amp=.0003, ret=.02)
        hatch(m, [(y0 + g, kick + .001), (y1 - g, kick + .001), (y1 - g, z1 - g), (y0 + g, z1 - g)], amp=.0012)
        j = -.80
        panel(m, [(cut + .0008, BELT), (cut + .0008, arch_z(af, cut)), *[p for p in fa if p[0] > cut + .02], *skirt_pts(fa[-1][0], j - .0008)[1:], (j - .0008, BELT)])
        ey = 4.657
        panel(m, [(j + .0008, BELT), *skirt_pts(j + .0008, ra[0][0])[:-1], *ra, *skirt_pts(ra[-1][0], ey - g)[1:], (ey - g, DOOR_TOP + g), *quarter],
              [rounded(rect(5.28, 5.50, 1.47, 1.665), .006, 2)])
        hatch(m, inset((5.28, 5.50, 1.47, 1.665)), amp=.0002)
        panel(m, [*skirt_pts(ey + g, ENGINE_END), (ENGINE_END, DOOR_TOP - g), (ey + g, DOOR_TOP - g)], [rounded(GRILLE, .012, 3)], bev=.0025, ret=.020, amp=.0006)
    else:
        yd = D_F["opening_y"][1] + .004
        rd0, rd1 = D_R["opening_y"]
        panel(m, [(yd, BELT), (yd, fa[0][1]), *fa, *skirt_pts(fa[-1][0], rd0 - .004)[1:], (rd0 - .004, BELT)])
        ey, h3 = 4.823, (3.945, 4.765, .775)
        acc = (1.965, 2.262, .785, 1.100)
        panel(m, [(rd1 + .004, BELT), *skirt_pts(rd1 + .004, ra[0][0])[:-1], *ra, *skirt_pts(ra[-1][0], h3[0])[1:], (h3[0], h3[2]), (h3[1], h3[2]), *skirt_pts(h3[1], ey - g), (ey - g, DOOR_TOP + g), *quarter],
              [rounded(rect(*acc), .005, 2), *([] if OUTFIT_HAS_IT else [circle(2.17, .61, .0965, 24)])])
        hatch(m, inset(acc), amp=.0004)
        hatch(m, [*skirt_pts(h3[0] + GAP, h3[1] - GAP), (h3[1] - GAP, h3[2] - GAP), (h3[0] + GAP, h3[2] - GAP)], amp=.0006)
        h1, h2 = (4.88, 5.17, 1.040, 1.300), (5.01, 5.31, .665, .930)
        panel(m, [*skirt_pts(ey + g, ENGINE_END), (ENGINE_END, DOOR_TOP - g), (ey + g, DOOR_TOP - g)], [rounded(rect(*h1), .005, 2), rounded(rect(*h2), .005, 2)], bev=.0025, ret=.020, amp=.0008)
        hatch(m, inset(h1), amp=.0002)
        hatch(m, inset(h2), amp=.0002)
        # the painted strip under the rear door's threshold
        panel(m, [*skirt_pts(rd0 + .001, rd1 - .001), (rd1 - .001, .348), (rd0 + .001, .348)], amp=0)

    # ---- the return along the skirt's lower edge
    runs = [(FRONT + .002, af["c"] - af["ro"] + .02), (af["c"] + af["ro"] - .02, ar["c"] - ar["ro"] + .02), (ar["c"] + ar["ro"] - .02, ENGINE_END - .001)]
    if not street:
        runs = [(D_F["opening_y"][1] + .004, af["c"] - af["ro"] + .02), *runs[1:]]
    for a, b in runs:
        sweep(m, Path2(skirt_pts(a, b), closed=False), [(0, -11), (0, -46), (2, -48), (16, -48)][::-1], PAINT())
    m.build()


def arch_z(A, y):
    r = A["ro"] - HOLE
    return A["cz"] + math.sqrt(r * r - (y - A["c"]) ** 2)


def circle(y, z, r, n=20):
    return [(y + r * math.cos(t), z + r * math.sin(t)) for t in np.arange(n) * 2 * math.pi / n]


def inset(b, g=GAP):
    y0, y1, z0, z1 = b
    return rounded(rect(y0 + g, y1 - g, z0 + g, z1 - g), .004, 2)


def hatch(m, pts, amp=.0004):
    """A separate door in its opening: its own rolled edge, sitting half a millimetre back."""
    panel(m, pts, d=-.0006, amp=amp, bev=.0018, ret=.016)


def backing(side, s):
    """The dark structure 14 mm behind the skin: it closes every joint and carries the door returns."""
    street = s > 0
    m = Mesh(f"Side_Structure_{side}", s)
    blk, und = BLK(), UND()
    fa = arch_line("front", ARCH["front"]["ro"] - HOLE - .004, 14)[::-1]
    ra = arch_line("rear", ARCH["rear"]["ro"] - HOLE - .004, 14)[::-1]
    d = -.0165
    names = [w["id"] for w in L["windows"]["street" if street else "curb"]]
    holes = [win_hole(WIN[n], .022) for n in names]
    low = lambda a, b: [(y, z + .004) for y, z in skirt_pts(a, b)]  # noqa: E731
    if street:
        lines = [(FRONT + .003, low(FRONT + .003, fa[0][0])[0][1]), *low(FRONT + .003, fa[0][0])[1:-1], *fa, *low(fa[-1][0], ra[0][0])[1:-1], *ra, *low(ra[-1][0], ENGINE_END - .003)[1:],
                 (ENGINE_END - .003, DOOR_TOP - .004), (TAIL - .003, DOOR_TOP - .004), (TAIL - .003, TOP - .004), *nose([1.46, 1.90, 2.20, 2.44, 2.62, 2.74, 2.80, TOP - .004], .007)[::-1]]
        holes.append([tuple(q) for q in Path2(GRILLE).at(-.004)])  # wider than the opening: its walls close the slot
    else:
        f0, f1 = D_F["opening_y"]
        r0, r1 = D_R["opening_y"]
        zf, zr = D_F["z"][1], D_R["z"][1]
        lines = [(f1 + .002, zf + .002), (f1 + .002, fa[0][1]), *fa, *low(fa[-1][0], r0 - .002)[1:], (r0 - .002, zr + .002), (r1 + .002, zr + .002), *low(r1 + .002, ra[0][0])[:-1], *ra,
                 *low(ra[-1][0], ENGINE_END - .003)[1:], (ENGINE_END - .003, DOOR_TOP - .004), (TAIL - .003, DOOR_TOP - .004), (TAIL - .003, TOP - .004), *nose([zf + .002, 2.44, 2.62, 2.74, 2.80, TOP - .004], .007)[::-1]]
        if not OUTFIT_HAS_IT:
            holes.append(circle(2.17, .61, .085, 14))
    panel(m, lines, holes, d=d, amp=0, mat=und, edges=False)
    if not street:
        for D, sill, rear in ((D_F, .287, False), (D_R, .326, True)):
            y0, y1 = D["opening_y"]
            z0, z1 = D["z"]
            jamb = 60
            # each upright: a rolled painted edge on the opening line, then the black return 60 mm deep
            for y, zb, f in ((y0, .30, 1), (y1, .30, -1)):
                if y == FRONT:  # the nose mask and the door frame close this edge
                    continue
                zb = float(skirt(y))
                p = Path2([(y, zb), (y, BELT - .0005)] if f < 0 else [(y, BELT - .0005), (y, zb)], closed=False)
                cover = [(-15, -1), (-15, 1.0), (-13.5, 1.7), (-8, 1.7), (-4.6, 1.2), (-1.8, -.9), (-.3, -3.8), (0, -8), (0, -20)]
                sweep(m, p, cover, PAINT())
                sweep(m, p, [(0, -20), (0, -jamb)], blk)
                zt = z1 - .008
                wide = 13 if y == r0 else 76
                hi = 7.4 if y == r0 else 3.2
                p = Path2([(y, BELT + .006), (y, zt)] if f < 0 else [(y, zt), (y, BELT + .006)], closed=False)
                sweep(m, p, [(-wide, -3), (-wide, hi - 1.4), (-wide + 1.4, hi), (-9, hi), (-4.8, hi - .7), (-1.8, hi - 3), (-.3, hi - 6.2), (0, hi - 11), (0, -20)], PAINT())
                sweep(m, p, [(0, -20), (0, -jamb)], blk)
                for zc, nz in ((BELT + .006, -1), (zt, 1)):  # close the ends of the upright cover
                    q = [(-wide, -3), (-wide, hi - 1.4), (-wide + 1.4, hi), (-9, hi), (-4.8, hi - .7), (-1.8, hi - 3), (-.3, hi - 6.2), (0, hi - 11), (0, -20)]
                    P = [(y + f * t * 1e-3, zc, dd * 1e-3) for t, dd in q]
                    m.add(P, [(0, nz, 0)] * len(P), [(t * 1e-3, dd * 1e-3) for t, dd in q], [(len(q) - 1, i, i + 1) for i in range(len(q) - 2)], PAINT())
                # the short dark bracket at the belt (photo A, beside the front door)
                solid(m, (-HW - .0005, -HW + .060), sorted((y, y - f * .018)), (BELT, BELT + .0055), blk)
                solid(m, (-HW + .001, -HW + .060), sorted((y, y - f * .014)), (zt + .0005, 2.397), blk)
            # head and sill
            solid(m, (-HW + .004, -HW + .060), (max(y0 + .001, nose([z1])[0][0]), y1), (z1, RAIL_LOW + .006), blk)
            solid(m, (-HW + .025, -HW + .060), (y0 + .001, y1 - .001), (sill, z0), blk)
    m.build()


def rails(side, s):
    m = Mesh(f"Side_Rail_{side}", s)
    # drip rail: a top lip that holds the band, a hollow face, a lower drip nose
    a, b = -5.690, 5.468
    p = Path2([(a, 0), (b, 0)], closed=False)
    prof = [(2395.6, -8), (2395.6, 13.5), (2397.2, 16.4), (2400, 17.4), (2403, 16.2), (2405.5, 12.8), (2410, 11.4), (2421, 11.4), (2424, 13), (2425.6, 15.2), (2428.6, 15.6), (2430.8, 13), (2432, 7.6), (2432.2, -2)]
    sweep(m, p, prof, PAINT())
    for y, f in ((a, -1), (b, 1)):
        P = [(y, z * 1e-3, d * 1e-3) for z, d in prof]
        n = len(P)
        m.add(P, [(f, 0, 0)] * n, [(q[1], q[2]) for q in P], [(0, i, i + 1) for i in range(1, 4)] + [(0, i, i + 1) for i in range(4, 8)] + [(0, 8, 13)] + [(13, i, i + 1) for i in range(8, 12)], PAINT())
    # short closing piece between the rail and the tail joint (photo E)
    q = Path2(rect(b + .004, TAIL - .004, 2.400, 2.428))
    sweep(m, q, [(0, -9), (0, 2.6), (1.4, 4)], PAINT())
    cap(m, q, .0014, .004, PAINT())
    # belt bead: bonded joint between the window band and the lower panels
    w = WIN["L6" if s > 0 else "R5"]
    bead = [(-5.5, -.4), (-4, 2.0), (-1.6, 3.0), (1.6, 3.0), (4.2, 1.2), (5.8, -2.4)]
    curve = [tuple(p) for p in belt_curve(w)]
    starts = [FRONT + .002] if s > 0 else [D_F["opening_y"][1] + .019, D_R["opening_y"][1] + .019]
    ends = [None] if s > 0 else [D_R["opening_y"][0] - .019, None]
    for y0, y1 in zip(starts, ends):
        pts = [(y0, BELT), *curve] if y1 is None else [(y0, BELT), (y1, BELT)]
        sweep(m, Path2(pts, closed=False), bead, PAINT())
    # short lap joints between the window frames at Z 1.50
    ws = L["windows"]["street" if s > 0 else "curb"]
    for a, b in zip(ws, ws[1:]):
        if a["id"] == "R3":
            continue
        z = 1.503
        y0, y1 = a["y"][1] - .004, b["y"][0] + .004
        sweep(m, Path2([(y0, z), (y1, z)], closed=False), [(-4, -2.4), (-3, 0), (0, 1.0), (2.4, .4), (4.4, -2.4)], PAINT())
    m.build()


def grille():
    """Street-side engine intake: eight angled blades and a blank lower plate in a deep painted opening, a dark core behind."""
    m = Mesh("Engine_Grille", 1)
    o = Path2(rounded(GRILLE, .012, 3))
    pt = PAINT()
    sweep(m, o, [(-1, -19), (-1, -72)][::1], pt)  # the walls of the opening
    y0, y1 = 4.765, 5.80
    deep = .055
    pitch, first = .0965, 1.2140
    for i in range(8):
        z = first - i * pitch  # the blade's outer, lower lip
        p = Path2([(y0 - .0005, z), (y1 + .0005, z)], closed=False)  # the last one runs in behind the sloping edge
        # from the back, up and in: blade face, rolled lip, underside
        prof = [(-4, -15), (-6, -11.5), (-5.5, -8.4), (-2.6, -6.6), (1, -7.2), (7, -11), (36, -33), (56, -52), (60, -58)]
        sweep(m, p, prof, pt)
        sweep(m, p, [(60, -58), (54, -53.4), (35, -35.2), (6, -13), (0, -10.6), (-4, -15)], pt)
    # blank plate under the last blade
    q = [p for p in rounded([(4.7655, .4055), (4.90, .4105), (5.7995, .5355), (5.7995, .556), (4.7655, .556)], 0)]
    panel(m, q, d=-.030, amp=0, bev=.001, ret=.006)
    # radiator core and its frame
    core = mats.get("VehicleMesh | radiator core", base=(.022, .022, .023), rough=.6)
    c = Path2([(4.72, .37), (4.90, .37), (5.86, .50), (5.86, 1.32), (4.72, 1.32)])
    cap(m, c, 0, -.082, core)
    sweep(m, c, [(0, -70), (0, -82)], UND())
    sweep(m, Path2(o.at(-.001)), [(-46, -71.5), (0, -71.5)], UND())
    for i in range(5):  # upright stays that carry the blades
        y = 4.94 + i * .172
        zb = float(np.interp(y, [4.9, 5.8], [.410, .535])) + .01
        solid(m, (HW - .070, HW - .0640), (y - .010, y + .010), (zb, 1.28), UND())
    m.build()


# ---------------------------------------------------------------- lamps and hardware
def lamp(m, y, z, hy, hz, h, lens, bulb, r=.007, base=True):
    """A box marker lamp: rubber pad, reflector tray, two bulbs, coloured cover with a rolled edge."""
    p = Path2(rounded(rect(y - hy, y + hy, z - hz, z + hz), r, 2))
    lens, bulb, ref = mats.get(lens), mats.get(bulb), mats.get("VehicleLampReflector")
    H = h * 1e3
    if base:
        pad = Path2(rounded(rect(y - hy - .004, y + hy + .004, z - hz - .004, z + hz + .004), r + .003, 2))
        sweep(m, pad, [(0, -1), (0, 2.4), (1.4, 3.6), (6, 3.6)], RUB())
    sweep(m, p, [(1, 2), (1, H - 3.6), (2, H - 1.2), (4.2, H)], lens)
    cap(m, p, .0042, h, lens)
    q = Path2(rect(y - hy + .004, y + hy - .004, z - hz + .004, z + hz - .004))
    sweep(m, q, [(0, 3.8), (0, H * .5), (3, H * .5), (7, 5), (8, 5)], ref)
    cap(m, q, .008, .005, ref)
    for c in (-.5, .5):
        b = Path2(circle(y + c * hy, z, min(.007, hz * .4), 8))
        t = min(H - 4, H * .62)
        sweep(m, b, [(0, 5), (0, t - 1.5), (1.5, t)], bulb)
        cap(m, b, .0015, t * 1e-3, bulb)


def reflector(m, y, z, hy=.052, hz=.021, lens="VehicleIndicatorLens"):
    p = Path2(rounded(rect(y - hy, y + hy, z - hz, z + hz), .004, 2))
    sweep(m, p, [(0, -1), (0, 2.2)], BLK())
    cap(m, p, 0, .0022, mats.get("VehicleLampReflector"))
    sweep(m, p, [(1, 2.6), (1, 3.8), (2, 4.8)], mats.get(lens))
    cap(m, p, .002, .0048, mats.get(lens))


def latch(m, y, z, r=.0125, d0=0.0, turn=.6):
    """A quarter-turn fastener: a dished steel head with a screwdriver slot, in a small dark washer."""
    c = Path2(circle(y, z, r, 10))
    st = STEEL()
    sweep(m, c, [(-2.5, -1), (-2.2, 1.1), (1, 1.1)], RUB(), d0=d0)
    sweep(m, c, [(.4, .5), (.6, 2.6), (4.6, 3.6)], st, d0=d0)
    cap(m, c, .0046, d0 + .0036, st)
    a = np.array([math.cos(turn), math.sin(turn)])
    b = np.array([-a[1], a[0]])
    q = np.array([y, z])
    k = Path2([q - a * .0072 - b * .0013, q + a * .0072 - b * .0013, q + a * .0072 + b * .0013, q - a * .0072 + b * .0013])
    cap(m, k, 0, d0 + .0046, BLK())


def push_latch(m, y, z, side=1, d0=0.0):
    """The round flush slam latch on the tail hatches: black bezel, steel plunger set in it."""
    c = Path2(circle(y, z, .021, 14))
    sweep(m, c, [(0, -2), (0, 1.4), (1.4, 2.6), (4.6, 2.2), (5.4, -3)], mats.get("VehicleTrimSatin"), d0=d0)
    sweep(m, c, [(6, -3), (7, .2)], STEEL(), d0=d0)
    cap(m, c, .007, d0 + .0002, STEEL())


def dome(m, y, z):
    """The round stainless door-valve cover beside the rear door."""
    c = Path2(circle(y, z, .040, 24))
    st = mats.get("VehicleSteel | round cover", base=(.60, .61, .62), rough=.24)
    sweep(m, c, [(-1.5, -1), (-1.5, .8), (0, 1.2)], RUB())
    sweep(m, c, [(0, .8), (0, 3), (1.2, 4.4), (6.5, 4.8), (8.5, 3.6), (9.5, 4.6), (10, 9), (12, 13)], st)
    cap(m, c, .012, .013, st, dome=.0065)


def round_door(m, y, z, r=.0965):
    """The round filler flap: a dished painted lid with a finger bar across it."""
    c = Path2(circle(y, z, r, 36))
    pt = PAINT()
    sweep(m, c, [(-5, -1), (-5, 2.2), (-3, 3.6), (3, 4), (5.5, 2.8), (6.5, 0), (6.5, -12)], pt)  # bezel
    lid = Path2(circle(y, z, r - .009, 32))
    sweep(m, lid, [(0, -13), (0, 1.0), (2, 2.4), (9, 2.6), (18, -1), (34, -9), (52, -13.5), (66, -15)], pt)
    cap(m, lid, .066, -.015, pt)
    a = np.array([math.cos(2.42), math.sin(2.42)])
    b = np.array([-a[1], a[0]])
    q = np.array([y, z])
    n, w = .074, .0115
    bar = Path2([q - a * n - b * w, q + a * n - b * w, q + a * n + b * w, q - a * n + b * w])
    sweep(m, bar, [(0, -16), (0, -2.6), (1.2, .2), (3.4, 1.2)], pt)
    cap(m, bar, .0034, .0012, pt)
    slot = Path2([q - a * .055 - b * .0022, q + a * .055 - b * .0022, q + a * .055 + b * .0022, q - a * .055 + b * .0022])
    cap(m, slot, 0, .0024, BLK())


def hardware(side, s):
    street = s > 0
    m = Mesh(f"Side_Hardware_{side}", s)
    turn = ("VehicleIndicatorLens", "VehicleIndicator")
    red = ("VehicleTaillampLens", "VehicleTaillamp")
    # turn lamps ahead of or behind the front wheel, and ahead of the rear wheel
    lamp(m, -4.490 if street else -3.465, 1.075 if street else 1.082, .066, .026, .026, *turn)
    lamp(m, 2.715, 1.084, .066, .026, .026, *turn)
    # clearance markers on the upper band
    if not OUTFIT_HAS_IT:
        lamp(m, -5.37, 2.664, .056, .021, .013, *turn, r=.005)
        lamp(m, -.225, 2.667, .056, .021, .010, *turn, r=.005)
    lamp(m, 5.435, 2.655, .056, .021, .013, *red, r=.005)
    reflector(m, -.25 if street else -.40, .425 if street else .412)
    if street:
        reflector(m, -5.722, .757, .047, .010, "VehicleIndicatorLens")
        for y, z in ((-5.680, .478), (-4.800, .487)):
            latch(m, y, z)
        latch(m, 4.708, .405, turn=1.1)
        latch(m, 5.845, .575, turn=.2)
        push_latch(m, 5.468, 1.572, d0=-.0006)
    else:
        if not OUTFIT_HAS_IT:
            # round amber ramp lamp in a rubber ring, ahead of the front wheel
            c = Path2(circle(-4.466, 1.090, .048, 24))
            lens, bulb, ref = (mats.get(n) for n in ("VehicleIndicatorLens", "VehicleIndicator", "VehicleLampReflector"))
            sweep(m, c, [(0, -1), (0, 5), (2, 8), (6, 8.6), (9, 7), (10, 3)], RUB())
            sweep(m, c, [(10, 3), (18, 1.5), (30, 1)], ref)
            cap(m, c, .030, .001, ref)
            b = Path2(circle(-4.466, 1.090, .010, 10))
            sweep(m, b, [(0, 1), (0, 6), (2, 8)], bulb)
            cap(m, b, .002, .008, bulb)
            sweep(m, c, [(9.6, 6), (10, 9), (13, 11)], lens)
            cap(m, c, .013, .011, lens, dome=.006)
            dome(m, 1.843, 1.012)
            dome(m, .205, 1.012)
            round_door(m, 2.170, .610)
        push_latch(m, 2.234, .943, d0=-.0006)
        push_latch(m, 5.140, 1.172, d0=-.0006)
        push_latch(m, 5.280, .800, d0=-.0006)
        for y, z in ((4.715, .663), (4.590, .435), (4.120, .435)):
            latch(m, y, z, d0=-.0006)
        for y, z in ((4.895, .452), (5.845, .597)):
            latch(m, y, z, turn=1.3)
    m.build()


# ---------------------------------------------------------------- underbody
def underbody():
    m = Mesh("Underbody")
    und, dark = UND(), mats.get("VehicleMetalDark")
    x = 1.255
    F, R = ARCH["front"], ARCH["rear"]
    fy, ry = L["axles"]["front_y"], L["axles"]["rear_y"]
    f0, f1, r0, r1 = fy - .585, fy + .585, ry - .552, ry + .552
    z = .345
    # belly plates: full width away from the wheels, narrow between the wells
    solid(m, (-x, x), (-5.86, f0), (z, z + .02), und, ("y+",))
    solid(m, (-.615, .615), (f0, f1), (z, z + .02), und, ("y-", "y+"))
    solid(m, (-x, x), (f1, r0), (z, z + .02), und, ("y-",))
    # the drive axle bay is open to the raised rear floor
    solid(m, (-.585, .585), (r0, r1), (.80, .82), und, ("y-", "y+"))
    for y, n in ((r0, 1), (r1, -1)):
        P = [(-.585, y, .345), (.585, y, .345), (.585, y, .80), (-.585, y, .80)]
        m.add(P, [(0, n, 0)] * 4, [(p[0], p[2]) for p in P], [(0, 1, 2, 3)], und, world=True)
    # engine tray, rising with the skirt
    ys = [r1, 4.69, 5.90]
    zs = [.355, .365, .535]
    P = [(sx * x, y, zz) for y, zz in zip(ys, zs) for sx in (-1, 1)]
    m.add(P, [(0, 0, -1)] * 6, [(p[0], p[1]) for p in P], [(0, 1, 3, 2), (2, 3, 5, 4)], und, world=True)
    # frame rails and cross beams
    for s in (-1, 1):
        solid(m, tuple(sorted((s * .40, s * .47))), (-5.75, f0 + .05), (.285, z + .001), dark, ("z+",))
        solid(m, tuple(sorted((s * .40, s * .47))), (f1 - .02, r0), (.285, z + .001), dark, ("z+",))
        solid(m, tuple(sorted((s * .42, s * .50))), (r1, 5.55), (.30, .40), dark, ("z+",))
    for y in (-5.45, -4.78, -3.15, -2.15, -1.05, .05, 1.10, 2.05):
        solid(m, (-1.21, 1.21), (y - .03, y + .03), (.305, z + .001), dark, ("z+",))
    # fuel tank with straps, air reservoirs, a battery tray, gearbox and sump
    q = Path2(rounded([(-2.95, .305), (-1.25, .305), (-1.25, .345), (-2.95, .345)], 0))
    solid(m, (.54, 1.17), (-2.98, -1.22), (.262, .344), dark, ("z+",))
    for y in (-2.62, -2.1, -1.55):
        solid(m, (.53, 1.18), (y - .022, y + .022), (.258, .344), STEEL(), ("z+",))
    for a, b in ((-1.10, -.78), (-.70, -.38)):
        tube(m, (a, -2.9, .330), (a, -1.3, .330), .072, dark, 14, chamfer=.018)
    solid(m, (-1.17, -.55), (.25, 1.0), (.275, .344), dark, ("z+",))
    solid(m, (.55, 1.17), (.2, 1.75), (.272, .344), dark, ("z+",))
    solid(m, (-.34, .34), (4.05, 4.75), (.312, .40), dark, ("z+",))
    solid(m, (-.28, .28), (4.80, 5.62), (.355, .50), dark, ("z+",))
    tube(m, (-.95, 4.1, .40), (-.95, 5.2, .455), .085, mats.get("VehicleMetalCast"), 14, chamfer=.02)
    m.build()


if __name__ == "__main__":
    windows()
    for side, s in (("Street", 1), ("Curb", -1)):
        skins(side, s)
        backing(side, s)
        rails(side, s)
        arches(side, s)
        hardware(side, s)
    grille()
    mudflaps()
    underbody()
    bpy.context.view_layer.update()
    stage.save_part("sides")

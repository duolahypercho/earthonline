"""Wheels, tyres, hubs and the running gear seen from outside.

Local frame of every wheel mesh: X is the axle, +X outboard, origin on the tyre centre (front) or on the dual centre
(rear). The curb side uses the same meshes turned half a turn about Z. All sizes in metres.
Photo facts used (renders against A, B, C, E): rim lip planes at |X| 1.24 front and 1.27 rear, ten hand holes on
r 0.242 half way between the nuts, ten nuts on r 0.1675 joined in five pairs by red links, front hub face with
fourteen small bolts round a cap, rear hub snout ending at |X| 1.16 with a core to 1.18.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import skin  # noqa: E402
import stage  # noqa: E402

AX = skin.L["axles"]
FX, FY, RX, RY, HZ = AX["front_track"] / 2, AX["front_y"], AX["rear_track_dual_centre"] / 2, AX["rear_y"], AX["hub_z"]
DUAL = AX["dual_spacing"] / 2
TAU = 2 * math.pi

stage.new()
COL = bpy.data.collections.new("wheels")
bpy.context.scene.collection.children.link(COL)

TYRE = "VehicleTyre"
ALLOY, LIP = "VehicleAlloy", "VehicleRimLip"
DARK, CAST, STEEL = "VehicleMetalDark", "VehicleMetalCast", "VehicleSteel"
MAT = {
    "VehicleTrimSatin | nut link": dict(base=(.42, .010, .018), rough=.46),
    "VehicleMetalDark | wheel nut": dict(base=(.045, .043, .042), rough=.42, metal=.75),
    "VehicleMetalCast | hub cap": dict(base=(.155, .158, .165), rough=.5, metal=.55),
    "VehicleMetalDark | hub": dict(base=(.024, .024, .025), rough=.5, metal=.35),
    "VehicleTrimBlack | air spring": dict(base=(.016, .016, .017), rough=.7),
    "VehicleUnderbody | axle": dict(base=(.028, .027, .026), rough=.68),
}


def mat(name):
    return mats.get(name, **MAT.get(name, {}))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Mesh:
    """Faces with their own loop normals and metric UV islands, packed into one square at the end."""

    def __init__(self):
        self.v, self.f, self.m, self.n, self.uv, self.isl = [], [], [], [], [], []
        self.mats, self._k, self.M = [], 0, None

    def key(self, *a):
        self._k += 1
        return (self._k, *a)

    def vert(self, p):
        p = np.asarray(p, float)
        self.v.append(p if self.M is None else np.asarray(self.M @ Vector(p)))
        return len(self.v) - 1

    def face(self, idx, nor, uv, island, material):
        if material not in self.mats:
            self.mats.append(material)
        if self.M is not None:
            r = self.M.to_3x3()
            nor = [np.asarray(r @ Vector(q)) for q in nor]
        p = [self.v[i] for i in idx]
        g = np.zeros(3)
        for i in range(1, len(p) - 1):
            g += np.cross(p[i] - p[0], p[i + 1] - p[0])
        if g @ np.sum(nor, 0) < 0:
            idx, nor, uv = idx[::-1], nor[::-1], uv[::-1]
        self.f.append(list(idx))
        self.n.append([unit(q) for q in nor])
        self.uv.append([tuple(q) for q in uv])
        self.isl.append(island)
        self.m.append(self.mats.index(material))

    # ---- lathe -------------------------------------------------------------------------------------------------
    def ring(self, ang, t, r):
        """Points at angle a from +Z towards +Y about the X axis."""
        ang = np.asarray(ang, float)
        t, r = np.broadcast_to(t, ang.shape), np.broadcast_to(r, ang.shape)
        return [self.vert((t[i], r[i] * math.sin(a), r[i] * math.cos(a))) for i, a in enumerate(ang)], ang

    def band(self, A, B, nA, nB, material, uvf, by_index=False):
        """Stitch two closed rings, which may have different numbers of points."""
        (ia, aa), (ib, ab) = A, B
        na, nb = len(ia), len(ib)

        def n3(n, a, k):
            q = n[k % len(n)] if isinstance(n, list) else n
            return (q[0], q[1] * math.sin(a), q[1] * math.cos(a))

        A_ = lambda i: aa[i % na] + TAU * (i // na)  # noqa: E731
        B_ = lambda j: ab[j % nb] + TAU * (j // nb)  # noqa: E731
        i = j = 0
        while i < na or j < nb:
            da, db = (A_(i + 1) if i < na else 9e9), (B_(j + 1) if j < nb else 9e9)
            if by_index or abs(da - db) < 1e-6:
                q = [(0, i), (0, i + 1), (1, j + 1), (1, j)]
                i, j = i + 1, j + 1
            elif j >= nb or (i < na and da + A_(i) < db + B_(j)):  # the segment whose middle comes first
                q = [(0, i), (0, i + 1), (1, j)]
                i += 1
            else:
                q = [(0, i), (1, j + 1), (1, j)]
                j += 1
            ang = [A_(k) if s == 0 else B_(k) for s, k in q]
            mid = sum(ang) / len(ang)
            res = [uvf(s, a, mid) for (s, _), a in zip(q, ang)]
            self.face([ia[k % na] if s == 0 else ib[k % nb] for s, k in q],
                      [n3(nA if s == 0 else nB, a, k) for (s, k), a in zip(q, ang)],
                      [e[0] for e in res], res[0][1], material)

    def lathe(self, prof, n, materials, polar=None, strips=4, sharp=38, phase=0.0, cap=(False, False), rings=None, flip=False):
        """prof: (t, r) points. The outside is up (away from the axle) when t grows, and +X when r shrinks; flip turns it. n: segments, one number or one per point. polar: None for strips, else the developed radius at the
        first point (positive grows, negative shrinks). Returns the rings."""
        P = np.asarray(prof, float)
        k = len(P)
        nn = [n] * k if isinstance(n, int) else list(n)
        d = np.diff(P, axis=0)
        ln = np.linalg.norm(d, axis=1)
        bn = np.column_stack([d[:, 1], -d[:, 0]]) / ln[:, None] * (-1 if not flip else 1)
        s = np.concatenate([[0], np.cumsum(ln)])
        R = rings or [self.ring(phase + np.arange(c) * TAU / c, *p) for c, p in zip(nn, P)]
        mm = materials if isinstance(materials, (list, tuple)) else [materials] * (k - 1)
        key = self.key()
        rref = P[:, 1].max()

        def pn(i, b):  # normal at point i seen from band b
            o = i - 1 if b == i else i
            if o < 0 or o >= k - 1 or math.degrees(math.acos(np.clip(bn[b] @ bn[o], -1, 1))) > sharp:
                return bn[b]
            return unit(bn[b] * ln[b] + bn[o] * ln[o])

        for b in range(k - 1):
            def uvf(side, a, mid, b=b):
                q = s[b + side]
                if polar is not None:
                    q = abs(polar) + (q if polar > 0 else -q)
                    return (q * math.sin(a), q * math.cos(a)), key
                w = TAU / strips
                j = math.floor((mid - phase) / w + 1e-9)
                return ((a - phase - j * w) * rref, q), (*key, j)
            self.band(R[b], R[b + 1], pn(b, b), pn(b + 1, b), mm[b], uvf)
        for e, on in ((0, cap[0]), (-1, cap[1])):
            if on:
                c, a = R[e]
                x = (1 if P[-1][0] >= P[0][0] else -1) * (-1 if e == 0 else 1)
                self.face(c, [(x, 0, 0)] * len(c), [(P[e][1] * math.sin(q), P[e][1] * math.cos(q)) for q in a], self.key(), mm[e])
        return R

    # ---- plain solids ------------------------------------------------------------------------------------------
    def box(self, c, size, material, bev=.004, taper=(1, 1)):
        """Box with chamfered edges; normals stay with the big faces, so the chamfers read as round."""
        c, h = np.asarray(c, float), np.asarray(size, float) / 2
        idx = {}
        for ax in range(3):
            for sg in (-1, 1):
                for u in (-1, 1):
                    for w in (-1, 1):
                        a1, a2 = [i for i in range(3) if i != ax]
                        p = np.zeros(3)
                        p[ax], p[a1], p[a2] = sg * h[ax], u * (h[a1] - bev), w * (h[a2] - bev)
                        if p[2] > 0:
                            p[0] *= taper[0]
                            p[1] *= taper[1]
                        idx[ax, sg, u, w] = self.vert(c + p)
        N = np.eye(3)

        def quad(ks):
            nor = [N[k[0]] * k[1] for k in ks]
            ps = [self.v[idx[k]] for k in ks]
            e1 = unit(ps[1] - ps[0])
            e2 = ps[-1] - ps[0]
            e2 = unit(e2 - (e2 @ e1) * e1)
            self.face([idx[k] for k in ks], nor, [((p - ps[0]) @ e1, (p - ps[0]) @ e2) for p in ps], self.key(), material)

        for ax in range(3):
            for sg in (-1, 1):
                quad([(ax, sg, -1, -1), (ax, sg, 1, -1), (ax, sg, 1, 1), (ax, sg, -1, 1)])
        for ax in range(3):  # edges running along ax
            a1, a2 = [i for i in range(3) if i != ax]
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    def k(face, sg, other, along):
                        o = [i for i in range(3) if i != face]
                        val = {ax: along, (a1 if face == a2 else a2): other}
                        return (face, sg, val[o[0]], val[o[1]])
                    quad([k(a1, s1, s2, -1), k(a1, s1, s2, 1), k(a2, s2, s1, 1), k(a2, s2, s1, -1)])
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    quad([(0, sx, sy, sz), (1, sy, sx, sz), (2, sz, sx, sy)])

    def sweep(self, path, prof, material, up=(0, 0, 1), sharp=40, caps=True, scale=None):
        """Closed profile (u, w) swept along a path. u is the side direction, w is up."""
        P, Q = np.asarray(path, float), np.asarray(prof, float)
        k, m = len(P), len(Q)
        T = np.gradient(P, axis=0) if k > 2 else np.repeat([P[-1] - P[0]], k, 0)
        T[0], T[-1] = P[1] - P[0], P[-1] - P[-2]
        rows, frames = [], []
        for i in range(k):
            t = unit(T[i])
            side = unit(np.cross(t, up))
            w = np.cross(side, t)
            sc = 1 if scale is None else scale[i]
            rows.append([self.vert(P[i] + sc * (side * q[0] + w * q[1])) for q in Q])
            frames.append((side, w, t))
        e = np.roll(Q, -1, 0) - Q
        el = np.linalg.norm(e, axis=1)
        en = np.column_stack([e[:, 1], -e[:, 0]]) / el[:, None]
        if np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - Q[:, 1] * np.roll(Q[:, 0], -1)) < 0:
            en = -en

        def pn(j, b):
            o = (j - 1) % m if b == j % m else j % m
            if math.degrees(math.acos(np.clip(en[b] @ en[o], -1, 1))) > sharp:
                return en[b]
            return unit(en[b] * el[b] + en[o] * el[o])

        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        g = np.concatenate([[0], np.cumsum(el)])
        key = self.key()
        for i in range(k - 1):
            for b in range(m):
                q = [(i, b), (i, b + 1), (i + 1, b + 1), (i + 1, b)]
                nor = [frames[a][0] * pn(j, b)[0] + frames[a][1] * pn(j, b)[1] for a, j in q]
                self.face([rows[a][j % m] for a, j in q], nor, [(s[a], g[j]) for a, j in q], key, material)
        if caps:
            for i, sg in ((0, -1), (k - 1, 1)):
                self.face(rows[i], [frames[i][2] * sg] * m, list(map(tuple, Q)), self.key(), material)

    # ---- finish ------------------------------------------------------------------------------------------------
    def build(self, name):
        groups = {}
        for i, k in enumerate(self.isl):
            groups.setdefault(k, []).append(i)
        rect = []
        for k, fs in groups.items():
            p = np.array([q for i in fs for q in self.uv[i]])
            lo, hi = p.min(0), p.max(0)
            rot = (hi - lo)[1] > (hi - lo)[0]
            w, h = (hi - lo)[::-1] if rot else hi - lo
            rect.append((h, w, k, lo, rot))
        rect.sort(key=lambda q: -q[0])
        area = sum(h * w for h, w, *_ in rect)
        best = None
        for W in np.linspace(max(max(w for _, w, *_ in rect), .8 * math.sqrt(area)) * 1.02, 2.6 * math.sqrt(area) + rect[0][1], 60):
            g = W * .004
            x = y = shelf = 0
            pos = {}
            for h, w, k, lo, rot in rect:
                if x + w + g > W and x > 0:
                    x, y, shelf = 0, y + shelf + g, 0
                pos[k] = (x + g, y + g)
                x += w + g
                shelf = max(shelf, h)
            side = max(W, y + shelf) + 2 * g
            if best is None or side < best[0]:
                best = (side, pos)
        side, pos = best
        info = {k: (lo, rot) for _, _, k, lo, rot in rect}
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(map(float, p)) for p in self.v], [], self.f)
        uvl = me.uv_layers.new(name="UVMap")
        li = 0
        for fi, uv in enumerate(self.uv):
            lo, rot = info[self.isl[fi]]
            ox, oy = pos[self.isl[fi]]
            for q in uv:
                a, b = q[0] - lo[0], q[1] - lo[1]
                if rot:
                    a, b = b, a
                uvl.data[li].uv = ((ox + a) / side, (oy + b) / side)
                li += 1
        for m in self.mats:
            me.materials.append(mat(m))
        me.polygons.foreach_set("material_index", self.m)
        me.polygons.foreach_set("use_smooth", [True] * len(self.f))
        me.normals_split_custom_set([tuple(map(float, q)) for ns in self.n for q in ns])
        me.validate(clean_customdata=False)
        me.update()
        me.calc_loop_triangles()
        print(f"MESH {name:16s} {len(me.loop_triangles):6d} triangles   uv metres per unit {side:.2f}", flush=True)
        return me


def obj(name, me, parent=None, loc=(0, 0, 0), rot=None):
    o = bpy.data.objects.new(name, me)
    COL.objects.link(o)
    o.parent = parent
    o.location = loc
    if rot is not None:
        o.rotation_mode = "XYZ"
        o.rotation_euler = rot.to_euler() if isinstance(rot, Matrix) else rot
    return o


def pchip(xs, ys):
    f = skin._mono(xs, ys)
    return lambda x: float(f(x))


# ======================================================================================================================
# Tyre 305/70R22.5: free radius 0.499, section width 0.305
# ======================================================================================================================
def tyre(N=72, inner=False):
    """N: segments where the outline shows (sidewall, shoulder, tread). The tyre of a dual pair that stands inside
    (inner) shows only from under the bus, so it has fewer and no bites."""
    b, R0 = Mesh(), AX["tyre_radius_free"]
    A0 = TAU / (2 * N)  # start half a segment on, so that no bite lies across angle 0
    A = A0 + np.arange(N) * TAU / N
    half = A[::2]
    crown = lambda t: R0 - .0050 * (abs(t) / .121) ** 2.2  # noqa: E731
    edge = (.1210, crown(.1210))
    # outboard sidewall, from under the rim flange to the tread edge: (t, r)
    side = [(.1205, .2958), (.1402, .3170), (.1376, .3225), (.1525, .3850), (.1450, .4520), (.1482, .4553), (.1362, .4765), edge]
    b.lathe(side, [24, *[min(N, 48)] * 3, *[N] * 4], TYRE, polar=.293, sharp=30, flip=True, phase=A0)
    # inboard side: plain
    b.lathe([(-.1205, .2958), (-.1525, .3850), (-.1395, .4680), (-edge[0], edge[1])], [24, 24, 36, N], TYRE, polar=.293, sharp=62, phase=A0)
    # tread: five ribs and four grooves; (left, right) edges of each rib. The two outer grooves carry deep bites in
    # both edges, the two inner ones wander a little from side to side
    ribs = [(-.1210, -.0790), (-.0660, -.0300), (-.0180, .0180), (.0300, .0660), (.0790, .1210)]
    depth = .0135
    key, strips = b.key(), 4
    dl, bite = .0046 / R0, .0140

    turnk = round(TAU * 1e5)
    off = {}  # (ring, angle) -> how far this point stands from the plain edge line

    def uvfor(sa, sb, ra=None, rb=None):
        def uvf(side_, a, mid):
            j = math.floor(mid / (TAU / strips) + 1e-9)
            d = off.get((rb if side_ else ra, round(a * 1e5) % turnk), 0.0)
            return ((a - j * TAU / strips) * R0, (sb if side_ else sa) + d), (*key, j)
        return uvf

    def edge_ring(rid, t, into, start, amp):
        """into: +1 or -1, the direction of the rib seen from its edge. start: side (-1, 1) of the floor point on which the bites stand, or None."""
        start = None if inner else start
        ang, tt = [], []
        for i in range(N):
            if start is not None and i % (N // 24) == 0:  # 24 bites round the tyre
                q = A[i] + start * .0070 / R0  # its tip is seen from the floor point and from the far edge
                ang += [q - dl, q - start * .0015 / R0, q + dl]
                tt += [t, t + into * bite, t]
            else:
                ang.append(A[i])
                tt.append(t + amp * math.cos(24 * (A[i] - A0)))
        tt = np.array(tt)
        off.update({(rid, round(q * 1e5) % turnk): float(v - t) for q, v in zip(ang, tt)})
        return b.ring(np.array(ang), tt, np.array([crown(q) for q in tt]))

    pos, prev = 0.0, None
    for ri, (l, r) in enumerate(ribs):
        L = b.ring(A, l, crown(l)) if ri == 0 else edge_ring((ri, 0), l, 1, {1: -1, 4: -1}.get(ri), {1: .0012, 2: .0024, 3: -.0024, 4: .0012}.get(ri, 0))
        R = b.ring(A, r, crown(r)) if ri == 4 else edge_ring((ri, 1), r, -1, {0: 1, 3: 1}.get(ri), {0: -.0012, 1: -.0024, 2: .0024, 3: -.0012}.get(ri, 0))
        sl = 2.2 * .0050 / .121
        nl, nr = unit((sl * l / .121, 1)), unit((sl * r / .121, 1))
        if prev is not None:  # groove: sloping walls to a half-density floor line
            g0, g1 = prev[1], l
            c, w = (g0 + g1) / 2, (g1 - g0) / 2
            F = b.ring(half, c, crown(c) - depth)
            wl = math.hypot(depth, w)
            b.band(prev[0], F, unit((depth, w * .5)), (0.0, 1.0), TYRE, uvfor(pos, pos + wl, ra=(ri - 1, 1)))
            b.band(F, L, (0.0, 1.0), unit((-depth, w * .5)), TYRE, uvfor(pos + wl, pos + 2 * wl, rb=(ri, 0)))
            pos += 2 * wl
        b.band(L, R, nl, nr, TYRE, uvfor(pos, pos + r - l, (ri, 0), (ri, 1)))
        pos += r - l
        prev = (R, r)
    return b.build("TyreInner" if inner else "Tyre")


def tyre_marks():
    """Moulded pads on the outboard sidewall: block shapes only, no letters."""
    b = Mesh()

    def surf(r):
        return float(np.interp(r, [.3225, .3850, .4520], [.1376, .1525, .1450]))

    def pad(a0, a1, r0, r1, h=.0011, c=.0011):
        key = b.key()
        low, top = [], []
        for r, a, sr, sa in ((r0, a0, -1, -1), (r0, a1, -1, 1), (r1, a1, 1, 1), (r1, a0, 1, -1)):
            rr = r + sr * c
            aa = a + sa * c / r
            low.append(b.vert((surf(rr) - .0006, rr * math.sin(aa), rr * math.cos(aa))))
            top.append(b.vert((surf(r) + h, r * math.sin(a), r * math.cos(a))))
        f = lambda ids: [(b.v[i][1], b.v[i][2]) for i in ids]  # noqa: E731
        b.face(top, [(1, 0, 0)] * 4, f(top), key, TYRE)
        am, rm = (a0 + a1) / 2, (r0 + r1) / 2
        out = [(-1, 0), (0, 1), (1, 0), (0, -1)]
        for i in range(4):
            j = (i + 1) % 4
            dr, da = out[i]
            n = np.array([.8, dr * math.sin(am) + da * math.cos(am), dr * math.cos(am) - da * math.sin(am)])
            ids = [low[i], low[j], top[j], top[i]]
            b.face(ids, [n] * 4, f(ids), key, TYRE)
        return rm

    # two big groups opposite each other, and two rows of small code blocks
    for base in (0.0, math.pi):
        a = base - .16
        for w in (.028, .018, .032, .022):
            da = w / .400
            pad(a, a + da, .3900, .4180)
            a += da + .0095 / .400
    for base in (math.pi * .5,):
        a = base - .10
        for w in (.019, .012, .024):
            da = w / .345
            pad(a, a + da, .3390, .3510, h=.0008, c=.0008)
            a += da + .0055 / .345
    return b.build("TyreMarks")


# ======================================================================================================================
# Rim 22.5 x 9.00, ten hand holes, convex face towards +X with its mounting plane at t = FACE
# ======================================================================================================================
FACE, DISC_T = DUAL - .0005, .0215
HOLE_R, HOLE = .242, .0285
BORE = .1405


def rim(chamfer=True, H=16, N=50, name="Rim"):
    b = Mesh()
    S = N // 10
    A = np.arange(N) * TAU / N
    f0 = FACE
    dome = pchip([.2100, .2125, .2250, .2380, .2500, .2600, .2680, .2720], [f0 - .0032, f0 - .0050, f0 - .0135, f0 - .0245, f0 - .0385, f0 - .0540, f0 - .0720, f0 - .0850])

    def dn(r):
        e = 5e-4
        return unit((1, -(dome(r + e) - dome(r - e)) / (2 * e)))
    rs = np.linspace(.2125, .2715, 40)
    back = np.array([(r - DISC_T * dn(r)[1], dome(r) - DISC_T * dn(r)[0]) for r in rs])
    rb0, rb1 = back[0], (.2570, f0 - .0900)
    keep = [p for p in back[::4] if p[0] < .2530]
    bt = pchip([.180, *[p[0] for p in keep], rb1[0]], [f0 - DISC_T - .0001, *[p[1] for p in keep], rb1[1]])

    def bn(r):
        e = 5e-4
        return -unit((1, -(bt(r + e) - bt(r - e)) / (2 * e)))
    ra, rc = .2700, .2125
    pa, pc = (dome(ra), ra), (dome(rc), rc)
    # lip and channel on the convex side
    front = [(.1225, .3000), (.1268, .2958), (.1232, .2888), (.0900, .2795), pa]
    Rf = b.lathe(front, N, [LIP, LIP, ALLOY, ALLOY], strips=5, sharp=75)  # the flange and its creases show in outline
    ringA = Rf[-1]
    n3 = 30
    # mounting face
    Rm = b.lathe([(f0, BORE), (f0, .2030), pc], [25, N, N], ALLOY, polar=BORE, sharp=75, flip=True)
    ringC = Rm[-1]
    # concave side: lip, bead seat, ridge, well, barrel
    dish = [(-.1225, .3000), (-.1268, .2958), (-.1232, .2888), (-.1080, .2822), (-.0620, .2715), (-.0400, .2530), (rb1[1], rb1[0])]
    Rd = b.lathe(dish, [N, N, N, N, N, n3, n3], [LIP, LIP, ALLOY, ALLOY, ALLOY, ALLOY], strips=5, sharp=75, flip=True)
    ringB = Rd[-1]
    Rk = b.lathe([(f0 - DISC_T, BORE), (rb0[1], rb0[0])], [25, n3], ALLOY, polar=BORE)
    ringK = Rk[-1]

    # the holed zones
    w = TAU / 10
    n0 = dn(HOLE_R)
    s_f = np.concatenate([[0], np.cumsum(np.hypot(np.diff(np.linspace(rc, ra, 60)), np.diff([dome(q) for q in np.linspace(rc, ra, 60)])))])
    dev_f = lambda r: rc + np.interp(r, np.linspace(rc, ra, 60), s_f)  # noqa: E731
    lb = np.linspace(rb0[0], rb1[0], 60)
    s_b = np.concatenate([[0], np.cumsum(np.hypot(np.diff(lb), np.diff([bt(q) for q in lb])))])
    dev_b = lambda r: rb0[0] + np.interp(r, lb, s_b)  # noqa: E731
    kf, kb = b.key("dome"), b.key("back")

    def polar(p, dev):
        r, a = math.hypot(p[1], p[2]), math.atan2(p[1], p[2])
        q = float(dev(r))
        return (q * math.sin(a), q * math.cos(a))

    def nrm(p, fn):
        r, a = math.hypot(p[1], p[2]), math.atan2(p[1], p[2])
        q = fn(r)
        return np.array([q[0], q[1] * math.sin(a), q[1] * math.cos(a)])

    rmid = .2440
    webF = [b.vert((dome(rmid), rmid * math.sin(k * w), rmid * math.cos(k * w))) for k in range(10)]
    rmb = .2290
    webB = [b.vert((bt(rmb), rmb * math.sin(k * w), rmb * math.cos(k * w))) for k in range(10)]
    phi = (np.arange(H) + .5) * TAU / H
    for k in range(10):
        a = (k + .5) * w
        sa, ca = math.sin(a), math.cos(a)
        er, et, ex = np.array([0, sa, ca]), np.array([0, ca, -sa]), np.array([1, 0, 0])
        N0 = ex * n0[0] + er * n0[1]
        U = er * n0[0] - ex * n0[1]  # up the slope, away from the axle
        C = ex * dome(HOLE_R) + er * HOLE_R

        def on(p, surf_t, sg):
            lo, hi = -.05, .05
            for _ in range(48):
                m = (lo + hi) / 2
                q = p + N0 * m
                if (q[0] - surf_t(math.hypot(q[1], q[2]))) * sg > 0:
                    hi = m
                else:
                    lo = m
            return p + N0 * m

        def hole(rad, surf_t, down=0.0):
            return [b.vert(on(C + rad * (math.cos(q) * U + math.sin(q) * et), surf_t, 1) - N0 * down) for q in phi]

        def zone(outer, inner, webs, ring, fn, dev, key, S, N):
            """Fill between the sector outline and the hole."""
            j0 = k * S
            loop = [outer[0][(j0 + i) % N] for i in range(S + 1)] + [webs[(k + 1) % 10]]
            loop += [inner[0][(j0 + i) % N] for i in range(S, -1, -1)] + [webs[k]]
            loc = lambda i: math.atan2((b.v[i] - C) @ et, (b.v[i] - C) @ U) % TAU  # noqa: E731
            la, ha = [loc(i) for i in loop], [loc(i) for i in ring]
            o = int(np.argmin(la))
            loop, la = loop[o:] + loop[:o], la[o:] + la[:o]
            if la[1] > la[-1]:
                loop, la = [loop[0]] + loop[:0:-1], [la[0]] + la[:0:-1]
            o = int(np.argmin(ha))
            hr, ha = list(ring[o:]) + list(ring[:o]), ha[o:] + ha[:o]
            nl, nh = len(loop), len(hr)
            i = j = 0
            La = lambda i: la[i % nl] + TAU * (i // nl)  # noqa: E731
            Ha = lambda j: ha[j % nh] + TAU * (j // nh)  # noqa: E731
            while i < nl or j < nh:
                pick = i < nl and (j >= nh or La(i) + La(i + 1) < Ha(j) + Ha(j + 1))
                tri = [loop[i % nl], loop[(i + 1) % nl], hr[j % nh]] if pick else [loop[i % nl], hr[(j + 1) % nh], hr[j % nh]]
                i, j = (i + 1, j) if pick else (i, j + 1)
                b.face(tri, [nrm(b.v[q], fn) for q in tri], [polar(b.v[q], dev) for q in tri], key, ALLOY)

        wall_n = [-(math.cos(q) * U + math.sin(q) * et) for q in phi]
        if chamfer:
            e0, e1 = hole(HOLE + .0026, dome), hole(HOLE, dome, .0024)
        else:
            e0 = e1 = hole(HOLE, dome)
        e2 = hole(HOLE, bt)
        zone(ringA, ringC, webF, e0, dn, dev_f, kf, S, N)
        zone(ringB, ringK, webB, e2, bn, dev_b, kb, 3, n3)
        kw = b.key("wall")
        for i in range(H):
            j = (i + 1) % H
            u0, u1 = i * HOLE * TAU / H, (i + 1) * HOLE * TAU / H
            if chamfer:
                b.face([e0[i], e0[j], e1[j], e1[i]], [nrm(b.v[e0[i]], dn), nrm(b.v[e0[j]], dn), wall_n[j], wall_n[i]], [(u0, .026), (u1, .026), (u1, .0225), (u0, .0225)], kw, ALLOY)
            b.face([e1[i], e1[j], e2[j], e2[i]], [wall_n[i], wall_n[j], wall_n[j], wall_n[i]], [(u0, .0215), (u1, .0215), (u1, 0), (u0, 0)], kw, ALLOY)
    return b.build(name)


# ======================================================================================================================
# Nuts, links, valves
# ======================================================================================================================
NUT_R = .1675


def nut(foot):
    """M22 hub nut, 33 mm across flats, standing on t = 0 and pointing to +X. foot: with its flange (hidden by the links)."""
    b = Mesh()
    r = .0165 / math.cos(math.pi / 6)
    m = "VehicleMetalDark | wheel nut"
    P = ([(.0010, .0232)] if foot else []) + [(.0070, r), (.0405, r), (.0445, .0152)]
    key = b.key()
    A = np.arange(6) * TAU / 6 + TAU / 12
    R = [b.ring(A, *p) for p in P]
    for k in range(len(P) - 1):
        for i in range(6):
            j = (i + 1) % 6
            am = A[i] + TAU / 12
            flat = np.array([0, math.sin(am), math.cos(am)])
            slope = ([.9] if foot else [])[k:k + 1] or [[0, .9][k - bool(foot)]]
            slope = slope[0]
            n = flat + np.array([slope, 0, 0])
            u0, u1 = i * r, (i + 1) * r
            b.face([R[k][0][i], R[k][0][j], R[k + 1][0][j], R[k + 1][0][i]], [n] * 4, [(u0, P[k][0]), (u1, P[k][0]), (u1, P[k + 1][0] + .001), (u0, P[k + 1][0] + .001)], (*key, k), m)
    b.face(R[-1][0], [(1, 0, 0)] * 6, [(P[-1][1] * math.sin(a), P[-1][1] * math.cos(a)) for a in A], b.key(), STEEL)
    return b.build("WheelNutRear" if foot else "WheelNut")


def link():
    """Red plastic link that clips over two neighbouring nuts. Local frame: the hub axis; middle at angle 0."""
    b = Mesh()
    m = "VehicleTrimSatin | nut link"
    c = [np.array([0, NUT_R * math.sin(s * math.pi / 10), NUT_R * math.cos(s * math.pi / 10)]) for s in (-1, 1)]
    for q in c:
        b.M = Matrix.Translation(q)
        b.lathe([(.0050, .0248), (.0160, .0244), (.0178, .0172)], 9, m, polar=-.05, sharp=80)
    b.M = None
    # the bar: a ribbed strap between the rings, following the bolt circle
    a0 = math.pi / 10 - .0215 / NUT_R
    A = np.linspace(-a0, a0, 5)
    key = b.key()
    rows = []
    for i, a in enumerate(A):
        hgt = .0155 if i % 2 else .0120
        er, w = np.array([0, math.sin(a), math.cos(a)]), .0120
        rows.append([b.vert(er * (NUT_R - w - .0015) + [.0030, 0, 0]), b.vert(er * (NUT_R - w) + [hgt, 0, 0]), b.vert(er * (NUT_R + w) + [hgt, 0, 0]), b.vert(er * (NUT_R + w + .0015) + [.0030, 0, 0])])
    for i in range(len(A) - 1):
        for s, n in ((0, (0, -1)), (1, (1, 0)), (2, (0, 1))):
            q = [rows[i][s], rows[i][s + 1], rows[i + 1][s + 1], rows[i + 1][s]]
            am = (A[i] + A[i + 1]) / 2
            nn = np.array([n[0], n[1] * math.sin(am), n[1] * math.cos(am)])
            if s == 1:
                p = [b.v[t] for t in q]
                nn = unit(np.cross(p[1] - p[0], p[3] - p[0]))
                nn = nn if nn[0] > 0 else -nn
            v0 = [0, .014, .042, .056]
            b.face(q, [nn] * 4, [(A[i] * NUT_R, v0[s]), (A[i] * NUT_R, v0[s + 1]), (A[i + 1] * NUT_R, v0[s + 1]), (A[i + 1] * NUT_R, v0[s])], key, m)
    return b.build("NutLink")


def valve():
    """Tyre valve, base at the origin, pointing to +X."""
    b = Mesh()
    b.lathe([(-.003, .0085), (.0060, .0070), (.0065, .0043), (.0325, .0043), (.0330, .0057), (.0450, .0050)], 5, [STEEL, STEEL, STEEL, DARK, DARK], sharp=30, strips=1, cap=(False, True))
    return b.build("Valve")


# ======================================================================================================================
# Hubs and brakes
# ======================================================================================================================
def bolts(b, n, r, t, rad, h, material, phase=0.0, sides=6, dome=.0):
    for k in range(n):
        a = phase + k * TAU / n
        b.M = Matrix.Translation((t, r * math.sin(a), r * math.cos(a)))
        b.lathe([(-.001, rad), (h, rad - .0006)], sides, material, sharp=30, strips=1, phase=a, cap=(False, True))
    b.M = None


def hub_front():
    """Front hub: pilot ring, recessed black face with fourteen bolts, grey cap. Origin on the tyre centre."""
    b = Mesh()
    H, C = "VehicleMetalDark | hub", "VehicleMetalCast | hub cap"
    f = FACE
    b.lathe([(f - .012, BORE - .0008), (f + .0050, BORE - .0008), (f + .0082, .1365), (f + .0082, .1280), (f - .0160, .1150), (f - .0160, .0570)], [48, 48, 48, 48, 48, 24], H, polar=-.36, sharp=32)
    bolts(b, 14, .0880, f - .0160, .0078, .0085, STEEL, phase=TAU / 28)
    b.lathe([(f - .0170, .0610), (f - .0075, .0605), (f - .0045, .0575), (f - .0035, .0230), (f + .0005, .0215)], [40, 40, 40, 20, 20], C, polar=-.12, sharp=32, cap=(False, True))
    # flange that carries the disc wheel, and the bell of the brake disc
    b.lathe([(f - DISC_T - .0010, .2010), (f - DISC_T - .0180, .1990), (.0880, .1420)], 16, "VehicleMetalCast", sharp=30, polar=.14, flip=True)
    return b.build("HubFront")


def hub_rear():
    """Rear hub seen down the dish: pilot, axle flange with ten studs, drive snout and core. Origin on the dual plane."""
    b = Mesh()
    H = "VehicleMetalDark | hub"
    b.lathe([(.010, BORE - .0008), (.0290, BORE - .0008), (.0320, .1365), (.0340, .1240), (.0545, .1180), (.0550, .0800)], [48, 48, 48, 48, 48, 24], H, polar=-.36, sharp=32)
    bolts(b, 10, .1010, .0550, .0095, .0120, STEEL, phase=TAU / 20)
    b.lathe([(.0545, .0850), (.0920, .0700), (.1960, .0650), (.2020, .0610), (.2020, .0550), (.1950, .0400)], [32, 32, 32, 32, 32, 16], H, strips=2, sharp=32)
    b.lathe([(.1935, .0400), (.2180, .0390), (.2220, .0350)], 28, "VehicleMetalCast | hub cap", polar=-.10, sharp=50, cap=(False, True))
    b.lathe([(-.0240, .2010), (-.0420, .1990), (-.1300, .1420)], 16, "VehicleMetalCast", sharp=30, polar=.14, flip=True)
    return b.build("HubRear")


def brake_disc():
    """Vented rotor, 434 mm; the inboard face looks to -X."""
    b = Mesh()
    b.lathe([(-.0225, .1300), (-.0225, .2165), (.0225, .2165), (.0225, .1400)], 18, "VehicleBrakeDisc", polar=.14, sharp=30)
    return b.build("BrakeDisc")


def caliper():
    """Sliding caliper over the rim of the rotor at angle 0 (up), with its spring brake chamber inboard."""
    b, c = Mesh(), "VehicleCaliper"
    b.box((-.012, 0, .180), (.124, .224, .106), c, bev=.014, taper=(.90, .80))
    b.M = Matrix.Translation((-.066, 0, .148))
    b.lathe([(.0, .044), (-.022, .076), (-.050, .080), (-.062, .080), (-.112, .072), (-.122, .050)], 10, [DARK, DARK, STEEL, DARK, DARK], sharp=34, strips=2, flip=True, cap=(False, True))
    b.M = None
    return b.build("Caliper")


# ======================================================================================================================
# Axles and springs
# ======================================================================================================================
def oct_prof(w, h, c):
    w, h = w / 2, h / 2
    return [(w, -h + c), (w, h - c), (w - c, h), (-w + c, h), (-w, h - c), (-w, -h + c), (-w + c, -h), (w - c, -h)]


def tube(b, path, r, material, n=8, up=(0, 0, 1)):
    b.sweep(path, [(r * math.cos(q), r * math.sin(q)) for q in np.arange(n) * TAU / n], material, up=up, sharp=60)


def spring(name, r, h):
    """Rolling-lobe air spring with its plates, base at the origin."""
    b, m = Mesh(), "VehicleTrimBlack | air spring"
    b.M = Matrix.Rotation(-math.pi / 2, 4, "Y")
    b.lathe([(0, .70 * r), (.36 * h, .74 * r), (.33 * h, .95 * r), (.42 * h, r), (.84 * h, .97 * r), (.95 * h, .84 * r), (h, .84 * r)], 11,
            [DARK, m, m, m, m, STEEL], sharp=60, strips=1, cap=(True, True))
    return b.build(name)


def front_axle():
    """Dropped beam. Its ends stand on the steering axis inside the rims, so the wheels can turn about them.
    World frame about the axle centre."""
    b, m = Mesh(), "VehicleUnderbody | axle"
    z = -HZ
    half = [(.0, .245), (.54, .245), (.655, .272), (.760, .360), (.880, .446), (FX, .465)]
    path = [(-x, 0, h + z) for x, h in half[:0:-1]] + [(x, 0, h + z) for x, h in half[1:]]
    sc = [.92, .92, 1.05, 1.05, 1, 1, 1.05, 1.05, .92, .92]
    b.sweep(path, oct_prof(.100, .108, .020), m, scale=sc, caps=False)
    for s in (-1, 1):
        b.M = Matrix.Translation((s * FX, 0, 0)) @ Matrix.Rotation(-math.pi / 2, 4, "Y")
        b.lathe([(-.110, .036), (-.080, .040), (.058, .036)], 9, m, sharp=30, strips=1, cap=(True, True))
        b.M = None
        tube(b, [(s * .46, .02, .238 + z), (s * .435, .66, .270 + z)], .024, m, n=6)
        b.box((s * .800, 0, .500 + z), (.072, .110, .140), m, bev=.010, taper=(1.10, 1.10))
        b.box((s * .787, 0, .822 + z), (.088, .084, .020), m, bev=.004)
    return b.build("AxleFront")


def tie_rod():
    """Joins the two steering arms. Origin on the axle centre. Move it by -0.150 sin(steer) in X and
    -0.150 (1 - cos(steer)) in Y, and turn it by -0.1135 sin(steer) radians about Z, when the wheels turn."""
    b = Mesh()
    tube(b, [(-.985, .150, -.205), (.985, .150, -.205)], .018, "VehicleUnderbody | axle", n=6)
    return b.build("TieRod")


def knuckle():
    """Hub carrier outboard of the king pin and its steering arm; turns with the wheel. Origin on the tyre centre."""
    b, m = Mesh(), "VehicleUnderbody | axle"
    b.lathe([(.034, .098), (.040, .134), (.060, .134)], 14, "VehicleMetalCast", sharp=40, strips=1, cap=(True, False))
    b.sweep([(.050, .02, -.090), (-.020, .085, -.160), (-.112, .150, -.205)], oct_prof(.050, .032, .008), m)
    return b.build("Knuckle")


def rear_axle():
    """Hypoid axle: housing arms, bowl with its cover, drive flange and spring carriers. World frame about the axle centre."""
    b, m = Mesh(), "VehicleUnderbody | axle"
    b.lathe([(-.786, .134), (-.735, .134), (-.700, .074), (-.30, .084), (-.15, .185), (-.01, .214), (.13, .192), (.29, .086), (.700, .074), (.735, .134), (.786, .134)], 14, m, sharp=60, strips=2, cap=(True, True))
    b.M = Matrix.Translation((.02, .13, 0)) @ Matrix.Rotation(math.pi / 2, 4, "Z")
    b.lathe([(.0, .165), (.060, .146), (.110, .100), (.190, .078), (.192, .094), (.212, .094)], 12, m, sharp=40, strips=1, cap=(False, True))
    b.M = None
    for s in (-1, 1):
        b.sweep([(s * .452, -.50, -.022), (s * .452, -.22, -.012), (s * .452, 0, .104), (s * .452, .22, -.012), (s * .452, .50, -.022)], oct_prof(.075, .060, .012), m)
        tube(b, [(s * .40, -.06, -.095), (s * .34, -.546, -.085)], .024, m, n=6)
    return b.build("AxleRear")


# ======================================================================================================================
# Assembly
# ======================================================================================================================
M_ty, M_mk, M_rm, M_nf, M_nr, M_lk, M_vl = tyre(), tyre_marks(), rim(), nut(False), nut(True), link(), valve()
M_ti, M_ri = tyre(48, inner=True), rim(False, 8, 40, "RimInner")  # the inner wheel of a rear pair
M_hf, M_hr, M_bd, M_cp, M_kn = hub_front(), hub_rear(), brake_disc(), caliper(), knuckle()
M_sf, M_sr = spring("AirSpringFront", .060, .240), spring("AirSpringRear", .118, .298)
HALF = Matrix.Rotation(math.pi, 3, "Z")
PH_FR = math.radians(8.5)


def empty(name, loc=(0, 0, 0), parent=None, size=.12):
    o = bpy.data.objects.new(name, None)
    COL.objects.link(o)
    o.empty_display_size = size
    o.location = loc
    o.parent = parent
    return o


for tag, sx, front in (("FL", 1, True), ("FR", -1, True), ("RL", 1, False), ("RR", -1, False)):
    out = Matrix.Identity(3) if sx > 0 else HALF  # turns the +X-outboard meshes to this side
    hub = empty(f"Wheel_{tag}", (sx * (FX if front else RX), FY if front else RY, HZ), size=.3)
    spin = empty(f"Wheel_{tag}_Spin", parent=hub, size=.2)

    def put(name, me, parent, t=0.0, rot=None):
        o = obj(f"{name}_{tag}", me, parent)
        o.matrix_local = Matrix.Translation(out @ Vector((t, 0, 0))) @ (out @ (rot or Matrix.Identity(3))).to_4x4()
        return o

    def at(name, me, parent, t, r, a, rot=None):
        o = obj(name, me, parent)
        p = Vector((t, r * math.sin(a), r * math.cos(a)))
        o.matrix_local = Matrix.Translation(out @ p) @ (out @ (rot or Matrix.Identity(3))).to_4x4()
        return o

    ph = {"FR": PH_FR}.get(tag, 0.0)  # disc, nuts and hub of this wheel, as in photo A
    turn = {"FL": 0.0, "FR": .35, "RL": .9, "RR": 2.1}[tag]  # each wheel stands at its own angle
    if front:
        put("Tyre", M_ty, spin, rot=Matrix.Rotation(turn, 3, "X"))
        put("TyreMarks", M_mk, spin, rot=Matrix.Rotation(turn, 3, "X"))
        put("Rim", M_rm, spin, rot=Matrix.Rotation(-ph, 3, "X"))
        put("Hub", M_hf, spin, rot=Matrix.Rotation(-ph, 3, "X"))
        put("BrakeDisc", M_bd, spin, t=.066)
        put("Caliper", M_cp, hub, t=.066, rot=Matrix.Rotation(-math.radians(12) * sx, 3, "X"))
        kn = put("Knuckle", M_kn, hub)
        base, z0 = FACE, 0
    else:
        put("Tyre_Outer", M_ty, spin, t=DUAL, rot=Matrix.Rotation(turn, 3, "X"))
        put("TyreMarks", M_mk, spin, t=DUAL, rot=Matrix.Rotation(turn, 3, "X"))
        put("Tyre_Inner", M_ti, spin, t=-DUAL, rot=Matrix.Rotation(turn + 1.3, 3, "X") @ HALF)
        put("Rim_Outer", M_rm, spin, t=DUAL, rot=HALF)
        put("Rim_Inner", M_ri, spin, t=-DUAL)
        put("Hub", M_hr, spin)
        put("BrakeDisc", M_bd, spin, t=-.150)
        put("Caliper", M_cp, hub, t=-.150, rot=Matrix.Rotation(-math.radians(75) * sx, 3, "X"))
        base = DISC_T + .0005
    for k in range(10):
        a = k * TAU / 10 + ph
        at(f"WheelNut_{tag}_{k + 1}", M_nf if front else M_nr, spin, base, NUT_R, a, Matrix.Rotation(-a + .2 * (k % 3), 3, "X"))
    if front:
        for k in range(5):
            o = obj(f"NutLink_{tag}_{k + 1}", M_lk, spin)
            o.matrix_local = Matrix.Translation(out @ Vector((base, 0, 0))) @ (out @ Matrix.Rotation(-(4 * k + 1) * math.pi / 10 - ph, 3, "X")).to_4x4()
        at(f"Valve_{tag}", M_vl, spin, .090, .2788, ph, Matrix.Rotation(-ph, 3, "X") @ Matrix.Rotation(math.radians(-6), 3, "Y"))
    else:
        at(f"Valve_{tag}", M_vl, spin, DUAL + .045, .2640, 0, Matrix.Rotation(math.radians(24), 3, "Y"))

fa = obj("Axle_Front", front_axle(), loc=(0, FY, HZ))
obj("TieRod_Front", tie_rod(), loc=(0, FY, HZ))
ra = obj("Axle_Rear", rear_axle(), loc=(0, RY, HZ))
for s, n in ((1, "L"), (-1, "R")):
    obj(f"AirSpring_F{n}", M_sf, loc=(s * .805, FY, .571))
    for d, q in ((-1, "1"), (1, "2")):
        obj(f"AirSpring_R{n}{q}", M_sr, loc=(s * .452, RY + d * .415, HZ + .011))

if __name__ == "__main__":
    stage.save_part("wheels")

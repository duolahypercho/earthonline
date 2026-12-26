"""Small mesh kit for the cabin: every primitive writes its own flat UV chart in metres, charts are packed per object.
Used by build/cabin.py only."""
import math

import bmesh
import bpy
import mats
import numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import tessellate_polygon

A = np.asarray


def unit(v):
    v = A(v, float)
    return v / np.linalg.norm(v)


# ---------- 2D outlines (counter-clockwise lists of points) ----------
def fillet(pts, r, n=4, closed=True):
    """Round the corners of a polyline (2D or 3D). r is one radius or one per point."""
    pts = [A(p, float) for p in pts]
    k = len(pts)
    rs = [r] * k if np.isscalar(r) else list(r)
    out = []
    for i, p in enumerate(pts):
        if not closed and i in (0, k - 1) or rs[i] <= 0:
            out.append(p)
            continue
        a, b = pts[i - 1] - p, pts[(i + 1) % k] - p
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        a, b = a / la, b / lb
        ang = math.acos(np.clip(a @ b, -1, 1))
        if ang > math.pi - 1e-3:
            out.append(p)
            continue
        t = min(rs[i] / math.tan(ang / 2), la * .49, lb * .49)
        rr = t * math.tan(ang / 2)
        c = p + unit(a + b) * rr / math.sin(ang / 2)
        u, w = p + a * t - c, p + b * t - c
        th = math.acos(np.clip(unit(u) @ unit(w), -1, 1))
        for j in range(n + 1):
            f = j / n
            out.append(c + (math.sin((1 - f) * th) * u + math.sin(f * th) * w) / math.sin(th))
    return np.array(out)


def offset(poly, d):
    """Move every edge of a counter-clockwise polygon inward by d."""
    p = A(poly, float)
    k = len(p)
    out = []
    for i in range(k):
        e0, e1 = unit(p[i] - p[i - 1]), unit(p[(i + 1) % k] - p[i])
        n0, n1 = np.array([-e0[1], e0[0]]), np.array([-e1[1], e1[0]])
        m = n0 + n1
        out.append(p[i] + m * d / max(.2, (m @ n0)))
    return np.array(out)


def rrect(w, h, r, n=4, at=(0, 0)):
    x, y = w / 2, h / 2
    return fillet([(-x, -y), (x, -y), (x, y), (-x, y)], r, n) + A(at, float)


def circle(r, n, at=(0, 0)):
    t = np.arange(n) / n * 2 * math.pi
    return np.column_stack([np.cos(t), np.sin(t)]) * r + A(at, float)


def spline(pts, step=.06, lo=2):
    """Centripetal Catmull-Rom through 3D points."""
    p = [A(q, float) for q in pts]
    p = [2 * p[0] - p[1], *p, 2 * p[-1] - p[-2]]
    out = [p[1]]
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1:i + 3]
        t = np.cumsum([0, *[max(1e-6, np.linalg.norm(b - a)) ** .5 for a, b in ((p0, p1), (p1, p2), (p2, p3))]])
        # segments by turn and length
        turn = math.acos(np.clip(unit(p2 - p0) @ unit(p3 - p1), -1, 1))
        n = max(lo if turn > .02 else 1, int(math.ceil(turn / .30)))
        for s in np.linspace(t[1], t[2], n + 1)[1:]:
            a1 = (t[1] - s) / (t[1] - t[0]) * p0 + (s - t[0]) / (t[1] - t[0]) * p1
            a2 = (t[2] - s) / (t[2] - t[1]) * p1 + (s - t[1]) / (t[2] - t[1]) * p2
            a3 = (t[3] - s) / (t[3] - t[2]) * p2 + (s - t[2]) / (t[3] - t[2]) * p3
            b1 = (t[2] - s) / (t[2] - t[0]) * a1 + (s - t[0]) / (t[2] - t[0]) * a2
            b2 = (t[3] - s) / (t[3] - t[1]) * a2 + (s - t[1]) / (t[3] - t[1]) * a3
            out.append((t[2] - s) / (t[2] - t[1]) * b1 + (s - t[1]) / (t[2] - t[1]) * b2)
    return np.array(out)


class Part:
    def __init__(self, name, mirror=1):
        self.name, self.s = name, mirror
        self.v, self.f, self.m, self.uv, self.charts, self.mats = [], [], [], [], [], []

    def mat(self, m):
        m = m if not isinstance(m, str) else mats.get(m)
        if m not in self.mats:
            self.mats.append(m)
        return self.mats.index(m)

    # ---------- basic faces ----------
    def _add(self, V, F, UV, mat, chart_of=None, solid=False, want=None):
        """V points, F index tuples, UV per-face corner list, chart_of face -> chart number (local)."""
        V = A(V, float)
        if self.s < 0:
            V = V * [-1, 1, 1]
            if want is not None:
                want = A(want, float) * [-1, 1, 1]
        flip = False
        if solid or want is not None:
            tot, vec = 0., np.zeros(3)
            c = V.mean(0)
            for f in F:
                a = V[f[0]] - c
                for i in range(1, len(f) - 1):
                    b, d = V[f[i]] - c, V[f[i + 1]] - c
                    tot += a @ np.cross(b, d)
                    vec += np.cross(b - a, d - a)
            flip = tot < 0 if solid else vec @ A(want, float) < 0
        elif self.s < 0:
            flip = True
        o, mi = len(self.v), self.mat(mat)
        self.v.extend(V.tolist())
        base = {}
        for k, (f, u) in enumerate(zip(F, UV)):
            f, u = list(f), [tuple(q) for q in u]
            if flip:
                f, u = f[::-1], u[::-1]
            c = chart_of[k] if chart_of is not None else 0
            if c not in base:
                base[c] = len(self.charts)
                self.charts.append([])
            self.charts[base[c]].append(len(self.f))
            self.f.append([o + i for i in f])
            self.uv.append(u)
            self.m.append(mi)

    def grid(self, P, mat, cu=False, want=None, solid=False, maxlen=1.3, caps=False):
        """P[i][j]: rows along, columns across. cu closes the columns."""
        P = A(P, float)
        r, c = P.shape[:2]
        w = c if cu else c - 1
        du = np.linalg.norm(np.diff(np.concatenate([P, P[:, :1]], 1), axis=1), axis=2).max(0)
        dv = np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1)
        U, W = np.concatenate([[0], np.cumsum(du)]), np.concatenate([[0], np.cumsum(dv)])
        F, UV, C, ch, st = [], [], [], 0, 0.
        for i in range(r - 1):
            if W[i + 1] - st > maxlen and W[i] > st:
                ch, st = ch + 1, W[i]
            for j in range(w):
                q = [(i, j), (i, (j + 1) % c), (i + 1, (j + 1) % c), (i + 1, j)]
                uv = [(U[j], W[i]), (U[j + 1], W[i]), (U[j + 1], W[i + 1]), (U[j], W[i + 1])]
                idx = [a * c + b for a, b in q]
                # drop collapsed corners
                keep = [k for k in range(4) if np.linalg.norm(P[q[k]] - P[q[k - 1]]) > 1e-7]
                if len(keep) < 3:
                    continue
                F.append([idx[k] for k in keep])
                UV.append([uv[k] for k in keep])
                C.append(ch)
        if caps:
            for i, k in ((0, 'a'), (r - 1, 'b')):
                pts = P[i]
                n = unit(np.cross(pts[1] - pts[0], pts[c // 2] - pts[0]))
                e = unit(pts[1] - pts[0])
                g = np.cross(n, e)
                T = [(float((p - pts[0]) @ e), float((p - pts[0]) @ g)) for p in pts]
                f = [i * c + j for j in range(c)]
                if i == 0:
                    f, T = f[::-1], T[::-1]
                F.append(f)
                UV.append(T)
                C.append(k)
        self._add(P.reshape(-1, 3), F, UV, mat, C, solid or caps, want)

    def poly(self, pts, mat, want, holes=()):
        """Flat face, holes allowed."""
        loops = [A(p, float) for p in (pts, *holes)]
        allp = np.vstack(loops)
        n = unit(want)
        e = unit(np.cross(n, [0, 0, 1]) if abs(n[2]) < .9 else np.cross(n, [0, 1, 0]))
        g = np.cross(n, e)
        if len(loops) == 1 and len(pts) <= 4:
            tris = [tuple(range(len(pts)))]
        else:
            flat = [[Vector((p @ e, p @ g, 0)) for p in q] for q in loops]
            tris = [t for t in tessellate_polygon(flat)]
        uv = [[(float(allp[i] @ e), float(allp[i] @ g)) for i in t] for t in tris]
        # make the triangles agree with each other
        F, UV = [], []
        for t, u in zip(tris, uv):
            a = sum(u[i][0] * u[(i + 1) % len(u)][1] - u[(i + 1) % len(u)][0] * u[i][1] for i in range(len(u)))
            if abs(a) < 2e-9:
                continue
            F.append(t if a > 0 else t[::-1])
            UV.append(u if a > 0 else u[::-1])
        self._add(allp, F, UV, mat, None, False, want)

    # ---------- solids ----------
    def box(self, lo, hi, mat, bevel=.003, M=None, skip=()):
        """Chamfered box, or a plain one with bevel 0. M places it. skip: faces left out, such as '-x'."""
        lo, hi = np.minimum(lo, hi).astype(float), np.maximum(lo, hi).astype(float)
        b = min(bevel, (hi - lo).min() * .45)
        c, h = (lo + hi) / 2, (hi - lo) / 2
        V, idx = [], {}
        signs = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        if b <= 0:
            for s in signs:
                idx[s] = len(V)
                V.append(c + h * s)
        else:
            for s in signs:
                for a in range(3):
                    p = h - b
                    p[a] = h[a]
                    idx[s, a] = len(V)
                    V.append(c + p * s)
        F, C = [], []
        for a in range(3):
            p, q = (a + 1) % 3, (a + 2) % 3
            for d in (-1, 1):
                nm = ("-" if d < 0 else "+") + "xyz"[a]
                cs = []
                for sp, sq in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    s = [0, 0, 0]
                    s[a], s[p], s[q] = d, sp, sq
                    cs.append(tuple(s))
                if d < 0:
                    cs = cs[::-1]
                if nm not in skip:
                    F.append([idx[s] if b <= 0 else idx[s, a] for s in cs])
                    C.append((a, d))
        if b > 0:
            for a in range(3):  # edges along axis a
                p, q = (a + 1) % 3, (a + 2) % 3
                for sp in (-1, 1):
                    for sq in (-1, 1):
                        s0, s1 = [0] * 3, [0] * 3
                        s0[a], s1[a] = -1, 1
                        s0[p] = s1[p] = sp
                        s0[q] = s1[q] = sq
                        s0, s1 = tuple(s0), tuple(s1)
                        f = [idx[s0, p], idx[s1, p], idx[s1, q], idx[s0, q]]
                        F.append(f if sp * sq < 0 else f[::-1])
                        C.append((p, sp))
            for s in signs:
                f = [idx[s, 0], idx[s, 1], idx[s, 2]]
                F.append(f if s[0] * s[1] * s[2] > 0 else f[::-1])
                C.append((0, s[0]))
        V = np.array(V)
        UV = []
        for f, (a, d) in zip(F, C):
            p, q = (a + 1) % 3, (a + 2) % 3
            UV.append([(V[i][p] * d, V[i][q]) for i in f])
        if M is not None:
            V = np.array([tuple(M @ Vector(v)) for v in V])
        # orientation is known here: verify with the volume when closed
        self._add(V, F, UV, mat, C, solid=not skip, want=None if not skip else None)

    def slab(self, outline, frame, t, mat, bevel=.004, back=True, back_bevel=0):
        """Extrude a 2D outline along the frame's third axis. frame = (origin, U, V, N)."""
        o, u, v, n = (A(k, float) for k in frame)
        ring = lambda pts, h: np.array([o + u * a + v * b + n * h for a, b in pts])
        P = A(outline, float)
        rows = []
        if back_bevel:
            rows += [ring(offset(P, back_bevel), 0), ring(P, back_bevel)]
        else:
            rows += [ring(P, 0)]
        if bevel:
            rows += [ring(P, t - bevel), ring(offset(P, bevel), t)]
        else:
            rows += [ring(P, t)]
        # sides
        hub = rows[-1].mean(0)
        R = np.array(rows)
        k = len(P)
        area = sum(P[i][0] * P[(i + 1) % k][1] - P[(i + 1) % k][0] * P[i][1] for i in range(k))
        hand = np.cross(u, v) @ n * area
        G = R if hand > 0 else R[:, ::-1]
        self._oriented(G, mat)
        self.poly(rows[-1], mat, n)
        if back:
            self.poly(rows[0], mat, -n)

    def _oriented(self, G, mat):
        """Closed ring grid whose faces already point outward for a ring that runs counter-clockwise seen from the end."""
        r, c = G.shape[:2]
        mid = G.mean((0, 1))
        i = r // 2 if r > 2 else 0
        a = G[min(i, r - 2)]
        P = G
        # test one face on the widest side
        best, sgn = 0, 1
        for j in range(c):
            p, q, s = a[j], a[(j + 1) % c], G[min(i, r - 2) + 1][j]
            nn = np.cross(q - p, s - p)
            w = nn @ (p - mid)
            if abs(w) > best:
                best, sgn = abs(w), np.sign(w)
        self.grid(P if sgn > 0 else P[:, ::-1], mat, cu=True)

    def rim(self, G, mat, c):
        """Closed ring grid whose faces look at the point c, such as the edge of an opening."""
        G, c = A(G, float), A(c, float)
        a, b, d = G[-2], np.roll(G[-2], -1, 0), G[-1]
        n = np.cross(b - a, d - a)
        ok = (n * (c - (a + b) / 2)).sum() > 0
        self.grid(G if ok else G[:, ::-1], mat, cu=True, maxlen=9)

    def sweep(self, path, section, mat, caps=True, up=(0, 0, 1), closed=False, scale=None, maxlen=1.3):
        """Closed 2D section along a 3D path with the least twist. Section axes: (side, up)."""
        P = A(path, float)
        n = len(P)
        T = []
        for i in range(n):
            if closed:
                T.append(unit(unit(P[(i + 1) % n] - P[i]) + unit(P[i] - P[i - 1])))
            else:
                a = P[min(i + 1, n - 1)] - P[i] if i < n - 1 else P[i] - P[i - 1]
                b = P[i] - P[i - 1] if i else a
                T.append(unit(unit(a) + unit(b)))
        u0 = A(up, float)
        if abs(unit(u0) @ T[0]) > .95:
            u0 = A((0, 1, 0), float) if abs(T[0][1]) < .9 else A((1, 0, 0), float)
        N = [unit(u0 - T[0] * (u0 @ T[0]))]
        for i in range(1, n):
            N.append(unit(N[-1] - T[i] * (N[-1] @ T[i])))
        S = A(section, float)
        rows = []
        for i in range(n):
            side = np.cross(T[i], N[i])
            # keep the section square to each leg at a corner
            k = 1.0
            if 0 < i < n - 1:
                k = 1 / max(.5, float(T[i] @ unit(P[i] - P[i - 1])))
            sc = 1 if scale is None else scale[i]
            bis = None
            if k > 1.0005:
                bis = unit(unit(P[i] - P[i - 1]) - unit(P[i + 1] - P[i]))
            row = []
            for a, b in S * sc:
                d = side * a + N[i] * b
                if bis is not None:
                    d = d + bis * (d @ bis) * (k - 1)
                row.append(P[i] + d)
            rows.append(row)
        if closed:
            rows.append(rows[0])
        rows = np.array(rows)
        # section counter-clockwise in (side, up) and side x up = -T... find the sign from the area
        area = sum(S[i][0] * S[(i + 1) % len(S)][1] - S[(i + 1) % len(S)][0] * S[i][1] for i in range(len(S)))
        if caps and not closed:
            self.grid(rows, mat, cu=True, caps=True, maxlen=maxlen)
        else:
            # outward test on the first span
            c0 = P[0]
            p, q, s = rows[0][0], rows[0][1], rows[1][0]
            nn = np.cross(q - p, s - p)
            ok = nn @ ((p + q) / 2 - c0) > 0
            self.grid(rows if ok else rows[:, ::-1], mat, cu=True, maxlen=maxlen)

    def tube(self, path, r, mat, n=8, caps=True, **k):
        self.sweep(path, circle(r, n), mat, caps, **k)

    def disc(self, at, axis, r, t, mat, n=10, bevel=0.):
        """Short cylinder standing on `at`, growing along axis."""
        ax = unit(axis)
        u = unit(np.cross(ax, (0, 0, 1)) if abs(ax[2]) < .9 else np.cross(ax, (1, 0, 0)))
        v = np.cross(ax, u)
        self.slab(circle(r, n), (at, u, v, ax), t, mat, bevel=bevel, back=False)

    def run(self, prof, y0, y1, mat, want, closed=False, caps=False):
        """Extrude an (x, z) profile along Y."""
        rows = [[(x, y, z) for x, z in prof] for y in (y0, y1)]
        self.grid(rows, mat, cu=closed, want=None if caps else want, caps=caps)

    def quads(self, Q, mat, want):
        """Many small flat quads that share one direction."""
        for q in Q:
            self.poly(q, mat, want)

    def text(self, body, size, frame, mat, lift=0.0, res=2, align="CENTER", squeeze=1.0):
        o, u, v, n = (A(k, float) for k in frame)
        c = bpy.data.curves.new("t", "FONT")
        c.body, c.size, c.resolution_u, c.align_x, c.align_y = body, size, res, align, "CENTER"
        ob = bpy.data.objects.new("t", c)
        bpy.context.scene.collection.objects.link(ob)
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.dissolve_limit(bm, angle_limit=.02, verts=bm.verts, edges=bm.edges)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bm.verts.index_update()
        V2 = [(p.co.x * squeeze, p.co.y) for p in bm.verts]
        F = [[q.index for q in f.verts] for f in bm.faces if f.calc_area() > 1e-9]
        bm.free()
        bpy.data.objects.remove(ob)
        bpy.data.curves.remove(c)
        used = sorted({i for f in F for i in f})
        re = {i: k for k, i in enumerate(used)}
        V = [o + u * V2[i][0] + v * V2[i][1] + n * lift for i in used]
        self._add(V, [[re[i] for i in f] for f in F], [[V2[i] for i in f] for f in F], mat, None, False, n)

    # ---------- finish ----------
    def mesh(self, angle=50, weld=1e-5):
        # charts to rectangles
        R = []
        for c in self.charts:
            p = np.array([q for f in c for q in self.uv[f]])
            lo, hi = p.min(0), p.max(0)
            R.append((c, lo, hi - lo))
        area = sum((s[0] + .004) * (s[1] + .004) for _, _, s in R)
        W = max(math.sqrt(area) * 1.08, max(max(s) if min(s) < .35 * math.sqrt(area) else min(max(s), 9) for _, _, s in R) + .004)
        pad = max(.001, .0025 * W)
        items = []
        for c, lo, s in R:
            rot = s[1] > s[0]
            items.append((c, lo, s, rot, (s[1], s[0]) if rot else (s[0], s[1])))
        items.sort(key=lambda i: -i[4][1])
        x = y = pad
        rowh = 0
        place = []
        for it in items:
            w, h = it[4]
            if x + w + pad > W + 2 * pad and x > pad:
                x, y, rowh = pad, y + rowh + pad, 0
            place.append((it, x, y))
            x, rowh = x + w + pad, max(rowh, h)
        side = max(W + 2 * pad, y + rowh + pad)
        out = [None] * len(self.f)
        for (c, lo, s, rot, _), px, py in place:
            for f in c:
                out[f] = [((px + (v - lo[1])) / side, (py + (s[0] - (u - lo[0]))) / side) if rot else ((px + u - lo[0]) / side, (py + v - lo[1]) / side) for u, v in self.uv[f]]
        me = bpy.data.meshes.new(self.name)
        me.from_pydata(self.v, [], self.f)
        for m in self.mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.m)
        lay = me.uv_layers.new(name="UVMap")
        k = 0
        for p, uvs in zip(me.polygons, out):
            for li, q in zip(p.loop_indices, uvs):
                lay.data[li].uv = q
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=weld)
        bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges)
        loose = [v for v in bm.verts if not v.link_faces]
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
        bm.to_mesh(me)
        bm.free()
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.set_sharp_from_angle(angle=math.radians(angle))
        # weighted normals, baked into the mesh
        ob = bpy.data.objects.new("tmp", me)
        bpy.context.scene.collection.objects.link(ob)
        md = ob.modifiers.new("w", "WEIGHTED_NORMAL")
        md.keep_sharp, md.weight = True, 60
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        me2 = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
        me2.name = self.name
        me2.calc_loop_triangles()
        self.tris = len(me2.loop_triangles)
        return me2


def put(col, me, name=None, at=(0, 0, 0), rot=0.0):
    o = bpy.data.objects.new(name or me.name, me)
    o.location = at
    o.rotation_euler = (0, 0, rot)
    col.objects.link(o)
    return o

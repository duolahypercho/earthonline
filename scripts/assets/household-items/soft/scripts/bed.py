"""A slept-in full (double) bed: plain wooden headboard and frame, fitted sheet, a quilt thrown back on one side,
two unequal pillows, a wool blanket half slid off the foot. Mattress 54 x 75 in (1.372 x 1.905 m).
Blender axes: head toward +y (the wall), foot toward -y (+Z in the file). Origin: floor centre."""
import bpy, bmesh, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from tex import *
import cloth, drape, softsim
from mathutils.bvhtree import BVHTree
RES = 4096
rng = np.random.default_rng(8)
MW, ML = 1.372, 1.905
HEAD_Y = 0.940                       # face of the headboard
FOOT_Y = HEAD_Y - ML                 # -0.965
MZ0, MZ1 = 0.30, 0.545
YLIM = 0.985                         # nothing past this, so the whole bed stays under 2 m

parts = []   # (verts, faces, per-corner metre coords, chart ids, atlas, kind)
def part(V, F, C, ch, atlas, kind): parts.append((np.array(V, float), F, C, ch, atlas, kind))

def sm(a, lo, hi): x = np.clip((a - lo) / (hi - lo), 0, 1); return x * x * (3 - 2 * x)

# ---------- mattress under its fitted sheet ----------
def sheet():
    lo = np.array((-MW / 2, FOOT_Y, MZ0)); hi = np.array((MW / 2, HEAD_Y - 0.004, MZ1)); r = 0.055
    V = []; F = []; C = []; ch = []
    def warp(p):
        q = np.clip(p, lo + r, hi - r); d = p - q; l = np.linalg.norm(d)
        p = q + d / max(l, 1e-9) * r
        x, y, z = p
        top = sm(z, MZ1 - 0.04, MZ1)
        sag = 0.026 * math.exp(-((x + 0.30) / 0.26) ** 2 - ((y - 0.05) / 0.5) ** 2) + 0.012 * math.exp(-((x - 0.32) / 0.3) ** 2 - (y / 0.6) ** 2)
        wr = 0.0
        for cx, cy in ((-MW / 2, FOOT_Y), (MW / 2, FOOT_Y), (-MW / 2, HEAD_Y), (MW / 2, HEAD_Y)):
            dx, dy = x - cx, y - cy; rr = math.hypot(dx, dy); a = math.atan2(dy, dx)
            wr += 0.0042 * math.sin(a * 17 + rr * 9) * math.exp(-rr / 0.22)          # pulled tight at the corners
        wr += 0.0030 * math.sin(x * 23 + 3 * math.sin(y * 7)) * math.sin(y * 17 + x * 5) + 0.0018 * math.sin(x * 9 - y * 31)
        return np.array((x, y, z + (wr * 1.2 - sag) * top))
    for axis, side in ((2, 1), (0, -1), (0, 1), (1, -1), (1, 1)):
        a, b = [i for i in range(3) if i != axis]
        na = max(2, int((hi[a] - lo[a]) / 0.028)); nb = max(2, int((hi[b] - lo[b]) / 0.028))
        base = len(V)
        for j in range(nb + 1):
            for i in range(na + 1):
                p = np.zeros(3); p[axis] = hi[axis] if side > 0 else lo[axis]
                p[a] = lo[a] + (hi[a] - lo[a]) * i / na; p[b] = lo[b] + (hi[b] - lo[b]) * j / nb
                V.append(warp(p))
        chart = len(set(ch)) + 1
        flip = (side < 0) ^ (axis == 1)
        for j in range(nb):
            for i in range(na):
                q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                if flip: q = q[::-1]
                F.append([base + v * (na + 1) + u for u, v in q])
                C.append([((hi[a] - lo[a]) * u / na, (hi[b] - lo[b]) * v / nb) for u, v in q]); ch.append(chart)
    part(V, F, C, ch, 1, 'sheet')

# ---------- wood ----------
def box(a, b, r=0.006):
    """a plank or post with eased edges: the grain runs along its longest side."""
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1)
    a = np.array(a); b = np.array(b); size = b - a
    for v in bm.verts: v.co = Vector((a + (np.array(v.co) + 0.5) * size).tolist())
    bmesh.ops.bevel(bm, geom=list(bm.edges) + list(bm.verts), offset=r, segments=2, affect='EDGES', profile=0.5)
    bm.normal_update(); bm.verts.ensure_lookup_table()
    V = [tuple(v.co) for v in bm.verts]; F = []; C = []; ch = []
    long = int(np.argmax(size))
    charts = {}
    for f in bm.faces:
        n = np.array(f.normal); ax = int(np.argmax(np.abs(n))); key = (ax, n[ax] > 0)
        u, v = [i for i in range(3) if i != ax]
        if v == long: u, v = v, u
        F.append([x.index for x in f.verts])
        C.append([(x.co[u] - a[u], x.co[v] - a[v]) for x in f.verts])
        charts.setdefault((key, len(f.verts) != 4 or abs(n[ax]) < 0.99), len(charts) + 1)
        ch.append(charts[(key, len(f.verts) != 4 or abs(n[ax]) < 0.99)] if abs(n[ax]) > 0.99 else None)
    k = len(charts)
    for i in range(len(ch)):           # each bevel strip face is its own small chart
        if ch[i] is None: k += 1; ch[i] = k
    bm.free()
    part(V, F, C, ch, 1, 'wood')

def frame():
    for x in (-0.690, 0.690):
        box((x - 0.035, HEAD_Y, 0.0), (x + 0.035, HEAD_Y + 0.045, 1.05), 0.012)        # head posts
        box((x - 0.030, FOOT_Y + 0.0, 0.0), (x + 0.030, FOOT_Y + 0.06, 0.30), 0.008)   # foot legs
        box((x - 0.016, FOOT_Y + 0.05, 0.185), (x + 0.016, HEAD_Y, 0.305), 0.005)      # side rails
    box((-0.66, FOOT_Y + 0.012, 0.19), (0.66, FOOT_Y + 0.044, 0.30), 0.005)
    z = 0.46
    for k, h in enumerate((0.128, 0.131, 0.126, 0.122)):                               # headboard planks, not quite even
        box((-0.657, HEAD_Y + 0.008 + 0.0015 * (k % 2), z), (0.657, HEAD_Y + 0.030 + 0.0015 * (k % 2), z + h - 0.004), 0.004)
        z += h
    box((-0.700, HEAD_Y - 0.004, z - 0.002), (0.700, HEAD_Y + 0.045, z + 0.045), 0.012)  # cap rail
    for i in range(7):
        y = FOOT_Y + 0.12 + i * 0.27
        box((-0.675, y, 0.262), (0.675, y + 0.07, 0.296), 0.003)                        # slats

# ---------- cloth with a thickness ----------
def thicken(mid, nx, ny, step_x, step_y, t_of, top_atlas, bot_atlas, kind, under):
    """two faces and a turned edge from the settled middle sheet (row j, column i)."""
    P = mid.reshape(ny, nx, 3).copy()
    for _ in range(3):
        P[1:-1, 1:-1] += 0.3 * ((P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) / 4 - P[1:-1, 1:-1])
        for edge_ in (P[0], P[-1], P[:, 0], P[:, -1]): edge_[1:-1] += 0.3 * ((edge_[:-2] + edge_[2:]) / 2 - edge_[1:-1])
    du = np.gradient(P, axis=1); dv = np.gradient(P, axis=0)
    N = np.cross(du, dv); N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)
    if N[..., 2].mean() < 0: N = -N
    for _ in range(2):
        M = N.copy(); M[1:-1] += N[:-2] + N[2:]; M[:, 1:-1] += N[:, :-2] + N[:, 2:]; N = M / np.linalg.norm(M, axis=2, keepdims=True)
    jj, ii = np.mgrid[0:ny, 0:nx]
    T = t_of(ii * step_x, jj * step_y)
    top = (P + N * T[..., None] / 2).reshape(-1, 3); bot = (P - N * T[..., None] / 2).reshape(-1, 3)
    for q, e_ in ((top, 0.0), (bot, 0.0012)):
        q[:, 1] = np.clip(q[:, 1], -YLIM + e_, HEAD_Y - 0.002 - e_); q[:, 2] = np.maximum(q[:, 2], 0.002 + e_)
    F = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(ny - 1) for i in range(nx - 1)]
    C = [[((f % nx) * step_x, (f // nx) * step_y) for f in q] for q in F]
    sign = np.cross(top[F[0][1]] - top[F[0][0]], top[F[0][3]] - top[F[0][0]]) @ N.reshape(-1, 3)[F[0][0]]
    up = F if sign > 0 else [q[::-1] for q in F]; Cu = C if sign > 0 else [c[::-1] for c in C]
    part(top, [list(q) for q in up], Cu, [1] * len(F), top_atlas, kind)
    part(bot, [list(q[::-1]) for q in up], [c[::-1] for c in Cu], [1] * len(F), bot_atlas, under)
    loop = [(i, 0) for i in range(nx)] + [(nx - 1, j) for j in range(1, ny)] + [(i, ny - 1) for i in range(nx - 2, -1, -1)] + [(0, j) for j in range(ny - 2, 0, -1)]
    V = []; EF = []; EC = []; run = 0.0; ech = []
    for i, j in loop: V.append(top[j * nx + i]); V.append(bot[j * nx + i])
    for k in range(len(loop)):
        a, b = k, (k + 1) % len(loop); L = float(np.linalg.norm(V[2 * b] - V[2 * a]))
        L = max(L, 0.002)
        seg = int(run // 0.9); u0 = run - seg * 0.9; ech.append(seg + 1)
        q = [2 * a, 2 * a + 1, 2 * b + 1, 2 * b]; c = [(u0, 0.035), (u0, 0.0), (u0 + L, 0.0), (u0 + L, 0.035)]; run += L
        if sign < 0: q = q[::-1]; c = c[::-1]
        EF.append(q); EC.append(c)
    part(V, EF, EC, ech, top_atlas, kind + '_edge')
    return top

class Bed:
    """distance to mattress and rails, plus what already lies on them (a height field). y is mirrored: foot is +y."""
    def __init__(self, over=None): self.over = over
    def at(self, p):
        d = np.full(len(p), 9.0); g = np.zeros((len(p), 3)); g[:, 2] = 1
        for lo, hi, r in (((-MW / 2, -HEAD_Y, MZ0), (MW / 2, -FOOT_Y, MZ1 - 0.012), 0.06), ((-0.71, -HEAD_Y, 0.18), (0.71, -FOOT_Y, 0.31), 0.01)):
            lo = np.array(lo) + r; hi = np.array(hi) - r
            c = np.clip(p, lo, hi); v = p - c; l = np.linalg.norm(v, axis=1)
            q = np.maximum(lo - p, p - hi)
            dist = np.where(l > 1e-9, l - r, q.max(1) - r)
            grad = v / np.maximum(l, 1e-9)[:, None]
            inside = l <= 1e-9
            if inside.any():
                ax = q[inside].argmax(1); gi = np.zeros((inside.sum(), 3))
                mid = (lo + hi) / 2
                gi[np.arange(len(ax)), ax] = np.sign(p[inside][np.arange(len(ax)), ax] - mid[ax])
                grad[inside] = gi
            m = dist < d; d[m] = dist[m]; g[m] = grad[m]
        if self.over is not None:
            h, x0, y0, cell = self.over
            i = ((p[:, 0] - x0) / cell).astype(int); j = ((p[:, 1] - y0) / cell).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < h.shape[0]) & (j < h.shape[1])
            z = np.full(len(p), -9.0); z[ok] = h[i[ok], j[ok]]
            dh = p[:, 2] - z
            m = (z > 0) & (dh < d) & (dh > -0.05); d[m] = dh[m]; g[m] = (0, 0, 1)
        return d, g

# ---------- quilt ----------
def quilt():
    W_, L_, st = 1.80, 1.46, 0.022
    nx, ny = int(W_ / st) + 1, int(L_ / st) + 1
    sx, sy = W_ / (nx - 1), L_ / (ny - 1)
    rest = []; start = []
    # fold line: from the +x edge low down to the middle near the pillows; that corner is thrown back
    A = np.array((0.92, -0.10)); B = np.array((-0.05, 0.50)); e = (B - A) / np.linalg.norm(B - A); n_ = np.array((e[1], -e[0]))
    if n_ @ (np.array((0.9, 0.5)) - A) < 0: n_ = -n_
    for j in range(ny):
        for i in range(nx):
            u = i * sx - W_ / 2; y = 0.50 - j * sy               # row 0 lies by the pillows
            x = u * 0.90 + 0.035 * math.sin(y * 7 + u * 3) - 0.02; y = y + 0.025 * math.sin(u * 9)
            z = 0.61 + 0.034 * math.sin(x * 12 + y * 7 + 2 * math.sin(y * 5)) + 0.022 * math.sin(y * 21 - x * 15)
            side = (np.array((x, y)) - A) @ n_
            if side > 0:
                p = np.array((x, y)) - 2 * side * n_ * 0.93
                x, y = p; z = 0.66 + 0.10 * math.sin(min(side / 0.12, math.pi / 2)) - 0.04 * min(side, 0.5)
            rest.append((i * sx, j * sy, 0)); start.append((x, -y, z))
    out = drape.settle(np.array(start), nx, ny, np.array(rest, float), Bed(), 0.022, YLIM - 0.018, floor=0.02, steps=1100, dt=1 / 420, grip=0.8, thick=0.03, log=print)
    out[:, 1] *= -1
    def loft(s, t):
        ch = np.abs(np.sin(np.pi * s / 0.30)) ** 0.35 * np.abs(np.sin(np.pi * t / 0.29)) ** 0.35     # stitched squares
        return 0.008 + 0.030 * ch
    top = thicken(out, nx, ny, sx, sy, loft, 0, 1, 'quilt', 'quilt_under')
    return out, top

# ---------- pillows ----------
def pillow(cx, cy, z0, w, d, T, yaw, lean, dent, seed, name):
    nu, nv = 40, 30
    def surf(sign):
        P = np.zeros((nv + 1, nu + 1, 3))
        for j in range(nv + 1):
            v = -1 + 2 * j / nv
            for i in range(nu + 1):
                u = -1 + 2 * i / nu
                body = max(0.0, (1 - abs(u) ** 3.2) * (1 - abs(v) ** 2.6)) ** 0.55
                x = u * w / 2 * (1 - 0.055 * (1 - v * v)); y = v * d / 2 * (1 - 0.075 * (1 - u * u))
                if sign > 0:
                    z = T * 0.68 * body * (1 + 0.16 * math.sin(u * 2.3 + seed) * math.cos(v * 1.9))
                    if dent:
                        dd = ((u + 0.12) / 0.46) ** 2 + ((v + 0.05) / 0.55) ** 2
                        z *= 1 - 0.58 * math.exp(-dd ** 1.4)
                        z += 0.006 * math.sin(math.atan2(v, u) * 11 + seed) * math.exp(-((dd - 1.2) / 0.7) ** 2)
                else: z = -T * 0.32 * body
                z += 0.0045 * math.sin(u * 9 + v * 5 + seed) * math.sin(v * 8 - u * 3) * body
                z += 0.004 * math.sin((abs(u) + abs(v)) * 19 + seed) * max(0.0, abs(u * v) - 0.35)       # gathered corners
                P[j, i] = (x, y, z)
        return P
    top, bot = surf(1), surf(-1)
    zmin = bot[..., 2].min()
    ca, sa = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); cl, sl = math.cos(math.radians(lean)), math.sin(math.radians(lean))
    def place(P):
        Q = P.reshape(-1, 3).copy(); Q[:, 2] -= zmin
        y = Q[:, 1] + d / 2; z = Q[:, 2]
        Q[:, 1], Q[:, 2] = y * cl - z * sl - d / 2, y * sl + z * cl
        x, y = Q[:, 0].copy(), Q[:, 1].copy()
        Q[:, 0] = x * ca - y * sa + cx; Q[:, 1] = x * sa + y * ca + cy; Q[:, 2] += z0
        Q[:, 1] = np.minimum(Q[:, 1], HEAD_Y - 0.003); Q[:, 2] = np.maximum(Q[:, 2], z0 - 0.012)
        return Q
    for P, sign in ((top, 1), (bot, -1)):
        F = [(j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i) for j in range(nv) for i in range(nu)]
        C = [[((f % (nu + 1)) * w / nu, (f // (nu + 1)) * d / nv) for f in q] for q in F]
        if sign < 0: F = [q[::-1] for q in F]; C = [c[::-1] for c in C]
        part(place(P) - np.array((0, 0, 0.0005 if sign < 0 else 0.0)), [list(q) for q in F], C, [1] * len(F), 0, 'pillow')

# ---------- blanket: a second cloth over the finished quilt ----------
CELL, GX0, GY0, GNX, GNY = 0.01, -1.0, -1.1, 200, 220
def cover_heights():
    """the highest thing under a point, by ray from above on the finished quilt, its turned edge and the sheet."""
    V = []; F = []
    for Vp, Fp, C, ch, atlas, kind in parts:
        if kind in ('quilt', 'quilt_under', 'quilt_edge', 'sheet', 'pillow'):
            base = len(V); V += [Vector(p) for p in Vp.tolist()]; F += [[base + i for i in f] for f in Fp]
    tree = BVHTree.FromPolygons(V, F)
    h = np.full((GNX, GNY), -9.0)
    for i in range(GNX):
        for j in range(GNY):
            hit = tree.ray_cast(Vector((GX0 + i * CELL, GY0 + j * CELL, 2.0)), Vector((0, 0, -1)))
            if hit[0] is not None and hit[0].z > 0.40: h[i, j] = hit[0].z
    return h, tree

def widen(h, r):
    out = h.copy()
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            out = np.maximum(out, np.roll(np.roll(h, di, 0), dj, 1))
    return out

def blanket():
    raw, _ = cover_heights()
    h = widen(raw, 2)
    # where the cover ends on the -x side, row by row (not less than the mattress edge)
    edge = np.full(GNY, -MW / 2)
    for j in range(GNY):
        idx = np.flatnonzero(h[:, j] > 0)
        if len(idx): edge[j] = min(edge[j], GX0 + idx[0] * CELL)
    for _ in range(6): edge[1:-1] = np.minimum(edge[1:-1], (edge[:-2] + edge[2:]) / 2)
    def at(x, y):
        i = np.clip(np.rint((x - GX0) / CELL).astype(int), 0, GNX - 1); j = np.clip(np.rint((y - GY0) / CELL).astype(int), 0, GNY - 1)
        return h[i, j], edge[j]
    W_, L_, st = 1.45, 0.60, 0.022
    nx, ny = int(W_ / st) + 1, int(L_ / st) + 1
    sx, sy = W_ / (nx - 1), L_ / (ny - 1)
    rest = []; start = []; GAP = 0.014
    for j in range(ny):
        for i in range(nx):
            u = i * sx; v = j * sy - L_ / 2
            y = -0.63 + v - (u - W_ / 2) * 0.13                      # lies askew
            path = W_ - u                                            # from the end that lies on the bed
            x = 0.30 - path
            hz, ex = at(np.array(x), np.array(y)); ex = float(ex)
            ripple = 0.013 * max(0.0, math.sin(u * 13 + v * 9 + 2 * math.sin(v * 6))) ** 2 + 0.006 * max(0.0, math.sin(v * 27 - u * 5))
            if x > ex - 0.02:
                z = max(float(hz), MZ1) + GAP + ripple
            else:                                                     # over the side and down, outside the quilt
                over = ex - 0.02 - x
                top = max(float(at(np.array(ex + 0.01), np.array(y))[0]), MZ1) + GAP
                x = ex - 0.022 - 0.03 * (1 - math.exp(-over / 0.05)) - 0.016 * math.sin(v * 19 + over * 3) * min(1.0, over / 0.15)
                z = max(top - over, 0.012)
            rest.append((u, j * sy, 0)); start.append((x, y, z))
    start = np.array(start); rest = np.array(rest, float)
    def project(q, prev):
        hz, ex = at(q[:, 0], q[:, 1])
        hang = (q[:, 2] < MZ1 - 0.015) & (q[:, 0] > ex - 0.022)
        q[hang, 0] = ex[hang] - 0.022
        low = ~hang & (q[:, 0] > ex - 0.01) & (hz > 0) & (q[:, 2] < hz + GAP)
        q[low, 2] = hz[low] + GAP
        hit = low | hang
        q[hit] -= (q[hit] - prev[hit]) * 0.75 * np.array((1, 1, 0.0))
        q[:, 1] = np.clip(q[:, 1], -YLIM + 0.012, YLIM); q[:, 2] = np.maximum(q[:, 2], 0.008)
    T = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a_ = j * nx + i; T += [(a_, a_ + 1, a_ + nx + 1), (a_, a_ + nx + 1, a_ + nx)]
    cons = softsim.constraints(rest, np.array(T), bend=0.10)
    out = softsim.settle(start, cons, (), project, steps=500, iters=3, log=print)
    for _ in range(2):
        P = out.reshape(ny, nx, 3); P[1:-1, 1:-1] += 0.3 * ((P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) / 4 - P[1:-1, 1:-1])
        project(out, out.copy())
    first = len(parts)
    thicken(out, nx, ny, sx, sy, lambda s, t: np.full_like(s, 0.009), 0, 0, 'blanket', 'blanket')
    for k in range(first, len(parts)):                                # its own thickness and smoothing must not sink it
        Vp = parts[k][0]; hz, ex = at(Vp[:, 0], Vp[:, 1])
        on = (Vp[:, 0] > ex - 0.008) & (hz > 0) & (Vp[:, 2] > MZ1 - 0.03)
        Vp[on, 2] = np.maximum(Vp[on, 2], hz[on] + 0.004 + (0.0006 if k % 2 else 0.0))

bpy.ops.wm.read_factory_settings(use_empty=True)
sheet(); frame()
mid, qtop = quilt()
pillow(-0.335, 0.665, MZ1 - 0.022, 0.66, 0.49, 0.165, 5.0, 3.0, True, 1.3, 'a')
pillow(0.345, 0.70, MZ1 - 0.016, 0.62, 0.45, 0.135, -12.0, 17.0, False, 4.1, 'b')
blanket()

# ---------- pack two atlases ----------
def pack(charts, S, gap=0.008):
    order = sorted(range(len(charts)), key=lambda i: -charts[i][1])
    shelves = []; place = [None] * len(charts); top = gap
    for i in order:
        w, h = charts[i]
        for s in shelves:
            if h <= s[1] and s[2] + w + gap <= S:
                place[i] = (s[2], s[0]); s[2] += w + gap; break
        else:
            if top + h + gap > S or w + 2 * gap > S: return None
            shelves.append([top, h, gap + w + gap]); place[i] = (gap, top); top += h + gap
    return place
charts = {0: {}, 1: {}}
for pi, (V, F, C, ch, atlas, kind) in enumerate(parts):
    for f, (c, k) in enumerate(zip(C, ch)):
        charts[atlas].setdefault((pi, k), []).append(f)
offsets = {}; size = {}
for atlas, cs in charts.items():
    keys = list(cs); boxes = []; lows = []; turned = []
    for pi, k in keys:
        pts = np.array([p for f in cs[(pi, k)] for p in parts[pi][2][f]])
        lo = pts.min(0); wh = pts.max(0) - lo; tr = wh[1] > wh[0] and wh[1] > 0.6
        lows.append(lo); turned.append(False); boxes.append(tuple(np.maximum(wh, 0.002)))
    lo_, hi_ = 1.5, 8.0
    for _ in range(30):
        m = (lo_ + hi_) / 2
        lo_, hi_ = (lo_, m) if pack(boxes, m) else (m, hi_)
    S_ = hi_; pl = pack(boxes, S_); size[atlas] = S_
    for n_, (pi, k) in enumerate(keys):
        for f in cs[(pi, k)]:
            offsets[(pi, f)] = [((p[0] - lows[n_][0] + pl[n_][0]) / S_, (p[1] - lows[n_][1] + pl[n_][1]) / S_) for p in parts[pi][2][f]]
print('atlas metres', size)
kinds = ['sheet', 'wood', 'quilt', 'quilt_under', 'quilt_edge', 'pillow', 'blanket', 'blanket_edge']
allV = []; faces = []; uvs = []; mat = []; kind_ = []; local = []
for pi, (V, F, C, ch, atlas, kind) in enumerate(parts):
    base = len(allV); allV.extend(V.tolist())
    for f, q in enumerate(F):
        faces.append([base + i for i in q]); uvs.extend(offsets[(pi, f)]); mat.append(atlas); kind_.append(kinds.index(kind)); local.append(pi)
me = bpy.data.meshes.new('bed'); me.from_pydata(allV, [], faces); me.update()
me.uv_layers.new(name='UVMap').data.foreach_set('uv', np.array(uvs, np.float32).ravel())
me.polygons.foreach_set('use_smooth', np.ones(len(faces), bool))
for n_ in ('a0', 'a1'): me.materials.append(bpy.data.materials.new(n_))
me.polygons.foreach_set('material_index', np.array(mat, np.int32))
a = me.attributes.new('kind', 'INT', 'FACE'); a.data.foreach_set('value', np.array(kind_, np.int32))
a = me.attributes.new('part', 'INT', 'FACE'); a.data.foreach_set('value', np.array(local, np.int32))
o = bpy.data.objects.new('bed', me); bpy.context.scene.collection.objects.link(o)
bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.triangulate(bm, faces=bm.faces); bm.to_mesh(me); bm.free(); me.update()
me.set_sharp_from_angle(angle=math.radians(60))

# ---------- maps ----------
nf = len(me.polygons)
UV = np.empty(nf * 6, np.float32); me.uv_layers[0].data.foreach_get('uv', UV); UV = UV.reshape(nf, 3, 2)
K = np.empty(nf, np.int32); me.attributes['kind'].data.foreach_get('value', K)
PT = np.empty(nf, np.int32); me.attributes['part'].data.foreach_get('value', PT)
MI = np.empty(nf, np.int32); me.polygons.foreach_get('material_index', MI)
P = np.array([[me.vertices[v].co[:] for v in p.vertices] for p in me.polygons], np.float32)
CN = np.array([v.vector[:] for v in me.corner_normals], np.float32).reshape(nf, 3, 3)
for atlas, tag in ((0, 'bed_cloth'), (1, 'bed_base')):
    sel_f = np.flatnonzero(MI == atlas)
    fid, bar = raster(UV[sel_f], RES); mask = fid >= 0; f = sel_f[fid[mask]]; b = bar[mask]
    S_ = size[atlas]; atlas_m = S_ / RES
    uv = (UV[f] * b[..., None]).sum(1); pos = (P[f] * b[..., None]).sum(1); nrm = (CN[f] * b[..., None]).sum(1); tk = K[f]; n = len(f)
    s = uv[:, 0] * S_; t = uv[:, 1] * S_
    Q = np.stack([s, t, PT[f] * 0.37], 1).astype(np.float32)
    def is_(*k): return np.isin(tk, [kinds.index(q) for q in k])
    lum = np.ones(n, np.float32); det = np.zeros((n, 3), np.float32); det[:, 2] = 1; alb = np.zeros((n, 3), np.float32); rough = np.full(n, 0.9, np.float32); occ = np.ones(n, np.float32)
    linen = cloth.scan('rough_linen', atlas_m); wool = cloth.scan('poly_wool_herringbone', atlas_m)
    def weave(sc, sel, contrast):
        u = s[sel] / sc['w'] + (noise(Q[sel], 0.3, 1) - 0.5) * 0.012; v = t[sel] / sc['h'] + (noise(Q[sel], 0.33, 2) - 0.5) * 0.012
        det[sel] = sample(sc['n'], u, v)
        return np.clip(1 + (sample(sc['l'], u, v)[:, 0] - 1) * contrast, 0.65, 1.4)[:, None]
    n1 = noise(pos, 0.06, 3); n2 = noise(pos, 0.19, 4); n3 = noise(pos, 0.5, 5)
    used = np.exp(-((pos[:, 0] + 0.30) / 0.28) ** 2 - ((pos[:, 1] - 0.1) / 0.55) ** 2)     # where someone sleeps
    for kind, colour, contrast in (('sheet', (0.56, 0.53, 0.45), 0.55), ('pillow', (0.62, 0.59, 0.50), 0.55),
                                   ('quilt', (0.080, 0.105, 0.128), 0.8), ('quilt_under', (0.42, 0.37, 0.27), 0.7)):
        sel = is_(kind) if kind != 'quilt' else is_('quilt', 'quilt_edge')
        if not sel.any(): continue
        alb[sel] = np.array(colour, np.float32) * weave(linen, sel, contrast)
        alb[sel] *= (1 + (n2[sel] - 0.5) * 0.12)[:, None]
    q = is_('quilt', 'quilt_edge')
    fade = sm(n3 * 0.6 + n1 * 0.2 + sm(pos[:, 2], 0.55, 0.68) * 0.3, 0.45, 0.85) * q
    alb += (np.array([0.17, 0.19, 0.20], np.float32) - alb) * (fade * 0.45)[:, None]       # washed out in patches
    top = is_('quilt')
    qs = s - s[top].min() if top.any() else s; qt = t - t[top].min() if top.any() else t
    stitch = top & (((np.abs((qs / 0.30 + 0.5) % 1 - 0.5) * 0.30) < 0.0013) | ((np.abs((qt / 0.29 + 0.5) % 1 - 0.5) * 0.29) < 0.0013))
    alb[stitch] *= 0.72
    seam = top & (np.abs((qs / 0.30 + 0.5) % 1 - 0.5) * 0.30 < 0.007); occ[seam] = 0.9
    skin = np.exp(-((np.abs(pos[:, 0]) - 0.34) / 0.13) ** 2 - ((pos[:, 1] - 0.68) / 0.12) ** 2)
    yellow = np.clip(skin * (0.4 + 0.8 * n1) * is_('pillow') + used * sm(n2, 0.3, 0.8) * is_('sheet'), 0, 1)
    alb *= 1 - yellow[:, None] * np.array([0.04, 0.09, 0.2], np.float32)
    bl = is_('blanket', 'blanket_edge')
    if bl.any():
        alb[bl] = np.array([0.145, 0.095, 0.058], np.float32) * weave(wool, bl, 1.3)
        e = t[bl]
        alb[bl] *= (1 + (noise(pos[bl], 0.12, 7) - 0.5) * 0.25)[:, None]
        pill = sm(noise(Q[bl], 0.006, 8), 0.68, 0.82)
        alb[bl] *= (1 + 0.35 * pill)[:, None]
        sx_ = s[bl] - s[is_('blanket')].min();
        band = bl.copy(); band[bl] = (np.abs((t[bl] - np.median(t[bl])) ) < 0)
        xx = pos[:, 0]
        for c0, c1, col in ((-0.74, -0.67, (0.34, 0.27, 0.16)), (-0.64, -0.625, (0.34, 0.27, 0.16))):
            st = bl & (xx > c0) & (xx < c1) & (pos[:, 2] > 0.3)
            alb[st] = np.array(col, np.float32) * np.clip(alb[st] @ LUMA / 0.12, 0.7, 1.3)[:, None]
    wd_ = is_('wood')
    if wd_.any():
        g, dn = cloth.wood(s[wd_] + PT[f][wd_] * 0.377, t[wd_] + PT[f][wd_] * 0.0713)   # these charts run along u
        dn = np.stack([dn[:, 1], dn[:, 0], dn[:, 2]], 1)
        alb[wd_] = np.array([0.135, 0.075, 0.037], np.float32) * np.clip(1 + (g - 1) * 0.85, 0.5, 1.6)[:, None]
        det[wd_] = dn * np.array([0.7, 0.7, 1], np.float32)
        rub = wd_ & (np.abs(nrm).max(1) < 0.93)
        rubbed = sm(noise(pos, 0.04, 9), 0.4, 0.75) * rub + sm(pos[:, 2], 1.02, 1.05) * sm(n1, 0.4, 0.8) * 0.6 * wd_
        alb += (np.array([0.25, 0.15, 0.08], np.float32) - alb) * (np.clip(rubbed, 0, 1) * 0.55)[:, None]
        rough[wd_] = 0.5 + (n1[wd_] - 0.5) * 0.2
        dust = wd_ & (nrm[:, 2] > 0.8)
        alb[dust] += (np.array([0.2, 0.18, 0.15], np.float32) - alb[dust]) * 0.18
    creased = is_('sheet', 'pillow', 'quilt', 'quilt_under')
    if creased.any():
        def hgt(a_, b_):
            q_ = np.stack([a_ * 0.8 + b_ * 0.6, (b_ * 0.8 - a_ * 0.6) * 2.6, PT[f][creased] * 1.7], 1).astype(np.float32)
            return noise(q_, 0.075, 51) * 0.0045 + noise(q_, 0.028, 52) * 0.0012
        e_ = 0.002; a_, b_ = s[creased], t[creased]; h0 = hgt(a_, b_)
        det[creased, 0] -= (hgt(a_ + e_, b_) - h0) / e_ * 0.55; det[creased, 1] -= (hgt(a_, b_ + e_) - h0) / e_ * 0.55
    # a few hairs and fluff
    cl_, dk = cloth.lint(s, t, np.where(is_('sheet', 'quilt', 'pillow'), 0.2 + used, 0), rng, 45, atlas_m)
    alb = cloth.add_lint(alb, cl_, dk, 0.35)
    # what the room cannot see well
    occ *= np.where(is_('sheet'), 1 - 0.15 * sm(MZ0 + 0.1 - pos[:, 2], 0, 0.1), 1.0)
    occ *= np.where(wd_, 1 - 0.3 * sm(0.3 - pos[:, 2], 0, 0.2), 1.0)
    occ *= np.where(is_('quilt_under'), 0.92, 1.0)
    det /= np.linalg.norm(det, axis=1, keepdims=True)
    orm = np.stack([np.clip(occ, 0, 1), np.clip(rough, 0.05, 0.97), np.zeros(n)], 1).astype(np.float32)
    cloth.write_maps(tag, mask, alb, det, orm, RES)
    print(tag, 'mm per texel', atlas_m * 1000)
bpy.ops.wm.save_as_mainfile(filepath=BL + '/bed.blend', compress=True)
co = np.array([v.co[:] for v in me.vertices]); print('bed size', np.round(np.ptp(co, axis=0), 3), 'min', np.round(co.min(0), 3), 'max', np.round(co.max(0), 3), 'tris', len(me.polygons))

import glbw
tri = np.array([[me.vertices[v].co[:] for v in p.vertices] for p in me.polygons])
topo, _, _ = glbw.topology(tri)
ed = {}
q = np.round(tri.reshape(-1, 3) / 1e-5).astype(np.int64); _, idx = np.unique(q, axis=0, return_inverse=True); idx = idx.reshape(-1, 3)
for f_, (a_, b_, c_) in enumerate(idx):
    for u_, v_ in ((a_, b_), (b_, c_), (c_, a_)): ed.setdefault((min(u_, v_), max(u_, v_)), []).append(f_)
bad = [f_ for f_ in ed.values() if len(f_) > 2]
K2 = np.empty(len(me.polygons), np.int32); me.attributes['kind'].data.foreach_get('value', K2)
print('nonmanifold', len(bad), [(sorted({kinds[K2[f_]] for f_ in b_}), np.round(tri[b_[0]].mean(0), 3).tolist()) for b_ in bad[:8]])

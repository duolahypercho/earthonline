"""bed_double_slept_in made again above the fitted sheet: the installed wooden frame and sheet are kept triangle for
triangle with their pictures; two pillows with a piped seam, head dents and creases; the blue cover as a thick quilt with
its corner thrown back; the brown wool blanket 9 mm thick with a bound edge, settled on the cover.
Blender axes: head +y (the wall), foot -y, z up. Origin: floor centre."""
import bpy, os, sys, math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tx import *
from clothlib import Cloth, to_object, solidify, vertex_ao
from sim import settle, collider as body_of

name = 'bed_double_slept_in'
BASE, CL = 'bed_base:fabric:interior', 'bed_cloth:fabric:interior'
XMIN, XMAX, YMIN, YTOP = -0.800, 0.834, -0.980, 0.937
rng = np.random.default_rng(5)
path, _ = installed(name)
geo, maps = read_installed(path)

# ---------- what stays: every piece of bed_base except the old quilt's under face ----------
Pb, Nb, Ub = geo[BASE]
_, inv = np.unique(np.round(Pb.reshape(-1, 3) / 1e-4).astype(np.int64), axis=0, return_inverse=True)
F = inv.reshape(-1, 3); par = list(range(F.max() + 1))
def find(x):
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x
for f in F:
    for k in (1, 2): par[find(f[k])] = find(f[0])
root = np.array([find(f[0]) for f in F])
ids, cnt = np.unique(root, return_counts=True)
quilt = ids[np.argmax(cnt)]
keep = root != quilt
sheet_id = ids[np.argsort(-cnt)[1]]
toB = lambda P: np.stack([P[..., 0], -P[..., 2], P[..., 1]], -1)
sheetP = toB(Pb[root == sheet_id])
print('kept triangles', int(keep.sum()), 'sheet', len(sheetP), 'old quilt under dropped', int((~keep).sum()))

CELL, GX0, GY0, GNX, GNY = 0.01, -0.80, -1.02, 161, 198
def heights(tris, floor_=0.40):
    tree = BVHTree.FromPolygons([Vector(p) for p in tris.reshape(-1, 3)], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(tris))])
    h = np.full((GNX, GNY), -9.0)
    for i in range(GNX):
        for j in range(GNY):
            hit = tree.ray_cast(Vector((GX0 + i * CELL, GY0 + j * CELL, 2.0)), Vector((0, 0, -1)))
            if hit[0] is not None and hit[0].z > floor_: h[i, j] = hit[0].z
    return h
Hs = heights(sheetP)
def look(h, x, y):
    i = np.rint((x - GX0) / CELL).astype(int); j = np.rint((y - GY0) / CELL).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < GNX) & (j < GNY)
    z = np.full(len(x), -9.0); z[ok] = h[i[ok], j[ok]]
    return z

def collider(h, gap, friction=0.65):
    def project(q, prev):
        z = look(h, q[:, 0], q[:, 1])
        m = (z > 0) & (q[:, 2] < z + gap) & (prev[:, 2] > z - 0.03)
        q[m, 2] = z[m] + gap
        # mattress, rails: out by the nearest side
        side = (~m) & (np.abs(q[:, 0]) < 0.700 + gap) & (q[:, 1] > -0.975 - gap) & (q[:, 2] < 0.52) & (q[:, 2] > 0.17)
        if side.any():
            i = np.nonzero(side)[0]
            dx = 0.700 + gap - np.abs(q[i, 0]); dy = q[i, 1] - (-0.975 - gap)
            a = dx <= dy
            q[i[a], 0] = np.sign(q[i[a], 0]) * (0.700 + gap)
            q[i[~a], 1] = -0.975 - gap
        q[:, 0] = np.clip(q[:, 0], XMIN + 0.008, XMAX - 0.008)
        q[:, 1] = np.clip(q[:, 1], YMIN + 0.008, YTOP - 0.01)
        low = q[:, 2] < gap
        q[low, 2] = gap
        moved = m | side | low
        prev[moved] += (q[moved] - prev[moved]) * friction
    return project

def normals(X, T):
    fn = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    N = np.zeros_like(X)
    for k in range(3): np.add.at(N, T[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

def wrinkle(c, amp, seed, h):
    """small creases left in slack cloth: short sharp ridges, two directions."""
    X = np.array(c.X); T = np.array(c.T); N = normals(X, T)
    uv = np.zeros((len(X), 2))
    for t, r in zip(c.T, c.R):
        for i, p in zip(t, r): uv[i] = p
    d = np.zeros(len(X))
    for k, (ang, cell, a) in enumerate(((0.5, 0.075, 1.0), (-0.9, 0.055, 0.7), (1.45, 0.11, 0.9))):
        ca, sa = math.cos(ang), math.sin(ang)
        q = np.stack([uv[:, 0] * ca + uv[:, 1] * sa, (-uv[:, 0] * sa + uv[:, 1] * ca) * 3.2, np.zeros(len(X))], 1)
        v = noise(q, cell, seed + k)
        d += a * ((1 - np.abs(v - 0.5) * 2) ** 3 - 0.3) * sm(noise(q, cell * 3, seed + 7 + k), 0.35, 0.75)
    X = X + N * (d * amp)[:, None]
    z = look(h, X[:, 0], X[:, 1])
    m = (z > 0) & (X[:, 2] < z + 0.006) & (X[:, 2] > z - 0.02)
    X[m, 2] = z[m] + 0.006
    c.X = list(X)

def flare(c, side, target, z_from=0.52):
    """what hangs stands a little off the bed, so the outline keeps the installed width."""
    X = np.array(c.X)
    m = (side * X[:, 0] > 0.60) & (X[:, 2] < z_from + 0.04)
    if not m.any(): return
    drop = np.clip((z_from + 0.04 - X[m, 2]) / 0.17, 0, 1) * sm(side * X[m, 0], 0.60, 0.70)
    want = abs(target) - (side * X[m, 0]).max()
    wave = 0.75 + 0.25 * np.sin(X[m, 1] * 11 + side)
    X[m, 0] += side * want * sm(drop, 0, 1) * wave / max(float((sm(drop, 0, 1) * wave).max()), 1e-6)
    c.X = list(X)

def smooth_edge(c, times, amount=0.5):
    """the cut edge is pulled fair along its own run (the solver leaves it saw-toothed)."""
    cnt = {}
    for t in c.T:
        for k in range(3):
            key = tuple(sorted((t[k], t[(k + 1) % 3]))); cnt[key] = cnt.get(key, 0) + 1
    e = np.array([k for k, n_ in cnt.items() if n_ == 1])
    X = np.array(c.X); m = np.unique(e)
    for _ in range(times):
        acc = np.zeros_like(X); n_ = np.zeros(len(X))
        np.add.at(acc, e[:, 0], X[e[:, 1]]); np.add.at(acc, e[:, 1], X[e[:, 0]]); np.add.at(n_, e[:, 0], 1); np.add.at(n_, e[:, 1], 1)
        X[m] += (acc[m] / n_[m][:, None] - X[m]) * amount
    c.X = list(X)

def sheet_cloth(W_, L_, st, place, chart, kind):
    c = Cloth()
    us = np.linspace(-W_ / 2, W_ / 2, int(W_ / st) + 1); vs = np.linspace(-L_ / 2, L_ / 2, int(L_ / st) + 1)
    c.sheet(us, vs, place, chart=chart, kind=kind)
    return c

def edge_dist(c, W_, L_):
    uv = np.zeros((len(c.X), 2))
    for t, r in zip(c.T, c.R):
        for i, p in zip(t, r): uv[i] = p
    return np.minimum(W_ / 2 - np.abs(uv[:, 0]), L_ / 2 - np.abs(uv[:, 1])), uv

# ---------- the blue cover, thrown over the bed: Blender's cloth solver on the CPU ----------
bpy.ops.wm.read_factory_settings(use_empty=True)
woodP = toB(Pb[keep & (root != sheet_id)])
floorP = np.array([[(-3, -3, 0), (3, -3, 0), (3, 3, 0)], [(-3, -3, 0), (3, 3, 0), (-3, 3, 0)]], float)
still = [body_of('sheet', sheetP, 0.004), body_of('frame', woodP, 0.004), body_of('floor', floorP, 0.004)]
def drop(c, **kw):
    uv = np.zeros((len(c.X), 2))
    for t, r_ in zip(c.T, c.R):
        for i, q in zip(t, r_): uv[i] = q
    c.X = list(settle(c.X, c.T, np.c_[uv, np.zeros(len(uv))], **kw))
def inside_outline(c, x0, x1, y0):
    X = np.array(c.X); X[:, 0] = np.clip(X[:, 0], x0, x1); X[:, 1] = np.clip(X[:, 1], y0, YTOP - 0.01); X[:, 2] = np.maximum(X[:, 2], 0.006); c.X = list(X)

QW, QL, QY = 1.88, 1.66, -0.405          # hangs over both sides and the foot; top edge at y = 0.42
A, B = np.array((0.88, -0.12)), np.array((0.06, 0.43))
e = (B - A) / np.linalg.norm(B - A); nn_ = np.array((e[1], -e[0]))
if nn_ @ (np.array((0.9, 0.5)) - A) < 0: nn_ = -nn_
def place_q(u, v):
    x = u * 0.975 + 0.012 * math.sin(v * 7 + u * 3); y = v * 0.99 + QY + 0.012 * math.sin(u * 8 + 1)
    z = 0.605 + 0.016 * math.sin(x * 11 + y * 7 + 2 * math.sin(y * 5)) + 0.010 * math.sin(y * 21 - x * 14)
    side = (np.array((x, y)) - A) @ nn_
    if side > 0:
        x, y = np.array((x, y)) - 2 * side * nn_
        z = 0.648 + 0.035 * math.sin(min(side / 0.10, math.pi / 2)) - 0.015 * min(side, 0.5)
    return (x, y, z)
cov = sheet_cloth(QW, QL, 0.030, place_q, 0, 0)
X_ = np.array(cov.X); top_row = []
uv_ = np.zeros((len(X_), 2))
for t_, r_ in zip(cov.T, cov.R):
    for i_, q_ in zip(t_, r_): uv_[i_] = q_
for i_ in np.nonzero(uv_[:, 1] > QL / 2 - 0.005)[0][::2]:
    if (X_[i_, :2] - A) @ nn_ < -0.04 and abs(X_[i_, 0]) < 0.66:
        X_[i_, 2] = look(Hs, X_[i_:i_ + 1, 0], X_[i_:i_ + 1, 1])[0] + 0.012; top_row.append(int(i_))
cov.X = list(X_)
drop(cov, pins=top_row, frames=130, mass=0.3, tension=18, bend=0.25, air=1.5, self_dist=0.011, dist=0.008, quality=8, label='cover')
cov.smooth(0.25, 1)
wrinkle(cov, 0.0038, 41, Hs)
inside_outline(cov, -0.800, 0.800, -0.974)
flare(cov, -1, XMIN - 0.006); flare(cov, 1, 0.794); smooth_edge(cov, 3)
inside_outline(cov, -0.802, 0.796, -0.974)
d_, uvq = edge_dist(cov, QW, QL)
loft = (np.abs(np.sin(np.pi * (uvq[:, 0] + 0.11) / 0.29)) * np.abs(np.sin(np.pi * uvq[:, 1] / 0.31))) ** 0.4
half_q = 0.0045 + 0.0055 * loft * sm(d_, 0.02, 0.07)
solidify(cov, half_q, soften=5)
X_ = np.array(cov.X); X_[:, 1] = np.maximum(X_[:, 1], -0.984); X_[:, 2] = np.maximum(X_[:, 2], 0.002); cov.X = list(X_)
cP = X_[np.array(cov.T)]
Hq = np.maximum(Hs, heights(cP))
print('cover tris', len(cov.T), 'x', np.round([cP[..., 0].min(), cP[..., 0].max()], 3), 'y', np.round(cP[..., 1].min(), 3), 'z', np.round([cP[..., 2].min(), cP[..., 2].max()], 3), flush=True)

# ---------- the wool blanket ----------
# Blender's solver knotted this second layer on the quilt again and again, so it is settled by clothlib's own
# position solver on the height of the bedding, with the hanging part kept outside the cover's own side.
BW, BL = 1.38, 1.14
a_ = math.radians(-21); ca, sa = math.cos(a_), math.sin(a_)
ZB, YB = 0.03, 0.03
def bins(y, z): return np.clip(((y + 1.02) / YB).astype(int), 0, 69), np.clip((z / ZB).astype(int), 0, 29)
reach = np.full((70, 30), 0.705)
cv = np.array(cov.X)[np.array(cov.T)]
bary = np.array([(a, b, 1 - a - b) for a in np.linspace(0, 1, 6) for b in np.linspace(0, 1 - a, 6)])
pts = np.einsum('kj,njc->nkc', bary, cv).reshape(-1, 3)
pts = pts[pts[:, 0] > 0.6]
np.maximum.at(reach, bins(pts[:, 1], pts[:, 2]), pts[:, 0])
for _ in range(2):
    m_ = reach.copy()
    for ax in (0, 1):
        for d_ in (1, -1): m_ = np.maximum(m_, np.roll(reach, d_, ax))
    reach = m_
def on_bedding(gap):
    base = collider(Hq, gap, 0.55)
    def project(q, prev):
        base(q, prev)
        lim = reach[bins(q[:, 1], q[:, 2])] + gap
        m = (q[:, 2] < 0.52) & (q[:, 0] > 0.60) & (q[:, 0] < lim)
        q[m, 0] = np.minimum(lim[m], XMAX - 0.008)
        prev[m] += (q[m] - prev[m]) * 0.5
    return project
def place_b(u, v):
    uc = u * 0.95 + 0.018 * math.sin(v * 7 + u * 3); vc = v * 0.90 + 0.036 * math.sin(u * 6.5 - v * 2)
    z = 0.702 + 0.030 * math.sin(vc * 21 + uc * 7 + 1.7 * math.sin(uc * 5)) + 0.014 * math.sin(uc * 17 - vc * 8)
    n1 = np.array((-0.62, 0.78)); n1 /= np.linalg.norm(n1)
    side = uc * n1[0] + vc * n1[1] - 0.50
    if side > 0:
        uc -= 1.93 * side * n1[0]; vc -= 1.93 * side * n1[1]
        z += 0.035 + 0.018 * math.sin(min(side / 0.08, math.pi / 2))
    x = 0.43 + uc * ca - vc * sa; y = -0.29 + uc * sa + vc * ca
    ox = max(x - 0.79, 0.0); oy = max(-0.965 - y, 0.0)
    z = max(z - ox - oy, 0.12)
    if ox > 0: x = 0.79 + 0.018 * (1 - math.exp(-ox / 0.06)) + 0.012 * math.sin(y * 17) * min(ox / 0.2, 1)
    if oy > 0: y = -0.972
    return (min(x, XMAX - 0.01), max(y, -0.974), z)
bl = sheet_cloth(BW, BL, 0.025, place_b, 1, 1)
bl.settle(on_bedding(0.0085), steps=800, iters=5, bend=0.16, thick=0.018, damp=0.985, log=False)
bl.smooth(0.32, 3, project=on_bedding(0.0085)); smooth_edge(bl, 4)
wrinkle(bl, 0.0022, 71, Hq)
bl.smooth(0.15, 1, project=on_bedding(0.0085))
inside_outline(bl, XMIN + 0.008, XMAX - 0.010, -0.974)
d_, _ = edge_dist(bl, BW, BL)
half_b = 0.0045 + 0.0012 * (1 - sm(d_, 0.026, 0.040))
solidify(bl, half_b, soften=4)
X_ = np.array(bl.X); X_[:, 0] = np.clip(X_[:, 0], XMIN, XMAX); X_[:, 1] = np.maximum(X_[:, 1], -0.984); X_[:, 2] = np.maximum(X_[:, 2], 0.002); bl.X = list(X_)
bP = X_[np.array(bl.T)]
print('blanket tris', len(bl.T), 'x', np.round([bP[..., 0].min(), bP[..., 0].max()], 3), 'z', np.round([bP[..., 2].min(), bP[..., 2].max()], 3), flush=True)

# ---------- pillows ----------
def seg_d(px, py, a, b):
    e = np.subtract(b, a); t = np.clip(((px - a[0]) * e[0] + (py - a[1]) * e[1]) / (e @ e), 0, 1)
    return np.hypot(px - a[0] - t * e[0], py - a[1] - t * e[1]), t

def pillow(c, cx, cy, w, d, T, yaw, lean, dent, creases, punch, chart, kind, seed):
    nu, nv = 40, 28
    r = np.random.default_rng(seed)
    lin_ = lambda n: (lambda q: 0.55 * q + 0.45 * np.sin(q * math.pi / 2))(np.linspace(-1, 1, n + 1))
    U, V = np.meshgrid(lin_(nu), lin_(nv))
    x = U * w / 2 * (1 - 0.075 * (1 - V * V) + 0.012 * np.sin(V * 5 + seed)); y = V * d / 2 * (1 - 0.105 * (1 - U * U) + 0.012 * np.sin(U * 4 + seed))
    body = np.clip((1 - np.abs(U) ** 2.4) * (1 - np.abs(V) ** 2.2), 0, 1) ** 0.52
    lump = 1 + 0.07 * np.sin(U * 2.6 + seed) * np.cos(V * 2.1 + seed * 0.7) + 0.025 * np.sin(U * 5.1 - V * 4 + seed)
    top = T * 0.66 * body * lump; bot = -T * 0.34 * body
    (du, dv, ru, rv, deep, turn) = dent          # centre in pillow units, radii and depth in metres
    ct, st = math.cos(turn), math.sin(turn)
    qx = (U - du) * w / 2; qy = (V - dv) * d / 2
    rr = np.sqrt(((qx * ct + qy * st) / ru) ** 2 + ((-qx * st + qy * ct) / rv) ** 2)
    top = top - (deep * 1.15 * np.exp(-rr ** 2.0) - 0.014 * np.exp(-((rr - 1.40) / 0.38) ** 2)) * np.clip(body * 1.6, 0, 1)
    px, py = x, y
    for (a, b, amp, wd) in creases:                                    # valley with a soft ridge either side
        dist, t = seg_d(px, py, (a[0] * w / 2, a[1] * d / 2), (b[0] * w / 2, b[1] * d / 2))
        env = np.sin(np.pi * np.clip(t * 0.9 + 0.05, 0, 1)) ** 0.6
        top += 1.6 * amp * env * (-np.exp(-(dist / wd) ** 2) + 0.4 * np.exp(-((dist - 2.0 * wd) / wd) ** 2)) * np.clip(body * 3, 0, 1)
    for su in (-1, 1):
        for sv in (-1, 1):                                             # gathers running into each corner
            ddx = (su - U) * w / 2; ddy = (sv - V) * d / 2
            dist = np.hypot(ddx, ddy); ang = np.arctan2(np.abs(ddy), np.abs(ddx))
            wr = np.sin(ang * r.uniform(8, 13) + r.uniform(0, 6)) * np.exp(-((dist - 0.075) / 0.05) ** 2) * 0.0035
            top += wr * np.clip(body * 4, 0, 1); bot += wr * 0.5 * np.clip(body * 4, 0, 1)
    if punch:
        pu, pv, pa = punch
        g = np.exp(-(((U - pu) / 0.28) ** 2 + ((V - pv) / 0.45) ** 2))
        top *= 1 - pa * g; x = x - np.sign(pu) * 0.035 * g * np.clip(np.abs(U) * 1.3, 0, 1)
    zr = 0.0028 * np.sin(U * 13 + V * 7 + seed) * np.sin(V * 11 - U * 5) * body
    top += zr
    ridge = np.zeros_like(U)
    edge = (np.abs(U) > 0.999) | (np.abs(V) > 0.999)
    top[edge] = 0; bot[edge] = 0
    seam_z = 0.006 * np.sin(U * 4 + seed) * np.cos(V * 3)              # the seam wanders
    yawr = math.radians(yaw); leanr = math.radians(lean)
    def place(z):
        X = x.copy(); Y = y.copy(); Z = z + seam_z
        yy = Y + d / 2; Y, Z = yy * math.cos(leanr) - Z * math.sin(leanr) - d / 2, yy * math.sin(leanr) + Z * math.cos(leanr)
        X, Y = X * math.cos(yawr) - Y * math.sin(yawr) + cx, X * math.sin(yawr) + Y * math.cos(yawr) + cy
        return X, Y, Z
    X1, Y1, Z1 = place(top); X0, Y0, Z0 = place(bot)
    # set down on the sheet: what would go through lies flat on it
    zs = lambda X, Y: np.where(look(Hs, X.ravel(), Y.ravel()) > 0, look(Hs, X.ravel(), Y.ravel()), 0.53).reshape(X.shape)
    lift = float(np.percentile(zs(X0, Y0) - Z0, 70))
    P1 = np.stack([X1, np.minimum(Y1, YTOP - 0.006), np.maximum(Z1 + lift, zs(X1, Y1) + 0.005)], -1)
    P0 = np.stack([X0, np.minimum(Y0, YTOP - 0.006), np.maximum(Z0 + lift, zs(X0, Y0) + 0.002)], -1)
    P0[edge] = P1[edge]
    n0 = len(c.X); c.X += list(P1.reshape(-1, 3))
    low = {}
    for j in range(nv + 1):
        for i in range(nu + 1):
            if edge[j, i]: low[j, i] = n0 + j * (nu + 1) + i
            else: low[j, i] = len(c.X); c.X.append(P0[j, i])
    rest = np.stack([(U + 1) * w / 2, (V + 1) * d / 2], -1)
    def add(ids, rr_, ch, k):
        for tri in ((0, 1, 2), (0, 2, 3)):
            c.T.append([ids[q] for q in tri]); c.R.append([tuple(rr_[q]) for q in tri]); c.chart.append(ch); c.kind.append(k); c.stiff.append(1.0)
    for j in range(nv):
        for i in range(nu):
            q = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
            add([n0 + jj * (nu + 1) + ii for jj, ii in q], [rest[a] for a in q], chart, kind)
            q2 = q[::-1]
            add([low[a] for a in q2], [(-rest[a][0], rest[a][1]) for a in q2], chart + 1, kind)
    # piped seam: a cord sewn into the edge all round
    loop = [(0, i) for i in range(nu)] + [(j, nu) for j in range(nv)] + [(nv, i) for i in range(nu, 0, -1)] + [(j, 0) for j in range(nv, 0, -1)]
    path_ = np.array([P1[a] for a in loop]); m = len(path_)
    tang = np.roll(path_, -1, 0) - np.roll(path_, 1, 0); tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    cen = path_.mean(0)
    out_ = path_ - cen; out_ -= tang * (out_ * tang).sum(1)[:, None]; out_ /= np.linalg.norm(out_, axis=1, keepdims=True)
    up = np.cross(tang, out_); up /= np.linalg.norm(up, axis=1, keepdims=True)
    sides, R_ = 6, 0.0038
    base = len(c.X)
    for k in range(m):
        for s_ in range(sides):
            th = 2 * math.pi * s_ / sides
            p = path_[k] + out_[k] * (math.cos(th) * R_ + 0.0012) + up[k] * math.sin(th) * R_
            p[1] = min(p[1], YTOP - 0.002); c.X.append(p)
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(path_, -1, 0) - path_, axis=1))])
    for k in range(m):
        k2 = (k + 1) % m
        row = int(run[k] / 0.6); off = row * 0.035; u0 = run[k] - row * 0.6; u1 = u0 + run[k + 1] - run[k]
        for s_ in range(sides):
            s2 = (s_ + 1) % sides
            ids = [base + k * sides + s_, base + k2 * sides + s_, base + k2 * sides + s2, base + k * sides + s2]
            v0, v1 = off + s_ * 0.004, off + (s_ + 1) * 0.004
            pts = [c.X[q] for q in ids]
            nrm_ = np.cross(pts[1] - pts[0], pts[3] - pts[0])
            flip = nrm_ @ ((pts[0] + pts[2]) / 2 - (path_[k] + path_[k2]) / 2 - (out_[k] + out_[k2]) * 0.0006) < 0
            rr_ = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            if flip: ids = ids[::-1]; rr_ = rr_[::-1]
            add(ids, rr_, chart + 2, 4)

pl = Cloth()
pillow(pl, -0.338, 0.662, 0.66, 0.47, 0.180, 6.0, 7.0, (-0.08, 0.02, 0.140, 0.112, 0.042, 0.30),
       [((-0.3, -0.15), (-0.97, -0.85), 0.0065, 0.022), ((0.2, -0.1), (0.95, -0.7), 0.0055, 0.022), ((0.15, 0.3), (0.7, 0.98), 0.0050, 0.020),
        ((-0.35, 0.2), (-0.98, 0.55), 0.0045, 0.018)], None, 10, 2, 3)
pillow(pl, 0.348, 0.690, 0.63, 0.45, 0.158, -11.0, 21.0, (0.12, 0.04, 0.132, 0.106, 0.037, -0.45),
       [((-0.2, 0.15), (-0.95, 0.75), 0.0060, 0.022), ((-0.15, -0.3), (-0.6, -0.98), 0.0050, 0.020), ((0.45, 0.1), (0.98, -0.45), 0.0045, 0.018)],
       (-0.66, -0.1, 0.22), 20, 3, 8)

# ---------- one mesh, one atlas ----------
c = Cloth()
for part in (cov, bl, pl):
    n0 = len(c.X); c.X += list(part.X)
    c.T += [[n0 + i for i in t] for t in part.T]; c.R += list(part.R); c.chart += list(part.chart); c.kind += list(part.kind); c.stiff += list(part.stiff)
for o_ in list(bpy.data.objects): bpy.data.objects.remove(o_)
o, info = to_object(c, 'cloth')
me = o.data; me.set_sharp_from_angle(angle=math.radians(78))
assert len(me.polygons) == len(c.T)
T = np.array(c.T); X = np.array([v.co[:] for v in me.vertices])
UV = np.array([d.uv[:] for d in me.uv_layers[0].data]).reshape(-1, 3, 2)
RM = np.array(c.R, float); kind = np.array(c.kind); chart = np.array(c.chart)
keptV = toB(Pb[keep]).reshape(-1, 3)
others = mesh_object('kept', keptV, np.arange(len(keptV)).reshape(-1, 3), toB(Pb[keep])[..., :2])
ao = vertex_ao(o, others=(others,), rays=30, reach=0.09)
bpy.data.objects.remove(others)
print('atlas side m', round(info['S'], 3), 'tris new', len(T), 'kept', int(keep.sum()), 'all', len(T) + int(keep.sum()), flush=True)

# ---------- maps ----------
d = texel_data(X, T, UV, dict(pos=X[T], ao=ao[T], st=RM))
pos = d['pos']; f = d['tri']; s = d['st'][:, 0]; t = d['st'][:, 1]; K = kind[f]; CH = chart[f]; n = len(f)
alb = np.zeros((n, 3), np.float32); nrm = np.zeros((n, 3), np.float32); nrm[:, 2] = 1; rough = np.full(n, 0.9, np.float32)
linen_l, linen_n = weave('rough_linen', s + (noise(pos, 0.3, 1) - 0.5) * 0.01, t + (noise(pos, 0.33, 2) - 0.5) * 0.01)
wool_l, wool_n = weave('rough_linen', s * 0.62 + 0.37, t * 0.62 + 0.11)
n1 = noise(pos, 0.06, 3); n2 = noise(pos, 0.19, 4); n3 = noise(pos, 0.5, 5)
def paint(m, col, l, nn, contrast, strength=1.0):
    alb[m] = np.array(col, np.float32) * np.clip(1 + (l[m] - 1) * contrast, 0.65, 1.4)[:, None]
    v = nn[m].copy(); v[:, :2] *= strength; nrm[m] = v
def toward(m, col, amt):
    alb[m] += (np.array(col, np.float32) - alb[m]) * np.clip(amt, 0, 1)[m, None]
def line(x, at, hw): return np.abs(x - at) < hw
top_q = (K == 0) & (CH == 0); und_q = (K == 0) & (CH == 100); rim_q = (K == 0) & (CH == 200)
paint(top_q | rim_q, (0.085, 0.112, 0.140), linen_l, linen_n, 0.8)
paint(und_q, (0.40, 0.36, 0.27), linen_l, linen_n, 0.7)
toward(top_q, (0.17, 0.19, 0.20), sm(n3 * 0.6 + n1 * 0.2 + sm(pos[:, 2], 0.56, 0.70) * 0.3, 0.45, 0.85) * 0.45)
ed = np.minimum(QW / 2 - np.abs(s), QL / 2 - np.abs(t))
ed_u = np.minimum(QW / 2 - np.abs(s), QL / 2 - np.abs(t))          # under face: s is mirrored, the distance is the same
qs = s + 0.11
for m in (top_q, und_q):
    ss = np.abs(s) if m is und_q else s
    seam = m & ((np.abs((((-s if m is und_q else s) + 0.11) / 0.29 + 0.5) % 1 - 0.5) * 0.29 < 0.0015) | (np.abs((t / 0.31 + 0.5) % 1 - 0.5) * 0.31 < 0.0015)) & (ed > 0.03)
    alb[seam & (((s + t) % 0.007) < 0.005)] *= 0.62
    hem = m & (ed < 0.035); alb[hem] *= 0.88
    st_ = m & line(ed, 0.035, 0.0016)
    alb[st_] *= np.where((((s + t)[st_] % 0.006) < 0.004), 1.45, 0.7)[:, None]
alb[rim_q] *= 0.92
for m, sx_ in ((top_q, s), (und_q, -s)):
    for axis_, co, period, off in ((0, sx_, 0.29, 0.11), (1, t, 0.31, 0.0)):
        dd = (((co + off) / period + 0.5) % 1 - 0.5) * period
        k_ = m & (ed > 0.03)
        nrm[k_, axis_] -= (np.sign(dd) * np.exp(-((np.abs(dd) - 0.008) / 0.016) ** 2))[k_] * 0.30
# blanket
bk = K == 1; rim_b = bk & (CH == 201)
paint(bk, (0.165, 0.103, 0.060), wool_l, wool_n, 1.1, 1.3)
alb[bk] *= (1 + (noise(pos[bk], 0.12, 7) - 0.5) * 0.24)[:, None]
pill = sm(noise(np.stack([s, t, CH * 0.37], 1), 0.005, 8), 0.72, 0.86); alb[bk] *= (1 + 0.20 * pill[bk])[:, None]
fuzz = noise(np.stack([s, t, CH * 0.37], 1), 0.0022, 9) - 0.5
alb[bk] *= (1 + 0.22 * fuzz[bk])[:, None]
body = bk & ~rim_b
eb = np.minimum(BW / 2 - np.abs(s), BL / 2 - np.abs(t))
for d0, hw in ((0.135, 0.020), (0.185, 0.005)):
    st_ = body & (np.abs(BL / 2 - t - d0) < hw)
    alb[st_] = np.array((0.34, 0.27, 0.17), np.float32) * np.clip(wool_l[st_], 0.75, 1.25)[:, None]
BIND = 0.030
bind = rim_b | (body & (eb < BIND))
paint(bind, (0.105, 0.066, 0.040), linen_l, linen_n, 0.35, 0.45)
rough[bind] = 0.55 + (n1[bind] - 0.5) * 0.12
runb = np.where(BW / 2 - np.abs(s) < BL / 2 - np.abs(t), t, s)
for at in (BIND - 0.005,):
    st_ = body & line(eb, at, 0.0017)
    alb[st_] = np.where(((runb[st_] % 0.007) < 0.005)[:, None], np.array((0.30, 0.22, 0.13), np.float32), alb[st_] * 0.7)
lipm = body & line(eb, BIND, 0.0025); alb[lipm] *= 0.72
nrm[lipm, 1] += 0.5
# pillows: two cases from two sets
pa = K == 2; pb = K == 3
paint(pa, (0.60, 0.575, 0.50), linen_l, linen_n, 0.45, 0.8)
paint(pb, (0.56, 0.555, 0.51), linen_l, linen_n, 0.45, 0.8)
stripe = pb & ((line((s % 0.085), 0.020, 0.0065)) | line((s % 0.085), 0.036, 0.0016))
toward(stripe, (0.20, 0.25, 0.30), np.full(n, 0.55))
for m, w_, seed in ((pa, 0.66, 3), (pb, 0.63, 8)):
    ss = np.abs(s)
    hemline = m & (line(ss, w_ - 0.085, 0.0014) | line(ss, w_ - 0.078, 0.0012))
    alb[hemline] *= 0.80; nrm[hemline, 0] += 0.45
    band_ = m & (ss > w_ - 0.085); alb[band_] *= 0.965
skin = np.exp(-((np.abs(pos[:, 0]) - 0.34) / 0.14) ** 2 - ((pos[:, 1] - 0.66) / 0.13) ** 2)
pw = pa | pb
alb[pw] *= (1 + (n2[pw] - 0.5) * 0.07)[:, None]
pipe = K == 4
paint(pipe, (0.52, 0.49, 0.42), linen_l, linen_n, 0.5, 0.5)
# creases pressed into the cloth (normal map only)
soft = (K <= 3)
def hgt(a, b):
    q_ = np.stack([a * 0.8 + b * 0.6, (b * 0.8 - a * 0.6) * 2.8, CH[soft] * 0.017], 1)
    q2 = np.stack([a * 0.3 - b * 0.95, (a * 0.95 + b * 0.3) * 3.4, CH[soft] * 0.031], 1)
    ridge = (1 - np.abs(noise(q_, 0.055, 51) - 0.5) * 2) ** 3
    ridge2 = (1 - np.abs(noise(q2, 0.040, 53) - 0.5) * 2) ** 4
    return ridge * 0.0020 * noise(q_, 0.2, 54) + ridge2 * 0.0013 * noise(q2, 0.17, 55) + noise(q_, 0.022, 52) * 0.0007
e_ = 0.002; a, b = s[soft], t[soft]; h0 = hgt(a, b)
amp = np.where(K[soft] == 1, 0.55, np.where(K[soft] >= 2, 0.30, 0.85))
nrm[soft, 0] -= (hgt(a + e_, b) - h0) / e_ * amp; nrm[soft, 1] -= (hgt(a, b + e_) - h0) / e_ * amp
# fluff and a few hairs
fl = sm(noise(np.stack([s * 0.35, t, CH * 0.1], 1), 0.0022, 61), 0.84, 0.92) * sm(noise(pos, 0.08, 62), 0.55, 0.8)
toward(soft & (K <= 1), (0.42, 0.38, 0.30), fl * 0.35)
occ = np.where(K >= 2, np.clip(0.86 + 0.16 * d['ao'], 0, 1), np.clip(0.66 + 0.40 * d['ao'], 0, 1))
files = write_maps(name, d['mask'], alb, nrm, rough, occ)

# ---------- export: kept triangles as installed, new cloth after them ----------
gc = geo_of(o, CL)
gb = dict(P=Pb[keep], N=Nb[keep], U=Ub[keep], M=np.full(int(keep.sum()), BASE))
g = {k: np.concatenate([gc[k], gb[k]]) for k in gc}
images = {k: open(files[k], 'rb').read() for k in files}
images.update({f'base_{k}': v for k, v in maps[BASE].items()})
export(name, g, images, {CL: ('albedo', 'normal', 'orm'), BASE: ('base_albedo', 'base_normal', 'base_orm')},
       ['54 x 75 in mattress; installed frame, plank headboard and fitted sheet kept with their pictures',
        'two unlike pillows with piped seams, head dents, creases and gathered corners', 'blue cover 10 to 19 mm thick with a turned corner and stitched hem, settled by a cloth solve',
        'brown wool blanket 9 mm thick with a bound, stitched edge, settled on the cover by a cloth solve', 'scanned CC0 linen and wool at true size'],
       ['bed.py', 'sim.py', 'tx.py', 'lib.py', 'glbw.py', 'uvlib.py', 'clothlib.py'], ['rough_linen', 'weathered_brown_planks'], False)

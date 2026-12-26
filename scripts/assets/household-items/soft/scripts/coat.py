"""A waxed canvas jacket hung by its loop and a cloth tote on the next hook, on a short wooden rail.
The jacket is a closed body tube and two closed sleeve tubes shaped as they hang, then settled in the cloth solver,
so nothing can open or tear. Origin: on the wall, middle of the item, at hook height.
While building, y is the distance out from the wall; it is mirrored at the end (front -y, +Z in the file)."""
import bpy, bmesh, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from tex import *
import cloth, softsim
RES = 4096
rng = np.random.default_rng(4)
RAIL = 0.022
JX, TX = -0.075, 0.170                 # middles of the two hooks

def sm(a, lo, hi): x = np.clip((a - lo) / (hi - lo), 0, 1); return x * x * (3 - 2 * x)
def interp(z, table): t = np.array(table); return float(np.interp(z, t[:, 0], t[:, 1]))

parts = []   # (verts (n,3), faces, per-corner metre coords, chart ids, kind)
def part(V, F, C, ch, kind): parts.append((np.array(V, float), [list(f) for f in F], C, ch, kind))

def outward(V, F, C):
    vol = 0.0
    for f in F:
        p = V[list(f)]
        for k in range(1, len(f) - 1): vol += float(p[0] @ np.cross(p[k], p[k + 1]))
    if vol < 0: F = [f[::-1] for f in F]; C = [c[::-1] for c in C]
    return F, C

def tube(rings, caps=True):
    """rings: (rows, around, 3). Returns verts, faces, cloth coords; the ends are closed."""
    R_, A, _ = rings.shape
    V = list(rings.reshape(-1, 3)); F = []; C = []; ch = []
    mean = rings.mean(0)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([mean, mean[:1]]), axis=0), axis=1))]
    v = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rings.mean(1) * 0 + rings[:, 0], axis=0), axis=1))]
    for j in range(R_ - 1):
        for i in range(A):
            q = [j * A + i, j * A + (i + 1) % A, (j + 1) * A + (i + 1) % A, (j + 1) * A + i]
            F.append(q); C.append([(u[i], -v[j]), (u[i + 1], -v[j]), (u[i + 1], -v[j + 1]), (u[i], -v[j + 1])]); ch.append(1)
    if caps:
        for end, row, flip in ((0, 0, True), (1, R_ - 1, False)):
            c = len(V); V.append(rings[row].mean(0))
            for i in range(A):
                q = [row * A + i, row * A + (i + 1) % A, c]
                if flip: q = q[::-1]
                uv = [(u[i], 0.0), (u[i + 1], 0.0), ((u[i] + u[i + 1]) / 2, 0.035)]
                if flip: uv = uv[::-1]
                F.append(q); C.append(uv); ch.append(2 + end)
    V = np.array(V)
    F, C = outward(V, F, C)
    return V, F, C, ch

# ---------------- the body, as it hangs from one loop ----------------
HW = [(-0.88, 0.17), (-0.80, 0.168), (-0.55, 0.150), (-0.32, 0.148), (-0.19, 0.162), (-0.12, 0.150), (-0.065, 0.095), (-0.028, 0.045), (0.0, 0.018)]
HD = [(-0.88, 0.028), (-0.55, 0.034), (-0.28, 0.046), (-0.13, 0.040), (-0.065, 0.030), (0.0, 0.012)]
def body():
    NR, A = 82, 72
    rings = np.zeros((NR, A, 3))
    for j in range(NR):
        z0 = -0.80 * (j / (NR - 1))
        for i in range(A):
            a = 2 * math.pi * i / A
            ca, sa = math.cos(a), math.sin(a)                       # a = 90 deg is the front
            hw = interp(z0, HW); hd = interp(z0, HD)
            x = hw * math.copysign(abs(ca) ** 0.72, ca); y = hd * math.copysign(abs(sa) ** 0.8, sa)
            z = z0
            low = sm(-z0, 0.03, 0.22)
            if sa > 0:
                th = math.atan2(x, 0.09 - z0)                       # folds fan out from the loop and fall
                y += low * (0.022 * math.sin(th * 17 + 0.9) + 0.008 * math.sin(th * 39 + 2.1 + z0 * 4)) * sa ** 0.5
                x += low * 0.008 * math.cos(th * 17 + 0.9) * sa ** 0.5
                y -= 0.012 * math.exp(-(x / 0.012) ** 2) * sm(-z0, 0.06, 0.12)       # the fronts meet
                x += 0.006 * math.sin(z0 * 13) * low
            else: y *= 0.6
            z += (0.018 * math.sin(x * 22 + 1.0) - 0.030 * max(0.0, x / 0.17)) * sm(-z0, 0.6, 0.8)   # the hem hangs unevenly
            rings[j, i] = (x, RAIL + 0.010 + interp(z0, HD) * 0.65 + y, z - 0.008)
    return rings

def sleeve(side):
    NR, A = 70, 34
    top = np.array((side * 0.105, 0.060, -0.085))
    ctrl = np.array((side * 0.178, 0.085 if side < 0 else 0.092, -0.20))
    mid = np.array((side * (0.150 if side < 0 else 0.146), 0.078 if side < 0 else 0.096, -0.43))
    end = np.array((side * (0.160 if side < 0 else 0.128), 0.070 if side < 0 else 0.102, -0.66 if side < 0 else -0.715))
    pts = [top, ctrl, mid, end]
    def bez(t):
        u = 1 - t
        return u ** 3 * pts[0] + 3 * u * u * t * pts[1] + 3 * u * t * t * pts[2] + t ** 3 * pts[3]
    rings = np.zeros((NR, A, 3))
    for j in range(NR):
        t = j / (NR - 1); p = bez(t); d = bez(min(t + 0.01, 1)) - bez(max(t - 0.01, 0)); d /= np.linalg.norm(d)
        e1 = np.cross((0, 1, 0), d); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
        if e2[1] < 0: e2 = -e2
        ra = interp(t, [(0, 0.018), (0.07, 0.040), (0.2, 0.050), (0.55, 0.044), (0.9, 0.037), (1.0, 0.036)])
        rb = interp(t, [(0, 0.011), (0.1, 0.018), (0.5, 0.0145), (1.0, 0.012)])
        for i in range(A):
            a = 2 * math.pi * i / A
            crease = math.exp(-((t - 0.50) / 0.12) ** 2) * 0.008 * math.sin(t * 52 + 2.8 * math.sin(a + side) + 1.3 * math.sin(a * 2)) \
                   + math.exp(-((t - 0.80) / 0.10) ** 2) * 0.0045 * math.sin(t * 75 - a * 2 + side) \
                   + 0.008 * math.sin(a * 3 + t * 9 + side) * sm(t, 0.08, 0.3)
            cuff = 0.0025 if 0.915 < t < 0.985 else 0.0
            rings[j, i] = p + e1 * math.cos(a) * (ra + crease + cuff) + e2 * math.sin(a) * (rb + crease * 0.8 + cuff)
    return rings

def jacket_piece(rings, kind, pin_rows):
    V, F, C, ch = tube(rings, caps=False)
    R_, A, _ = rings.shape
    T = []
    for q in F: T += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    cons = softsim.constraints(V, np.array(T), bend=0.35)
    pins = [j * A + i for j in pin_rows for i in range(A)]
    def wall(x, prev): x[:, 1] = np.maximum(x[:, 1], RAIL + 0.004)
    X = softsim.settle(V, cons, pins, wall, steps=420, iters=3, memory=0.045, thick=0.008, log=print)
    for _ in range(1):                                    # take the grain of the solver out
        P = X.reshape(R_, A, 3)
        Q = P.copy()
        Q[1:-1] += 0.25 * (P[:-2] + P[2:] - 2 * P[1:-1])
        Q += 0.2 * (np.roll(P, 1, 1) + np.roll(P, -1, 1) - 2 * P)
        X = Q.reshape(-1, 3)
    X = X + np.array((JX, 0, 0))
    part(X, F, C, ch, kind)
    # ends: turned in and dark inside, so the hem and cuffs look open
    P = X.reshape(R_, A, 3)
    ends = [(R_ - 1, 1)] if kind == 'body' else [(R_ - 1, 1), (0, 0)]
    for row, is_low in ends:
        ring = P[row]; centre = ring.mean(0); along = P[row].mean(0) - P[row - 1 if row else 1].mean(0); along /= np.linalg.norm(along)
        inner = centre + (ring - centre) * 0.88 - along * 0.004
        deep = centre + (ring - centre) * 0.55 - along * 0.035
        V2 = np.vstack([ring, inner, deep, (centre - along * 0.045)[None]])
        F2 = []; C2 = []
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([ring, ring[:1]]), axis=0), axis=1))]
        for k, (d0, d1) in enumerate(((0.0, 0.008), (0.008, 0.045))):
            for i in range(A):
                j = (i + 1) % A
                F2.append([k * A + i, k * A + j, (k + 1) * A + j, (k + 1) * A + i]); C2.append([(u[i], d0), (u[i + 1], d0), (u[i + 1], d1), (u[i], d1)])
        for i in range(A):
            F2.append([2 * A + i, 2 * A + (i + 1) % A, 3 * A]); C2.append([(u[i], 0.045), (u[i + 1], 0.045), ((u[i] + u[i + 1]) / 2, 0.075)])
        if row == 0: F2 = [f[::-1] for f in F2]; C2 = [c[::-1] for c in C2]
        part(V2, F2, C2, [1] * A + [2] * A + [3] * A, kind + '_lining')
    return X.reshape(R_, A, 3)

# ---------------- small things that sit on the jacket ----------------
def front_of(surface, x, z):
    """how far out the jacket reaches at (x, z): a ray from the room toward the wall."""
    hit = surface.ray_cast(Vector((x, 1.0, z)), Vector((0, -1, 0)))
    if hit[0] is None: hit = surface.find_nearest(Vector((x, 0.12, z)))
    return float(hit[0].y)

def patch(surface, corners, lift, thick, kind, nu=14, nv=10):
    """a flap with a real edge lying on the front: corners in (x, z), counted from top left, clockwise."""
    c = [np.array(q, float) for q in corners]
    top = []; base = []
    for j in range(nv + 1):
        v = j / nv
        for i in range(nu + 1):
            u = i / nu
            q = (c[0] * (1 - u) + c[1] * u) * (1 - v) + (c[3] * (1 - u) + c[2] * u) * v
            y = front_of(surface, q[0], q[1]) + lift
            top.append((q[0], y + thick, q[1])); base.append((q[0], y - 0.002, q[1]))
    G = np.array(top).reshape(nv + 1, nu + 1, 3)
    for _ in range(3): G[1:-1, 1:-1, 1] = (G[:-2, 1:-1, 1] + G[2:, 1:-1, 1] + G[1:-1, :-2, 1] + G[1:-1, 2:, 1] + 4 * G[1:-1, 1:-1, 1]) / 8
    V = list(G.reshape(-1, 3)) + base
    n = (nu + 1) * (nv + 1)
    F = []; C = []; ch = []
    wx = float(np.linalg.norm(c[1] - c[0])); wz = float(np.linalg.norm(c[3] - c[0]))
    for j in range(nv):
        for i in range(nu):
            a = j * (nu + 1) + i
            F.append([a, a + nu + 1, a + nu + 2, a + 1]); C.append([(wx * i / nu, -wz * j / nv), (wx * i / nu, -wz * (j + 1) / nv), (wx * (i + 1) / nu, -wz * (j + 1) / nv), (wx * (i + 1) / nu, -wz * j / nv)]); ch.append(1)
    loop = [i for i in range(nu + 1)] + [j * (nu + 1) + nu for j in range(1, nv + 1)] + [nv * (nu + 1) + i for i in range(nu - 1, -1, -1)] + [j * (nu + 1) for j in range(nv - 1, 0, -1)]
    run = 0.0
    for k in range(len(loop)):
        a, b = loop[k], loop[(k + 1) % len(loop)]; L = float(np.linalg.norm(np.array(V[b]) - np.array(V[a])))
        F.append([a, b, n + b, n + a]); C.append([(run, 0.006), (run + L, 0.006), (run + L, 0.0), (run, 0.0)]); ch.append(2); run += L
    V = np.array(V)
    face = np.cross(V[F[0][1]] - V[F[0][0]], V[F[0][3]] - V[F[0][0]])
    if face[1] < 0: F = [f[::-1] for f in F]; C = [c_[::-1] for c_ in C]
    part(V, F, C, ch, kind)

def disc(x, y, z, r, h, kind):
    n = 14; V = []; F = []; C = []; ch = []
    prof = [(r, 0.0), (r, h * 0.7), (r * 0.78, h), (r * 0.45, h * 0.85)]
    for rr, yy in prof:
        for k in range(n): a = 2 * math.pi * k / n; V.append((x + rr * math.cos(a), y + yy, z + rr * math.sin(a)))
    c = len(V); V.append((x, y + h * 0.85, z))
    for q in range(len(prof) - 1):
        for k in range(n):
            F.append([q * n + k, q * n + (k + 1) % n, (q + 1) * n + (k + 1) % n, (q + 1) * n + k]); C.append([(k * 0.004, q * 0.004), ((k + 1) * 0.004, q * 0.004), ((k + 1) * 0.004, (q + 1) * 0.004), (k * 0.004, (q + 1) * 0.004)]); ch.append(1)
    for k in range(n):
        F.append([(len(prof) - 1) * n + k, (len(prof) - 1) * n + (k + 1) % n, c]); C.append([(0, 0.02), (0.004, 0.02), (0.002, 0.024)]); ch.append(2 + k)
    V = np.array(V)
    face = np.cross(V[F[-1][1]] - V[F[-1][0]], V[F[-1][2]] - V[F[-1][0]])
    if face[1] < 0: F = [f[::-1] for f in F]; C = [c_[::-1] for c_ in C]
    part(V, F, C, ch, kind)

def ribbon(path, width, thick, across, kind):
    """a strap: a flat band with thickness swept along path points; `across` is its width direction."""
    path = np.array(path); n = len(path); V = []
    for k in range(n):
        t = path[min(k + 1, n - 1)] - path[max(k - 1, 0)]; t /= np.linalg.norm(t)
        w = np.array(across, float); w -= t * (w @ t); w /= np.linalg.norm(w)
        m = np.cross(t, w)
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)): V.append(path[k] + w * a * width / 2 + m * b * thick / 2)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    F = []; C = []; ch = []
    wid = [width, thick, width, thick]
    for k in range(n - 1):
        for s in range(4):
            a, b = s, (s + 1) % 4
            F.append([k * 4 + a, k * 4 + b, (k + 1) * 4 + b, (k + 1) * 4 + a]); C.append([(u[k], 0), (u[k], wid[s]), (u[k + 1], wid[s]), (u[k + 1], 0)]); ch.append(s + 1)
    F.append([0, 3, 2, 1]); C.append([(0, 0), (0, thick), (width, thick), (width, 0)]); ch.append(5)
    b = (n - 1) * 4; F.append([b, b + 1, b + 2, b + 3]); C.append([(0, 0), (width, 0), (width, thick), (0, thick)]); ch.append(6)
    V = np.array(V); F, C = outward(V, F, C)
    part(V, F, C, ch, kind)

def curve(pts, n=40):
    pts = np.array(pts, float); P = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out = []
    for k in range(n + 1):
        s = k / n * (len(pts) - 1); i = min(int(s), len(pts) - 2); t = s - i
        a, b, c, d = P[i:i + 4]
        out.append(0.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t ** 3))
    return out

# ---------------- the tote ----------------
def tote():
    W_, H_ = 0.19, 0.34; NR, A = 56, 60
    z_top = -0.300
    rings = np.zeros((NR, A, 3))
    for j in range(NR):
        v = j / (NR - 1)                        # 0 at the opening
        for i in range(A):
            a = 2 * math.pi * i / A; ca, sa = math.cos(a), math.sin(a)
            x = W_ / 2 * math.copysign(abs(ca) ** 0.55, ca) * (0.80 + 0.20 * sm(v, 0.0, 0.45))     # drawn in at the top
            side = 1 - abs(ca) ** 2.4
            depth = interp(v, [(0, 0.030), (0.15, 0.030), (0.55, 0.040), (0.85, 0.046), (1.0, 0.012)])
            y = 0.062 + depth * math.copysign(abs(sa) ** 0.9, sa) * (0.35 + 0.65 * side)
            sag = 0.040 * side ** 1.3 * (1.0 if sa > 0 else 0.55)        # the mouth droops between the handles
            z = z_top - v * H_ - sag * (1 - sm(v, 0.0, 0.5)) + 0.012 * (abs(ca) ** 6) * (1 - v) * -1.0
            gather = (1 - v) ** 1.6
            y += (0.011 * math.sin(x * 105 + 0.7) * gather + 0.006 * math.sin(x * 55 + v * 7)) * (1 if sa > 0 else -0.5) * side
            z -= 0.010 * math.sin(x * 16 + 2) * sm(v, 0.8, 1.0)
            rings[j, i] = (TX + x, max(y, RAIL + 0.004), z)
    V, F, C, ch = tube(rings, caps=False)
    c = len(V); V = np.vstack([V, rings[-1].mean(0)[None]])
    u = 0.0
    for i in range(A):
        q = [(NR - 1) * A + i, (NR - 1) * A + (i + 1) % A, c]
        e = np.cross(V[q[1]] - V[q[0]], V[q[2]] - V[q[0]])
        if e[2] > 0: q = q[::-1]
        F.append(q); C.append([(u, 0), (u + 0.008, 0), (u + 0.004, 0.05)]); ch.append(2); u += 0.008
    part(V, F, C, ch, 'tote')
    # the inside of the mouth
    ring = rings[0]; centre = ring.mean(0)
    V2 = np.vstack([ring, centre + (ring - centre) * np.array((0.9, 0.78, 1.0)) - (0, 0, 0.012), centre + (ring - centre) * np.array((0.7, 0.3, 0.6)) - (0, 0, 0.10)])
    F2 = []; C2 = []
    for k in range(2):
        for i in range(A):
            j = (i + 1) % A
            F2.append([k * A + j, k * A + i, (k + 1) * A + i, (k + 1) * A + j]); C2.append([((i + 1) * 0.008, k * 0.06), (i * 0.008, k * 0.06), (i * 0.008, (k + 1) * 0.06), ((i + 1) * 0.008, (k + 1) * 0.06)])
    part(V2, F2, C2, [1] * A + [2] * A, 'tote_lining')
    # two straps, one from each face, over the hook
    for face, sgn in ((A // 4, 1), (3 * A // 4, -1)):
        pts = []
        for side in (-1, 1):
            i = face - side * sgn * 8
            pts.append(ring[i % A] + np.array((0, sgn * 0.003, -0.030)))
        a, b = pts if pts[0][0] < pts[1][0] else pts[::-1]
        over = 0.052 if sgn > 0 else 0.040
        path = curve([a, a + (0.002, sgn * 0.004, 0.075), (TX - 0.022, over, -0.11), (TX - 0.006, over - 0.006, -0.012), (TX + 0.006, over - 0.006, -0.012), (TX + 0.022, over, -0.12), b + (-0.002, sgn * 0.004, 0.075), b], 70)
        ribbon(path, 0.028, 0.0035, (1, 0, 0), 'strap')

# ---------------- build ----------------
bpy.ops.wm.read_factory_settings(use_empty=True)
B = jacket_piece(body(), 'body', [0, 1, 2, 3])
SL = jacket_piece(sleeve(-1), 'sleeve_l', [0, 1, 2, 3, 4])
SR = jacket_piece(sleeve(1), 'sleeve_r', [0, 1, 2, 3, 4])
from mathutils.bvhtree import BVHTree
def bvh(rings):
    R_, A, _ = rings.shape
    return BVHTree.FromPolygons([Vector(p) for p in rings.reshape(-1, 3)], [(j * A + i, j * A + (i + 1) % A, (j + 1) * A + (i + 1) % A, (j + 1) * A + i) for j in range(R_ - 1) for i in range(A)])
front = bvh(B)
# placket, buttons, pocket flaps, collar, loop
z_ = np.linspace(-0.085, -0.765, 40)
ys = np.array([front_of(front, JX, z) for z in z_])
for _ in range(4): ys[1:-1] = (ys[:-2] + 2 * ys[1:-1] + ys[2:]) / 4
ribbon([(JX + 0.003 * math.sin(z * 11), y + 0.0085, z) for y, z in zip(ys, z_)], 0.038, 0.004, (1, 0, 0), 'placket')
for bz in (-0.13, -0.26, -0.39, -0.52, -0.645):
    y = float(np.interp(-bz, -z_, ys)) + 0.0105
    disc(JX + 0.003 * math.sin(bz * 11) + 0.001, y, bz, 0.0095, 0.0045, 'button')
for s_ in (-1, 1):
    cx = JX + s_ * 0.085
    patch(front, [(cx - 0.045, -0.555 - s_ * 0.004), (cx + 0.045, -0.555 + s_ * 0.004), (cx + 0.043, -0.600 + s_ * 0.004), (cx - 0.043, -0.600 - s_ * 0.004)], 0.006, 0.005, 'flap')
    # collar leaves folded down either side of the throat
    patch(front, [(JX + 0.003, -0.044), (JX + 0.050, -0.047), (JX + 0.108, -0.132), (JX + 0.012, -0.092)] if s_ > 0 else
                 [(JX - 0.052, -0.050), (JX - 0.003, -0.044), (JX - 0.016, -0.086), (JX - 0.098, -0.122)], 0.009, 0.007, 'collar', 14, 14)
ribbon(curve([(JX - 0.070, front_of(front, JX - 0.070, -0.072) + 0.004, -0.066), (JX - 0.040, front_of(front, JX - 0.040, -0.052) + 0.012, -0.040), (JX, front_of(front, JX, -0.045) + 0.010, -0.032), (JX + 0.040, front_of(front, JX + 0.040, -0.052) + 0.012, -0.040), (JX + 0.070, front_of(front, JX + 0.070, -0.072) + 0.004, -0.066)], 30), 0.028, 0.008, (0, 0, 1), 'collar')
ribbon(curve([(JX - 0.022, 0.052, -0.022), (JX - 0.010, 0.048, 0.006), (JX, 0.046, 0.012), (JX + 0.010, 0.048, 0.006), (JX + 0.022, 0.052, -0.022)], 24), 0.012, 0.004, (0, 1, 0), 'loop')
tote()
# rail and hooks
def box(a, b):
    v = [(x, y, z) for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])]
    f = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    C = []; ch = []
    for k, q in enumerate(f):
        p = np.array([v[i] for i in q]); ax = [i for i in range(3) if np.ptp(p[:, i]) > 1e-9]
        ax = sorted(ax, key=lambda i: -np.ptp(p[:, i]))
        C.append([(p[m][ax[0]] - p[:, ax[0]].min(), p[m][ax[1]] - p[:, ax[1]].min()) for m in range(4)]); ch.append(k + 1)
    V = np.array(v); f, C = outward(V, f, C)
    part(V, f, C, ch, 'wood')
box((-0.255, 0.0, -0.062), (0.255, RAIL, 0.014))
for hx in (JX, TX):
    path = curve([(hx, RAIL - 0.006, -0.030), (hx, RAIL + 0.016, -0.032), (hx, RAIL + 0.036, -0.016), (hx, RAIL + 0.040, 0.006), (hx, RAIL + 0.036, 0.022)], 16)
    ribbon(path, 0.008, 0.008, (1, 0, 0), 'iron')

# ---------------- one mesh, one atlas ----------------
def pack(boxes, S, gap=0.006):
    order = sorted(range(len(boxes)), key=lambda i: -boxes[i][1]); shelves = []; place = [None] * len(boxes); top = gap
    for i in order:
        w, h = boxes[i]
        for sh in shelves:
            if h <= sh[1] and sh[2] + w + gap <= S: place[i] = (sh[2], sh[0]); sh[2] += w + gap; break
        else:
            if top + h + gap > S or w + 2 * gap > S: return None
            shelves.append([top, h, gap + w + gap]); place[i] = (gap, top); top += h + gap
    return place
charts = {}
for pi, (V, F, C, ch, kind) in enumerate(parts):
    for f, k in enumerate(ch): charts.setdefault((pi, k), []).append(f)
keys = list(charts); boxes = []; lows = []
for pi, k in keys:
    pts = np.array([p for f in charts[(pi, k)] for p in parts[pi][2][f]]); lows.append(pts.min(0)); boxes.append(tuple(np.maximum(np.ptp(pts, axis=0), 0.002)))
lo_, hi_ = 0.8, 6.0
for _ in range(30):
    m = (lo_ + hi_) / 2
    lo_, hi_ = (lo_, m) if pack(boxes, m) else (m, hi_)
S_ = hi_; pl = pack(boxes, S_)
off = {}
for n_, (pi, k) in enumerate(keys):
    for f in charts[(pi, k)]:
        off[(pi, f)] = [((p[0] - lows[n_][0] + pl[n_][0]) / S_, (p[1] - lows[n_][1] + pl[n_][1]) / S_) for p in parts[pi][2][f]]
kinds = sorted({p[4] for p in parts})
allV = []; faces = []; uvs = []; kd = []
for pi, (V, F, C, ch, kind) in enumerate(parts):
    base = len(allV); allV.extend(V.tolist())
    for f, q in enumerate(F):
        faces.append([base + i for i in q]); uvs.append(off[(pi, f)]); kd.append(kinds.index(kind))
V_all = np.array(allV, float); V_all[:, 1] *= -1            # mirrored: the front faces -y
me = bpy.data.meshes.new('coat'); me.from_pydata(V_all.tolist(), [], [f[::-1] for f in faces]); me.update()
me.uv_layers.new(name='UVMap').data.foreach_set('uv', np.array([c for u in uvs for c in u[::-1]], np.float32).ravel())
me.polygons.foreach_set('use_smooth', np.ones(len(faces), bool))
a = me.attributes.new('kind', 'INT', 'FACE'); a.data.foreach_set('value', np.array(kd, np.int32))
me.materials.append(bpy.data.materials.new('coat'))
o = bpy.data.objects.new('coat', me); bpy.context.scene.collection.objects.link(o)
bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.triangulate(bm, faces=bm.faces); bm.to_mesh(me); bm.free(); me.update()
me.set_sharp_from_angle(angle=math.radians(55))

# ---------------- maps ----------------
nf = len(me.polygons)
UV = np.empty(nf * 6, np.float32); me.uv_layers[0].data.foreach_get('uv', UV); UV = UV.reshape(nf, 3, 2)
K = np.empty(nf, np.int32); me.attributes['kind'].data.foreach_get('value', K)
P = np.array([[me.vertices[v].co[:] for v in p.vertices] for p in me.polygons], np.float32)
CN = np.array([v.vector[:] for v in me.corner_normals], np.float32).reshape(nf, 3, 3)
fid, bar = raster(UV, RES); mask = fid >= 0; f = fid[mask]; b = bar[mask]
uv = (UV[f] * b[..., None]).sum(1); pos = (P[f] * b[..., None]).sum(1); nrm = (CN[f] * b[..., None]).sum(1); tk = K[f]; n = len(f)
atlas_m = S_ / RES; s = uv[:, 0] * S_; t = uv[:, 1] * S_
def is_(*k): return np.isin(tk, [kinds.index(q) for q in k if q in kinds])
canvas = cloth.scan('hessian_380', atlas_m); linen = cloth.scan('rough_linen', atlas_m); cord = cloth.scan('ribbed_corduroy', atlas_m)
Q = np.stack([s, t, np.zeros(n)], 1).astype(np.float32)
det = np.zeros((n, 3), np.float32); det[:, 2] = 1; alb = np.zeros((n, 3), np.float32); rough = np.full(n, 0.9, np.float32); occ = np.ones(n, np.float32)
def weave(sc, sel, contrast, scale=1.0):
    u = s[sel] / sc['w'] * scale; v = t[sel] / sc['h'] * scale
    det[sel] = sample(sc['n'], u, v)
    return np.clip(1 + (sample(sc['l'], u, v)[:, 0] - 1) * contrast, 0.65, 1.4)[:, None]
rot = np.array(((0.36, 0.48, -0.8), (-0.8, 0.6, 0.0), (0.48, 0.64, 0.6)), np.float32)
def soft_noise(cell, seed): return 0.5 * noise(pos @ rot, cell, seed) + 0.3 * noise(pos @ rot.T, cell * 0.57, seed + 10) + 0.2 * noise(pos @ rot @ rot, cell * 0.31, seed + 20)
m1 = soft_noise(0.07, 1); m2 = soft_noise(0.022, 2); m3 = soft_noise(0.24, 3)
x, y_out, z = pos[:, 0] - JX, -pos[:, 1], pos[:, 2]
jac = is_('body', 'sleeve_l', 'sleeve_r', 'placket', 'flap', 'loop', 'body_lining', 'sleeve_l_lining', 'sleeve_r_lining')
base = np.array([0.092, 0.080, 0.042], np.float32)
alb[jac] = base * weave(canvas, jac, 0.45)
rub = np.clip(sm(m1, 0.60, 0.85) * 0.6 + (is_('placket', 'flap') * sm(m2, 0.45, 0.85) * 0.5) + (is_('sleeve_l', 'sleeve_r') & (z < -0.62)) * 0.5 + (is_('body') & (z < -0.74)) * m2, 0, 1) * jac
alb += (np.array([0.19, 0.165, 0.095], np.float32) - alb) * (rub * 0.5)[:, None]
alb[jac] *= (0.84 + 0.32 * m3[jac])[:, None]
rough[jac] = 0.5 + 0.3 * rub[jac] + (m2[jac] - 0.5) * 0.16
lining = is_('body_lining', 'sleeve_l_lining', 'sleeve_r_lining')
alb[lining] *= 0.55; rough[lining] = 0.85
# stitched lines
front_face = is_('body') & (y_out > 0.04)
seams = (is_('body') & (np.abs(z + 0.655 - 0.0) < 0.0012)) | (front_face & (np.abs(np.abs(x) - 0.030) < 0.0012) & (z < -0.11)) \
    | (is_('sleeve_l', 'sleeve_r') & ((np.abs(z + 0.625) < 0.0012) | (np.abs(z + 0.638) < 0.0012)))
alb[seams] = alb[seams] * 0.5 + np.array([0.13, 0.11, 0.065], np.float32) * 0.5
col = is_('collar')
alb[col] = np.array([0.072, 0.040, 0.021], np.float32) * weave(cord, col, 0.9); rough[col] = 0.88
bt = is_('button'); alb[bt] = np.array([0.05, 0.033, 0.02], np.float32) * (0.8 + 0.5 * m2[bt])[:, None]; rough[bt] = 0.35; det[bt] = (0, 0, 1)
tt = is_('tote', 'strap', 'tote_lining')
alb[tt] = np.array([0.46, 0.39, 0.27], np.float32) * weave(linen, tt, 1.0, 0.75)
grime = np.clip(sm(-0.54 - z, 0, 0.12) * (0.4 + m1) + is_('strap') * (0.25 + 0.6 * m2) + sm(m3, 0.6, 0.8) * 0.3, 0, 1) * tt
alb *= (1 - grime[:, None] * np.array([0.28, 0.34, 0.43], np.float32))
alb[is_('tote_lining')] *= 0.7
w = is_('wood')
g, dn = cloth.wood(s[w], t[w])                       # the rail's charts run along x
alb[w] = np.array([0.12, 0.070, 0.038], np.float32) * np.clip(1 + (g - 1) * 0.85, 0.5, 1.6)[:, None]
det[w] = np.stack([dn[:, 1], dn[:, 0], dn[:, 2]], 1); rough[w] = 0.6
ir = is_('iron'); alb[ir] = np.array([0.045, 0.040, 0.036], np.float32) * (0.8 + 0.6 * m2[ir])[:, None]; rough[ir] = 0.45; det[ir] = (0, 0, 1)
th_ = np.arctan2(x, 0.09 - z)
fold = (np.sin(th_ * 17 + 0.9) * 0.75 + np.sin(th_ * 39 + 2.1 + z * 4) * 0.25) * sm(-z, 0.04, 0.22) * (is_('body') & (y_out > 0.04))
occ *= 1 - 0.38 * np.clip(-fold, 0, 1)
alb += (np.array([0.17, 0.148, 0.088], np.float32) - alb) * (np.clip(fold - 0.45, 0, 1) * (0.3 + 0.9 * m2))[:, None]
occ *= np.where(jac | tt, 1 - 0.25 * sm(-y_out, -0.055, -0.025), 1.0)
occ *= np.where(lining | is_('tote_lining'), 0.6, 1.0)
det /= np.linalg.norm(det, axis=1, keepdims=True)
orm = np.stack([np.clip(occ, 0, 1), np.clip(rough, 0.05, 0.97), np.zeros(n)], 1).astype(np.float32)
cloth.write_maps('coat', mask, alb, det, orm, RES)
bpy.ops.wm.save_as_mainfile(filepath=BL + '/coat.blend', compress=True)
co = np.array([v.co[:] for v in me.vertices]); print('coat size', np.round(np.ptp(co, axis=0), 3), 'min', np.round(co.min(0), 3), 'max', np.round(co.max(0), 3), 'tris', len(me.polygons), 'mm per texel', atlas_m * 1000)

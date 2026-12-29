"""laundry_line: two leaning galvanised T posts, three cords that sag under what hangs on them, spring pegs, and five
different washed things settled by Blender's cloth solver in a light breeze.
Frame: x right, y back (front -y), z up. Origin: floor midway between the post feet.
Sizes: cord 1/4 in; post 2 in NPS (OD 60.3 mm), crossbar 1-1/2 in NPS (OD 48.3 mm, ASME B36.10), crossbar 32 in; peg
3-1/4 in; bath towel 27 x 52 in; standard pillowcase 20 x 30 in; kitchen towel 16 x 28 in (retail listing); adult M
T-shirt 20 in flat width, 29 in long, sleeve 17 in from centre back (Gildan 5000 size chart); men's crew sock about
9 cm flat width, 26 cm foot (chosen)."""
import bpy, os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
IN = 0.0254
rng = np.random.default_rng(7)
CORD_R = 0.125 * IN
POST_R, BAR_R = 0.0603 / 2, 0.0483 / 2
BAR_Z, BAR_HALF, TOP = 1.90, 16 * IN + 0.005, 1.945
PEG = 3.25 * IN
HALF = 1.5
LEAN = [(1.3, 0.6), (-1.9, -0.45)]
ROLL = [0.9, -1.4]
CORD_Y = [-0.355, 0.012, 0.362]
RES = 2048

def lean(k):
    a, b = map(math.radians, LEAN[k])
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return Rx @ Ry
R = [lean(0), lean(1)]
BASE = [np.array((-HALF, 0, 0.0)), np.array((HALF, 0, 0.0))]
def bar_point(k, y):
    r = math.radians(ROLL[k])
    return BASE[k] + R[k] @ np.array((0, y * math.cos(r), BAR_Z + y * math.sin(r)))
ENDS = [[bar_point(k, y) - (0, 0, BAR_R + CORD_R) for k in (0, 1)] for y in CORD_Y]
# what hangs where: name, cord, centre x, wet weight kg
HANG = [('towel', 0, -0.82, 1.15), ('shirt', 0, 0.20, 0.34), ('socks', 0, 0.98, 0.16), ('pillow', 2, -0.40, 0.30), ('tea', 2, 0.66, 0.16)]
TENSION = 120.0      # N, a hand-tightened line

def cord_at(k, x):
    a, b = ENDS[k]; L = b[0] - a[0]; s = min(max(x - a[0], 0), L); u = s / L
    p = a + (b - a) * u
    drop = 0.025 * 4 * u * (1 - u) + 0.3 * s * (L - s) / 2 / TENSION          # slack and the cord's own weight
    for _, c, x0, kg in HANG:
        if c != k: continue
        q = x0 - a[0]; P = kg * 9.81
        drop += (P * (L - q) * s / L if s <= q else P * q * (L - s) / L) / TENSION
    p[2] -= drop
    return p

# ---------------- hardware, built as sheets with real lengths ----------------
hard = Cloth()
def tube(path, radii, sides, chart, kind, cap=False):
    path = [np.array(p, float) for p in path]; n = len(path)
    radii = np.broadcast_to(radii, (n,))
    arc = np.r_[0, np.cumsum([np.linalg.norm(path[i + 1] - path[i]) for i in range(n - 1)])]
    ref = np.array((0.0, 1.0, 0.0))
    rings = []
    for i in range(n):
        t = path[min(i + 1, n - 1)] - path[max(i - 1, 0)]; t /= np.linalg.norm(t)
        r0 = ref if abs(t @ ref) < 0.9 else np.array((1.0, 0, 0))
        a = np.cross(t, r0); a /= np.linalg.norm(a); b = np.cross(t, a)
        rings.append([path[i] + radii[i] * (a * math.cos(2 * math.pi * k / sides) + b * math.sin(2 * math.pi * k / sides)) for k in range(sides)])
    rmax = max(radii)
    V = [p for ring in rings for p in ring]; T = []; Rr = []
    for i in range(n - 1):
        for k in range(sides):
            q = [(i, k), (i, k + 1), (i + 1, k + 1), (i + 1, k)]
            ids = [a * sides + (b % sides) for a, b in q]
            uv = [(arc[a], 2 * math.pi * rmax * b / sides) for a, b in q]
            for tri in ((0, 1, 2), (0, 2, 3)):
                T.append([ids[j] for j in tri]); Rr.append([uv[j] for j in tri])
    if cap:
        for end, i in ((0, 0), (1, n - 1)):
            m = len(V); V.append(path[i])
            for k in range(sides):
                ids = [i * sides + k, i * sides + (k + 1) % sides]
                if end: ids = ids[::-1]
                ang = [2 * math.pi * k / sides, 2 * math.pi * (k + 1) / sides]
                if end: ang = ang[::-1]
                off = arc[-1] + rmax * 1.5 + end * rmax * 2.6
                T.append([ids[1], ids[0], m]); Rr.append([(off + radii[i] * math.cos(ang[1]), radii[i] * math.sin(ang[1])), (off + radii[i] * math.cos(ang[0]), radii[i] * math.sin(ang[0])), (off, 0)])
    # wind outward
    V = np.array(V)
    ctr = V[T[0]].mean(0) - (path[0] + path[1]) / 2
    nn = np.cross(V[T[0][1]] - V[T[0][0]], V[T[0][2]] - V[T[0][0]])
    if nn @ ctr < 0:
        for j in range((n - 1) * sides * 2): T[j] = T[j][::-1]; Rr[j] = Rr[j][::-1]
    if cap:
        for j in range((n - 1) * sides * 2, len(T)):
            i = 0 if j < (n - 1) * sides * 2 + sides else n - 1
            out = path[i] - path[1 if i == 0 else n - 2]
            nn = np.cross(V[T[j][1]] - V[T[j][0]], V[T[j][2]] - V[T[j][0]])
            if nn @ out < 0: T[j] = T[j][::-1]; Rr[j] = Rr[j][::-1]
    add(hard, V, T, Rr, chart, kind)

K_POST, K_ROPE, K_PEG, K_IRON, K_PEG2 = 10, 11, 12, 13, 14
for k in range(2):
    prof = [(0.001, POST_R), (0.45, POST_R), (BAR_Z - 0.062, POST_R), (BAR_Z - 0.058, POST_R + 0.0055), (BAR_Z + 0.034, POST_R + 0.0055),
            (BAR_Z + 0.038, POST_R), (TOP - 0.018, POST_R + 0.003), (TOP + 0.002, POST_R * 0.55)]
    tube([BASE[k] + R[k] @ (0, 0, z) for z, _ in prof], [r for _, r in prof], 10, 20 + k, K_POST, cap=True)
    tube([bar_point(k, -BAR_HALF), bar_point(k, BAR_HALF)], BAR_R, 8, 22 + k, K_POST, cap=True)
for c in range(3):
    a, b = ENDS[c]
    xs = list(np.linspace(a[0], b[0], 17))
    xs = sorted(set(xs + [x0 for _, cc, x0, _ in HANG if cc == c]))
    tube([cord_at(c, x) for x in xs], CORD_R, 3, 24 + c, K_ROPE)
    for k in (0, 1):       # the knot and its loose tail
        e = ENDS[c][k]; s = -1 if k == 0 else 1
        tube([e + (0, 0, 0.012), e + (s * 0.006, 0.004, -0.004), e + (s * 0.01, 0.006, -0.05 - 0.03 * ((c + k) % 3))], [0.007, 0.005, CORD_R], 4, 27 + c * 2 + k, K_ROPE)

npeg = [0]
def peg(x, c, grip=0.0035, swing=None, tilt=None, kind=K_PEG, at=None):
    """a spring clothes peg astride cord c: two tapered legs crossing, the coil between."""
    at = cord_at(c, x) if at is None else np.array(at, float)
    swing = rng.uniform(-9, 9) if swing is None else swing
    tilt = rng.uniform(-12, 12) if tilt is None else tilt
    a, b = math.radians(swing), math.radians(tilt)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    M = Rx @ Ry
    i = npeg[0]; npeg[0] += 1
    for side in (-1, 1):
        # (y out from the cord, z): jaws below, grip at the cloth, handle above
        line = [(0.0030 + grip, -0.040), (grip * 0.8 + 0.0028, -0.006), (0.0040 + grip, 0.006), (0.0095 + grip, 0.042)]
        rings = []
        for y, z in line:
            w, t = 0.0050, 0.0034 if z > -0.03 else 0.0024
            rings.append([at + M @ np.array((dx * w, side * (y + dy * t), z)) for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        V = [p for r in rings for p in r]; T = []; Rr = []
        L = [0, 0.034, 0.047, 0.083]
        around = [0, 0.010, 0.017, 0.027, 0.034]
        for j in range(3):
            for q in range(4):
                quad = [(j, q), (j, q + 1), (j + 1, q + 1), (j + 1, q)]
                ids = [jj * 4 + qq % 4 for jj, qq in quad]
                uv = [(L[jj], around[qq]) for jj, qq in quad]
                for tri in ((0, 1, 2), (0, 2, 3)):
                    T.append([ids[n] for n in tri]); Rr.append([uv[n] for n in tri])
        for j, order in ((0, (0, 3, 2, 1)), (3, (0, 1, 2, 3))):
            ids = [j * 4 + q for q in order]
            uv = [(0.09 + 0.01 * (q in (1, 2)) + 0.012 * (j > 0), 0.007 * (q in (2, 3))) for q in order]
            for tri in ((0, 1, 2), (0, 2, 3)):
                T.append([ids[n] for n in tri]); Rr.append([uv[n] for n in tri])
        V = np.array(V)
        mid = V.mean(0)
        if sum((V[t[0]] - mid) @ np.cross(V[t[1]] - mid, V[t[2]] - mid) for t in T) < 0:
            T = [t[::-1] for t in T]; Rr = [r[::-1] for r in Rr]
        add(hard, V, T, Rr, 100 + i * 2 + (side > 0), kind)
    tube([at + M @ np.array((-0.0075, 0, 0.0005)), at + M @ np.array((0.0075, 0, 0.0005))], 0.0052 + grip * 0.5, 5, 300 + i, K_IRON)

# ---------------- the washing ----------------
def rect(w, l): return [(-w / 2, -l), (w / 2, -l), (w / 2, 0), (-w / 2, 0)]

def flat3(P):      # pattern (u, w) as a flat sheet facing -y
    return np.stack([P[:, 0], np.zeros(len(P)), P[:, 1]], 1)

def wave(u, v, amp, f, ph): return amp * np.sin(u * f + ph + 2.0 * v)

cloth = Cloth()
pegs = []      # (x, cord, grip, position)

def hang_top(name, poly, c, xc, *, h, pin_u, squeeze, droop, lean_deg, mass_m2, bend, tension, target, chart, kind, hem_from, ripple=0.022, frames=100, smooth=3, after=None):
    """pegged along its top edge at the pattern u's in pin_u."""
    P, F = cut(poly, h)
    u, w = P[:, 0], P[:, 1]; v = -w
    top = np.array([cord_at(c, xc + a * squeeze)[2] for a in u])
    y0 = CORD_Y[c]
    X = np.stack([xc + u * squeeze, np.zeros(len(u)) + y0, top + w + 0.006], 1)
    # the slack between the pegs: the top edge hangs below the cord there
    pu = np.array(sorted(pin_u))
    for a, b in zip(pu[:-1], pu[1:]):
        m = (u > a) & (u < b)
        X[m, 2] -= droop * np.sin(math.pi * (u[m] - a) / (b - a)) * np.clip(1 - v[m] / 0.35, 0, 1) * min(1, (b - a) / 0.3)
    X[:, 1] += (wave(u, v * 0.4, ripple, 29, 1.3 + chart) + wave(u, v * 0.7, ripple * 0.3, 47, chart * 2.1)) * np.clip(v / 0.05, 0, 1) - 0.002
    pins = []
    for a in pin_u:
        cand = np.nonzero(v < 0.04 + 0.02)[0]
        d = np.abs(u[cand] - a)
        topw = np.array([w[(np.abs(u - u[i]) < h * 0.8)].max() for i in cand])
        m = cand[(d < 0.014) & (w[cand] > topw - 0.022)]
        pins += list(m)
        top_i = m[np.argmax(w[m])]
        X[m, 1] = y0 - 0.0045
        X[m, 2] = cord_at(c, X[top_i, 0])[2] + 0.010 + (w[m] - w[top_i])
        pegs.append((X[top_i, 0], c))
    o = mesh_object(name, X, F, P)
    hem = np.nonzero(v > hem_from)[0]
    g = (0, -9.81 * math.tan(math.radians(lean_deg)), -9.81)
    area = sum(abs((P[f[1]][0] - P[f[0]][0]) * (P[f[2]][1] - P[f[0]][1]) - (P[f[1]][1] - P[f[0]][1]) * (P[f[2]][0] - P[f[0]][0])) / 2 for f in F)
    x = simulate(o, flat3(P), pins, frames=frames, gravity=g, mass=mass_m2 * area / len(P), bend=bend, tension=tension, hem=hem)
    bpy.data.objects.remove(o)
    x = relax(x, F, smooth)
    if after is not None: x = after(x, P)
    V, T, Rr = reduce(name, x, F, P, target)
    add(cloth, V, T, Rr, chart, kind)
    return x, P, F

def towel(c, xc, chart, kind):
    """thrown over the cord and pegged: 0.74 m in front, 0.58 m behind."""
    W_, Lf, Lb = 27 * IN, 0.74, 52 * IN - 0.74
    P, F = cut(rect(W_, Lf + Lb), 0.019)
    u = P[:, 0]; a = -P[:, 1] - Lf          # a < 0 front panel, > 0 back panel, 0 on the cord
    x = xc + u * 0.985
    zc = np.array([cord_at(c, q)[2] for q in x])
    y0 = CORD_Y[c]
    side = np.clip(a / 0.02, -1, 1)
    X = np.stack([x, y0 + side * 0.013, zc - np.abs(a) + 0.007 * (np.abs(a) < 0.02)], 1)
    fall = np.clip((np.abs(a) - 0.02) / 0.15, 0, 1)
    X[:, 1] += fall * side * (0.012 + wave(u, np.abs(a) * 0.3, 0.014, 21, 0.7))
    # one front corner was flung a little over itself
    pins = np.nonzero(np.abs(a) < 0.017)[0]
    X[pins, 1] += 0.003 * np.sin(u[pins] * 26)
    o = mesh_object('towel', X, F, P)
    hem = np.nonzero((np.abs(a - Lb) < 0.05) | (np.abs(a + Lf) < 0.05) | (np.abs(np.abs(u) - W_ / 2) < 0.018))[0]
    g = (0, -9.81 * math.tan(math.radians(1.5)), -9.81)
    y = simulate(o, flat3(P), pins, frames=140, gravity=g, mass=0.75 / len(P), bend=0.6, tension=30, hem=hem, hem_bend=3, dist=0.006, air=2.5)
    y = relax(y, F, 5)
    # the breeze sets how far the free end stands out: to the item's footprint (front face 0.448 m off the line of posts)
    drop = np.maximum(np.array([cord_at(c, q)[2] for q in y[:, 0]]) - y[:, 2], 0)
    low, high = -0.6, 0.6
    for _ in range(40):
        k = (low + high) / 2
        if (y[:, 1] - k * drop).min() < -0.445: high = k
        else: low = k
    y[:, 1] -= low * drop
    print('towel lean added', round(low, 3))
    bpy.data.objects.remove(o)
    V, T, Rr = reduce('towel', y, F, P, 1280)
    add(cloth, V, T, Rr, chart, kind)
    for du in (-0.27, 0.05, 0.29):
        q = xc + du * 0.93
        peg(q, c, grip=0.010, at=cord_at(c, q) + (0, 0, 0.004), kind=K_PEG2 if du == 0.05 else K_PEG)

K_TOWEL, K_SHIRT, K_SOCK, K_PILLOW, K_TEA = 0, 1, 2, 3, 4
XC = {n: (c, x) for n, c, x, _ in HANG}

towel(0, XC['towel'][1], 0, K_TOWEL)

# T-shirt, pegged by the shoulders: body 20 x 29 in, short sleeves
hw, ln = 10 * IN, 29 * IN
right = [(hw, -ln), (hw - 0.004, -0.40), (hw, -0.235), (hw + 0.148, -0.265), (hw + 0.185, -0.130), (hw, -0.040), (0.085, -0.004)]
neck = [(0.062, -0.045), (0.032, -0.068), (0.0, -0.075), (-0.032, -0.068), (-0.062, -0.045)]
shirt = [(-hw, -ln)] + right + neck + [(-a, b) for a, b in right[::-1][:-1]]
hang_top('shirt', shirt, 0, XC['shirt'][1], h=0.018, pin_u=(-0.205, 0.195), squeeze=0.90, droop=0.045, lean_deg=6.0,
         mass_m2=0.32, bend=0.7, tension=18, target=940, chart=1, kind=K_SHIRT, hem_from=ln - 0.03)
for x, c in pegs[-2:]: peg(x, c)
# socks, pegged by the cuff: two separate ones
sock = [(-0.047, 0.0), (-0.044, -0.13), (-0.040, -0.245), (-0.046, -0.285), (-0.030, -0.318), (0.005, -0.325), (0.060, -0.312), (0.135, -0.300), (0.168, -0.280),
        (0.172, -0.250), (0.150, -0.228), (0.090, -0.226), (0.050, -0.205), (0.043, -0.12), (0.047, 0.0)]
sock = sock[::-1]
for i, (dx, mirror) in enumerate(((-0.11, 1), (0.13, 1))):
    poly = [(a * mirror, b) for a, b in sock]
    if mirror < 0: poly = poly[::-1]
    def hang_sock(x, P, turn=(26, -24)[i], mirror=mirror):
        m = P[:, 1] < -0.21
        ankle = np.array((XC['socks'][1] + dx, 0, x[m, 2].max() - 0.015))
        w = np.clip((-0.21 - P[:, 1]) / 0.05 + (P[:, 0] * mirror - 0.02) / 0.08, 0, 1)
        ang = -mirror * math.radians(15) * w
        rx, rz = x[:, 0] - x[m, 0].mean() + P[m, 0].mean(), x[:, 2] - ankle[2]
        cx = x[:, 0] - rx
        nx = cx + rx * np.cos(ang) - rz * np.sin(ang) * (w > 0); nz = ankle[2] + rx * np.sin(ang) + rz * np.cos(ang)
        x = np.stack([np.where(w > 0, nx, x[:, 0]), x[:, 1], np.where(w > 0, nz, x[:, 2])], 1)
        top = x[:, 2].max(); axis = x[P[:, 1] > -0.02, 0].mean()
        a = math.radians(turn) * np.clip((top - x[:, 2]) / 0.2, 0, 1)
        qx, qy = x[:, 0] - axis, x[:, 1] - CORD_Y[0]
        x[:, 0] = axis + qx * np.cos(a) - qy * np.sin(a); x[:, 1] = CORD_Y[0] + qx * np.sin(a) + qy * np.cos(a)
        return x
    x, P, F = hang_top(f'sock{i}', poly, 0, XC['socks'][1] + dx, h=0.014, pin_u=(-0.022 * mirror,), squeeze=1.0, droop=0.0, lean_deg=8 + 4 * i,
                       mass_m2=0.55, bend=0.5, tension=14, target=110, chart=2 + i, kind=K_SOCK, hem_from=0.29, ripple=0.006 + 0.006 * i, frames=80, smooth=2, after=hang_sock)
    V, T, Rr = reduce(f'sockb{i}', x + (0, 0.007, 0), F, P, 90)
    add(cloth, V, [t[::-1] for t in T], [[(a + 0.45, b) for a, b in r[::-1]] for r in Rr], 40 + i, K_SOCK)
    for x_, c in pegs[-1:]: peg(x_, c, kind=K_PEG if i else K_PEG2)
# pillowcase, pegged at two corners of its open end
pw, pl = 20 * IN, 30 * IN
hang_top('pillow', rect(pw, pl), 2, XC['pillow'][1], h=0.019, pin_u=(-pw / 2 + 0.012, pw / 2 - 0.012), squeeze=0.85, droop=0.070,
         lean_deg=8.0, mass_m2=0.36, bend=0.9, tension=16, target=640, chart=5, kind=K_PILLOW, hem_from=pl - 0.035)
for x, c in pegs[-2:]: peg(x, c)
tw, tl = 16 * IN, 28 * IN
hang_top('tea', rect(tw, tl), 2, XC['tea'][1], h=0.017, pin_u=(-tw / 2 + 0.012, tw / 2 - 0.012), squeeze=0.83, droop=0.070,
         lean_deg=11.0, mass_m2=0.30, bend=0.7, tension=16, target=520, chart=6, kind=K_TEA, hem_from=tl - 0.03)
for x, c in pegs[-2:]: peg(x, c)
# pegs left out on the lines
peg(-0.15, 1, grip=0.0, swing=21, tilt=38); peg(0.02, 1, grip=0.0, swing=-8, tilt=-25, kind=K_PEG2); peg(0.98, 2, grip=0.0, swing=14, tilt=50)

# ---------------- one mesh, one atlas ----------------
n_cloth = len(cloth.T)
base = len(cloth.X)
for t, r, ch, k in zip(hard.T, hard.R, hard.chart, hard.kind):
    cloth.T.append([base + i for i in t]); cloth.R.append(r); cloth.chart.append(ch); cloth.kind.append(k); cloth.stiff.append(1.0)
cloth.X += hard.X
o, info = to_object(cloth, 'laundry')
rim(o, 0.0055, kinds=(K_TOWEL,))
rim(o, 0.0035, kinds=(K_SHIRT, K_PILLOW, K_TEA))
me = o.data; me.update()
me.set_sharp_from_angle(angle=math.radians(62))
print('tris cloth', n_cloth, 'hard', len(hard.T), 'all', len(me.polygons))
ao = vertex_ao(o, rays=32, reach=0.08)
d = texels(o, info, RES, ao)
s, t, pos, kind, chart = d['s'], d['t'], d['pos'], d['kind'], d['chart']
n = len(s); v = -t

terry = scan_at(CC0, 'knitted_fleece', 0.2664)
linen = dict(scan_at(f'{ROOT}/pieces/fabrics', 'rough_linen', 0.2707, res_tag='4k'))
wood = scan_at(f'{ROOT}/hard/surfaces', 'fine_grained_wood', 0.60, col='col')
alb = np.zeros((n, 3), np.float32); nrm = np.zeros((n, 3), np.float32); nrm[:, 2] = 1
rough = np.full(n, 0.9, np.float32); metal = np.zeros(n, np.float32)
def weave(m, sc, strength, mod, k=1.0):
    nn = sample(sc['nor'], s[m] * k / sc['w'], t[m] * k / sc['w']).astype(np.float32); nn[:, :2] *= strength
    nrm[m] = nn
    alb[m] *= np.clip(1 + (sample(sc['lum'], s[m] * k / sc['w'], t[m] * k / sc['w']) - 1) * mod, 0.75, 1.25)[:, None]
def put(m, col, amount):
    alb[m] += (col - alb[m]) * np.clip(amount, 0, 1)[:, None]
def band(a, lo, hi): return ((a > lo) & (a < hi)).astype(np.float32)
def noise(m, cell, seed): return noise3(pos[m], cell, seed)

m = kind == K_TOWEL
if m.any():
    alb[m] = c8(186, 104, 82); weave(m, terry, 1.3, 0.55)
    W_, L_ = 27 * IN, 52 * IN
    for end in (0.0, L_):
        d_ = np.abs(v[m] - end)
        border = band(d_, 0.085, 0.135)
        put(m, c8(206, 150, 128), border * 0.8)
        put(m, c8(150, 80, 66), (band(d_, 0.095, 0.101) + band(d_, 0.119, 0.125)) * 0.8)
        nn = nrm[m]; nn[border > 0, :2] *= 0.3; nrm[m] = nn
        put(m, c8(204, 134, 112), band(d_, -0.01, 0.014) * 0.6)
    put(m, c8(214, 150, 128), sm(noise(m, 0.21, 31), 0.45, 0.8) * 0.45)
    put(m, c8(226, 186, 168), sm(noise(m, 0.004, 35), 0.6, 0.85) * 0.30)
    put(m, c8(142, 74, 62), sm(noise(m, 0.004, 37), 0.6, 0.85) * 0.30)
m = kind == K_SHIRT
if m.any():
    alb[m] = c8(228, 226, 219); weave(m, linen, 0.18, 0.05, 2.4)
    nn = nrm[m]; nn[:, 0] += 0.09 * np.cos(2 * math.pi * s[m] / 0.0028); nrm[m] = nn
    nk = np.hypot(s[m] / 1.0, np.clip(v[m], 0, None) * 0.95)
    collar = ((np.abs(s[m]) < 0.092) & (v[m] < 0.098)).astype(np.float32) * band(nk, 0.0, 0.100)
    put(m, c8(208, 206, 200), collar)
    nn = nrm[m]; nn[collar > 0, 0] += 0.5 * np.cos(2 * math.pi * s[m][collar > 0] / 0.0065); nrm[m] = nn
    hw_, ln_ = 10 * IN, 29 * IN
    seam = band(v[m], ln_ - 0.026, ln_ - 0.023) + band(v[m], ln_ - 0.019, ln_ - 0.0165) \
         + band(np.abs(s[m]), hw_ - 0.004, hw_ - 0.001) * (v[m] < 0.24) + band(np.abs(s[m]), hw_ + 0.135, hw_ + 0.139) \
         + band(nk, 0.100, 0.103) * (v[m] < 0.11)
    put(m, c8(150, 146, 136), seam * 0.75)
    nn = nrm[m]; nn[seam > 0, 1] += 0.5; nrm[m] = nn
    put(m, c8(212, 204, 182), sm(noise(m, 0.11, 41), 0.5, 0.85) * 0.55)
m = kind == K_PILLOW
if m.any():
    alb[m] = c8(150, 176, 196); weave(m, linen, 0.55, 0.22)
    pl_ = 30 * IN
    hemb = band(v[m], -0.01, 0.092)
    put(m, c8(172, 194, 210), hemb * 0.8)
    st = band(v[m], 0.088, 0.0915) + band(v[m], 0.012, 0.0145) + band(v[m], pl_ - 0.016, pl_ - 0.013)
    put(m, c8(100, 122, 144), st * 0.8)
    nn = nrm[m]; nn[st > 0, 1] += 0.55; nrm[m] = nn
    # a tiny printed flower, washed nearly away
    gx = (s[m] / 0.062) % 1 - 0.5; gy = (t[m] / 0.062 + 0.5 * (np.floor(s[m] / 0.062) % 2)) % 1 - 0.5
    rr = np.hypot(gx, gy) * 0.062; ang = np.arctan2(gy, gx)
    flower = (rr < 0.0085 * (0.72 + 0.28 * np.cos(5 * ang))).astype(np.float32) * (1 - hemb)
    put(m, c8(232, 232, 228), flower * 0.55); put(m, c8(196, 170, 96), band(rr, -1, 0.0025) * (1 - hemb) * 0.6)
    put(m, c8(182, 198, 208), sm(noise(m, 0.2, 43), 0.45, 0.8) * 0.4)
m = kind == K_TEA
if m.any():
    alb[m] = c8(222, 214, 196); weave(m, linen, 0.9, 0.30)
    tw_, tl_ = 16 * IN, 28 * IN
    def stripes(a):
        q = (a / 0.076) % 1
        return band(q, 0.0, 0.20) + 0.9 * band(q, 0.30, 0.335)
    sx = stripes(s[m] + 0.03); sy = stripes(t[m] + 0.01)
    put(m, c8(170, 52, 46), np.clip(sx * 0.55 + sy * 0.55, 0, 0.95))
    st = band(np.abs(s[m]), tw_ / 2 - 0.012, tw_ / 2 - 0.0095) + band(v[m], 0.012, 0.0145) + band(v[m], tl_ - 0.0145, tl_ - 0.012)
    put(m, c8(160, 140, 124), st * 0.7)
    put(m, c8(196, 180, 150), sm(noise(m, 0.09, 47), 0.55, 0.85) * 0.45)
    put(m, c8(140, 112, 82), sm(noise(m, 0.035, 49), 0.72, 0.86) * 0.35)
m = kind == K_SOCK
if m.any():
    alb[m] = c8(92, 96, 104); weave(m, terry, 0.6, 0.35, 1.6)
    su = np.where(s[m] > 0.24, s[m] - 0.45, s[m])
    cuff = band(v[m], -0.01, 0.05)
    nn = nrm[m]; nn[:, 0] += (0.25 + 0.4 * cuff) * np.cos(2 * math.pi * su / 0.0052); nrm[m] = nn
    toe = ((np.abs(su) > 0.128) & (v[m] > 0.2)).astype(np.float32)
    heel = ((v[m] > 0.272) & (np.abs(su) < 0.045)).astype(np.float32)
    put(m, c8(198, 190, 174), np.clip(toe + heel, 0, 1) * 0.9)
    put(m, c8(188, 182, 170), band(v[m], 0.014, 0.022) + band(v[m], 0.029, 0.034))
    put(m, c8(140, 142, 146), sm(noise(m, 0.004, 53), 0.6, 0.85) * 0.5)
# everything washed: creases dried in, a damp darker foot, hem stitching
for k, length in ((K_SHIRT, 29 * IN), (K_PILLOW, 30 * IN), (K_TEA, 28 * IN), (K_TOWEL, None), (K_SOCK, 0.325)):
    m = kind == k
    if not m.any(): continue
    amp = 0.0 if k == K_TOWEL else 0.16
    r = np.random.default_rng(61 + k)
    su, sv = s[m], v[m]; gx = np.zeros(m.sum()); gy = np.zeros(m.sum())
    span = 0.5 if length is None else length
    for i in range(46):
        cx, cv = r.uniform(su.min(), su.max()), r.uniform(0, max(sv.max(), 0.1))
        ang = r.normal(1.45 if i % 3 else 0.5, 0.3); c_, sn = math.cos(ang), math.sin(ang)
        dx, dv = su - cx, sv - cv
        along, across = dx * c_ + dv * sn, -dx * sn + dv * c_
        wide, high = r.uniform(0.006, 0.014), r.uniform(0.6, 1.0) * (1 if i % 2 else -1)
        g = np.exp(-(across / wide) ** 2 - (along / r.uniform(0.05, 0.12)) ** 2)
        d_ac = -2 * across / wide * g * high
        gx += d_ac * -sn; gy += d_ac * c_
    nn = nrm[m]; nn[:, 0] -= amp * gx; nn[:, 1] += amp * gy; nrm[m] = nn
    z = pos[m, 2]
    low = sm(z, np.percentile(z, 1) + 0.13, np.percentile(z, 1) + 0.02) + 0 * z
    damp = 1 - sm(z, np.percentile(z, 2) + 0.05, np.percentile(z, 2) + 0.20 + 0.1 * noise(m, 0.08, 71))
    alb[m] *= (1 - 0.13 * damp)[:, None]; rough[m] -= 0.10 * damp

m = kind == K_POST
if m.any():
    z = pos[m, 2]
    alb[m] = c8(128, 130, 127); rough[m] = 0.52; metal[m] = 0.7
    bloom = sm(noise(m, 0.05, 3), 0.45, 0.75) * 0.5; put(m, c8(170, 172, 168), bloom); metal[m] -= 0.4 * bloom
    grime = sm(noise(m, 0.11, 21), 0.5, 0.72) * 0.55; put(m, c8(92, 92, 88), grime)
    low = (1 - sm(z + (noise(m, 0.07, 7) - 0.5) * 0.3, 0.03, 0.55)) * 0.85
    joint = np.exp(-((z - BAR_Z + 0.075) / 0.045) ** 2) * sm(noise(m, 0.012, 11), 0.4, 0.66) * 0.8
    rust = np.clip(low + joint + sm(noise(m, 0.022, 5), 0.67, 0.77) * 0.7, 0, 1)
    put(m, c8(112, 72, 46), rust); metal[m] *= 1 - rust; rough[m] += 0.3 * rust
m = kind == K_ROPE
if m.any():
    alb[m] = c8(196, 190, 174)
    tw_ = np.sin(2 * math.pi * (s[m] / 0.012 + t[m] / 0.0067))
    put(m, c8(130, 122, 104), (tw_ > 0.4) * 0.6); put(m, c8(128, 120, 98), sm(noise(m, 0.12, 13), 0.4, 0.75) * 0.5)
    nn = nrm[m]; nn[:, 1] += 0.5 * tw_; nrm[m] = nn
for k, col in ((K_PEG, c8(188, 152, 106)), (K_PEG2, c8(74, 120, 150))):
    m = kind == k
    if not m.any(): continue
    alb[m] = col
    if k == K_PEG:
        weave(m, wood, 0.8, 0.9)
        per = ((chart[m] // 2) * 37 % 11) / 11
        put(m, c8(132, 116, 96), per * 0.75)
    else:
        rough[m] = 0.55
    put(m, c8(96, 86, 72), sm(noise(m, 0.01, 15), 0.5, 0.8) * 0.45)
m = kind == K_IRON
if m.any():
    alb[m] = c8(118, 100, 88); rough[m] = 0.5; metal[m] = 0.6
    r_ = sm(noise(m, 0.006, 55), 0.45, 0.7); put(m, c8(120, 74, 48), r_); metal[m] *= 1 - r_
    nn = nrm[m]; nn[:, 0] += 0.8 * np.cos(2 * math.pi * s[m] / 0.0022); nrm[m] = nn

ao_ = d['ao']; occ = np.clip(0.60 + 0.50 * ao_, 0, 1)
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
maps = write_orm_maps('laundry', d, RES, alb, nrm, rough, occ, np.clip(metal, 0, 1))
for k_ in np.unique([p.value for p in me.attributes['kind'].data]):
    q = np.array([me.vertices[i].co[:] for p in me.polygons if me.attributes['kind'].data[p.index].value == k_ for i in p.vertices]); print('kind', k_, 'y', round(q[:, 1].min(), 4), round(q[:, 1].max(), 4))
co = np.array([v_.co[:] for v_ in o.data.vertices]); print('bounds', np.round(co.min(0), 4), np.round(co.max(0), 4))
material(o, maps)
bpy.ops.wm.save_as_mainfile(filepath=f'{W}/laundry.blend', compress=True)
boxes = [((bx - POST_R - 0.033, 0, -POST_R - 0.02), (bx + POST_R + 0.033, TOP, POST_R + 0.02)) for bx in (-HALF, HALF)]   # GLB frame, +Y up
src = files_of(terry, 'https://polyhaven.com/a/knitted_fleece', 'colormass, Rico Cilliers (Poly Haven)') \
    + files_of(linen, 'https://polyhaven.com/a/rough_linen', 'Poly Haven') + files_of(wood, 'https://polyhaven.com/a/fine_grained_wood', 'Rob Tuytel (Poly Haven)')
write_item('laundry_line', o, maps, title='laundry_line', sources=src, scripts=['laundry.py', 'common.py', 'clothlib.py', 'lib.py', 'glbw.py', 'uvlib.py'],
           changes=['two galvanised T posts, three cords sagging under their loads, spring pegs, a towel, a T-shirt, two socks, a pillowcase and a kitchen towel',
                    'cloth settled by the Blender cloth solver with a light breeze; colours, checks, seams, creases painted by script'],
           boxes=boxes, double=True, metal=1.0, author='this project',
           extra_meta=dict(material='laundry_line', pivot='floor, midway between the post feet'))
json.dump(dict(item='laundry_line', front='+Z', units='m', parts=[]), open(f'{OUT}/laundry_line/parts.json', 'w'), indent=1)

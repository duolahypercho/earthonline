s = open('basket.py').read()
a = s.index("# ---------------- what lies in it ----------------")
b = s.index("o, info = to_object(b, 'basket')")
pile = r'''# ---------------- what lies in it ----------------
# six cloths, each its own flat pattern pushed together into less room than it has, settled one on the next, then given a
# real thickness. kind: 0 bath towel, 1 jeans, 2 grey tee, 3 rust top, 4 striped top, 5 sock, 9 a sweatshirt sleeve.
rng = np.random.default_rng(12)
H = 0.0172
PIECES = []
def line(a_, b_, h=H): return np.linspace(a_, b_, max(2, int(round(abs(b_ - a_) / h)) + 1))
def rad(p, z):
    k = np.clip(z / HZ, 0, 1); a = 0.262 + 0.033 * k; bb = 0.174 + 0.031 * k
    return (np.abs(p[:, 0] / a) ** NE + np.abs(p[:, 1] / bb) ** NE) ** (1 / NE)
FILL = ((0.0, 0.0, 0.070), (0.215, 0.138, 0.170))
def project(x, prev):
    moved = np.zeros(len(x), bool)
    q = (x - FILL[0]) / FILL[1]; l = np.linalg.norm(q, axis=1); m = l < 1
    x[m] = np.array(FILL[0]) + q[m] / np.maximum(l[m], 1e-9)[:, None] * FILL[1]; moved |= m
    r = rad(x, x[:, 2]); rp = rad(prev, prev[:, 2])
    lim = 0.945
    m = (x[:, 2] < HZ) & (r > lim) & (rp <= 1.02); x[m, 0] *= lim / r[m]; x[m, 1] *= lim / r[m]; moved |= m
    m = (x[:, 2] < HZ) & (r < 1.085) & (rp > 1.02); x[m, 0] *= 1.085 / r[m]; x[m, 1] *= 1.085 / r[m]; moved |= m
    m = (x[:, 2] < HZ + 0.020) & (x[:, 2] > HZ - 0.014) & (r > 0.93) & (r < 1.10) & (prev[:, 2] >= HZ + 0.008); x[m, 2] = HZ + 0.020; moved |= m
    x[:, 0] = np.clip(x[:, 0], -0.335, 0.338); x[:, 1] = np.clip(x[:, 1], -0.258, 0.262)
    m = x[:, 2] < 0.012; x[m, 2] = 0.012; moved |= m
    prev[moved] += (x[moved] - prev[moved]) * 0.6
CELL = 0.008
GX, GY = np.arange(-0.33, 0.33, CELL), np.arange(-0.25, 0.25, CELL)
FLOORS = np.zeros((len(GY), len(GX)))
def lay(X, T):
    """raise the ground under what comes next to the top of what already lies."""
    for t in T:
        p = X[t]
        for a in np.linspace(0, 1, 6):
            for bb in np.linspace(0, 1 - a, max(2, int(round((1 - a) * 5)) + 1)):
                q = p[0] * a + p[1] * bb + p[2] * (1 - a - bb)
                if rad(q[None], q[2])[0] > 0.97: continue
                i = int((q[0] + 0.33) / CELL); j = int((q[1] + 0.25) / CELL)
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if 0 <= i + di < len(GX) and 0 <= j + dj < len(GY): FLOORS[j + dj, i + di] = max(FLOORS[j + dj, i + di], q[2] + 0.008)
def onto(x, prev):
    project(x, prev)
    i = np.clip(((x[:, 0] + 0.33) / CELL).astype(int), 0, len(GX) - 1); j = np.clip(((x[:, 1] + 0.25) / CELL).astype(int), 0, len(GY) - 1)
    h = FLOORS[j, i]
    m = (x[:, 2] < h) & (rad(x, x[:, 2]) < 0.97)
    x[m, 2] = h[m]; prev[m] += (x[m] - prev[m]) * 0.6
def heap(wd, ln, centre, turn, z, chart, kind, keep=None, squeeze=(0.66, 0.62), lift=0.040, hold=0.0025, seed=0):
    """a cloth dropped bunched: its plan is squeezed and waved, so it has to fold."""
    c = Cloth(); ca, sa = math.cos(turn), math.sin(turn); p1, p2, p3 = (rng.random(3) * 6.28)
    def pos(u, v):
        x = u * squeeze[0] + 0.022 * math.sin(v * 17 + p1); y = v * squeeze[1] + 0.022 * math.sin(u * 19 + p2)
        h = lift * math.sin(u * 27 + 2.0 * math.sin(v * 11 + p3)) * math.sin(v * 17 + p1) + 0.55 * lift * math.sin((u * 0.7 + v) * 33 + p2)
        return (centre[0] + x * ca - y * sa, centre[1] + x * sa + y * ca, z + h)
    c.sheet(line(-wd / 2, wd / 2), line(-ln / 2, ln / 2), pos, keep=keep, chart=chart, kind=kind)
    return c, hold
def over_rim(wd, ln, start_u, axis, sign, chart, kind, inside, taper=0.0, wave=0.018, seed=0):
    """a cloth with one end in the heap and the other hung over the rim. axis 1: front or back; axis 0: an end."""
    c = Cloth(); wall = 0.205 if axis == 1 else 0.295
    def pos(u, v):
        s = v + ln / 2                                   # metres along the cloth from the end inside
        uu = u * (0.86 + 0.14 * sm(s - inside, 0.0, 0.10)) + wave * math.sin(s * 23 + seed)
        fold = 0.014 * math.sin(u * 52 + seed + 3 * s) + 0.008 * math.sin(u * 95 - s * 11)
        if s < inside:
            d = wall - 0.025 - (inside - s) * 0.80; z = HZ + 0.050 - (inside - s) * 0.10 + fold
        elif s < inside + 0.075:
            k = (s - inside) / 0.075; d = wall - 0.025 + 0.062 * math.sin(k * math.pi / 2); z = HZ + 0.050 - 0.030 * k * k + fold * (1 - 0.5 * k)
        else:
            drop = s - inside - 0.075; d = wall + 0.040 + fold * min(drop / 0.08, 1); z = HZ + 0.020 - drop
        along = start_u + uu + taper * u * max(0.0, s - inside)
        return (along, sign * d, z) if axis == 1 else (sign * d, along, z)
    c.sheet(line(-wd / 2, wd / 2), line(-ln / 2, ln / 2), pos, chart=chart, kind=kind)
    return c, 0.0
tee = lambda u, v: not (abs(u) > 0.155 and v < 0.07) and not (abs(u) < 0.065 and v > 0.185)
jeans = lambda u, v: not (abs(u) < 0.022 and v < 0.02)
JOBS = [   # (maker, half thickness, bend)
    (lambda: heap(0.42, 0.56, (-0.02, 0.01), 1.50, 0.205, 21, 1, keep=jeans, squeeze=(0.78, 0.70), lift=0.030), 0.0026, 0.22),
    (lambda: heap(0.44, 0.46, (-0.10, 0.015), 0.45, 0.305, 22, 2, keep=tee, squeeze=(0.62, 0.55), lift=0.042), 0.0017, 0.14),
    (lambda: heap(0.40, 0.42, (0.11, 0.02), -0.60, 0.315, 23, 3, keep=tee, squeeze=(0.60, 0.56), lift=0.044), 0.0017, 0.14),
    (lambda: heap(0.34, 0.40, (-0.02, 0.035), 2.30, 0.355, 24, 4, squeeze=(0.62, 0.60), lift=0.040), 0.0019, 0.16),
    (lambda: over_rim(0.30, 0.56, -0.075, 1, -1, 20, 0, 0.25, seed=2), 0.0030, 0.24),
    (lambda: over_rim(0.105, 0.54, 0.035, 0, 1, 29, 9, 0.27, taper=-0.25, wave=0.030, seed=5), 0.0030, 0.20),
    (lambda: heap(0.085, 0.36, (-0.13, -0.075), 1.15, 0.385, 25, 5, squeeze=(0.95, 0.72), lift=0.020), 0.0028, 0.16),
]
c = Cloth(); halves = []
for k, (make, half, bend) in enumerate(JOBS):
    p, hold = make()
    X = np.array(p.X)
    rim_piece = hold == 0.0
    if not rim_piece:
        top = float(np.percentile(FLOORS[FLOORS > 0], 85)) if FLOORS.max() > 0 else 0.0
        X[:, 2] += max(0.0, min(top, 0.345) + 0.012 - np.percentile(X[:, 2], 8))
        p.X = list(X)
    p.settle(onto, steps=520, bend=bend, thick=0.0125, iters=4, memory=hold, log=False)
    p.smooth(0.22, 1, onto)
    lay(np.array(p.X), p.T)
    PIECES.append((p, half))
    X = np.array(p.X); print('piece', k, 'lo', np.round(X.min(0), 3), 'hi', np.round(X.max(0), 3), 'tris', len(p.T), flush=True)

def thinned(p, ratio):
    """fewer triangles where the sheet is flat, its pattern coordinates kept."""
    me = bpy.data.meshes.new('t'); me.from_pydata([list(v) for v in p.X], [], [list(t) for t in p.T]); me.update()
    me.uv_layers.new(name='r').data.foreach_set('uv', np.array(p.R, np.float32).ravel())
    ob = bpy.data.objects.new('t', me); bpy.context.scene.collection.objects.link(ob)
    m = ob.modifiers.new('d', 'DECIMATE'); m.ratio = ratio; m.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = ob; bpy.ops.object.modifier_apply(modifier='d')
    me = ob.data; q = Cloth()
    q.X = [np.array(v.co) for v in me.vertices]
    uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
    for poly in me.polygons:
        q.T.append(list(poly.vertices)); q.R.append([tuple(float(a) for a in uv[l]) for l in poly.loop_indices])
    n = len(q.T); q.chart = [p.chart[0]] * n; q.kind = [p.kind[0]] * n; q.stiff = [1.0] * n
    bpy.data.objects.remove(ob)
    return q
total = sum(len(p.T) for p, _ in PIECES)
for p, half in PIECES:
    q = thinned(p, min(1.0, MID_TRIS / total))
    solidify(q, half, soften=2)
    off = len(c.X)
    c.X += list(q.X); c.T += [[v + off for v in t] for t in q.T]; c.R += q.R; c.chart += q.chart; c.kind += q.kind; c.stiff += q.stiff

# a bundle under the heap so that the slots never show air
def bundle(u, v):
    th = u / 0.2; ph = v / 0.16
    k = 1 + 0.16 * math.sin(3 * th + 1) * math.sin(4 * ph) + 0.10 * math.sin(7 * th + 4 * ph)
    r = math.cos(ph) * k
    return (math.copysign(abs(math.cos(th)) ** 0.7, math.cos(th)) * 0.228 * r, math.copysign(abs(math.sin(th)) ** 0.7, math.sin(th)) * 0.144 * r, max(0.012, 0.070 + 0.165 * math.sin(ph) * k))
under_ = Cloth()
under_.sheet(list(np.linspace(0, 2 * math.pi * 0.2, 21)), list(np.linspace(-0.3, math.pi / 2, 7) * 0.16), bundle, rest=lambda u, v: (u * 0.45, v * 0.45), chart=30, kind=6)
off = len(c.X)
c.X += list(under_.X); c.T += [[v + off for v in t] for t in under_.T]; c.R += under_.R; c.chart += under_.chart; c.kind += under_.kind; c.stiff += under_.stiff

# what no eye can reach is not kept: a cloth face goes when every ray from it ends on something (slots and hand holes let rays out)
from mathutils.bvhtree import BVHTree
allX = [Vector(v) for v in b.X] + [Vector(v) for v in c.X]
allT = [list(t) for t in b.T] + [[v + len(b.X) for v in t] for t in c.T]
n0 = len(allX); allX += [Vector((-2, -2, -0.001)), Vector((2, -2, -0.001)), Vector((2, 2, -0.001)), Vector((-2, 2, -0.001))]
allT += [[n0, n0 + 1, n0 + 2], [n0, n0 + 2, n0 + 3]]
bvh = BVHTree.FromPolygons(allX, allT)
dirs = np.random.default_rng(5).normal(size=(160, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
X = np.array(c.X); seen = np.zeros(len(c.T), bool)
for f, t in enumerate(c.T):
    p0, p1, p2 = X[t]
    n = np.cross(p1 - p0, p2 - p0); ln_ = np.linalg.norm(n)
    if ln_ < 1e-12: continue
    n /= ln_
    good = dirs[dirs @ n > 0.12]
    for base in ((p0 + p1 + p2) / 3, p0 * 0.7 + p1 * 0.15 + p2 * 0.15, p1 * 0.7 + p0 * 0.15 + p2 * 0.15, p2 * 0.7 + p0 * 0.15 + p1 * 0.15):
        o_ = Vector(base + n * 0.0006)
        if any(bvh.ray_cast(o_, Vector(d))[0] is None for d in good): seen[f] = True; break
keepv = set(v for f in np.flatnonzero(seen) for v in c.T[f])
ids = [f for f, t in enumerate(c.T) if seen[f] or sum(v in keepv for v in t) >= 2]
print('cloth faces', len(c.T), 'kept', len(ids), flush=True)
used = sorted({v for f in ids for v in c.T[f]}); new = {v: i for i, v in enumerate(used)}
off = len(b.X)
b.X += [c.X[v] for v in used]; b.T += [[new[v] + off for v in c.T[f]] for f in ids]
b.R += [c.R[f] for f in ids]; b.chart += [c.chart[f] for f in ids]; b.kind += [c.kind[f] for f in ids]; b.stiff += [c.stiff[f] for f in ids]
'''
s = s[:a] + pile + s[b:]
s = s.replace("HZ = 0.265                                  # wall height to the middle of the lip", "HZ = 0.265                                  # wall height to the middle of the lip\nMID_TRIS = 2900                             # triangles of the cloths' middle sheets, before they get their thickness")
s = s.replace("rim(o, 0.006, kinds=(0, 1, 2, 3, 4, 5, 8))\n", "")
# one-sided material: the floor disc must face up and the lip outward
s = s.replace("# ---------------- what lies in it ----------------", """def face_out(c_, first, want):
    for f in range(first, len(c_.T)):
        P_ = np.array([c_.X[v] for v in c_.T[f]]); n = np.cross(P_[1] - P_[0], P_[2] - P_[0])
        if n @ want(P_.mean(0)) < 0:
            c_.T[f] = [c_.T[f][0], c_.T[f][2], c_.T[f][1]]; c_.R[f] = [c_.R[f][0], c_.R[f][2], c_.R[f][1]]
def lip_out(p):
    th = math.atan2(p[1] * 0.262, p[0] * 0.174)
    core = np.array((p[0], p[1])) * 0.0
    r = (abs(p[0] / 0.295) ** NE + abs(p[1] / 0.205) ** NE) ** (1 / NE)
    c2 = np.array((p[0], p[1])) / r
    d = np.array((p[0] - c2[0] * 1.028, p[1] - c2[1] * 1.028, p[2] - HZ - 0.002))
    return d
face_out(b, LIP0, lip_out)
face_out(b, FLOOR0, lambda p: np.array((0.0, 0.0, 1.0)))

# ---------------- what lies in it ----------------""")
s = s.replace("L = b.sheet(lipu, lipa, lip, chart=2, kind=11)", "LIP0 = len(b.T)\nL = b.sheet(lipu, lipa, lip, chart=2, kind=11)\nFLOOR0 = len(b.T)")
# colours
a = s.index("boucle = (lum2, nor2, sw2, sh2); linen = (lum, nor_s, sw, sh)")
b2 = s.index("cl = kind < 10\n")
col = r'''boucle = (lum2, nor2, sw2, sh2); linen = (lum, nor_s, sw, sh)
cl = kind < 10
edge = chart >= 200
# towel: faded off-white terry, two woven border bands near each end
tw = fabric(0, (0.47, 0.44, 0.36), boucle, 1.6, 0.24, 1.0)
band = tw & ~edge & ((np.abs(np.abs(t) - 0.205) < 0.016) | (np.abs(np.abs(t) - 0.175) < 0.004))
alb[band] *= np.array((0.42, 0.56, 0.72)); nrm[band, :2] *= 0.3
hem = tw & (edge | ((np.abs(np.abs(t) - 0.268) < 0.010) | (np.abs(s) > 0.141)))
alb[hem] *= 0.88; nrm[hem, :2] *= 0.45
# jeans: indigo twill, gold double stitching, paler where the folds rub
jn = fabric(1, (0.048, 0.078, 0.135), linen, 1.5, 0.35, 0.8)
alb[jn] *= (1 + 0.16 * np.sin(2 * math.pi * (s + t) / 0.0024)[jn])[:, None]
seam = jn & ~edge & ((np.abs(np.abs(s) - 0.030) < 0.0016) | (np.abs(np.abs(s) - 0.185) < 0.0016) | (np.abs(np.abs(s) - 0.192) < 0.0012) | (np.abs(t + 0.255) < 0.0016))
alb[seam] = (0.30, 0.19, 0.07)
alb[jn] += (np.array((0.17, 0.23, 0.32)) - alb[jn]) * (sm(noise3(pos[jn], 0.035, 36), 0.55, 0.85) * 0.5)[:, None]
# grey marl tee, rust tee, a striped knit top, a dark sock, a green sweatshirt sleeve
g = fabric(2, (0.20, 0.205, 0.21), linen, 2.4, 0.15, 0.35, rib=0.12)
alb[g] += (np.array((0.38, 0.38, 0.38)) - alb[g]) * (sm(noise3(pos[g], 0.0022, 31), 0.62, 0.8) * 0.55)[:, None]
r_ = fabric(3, (0.25, 0.080, 0.045), linen, 2.4, 0.15, 0.35, rib=0.12)
st = fabric(4, (0.40, 0.37, 0.29), linen, 2.0, 0.20, 0.45)
band = st & ((t % 0.046) < 0.017); alb[band] = np.array((0.070, 0.125, 0.105)) * (0.9 + 0.2 * noise3(pos[band], 0.02, 33))[:, None]
so = fabric(5, (0.075, 0.072, 0.070), boucle, 2.0, 0.3, 0.6, rib=0.4)
alb[so & ((np.abs(t - 0.13) < 0.012) | (np.abs(t - 0.155) < 0.004))] = (0.30, 0.10, 0.07)
sl = fabric(9, (0.085, 0.115, 0.080), boucle, 2.6, 0.16, 0.4)
cuff = sl & (t > 0.205)
alb[cuff] *= 0.86; nrm[cuff, 0] += 0.45 * np.sin(2 * math.pi * s[cuff] / 0.006)
alb[sl & (np.abs(t - 0.205) < 0.0016)] *= 0.6
# stitched hems round the knit tops: two rows and a slight turn
for k in (2, 3, 4):
    m = (kind == k) & edge
    alb[m] *= 0.90
    rows = (kind == k) & ~edge & ((np.abs(t + (0.215 if k < 4 else 0.185)) < 0.0012) | (np.abs(t + (0.204 if k < 4 else 0.174)) < 0.0012))
    alb[rows] *= 0.68
fabric(6, (0.13, 0.12, 0.125), boucle, 1.0, 0.3, 0.8)
'''
s = s[:a] + col + s[b2 + len("cl = kind < 10\n"):]
a = s.index("for k in (0, 2, 3, 4):\n    m = (kind == k)\n    hem_w")
b2 = s.index("ao = d['ao']")
s = s[:a] + s[b2:]
s = s.replace("kind = d['mask']", "kind = d['mask']")
s = s.replace("scripts=['basket.py', 'clothlib.py', 'lib.py', 'glbw.py', 'uvlib.py'], double=True,", "scripts=['basket.py', 'clothlib.py', 'lib.py', 'glbw.py', 'uvlib.py'], double=False,")
s = s.replace("changes=['basket modelled with real slots and hand holes; clothes settled into it by cloth simulation', ", "changes=['basket modelled with real slots and hand holes; clothes settled into it by cloth simulation', 'towel, jeans, two tees, a striped top, a sock and a sweatshirt sleeve, each 3.4 to 6 mm thick; towel and sleeve hang over the rim; unseen faces removed', ")
open('basket.py', 'w').write(s)

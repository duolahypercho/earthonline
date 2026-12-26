"""Curtains, their rod and the rug: meshes from sizes, UVs from the cloth's own lengths, scanned surfaces.
flat.py"""
import bpy, bmesh, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from tex import *
import cloth, drape
RES = 4096

def build(tag, V, F, UV):
    """object from quads/tris with per-corner UVs, triangulated, smooth."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new(tag); me.from_pydata([tuple(map(float, v)) for v in V], [], F); me.update()
    me.uv_layers.new(name='UVMap').data.foreach_set('uv', np.array([c for f in UV for c in f], np.float32).ravel())
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.triangulate(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
    for p in me.polygons: p.use_smooth = True
    me.set_sharp_from_angle(angle=math.radians(50))
    me.materials.append(bpy.data.materials.new(tag))
    o = bpy.data.objects.new(tag, me); bpy.context.scene.collection.objects.link(o)
    return o

def texels(o):
    me = o.data; nf = len(me.polygons)
    UV = np.empty(nf * 6, np.float32); me.uv_layers[0].data.foreach_get('uv', UV); UV = UV.reshape(nf, 3, 2)
    P = np.array([[me.vertices[v].co[:] for v in p.vertices] for p in me.polygons], np.float32)
    fid, bar = raster(UV, RES); mask = fid >= 0
    f = fid[mask]; b = bar[mask]
    return mask, (UV[f] * b[..., None]).sum(1), (P[f] * b[..., None]).sum(1)

def smooth(a, lo, hi): x = np.clip((a - lo) / (hi - lo), 0, 1); return x * x * (3 - 2 * x)
SIZES = {'curtain_faded_gathered': (0.4603, 0.1109, 2.2757), 'curtain_faded_drawn': (0.9913, 0.1053, 2.2778), 'rug_worn_bordered': (2.412, 1.714, 0.0198)}
def done(tag, o):
    if tag in SIZES:                   # the room plan holds these boxes
        co = np.array([v.co[:] for v in o.data.vertices]); lo_, hi_ = co.min(0), co.max(0)
        k = np.array(SIZES[tag]) / (hi_ - lo_)
        mid = (lo_ + hi_) / 2
        co[:, 0] = (co[:, 0] - mid[0]) * k[0]; co[:, 1] = (co[:, 1] - mid[1]) * k[1]; co[:, 2] = (co[:, 2] - lo_[2]) * k[2]
        o.data.vertices.foreach_set('co', co.astype(np.float32).ravel()); o.data.update()
        print(tag, 'scaled to the delivered box by', np.round(k, 4))
        if tag.startswith('curtain'): print(tag, 'rod centre above origin %.4f' % ((ROD_Z - lo_[2]) * k[2]))
    if tag == 'curtain_rod_long':      # closed solid: faces outward
        bm = bmesh.new(); bm.from_mesh(o.data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)      # rod and brackets, each shell by itself
        bm.to_mesh(o.data); bm.free()
    bpy.ops.wm.save_as_mainfile(filepath=f'{BL}/{tag}.blend', compress=True)
    co = np.array([v.co[:] for v in o.data.vertices]); print(tag, 'size', np.round(np.ptp(co, axis=0), 3), 'tris', len(o.data.polygons))

# ---------- curtains ----------
ROD_Z = 2.231                                  # rod centre above the panel's foot; rings reach 2.25
def curtain(tag, width, hooks, pull, lead, seed):
    """hung from wooden rings at uneven gathers and settled by the cloth solver. lead: +1 if the free edge (toward
    the middle of the window) is at +x."""
    rng = np.random.default_rng(seed)
    TOP, STEP = 2.205, 0.019
    nr = int((TOP - 0.02) / STEP) + 1
    # uneven gathers: each span gets its own share of cloth and of the rod, so one falls nearly flat, one deep
    ratio_, wd_ = np.array(hooks[0], float), np.array(hooks[1], float); wd_ /= wd_.sum()
    cl_ = ratio_ * wd_ * (width - 0.03)                        # cloth between two rings: never less than the gap
    cloth_w = float(cl_.sum()); nc = int(cloth_w / STEP) + 1
    hooks = (cl_, wd_)
    spans = len(hooks[0])
    cl = np.array(hooks[0], float); cl /= cl.sum(); wd = np.array(hooks[1], float); wd /= wd.sum()
    cols = np.r_[0, np.round(np.cumsum(cl) * (nc - 1))].astype(int)
    hx = np.r_[0, np.cumsum(wd)] * (width - 0.03) - (width - 0.03) / 2
    length = TOP - 0.02 + 0.022 * np.sin(np.linspace(0, 1, nc) * 5.1 + seed) + 0.009 * np.sin(np.linspace(0, 1, nc) * 17 + 2 * seed)
    length += np.linspace(-0.011, 0.012, nc) * (1 if seed % 2 else -1)          # the hem was sewn crooked
    rest = np.zeros((nr, nc, 3)); start = np.zeros((nr, nc, 3))
    xs = np.interp(np.arange(nc), cols, hx)
    D = 0.047
    def span_shape(n_cols, w):
        """side-to-side waves whose length equals the cloth in this span, so nothing has to crumple."""
        u = np.linspace(0, 1, n_cols); want = (n_cols - 1) * STEP
        for waves in (1, 2, 3, 4):
            def length(a): return np.hypot(np.diff(u) * w, np.diff(a * np.sin(math.pi * waves * u))).sum()
            if length(D) >= want or waves == 4: break
        lo_, hi_ = 0.0, D
        for _ in range(30):
            m = (lo_ + hi_) / 2
            lo_, hi_ = (m, hi_) if length(m) < want else (lo_, m)
        return waves, lo_
    shapes = [span_shape(cols[k + 1] - cols[k] + 1, hx[k + 1] - hx[k]) for k in range(spans)]
    print(tag, 'folds (half waves, depth mm)', [(m, round(a * 1000)) for m, a in shapes])
    for j in range(nr):
        down = j / (nr - 1)                    # row 0 is the top
        rest[j, :, 0] = np.arange(nc) * STEP; rest[j, :, 2] = -length * down
        start[j, :, 0] = xs; start[j, :, 2] = TOP - length * down
        for k, (waves, amp) in enumerate(shapes):
            a, b = cols[k], cols[k + 1]
            u = np.linspace(0, 1, b - a + 1)
            u = u + 0.17 * math.sin(1.7 * down * math.pi + k * 1.7 + seed) * down * np.sin(math.pi * u)   # folds wander on the way down
            start[j, a:b + 1, 1] = (1 if k % 2 else -1) * amp * np.sin(math.pi * waves * u) * (1 - (0.55 if k % 3 == 2 else 0.2) * math.sin(math.pi * min(1.0, down * (1.1 + 0.3 * (k % 2)))) ** 2) * (1 - 0.3 * down * (k % 2))
        start[j, :, 1] += rng.normal(0, 0.0004, nc)
    pins = cols.copy()
    pin_at = np.stack([hx, np.zeros(len(hx)), np.full(len(hx), TOP)], 1)
    push = np.zeros((nr * nc, 3))
    zs = start[:, :, 2].ravel()
    push[:, 0] = pull * 9.81 * np.exp(-((zs - 0.95) / 0.45) ** 2)
    # folds that wander: a slow uneven lean of the cloth, stronger low down
    q_ = np.stack([np.tile(xs, nr), np.zeros(nr * nc), zs], 1).astype(np.float32)
    low_ = np.clip((1.9 - zs) / 1.2, 0, 1)
    push[:, 1] = (noise(q_ * np.array([2.6, 1, 0.8], np.float32), 0.4, seed * 7 + 1) - 0.5) * 9.81 * 0.22 * low_
    push[:, 0] += (noise(q_ * np.array([2.0, 1, 1.0], np.float32), 0.45, seed * 7 + 2) - 0.5) * 9.81 * 0.07 * low_
    P = drape.hang(start.reshape(-1, 3), nc, nr, rest.reshape(-1, 3), pins, pin_at, width / 2, 0.052, push=push, steps=2200, floor=-0.3, log=print).reshape(nr, nc, 3)
    stretch = np.linalg.norm(np.diff(P, axis=0), axis=2) / (np.linalg.norm(np.diff(rest, axis=0), axis=2))
    print(tag, 'vertical stretch p50 %.3f p99 %.3f' % (np.median(stretch), np.percentile(stretch, 99)))
    I = np.arange(nr * nc).reshape(nr, nc)
    S = max(cloth_w, TOP) + 0.14
    U = np.stack([0.005 + rest[:, :, 0] / S, 0.005 + (TOP + rest[:, :, 2]) / S], 2)
    V = list(P.reshape(-1, 3)); F = []; UVs = []
    for j in range(nr - 1):
        for i in range(nc - 1):
            c = [(j + 1, i), (j + 1, i + 1), (j, i + 1), (j, i)]
            F.append([I[a] for a in c]); UVs.append([U[a] for a in c])
    # wooden rings round the rod, one at each hook
    R_, r_ = 0.0158, 0.0032
    for k, x in enumerate(hx):
        base = len(V); tilt = rng.normal(0, 0.18); A, B = 14, 6
        for a in range(A):
            th = 2 * math.pi * a / A
            for b_ in range(B):
                ph = 2 * math.pi * b_ / B
                rr = R_ + r_ * math.cos(ph)
                lx, ly, lz = r_ * math.sin(ph), rr * math.cos(th), rr * math.sin(th)
                V.append(np.array((min(max(x + lx * math.cos(tilt) - ly * math.sin(tilt), -width / 2), width / 2), ly * math.cos(tilt) + lx * math.sin(tilt), ROD_Z + lz)))
        for a in range(A):
            for b_ in range(B):
                q = [(a, b_), (a + 1, b_), (a + 1, b_ + 1), (a, b_ + 1)]
                F.append([base + (i_ % A) * B + (j_ % B) for i_, j_ in q])
                UVs.append([(0.005 + (i_ / A) * 0.08 + k * 0.09, 0.975 + (j_ / B) * 0.018) for i_, j_ in q])
    o = build(tag, V, F, UVs)
    mask, uv, pos = texels(o)
    s = (uv[:, 0] - 0.005) * S; t = (uv[:, 1] - 0.005) * S; n = len(s)
    ring = uv[:, 1] > 0.97
    atlas_m = S / RES; sc = cloth.scan('rough_linen', atlas_m)
    Q = np.stack([s, t, np.full(n, seed * 0.7)], 1).astype(np.float32)
    u_ = (s + (noise(Q, 0.3, 1) - 0.5) * 0.004) / sc['w']; v_ = (t + (noise(Q, 0.33, 2) - 0.5) * 0.004) / sc['h']
    lum = sample(sc['l'], u_, v_)[:, 0]; det = sample(sc['n'], u_, v_)
    base = np.array([0.34, 0.27, 0.17], np.float32)          # one even dye: dull oatmeal-ochre
    alb = base[None, :] * np.clip(1 + (lum - 1) * 0.75, 0.7, 1.35)[:, None]
    # sun: the leading edge and the folds that stand toward the glass (+y here), soft, no streaks
    edge = (cloth_w - s) if lead > 0 else s
    faded = np.clip(smooth(0.22 - edge, 0, 0.22) * 0.85 + smooth(pos[:, 1], -0.01, 0.05) * 0.6, 0, 1) * (0.55 + 0.45 * smooth(t, 0.25, 1.1))
    pale = np.array([0.50, 0.46, 0.36], np.float32)
    alb += (pale[None, :] * np.clip(1 + (lum - 1) * 0.6, 0.8, 1.25)[:, None] - alb) * (faded * 0.6)[:, None]
    alb *= (1 - 0.13 * smooth(0.16 - t, 0, 0.16) * (0.5 + noise(Q, 0.09, 5)))[:, None]   # the hem gathers dirt
    # one small stain
    cs = cloth_w * (0.3 if lead > 0 else 0.68); ct = 0.62
    d_ = np.hypot(s - cs, (t - ct) * 0.8) / (0.022 * (1 + 0.5 * (noise(Q, 0.012, 6) - 0.5)))
    if pull < -0.02:
        alb *= 1 - ((smooth(1.0 - d_, 0, 0.25) * 0.6 + np.exp(-((d_ - 0.9) / 0.12) ** 2) * 0.4)[:, None]) * np.array([0.14, 0.22, 0.32], np.float32)
    for a0 in (0.085, ):
        alb[(np.abs(t - a0) < 0.0009) & (np.sin(s * 1100) > -0.3)] *= 0.8
    alb[(np.abs(s - 0.022) < 0.0009) | (np.abs(s - (cloth_w - 0.022)) < 0.0009)] *= 0.82
    d = det.copy(); d[:, :2] *= 1.0; d /= np.linalg.norm(d, axis=1, keepdims=True)
    occ = 1 - 0.22 * smooth(pos[:, 1], -0.05, 0.05)
    rough = np.clip(0.9 + (noise(Q, 0.2, 7) - 0.5) * 0.05, 0.05, 0.97)
    wd_ = f'{ROOT}/pieces/surfaces/weathered_brown_planks/weathered_brown_planks'
    wc = area_down(lin(load(wd_ + '_diff_4k.jpg')).astype(np.float32), 1024, 1024)
    g = sample(wc, uv[ring, 0] * 3, uv[ring, 1] * 3) @ LUMA / (wc @ LUMA).mean()
    alb[ring] = np.array([0.065, 0.042, 0.028], np.float32) * np.clip(g, 0.6, 1.6)[:, None]
    d[ring] = (0, 0, 1); rough[ring] = 0.5; occ[ring] = 1
    cloth.write_maps(tag, mask, alb, d, np.stack([occ, rough, np.zeros(n)], 1).astype(np.float32), RES)
    print(tag, 'mm per texel', atlas_m * 1000)
    done(tag, o)

# ---------- rod ----------
WALL = 0.1165                                  # rod's centre to the wall: sill board 0.046, 0.015 clear, half the folds' 0.111
def brackets(V, F, UVs, places, radius):
    """at each place a ring round the rod on a turned arm with a round foot, 4 mm into the wall."""
    U_M, V_M = 4.23, 0.345                     # metres of a unit of the rod's own atlas
    def lathe(profile, at, seg, closed, u0, v0, along_v):
        base = len(V); n = len(profile); arc = [0.0]
        for a, b in zip(profile, profile[1:] + profile[:1]): arc.append(arc[-1] + math.dist(a, b))
        for t, r in profile:
            for k in range(seg): V.append(at(t, r, 2 * math.pi * k / seg))
        wide = 2 * math.pi * max(r for _, r in profile)
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            for k in range(seg):
                F.append([base + i * seg + k, base + i * seg + (k + 1) % seg, base + j * seg + (k + 1) % seg, base + j * seg + k])
                q = [(k, arc[i]), (k + 1, arc[i]), (k + 1, arc[i + 1]), (k, arc[i + 1])]
                UVs.append([(u0 + a / seg * wide / U_M, v0 + s / V_M) if along_v else (u0 + s / U_M, v0 + a / seg * wide / V_M) for a, s in q])
        for i, cy in () if closed else ((0, 0.40), (n - 1, 0.46)):
            F.append([base + i * seg + k for k in range(seg)])
            UVs.append([(u0 + 0.07 + 0.01 * math.cos(2 * math.pi * k / seg), cy + 0.01 * math.sin(2 * math.pi * k / seg)) for k in range(seg)])
    for b, x in enumerate(places):
        u0 = 0.05 + 0.3 * b; r = radius
        arm = [(r + 0.0015, 0.001), (r + 0.0015, 0.0055), (WALL - 0.0125, 0.0055), (WALL - 0.0095, 0.010), (WALL - 0.0080, 0.022), (WALL + 0.004, 0.022), (WALL + 0.004, 0.001)]
        lathe(arm, lambda t, q, a: (x + q * math.cos(a), t, 0.022 + q * math.sin(a)), 14, False, u0, 0.36, True)
        ring = [(-0.006, r + 0.0005), (-0.006, r + 0.0045), (0.006, r + 0.0045), (0.006, r + 0.0005)]
        lathe(ring, lambda t, q, a: (x + t, q * math.cos(a), 0.022 + q * math.sin(a)), 18, True, u0 + 0.12, 0.36, False)

def rod(tag, length, radius=0.011):
    V = []; F = []; UVs = []; seg = 14
    prof = [(-length / 2 - 0.045, 0.001), (-length / 2 - 0.035, 0.019), (-length / 2 - 0.016, 0.022), (-length / 2 - 0.002, 0.008), (-length / 2, radius)]
    prof += [(-length / 2 + length * k / 20, radius) for k in range(1, 20)] + [(-x, r) for x, r in reversed(prof)]
    total = prof[-1][0] - prof[0][0]
    for x, r in prof:
        for k in range(seg): a = 2 * math.pi * k / seg; V.append((x, r * math.cos(a), r * math.sin(a) + 0.022))
    for i in range(len(prof) - 1):
        for k in range(seg):
            F.append([i * seg + k, i * seg + (k + 1) % seg, (i + 1) * seg + (k + 1) % seg, (i + 1) * seg + k])
            u0 = 0.005 + 0.99 * (prof[i][0] - prof[0][0]) / total; u1 = 0.005 + 0.99 * (prof[i + 1][0] - prof[0][0]) / total
            UVs.append([(u0, 0.01 + 0.2 * k / seg), (u0, 0.01 + 0.2 * (k + 1) / seg), (u1, 0.01 + 0.2 * (k + 1) / seg), (u1, 0.01 + 0.2 * k / seg)])
    # end caps
    for i, flip in ((0, False), (len(prof) - 1, True)):
        ring = [i * seg + k for k in range(seg)]
        F.append(ring[::-1] if flip is False else ring)
        uvc = [(0.05 + 0.02 * math.cos(2 * math.pi * k / seg) + (0.06 if flip else 0), 0.3 + 0.02 * math.sin(2 * math.pi * k / seg)) for k in range(seg)]
        UVs.append(uvc[::-1] if flip is False else uvc)
    brackets(V, F, UVs, (-length / 2 + 0.02, 0.0, length / 2 - 0.02), radius)
    o = build(tag, V, F, UVs)
    mask, uv, pos = texels(o); n = len(uv)
    wd = f'{ROOT}/pieces/surfaces/weathered_brown_planks/weathered_brown_planks'
    wc = area_down(lin(load(wd + '_diff_4k.jpg')).astype(np.float32), 1024, 1024)
    wn = area_down((load(wd + '_nor_gl_4k.jpg') * 2 - 1).astype(np.float32), 1024, 1024)
    # the scan's planks lie along its u, 93 mm wide: once round the rod (69 mm) stays inside the one between the
    # gaps at v 0.575 and 0.6525; the brackets, further up the atlas, go to and fro in it
    a = (uv[:, 1] - 0.01) / 0.2 % 2; back = a > 1
    u = uv[:, 0] * total / 1.2; v = 0.585 + np.where(back, 2 - a, a) * 0.069 / 1.2
    g = sample(wc, u, v) @ LUMA; g /= g.mean()                # grain along the rod
    alb = np.array([0.055, 0.035, 0.024], np.float32) * np.clip(g, 0.5, 1.7)[:, None]
    nn = sample(wn, u, v); nn[back, 1] *= -1; nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    dust = smooth(pos[:, 2] - 0.022, 0.003, 0.012)
    alb += (np.array([0.2, 0.18, 0.15], np.float32) - alb) * (dust * 0.35)[:, None]
    rough = np.clip(0.45 + 0.35 * dust + (noise(pos, 0.03, 2) - 0.5) * 0.15, 0.05, 0.97)
    cloth.write_maps(tag, mask, alb, nn, np.stack([np.ones(n), rough, np.zeros(n)], 1).astype(np.float32), RES)
    done(tag, o)

# ---------- rug ----------
def rug(tag):
    W_, D_, T_ = 2.40, 1.70, 0.0075
    nc, nr = 97, 69
    S = 2.45
    T_PATH = 0.46                      # the walking line: this far in from the front edge, end to end
    def height(x, y):
        h = T_ + 0.0016 * math.sin(x * 4.3 + y * 2.1) * math.sin(y * 5.7 - 1) + 0.0009 * math.sin(x * 17 - y * 3) * math.sin(y * 13)
        along = y + D_ / 2 - T_PATH - 0.1 * math.sin((x + W_ / 2) * 1.9)
        h -= 0.0038 * math.exp(-(along / 0.17) ** 2)                                      # trodden pile
        h += 0.0115 * math.exp(-(((x - 1.2) / 0.19) ** 2 + ((y + 0.85) / 0.17) ** 2))   # one corner that will not lie flat
        return h
    V = []; F = []; UVs = []
    X = [-W_ / 2 + W_ * i / (nc - 1) for i in range(nc)]; Y = [-D_ / 2 + D_ * j / (nr - 1) for j in range(nr)]
    def wob(x, y):
        # irregular, and only a little: one side has stretched more than the other
        ex = (0.004 + 0.0025 * math.sin(y * 3.1 + (2.0 if x > 0 else 0.4)) + 0.0012 * math.sin(y * 8.7 + x)) * (1.6 if x > 0 else 0.7)
        ey = (0.004 + 0.003 * math.sin(x * 2.3 + (0.7 if y > 0 else 3.6)) + 0.001 * math.sin(x * 7.9)) * (1.7 if y < 0 else 0.6)
        return (x - math.copysign(ex, x) * (abs(x) / (W_ / 2)) ** 12, y - math.copysign(ey, y) * (abs(y) / (D_ / 2)) ** 12)
    for y in Y:
        for x in X: V.append((*wob(x, y), height(x, y)))
    guv = lambda x, y: (0.005 + (x + W_ / 2) / S, 0.005 + (y + D_ / 2) / S)
    for j in range(nr - 1):
        for i in range(nc - 1):
            c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            F.append([b * nc + a for a, b in c]); UVs.append([guv(X[a], Y[b]) for a, b in c])
    # the bound edge, down to the floor
    loop = [(i, 0) for i in range(nc)] + [(nc - 1, j) for j in range(1, nr)] + [(i, nr - 1) for i in range(nc - 2, -1, -1)] + [(0, j) for j in range(nr - 2, 0, -1)]
    base = len(V)
    for a, b in loop:
        x, y = wob(X[a], Y[b]); V.append((x, y, 0.0))
    run = 0.0; row = 0
    for k in range(len(loop)):
        a0, b0 = loop[k]; a1, b1 = loop[(k + 1) % len(loop)]
        L = math.hypot(X[a1] - X[a0], Y[b1] - Y[b0])
        if run + L > 2.35: run = 0.0; row += 1
        v0 = 0.74 + row * 0.02; u0 = 0.005 + run / S; u1 = 0.005 + (run + L) / S; run += L
        F.append([base + k, base + (k + 1) % len(loop), b1 * nc + a1, b0 * nc + a0]); UVs.append([(u0, v0), (u1, v0), (u1, v0 + 0.012), (u0, v0 + 0.012)])
    o = build(tag, V, F, UVs)
    mask, uv, pos = texels(o); n = len(uv)
    s = (uv[:, 0] - 0.005) * S; t = (uv[:, 1] - 0.005) * S
    edge = t > 0.72 * S                          # the strip used by the bound edge
    atlas_m = S / RES; sc = cloth.scan('dirty_carpet', atlas_m)
    Q = np.stack([s, t, np.zeros(n)], 1).astype(np.float32)
    u_ = s / sc['w'] + (noise(Q, 0.3, 1) - 0.5) * 0.03; v_ = t / sc['h'] + (noise(Q, 0.33, 2) - 0.5) * 0.03
    lum = sample(sc['l'], u_, v_)[:, 0]; det = sample(sc['n'], u_, v_)
    tuft = np.clip(1 + (lum - 1) * 0.8 + (noise(Q, 0.006, 3) - 0.5) * 0.45, 0.55, 1.55)
    field = np.array([0.135, 0.052, 0.036], np.float32); cream = np.array([0.30, 0.24, 0.155], np.float32)
    navy = np.array([0.04, 0.052, 0.075], np.float32)
    def pattern(s, t):
        ex = np.minimum(s, W_ - s); ey = np.minimum(t, D_ - t); e = np.minimum(ex, ey)
        col = np.tile(field, (n, 1))
        for a0, a1, c in ((0.0, 0.035, navy), (0.11, 0.135, cream), (0.135, 0.215, navy), (0.215, 0.24, cream), (0.30, 0.312, cream)):
            col[(e >= a0) & (e < a1)] = c
        loz = (np.abs(((s / 0.085) % 1) - 0.5) + np.abs(((t / 0.085) % 1) - 0.5)) < 0.25
        col[loz & (e > 0.142) & (e < 0.208)] = cream * 0.8
        big = (np.abs(((s - 1.2) / 0.34 + 0.5) % 1 - 0.5) + np.abs(((t - 0.85) / 0.26 + 0.5) % 1 - 0.5))
        col[(e > 0.34) & (np.abs(big - 0.36) < 0.035)] = field * 0.5 + cream * 0.5
        col[(e > 0.34) & (big < 0.1)] = navy
        return col
    # the weave: colour changes only knot by knot, and yarns spread into their neighbours
    knot = 0.0062
    jx = (noise(Q, 0.009, 11) - 0.5) * 0.008 + (noise(Q, 0.05, 12) - 0.5) * 0.009
    jy = (noise(Q, 0.009, 13) - 0.5) * 0.008 + (noise(Q, 0.05, 14) - 0.5) * 0.009
    col = 0
    for ox, oy, wt in ((0, 0, 0.4), (0.6, 0.1, 0.15), (-0.6, -0.1, 0.15), (0.1, 0.6, 0.15), (-0.1, -0.6, 0.15)):
        row = np.floor((t + jy + oy * knot) / knot)
        kx = (np.floor((s + jx + ox * knot) / knot + 0.5 * (row % 2)) + 0.5 - 0.5 * (row % 2)) * knot
        col = col + wt * pattern(kx.astype(np.float32), ((row + 0.5) * knot).astype(np.float32))
    e = np.minimum(np.minimum(s, W_ - s), np.minimum(t, D_ - t))
    alb = col * tuft[:, None]
    # trodden path from one long side to the other end, and sun on one end
    path = np.exp(-(((t - 0.46 - 0.1 * np.sin(s * 1.9)) / 0.2) ** 2)) * (0.55 + noise(Q, 0.14, 5))
    path = np.clip(path, 0, 1)
    grey = (alb @ LUMA)[:, None]
    alb += (grey * np.array([1.5, 1.25, 1.0], np.float32) - alb) * (path * 0.55)[:, None]
    alb *= 1 + 0.35 * smooth(s, 1.5, 2.4)[:, None]
    alb *= (1 - 0.3 * smooth(noise(Q, 0.11, 6), 0.72, 0.8) - 0.14 * smooth(noise(Q, 0.31, 7), 0.55, 0.85))[:, None]
    alb[edge] = navy * tuft[edge][:, None] * (0.8 + 0.5 * (np.sin(s[edge] * 2000) > 0))[:, None]
    rng = np.random.default_rng(17)
    cover, dark = cloth.lint(s, t, np.where(edge, 0, 0.3 + smooth(0.15 - e, 0, 0.15)), rng, 170, atlas_m)
    alb = cloth.add_lint(alb, cover, dark, 0.4)
    d = det.copy(); d[:, :2] *= (1.9 * (1 - 0.7 * path))[:, None]; d /= np.linalg.norm(d, axis=1, keepdims=True)
    rough = np.clip(0.93 - 0.08 * path, 0.05, 0.97)
    cloth.write_maps(tag, mask, alb, d, np.stack([1 - 0.15 * smooth(1 - lum, 0, 0.4), rough, np.zeros(n)], 1).astype(np.float32), RES)
    print(tag, 'mm per texel', atlas_m * 1000)
    done(tag, o)

only = args()
if not only or 'curtains' in only:
    # (cloth per span, rod per span)
    curtain('curtain_faded_gathered', 0.46, ([2.4, 1.12, 2.7, 1.3], [0.20, 0.30, 0.17, 0.33]), 0.0, 1, 1)
    curtain('curtain_faded_drawn', 0.99, ([2.3, 1.07, 2.6, 1.07, 1.55, 1.15], [0.12, 0.21, 0.10, 0.25, 0.14, 0.18]), -0.05, -1, 2)
if not only or 'rod' in only: rod('curtain_rod_long', 4.10)
if not only or 'rug' in only: rug('rug_worn_bordered')

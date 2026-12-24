"""plant_broadleaf_small and plant_leafy_tall from the two scanned potted plants (items/out, CC0 Poly Haven), one shared atlas.
Each scanned leaf is rebuilt as a coarse curved sheet with the scan's own outline cut by the leaf mask."""
import bpy, os, sys, math, json
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *

RES = 2048
rng = np.random.default_rng(11)
STEM = dict(broad=(0.81, 0.0, 1.0, 0.75), tall=(0.93, 0.5, 0.99, 0.9))      # where stem colour lies in each scan atlas, v up
TILE = dict(leaf0=(0, 1024, 768, 768), leaf1=(768, 1024, 768, 768), pot0=(0, 0, 1024, 1024), pot1=(1024, 0, 1024, 1024),
            saucer=(1536, 1024, 512, 512), brown0=(1536, 1536, 256, 256), brown1=(1792, 1536, 256, 256),
            dead0=(1536, 1792, 256, 256), dead1=(1792, 1792, 256, 256), soil=(0, 1792, 256, 256), stem=(256, 1792, 256, 256), stem1=(512, 1792, 256, 256))
SRC = dict(broad=dict(item='plant_broadleaf_pot', leafmat='plant_broadleaf_pot_1:planting', potmat='plant_broadleaf_pot_0:planting', alpha='potted_plant_02', t=('leaf0', 'pot0')),
           tall=dict(item='plant_leafy_urn', leafmat='plant_leafy_urn_0:planting', potmat='plant_leafy_urn_1:planting', alpha='potted_plant_01', t=('leaf1', 'pot1')))

def to_tile(uv, tile):
    x, y, w, h = TILE[tile]
    uv = np.asarray(uv, float)
    return np.stack([(x + uv[..., 0] * w) / RES, 1 - (y + (1 - uv[..., 1]) * h) / RES], -1)

# ---------------- read the scans ----------------
def read(key):
    s = SRC[key]
    path = f'{ROOT}/items/out/{s["item"]}/{s["item"]}.glb'
    s['glb'] = path
    s['maps'] = glb_images(path, f'{W}/src_{key}')
    s['alphafile'] = f'{ROOT}/items/downloads/{s["alpha"]}/{s["alpha"]}_leaves_alpha_2k.png'
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    o = next(o for o in bpy.data.objects if o.type == 'MESH')
    me = o.data; me.calc_loop_triangles()
    V = np.array([(o.matrix_world @ v.co)[:] for v in me.vertices])
    UV = np.array([d.uv[:] for d in me.uv_layers[0].data])
    names = [m.name for m in me.materials]
    T = np.array([t.vertices[:] for t in me.loop_triangles]); L = np.array([t.loops[:] for t in me.loop_triangles])
    M = np.array([names[t.material_index] for t in me.loop_triangles])
    P = V[T]; U = UV[L]
    _, inv = np.unique(np.round(P.reshape(-1, 3) / 1e-5).astype(np.int64), axis=0, return_inverse=True)
    I = inv.reshape(-1, 3)
    par = list(range(int(inv.max()) + 1))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b, c in I:
        for p, q in ((a, b), (b, c)):
            p, q = find(p), find(q)
            if p != q: par[p] = q
    root = np.array([find(a) for a in I[:, 0]])
    comps = []
    for r in np.unique(root):
        m = root == r
        comps.append(dict(P=P[m], U=U[m], I=I[m], mat=M[m][0]))
    return comps

def welded(c):
    ids, inv = np.unique(c['I'], return_inverse=True)
    inv = inv.ravel()
    V = np.zeros((len(ids), 3)); V[inv] = c['P'].reshape(-1, 3)
    return V, inv.reshape(-1, 3)

# ---------------- leaf as a coarse curved sheet ----------------
def terms(q): u, v = q[:, 0], q[:, 1]; return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3], 1)

def leaf_sheet(c, n):
    q = c['U'].reshape(-1, 2); p = c['P'].reshape(-1, 3)
    lo = q.min(0); size = np.maximum(q.max(0) - lo, 1e-4)
    g = (q - lo) / size
    coef = np.linalg.lstsq(terms(g), p, rcond=None)[0]
    err = np.linalg.norm(terms(g) @ coef - p, axis=1)
    aspect = size[0] / size[1]
    nu = max(3, int(round(n * min(1.3, math.sqrt(aspect))))); nv = max(3, int(round(n * min(1.3, 1 / math.sqrt(aspect)))))
    lo2, hi2 = -0.015, 1.015
    gu = np.linspace(lo2, hi2, nu + 1); gv = np.linspace(lo2, hi2, nv + 1)
    G = np.array([(u, v) for v in gv for u in gu])
    cell = max(1 / nu, 1 / nv)
    P = []
    for s in G:
        d = np.linalg.norm(g - s, axis=1); k = d.argmin(); reach = 0.25 * cell
        if d[k] <= reach: P.append(terms(s[None])[0] @ coef); continue
        a = g[k] + (s - g[k]) * reach / d[k]; h = 1e-3
        base = terms(a[None])[0] @ coef
        du = (terms((a + (h, 0))[None])[0] @ coef - base) / h; dv = (terms((a + (0, h))[None])[0] @ coef - base) / h
        P.append(base + du * (s[0] - a[0]) + dv * (s[1] - a[1]))
    P = np.array(P)
    fid, _ = raster((c['U'] - lo) / size, 128, 128)
    cover = fid >= 0
    F = []; U = []
    fn = np.cross(c['P'][:, 1] - c['P'][:, 0], c['P'][:, 2] - c['P'][:, 0])
    ua = c['U'][:, 1] - c['U'][:, 0]; ub = c['U'][:, 2] - c['U'][:, 0]
    flip = float(np.sign(ua[:, 0] * ub[:, 1] - ua[:, 1] * ub[:, 0]).sum()) < 0
    up = fn.sum(0)
    for j in range(nv):
        for i in range(nu):
            x0, x1 = int(np.clip(gu[i] * 128, 0, 127)), int(np.clip(math.ceil(gu[i + 1] * 128), 1, 128))
            y0, y1 = int(np.clip((1 - gv[j + 1]) * 128, 0, 127)), int(np.clip(math.ceil((1 - gv[j]) * 128), 1, 128))
            if cover[y0:y1, x0:x1].mean() < 0.02: continue
            a = j * (nu + 1) + i; quad = [a, a + 1, a + nu + 2, a + nu + 1]
            if flip: quad = quad[::-1]
            F.append(quad); U.append([lo + G[k] * size for k in quad])
    used = sorted({k for f in F for k in f}); remap = {k: i for i, k in enumerate(used)}
    P = P[used]; F = [[remap[k] for k in f] for f in F]
    return dict(V=P, F=F, U=U, lo=lo, size=size, err=float(err.mean()))

def tube_stem(c, bins, sides=5):
    q = c['U'].reshape(-1, 2)
    if np.ptp(q[:, 0]) > np.ptp(q[:, 1]) * 2: q = q[:, ::-1]
    p = c['P'].reshape(-1, 3)
    v = q[:, 1]; lo, hi = v.min(), v.max()
    cen = []; vs = []; grp = []
    for k in range(bins + 1):
        t = lo + (hi - lo) * k / bins
        m = np.nonzero(np.abs(v - t) < (hi - lo) / bins * 0.5)[0]
        if len(m) < 6: m = np.argsort(np.abs(v - t))[:18]
        a = p[m]; cen.append(a.mean(0)); grp.append(a); vs.append(t)
    cen = np.array(cen); rad = []
    for k in range(bins + 1):
        d = cen[min(k + 1, bins)] - cen[max(k - 1, 0)]; d /= max(np.linalg.norm(d), 1e-9)
        r = grp[k] - cen[k]; r = r - (r @ d)[:, None] * d
        rad.append(float(np.clip(np.median(np.linalg.norm(r, axis=1)), 0.0012, 0.0050)))
    rad = np.array(rad)
    u0, u1 = q[:, 0].min(), q[:, 0].max()
    V = []; F = []; U = []
    prev = None
    for k in range(bins + 1):
        d = cen[min(k + 1, bins)] - cen[max(k - 1, 0)]; d /= max(np.linalg.norm(d), 1e-9)
        e = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0)) if prev is None else prev - d * (prev @ d)
        e /= max(np.linalg.norm(e), 1e-9); prev = e; f = np.cross(d, e)
        for s in range(sides):
            a = 2 * math.pi * s / sides
            V.append(cen[k] + (e * math.cos(a) + f * math.sin(a)) * rad[k])
    for k in range(bins):
        for s in range(sides):
            a, b = k * sides + s, k * sides + (s + 1) % sides
            F.append([a, b, b + sides, a + sides])
            x0 = u0 + (u1 - u0) * s / sides; x1 = u0 + (u1 - u0) * (s + 1) / sides
            U.append([(x0, vs[k]), (x1, vs[k]), (x1, vs[k + 1]), (x0, vs[k + 1])])
    return dict(V=np.array(V), F=F, U=U)

def pack(sizes, side):
    """shelf-pack rectangles (uv units) into a square of `side` pixels at one common scale."""
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i][1])
    def attempt(k):
        x = y = row = 0; out = [None] * len(sizes)
        for i in order:
            w, h = int(sizes[i][0] * k) + 1, int(sizes[i][1] * k) + 1
            if x + w > side: x = 0; y += row + 6; row = 0
            if x + w > side or y + h > side: return None
            out[i] = (x, y, w, h); x += w + 6; row = max(row, h)
        return out
    lo, hi = 50.0, 4000.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if attempt(mid): lo = mid
        else: hi = mid
    return attempt(lo)

def shapes_of(leaves, tile):
    groups = []
    for i, c in enumerate(leaves):
        q = c['U'].reshape(-1, 2); a, b = q.min(0), q.max(0)
        for g in groups:
            if np.abs(a - g['a']).max() < 0.03 and np.abs(b - g['b']).max() < 0.03:
                g['a'] = np.minimum(a, g['a']); g['b'] = np.maximum(b, g['b']); g['ids'].append(i); break
        else: groups.append(dict(a=a, b=b, ids=[i]))
    for g in groups:
        pad = (g['b'] - g['a']) * 0.025; g['lo'] = g['a'] - pad; g['size'] = g['b'] - g['a'] + 2 * pad
        g['uv'] = np.concatenate([leaves[i]['U'] for i in g['ids']])
    x, y, w, h = TILE[tile]
    for g, r in zip(groups, pack([g['size'] for g in groups], w)): g['rect'] = (x + r[0], y + r[1], r[2], r[3])
    return groups

def into(rect, a):
    x, y, w, h = rect
    a = np.asarray(a, float)
    return np.stack([(x + a[..., 0] * w) / RES, 1 - (y + (1 - a[..., 1]) * h) / RES], -1)

def decimated(c, target):
    V, I = welded(c)
    me = bpy.data.meshes.new('d'); me.from_pydata(V.tolist(), [], I.tolist())
    uv = me.uv_layers.new(name='u'); uv.data.foreach_set('uv', c['U'].reshape(-1).astype(np.float32))
    o = bpy.data.objects.new('d', me); bpy.context.scene.collection.objects.link(o)
    m = o.modifiers.new('d', 'DECIMATE'); m.ratio = min(1.0, target / len(I)); m.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get()
    e = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    e.calc_loop_triangles()
    V2 = np.array([v.co[:] for v in e.vertices]); uvl = e.uv_layers[0].data
    F = [list(t.vertices) for t in e.loop_triangles]; U = [[tuple(uvl[l].uv) for l in t.loops] for t in e.loop_triangles]
    bpy.data.objects.remove(o)
    return dict(V=V2, F=F, U=U)

def pebble(c):
    p = c['P'].reshape(-1, 3); q = c['U'].reshape(-1, 2)
    cen = (p.min(0) + p.max(0)) / 2
    _, _, vt = np.linalg.svd(p - p.mean(0), full_matrices=False)
    ext = np.abs((p - cen) @ vt.T).max(0)
    t = (1 + 5 ** 0.5) / 2
    I = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    I /= np.linalg.norm(I, axis=1, keepdims=True)
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = (I * ext * (0.9 + 0.2 * rng.random((12, 1)))) @ vt + cen
    lo, hi = q.min(0), q.max(0); mid = (lo + hi) / 2
    U = [[tuple(mid + (hi - lo) * 0.35 * I[k][:2]) for k in f] for f in F]
    F = [list(f) for f in F]
    f0 = F[0]
    if np.dot(np.cross(V[f0[1]] - V[f0[0]], V[f0[2]] - V[f0[0]]), V[f0[0]] - cen) < 0:
        F = [f[::-1] for f in F]; U = [u[::-1] for u in U]
    return dict(V=V, F=F, U=U)

def lathe(profile, seg, centre, uvfn):
    V = []; F = []; U = []
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(profile), axis=0), axis=1))]
    for k, (r, z) in enumerate(profile):
        for i in range(seg):
            a = 2 * math.pi * i / seg
            V.append((centre[0] + r * math.cos(a), centre[1] + r * math.sin(a), z))
    for k in range(len(profile) - 1):
        for i in range(seg):
            j = (i + 1) % seg
            q = [k * seg + i, (k + 1) * seg + i, (k + 1) * seg + j, k * seg + j]
            u = [uvfn(s[k] / s[-1], i / seg), uvfn(s[k + 1] / s[-1], i / seg), uvfn(s[k + 1] / s[-1], (i + 1) / seg), uvfn(s[k] / s[-1], (i + 1) / seg)]
            if profile[k][0] == 0: q = [q[0], q[1], q[2]]; u = [u[0], u[1], u[2]]
            F.append(q); U.append(u)
    return V, F, U, s

# ---------------- one plant ----------------
def build(key, leaf_n, leaf_target_pot, n_pebbles, stem_bins, out_name):
    s = SRC[key]; comps = read(key)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    lt, pt = s['t']
    leaves = []; stems = []; pot = []; pebbles = []
    for c in comps:
        n = len(c['I']); umin = c['U'][..., 0].min()
        if c['mat'] == s['leafmat']:
            (stems if key == 'broad' and umin > 0.81 else leaves).append(c)
        elif n > 4000: (pot if not (key == 'tall' and n > 6000) else stems).append(c)
        elif n > 110 or key == 'broad':
            (pebbles if n <= 140 else pot).append(c)
        else: pebbles.append(c)
    zs = np.array([c['P'][..., 2].max() for c in pebbles]); soil_z = float(np.percentile(zs, 55))
    pot_all = np.concatenate([c['P'].reshape(-1, 3) for c in pot if len(c['I']) > 4000])
    z0 = pot_all[:, 2].min()
    base = pot_all[pot_all[:, 2] < z0 + 0.02]
    centre = (base[:, :2].min(0) + base[:, :2].max(0)) / 2
    base_r = float(np.linalg.norm(base[:, :2] - centre, axis=1).max())
    lift = 0.006 - z0
    inner = float(np.percentile([np.linalg.norm(c['P'].reshape(-1, 3).mean(0)[:2] - centre) for c in pebbles], 97))
    print(key, 'leaves', len(leaves), 'stems', len(stems), 'pot comps', [len(c['I']) for c in pot], 'pebbles', len(pebbles), 'soil z', soil_z, 'base r', base_r, 'inner r', inner)
    m = Mesh(); counts = {}
    def add(d, tile, tag, dz=lift):
        before = m.count()
        m.add(d['V'] + np.array((0, 0, dz)), d['F'], [to_tile(np.array(u), tile) for u in d['U']])
        counts[tag] = counts.get(tag, 0) + m.count() - before
    petioles = []
    if key == 'tall':
        def thin(c):
            e = np.ptp(c['U'].reshape(-1, 2), axis=0); return e.min() / max(e.max(), 1e-6) < 0.3
        petioles = [c for c in leaves if thin(c)]; leaves = [c for c in leaves if not thin(c)]
    shapes = shapes_of(leaves, lt)
    print(key, 'leaf shapes', [len(g['ids']) for g in shapes], 'petioles', len(petioles))
    sheets = [leaf_sheet(c, leaf_n) for c in leaves]
    shape_of = {i: g for g in shapes for i in g['ids']}
    # the lowest leaves of the commonest shape get brown edges, one more lies on the floor
    big = max(shapes, key=lambda g: len(g['ids']))
    low = sorted(big['ids'], key=lambda i: sheets[i]['V'][:, 2].mean())
    browned = low[:2 if key == 'broad' else 7]
    def norm(sh, g): return [(np.array(u) - g['lo']) / g['size'] for u in sh['U']]
    def add_uv(V, F, U, tag, dz):
        before = m.count(); m.add(V + np.array((0, 0, dz)), F, U); counts[tag] = counts.get(tag, 0) + m.count() - before
    for i, sh in enumerate(sheets):
        g = shape_of[i]
        rect = TILE['brown' + lt[-1]] if i in browned else g['rect']
        add_uv(sh['V'], sh['F'], [into(rect, u) for u in norm(sh, g)], 'leaves', lift)
    print(key, 'leaf fit mean error mm', 1000 * np.mean([sh['err'] for sh in sheets]))
    stile = 'stem' if key == 'broad' else 'stem1'
    def stem_tube(c, bins, sides):
        d = tube_stem(c, bins, sides)
        q = np.concatenate([np.array(u) for u in d['U']]); a, e = q.min(0), np.maximum(np.ptp(q, axis=0), 1e-4)
        d['U'] = [(np.array(u) - a) / e for u in d['U']]
        add(d, stile, 'stems')
    for c in petioles: stem_tube(c, 3, 3)
    for c in stems:
        if key == 'broad': stem_tube(c, stem_bins, 5)
        else: add(decimated(c, 2500), pt, 'stems')
    main = [c for c in pot if len(c['I']) > 4000]
    for c in main: add(decimated(c, leaf_target_pot), pt, 'pot')
    for c in [c for c in pot if len(c['I']) <= 4000]: add(decimated(c, 60), pt, 'pot')
    order = sorted(pebbles, key=lambda c: -c['P'][..., 2].max())
    pick = [order[int(i)] for i in np.linspace(0, len(order) * 0.75, n_pebbles)]
    for c in pick: add(pebble(c), pt, 'pebbles')
    # soil under them
    seg = 28
    V = [(centre[0], centre[1], soil_z - 0.004)]
    rings = (0.35, 0.7, 1.0, 1.12)
    for rr in rings:
        for i in range(seg):
            a = 2 * math.pi * i / seg
            V.append((centre[0] + inner * rr * math.cos(a), centre[1] + inner * rr * math.sin(a), soil_z - 0.008 + 0.007 * rng.random() - (0.006 if rr > 1 else 0)))
    V = np.array(V); F = []
    for i in range(seg): F.append([0, 1 + i, 1 + (i + 1) % seg])
    for k in range(len(rings) - 1):
        for i in range(seg):
            a = 1 + k * seg + i; b = 1 + k * seg + (i + 1) % seg
            F.append([a, a + seg, b + seg, b])
    U = [[tuple(0.5 + (V[k][:2] - centre) / (inner * 1.14) * 0.49) for k in f] for f in F]
    add(dict(V=V, F=F, U=U), 'soil', 'soil')
    # saucer: profile from the middle outward
    R = base_r + 0.016
    prof = [(0.0, 0.006), (base_r * 0.6, 0.006), (R - 0.006, 0.0062), (R - 0.002, 0.009), (R + 0.005, 0.024), (R + 0.007, 0.0265), (R + 0.0095, 0.026), (R + 0.0105, 0.023), (R + 0.001, 0.002), (R - 0.001, 0.0)]
    Vs, Fs, Us, sl = lathe(prof, 40, centre, lambda t, a: (0.5 + 0.49 * t * math.cos(2 * math.pi * a), 0.5 + 0.49 * t * math.sin(2 * math.pi * a)))
    s['saucer_s'] = sl / sl[-1]
    before = m.count(); m.add(Vs, [f[::-1] for f in Fs], [to_tile(np.array(u[::-1]), 'saucer') for u in Us]); counts['saucer'] = m.count() - before
    # one fallen leaf, flattened, on the floor beside the saucer
    sh = sheets[low[0]]
    V = sh['V'] - sh['V'].mean(0)
    _, _, vt = np.linalg.svd(V, full_matrices=False)
    ax = vt.copy()
    if np.linalg.det(ax) < 0: ax[1] *= -1
    L = V @ ax.T
    L[:, 2] *= 0.45
    r2 = (L[:, :2] ** 2).sum(1); L[:, 2] += 0.012 * r2 / r2.max()
    L[:, :2] *= 0.82
    f0 = sh['F'][len(sh['F']) // 2]
    nz = sum(np.cross(L[f[1]] - L[f[0]], L[f[2]] - L[f[0]])[2] for f in sh['F'])
    if nz < 0: L[:, 1] *= -1; L[:, 2] *= -1
    a = math.radians(-58 if key == 'broad' else -110)
    off = np.array((centre[0] + math.cos(a) * (R + 0.07), centre[1] + math.sin(a) * (R + 0.07), 0))
    rot = math.radians(37); Rz = np.array(((math.cos(rot), -math.sin(rot), 0), (math.sin(rot), math.cos(rot), 0), (0, 0, 1)))
    L = L @ Rz.T; L += off; L[:, 2] += 0.0004 - L[:, 2].min()
    add_uv(L, sh['F'], [into(TILE['dead' + lt[-1]], u) for u in norm(sh, shape_of[low[0]])], 'fallen', 0)
    # origin: middle of the saucer's footprint (the plant stands on it)
    Va = np.array(m.V); Va[:, 0] -= centre[0]; Va[:, 1] -= centre[1]; m.V = Va.tolist()
    s['shapes'] = shapes; s['big'] = big; s['pot_tris'] = [(c['U'], c['P']) for c in main]; s['saucer_R'] = R
    o = m.object(out_name, 55)
    print(key, 'triangles', m.count(), counts)
    bpy.ops.wm.save_as_mainfile(filepath=f'{W}/{out_name}.blend', compress=True)
    return dict(name=out_name, R=R, counts=counts, tris=m.count())

# ---------------- the shared atlas ----------------
def atlas():
    alb = np.zeros((RES, RES, 4), np.float32); alb[..., :3] = 0.35; alb[..., 3] = 1
    nor = np.zeros((RES, RES, 3), np.float32) + np.array((0.5, 0.5, 1.0), np.float32)
    orm = np.zeros((RES, RES, 3), np.float32) + np.array((1.0, 0.8, 0.0), np.float32)
    def put(tile, a=None, n=None, o=None, alpha=None):
        x, y, w, h = TILE[tile]
        if a is not None: alb[y:y + h, x:x + w, :3] = a
        if alpha is not None: alb[y:y + h, x:x + w, 3] = alpha
        if n is not None: nor[y:y + h, x:x + w] = n
        if o is not None: orm[y:y + h, x:x + w] = o
    dust = np.array((0.50, 0.47, 0.40), np.float32)
    for key, s in SRC.items():
        lt, pt = s['t']; k = lt[-1]
        A = load(s['maps'][(s['leafmat'], 'albedo')])[..., :3]; N = load(s['maps'][(s['leafmat'], 'normal')])[..., :3]; O = load(s['maps'][(s['leafmat'], 'orm')])[..., :3]
        al = load(s['alphafile'])[..., 0]
        solid = al > 0.5
        A = dilate(resize(np.where(solid[..., None], A, 0), 2048, 2048), solid if al.shape[0] == 2048 else resize(al[..., None], 2048, 2048)[..., 0] > 0.5, 16)
        al = resize(al[..., None], A.shape[1], A.shape[0])[..., 0]
        st = STEM[key]; H = A.shape[0]
        strip = A[int((1 - st[3]) * H):int((1 - st[1]) * H), int(st[0] * H):int(st[2] * H)]
        put('stem' if key == 'broad' else 'stem1', resize(strip, 256, 256), np.zeros((256, 256, 3)) + (0.5, 0.5, 1.0), np.zeros((256, 256, 3)) + (1.0, 0.55, 0.0))
        def cut(q, g, ow, oh):
            x0, x1 = g['lo'][0] * H, (g['lo'][0] + g['size'][0]) * H; y0, y1 = (1 - g['lo'][1] - g['size'][1]) * H, (1 - g['lo'][1]) * H
            xs = np.clip(np.arange(int(x0), int(math.ceil(x1))), 0, H - 1); ys = np.clip(np.arange(int(y0), int(math.ceil(y1))), 0, H - 1)
            return resize(q[ys][:, xs], ow, oh)
        N2 = resize(N, H, H); O2 = resize(O, H, H)
        put(lt, np.zeros((TILE[lt][3], TILE[lt][2], 3)) + (0.3, 0.4, 0.2), None, None, np.zeros((TILE[lt][3], TILE[lt][2])))
        for gi, g in enumerate(s['shapes']):
            fid_, _ = raster(g['uv'], H, H); isl = fid_ >= 0
            for i_ in range(3): isl = isl | np.roll(isl, 1, 0) | np.roll(isl, -1, 0) | np.roll(isl, 1, 1) | np.roll(isl, -1, 1)
            g['al'] = al * isl
            x, y, pw, ph = g['rect']
            a = cut(A, g, pw, ph); m_ = cut(g['al'][..., None], g, pw, ph)[..., 0]
            nz = vnoise(ph, pw, 70, 3 + int(k) + 7 * gi); fine = vnoise(ph, pw, 3, 9 + int(k))
            d = np.clip(0.06 + 0.16 * sm(nz, 0.35, 0.8) + 0.10 * sm(fine, 0.72, 0.9), 0, 0.3)
            a = a * (1 - d[..., None]) + dust * d[..., None]
            oo = cut(O2, g, pw, ph); oo[..., 1] = np.clip(np.maximum(oo[..., 1], 0.44) + 0.5 * d, 0, 0.9); oo[..., 2] = 0
            alb[y:y + ph, x:x + pw, :3] = a; alb[y:y + ph, x:x + pw, 3] = np.clip((m_ - 0.5) * 1.6 + 0.5, 0, 1)
            nor[y:y + ph, x:x + pw] = cut(N2, g, pw, ph); orm[y:y + ph, x:x + pw] = oo
        # the crop of one leaf twice more: brown edges, and dead on the floor
        g = s['big']; ca = cut(A, g, 256, 256); cm = cut(g['al'][..., None], g, 256, 256)[..., 0]; cn = cut(N2, g, 256, 256); co = cut(O2, g, 256, 256)
        inside = cm > 0.5; er = inside.copy(); depth = np.zeros((256, 256), np.float32)
        for i in range(34):
            er = er & np.roll(er, 1, 0) & np.roll(er, -1, 0) & np.roll(er, 1, 1) & np.roll(er, -1, 1)
            depth += er
        nz = vnoise(256, 256, 34, 21 + int(k)) * 0.7 + vnoise(256, 256, 9, 33) * 0.3
        brown = np.array((0.36, 0.23, 0.10), np.float32); tan = np.array((0.55, 0.43, 0.20), np.float32)
        yellow = np.array((0.56, 0.52, 0.17), np.float32)
        e = sm(30 * sm(nz, 0.38, 0.75) - depth, -2, 3)
        halo = sm(42 * sm(nz, 0.3, 0.7) - depth, -6, 8)
        a = ca + (yellow - ca) * (0.55 * halo)[..., None]
        a = a + (brown + (tan - brown) * vnoise(256, 256, 12, 4)[..., None] - a) * e[..., None]
        oo = co.copy(); oo[..., 1] = np.clip(0.55 + 0.25 * e, 0, 0.9); oo[..., 2] = 0
        put('brown' + k, a, cn, oo, np.clip((cm - 0.5) * 1.6 + 0.5, 0, 1))
        lum = (ca @ np.array((0.3, 0.6, 0.1), np.float32))[..., None]
        dead = tan * (0.55 + 1.0 * lum) + (brown - tan) * sm(vnoise(256, 256, 40, 7), 0.45, 0.75)[..., None]
        dead += (yellow - dead) * (0.6 * sm(depth, 20, 34) * sm(vnoise(256, 256, 60, 8), 0.4, 0.7))[..., None]
        oo = co.copy(); oo[..., 1] = 0.72; oo[..., 2] = 0
        put('dead' + k, dead, 0.5 + (cn - 0.5) * 1.3, oo, np.clip((cm - 0.5) * 1.6 + 0.5, 0, 1))
        # pot, with dust on what faces up and grime low down
        A = load(s['maps'][(s['potmat'], 'albedo')])[..., :3]; N = load(s['maps'][(s['potmat'], 'normal')])[..., :3]; O = load(s['maps'][(s['potmat'], 'orm')])[..., :3]
        a = resize(A, 1024, 1024); oo = resize(O, 1024, 1024)
        U = np.concatenate([u for u, _ in s['pot_tris']]); P = np.concatenate([p for _, p in s['pot_tris']])
        fid, bar = raster(U, 1024, 1024); msk = fid >= 0
        pos = (P[fid[msk]] * bar[msk][..., None]).sum(1)
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        upz = fn[fid[msk]][:, 2]
        h = pos[:, 2] - P[..., 2].min()
        nz = vnoise(1024, 1024, 60, 41 + int(k))[msk]; fine = vnoise(1024, 1024, 4, 43)[msk]
        d = 0.38 * sm(upz, 0.3, 0.95) * (0.5 + nz) + 0.10 * sm(fine, 0.7, 0.9)
        g = 0.45 * (1 - sm(h, 0.0, 0.07)) * sm(nz, 0.25, 0.75)
        v = a[msk]
        v = v * (1 - d[:, None]) + dust * d[:, None]
        v = v * (1 - g[:, None] * np.array((0.35, 0.42, 0.5), np.float32))
        nb_ = vnoise(1024, 1024, 26, 44 + int(k))[msk]; nc_ = vnoise(1024, 1024, 140, 45)[msk]
        line = 0.055 + 0.03 * (nc_ - 0.5)
        bloom = np.clip(np.exp(-((h - line - 0.012 * (nb_ - 0.5)) / 0.010) ** 2) * 0.8 + 0.5 * sm(nb_, 0.6, 0.85) * sm(nc_, 0.45, 0.8), 0, 1) * (upz < 0.9)
        v = v + (np.array((0.74, 0.69, 0.62), np.float32) - v) * (0.55 * bloom)[:, None]
        g = g + 0.4 * bloom
        a[msk] = v
        ro = oo[msk]; ro[:, 1] = np.clip(ro[:, 1] + 0.4 * d + 0.1 * g, 0.3, 0.95); ro[:, 2] = 0; oo[msk] = ro
        put(pt, a, resize(N, 1024, 1024), oo)
    # saucer: glazed earthenware, pale deposit where water stood, soil crumbs
    n = 512
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx + 0.5 - n / 2, yy + 0.5 - n / 2) / (0.49 * n); ang = np.arctan2(yy - n / 2, xx - n / 2)
    t = SRC['broad']['saucer_s']
    n1 = vnoise(n, n, 30, 61); n2 = vnoise(n, n, 6, 62); n3 = vnoise(n, n, 2, 63)
    a = np.zeros((n, n, 3), np.float32) + np.array((0.55, 0.36, 0.25), np.float32)
    a *= (0.86 + 0.28 * n1 + 0.08 * (n3 - 0.5))[..., None]
    ro = np.zeros((n, n), np.float32) + 0.62 + 0.2 * (n2 - 0.5)
    inside = r < t[5]
    floor = r < t[2]
    a[floor] *= np.array((0.80, 0.74, 0.68), np.float32)
    water = np.exp(-((r - (t[3] + 0.3 * (t[4] - t[3])) - 0.006 * (n1 - 0.5) * 4) / 0.006) ** 2)
    a = a + (np.array((0.74, 0.70, 0.62), np.float32) - a) * (water * (0.5 + 0.5 * n2))[..., None]
    water2 = np.exp(-((r - t[1] - 0.22 - 0.1 * (n1 - 0.5)) / 0.008) ** 2) * sm(n1, 0.35, 0.6)
    a = a + (np.array((0.70, 0.66, 0.58), np.float32) - a) * (0.55 * water2)[..., None]
    crumbs = (n2 > 0.86) & floor & (vnoise(n, n, 50, 64) > 0.45)
    a[crumbs] = a[crumbs] * 0.62; ro[crumbs] = 0.9
    ro += 0.2 * water
    put('saucer', a, None, np.stack([np.ones_like(ro), np.clip(ro, 0.3, 0.95), np.zeros_like(ro)], -1))
    # soil
    n = 256
    h = vnoise(n, n, 9, 71) * 0.55 + vnoise(n, n, 4, 72) * 0.3 + vnoise(n, n, 2, 73) * 0.15
    a = np.array((0.23, 0.165, 0.115), np.float32) * (0.55 + 0.95 * h)[..., None]
    specks_ = (vnoise(n, n, 3, 74) > 0.86) & (vnoise(n, n, 23, 75) > 0.55)
    a[specks_] = np.array((0.44, 0.38, 0.28), np.float32)
    a *= (0.75 + 0.5 * vnoise(n, n, 40, 76))[..., None]
    gx = np.roll(h, -1, 1) - np.roll(h, 1, 1); gy = np.roll(h, 1, 0) - np.roll(h, -1, 0)
    nm = np.stack([-gx * 5, -gy * 5, np.ones_like(h)], -1); nm /= np.linalg.norm(nm, axis=-1, keepdims=True)
    put('soil', a, nm * 0.5 + 0.5, np.stack([0.75 + 0.25 * h, 0.9 * np.ones_like(h), np.zeros_like(h)], -1))
    alb[..., :3] = np.clip(alb[..., :3], float(srgb(0.032)), float(srgb(0.78)))
    maps = dict(albedo=f'{W}/plants_albedo.png', normal=f'{W}/plants_normal.jpg', orm=f'{W}/plants_orm.jpg')
    save(alb, maps['albedo']); save(nor, maps['normal']); save(orm, maps['orm'])
    return maps

a = build('broad', 9, 2400, 40, 8, 'plant_broadleaf_small')
b = build('tall', 5, 2000, 26, 0, 'plant_leafy_tall')
maps = atlas()
for key, r in (('broad', a), ('tall', b)):
    s = SRC[key]
    bpy.ops.wm.open_mainfile(filepath=f'{W}/{r["name"]}.blend')
    o = bpy.data.objects[r['name']]
    R = r['R']
    pts = np.array([v.co[:] for v in o.data.vertices])
    pot_r = R + 0.011
    slug = s['alpha']
    sources = [dict(path=s['glb'], author='Poly Haven (via items/out; see its provenance)', page=f'https://polyhaven.com/a/{slug}'),
               dict(path=s['alphafile'], author='Poly Haven', page=f'https://polyhaven.com/a/{slug}', url=f'https://dl.polyhaven.org/file/ph-assets/Models/png/2k/{slug}/{slug}_leaves_alpha_2k.png')]
    for other in SRC.values():
        if other is not s: sources.append(dict(path=other['glb'], author='Poly Haven (shared atlas)', page=f'https://polyhaven.com/a/{other["alpha"]}'))
    top = float(pts[:, 2].max())
    write_item(r['name'], o, maps, title='Potted plant, broad leaves' if key == 'broad' else 'Potted plant, small round leaves, tall',
               sources=sources, scripts=['plants.py', 'lib.py', 'glbw.py', 'uvlib.py'], mask=True, double=True, shared_uv=True,
               changes=['scanned plant remade at a low triangle count: each leaf a coarse curved sheet cut by the scan leaf mask; stems rebuilt or decimated; pot decimated',
                        'added: saucer with water line, soil, brown leaf edges, one fallen leaf, dust'],
               boxes=[((-pot_r, -pot_r, 0), (pot_r, pot_r, min(top, 0.6)))],
               extra_meta=dict(material='plants_potted', alpha='base colour PNG alpha, cutout 0.5', counts=r['counts'], origin='floor, middle of the saucer'))

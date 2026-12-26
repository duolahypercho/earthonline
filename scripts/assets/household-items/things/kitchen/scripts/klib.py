"""Kitchen things: scan pieces in the same atlas as modelled pieces, printed text, contact shading,
dust, one-material export, touch checks.  On top of lib.py (a copy of hard/scripts/lib.py)."""
import csv, hashlib, json, math, os, struct, sys
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib
from lib import V, norm, sstep, fbm, build, uvlib, check

KIT = os.path.dirname(HERE)
TEAM = os.path.dirname(os.path.dirname(KIT))
OUT = os.path.join(KIT, 'out')
WORK = os.path.join(KIT, 'work')
ITEMS = os.path.join(TEAM, 'items', 'out')
lin = lambda r, g, b: np.array((r, g, b), np.float32)
DUST = lin(0.23, 0.205, 0.17)


# ---------------------------------------------------------------- scans
def glb_images(path, tag):
    """the first textured material's (albedo sRGB, normal, orm) as float arrays, top row first."""
    b = open(path, 'rb').read(); jl = struct.unpack_from('<I', b, 12)[0]; j = json.loads(b[20:20 + jl]); blob = b[28 + jl:]
    m = next(m for m in j['materials'] if 'baseColorTexture' in m.get('pbrMetallicRoughness', {}))
    idx = [m['pbrMetallicRoughness']['baseColorTexture']['index'], m['normalTexture']['index'], m['pbrMetallicRoughness']['metallicRoughnessTexture']['index']]
    out = []
    for k, i in zip(('albedo', 'normal', 'orm'), idx):
        v = j['bufferViews'][j['images'][j['textures'][i]['source']]['bufferView']]
        data = blob[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]
        p = os.path.join(WORK, 'tex', f'{tag}_{k}.' + ('png' if data[:4] == b'\x89PNG' else 'jpg'))
        open(p, 'wb').write(data)
        out.append(build.load_px(p)[..., :3].copy())
    return out


def rot(deg, axis='z'):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    if axis == 'z': return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    if axis == 'x': return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class ScanChart:
    def __init__(self, key, solid, w, h):
        self.key, self.solid, self.w, self.h, self.k, self.grain = key, solid, w, h, 1.0, 's'


def scan(m, name, item, at=(0, 0, 0), turn=0.0, tilt=None, level=1, ratio=None, scale=1.0, keep=None, drop_low=None, gain=1.0):
    """put a checked scan item into the group.  at: where its origin goes (model frame).  turn: yaw, degrees.
    tilt: (axis, deg) before the yaw.  level: which level-of-detail file to take the triangles from.
    drop_low: remove downward triangles within this height of the scan's base (never seen)."""
    suffix = '' if level == 0 else f'_lod{level}'
    g, _, _ = check.read_glb(os.path.join(ITEMS, item, f'{item}{suffix}.glb'))
    names = sorted(set(g['M']))
    if ratio:
        g = build.decimate(dict(P=g['P'], N=g['N'], U=g['U'], M=g['M']), ratio, names)
    conv = lambda a: np.stack([a[..., 0], -a[..., 2], a[..., 1]], -1)
    P, N, U = conv(g['P']) * scale, conv(g['N']), g['U'] - np.floor(g['U'].mean(1))[:, None, :]
    if keep is not None:
        k = keep(P.mean(1)); P, N, U = P[k], N[k], U[k]
    if drop_low is not None:
        fn = norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]))
        k = ~((fn[:, 2] < -0.7) & (P[..., 2].max(1) < P[..., 2].min() + drop_low))
        P, N, U = P[k], N[k], U[k]
    R = np.eye(3)
    if tilt: R = rot(tilt[1], tilt[0])
    R = rot(turn) @ R
    P = P @ R.T; N = N @ R.T
    low = P[..., 2].min()
    P = P + (np.asarray(at, float) - (0, 0, low))        # at.z is where its lowest point goes
    s = m._solid(name, 'scan', 'body', 0)
    s.normal_mode = 'keep'; s.keepN = N
    a3 = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    e1 = U[:, 1] - U[:, 0]; e2 = U[:, 2] - U[:, 0]
    au = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    mpu = math.sqrt(a3.sum() / max(au.sum(), 1e-12))
    tex = glb_images(os.path.join(ITEMS, item, f'{item}.glb'), item)
    lab = build.uv_pieces(U)
    for i, r in enumerate(np.unique(lab)):
        t = np.where(lab == r)[0]
        lo = U[t].reshape(-1, 2).min(0); hi = U[t].reshape(-1, 2).max(0)
        w, h = max((hi[0] - lo[0]) * mpu, 2e-4), max((hi[1] - lo[1]) * mpu, 2e-4)
        key = f'{s.name}|i{i}'
        c = ScanChart(key, s, w, h)
        c.tex, c.u0, c.v1, c.mpu, c.tris, c.gain = tex, lo[0], hi[1], mpu, t, gain
        m.charts[key] = c
    st_all = [None] * len(P); ch_all = [None] * len(P)
    for key, c in list(m.charts.items()):
        if c.solid is s:
            for t in c.tris:
                st_all[t] = [((u - c.u0) * mpu, (c.v1 - v) * mpu) for u, v in U[t]]
                ch_all[t] = key
    s.tri = [list(x) for x in P]; s.st = st_all; s.ch = ch_all; s.mats = ['scan'] * len(P)
    m.scans = getattr(m, 'scans', []) + [item]
    s.lo, s.hi = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
    return s


def sample_px(a, x, y):
    """a[row, col] bilinear at texel coords x, y (clamped)."""
    H, W = a.shape[:2]
    x = np.clip(x - 0.5, 0, W - 1.001); y = np.clip(y - 0.5, 0, H - 1.001)
    x0 = x.astype(np.int64); y0 = y.astype(np.int64)
    fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    return (a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx) * (1 - fy) + (a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx) * fy


def raster_attr(wpx, hpx, tris2, P3, N3):
    """positions and normals per texel of one island; uncovered texels take their neighbours."""
    P = np.zeros((hpx, wpx, 3), np.float32); N = np.zeros((hpx, wpx, 3), np.float32); cov = np.zeros((hpx, wpx), bool)
    for t, p3, n3 in zip(tris2, P3, N3):
        lo = np.maximum(np.floor(t.min(0)).astype(int) - 1, 0); hi = np.minimum(np.ceil(t.max(0)).astype(int) + 1, (wpx, hpx))
        if (hi <= lo).any(): continue
        X, Y = np.meshgrid(np.arange(lo[0], hi[0]) + 0.5, np.arange(lo[1], hi[1]) + 0.5)
        (ax, ay), (bx, by), (cx, cy) = t
        d = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(d) < 1e-9: continue
        w0 = ((bx - X) * (cy - Y) - (by - Y) * (cx - X)) / d
        w1 = ((cx - X) * (ay - Y) - (cy - Y) * (ax - X)) / d
        w2 = 1 - w0 - w1
        mask = (w0 > -0.01) & (w1 > -0.01) & (w2 > -0.01)
        if not mask.any(): continue
        yy, xx = np.where(mask)
        W = np.stack([w0[mask], w1[mask], w2[mask]], -1)
        P[yy + lo[1], xx + lo[0]] = W @ p3; N[yy + lo[1], xx + lo[0]] = W @ n3
        cov[yy + lo[1], xx + lo[0]] = True
    if not cov.any():
        P[:] = P3.reshape(-1, 3).mean(0); N[:] = N3.reshape(-1, 3).mean(0); cov[:] = True
    for _ in range(64):
        if cov.all(): break
        for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
            take = ~cov & np.roll(cov, sh, ax)
            P[take] = np.roll(P, sh, ax)[take]; N[take] = np.roll(N, sh, ax)[take]; cov |= take
    P[~cov] = P[cov].mean(0); N[~cov] = N[cov].mean(0)
    return P, norm(N).astype(np.float32)


def shade_scan(c_, D, pad, paint, seed):
    D = D * c_.k
    wpx = int(math.ceil(c_.w * D)) + 2 * pad
    hpx = int(math.ceil(c_.h * D)) + 2 * pad
    s = (np.arange(wpx, dtype=np.float64) + 0.5 - pad) / D
    t = (hpx - pad - (np.arange(hpx, dtype=np.float64) + 0.5)) / D
    ss, tt = np.meshgrid(s, t)
    u = c_.u0 + ss / c_.mpu; v = c_.v1 - tt / c_.mpu
    alb, nrm, orm = [sample_px(a, u * a.shape[1], v * a.shape[0]) for a in c_.tex]
    sol = c_.solid
    tris2, P3, N3 = [], [], []
    for i in c_.tris:
        st = np.array(sol.st[i])
        tris2.append(np.stack([pad + st[:, 0] * D, hpx - pad - st[:, 1] * D], -1))
        P3.append(np.array(sol.tri[i])); N3.append(sol.keepN[i])
    P, N = raster_attr(wpx, hpx, np.array(tris2), np.array(P3), np.array(N3))
    c = lib.Ctx()
    c.alb = (build.lin(alb) * c_.gain).astype(np.float32)
    c.rough = orm[..., 1].astype(np.float32).copy(); c.metal = orm[..., 2].astype(np.float32).copy()
    c.h = np.zeros(ss.shape, np.float32); c.ao = np.ones(ss.shape, np.float32)
    c.P, c.N, c.s, c.t, c.w, c.ht = P, N, ss.astype(np.float32), tt.astype(np.float32), c_.w, c_.h
    c.name, c.mat, c.face, c.lo, c.hi, c.seed = sol.name, 'scan', 'scan', sol.lo, sol.hi, seed
    c.local = P
    if paint: paint(c)
    nm = nrm.astype(np.float32) * 2 - 1
    dhds = np.gradient(c.h, axis=1) * D
    dhdt = -np.gradient(c.h, axis=0) * D
    nz = np.maximum(nm[..., 2], 0.25)
    nn = norm(np.stack([nm[..., 0] / nz - dhds, nm[..., 1] / nz - dhdt, np.ones_like(nz)], -1))
    return (build.srgb(np.clip(c.alb, 0.032, 0.79)).astype(np.float32), (nn * 0.5 + 0.5).astype(np.float32),
            np.stack([c.ao, np.clip(c.rough, 0.26, 0.95), np.clip(c.metal, 0, 1)], -1).astype(np.float32), P, N)


def shade(chart, surfs, D, pad, paint, seed):
    """as lib.shade, also giving back the positions and normals of the texels (for contact shading)."""
    if isinstance(chart, ScanChart):
        return shade_scan(chart, D, pad, paint, seed)
    got = {}

    def p2(c):
        got['P'], got['N'] = c.P, c.N
        if paint: paint(c)
    a, n, o = lib.shade(chart, surfs, D, pad, p2, seed)
    a = np.clip(a, build.srgb(np.float32(0.032)), build.srgb(np.float32(0.79)))
    o = o.copy(); o[..., 1] = np.clip(o[..., 1], 0.26, 0.95)
    return a, n, o, got['P'], got['N']


# ---------------------------------------------------------------- printed things
def canvas(w, h, items, px=6000):
    """coverage image of lettering on a w x h metre card: items = [(font, text, cx, baseline, size, maxwidth)],
    x from the left, z from the bottom."""
    nx, nz = max(int(w * px), 2), max(int(h * px), 2)
    x = (np.arange(nx) + 0.5) / px
    z = (nz - (np.arange(nz) + 0.5)) / px
    X, Z = np.meshgrid(x, z)
    tris = [lib.typeset(f, t, cx, cz, size, mw) for f, t, cx, cz, size, mw in items]
    img = lib.ink(X, Z, np.concatenate(tris), 2) if tris else np.zeros((nz, nx), np.float32)
    for _ in range(max(1, px // 5000)):      # the variable fonts' default weight is hair-thin in print this small
        img = np.maximum(np.maximum(img, np.roll(img, 1, 1)), np.roll(img, 1, 0))
    return img, px


def stamp(cv, x, z):
    """sample a canvas at metres (x from left, z from bottom); 0 outside."""
    img, px = cv
    nz, nx = img.shape
    col = x * px - 0.5; row = nz - z * px - 0.5
    inside = (col >= 0) & (col <= nx - 1) & (row >= 0) & (row <= nz - 1)
    out = sample_px(img[..., None], col + 0.5, row + 0.5)[..., 0]
    return np.where(inside, out, 0).astype(np.float32)


def around(c, centre, facing=0.0):
    """angle of each texel about a vertical axis, radians, 0 toward the front (-y) turned by `facing` degrees,
    growing to the right as seen from there."""
    d = c.P[..., :2] - np.asarray(centre[:2], np.float32)
    a = np.arctan2(d[..., 0], -d[..., 1]) - math.radians(facing)
    return (a + math.pi) % (2 * math.pi) - math.pi


def dust(c, amount=1.0, z_min=None):
    up = sstep(0.55, 0.95, c.N[..., 2])
    n = fbm(c.P, 0.028, 901, 4)
    speck = sstep(0.73, 0.83, fbm(c.P, 0.0016, 77, 2))
    k = up * np.clip((n - 0.25) * 1.6, 0, 1) * amount
    if z_min is not None: k = k * sstep(z_min, z_min + 0.01, c.P[..., 2])
    c.mix(k * 0.36, DUST, 0.85, 0.0)
    c.mix(up * speck * 0.5 * amount, DUST * 0.7, 0.8, 0.0)


def grime_foot(c, z0=0.0, amount=1.0, h=0.014):
    """a dull line of dirt just above where a thing stands."""
    k = (1 - sstep(z0, z0 + h, c.P[..., 2])) * np.clip(fbm(c.P, 0.012, 333, 3) * 1.8 - 0.5, 0, 1) * amount
    c.mix(k * 0.35, lin(0.09, 0.07, 0.045), 0.6)


# ---------------------------------------------------------------- contact shading
def occlusion(bvh, P, N, reach=0.028, rays=12, step=4):
    from mathutils import Vector
    H, W = P.shape[:2]
    ys = np.minimum(np.arange(0, H + step - 1, step), H - 1); xs = np.minimum(np.arange(0, W + step - 1, step), W - 1)
    Ps = P[np.ix_(ys, xs)].astype(float); Ns = norm(N[np.ix_(ys, xs)].astype(float))
    o = np.zeros(Ps.shape[:2], np.float32)
    k = np.arange(rays) + 0.5
    r = np.sqrt(k / rays); th = k * 2.39996
    loc = np.stack([r * np.cos(th), r * np.sin(th), np.sqrt(1 - r * r)], -1)
    for i in range(Ps.shape[0]):
        for j in range(Ps.shape[1]):
            n = Ns[i, j]
            a = np.cross(n, (1, 0, 0) if abs(n[0]) < 0.9 else (0, 1, 0)); a /= np.linalg.norm(a) + 1e-12
            b = np.cross(n, a)
            org = Vector(Ps[i, j] + n * 0.0006)
            acc = 0.0
            for d in loc @ np.stack([a, b, n]):
                hit = bvh.ray_cast(org, Vector(d), reach)
                if hit[0] is not None:
                    acc += 1 - (hit[3] / reach) ** 2
            o[i, j] = acc / rays
    fy = np.interp(np.arange(H), ys, np.arange(len(ys))); fx = np.interp(np.arange(W), xs, np.arange(len(xs)))
    full = sample_px(o[..., None], *np.meshgrid(fx + 0.5, fy + 0.5))[..., 0]
    return (1 - 0.6 * np.clip(full, 0, 1)).astype(np.float32)


# ---------------------------------------------------------------- touch
def touch_report(solids, mount):
    """groups of solids that touch each other (1 mm), and whether each group rests on the table (or the wall)."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    data = []
    for s in solids:
        P = np.array(s.tri)
        t = BVHTree.FromPolygons([tuple(v) for v in P.reshape(-1, 3)], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(P))])
        data.append((s.name, P.reshape(-1, 3), t, P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)))
    par = list(range(len(data)))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for i in range(len(data)):
        for j in range(i + 1, len(data)):
            a, b = data[i], data[j]
            if (a[3] - b[4] > 0.001).any() or (b[3] - a[4] > 0.001).any(): continue
            if find(i) == find(j): continue
            near = bool(a[2].overlap(b[2]))
            for x, y in ((a, b), (b, a)):
                if near: break
                for v in x[1][::max(1, len(x[1]) // 900)]:
                    h = y[2].find_nearest(Vector(v), 0.0012)
                    if h[0] is not None:
                        near = True; break
            if near: par[find(i)] = find(j)
    groups = {}
    for i in range(len(data)): groups.setdefault(find(i), []).append(data[i])
    out = []
    for g in groups.values():
        low = min(d[3][2] for d in g)
        if mount == 'wall':
            back = max(d[4][1] for d in g)
            gap = -back
        else:
            gap = low
        out.append(dict(solids=[d[0] for d in g], gap_mm=round(float(gap) * 1000, 2)))
    return out


# ---------------------------------------------------------------- export
def export(item, make, surfs, paint, res=2048, limit=6000, box=None, collision=(), mount='floor', seed=1,
           fonts=(), notes='', module='', sizes='', downloads=()):
    out = os.path.join(OUT, item); os.makedirs(out, exist_ok=True)
    m = lib.Model(0)
    make(m)
    used = {k for s in m.solids for k in s.ch}
    charts = {k: c for k, c in m.charts.items() if k in used}
    for s in m.solids:
        if getattr(s, 'density', None):
            for k in set(s.ch): charts[k].k = s.density
    pad = 3
    D, place = lib.pack(charts, res, pad)
    ntri = sum(len(s.tri) for s in m.solids)
    print(item, 'charts', len(charts), 'tris', ntri, 'density', round(D), flush=True)
    from mathutils.bvhtree import BVHTree
    occ_tris = [np.array(s.tri) for s in m.solids]
    if mount == 'wall':
        ground = np.array([[[-3, 0.0, -3], [3, 0.0, -3], [3, 0.0, 3]], [[-3, 0.0, -3], [3, 0.0, 3], [-3, 0.0, 3]]], float)
    else:
        ground = np.array([[[-3, -3, 0.0], [3, -3, 0.0], [3, 3, 0.0]], [[-3, -3, 0.0], [3, 3, 0.0], [-3, 3, 0.0]]], float)
    allP = np.concatenate(occ_tris + [ground]).reshape(-1, 3)
    bvh = BVHTree.FromPolygons([tuple(v) for v in allP], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(allP) // 3)])
    atlas = [np.zeros((res, res, 3), np.float32) for _ in range(3)]
    atlas[0][:] = 0.4; atlas[1][:] = (0.5, 0.5, 1.0); atlas[2][:] = (1.0, 0.6, 0.0)
    for key, c in charts.items():
        a, n, o, P, N = shade(c, surfs, D, pad, paint, seed)
        o = np.array(o, np.float32)
        o[..., 0] = occlusion(bvh, P, N)
        x, y = place[key]
        h, w = a.shape[:2]
        for tgt, src in zip(atlas, (a, n, o)):
            tgt[y:y + h, x:x + w] = src[:res - y, :res - x]
    images = {f'{item}_{k}': build.jpg_bytes(a, 95) for k, a in zip(('albedo', 'normal', 'orm'), atlas)}
    mats = {item: dict(name=f'{item}:interior', metal=1.0, rough=1.0, albedo=f'{item}_albedo', normal=f'{item}_normal', orm=f'{item}_orm')}
    # geometry
    conv = lambda a: np.stack([a[..., 0], a[..., 2], -a[..., 1]], -1)
    geo = []
    for s in m.solids:
        if not s.tri: continue
        tri = np.array(s.tri)
        N = s.keepN if isinstance(s.normal_mode, str) and s.normal_mode == 'keep' else lib.corner_normals(s)
        U = np.zeros((len(tri), 3, 2))
        for i, (st, key) in enumerate(zip(s.st, s.ch)):
            c = charts[key]; x, y = place[key]
            dk = D * c.k
            hpx = int(math.ceil(c.h * dk)) + 2 * pad
            for k in range(3):
                U[i, k] = ((x + pad + min(max(st[k][0], 0), c.w) * dk) / res, (y + hpx - pad - min(max(st[k][1], 0), c.h) * dk) / res)
        geo.append(dict(P=conv(tri), N=conv(N), U=U, M=np.array([item] * len(tri))))
    geo = build.concat(geo)
    geo = build.clean(geo, [])
    extras = dict(item=item, license='CC0-1.0', source='original arrangement and models, this project; CC0 scans (see provenance)')
    b = build.write_glb(f'{out}/{item}.glb', [('body', np.zeros(3), geo)], mats, images, extras)
    sha = hashlib.sha256(b).hexdigest()
    boxes = [dict(min=lib.r4(np.minimum(lib.conv_pt(a), lib.conv_pt(c))), max=lib.r4(np.maximum(lib.conv_pt(a), lib.conv_pt(c)))) for a, c in collision]
    json.dump(dict(item=item, boxes=boxes), open(f'{out}/collision.json', 'w'), indent=1)
    meas = check.measure(f'{out}/{item}.glb')
    objs = check.load(f'{out}/{item}.glb')
    imported = sum(len(p.vertices) - 2 for o in objs for p in o.data.polygons)
    lo, hi = build.bounds(np.concatenate([np.array(s.tri).reshape(-1, 3) for s in m.solids if s.tri]).reshape(-1, 3, 3))
    size = dict(x=round(float(hi[0] - lo[0]), 4), y=round(float(hi[1] - lo[1]), 4), height=round(float(hi[2] - lo[2]), 4))
    uv = meas['uv'][f'{item}:interior']
    touch = touch_report(m.solids, mount)
    fails = []
    if len(geo['M']) > limit: fails.append(f'triangles {len(geo["M"])} over {limit}')
    if box:
        for k, lim in zip(('x', 'y', 'height'), box):
            if lim and size[k] > lim + 0.0005: fails.append(f'{k} {size[k]} over {lim}')
    for g in touch:
        if g['gap_mm'] > 1.0: fails.append(f'floats {g["gap_mm"]} mm: {g["solids"][:4]}')
    if mount == 'floor' and lo[2] < -0.001: fails.append(f'below the table {lo[2]*1000:.1f} mm')
    if mount == 'wall' and hi[1] > 0.001: fails.append(f'into the wall {hi[1]*1000:.1f} mm')
    if uv['overlap_pct'] > 0.1: fails.append(f'uv overlap {uv["overlap_pct"]}')
    if meas['bad_normals']: fails.append('bad normals')
    if meas['normals_against_face_pct'] > 0.5: fails.append(f'normals against face {meas["normals_against_face_pct"]}%')
    if imported != meas['triangles']: fails.append('import count differs')
    if uv['px_per_m_p50'] < 1000: fails.append(f'density {uv["px_per_m_p50"]}')
    meta = dict(item=item, size_m=size, bounds_min_model=lib.r4(lo), bounds_max_model=lib.r4(hi), triangles=int(len(geo['M'])),
                textures={k: f'{res}x{res} baseline jpeg q95' for k in ('albedo', 'normal', 'orm')}, texels_per_m_median=uv['px_per_m_p50'],
                mount=mount, front='+Z', materials=[f'{item}:interior'], size_notes=sizes, bytes=len(b))
    json.dump(meta, open(f'{out}/{item}.meta.json', 'w'), indent=1)
    json.dump(dict(item=item, fails=fails, measure=meas, touch=touch), open(f'{out}/check.json', 'w'), indent=1)
    provenance(item, out, b, sha, len(geo['M']), size, surfs, m, fonts, notes, module, mount, downloads)
    print('BUILT', item, size, 'tris', len(geo['M']), 'D', uv['px_per_m_p50'], 'overlap', uv['overlap_pct'], 'objects', len(touch), 'FAILS', fails, flush=True)


def provenance(item, out, b, sha, ntri, size, surfs, m, fonts, notes, module, mount, downloads=()):
    src = []
    for r in csv.DictReader(open(os.path.join(KIT, 'downloads', 'manifest.csv'))):
        if r['id'] in downloads:
            h = hashlib.sha256(open(os.path.join(KIT, 'downloads', r['file']), 'rb').read()).hexdigest()
            assert h == r['sha256'], r['file']
            src.append(dict(file=r['file'], page=r['page'], author=r['author'], licence=r['licence'], url=r['download_url'], sha256=h, bytes=int(r['bytes']), use=r['use']))
    man = list(csv.DictReader(open(os.path.join(TEAM, 'hard', 'surfaces', 'manifest.csv'))))
    scans_used = {surfs[s.mats[0]].sid for s in m.solids if s.mats and s.mats[0] in surfs}
    for r in man:
        if r['id'] in scans_used:
            h = hashlib.sha256(open(os.path.join(TEAM, 'hard', 'surfaces', r['id'], r['file']), 'rb').read()).hexdigest()
            assert h == r['sha256'], r['file']
            src.append(dict(file=r['file'], page=r['page'], author=r['author'], licence=r['licence'], url=r['download_url'], sha256=h, bytes=int(r['bytes'])))
    for it in sorted(set(getattr(m, 'scans', []))):
        p = json.load(open(os.path.join(ITEMS, it, f'{it}.provenance.json')))
        g = open(os.path.join(ITEMS, it, f'{it}.glb'), 'rb').read()
        src.append(dict(file=f'items/out/{it}/{it}.glb', page=p.get('page'), author=p.get('author'), licence=p.get('licence'), sha256=hashlib.sha256(g).hexdigest(), bytes=len(g)))
        src += p.get('sourceFiles', [])
    fr = [r for r in csv.DictReader(open(os.path.join(TEAM, 'hard', 'fonts', 'manifest.csv'))) if r['id'] in fonts]
    prov = dict(version=f'things-{item}-v1', title=item, author='this project', page='not published: original models', licence='CC0-1.0', front='+Z',
                changes=[notes], pivotAnchor='middle of the back on the wall' if mount == 'wall' else 'middle of the footprint on the surface it stands on; front +Z',
                assets={item: dict(path=f'public/assets/items/{item}/{item}.glb', sha256=sha, bytes=len(b), triangles=ntri, dimensionsM=[size['x'], size['height'], size['y']])},
                sourceFiles=src, sourceFilesChecked=True, fonts=fr,
                generator=dict(scripts={f: hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest() for f in ('lib.py', 'klib.py', 'common.py', module + '.py')}))
    json.dump(prov, open(f'{out}/{item}.provenance.json', 'w'), indent=1)

"""desk_lamp_jointed: the installed scan lamp without its clamp, on a round weighted base, in aged dark green enamel,
with dust, chips at the joints and a braided cord that drops behind the cabinet. blender.sh lamp.py"""
import bpy, bmesh, sys, os, json, math, struct, hashlib
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build, check, lib
from lib import fbm, vnoise, sstep

ROOT = os.path.expanduser('~') + '/Code/earth/earth-online'
SRC = ROOT + '/external/household-items/desk_lamp_jointed/desk_lamp_jointed-6c2d8634.glb'
ITEM = 'desk_lamp_jointed'
OUT = os.path.dirname(HERE) + '/out/' + ITEM; os.makedirs(OUT, exist_ok=True)
TEAM = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
M0, MC = ITEM + ':painted-metal:interior', ITEM + '_cord:plastic:interior'
RES = 2048; K = 1792 / 2048           # the scan's own map keeps this share of the atlas
TOP_Y = 0.680; FLOOR = -TOP_Y + 0.005

raw = open(SRC, 'rb').read()
g, sizes, j = check.read_glb(SRC)
jl = struct.unpack_from('<I', raw, 12)[0]; blob = raw[28 + jl:]

def src_map(mi, kind):
    m = j['materials'][mi]
    t = {'albedo': m['pbrMetallicRoughness']['baseColorTexture'], 'orm': m['pbrMetallicRoughness']['metallicRoughnessTexture'], 'normal': m['normalTexture']}[kind]['index']
    im = j['images'][j['textures'][t]['source']]; v = j['bufferViews'][im['bufferView']]
    p = bpy.app.tempdir + 's.jpg'; open(p, 'wb').write(blob[v['byteOffset']:v['byteOffset'] + v['byteLength']])
    return build.load_px(p)[..., :3].astype(np.float32)

# ---- pieces of the scan, by node
nodes, i = {}, 0
for node in j['nodes']:
    for p in j['meshes'][node['mesh']]['primitives']:
        n = j['accessors'][p['indices']]['count'] // 3
        name = j['materials'][p['material']]['name']
        if 'cord' not in name:
            nodes.setdefault(node['name'], []).append({k: g[k][i:i + n].copy() for k in 'PNU'})
        i += n
nodes = {k: {a: np.concatenate([x[a] for x in v]) for a in 'PNU'} for k, v in nodes.items()}

def labels(P):
    q = np.round(P.reshape(-1, 3) / 2e-5).astype(np.int64)
    _, ix = np.unique(q, axis=0, return_inverse=True); ix = ix.reshape(-1, 3)
    par = list(range(ix.max() + 1))
    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a, b, c in ix:
        for o in (b, c):
            ra, ro = f(a), f(o)
            if ra != ro: par[ro] = ra
    return np.array([f(t[0]) for t in ix])

# the clamp: every body piece that reaches below the post
b = nodes['body']; lab = labels(b['P'])
drop = np.zeros(len(lab), bool); post_low = None
for l in set(lab):
    s = lab == l; y = b['P'][s][..., 1]
    if y.min() < 0.09:
        drop |= s; print('clamp piece removed', int(s.sum()), round(float(y.min()), 3), round(float(y.max()), 3))
nodes['body'] = {a: v[~drop] for a, v in b.items()}
P = nodes['body']['P'].reshape(-1, 3)
low = P[P[:, 1] < P[:, 1].min() + 0.012]
pc = (low.min(0) + low.max(0)) / 2
BOSS = 0.040
SHIFT = np.array((-pc[0], (BOSS - 0.008) - P[:, 1].min(), -pc[2]))
print('post bottom', np.round(low.min(0), 4), np.round(low.max(0), 4), 'shift', np.round(SHIFT, 4))
for n in nodes.values():
    n['P'] = n['P'] + SHIFT
    n['U'] = n['U'] * K
PIV = {n['name']: np.array(n['translation']) + SHIFT for n in j['nodes'] if n['name'] != 'body'}
PIV['body'] = np.zeros(3)

# ---- fewer triangles where the scan spends them
def decimate(geom, ratio, name):
    P, U = geom['P'], geom['U']
    q = np.round(P.reshape(-1, 3) / 1e-5).astype(np.int64)
    _, first, ix = np.unique(q, axis=0, return_index=True, return_inverse=True)
    F = ix.reshape(-1, 3)
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    _, fu = np.unique(np.sort(F, 1), axis=0, return_index=True)
    keep = np.zeros(len(F), bool); keep[fu] = True; keep &= ok
    F, U = F[keep], U[keep]
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in P.reshape(-1, 3)[first]], [], [tuple(int(a) for a in f) for f in F])
    uv = me.uv_layers.new()
    uv.data.foreach_set('uv', U.astype(np.float32).reshape(-1))
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    mod = ob.modifiers.new('d', 'DECIMATE'); mod.ratio = ratio; mod.use_collapse_triangulate = True
    ev = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    ev.set_sharp_from_angle(angle=math.radians(38))
    for p in ev.polygons: p.use_smooth = True
    ev.calc_loop_triangles()
    cn = ev.corner_normals
    uvd = ev.uv_layers[0].data
    P2 = np.array([[ev.vertices[v].co[:] for v in t.vertices] for t in ev.loop_triangles])
    N2 = np.array([[cn[l].vector[:] for l in t.loops] for t in ev.loop_triangles])
    U2 = np.array([[uvd[l].uv[:] for l in t.loops] for t in ev.loop_triangles])
    bpy.data.objects.remove(ob)
    return clean(dict(P=P2, N=N2, U=U2))

def clean(x):
    P = x['P']; f = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); a = np.linalg.norm(f, axis=1)
    keep = a > 2e-10
    x = {k: v[keep] for k, v in x.items()}; f = f[keep] / a[keep][:, None]
    n = x['N'] / np.maximum(np.linalg.norm(x['N'], axis=2)[..., None], 1e-12)
    bad = (np.einsum('ij,ij->i', n.mean(1), f) <= 0) | (np.abs(np.linalg.norm(n, axis=2) - 1) > 0.01).any(1)
    n[bad] = f[bad][:, None, :]
    x['N'] = n
    return x

nodes['shade'] = decimate(nodes['shade'], 0.29, 'shade')
nodes['arm_lower'] = decimate(nodes['arm_lower'], 0.9, 'arm_lower')

# ---- base, switch, cord (new geometry; glTF axes)
def add_tris(out, P, N, U):
    for p, n, u in zip(P, N, U):
        p = np.array(p); n = np.array(n); u = np.array(u)
        f = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(f) < 2e-10: continue
        if f @ n.sum(0) < 0:
            p, n, u = p[[0, 2, 1]], n[[0, 2, 1]], u[[0, 2, 1]]
        out['P'].append(p); out['N'].append(n); out['U'].append(u)

def px(x, y): return (x / RES, y / RES)

def lathe(out, centre, profile, seg, uv_of):
    """profile [(r, y, kind)] bottom centre to top centre; each band has its own flat-or-slope normal (crisp steps)."""
    cx, cy, cz = centre
    for (r0, y0), (r1, y1) in zip(profile, profile[1:]):
        dr, dy = r1 - r0, y1 - y0; L = math.hypot(dr, dy)
        nr, ny = dy / L, -dr / L
        for k in range(seg):
            a0, a1 = 2 * math.pi * k / seg, 2 * math.pi * (k + 1) / seg
            V = lambda r, y, a: (cx + r * math.cos(a), cy + y, cz - r * math.sin(a))
            Nn = lambda a: (nr * math.cos(a), ny, -nr * math.sin(a))
            q = [(r0, y0, a0), (r0, y0, a1), (r1, y1, a1), (r1, y1, a0)]
            for tri in ((0, 1, 2), (0, 2, 3)):
                pts = [V(*q[t]) for t in tri]
                if np.linalg.norm(np.cross(np.subtract(pts[1], pts[0]), np.subtract(pts[2], pts[0]))) < 2e-10: continue
                add_tris(out, [pts], [[Nn(q[t][2]) for t in tri]], [[uv_of(*q[t]) for t in tri]])

extra = dict(P=[], N=[], U=[])
R = 0.090
def top_uv(r, y, a): return px(1920 + r * math.cos(a) / R * 116, 122 - r * math.sin(a) / R * 116)
def bot_uv(r, y, a): return px(1920 + r * math.cos(a) / R * 116, 366 + r * math.sin(a) / R * 116)
def side_uv(col, y_lo, scale=2600):
    return lambda r, y, a: px(col + (y - y_lo) * scale, 500 + a / (2 * math.pi) * 1270)
lathe(extra, (0, 0, 0), [(0.0, 0.0), (0.086, 0.0)], 40, bot_uv)
lathe(extra, (0, 0, 0), [(0.086, 0.0), (0.090, 0.004)], 40, side_uv(1804, 0.0))
lathe(extra, (0, 0, 0), [(0.090, 0.004), (0.090, 0.019)], 40, side_uv(1820, 0.004))
# dome, seen from above, drawn in plan
lathe(extra, (0, 0, 0), [(0.090, 0.019), (0.0855, 0.0245), (0.078, 0.0262), (0.052, 0.0325), (0.030, 0.0350), (0.0165, 0.0355)], 40, top_uv)
lathe(extra, (0, 0, 0), [(0.0165, 0.0355), (0.0165, BOSS + 0.004)], 20, side_uv(1866, 0.0355))
lathe(extra, (0, 0, 0), [(0.0165, BOSS + 0.004), (0.0125, BOSS + 0.0075), (0.0, BOSS + 0.0075)], 20,
      lambda r, y, a: px(2010 + r * math.cos(a) / 0.0165 * 30, 530 - r * math.sin(a) / 0.0165 * 30))
# push switch on the front of the dome
lathe(extra, (0.012, 0.031, 0.054), [(0.0085, 0.0), (0.0085, 0.0045)], 14, side_uv(1900, 0.0, 3000))
lathe(extra, (0.012, 0.031, 0.054), [(0.0085, 0.0045), (0.005, 0.0055), (0.0048, 0.0095), (0.0, 0.0105)], 14,
      lambda r, y, a: px(2010 + r * math.cos(a) / 0.009 * 30, 610 - r * math.sin(a) / 0.009 * 30))

def spline(pts, per=7):
    Q = np.array([pts[0]] + pts + [pts[-1]], float); out = []
    for i in range(1, len(Q) - 2):
        a, b_, c, d = Q[i - 1:i + 3]
        for k in range(per):
            t = k / per
            out.append(0.5 * (2 * b_ + (c - a) * t + (2 * a - 5 * b_ + 4 * c - d) * t * t + (3 * b_ - a - 3 * c + d) * t ** 3))
    out.append(Q[-2]); return np.array(out)

def tube(out, path, r, seg, vy0, vy1, x0, x1, cap0=1700):
    T = np.gradient(path, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    A = np.cross((0.0, 1.0, 0.0), T[0]); A /= np.linalg.norm(A)
    rings, norms = [], []
    for i, p in enumerate(path):
        A = A - T[i] * (A @ T[i]); A /= np.linalg.norm(A)
        B = np.cross(T[i], A)
        d = [A * math.cos(2 * math.pi * k / seg) + B * math.sin(2 * math.pi * k / seg) for k in range(seg)]
        rings.append([p + v * r for v in d]); norms.append(d)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    uvf = lambda i, k: px(x0 + (x1 - x0) * L[i] / L[-1], vy0 + (vy1 - vy0) * k / seg)
    for i in range(len(path) - 1):
        for k in range(seg):
            q = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            for tri in ((0, 1, 2), (0, 2, 3)):
                t = [q[a] for a in tri]
                add_tris(out, [[rings[a][b_ % seg] for a, b_ in t]], [[norms[a][b_ % seg] for a, b_ in t]], [[uvf(a, b_) for a, b_ in t]])
    for end, i, d in ((0, 0, -T[0]), (1, len(path) - 1, T[-1])):
        c = np.mean(rings[i], 0)
        cu = cap0 + 40 * end
        for k in range(seg):
            add_tris(out, [[c, rings[i][k], rings[i][(k + 1) % seg]]], [[d, d, d]],
                     [[px(cu, 1990), px(cu + 16 * math.cos(2 * math.pi * k / seg), 1990 + 16 * math.sin(2 * math.pi * k / seg)),
                       px(cu + 16 * math.cos(2 * math.pi * (k + 1) / seg), 1990 + 16 * math.sin(2 * math.pi * (k + 1) / seg))]])
    return float(L[-1])

CR = 0.0031
BACK = -0.2695
cord_path = spline([(-0.083, 0.012, -0.010), (-0.094, 0.0105, -0.012), (-0.108, CR, -0.018), (-0.132, CR, -0.052), (-0.128, CR, -0.088), (-0.152, CR + 0.0002, -0.094),
                    (-0.180, CR, -0.060), (-0.196, CR, -0.012), (-0.224, CR, 0.004), (-0.248, CR + 0.0004, -0.028), (-0.2605, CR + 0.001, -0.046), (-0.2668, -0.004, -0.049),
                    (BACK, -0.040, -0.050), (-0.2705, -0.20, -0.034), (-0.2700, -0.40, -0.060), (-0.2702, -0.58, -0.052),
                    (-0.2700, FLOOR + 0.034, -0.070), (-0.2690, FLOOR + CR + 0.001, -0.105), (-0.2680, FLOOR + CR, -0.185), (-0.2700, FLOOR + CR, -0.270)], 6)
cord = dict(P=[], N=[], U=[])
LEN = tube(cord, cord_path, CR, 7, 1830, 1940, 16, 1660)
# strain relief where the cord leaves the base
tube(cord, spline([(-0.0885, 0.012, -0.0103), (-0.098, 0.0098, -0.0135), (-0.106, 0.0050, -0.019)], 3), 0.0047, 9, 1950, 2040, 16, 300, cap0=360)
extra = {k: np.array(v) for k, v in extra.items()}
cord = {k: np.array(v) for k, v in cord.items()}

# ---- the atlas
def down(a, n):
    s = a.shape[0]; yy = ((np.arange(n * 2) + 0.5) / (n * 2) * s).astype(int)
    b_ = a[yy][:, yy]
    return b_.reshape(n, 2, n, 2, 3).mean((1, 3))
alb = np.zeros((RES, RES, 3), np.float32) + 0.2
nrm = np.zeros((RES, RES, 3), np.float32); nrm[:] = (0.5, 0.5, 1.0)
orm = np.zeros((RES, RES, 3), np.float32); orm[:] = (1.0, 0.5, 0.0)
S = 1792
alb[:S, :S] = down(src_map(0, 'albedo'), S); nrm[:S, :S] = down(src_map(0, 'normal'), S); orm[:S, :S] = down(src_map(0, 'orm'), S)

def raster(geoms, dil=6):
    pos = np.zeros((RES, RES, 3), np.float32); no = np.zeros((RES, RES, 3), np.float32); hit = np.zeros((RES, RES), bool)
    for x in geoms:
        for p, n, u in zip(x['P'], x['N'], x['U']):
            q = u * RES
            x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 1, 0); x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 1, RES)
            (ax, ay), (bx, by), (cx, cy) = q
            d = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if abs(d) < 1e-9 or x1 <= x0 or y1 <= y0: continue
            X, Y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
            w0 = ((bx - X) * (cy - Y) - (by - Y) * (cx - X)) / d
            w1 = ((cx - X) * (ay - Y) - (cy - Y) * (ax - X)) / d
            w2 = 1 - w0 - w1
            m = (w0 > -0.02) & (w1 > -0.02) & (w2 > -0.02)
            if not m.any(): continue
            W = np.stack([w0[m], w1[m], w2[m]], 1)
            sub = (slice(y0, y1), slice(x0, x1))
            pos[sub][m] = W @ p; no[sub][m] = W @ n; hit[sub][m] = True
    for _ in range(dil):
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            sh = np.roll(hit, (dy, dx), (0, 1)); m = sh & ~hit
            pos[m] = np.roll(pos, (dy, dx), (0, 1))[m]; no[m] = np.roll(no, (dy, dx), (0, 1))[m]; hit |= m
    return pos, no, hit

pos, no, hit = raster(list(nodes.values()) + [extra, cord])
no /= np.maximum(np.linalg.norm(no, axis=2)[..., None], 1e-6)
_, _, cordhit = raster([cord])

L = build.lin(alb) @ build.LUMA
mx, mn = alb.max(2), alb.min(2)
sat = (mx - mn) / np.maximum(mx, 1e-3)
new_part = np.zeros((RES, RES), bool); new_part[:, S:] = True; new_part[S:, :] = True
col = build.lin(alb).astype(np.float32)
orange = (alb[..., 0] > alb[..., 1] * 1.2) & (sat > 0.42) & ~new_part
red = sstep(0.42, 0.55, sat) * (alb[..., 0] > alb[..., 1] * 1.2) * (~new_part)
medL = float(np.median(L[orange]))
paint_lin = build.lin(np.array((66, 82, 68)) / 255.0).astype(np.float32)        # aged dark green enamel
dm = 0.90 + 0.20 * fbm(pos, 0.11, 5) + 0.12 * (fbm(pos, 0.018, 9) - 0.5)
enamel = paint_lin * (np.clip(L / medL, 0.4, 1.4) ** 0.25 * dm)[..., None]
solid = sstep(0.05, 0.15, L)
rust = build.lin(np.array((74, 58, 46)) / 255.0).astype(np.float32) * (0.7 + 0.6 * vnoise(pos / 0.0015, 3))[..., None]
under = rust + (enamel - rust) * solid[..., None]
col += (under - col) * red[..., None]
rough = orm[..., 1].copy(); metal = orm[..., 2].copy(); ao = orm[..., 0].copy()
rough = np.where(red > 0.5, 0.46 + 0.28 * (fbm(pos, 0.035, 11) - 0.5) + (1 - solid) * 0.2, rough)
metal = np.where(red > 0.5, (1 - solid) * 0.45, metal)
# everything that is not enamel: aged, a little yellow, less bright
other = (~new_part) & (red < 0.5)
col[other] *= np.array((0.66, 0.61, 0.51), np.float32)
rough[other] = np.clip(rough[other] * 1.15 + 0.08, 0, 0.9)

# new parts: the base in the same enamel, the switch black, the cord braided
base_m = new_part.copy(); base_m[S:, :1720] = False
col[base_m] = enamel[base_m] if False else (paint_lin * dm[..., None])[base_m]
rough[base_m] = (0.44 + 0.3 * (fbm(pos, 0.03, 13) - 0.5))[base_m]; metal[base_m] = 0; ao[base_m] = 1
sw = (np.hypot(pos[..., 0] - 0.012, pos[..., 2] - 0.054) < 0.0062) & (pos[..., 1] > 0.0352) & base_m
col[sw] = (0.018, 0.016, 0.014); rough[sw] = 0.32
under_base = base_m & (pos[..., 1] < 0.0006)
col[under_base] = build.lin(np.array((52, 58, 44)) / 255.0); rough[under_base] = 0.95
SC = TEAM + '/hard/surfaces/'
def tile(path, u, v):
    a = build.load_px(path)[..., :3]; n = a.shape[0]
    return a[(np.abs(v) % 1 * n).astype(int) % n, (np.abs(u) % 1 * n).astype(int) % n]
pn = tile(SC + 'Paint001/Paint001_2K-JPG_NormalGL.jpg', (pos[..., 0] + pos[..., 1]) / 0.3, pos[..., 2] / 0.3)
nrm[base_m] = (0.5, 0.5, 1.0) + (pn[base_m] - (0.5, 0.5, 1.0)) * 0.35
# cord and its strain relief
crd = np.zeros((RES, RES), bool); crd[S + 24:, :1760] = True
xx, yy = np.meshgrid(np.arange(RES), np.arange(RES))
along = (xx - 16) / 1644 * LEN; around = (yy - 1830) / 110 * (2 * math.pi * CR)
f_c = tile(SC + 'Fabric030/Fabric030_1K-JPG_Color.jpg', along / 0.06, around / 0.06)
f_n = tile(SC + 'Fabric030/Fabric030_1K-JPG_NormalGL.jpg', along / 0.06, around / 0.06)
fl = build.lin(f_c) @ build.LUMA
braid = 0.75 + 0.25 * np.sign(np.sin((along + around) / 0.0026 * math.pi) * np.sin((along - around) / 0.0026 * math.pi))
brown = build.lin(np.array((58, 44, 34)) / 255.0).astype(np.float32)
col[crd] = (brown * (np.clip(fl / max(float(fl.mean()), 1e-3), 0.5, 1.7) * braid)[..., None])[crd]
rough[crd] = 0.82; metal[crd] = 0; ao[crd] = 1; nrm[crd] = f_n[crd]
boot = crd & (yy >= 1948) & (xx < 320)
col[boot] = (0.022, 0.018, 0.015); rough[boot] = 0.55; nrm[boot] = (0.5, 0.5, 1.0)

# the bulb: frosted glass, no printed words
BULB = np.array(json.load(open(TEAM + '/items/out/' + ITEM + '/parts.json'))['bulb']) + SHIFT
for name, x in nodes.items():
    pass
bulb_uv = (np.zeros((RES, RES), bool))
ys, xs = slice(int(0.788 * S) - 4, S), slice(int(0.527 * S) - 4, int(0.829 * S) + 4)
src1 = down(src_map(2, 'albedo'), S)[ys, xs]; src0 = down(src_map(0, 'albedo'), S)[ys, xs]
bm_ = (np.abs(src1 - src0).max(2) > 0.02) | ((src0.min(2) > 0.93))
sl = (ys, xs)
col[sl][bm_] = build.lin(np.array((214, 208, 190)) / 255.0); rough[sl][bm_] = 0.32; metal[sl][bm_] = 0; nrm[sl][bm_] = (0.5, 0.5, 1.0)

# chips at the joints and on the rims: paint gone down to primer and steel
joints = [PIV['shade'], PIV['arm_upper'], PIV['arm_lower'], np.array((0.0, BOSS + 0.004, 0.0))]
AL = nodes['arm_lower']['P'].reshape(-1, 3); AU = nodes['arm_upper']['P'].reshape(-1, 3)
for Q in (AL, AU):
    joints += [Q[Q[:, 1].argmax()], Q[Q[:, 1].argmin()]]
SP = nodes['shade']['P'].reshape(-1, 3)
far = np.argsort(np.linalg.norm(SP - SP[SP[:, 1].argmax()], axis=1))[-260:]
joints += [SP[i] for i in np.random.default_rng(9).choice(far, 6, replace=False)]
near = np.zeros((RES, RES), np.float32)
for c in joints:
    near = np.maximum(near, 1 - sstep(0.012, 0.045, np.linalg.norm(pos - c.astype(np.float32), axis=2)))
rim = base_m & (np.hypot(pos[..., 0], pos[..., 2]) > 0.083) & (pos[..., 1] > 0.0015)
near = np.maximum(near, rim * 0.75)
paintm = ((red > 0.5) | base_m) & ~sw & ~under_base
chip = paintm * sstep(0.0, 0.03, fbm(pos, 0.006, 23) - (0.76 - 0.20 * near))
chip = np.maximum(chip, paintm * (vnoise(pos / 0.0012, 31) > 0.985 - 0.02 * near))
steel = build.lin(np.array((122, 112, 98)) / 255.0).astype(np.float32)
halo = paintm * sstep(-0.05, 0.0, fbm(pos, 0.006, 23) - (0.76 - 0.20 * near)) * (1 - chip)
col += (enamel * 1.9 - col) * (halo * 0.5)[..., None]
col += (steel - col) * chip[..., None]
rough += (0.42 - rough) * chip; metal += (0.85 - metal) * chip
# handling: rubbed rims, short scratches, rust freckles and a coffee-dark ring on the base
turned = np.stack([pos[..., 0] * 0.8 + pos[..., 2] * 0.6, pos[..., 1], pos[..., 2] * 0.8 - pos[..., 0] * 0.6], -1)
scratch = paintm * (vnoise(turned * np.array((1 / 0.022, 1 / 0.0012, 1 / 0.0009), np.float32), 41) > 0.90) * sstep(0.45, 0.7, fbm(pos, 0.03, 43))
col += (enamel * 2.4 - col) * (scratch * 0.7)[..., None]
rub = paintm * sstep(0.45, 0.75, fbm(pos, 0.028, 47, 4))
col += (enamel * np.array((1.4, 1.34, 1.12), np.float32) - col) * (rub * 0.30)[..., None]
rough += (0.34 - rough) * rub * 0.6
foot = base_m & (pos[..., 1] > 0.001)
freckle = foot * sstep(0.68, 0.76, fbm(pos, 0.0045, 53))
col += (build.lin(np.array((96, 62, 40)) / 255.0).astype(np.float32) - col) * (freckle * 0.7)[..., None]
rough += (0.7 - rough) * freckle
ring = foot * np.exp(-((np.hypot(pos[..., 0] + 0.028, pos[..., 2] - 0.012) - 0.034) / 0.0022) ** 2) * sstep(0.35, 0.55, fbm(pos, 0.02, 57))
col *= (1 - 0.4 * ring)[..., None]
# the reflector is browned by years of heat around the bulb
inner = (~new_part) & (red < 0.5) & (pos[..., 1] > 0.6)
scorch = inner * (1 - sstep(0.02, 0.085, np.linalg.norm(pos - np.array(BULB, np.float32), axis=2))) * (0.6 + 0.8 * fbm(pos, 0.02, 61))
col *= 1 - np.clip(scorch, 0, 1)[..., None] * np.array((0.18, 0.32, 0.52), np.float32)
# dust on what faces up, grime under the hand
up = sstep(0.05, 0.85, no[..., 1]) * hit * ~cordhit
dust = up * (0.50 + 0.30 * sstep(0.35, 0.75, fbm(pos, 0.045, 71, 4)) + 0.22 * (vnoise(pos / 0.0025, 73) - 0.5))
dust = np.maximum(dust, up * (vnoise(pos / 0.0011, 93) > 0.955) * 0.9)
wipe = sstep(0.62, 0.72, fbm(pos, 0.05, 101)) * (pos[..., 1] > 0.6)        # a finger wiped the shade
dust = dust * (1 - 0.75 * wipe)
dcol = build.lin(np.array((150, 142, 126)) / 255.0).astype(np.float32)
dust = np.clip(dust * 0.8, 0, 0.85).astype(np.float32)
col += (dcol - col) * dust[..., None]
rough += (0.93 - rough) * dust; metal *= (1 - dust)

# the pale plastic flex and collar: old brown cloth sleeve, like the cord
A0 = down(src_map(0, 'albedo'), S)
flex = []
for nm, x in nodes.items():
    lab_ = labels(x['P'])
    for l in set(lab_):
        m = lab_ == l
        uv = x['U'][m].mean(1) * RES
        med = np.median(A0[np.clip(uv[:, 1].astype(int), 0, S - 1), np.clip(uv[:, 0].astype(int), 0, S - 1)], 0)
        ext = np.ptp(x['P'][m].reshape(-1, 3), axis=0).max()
        if 0.55 < med.min() < 0.95 and (ext > 0.03 or (nm == 'body' and x['P'][m][..., 1].max() < 0.06)) and not (nm in ('arm_upper', 'arm_lower') and x['P'][m].reshape(-1, 3)[:, 1].ptp() > 0.06 if False else False):
            thin = nm == 'shade' or (nm == 'body' and x['P'][m][..., 1].max() < 0.06) or (nm == 'arm_lower' and int(m.sum()) == 332)
            if thin: flex.append({k: x[k][m] for k in 'PNU'})
print('flex pieces', [len(f['P']) for f in flex])
_, _, fm = raster(flex, 2)
col[fm] = (brown * (0.75 + 0.5 * vnoise(pos / 0.0014, 111))[..., None])[fm]
rough[fm] = 0.8; metal[fm] = 0
alb = build.srgb(np.clip(col, 0.014, 0.80)).astype(np.float32)
orm = np.stack([ao, np.clip(rough, 0.06, 0.96), np.clip(metal, 0, 1)], -1).astype(np.float32)
images = {f'{ITEM}_{k}': build.jpg_bytes(a, 93) for k, a in zip(('albedo', 'normal', 'orm'), (alb, nrm, orm))}
mats = {n: dict(name=n, metal=1.0, rough=1.0, albedo=f'{ITEM}_albedo', normal=f'{ITEM}_normal', orm=f'{ITEM}_orm') for n in (M0, MC)}

def geom(x, m=M0): return dict(P=x['P'], N=x['N'], U=x['U'], M=np.full(len(x['P']), m))
final = {
    'body': build.concat([geom(nodes['body']), geom(extra), geom(cord, MC)]),
    'shade': geom(nodes['shade']), 'arm_upper': geom(nodes['arm_upper']), 'arm_lower': geom(nodes['arm_lower'])}
extras = dict(item=ITEM, license='CC0-1.0', source='Poly Haven desk_lamp_arm_01 (CC0), changed by this project; see provenance')
ORDER = ('body', 'shade', 'arm_upper', 'arm_lower')
files = {}
def put(fn, groups):
    b_ = build.write_glb(f'{OUT}/{fn}', groups, mats, images, extras)
    files[fn] = dict(sha256=hashlib.sha256(b_).hexdigest(), bytes=len(b_), triangles=int(sum(len(x[2]['M']) for x in groups)))
put(f'{ITEM}.glb', [(n, PIV[n], final[n]) for n in ORDER])
for n in ORDER:
    put(f'{ITEM}__{n}.glb', [(n, PIV[n], final[n])])
for lod, ratio in ((1, 0.5), (2, 0.25)):
    gs = []
    for n in ORDER:
        x = final[n]
        parts = [dict({k: x[k][x['M'] == m] for k in 'PNU'} if m == MC else decimate({k: x[k][x['M'] == m] for k in 'PNU'}, ratio, 'l'), _m=m) for m in (M0, MC) if (x['M'] == m).any()]   # the thin cord keeps its triangles: collapsing them folds its map
        gs.append((n, PIV[n], build.concat([geom(p, p['_m']) for p in parts])))
    put(f'{ITEM}_lod{lod}.glb', gs)

# ---- records
OLD = ROOT + '/external/household-items'
rec = TEAM + '/items/out/' + ITEM
r4 = build.r4
oldparts = json.load(open(rec + '/parts.json'))
for p in oldparts['parts']:
    for k in ('handle_point', 'pivot'):
        p[k] = r4(np.array(p[k]) + SHIFT)
oldparts['bulb'] = r4(np.array(oldparts['bulb']) + SHIFT)
json.dump(oldparts, open(f'{OUT}/parts.json', 'w'), indent=1)
allP = np.concatenate([final[n]['P'][final[n]['M'] == M0].reshape(-1, 3) for n in ORDER])
full = np.concatenate([final[n]['P'].reshape(-1, 3) for n in ORDER])
lo, hi = full.min(0), full.max(0)
box = dict(min=r4(allP.min(0)), max=r4(allP.max(0)))
json.dump(dict(item=ITEM, front='+Z', front_is='lit-side', boxes=[box]), open(f'{OUT}/collision.json', 'w'), indent=1)
note = [f'clamp removed; round weighted base 0.180 m across, {BOSS + 0.0075:.3f} m high at the boss, with a push switch, modelled by script; origin now at the underside of the base',
        'enamel repainted a muted dark green; chips at the joints, dust on upper faces, bulb label painted out; one 2048 px atlas',
        f'braided round cord {2 * CR * 1000:.1f} mm, {LEN:.2f} m, from the base over the back edge of a top {TOP_Y} m above the floor; collision box is the lamp without the cord',
        f'shade and lower arm decimated; scan shifted by {r4(SHIFT)} m']
meta = dict(item=ITEM, front='+Z', front_is='lit-side', mount='floor', bulb=oldparts['bulb'], size_m=r4(hi - lo), bounds_min=r4(lo), bounds_max=r4(hi),
            triangles=files[f'{ITEM}.glb']['triangles'], texture_px=RES, materials=[M0, MC], shared_uv_declared=[M0],
            size_note='arm and shade: scan size kept, not verified; base diameter and height: guessed', colliders=[box], files=files, changes=note)
json.dump(meta, open(f'{OUT}/{ITEM}.meta.json', 'w'), indent=1)
prov = json.load(open(rec + '/' + ITEM + '.provenance.json'))
prov['version'] = 'items-desk_lamp_jointed-v2'
prov['changes'] = [c for c in prov['changes'] if not c.startswith(('two-wire', 'origin', 'desk_lamp_arm_01_light'))] + note
prov['bulb'] = oldparts['bulb']
prov['pivotAnchor'] = 'underside of the weighted base, centre; front +Z'
prov['assets'] = {fn[:-4]: dict(path=f'external/household-items/{ITEM}/{fn}', sha256=f['sha256'], bytes=f['bytes'], triangles=f['triangles'],
                             **({'dimensionsM': meta['size_m']} if fn == ITEM + '.glb' else {})) for fn, f in files.items()}
import csv
have = {s['file'] for s in prov['sourceFiles']}
prov['sourceFiles'] = [s for s in prov['sourceFiles'] if not s['file'].startswith('Plastic010')]
for r in csv.DictReader(open(SC + 'manifest.csv')):
    if r['id'] in ('Paint001', 'Fabric030') and any(k in r['file'] for k in ('Color', 'NormalGL')):
        assert hashlib.sha256(open(SC + r['id'] + '/' + r['file'], 'rb').read()).hexdigest() == r['sha256']
        prov['sourceFiles'].append(dict(file=r['file'], url=r['download_url'], page=r['page'], author=r['author'], licence=r['licence'], sha256=r['sha256'], bytes=int(r['bytes']), use='cord braid' if r['id'] == 'Fabric030' else 'base surface'))
prov['generator'] = dict(script='things/dining2/scripts/lamp.py', scriptSha256=hashlib.sha256(open(__file__, 'rb').read()).hexdigest(), blender=bpy.app.version_string)
json.dump(prov, open(f'{OUT}/{ITEM}.provenance.json', 'w'), indent=1)
print('LAMP', meta['size_m'], meta['bounds_min'], meta['bounds_max'], 'bulb', oldparts['bulb'], {k: v['triangles'] for k, v in files.items()})

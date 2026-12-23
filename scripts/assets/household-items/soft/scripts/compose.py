"""Couch maps: scanned CC0 cloth at true size on the panel charts, baked folds, large stains from the generated
colour, wear/dust/pills from the geometry.  compose.py BODY_SCAN CUSHION_SCAN TAG"""
import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from tex import *
RES = 4096
body_id, cush_id, tag = args()
bpy.ops.wm.open_mainfile(filepath=BL + '/low.blend')
me = bpy.data.objects['low'].data
z = np.load(W + '/low.npz'); isl = z['isl']; panel = z['panel']; NAMES = [str(n) for n in z['names']]
nf = len(me.polygons)
co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
lv = np.empty(nf * 3, np.int32); me.loops.foreach_get('vertex_index', lv); lv = lv.reshape(nf, 3)
P = co[lv]
UV = np.empty(nf * 6, np.float32); me.uv_layers[0].data.foreach_get('uv', UV); UV = UV.reshape(nf, 3, 2)
CN = np.array([v.vector[:] for v in me.corner_normals], np.float32).reshape(nf, 3, 3)
A3 = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
u1 = UV[:, 1] - UV[:, 0]; u2 = UV[:, 2] - UV[:, 0]
Au = np.abs(u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]) / 2
ni = isl.max() + 1
k = np.array([math.sqrt(A3[isl == i].sum() / Au[isl == i].sum()) for i in range(ni)], np.float32)  # metres per uv unit

fid, bar = raster(UV, RES)
mask = fid >= 0
f = fid[mask]; b = bar[mask]
pos = (P[f] * b[..., None]).sum(1); nrm = (CN[f] * b[..., None]).sum(1); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
uv = (UV[f] * b[..., None]).sum(1)
tisl = isl[f]; tpan = panel[f]
s = uv[:, 0] * k[tisl]; t = uv[:, 1] * k[tisl]   # metres along weft / warp
n = len(f)
print('texels', n)
def role(*starts):
    ids = [i for i, nm in enumerate(NAMES) if nm.startswith(starts)]
    return np.isin(tpan, ids)
feet = role('foot'); cush = role('seat_', 'back_'); body = ~cush & ~feet

def grid(a):
    g = np.zeros((RES, RES) + a.shape[1:], np.float32); g[mask] = a; return g
# ---- bakes
nb = np.load(W + '/bake_normal.npy').astype(np.float32)[..., :3]
base_n = nb[mask] * 2 - 1
bad = (np.abs(np.linalg.norm(base_n, axis=1) - 1) > 0.2) | (base_n[:, 2] < 0.25)
base_n[bad] = (0, 0, 1); base_n /= np.linalg.norm(base_n, axis=1, keepdims=True)
print('normal bake texels replaced %.3f%%' % (100 * bad.mean()))
ao = np.load(W + '/bake_ao.npy').astype(np.float32)[..., 0]
ao = np.repeat(np.repeat(ao, 2, 0), 2, 1)[mask]
col = np.load(W + '/bake_colour.npy').astype(np.float32)   # linear, 2048
colA = col[..., 3] > 0.5; col = col[..., :3]
small = fid[1::2, 1::2]; smisl = np.where(small >= 0, isl[np.maximum(small, 0)], -1)
colf = dilate(col, colA & (col.sum(-1) > 0.01), 6)
low = blur_islands(colf, smisl, 0.014 / (float(np.median(k)) / 2048))   # about 3 cm across: the invented weave goes
low = np.repeat(np.repeat(low, 2, 0), 2, 1)[mask]
# take baked light out: fit out what follows occlusion and facing
L = np.log(np.maximum(low @ LUMA, 0.01))
use = ~feet
A = np.stack([np.ones(use.sum()), ao[use], nrm[use, 2], np.abs(nrm[use, 1])], 1)
coef = np.linalg.lstsq(A, L[use], rcond=None)[0]
print('baked-light fit (const, occlusion, up, front):', np.round(coef, 3))
fit = coef[1] * ao + coef[2] * nrm[:, 2] + coef[3] * np.abs(nrm[:, 1])
low = low * np.exp(-(fit - fit[use].mean()))[:, None]
med = np.median(low[use], axis=0)
print('cloth median linear', np.round(med, 3))
stain = np.clip(low / med, 0.55, 1.2)
# keep the stains, halve the mottling
stain = 1 + (stain - 1) * 0.75

# ---- wear, from where people sit and lean
def smooth(a, lo_, hi_): x = np.clip((a - lo_) / (hi_ - lo_), 0, 1); return x * x * (3 - 2 * x)
n1 = noise(pos, 0.05, 1); n2 = noise(pos, 0.16, 2); n3 = noise(pos, 0.012, 3); n4 = noise(pos, 0.45, 4)
up = smooth(nrm[:, 2], 0.3, 0.9)
x, y, zz = pos[:, 0], pos[:, 1], pos[:, 2]
arm = role('arm_top') * smooth(nrm[:, 2], 0.0, 0.8) * smooth(0.25 - y, 0.0, 0.25)
seat = role('seat_top') * up * np.exp(-(((np.minimum.reduce([np.abs(x + .575), np.abs(x), np.abs(x - .575)])) / .2) ** 2) - ((y + .2) / .16) ** 2)
seatedge = role('seat_top', 'seat_front') * smooth(-y, 0.22, 0.33) * smooth(zz, 0.3, 0.38)
lean = role('back_face') * np.exp(-((zz - .66) / .14) ** 2) * smooth(-nrm[:, 1], 0.3, 0.9)
wear = np.clip((arm * 1.0 + seat * 0.8 + seatedge * 0.6 + lean * 0.45) * (0.55 + 0.9 * n2), 0, 1)
wear[feet] = 0
dust = smooth(nrm[:, 2], 0.6, 0.95) * smooth(zz, 0.6, 0.72) * (role('back_top', 'rear')) * (0.4 + 0.8 * n1)
dust = np.clip(dust, 0, 1)

# ---- cloth
def scan(slug, atlas_m):
    d = f'{FAB}/{slug}/{slug}'
    import json
    dim = json.load(open(f'{FAB}/ph_fabric.json'))[slug]['dimensions']
    tw, th = dim[0] / 1000, dim[1] / 1000
    ow, oh = int(tw / (atlas_m * 0.75)), int(th / (atlas_m * 0.75))
    C = lin(load(d + '_diff_4k.jpg'))
    lumg = C @ LUMA
    N = load(d + '_nor_gl_4k.jpg') * 2 - 1
    R = load(d + '_rough_4k.jpg'); O = load(d + '_ao_4k.jpg')
    mean = lumg.mean()
    return dict(w=tw, h=th, c=area_down((C / mean).astype(np.float32), ow, oh), l=area_down((lumg / mean)[..., None], ow, oh),
                n=area_down(N.astype(np.float32), ow, oh), r=area_down(R, ow, oh)[..., :1], o=area_down(O, ow, oh)[..., :1])
atlas_m = float(np.median(k)) / RES
print('mm per texel', atlas_m * 1000)
det = np.zeros((n, 3), np.float32); det[:, 2] = 1
lum = np.ones(n, np.float32); rough = np.full(n, 0.9, np.float32); cav = np.ones(n, np.float32)
rng = np.random.default_rng(7)
off = rng.random((ni, 2))
# a slight wobble of the threads so the tile never reads as a grid
sw = s + (noise(pos, 0.11, 8) - 0.5) * 0.006; tw_ = t + (noise(pos, 0.13, 9) - 0.5) * 0.006
for sel, slug in ((body, body_id), (cush, cush_id)):
    sc = scan(slug, atlas_m)
    u = sw[sel] / sc['w'] + off[tisl[sel], 0]; v = tw_[sel] / sc['h'] + off[tisl[sel], 1]
    turn = slug == 'ribbed_corduroy'      # wales run across the cushions, not up them
    if turn:
        u = tw_[sel] / sc['w'] + off[tisl[sel], 0]; v = -sw[sel] / sc['h'] + off[tisl[sel], 1]
    lum[sel] = sample(sc['l'], u, v)[:, 0]
    d_ = sample(sc['n'], u, v)
    det[sel] = np.stack([-d_[:, 1], d_[:, 0], d_[:, 2]], 1) if turn else d_
    r = sample(sc['r'], u, v)[:, 0]; rough[sel] = 0.88 + (r - sc['r'].mean()) * 0.6
    o = sample(sc['o'], u, v)[:, 0]; cav[sel] = 1 - np.clip(sc['o'].mean() - o, 0, 1) * 0.6
# ---- pilling: tiny felted balls where cloth rubs
pill = np.zeros(n, np.float32); px = np.zeros(n, np.float32); py = np.zeros(n, np.float32)
cell = 0.011
gi = np.floor(np.stack([s, t], 1) / cell).astype(np.int64)
h = ((gi[:, 0] * 73856093) ^ (gi[:, 1] * 19349663) ^ (tisl * 83492791)) & 0xffffff
hr = np.random.default_rng(11).random((1 << 16, 4)).astype(np.float32)
r4 = hr[h % (1 << 16)]
dx = s - (gi[:, 0] + 0.2 + 0.6 * r4[:, 0]) * cell; dy = t - (gi[:, 1] + 0.2 + 0.6 * r4[:, 1]) * cell
rad = 0.0012 + 0.0014 * r4[:, 2]
has = (r4[:, 3] < 0.05 + 0.65 * wear) & ~feet
q = np.clip(1 - (dx * dx + dy * dy) / (rad * rad), 0, 1) * has
pill = q
px = dx / rad * q; py = dy / rad * q
# ---- lint and crumbs on the seats, a little lint elsewhere
fleck = np.zeros(n, np.float32); fleckc = np.zeros((n, 3), np.float32)
def specks(count, sel, size, colours, stretch):
    idx = np.flatnonzero(sel)
    for c in rng.choice(idx, count):
        d = pos - pos[c]; near = np.flatnonzero((np.abs(d[:, 0]) < .02) & (np.abs(d[:, 1]) < .02) & (np.abs(d[:, 2]) < .02) & (tisl == tisl[c]))
        a = rng.random() * math.pi; e1 = np.array((math.cos(a), math.sin(a))); sz = size * (0.6 + rng.random())
        ds = s[near] - s[c]; dt = t[near] - t[c]
        al = ds * e1[0] + dt * e1[1]; ac = -ds * e1[1] + dt * e1[0]
        hit = near[(al / (sz * stretch)) ** 2 + (ac / sz) ** 2 < 1]
        fleck[hit] = 0.85; fleckc[hit] = colours[rng.integers(len(colours))]
specks(45, role('seat_top') & (up > 0.7), 0.0009, [(0.42, 0.25, 0.09), (0.5, 0.36, 0.16), (0.22, 0.12, 0.05)], 1.4)
specks(140, (role('seat_top', 'arm_top') & (nrm[:, 2] > 0.3)) | role('seat_front', 'skirt'), 0.0006, [(0.75, 0.73, 0.68), (0.06, 0.05, 0.045), (0.62, 0.5, 0.3)], 9.0)

# ---- colour
# heathered yarn: scan contrast, with warm and cool threads
yarn = np.clip(1 + (lum - 1) * 1.6, 0.45, 1.75)
# nubs and slubs: what a heathered upholstery yarn does at 2-4 mm
nub = noise(np.stack([s * 1.0, t * 1.0, tisl * 0.71], 1).astype(np.float32), 0.0024, 31) - 0.5
slub = noise(np.stack([s * 0.14, t * 1.0, tisl * 0.53], 1).astype(np.float32), 0.0028, 32) - 0.5
yarn = yarn * (1 + nub * 0.5 + slub * 0.35)
tint = noise(np.stack([s, t, tisl * 0.37], 1).astype(np.float32), 0.0035, 21)
alb = med[None, :] * yarn[:, None] * (1 + (tint - 0.5)[:, None] * np.array([0.22, 0.05, -0.2], np.float32))
alb *= stain
alb *= (1 + (n4 - 0.5) * 0.08 + (noise(pos, 0.03, 5) - 0.5) * 0.06)[:, None]
grey = (alb @ LUMA)[:, None]
alb = alb + (grey * np.array([1.0, 0.9, 0.76], np.float32) - alb) * (wear * 0.55)[:, None]   # greyed, soiled by hands
alb *= (1 - 0.14 * wear * (0.6 + 0.8 * n1))[:, None]
alb *= (1 + pill * 0.16)[:, None]
alb = alb + (np.array([0.42, 0.39, 0.33], np.float32) - alb) * (dust * 0.22)[:, None]
alb = alb * (1 - fleck[:, None]) + fleckc * fleck[:, None]
# ---- normal
strength = 2.1 * (1 - 0.35 * wear) * (1 - 0.3 * dust)
d = det.copy(); d[:, :2] *= strength[:, None]
# chenille nubs: the yarn swells every few mm, so raking light finds it
def height(a, b):
    q = np.stack([a, b * 1.6, tisl * 0.71], 1).astype(np.float32)
    return noise(q, 0.0042, 41) * 0.0007 + noise(q, 0.0021, 42) * 0.0003
e = 0.0006
h0 = height(sw, tw_)
relief = np.where(feet, 0, 1 - 0.6 * wear)
d[:, 0] -= (height(sw + e, tw_) - h0) / e * relief
d[:, 1] -= (height(sw, tw_ + e) - h0) / e * relief
d[:, 0] += px * 0.7; d[:, 1] += py * 0.7
d /= np.linalg.norm(d, axis=1, keepdims=True)
nout = rnm(base_n, d)
rough = rough - 0.12 * wear + 0.05 * dust - 0.02 * pill
occ = (1 - 0.45 * (1 - ao)) * cav
# ---- feet: dark worn wood, grain upright
if feet.any():
    wd = f'{ROOT}/pieces/surfaces/weathered_brown_planks/weathered_brown_planks'
    wc = area_down(lin(load(wd + '_diff_4k.jpg')).astype(np.float32), 1024, 1024)
    wn = area_down((load(wd + '_nor_gl_4k.jpg') * 2 - 1).astype(np.float32), 1024, 1024)
    u = (s[feet]) / 1.2 + off[tisl[feet], 0]; v = t[feet] / 1.2 + off[tisl[feet], 1]
    c = sample(wc, u, v); g = (c @ LUMA) / (wc @ LUMA).mean()
    base = np.array([0.052, 0.032, 0.022], np.float32) * np.clip(g, 0.5, 1.6)[:, None]
    # paint rubbed off at the corners and the floor edge
    ax = np.abs(np.abs(x[feet]) - np.median(np.abs(x[feet])))
    rub = (smooth(n3[feet], 0.55, 0.8) * (smooth(0.018 - zz[feet], 0, 0.014) + 0.6 * smooth(np.maximum(np.abs(nrm[feet, 0]), np.abs(nrm[feet, 1])) , 0.55, 0.75) * smooth(0.93 - np.maximum(np.abs(nrm[feet, 0]), np.abs(nrm[feet, 1])), 0, 0.15)))
    rub = np.clip(rub, 0, 1)
    alb[feet] = base + (np.array([0.19, 0.11, 0.055], np.float32) - base) * rub[:, None]
    nn = sample(wn, u, v); nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    nout[feet] = rnm(base_n[feet], nn)
    rough[feet] = 0.42 + 0.3 * rub + (n1[feet] - 0.5) * 0.15
    occ[feet] = 1 - 0.45 * (1 - ao[feet])
alb = np.clip(alb, 0.032, 0.84)
orm = np.stack([np.clip(occ, 0, 1), np.clip(rough, 0.05, 0.97), np.zeros(n)], 1).astype(np.float32)
for name, a, kind in (('albedo', srgb(alb), 'JPEG'), ('normal', nout * 0.5 + 0.5, 'JPEG'), ('orm', orm, 'JPEG')):
    g = dilate(grid(a.astype(np.float32)), mask, 10)
    save(g, f'{W}/{tag}_{name}.jpg', kind, 95 if name != 'normal' else 97)
np.savez(W + f'/{tag}_facts.npz', mm=atlas_m * 1000, albedo_p=np.percentile(alb[~feet] @ LUMA, [1, 50, 99]), rough_p=np.percentile(orm[:, 1], [1, 50, 99]))
print('albedo p1/50/99', np.round(np.percentile(alb[~feet] @ LUMA, [1, 50, 99]), 3), 'rough', np.round(np.percentile(orm[:, 1], [1, 50, 99]), 3))

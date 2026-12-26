"""The CC0 wood-and-leather armchair, aged: one atlas, scuffed and sun-dulled wood, cracked browned leather, dust."""
import bpy, bmesh, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from tex import *
import cloth
from mathutils import Matrix
RES = 4096; tag = 'armchair_wood_leather'
src = ROOT + '/pieces/models/modern_arm_chair_01'
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src + '/modern_arm_chair_01_4k.gltf')
obs = [o for o in bpy.data.objects if o.type == 'MESH']
for o in obs:
    me = o.data = o.data.copy(); me.transform(o.matrix_world); o.parent = None; o.matrix_world = Matrix.Identity(4)
bpy.ops.object.select_all(action='DESELECT')
for o in obs: o.select_set(True)
bpy.context.view_layer.objects.active = obs[0]
if len(obs) > 1: bpy.ops.object.join()
o = obs[0]; me = o.data
co = np.array([v.co[:] for v in me.vertices]); lo, hi = co.min(0), co.max(0)
me.transform(Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])))
bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.triangulate(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
nf = len(me.polygons)
mi = np.array([p.material_index for p in me.polygons]); mnames = [m.name for m in me.materials]
UV0 = np.empty(nf * 6, np.float32); me.uv_layers[0].data.foreach_get('uv', UV0); UV0 = UV0.reshape(nf, 3, 2)
shifted = UV0.copy(); shifted[..., 0] += mi[:, None] * 2.0
me.uv_layers[0].data.foreach_set('uv', shifted.ravel())
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT')
bpy.ops.uv.average_islands_scale(); bpy.ops.uv.pack_islands(rotate=False, margin_method='FRACTION', margin=0.003)
bpy.ops.object.mode_set(mode='OBJECT'); me = o.data
UV = np.empty(nf * 6, np.float32); me.uv_layers[0].data.foreach_get('uv', UV); UV = UV.reshape(nf, 3, 2)
P = np.array([[me.vertices[v].co[:] for v in p.vertices] for p in me.polygons], np.float32)
N = np.array([v.vector[:] for v in me.corner_normals], np.float32).reshape(nf, 3, 3)
A3 = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
u1 = UV[:, 1] - UV[:, 0]; u2 = UV[:, 2] - UV[:, 0]
atlas_m = math.sqrt(A3.sum() / (np.abs(u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]).sum() / 2)) / RES
fid, bar = raster(UV, RES); mask = fid >= 0; f = fid[mask]; b = bar[mask]
pos = (P[f] * b[..., None]).sum(1); nrm = (N[f] * b[..., None]).sum(1); uo = (UV0[f] * b[..., None]).sum(1); n = len(f)
alb = np.zeros((n, 3), np.float32); nor = np.zeros((n, 3), np.float32); orm = np.zeros((n, 3), np.float32); leather = np.zeros(n, bool)
for k, name in enumerate(mnames):
    sel = mi[f] == k; stem = f'{src}/textures/{name}'
    alb[sel] = lin(sample(load(stem + '_diff_4k.jpg'), uo[sel, 0], uo[sel, 1]))
    nor[sel] = sample(load(stem + '_nor_gl_4k.jpg') * 2 - 1, uo[sel, 0], uo[sel, 1])
    orm[sel] = sample(load(stem + '_arm_4k.jpg'), uo[sel, 0], uo[sel, 1])
    if 'pillow' in name: leather[sel] = True
# ---- the back board: the scan's swirling grain is replaced by straight-grained walnut veneer at its real size (1 x 1 m),
# grain level across the board (its long side), stained to the colour the board had; the chair's own wear goes on after
key_ = {}; weld = [key_.setdefault(tuple(np.round(v.co, 4)), i) for i, v in enumerate(me.vertices)]
par_ = list(range(len(me.vertices)))
def find_(a):
    while par_[a] != a: par_[a] = par_[par_[a]]; a = par_[a]
    return a
for p in me.polygons:
    r_ = [find_(weld[v]) for v in p.vertices]
    for x_ in r_[1:]: par_[find_(x_)] = find_(r_[0])
shell = np.array([find_(weld[p.vertices[0]]) for p in me.polygons])
boards = [k for k in np.unique(shell) if np.ptp(P[shell == k][..., 0]) > 0.5 and P[shell == k][..., 2].max() > 0.8 and 'pillow' not in mnames[mi[shell == k][0]]]
assert len(boards) == 1, boards
bf = shell == boards[0]; board = bf[f]
face_n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); big = np.flatnonzero(bf)[np.argmax(np.linalg.norm(face_n[bf], axis=1))]
S_ax = np.array((1.0, 0.0, 0.0), np.float32)
N_ax = face_n[big] / np.linalg.norm(face_n[big]); D_ax = np.cross(N_ax, S_ax).astype(np.float32); D_ax /= np.linalg.norm(D_ax)
if D_ax[2] < 0: D_ax = -D_ax
N_ax = np.cross(S_ax, D_ax)
vd = f'{ROOT}/../earth-online/external/cc0/polyhaven/american_walnut_veneer/american_walnut_veneer'
side_ = np.abs(nrm @ S_ax) > 0.7; endg = np.abs(nrm @ D_ax) > 0.7          # the board's thin edges get their own projection
bs = pos @ S_ax; bt = pos @ D_ax; bd = pos @ N_ax.astype(np.float32)
us_ = np.where(side_, bt, bs); vt_ = np.where(side_ | endg, bd, bt)
b_u = us_[board] / 1.0 + 0.13; b_v = vt_[board] / 1.0 + 0.215
old_mean = alb[board].mean(0)
vc_ = lin(sample(load(vd + '_diff_2k.jpg'), b_u, b_v)); vl_ = vc_ @ LUMA; vl_ = vl_ / vl_.mean()
dark = np.clip(1 - vl_, 0, 1)[:, None]
alb[board] = old_mean * np.clip(1 + (vl_ - 1) * 2.1, 0.5, 1.5)[:, None] * (1 + dark * np.array((0.10, -0.06, -0.14), np.float32))
arm_ = sample(load(vd + '_arm_2k.jpg'), b_u, b_v)
orm[board, 1] = orm[board, 1].mean() + (arm_[:, 1] - arm_[:, 1].mean())
vn_ = sample(load(vd + '_nor_gl_2k.jpg') * 2 - 1, b_u, b_v)
def smooth(a, lo_, hi_): x = np.clip((a - lo_) / (hi_ - lo_), 0, 1); return x * x * (3 - 2 * x)
h = float(P[..., 2].max())
n1 = noise(pos, 0.05, 1); n2 = noise(pos, 0.17, 2); n3 = noise(pos, 0.006, 3); n4 = noise(pos, 0.014, 4)
up = smooth(nrm[:, 2], 0.3, 0.9)
# leather: browned and paled where sat on and leaned on, fine cracks, dull
sat = np.clip(up * np.exp(-((pos[:, 0] / 0.2) ** 2 + ((pos[:, 1] + 0.05) / 0.2) ** 2)) + np.exp(-(((pos[:, 2] - h * 0.8) / 0.13) ** 2 + (pos[:, 0] / 0.2) ** 2)) * smooth(-nrm[:, 1], 0.2, 0.8), 0, 1)
wear = np.clip(sat * (0.55 + 1.1 * n2) + np.clip(n2 - 0.45, 0, 1) * 1.2, 0, 1) * leather
# real grain and cracking: a scanned CC0 worn leather (400 mm square), laid on from three sides
e1_ = P[:, 1] - P[:, 0]; e2_ = P[:, 2] - P[:, 0]
det_ = u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]; det_ = np.where(np.abs(det_) < 1e-12, 1e-12, det_)
T = (e1_ * u2[:, 1:2] - e2_ * u1[:, 1:2]) / det_[:, None]; B = (e2_ * u1[:, 0:1] - e1_ * u2[:, 0:1]) / det_[:, None]
T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9); B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-9)
ld = f'{FAB}/brown_leather/brown_leather'
ow = int(0.4 / (atlas_m * 0.6))
sc_c = lin(load(ld + '_albedo_4k.jpg')) @ LUMA; sc_c = area_down((sc_c / sc_c.mean())[..., None].astype(np.float32), ow, ow)
sc_n = area_down((load(ld + '_nor_gl_4k.jpg') * 2 - 1).astype(np.float32), ow, ow)
w3 = np.abs(nrm) ** 4; w3 /= np.maximum(w3.sum(1, keepdims=True), 1e-9)
grain = np.zeros(n, np.float32); pert = np.zeros((n, 3), np.float32)
for axis, (a_, b_) in enumerate(((1, 2), (0, 2), (0, 1))):
    u_ = pos[:, a_] / 0.4 + axis * 0.37; v_ = pos[:, b_] / 0.4 + axis * 0.19
    grain += w3[:, axis] * sample(sc_c, u_, v_)[:, 0]
    dn = sample(sc_n, u_, v_)
    pert[:, a_] += w3[:, axis] * dn[:, 0]; pert[:, b_] += w3[:, axis] * dn[:, 1]
detail = np.stack([(pert * T[f]).sum(1), (pert * B[f]).sum(1)], 1)
w_ = vn_[:, 0:1] * S_ax + vn_[:, 1:2] * D_ax
nor[board, 0] = (w_ * T[f][board]).sum(1); nor[board, 1] = (w_ * B[f][board]).sum(1); nor[board, 2] = vn_[:, 2]
seat = leather & (pos[:, 2] < h * 0.55)
front_y, side_x, top_z = float(np.percentile(pos[seat, 1], 0.5)), float(np.percentile(np.abs(pos[seat, 0]), 99.5)), float(np.percentile(pos[seat, 2], 99))
front = np.exp(-((pos[:, 1] - front_y) / 0.055) ** 2) * smooth(pos[:, 2], top_z - 0.14, top_z - 0.05)
sides = np.exp(-((np.abs(pos[:, 0]) - side_x) / 0.045) ** 2)
crease = np.clip(front + 0.8 * sides * smooth(-pos[:, 1], -0.2, 0.05) + 0.3 * wear, 0, 1) * leather
crack = smooth(grain, 1.12, 1.55) * np.clip(crease * (0.5 + n2), 0, 1)
lum = (alb @ LUMA)[:, None]
brown = np.array([0.15, 0.078, 0.04], np.float32) * (0.93 + 0.14 * n4)[:, None]
L = leather[:, None]
alb = np.where(L, alb * 1.3 + np.array([0.03, 0.018, 0.01], np.float32) * (0.6 + 0.8 * n1)[:, None], alb)
alb += (brown - alb) * np.clip(wear * 1.1, 0, 0.9)[:, None]
alb *= np.where(leather, np.clip(1 + (grain - 1) * (0.25 + 0.45 * crease), 0.75, 1.5), 1.0)[:, None]
alb += (np.array([0.24, 0.15, 0.085], np.float32) - alb) * (crack * 0.7)[:, None]     # finish gone in the cracks
# wood: finish rubbed pale on top of the arms and at the feet, small dents and scratches
rub = (~leather) * np.clip(up * smooth(pos[:, 2], h * 0.45, h * 0.62) * smooth(-pos[:, 1], -0.1, 0.3) * (0.4 + 1.2 * n1) + smooth(0.09 - pos[:, 2], 0, 0.08) * smooth(n1, 0.45, 0.75), 0, 1)
alb += (lum * np.array([2.0, 1.6, 1.15], np.float32) - alb) * (rub * 0.5)[:, None]
scr = smooth(noise(pos * np.array([1, 0.08, 1], np.float32), 0.0016, 6), 0.78, 0.86) * (~leather) * smooth(n2, 0.4, 0.7)
alb *= (1 + 0.5 * scr)[:, None]
# the board's top edge and corners: finish worn through to paler wood where hands pull the chair out
bt0, bt1 = float(bt[board].min()), float(bt[board].max())
vb_ = P[bf].reshape(-1, 3); vt2 = vb_ @ D_ax
lo_x = [vb_[vt2 < bt0 + 0.03, 0].min(), vb_[vt2 > bt1 - 0.03, 0].min()]; hi_x = [vb_[vt2 < bt0 + 0.03, 0].max(), vb_[vt2 > bt1 - 0.03, 0].max()]
k_ = np.clip((bt - bt0) / (bt1 - bt0), 0, 1)
d_top = bt1 - bt; d_side = np.minimum(bs - (lo_x[0] + (lo_x[1] - lo_x[0]) * k_), (hi_x[0] + (hi_x[1] - hi_x[0]) * k_) - bs)
ragged = 0.5 + 1.1 * noise(pos, 0.035, 31) * (0.6 + 0.8 * noise(pos, 0.009, 32))
top_w = smooth(0.016 * ragged - d_top, -0.006, 0.006)
corner_w = np.exp(-((d_top / 0.045) ** 2 + (d_side / 0.035) ** 2)) * ragged
side_w = smooth(0.005 * ragged - d_side, -0.003, 0.003) * 0.55
edge_w = np.clip(np.maximum(np.maximum(top_w, corner_w), side_w), 0, 1) * board
alb += ((alb @ LUMA)[:, None] * np.array([2.3, 1.75, 1.25], np.float32) - alb) * (edge_w * 0.75)[:, None]
rub = np.maximum(rub, edge_w * 0.8)
dust = up * (0.3 + 0.8 * noise(pos, 0.09, 7)) * np.where(leather, 1 - 0.8 * sat, 1.0)
alb += (np.array([0.2, 0.18, 0.15], np.float32) - alb) * (dust * 0.12)[:, None]
rng = np.random.default_rng(23)
gather = (np.exp(-((pos[:, 1] - np.percentile(pos[seat, 1], 88)) / 0.035) ** 2) + 0.6 * sides + 0.04) * (leather & (up > 0.3) & (pos[:, 2] < h * 0.55))
cover, dark = cloth.lint(pos[:, 0], pos[:, 1], gather, rng, 12, atlas_m)
alb = cloth.add_lint(alb, cover, dark, 0.4)
rough = orm[:, 1] + np.where(leather, 0.08 - 0.1 * wear + 0.2 * crack, 0.06 + 0.2 * rub) + dust * 0.15
nor[:, :2] *= np.where(leather, 1 - 0.3 * wear, 1.0)[:, None]
nor[:, :2] += np.where(leather[:, None], detail * (0.45 + 0.85 * crease)[:, None], 0)
nor /= np.linalg.norm(nor, axis=1, keepdims=True)
orm = np.stack([orm[:, 0], np.clip(rough, 0.06, 0.96), np.zeros(n)], 1).astype(np.float32)
cloth.write_maps(tag, mask, alb, nor, orm, RES)
for p in me.polygons: p.material_index = 0
o.name = tag; me.materials.clear(); me.materials.append(bpy.data.materials.new(tag))
for x in [x for x in bpy.data.objects if x is not o]: bpy.data.objects.remove(x)
bpy.ops.wm.save_as_mainfile(filepath=f'{BL}/{tag}.blend', compress=True)
co = np.array([v.co[:] for v in me.vertices]); print(tag, 'size', np.round(np.ptp(co, axis=0), 3), 'tris', nf, 'mm per texel', atlas_m * 1000, mnames)

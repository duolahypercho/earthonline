s = open('chair.py').read()
def sub(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
sub("    if 'pillow' in name: leather[sel] = True\n", """    if 'pillow' in name: leather[sel] = True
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
""")
# tangent frames exist only further down: lay the veneer normal in once they do
sub("detail = np.stack([(pert * T[f]).sum(1), (pert * B[f]).sum(1)], 1)\n", """detail = np.stack([(pert * T[f]).sum(1), (pert * B[f]).sum(1)], 1)
w_ = vn_[:, 0:1] * S_ax + vn_[:, 1:2] * D_ax
nor[board, 0] = (w_ * T[f][board]).sum(1); nor[board, 1] = (w_ * B[f][board]).sum(1); nor[board, 2] = vn_[:, 2]
""")
sub("dust = up * (0.3", """# the board's top edge and corners: finish worn through to paler wood where hands pull the chair out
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
dust = up * (0.3""")
open('chair.py', 'w').write(s)
s = open('items_cfg.py').read()
sub("fabrics=['brown_leather'], front_is", "fabrics=['brown_leather'], extern=['american_walnut_veneer'], front_is")
sub("strongest at the seat front and arm sides; wood rubbed; dust and lint'])", "strongest at the seat front and arm sides; wood rubbed; dust and lint',\n             'back board: straight-grained CC0 walnut veneer scan at its real size, grain level, finish worn at the top edge and corners'])")
open('items_cfg.py', 'w').write(s)
s = open('export.py').read()
sub("for p in c.get('local', []):", """for slug in c.get('extern', []):                                # scans kept in the repository's external/cc0
    who = {'american_walnut_veneer': 'Jenelle van Heerden'}[slug]
    for m_ in ('diff', 'nor_gl', 'arm'):
        p = f'{ROOT}/../earth-online/external/cc0/polyhaven/{slug}/{slug}_{m_}_2k.jpg'; b = open(p, 'rb').read()
        src_files.append(dict(file=f'external/cc0/polyhaven/{slug}/{slug}_{m_}_2k.jpg', author=who, page=f'https://polyhaven.com/a/{slug}', licence='CC0-1.0', sha256=hashlib.sha256(b).hexdigest(), bytes=len(b)))
for p in c.get('local', []):""")
open('export.py', 'w').write(s)

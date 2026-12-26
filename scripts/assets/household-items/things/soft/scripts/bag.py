"""bag_cloth_slumped: a canvas shopping bag slumped on the floor with a rolled newspaper leaning out of it."""
import bpy, os, sys, math
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from clothlib import *
RES = 2048
W_, D_, HB = 0.40, 0.17, 0.40
H = 0.0198

def rrect(a, w, d, r=0.035):
    """point at arc length a round a rounded rectangle, starting at back middle... front face runs a in [0, w]."""
    sw, sd = w - 2 * r, d - 2 * r; q = math.pi * r / 2
    segs = [sw, q, sd, q, sw, q, sd, q]; L = sum(segs); a = a % L
    k = 0
    while a > segs[k]: a -= segs[k]; k += 1
    t = a / segs[k]
    if k == 0: return (-sw / 2 + a, -d / 2)
    if k == 2: return (w / 2, -sd / 2 + a)
    if k == 4: return (sw / 2 - a, d / 2)
    if k == 6: return (-w / 2, sd / 2 - a)
    cx, cy = {1: (sw / 2, -sd / 2), 3: (sw / 2, sd / 2), 5: (-sw / 2, sd / 2), 7: (-sw / 2, -sd / 2)}[k]
    a0 = {1: -90, 3: 0, 5: 90, 7: 180}[k]; th = math.radians(a0 + 90 * t)
    return (cx + r * math.cos(th), cy + r * math.sin(th))

def line(a, b, h=H): return np.linspace(a, b, max(2, int(round(abs(b - a) / h)) + 1))
PER = 2 * (W_ - 0.07) + 2 * (D_ - 0.07) + 2 * math.pi * 0.035
c = Cloth()
us = line(0, PER); vs = line(0, HB)
def body_pos(u, v):
    k = v / HB
    x, y = rrect(u, W_ * (1 - 0.05 * k), D_ * (1 + 0.15 * math.sin(math.pi * k)))
    wob = 0.012 * math.sin(u * 31 + v * 17) * k
    return (x + wob, y + 0.085 * k ** 1.6 + wob * 0.5, 0.006 + v * (1 - 0.07 * k))
S = c.sheet(us, vs, body_pos, chart=0, kind=0)
# bottom: a grid whose rim is sewn to the tube
bu = line(-W_ / 2, W_ / 2, 0.022); bv = line(-D_ / 2, D_ / 2, 0.022)
B = c.sheet(bu, bv, lambda x, y: (x * 0.97, -y * 0.97, 0.004), rest=lambda x, y: (x, -y), chart=1, kind=1)
pairs = [(S[j, 0], S[j, -1]) for j in range(len(vs))]
rimv = [B[0, i] for i in range(len(bu))] + [B[j, -1] for j in range(len(bv))] + [B[-1, i] for i in range(len(bu))] + [B[j, 0] for j in range(len(bv))]
X = np.array(c.X)
for b in set(int(v) for v in rimv):
    d = np.linalg.norm(X[S[0]] - X[b], axis=1); pairs.append((S[0, int(d.argmin())], b))
new, root = c.weld(pairs)
print('verts', len(c.X), 'tris', len(c.T))

# what is inside keeps the bottom full
ELL = [((-0.045, 0.0, 0.085), (0.125, 0.070, 0.085)), ((0.085, 0.012, 0.062), (0.095, 0.068, 0.066))]
NA, NB = np.array((0.035, 0.018, 0.045)), np.array((0.175, -0.030, 0.485))
NR = 0.033
def extra(x):
    moved = np.zeros(len(x), bool)
    for c_, r in ELL:
        q = (x - c_) / r; l = np.linalg.norm(q, axis=1); m = l < 1
        x[m] = np.array(c_) + q[m] / np.maximum(l[m], 1e-9)[:, None] * r; moved |= m
    e = NB - NA; t = np.clip((x - NA) @ e / (e @ e), 0, 1); d = x - NA - t[:, None] * e; l = np.linalg.norm(d, axis=1)
    m = l < NR + 0.005
    x[m] += d[m] / np.maximum(l[m], 1e-9)[:, None] * (NR + 0.005 - l[m])[:, None]; moved |= m
    return moved
project = boxes_project([], 0.0, friction=0.7, floor=0.004, extra=extra)
Xi = np.array(c.X)
mem = np.where((Xi[:, 2] < 0.41), 0.0022 * (1 - np.clip(Xi[:, 2] / 0.55, 0, 1)), 0.0005)
c.settle(project, steps=1500, bend=0.45, thick=0.007, iters=4, memory=mem)
c.smooth(0.2, 1, project)
# the printed face lies flatter than the rest, so the words can be read
x = np.array(c.X); T = np.array(c.T); K = np.array(c.kind)
e2 = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
rest_u = np.zeros(len(x));
for tri, r, k in zip(c.T, c.R, c.kind):
    if k == 0:
        for v, q in zip(tri, r): rest_u[v] = q[0]
face = (np.abs(rest_u - (W_ - 0.07) / 2) < 0.14) & (x[:, 2] > 0.04) & (x[:, 2] < 0.32) & (x[:, 1] < 0.0)
for _ in range(18):
    acc = np.zeros_like(x); cnt = np.zeros(len(x))
    np.add.at(acc, e2[:, 0], x[e2[:, 1]]); np.add.at(acc, e2[:, 1], x[e2[:, 0]]); np.add.at(cnt, e2[:, 0], 1); np.add.at(cnt, e2[:, 1], 1)
    x[face] += (acc[face] / cnt[face][:, None] - x[face]) * 0.3
c.X = list(x)

# ---------------- flat webbing handles, 25 x 2 mm, box-stitched on ----------------
BODY = np.array(c.X)
def at(u, v):
    """the settled point of the body at pattern (u, v)."""
    j = int(np.argmin(np.abs(vs - v))); i = int(np.argmin(np.abs(us - u)))
    return BODY[new[root[int(S0_grid[j, i])]]]
S0_grid = S
def strap(face_u, out, phi1, Lh, chart):
    ua, ub = face_u - 0.075, face_u + 0.075
    if at(ua, HB)[0] > at(ub, HB)[0]: ua, ub = ub, ua
    path = []; nrm_ = []
    patch = 0.052
    for k in range(4):                                       # up the face, sewn down
        v = HB - patch + patch * k / 4
        path.append(at(ua, v) + np.array((0, out * 0.0045, 0))); nrm_.append((0, out, 0))
    A, B = at(ua, HB) + np.array((0, out * 0.0045, 0.002)), at(ub, HB) + np.array((0, out * 0.0045, 0.002))
    n = 22
    for k in range(n + 1):
        t = k / n
        l = Lh * math.sin(math.pi * t) ** 0.6
        q = np.linspace(0, l, 30); phi = phi1 * q / Lh
        dy = out * np.trapezoid(np.sin(phi), q); dz = np.trapezoid(np.cos(phi), q)
        base = A * (1 - t) + B * t
        ph = phi1 * l / Lh
        path.append(base + np.array((-0.014 * math.sin(2 * math.pi * t), dy, dz)))
        nrm_.append((0, out * math.cos(ph), -math.sin(ph)))
    for k in range(1, 5):
        v = HB - patch * k / 4
        path.append(at(ub, v) + np.array((0, out * 0.0045, 0))); nrm_.append((0, out, 0))
    path = np.array(path); nrm_ = np.array(nrm_, float)
    path[:, 2] = np.maximum(path[:, 2], 0.012)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    ring = []
    for i in range(len(path)):
        tan = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]; tan /= np.linalg.norm(tan)
        nn = nrm_[i] - tan * (nrm_[i] @ tan); nn /= np.linalg.norm(nn)
        wd = np.cross(nn, tan); wd /= np.linalg.norm(wd)
        ring.append([path[i] + wd * a * 0.0125 + nn * b * 0.001 for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1), (-1, 1))])
    across = [0.0, 0.025, 0.027, 0.052, 0.054]
    c.sheet(arc, across, lambda l, w: ring[int(np.argmin(np.abs(arc - l)))][across.index(w)], chart=chart, kind=2)
    return float(arc[-1])
SLEN = [strap((W_ - 0.07) / 2, -1, math.radians(160), 0.15, 2), strap((W_ - 0.07) / 2 + (W_ - 0.07) + (D_ - 0.07) + math.pi * 0.035, 1, math.radians(100), 0.17, 3)]

# ---------------- newspaper: one sheet rolled loosely ----------------
e_ax = NB - NA; e_ax = e_ax / np.linalg.norm(e_ax)
a1 = np.cross(e_ax, (0, 1, 0)); a1 /= np.linalg.norm(a1); a2 = np.cross(e_ax, a1)
nth, nl, turns, PL = 30, 6, 1.75, 0.43
pts = []
for i in range(nth + 1):
    k = i / nth; th = k * turns * 2 * math.pi + 2.3
    r = NR * (0.62 + 0.38 * k) + 0.0006 * math.sin(th * 3)
    pts.append((a1 * math.cos(th) + a2 * math.sin(th)) * r)
pts = np.array(pts)
arcp = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
pw, ph = float(arcp[-1]), PL
def paper_pos(a, b):
    i = int(np.argmin(np.abs(arcp - a))); t = b / PL
    skew = 0.016 * (i / nth) * (1 if t > 0.99 else 0.3) if (t < 0.01 or t > 0.99) else 0.0
    bulge = 1.0 + 0.07 * math.sin(math.pi * t) + (0.10 * (i / nth) if t > 0.99 else 0)
    return NA + e_ax * (0.012 + t * PL + skew) + pts[i] * bulge
c.sheet(arcp, np.linspace(0, PL, nl + 1), paper_pos, chart=9, kind=3)

o, info = to_object(c, 'bag')
rim(o, 0.007, kinds=(0, 1))
me = o.data; me.update()
bpy.context.view_layer.update()
vao = vertex_ao(o)
d = texels(o, info, RES, vao)
s, t, pos, kind = d['s'], d['t'], d['pos'], d['kind']
n = len(s)
# paper chart: s round the roll, t along it
paper = kind == 3
lum, nor_s, sw, sh = scan('rough_linen')
lum2, nor2, sw2, sh2 = scan('hessian_380')
det = sample(nor2, s / sw2 * 1.7, t / sh2 * 1.7).astype(np.float32)
weave = np.clip(1 + (sample(lum2, s / sw2 * 1.7, t / sh2 * 1.7) - 1) * 0.30, 0.7, 1.3)
nrm = det * (1, 1, 1); nrm[:, :2] *= 0.7
e = 0.004
for cell, amp, seed in ((0.06, 0.30, 31), (0.022, 0.18, 33), (0.008, 0.06, 35)):
    g0 = noise3(pos, cell, seed); gx = noise3(pos + (e, 0, 0), cell, seed) - g0; gz = noise3(pos + (0, 0, e), cell, seed) - g0
    nrm[:, 0] += gx / e * cell * amp; nrm[:, 1] += gz / e * cell * amp
alb = np.ones((n, 3), np.float32) * np.array((0.46, 0.39, 0.27), np.float32) * weave[:, None]
alb *= (0.88 + 0.24 * noise3(pos, 0.11, 13))[:, None]
dirt = np.clip(sm(0.10 - pos[:, 2], 0.0, 0.10) * (0.3 + noise3(pos, 0.03, 14)) + sm(noise3(pos, 0.06, 15), 0.62, 0.92) * 0.3, 0, 1)
alb *= 1 - dirt[:, None] * np.array((0.38, 0.45, 0.55))
rough = np.ones(n) * 0.9
# printing on the front, worn
res_t = 1024
span = (0.40, 0.40)
def px(x): return x / span[0] * res_t
ink = text_cover(res_t, res_t, [
    ('SUNDAY', px(0.2), px(0.215), px(0.050), f'{ROOT}/hard/fonts/Oswald.ttf', px(0.27), True),
    ('GROWERS MARKET', px(0.2), px(0.260), px(0.024), f'{ROOT}/hard/fonts/Oswald.ttf', px(0.27), True),
    ('bring your own bag', px(0.2), px(0.303), px(0.018), f'{ROOT}/hard/fonts/Caveat.ttf', px(0.24), True)])
front_u = s - ((W_ - 0.07) / 2 - 0.2)          # chart u measured from the front middle
m = (kind == 0) & (front_u > 0) & (front_u < 0.40) & (t > 0) & (t < 0.40)
cov = np.zeros(n)
cov[m] = ink[np.clip(((0.40 - t[m]) / 0.40 * res_t).astype(int), 0, res_t - 1), np.clip((front_u[m] / 0.40 * res_t).astype(int), 0, res_t - 1)]
crack = sm(noise3(pos, 0.004, 21), 0.68, 0.85) * 0.55 + sm(noise3(pos, 0.05, 22), 0.62, 0.85) * 0.25
cov = cov * np.clip(1 - crack, 0, 1) * 0.85
alb += (np.array((0.045, 0.10, 0.065)) - alb) * cov[:, None]
# straps and seams
strap = kind == 2
alb[strap] *= 0.82
nrm[strap] = (0, 0, 1)
nrm[strap, 1] = 0.35 * np.cos(2 * math.pi * t[strap] / 0.0035); nrm[strap, 0] = 0.2 * np.cos(2 * math.pi * s[strap] / 0.0028)
nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True)
seam = ((kind == 0) & ((np.abs(t - HB + 0.028) < 0.0014) | (np.abs(t - 0.008) < 0.002)))
alb[seam] *= 0.6
for chart_, length in ((2, SLEN[0]), (3, SLEN[1])):
    for end in (s, length - s):
        here = strap & (d['chart'] == chart_) & (end < 0.050) & (t < 0.025)
        a_, b_ = end - 0.026, t - 0.0125
        box = (((np.abs(np.abs(a_) - 0.020) < 0.0008) & (np.abs(b_) < 0.0100)) | ((np.abs(np.abs(b_) - 0.0100) < 0.0008) & (np.abs(a_) < 0.020))
               | ((np.abs(np.abs(b_) - np.abs(a_) * 0.5) < 0.0009) & (np.abs(a_) < 0.020)))
        alb[here & box] *= 0.45
alb[(kind == 0) & (t > HB - 0.028)] *= 0.93
# newspaper
if paper.any():
    a, b = s[paper], t[paper]                    # a round, b along the roll
    res_w, res_h = 2048, 1536
    ws, hs = max(pw, 0.36), 0.44
    col = lambda x: x / ws * res_w
    items = [('THE HARBOR LEDGER', col(0.015), res_h * (0.44 - 0.398) / 0.44, col(0.016), f'{ROOT}/hard/fonts/EBGaramond.ttf', col(ws - 0.04), False),
             ('Council delays vote on library hours', col(0.015), res_h * (0.44 - 0.352) / 0.44, col(0.012), f'{ROOT}/hard/fonts/LibreFranklin.ttf', col(ws - 0.04), False)]
    rg = np.random.default_rng(8)
    words = 'the of and city said would new for plan school water street year county on in board week park bus rent open house work may residents'.split()
    for cx in np.arange(0.015, ws - 0.05, 0.062):
        for yy in np.arange(0.330, 0.012, -0.0052):
            if rg.random() < 0.07: continue
            line_ = ' '.join(rg.choice(words, 9))
            items.append((line_, col(cx), res_h * (0.44 - yy) / 0.44, col(0.0031), f'{ROOT}/hard/fonts/EBGaramond.ttf', col(0.057), False))
    ink = text_cover(res_w, res_h, items)
    cv = ink[np.clip(((0.44 - b) / 0.44 * res_h).astype(int), 0, res_h - 1), np.clip((a / ws * res_w).astype(int), 0, res_w - 1)]
    pa = np.ones((len(a), 3)) * np.array((0.50, 0.47, 0.39)) * (0.92 + 0.14 * noise3(pos[paper], 0.05, 41))[:, None]
    photo = (a > 0.075) & (a < 0.185) & (b > 0.20) & (b < 0.33)
    cv[photo] = 0.25 + 0.55 * noise3(pos[paper][photo], 0.012, 43)
    pa += (np.array((0.06, 0.058, 0.055)) - pa) * np.clip(cv * 1.3, 0, 0.9)[:, None]
    fold = sm(1 - np.abs(b - 0.215) / 0.004, 0, 1)
    pa *= (1 - 0.18 * fold)[:, None]
    alb[paper] = pa
    pn = np.zeros((len(a), 3)); pn[:, 2] = 1
    pn[:, 0] = (noise3(pos[paper], 0.012, 45) - 0.5) * 0.5; pn[:, 1] = (noise3(pos[paper], 0.012, 46) - 0.5) * 0.5 + 0.4 * fold * np.sign(b - 0.215)
    nrm[paper] = pn; rough[paper] = 0.82
ao = d['ao']; occ = np.clip(0.5 + 0.6 * ao, 0, 1)
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
# paper chart is turned: its rows run round the roll in UV x = along
maps = write_maps('bag', d, RES, alb, nrm, rough, occ)
# origin: middle of the footprint on the floor
co = np.array([v.co[:] for v in o.data.vertices])
low = co[co[:, 2] < 0.08]
mid = (low[:, :2].min(0) + low[:, :2].max(0)) / 2
for v in o.data.vertices: v.co.x -= mid[0]; v.co.y -= mid[1]
lay_on_floor(o)
co = np.array([v.co[:] for v in o.data.vertices])
print('bag min', np.round(co.min(0), 3), 'max', np.round(co.max(0), 3))
material(o, maps)
low = co[co[:, 2] < 0.2]
write_item('bag_cloth_slumped', o, maps, title='Canvas shopping bag slumped on the floor, a rolled newspaper in it',
           sources=fabric_files('hessian_380') + [dict(path=f'{ROOT}/hard/fonts/{f}', author='Google Fonts (OFL)', licence='OFL-1.1', page='https://github.com/google/fonts') for f in ('Oswald.ttf', 'Caveat.ttf', 'EBGaramond.ttf', 'LibreFranklin.ttf')],
           scripts=['bag.py', 'clothlib.py', 'lib.py', 'glbw.py', 'uvlib.py'], double=True,
           boxes=[((float(low[:, 0].min()), float(low[:, 1].min()), 0), (float(low[:, 0].max()), float(low[:, 1].max()), float(co[:, 2].max())))],
           changes=['bag, straps settled by cloth simulation; newspaper roll built from a spiral sheet', 'printing, newsprint (invented words), dirt and creases drawn by script; hessian scan for the canvas grain'],
           extra_meta=dict(material='bag_canvas', origin='floor, middle of the footprint'))

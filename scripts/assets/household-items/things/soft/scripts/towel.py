"""towel_dish_on_hook (thin checked cotton on one hook) and towel_hand_crumpled (terry, dropped on a flat top).
towel.py dish|hand"""
import bpy, os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from clothlib import *
which = args()[0]
RES = 2048
def line(a, b, h): return np.linspace(a, b, max(2, int(round(abs(b - a) / h)) + 1))
rng = np.random.default_rng(12)

def tube_along(c, path, radius, sides, chart, kind):
    path = np.array(path); arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    ring = []
    for i in range(len(path)):
        t = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]; t /= np.linalg.norm(t)
        a = np.cross(t, (1, 0, 0)); a /= np.linalg.norm(a); b = np.cross(t, a)
        r = radius(i / (len(path) - 1))
        ring.append([path[i] + (a * math.cos(2 * math.pi * k / sides) + b * math.sin(2 * math.pi * k / sides)) * r for k in range(sides + 1)])
    around = [2 * math.pi * 0.005 * k / sides for k in range(sides + 1)]
    c.sheet(list(arc), around, lambda l, w: ring[int(np.argmin(np.abs(arc - l)))][around.index(w)], chart=chart, kind=kind)

c = Cloth()
if which == 'dish':
    WD, LN, H = 0.46, 0.63, 0.0185
    xs = line(-WD / 2, WD / 2, H); ss = line(0, LN, H)
    def start(x, s):
        k = 0.22 + 0.78 * min(1, s / 0.42)           # gathered at the loop, opening downward
        return (x * k, -0.030 - 0.022 * math.sin(x * 46 + 0.6) * min(1, s / 0.1) - 0.008 * math.sin(x * 19 + s * 9), -0.028 - s * 0.99 - 0.02 * abs(x) / WD)
    G = c.sheet(xs, ss, start)
    mid = len(xs) // 2
    pins = [int(G[0, mid + d]) for d in (-1, 0, 1)]
    for d, p in zip((-1, 0, 1), pins): c.X[p] = np.array((d * 0.007, -0.030, -0.026 - abs(d) * 0.002))
    for d in (-3, -2, 2, 3):
        p = int(G[0, mid + d]); pins.append(p); c.X[p] = np.array((d * 0.006, -0.026 - (abs(d) == 2) * 0.012, -0.036 - (abs(d) - 1) * 0.006))
    def project(x, prev):
        m = x[:, 1] > -0.006; x[m, 1] = -0.006; prev[m] += (x[m] - prev[m]) * 0.5
    c.settle(project, pins=pins, steps=1500, bend=0.16, thick=0.008, iters=5)
    c.smooth(0.2, 1, project)
    X = np.array(c.X); X[:, 1] -= 0.0025 * np.sin(noise3(X, 0.05, 2) * 14) * sm(-X[:, 2], 0.05, 0.2); project(X, X.copy()); c.X = list(X)
    n_cloth = len(c.T)
    # the hanging loop and a white enamel hook on a round foot
    loop = [(0.011 * math.cos(a), -0.030 + 0.004 * math.cos(a), -0.012 + 0.020 * math.sin(a)) for a in np.linspace(-1.35, math.pi + 1.35, 14)]
    tube_along(c, loop, lambda t: 0.0021, 5, 5, 2)
    hook = [(0, -0.002, 0.004), (0, -0.016, 0.001), (0, -0.028, -0.005), (0, -0.038, -0.003), (0, -0.043, 0.006), (0, -0.043, 0.017)]
    tube_along(c, hook, lambda t: 0.0042 if t < 0.95 else 0.0052, 8, 6, 1)
    seg = 14; radii = [0.019, 0.017, 0.010, 0.0005]; depth = [0.0, -0.005, -0.0065, -0.0065]
    ang = [2 * math.pi * 0.018 * k / seg for k in range(seg + 1)]; rr = [0, 0.006, 0.013, 0.023]
    c.sheet(ang, rr, lambda a, r: ((radii[rr.index(r)]) * math.cos(a / 0.018), depth[rr.index(r)], 0.004 + radii[rr.index(r)] * math.sin(a / 0.018)), chart=7, kind=1)
else:
    WD, LN, H = 0.30, 0.46, 0.0158
    xs = line(-WD / 2, WD / 2, H); ss = line(0, LN, H)
    def start(x, s):
        u = x / (WD / 2); v = s / LN * 2 - 1
        px = x * 0.72 + 0.022 * math.sin(v * 5.1 + 0.4); py = v * LN / 2 * 0.52 + 0.022 * math.sin(u * 3.3 + v * 2)
        pz = 0.028 + 0.028 * math.sin(v * 5.6 + u * 1.4 + 0.3) + 0.008 * math.sin(u * 4.0 - v * 2.0 + 1.0) + 0.016 * max(0, u * v)
        return (px, py, max(0.004, pz))
    c.sheet(xs, ss, start)
    project = boxes_project([], 0.0, friction=0.75, floor=0.0035)
    def squeeze(x, prev):
        project(x, prev)
        m = np.abs(x[:, 0]) > 0.140; x[m, 0] = np.sign(x[m, 0]) * 0.140
        m = np.abs(x[:, 1]) > 0.112; x[m, 1] = np.sign(x[m, 1]) * 0.112
        m = x[:, 2] > 0.042; x[m, 2] = 0.042
    c.settle(squeeze, steps=1100, bend=0.55, thick=0.012, iters=4)
    c.smooth(0.3, 4, squeeze)
    n_cloth = len(c.T)
    orient(c)
    solidify(c, 0.0052, soften=4)
    X = np.array(c.X); X[:, 2] += 0.0 - X[:, 2].min(); c.X = list(X)
o, info = to_object(c, 'towel')
if which == 'dish':
    rim(o, 0.004, kinds=(0,))
me = o.data; me.update()
print('tris', len(me.polygons))
vao = vertex_ao(o)
d = texels(o, info, RES, vao)
s, t, pos, kind, chart = d['s'], d['t'], d['pos'], d['kind'], d['chart']
n = len(s)
s = np.where((chart >= 100) & (chart < 200), -s, s)
cloth_ = kind == 0
e = 0.003
def bumps(nrm, m, layers):
    for cell, amp, seed in layers:
        g0 = noise3(pos[m], cell, seed); gx = noise3(pos[m] + (e, 0, 0), cell, seed) - g0; gz = noise3(pos[m] + (0, 0, e), cell, seed) - g0
        nrm[m, 0] += gx / e * cell * amp; nrm[m, 1] += gz / e * cell * amp
if which == 'dish':
    lum, nor_s, sw, sh = scan('rough_linen')
    nrm = sample(nor_s, s / sw * 1.3, t / sh * 1.3).astype(np.float32); nrm[:, :2] *= 0.6
    bumps(nrm, cloth_, ((0.035, 0.18, 31), (0.012, 0.10, 33)))
    # woven check: two dyed stripe groups each way over unbleached cotton, the crossings darkest
    def stripes(v):
        p = (v + 0.013) % 0.072
        return (((p > 0.0) & (p < 0.016)) * 1.0 + ((p > 0.023) & (p < 0.026)) * 0.8 + ((p > 0.030) & (p < 0.033)) * 0.8)
    jx = (noise3(pos, 0.05, 40) - 0.5) * 0.003
    wx, wt = stripes(s + jx), stripes(t + jx)
    cotton = np.array((0.55, 0.52, 0.43)); dye = np.array((0.085, 0.16, 0.24))
    thread = np.where((np.sin(2 * math.pi * s / 0.0022) * np.sin(2 * math.pi * t / 0.0022)) > 0, wx, wt)
    mix = np.clip(0.42 * (wx + wt) + 0.16 * (thread - 0.5 * (wx + wt)), 0, 0.92)
    alb = cotton + (dye - cotton) * mix[:, None]
    alb *= np.clip(1 + (sample(lum, s / sw * 1.3, t / sh * 1.3) - 1) * 0.35, 0.75, 1.25)[:, None]
    fade = sm(noise3(pos, 0.13, 13), 0.3, 0.8)
    alb += (np.array((0.45, 0.44, 0.40)) - alb) * (0.10 + 0.28 * fade)[:, None]
    hem = cloth_ & ((np.abs(s) > WD / 2 - 0.012) | (t > LN - 0.014) | (t < 0.014))
    alb[hem] = alb[hem] * 0.55 + cotton * 0.40
    stitch = cloth_ & (((np.abs(np.abs(s) - WD / 2 + 0.012) < 0.0008) | (np.abs(t - LN + 0.014) < 0.0008)))
    alb[stitch] *= 0.6; nrm[stitch, 1] += 0.4
    # a tea stain with a darker tide line, two small greasy spots, a greyed lower edge
    q = np.stack([s - 0.055, t - 0.43], 1); rad = np.linalg.norm(q * (1.0, 0.75), axis=1)
    wob = (noise3(pos, 0.016, 19) - 0.5) * 0.028 + (noise3(pos, 0.005, 20) - 0.5) * 0.008
    body_ = sm(0.038 + wob * 0.8 - rad, -0.010, 0.012); tide = np.exp(-((rad - 0.036 - wob * 0.8) / 0.0045) ** 2) * sm(noise3(pos, 0.02, 21), 0.3, 0.7)
    alb *= 1 - (cloth_ * (0.22 * body_ + 0.16 * tide))[:, None] * np.array((0.45, 0.75, 1.1))
    for sx, st, r_ in ((-0.09, 0.53, 0.011), (-0.07, 0.56, 0.006), (0.10, 0.20, 0.008)):
        sp = sm(r_ - np.hypot(s - sx, t - st) + wob * 0.3, -0.002, 0.003) * cloth_
        alb *= 1 - (sp * 0.35)[:, None] * np.array((0.6, 0.8, 1.0))
    grime = cloth_ * sm(t, LN - 0.18, LN) * (0.3 + noise3(pos, 0.03, 22))
    alb *= 1 - (0.20 * grime)[:, None]
    rough = np.ones(n) * 0.9
    m = kind == 2; alb[m] = np.array((0.42, 0.40, 0.34)); nrm[m] = (0, 0, 1)
    m = kind == 1; alb[m] = np.array((0.62, 0.60, 0.55)) * (0.9 + 0.15 * noise3(pos[m], 0.004, 25))[:, None]
    chip = m & (noise3(pos, 0.0035, 26) > 0.80) & (noise3(pos, 0.012, 27) > 0.62)
    alb[chip] = (0.12, 0.085, 0.06); nrm[m] = (0, 0, 1); rough[m] = 0.45; rough[chip] = 0.7
else:
    lum, nor_s, sw, sh = scan('wool_boucle')
    nrm = sample(nor_s, s / sw * 1.6, t / sh * 1.6).astype(np.float32); nrm[:, :2] *= 0.7
    loops = noise3(pos, 0.0028, 50)
    bumps(nrm, np.ones(n, bool), ((0.0030, 0.75, 50), (0.0055, 0.30, 51), (0.03, 0.10, 52)))
    base = np.array((0.145, 0.245, 0.215))
    alb = np.ones((n, 3)) * base * (0.66 + 0.68 * loops)[:, None]
    alb *= (0.93 + 0.14 * noise3(pos, 0.08, 13))[:, None]
    fade = sm(noise3(pos, 0.06, 15), 0.45, 0.85)
    alb += (np.array((0.33, 0.38, 0.34)) - alb) * (0.28 * fade)[:, None]
    tt = np.abs(t - LN / 2)
    band = (np.abs(tt - (LN / 2 - 0.060)) < 0.016)               # the flat woven dobby band near each end
    alb[band] = alb[band] * 0.35 + np.array((0.30, 0.33, 0.29)) * 0.65; nrm[band, :2] *= 0.25
    nrm[band, 1] += 0.35 * np.cos(2 * math.pi * t[band] / 0.004)
    line_ = (np.abs(tt - (LN / 2 - 0.060)) < 0.0035)
    alb[line_] = (0.30, 0.13, 0.085)
    hem = (np.abs(s) > WD / 2 - 0.008) | (tt > LN / 2 - 0.010)
    alb[hem] *= 0.85; nrm[hem, :2] *= 0.3
    dirt = sm(noise3(pos, 0.045, 61), 0.62, 0.85)
    alb *= 1 - (0.30 * dirt)[:, None] * np.array((0.6, 0.85, 1.1))
    rough = np.ones(n) * 0.95
ao = d['ao']; occ = np.clip(0.5 + 0.6 * ao, 0, 1)
alb = alb * (0.84 + 0.18 * ao)[:, None]
nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True)
tag = 'towel_' + which
maps = write_maps(tag, d, RES, alb, nrm, rough, occ)
material(o, maps)
co = np.array([v.co[:] for v in o.data.vertices])
print('towel min', np.round(co.min(0), 3), 'max', np.round(co.max(0), 3))
if which == 'dish':
    write_item('towel_dish_on_hook', o, maps, title='Checked cotton dish towel on one hook', sources=fabric_files('rough_linen'),
               scripts=['towel.py', 'clothlib.py', 'lib.py', 'glbw.py', 'uvlib.py'], double=True,
               changes=['towel settled from a flat sheet by cloth simulation, gathered at its loop; white enamel hook modelled', 'check weave, hem, fading and stains drawn by script; linen scan for the grain'],
               extra_meta=dict(material='towel_cotton', mount='wall', origin='on the wall at the hook (middle of its round foot, 4 mm below centre); the towel hangs below it'))
else:
    write_item('towel_hand_crumpled', o, maps, title='Small terry hand towel dropped on a flat top', sources=fabric_files('wool_boucle'),
               scripts=['towel.py', 'clothlib.py', 'lib.py', 'glbw.py', 'uvlib.py'],
               changes=['towel dropped from a flat sheet by cloth simulation, then padded to 6 mm', 'terry loops, dobby band, fading and marks drawn by script; boucle scan for the pile'],
               extra_meta=dict(material='towel_terry', origin='on the surface it lies on, middle of the footprint'))

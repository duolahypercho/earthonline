"""laundry_basket_full: a scuffed slotted plastic basket with a heap of unfolded clothes settled into it."""
import bpy, os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from clothlib import *
RES = 2048
HZ = 0.265                                  # wall height to the middle of the lip
NE = 5.0                                    # squareness of the plan
def half(z): k = min(max(z / HZ, 0), 1); return 0.262 + 0.033 * k, 0.174 + 0.031 * k
def plan(th, z, grow=0.0):
    a, b = half(z); c_, s_ = math.cos(th), math.sin(th)
    return (math.copysign(abs(c_) ** (2 / NE), c_) * (a + grow), math.copysign(abs(s_) ** (2 / NE), s_) * (b + grow))
ang = np.linspace(0, 2 * math.pi, 1441)
pts = np.array([plan(t, HZ / 2) for t in ang]); arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
PER = arc[-1]
def at(u, z): return plan(float(np.interp(u % PER, arc, ang)), z)

# ---------------- the basket ----------------
b = Cloth()
NS = 32; pitch = PER / NS
us = []
for i in range(NS): us += [i * pitch, i * pitch + pitch * 0.29, i * pitch + pitch * 0.71]
us = us + [PER]
vs = [0.0, 0.035, 0.118, 0.138, 0.213, 0.224, 0.248, HZ]
def keep(u, v):
    i = int(u / pitch); f = (u / pitch) % 1.0
    if not 0.29 < f < 0.71: return True
    x, y = at(u, v)
    hand = abs(y) < 0.075 and abs(x) > 0.2
    if 0.035 < v < 0.118 or 0.138 < v < 0.213: return False
    return True
def hand(u, v):
    x, y = at(u, v)
    return abs(y) < 0.070 and abs(x) > 0.2 and 0.224 < v < 0.248
W_idx = b.sheet(us, vs, lambda u, v: (*at(u, v), v), rest=lambda u, v: (u, v), keep=lambda u, v: keep(u, v) and not hand(u, v), chart=0, kind=10)
b.weld([(W_idx[j, 0], W_idx[j, -1]) for j in range(len(vs)) if W_idx[j, 0] >= 0 and W_idx[j, -1] >= 0])
orient(b)
solidify(b, 0.0019, soften=1)
# rolled lip round the top, and the floor
m = 48; sides = 5
lipu = list(np.linspace(0, PER, m + 1)); lipa = [2 * math.pi * 0.0085 * k / sides for k in range(sides + 1)]
def lip(u, a):
    th = a / 0.0085
    x, y = at(u, HZ); x2, y2 = plan(float(np.interp(u % PER, arc, ang)), HZ, 0.01)
    n = np.array((x2 - x, y2 - y)); n /= np.linalg.norm(n)
    r = 0.0085
    return (x + n[0] * (0.004 + r * math.cos(th)), y + n[1] * (0.004 + r * math.cos(th)), HZ + 0.002 + r * math.sin(th))
L = b.sheet(lipu, lipa, lip, chart=2, kind=11)
ring = list(np.linspace(0, PER, 49))
for k0, k1, chart in ((1.0, 0.55, 3), (0.55, 0.02, 4)):
    b.sheet(ring, [k1, k0], lambda u, k: (at(u, 0)[0] * k, at(u, 0)[1] * k, 0.004), rest=lambda u, k: (at(u, 0)[0] * k * 0.6, at(u, 0)[1] * k * 0.6), chart=chart, kind=10)

# ---------------- what lies in it ----------------
H = 0.0262
PIECES = []
def line(a_, b_, h=H): return np.linspace(a_, b_, max(2, int(round(abs(b_ - a_) / h)) + 1))
def piece(wd, ln, centre, turn, z, chart, kind, keep=None, waves=0.040, seed=0, scale=0.74):
    c = Cloth()
    ca, sa = math.cos(turn), math.sin(turn)
    def pos(u, v):
        x, y = u * scale, v * scale
        return (centre[0] + x * ca - y * sa, centre[1] + x * sa + y * ca,
                z + waves * math.sin(u * 25 + seed + 2 * math.sin(v * 9)) * math.cos(v * 19 + seed * 2) + 0.5 * waves * math.sin((u - v * 0.6) * 43 + seed))
    c.sheet(line(-wd / 2, wd / 2), line(-ln / 2, ln / 2), pos, keep=keep, chart=chart, kind=kind)
    PIECES.append(c)
tee = lambda u, v: not (abs(u) > 0.155 and v < 0.07) and not (abs(u) < 0.065 and v > 0.185)
jeans = lambda u, v: not (abs(u) < 0.022 and v < 0.07)
piece(0.40, 0.55, (-0.04, 0.0), 1.45, 0.215, 20, 0, seed=1)                                    # a towel underneath
piece(0.30, 0.62, (0.05, 0.02), -1.30, 0.285, 21, 1, keep=jeans, seed=2, scale=0.80)            # jeans
piece(0.44, 0.44, (-0.09, -0.015), 0.35, 0.325, 22, 2, keep=tee, seed=3)                       # grey tee
piece(0.38, 0.40, (0.10, 0.02), -0.55, 0.365, 23, 3, keep=tee, seed=4, scale=0.78)             # faded rust top
piece(0.30, 0.36, (-0.03, -0.07), 2.35, 0.405, 24, 4, seed=5, waves=0.038)                     # a striped thing, half over the rim
piece(0.085, 0.36, (0.16, -0.10), -1.15, 0.440, 25, 5, seed=6, waves=0.014, scale=0.9)         # a long sock
piece(0.34, 0.36, (-0.085, 0.045), 0.9, 0.45, 26, 6 + 2, seed=9, waves=0.055, scale=0.62)        # a pale undershirt, screwed up
FILL = ((0.0, 0.0, 0.080), (0.228, 0.146, 0.195))
def rad(p, z):
    k = np.clip(z / HZ, 0, 1); a = 0.262 + 0.033 * k; bb = 0.174 + 0.031 * k
    return (np.abs(p[:, 0] / a) ** NE + np.abs(p[:, 1] / bb) ** NE) ** (1 / NE)
def project(x, prev):
    moved = np.zeros(len(x), bool)
    q = (x - FILL[0]) / FILL[1]; l = np.linalg.norm(q, axis=1); m = l < 1
    x[m] = np.array(FILL[0]) + q[m] / np.maximum(l[m], 1e-9)[:, None] * FILL[1]; moved |= m
    r = rad(x, x[:, 2]); rp = rad(prev, prev[:, 2])
    lim = 0.955
    m = (x[:, 2] < HZ) & (r > lim) & (rp <= 1.02); x[m, 0] *= lim / r[m]; x[m, 1] *= lim / r[m]; moved |= m
    m = (x[:, 2] < HZ) & (r < 1.075) & (rp > 1.02); x[m, 0] *= 1.075 / r[m]; x[m, 1] *= 1.075 / r[m]; moved |= m
    m = (np.abs(x[:, 2] - HZ - 0.004) < 0.014) & (r > 0.95) & (r < 1.075) & (prev[:, 2] >= x[:, 2]); x[m, 2] = HZ + 0.018; moved |= m
    m = x[:, 2] < 0.012; x[m, 2] = 0.012; moved |= m
    prev[moved] += (x[moved] - prev[moved]) * 0.6
CELL = 0.008
GX, GY = np.arange(-0.33, 0.33, CELL), np.arange(-0.25, 0.25, CELL)
FLOORS = np.zeros((len(GY), len(GX)))
def lay(X, T):
    """raise the ground under what comes next to the top of what already lies."""
    for t in T:
        p = X[t]
        for a in np.linspace(0, 1, 7):
            for bb in np.linspace(0, 1 - a, max(2, int(round((1 - a) * 6)) + 1)):
                q = p[0] * a + p[1] * bb + p[2] * (1 - a - bb)
                i = int((q[0] + 0.33) / CELL); j = int((q[1] + 0.25) / CELL)
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if 0 <= i + di < len(GX) and 0 <= j + dj < len(GY): FLOORS[j + dj, i + di] = max(FLOORS[j + dj, i + di], q[2] + 0.009)
c = Cloth()
for k, p in enumerate(PIECES):
    top = float(FLOORS.max()) if k else 0.0
    X = np.array(p.X)
    drop = max(0.0, min(top, 0.36) + 0.035 - X[:, 2].min())
    p.X = list(X + (0, 0, drop))
    def pj(x, prev, base=project):
        base(x, prev)
        i = np.clip(((x[:, 0] + 0.33) / CELL).astype(int), 0, len(GX) - 1); j = np.clip(((x[:, 1] + 0.25) / CELL).astype(int), 0, len(GY) - 1)
        h = FLOORS[j, i]
        m = (x[:, 2] < h) & (rad(x, x[:, 2]) < 1.02)
        x[m, 2] = h[m]; prev[m] += (x[m] - prev[m]) * 0.6
    p.settle(pj, steps=700, bend=0.08 if k == len(PIECES) - 1 else 0.20, thick=0.018, iters=4, log=False)
    p.smooth(0.18, 1, pj)
    X = np.array(p.X)
    ridge = 0.030 * np.clip(noise3(X * (1.0, 1.7, 0.3), 0.045, 70 + k) - 0.42, 0, 1) + 0.012 * np.clip(noise3(X, 0.026, 80 + k) - 0.5, 0, 1)
    X[:, 2] += ridge * (rad(X, X[:, 2]) < 0.97) * (1.6 if k == len(PIECES) - 1 else 1.0)     # creases only ever lift
    p.X = list(X)
    lay(X, p.T)
    off = len(c.X)
    c.X += list(p.X); c.T += [[v + off for v in t] for t in p.T]; c.R += p.R; c.chart += p.chart; c.kind += p.kind; c.stiff += p.stiff
    print('piece', k, 'top', round(float(np.array(p.X)[:, 2].max()), 3), flush=True)
# join: basket, clothes, then a bundle under the heap so that the slots never show air
off = len(b.X)
b.X += list(c.X); b.T += [[v + off for v in t] for t in c.T]; b.R += c.R; b.chart += c.chart; b.kind += c.kind; b.stiff += c.stiff
def bundle(u, v):
    th = u / 0.2; ph = v / 0.16
    k = 1 + 0.16 * math.sin(3 * th + 1) * math.sin(4 * ph) + 0.10 * math.sin(7 * th + 4 * ph)
    r = math.cos(ph) * k
    return (math.copysign(abs(math.cos(th)) ** 0.7, math.cos(th)) * 0.232 * r, math.copysign(abs(math.sin(th)) ** 0.7, math.sin(th)) * 0.146 * r, max(0.012, 0.080 + 0.175 * math.sin(ph) * k))
b.sheet(list(np.linspace(0, 2 * math.pi * 0.2, 21)), list(np.linspace(-0.3, math.pi / 2, 7) * 0.16), bundle, rest=lambda u, v: (u * 0.45, v * 0.45), chart=30, kind=6)
o, info = to_object(b, 'basket')
rim(o, 0.006, kinds=(0, 1, 2, 3, 4, 5, 8))
me = o.data; me.update()
print('tris', sum(len(p.vertices) - 2 for p in me.polygons))
vao = vertex_ao(o, rays=36, reach=0.10)
d = texels(o, info, RES, vao)
s, t, pos, kind, chart, nv = d['s'], d['t'], d['pos'], d['kind'], d['chart'], d['nrm']
n = len(s)
alb = np.zeros((n, 3)); rough = np.ones(n) * 0.9
nrm = np.zeros((n, 3)); nrm[:, 2] = 1
e = 0.003
def bumps(m, layers):
    for cell, amp, seed in layers:
        g0 = noise3(pos[m], cell, seed); gx = noise3(pos[m] + (e, 0, 0), cell, seed) - g0; gz = noise3(pos[m] + (0, 0, e), cell, seed) - g0
        nrm[m, 0] += gx / e * cell * amp; nrm[m, 1] += gz / e * cell * amp
# plastic: moulded, faded, scratched, dirty low down
m = kind >= 10
base = np.array((0.34, 0.38, 0.37))
alb[m] = base * (0.92 + 0.16 * noise3(pos[m], 0.09, 1))[:, None]
sun = sm(noise3(pos, 0.13, 2), 0.45, 0.8) * m
alb += (np.array((0.45, 0.47, 0.44)) - alb) * (0.4 * sun)[:, None]
dirt = m * np.clip(sm(0.07 - pos[:, 2], 0.0, 0.07) * (0.4 + noise3(pos, 0.03, 3)) + sm(noise3(pos, 0.035, 4), 0.66, 0.85) * 0.5, 0, 1)
alb *= 1 - (0.45 * dirt)[:, None] * np.array((0.8, 0.95, 1.1))
rough[m] = 0.46 + 0.20 * noise3(pos[m], 0.05, 5); rough += 0.25 * dirt
q = pos * (1.0, 1.0, 9.0)
scr = m & (noise3(q, 0.012, 6) > 0.80) & (noise3(pos, 0.07, 7) > 0.5)
alb[scr] = alb[scr] * 0.6 + 0.25; rough[scr] = 0.7
bumps(m, ((0.004, 0.06, 8), (0.05, 0.05, 9)))
# clothes
lum, nor_s, sw, sh = scan('rough_linen'); lum2, nor2, sw2, sh2 = scan('wool_boucle')
def fabric(k, colour, scan_, scale, contrast, nstr, rib=0.0):
    m = kind == k
    if not m.any(): return m
    l_, n_, w_, h_ = scan_
    nn = sample(n_, s[m] / w_ * scale, t[m] / h_ * scale); nn[:, :2] *= nstr
    nrm[m] = nn
    alb[m] = np.array(colour) * np.clip(1 + (sample(l_, s[m] / w_ * scale, t[m] / h_ * scale) - 1) * contrast, 0.7, 1.35)[:, None]
    alb[m] *= (0.86 + 0.28 * noise3(pos[m], 0.07, 10 + k))[:, None]
    fade = sm(noise3(pos[m], 0.05, 20 + k), 0.5, 0.85)
    alb[m] += (np.array(colour) * 1.5 + 0.04 - alb[m]) * (0.35 * fade)[:, None]
    if rib: nrm[m, 0] += rib * np.cos(2 * math.pi * s[m] / 0.004)
    return m
boucle = (lum2, nor2, sw2, sh2); linen = (lum, nor_s, sw, sh)
tw = fabric(0, (0.46, 0.44, 0.38), boucle, 1.6, 0.20, 0.8)
alb[tw & (np.abs(np.abs(t) - 0.20) < 0.018)] *= np.array((0.55, 0.65, 0.75))
jn = fabric(1, (0.050, 0.082, 0.140), linen, 1.5, 0.35, 0.8)
tw_ = np.sin(2 * math.pi * (s + t) / 0.0024)
alb[jn] *= (1 + 0.16 * tw_[jn])[:, None]
seam = jn & ((np.abs(np.abs(s) - 0.028) < 0.0014) | (np.abs(np.abs(s) - 0.135) < 0.0014)); alb[seam] = (0.30, 0.19, 0.07)
g = fabric(2, (0.20, 0.205, 0.21), linen, 2.4, 0.15, 0.35, rib=0.12)
alb[g] += (np.array((0.36, 0.36, 0.36)) - alb[g]) * (sm(noise3(pos[g], 0.0022, 31), 0.62, 0.8) * 0.5)[:, None]
r_ = fabric(3, (0.24, 0.085, 0.048), linen, 2.4, 0.15, 0.35, rib=0.12)
st = fabric(4, (0.42, 0.39, 0.30), linen, 2.0, 0.20, 0.45)
band = st & ((t % 0.046) < 0.017); alb[band] = np.array((0.075, 0.13, 0.11)) * (0.9 + 0.2 * noise3(pos[band], 0.02, 33))[:, None]
so = fabric(5, (0.075, 0.072, 0.070), boucle, 2.0, 0.3, 0.6, rib=0.4)
alb[so & ((np.abs(t - 0.13) < 0.012) | (np.abs(t - 0.155) < 0.004))] = (0.30, 0.10, 0.07)
fabric(6, (0.13, 0.12, 0.125), boucle, 1.0, 0.3, 0.8)
fabric(8, (0.50, 0.49, 0.43), linen, 2.4, 0.18, 0.4, rib=0.10)
cl = kind < 10
bumps(cl, ((0.045, 0.22, 41), (0.020, 0.20, 43), (0.009, 0.10, 42)))
for k in (0, 2, 3, 4):
    m = (kind == k)
    hem_w = 0.012
    lo_s, hi_s = (s[m].min(), s[m].max()) if m.any() else (0, 0)
    mm = m & ((s < lo_s + hem_w) | (s > hi_s - hem_w) | ((np.abs(t - (t[m].min() + 0.016) if m.any() else 0) < 0.0012)))
    alb[mm] *= 0.75
ao = d['ao']
occ = np.clip(0.35 + 0.8 * ao, 0, 1)
alb *= np.where(cl, 0.78 + 0.24 * ao, 0.9 + 0.1 * ao)[:, None]
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
maps = write_maps('basket', d, RES, alb, nrm, rough, occ)
lay_on_floor(o)
material(o, maps)
co = np.array([v.co[:] for v in o.data.vertices])
print('basket min', np.round(co.min(0), 3), 'max', np.round(co.max(0), 3))
write_item('laundry_basket_full', o, maps, title='Slotted plastic laundry basket with unfolded clothes',
           sources=fabric_files('rough_linen') + fabric_files('wool_boucle'), scripts=['basket.py', 'clothlib.py', 'lib.py', 'glbw.py', 'uvlib.py'], double=True,
           boxes=[((-0.31, -0.22, 0), (0.31, 0.22, float(co[:, 2].max())))],
           changes=['basket modelled with real slots and hand holes; clothes settled into it by cloth simulation', 'colours, stripes, seams, fading, scratches and dirt drawn by script; linen and boucle scans for the grain'],
           extra_meta=dict(material='laundry', origin='floor, middle of the basket'))

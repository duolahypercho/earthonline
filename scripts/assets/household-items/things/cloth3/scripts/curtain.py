"""The two faded linen curtains: hung from rings that rest on curtain_rod_long, folds that start at the rings and change
on the way down, heading that sags between rings, a double hem. curtain.py NAME
Blender axes: x right, y back (glass side), z up. Origin: floor, centre of the panel. The rod axis is y=0, z=2.258."""
import bpy, os, sys, math
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tx import *
from clothlib import vertex_ao
from sim import settle

name = args()[0]
ROD_Z, ROD_R = 2.258, 0.011          # rod_item curtain_rod_long: 22 mm rod
RR, TUBE = 0.017, 0.0025             # wooden-rod ring: 29 mm inside, 39 mm outside
RING_Z = ROD_Z + ROD_R - (RR - TUBE) # the ring hangs with its inside resting on the top of the rod
TOP = RING_Z - RR - TUBE - 0.001     # heading under a ring
CFG = dict(curtain_faded_gathered=dict(W=0.460, D=0.110, free=1, seed=11, rings=(-0.176, -0.128, -0.022, 0.082, 0.210), nu=58, rows=56, fw=0.98, grid=0.0165, bend=2.0, frames=230),
           curtain_faded_drawn=dict(W=0.991, D=0.105, free=-1, seed=23, rings=(-0.478, -0.372, -0.176, -0.079, 0.141, 0.283, 0.440), nu=88, rows=38, fw=1.86, grid=0.0215, bend=2.5, frames=230))[name]
W_, D, free = CFG['W'], CFG['D'], CFG['free']
rng = np.random.default_rng(CFG['seed'])
rings = np.array(CFG['rings']) + rng.uniform(-0.004, 0.004, len(CFG['rings']))
HALF_D = D / 2 - 0.001

# ---------- the hang, solved: a flat panel, pinned only at its rings, which are pushed along the rod to their places ----------
FW, HC, SPACE, BEND = CFG['fw'], TOP - 0.006, CFG['grid'], CFG['bend']
n_r = len(rings)
ncol, nrow = int(round(FW / SPACE)) + 1, int(round(HC / SPACE)) + 1
gu = np.linspace(0, FW, ncol); gv = np.linspace(0, 1, nrow)
ring_col = [int(round(k * (ncol - 3) / (n_r - 1))) for k in range(n_r)]        # sewn on evenly; two points under each
ring_u = gu[ring_col] + SPACE / 2
u01g = gu / FW
x0 = gu - FW / 2
y0 = np.zeros(ncol); sign = 1
for k in range(n_r - 1):
    m = (gu >= ring_u[k]) & (gu <= ring_u[k + 1]); f = (gu[m] - ring_u[k]) / (ring_u[k + 1] - ring_u[k])
    sign = -sign if rng.random() < 0.8 else sign
    y0[m] = sign * rng.uniform(0.012, 0.050) * np.sin(math.pi * f) + rng.uniform(-0.012, 0.012) * np.sin(2 * math.pi * f)
X0 = np.zeros((nrow, ncol, 3))
for j, v in enumerate(gv):
    X0[j, :, 0] = x0; X0[j, :, 1] = y0 * min(1.0, v * 6 + 0.4); X0[j, :, 2] = TOP - HC * v
T0 = []
for j in range(nrow - 1):
    for i in range(ncol - 1):
        q = j * ncol + i
        T0 += [(q, q + ncol, q + ncol + 1), (q, q + ncol + 1, q + 1)] if (i + j) % 2 else [(q, q + ncol, q + 1), (q + 1, q + ncol, q + ncol + 1)]
rest = np.stack([np.tile(gu, nrow), np.zeros(nrow * ncol), np.repeat(HC * (1 - gv), ncol)], 1)
pins = [c_ + d_ for c_ in ring_col for d_ in (0, 1, 2)]
pin_end = [(rings[k] + (d_ - 1) * 0.005, 0.0, TOP) for k in range(n_r) for d_ in (0, 1, 2)]
heavy = [j * ncol + i for j in range(nrow) for i in range(ncol) if HC * (1 - gv[j]) < 0.09 or HC * gv[j] < 0.07]
bpy.ops.wm.read_factory_settings(use_empty=True)
x = settle(X0.reshape(-1, 3), T0, rest, pins=pins, pin_end=pin_end, move=60, frames=CFG['frames'], mass=0.3, tension=40,
           bend=BEND, air=2.0, self_dist=0.004, quality=7, stiff=heavy, stiff_bend=BEND * 5, label='curtain')
G = x.reshape(nrow, ncol, 3)

# ---------- the settled cloth read back on a lighter grid, held inside the installed outline ----------
NU, NV = CFG['nu'] + 1, CFG['rows']
arc = np.linspace(0, FW, NU)
tt = np.concatenate([np.linspace(0, 0.07, 7)[:-1], np.linspace(0.07, 0.945, NV - 12), np.linspace(0.945, 1.0, 7)[1:]])
NV = len(tt)
def cubic(A, pos, axis):
    n = A.shape[axis]; i = np.clip(np.floor(pos).astype(int), 0, n - 2); f = pos - i
    take = lambda k: np.take(A, np.clip(i + k, 0, n - 1), axis=axis)
    shape = [1] * A.ndim; shape[axis] = len(pos); f = f.reshape(shape)
    a_, b_, c_, d_ = take(-1), take(0), take(1), take(2)
    return b_ + 0.5 * f * (c_ - a_ + f * (2 * a_ - 5 * b_ + 4 * c_ - d_ + f * (3 * (b_ - c_) + d_ - a_)))
V = cubic(cubic(G, arc / FW * (ncol - 1), 1), tt * (nrow - 1), 0)
u01 = arc / FW
xx = V[..., 0]
xx = (xx - xx.min()) * W_ / (xx.max() - xx.min()) - W_ / 2
# the free edge falls a little inwards, a straight slant from the last ring to the foot
near = np.clip((u01 - 0.72) / 0.28, 0, 1) if free > 0 else np.clip((0.28 - u01) / 0.28, 0, 1)
xx = xx - free * 0.022 * near[None, :] * tt[:, None]
xx = (xx - xx.min()) * W_ / (xx.max() - xx.min()) - W_ / 2
V[..., 0] = xx
yy = V[..., 1] - np.median(V[0, :, 1]) * (1 - tt)[:, None]
mid_ = (yy.max() + yy.min()) / 2 * sm(tt, 0.0, 0.25)[:, None]
yy = yy - mid_
V[..., 1] = yy * min(1.0, (D / 2 - 0.0012) / np.abs(yy).max())
V[..., 2] = TOP - (TOP - V[..., 2]) * (TOP - 0.0) / (TOP - V[..., 2].min())
print('depth squeeze', round((D / 2 - 0.0012) / float(np.abs(yy).max()), 2), 'z top', round(float(V[0, :, 2].max()), 3), 'hem', np.round([V[-1, :, 2].min(), V[-1, :, 2].max()], 3))
ztop = V[0, :, 2].copy(); zbot = V[-1, :, 2].copy()
rx = np.array([float(V[0, int(round(u / FW * (NU - 1))), 0]) for u in ring_u])
ph = rng.uniform(0, 6.28, (4, 4)); N = 4

# ---------- mesh, with UV = flat cloth in metres ----------
verts = list(V.reshape(-1, 3)); T = []; UVm = []; kind = []
H = float(np.mean(ztop - zbot))
def quad(ids, uv, k):
    for tri in ((0, 1, 2), (0, 2, 3)):
        T.append([ids[i] for i in tri]); UVm.append([uv[i] for i in tri]); kind.append(k)
for j in range(NV - 1):
    for i in range(NU - 1):
        a = j * NU + i; b = a + 1; c = a + NU + 1; d = a + NU
        va, vb = H * (1 - tt[j]), H * (1 - tt[j + 1])
        quad([a, d, c, b], [(arc[i], va), (arc[i], vb), (arc[i + 1], vb), (arc[i + 1], va)], 0)
# turned hems give the bottom and the free edge a thickness: their own strips of cloth above the panel in the atlas
def lip(ids, offs, v0, width, k):
    base = len(verts)
    for i, o in zip(ids, offs): verts.append(verts[i] + o)
    run = 0.0
    for n in range(len(ids) - 1):
        l = float(np.linalg.norm(verts[ids[n + 1]] - verts[ids[n]]))
        quad([ids[n], base + n, base + n + 1, ids[n + 1]], [(run, v0 + width), (run, v0), (run + l, v0), (run + l, v0 + width)], k)
        run += l
    return run
bot = [(NV - 1) * NU + i for i in range(NU)]
lip(bot, [np.array((0, 0.0045 if verts[i][1] < D / 2 - 0.006 else -0.0045, 0.012)) for i in bot], H + 0.05, 0.014, 1)
edge = [j * NU + (NU - 1 if free > 0 else 0) for j in range(NV)]
if free < 0: edge = edge[::-1]
lip(edge, [np.array((-free * 0.005, 0.0030 if verts[i][1] < D / 2 - 0.006 else -0.0045, 0)) for i in edge], H + 0.075, 0.012, 1)

# ---------- rings and their eyes ----------
rv = H + 0.10
ring_u = [0.0]
def torus(centre, R, r, na, nb, axis, tilt, k):
    global rv
    base = len(verts)
    ca, sa = math.cos(tilt[0]), math.sin(tilt[0])
    for a in range(na):
        th = 2 * math.pi * a / na
        for b in range(nb):
            ph_ = 2 * math.pi * b / nb
            rad = R + r * math.cos(ph_); off = r * math.sin(ph_)
            p = np.array((off, rad * math.cos(th), rad * math.sin(th))) if axis == 0 else np.array((rad * math.cos(th), off, rad * math.sin(th)))
            p = np.array((p[0] * ca - p[1] * sa, p[0] * sa + p[1] * ca, p[2]))
            verts.append(np.array(centre) + p)
    Lu, Lv = 2 * math.pi * R, 2 * math.pi * r
    u0 = ring_u[0]
    if u0 + Lu > FW: ring_u[0] = u0 = 0.0; rv += 0.022
    for a in range(na):
        for b in range(nb):
            a2, b2 = (a + 1) % na, (b + 1) % nb
            ids = [base + a * nb + b, base + a2 * nb + b, base + a2 * nb + b2, base + a * nb + b2]
            if axis == 1: ids = ids[::-1]
            uv = [(u0 + Lu * a / na, rv + Lv * b / nb), (u0 + Lu * (a + 1) / na, rv + Lv * b / nb), (u0 + Lu * (a + 1) / na, rv + Lv * (b + 1) / nb), (u0 + Lu * a / na, rv + Lv * (b + 1) / nb)]
            if axis == 1: uv = uv[::-1]
            quad(ids, uv, k)
    ring_u[0] = u0 + Lu + 0.008
for i, x in enumerate(rx):
    x = float(np.clip(x, -W_ / 2 + 0.004, W_ / 2 - 0.004))
    torus((x, 0.0, RING_Z), RR, TUBE, 14, 6, 0, (rng.uniform(-0.22, 0.22),), 2)
    torus((x, 0.0, TOP + 0.0005), 0.0042, 0.0013, 8, 4, 1, (rng.uniform(-0.5, 0.5),), 3)

verts = np.array(verts); T = np.array(T); UVm = np.array(UVm, float); kind = np.array(kind)
S = max(FW + 0.012, rv + 0.03 + 0.012)
UV = (UVm + 0.006) / S
print('pattern', round(FW, 3), 'x', round(H, 3), 'atlas side m', round(S, 3), 'tris', len(T), 'rings', len(rx))
o = mesh_object(name, verts, T, UV, sharp=75)
ao = vertex_ao(o, rays=36, reach=0.09)

# ---------- maps ----------
path, _ = installed(name)
geo, maps = read_installed(path)
mat = f'{name}:fabric:interior'
base = median_colour(maps[mat]['albedo'], name)
print('installed colour (linear)', base)
d = texel_data(verts, T, UV, dict(pos=verts[T], ao=ao[T], uvm=UVm))
pos = d['pos']; s = d['uvm'][:, 0]; v = d['uvm'][:, 1]; k = kind[d['tri']]; n = len(k)
lum, nor = weave('rough_linen', s + (noise(pos, 0.3, 1) - 0.5) * 0.008, v + (noise(pos, 0.27, 2) - 0.5) * 0.008)
cloth_ = k <= 1
alb = np.zeros((n, 3), np.float32); alb[:] = base * np.array((1.27, 1.33, 1.22), np.float32)
alb *= np.clip(1 + (lum - 1) * 0.9, 0.6, 1.45)[:, None]
# slubs: the thick threads of linen, along the weft and the warp
slub = sm(noise(np.stack([s * 0.12, v, np.zeros(n)], 1), 0.0035, 5), 0.68, 0.86)
slub2 = sm(noise(np.stack([s, v * 0.10, np.zeros(n)], 1), 0.0045, 6), 0.72, 0.88)
alb *= (1 + 0.20 * slub - 0.14 * slub2)[:, None]
alb *= (1 + (noise(pos, 0.11, 7) - 0.5) * 0.10 + (noise(pos, 0.42, 8) - 0.5) * 0.10)[:, None]
u01t = np.clip(s / FW, 0, 1)
def toward(m, col, amt):
    alb[m] += (np.array(col, np.float32) - alb[m]) * np.clip(amt, 0, 1)[m, None]
pale = np.clip(base * np.array((1.9, 1.95, 2.0), np.float32), 0, 0.6)
# sun: the free edge and the folds that stand toward the glass are bleached
edge_d = (1 - u01t) * FW if free > 0 else u01t * FW
fade = 0.75 * np.exp(-edge_d / 0.09) + 0.45 * sm(pos[:, 1], 0.0, 0.05) * sm(noise(pos, 0.25, 9), 0.25, 0.75)
toward(cloth_, pale, fade * sm(pos[:, 2], 0.25, 1.1))
# dust and handling: grey-brown at the foot, grubby where the hand takes the edge
foot = (1 - sm(pos[:, 2] + (noise(pos, 0.07, 10) - 0.5) * 0.16, 0.03, 0.30))
toward(cloth_, (0.19, 0.17, 0.13), foot * 0.40)
hand = np.exp(-edge_d / 0.05 - ((pos[:, 2] - 1.15) / 0.22) ** 2)
toward(cloth_, (0.09, 0.07, 0.05), hand * (0.3 + 0.4 * noise(pos, 0.02, 11)))
toward(cloth_, (0.13, 0.10, 0.06), sm(noise(pos, 0.022, 12), 0.84, 0.93) * sm(1.0 - pos[:, 2], 0.0, 0.7) * 0.22)   # old marks
rough = np.full(n, 0.92, np.float32)
nrm = nor.copy(); nrm[:, :2] *= 1.25
nrm[:, 1] += 0.35 * (slub - 0.0) * np.sign(noise(np.stack([s * 0.12, v, np.zeros(n)], 1), 0.0012, 5) - 0.5)
# creases: soft vertical and a few folds left from the packet, horizontal
def hgt(a, b):
    q = np.stack([a * 2.4, b * 0.55, np.zeros(len(a))], 1)
    h_ = noise(q, 0.055, 21) * 0.0022 + noise(np.stack([a, b, np.ones(len(a))], 1), 0.022, 22) * 0.0007
    for k_, y0 in enumerate((0.62, 1.31, 1.86)):
        h_ = h_ + 0.0009 * np.exp(-((b - y0 - 0.02 * np.sin(a * 6 + k_)) / 0.006) ** 2)
    return h_
e_ = 0.0015; h0 = hgt(s, v)
nrm[:, 0] -= (hgt(s + e_, v) - h0) / e_ * 0.7; nrm[:, 1] -= (hgt(s, v + e_) - h0) / e_ * 0.7
# heading tape, side hems, double bottom hem with two rows of stitches
body = k == 0
ztop_i = np.interp(s, arc, ztop); zbot_i = np.interp(s, arc, zbot)
below = ztop_i - pos[:, 2]; above = pos[:, 2] - zbot_i
def line(x, at, hw): return np.abs(x - at) < hw
tape = body & (below < 0.075)
alb[tape] *= 0.93
hem = body & (above < 0.095)
alb[hem] *= 0.95
side = body & (np.minimum(s, FW - s) < 0.032)
alb[side] *= 0.91
for m_, dist, at in ((body, below, 0.075), (body, below, 0.012), (body, above, 0.095), (body, above, 0.014), (body, np.minimum(s, FW - s), 0.032)):
    st = m_ & line(dist, at, 0.0016)
    dash = ((np.where(dist is below, s, np.where(dist is above, s, v)) % 0.005) < 0.0036)
    alb[st & dash] *= 1.35; alb[st & ~dash] *= 0.75
    rid = m_ & (np.abs(dist - at) < 0.005)
    nrm[rid, 1] += 0.7 * np.sign(dist[rid] - at) * np.exp(-((np.abs(dist[rid] - at) - 0.002) / 0.0015) ** 2)
# hem puckers
pk = hem
nrm[pk, 0] += 0.16 * noise(pos[pk], 0.03, 24) * np.sin(s[pk] * 2 * math.pi / 0.021 + 5 * noise(pos[pk], 0.05, 23))
alb[k == 1] *= 0.86
wood = k >= 2
grain = noise(np.stack([s * 0.15, v, np.zeros(n)], 1), 0.0016, 31)
alb[k == 2] = np.array((0.050, 0.030, 0.018), np.float32) * (0.7 + 0.7 * grain[k == 2])[:, None]
rub = sm(noise(pos, 0.008, 32), 0.6, 0.85)
toward(k == 2, (0.16, 0.10, 0.055), rub * 0.6)
alb[k == 3] = np.array((0.09, 0.068, 0.032), np.float32) * (0.7 + 0.7 * grain[k == 3])[:, None]
rough[k == 2] = 0.48; rough[k == 3] = 0.42
nrm[wood] = (0, 0, 1)
occ = np.clip(0.66 + 0.40 * d['ao'], 0, 1)
files = write_maps(name, d['mask'], alb, nrm, rough, occ)

# make every face of the sheet face the room (the glass side is the back face, drawn too)
g = geo_of(o, mat)
images = {k_: open(files[k_], 'rb').read() for k_ in files}
export(name, g, images, {mat: ('albedo', 'normal', 'orm')},
       ['2.25 m linen panel on wooden rings that rest on the 22 mm rod, each with a small eye into the heading',
        'flat panel about twice the finished width, hung from its rings by the Blender cloth solver (CPU); stiffer double hem; turned hem strips on the foot and free edge',
        'scanned CC0 linen at true size; slubs, sun fade at the free edge and glass-side folds, dust at the foot, stitched heading and hems, by script'],
       ['curtain.py', 'sim.py', 'tx.py', 'lib.py', 'glbw.py', 'uvlib.py', 'clothlib.py'], ['rough_linen'], True)
o.data.materials.clear()

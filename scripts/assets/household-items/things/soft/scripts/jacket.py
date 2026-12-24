"""jacket_over_chair: a washed crew-neck sweatshirt thrown over the back of items/out/chair_wood_white. One padded piece:
the shoulders hang a third of the way down the front, the rest behind, one sleeve free, the other caught against the
chair. Origin: the chair's origin."""
import bpy, os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from clothlib import *
RES = 2048
H = 0.0192
HW, LEN, SL, FOLD = 0.285, 0.66, 0.60, 0.245
TOP = 0.975
def line(a, b, h=H): return np.linspace(a, b, max(2, int(round(abs(b - a) / h)) + 1))
def yf(z): return np.interp(z, (0.40, 0.45, 0.76, 0.956), (0.150, 0.155, 0.208, 0.243))

def top_edge(x):                       # shoulder slope and the neckline
    k = abs(x) / HW
    s = 0.055 * k ** 1.6
    if abs(x) < 0.092: s += 0.026 * math.cos(math.pi * x / 0.184)
    return s

def body_pos(x, s):
    fold = FOLD + 0.055 * x / HW
    d = s - fold                                     # <0 in front, >0 behind
    bunch = 0.86
    wave = 0.016 * math.sin(x * 31 + s * 5) + 0.008 * math.sin(x * 67 + 1.3)
    if d < -0.035:
        z = TOP + 0.01 + (d + 0.035); y = yf(z) - 0.024 - abs(wave) * 0.6
    elif d > 0.035:
        z = TOP + 0.01 - (d - 0.035); y = 0.296 + wave + 0.02 * min(1, d / 0.3)
    else:
        k = (d + 0.035) / 0.07; y = (yf(TOP) - 0.024) * (1 - k) + 0.296 * k; z = TOP + 0.012 + 0.012 * math.sin(math.pi * k)
    return (x * bunch + 0.012, y, z)

c = Cloth()
xs = np.unique(np.r_[line(-HW, -0.092), line(-0.092, 0.092), line(0.092, HW)].round(5))
vs = np.linspace(0, 1, int(round(LEN / H)) + 1)
s_of = lambda x, v: top_edge(x) + v * (LEN - top_edge(x))
B = c.sheet(xs, vs, lambda x, v: body_pos(x, s_of(x, v)), rest=lambda x, v: (x, s_of(x, v)), chart=0, kind=0)
pairs = []
# sleeves, flattened, sewn down the sides from the shoulder
ARM = 0.235
rows = [j for j in range(len(vs)) if s_of(HW, vs[j]) <= top_edge(HW) + ARM + 1e-6]
au = np.array([s_of(HW, vs[j]) - top_edge(HW) for j in rows])
width = lambda t: float(np.interp(t, (0, 0.10, 0.35, 0.52, 0.545, SL), (au[-1], 0.19, 0.145, 0.125, 0.092, 0.095)))
for sign, col, chart in ((1, -1, 1), (-1, 0, 2)):
    tv = line(0, SL)
    def pos(u, t, sign=sign):
        k = t / SL; a = u / au[-1]                    # a: 0 at the shoulder edge, 1 under the arm
        root = np.array(body_pos(sign * HW, top_edge(HW) + u))
        if sign > 0:                                  # hangs free outside the right post
            mid = np.array((0.305, 0.150, 0.66)); end = np.array((0.300, 0.085, 0.29))
            side = np.array((0.25, -0.97, 0.0))
        else:                                         # caught: down between the cloth and the back, onto the seat
            mid = np.array((-0.165, 0.150, 0.52)); end = np.array((-0.015, -0.055, 0.462))
            side = np.array((-0.8, -0.3, 0.5)); side /= np.linalg.norm(side)
        cur = (1 - k) ** 2 * root + 2 * k * (1 - k) * mid + k * k * end
        w = width(t)
        off = side * (a - 0.5) * w * min(1, k * 4)
        return tuple(cur + off + (root - np.array(body_pos(sign * HW, top_edge(HW) + au[-1] / 2))) * max(0, 1 - k * 4))
    S = c.sheet(au, tv, pos, rest=lambda u, t, sign=sign: (sign * (u / au[-1] - 0.5) * width(t), t), chart=chart, kind=1)
    for i, j in enumerate(rows):
        pairs.append((B[j, col], S[0, i]))
new, root = c.weld(pairs)
orient(c)
print('verts', len(c.X), 'tris', len(c.T))

def back(z):
    lo = np.stack([np.full(len(z), -0.184), yf(z), np.full(len(z), 0.43)], 1)
    hi = np.stack([np.full(len(z), 0.186), yf(z) + 0.028, np.full(len(z), 0.956)], 1)
    return lo, hi
seat = ((-0.216, -0.27, 0.395), (0.210, 0.156, 0.449))
project = boxes_project([back, seat], 0.0095, friction=0.6)
X0 = np.array(c.X); pins = []
for px in (-0.14, -0.05, 0.06, 0.15):
    want = np.array((px, 0.262, TOP))
    i = int(np.argmin(np.linalg.norm(X0 - want, axis=1)))
    c.X[i] = np.array((X0[i][0], 0.258, 0.956 + 0.011)); pins.append(i)
c.settle(project, pins=pins, steps=1800, bend=0.30, thick=0.017, iters=4)
c.smooth(0.35, 3, project)
# long soft folds: a low swell along the hanging direction, on top of what the cloth found
def normals(c):
    X = np.array(c.X); T = np.array(c.T); fn = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); N = np.zeros_like(X)
    for k in range(3): np.add.at(N, T[:, k], fn)
    return X, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
X, N = normals(c)
q = X * (1.0, 1.0, 0.35)
swell = 0.014 * (noise3(q, 0.050, 3) - 0.5) * 2 + 0.006 * (noise3(X * (1.0, 1.0, 0.5), 0.028, 4) - 0.5)
X = X + N * swell[:, None]
project(X, X.copy()); X[pins] = np.array(c.X)[pins]
c.X = list(X)
orient(c)
T = np.array(c.T); K = np.array(c.kind)
half = np.full(len(c.X), 0.0068)
for tri, k, r, ch in zip(c.T, c.kind, c.R, c.chart):
    for v, p in zip(tri, r):
        if k == 1: half[v] = 0.0056 if p[1] < 0.54 else 0.0040
        if k == 2: half[v] = 0.0032
        if k == 0 and p[1] > LEN - 0.06: half[v] = 0.0048
solidify(c, half)
o, info = to_object(c, 'jacket')
me = o.data
for v in me.vertices:                       # a thick edge must not sink into the chair
    pass
# the padding leaves a 4 mm gap on the rail: let the piece down onto it
for v in me.vertices: v.co.z -= 0.0042
x = np.array([v.co[:] for v in me.vertices]); project2 = boxes_project([back, seat], 0.0); project2(x, x.copy())
for i, v in enumerate(me.vertices): v.co = x[i]
decimate(o, 8900)
me.update()
bpy.ops.wm.save_as_mainfile(filepath=f'{W}/jacket.blend', compress=True)

bpy.ops.import_scene.gltf(filepath=f'{ROOT}/items/out/chair_wood_white/chair_wood_white.glb')
chair = [q for q in bpy.context.selected_objects if q.type == 'MESH']
bpy.context.view_layer.update()
vao = vertex_ao(o, chair)
d = texels(o, info, RES, vao)
s, t, pos, kind, chart = d['s'], d['t'], d['pos'], d['kind'], d['chart']
n = len(s)
under = (chart >= 100) & (chart < 200); edge = chart >= 200
s = np.where(under, -s, s)
lum, nor_s, sw, sh = scan('wool_boucle')
lum2, nor2, sw2, sh2 = scan('rough_linen')
body = (kind == 0) & ~edge; sleeve = (kind == 1) & ~edge; neck = (kind == 2) & ~edge
# a sweatshirt is a fine jersey outside: small grain, no weave to speak of
det = sample(nor_s, s / sw * 2.2, t / sh * 2.2).astype(np.float32)
nrm = det.copy(); nrm[:, :2] *= 0.28
# the crew neck: a ribbed band knitted along the neckline
line_ = 0.055 * np.clip(np.abs(s) / HW, 0, 1) ** 1.6 + np.where(np.abs(s) < 0.092, 0.026 * np.cos(math.pi * s / 0.184), 0.0)
neck = body & (t - line_ < 0.030) & (np.abs(s) < 0.115)
rib = neck | (sleeve & (t > 0.535)) | (body & (t > LEN - 0.062))
nrm[rib, 0] += 0.55 * np.cos(2 * math.pi * s[rib] / 0.0068)
jit = noise3(pos, 0.02, 8)
nrm[~rib, 0] += 0.10 * np.cos(2 * math.pi * s[~rib] / 0.0026 + 2 * jit[~rib])
e = 0.004
for cell, amp, seed in ((0.050, 0.20, 31), (0.020, 0.13, 33), (0.009, 0.05, 35)):
    g0 = noise3(pos, cell, seed); gx = noise3(pos + (e, 0, 0), cell, seed) - g0; gz = noise3(pos + (0, 0, e), cell, seed) - g0
    nrm[:, 0] += gx / e * cell * amp; nrm[:, 1] += gz / e * cell * amp
base = np.array((0.175, 0.066, 0.050), np.float32)
alb = np.ones((n, 3), np.float32) * base
fleck = noise3(pos, 0.0022, 11); fleck2 = noise3(pos, 0.0017, 12)
alb += (np.array((0.36, 0.25, 0.22)) - alb) * (sm(fleck, 0.66, 0.84) * 0.26)[:, None]
alb *= (1 - 0.16 * sm(fleck2, 0.64, 0.82))[:, None]
alb *= np.clip(1 + (sample(lum, s / sw * 2.2, t / sh * 2.2) - 1) * 0.10, 0.85, 1.15)[:, None]
alb *= (0.88 + 0.24 * noise3(pos, 0.14, 13))[:, None]
fade = np.clip(sm(pos[:, 2], 0.82, 1.0) * (0.4 + noise3(pos, 0.07, 14)) + sm(noise3(pos, 0.10, 15), 0.62, 0.85) * 0.45, 0, 1)
alb += (np.array((0.30, 0.19, 0.165)) - alb) * (fade * 0.45)[:, None]
alb[rib] *= 0.80
alb[rib] *= (1 + 0.12 * np.cos(2 * math.pi * s[rib] / 0.0068))[:, None]
# seams: armholes, side and sleeve seams, double rows over the ribbing
seam = (body & ((np.abs(np.abs(s) - HW + 0.014) < 0.0013) & (t < 0.30) | (np.abs(t - LEN + 0.066) < 0.0012) | (np.abs(t - LEN + 0.074) < 0.0008))) \
    | (sleeve & ((np.abs(t - 0.531) < 0.0012) | (np.abs(t - 0.012) < 0.0012)))
# the stitched V under the neck of an old sweatshirt, and a lighter lip on the neck band
vee = body & (np.abs(t - (0.135 - np.abs(s) * 1.05)) < 0.0016) & (np.abs(s) < 0.040)
seam |= vee
alb[seam] *= 0.55; nrm[seam, 1] += 0.45
alb[neck] *= 1.15
wear = np.clip((sleeve & (t > 0.57)) * 0.8 + (neck) * 0.45 + (body & (t > LEN - 0.012)) * 0.6, 0, 1) * sm(noise3(pos, 0.010, 16), 0.35, 0.75)
alb += (np.array((0.32, 0.24, 0.21)) - alb) * (wear * 0.6)[:, None]
pill = sm(noise3(pos, 0.0034, 17), 0.76, 0.88) * sm(noise3(pos, 0.07, 18), 0.45, 0.7)
alb += (np.array((0.36, 0.27, 0.25)) - alb) * (pill * 0.5)[:, None]
rough = 0.90 + 0.06 * (noise3(pos, 0.01, 20) - 0.5) - 0.06 * wear
ao = d['ao']
occ = np.clip(0.55 + 0.55 * ao, 0, 1)
alb *= (0.82 + 0.20 * ao)[:, None]
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
maps = write_maps('jacket', d, RES, alb, nrm, rough, occ)
for q_ in chair: bpy.data.objects.remove(q_)
co = np.array([v.co[:] for v in o.data.vertices])
print('jacket min', np.round(co.min(0), 3), 'max', np.round(co.max(0), 3))
material(o, maps)
write_item('jacket_over_chair', o, maps, title='Washed sweatshirt thrown over a chair back',
           sources=[dict(path=f'{ROOT}/items/out/chair_wood_white/chair_wood_white.glb', author='Poly Haven painted_wooden_chair_01 (collider only, not in the file)', page='https://polyhaven.com/a/painted_wooden_chair_01')] + fabric_files('wool_boucle'),
           scripts=['jacket.py', 'clothlib.py', 'lib.py', 'glbw.py', 'uvlib.py'],
           changes=['flat sweatshirt pattern settled over the chair by position-based cloth simulation, then padded to 8-14 mm', 'jersey grain, ribbed bands, seams, fading and pilling drawn by script'],
           extra_meta=dict(material='jacket_jersey', origin='the origin of chair_wood_white: place both with one transform', uses='items/out/chair_wood_white'))

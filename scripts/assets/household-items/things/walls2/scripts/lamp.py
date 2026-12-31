"""table_lamp_cloth_shade: only the shade's surface. The installed body GLB is kept as it is (every mesh, accessor,
picture and node); three pictures are appended and the shade's material alone is pointed at them. The switch file is
copied byte for byte. blender.sh lamp.py"""
import os, sys, math, json, struct
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from common import lin, sm, noise, fbm, lib

ITEM = 'table_lamp_cloth_shade'
BODY = f'{C.INSTALLED}/{ITEM}/{ITEM}__body.glb'
SW = f'{C.ROOT}/hard/out/{ITEM}/{ITEM}__switch.glb'   # with its pictures: install.py takes the shared ones out
SHADE = 'shade:fabric:interior'
W, H = 2048, 1024
def col(*c): return np.array(c, np.float32)
def mix(a, b, m): return a + (b - a) * np.clip(m, 0, 1)[..., None]

g, _, _ = C.read_glb(BODY)
s = g['M'] == SHADE
P, N, U = g['P'][s], g['N'][s], g['U'][s]

# the shade's own axis: outer normals of a cone keep one angle to it
V = P.reshape(-1, 3); Nv = N.reshape(-1, 3)
lo, hi = C.bounds(P)
axis = np.array((0.0, 1.0, 0.0)); centre = (lo + hi) / 2
for _ in range(4):
    rel = V - centre; radial = rel - np.outer(rel @ axis, axis)
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
    outer = (Nv * radial).sum(1) > 0.6
    n = Nv[outer]; _, vec = np.linalg.eigh(np.cov((n - n.mean(0)).T)); a = vec[:, 0]
    axis = a if a[1] > 0 else -a
    h = V[outer] @ axis
    top, bot = V[outer][h > h.max() - 0.004].mean(0), V[outer][h < h.min() + 0.004].mean(0)
    centre = (top + bot) / 2
h = V @ axis; hmin, hmax = h.min(), h.max()
e1 = np.array((0.0, 0.0, -1.0)); e1 -= axis * (e1 @ axis); e1 /= np.linalg.norm(e1); e2 = np.cross(axis, e1)
print('axis', axis.round(3), 'height', round(float(hmax - hmin), 3))

up = U.copy(); up[..., 1] = 1 - up[..., 1]
fid, bar = lib.raster(up, W, H)
mask = fid >= 0
f = fid[mask]; b = bar[mask][..., None]
pos = (P[f] * b).sum(1); nor = (N[f] * b).sum(1)
rel = pos - centre
along = pos @ axis
t = (along - hmin) / (hmax - hmin)                       # 0 lower rim, 1 upper rim
radial = rel - np.outer(rel @ axis, axis); rad = np.linalg.norm(radial, axis=1)
theta = np.arctan2(radial @ e2, radial @ e1)             # 0 at the back
arc = theta * np.maximum(rad, 0.05)
down = (hmax - along); above = (along - hmin)
outside = (nor * radial).sum(1) > 0
q = np.stack([arc, along], -1)

# old cream linen, yellowed
alb = np.ones((len(f), 3), np.float32) * col(0.550, 0.470, 0.325)
warp = noise(np.stack([arc / 0.9, along / 14], -1), 0.0016, 2); weft = noise(np.stack([arc / 14, along / 0.9], -1), 0.0016, 3)
slub = sm(noise(np.stack([arc, along * 9], -1), 0.012, 4), 0.72, 0.9)
alb *= (1 + (warp - 0.5) * 0.13 + (weft - 0.5) * 0.13 - slub * 0.05)[:, None]
alb *= (1 + (fbm(pos, 0.11, 5) - 0.5) * 0.11)[:, None]
alb = mix(alb, col(0.46, 0.355, 0.205), sm(fbm(pos, 0.075, 6), 0.48, 0.78) * 0.45)
alb = mix(alb, alb * col(0.91, 0.855, 0.75), sm(t + (fbm(pos, 0.05, 7) - 0.5) * 0.5, 0.45, 1.0))     # darker and yellower towards the top
fox = sm(noise(pos, 0.0045, 8), 0.83, 0.94) * sm(fbm(pos, 0.06, 9), 0.5, 0.72)
alb = mix(alb, col(0.24, 0.135, 0.055), fox * 0.5)
# one old water mark low on the front right
stain = np.linalg.norm((pos - (centre + axis * (-0.075) + e1 * -0.17 + e2 * -0.05)) * (1.0, 1.7, 1.0), axis=1) + (fbm(pos, 0.030, 10) - 0.5) * 0.075 + (fbm(pos, 0.006, 11) - 0.5) * 0.012
wet = sm(fbm(pos, 0.045, 12), 0.35, 0.7)                                   # the tide line breaks up and fades
alb = mix(alb, alb * col(0.91, 0.84, 0.68), (1 - sm(stain, 0.030, 0.050)) * 0.30 + np.exp(-((stain - 0.040) / 0.0026) ** 2) * 0.45 * wet)

height = (warp - 0.5) * 0.00010 + (weft - 0.5) * 0.00010 + slub * 0.00012
# the wire frame: six ribs the cloth has drawn tight over, faint
rib = np.abs((theta % (math.pi / 3)) - math.pi / 6) * np.maximum(rad, 0.05)     # none dead in front or on the seam
height += 0.00035 * np.exp(-(rib / 0.006) ** 2) * outside
alb = mix(alb, alb * 0.93, np.exp(-(rib / 0.0035) ** 2) * 0.35)
# the seam down the back: a lapped edge and its stitches
sx = arc
lap = (sx > -0.001) & (sx < 0.009)
height += 0.00055 * sm(sx, -0.0012, 0.0) * (1 - sm(sx, 0.008, 0.012))
alb = mix(alb, alb * col(0.88, 0.85, 0.78), lap * 1.0)
alb = mix(alb, col(0.19, 0.14, 0.08), np.exp(-((sx + 0.0008) / 0.0008) ** 2) * 0.75)
stitch = (np.abs(sx - 0.0062) < 0.0006) & (np.sin(along * 2 * math.pi / 0.0052) > -0.2)
alb = mix(alb, col(0.66, 0.60, 0.46), stitch * 0.8); height += 0.0002 * stitch
# trim tape folded over both rims
for dist, wide, seed in ((down, 0.0125, 21), (above, 0.0135, 22)):
    d = dist + (noise(np.stack([arc, arc * 0], -1), 0.05, seed) - 0.5) * 0.0016
    band = 1 - sm(d, wide - 0.0006, wide + 0.0006)
    twill = np.sin((arc + along) * 2 * math.pi / 0.0026)
    tape = col(0.385, 0.305, 0.175) * (1 + twill * 0.10 + (noise(q, 0.0022, seed) - 0.5) * 0.22 + (fbm(pos, 0.05, seed + 1) - 0.5) * 0.2)[:, None]
    alb = mix(alb, tape, band)
    alb = mix(alb, col(0.12, 0.085, 0.045), np.exp(-((d - wide - 0.0009) / 0.0009) ** 2) * 0.55)
    for off in (0.0018, wide - 0.0018):
        alb = mix(alb, col(0.55, 0.47, 0.31), (np.abs(d - off) < 0.0005) & (np.sin(arc * 2 * math.pi / 0.0042) > 0))
    height += 0.00075 * band + 0.00005 * twill * band
# dust lies on the upper edge and thins down the slope; a little greyness near the foot
dust = (1 - sm(down, 0.004, 0.050)) * sm(fbm(pos, 0.022, 31), 0.25, 0.75) + (1 - sm(down, 0.0, 0.009)) * 0.55
alb = mix(alb, col(0.29, 0.265, 0.225), np.clip(dust, 0, 1) * 0.70 * np.where(outside, 1.0, 0.6))
fleck = sm(noise(pos, 0.0017, 32), 0.87, 0.95) * (1 - sm(down, 0.02, 0.08))
alb = mix(alb, col(0.14, 0.12, 0.095), fleck * 0.55)
rough = 0.90 + 0.07 * (noise(q, 0.008, 33) - 0.5) + np.clip(dust, 0, 1) * 0.05
alb[~outside] *= col(0.97, 0.95, 0.90)
occ = np.where(outside, 1.0, 0.72 + 0.20 * (1 - sm(np.abs(t - 0.5), 0.2, 0.5)))

def full(v, fill):
    a = np.full((H, W) + v.shape[1:], fill, np.float32); a[mask] = v; return a
# metres a texel covers across and down, per triangle
duv = np.stack([(up[:, 1] - up[:, 0]) * (W, H), (up[:, 2] - up[:, 0]) * (W, H)], 1)
dp = np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]], 1)
jac = np.zeros((len(P), 2, 3))
for i in range(len(P)):
    if abs(np.linalg.det(duv[i])) > 1e-9: jac[i] = np.linalg.solve(duv[i], dp[i])
mx = np.clip(np.linalg.norm(jac[:, 0], axis=1), 1e-4, 0.01); my = np.clip(np.linalg.norm(jac[:, 1], axis=1), 1e-4, 0.01)
Hm = lib.dilate(full(height.astype(np.float32), 0.0)[..., None], mask, 4)[..., 0]
dy, dx = np.gradient(Hm)
nrm = np.stack([-dx / full(mx[f].astype(np.float32), 1.0), dy / full(my[f].astype(np.float32), 1.0), np.ones_like(dx)], -1)
nrm[~mask] = (0, 0, 1); nrm[..., :2] = np.clip(nrm[..., :2], -0.9, 0.9)
nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
A = lib.dilate(full(alb.astype(np.float32), 0.0), mask, 10)
R = lib.dilate(full(rough.astype(np.float32), 0.0)[..., None], mask, 10)[..., 0]
O = lib.dilate(full(occ.astype(np.float32), 0.0)[..., None], mask, 10)[..., 0]
nrm = lib.dilate(nrm.astype(np.float32), mask, 10)
grown = lib.dilate(mask.astype(np.float32)[..., None], mask, 10)[..., 0] > 0.5
A[~grown] = (0.5, 0.44, 0.32); R[~grown] = 0.9; O[~grown] = 1
print('shade mean linear albedo, outside', alb[outside].mean(0).round(3), 'clear of trim', alb[outside & (down > 0.06) & (above > 0.02)].mean(0).round(3))
images = C.maps('table_lamp_cloth_shade_shade', A, R, O, np.zeros_like(R), nrm)

# graft: append the pictures, point the shade's material at them, leave all else
j, blob, _ = C.parse(BODY)
blob = bytearray(blob[:j['buffers'][0]['byteLength']])
tex = {}
for key, data in images.items():
    while len(blob) % 4: blob.append(0)
    j['bufferViews'].append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data))); blob.extend(data)
    j['images'].append(dict(mimeType='image/jpeg', bufferView=len(j['bufferViews']) - 1, name=key))
    j['textures'].append(dict(source=len(j['images']) - 1, sampler=0)); tex[key.rsplit('_', 1)[1]] = len(j['textures']) - 1
m = next(m for m in j['materials'] if m['name'] == SHADE)
m['pbrMetallicRoughness']['baseColorTexture'] = dict(index=tex['albedo'])
m['pbrMetallicRoughness']['metallicRoughnessTexture'] = dict(index=tex['orm'])
m['normalTexture'] = dict(index=tex['normal']); m['occlusionTexture'] = dict(index=tex['orm'])
while len(blob) % 4: blob.append(0)
j['buffers'][0]['byteLength'] = len(blob)
js = json.dumps(j, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
body = struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(blob)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(blob), b'BIN\0') + bytes(blob)

old = json.load(open(f'{C.ASSETS}/{ITEM}/{ITEM}.provenance.json'))
src = [dict(C.source(BODY, author='this project', licence='CC0-1.0', page='not published: original model', use='the installed lamp body; all but the shade surface kept'))] + old['sourceFiles']
C.finish(ITEM, {f'{ITEM}__body.glb': body, f'{ITEM}__switch.glb': open(SW, 'rb').read()}, title='table lamp with an old cream linen shade',
         changes=['only the shade\'s surface is new (its own colour, normal and ORM pictures): old cream linen over a wire frame, yellowed and darker at the top, dust on the upper edge, a lapped stitched seam at the back, trim tape at both rims, an old water mark',
                  'every mesh, accessor, node, other material and picture of the installed body is unchanged; the switch file is byte for byte the one of the first set'],
         sources=src, boxes=json.load(open(f'{C.ASSETS}/{ITEM}/collision.json'))['boxes'], scripts=['lamp.py', 'common.py', 'lib.py', 'uvlib.py'], old_prov=old)

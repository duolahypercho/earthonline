"""A small framed rose plate (Redoute, 1824) under no glass: the CC0 frame scan with its rails CUT shorter
(moulding section unscaled), a slipped cream mount, matte cockled paper, hung 0.5 degree off.
Origin: middle of the back, on the wall. bl.sh picture_frame_thin_print.py"""
import bpy, csv, datetime, hashlib, json, math, os, struct, sys
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit, lib, build, check
from lib import fbm, sstep, vnoise

ITEM, SRC = 'picture_frame_thin_print', 'picture_frame_tall_poster'
SRC_DIR = f'{lib.TEAM}/items/out/{SRC}'
OUT = os.path.join(lib.OUT, ITEM)
os.makedirs(OUT, exist_ok=True)
OUTER_W, OUTER_H = 0.430, 0.560
ROLL = math.radians(0.5)
lin = kit.lin

raw = open(f'{SRC_DIR}/{SRC}.glb', 'rb').read()
jl = struct.unpack_from('<I', raw, 12)[0]; J = json.loads(raw[20:20 + jl]); BLOB = raw[28 + jl:]

def acc(i):
    a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]
    t = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a['componentType']]; n = {'VEC3': 3, 'VEC2': 2, 'SCALAR': 1}[a['type']]
    return np.frombuffer(blob := BLOB, t, a['count'] * n, v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(a['count'], n)

def image(tex):
    im = J['images'][J['textures'][tex['index']]['source']]; v = J['bufferViews'][im['bufferView']]
    return BLOB[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]

prims = {J['materials'][p['material']]['name']: p for p in J['meshes'][0]['primitives']}
wood_name = next(n for n in prims if ':wood' in n)
art_name = next(n for n in prims if '_art:' in n)
p = prims[wood_name]
idx = acc(p['indices']).reshape(-1, 3).astype(np.int64)
TRI = np.concatenate([acc(p['attributes'][k]).astype(float)[idx] for k in ('POSITION', 'NORMAL', 'TEXCOORD_0')], -1)   # (n, 3, 8)
ow, oh = 2 * np.abs(TRI[..., 0]).max(), 2 * np.abs(TRI[..., 1]).max()
cx, cy = (ow - OUTER_W) / 2, (oh - OUTER_H) / 2        # half of the length taken out of each rail

def clip(poly, axis, sign, at):
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        da, db = sign * a[axis] - at, sign * b[axis] - at
        if da >= 0: out.append(a)
        if (da >= 0) != (db >= 0): out.append(a + (b - a) * (da / (da - db)))
    return out

cut = []
for sx in (-1, 1):
    for sy in (-1, 1):
        for t in TRI:
            q = clip(clip(list(t), 0, sx, cx), 1, sy, cy)
            for k in range(1, len(q) - 1):
                tri = np.array([q[0], q[k], q[k + 1]])
                tri[:, 0] -= sx * cx; tri[:, 1] -= sy * cy
                if np.linalg.norm(np.cross(tri[1, :3] - tri[0, :3], tri[2, :3] - tri[0, :3])) > 2e-9:
                    cut.append(tri)
W = np.array(cut)
art_P = acc(prims[art_name]['attributes']['POSITION'])
z0 = float(art_P[:, 2].mean())
hx, hy = float(np.abs(art_P[:, 0]).max()) - cx, float(np.abs(art_P[:, 1]).max()) - cy
# the frame's inner lip as seen from the front: nearest wood to the middle, above the art
front = W[..., :3].reshape(-1, 3); front = front[front[:, 2] > z0 + 0.001]
lip_y = float(np.min(front[:, 1][(front[:, 1] > 0) & (np.abs(front[:, 0]) < 0.1)]))
lip_x = float(np.min(front[:, 0][(front[:, 0] > 0) & (np.abs(front[:, 1]) < 0.1)]))
print('outer', round(OUTER_W, 3), round(OUTER_H, 3), 'art half', round(hx, 4), round(hy, 4), 'lip half', round(lip_x, 4), round(lip_y, 4))

# ---------------------------------------------------------------- the picture: mount, paper, plate
plate = next(r for r in csv.DictReader(open(f'{lib.LIVING}/downloads/manifest.csv')) if r['id'] == 'redoute_rose')
img = build.lin(build.load_px(f'{lib.LIVING}/{plate["file"]}')[..., :3]).astype(np.float32)
ih, iw = img.shape[:2]
TW = 1024; TH = int(round(TW * hy / hx)); D = TW / (2 * hx)
x, y = np.meshgrid(((np.arange(TW) + 0.5) / TW - 0.5) * 2 * hx, (0.5 - (np.arange(TH) + 0.5) / TH) * 2 * hy)
P = np.stack([x, y, np.zeros_like(x)], -1).astype(np.float32)
PW = 0.232; PH = PW * ih / iw                      # the plate as hung
YC = 0.006                                          # a mount's bottom border is left the wider
slip = 0.0027
ang = -slip / (2 * lip_x)                           # the mount's right top corner has dropped
u, v = x * math.cos(ang) + (y - YC) * math.sin(ang), -x * math.sin(ang) + (y - YC) * math.cos(ang)
alb = (lin((214, 204, 176)) * (1 + (fbm(P, 0.06, 3) - 0.5) * 0.08 + (vnoise(P / 0.0012, 4) - 0.5) * 0.06)[..., None]).astype(np.float32)
inside = (np.abs(u) < PW / 2) & (np.abs(v) < PH / 2)
bevel = (np.abs(u) < PW / 2 + 0.0026) & (np.abs(v) < PH / 2 + 0.0026) & ~inside
alb[bevel] = lin((228, 222, 204))
px = np.clip(((u + PW / 2) / PW * iw).astype(int), 0, iw - 1); py = np.clip(((PH / 2 - v) / PH * ih).astype(int), 0, ih - 1)
# a box filter over the source pixels one texel covers, so fine engraving lines do not sparkle
k = max(1, int(round(iw / (PW * D))))
acc_ = sum(img[np.clip(py + j, 0, ih - 1), np.clip(px + i, 0, iw - 1)] for i in range(k) for j in range(k)) / (k * k)
paper = acc_ * 0.90 + 0.015                          # inks faded a little
paper = paper * lin((226, 210, 172)) / 0.93
paper *= (1 + (fbm(P, 0.045, 9) - 0.5) * 0.10)[..., None]
edge = np.minimum(PW / 2 - np.abs(u), PH / 2 - np.abs(v))
brown = (1 - sstep(0.0, 0.022, edge)) * (0.4 + 0.6 * fbm(P, 0.02, 11))
paper += (lin((168, 134, 86)) - paper) * (brown * 0.35)[..., None]
fox = (vnoise(P / 0.0028, 13) > 0.905) * sstep(0.45, 0.75, fbm(P, 0.05, 15))
paper += (lin((146, 104, 62)) - paper) * (fox * 0.5)[..., None]
alb[inside] = paper[inside]
# where the mount has slipped, its backing board shows as a thin wedge under the top lip
gap = (x + lip_x) / (2 * lip_x) * slip
wedge = (y > lip_y - 0.0004 - np.clip(gap, 0, slip)) & (np.abs(x) < lip_x + 0.004)
alb[wedge] = lin((104, 82, 58))
alb = np.clip(alb, 0.035, 0.80)
cockle = lambda X, Y: 0.0007 * np.sin(X * 61 + Y * 17) * np.sin(Y * 43 - X * 9) + 0.0004 * np.sin(X * 23 - Y * 71)
h = np.where(inside, 0.00008 * (vnoise(P / 0.0016, 21) - 0.5) + 0.00005, 0.00010 * (vnoise(P / 0.0009, 22) - 0.5))
h = h + np.where(inside, cockle(u, v), 0.0) * 0.5
dx = np.gradient(h, axis=1) * D; dy = -np.gradient(h, axis=0) * D
nn = lib.norm(np.stack([-dx, -dy, np.ones_like(dx)], -1))
orm = np.stack([np.ones_like(x), np.full(x.shape, 0.82) + (fbm(P, 0.03, 23) - 0.5) * 0.08, np.zeros_like(x)], -1)

nx, ny = 13, 17
gx = np.linspace(-hx, hx, nx); gy = np.linspace(-hy, hy, ny)
def vert(i, j):
    X, Y = gx[j], gy[i]
    iu = max(0.0, 1 - max(abs(X) / (PW / 2), abs(Y - YC) / (PH / 2)) ** 6)
    return np.array((X, Y, z0 + 0.0002 + (cockle(X, Y - YC) + 0.0011) * 0.6 * iu))
V_ = np.array([[vert(i, j) for j in range(nx)] for i in range(ny)])
N_ = lib.norm(np.cross(np.gradient(V_, axis=1), np.gradient(V_, axis=0)))
U_ = np.array([[((gx[j] + hx) / (2 * hx), (hy - gy[i]) / (2 * hy)) for j in range(nx)] for i in range(ny)])
art = []
for i in range(ny - 1):
    for j in range(nx - 1):
        c = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
        for t in ((0, 1, 2), (0, 2, 3)):
            art.append(np.array([np.r_[V_[c[k]], N_[c[k]], U_[c[k]]] for k in t]))
A = np.array(art)

# ---------------------------------------------------------------- write
R = np.array([[math.cos(ROLL), -math.sin(ROLL), 0], [math.sin(ROLL), math.cos(ROLL), 0], [0, 0, 1]])
names = [f'{ITEM}_wood:wood:interior', f'{ITEM}_art:interior']
allT = np.concatenate([W, A])
geo = dict(P=allT[..., :3] @ R.T, N=lib.norm(allT[..., 3:6] @ R.T), U=allT[..., 6:8], M=np.array([names[0]] * len(W) + [names[1]] * len(A)))
wm = next(m for m in J['materials'] if m['name'] == wood_name)
images = {'wood_albedo': image(wm['pbrMetallicRoughness']['baseColorTexture']), 'wood_orm': image(wm['pbrMetallicRoughness']['metallicRoughnessTexture']),
          'wood_normal': image(wm['normalTexture']), f'{ITEM}_albedo': build.jpg_bytes(build.srgb(alb).astype(np.float32), 95),
          f'{ITEM}_normal': build.jpg_bytes((nn * 0.5 + 0.5).astype(np.float32), 95), f'{ITEM}_orm': build.jpg_bytes(orm.astype(np.float32), 95)}
mats = {names[0]: dict(name=names[0], metal=1.0, rough=1.0, albedo='wood_albedo', normal='wood_normal', orm='wood_orm'),
        names[1]: dict(name=names[1], metal=0.0, rough=1.0, albedo=f'{ITEM}_albedo', normal=f'{ITEM}_normal', orm=f'{ITEM}_orm')}
path = f'{OUT}/{ITEM}.glb'
blob = build.write_glb(path, [('body', np.zeros(3), geo)], mats, images,
                       dict(item=ITEM, license='CC0-1.0', source='Poly Haven hanging_picture_frame_01 (CC0), cut; public domain plate'))
m = check.measure(path)
lo, hi = geo['P'].reshape(-1, 3).min(0), geo['P'].reshape(-1, 3).max(0)
size = lib.r4(hi - lo)
uv = m['uv'][names[1]]
meta = dict(item=ITEM, front='+Z', mount='wall', size_m=size, bounds_min=lib.r4(lo), bounds_max=lib.r4(hi), triangles=m['triangles'], triangle_limit=3200,
            textures=m['textures'], median_texels_per_m=uv['px_per_m_p50'], references=['the plate itself; refs/photos (small framed prints on house walls)'],
            size_sources=dict(frame='scan 0.594 x 0.841 x 0.0157 m, its rails cut to 0.430 x 0.560; moulding section as scanned', plate='0.232 m wide as hung (chosen)'),
            hung_roll_deg=0.5, groups=[])
json.dump(meta, open(f'{OUT}/{ITEM}.meta.json', 'w'), indent=1)
json.dump(dict(item=ITEM, front='+Z', boxes=[]), open(f'{OUT}/collision.json', 'w'), indent=1)
fails = [f'{k} {m[k]}' for k in ('bad_normals', 'zero_area', 'inside_out_closed_shells') if m[k]]
if m['triangles'] > 3200: fails.append('over triangle limit')
if lo[2] < -0.0011: fails.append('behind the wall')
json.dump(dict(item=ITEM, fails=fails, measure=m), open(f'{OUT}/check.json', 'w'), indent=1)
sp = json.load(open(f'{SRC_DIR}/{SRC}.provenance.json'))
src_glb = f'{SRC_DIR}/{SRC}.glb'
prov = dict(version=f'things-{ITEM}-v1', title='framed rose plate', author='this project', page='not published: cut and reprinted from the sources below', licence='CC0-1.0', front='+Z',
            changes=['frame rails cut to a shorter length (mitres and moulding section unchanged), glass and placeholder poster removed, new mount and plate, hung 0.5 degree off'],
            pivotAnchor='middle of the back, on the wall; front +Z',
            assets={ITEM: dict(path=f'public/assets/items/{ITEM}/{ITEM}.glb', sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob), triangles=m['triangles'], dimensionsM=size)},
            sourceFiles=[dict(file=f'items/out/{SRC}/{SRC}.glb', page=sp['page'], author=sp['author'], licence=sp['licence'], sha256=hashlib.sha256(open(src_glb, 'rb').read()).hexdigest(), bytes=os.path.getsize(src_glb)),
                         dict(file=plate['file'], page=plate['page'], author=plate['author'], date=plate['date'], licence=plate['licence'], url=plate['download_url'], sha256=plate['sha256'], bytes=int(plate['bytes']))],
            fonts=[], generator=dict(scripts={f: kit.sha_file(os.path.join(HERE, f)) for f in ('lib.py', 'build.py', 'check.py', f'{ITEM}.py')}, blender=bpy.app.version_string, date=datetime.date.today().isoformat()))
json.dump(prov, open(f'{OUT}/{ITEM}.provenance.json', 'w'), indent=1)
print('BUILT', ITEM, size, 'tris', m['triangles'], 'texels/m', uv['px_per_m_p50'], 'min_z', round(float(lo[2]), 4), 'boundary', m['boundary_edges'], 'FAIL' if fails else 'PASS', fails)

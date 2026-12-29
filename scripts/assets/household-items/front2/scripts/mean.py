"""blender -b ... --python mean.py -- [--write]: area-weighted mean albedo of the painted front faces, old (front/out) and new.
--write multiplies gain.json by old/new (linear luminance) so the next build lands on the old mean."""
import bpy, json, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
F2 = os.path.dirname(HERE)
OLD, NEW = os.path.join(os.path.dirname(F2), 'front', 'out'), os.path.join(F2, 'out')
ITEMS = ('garage_door', 'garage_door_plain', 'garage_door_glazed')


def mean(path):
    b = open(path, 'rb').read()
    jl = struct.unpack_from('<I', b, 12)[0]; j = json.loads(b[20:20 + jl]); blob = b[28 + jl:]

    def acc(i):
        a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]
        t = {5126: np.float32, 5125: np.uint32}[a['componentType']]; n = {'VEC3': 3, 'VEC2': 2, 'SCALAR': 1, 'VEC4': 4}[a['type']]
        return np.frombuffer(blob, t, a['count'] * n, v.get('byteOffset', 0)).reshape(a['count'], n)

    def img(i):
        v = j['bufferViews'][j['images'][j['textures'][i]['source']]['bufferView']]
        p = os.path.join(bpy.app.tempdir, 'in.jpg')
        open(p, 'wb').write(blob[v['byteOffset']:v['byteOffset'] + v['byteLength']])
        im = bpy.data.images.load(p)
        im.colorspace_settings.name = 'Non-Color'
        w, h = im.size
        a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a)
        bpy.data.images.remove(im)
        return np.flipud(a.reshape(h, w, 4))[..., :3].astype(np.float64)
    rng = np.random.default_rng(0)
    tris, uvs = [], []
    mat0 = None
    for node in j['nodes']:
        for p in j['meshes'][node['mesh']]['primitives']:
            m = j['materials'][p['material']]
            if m['name'].startswith(('steelbare', 'zinc', 'pane', 'seal', 'dark')):
                continue
            mat0 = m
            at = p['attributes']; idx = acc(p['indices']).reshape(-1, 3)
            P, N, U = acc(at['POSITION'])[idx], acc(at['NORMAL'])[idx], acc(at['TEXCOORD_0'])[idx]
            s = N[:, :, 2].mean(1) > 0.5
            tris.append(P[s]); uvs.append(U[s])
    P, U = np.concatenate(tris).astype(float), np.concatenate(uvs).astype(float)
    area = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    pick = rng.choice(len(P), 600000, p=area / area.sum())
    r = np.sqrt(rng.random(len(pick))); q = rng.random(len(pick))
    w = np.stack([1 - r, r * (1 - q), r * q], 1)
    uv = np.einsum('ij,ijk->ik', w, U[pick])
    alb = img(mat0['pbrMetallicRoughness']['baseColorTexture']['index'])
    ao = img(mat0['occlusionTexture']['index'])[..., 0]
    H, W = alb.shape[:2]
    x = np.clip((uv[:, 0] * W).astype(int), 0, W - 1); y = np.clip((uv[:, 1] * H).astype(int), 0, H - 1)
    c = alb[y, x]
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    a = ao[y, x]
    return lin.mean(0), c.mean(0) * 255, float(a.mean()), float((a < 0.8).mean())


Y = np.array([0.2126, 0.7152, 0.0722])
gp = os.path.join(HERE, 'gain.json')
g = json.load(open(gp)) if os.path.exists(gp) else {}
for it in ITEMS:
    if not os.path.exists(f'{NEW}/{it}/{it}.glb'):
        continue
    o, n = mean(f'{OLD}/{it}/{it}.glb'), mean(f'{NEW}/{it}/{it}.glb')
    print(it, 'old lin', o[0].round(4), 'srgb', o[1].round(1), 'ao', round(o[2], 3), '\n   new lin', n[0].round(4), 'srgb', n[1].round(1),
          'ao', round(n[2], 3), 'share<0.8', round(n[3], 3), '\n   lum ratio new/old', round(float(n[0] @ Y / (o[0] @ Y)), 4), 'per channel', (n[0] / o[0]).round(3))
    if '--write' in sys.argv:
        g[it] = round(g.get(it, 1.0) * float(o[0] @ Y / (n[0] @ Y)), 4)
if '--write' in sys.argv:
    json.dump(g, open(gp, 'w'), indent=1)
    print(g)

"""Run after laundry.py. The hem lips (the last triangles, two per quad, added by clothlib.rim) reused the cloth's own
texels. Each lip quad gets a piece of its own in the empty part of the atlas, with the same picture copied into it
(normals turned with the piece). Positions, normals and every other UV are written back unchanged.
unshare.py FIRST_LIP_TRIANGLE"""
import os, sys, json, math, hashlib, datetime
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
ROOT_ = ROOT
sys.path.append(f'{ROOT_}/items/src-scripts')
import check, uvlib
first = int(args()[0]); name = 'laundry_line'; d = f'{OUT}/{name}'; res = 2048; PX = 746.0; PAD = 4
path = f'{d}/{name}.glb'
g, _, j = check.read_glb(path)
assert [m['name'] for m in j['materials']] == ['laundry_line:atlas'] and len(j['nodes']) == 1
P, U = g['P'], g['U'].copy()
assert (len(P) - first) % 2 == 0
maps = {k: load(f'{W}/laundry_{k}.jpg')[..., :3].copy() for k in ('albedo', 'normal', 'orm')}
src = {k: v.copy() for k, v in maps.items()}
# nothing but the lips may be where the new pieces go
taken = np.zeros((res, res), bool)
fid, _ = raster(np.stack([U[..., 0], 1 - U[..., 1]], -1), res, res); taken = fid >= 0
free_rows = int(np.nonzero(taken.any(1))[0].min()) - 8
print('free rows', free_rows)
quads = []
for i in range(first, len(P), 2):
    keys = {}
    for t in (i, i + 1):
        for c in range(3): keys.setdefault(tuple(np.round(P[t, c], 6)), []).append((t, c))
    assert len(keys) == 4, 'a lip is not a quad'
    shared = [k for k, v in keys.items() if len(v) == 2]; assert len(shared) == 2
    # rim(): face (b, a, made_a, made_b). The two corners of the cloth's edge are those the body also has.
    quads.append((i, keys))
body = {tuple(np.round(p, 6)) for p in P[:first].reshape(-1, 3)}
x = y = PAD; row = 0
for i, keys in sorted(quads, key=lambda q: q[0]):
    edge = [k for k in keys if k in body]; lip = [k for k in keys if k not in body]
    assert len(edge) == 2 and len(lip) == 2, 'lip corners not told apart'
    a, b = (np.array(k) for k in edge)
    # pair every lip corner with the edge corner it hangs from (they share a side of one of the two triangles)
    l0 = min(lip, key=lambda k: np.linalg.norm(np.array(k) - a))
    l1 = [k for k in lip if k != l0][0]
    ka, kb, ma, mb = edge[0], edge[1], l0, l1
    uv = {k: U[v[0]] for k, v in keys.items()}
    L = max(np.linalg.norm(b - a) * PX, 4.0)
    h = max((np.linalg.norm(np.array(ma) - a) + np.linalg.norm(np.array(mb) - b)) / 2 * PX, 4.0)
    w, hh = int(math.ceil(L)), int(math.ceil(h))
    if x + w + PAD > res: x = PAD; y += row + 2 * PAD; row = 0
    assert y + hh + PAD < free_rows, 'no room'
    row = max(row, hh)
    A, B, MA, MB = (uv[k] * res for k in (ka, kb, ma, mb))           # (column, row) of the file
    e = B - A; inw = (MA + MB) / 2 - (A + B) / 2
    turn = 1.0 if e[0] * inw[1] - e[1] * inw[0] > 0 else -1.0        # the piece keeps its handedness
    y0, y1 = (y, y + h) if turn > 0 else (y + h, y)
    new = {ka: (x, y0), kb: (x + L, y0), ma: (x, y1), mb: (x + L, y1)}
    X, Y = np.meshgrid(np.arange(x - PAD, x + w + PAD) + 0.5, np.arange(y - PAD, y + hh + PAD) + 0.5)
    s = np.clip((X - x) / L, 0, 1)[..., None]; t = np.clip((Y - y) / h, 0, 1)[..., None]
    if turn < 0: t = 1 - t
    q = (A * (1 - s) + B * s) * (1 - t) + (MA * (1 - s) + MB * s) * t
    qx = np.clip(q[..., 0].astype(int), 0, res - 1); qy = np.clip(q[..., 1].astype(int), 0, res - 1)
    th = -math.atan2(e[1], e[0])                                      # old edge direction -> the new +column
    for k in maps:
        px = src[k][qy, qx]
        if k == 'normal':
            n = px * 2 - 1
            nx, nrow = n[..., 0], -n[..., 1]
            px = np.stack([nx * math.cos(th) - nrow * math.sin(th), -(nx * math.sin(th) + nrow * math.cos(th)), n[..., 2]], -1) * 0.5 + 0.5
        maps[k][y - PAD:y + hh + PAD, x - PAD:x + w + PAD] = px
    for k, v in keys.items():
        for t_, c in v: U[t_, c] = np.array(new[k]) / res
    x += w + 2 * PAD
images = {}
for k, v in maps.items():
    p = f'{W}/laundry_{k}_unshared.jpg'; save(v, p, 'JPEG', 93); images[k] = open(p, 'rb').read()
mats = {'laundry_line:atlas': dict(name='laundry_line:atlas', metal=1.0, rough=1.0, albedo='albedo', normal='normal', orm='orm', doubleSided=True, mask=False)}
out = dict(P=P, N=g['N'], U=U, M=g['M'])
b = glbw.write_glb(path, [('body', np.zeros(3), out)], mats, images, j['asset']['extras'])
g2, _, _ = check.read_glb(path)
assert np.array_equal(g2['P'], P) and np.array_equal(g2['N'], g['N']) and np.array_equal(g2['U'][:first], g['U'][:first])
h = hashlib.sha256(b).hexdigest()
prov = json.load(open(f'{d}/{name}.provenance.json'))
prov['assets'][name].update(sha256=h, bytes=len(b))
for f in ('laundry.py', 'unshare.py'):
    prov['generator']['scripts'][f] = hashlib.sha256(open(f'{HERE}/{f}', 'rb').read()).hexdigest()
line = 'hem lips given their own atlas pieces (unshare.py)'
if line not in prov['changes']: prov['changes'].append(line)
json.dump(prov, open(f'{d}/{name}.provenance.json', 'w'), indent=1)
meta = json.load(open(f'{d}/{name}.meta.json'))
meta['files'][f'{name}.glb'].update(sha256=h, bytes=len(b)); meta['uv'] = uvlib.stats(U, P, res=2048, texres=2048); meta['changes'] = prov['changes']
json.dump(meta, open(f'{d}/{name}.meta.json', 'w'), indent=1)
print('UNSHARED', len(quads), 'lips, rows used to', y + row, 'sha', h, 'bytes', len(b), 'uv', meta['uv'])

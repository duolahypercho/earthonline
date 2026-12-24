"""Re-read and re-import every GLB (the items' own measure, items/src-scripts/check.py), then the floor's checks:
outline on its rectangle and the same left and right, top height, cover, textures, hashes, empty collision, the
installer's halving limit, and no piece over another or over the oak floors in either plan."""
import bpy, os, sys, json, glob, hashlib, math, importlib.util
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
SRC = os.path.join(ROOT, 'items', 'src-scripts')
sys.path.append(SRC)
def module(name, file):
    s = importlib.util.spec_from_file_location(name, os.path.join(SRC, file)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
ic = module('items_check', 'check.py'); ins = module('items_install', 'install.py')
sys.path.append(ROOT)
import check_installed

def outline(P, fn):
    T = P[fn[:, 1] > 1e-12][..., [0, 2]]
    zmin, zmax = T[..., 1].min(), T[..., 1].max()
    worst = 0.0
    for z in np.arange(zmin + 0.0021, zmax - 0.001, 0.005):
        xs = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a = T[:, i]; b = T[:, j]
            s = (a[:, 1] - z) * (b[:, 1] - z) < 0
            k = (z - a[s, 1]) / (b[s, 1] - a[s, 1])
            xs.append(a[s, 0] + (b[s, 0] - a[s, 0]) * k)
        xs = np.concatenate(xs)
        if len(xs): worst = max(worst, abs(float(xs.min() + xs.max())))
    return worst

oak = ic.read_glb(os.path.join(ROOT, 'floor', 'out', 'floor_oak_threshold_100', 'floor_oak_threshold_100.glb'))
oak_maps = sorted(hashlib.sha256(i).hexdigest() for i in check_installed.Glb(open(os.path.join(ROOT, 'floor', 'out', 'floor_oak_threshold_100', 'floor_oak_threshold_100.glb'), 'rb').read()).images())
allfails = 0; boxes = {}
for d in sorted(glob.glob(OUT + "/floor_*")):
    name = os.path.basename(d); f = f'{d}/{name}.glb'
    r = ic.measure(f)
    objs = ic.load(f)
    r['blender_import_tris'] = sum(len(p.vertices) - 2 for o in objs for p in o.data.polygons)
    missing = [i.name for i in bpy.data.images if i.source == 'FILE' and i.size[0] == 0]
    r['sha256'] = hashlib.sha256(open(f, 'rb').read()).hexdigest(); r['bytes'] = os.path.getsize(f)
    meta = json.load(open(f'{d}/{name}.meta.json')); prov = json.load(open(f'{d}/{name}.provenance.json'))
    fails = []
    if missing: fails.append(f'missing textures {missing}')
    if r['nonmanifold_edges']: fails.append('non-manifold edges')
    if r['bad_normals']: fails.append('non-unit normals')
    if r['normals_against_face_pct'] > 0.5: fails.append('normals against their face')
    if r['inside_out_closed_shells']: fails.append('inside-out shells')
    if r['zero_area']: fails.append('zero-area triangles')
    for m, u in r['uv'].items():
        if u['overlap_pct'] > 0.1 and m not in meta['shared_uv_declared']: fails.append('UV overlap')
        if u['zero_uv_area_tris']: fails.append('collapsed-UV triangles')
        if min(u['uv_min']) < 0 or max(u['uv_max']) > 1: fails.append('UV outside 0..1')
    if r['textures'] != ['4096x4096 baseline 3ch']: fails.append(f'texture {r["textures"]}')
    if r['blender_import_tris'] != r['triangles']: fails.append('import triangle count differs')
    P = ic.read_glb(f)[0]['P']
    lo, hi = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
    wd, ln = meta['outline_m']
    off = max(abs(a - b) for a, b in zip((lo[0], hi[0], lo[2], hi[2], lo[1]), (-wd / 2, wd / 2, -ln / 2, ln / 2, 0.0)))
    if off > 0.0001: fails.append(f'outline is {1000 * off:.2f} mm off the rectangle')
    if not (TOP - 0.0001 < hi[1] <= TOP + 0.0004): fails.append(f'top {hi[1]:.5f}')
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    cover = float(np.clip(fn[:, 1], 0, None).sum() / 2 / (wd * ln))
    if not 0.996 < cover < 1.002: fails.append(f'cover {cover:.4f}')
    sym = outline(P, fn)
    if sym > 0.0005: fails.append(f'outline not symmetric in plan x by {1000 * sym:.1f} mm')
    if json.load(open(f'{d}/collision.json'))['boxes'] != []: fails.append('collision boxes on a floor covering')
    if prov['assets'][name]['sha256'] != r['sha256']: fails.append('provenance hash')
    for s in prov['sourceFiles']:
        if hashlib.sha256(open(os.path.join(FLOOR, s['file']), 'rb').read()).hexdigest() != s['sha256']: fails.append('source hash ' + s['file'])
    glb = check_installed.Glb(open(f, 'rb').read())
    dens = ins.densities(check_installed, {name: glb})
    if max(dens.values()) >= ins.HALVE_FROM: fails.append('the installer would halve the set')
    if 'threshold' in name and sorted(hashlib.sha256(i).hexdigest() for i in glb.images()) != oak_maps: fails.append('maps differ from the oak floor')
    for p in meta['placements']:
        x, y = p['at'][:2]; a, b = (ln, wd) if p['yaw_deg'] == 90 else (wd, ln)
        boxes.setdefault(p['plan'], []).append((name + (':' + p['door'] if 'door' in p else ''), x - a / 2, y - b / 2, x + a / 2, y + b / 2))
    json.dump(dict(item=name, fails=fails, shared_uv_declared=meta['shared_uv_declared'], files={f'{name}.glb': r}), open(f'{d}/check.json', 'w'), indent=1)
    allfails += len(fails)
    print('CHECK', name, 'FAIL' if fails else 'PASS', fails, '| tris', r['triangles'], 'size', r['size_m'], 'bytes', r['bytes'], 'cover %.4f' % cover,
          'sym mm %.3f' % (1000 * sym), 'texels/m', sorted({round(v) for v in dens.values()}))

# the oak floors as walk_in_home.py lays them
for h in HOMES:
    mine = boxes[h['id']]
    oaks = []
    for p in h['placements']:
        item = p['asset'].split('/')[-1]
        if not item.startswith('floor_oak'): continue
        wd, ln, _ = plan.SIZES[item]; lo_y, hi_y, _ = plan.BOUNDS.get(item, (-ln / 2, ln / 2, 0))
        x, y = p['at'][:2]
        if p.get('yaw_deg') == 90: oaks.append((item, x - ln / 2, y - wd / 2, x + ln / 2, y + wd / 2))
        else: oaks.append((item, x - wd / 2, y + lo_y, x + wd / 2, y + hi_y))
    hits = []
    for i, a in enumerate(mine):
        for b in mine[i + 1:] + oaks:
            ox = min(a[3], b[3]) - max(a[1], b[1]); oy = min(a[4], b[4]) - max(a[2], b[2])
            if ox > 0.0006 and oy > 0.0006: hits.append((a[0], b[0], round(ox, 4), round(oy, 4)))
    allfails += len(hits)
    print('OVERLAP', h['id'], 'mine', len(mine), 'oak', len(oaks), hits or 'none')
print('TOTAL fails', allfails)

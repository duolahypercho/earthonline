"""The same checks the other items run (items/src-scripts/check.py measure + Blender import), plus the floor's own,
and the colour figures of the boards as placed, by the measure used on the photo (work/colour.json)."""
import bpy, os, sys, json, glob, hashlib, math, csv, importlib.util
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import *
from spec import *
from measure import measure
SRC = os.path.join(ROOT, 'items', 'src-scripts')
sys.path.append(SRC)
spec = importlib.util.spec_from_file_location('items_check', os.path.join(SRC, 'check.py')); ic = importlib.util.module_from_spec(spec); spec.loader.exec_module(ic)
spec = importlib.util.spec_from_file_location('items_install', os.path.join(SRC, 'install.py')); ins = importlib.util.module_from_spec(spec); spec.loader.exec_module(ins)
sys.path.append(ROOT)
import check_installed

ITEMS = ['floor_oak_living', 'floor_oak_dining', 'floor_oak_hall_long', 'floor_oak_hall_cross', 'floor_oak_entry', 'floor_oak_threshold_100']
atlas = lin(load(f'{W}/floor_albedo.jpg'))

def outline(P, fn):
    """the footprint of the faces that look up, sliced every 5 mm of depth: the worst left/right difference, m."""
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

def strips_of(boards):
    """each board's own stretch of the albedo, across by along, gap edges left out."""
    out = []
    for b in boards:
        y = b['row'] * PITCH + GAP_PX
        w = max(20, int(round((b['b'] - b['a']) * DENSITY)))
        out.append(atlas[y + 3:y + WOOD_PX - 3, b['u0']:b['u0'] + w])
    return out

total = 0; hashes = set(); allfails = 0; every = []
assert sorted(os.path.basename(d) for d in glob.glob(OUT + '/*')) == sorted(ITEMS), 'out/ holds other items'
for name in ITEMS:
    d = f'{OUT}/{name}'; f = f'{d}/{name}.glb'
    r = ic.measure(f)
    objs = ic.load(f)
    r['blender_import_tris'] = sum(len(p.vertices) - 2 for o in objs for p in o.data.polygons)
    r['sha256'] = hashlib.sha256(open(f, 'rb').read()).hexdigest(); r['bytes'] = os.path.getsize(f)
    meta = json.load(open(f'{d}/{name}.meta.json')); prov = json.load(open(f'{d}/{name}.provenance.json'))
    fails = []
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
    g = ic.read_glb(f)[0]; P = g['P']
    lo, hi = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
    # parts are (x0, y0, x1, y1) about the origin in plan axes; GLB z = -plan y
    parts = list(meta['parts_plan_xy'].values())
    want = (min(q[0] for q in parts), max(q[2] for q in parts), -max(q[3] for q in parts), -min(q[1] for q in parts), 0.0)
    off = max(abs(a - b) for a, b in zip((lo[0], hi[0], lo[2], hi[2], lo[1]), want))
    if off > 0.0001: fails.append(f'outline is {1000 * off:.2f} mm off the rectangles')
    if not (TOP - 0.0001 < hi[1] <= TOP + 0.0004): fails.append(f'top {hi[1]:.5f}')
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area = sum((q[2] - q[0]) * (q[3] - q[1]) for q in parts)
    cover = float(np.clip(fn[:, 1], 0, None).sum() / 2 / area)
    if not 0.998 < cover < 1.002: fails.append(f'cover {cover:.4f}')
    sym = outline(P, fn)
    if sym > 0.0005: fails.append(f'outline not symmetric in plan x by {1000 * sym:.1f} mm')
    B = json.load(open(f'{d}/boards.json'))['boards']
    room = [b for b in B if b['part'] != 'threshold']
    stagger = None
    if room:
        lens = [b['b'] - b['a'] for b in room]
        across = {}
        for b in room: across.setdefault(b['strip'], []).append(b)
        joints = {k: [b['b'] for b in v[:-1]] for k, v in across.items()}
        gap = [abs(a - c) for k in joints if k + 1 in joints for a in joints[k] for c in joints[k + 1]]
        stagger = min(gap) if gap else None
        if max(lens) > 2.001: fails.append(f'board of {max(lens):.2f} m')
        if stagger is not None and stagger < 0.15 - 1e-6: fails.append(f'joints {stagger:.3f} m apart')
    twins = 0
    for i, a in enumerate(room):
        for b in room[i + 1:]:
            # END rows hold their two wall ends at fixed places: a twin there needs the same stretch within 1 cm
            tol = 0.01 if a['kind'] == END else 0.1
            if a['row'] == b['row'] and a['turned'] == b['turned'] and abs(a['strip'] - b['strip']) <= 4 and min(a['b'], b['b']) - max(a['a'], b['a']) > -0.3:
                la = (a['b'] - a['a']) * DENSITY; lb = (b['b'] - b['a']) * DENSITY
                if min(a['u0'] + la, b['u0'] + lb) - max(a['u0'], b['u0']) > 0.8 * max(la, lb) and abs(a['u0'] - b['u0']) < tol * DENSITY: twins += 1
    if twins: fails.append(f'{twins} near twin boards')
    if json.load(open(f'{d}/collision.json'))['boxes'] != []: fails.append('collision boxes on a floor covering')
    if prov['assets'][name]['sha256'] != r['sha256']: fails.append('provenance hash')
    for s in prov['sourceFiles']:
        if hashlib.sha256(open(os.path.join(FLOOR, s['file']), 'rb').read()).hexdigest() != s['sha256']: fails.append('source hash ' + s['file'])
    glb = check_installed.Glb(open(f, 'rb').read())
    dens = ins.densities(check_installed, {name: glb})
    if max(dens.values()) >= ins.HALVE_FROM: fails.append('the installer would halve the set')
    hashes.add(tuple(hashlib.sha256(i).hexdigest() for i in glb.images()))
    total += r['triangles']; every += B
    json.dump(dict(item=name, fails=fails, shared_uv_declared=meta['shared_uv_declared'], files={f'{name}.glb': r}), open(f'{d}/check.json', 'w'), indent=1)
    allfails += len(fails)
    print('CHECK', name, 'FAIL' if fails else 'PASS', fails, '| tris', r['triangles'], 'size', r['size_m'], 'bytes', r['bytes'], 'cover %.4f' % cover,
          'sym mm %.3f' % (1000 * sym), 'stagger', stagger and round(stagger, 3), 'texels/m', sorted({round(v) for v in dens.values()}))
if len(hashes) != 1: allfails += 1
print('TOTAL triangles', total, '| distinct texture sets', len(hashes), '| fails', allfails, '| under 40000', total < 40000)

ours = measure(strips_of(every))
photo = json.load(open(f'{W}/photo.json'))
keys = ['n', 'hue_mean', 'hue_sd', 'hue_min', 'hue_max', 'chroma_over_L_mean', 'chroma_over_L_rel_sd', 'L_rel_sd', 'darker_share', 'inside_sd', 'inside_span']
for k in keys: print('COLOUR %-22s photo %s  ours (albedo of every board) %s' % (k, photo[k], ours[k]))
hue = np.array([b['hue'] for b in ours['boards']]); cl = np.array([b['cl'] for b in ours['boards']])
print('COLOUR boards within 4 deg of the hue %.3f, within 10%% of the chroma %.3f' % (np.mean(abs(hue - photo['hue_mean']) <= 4), np.mean(abs(cl / photo['chroma_over_L_mean'] - 1) <= 0.10)))
json.dump(dict(photo={k: photo[k] for k in keys}, ours={k: ours[k] for k in keys}), open(f'{W}/colour.json', 'w'), indent=1)
L = np.array([b['L'] for b in ours['boards']]); R_ = np.array([b.reshape(-1, 3).shape[0] for b in strips_of(every)])
kind = np.array([b['kind'] for b in every])
print('COLOUR mean Oklab L of boards: at the walls %.4f, between %.4f, middle %.4f, wall-ended %.4f' % tuple(L[kind == k].mean() for k in range(4)))

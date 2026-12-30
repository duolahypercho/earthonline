"""check.json in the shape the installer reads, measured by the set's own checker (items/src-scripts/check.py,
imported, not edited), then held to the installer's own check_fails (taken from r33's install.py as it stands).
Also: the limits, the size against the installed file, sha256, and the linear colour under the leaf triangles."""
import os, sys, ast, json, hashlib
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
P2 = os.path.dirname(HERE); ROOT = os.path.dirname(os.path.dirname(P2))
sys.path.insert(0, HERE); sys.path.insert(1, f'{ROOT}/items/src-scripts')
import numpy as np
from lib import load, lin
import check
src = open(f'{ROOT}/r33/scripts/assets/household-items/items/src-scripts/install.py').read()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'check_fails')
ns = {}; exec(compile(ast.Module([fn], []), 'install.py', 'exec'), ns)
for name, limit in (('plant_leafy_tall', 16000), ('plant_broadleaf_small', 12000)):
    d = f'{P2}/out/{name}'
    r = check.measure(f'{d}/{name}.glb')
    g, sizes, j = check.read_glb(f'{d}/{name}.glb')
    fails = []
    for m, u in r['uv'].items():
        if u['overlap_pct'] > 0.1: fails.append(f'UV overlap {u["overlap_pct"]}% on {m}')
        if u['zero_uv_area_tris']: fails.append(f'{u["zero_uv_area_tris"]} collapsed-UV triangles on {m}')
    if g['U'].min() < 0 or g['U'].max() > 1: fails.append('UV outside 0..1')
    for k in ('bad_normals', 'zero_area', 'inside_out_closed_shells', 'nonmanifold_edges'):
        if r[k]: fails.append(f'{k} {r[k]}')
    if r['normals_against_face_pct'] > 0.5: fails.append(f'normals against face {r["normals_against_face_pct"]}%')
    if r['triangles'] > limit: fails.append(f'{r["triangles"]} triangles over {limit}')
    if any('progressive' in t or ' 1ch' in t for t in r['textures']): fails.append('texture encoding')
    if len(r['materials']) > 3: fails.append('more than 3 materials')
    if any(m.get('alphaMode', 'OPAQUE') != 'OPAQUE' for m in j['materials']): fails.append('a material is not opaque')
    if abs(r['min_y']) > 0.001: fails.append(f'min y {r["min_y"]}')
    c = dict(item=name, front='+Z', fails=fails, files={f'{name}.glb': r})
    json.dump(c, open(f'{d}/check.json', 'w'), indent=1)
    old = json.load(open(f'{ROOT}/r33/public/assets/items/{name}/{name}.provenance.json'))['assets'][name]
    P = g['P'].reshape(-1, 3)
    print('CHECK', name, 'tris', r['triangles'], 'old', old['triangles'], 'size', r['size_m'], 'old', old['dimensionsM'], 'min', np.round(P.min(0), 3).tolist(), 'max', np.round(P.max(0), 3).tolist())
    print('  ', {k: r[k] for k in ('bad_normals', 'zero_area', 'normals_against_face_pct', 'inside_out_closed_shells', 'nonmanifold_edges', 'boundary_edges', 'textures')})
    print('   uv', {m.split(':')[1]: (u['overlap_pct'], u['zero_uv_area_tris'], u['px_per_m_p50']) for m, u in r['uv'].items()})
    print('   fails', fails, 'installer', ns['check_fails'](c, {name}))
    for f in sorted(os.listdir(d)):
        b = open(f'{d}/{f}', 'rb').read()
        print('  ', f, len(b), hashlib.sha256(b).hexdigest())
    a = load(f'{P2}/work/{name}_leaf_albedo.jpg')[..., :3]
    s = np.char.find(g['M'].astype(str), ':leaf:') >= 0
    U = g['U'][s]; T = g['P'][s]
    area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    top = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])[:, 1] > 0
    rng = np.random.default_rng(1)
    for label, sel in (('upward faces', top), ('downward faces', ~top)):
        i = rng.choice(np.nonzero(sel)[0], 100000, p=area[sel] / area[sel].sum()); w = rng.random((100000, 2)); flip = w.sum(1) > 1; w[flip] = 1 - w[flip]
        q = U[i, 0] + (U[i, 1] - U[i, 0]) * w[:, :1] + (U[i, 2] - U[i, 0]) * w[:, 1:]
        col = lin(a[np.clip((q[:, 1] * 2048).astype(int), 0, 2047), np.clip((q[:, 0] * 2048).astype(int), 0, 2047)])
        print('   leaf linear colour', label, 'median', np.round(np.median(col, 0), 3).tolist(), 'p10', np.round(np.percentile(col, 10, 0), 3).tolist(), 'p90', np.round(np.percentile(col, 90, 0), 3).tolist())

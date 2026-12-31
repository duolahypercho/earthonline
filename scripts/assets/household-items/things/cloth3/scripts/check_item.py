"""check.json in the shape the installer reads, measured by the set's own checker (items/src-scripts/check.py,
imported, not edited), then held to the installer's own check_fails (taken from r33's install.py as it stands).
Also: the size against the installed file, sha256, and the edge counts."""
import os, sys, ast, json, hashlib
sys.dont_write_bytecode = True
C3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT = os.path.dirname(os.path.dirname(C3))
sys.path.insert(0, f'{ROOT}/items/src-scripts')
import check
src = open(f'{ROOT}/r33/scripts/assets/household-items/items/src-scripts/install.py').read()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'check_fails')
ns = {}; exec(compile(ast.Module([fn], []), 'install.py', 'exec'), ns)
for name in ('curtain_faded_gathered', 'curtain_faded_drawn', 'bed_double_slept_in'):
    d = f'{C3}/out/{name}'
    r = check.measure(f'{d}/{name}.glb')
    fails = []
    for m, u in r['uv'].items():
        if u['overlap_pct'] > 0.1: fails.append(f'UV overlap {u["overlap_pct"]}% on {m}')
        if u['zero_uv_area_tris']: fails.append(f'{u["zero_uv_area_tris"]} collapsed-UV triangles on {m}')
    for k in ('bad_normals', 'zero_area', 'inside_out_closed_shells'):
        if r[k]: fails.append(f'{k} {r[k]}')
    if r['normals_against_face_pct'] > 0.5: fails.append(f'normals against face {r["normals_against_face_pct"]}%')
    c = dict(item=name, front='+Z', fails=fails, files={f'{name}.glb': r})
    json.dump(c, open(f'{d}/check.json', 'w'), indent=1)
    old = json.load(open(f'{ROOT}/r33/public/assets/items/{name}/{name}.provenance.json'))['assets'][name]
    b = open(f'{d}/{name}.glb', 'rb').read()
    print('CHECK', name, 'tris', r['triangles'], 'old', old['triangles'], 'size', r['size_m'], 'old', old['dimensionsM'], 'min_y', r['min_y'])
    print('  sha', hashlib.sha256(b).hexdigest(), len(b))
    print('  ', {k: r[k] for k in ('bad_normals', 'zero_area', 'normals_against_face_pct', 'inside_out_closed_shells', 'nonmanifold_edges', 'boundary_edges', 'textures', 'materials')})
    print('   uv', {m: (u['overlap_pct'], u['zero_uv_area_tris'], u['px_per_m_p50']) for m, u in r['uv'].items()})
    print('   fails', fails, 'installer', ns['check_fails'](c, {name}))

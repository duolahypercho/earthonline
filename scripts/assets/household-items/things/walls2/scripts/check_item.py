"""check.json in the shape the installer reads, measured by the set's own checker (items/src-scripts/check.py,
imported, not edited), then held to the installer's own check_fails (taken from r33's install.py as it stands).
Also: size against the installed file, sha256, limits, and for the lamp that nothing but the shade's material moved.
blender.sh check_item.py"""
import os, sys, ast, json, hashlib
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
sys.path.insert(0, f'{C.ROOT}/items/src-scripts')
import check
src = open(f'{C.ROOT}/r33/scripts/assets/household-items/items/src-scripts/install.py').read()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'check_fails')
ns = {}; exec(compile(ast.Module([fn], []), 'install.py', 'exec'), ns)
LIMIT = dict(frames_wall_mixed=5000, picture_frame_white_wide=3700, picture_frame_thin_print=3100, jacket_over_chair=10000, table_lamp_cloth_shade=8500)
for name, limit in LIMIT.items():
    d = f'{C.OUT}/{name}'; files = {}; fails = []; total = 0
    prov = json.load(open(f'{d}/{name}.provenance.json'))
    for old in C.OLD[name]:
        f = os.path.basename(old).replace('-8e834c42', '')
        r = check.measure(f'{d}/{f}'); files[f] = r
        o = check.measure(f'{C.INSTALLED}/{old}')
        for m, u in r['uv'].items():
            if u['overlap_pct'] > 0.1: fails.append(f'{f}: UV overlap {u["overlap_pct"]}% on {m}')
            if u['zero_uv_area_tris']: fails.append(f'{f}: {u["zero_uv_area_tris"]} collapsed-UV triangles on {m}')
        for k in ('bad_normals', 'zero_area', 'inside_out_closed_shells'):
            if r[k]: fails.append(f'{f}: {k} {r[k]}')
        if r['normals_against_face_pct'] > 0.5: fails.append(f'{f}: normals against face {r["normals_against_face_pct"]}%')
        if any('progressive' in t for t in r['textures']): fails.append(f'{f}: progressive JPEG')
        b = open(f'{d}/{f}', 'rb').read()
        if hashlib.sha256(b).hexdigest() != prov['assets'][f[:-4]]['sha256']: fails.append(f'{f}: differs from provenance')
        total += r['triangles']
        print('CHECK', f, 'tris', r['triangles'], 'old', o['triangles'], 'size', r['size_m'], 'old', o['size_m'])
        print('  sha', hashlib.sha256(b).hexdigest(), len(b))
        print('  ', {k: r[k] for k in ('bad_normals', 'zero_area', 'normals_against_face_pct', 'inside_out_closed_shells', 'nonmanifold_edges', 'boundary_edges', 'textures', 'materials')})
        print('   uv', {m.split(':')[0][-16:]: (u['overlap_pct'], u['zero_uv_area_tris'], u['px_per_m_p50']) for m, u in r['uv'].items()})
    if total > limit: fails.append(f'{total} triangles over {limit}')
    if name == 'table_lamp_cloth_shade':
        a, ab, _ = C.parse(f'{C.INSTALLED}/{C.OLD[name][0]}'); b, bb, _ = C.parse(f'{d}/{name}__body.glb')
        same = dict(nodes=a['nodes'] == b['nodes'], meshes=a['meshes'] == b['meshes'], accessors=a['accessors'] == b['accessors'],
                    old_views=a['bufferViews'] == b['bufferViews'][:len(a['bufferViews'])], old_bytes=ab[:a['buffers'][0]['byteLength']] == bb[:a['buffers'][0]['byteLength']],
                    old_images=a['images'] == b['images'][:len(a['images'])],
                    other_materials=all(x == y for x, y in zip(a['materials'], b['materials']) if x['name'] != 'shade:fabric:interior'),
                    switch_file=open(f'{C.ROOT}/hard/out/{name}/{name}__switch.glb', 'rb').read() == open(f'{d}/{name}__switch.glb', 'rb').read())
        print('   lamp unchanged', same)
        fails += [f'lamp: {k} changed' for k, v in same.items() if not v]
    c = dict(item=name, front='+Z', fails=fails, files=files)
    json.dump(c, open(f'{d}/check.json', 'w'), indent=1)
    print('  RESULT', name, 'fails', fails, 'installer', ns['check_fails'](c, {f[:-4] for f in files}))

"""python3 -I verify.py : hashes, levels, materials and check numbers of what is in out/."""
import hashlib, json, os, struct
F3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for item in sorted(os.listdir(f'{F3}/out')):
    d = f'{F3}/out/{item}'
    meta = json.load(open(f'{d}/{item}.meta.json'))
    chk = json.load(open(f'{d}/check.json'))['files']
    prov = json.load(open(f'{d}/{item}.provenance.json'))
    print('==', item, 'size', meta['size_m'], 'min', meta['bounds_min'], 'max', meta['bounds_max'], 'px/m', meta['texel_density_px_per_m'], 'prov files ok', prov['sourceFilesChecked'], len(prov['sourceFiles']))
    for f, v in chk.items():
        b = open(f'{d}/{f}', 'rb').read()
        h = hashlib.sha256(b).hexdigest()
        j = json.loads(b[20:20 + struct.unpack_from('<I', b, 12)[0]])
        assert h == meta['files'][f]['sha256'] == prov['assets'][f[:-4]]['sha256'], f
        print(f, v['triangles'], h, 'ovl', max([u['overlap_pct'] for u in v['uv'].values()] or [0]), 'badN', v['bad_normals'], 'against', v['normals_against_face_pct'],
              'zeroA', v['zero_area'], 'nonman', v['nonmanifold_edges'], 'open', v['boundary_edges'], [m['name'] for m in j['materials']], v['textures'])

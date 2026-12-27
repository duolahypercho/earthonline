"""Print the structure of GLB files and write their pictures out. python3 dump.py outdir file.glb ..."""
import sys, json, struct, os
out = sys.argv[1]
for path in sys.argv[2:]:
    b = open(path, 'rb').read(); jl = struct.unpack_from('<I', b, 12)[0]; j = json.loads(b[20:20 + jl]); blob = b[28 + jl:]
    name = os.path.basename(path)[:-4]
    print('==', name, len(b), 'asset', json.dumps(j['asset'])[:300])
    print(' nodes', json.dumps(j['nodes']))
    for i, m in enumerate(j['meshes']):
        for p in m['primitives']:
            a = j['accessors'][p['attributes']['POSITION']]; ix = j['accessors'][p['indices']]
            print('  mesh', i, m.get('name'), j['materials'][p['material']]['name'], 'tris', ix['count'] // 3, 'verts', a['count'], [round(x, 4) for x in a['min']], [round(x, 4) for x in a['max']], sorted(p['attributes']))
    print(' materials', json.dumps(j['materials']))
    print(' textures', json.dumps(j.get('textures')))
    os.makedirs(f'{out}/{name}', exist_ok=True)
    for i, im in enumerate(j.get('images', [])):
        v = j['bufferViews'][im['bufferView']]; d = blob[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]
        ext = 'png' if d[:4] == b'\x89PNG' else 'jpg'
        open(f'{out}/{name}/img{i}.{ext}', 'wb').write(d); print('  image', i, im.get('name'), ext, len(d))

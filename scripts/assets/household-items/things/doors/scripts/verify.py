"""python3 -I verify.py : hashes, levels, materials, check numbers, and the frame: centred width, knuckle face at z 0, hinge axis."""
import hashlib, json, os, struct
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = dict(room_door_32=0.807, room_door_28=0.705)


def read(b):
    n = struct.unpack_from('<I', b, 12)[0]
    j = json.loads(b[20:20 + n]); blob = b[28 + n:]

    def pts(a):
        a = j['accessors'][a]; v = j['bufferViews'][a['bufferView']]
        f = struct.unpack_from('<%df' % (a['count'] * 3), blob, v.get('byteOffset', 0))
        return list(zip(f[0::3], f[1::3], f[2::3]))
    out = {}
    for node in j['nodes']:
        t = node.get('translation', [0, 0, 0])
        out[node['name']] = (t, [tuple(p[i] + t[i] for i in range(3)) for m in j['meshes'][node['mesh']]['primitives'] for p in pts(m['attributes']['POSITION'])])
    return j, out


bad = 0
for item, w in W.items():
    d = f'{ROOT}/out/{item}'
    meta = json.load(open(f'{d}/{item}.meta.json'))
    chk = json.load(open(f'{d}/check.json'))['files']
    prov = json.load(open(f'{d}/{item}.provenance.json'))
    parts = json.load(open(f'{d}/parts.json'))['parts']
    print('==', item, 'size', meta['size_m'], 'min', meta['bounds_min'], 'max', meta['bounds_max'], 'px/m', meta['texel_density_px_per_m'],
          'sources ok', prov['sourceFilesChecked'], 'collisions', meta['motion_collisions'])
    for f, v in chk.items():
        b = open(f'{d}/{f}', 'rb').read()
        h = hashlib.sha256(b).hexdigest()
        assert h == meta['files'][f]['sha256'] == prov['assets'][f[:-4]]['sha256'], f
        j, nodes = read(b)
        ovl = max(u['overlap_pct'] for u in v['uv'].values())
        inside = v['inside_out_closed_shells']
        blend = [m['name'] for m in j['materials'] if m.get('alphaMode')]
        uvs_in = all(min(u['uv_min']) >= 0 and max(u['uv_max']) <= 1 for u in v['uv'].values())
        ok = v['bad_normals'] == 0 and v['zero_area'] == 0 and inside == 0 and ovl <= 0.1 and not blend and v['textures'] == ['2048x2048 baseline 3ch'] and uvs_in
        bad += not ok
        print(f, len(b), 'B', v['triangles'], 'tris', h, 'ovl', ovl, 'badN', v['bad_normals'], 'zeroA', v['zero_area'], 'insideOut', inside,
              'against', v['normals_against_face_pct'], 'uv01', uvs_in, 'nonman', v['nonmanifold_edges'], 'open', v['boundary_edges'], [m['name'] for m in j['materials']], 'OK' if ok else 'FAIL')
    # the frame
    j, nodes = read(open(f'{d}/{item}.glb', 'rb').read())
    pivot = parts[0]['motion']['pivot']
    axis = (pivot[0], 0.0, -pivot[1])
    assert abs(pivot[0] - (-w / 2 - 0.002)) < 1e-4 and pivot[1] == 0.005 and parts[0]['motion']['open_deg'] == 92 and parts[0]['nodes'] == ['leaf'], parts
    for n, at in (('leaf', axis), ('body', (0.0, 0.0, 0.0))):
        assert max(abs(a - b) for a, b in zip(nodes[n][0], at)) < 2e-4, (n, nodes[n][0], at)
    P = nodes['leaf'][1]
    face = [p for p in P if abs(p[2]) < 1e-5]
    back = [p for p in P if abs(p[2] - 0.035) < 1e-5]
    xs = [p[0] for p in face + back]
    knuckle = nodes['body'][1]
    print('   leaf face planes z 0 / 0.035 verts', len(face), len(back), 'x', round(min(xs), 4), round(max(xs), 4),
          'foot y', round(min(p[1] for p in P), 5), 'top y', round(max(p[1] for p in P), 5))
    print('   knuckles x', round(min(p[0] for p in knuckle), 4), round(max(p[0] for p in knuckle), 4), 'z', round(min(p[2] for p in knuckle), 4),
          round(max(p[2] for p in knuckle), 4), 'axis GLB x %.4f z %.4f' % (axis[0], axis[2]))
print('FAILED FILES', bad)

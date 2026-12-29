"""python3 -I verify.py : the door set's checks (hashes, normals, areas, shells, UV overlap, textures) plus the frames' own sizes."""
import hashlib, json, os, struct
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = dict(door_frame_081_a=0.813, door_frame_081_b=0.813, door_frame_071=0.711, door_frame_092=0.920, door_frame_100=1.000, door_frame_180=1.800)


def read(b):
    n = struct.unpack_from('<I', b, 12)[0]
    j = json.loads(b[20:20 + n]); blob = b[28 + n:]
    P = []
    for node in j['nodes']:
        t = node.get('translation', [0, 0, 0])
        for m in j['meshes'][node['mesh']]['primitives']:
            a = j['accessors'][m['attributes']['POSITION']]; v = j['bufferViews'][a['bufferView']]
            f = struct.unpack_from('<%df' % (a['count'] * 3), blob, v.get('byteOffset', 0))
            P += [(f[i] + t[0], f[i + 1] + t[1], f[i + 2] + t[2]) for i in range(0, len(f), 3)]
    return j, P


bad = 0
for item, w in W.items():
    d = f'{ROOT}/out/{item}'
    meta = json.load(open(f'{d}/{item}.meta.json'))
    chk = json.load(open(f'{d}/check.json'))['files']
    prov = json.load(open(f'{d}/{item}.provenance.json'))
    coll = json.load(open(f'{d}/collision.json'))
    print('==', item, 'size x,y,z', meta['size_m'], 'min', meta['bounds_min'], 'max', meta['bounds_max'], 'px/m', meta['texel_density_px_per_m'],
          'sources ok', prov['sourceFilesChecked'], 'collision', coll.get('collision'), len(coll['boxes']))
    for f, v in chk.items():
        b = open(f'{d}/{f}', 'rb').read()
        h = hashlib.sha256(b).hexdigest()
        assert h == meta['files'][f]['sha256'] == prov['assets'][f[:-4]]['sha256'], f
        j, P = read(b)
        ovl = max(u['overlap_pct'] for u in v['uv'].values())
        uvs_in = all(min(u['uv_min']) >= 0 and max(u['uv_max']) <= 1 for u in v['uv'].values())
        blend = [m['name'] for m in j['materials'] if m.get('alphaMode')]
        names = [m['name'] for m in j['materials']]
        ok = (v['bad_normals'] == 0 and v['zero_area'] == 0 and v['inside_out_closed_shells'] == 0 and ovl <= 0.1 and not blend
              and v['textures'] == ['2048x2048 baseline 3ch'] and uvs_in and len(j['nodes']) == 1 and v['triangles'] <= 2500
              and all(n.endswith(':interior') for n in names))
        bad += not ok
        print(f, len(b), 'B', v['triangles'], 'tris', h, 'ovl', ovl, 'badN', v['bad_normals'], 'zeroA', v['zero_area'], 'insideOut', v['inside_out_closed_shells'],
              'against', v['normals_against_face_pct'], 'uv01', uvs_in, 'nonman', v['nonmanifold_edges'], 'open', v['boundary_edges'], names, 'OK' if ok else 'FAIL')
    j, P = read(open(f'{d}/{item}.glb', 'rb').read())
    xi = w / 2 + 0.0064
    hw = w / 2 - 0.001
    front = [p for p in P if p[2] < -0.0185]
    back = [p for p in P if p[2] > 0.1385]
    # the flat's outer edge over the skirting (below 83 mm); the last 1 mm beyond it is eased to 18
    outer = [p[2] for p in P if p[2] < -0.01 and xi + 0.053 < abs(p[0]) < xi + 0.0564 and p[1] < 0.083]
    lining = [abs(p[0]) for p in P if -0.00045 < p[2] < -0.00035 and 0.1 < p[1] < 2.0]
    head = [p[1] for p in P if abs(p[0]) <= w / 2 and -0.00045 < p[2] < -0.00035 and p[1] > 2.0]
    ok = (min(p[1] for p in P) == 0.0 and min(lining) >= hw - 1e-5 and abs(min(lining) - hw) < 1e-4 and abs(min(head) - 2.029) < 1e-4
          and -0.0201 < min(p[2] for p in P) <= -0.019 and 0.139 <= max(p[2] for p in P) < 0.1401 and -max(outer) >= 0.01899)
    bad += not ok
    print('   foot y', min(p[1] for p in P), '| clear between cheeks', round(2 * min(lining), 4), '| head soffit', round(min(head), 4),
          '| z', round(min(p[2] for p in P), 4), round(max(p[2] for p in P), 4), '| casing inner edge x', round(min(abs(p[0]) for p in front if p[1] < 2.0), 4),
          round(max(min(abs(p[0]) for p in front if p[1] < 2.0 and s * p[0] > 0) for s in (-1, 1)), 4),
          '| face proud over the skirting', round(-max(outer), 4) if outer else None, 'OK' if ok else 'FAIL')
print('FAILED', bad)

# numbers for the report: materials per level, opal albedo and roughness, the rail's join, sizes and hashes
import json, struct, io, os, hashlib
from PIL import Image
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out')
def read(p):
    d = open(p, 'rb').read(); n = struct.unpack_from('<I', d, 12)[0]; return json.loads(d[20:20 + n]), d[28 + n:]
def acc(j, b, i):
    a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]
    c = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]; t = {5126: 'f', 5125: 'I', 5123: 'H'}[a['componentType']]
    st = v.get('byteStride', c * struct.calcsize(t)); o = v.get('byteOffset', 0) + a.get('byteOffset', 0)
    return [struct.unpack_from('<%d%s' % (c, t), b, o + st * k) for k in range(a['count'])]
lin = lambda v: ((v / 255 + 0.055) / 1.055) ** 2.4
for item in ('porch_light', 'porch_light_b', 'rail_slope', 'rail_level', 'rail_post'):
    m = json.load(open(f'{O}/{item}/{item}.meta.json')); ck = json.load(open(f'{O}/{item}/check.json'))['files']
    pr = json.load(open(f'{O}/{item}/{item}.provenance.json'))
    print('##', item, 'size', m['size_m'], 'D', m['texel_density_px_per_m'], 'src ok', pr['sourceFilesChecked'], sorted(os.listdir(f'{O}/{item}')).__len__(), 'files')
    for fn, f in m['files'].items():
        j, b = read(f'{O}/{item}/{fn}'); c = ck[fn]
        print(' ', fn, f['triangles'], f['sha256'], 'ov', max(u['overlap_pct'] for u in c['uv'].values()), 'zero', c['zero_area'], 'badn', c['bad_normals'], c['normals_against_face_pct'],
              [(x['name'], x.get('alphaMode', 'OPAQUE')) for x in j['materials']])
    if item.startswith('porch'):
        j, b = read(f'{O}/{item}/{item}_lod1.glb')
        ims = [Image.open(io.BytesIO(b[v['byteOffset']:v['byteOffset'] + v['byteLength']])).convert('RGB') for v in (j['bufferViews'][i['bufferView']] for i in j['images'])]
        names = [i['name'] for i in j['images']]; al = ims[[n.endswith('albedo') for n in names].index(True)].load(); orm = ims[[n.endswith('orm') for n in names].index(True)].load()
        A, R, M = [], [], []
        for me in j['meshes']:
            for p in me['primitives']:
                if not j['materials'][p['material']]['name'].startswith('opal'): continue
                uv = acc(j, b, p['attributes']['TEXCOORD_0']); ix = [i[0] for i in acc(j, b, p['indices'])]
                for t in range(0, len(ix), 3):
                    a, bb, cc = (uv[ix[t + k]] for k in range(3))
                    for u in range(1, 12):
                        for v in range(1, 12 - u):
                            w = (u / 12, v / 12)
                            xy = tuple(min(2047, int(2048 * (a[k] * (1 - w[0] - w[1]) + bb[k] * w[0] + cc[k] * w[1]))) for k in (0, 1))
                            r, g, bl = al[xy]; A.append(0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(bl)); R.append(orm[xy][1] / 255); M.append(orm[xy][2] / 255)
        A.sort(); R.sort()
        print('  opal albedo mean %.3f p99 %.3f  rough %.3f..%.3f (p01..p99)  metal max %.3f' % (sum(A) / len(A), A[int(.99 * len(A))], R[int(.01 * len(R))], R[int(.99 * len(R))], max(M)))
    if item in ('rail_slope', 'rail_level'):
        half, rise = (0.524, 0.713740458 * 1.048) if item == 'rail_slope' else (0.5, 0.0)
        j, b = read(f'{O}/{item}/{item}_lod1.glb'); cut = {-1: [], 1: []}
        for me in j['meshes']:
            for p in me['primitives']:
                P = acc(j, b, p['attributes']['POSITION']); ix = [i[0] for i in acc(j, b, p['indices'])]
                for t in range(0, len(ix), 3):
                    tri = [P[ix[t + k]] for k in range(3)]
                    for s in (-1, 1):
                        x = s * (half - 1e-4)
                        seg = []
                        for k in range(3):
                            u, v = tri[k], tri[(k + 1) % 3]
                            if (u[0] - x) * (v[0] - x) < 0:
                                f = (x - u[0]) / (v[0] - u[0]); seg.append((u[1] + (v[1] - u[1]) * f - (rise if s > 0 else 0), u[2] + (v[2] - u[2]) * f))
                        if len(seg) == 2:
                            cut[s].append(seg)
        def dist(p, seg):                     # point to the other end's outline (segments, not corners)
            (ax, ay), (bx, by) = seg
            dx, dy = bx - ax, by - ay
            t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / ((dx * dx + dy * dy) or 1e-20)))
            return ((p[0] - ax - t * dx) ** 2 + (p[1] - ay - t * dy) ** 2) ** .5
        worst = max(min(dist(q, g) for g in cut[o]) for s, o in ((-1, 1), (1, -1)) for seg in cut[s] for q in seg)
        print('  join: outline segments', len(cut[-1]), len(cut[1]), 'worst mismatch mm', round(worst * 1000, 3))

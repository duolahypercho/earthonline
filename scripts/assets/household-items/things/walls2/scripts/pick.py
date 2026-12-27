"""Which texel a front point of a GLB shows: python3 pick.py file.glb x y [x y ...] (metres, front view)."""
import sys, json, struct
b = open(sys.argv[1], 'rb').read(); jl = struct.unpack_from('<I', b, 12)[0]; j = json.loads(b[20:20 + jl]); blob = b[28 + jl:]
def acc(i):
    a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]
    n = {'VEC3': 3, 'VEC2': 2, 'SCALAR': 1}[a['type']]; f = 'f' if a['componentType'] == 5126 else 'I'
    d = struct.unpack_from('<%d%s' % (a['count'] * n, f), blob, v.get('byteOffset', 0))
    return [d[k:k + n] for k in range(0, len(d), n)]
pts = [float(v) for v in sys.argv[2:]]
prims = [(j['materials'][p['material']]['name'], acc(p['attributes']['POSITION']), acc(p['attributes']['TEXCOORD_0']), [i[0] for i in acc(p['indices'])]) for m in j['meshes'] for p in m['primitives']]
for x, y in zip(pts[::2], pts[1::2]):
    hits = []
    for name, P, U, I in prims:
        for t in range(0, len(I), 3):
            a, c, d = (P[I[t + k]] for k in range(3))
            det = (c[0] - a[0]) * (d[1] - a[1]) - (c[1] - a[1]) * (d[0] - a[0])
            if det <= 1e-12: continue
            w1 = ((x - a[0]) * (d[1] - a[1]) - (y - a[1]) * (d[0] - a[0])) / det
            w2 = ((c[0] - a[0]) * (y - a[1]) - (c[1] - a[1]) * (x - a[0])) / det
            if w1 < 0 or w2 < 0 or w1 + w2 > 1: continue
            w = (1 - w1 - w2, w1, w2)
            z = sum(w[k] * P[I[t + k]][2] for k in range(3))
            uv = [sum(w[k] * U[I[t + k]][q] for k in range(3)) for q in (0, 1)]
            hits.append((z, name, uv))
    hits.sort(reverse=True)
    print(x, y, [(round(z, 4), n.split(':')[0][-8:], [round(v, 4) for v in uv]) for z, n, uv in hits[:2]])

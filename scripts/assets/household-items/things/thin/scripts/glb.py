"""GLB read / write that keeps JSON, materials and images and replaces only the mesh accessors."""
import copy, hashlib, json, os, struct
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
THIN = os.path.dirname(HERE)
TEAM = os.path.dirname(os.path.dirname(THIN))                      # .../stucco-home
MODELS = os.environ.get('EO_HOUSEHOLD_ITEMS_ROOT') or os.path.join(os.path.dirname(TEAM), 'earth-online', 'external', 'household-items')
PROV = os.path.join(os.environ.get('THIN_REPO') or os.path.join(TEAM, 'r33'), 'public', 'assets', 'items')
CT = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}

def source(item):
    """the installed file with all its triangles: where a thin one is installed, the one it was made from."""
    a = json.load(open(os.path.join(PROV, item, item + '.provenance.json')))['assets'][item]
    if 'thinnedFrom' not in a:
        return os.path.join(MODELS, item, os.path.basename(a['path']))
    for f in sorted(os.listdir(os.path.join(MODELS, item))):
        path = os.path.join(MODELS, item, f)
        if hashlib.sha256(open(path, 'rb').read()).hexdigest() == a['thinnedFrom']['sha256']:
            return path
    raise SystemExit(f'{item}: the file it was thinned from is not in {MODELS}')

def out_path(item): return os.path.join(THIN, 'out', item, item + '.glb')

def read(path):
    b = open(path, 'rb').read()
    n = struct.unpack('<I', b[12:16])[0]
    j = json.loads(b[20:20 + n])
    blob = b[28 + n:]
    return j, blob

def view_bytes(j, blob, i):
    v = j['bufferViews'][i]
    o = v.get('byteOffset', 0)
    return blob[o:o + v['byteLength']]

def acc(j, blob, i):
    a = j['accessors'][i]
    v = j['bufferViews'][a['bufferView']]
    assert not v.get('byteStride') and not a.get('sparse')
    n = NC[a['type']]
    d = np.frombuffer(blob, CT[a['componentType']], a['count'] * n, v.get('byteOffset', 0) + a.get('byteOffset', 0))
    return d.reshape(-1, n) if n > 1 else d

def prims(j, blob):
    """[(mesh index, prim index, material dict, P, N, U, F)] in node-local space."""
    out = []
    for mi, me in enumerate(j['meshes']):
        for pi, pr in enumerate(me['primitives']):
            at = pr['attributes']
            assert set(at) == {'POSITION', 'NORMAL', 'TEXCOORD_0'}, at
            out.append((mi, pi, j['materials'][pr['material']],
                        acc(j, blob, at['POSITION']).astype(np.float64), acc(j, blob, at['NORMAL']).astype(np.float64),
                        acc(j, blob, at['TEXCOORD_0']).astype(np.float64), acc(j, blob, pr['indices']).astype(np.int64).reshape(-1, 3)))
    return out

def write(path, j, blob, new):
    """new: {(mesh, prim): (P, N, U, F)}. Image views are copied byte for byte."""
    j = copy.deepcopy(j)
    out = bytearray(); views = []; accs = []
    def view(data, target=None):
        while len(out) % 4: out.append(0)
        v = dict(buffer=0, byteOffset=len(out), byteLength=len(data))
        if target: v['target'] = target
        out.extend(data); views.append(v); return len(views) - 1
    def add(a, comp, typ, target, minmax=False):
        d = dict(bufferView=view(a.tobytes(), target), componentType=comp, count=len(a), type=typ)
        if minmax: d['min'] = a.min(0).tolist(); d['max'] = a.max(0).tolist()
        accs.append(d); return len(accs) - 1
    for mi, me in enumerate(j['meshes']):
        for pi, pr in enumerate(me['primitives']):
            P, N, U, F = new[(mi, pi)]
            pr['attributes'] = dict(POSITION=add(np.ascontiguousarray(P, np.float32), 5126, 'VEC3', 34962, True),
                                    NORMAL=add(np.ascontiguousarray(N, np.float32), 5126, 'VEC3', 34962),
                                    TEXCOORD_0=add(np.ascontiguousarray(U, np.float32), 5126, 'VEC2', 34962))
            pr['indices'] = add(np.ascontiguousarray(F, np.uint32).ravel(), 5125, 'SCALAR', 34963)
    for im in j.get('images', []):
        im['bufferView'] = view(view_bytes(read_cache[0], blob, im['bufferView']))
    while len(out) % 4: out.append(0)
    j['accessors'] = accs; j['bufferViews'] = views; j['buffers'] = [dict(byteLength=len(out))]
    js = json.dumps(j, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4)
    data = struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(out)) + struct.pack('<I4s', len(js), b'JSON') + js \
        + struct.pack('<I4s', len(out), b'BIN\0') + bytes(out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    assert os.path.abspath(path).startswith(THIN + os.sep)
    open(path, 'wb').write(data)
    return data

read_cache = [None]
def save(path, j, blob, new):
    read_cache[0] = j
    return write(path, j, blob, new)

def weld(P):
    """unique positions (exact to 0.1 micrometre) -> (positions, index of each input vertex)."""
    q = np.round(P / 1e-7).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return P[first], inv.ravel()

def parts(F, n):
    """the faces of each connected part of a welded mesh of n vertices."""
    par = list(range(n))
    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b, c in F.tolist():
        r = f(a); par[f(b)] = r; par[f(c)] = r
    out = {}
    for i, t in enumerate(F.tolist()):
        out.setdefault(f(t[0]), []).append(i)
    return list(out.values())

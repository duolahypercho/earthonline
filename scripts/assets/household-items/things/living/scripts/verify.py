"""python3 -I verify.py: every delivered item: files, glb hash, texture encoding and size, budgets."""
import json, os, struct, hashlib, glob
L = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in sorted(glob.glob(L + '/out/*')):
    n = os.path.basename(d); raw = open(f'{d}/{n}.glb', 'rb').read()
    jl = struct.unpack_from('<I', raw, 12)[0]; j = json.loads(raw[20:20 + jl]); blob = raw[28 + jl:]
    tex = []
    for im in j['images']:
        v = j['bufferViews'][im['bufferView']]; b = blob[v['byteOffset']:v['byteOffset'] + v['byteLength']]; p = 2
        while b[p + 1] not in (0xC0, 0xC2): p += 2 + struct.unpack('>H', b[p + 2:p + 4])[0]
        h, w = struct.unpack('>HH', b[p + 5:p + 9]); tex.append(f'{w}x{h}{"" if b[p+1]==0xC0 else " PROGRESSIVE"}')
    prov = json.load(open(f'{d}/{n}.provenance.json')); meta = json.load(open(f'{d}/{n}.meta.json')); chk = json.load(open(f'{d}/check.json'))
    col = json.load(open(f'{d}/collision.json'))
    print(n, meta['size_m'], meta['triangles'], '/', meta['triangle_limit'], 'materials', len(j['materials']), sorted(set(tex)), 'texels/m', meta['median_texels_per_m'],
          'sha_ok', prov['assets'][n]['sha256'] == hashlib.sha256(raw).hexdigest(), 'sources', len(prov['sourceFiles']), 'fonts', len(prov['fonts']), 'boxes', len(col['boxes']), 'fails', chk['fails'], 'MB', round(len(raw) / 1e6, 1))

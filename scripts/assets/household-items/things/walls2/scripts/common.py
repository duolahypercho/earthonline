"""Shared by the five items: GLB reading (geometry, materials, picture bytes), maps, noise, the item's files."""
import bpy, os, sys, json, struct, math, hashlib, datetime
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import glbw, uvlib, lib
W2 = os.path.dirname(HERE); THINGS = os.path.dirname(W2); ROOT = os.path.dirname(THINGS)
WORK = f'{W2}/work'; OUT = f'{W2}/out'
INSTALLED = os.environ['EO_HOUSEHOLD_ITEMS_ROOT']   # where the installed models lie
ASSETS = f'{ROOT}/r33/public/assets/items'
OLD = dict(frames_wall_mixed=['frames_wall_mixed/frames_wall_mixed.glb'],
           picture_frame_white_wide=['picture_frame_white_wide/picture_frame_white_wide-8e834c42.glb'],
           picture_frame_thin_print=['picture_frame_thin_print/picture_frame_thin_print.glb'],
           jacket_over_chair=['jacket_over_chair/jacket_over_chair.glb'],
           table_lamp_cloth_shade=['table_lamp_cloth_shade/table_lamp_cloth_shade__body.glb', 'table_lamp_cloth_shade/table_lamp_cloth_shade__switch.glb'])
CHAIR = f'{INSTALLED}/chair_wood_white/chair_wood_white.glb'

def args(): return sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
lin, srgb, sm = lib.lin, lib.srgb, lib.sm

def parse(path):
    b = open(path, 'rb').read(); jl = struct.unpack_from('<I', b, 12)[0]
    return json.loads(b[20:20 + jl]), b[28 + jl:], b

def read_glb(path):
    """(geometry in glTF space, {material name: spec for glbw.write_glb}, {image key: bytes})."""
    j, blob, _ = parse(path)
    def acc(i):
        a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]
        t = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a['componentType']]; n = {'VEC3': 3, 'VEC2': 2, 'SCALAR': 1}[a['type']]
        return np.frombuffer(blob, t, a['count'] * n, v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(a['count'], n)
    P, N, U, M = [], [], [], []
    for node in j['nodes']:
        tr = np.array(node.get('translation', [0, 0, 0]))
        for p in j['meshes'][node['mesh']]['primitives']:
            at = p['attributes']; idx = acc(p['indices']).reshape(-1, 3).astype(np.int64)
            P.append((acc(at['POSITION']).astype(np.float64) + tr)[idx]); N.append(acc(at['NORMAL'])[idx].astype(np.float64)); U.append(acc(at['TEXCOORD_0'])[idx].astype(np.float64))
            M += [j['materials'][p['material']]['name']] * len(idx)
    images, mats = {}, {}
    def img(ti):
        im = j['images'][j['textures'][ti]['source']]; v = j['bufferViews'][im['bufferView']]
        images[im['name']] = blob[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]
        return im['name']
    for m in j['materials']:
        r = m['pbrMetallicRoughness']
        s = dict(name=m['name'], metal=r.get('metallicFactor', 1.0), rough=r.get('roughnessFactor', 1.0), doubleSided=m.get('doubleSided', False))
        if 'baseColorTexture' in r:
            s.update(albedo=img(r['baseColorTexture']['index']), orm=img(r['metallicRoughnessTexture']['index']), normal=img(m['normalTexture']['index']))
        mats[m['name']] = s
    return dict(P=np.concatenate(P), N=np.concatenate(N), U=np.concatenate(U), M=np.array(M)), mats, images

def load(path): return lib.load(path)[..., :3]

def jpg(a, name, quality=94):
    """(h, w, 3) floats as stored -> baseline JPEG bytes (kept in work/maps)."""
    os.makedirs(f'{WORK}/maps', exist_ok=True)
    p = f'{WORK}/maps/{name}.jpg'; lib.save(np.asarray(a, np.float32), p, quality=quality); return open(p, 'rb').read()

def maps(name, alb_lin, rough, occ, metal, nrm):
    """linear albedo (h,w,3), rough/occ/metal (h,w), tangent normals (h,w,3) -> the three JPEGs."""
    orm = np.stack([np.clip(occ, 0, 1), np.clip(rough, 0.04, 1), np.clip(metal, 0, 1)], -1)
    n = nrm / np.linalg.norm(nrm, axis=-1, keepdims=True)
    return {f'{name}_albedo': jpg(srgb(np.clip(alb_lin, 0, 1)), f'{name}_albedo'), f'{name}_orm': jpg(orm, f'{name}_orm', 95),
            f'{name}_normal': jpg(n * 0.5 + 0.5, f'{name}_normal', 95)}

def spec(mat, key, metal=0.0):
    return dict(name=mat, metal=metal, rough=1.0, albedo=f'{key}_albedo', orm=f'{key}_orm', normal=f'{key}_normal', doubleSided=False)

def noise(p, cell, seed):
    """value noise at points (..., k) with cells of `cell`, 0..1."""
    p = np.asarray(p, np.float64) / cell
    k = p.shape[-1]
    i = np.floor(p).astype(np.int64); f = p - i; f = f * f * (3 - 2 * f)
    out = 0.0
    for c in range(2 ** k):
        h = np.full(p.shape[:-1], seed * 101 + 7, np.int64)
        w = 1.0
        for a in range(k):
            bit = (c >> a) & 1
            h = (h ^ ((i[..., a] + bit) * (73856093, 19349663, 83492791)[a])) * 1274126177
            h &= 0xFFFFFFFF
            w = w * (f[..., a] if bit else 1 - f[..., a])
        h = (h ^ (h >> 15)) * 2246822519 & 0xFFFFFFFF
        h ^= h >> 13
        out = out + w * (h & 0xFFFF) / 65535.0
    return out.astype(np.float32)

def fbm(p, cell, seed, octaves=3):
    return sum(noise(p, cell / 2 ** o, seed + o) * 0.5 ** o for o in range(octaves)) / sum(0.5 ** o for o in range(octaves))

def bounds(P): return P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)

def finish(item, files, *, title, changes, sources, boxes, scripts, extra=None, old_prov=None, images_note=None):
    """files: {glb name: (nodes, materials, images)} or {glb name: bytes to keep as they are}. Writes the item's folder."""
    d = f'{OUT}/{item}'; os.makedirs(d, exist_ok=True)
    assets, info = {}, {}
    for fn, what in files.items():
        key = fn[:-4]
        if isinstance(what, bytes):
            open(f'{d}/{fn}', 'wb').write(what); b = what
        else:
            nodes, materials, images = what
            b = glbw.write_glb(f'{d}/{fn}', nodes, materials, images, dict(item=item, license='CC0-1.0'))
        g, mats, _ = read_glb(f'{d}/{fn}')
        lo, hi = bounds(g['P'])
        info[fn] = dict(sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), triangles=len(g['M']))
        assets[key] = dict(path=f'public/assets/items/{item}/{fn}', sha256=info[fn]['sha256'], bytes=len(b), triangles=len(g['M']), dimensionsM=glbw.r4(hi - lo))
    main = f'{d}/{item}.glb' if os.path.exists(f'{d}/{item}.glb') else f'{d}/{item}__body.glb'
    parts = [f'{d}/{fn}' for fn in files]
    gs = [read_glb(p) for p in parts]
    P = np.concatenate([g[0]['P'] for g in gs]); lo, hi = bounds(P)
    mats = sorted({m for g in gs for m in g[1]})
    meta = dict(item=item, size_m=glbw.r4(hi - lo), bounds_min=glbw.r4(lo), bounds_max=glbw.r4(hi), triangles=sum(v['triangles'] for v in info.values()),
                front='+Z', materials=mats, colliders=boxes, files=info, changes=changes)
    meta.update(extra or {})
    json.dump(meta, open(f'{d}/{item}.meta.json', 'w'), indent=1)
    col = json.load(open(f'{ASSETS}/{item}/collision.json'))
    json.dump(col, open(f'{d}/collision.json', 'w'), indent=1)
    if os.path.exists(f'{ASSETS}/{item}/parts.json'):
        open(f'{d}/parts.json', 'wb').write(open(f'{ASSETS}/{item}/parts.json', 'rb').read())
    prov = dict(version=f'items-{item}-v2', title=title, author='this project (script) on the sources listed', page=sources[0].get('page', '') if sources else '', licence='CC0-1.0',
                aiGenerated=False, front='+Z', changes=changes, pivotAnchor=(old_prov or {}).get('pivotAnchor', 'see meta; front +Z'), assets=assets, sourceFiles=sources,
                generator=dict(scripts={f: hashlib.sha256(open(f'{HERE}/{f}', 'rb').read()).hexdigest() for f in scripts}, blender=bpy.app.version_string, date=datetime.date.today().isoformat()))
    json.dump(prov, open(f'{d}/{item}.provenance.json', 'w'), indent=1)
    for fn, v in info.items():
        print('BUILT', fn, v['triangles'], 'tris', v['bytes'], v['sha256'])
    print('  size', meta['size_m'], 'min', meta['bounds_min'], 'max', meta['bounds_max'])

def source(path, **kw):
    b = open(path, 'rb').read()
    d = dict(file=os.path.relpath(path, THINGS), sha256=hashlib.sha256(b).hexdigest(), bytes=len(b)); d.update(kw); return d

def art_source(key):
    s = dict(json.load(open(f'{W2}/refs/sources.json'))[key]); return s

"""Shared by curtain.py and bed.py: atlas texels, maps, installed-GLB reading, and export in the installed files' shape."""
import bpy, os, sys, json, math, hashlib, datetime, struct
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib import load, save, lin, srgb, sm, resize, dilate, raster, args
import glbw, uvlib
C3 = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(C3))
W = f'{C3}/work'; OUT = f'{C3}/out'
ITEMS = os.path.abspath(f'{ROOT}/../earth-online/external/household-items')
FAB = f'{ROOT}/pieces/fabrics'
RES = 2048

def installed(name):
    prov = json.load(open(f'{ROOT}/r33/public/assets/items/{name}/{name}.provenance.json'))
    return os.path.abspath(f'{ROOT}/../earth-online/{prov["assets"][name]["path"]}'), prov

def read_installed(path):
    """{material: (P(n,3,3), N, U)} in glTF space, plus {material: {albedo,normal,orm: bytes}}."""
    b = open(path, 'rb').read(); jl = struct.unpack_from('<I', b, 12)[0]; j = json.loads(b[20:20 + jl]); blob = b[28 + jl:]
    def acc(i):
        a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]
        t = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a['componentType']]; n = {'VEC3': 3, 'VEC2': 2, 'SCALAR': 1}[a['type']]
        return np.frombuffer(blob, t, a['count'] * n, v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(a['count'], n)
    def img(ti):
        im = j['images'][j['textures'][ti]['source']]; v = j['bufferViews'][im['bufferView']]
        return bytes(blob[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']])
    geo = {}; maps = {}
    for node in j['nodes']:
        tr = np.array(node.get('translation', [0, 0, 0]))
        for p in j['meshes'][node['mesh']]['primitives']:
            m = j['materials'][p['material']]; at = p['attributes']; T = acc(p['indices']).reshape(-1, 3)
            geo[m['name']] = tuple(x.astype(np.float64) for x in ((acc(at['POSITION']) + tr)[T], acc(at['NORMAL'])[T], acc(at['TEXCOORD_0'])[T]))
            maps[m['name']] = dict(albedo=img(m['pbrMetallicRoughness']['baseColorTexture']['index']), normal=img(m['normalTexture']['index']),
                                   orm=img(m['pbrMetallicRoughness']['metallicRoughnessTexture']['index']))
    return geo, maps

def median_colour(png_or_jpg, tag):
    p = f'{W}/{tag}_installed_albedo.jpg'; open(p, 'wb').write(png_or_jpg)
    a = load(p)[..., :3].reshape(-1, 3)
    return lin(np.median(a, axis=0)).astype(np.float32)

def mesh_object(name, V, T, UV, sharp=65):
    """V (n,3) Blender space, T triangles, UV (t,3,2) v up."""
    me = bpy.data.meshes.new(name); me.from_pydata([list(map(float, v)) for v in V], [], [list(map(int, t)) for t in T]); me.update()
    assert len(me.polygons) == len(T)
    me.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(UV, np.float32).ravel())
    me.polygons.foreach_set('use_smooth', np.ones(len(T), bool))
    me.set_sharp_from_angle(angle=math.radians(sharp))
    me.materials.append(bpy.data.materials.new('atlas'))
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    return o

def texel_data(V, T, UV, attrs):
    """attrs: {name: per-corner array (t,3,...)} -> per covered texel values, plus mask."""
    fid, bar = raster(UV, RES, RES); mask = fid >= 0; f = fid[mask]; b = bar[mask]
    out = dict(mask=mask, tri=f)
    for k, a in attrs.items():
        a = np.asarray(a, np.float64)
        out[k] = (a[f] * b.reshape(b.shape + (1,) * (a.ndim - 2))).sum(1)
    return out

SCANS = {}
def scan(slug):
    if slug not in SCANS:
        dim = json.load(open(f'{FAB}/ph_fabric.json'))[slug]['dimensions']
        d = f'{FAB}/{slug}/{slug}'
        lum = lin(load(d + '_diff_4k.jpg')[..., :3]) @ np.array((0.2126, 0.7152, 0.0722), np.float32)
        lum = resize(lum[..., None], 1024, 1024)[..., 0]; lum /= lum.mean()
        nor = resize(load(d + '_nor_gl_4k.jpg')[..., :3] * 2 - 1, 1024, 1024)
        SCANS[slug] = (lum, nor, dim[0] / 1000, dim[1] / 1000)
    return SCANS[slug]

def weave(slug, s, t):
    from clothlib import sample
    lum, nor, w, h = scan(slug)
    return sample(lum, s / w, t / h), sample(nor, s / w, t / h).astype(np.float32)

def noise(p, cell, seed=0):
    from clothlib import noise3
    return noise3(np.asarray(p, float), cell, seed)

def write_maps(tag, mask, alb, nor, rough, occ):
    nor = nor / np.linalg.norm(nor, axis=1, keepdims=True)
    out = {}
    for name, a in (('albedo', srgb(np.clip(alb, 0.012, 0.80))), ('normal', nor * 0.5 + 0.5),
                    ('orm', np.stack([np.clip(occ, 0, 1), np.clip(rough, 0.3, 0.97), np.zeros(len(occ))], 1))):
        g = np.zeros((RES, RES, 3), np.float32); g[mask] = a
        g = dilate(g, mask, 8); g[np.abs(g).sum(-1) == 0] = a.mean(0)
        out[name] = f'{W}/{tag}_{name}.jpg'; save(g, out[name], 'JPEG', 93)
    return out

def geo_of(o, mat):
    g = glbw.read_object(o, 1.0); g['M'] = np.full(len(g['M']), mat); return g

def export(name, geo, images, mats, changes, scripts, sources, double):
    """images: {key: bytes}; mats: {material name: (albedo key, normal key, orm key)}. meta/provenance keep the installed shape."""
    odir = f'{OUT}/{name}'; os.makedirs(odir, exist_ok=True)
    path, prov = installed(name)
    log = list(changes); g = glbw.clean(geo, log)
    spec = {m: dict(name=m, metal=0.0, rough=1.0, albedo=a, normal=n, orm=r, doubleSided=double) for m, (a, n, r) in mats.items()}
    b = glbw.write_glb(f'{odir}/{name}.glb', [('body', np.zeros(3), g)], spec, images, dict(item=name, license='CC0-1.0'))
    lo, hi = glbw.bounds(g['P']); size = glbw.r4(hi - lo); h = hashlib.sha256(b).hexdigest()
    per = {m: uvlib.stats(g['U'][g['M'] == m], g['P'][g['M'] == m], res=RES, texres=RES) for m in mats}
    meta = json.load(open(f'{ROOT}/soft/out/{name}/{name}.meta.json'))
    meta.update(size_m=size, bounds_min=glbw.r4(lo), bounds_max=glbw.r4(hi), triangles=len(g['M']), texture_px=RES,
                uv=dict(max(per.values(), key=lambda q: q['overlap_pct']), by_material=per), topology=glbw.topology(g['P'])[0],
                files={f'{name}.glb': dict(sha256=h, bytes=len(b), triangles=len(g['M']))}, changes=log)
    meta['mm_per_texel'] = round(1000 / min(q['px_per_m_p50'] for q in per.values()), 3)
    boxes = json.load(open(f'{ROOT}/r33/public/assets/items/{name}/collision.json'))['boxes']
    meta['colliders'] = boxes
    json.dump(meta, open(f'{odir}/{name}.meta.json', 'w'), indent=1)
    json.dump(dict(item=name, front='+Z', boxes=boxes), open(f'{odir}/collision.json', 'w'), indent=1)
    src = [s for s in prov['sourceFiles'] if any(k in s['file'] for k in sources)]
    new = {k: prov[k] for k in ('version', 'title', 'author', 'page', 'licence', 'aiGenerated', 'front', 'pivotAnchor')}
    new['changes'] = log
    new['assets'] = {name: dict(path=f'public/assets/items/{name}/{name}.glb', sha256=h, bytes=len(b), triangles=len(g['M']), dimensionsM=size, **({'thinSheet': True} if double else {}))}
    new['sourceFiles'] = src
    new['generator'] = dict(scripts={f: hashlib.sha256(open(f'{HERE}/{f}', 'rb').read()).hexdigest() for f in scripts}, blender=bpy.app.version_string, date=datetime.date.today().isoformat())
    json.dump(new, open(f'{odir}/{name}.provenance.json', 'w'), indent=1)
    print('BUILT', name, 'size', size, 'min', meta['bounds_min'], 'max', meta['bounds_max'], 'tris', len(g['M']), 'sha', h, 'bytes', len(b),
          'uv', {m: (q['overlap_pct'], q['px_per_m_p50']) for m, q in per.items()}, flush=True)

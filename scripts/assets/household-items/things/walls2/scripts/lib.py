"""Shared helpers for the soft everyday things: images, a mesh builder, atlas maps, GLB export with meta and provenance."""
import bpy, bmesh, os, sys, json, math, hashlib, datetime, struct
import numpy as np
from mathutils import Vector
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import glbw, uvlib
SOFT = os.path.dirname(HERE)
THINGS = os.path.dirname(SOFT)
ROOT = os.path.dirname(THINGS)
W = f'{SOFT}/work'; OUT = f'{SOFT}/out'; DL = f'{SOFT}/downloads'

def args(): return sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
def lin(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def srgb(c): return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0) ** (1 / 2.4) - 0.055)
def sm(a, lo, hi): x = np.clip((a - lo) / (hi - lo), 0, 1); return x * x * (3 - 2 * x)

def load(path):
    """(h, w, 4) floats as stored, top row first."""
    im = bpy.data.images.load(path); im.colorspace_settings.name = 'Non-Color'
    w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); ch = im.channels
    bpy.data.images.remove(im)
    a = np.flipud(a.reshape(h, w, 4)).copy()
    return a

def save(a, path, kind=None, quality=95):
    h, w = a.shape[:2]; rgba = a.shape[2] == 4
    kind = kind or ('PNG' if path.endswith('.png') else 'JPEG')
    im = bpy.data.images.new('tmp', w, h, alpha=rgba); im.colorspace_settings.name = 'Non-Color'
    if rgba: im.alpha_mode = 'CHANNEL_PACKED'
    b = np.ones((h, w, 4), np.float32); b[..., :a.shape[2]] = np.flipud(np.clip(a, 0, 1))
    im.pixels.foreach_set(b.ravel()); im.filepath_raw = path; im.file_format = kind
    if kind == 'PNG':
        S = bpy.context.scene; r = S.render.image_settings; im.save()
    else: im.save(quality=quality)
    bpy.data.images.remove(im)

def resize(a, w, h):
    """box filter down, linear up."""
    H, Wd = a.shape[:2]
    def axis(a, n, ax):
        m = a.shape[ax]
        if n == m: return a
        if n < m:
            ed = (np.arange(n + 1) * m / n).astype(int)
            shape = [1] * a.ndim; shape[ax] = n
            return (np.add.reduceat(a, ed[:-1], axis=ax) / np.diff(ed).reshape(shape)).astype(np.float32)
        x = np.clip((np.arange(n) + 0.5) * m / n - 0.5, 0, m - 1); i = np.floor(x).astype(int); j = np.minimum(i + 1, m - 1)
        shape = [1] * a.ndim; shape[ax] = n; f = (x - i).reshape(shape)
        return (np.take(a, i, ax) * (1 - f) + np.take(a, j, ax) * f).astype(np.float32)
    return axis(axis(a, h, 0), w, 1)

def dilate(a, mask, px=8):
    a = a.copy(); mask = mask.copy()
    for _ in range(px):
        acc = np.zeros_like(a); n = np.zeros(mask.shape, np.float32)
        for ax, s in ((0, 1), (0, -1), (1, 1), (1, -1)):
            m = np.roll(mask, s, ax); acc += np.roll(a, s, ax) * m[..., None]; n += m
        new = (~mask) & (n > 0)
        a[new] = acc[new] / n[new][:, None]; mask |= new
    return a

def vnoise(h, w, cell, seed):
    """smooth value noise image in 0..1 with cells of `cell` pixels."""
    rng = np.random.default_rng(seed)
    g = rng.random((int(h / cell) + 3, int(w / cell) + 3)).astype(np.float32)
    y = np.arange(h) / cell; x = np.arange(w) / cell
    iy = y.astype(int); ix = x.astype(int); fy = (y - iy)[:, None]; fx = (x - ix)[None, :]
    fy = fy * fy * (3 - 2 * fy); fx = fx * fx * (3 - 2 * fx)
    a = g[iy][:, ix]; b = g[iy][:, ix + 1]; c = g[iy + 1][:, ix]; d = g[iy + 1][:, ix + 1]
    return ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy).astype(np.float32)

def glb_images(path, outdir):
    """write the embedded maps of a GLB to files; returns {(material, kind): path}."""
    b = open(path, 'rb').read(); jl = struct.unpack_from('<I', b, 12)[0]; j = json.loads(b[20:20 + jl]); blob = b[28 + jl:]
    os.makedirs(outdir, exist_ok=True); out = {}
    def dump(ti, key):
        im = j['images'][j['textures'][ti]['source']]; v = j['bufferViews'][im['bufferView']]
        d = blob[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]
        p = f"{outdir}/{key}{'.png' if d[:4] == bytes([137, 80, 78, 71]) else '.jpg'}"; open(p, 'wb').write(d); return p
    for m in j['materials']:
        pbr = m.get('pbrMetallicRoughness', {}); n = m['name'].split(':')[0]
        if 'baseColorTexture' in pbr: out[(m['name'], 'albedo')] = dump(pbr['baseColorTexture']['index'], n + '_albedo')
        if 'normalTexture' in m: out[(m['name'], 'normal')] = dump(m['normalTexture']['index'], n + '_normal')
        if 'metallicRoughnessTexture' in pbr: out[(m['name'], 'orm')] = dump(pbr['metallicRoughnessTexture']['index'], n + '_orm')
    return out

class Mesh:
    """collects indexed triangles with per-corner UV (v up)."""
    def __init__(self): self.V = []; self.F = []; self.U = []
    def add(self, V, F, U):
        base = len(self.V); self.V.extend(np.asarray(V, float).tolist())
        for f, u in zip(F, U):
            if len(f) == 3: self.F.append([base + i for i in f]); self.U.append(list(u))
            else:
                for k in range(1, len(f) - 1):
                    self.F.append([base + f[0], base + f[k], base + f[k + 1]]); self.U.append([u[0], u[k], u[k + 1]])
    def count(self): return len(self.F)
    def object(self, name, sharp=50):
        me = bpy.data.meshes.new(name); me.from_pydata(self.V, [], self.F); me.update()
        uv = me.uv_layers.new(name='UVMap'); uv.data.foreach_set('uv', np.array([c for u in self.U for c in u], np.float32).ravel())
        me.polygons.foreach_set('use_smooth', np.ones(len(self.F), bool))
        me.set_sharp_from_angle(angle=math.radians(sharp))
        o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
        me.materials.append(bpy.data.materials.new('atlas'))
        return o

def write_item(name, o, maps, *, title, sources, scripts, changes, boxes=None, mask=False, double=False, metal=0.0, extra_meta=None, shared_uv=False, licence='CC0-1.0', author='Claude (scripted in Blender) on CC0 sources'):
    """o: Blender object in item space (front -y, z up). maps: dict albedo/normal/orm -> file."""
    odir = f'{OUT}/{name}'; os.makedirs(odir, exist_ok=True)
    g = glbw.read_object(o, 1.0)
    mname = f'{extra_meta.pop("material", name) if extra_meta else name}:atlas'
    g['M'] = np.full(len(g['M']), mname)
    log = list(changes); g = glbw.clean(g, log)
    images = {k: open(maps[k], 'rb').read() for k in ('albedo', 'normal', 'orm')}
    mats = {mname: dict(name=mname, metal=metal, rough=1.0, albedo='albedo', normal='normal', orm='orm', doubleSided=double, mask=mask)}
    b = glbw.write_glb(f'{odir}/{name}.glb', [('body', np.zeros(3), g)], mats, images, dict(item=name, license=licence))
    files = {f'{name}.glb': dict(sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), triangles=len(g['M']))}
    lo, hi = glbw.bounds(g['P'])
    boxes = [dict(min=glbw.r4(a), max=glbw.r4(c)) for a, c in (boxes or [])]
    size = (images['albedo'][:4] == bytes([137, 80, 78, 71])) and struct.unpack('>II', images['albedo'][16:24])
    res = size[0] if size else int(load(maps['albedo']).shape[1])
    U = g['U'] - 0
    st = uvlib.stats(U, g['P'], res=res, texres=res)
    topo = glbw.topology(g['P'])[0]
    meta = dict(item=name, size_m=glbw.r4(hi - lo), bounds_min=glbw.r4(lo), bounds_max=glbw.r4(hi), triangles=len(g['M']), front='+Z',
                texture_px=res, median_texels_per_m=st['px_per_m_p50'], uv=st, uv_shared=shared_uv, topology=topo, materials=[mname], colliders=boxes, files=files, changes=log)
    meta.update(extra_meta or {})
    json.dump(meta, open(f'{odir}/{name}.meta.json', 'w'), indent=1)
    json.dump(dict(item=name, front='+Z', boxes=boxes), open(f'{odir}/collision.json', 'w'), indent=1)
    src = []
    for s in sources:
        p = s['path']; d = open(p, 'rb').read()
        src.append(dict(file=os.path.relpath(p, ROOT), author=s.get('author', ''), page=s.get('page', ''), url=s.get('url', ''), licence=s.get('licence', 'CC0-1.0'), sha256=hashlib.sha256(d).hexdigest(), bytes=len(d)))
    prov = dict(version=f'items-{name}-v1', title=title, author=author, page=sources[0].get('page', '') if sources else '', licence=licence, aiGenerated=False,
                front='+Z', changes=log, pivotAnchor='see meta; front +Z',
                assets={name: dict(path=f'public/assets/items/{name}/{name}.glb', sha256=files[f'{name}.glb']['sha256'], bytes=len(b), triangles=len(g['M']), dimensionsM=meta['size_m'], **({'thinSheet': True} if double else {}))},
                sourceFiles=src, generator=dict(scripts={f: hashlib.sha256(open(f'{HERE}/{f}', 'rb').read()).hexdigest() for f in scripts}, blender=bpy.app.version_string, date=datetime.date.today().isoformat()))
    json.dump(prov, open(f'{odir}/{name}.provenance.json', 'w'), indent=1)
    print('BUILT', name, 'size', meta['size_m'], 'min', meta['bounds_min'], 'tris', len(g['M']), 'texels/m', st['px_per_m_p50'], 'overlap%', st['overlap_pct'], 'uv', st['uv_min'], st['uv_max'], 'bytes', len(b), topo)

def material(o, maps, mask=False):
    m = bpy.data.materials.new('view'); m.use_nodes = True; nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    def tex(p, data):
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(p)
        if data: t.image.colorspace_settings.name = 'Non-Color'
        return t
    a = tex(maps['albedo'], False); nt.links.new(a.outputs['Color'], bsdf.inputs['Base Color'])
    if mask:
        gt = nt.nodes.new('ShaderNodeMath'); gt.operation = 'GREATER_THAN'; gt.inputs[1].default_value = 0.5
        nt.links.new(a.outputs['Alpha'], gt.inputs[0]); nt.links.new(gt.outputs[0], bsdf.inputs['Alpha'])
    orm = tex(maps['orm'], True); sep = nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(orm.outputs[0], sep.inputs[0])
    nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
    n = tex(maps['normal'], True); nm = nt.nodes.new('ShaderNodeNormalMap'); nt.links.new(n.outputs[0], nm.inputs['Color']); nt.links.new(nm.outputs[0], bsdf.inputs['Normal'])
    o.data.materials.clear(); o.data.materials.append(m)
    for p in o.data.polygons: p.material_index = 0

def raster(UV, w, h):
    """UV (n,3,2) with v up -> face index per texel (-1 outside) and barycentrics, row 0 = v 1."""
    fid = np.full((h, w), -1, np.int32); bar = np.zeros((h, w, 3), np.float32); best = np.full((h, w), -1e9, np.float32)
    P = np.array(UV, float).copy(); P[..., 0] *= w; P[..., 1] = (1 - P[..., 1]) * h
    for i, p in enumerate(P):
        x0 = max(int(p[:, 0].min()) - 1, 0); y0 = max(int(p[:, 1].min()) - 1, 0)
        x1 = min(int(p[:, 0].max()) + 2, w); y1 = min(int(p[:, 1].max()) + 2, h)
        (ax, ay), (bx, by), (cx, cy) = p
        d = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(d) < 1e-12 or x1 <= x0 or y1 <= y0: continue
        X = np.arange(x0, x1) + 0.5; Y = (np.arange(y0, y1) + 0.5)[:, None]
        w0 = ((bx - X) * (cy - Y) - (by - Y) * (cx - X)) / d
        w1 = ((cx - X) * (ay - Y) - (cy - Y) * (ax - X)) / d
        w2 = 1 - w0 - w1
        m = np.minimum(np.minimum(w0, w1), w2)
        sub = best[y0:y1, x0:x1]; take = (m > -0.05) & (m > sub)
        if not take.any(): continue
        sub[take] = m[take]; fid[y0:y1, x0:x1][take] = i
        bar[y0:y1, x0:x1][take] = np.stack([w0[take], w1[take], w2[take]], 1)
    return fid, bar

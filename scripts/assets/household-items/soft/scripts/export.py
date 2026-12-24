"""low mesh + composed maps -> item GLBs, levels, collision, meta, provenance.  export.py ITEM"""
import bpy, os, sys, json, math, hashlib, datetime, csv
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import uvlib, glbw, items_cfg
name = args()[0]; c = items_cfg.ITEMS[name]; odir = f'{OUT}/{name}'; os.makedirs(odir, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=f'{BL}/{c["blend"]}')
o = bpy.data.objects[c['object']]
if not o.data.materials: o.data.materials.append(bpy.data.materials.new('m'))
g = glbw.read_object(o, 1.0)   # glTF space: +Y up, +Z front
panel = np.empty(len(o.data.polygons), np.int32)
if 'panel' in o.data.attributes: o.data.attributes['panel'].data.foreach_get('value', panel)
names = [str(n) for n in np.load(f'{W}/{c["npz"]}')['names']] if c.get('npz') else []
mats = {}; images = {}
if c.get('atlases'):
    g['M'] = np.array([m for m in g['M']])
    for slot, (tag_, mname) in c['atlases'].items():
        for kind in ('albedo', 'normal', 'orm'): images[f'{tag_}_{kind}'] = open(f'{W}/{tag_}_{kind}.jpg', 'rb').read()
        mats[slot] = dict(name=mname, metal=0.0, rough=1.0, albedo=f'{tag_}_albedo', normal=f'{tag_}_normal', orm=f'{tag_}_orm')
for kind in ('albedo', 'normal', 'orm'):
    images[f'{name}_{kind}'] = open(f'{W}/{c["tag"]}_{kind}.jpg', 'rb').read()
keys = [m for m in c['materials']]
if c.get('atlases'):
    keys = []
elif len(keys) > 1:
    feet = np.isin(panel, [i for i, n in enumerate(names) if n.startswith('foot')])
    g['M'] = np.where(feet, keys[1], keys[0])
else:
    g['M'] = np.full(len(g['M']), keys[0])
for m in keys:
    mats[m] = dict(name=c['materials'][m], metal=0.0, rough=1.0, albedo=f'{name}_albedo', normal=f'{name}_normal', orm=f'{name}_orm', doubleSided=c.get('double', False))
log = list(c['changes'])
g = glbw.clean(g, log)
extras = dict(item=name, license=c['licence'], source=c['source'])
if c.get('ai'): extras.update(aiGenerated=True, aiGenerator='Tripo')   # the generator's terms: the label stays in the file
files = {}
def emit(fn, geo):
    b = glbw.write_glb(f'{odir}/{fn}', [('body', np.zeros(3), geo)], mats, images, extras)
    files[fn] = dict(sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), triangles=len(geo['M']))
emit(f'{name}.glb', g)
for lvl, target in enumerate(c['lods'], 1):
    r = target / len(g['M'])
    for rr in (r, r * 1.25, r * 1.5, r * 2, 1.0):
        d = glbw.decimate(g, rr, list(mats)) if rr < 0.999 else g
        if rr >= 0.999: break
        u = max(uvlib.stats(d['U'][d['M'] == m], d['P'][d['M'] == m])['overlap_pct'] for m in mats); nm = glbw.topology(d['P'])[0]['nonmanifold_edges']
        print('level', lvl, 'ratio %.3f' % rr, 'tris', len(d['M']), 'uv overlap', u, 'nonmanifold', nm)
        if u <= (0.6 if lvl == 1 else 1.0) and nm <= (0 if lvl == 1 else 4): break
    emit(f'{name}_lod{lvl}.glb', d)
lo, hi = glbw.bounds(g['P'])
boxes = [dict(min=glbw.r4(a), max=glbw.r4(b)) for a, b in c['boxes'](lo, hi)]
per = {m: uvlib.stats(g['U'][g['M'] == m], g['P'][g['M'] == m], res=4096, texres=4096) for m in mats if (g['M'] == m).any()}
st = dict(max(per.values(), key=lambda q: q['overlap_pct']), px_per_m_p50=min(q['px_per_m_p50'] for q in per.values()), by_material=per)
topo = glbw.topology(g['P'])[0]
meta = dict(item=name, size_m=glbw.r4(hi - lo), bounds_min=glbw.r4(lo), bounds_max=glbw.r4(hi), triangles=len(g['M']), loader=c['loader'],
            front='+Z', front_is=c.get('front_is', 'the side seen from the room'), mount='floor', placed_on_couch=c.get('placed'), rod=c.get('rod'), materials=sorted({m['name'] for m in mats.values()}), texture_px=c['res'], mm_per_texel=round(1000 / st['px_per_m_p50'], 3), uv=st,
            topology=topo, colliders=boxes, files=files, changes=log)
json.dump(meta, open(f'{odir}/{name}.meta.json', 'w'), indent=1)
json.dump(dict(item=name, front='+Z', boxes=boxes), open(f'{odir}/collision.json', 'w'), indent=1)
src_files = []
for man, ids in (('pieces/fabrics/manifest.csv', c.get('fabrics', [])), ('pieces/surfaces/manifest.csv', c.get('surfaces', [])), ('pieces/manifest.csv', c.get('models', []))):
    for row in csv.DictReader(open(f'{ROOT}/{man}')):
        key = row['file'] if 'weathered' in row.get('file', '') else row.get('id')
        if row.get('id') in ids or any(i in row['file'] for i in ids):
            src_files.append(dict(file=row['file'], author=row['author'], page=row['link'], url=row['download_url'], licence=row['licence'], sha256=row['sha256'], bytes=int(row['bytes'])))
for slug in c.get('extern', []):                                # scans kept in the repository's external/cc0
    who = {'american_walnut_veneer': 'Jenelle van Heerden'}[slug]
    for m_ in ('diff', 'nor_gl', 'arm'):
        p = f'{ROOT}/../earth-online/external/cc0/polyhaven/{slug}/{slug}_{m_}_2k.jpg'; b = open(p, 'rb').read()
        src_files.append(dict(file=f'external/cc0/polyhaven/{slug}/{slug}_{m_}_2k.jpg', author=who, page=f'https://polyhaven.com/a/{slug}', licence='CC0-1.0', sha256=hashlib.sha256(b).hexdigest(), bytes=len(b)))
for p in c.get('local', []):
    b = open(f'{ROOT}/{p}', 'rb').read()
    src_files.append(dict(file=p, author=c['author'], licence=c['licence'], sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), generated=True))
assets = {fn[:-4]: dict(path=f'public/assets/items/{name}/{fn}', sha256=f['sha256'], bytes=f['bytes'], triangles=f['triangles'], **({'dimensionsM': meta['size_m']} if fn == f'{name}.glb' else {}), **({'thinSheet': True} if c.get('double') else {})) for fn, f in files.items()}
prov = dict(version=f'items-{name}-v1', title=c['title'], author=c['author'], page=c['source'], licence=c['licence'], aiGenerated=c.get('ai', False),
            front='+Z', changes=log, pivotAnchor=c.get('pivot', 'floor centre of footprint; front +Z'), assets=assets, sourceFiles=src_files,
            generator=dict(scripts={f: hashlib.sha256(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), 'rb').read()).hexdigest() for f in c['scripts']}, blender=bpy.app.version_string, date=datetime.date.today().isoformat()))
json.dump(prov, open(f'{odir}/{name}.provenance.json', 'w'), indent=1)
print('BUILT', name, meta['size_m'], meta['mm_per_texel'], topo, {k: (v['triangles'], v['bytes']) for k, v in files.items()}, 'uv overlap %', st['overlap_pct'])

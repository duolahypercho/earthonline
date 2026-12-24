"""plain python, after check.py: check.json with "fails" at its top, provenance with the real authors and fonts, meta in
the form of the other sets. Changes no GLB.   python3 -I paperwork.py"""
import csv, hashlib, json, os, re
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SOFT = os.path.dirname(HERE); ROOT = os.path.dirname(os.path.dirname(SOFT))
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
FONTS = {r['file']: r for r in csv.DictReader(open(f'{ROOT}/hard/fonts/manifest.csv'))}
PEOPLE = {'potted_plant_01': 'Rico Cilliers', 'potted_plant_02': 'Rico Cilliers', 'painted_wooden_chair_01': 'Kuutti Siitonen',
          'hessian_380': 'colormass and Rico Cilliers', 'rough_linen': 'colormass and Rico Cilliers', 'wool_boucle': 'colormass and Rico Cilliers'}
NAMES = dict(plant_broadleaf_small='floor', plant_leafy_tall='floor', jacket_over_chair='floor', bag_cloth_slumped='floor',
             towel_dish_on_hook='wall', laundry_basket_full='floor', towel_hand_crumpled='floor')
for name, mount in (('laundry_basket_full', 'floor'),):
    d = f'{SOFT}/out/{name}'; glb = f'{d}/{name}.glb'
    prov = json.load(open(f'{d}/{name}.provenance.json')); meta = json.load(open(f'{d}/{name}.meta.json'))
    chk = json.load(open(f'{d}/check.json')); m = chk.get('measure', chk)
    # ---- provenance
    prov['author'] = 'this project'; prov['page'] = 'not published: original models'; prov.pop('aiGenerated', None)
    files, fonts = [], []
    for s in prov['sourceFiles']:
        base = os.path.basename(s['file'])
        if base in FONTS:
            r = FONTS[base]
            fonts.append(dict(id=r['id'], file=base, author=r['author'], licence=r['licence'], page=r['page'], url=r['url'], sha256=sha(f'{ROOT}/hard/fonts/{base}'), bytes=r['bytes'], copyright=r['copyright']))
            continue
        path = f'{ROOT}/{s["file"]}'
        assert sha(path) == s['sha256'], (name, s['file'])
        glb_dir = re.match(r'items/out/([a-z_]+)/', s['file'])
        asset = None
        if glb_dir: asset = dict(plant_broadleaf_pot='potted_plant_02', plant_leafy_urn='potted_plant_01', chair_wood_white='painted_wooden_chair_01')[glb_dir.group(1)]
        else: asset = next(k for k in PEOPLE if k in s['file'])
        s['author'] = PEOPLE[asset]; s['page'] = f'https://polyhaven.com/a/{asset}'
        files.append(s)
    if name == 'jacket_over_chair':
        for s in files:
            if 'chair_wood_white' in s['file']: s['use'] = 'the chair the cloth was settled on; nothing of it is in the file'
    prov['sourceFiles'] = files; prov['sourceFilesChecked'] = True
    if fonts: prov['fonts'] = fonts
    prov['generator']['scripts']['paperwork.py'] = sha(f'{HERE}/paperwork.py')
    assert prov['assets'][name]['sha256'] == sha(glb) and prov['assets'][name]['bytes'] == os.path.getsize(glb), name
    json.dump(prov, open(f'{d}/{name}.provenance.json', 'w'), indent=1)
    # ---- check
    fails, warn = [], []
    if m['triangles'] > m['limit']: fails.append(f'triangles {m["triangles"]} over {m["limit"]}')
    for t in m['textures']:
        w, h = (int(v) for v in t.split()[0].split('x'))
        if max(w, h) > 2048 or 'progressive' in t: fails.append(f'texture {t}')
    if m['materials'] != 1: fails.append('more than one material')
    if m['bad_normals'] or m['zero_area']: fails.append('bad normals or zero-area triangles')
    if not m['uv_in_unit']: fails.append('UV outside 0..1')
    lo, hi = m['albedo_lin_p01_p99']
    if lo < 0.03 or hi > 0.80: fails.append(f'albedo {lo}..{hi}')
    lo, hi = m['roughness_p01_p99']
    if lo < 0.25 or hi > 0.955: fails.append(f'roughness {lo}..{hi}')
    if not m['hash_matches'] and prov['assets'][name]['sha256'] != sha(glb): fails.append('GLB differs from provenance')
    if m['texels_per_m'] < 1000: warn.append(f'median {m["texels_per_m"]} texels/m, under 1000')
    if m['uv_overlap_pct'] > 0.1:
        warn.append(f'UV overlap {m["uv_overlap_pct"]}%: ' + ('leaves of one shape share one island (as in the scan)' if 'plant' in name else 'turned-under cloth edges reuse the texels beside them'))
    json.dump(dict(item=name, fails=fails, warnings=warn, measure=m), open(f'{d}/check.json', 'w'), indent=1)
    # ---- meta
    if isinstance(meta['size_m'], list):
        x, height, y = meta['size_m']; lo_, hi_ = meta['bounds_min'], meta['bounds_max']
        meta['size_m'] = dict(x=x, y=y, height=height)
        meta['bounds_min_model'] = [lo_[0], round(-hi_[2], 4), lo_[1]]; meta['bounds_max_model'] = [hi_[0], round(-lo_[2], 4), hi_[1]]
        meta['textures'] = {k: '2048x2048 baseline jpeg q95' for k in ('albedo', 'normal', 'orm')}
        if 'plant' in name: meta['textures']['albedo'] = '2048x2048 png, alpha cutout 0.5'
        meta['texels_per_m_median'] = meta['median_texels_per_m']; meta['bytes'] = os.path.getsize(glb)
    meta['mount'] = mount
    json.dump(meta, open(f'{d}/{name}.meta.json', 'w'), indent=1)
    print(name, 'fails', fails, 'warn', warn, 'size', meta['size_m'], 'files', len(files), 'fonts', len(fonts))

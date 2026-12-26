"""Fetch the 4K colour, normal and roughness/ORM maps (CC0) for items handled close up.
python3 -I fetch4k.py <downloads folder>   -> <folder>/<id>/<file> and manifest.csv. Data only; nothing is executed."""
import csv, datetime, hashlib, io, json, os, sys, urllib.request, zipfile

OUT = sys.argv[1]
PH = """jug_01 tea_set_01 wooden_bowl_01 wooden_spoon long_life_food all_purpose_cleaner multi_cleaner_bottle bananas
yellow_onion gamepad fishermans_hat trowel_01 garden_gloves_01 standing_picture_frame_01 metal_toolbox""".split()
ACG = ['3DApple001', '3DBread011']
UA = {'User-Agent': 'asset-fetch'}
ALLOWED = ('https://dl.polyhaven.org/', 'https://api.polyhaven.com/', 'https://ambientcg.com/', 'https://acg-')

def get(url):
    assert url.startswith(ALLOWED), url
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300).read()

rows = []
def save(aid, name, data, url):
    d = os.path.join(OUT, aid); os.makedirs(d, exist_ok=True)
    name = os.path.basename(name)
    open(os.path.join(d, name), 'wb').write(data)
    rows.append([aid, name, url, 'CC0-1.0', hashlib.sha256(data).hexdigest(), len(data), datetime.date.today().isoformat()])

for aid in PH:
    g = json.loads(get('https://api.polyhaven.com/files/' + aid)).get('gltf', {})
    if '4k' not in g:
        print('no 4k', aid); continue
    for rel, f in g['4k']['gltf']['include'].items():
        if rel.startswith('textures/'):
            data = get(f['url']); assert hashlib.md5(data).hexdigest() == f['md5'], f['url']
            save(aid, rel, data, f['url'])
    print('ok', aid, flush=True)
for aid in ('potted_plant_01', 'potted_plant_02'):    # leaf cut-out masks, not in the glTF set
    f = json.loads(get('https://api.polyhaven.com/files/' + aid))['leaves_alpha']['2k']['png']
    data = get(f['url']); assert hashlib.md5(data).hexdigest() == f['md5'], f['url']
    save(aid, f['url'], data, f['url']); print('ok alpha', aid)
for aid in ACG:
    j = json.loads(get('https://ambientcg.com/api/v3/assets?id=%s&include=downloads' % aid))
    pick = next((d for d in j['assets'][0]['downloads'] if d['attributes'] == 'SQ-4K-JPG'), None)
    if not pick:
        print('no 4k', aid); continue
    z = get(pick['url'])
    save(aid, aid + '_4K.zip', z, pick['url'])
    with zipfile.ZipFile(io.BytesIO(z)) as zf:
        for n in zf.namelist():
            if n.lower().endswith('.jpg'):
                save(aid, n, zf.read(n), pick['url'])
    print('ok', aid, flush=True)
with open(os.path.join(OUT, 'manifest.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['id', 'file', 'download_url', 'licence', 'sha256', 'bytes', 'date']); w.writerows(rows)
print(len(rows), 'files', sum(r[5] for r in rows), 'bytes')

"""Download CC0 scans (Poly Haven 4K JPG; ambientCG 4K-JPG zip) and log them in downloads/manifest.csv.
The oak floor's two board scans are copied from ../floor/downloads with their logged hashes checked.
python3 -I get_scans.py FLOOR2DIR"""
import sys, os, json, hashlib, csv, datetime, urllib.request, urllib.parse, zipfile, io, shutil
root = sys.argv[1]
UA = {'User-Agent': 'texture-fetch/1.0'}
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=900).read()
sha = lambda b: hashlib.sha256(b).hexdigest()
FIELDS = ['id', 'file', 'author', 'link', 'download_url', 'licence', 'resolution', 'sha256', 'bytes', 'scan_size_mm', 'date']
man = os.path.join(root, 'downloads', 'manifest.csv')
rows = list(csv.DictReader(open(man))) if os.path.exists(man) else []
have = {r['file'] for r in rows}
today = datetime.date.today().isoformat()

def add(**r):
    if r['file'] not in have:
        rows.append(r); have.add(r['file'])
        print(r['id'], r['file'], r['bytes'], r['sha256'][:16])

def polyhaven(a, keys):
    info = json.loads(get(f'https://api.polyhaven.com/info/{a}'))
    files = json.loads(get(f'https://api.polyhaven.com/files/{a}'))
    d = os.path.join(root, 'downloads', a); os.makedirs(d, exist_ok=True)
    for key in keys:
        e = files[key]['4k']['jpg']
        fn = e['url'].rsplit('/', 1)[1]
        if f'downloads/{a}/{fn}' in have: continue
        b = get(e['url'])
        if hashlib.md5(b).hexdigest() != e['md5']: sys.exit(f'{fn}: md5 differs from the API')
        open(os.path.join(d, fn), 'wb').write(b)
        add(id=a, file=f'downloads/{a}/{fn}', author=' and '.join(info['authors']), link=f'https://polyhaven.com/a/{a}', download_url=e['url'],
            licence='CC0-1.0', resolution='4k', sha256=sha(b), bytes=len(b), scan_size_mm=round(info['dimensions'][0]), date=today)

def ambient(a, res, keys):
    u = f'https://ambientcg.com/get?file={a}_{res}-JPG.zip'
    d = os.path.join(root, 'downloads', a); os.makedirs(d, exist_ok=True)
    names = [f'{a}_{res}-JPG_{k}.jpg' for k in keys]
    if all(f'downloads/{a}/{n}' in have for n in names): return
    info = json.loads(get('https://ambientcg.com/api/v2/full_json?' + urllib.parse.urlencode({'id': a, 'include': 'dimensionsData'})))['foundAssets'][0]
    z = get(u)
    zf = zipfile.ZipFile(io.BytesIO(z))
    for n in names:
        if n not in zf.namelist(): print('  not in zip', n, zf.namelist()); continue
        b = zf.read(n)
        open(os.path.join(d, os.path.basename(n)), 'wb').write(b)
        add(id=a, file=f'downloads/{a}/{n}', author='Lennart Demes (ambientCG)', link=f'https://ambientcg.com/view?id={a}', download_url=u,
            licence='CC0-1.0', resolution=res.lower(), sha256=sha(b), bytes=len(b), scan_size_mm=int(float(info.get('dimensionX') or 0) * 10), date=today)

def copy_oak():
    src = os.path.join(root, '..', 'floor')
    for r in csv.DictReader(open(os.path.join(src, 'downloads', 'manifest.csv'))):
        os.makedirs(os.path.dirname(os.path.join(root, r['file'])), exist_ok=True)
        shutil.copyfile(os.path.join(src, r['file']), os.path.join(root, r['file']))
        assert sha(open(os.path.join(root, r['file']), 'rb').read()) == r['sha256'], r['file']
        add(**r)

copy_oak()
polyhaven('old_linoleum_flooring_01', ('Diffuse', 'nor_gl', 'arm'))
polyhaven('concrete_floor_worn_001', ('Diffuse', 'nor_gl', 'arm'))
polyhaven('painted_plaster_wall', ('Diffuse', 'nor_gl', 'arm'))
for a, res, keys in [x.split(':') for x in sys.argv[2:]]:
    ambient(a, res, keys.split(','))
with open(man, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)

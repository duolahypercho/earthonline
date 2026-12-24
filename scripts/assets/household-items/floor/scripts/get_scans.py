"""Download the two CC0 strip floor scans (Poly Haven, 4K) and log them. python3 -I get_scans.py FLOORDIR"""
import sys, os, json, hashlib, csv, datetime, urllib.request
root = sys.argv[1]
UA = {'User-Agent': 'texture-fetch/1.0'}
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=600).read()
rows = []
for a in ('old_wooden_floor_01', 'old_wooden_floor_02'):
    info = json.loads(get(f'https://api.polyhaven.com/info/{a}'))
    files = json.loads(get(f'https://api.polyhaven.com/files/{a}'))
    d = os.path.join(root, 'downloads', a); os.makedirs(d, exist_ok=True)
    print(a, info['name'], info['authors'], info['dimensions'], info.get('description'))
    for key in ('Diffuse', 'nor_gl', 'arm'):
        e = files[key]['4k']['jpg']
        fn = e['url'].rsplit('/', 1)[1]
        b = get(e['url'])
        if hashlib.md5(b).hexdigest() != e['md5']:
            sys.exit(f'{fn}: md5 differs from the API')
        open(os.path.join(d, fn), 'wb').write(b)
        rows.append(dict(id=a, file=f'downloads/{a}/{fn}', author=' and '.join(info['authors']), link=f'https://polyhaven.com/a/{a}',
                         download_url=e['url'], licence='CC0-1.0', resolution='4k', sha256=hashlib.sha256(b).hexdigest(), bytes=len(b),
                         scan_size_mm=round(info['dimensions'][0]), date=datetime.date.today().isoformat()))
with open(os.path.join(root, 'downloads', 'manifest.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r['file'], r['bytes'], r['sha256'])

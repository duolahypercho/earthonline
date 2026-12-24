"""Download the CC0 fabric scans (Poly Haven) and log them in pieces/fabrics/manifest.csv."""
import json, os, hashlib, urllib.request, datetime
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F = os.path.join(ROOT, 'pieces', 'fabrics')
info = json.load(open(f'{F}/ph_fabric.json'))
def get(u):
    return urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'asset-fetch'}), timeout=120).read()
rows = []
for slug in ['wool_boucle', 'poly_wool_herringbone', 'hessian_380', 'ribbed_corduroy', 'dirty_carpet', 'rough_linen', 'brown_leather']:
    files = json.loads(get(f'https://api.polyhaven.com/files/{slug}'))
    os.makedirs(f'{F}/{slug}', exist_ok=True)
    for m in ['Diffuse', 'nor_gl', 'Rough', 'AO']:
        u = files[m]['4k']['jpg']['url']; fn = u.split('/')[-1]; p = f'{F}/{slug}/{fn}'
        if not os.path.exists(p): open(p, 'wb').write(get(u))
        b = open(p, 'rb').read()
        assert hashlib.md5(b).hexdigest() == files[m]['4k']['jpg']['md5'], fn
        rows.append([slug, fn, ' and '.join(info[slug]['authors']), f'https://polyhaven.com/a/{slug}', u, 'CC0-1.0', '4K', hashlib.sha256(b).hexdigest(), str(len(b)), datetime.date.today().isoformat()])
        print(slug, fn, len(b), info[slug]['dimensions'])
open(f'{F}/manifest.csv', 'w').write('id,file,author,link,download_url,licence,resolution,sha256,bytes,date\n' + ''.join(','.join(r) + '\n' for r in rows))

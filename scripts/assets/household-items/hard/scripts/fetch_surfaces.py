"""Fetch the CC0 scanned sets this folder uses into hard/surfaces/<id>/ and log them.

python3 -I fetch_surfaces.py
Poly Haven and ambientCG only. Every file is listed in hard/surfaces/manifest.csv with page,
author, licence, sha256. Re-running skips sets that are already there.
"""
import csv, hashlib, io, json, os, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'surfaces')
UA = {'User-Agent': 'asset-client'}
PH = {'oak_veneer_01': '4k', 'oak_veneer_05': '4k', 'fine_grained_wood': '2k'}
ACG = {'Plastic010': '2K', 'Paint001': '2K', 'Chipboard004': '2K', 'Paper001': '1K',
       'Metal032': '2K', 'Metal049A': '2K', 'Porcelain002': '2K', 'Rubber004': '1K', 'Plastic013B': '2K',
       'Fabric030': '1K', 'Rust004': '1K', 'Ground054': '1K'}
FIELDS = 'id,file,author,page,download_url,licence,resolution,sha256,bytes,tile_m'.split(',')


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600).read()


def main():
    os.makedirs(OUT, exist_ok=True)
    man = os.path.join(OUT, 'manifest.csv')
    rows = list(csv.DictReader(open(man))) if os.path.exists(man) else []
    have = {r['id'] for r in rows}
    for i, res in PH.items():
        if i in have:
            continue
        info = json.loads(get(f'https://api.polyhaven.com/info/{i}'))
        files = json.loads(get(f'https://api.polyhaven.com/files/{i}'))
        os.makedirs(f'{OUT}/{i}', exist_ok=True)
        tile = info['dimensions'][0] / 1000.0
        for key in ('Diffuse', 'nor_gl', 'arm'):
            url = files[key][res]['jpg']['url']
            data = get(url)
            name = url.rsplit('/', 1)[1]
            open(f'{OUT}/{i}/{name}', 'wb').write(data)
            rows.append(dict(id=i, file=name, author='; '.join(info['authors']), page=f'https://polyhaven.com/a/{i}',
                             download_url=url, licence='CC0-1.0', resolution=res,
                             sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), tile_m=f'{tile:.3f}'))
    for i, res in ACG.items():
        if i in have:
            continue
        url = f'https://ambientcg.com/get?file={i}_{res}-JPG.zip'
        blob = get(url)
        zsha = hashlib.sha256(blob).hexdigest()
        os.makedirs(f'{OUT}/{i}', exist_ok=True)
        z = zipfile.ZipFile(io.BytesIO(blob))
        want = [f'{i}_{res}-JPG_{m}.jpg' for m in ('Color', 'NormalGL', 'Roughness', 'Metalness', 'AmbientOcclusion')]
        for name in want:
            if name not in z.namelist():
                continue
            data = z.read(name)
            open(f'{OUT}/{i}/{name}', 'wb').write(data)
            rows.append(dict(id=i, file=name, author='Lennart Demes (ambientCG)', page=f'https://ambientcg.com/a/{i}',
                             download_url=f'{url} (zip sha256 {zsha})', licence='CC0-1.0', resolution=res,
                             sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), tile_m='not found'))
    w = csv.DictWriter(open(man, 'w', newline=''), FIELDS)
    w.writeheader()
    w.writerows(rows)
    print('ok', sorted({r['id'] for r in rows}))


main()

"""python3 -I fetch_fonts.py : OFL handwriting fonts -> ../fonts/, logged in ../fonts/manifest.csv."""
import csv, hashlib, os, re, urllib.parse, urllib.request
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'fonts')
FAMILIES = {'caveat': 'Caveat[wght].ttf', 'reeniebeanie': 'ReenieBeanie.ttf', 'gochihand': 'GochiHand-Regular.ttf',
            'ebgaramond': 'EBGaramond[wght].ttf', 'librefranklin': 'LibreFranklin[wght].ttf', 'oswald': 'Oswald[wght].ttf'}
get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'asset-client'}), timeout=120).read()
os.makedirs(OUT, exist_ok=True)
rows = []
for fam, name in FAMILIES.items():
    base = f'https://raw.githubusercontent.com/google/fonts/main/ofl/{fam}/'
    data, ofl, meta = get(base + urllib.parse.quote(name)), get(base + 'OFL.txt'), get(base + 'METADATA.pb').decode()
    local = name.replace('[wght]', '')
    open(f'{OUT}/{local}', 'wb').write(data)
    open(f'{OUT}/{fam}-OFL.txt', 'wb').write(ofl)
    rows.append(dict(id=fam, file=local, author=re.search(r'designer: "([^"]+)"', meta)[1], licence='OFL-1.1',
                     page=f'https://github.com/google/fonts/tree/main/ofl/{fam}', url=base + urllib.parse.quote(name),
                     sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), copyright=ofl.decode().splitlines()[0]))
w = csv.DictWriter(open(f'{OUT}/manifest.csv', 'w', newline=''), list(rows[0]))
w.writeheader(); w.writerows(rows)
for r in rows:
    print(r['file'], r['author'], r['copyright'])

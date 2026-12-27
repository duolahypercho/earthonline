"""Fetch the chosen public domain / CC0 pictures, each into work/src/, and log author, title, page, licence, SHA-256."""
import json, os, time, hashlib, urllib.request, urllib.parse, re, datetime
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UA = {'User-Agent': 'picture-research-script/1.0'}
def get(u):
    for k in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=90).read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and k < 4: time.sleep(20); continue
            raise
# key: (preview set, index, Commons thumbnail width or None for the museum's print file)
PICK = dict(painting=('harbor2', 6, None), botanical=('botan', 8, None), street=('tram2', 11, 1920), chart=('chart2', 4, 3840), beach=('beach', 0, 1920))
os.makedirs(f'{BASE}/work/src', exist_ok=True)
log = {}
for key, (tag, i, width) in PICK.items():
    r = json.load(open(f'{BASE}/work/cand/{tag}/rows.json'))[i]
    url = r['url']; note = ''
    if width:
        p = dict(action='query', format='json', titles=r['title'], prop='imageinfo', iiprop='url|extmetadata', iiurlwidth=width)
        j = json.loads(get('https://commons.wikimedia.org/w/api.php?' + urllib.parse.urlencode(p)))
        ii = list(j['query']['pages'].values())[0]['imageinfo'][0]
        url = ii['thumburl']; note = f'{width} px wide rendering by the library'
        m = ii['extmetadata']
        r['lic'] = m.get('LicenseShortName', {}).get('value', r['lic'])
        r['credit'] = re.sub('<[^>]+>', '', str(m.get('Credit', {}).get('value', '')))[:200]
    b = get(url)
    path = f'{BASE}/work/src/{key}.jpg'; open(path, 'wb').write(b)
    author = re.sub(r'\s+', ' ', r['author']).strip() or 'unknown'
    log[key] = dict(file=f'walls2/work/src/{key}.jpg', title=r['title'].replace('File:', ''), author=author, date=r['date'][:40], page=r['page'], url=url.split('?')[0],
                    licence=r['lic'], credit=r.get('credit', ''), note=note, sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), fetched=datetime.date.today().isoformat())
    print(key, len(b), log[key]['sha256'][:12], log[key]['licence'], log[key]['title'][:60])
    time.sleep(2)
json.dump(log, open(f'{BASE}/refs/sources.json', 'w'), indent=1)

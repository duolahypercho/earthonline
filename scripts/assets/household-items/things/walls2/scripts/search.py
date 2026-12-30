"""Look for public domain / CC0 pictures and fetch small previews. python3 -I search.py tag commons|met "query" [n]"""
import sys, json, os, time, urllib.request, urllib.parse, re
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UA = {'User-Agent': 'picture-research-script/1.0'}
def get(u):
    for k in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=40).read()
        except urllib.error.HTTPError as e:
            if e.code == 429 and k < 3: time.sleep(20); continue
            raise
tag, where, q = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
d = f'{BASE}/work/cand/{tag}'; os.makedirs(d, exist_ok=True)
rows = []
if where == 'commons':
    p = dict(action='query', format='json', generator='search', gsrsearch=q, gsrnamespace=6, gsrlimit=n, prop='imageinfo', iiprop='url|size|extmetadata', iiurlwidth=500)
    for k in range(6):
        j = json.loads(get('https://commons.wikimedia.org/w/api.php?' + urllib.parse.urlencode(p)))
        if 'error' not in j: break
        print('busy', k); time.sleep(8)
    for pg in sorted(j.get('query', {}).get('pages', {}).values(), key=lambda x: x['index']):
        ii = pg['imageinfo'][0]; m = ii['extmetadata']
        g = lambda k: re.sub('<[^>]+>', '', str(m.get(k, {}).get('value', '')))[:90].replace('\n', ' ')
        rows.append(dict(title=pg['title'], lic=g('LicenseShortName'), author=g('Artist'), date=g('DateTimeOriginal'), w=ii['width'], h=ii['height'], thumb=ii.get('thumburl'), url=ii['url'], page=ii['descriptionurl']))
elif where == 'loc':
    j = json.loads(get('https://www.loc.gov/photos/?' + urllib.parse.urlencode(dict(q=q, fo='json', c=n * 2))))
    for o in j.get('results', []):
        im = o.get('image_url') or []
        if not im or len(rows) >= n: continue
        r = o.get('item', {})
        rows.append(dict(title=o.get('title', ''), lic='PD? check rights', author=str(r.get('creators', r.get('contributors', '')))[:60], date=str(o.get('date', '')), w=0, h=0, thumb=im[-1].split('#')[0], url=o.get('url', ''), page=o.get('id', '')))
elif where == 'cma':
    j = json.loads(get('https://openaccess-api.clevelandart.org/api/artworks/?' + urllib.parse.urlencode(dict(q=q, cc0=1, has_image=1, limit=n))))
    for o in j['data']:
        rows.append(dict(title=o['title'], lic='CC0 (Cleveland Museum of Art)', author=(o['creators'] or [{}])[0].get('description', ''), date=o['creation_date'] or '', w=0, h=0, medium=(o.get('technique') or '')[:60], thumb=o['images']['web']['url'], url=o['images']['print']['url'], page=o['url']))
else:
    j = json.loads(get('https://collectionapi.metmuseum.org/public/collection/v1/search?' + urllib.parse.urlencode(dict(q=q, hasImages='true'))))
    for i in (j.get('objectIDs') or [])[:n * 5]:
        try: o = json.loads(get(f'https://collectionapi.metmuseum.org/public/collection/v1/objects/{i}'))
        except Exception as e: print('skip', i, e); continue
        if not o.get('isPublicDomain') or not o.get('primaryImageSmall'): continue
        rows.append(dict(title=o['title'], lic='CC0 (Met Open Access)', author=o['artistDisplayName'], date=o['objectDate'], w=0, h=0, medium=o['medium'][:60], thumb=o['primaryImageSmall'], url=o['primaryImage'], page=o['objectURL']))
        if len(rows) >= n: break
for i, r in enumerate(rows):
    ok = re.search(r'public domain|cc0|pd', r['lic'], re.I)
    print(i, r['lic'], '|', r['title'][:80], '|', r['author'][:40], '|', r['date'][:20], r['w'], 'x', r['h'], r.get('medium', ''))
    if ok and r['thumb']:
        try: open(f'{d}/{i:02d}.jpg', 'wb').write(get(r['thumb']))
        except Exception as e: print('  thumb failed', e)
        time.sleep(1.0)
json.dump(rows, open(f'{d}/rows.json', 'w'), indent=1)
try:
    from PIL import Image, ImageDraw
    fs = sorted(f for f in os.listdir(d) if f.endswith('.jpg') and f[0].isdigit())
    W = Image.new('RGB', (1200, 300 * ((len(fs) + 3) // 4) or 300), 'gray'); dr = ImageDraw.Draw(W)
    for k, f in enumerate(fs):
        im = Image.open(f'{d}/{f}').convert('RGB'); im.thumbnail((300, 290)); W.paste(im, ((k % 4) * 300, (k // 4) * 300))
        dr.text(((k % 4) * 300 + 4, (k // 4) * 300 + 4), f[:2], fill='red')
    W.save(f'{BASE}/work/cand/{tag}.jpg', quality=85)
except Exception as e: print('sheet failed', e)

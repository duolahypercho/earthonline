"""Look-only reference photographs from Wikimedia Commons: search, then get named files into refs/ with a manifest.
python3 -I refs.py search "words"   |   python3 -I refs.py get "File:..." ..."""
import sys, json, os, re, hashlib, urllib.request, urllib.parse, datetime, time, csv

REFS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'refs')
UA = {'User-Agent': 'generic-reference-client/1.0'}

def api(**q):
    q.update(format='json', action='query', prop='imageinfo', iiprop='url|extmetadata|size', iiurlwidth=960)
    u = 'https://commons.wikimedia.org/w/api.php?' + urllib.parse.urlencode(q)
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30))

def rows(j):
    for p in j.get('query', {}).get('pages', {}).values():
        i = p['imageinfo'][0]; m = i['extmetadata']
        strip = lambda s: re.sub('<[^>]+>', '', s).strip()[:60]
        yield p['title'], strip(m.get('LicenseShortName', {}).get('value', '?')), strip(m.get('Artist', {}).get('value', '?')), i

def openverse(q):
    u = 'https://api.openverse.org/v1/images/?' + urllib.parse.urlencode(dict(q=q, page_size=20))
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30))['results']

if sys.argv[1] == 'ov':
    for r in openverse(sys.argv[2]):
        print(r['title'], '|', r['license'], r.get('license_version'), '|', r.get('creator'), '|', r['url'], '|', r.get('foreign_landing_url'))
    sys.exit()
if sys.argv[1] == 'url':      # url name title author licence page
    url, name, title, who, lic, page = sys.argv[2:8]
    d = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
    assert d[:2] == b'\xff\xd8' or d[:4] == b'\x89PNG', 'not a picture'
    man = os.path.join(REFS, 'manifest.csv'); new = not os.path.exists(man)
    open(os.path.join(REFS, name), 'wb').write(d)
    with open(man, 'a', newline='') as f:
        w = csv.writer(f)
        if new: w.writerow(['file', 'title', 'author', 'licence', 'page', 'url', 'sha256', 'date'])
        w.writerow([name, title, who, lic, page, url, hashlib.sha256(d).hexdigest(), datetime.date.today().isoformat()])
    print(name, len(d))
    sys.exit()
if sys.argv[1] == 'search':
    for t, lic, who, i in rows(api(generator='search', gsrsearch=sys.argv[2], gsrnamespace=6, gsrlimit=40)):
        if t.lower().endswith(('.jpg', '.jpeg', '.png')):
            print(t, '|', lic, '|', i['width'], i['height'])
else:
    man = os.path.join(REFS, 'manifest.csv'); new = not os.path.exists(man)
    with open(man, 'a', newline='') as f:
        w = csv.writer(f)
        if new: w.writerow(['file', 'title', 'author', 'licence', 'page', 'url', 'sha256', 'date'])
        for t, lic, who, i in rows(api(titles='|'.join(sys.argv[2:]))):
            url = i.get('thumburl') or i['url']
            d = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            name = re.sub(r'[^A-Za-z0-9]+', '_', t[5:].rsplit('.', 1)[0])[:50] + '.jpg'
            open(os.path.join(REFS, name), 'wb').write(d)
            w.writerow([name, t, who, lic, i['descriptionurl'], url, hashlib.sha256(d).hexdigest(), datetime.date.today().isoformat()])
            print(name, len(d), lic)
            time.sleep(1)

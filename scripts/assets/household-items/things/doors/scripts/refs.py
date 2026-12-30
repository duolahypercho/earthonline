"""Search Wikimedia Commons and Openverse for front-door photos; download picks and log them. python3 -I refs.py search|get"""
import json, sys, urllib.request, urllib.parse, re, time, os, csv, html
UA = {'User-Agent': 'research-client/1.0 (reference lookup)'}
REFS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'refs')


def get(u):
    return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=40).read()


def commons(q=None, titles=None):
    p = dict(action='query', format='json', prop='imageinfo', iiprop='url|extmetadata|size', iiurlwidth='1280')
    if titles:
        p['titles'] = '|'.join(titles)
    else:
        p.update(generator='search', gsrsearch=q, gsrnamespace='6', gsrlimit='30')
    j = json.loads(get('https://commons.wikimedia.org/w/api.php?' + urllib.parse.urlencode(p)))
    out = []
    for pg in j.get('query', {}).get('pages', {}).values():
        ii = pg.get('imageinfo', [{}])[0]
        m = ii.get('extmetadata', {})
        g = lambda k: re.sub('<[^>]+>', '', html.unescape(m.get(k, {}).get('value', ''))).strip()
        out.append(dict(title=pg['title'], url=ii.get('thumburl') or ii.get('url'), page=ii.get('descriptionurl'), author=g('Artist'),
                        licence=g('LicenseShortName'), date=g('DateTimeOriginal')[:20], w=ii.get('width'), h=ii.get('height')))
    return out


def openverse(q):
    j = json.loads(get('https://api.openverse.org/v1/images/?' + urllib.parse.urlencode(dict(q=q, license='cc0,pdm,by,by-sa', page_size=20))))
    return [dict(title=r.get('title'), url=r['url'], page=r.get('foreign_landing_url'), author=r.get('creator'),
                 licence=f"CC {r['license'].upper()} {r.get('license_version') or ''}", date='', w=r.get('width'), h=r.get('height')) for r in j['results']]


if __name__ == '__main__':
    found = []
    for q in sys.argv[1:]:
        for name, fn in (('c', commons), ('o', openverse)):
            try:
                for r in fn(q):
                    found.append(r)
                    print(len(found) - 1, name, (r['title'] or '')[:70], '|', r['licence'], '|', r['w'], r['h'])
            except Exception as e:
                print(name, q, 'ERR', e)
            time.sleep(0.5)
    json.dump(found, open(os.path.join(REFS, 'found.json'), 'w'), indent=0)

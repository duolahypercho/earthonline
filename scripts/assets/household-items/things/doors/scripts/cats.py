import json, sys, urllib.request, urllib.parse, time, os
UA = {'User-Agent': 'research-client/1.0 (reference lookup)'}
for c in sys.argv[1:]:
    p = dict(action='query', format='json', list='categorymembers', cmtitle='Category:' + c, cmlimit='80', cmtype='file|subcat')
    try:
        j = json.loads(urllib.request.urlopen(urllib.request.Request('https://commons.wikimedia.org/w/api.php?' + urllib.parse.urlencode(p), headers=UA), timeout=30).read())
        names = [m['title'] for m in j.get('query', {}).get('categorymembers', [])]
        print('==', c, len(names), j.get('error', {}).get('code', ''))
        for n in names[:80]:
            print('  ', n[:110])
    except Exception as e:
        print('==', c, e)
    time.sleep(1.5)

"""python3 -I get_refs.py "File:..." ... : openly licensed comparison photographs from Wikimedia Commons -> refs/, logged in refs/photos.json"""
import hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refs import commons, get, REFS

log = os.path.join(REFS, 'photos.json')
meta = json.load(open(log)) if os.path.exists(log) else []
want = [t for t in sys.argv[1:] if t not in {m['title'] for m in meta}]
for r in commons(titles=want):
    time.sleep(4)
    f = 'ref%02d.jpg' % len(meta)
    try:
        b = get(r['url'])
    except Exception as e:
        print('ERR', r['title'], e); continue
    open(os.path.join(REFS, f), 'wb').write(b)
    meta.append(dict(file=f, title=r['title'], page=r['page'], author=r['author'], licence=r['licence'], url=r['url'], sha256=hashlib.sha256(b).hexdigest()))
    json.dump(meta, open(log, 'w'), indent=1)
    print(f, r['licence'], r['title'][:80])

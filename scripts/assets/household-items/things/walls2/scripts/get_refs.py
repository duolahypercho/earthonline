"""The comparison photographs (looked at only, nothing of them ships), copied from the previews and logged."""
import json, os, hashlib, shutil
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PICK = dict(wall=('ref_wall', 12), jacket=('ref_jacket', 0), jacket_back=('ref_jacket', 5), lamp=('ref_lamp4', 14))
log = {}
for key, (tag, i) in PICK.items():
    r = json.load(open(f'{BASE}/work/cand/{tag}/rows.json'))[i]
    dst = f'{BASE}/refs/{key}.jpg'; shutil.copy(f'{BASE}/work/cand/{tag}/{i:02d}.jpg', dst)
    log[key] = dict(file=f'walls2/refs/{key}.jpg', title=r['title'], author=r['author'], page=r['page'], licence=r['lic'], use='comparison only, not shipped',
                    sha256=hashlib.sha256(open(dst, 'rb').read()).hexdigest())
    print(key, r['title'], r['lic'])
json.dump(log, open(f'{BASE}/refs/photos.json', 'w'), indent=1)

"""python3 -I post.py : the provenance also names the two other scripts the paint comes from, and the sources of the sizes."""
import glob, hashlib, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
for f in glob.glob(os.path.join(os.path.dirname(HERE), 'out', '*', '*.provenance.json')):
    p = json.load(open(f))
    for s in ('paint.py', 'doors.py'):
        p['generator']['scripts'][s] = hashlib.sha256(open(os.path.join(HERE, s), 'rb').read()).hexdigest()
    p['sizeSources'] = ['Bilt-Well catalogue 1937 p.87', 'Curtis catalogue No.505 p.188', 'USDA Agriculture Handbook 73 p.139',
                        'as given in the task brief; the pages were not re-read by this maker. Strike plate 57 x 25 mm: no source found, chosen.']
    json.dump(p, open(f, 'w'), indent=1)

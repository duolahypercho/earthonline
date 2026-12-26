"""python3 record.py <item> ...: writes out/<item>/thin.json, what install.py reads: the file the thin one was made from,
its hash and triangles, and the measured limits. Refuses an item whose check failed or whose pictures show a changed shade."""
import json, math, os, sys

THIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATCH = 8  # of 255: the most a mean over 12 x 12 pixels may differ in the pictures at 0.5 and 1.5 m (patch.py)
for item in sys.argv[1:]:
    work = os.path.join(THIN, 'work', item)
    r = json.load(open(os.path.join(work, 'check.json')))
    patch = json.load(open(os.path.join(work, 'patch.json')))
    assert r['passes'], f'{item}: the check failed'
    assert patch and max(patch.values()) <= PATCH, f'{item}: a changed shade, {patch}'
    far = max(p['p999'] for p in r['prims'])
    most = max(p['max'] for p in r['prims'])
    up = lambda v: math.ceil(v * 100) / 100
    t = r['total']
    record = {item: dict(
        fromSha256=r['source_sha256'], sha256=r['sha256'], bytes=r['bytes'], triangles=t['after'],
        p999Mm=round(far, 3), maxMm=round(most, 3), largestPatchOf255=max(patch.values()),
        change=f"triangles {t['before']} to {t['after']} by an error-bounded edge collapse: 99.9% of the surface within {up(far):.2f} mm, "
               f"all within {up(most):.2f} mm, both ways; nodes, materials and pictures unchanged (things/thin/THIN.md)")}
    with open(os.path.join(THIN, 'out', item, 'thin.json'), 'w') as f:
        json.dump(record, f, indent=1)
    print(item, record[item])

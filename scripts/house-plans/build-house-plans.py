"""Build public/data/sf/house-plans.json from the drafted floor plans.

usage: python3 scripts/house-plans/build-house-plans.py <drafted plans.json> [--door-min 0.91]

The drafted plans (see BRIEF.md) are checked by validate.py, made walkable by walkable.py
(swinging doors at least --door-min wide where the wall allows), cut to the fields the game
reads, and written one template a line. Prints the input and output SHA-256 for the NOTICE.
"""
import hashlib, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, 'public/data/sf/house-plans.json')
KEEP = ['id', 'name', 'archetype', 'era', 'storeys', 'front_width_m', 'depth_m', 'exterior_wall_m', 'partition_m',
        'selection_weight', 'fits', 'walkable']
KEEP_LEVEL = ['height_m', 'rooms', 'doors', 'stairs', 'windows', 'skylights', 'bays']

def main():
    src = sys.argv[1]
    extra = sys.argv[2:]
    subprocess.run([sys.executable, os.path.join(HERE, 'validate.py'), src], check=True)
    with tempfile.TemporaryDirectory() as tmp:
        walk = os.path.join(tmp, 'walkable.json')
        subprocess.run([sys.executable, os.path.join(HERE, 'walkable.py'), src, walk, *extra], check=True, stdout=subprocess.DEVNULL)
        plans = json.load(open(walk))
    out = []
    for p in plans:
        q = {k: p[k] for k in KEEP if k in p}
        q['levels'] = [{k: lv[k] for k in KEEP_LEVEL if k in lv} for lv in p['levels']]
        q['finishes'] = p.get('finishes', [])
        out.append(q)
    body = '[\n' + ',\n'.join(json.dumps(q, separators=(',', ':'), ensure_ascii=False) for q in out) + '\n]\n'
    with open(OUT, 'w') as f:
        f.write(body)
    print('input  SHA-256', hashlib.sha256(open(src, 'rb').read()).hexdigest())
    print('output SHA-256', hashlib.sha256(body.encode()).hexdigest(), OUT)

if __name__ == '__main__':
    main()

"""Copy checked items into a repo (or any folder) in the layout the game reads.
python3 install.py REPO [item ...]
  REPO/public/assets/items/<item>/{<item>.glb, <item>__<node>.glb, <item>.provenance.json, collision.json, parts.json}
Refuses an item whose check failed, or whose files changed since it was checked. Detail levels are not copied: the
game's item loader reads none. Plain Python, no Blender."""
import glob, hashlib, json, os, shutil, struct, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()

def pictures(glb):
    """{material name: hashes of the pictures it uses}"""
    b = open(glb, 'rb').read(); n = struct.unpack_from('<I', b, 12)[0]; g = json.loads(b[20:20 + n])
    def one(t):
        if t is None:
            return None
        v = g['bufferViews'][g['images'][g['textures'][t['index']]['source']]['bufferView']]
        at = 20 + n + 8 + v.get('byteOffset', 0)
        return hashlib.sha256(b[at:at + v['byteLength']]).hexdigest()
    out = {}
    for m in g.get('materials', []):
        q = m.get('pbrMetallicRoughness', {})
        out[m['name']] = tuple(one(t) for t in (q.get('baseColorTexture'), m.get('normalTexture'), q.get('metallicRoughnessTexture')))
    return out

def clashes(names):
    """The loader shares materials by name among the files of ONE item (the engine's own key holds the item's name, so two
    items may use the same name). There, one name must mean one set of pictures."""
    bad = []
    for item in names:
        seen = {}
        for f in sorted(glob.glob(os.path.join(config.OUT, item, '*.glb'))):
            if '_lod' not in os.path.basename(f):
                for m, k in pictures(f).items():
                    if seen.setdefault(m, k) != k:
                        bad.append(f'{item}: {m} in {os.path.basename(f)}')
    return bad

def install(repo, name):
    d = os.path.join(config.OUT, name)
    check = json.load(open(os.path.join(d, 'check.json')))
    if check['fails']:
        return 'check failed: ' + check['fails'][0]
    prov = json.load(open(os.path.join(d, name + '.provenance.json')))
    keys = [k for k in prov['assets'] if k == name or k.startswith(name + '__')]
    for k in keys:
        if sha(os.path.join(d, k + '.glb')) != prov['assets'][k]['sha256']:
            return f'{k}.glb differs from its provenance; rebuild and check again'
    rel = f'public/assets/items/{name}'
    dst = os.path.join(repo, rel)
    os.makedirs(dst, exist_ok=True)
    assets = {}
    for k in keys:
        shutil.copyfile(os.path.join(d, k + '.glb'), os.path.join(dst, k + '.glb'))
        assets[k] = dict(prov['assets'][k], path=f'{rel}/{k}.glb')
    out = dict(prov, assets=assets)
    out['original'] = dict(author=prov['author'], link=prov['page'], licence=prov['licence'], files=prov['sourceFiles'])
    json.dump(out, open(os.path.join(dst, name + '.provenance.json'), 'w'), indent=1)
    for f in ('collision.json', 'parts.json'):
        if os.path.exists(os.path.join(d, f)):
            shutil.copyfile(os.path.join(d, f), os.path.join(dst, f))
    return None

def verify(repo, name):
    """what the loader will find: every entry's file present with that hash and length, boxes and nodes sound."""
    base = os.path.join(repo, 'public/assets/items', name)
    prov = json.load(open(os.path.join(base, name + '.provenance.json')))
    assert name in prov['assets'], 'no whole model'
    orig = prov['original']
    assert orig['author'] and orig['link'] and orig['licence'] and all(f.get('sha256') for f in orig['files']), 'provenance'
    for k, e in prov['assets'].items():
        p = os.path.join(repo, e['path'])
        assert os.path.getsize(p) == e['bytes'] and sha(p) == e['sha256'], k
    boxes = json.load(open(os.path.join(base, 'collision.json')))['boxes']
    assert boxes and all(a <= b for box in boxes for a, b in zip(box['min'], box['max'])), 'boxes'
    if os.path.exists(os.path.join(base, 'parts.json')):
        nodes = {p['node'] for p in json.load(open(os.path.join(base, 'parts.json')))['parts']}
        assert {k.split('__', 1)[1] for k in prov['assets'] if '__' in k} == nodes | {'body'}, 'part names'

if __name__ == '__main__':
    repo = os.path.abspath(sys.argv[1])
    done, refused = 0, []
    names = sys.argv[2:] or list(config.ITEMS)
    bad = clashes(names)
    if bad:
        print('\n'.join(bad))
        sys.exit(f'{len(bad)} material names mean different pictures inside one item; nothing copied')
    for name in names:
        why = install(repo, name)
        if why:
            refused.append((name, why))
        else:
            verify(repo, name); done += 1
    print(f'{done} items copied and verified; {len(refused)} refused')
    for n, why in refused:
        print(' ', n, '-', why)

"""Install checked items into the folder the game reads them from, outside Git, or fetch them.
<Blender's python> -I install.py REPO [--store DIR] [item ...]
python3 install.py --fetch [REPO]     copies the listed files from the asset store (EO_ASSET_REMOTE, else
                                      ~/Code/earth/earth-assets) into the folder and checks every hash; plain Python,
                                      no made sets needed

The GLBs go to EO_HOUSEHOLD_ITEMS_ROOT, else REPO/external/household-items, outside Git:
  <item>/{<item>.glb | <item>__<node>.glb | <item>_lod<n>.glb}
The small text files are tracked in REPO/public/assets/items/<item>/: <item>.provenance.json (its paths are
external/household-items/<item>/<file>, as everywhere in the repository; the loader puts EO_HOUSEHOLD_ITEMS_ROOT in
place of the first two), collision.json, parts.json. The list's paths are <item>/<file>.
With no item named: every item REPO's house plans place and its fitting rules name, from all four made sets (items,
hard, soft, front), and the tracked list native/assets/household-items.json is written. Only what a loader reads is
installed: the whole model where no part moves it, the split files where one does, a detail level a fitting rule draws.

What an installed file differs in from the made one (the made files stay as they are):
 - a part file's material that the body (else the first file by name) holds with byte-equal pictures is left without
   them: the loader draws it with the holder's material of that name;
 - a 4096 atlas with a median of 1200 texels/m or more is halved: box filter, albedo in linear light, normals
   renormalised, JPEG quality 95, PNG stays PNG;
 - a generated item's files carry the AI label in asset.extras.
 - an item with a record in things/thin/out/<item>/thin.json gets the file with fewer triangles that was made from
   the one the steps above give (things/thin/THIN.md); its nodes, materials and pictures are the same bytes.
Else vertex data is byte-equal. The provenance keeps the made file's hash as sourceSha256.

Several builds of the game read the one folder, each by the hashes its own tree lists. So a file that changed is written
beside the old one as <file>-<first 8 of its sha256>.glb, and nothing is taken out of the folder.

--store DIR also copies each listed file to DIR/sha256/<sha256> (Docs/ASSET-STORE.md), for check_installed.py --fetch.
Refuses an item whose check failed, or whose files changed since it was checked. Halving needs numpy and OpenImageIO
(Blender ships a python that has both) and waits while the file ITEMS_QUIET (else <root>/../engine10/quiet) exists."""
import hashlib, json, math, os, shutil, struct, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

SETS = ('items', 'hard', 'soft', 'front', 'floor', 'floor2', 'things/living', 'things/kitchen', 'things/soft',
        'things/rooms', 'things/ledge')
# items made again: found here, one takes the place of the item of its name in SETS
REMADE = ('front2', 'things/rack', 'things/cloth2', 'things/dining2', 'things/plants2', 'things/cloth3', 'things/walls2', 'things/doors',
          'things/frames', 'front3', 'front4', 'front5')
THIN = 'things/thin/out'
MANIFEST = 'native/assets/household-items.json'
QUIET = os.environ.get('ITEMS_QUIET') or os.path.join(config.ROOT, '..', 'engine10', 'quiet')
HALVE_SIDE = 4096
HALVE_FROM = 1200.0  # median texels/m: half of it is the floor of 600
SLOTS = ('albedo', 'normal', 'mr', 'occlusion', 'emissive')
WAIT = object()  # to be halved, but the machine is being timed
FILTER = {'albedo': 'srgb', 'emissive': 'srgb', 'normal': 'normal', 'mr': 'plain', 'occlusion': 'plain'}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def read(path):
    with open(path, 'rb') as f:
        return f.read()

def made(name):
    """the folder a made item lies in: under the working root, in a set of REMADE, else in one of SETS."""
    for sets in (REMADE, SETS):
        found = [d for d in (os.path.join(config.ROOT, s, 'out', name) for s in sets) if os.path.isdir(d)]
        if len(found) == 1:
            return found[0]
        if found:
            sys.exit(f'{name}: made in {len(found)} sets, need exactly one')
    sys.exit(f'{name}: made in no set')

def library(repo):
    """check_installed: what the loaders read, the folder, and the size of a picture."""
    sys.path.insert(0, os.path.join(repo, 'scripts/assets/household-items'))
    import check_installed
    return check_installed

def slot_refs(material):
    q = material.get('pbrMetallicRoughness', {})
    return ((q, 'baseColorTexture'), (material, 'normalTexture'), (q, 'metallicRoughnessTexture'),
            (material, 'occlusionTexture'), (material, 'emissiveTexture'))

def pictures(glb):
    """{material name: the hashes of its pictures by slot}"""
    hashes = [sha(d) for d in glb.images()]
    out = {}
    for m in glb.doc.get('materials', []):
        got = tuple(None if t not in o else hashes[glb.doc['textures'][o[t]['index']]['source']] for o, t in slot_refs(m))
        if out.setdefault(m.get('name', ''), got) != got:
            sys.exit(f"material {m.get('name')} twice in one file with other pictures")
    return out

def to_share(name, glbs):
    """{key: material names to strip there}: of the files of one item the house loader reads together, one holds each
    name's pictures (the body, else the first by name). Stops if the pictures under a name differ."""
    order = sorted(glbs, key=lambda k: (k != name + '__body', k))
    held, strip = {}, {}
    for key in order:
        for material, got in pictures(glbs[key]).items():
            if material not in held:
                held[material] = (key, got)
                continue
            holder, first = held[material]
            if got != first:
                sys.exit(f'{name}: material {material} has other pictures in {key}.glb than in {holder}.glb')
            if any(got) and '__' in key:
                strip.setdefault(key, set()).add(material)
    return strip

def densities(c, glbs):
    """{picture hash: area-weighted median texels per metre over every triangle that draws it, at 4096}"""
    found = {}
    for glb in glbs.values():
        hashes = [sha(d) for d in glb.images()]
        uses = []
        for m in glb.doc.get('materials', []):
            uses.append({hashes[glb.doc['textures'][o[t]['index']]['source']] for o, t in slot_refs(m) if t in o})
        for world, _, mesh in glb.meshes():
            for p in mesh['primitives']:
                if 'material' not in p or not uses[p['material']] or 'TEXCOORD_0' not in p['attributes']:
                    continue
                pos = [tuple(sum(world[a][k] * v[k] for k in range(3)) for a in range(3))
                       for v in glb.accessor(p['attributes']['POSITION'])]
                uv = glb.accessor(p['attributes']['TEXCOORD_0'])
                index = [i[0] for i in glb.accessor(p['indices'])] if 'indices' in p else list(range(len(pos)))
                for t in range(0, len(index), 3):
                    a, b, d = index[t:t + 3]
                    u = [pos[b][i] - pos[a][i] for i in range(3)]
                    v = [pos[d][i] - pos[a][i] for i in range(3)]
                    area = 0.5 * math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
                    st = 0.5 * abs((uv[b][0] - uv[a][0]) * (uv[d][1] - uv[a][1]) - (uv[b][1] - uv[a][1]) * (uv[d][0] - uv[a][0]))
                    if area > 1e-10 and st > 0:
                        for h in uses[p['material']]:
                            found.setdefault(h, []).append((math.sqrt(st / area) * HALVE_SIDE, area))
    out = {}
    for h, values in found.items():
        values.sort()
        half, run = sum(w for _, w in values) / 2, 0.0
        for d, w in values:
            run += w
            if run >= half:
                out[h] = d
                break
    return out

def halve(data, kind):
    """the picture at half its side, in the format it came in."""
    import numpy as np
    import OpenImageIO as oiio
    png = data[:4] == b'\x89PNG'
    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, 'in' + ('.png' if png else '.jpg'))
        target = os.path.join(tmp, 'out' + ('.png' if png else '.jpg'))
        with open(source, 'wb') as f:
            f.write(data)
        cfg = oiio.ImageSpec()
        cfg.attribute('oiio:UnassociatedAlpha', 1)
        inp = oiio.ImageInput.open(source, cfg)
        spec = inp.spec()
        a = np.asarray(inp.read_image('uint8'), np.float32) / 255.0
        inp.close()
        a = a.reshape(spec.height, spec.width, -1)
        h, w, n = a.shape
        colour = min(n, 3)
        if kind == 'srgb':
            c = a[..., :colour]
            a[..., :colour] = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        elif kind == 'normal':
            a[..., :3] = a[..., :3] * 2.0 - 1.0
        a = a.reshape(h // 2, 2, w // 2, 2, n).mean(axis=(1, 3))
        if kind == 'srgb':
            c = a[..., :colour]
            a[..., :colour] = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0) ** (1 / 2.4) - 0.055)
        elif kind == 'normal':
            v = a[..., :3]
            a[..., :3] = v / np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-8) * 0.5 + 0.5
        out = oiio.ImageSpec(w // 2, h // 2, n, 'uint8')
        out.attribute('oiio:UnassociatedAlpha', 1)
        if not png:
            out.attribute('Compression', 'jpeg:95')
            out.attribute('jpeg:subsampling', '4:4:4')
        writer = oiio.ImageOutput.create(target)
        if not writer.open(target, out) or not writer.write_image((np.clip(a, 0, 1) * 255.0 + 0.5).astype(np.uint8)):
            sys.exit('could not write a halved picture: ' + writer.geterror())
        writer.close()
        return read(target)

def write_glb(glb, strip, small, label):
    """the file with the named materials' pictures gone, `small` {picture hash: bytes} in place and the AI label."""
    doc = json.loads(json.dumps(glb.doc))
    for m in doc.get('materials', []):
        if any('Texture' in json.dumps(e) for e in m.get('extensions', {}).values()):
            sys.exit('a material extension holds a texture; the installer does not remap those')
        if m.get('name', '') in strip:
            for owner, key in slot_refs(m):
                owner.pop(key, None)
    refs = [o[k] for m in doc.get('materials', []) for o, k in slot_refs(m) if k in o]
    textures = sorted({r['index'] for r in refs})
    images = sorted({doc['textures'][t]['source'] for t in textures})
    for r in refs:
        r['index'] = textures.index(r['index'])
    kept_images = [doc['images'][i] for i in images]
    gone = {i['bufferView'] for i in doc.get('images', [])} - {i['bufferView'] for i in kept_images}
    new_textures = [dict(doc['textures'][t], source=images.index(doc['textures'][t]['source'])) for t in textures]
    for key, value in (('textures', new_textures), ('images', kept_images)):
        if value:
            doc[key] = value
        else:
            doc.pop(key, None)
    if not new_textures:
        doc.pop('samplers', None)
    payload = [glb.view(i) for i in range(len(glb.doc['bufferViews']))]
    for image in kept_images:
        data = payload[image['bufferView']]
        payload[image['bufferView']] = small.get(sha(data), data)
    order = [i for i in range(len(payload)) if i not in gone]
    blob, views = bytearray(), []
    for i in order:
        blob += b'\0' * (-len(blob) % 4)
        views.append(dict(doc['bufferViews'][i], byteOffset=len(blob), byteLength=len(payload[i])))
        blob += payload[i]
    blob += b'\0' * (-len(blob) % 4)
    for a in doc.get('accessors', []):
        a['bufferView'] = order.index(a['bufferView'])
    for image in kept_images:
        image['bufferView'] = order.index(image['bufferView'])
    doc['bufferViews'] = views
    doc['buffers'] = [dict(byteLength=len(blob))]
    if label:
        asset = doc['asset']
        asset['generator'] = 'Tripo (AI-generated shape); ' + asset.get('generator', '')
        asset['extras'] = dict(asset.get('extras', {}), aiGenerated=True, aiGenerator='Tripo')
    text = json.dumps(doc, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    head = struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(text) + 8 + len(blob))
    return head + struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(blob), b'BIN\0') + bytes(blob)

def thinned(c, name, key, data):
    """(the file with fewer triangles made from `data`, its record), or (data, None) where none was made."""
    folder = os.path.join(config.ROOT, THIN, name)
    path = os.path.join(folder, 'thin.json')
    record = json.load(open(path)).get(key) if os.path.exists(path) else None
    if record is None:
        return data, None
    thin = read(os.path.join(folder, key + '.glb'))
    if sha(data) != record['fromSha256'] or sha(thin) != record['sha256']:
        sys.exit(f'{key}: the thin file was made from another file, or changed since; thin it again')
    a, b = c.Glb(data), c.Glb(thin)
    if any(a.doc.get(k) != b.doc.get(k) for k in ('nodes', 'materials', 'textures', 'samplers')) or a.images() != b.images():
        sys.exit(f'{key}: the thin file differs in more than its triangles')
    return thin, record

def file_name(repo, folder, name, key, data):
    """the plain name for a file's first version; its hash is added when the tree lists, or the folder holds, another one."""
    path = os.path.join(repo, MANIFEST)
    listed = {f['path']: f['sha256'] for f in json.load(open(path))['files']} if os.path.exists(path) else {}
    plain, dated = f'{key}.glb', f'{key}-{sha(data)[:8]}.glb'
    if listed.get(f'{name}/{dated}') == sha(data):
        return dated
    there = os.path.join(folder, plain)
    others = [listed[p] for p in (f'{name}/{plain}',) if p in listed] + ([sha(read(there))] if os.path.exists(there) else [])
    return plain if all(h == sha(data) for h in others) else dated

def check_fails(check, copied):
    """the items and soft sets record their fails; hard and front record measurements only, judged here by
    hard/scripts/verify.py's rules, over the files that are copied."""
    if 'fails' in check:
        return check['fails']
    fails = []
    for fn, r in check['files'].items():
        if fn[:-len('.glb')] not in copied:
            continue
        fails += [f'{fn}: {k}={r[k]}' for k in ('bad_normals', 'zero_area', 'inside_out_closed_shells') if r[k]]
        if r['normals_against_face_pct'] > 0.5:
            fails.append(f'{fn}: normals against their face {r["normals_against_face_pct"]}%')
        fails += [f'{fn}: uv {m}' for m, u in r['uv'].items() if u['overlap_pct'] > 0.1 or u['zero_uv_area_tris']]
    return fails

def install(c, repo, root, name, use, halvings):
    """writes the item's folder; why not, or None."""
    d = made(name)
    check = json.load(open(os.path.join(d, 'check.json')))
    prov = json.load(open(os.path.join(d, name + '.provenance.json')))
    lods = [f'{name}_lod{n}' for n in sorted(use['lods'])]
    missing = [k for k in lods if k not in prov['assets']]
    if missing:
        return f'a fitting rule draws {missing[0]}, which was not made'
    split = sorted(k for k in prov['assets'] if k.startswith(name + '__')) if use['split'] else []
    keys = ([name] if use['whole'] else []) + split + lods
    if use['split'] and not split:
        return 'a plan moves it, but it was made in one piece'
    fails = check_fails(check, set(keys))
    if fails:
        return 'check failed: ' + fails[0]
    source = {k: read(os.path.join(d, k + '.glb')) for k in keys}
    for k, data in source.items():
        if sha(data) != prov['assets'][k]['sha256']:
            return f'{k}.glb differs from its provenance; rebuild and check again'
    glbs = {k: c.Glb(data) for k, data in source.items()}
    strip = to_share(name, {k: g for k, g in glbs.items() if k not in lods})

    # the 4096 pictures dense enough to halve, and how each is filtered
    density = densities(c, glbs)
    due = {}
    for glb in glbs.values():
        images = glb.images()
        for m in glb.doc.get('materials', []):
            for slot, (owner, t) in zip(SLOTS, slot_refs(m)):
                if t not in owner:
                    continue
                data = images[glb.doc['textures'][owner[t]['index']]['source']]
                h = sha(data)
                if max(c.image_size(data)) == HALVE_SIDE and density.get(h, 0) >= HALVE_FROM:
                    if h in due and due[h][0] != FILTER[slot]:
                        return f'one picture is used as {due[h][0]} and as {FILTER[slot]} data'
                    due.setdefault(h, (FILTER[slot], data, m.get('name', '')))
    if due:
        if os.path.exists(QUIET):
            return WAIT
        halvings.append((name, sorted({v[2] for v in due.values()}), min(density[h] for h in due), len(due)))
    small = {h: halve(data, kind) for h, (kind, data, _) in due.items()}

    dst = os.path.join(root, name)
    text = os.path.join(repo, c.TEXT_DIR, name)
    os.makedirs(dst, exist_ok=True)
    os.makedirs(text, exist_ok=True)
    assets, changes = {}, []
    label = bool(prov.get('aiGenerated'))
    for k in keys:
        glb = glbs[k]
        stripped = strip.get(k, set())
        touched = stripped or label or any(sha(data) in small for data in glb.images())
        data = write_glb(glb, stripped, small, label) if touched else source[k]
        out = c.Glb(data)
        before, after = glb.doc.get('accessors', []), out.doc.get('accessors', [])
        if len(before) != len(after) or any(glb.view(a['bufferView']) != out.view(b['bufferView']) for a, b in zip(before, after)):
            sys.exit(f'{k}: vertex data changed')
        thick = len(data)
        data, thin = thinned(c, name, k, data)
        file = file_name(repo, dst, name, k, data)
        with open(os.path.join(dst, file + '.partial'), 'wb') as f:
            f.write(data)
        os.replace(os.path.join(dst, file + '.partial'), os.path.join(dst, file))
        entry = dict(prov['assets'][k], path=f'{c.ROOT_REL}/{name}/{file}', sha256=sha(data), bytes=len(data),
                     sourceSha256=prov['assets'][k]['sha256'], sourceBytes=prov['assets'][k]['bytes'])
        if stripped:
            entry['sharedPictures'] = sorted(stripped)
        if thin:
            entry['thinnedFrom'] = dict(sha256=thin['fromSha256'], bytes=thick, triangles=entry['triangles'])
            entry['triangles'] = thin['triangles']
            changes.append(f'{k}: {thin["change"]}')
        assets[k] = entry
    out = dict(prov, assets=assets)
    if changes:
        out['changes'] = prov['changes'] + changes
    out['original'] = dict(author=prov['author'], link=prov['page'], licence=prov['licence'], files=prov['sourceFiles'])
    if due:
        out['halvedPictures'] = [dict(sourceSha256=h, sha256=sha(small[h]), medianTexelsPerMetreBefore=round(density[h]))
                                 for h in sorted(due)]
    with open(os.path.join(text, name + '.provenance.json'), 'w') as f:
        json.dump(out, f, indent=1)
    extra = [f for f in ('collision.json', 'parts.json') if os.path.exists(os.path.join(d, f))]
    for f in extra:
        shutil.copyfile(os.path.join(d, f), os.path.join(text, f))
    return None

def verify(c, repo, root, name):
    """what the loader will find: every entry's file present with that hash and length, boxes and nodes sound."""
    base = os.path.join(repo, c.TEXT_DIR, name)
    prov = json.load(open(os.path.join(base, name + '.provenance.json')))
    orig = prov['original']
    assert orig['author'] and orig['link'] and orig['licence'] and all(f.get('sha256') for f in orig['files']), 'provenance'
    for k, e in prov['assets'].items():
        assert e['path'] in c.paths(name, k, e['sha256']), k
        data = read(os.path.join(root, e['path'][len(c.ROOT_REL) + 1:]))
        assert len(data) == e['bytes'] and sha(data) == e['sha256'], k
    # an empty list is read too
    boxes = json.load(open(os.path.join(base, 'collision.json')))['boxes']
    assert all(a <= b for box in boxes for a, b in zip(box['min'], box['max'])), 'boxes'
    if os.path.exists(os.path.join(base, 'parts.json')) and any('__' in k for k in prov['assets']):
        # items/ writes one `node` a part; hard/ and front/ write `nodes`
        nodes = {n for p in json.load(open(os.path.join(base, 'parts.json')))['parts'] for n in p.get('nodes', [p.get('node')])}
        assert {k.split('__', 1)[1] for k in prov['assets'] if '__' in k} >= nodes | {'body'}, 'part names'

def manifest(c, repo, root, names):
    files = []
    for name in names:
        prov = json.load(open(os.path.join(repo, c.TEXT_DIR, name, name + '.provenance.json')))
        o = prov['original']
        files += [dict(path=e['path'][len(c.ROOT_REL) + 1:], bytes=e['bytes'], sha256=e['sha256'], licence=o['licence'], author=o['author'],
                       page=o['link']) for _, e in sorted(prov['assets'].items())]
    with open(os.path.join(repo, MANIFEST), 'w') as f:
        f.write('{\n "version": 1,\n "files": [\n' + ',\n'.join('  ' + json.dumps(x) for x in files) + '\n ]\n}\n')
    return files

def main(args):
    if '--fetch' in args:
        args.remove('--fetch')
        # from the repository's copy of this script, five folders up is the repository
        here = os.path.abspath(__file__)
        for _ in range(6):
            here = os.path.dirname(here)
        repo = os.path.abspath(args[0]) if args else here
        if not os.path.isfile(os.path.join(repo, MANIFEST)):
            sys.exit(f'{repo} has no {MANIFEST}; name the repository')
        return library(repo).fetch(repo)
    store = None
    if '--store' in args:
        i = args.index('--store')
        store = os.path.expanduser(args[i + 1])
        del args[i:i + 2]
    repo = os.path.abspath(args[0])
    c = library(repo)
    root = c.items_root(repo)
    uses = c.needed(repo)
    names = args[1:] or sorted(uses)
    done, refused, halvings = 0, [], []
    pending = list(names)
    while pending:
        waiting = []
        for name in pending:
            why = install(c, repo, root, name, uses.get(name, {'whole': True, 'split': False, 'lods': set()}), halvings)
            if why is WAIT:
                waiting.append(name)
            elif why:
                refused.append((name, why))
            else:
                verify(c, repo, root, name)
                done += 1
        pending = waiting
        if pending:
            print(f'{done} installed; {len(pending)} wait to be halved while {QUIET} exists', flush=True)
            while os.path.exists(QUIET):
                time.sleep(20)
    print(f'{done} items installed into {root} and verified; {len(refused)} refused')
    for n, why in refused:
        print(' ', n, '-', why)
    for name, materials, density, pics in halvings:
        print(f'  halved {name}: {pics} pictures, lowest median {density:.0f} texels/m before ({", ".join(materials)})')
    if refused:
        return 1
    if not args[1:]:
        files = manifest(c, repo, root, names)
        print(f'{MANIFEST}: {len(files)} files, {sum(f["bytes"] for f in files) / 1e6:.0f} MB')
        if store:
            os.makedirs(os.path.join(store, 'sha256'), exist_ok=True)
            new = 0
            for f in files:
                to = os.path.join(store, 'sha256', f['sha256'])
                if not os.path.exists(to):
                    shutil.copyfile(os.path.join(root, f['path']), to + '.partial')
                    os.replace(to + '.partial', to)
                    new += 1
            print(f'store {store}: {new} blobs added, {len(files) - new} already there')
    return 0

if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python3
"""Check the installed item library against what the game will ask of it, or fetch it.

usage: python3 check_installed.py [REPO]
       python3 check_installed.py --fetch [REPO]     (the store: EO_ASSET_REMOTE, else ~/Code/earth/earth-assets)

The GLBs are not in Git: they lie in EO_HOUSEHOLD_ITEMS_ROOT, else external/household-items/, pinned by
native/assets/household-items.json; their provenance and collision files are tracked in public/assets/items/. --fetch copies the listed files from <store>/sha256/<sha256> (a local folder or
an rclone remote; Docs/ASSET-STORE.md), checking bytes and SHA-256.

Reads public/data/sf/house-plans.json and native/eo-kit/data/fittings.json and fails, naming the item and the
reason, when: a file the loaders read is missing or nothing reads it; a length or hash differs from the
provenance or the tracked list; a picture shared between the files of an item has no holder; a 4096 picture was due
to be halved; a moving part of a plan has no file; a lamp of a plan or a light of a rule has no sound position;
a GLB holds something the loader refuses or ignores; or a model's size differs from SIZES or BOUNDS in
scripts/house-plans/walk_in_home.py by more than 5 mm. Plain Python.

The loaders checked: native/eo-app/src/house_items.rs, native/eo-assets/src/park_models.rs,
native/eo-assets/src/jpeg.rs.
"""
import ast
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys

PLANS = 'public/data/sf/house-plans.json'
RULES = 'native/eo-kit/data/fittings.json'
MAKER = 'scripts/house-plans/walk_in_home.py'
ROOT_ENV = 'EO_HOUSEHOLD_ITEMS_ROOT'
ROOT_REL = 'external/household-items'
MANIFEST = 'native/assets/household-items.json'
TEXT_DIR = 'public/assets/items'  # the tracked text files of each item
TOL_M = 0.005
LAMP_SLACK_M = 0.05
MAX_SIDE = 4096  # the full-size texture arrays are 4096 a side
UV_MAX = 65504.0  # UV0 is packed to half floats
# what the gltf crate build of eo-assets reads; another required extension is refused, another used one ignored
EXT_READ = {'KHR_materials_emissive_strength'}
EXT_CHANGES_LOOK = {'KHR_texture_transform', 'KHR_draco_mesh_compression', 'EXT_meshopt_compression',
                    'KHR_mesh_quantization', 'KHR_texture_basisu', 'EXT_texture_webp'}
LICENCES = re.compile(r'CC0|CC[- ]BY(?![- ](SA|NC|ND))|project', re.I)


def items_root(repo):
    """EO_HOUSEHOLD_ITEMS_ROOT when set and not empty, else <repo>/external/household-items."""
    v = os.environ.get(ROOT_ENV, '')
    return os.path.expanduser(v) if v else os.path.join(repo, ROOT_REL)


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def asset_id(asset):
    """house_items.rs `asset_id`"""
    name = asset[len('items/'):] if asset.startswith('items/') else asset
    return name if name and not set(name) & set('/\\.') else None


def placed_plans(repo):
    return [p for p in read_json(os.path.join(repo, PLANS)) if p.get('placements')]


def needed(repo):
    """{item: {'whole': the loader draws its whole model, 'split': a plan moves it, 'lods': the detail levels
    the fitting rules draw}}"""
    out = {}

    def use(name):
        return out.setdefault(name, {'whole': False, 'split': False, 'lods': set()})

    for plan in placed_plans(repo):
        ids = {}
        for p in plan['placements']:
            name = asset_id(p['asset'])
            if name and p.get('state') != 'waiting':
                use(name)
                ids[p['id']] = name
        moved = set()
        for part in plan.get('parts', []):
            if part.get('nodes') and part.get('placement') in ids:
                use(ids[part['placement']])['split'] = True
                moved.add(part['placement'])
        for placement, name in ids.items():
            if placement not in moved:
                use(name)['whole'] = True
    for rule in read_json(os.path.join(repo, RULES))['rules']:
        for name in rule['variants']:
            level = use(name)
            if rule.get('lod', 0):
                level['lods'].add(rule['lod'])
            else:
                level['whole'] = True
    return out


# ---------------------------------------------------------------- GLB

class Glb:
    def __init__(self, data):
        if len(data) < 20 or data[:4] != b'glTF':
            raise ValueError('not a GLB')
        n = struct.unpack_from('<I', data, 12)[0]
        self.doc = json.loads(data[20:20 + n])
        at = 20 + n
        if len(data) < at + 8 or data[at + 4:at + 8] != b'BIN\0':
            raise ValueError('no binary chunk')
        self.blob = data[at + 8:at + 8 + struct.unpack_from('<I', data, at)[0]]

    def view(self, index):
        v = self.doc['bufferViews'][index]
        start = v.get('byteOffset', 0)
        return self.blob[start:start + v['byteLength']]

    def accessor(self, index):
        a = self.doc['accessors'][index]
        fmt, size = {5120: ('b', 1), 5121: ('B', 1), 5122: ('h', 2), 5123: ('H', 2), 5125: ('I', 4),
                     5126: ('f', 4)}[a['componentType']]
        width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]
        v = self.doc['bufferViews'][a['bufferView']]
        start = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        stride = v.get('byteStride') or width * size
        norm = {5120: 127, 5121: 255, 5122: 32767, 5123: 65535}.get(a['componentType']) if a.get('normalized') else None
        rows = [struct.unpack_from('<' + fmt * width, self.blob, start + i * stride) for i in range(a['count'])]
        return [tuple(x / norm for x in r) for r in rows] if norm else rows

    def meshes(self):
        """(world matrix, node name, mesh) of every drawn node of the default scene."""
        nodes = self.doc.get('nodes', [])
        scenes = self.doc.get('scenes', [])
        if not scenes:
            return
        stack = [(n, IDENTITY) for n in scenes[self.doc.get('scene', 0)].get('nodes', [])]
        while stack:
            index, parent = stack.pop()
            node = nodes[index]
            world = mul(parent, local(node))
            stack += [(c, world) for c in node.get('children', [])]
            if 'mesh' in node and not node.get('name', '').startswith('shadow-proxy'):
                yield world, node.get('name', ''), self.doc['meshes'][node['mesh']]

    def triangles(self):
        n = 0
        for _, _, mesh in self.meshes():
            for p in mesh['primitives']:
                index = p.get('indices', p['attributes'].get('POSITION'))
                n += self.doc['accessors'][index]['count'] // 3
        return n

    def bounds(self):
        low, high = [math.inf] * 3, [-math.inf] * 3
        for world, _, mesh in self.meshes():
            for p in mesh['primitives']:
                for v in self.accessor(p['attributes']['POSITION']):
                    for a in range(3):
                        q = sum(world[a][k] * v[k] for k in range(3)) + world[a][3]
                        low[a] = min(low[a], q)
                        high[a] = max(high[a], q)
        return low, high

    def images(self):
        return [self.view(i['bufferView']) if 'bufferView' in i else None for i in self.doc.get('images', [])]

    def material_maps(self):
        """[(name, alpha mode, (albedo, normal, metallic-roughness image index or None))] of each material."""
        textures = self.doc.get('textures', [])

        def image(info):
            return None if info is None else textures[info['index']]['source']

        out = []
        for m in self.doc.get('materials', []):
            pbr = m.get('pbrMetallicRoughness', {})
            maps = (image(pbr.get('baseColorTexture')), image(m.get('normalTexture')),
                    image(pbr.get('metallicRoughnessTexture')))
            out.append((m.get('name', ''), m.get('alphaMode', 'OPAQUE'), maps))
        return out


IDENTITY = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


def mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def local(node):
    if 'matrix' in node:
        m = node['matrix']
        return [[m[c * 4 + r] for c in range(4)] for r in range(4)]
    t = node.get('translation', [0, 0, 0])
    x, y, z, w = node.get('rotation', [0, 0, 0, 1])
    s = node.get('scale', [1, 1, 1])
    r = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    return [[r[i][j] * s[j] for j in range(3)] + [t[i]] for i in range(3)] + [[0, 0, 0, 1]]


def image_size(data):
    """(width, height); ValueError for what decode_image_bytes refuses."""
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        width, height, _, colour = struct.unpack_from('>IIBB', data, 16)
        if colour == 3 and b'PLTE' not in data:
            raise ValueError('PNG palette without PLTE')
        return width, height
    if data[:2] != b'\xff\xd8':
        raise ValueError('not PNG or JPEG')
    at = 2
    while at + 4 <= len(data):
        marker = data[at + 1]
        if data[at] != 0xff or marker == 0xff:
            at += 1
            continue
        length = struct.unpack_from('>H', data, at + 2)[0]
        if 0xc0 <= marker <= 0xcf and marker not in (0xc4, 0xc8, 0xcc):
            if marker != 0xc0:
                raise ValueError(f'JPEG is SOF{marker - 0xc0}, only baseline is read')
            bits, height, width, parts = struct.unpack_from('>BHHB', data, at + 4)
            if bits != 8 or parts not in (1, 3):
                raise ValueError(f'JPEG with {bits}-bit, {parts} components')
            return width, height
        at += 2 + length
    raise ValueError('JPEG without a frame header')


def check_glb(glb):
    """What the loader refuses, or reads as something else."""
    bad = []
    doc = glb.doc
    for e in doc.get('extensionsRequired', []):
        if e not in EXT_READ:
            bad.append(f'requires {e}, which the loader does not read')
    for e in set(doc.get('extensionsUsed', [])) & EXT_CHANGES_LOOK:
        bad.append(f'uses {e}, which the loader does not read')
    if any('uri' in b for b in doc.get('buffers', [])):
        bad.append('external buffer')
    for i, data in enumerate(glb.images()):
        if data is None:
            bad.append(f'image {i} is external (refused)')
            continue
        try:
            w, h = image_size(data)
            if max(w, h) > MAX_SIDE:
                bad.append(f'image {i} is {w}x{h}, over {MAX_SIDE}')
        except ValueError as e:
            bad.append(f'image {i}: {e}')
    materials = glb.material_maps()
    drawn = 0
    for _, node, mesh in glb.meshes():
        for p in mesh['primitives']:
            drawn += 1
            attrs = p['attributes']
            if p.get('mode', 4) != 4:
                bad.append(f'{node}: not triangles (refused)')
            if 'POSITION' not in attrs:
                bad.append(f'{node}: no POSITION (refused)')
                continue
            m = p.get('material')
            textured = m is not None and any(i is not None for i in materials[m][2])
            if textured and 'TEXCOORD_0' not in attrs:
                bad.append(f'{node}: textured without TEXCOORD_0')
            if 'TEXCOORD_0' in attrs and not all(
                    math.isfinite(c) and abs(c) < UV_MAX for uv in glb.accessor(attrs['TEXCOORD_0']) for c in uv):
                bad.append(f'{node}: UV0 not finite or past half-float range')
    if not drawn:
        bad.append('nothing to draw')
    return bad


# ---------------------------------------------------------------- the checks

def maker_tables(repo):
    """SIZES and BOUNDS of the plan maker, read without running it."""
    scope = {}
    with open(os.path.join(repo, MAKER), encoding='utf-8') as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                code = compile(ast.Module(body=[node], type_ignores=[]), MAKER, 'exec')
                exec(code, {'__builtins__': {}}, scope)
            except Exception:  # a value that needs the rest of the script
                pass
    if 'SIZES' not in scope or 'BOUNDS' not in scope:
        sys.exit(f'{MAKER}: SIZES or BOUNDS could not be read')
    return scope['SIZES'], scope['BOUNDS']


def point(v):
    return isinstance(v, list) and len(v) == 3 and all(isinstance(c, (int, float)) and math.isfinite(c) for c in v)


def paths(name, key, sha):
    """what an item's file may be called: its plain name, or with its hash where another build still reads the plain one."""
    return f'{ROOT_REL}/{name}/{key}.glb', f'{ROOT_REL}/{name}/{key}-{str(sha).lower()[:8]}.glb'


def check_item(repo, root, name, use, fails):
    """The item's files against its provenance; {key: Glb} of the sound ones."""
    base = os.path.join(repo, TEXT_DIR, name)
    prov_path = os.path.join(base, name + '.provenance.json')
    if not os.path.isfile(prov_path):
        fails.append(f'{name}: {name}.provenance.json is missing')
        return {}
    prov = read_json(prov_path)
    entries = prov.get('assets', {})
    split = sorted(k for k in entries if k.startswith(name + '__'))
    want = ({name} if use['whole'] else set()) | {f'{name}_lod{n}' for n in use['lods']} | (set(split) if use['split'] else set())
    for k in sorted(want - set(entries)):
        fails.append(f'{name}: {k} is not in the provenance')
    for k in sorted(set(entries) - want):
        fails.append(f'{name}: {k} is installed but nothing reads it')
    if use['split'] and f'{name}__body' not in entries:
        fails.append(f'{name}: a plan moves it, but there is no {name}__body')
    original = prov.get('original') or {}
    if not all(original.get(k) for k in ('author', 'link', 'licence')):
        fails.append(f'{name}: provenance has no author, link or licence')
    elif not LICENCES.search(original['licence']):
        fails.append(f"{name}: licence '{original['licence']}' is not CC0, CC-BY or the project's own")
    if not all(f.get('sha256') for f in original.get('files', [])):
        fails.append(f'{name}: a source file has no sha256')
    glbs = {}
    for key, e in sorted(entries.items()):
        rel = e.get('path', '')
        if rel not in paths(name, key, e.get('sha256', '')):
            fails.append(f'{name}: {key} has path {rel!r}')
            continue
        path = os.path.join(root, rel[len(ROOT_REL) + 1:])
        if not os.path.isfile(path):
            fails.append(f'{name}: {os.path.basename(path)} is missing')
            continue
        with open(path, 'rb') as f:
            data = f.read()
        if len(data) != e.get('bytes'):
            fails.append(f"{name}: {key}.glb is {len(data)} bytes, provenance says {e.get('bytes')}")
        if hashlib.sha256(data).hexdigest() != str(e.get('sha256', '')).lower():
            fails.append(f'{name}: {key}.glb hash differs from the provenance')
            continue
        try:
            glb = Glb(data)
            fails.extend(f'{name}: {key}.glb {why}' for why in check_glb(glb))
            glbs[key] = glb
            # generated files carry their AI label in the file itself (the generator's terms)
            if prov.get('aiGenerated') and not glb.doc.get('asset', {}).get('extras', {}).get('aiGenerated'):
                fails.append(f'{name}: {key}.glb is generated but its metadata has no asset.extras.aiGenerated label')
        except (ValueError, KeyError, IndexError, struct.error) as err:
            fails.append(f'{name}: {key}.glb unreadable ({err})')
    # the house loader draws every file of one item with the holder's material of the same name: the body, else the
    # first by name, holds the pictures and no other file of the item carries them again
    holders = {}
    house = sorted((k for k in glbs if '_lod' not in k[len(name):]), key=lambda k: (k != name + '__body', k))
    for key in house:
        shared = set(entries[key].get('sharedPictures', []))
        for material, _, maps in glbs[key].material_maps():
            if material in shared and (material not in holders or any(i is not None for i in maps)):
                fails.append(f'{name}: material {material} of {key}.glb shares pictures that no holder has')
            if any(i is not None for i in maps):
                if '__' in key and material in holders:
                    fails.append(f'{name}: material {material} of {key}.glb repeats the pictures of {holders[material]}.glb')
                holders.setdefault(material, key)
    due = {sha for sha in (p.get('sourceSha256') for p in prov.get('halvedPictures', []))}
    for key, glb in glbs.items():
        if any(hashlib.sha256(d or b'').hexdigest() in due for d in glb.images()):
            fails.append(f'{name}: {key}.glb still holds a picture recorded as halved')
    box_path = os.path.join(base, 'collision.json')
    if not os.path.isfile(box_path):
        fails.append(f'{name}: collision.json is missing')
    else:
        boxes = read_json(box_path).get('boxes')
        if not isinstance(boxes, list) or not all(point(b.get('min')) and point(b.get('max')) and
                                                  all(a <= c for a, c in zip(b['min'], b['max'])) for b in boxes):
            fails.append(f'{name}: collision.json has no sound boxes')
        elif not boxes:
            print(f'NOTE {name}: collision.json has no box, so a body walks through it')
    known = {name + '.provenance.json', 'collision.json', 'parts.json'}
    for f in sorted(os.listdir(base)):
        if f not in known:
            fails.append(f'{name}: {TEXT_DIR}/{name}/{f} does not belong there')
        else:
            with open(os.path.join(base, f), encoding='utf-8') as h:
                if re.search(r'/Users/|/home/|[A-Z]:\\\\Users', h.read()):
                    fails.append(f'{name}: {f} holds a home folder path')
    return glbs


def item_bounds(name, glbs):
    """the whole model's box, or that of the parts it is drawn from; None without either."""
    keys = [name] if name in glbs else [k for k in glbs if k.startswith(name + '__')]
    if not keys:
        return None
    boxes = [glbs[k].bounds() for k in keys]
    return [min(b[0][a] for b in boxes) for a in range(3)], [max(b[1][a] for b in boxes) for a in range(3)]


def check_sizes(name, box, sizes, bounds, fails):
    """SIZES is (width, depth, height); the GLB is (x, up, front). BOUNDS is (front y, back y, lowest z)."""
    low, high = box
    if name in sizes:
        got = (high[0] - low[0], high[2] - low[2], high[1] - low[1])
        if any(abs(a - b) > TOL_M for a, b in zip(got, sizes[name])):
            fails.append(f'{name}: size {tuple(round(v, 4) for v in got)} m, SIZES says {tuple(sizes[name])}')
    if name in bounds:
        got = (-high[2], -low[2], low[1])
        if any(abs(a - b) > TOL_M for a, b in zip(got, bounds[name])):
            fails.append(f'{name}: (front y, back y, lowest z) {tuple(round(v, 4) for v in got)}, '
                         f'BOUNDS says {tuple(bounds[name])}')


def check_plan(plan, library, fails):
    where = plan['id']
    placements = {p['id']: p for p in plan['placements']}
    parts = {p['id']: p for p in plan.get('parts', [])}
    lamps = {l['id']: l for l in plan.get('lamps', [])}
    for p in plan['placements']:
        if asset_id(p['asset']) is None:
            fails.append(f"{where}: placement {p['id']} has asset {p['asset']!r}, which the loader skips")
        if not point(p.get('at')):
            fails.append(f"{where}: placement {p['id']} has no position")
    for part in parts.values():
        if not part.get('nodes'):
            continue
        owner = placements.get(part.get('placement'))
        if owner is None:
            if part.get('placement'):
                fails.append(f"{where}: part {part['id']} moves placement {part['placement']!r}, which is not there")
            continue
        name = asset_id(owner['asset'])
        for node in part['nodes']:
            if f'{name}__{node}' not in library.get(name, {}):
                fails.append(f"{where}: part {part['id']} moves {name}__{node}, which has no file")
    for lamp in lamps.values():
        at = lamp.get('at')
        if not point(at):
            fails.append(f"{where}: lamp {lamp['id']} has no position")
            continue
        owner = lamp.get('belongs_to')
        if owner in parts:
            owner = parts[owner].get('placement')
        if owner not in placements:
            fails.append(f"{where}: lamp {lamp['id']} belongs to {lamp.get('belongs_to')!r}, "
                         'which names no placement or part of one')
            continue
        p = placements[owner]
        name = asset_id(p['asset'])
        box = item_bounds(name, library.get(name, {}))
        if box is None or p.get('level') != lamp.get('level'):
            fails.append(f"{where}: lamp {lamp['id']} has no item {name} on its level")
            continue
        # round the item as it stands: a turn about the vertical leaves the height and the reach
        low, high = box
        reach = max(math.hypot(x, z) for x in (low[0], high[0]) for z in (low[2], high[2]))
        if (math.hypot(at[0] - p['at'][0], at[1] - p['at'][1]) > reach + LAMP_SLACK_M
                or not low[1] - LAMP_SLACK_M <= at[2] - p['at'][2] <= high[1] + LAMP_SLACK_M):
            fails.append(f"{where}: lamp {lamp['id']} at {at} is outside its item {name} at {p['at']}")


def check_rules(repo, library, fails):
    for rule in read_json(os.path.join(repo, RULES))['rules']:
        light = rule.get('light')
        if light is None:
            continue
        if not point(light.get('at')):
            fails.append(f"rule {rule['id']}: the light has no position")
            continue
        for name in rule['variants']:
            glb = library.get(name, {}).get(f"{name}_lod{rule['lod']}" if rule.get('lod') else name)
            if glb is None:
                continue
            low, high = glb.bounds()
            if not all(low[a] - LAMP_SLACK_M <= light['at'][a] <= high[a] + LAMP_SLACK_M for a in range(3)):
                fails.append(f"rule {rule['id']}: the light at {light['at']} is outside {name}")


def check_manifest(repo, root, fails):
    path = os.path.join(repo, MANIFEST)
    if not os.path.isfile(path):
        fails.append(f'{MANIFEST} is missing')
        return
    listing = read_json(path)
    if listing.get('version') != 1:
        fails.append(f'{MANIFEST}: version is not 1')
    listed = {f['path']: f for f in listing['files']}
    for rel, f in sorted(listed.items()):
        if not all(f.get(k) for k in ('licence', 'author', 'page')):
            fails.append(f'{rel}: the list has no licence, author or page')
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            fails.append(f'{rel}: listed but not there (run --fetch)')
        elif not matches(p, f):
            fails.append(f'{rel}: differs from the list')
    for d in sorted(os.listdir(root) if os.path.isdir(root) else []):
        if os.path.isdir(os.path.join(root, d)):
            for n in sorted(os.listdir(os.path.join(root, d))):
                if f'{d}/{n}' in listed or n.startswith('.'):
                    continue
                # another version of a listed file: a build of another tree reads it
                key = re.sub(r'(-[0-9a-f]{8})?\.glb$', '', n)
                if any(re.fullmatch(re.escape(f'{d}/{key}') + r'(-[0-9a-f]{8})?\.glb', p) for p in listed):
                    print(f'NOTE {d}/{n}: not this tree\'s version')
                else:
                    fails.append(f'{d}/{n}: not in the list')


def matches(path, f):
    if not os.path.isfile(path) or os.path.getsize(path) != f['bytes']:
        return False
    with open(path, 'rb') as h:
        return hashlib.sha256(h.read()).hexdigest() == f['sha256']


def fetch(repo):
    remote = (os.environ.get('EO_ASSET_REMOTE') or '~/Code/earth/earth-assets').rstrip('/')
    local_store = os.path.isdir(os.path.expanduser(remote))
    if not local_store and ':' not in remote:
        sys.exit(f'no asset store at {remote}; set EO_ASSET_REMOTE (Docs/ASSET-STORE.md)')
    root = items_root(repo)
    got = held = 0
    for f in read_json(os.path.join(repo, MANIFEST))['files']:
        parts = f['path'].split('/')
        if len(parts) != 2 or any(p in ('', '.', '..') or '\\' in p for p in parts):
            sys.exit(f"{f['path']!r} is not <item>/<file>; refused")
        dst = os.path.join(root, *parts)
        if matches(dst, f):
            held += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + '.partial'
        if local_store:
            shutil.copyfile(os.path.join(os.path.expanduser(remote), 'sha256', f['sha256']), tmp)
        elif subprocess.run(['rclone', 'copyto', f"{remote}/sha256/{f['sha256']}", tmp]).returncode != 0:
            sys.exit(f"rclone copyto failed for {f['path']}")
        if not matches(tmp, f):
            os.remove(tmp)
            sys.exit(f"{f['path']} came back other than the list says; refused")
        os.replace(tmp, dst)
        got += 1
    print(f'fetched {got} files into {root}, {held} already there and correct')
    return 0


def main(repo):
    fails = []
    root = items_root(repo)
    uses = needed(repo)
    library = {name: check_item(repo, root, name, use, fails) for name, use in sorted(uses.items())}
    for where in (root, os.path.join(repo, TEXT_DIR)):
        for d in sorted(os.listdir(where) if os.path.isdir(where) else []):
            if os.path.isfile(os.path.join(where, d)):
                continue  # the fonts' licence text
            if d not in uses and not d.startswith('.'):
                fails.append(f'{where}/{d}: installed but no plan or rule uses it')
    check_manifest(repo, root, fails)
    sizes, bounds = maker_tables(repo)
    for name, glbs in library.items():
        box = item_bounds(name, glbs)
        if box:
            check_sizes(name, box, sizes, bounds, fails)
    for plan in placed_plans(repo):
        check_plan(plan, library, fails)
    check_rules(repo, library, fails)
    for why in fails:
        print('FAIL', why)
    files = sum(len(g) for g in library.values())
    print(f'{len(uses)} items, {files} model files read in {root}, {len(fails)} failures')
    return 1 if fails else 0


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--fetch']
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(args[0]) if args else os.path.normpath(os.path.join(here, '../../..'))
    sys.exit(fetch(repo) if '--fetch' in sys.argv else main(repo))

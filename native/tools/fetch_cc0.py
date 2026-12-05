#!/usr/bin/env python3
"""A port of native/tools/fetch-cc0.mjs for machines without Node.

It downloads the CC0 texture sets the native renderer reads into
`<repo>/external/cc0` (git-ignored) or a folder outside the repository, and
writes the provenance manifest `native/assets/cc0-manifest.json` with the same
bytes the Node script writes. The sets and their uses are read from
fetch-cc0.mjs's own `POLYHAVEN` and `AMBIENTCG` lists, so there is one list.

  python3 native/tools/fetch_cc0.py --root <folder> [--dry-run] [--offline] [--record <file>]   # or EO_CC0_ROOT

Rules it keeps, as the Node script does: only api.polyhaven.com and
dl.polyhaven.org; a generic User-Agent and nothing about the user or the
project in any request; one request at a time with a pause between assets;
nothing downloaded is executed; a file already present with the size the API
reports is not fetched again. An asset already in the manifest whose every
file is present with the recorded size and SHA-256 is kept as recorded, with
no request. A new ambientCG set (a ZIP to extract) is refused: fetch it with
the Node script.

`--offline` makes no request at all: an asset not kept from the manifest stops
the script. `--record <file>` (implies `--offline`) adds Poly Haven sets
already downloaded with the owner's approval from that download's record (a
JSON whose `cc0` list holds manifest entries as the API gave them: name,
authors, size, and per file its URL, bytes, MD5 and SHA-256): each file must be
on disk with the record's size, SHA-256 and MD5, and its digest written here is
hashed again from disk. The set's use is fetch-cc0.mjs's, as for any other.
`EO_CC0_MANIFEST_OUT` writes the manifest elsewhere (to compare it).
"""
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

from js_json import stringify

UA = 'cc0-asset-fetch/1.0'
HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
MANIFEST = HERE.parent / 'assets' / 'cc0-manifest.json'
BUDGET_BYTES = 3.0e9
ALLOWED = ('https://api.polyhaven.com/', 'https://dl.polyhaven.org/')


def js_lists():
    """fetch-cc0.mjs's POLYHAVEN and AMBIENTCG arrays, entries as tuples of strings."""
    text = (HERE / 'fetch-cc0.mjs').read_text(encoding='utf-8')

    def array(name):
        m = re.search(rf'const {name} = \[\n(.*?)\n\];', text, re.S)
        if not m:
            raise SystemExit(f'fetch-cc0.mjs: no {name} list')
        out = []
        for line in m.group(1).splitlines():
            line = line.strip()
            if not line.startswith('['):
                continue
            items = re.findall(r"'((?:[^'\\]|\\.)*)'", line)
            out.append(tuple(re.sub(r'\\(.)', r'\1', s) for s in items))
        return out

    return array('POLYHAVEN'), array('AMBIENTCG')


def check_target(root):
    """As target-folder.mjs: inside the repository only `<repo>/external/cc0`; anything outside it."""
    real, repo = Path(os.path.realpath(root)), Path(os.path.realpath(REPO))
    if real == repo or repo in real.parents:
        if real != Path(os.path.realpath(REPO / 'external' / 'cc0')):
            raise SystemExit(f'{root}: inside the repository only external/cc0 may be written')


OFFLINE = False


def get(url):
    assert url.startswith(ALLOWED), url
    if OFFLINE:
        raise SystemExit(f'{url}: no request with --offline or --record')
    req = urllib.request.Request(url, headers={'User-Agent': UA, 'Accept': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


ROLES = ('albedo', 'normal', 'arm', 'height')


def js_round(v):
    return math.floor(v + 0.5)


def main():
    global OFFLINE
    argv = sys.argv[1:]
    flag = lambda k: k in argv
    opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv and argv.index(k) + 1 < len(argv) else d
    arg = opt('--root', os.environ.get('EO_CC0_ROOT'))
    if not arg:
        sys.exit('usage: fetch_cc0.py --root <folder> (or set EO_CC0_ROOT)')
    root = Path(arg).resolve()
    out = Path(os.environ.get('EO_CC0_MANIFEST_OUT', MANIFEST))
    record_path = opt('--record')
    OFFLINE = flag('--offline') or record_path is not None
    recorded = {}
    if record_path:
        for a in json.loads(Path(record_path).read_text(encoding='utf-8')).get('cc0', []):
            recorded[(a['source'], a['id'])] = a
    check_target(root)
    root.mkdir(parents=True, exist_ok=True)
    rel = lambda p: Path(os.path.relpath(p, root)).as_posix()
    polyhaven, ambientcg = js_lists()
    previous_manifest = json.loads(MANIFEST.read_text(encoding='utf-8')) if MANIFEST.exists() else {}
    previous = previous_manifest.get('assets', [])
    assets, total = [], 0

    def kept(source, id_, res, use):
        nonlocal total
        a = next((p for p in previous if p['source'] == source and p['id'] == id_), None)
        if not a or not a.get('files'):
            return None
        if not all(f.get('resolution') == res for f in a['files']):
            return None
        for f in a['files']:
            p = root / f['path']
            if not p.exists() or p.stat().st_size != f['bytes'] or sha256(p) != f['sha256']:
                return None
        total += sum(f['bytes'] for f in a['files'] if f.get('url'))
        return {**a, 'use': use}

    def from_record(id_, use):
        """A Poly Haven set from the download's record, every file checked on disk."""
        nonlocal total
        a = recorded[('polyhaven', id_)]
        if a.get('licence') != 'CC0-1.0' or a.get('page') != f'https://polyhaven.com/a/{id_}':
            raise SystemExit(f'{id_}: the record gives licence {a.get("licence")!r}, page {a.get("page")!r}')
        if tuple(f['role'] for f in a['files']) != ROLES:
            raise SystemExit(f'{id_}: the record lists {[f["role"] for f in a["files"]]}, not {list(ROLES)}')
        entries = []
        for f in a['files']:
            p = root / f['path']
            if not f.get('url', '').startswith('https://dl.polyhaven.org/'):
                raise SystemExit(f"{f['path']}: the record's URL is not Poly Haven's")
            if not p.exists() or p.stat().st_size != f['bytes']:
                raise SystemExit(f"{f['path']}: not on disk with the record's {f['bytes']} bytes")
            digest = sha256(p)
            if digest != f['sha256'] or (f.get('md5') and md5(p) != f['md5']):
                raise SystemExit(f"{f['path']}: its SHA-256 or MD5 differs from the record")
            entries.append({'role': f['role'], 'path': rel(p), 'bytes': p.stat().st_size, 'sha256': digest, 'url': f['url'], 'resolution': f['resolution'], 'md5': f['md5']})
            total += f['bytes']
        print(f"polyhaven {id_}: {', '.join(a['authors'])} (from the record)")
        return {
            'source': 'polyhaven',
            'id': id_,
            'page': a['page'],
            'name': a['name'],
            'authors': list(a['authors']),
            'licence': 'CC0-1.0',
            'size_m': list(a['size_m']),
            'use': use,
            'files': entries,
        }

    for id_, use in polyhaven:
        k = kept('polyhaven', id_, '4k', use)
        if k:
            assets.append(k)
            continue
        if ('polyhaven', id_) in recorded:
            assets.append(from_record(id_, use))
            continue
        if OFFLINE:
            raise SystemExit(f'polyhaven {id_}: not in the manifest with every file present, nor in the record (no request offline)')
        info = json.loads(get(f'https://api.polyhaven.com/info/{id_}'))
        files = json.loads(get(f'https://api.polyhaven.com/files/{id_}'))
        entries = []
        for role, key in (('albedo', 'Diffuse'), ('normal', 'nor_gl'), ('arm', 'arm'), ('height', 'Displacement')):
            f = files.get(key, {}).get('4k', {}).get('jpg')
            if not f:
                raise SystemExit(f'{id_}: no 4k jpg {role}')
            path = root / 'polyhaven' / id_ / f['url'].rsplit('/', 1)[1]
            if total + f['size'] > BUDGET_BYTES:
                raise SystemExit(f'stopping: {id_} would pass the {BUDGET_BYTES:.0f} B download budget')
            got = False
            if not (path.exists() and path.stat().st_size == f['size']) and not flag('--dry-run'):
                data = get(f['url'])
                if len(data) != f['size']:
                    raise SystemExit(f"{f['url']}: {len(data)} B, the API said {f['size']}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                got = True
            total += f['size']
            if flag('--dry-run'):
                continue
            entries.append({'role': role, 'path': rel(path), 'bytes': path.stat().st_size, 'sha256': sha256(path), 'url': f['url'], 'resolution': '4k', 'md5': f['md5']})
            if got:
                print(f"  {rel(path)} {f['size'] / 1e6:.1f} MB")
        assets.append({
            'source': 'polyhaven',
            'id': id_,
            'page': f'https://polyhaven.com/a/{id_}',
            'name': info.get('name'),
            'authors': list((info.get('authors') or {}).keys()),
            'licence': 'CC0-1.0',
            'size_m': [js_round(v) / 1000 for v in (info.get('dimensions') or [])],
            'use': use,
            'files': entries,
        })
        print(f"polyhaven {id_}: {', '.join((info.get('authors') or {}).keys())}")
        time.sleep(0.3)
    for id_, res, use in ambientcg:
        k = kept('ambientcg', id_, res, use)
        if k:
            assets.append(k)
            continue
        raise SystemExit(f'ambientcg {id_}: not in the manifest with every file present; fetch it with native/tools/fetch-cc0.mjs')
    downloaded = sum(f['bytes'] for a in assets for f in a['files'] if f.get('url'))
    # Every other file under the root: the sites' API listings and the preview thumbnails
    # used to choose sets (`_index/`); a store without them keeps the manifest's list.
    index_dir = root / '_index'
    index = []
    if index_dir.exists():
        for dirpath, dirnames, filenames in os.walk(index_dir):
            dirnames.sort()
            for name in sorted(filenames):
                p = Path(dirpath) / name
                index.append({'path': rel(p), 'bytes': p.stat().st_size, 'sha256': sha256(p)})
        index.sort(key=lambda e: e['path'])
    else:
        index.extend(previous_manifest.get('index', []))
    manifest = {
        'schema': 'eo-cc0-manifest-v1',
        'generatedBy': 'native/tools/fetch-cc0.mjs',
        'licence': 'CC0-1.0 (https://creativecommons.org/publicdomain/zero/1.0/)',
        'rootEnv': 'EO_CC0_ROOT',
        'note': 'Downloads stay outside the repository; paths are relative to the root. The renderer verifies every file it reads against sha256 here.',
        'downloadedBytes': downloaded,
        'assets': assets,
        'indexNote': "API listings (api.polyhaven.com, ambientcg.com/api/v2) and 256 px preview thumbnails (the APIs' own preview links) fetched to choose sets; not read by the game.",
        'indexBytes': sum(f['bytes'] for f in index),
        'index': index,
    }
    if flag('--dry-run'):
        print(f'dry run: {total / 1e6:.1f} MB would be downloaded')
        return
    out.write_text(stringify(manifest) + '\n', encoding='utf-8')
    print(f'wrote {out}: {len(assets)} assets, {downloaded / 1e6:.1f} MB downloaded')


main()

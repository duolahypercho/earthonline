"""FILES.md: what goes in git and what goes in the asset store, with sizes and SHA-256. python3 -I inventory.py"""
import glob, hashlib, os

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.dirname(here))

def row(f):
    b = open(f, 'rb').read()
    return f'| {f} | {len(b)} | {hashlib.sha256(b).hexdigest()} |'

groups = (('Scripts (commit)', sorted(f for f in glob.glob('src-scripts/*') if os.path.isfile(f))),
          ('GLBs (asset store)', sorted(glob.glob('out/*/*.glb'))),
          ('JSON and notes (commit)', sorted(glob.glob('out/*/*.json')) + ['table.md']),
          ('Downloads (not committed; fetch4k.py gets them again)', sorted(f for f in glob.glob('downloads/**/*', recursive=True) if os.path.isfile(f))))
out = ['# Files', '', 'No .blend files are made; raw scans stay in pieces/models. See Docs/ASSET-STORE.md for the GLBs.', '']
for title, files in groups:
    out += [f'## {title}: {len(files)} files, {sum(os.path.getsize(f) for f in files)} bytes', '', '| file | bytes | sha256 |', '|---|---|---|'] + [row(f) for f in files] + ['']
    print(out[-len(files) - 5])
open('FILES.md', 'w').write('\n'.join(out))

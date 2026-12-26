"""Restore only the registered drivers used by a local street sandbox."""
import argparse
import hashlib
import json
from pathlib import Path
import os
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
OWNER = ROOT / "creator"
TARGET = OWNER / "external/people"

def load(p):
    return json.loads(p.read_bytes())

def fetch(entry, sources, online, dest=TARGET):
    rel=entry["path"]
    if ".." in Path(rel).parts or Path(rel).is_absolute():
        raise ValueError(rel)
    target=dest / rel
    expected=entry['sha256']
    if not entry['url'].startswith("https://huggingface.co/datasets/codepawl/rocketbox-"+("avatars" if dest==TARGET else "motions")+"-glb/resolve/"):
        raise ValueError("Only the registered source can supply a driver")
    data=None
    for path in [target]+[folder / rel for folder in sources]:
        if path.is_file() and path.stat().st_size==entry['bytes']:
            blob=path.read_bytes()
            if hashlib.sha256(blob).hexdigest()==expected:
                if path==target:return
                data=blob
                break
    if data is None:
        if not online:raise FileNotFoundError(rel)
        with urlopen(entry['url'],timeout=95)as stream:
            data=stream.read(entry['bytes']+1)
    if len(data)!=entry['bytes'] or hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError("Unexpected data for "+rel)
    target.parent.mkdir(exist_ok=True,parents=True)
    part=target.with_name(target.name+".part")
    part.write_bytes(data)
    os.replace(part,target)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--source',action='append',type=Path,default=[])
    opt=parser.parse_args()
    roster=load(ROOT/'logs/driver_trials/actors.json')['actors']
    manifest=load(OWNER/'native/assets/people-manifest.json')
    selections=[e for e in manifest['avatars'] if e['pool'] and e['id'] in roster]
    if len(selections)!=len(roster):raise ValueError('Unexpected roster')
    records={x['path']:x for x in manifest['files']}
    files={}
    for profile in selections:
        for source in profile['files'].values():
            entry=records[source]
            if roster[profile['id']]['inputs']['people/'+source]!=entry['sha256']:
                raise ValueError(source)
            files[source]=entry
    local=Path(load(ROOT/'repo.local.json')['asset_root'])/'external'
    bases=opt.source+[local/'people']
    fetch(records['LICENSES.md'],bases+[local/'people-motions'],opt.download)
    with ThreadPoolExecutor(max_workers=3)as pool:
        list(pool.map(lambda x:fetch(x,bases,opt.download),files.values()))
    movements=load(OWNER/'native/assets/rocketbox-motions-manifest.json')
    motion=OWNER/'external/people-motions'
    bypath={x['path']:x for x in movements['files']}
    known={name.removeprefix('people-motions/'):digest for item in roster.values()
           for name,digest in item['inputs'].items() if name.startswith('people-motions/')}
    standing=next(path for path in bypath if Path(path).stem=='f-idle-look-around-01')
    for key in ['LICENSES.md',standing,*known]:
        entry=bypath[key]
        if key in known and known[key]!=entry['sha256']:raise ValueError(key)
        fetch(entry,[local/'people-motions'],opt.download,dest=motion)
    print('Verified',len(files),'driver meshes,',len(known)+1,'poses and both licenses')

if __name__=='__main__':
    main()

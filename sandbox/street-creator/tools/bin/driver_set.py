"""Register a checked cabin pose set without copying any source meshes or textures."""
from pathlib import Path
import hashlib, json, shutil, sys
BASE=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build(sedan,bus,dst):
    src=BASE/'logs/driver_trials'
    out=BASE/'logs'/dst
    out.resolve().relative_to((BASE/'logs').resolve())
    poses=out/'drivers'
    poses.mkdir(exist_ok=True,parents=True)
    actors=json.loads((src/'actors.json').read_bytes())
    for name,d in actors['actors'].items():
        for c in ['rows','bind','origin']:
            f=src/(name+'.'+c)
            assert sha(f)==d['outputs'][c]
            shutil.copy2(f,poses/f.name)
    shutil.copy2(src/'actors.json',poses/'actors.json')
    for n,folder,fmt,count in [('01',sedan,'sedan',301),('03',bus,'cityBus',450)]:
        for suffix in ('.json','.motion.json'):
            f=BASE/'logs'/folder/('place_'+n+suffix)
            f.resolve().relative_to((BASE/'logs').resolve())
            d=json.loads(f.read_bytes())
            assert d['body']==fmt
            proof=d['proof']
            assert proof['source_sha256']==sha(BASE/'logs'/proof['source_file'])
            if 'motion' not in d:
                assert suffix=='.json'
                shutil.copy2(f,out/f.name)
                continue
            m=d['motion']
            assert len(m['frames'])==count and m['fps']==30
            assert m['source_sha256']==proof['source_sha256'] and m['street_sha256']==proof['street_sha256']
            m['driver_set']='registered-v1'
            (out/f.name).write_text(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n')
            print(f.name,count,sha(out/f.name))
if __name__=='__main__':build(*sys.argv[1:])

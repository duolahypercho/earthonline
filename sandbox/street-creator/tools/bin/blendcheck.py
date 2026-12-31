"""Inspect the geometry and material bindings of a saved sandbox render."""
import subprocess,sys,json,time,collections,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
scripts=root/'pov/look/scripts'
sys.path.insert(0,str(scripts))
from run_stage2_exam import BLENDER_BIN
ok=True
for i in sys.argv[2:]:
    folder=root/'render'/sys.argv[1]/('place_'+i.zfill(2))
    scene=folder/'scene.blend'
    info=folder/'scene_audit.json'
    doc=json.loads(info.read_bytes())
    patch=Path(doc['export_dir'])
    out=folder/'blend_audit.json'
    verify=scripts/'verify_stage2_integration.py'
    cmd=['nice','-n','10',BLENDER_BIN,'--background','-t','6','--factory-startup','--python-exit-code','1','--python',str(verify),'--','--inspect-blend',str(scene),'--export-dir',str(patch),'--scene-audit',str(info),'--provenance-md',str(scripts.parent/'PROVENANCE.md'),'--audit-out',str(out)]
    with open(folder/'inspect.log','w') as fd:
        r=subprocess.run(cmd,stdout=fd,stderr=subprocess.STDOUT)
    if r.returncode or not out.is_file():
        print(i,r.returncode,(folder/'inspect.log').read_text()[-570:],flush=True);ok=False;continue
    res=json.load(open(out));bad=res.get("violations",[])
    print(i,'violations',len(bad),collections.Counter(v.get('code') for v in bad),'warnings',len(res.get("warnings",[])),flush=True)
    ok=ok and not bad
print('BLENDCHECK',ok)
sys.exit(not ok)

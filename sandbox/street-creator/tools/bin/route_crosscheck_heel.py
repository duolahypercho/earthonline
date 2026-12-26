"""Independent projected ramp-walk seam audit over emitted GLBs."""
from pathlib import Path
import json,sys
import numpy as np
from swept_vehicle import root,read
from spatial import load_glb_meshes


def folds(points,indices):
    tri=points[indices]
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    return np.flatnonzero((np.linalg.norm(n[:,:2],axis=1)>abs(n[:,2]))
        &(np.linalg.norm(n,axis=1)>.01)&(np.ptp(tri[:,:,2],axis=1)>.035))


def audit(label,i):
    folder=root/f"check/{label}/place_{i:02}"
    meshes={m["tag"]:m for m in load_glb_meshes(folder/"street.glb").values()}
    if "curb_ramp" not in meshes:return
    w,r=(meshes[key]for key in ("sidewalk","curb_ramp"))
    p=w["pos"].copy()
    t=w["tris"]
    refs={}
    for row in r["pos"]:
        refs.setdefault(tuple(row[:2]),set()).add(row[2])
    old=folds(p,t)
    changed={}
    for k in range(len(p)):
        key=tuple(p[k,:2])
        if key not in refs or len(refs[key])!=1:continue
        z=next(iter(refs[key]))
        if abs(z-p[k,2])>.001:
            changed[key]=float(z-p[k,2])
        p[k,2]=z
    other=[]
    for name in ("curb_top","curb_top_red","driveway_apron","gutter","junction_pad","asphalt"):
        if name not in meshes:continue
        zvals={tuple(v[:2]):v[2]for v in meshes[name]["pos"]}
        hits=[(c,zvals[c])for c in changed if c in zvals]
        if hits:other.append((name,len(hits)))
    new=folds(p,t)
    print(label,i,len(changed),"max",round(max(map(abs,changed.values()),default=0.),4),"also",other,"fold",old.tolist(),"→",new.tolist())
    for j in new[:4]:
        print(" ",j,np.round(p[t[j]],4).tolist())
    return dict(label=label,site=i,mismatch_count=len(changed),old=old.tolist(),new=new.tolist(),
                examples=[dict(xy=list(k),dz_m=dz)for k,dz in changed.items()])


if __name__=="__main__":
    label=sys.argv[1]
    result=[audit(label,int(i))for i in sys.argv[2:]]
    path=root/f"logs/route-crosscheck-heel-{label}.json"
    path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    print("DONE")

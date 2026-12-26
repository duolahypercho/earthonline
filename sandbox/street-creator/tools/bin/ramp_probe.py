"""Sample camera and both shoulders against real exports, including vertical ramp cheeks."""
from spatial import *
def probe(d, offsets=(-.36,-.31,0.,.31,.36)):
    camera=json.loads((d/'camera_path.json').read_text())['frames']
    body=np.array([f["foot_xyz"] for f in camera])
    step=np.gradient(body[:,:2],axis=0)
    normal=np.stack([-step[:,1],step[:,0]],axis=1)
    normal/=np.linalg.norm(normal,axis=1,keepdims=True)
    coords=np.concatenate([body[:,:2]+w*normal for w in offsets])
    tags=np.array([f["surface_tag"] for f in camera])
    test=sp.points(coords)
    found=np.zeros(len(test),dtype=bool)
    hits=[]
    for name,m in load_glb_meshes(d/"street.glb").items():
        if not m["tag"].startswith(("sidewalk","curb","gutter","asphalt","plaza","driveway","med","bike","tact","junction","verge")):continue
        t=m['pos'][m['tris']]
        n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        ok=np.abs(n[:,2])>1.e-7
        if not ok.any():continue
        n,t=n[ok],t[ok]
        a,b=sp.STRtree(sp.polygons(t[:,:,:2])).query(test,predicate='intersects')
        z=t[b,0,2]-np.sum(n[b,:2]*(coords[a]-t[b,0,:2]),axis=1)/n[b,2]
        dz=z-body[a%len(body),2]
        found[a[np.abs(dz)<.075]]=True
        for r in np.where((dz>.075)&(dz<1.985))[0]:
            i=a[r]%len(body)
            hits.append(dict(frame=int(i+1),offset=offsets[a[r]//len(body)],rise=round(float(dz[r]),4),tag=m["tag"],foot=str(tags[i])))
    absent=[(int(i%len(body)+1),offsets[i//len(body)]) for i in np.flatnonzero(~found)]
    (d/"ramp_clearance.json").write_text(json.dumps({"tested":len(test),"offsets":offsets,"high":hits,"void":absent}))
    print(d.name,len(test),"elevated",len(hits),"lack support",len(absent),"types",dict(collections.Counter(r["tag"] for r in hits)),hits[:1],absent[:1],flush=True)
    return not hits and not absent

if __name__=="__main__":
    result=[probe(d) for d in sorted((root/"check"/sys.argv[1]).glob('place_??')) if (d/"camera_path.json").exists()]
    sys.exit(len(result)!=6 or not all(result))

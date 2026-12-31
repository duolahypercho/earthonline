"""Export actual drive faces and independently replay selected eo-sim fallback plans."""
import json,sys
import numpy as np
import shapely as sp
from swept_vehicle import root,Street,DRIVE,load_glb_meshes,footprints,length,unit
from route_crosscheck_replay import spec,sha


def check(label,site,verify):
    x=Street(label,site)
    prefix=root/"logs"/f"route-crosscheck-measured-{label}-{site:02}"
    profile=spec()["CatalogueSedan"]
    file=prefix.with_suffix(".json")
    if not verify:
        triangles=[]
        for stem in ("street","horizon"):
            for mesh in load_glb_meshes(x.folder/(stem+".glb")).values():
                if mesh["tag"].removeprefix("halo_") not in DRIVE: continue
                local=mesh["pos"][mesh["tris"]].astype(float)
                world=(local[:,:,[0,2,1]]*[1,1,-1]+x.origin).astype(np.float32)
                corners=world[:,:,[0,2]].astype(float)
                keep=sp.area(sp.polygons(corners))>1.e-8
                triangles.append(world[keep])
        data=np.concatenate(triangles)
        payload=dict(profile=profile,contract_sha256=sha(x.folder/"contract.json"),
                     street_sha256=sha(x.folder/"street.glb"),triangles=data.tolist())
        file.write_text(json.dumps(payload,separators=(",",":"),allow_nan=False)+"\n")
        print(file.name,len(data),"drive faces",sha(file))
        return
    fixture=json.loads(file.read_bytes())
    assert fixture["contract_sha256"]==sha(x.folder/"contract.json")
    assert fixture["street_sha256"]==sha(x.folder/"street.glb")
    assert profile==fixture["profile"]
    posefile=prefix.with_suffix(".plans.json")
    results=[]
    for record in json.loads(posefile.read_bytes()):
        arc=next(a for a in x.arc if a["id"]==record["arc_id"])
        assert arc["legal"] and arc["movement"] in ("Right","Left")
        p=np.array(record["poses"])
        centers=(p[:,:2]-x.origin[[0,2]])*[1,-1]
        h=np.stack([np.sin(p[:,2]),-np.cos(p[:,2])],axis=1)
        a,b,u,v=x.motion(arc)
        assert max(length(centers[0]-a),length(centers[-1]-b),length(u-h[0]),length(v-h[-1]))<1e-8
        steps=np.diff(centers,axis=0)
        ds=length(steps)
        assert np.max(ds)<=.025001 and np.min(ds)>0.
        assert np.min(np.sum(unit(steps)*h[:-1],axis=1))>.99999
        radius=1./np.max(length(np.diff(h,axis=0))/ds)
        assert radius>=profile["min_rear_radius_m"]
        body,wide,_=profile["body"]
        _,front,rear,tf,tr=profile["wheels"]
        rect=np.array([[body/2-rear,wide/2],[body/2-rear,-wide/2],[-body/2,-wide/2],[-body/2,wide/2]])
        wheels=np.array([[front-rear,tf/2],[front-rear,-tf/2],[0,tr/2],[0,-tr/2]])
        poses=footprints(centers,h,rect)
        area=sp.union_all(sp.convex_hull(sp.multipoints(np.concatenate([poses[1:],poses[:-1]],axis=1))))
        assert sp.covers(x.allowed,area), (record["arc_id"],area.difference(x.allowed).area)
        clearance=float(area.distance(x.allowed.boundary))
        assert clearance>0.
        tires=[float(sp.LineString(path).difference(x.allowed).length)for path in footprints(centers,h,wheels).transpose(1,0,2)]
        assert max(tires)==0.
        results.append(dict(arc_id=arc["id"],radius_m=radius,clearance_m=clearance,tyre_off_m=tires,
                            samples=len(p),source_legal=True,from_lane=arc["from_lane_id"],to_lane=arc["to_lane_id"]))
        print(arc["id"],"clear",clearance,"radius",radius)
    output=prefix.with_suffix(".verified.json")
    output.write_text(json.dumps(dict(contract_sha256=fixture["contract_sha256"],
             street_sha256=fixture["street_sha256"],profile=profile,fixture_sha256=sha(file),
             plans_sha256=sha(posefile),results=results),indent=2)+"\n")
    print("DONE",sha(output),len(results))


if __name__=="__main__":
    check(sys.argv[1],int(sys.argv[2]),"--verify" in sys.argv[3:])

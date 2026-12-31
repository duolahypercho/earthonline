"""Verify a real contact-grade export against the original branch geometry."""
import json,sys
import numpy as np
import shapely as sp
from route_crosscheck_station_treads import Surface,contact
from route_crosscheck_station import Street,root,load_glb_meshes,length,vehicle,sweep,footprints
from route_crosscheck_padgrade import topology


def mesh(folder):
    return {r['tag']:r for r in load_glb_meshes(folder/'street.glb').values()}


def verify(label):
    before=root/'check/gradeBus/place_03'
    after=root/'check'/label/'place_03'
    initial,final=mesh(before),mesh(after)
    assert set(initial)==set(final)
    delta={}
    affected=np.empty((0,2))
    for tag,a in initial.items():
        b=final[tag]
        assert np.array_equal(a["tris"],b["tris"]),tag
        assert np.array_equal(a["pos"][:,:2],b["pos"][:,:2]),tag
        move=b["pos"][:,2]-a["pos"][:,2]
        if not np.any(move):continue
        assert tag in ("asphalt","gutter","junction_pad","marking_crosswalk","marking_white","marking_yellow"),tag
        ids=np.flatnonzero(move!=0.)
        delta[tag]=dict(changed=int(len(ids)),max_m=float(np.max(abs(move))))
        affected=np.vstack([affected,b["pos"][ids,:2]])
    print("displacements",delta)
    assert affected.size,"No pad displacement occurred"
    trial=json.loads((root/'logs/route-crosscheck-padgrade-branch.json').read_text())
    center=np.asarray(trial['center'])
    assert np.max(length(affected-center))<6.5,"A surface outside the connector moved"
    print("affected area",np.round(affected.min(axis=0),4),np.round(affected.max(axis=0),4))
    old,new=Surface(before),Surface(after)
    assert np.array_equal(old.tri[:,:,:2],new.tri[:,:,:2])
    changed=np.any(old.tri[:,:,2]!=new.tri[:,:,2],axis=1)
    old_max=float(np.max(length(old.grade[changed])))
    new_max=float(np.max(length(new.grade[changed])))
    print("faces",sum(changed),"max grade",old_max,new_max)
    is_road,pts,tri,adj,locks,grad,tags=topology(new)
    keys={}
    for p in pts:
        k=tuple(np.round(p[:2],4))
        keys.setdefault(k,[]).append(float(p[2]))
    mismatches=[(p,max(v)-min(v))for p,v in keys.items()
                if np.min(length(affected-np.array(p)))<.001 and max(v)-min(v)>.00001]
    print("unmatched raised vertices",mismatches[:5])
    assert not mismatches
    # Check actual paint triangles at mid-edges and centroids against support.
    weight=np.array([[1,0,0],[0,1,0],[0,0,1],[.5,.5,0],[0,.5,.5],[.5,0,.5],[1/3,1/3,1/3]])
    measures={}
    for tag,r in final.items():
        if not tag.startswith("marking"):continue
        tri=r["pos"][r["tris"]].astype(float)
        region=sp.dwithin(sp.points(tri[:,:,:2].reshape(-1,2)),sp.MultiPoint(affected),1.5).reshape(-1,3).any(axis=1)
        if not region.any():continue
        samples=weight@tri[region]
        ground,_=new.sample(samples[:,:,:2])
        gap=samples[:,:,2]-ground
        measures[tag]=[float(gap.min()),float(gap.max())]
    print("paint above pavement",measures)
    assert all(lo>0 for lo,hi in measures.values())
    d=json.loads((root/"logs/route-crosscheck-station-fit10-branch-03.json").read_text())
    p,h=np.array(d["rear_axles"]),np.array(d["headings"])
    x=Street(label,3)
    report,body,outline,wheels=vehicle()
    result=sweep(x,p,h,body)
    print("body",result)
    assert result["outside_m2"]==0
    contact(label,"fit10",source_label="branch")
    contacts=json.loads((root/f'logs/route-crosscheck-contacts-fit10-{label}-03.json').read_text())
    max_gap=max(max(v)for v in contacts['gaps_m'])
    max_travel=max(max(map(abs,v))for v in contacts['suspension_m'])
    assert max_gap<=.012 and max_travel<=.075
    assert all(t in ("asphalt","gutter","junction_pad")for row in contacts["ground_tags"]for t in row)
    print("PASS",max_gap,max_travel)
    outfile=root/f"logs/route-crosscheck-grade-{label}-03.json"
    outfile.write_text(json.dumps(dict(baseline="gradeBus",label=label,changed=delta,maximum_grade_before=old_max,
        maximum_grade_after=new_max,paint_clearance_m=measures,body=result,peak_tyre_gap_m=max_gap,
        peak_travel_m=max_travel,contacts=len(p)*6,same_poses=[96,218]),indent=2)+"\n")


if __name__=="__main__":verify(sys.argv[1])

"""Test conservative body overhang at every bus station against the actual banks."""
import sys,json
import numpy as np
import shapely as sp
from route_crosscheck_station import glb_parts,vehicle,root,Street,footprints,sweep,unit,length
from route_crosscheck_station_treads import Surface
from route_crosscheck_bus import normal


def audit(label,key):
    x=Street(label,3)
    from route_crosscheck_station_source import station_for
    provenance=station_for(key,label)
    path=json.loads((root/f"logs/route-crosscheck-station-{key}-{provenance}-03.json").read_text())
    contacts=json.loads((root/f"logs/route-crosscheck-contacts-{key}-{label}-03.json").read_text())
    assert contacts["source"]==f"route-crosscheck-station-{key}-{provenance}-03.json"
    p,t=np.array(path["rear_axles"]),np.array(path["headings"])
    grade=np.asarray(contacts["grade_xy"])
    anchors=np.column_stack([p,contacts["rear_axle_z"]])
    up=unit(np.column_stack([-grade,np.ones(len(p))]))
    forward=unit(np.column_stack([t,(t*grade).sum(axis=1)]))
    basis=np.stack([np.cross(up,forward),up,forward],axis=1)
    rear,parts=glb_parts()
    report,body,outline,wheels=vehicle()
    all_tri=np.vstack([tri for name,tri in parts if not name.startswith("Tyre_")])-rear
    # At each pose, include any triangle above a bank or even close to its
    # projected boundary. The interval of heights on a triangle is bounded
    # by its lowest and highest actual vertices.
    field=Surface(x.folder)
    banks=np.isin(field.tags,["curb_top","curb_top_red","sidewalk","curb_ramp","median","verge"])
    surfaces=field.tri[banks]
    tree=sp.STRtree(sp.polygons(surfaces[:,:,:2]))
    outlines=sp.polygons(footprints(p,t,outline))
    rows=[]
    for i in range(len(p)):
        bank_ids=tree.query(outlines[i].buffer(.18),predicate="intersects")
        if not len(bank_ids):continue
        targets=surfaces[bank_ids]
        clip=sp.union_all(sp.polygons(targets[:,:,:2]))
        # Filter candidate body triangles using bounding boxes in the
        # unrotated local coordinate basis. This keeps the proof CPU cheap.
        local=(targets-anchors[i])@basis[i].T
        xlimits=local[:,:,0]
        zlimits=local[:,:,2]
        mask=((all_tri[:,:,0].max(axis=1)>=np.min(xlimits))&(all_tri[:,:,0].min(axis=1)<=np.max(xlimits))&
              (all_tri[:,:,2].max(axis=1)>=np.min(zlimits))&(all_tri[:,:,2].min(axis=1)<=np.max(zlimits)))
        model=all_tri[mask]@basis[i]+anchors[i]
        projection=sp.polygons(model[:,:,:2])
        near=sp.intersects(projection,clip)
        if not np.any(near):continue
        projection=projection[near]
        model=model[near]
        ii,jj=tree.query(projection,predicate="intersects")
        excess=model[ii,:,2].min(axis=1)-surfaces[jj,:,2].max(axis=1)
        # Separate long, tilted triangles using exact planar intersections.
        for idx in np.flatnonzero(excess<.04):
            a,b=model[ii[idx]],surfaces[jj[idx]]
            cut=sp.intersection(projection[ii[idx]],sp.Polygon(b[:,:2]))
            if cut.is_empty:continue
            v=sp.get_coordinates(cut)
            def height(tri):
                q,u,w=tri
                N=np.cross(u-q,w-q)
                if abs(N[2])<1.e-9:return None
                return q[2]-(v-q[:2])@N[:2]/N[2]
            top=height(a)
            base=height(b)
            if top is not None and base is not None:excess[idx]=min(top-base)
        j=int(np.argmin(excess))
        rows.append(dict(index=i,margin_m=float(excess[j]),part_min_xyz=model[ii[j]].min(axis=0).tolist(),
                         bank_xyz=surfaces[jj[j]].tolist(),samples=len(excess)))
    print("checked",len(rows),"lowest",sorted(rows,key=lambda r:r["margin_m"])[:4])
    print("contact envelope",sweep(x,p,t,body))
    print("pose96",next((r for r in rows if r['index']==96),None))
    out=root/f"logs/route-crosscheck-overhangs-{key}-{label}-03.json"
    out.write_text(json.dumps(rows,separators=(",",":"))+"\n")


if __name__=="__main__":audit(*sys.argv[1:])

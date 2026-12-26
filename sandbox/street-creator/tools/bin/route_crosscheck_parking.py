"""Forward-only test of the two internal parking-aisle bends in the service loop."""
from pathlib import Path
import json,sys,math
import numpy as np
import shapely as sp
from swept_vehicle import root,read,Street,RM,unit,normal,swept,length,footprints,WHEELS,AXLE,curve


def trajectory(points,offset):
    out=[]
    headings=[]
    directions=unit(np.diff(points,axis=0))
    radius=RM+.02
    def straight(x,y,u,start,finish):
        d=length(y-x)
        s=np.linspace(0,d,int(np.ceil(d/.025))+1)
        t=s/d
        lateral=start+(finish-start)*(.5-.5*np.cos(np.pi*t))
        rate=(finish-start)*np.pi*np.sin(np.pi*t)/(2*d)
        q=x+s[:,None]*u+lateral[:,None]*normal(u)
        h=unit(u+rate[:,None]*normal(u))
        out.extend(q[1:] if out else q)
        headings.extend(h[1:] if headings else h)
    prev=points[0]
    old=0.
    for j in (1,2):
        q=points[j]
        u,v=directions[j-1:j+1]
        theta=np.arccos(float(np.clip(u@v,-1.,1.)))
        sign=np.sign(u[0]*v[1]-u[1]*v[0])
        d=(radius-offset)*np.tan(theta/2.)
        start=q-d*u
        straight(prev,start,u,old,-sign*offset)
        center=start+(radius-offset)*sign*normal(u)
        angles=np.linspace(0.,theta,int(np.ceil(theta*radius/.025))+1)
        f=np.cos(angles)[:,None]*u+np.sin(angles*sign)[:,None]*normal(u)
        arc=center-sign*normal(f)*radius
        assert np.linalg.norm(arc[0]-out[-1])<.001
        out.extend(arc[1:])
        headings.extend(f[1:])
        prev=q+d*v
        old=-sign*offset
    straight(prev,points[-1],directions[-1],old,0.)
    return np.array(out),np.array(headings)


def check(label):
    x=Street(label,4)
    source=json.loads((root/"records/parkingLoop/place_04.aisles.json").read_bytes())["aisles"][0]
    axis=(np.array(source["points"])-x.origin[[0,2]])*[1,-1]
    asphalt=x.road.union(x.groups["parking_lot"])
    # Same sub-millimetre welding as swept_vehicle.py, before masking solid kerbs.
    drive=asphalt.buffer(.00055,join_style="mitre").buffer(-.00055,join_style="mitre")
    for tag in ["median","curb_top","curb_top_red","sidewalk","curb_ramp","verge","plaza"]:
        if tag in x.groups:drive=drive.difference(x.groups[tag])
    drive=drive.difference(sp.union_all(list(x.posts.values())))
    for b in read(x.folder,"props")["parking_bays"]:
        if b["kind"]!="DrivewayPad":drive=drive.difference(sp.Polygon(b["polygon_xy"]))
    sp.prepare(drive)
    # Continue the last stretch into the separately verified exit motion.
    exit_arc=next(a for a in x.arc if a["legal"] and x.lanes[a["from_lane_id"]]["way_id"]==source["from_way"]
                  and x.lanes[a["to_lane_id"]]["way_id"]==source["to_way"])
    a,b,u,v=x.motion(exit_arc)
    reference=json.loads((root/f"logs/route-crosscheck-{label}-04.json").read_text())["motions"]
    link=next(r for r in reference if r["id"]==str(exit_arc["id"]))
    assert link["method"]=="cubic"
    movement=link["trajectory"]
    lead,runout=movement["rear_offsets"]
    assert np.linalg.norm(a-axis[-1])<1.5
    assert abs(np.dot(u,unit(axis[-1]-axis[-2]))-1.)<.001
    axis[-1]=a-u*lead
    arrival=x.paths[exit_arc["to_lane_id"]]
    end=sp.LineString(arrival).interpolate(min(-runout,sp.LineString(arrival).length))
    q,t,k=curve(axis[-1],np.asarray(end.coords[0]),u,v,np.array([movement["handles"]]),501)
    assert np.max(abs(k))<=1./RM
    for offset in [.65,.7,.75,.8,.9]:
        p,h=trajectory(axis,offset)
        p=np.vstack([p,q[0,1:]])
        h=np.vstack([h,t[0,1:]])
        turn=np.linalg.norm(np.diff(h,axis=0),axis=1)/length(np.diff(p,axis=0))
        assert turn.max()<1./RM
        area=swept(p,h)
        banks=area.difference(drive)
        actual=area.difference(asphalt)
        tyre=[sp.LineString(q).difference(drive).length for q in footprints(p,h,WHEELS).transpose(1,0,2)]
        print("offset",offset,"sweep excess m²",banks.area,"original seam loss m²",actual.area,"tyres",tyre)
        if banks.area>0. or max(tyre)>0.:continue
        result=dict(label=label,site=4,source=source["way_id"],posts_checked=len(x.posts),
             rear_axle_path_m=p.tolist(),headings=h.tolist(),minimum_radius_m=float(1./turn.max()),
             total_m=float(length(np.diff(p,axis=0)).sum()),outer_offset_m=offset,
             surface_scope="Off-street parking lot and service aisle, excluding all curbs and marked bays",
             clearance_m=float(area.distance(drive.boundary)),original_seam_loss_m2=float(actual.area),
             tyre_excess_m=tyre)
        print("PASS",len(p),result["minimum_radius_m"],result["clearance_m"],"length",result["total_m"])
        target=root/f"logs/route-crosscheck-parking-{label}-04.json"
        target.write_text(json.dumps(result,separators=(",",":"))+"\n")
        break
    print("DONE")


if __name__=="__main__":check(sys.argv[1])

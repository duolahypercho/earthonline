"""Secondary forward-only U-turn check on eo-player's stock hatchback."""
import sys,json,math
import numpy as np
import shapely as sp
from swept_vehicle import Street,root,unit,normal,footprints,length
from route_crosscheck_reversal import candidates,path

REAR=-1.39
WHEELBASE=2.56
WIDTH=1.75
BODY=np.array([[2.03-REAR,WIDTH/2],[2.03-REAR,-WIDTH/2],[-2.03-REAR,-WIDTH/2],[-2.03-REAR,WIDTH/2]])
RADIUS=math.sqrt(((34.4*.3048-.185)/2)**2-WHEELBASE**2)-1.53/2


def poses(x, lane, incoming):
    line=sp.LineString(x.paths[lane["id"]])
    for ds in np.unique(np.minimum(line.length,[0.,.2,.35,.5,.7,1.,1.5,2.,3.,5.,7.,9.])):
        s=line.length-ds if incoming else ds
        p=np.array(line.interpolate(s).coords[0])
        h=unit(np.array(line.interpolate(min(line.length,s+.1)).coords[0])-np.array(line.interpolate(max(0.,s-.1)).coords[0]))
        for lateral in [0.,.25,-.25,.5,-.5,.75,-.75,1.,-1.,1.25,-1.25,1.5,-1.5]:
            if abs(lateral)+WIDTH/2>lane["width_m"]/2:continue
            q=p+normal(h)*lateral
            if sp.covers(x.allowed,sp.Polygon(footprints(q,h,BODY))):
                yield q,h,float(ds),lateral


def fit(x,arc):
    a,b=(x.lanes[arc[k]] for k in ("from_lane_id","to_lane_id"))
    start=list(poses(x,a,True))
    end=list(poses(x,b,False))
    for radius in np.r_[RADIUS+.005,np.arange(3.8,5.6,.2),6.,7.,8.]:
        if radius<RADIUS:continue
        for q,u,sd,sl in start:
            for r,v,ed,el in end:
                for sign in [-1,1]:
                    for parts in candidates(q,r,u,v,radius,sign):
                        if any(t is not None and abs(t)>math.pi*1.43 for _,_,t in parts):continue
                        z,h=path(parts,radius,.85)
                        if not sp.covers(x.allowed,sp.points(footprints(z,h,BODY).reshape(-1,2))).all():continue
                        z,h=path(parts,radius,.025)
                        rectangles=footprints(z,h,BODY)
                        sweep=sp.union_all(sp.convex_hull(sp.multipoints(np.concatenate((rectangles[:-1],rectangles[1:]),axis=1))))
                        if not sp.covers(x.allowed,sweep):continue
                        return dict(radius_m=float(radius),entry_m=sd,exit_m=ed,offsets_m=[sl,el],minimum_clearance_m=float(sweep.distance(x.allowed.boundary)),
                                    axle_xy=z.tolist(),heading_xy=h.tolist())
    return None


def check(label,site):
    x=Street(label,site)
    file=root/f"logs/route-crosscheck-{label}-{site:02}.json"
    data=json.loads(file.read_bytes())
    out={}
    for rec in data["motions"]:
        if rec["status"]!="unresolved" or rec["movement"]!="UTurn":continue
        a=next(q for q in x.arc if q["id"]==int(rec["id"]))
        result=fit(x,a)
        out[rec["id"]]=result
        print(site,rec["id"],rec["inbound"],rec["outbound"],None if result is None else {k:v for k,v in result.items() if not k.endswith("_xy")},flush=True)
    target=root/f"logs/route-crosscheck-{MODEL.lower()}-{label}-{site:02}.json"
    target.write_text(json.dumps(dict(model=MODEL,min_radius_m=RADIUS,body_m=[float(np.ptp(BODY[:,0])),WIDTH],turns=out),separators=(",",":"))+"\n")


MODEL="HATCH"
if __name__=="__main__":
    if "--sedan" in sys.argv or "--fleet" in sys.argv:
        from swept_vehicle import BODY,WIDTH,RM
        if "--fleet" in sys.argv:
            MODEL="FleetSedan"
            RADIUS=math.sqrt(((37.6*.3048-.215)/2)**2-2.82**2)-1.58/2
            sys.argv.remove("--fleet")
        else:
            MODEL="SEDAN"
            RADIUS=RM
            sys.argv.remove("--sedan")
    for s in sys.argv[2:]:check(sys.argv[1],int(s))
    print("DONE")

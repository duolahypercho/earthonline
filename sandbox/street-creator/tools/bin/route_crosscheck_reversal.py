"""Check whether near-reversals have a forward-only path at the actual wheel lock.

Search common-tangent circular paths for rear axle, then certify the entire
vehicle sweep against exported road triangles, raised features and posts.
"""
import argparse, json
from math import cos,sin,acos,asin,pi
import numpy as np
import shapely as sp
from swept_vehicle import Street, RM, footprints, normal, unit, length, swept, root


def turn(a,b,s):
    return (s*(b-a))%(2*pi)


def angle(u):
    return np.arctan2(u[...,1],u[...,0])


def candidates(start, end, ua, ub, rad, sign):
    # Circle centres on the prescribed left/right side of each endpoint.
    c0 = start + sign*rad*normal(ua)
    c1 = end + sign*rad*normal(ub)
    delta = c1-c0
    span = length(delta)
    base = angle(delta)
    sa = angle(start-c0)
    sb = angle(end-c1)
    if span < 1.e-8:
        return
    # Straight common tangent between same-direction circles.
    v = unit(delta)
    a,b = c0-sign*rad*normal(v),c1-sign*rad*normal(v)
    yield [(c0,sa,turn(sa,angle(a-c0),sign)*sign),
           (a,b,None),
           (c1,angle(b-c1),turn(angle(b-c1),sb,sign)*sign)]
    # Internal tangent between circles turning in opposite directions.
    opposite = end - sign*rad*normal(ub)
    between = opposite - c0
    distance = length(between)
    if distance > 2.*rad:
        tangent = angle(between) + sign*asin(2.*rad/distance)
        v = np.array([cos(tangent),sin(tangent)])
        a,b = c0-sign*rad*normal(v),opposite+sign*rad*normal(v)
        yield [(c0,sa,turn(sa,angle(a-c0),sign)*sign),
               (a,b,None),
               (opposite,angle(b-opposite),-turn(angle(b-opposite),angle(end-opposite),-sign)*sign)]
    # A middle turn of opposite sign for very tightly spaced headings.
    if span <= 4.*rad:
        for shift in (-1.,1.):
            theta = base+shift*acos(span/(4.*rad))
            cm = c0+2*rad*np.array([cos(theta),sin(theta)])
            a,b = (c0+cm)/2.,(c1+cm)/2.
            yield [(c0,sa,turn(sa,angle(a-c0),sign)*sign),
                   (cm,angle(a-cm),-turn(angle(a-cm),angle(b-cm),-sign)*sign),
                   (c1,angle(b-c1),turn(angle(b-c1),sb,sign)*sign)]


def path(parts,rad,step):
    p,h=[],[]
    for c,a,t in parts:
        if t is None:
            n=max(2,int(np.ceil(length(a-c)/step))+1)
            v=np.linspace(c,a,n)
            w=np.repeat(unit(a-c)[None,:],n,axis=0)
        else:
            n=max(2,int(np.ceil(abs(t)*rad/step))+1)
            th=np.linspace(a,a+t,n)
            v=c+rad*np.column_stack([np.cos(th),np.sin(th)])
            w=np.sign(t)*np.column_stack([-np.sin(th),np.cos(th)])
        if len(p):v,w=v[1:],w[1:]
        p.extend(v)
        h.extend(w)
    return np.asarray(p),np.asarray(h)
def feasible(x, arc, lane_window=False):
    start,end,ua,ub = x.motion(arc)
    # Rear axle stations travel along the two adjacent lanes.
    sline=sp.LineString(x.paths[arc["from_lane_id"]])
    eline=sp.LineString(x.paths[arc["to_lane_id"]])
    def sample(line, value):
        s=min(max(0.,value),line.length)
        p=np.array(line.interpolate(s).coords[0])
        v=np.array(line.interpolate(min(line.length,s+.1)).coords[0])-np.array(line.interpolate(max(0.,s-.1)).coords[0])
        return p,unit(v)
    stations=[0.,1.355,3.,6.,9.,12.,18.]
    if lane_window and sline.length<4.:
        incoming=[a for a in x.arc if a["legal"] and a["to_lane_id"]==arc["from_lane_id"]]
        if len(incoming)==1 and incoming[0]["movement"]=="Through":
            prev=incoming[0]
            src=x.lanes[prev["from_lane_id"]]
            prior=x.lanes[arc["from_lane_id"]]
            same_mode=prior["kind"]==src["kind"] or {prior["kind"],src["kind"]}=={"Travel","TurnOnly"}
            if same_mode and prior["level_id"]==src["level_id"]:
                full=np.vstack((x.paths[src["id"]][:-1],x.local(prev["points_3d"])[:-1],x.paths[prior["id"]]))
                sline=sp.LineString(full)
                stations=[0.,1.355,3.,4.,6.,9.,12.,18.]
    if lane_window and eline.length<4.:
        # Only extend an exceptionally short receiving lane into an
        # unambiguous through continuation. Never borrow a different turn.
        outgoing=[a for a in x.arc if a["legal"] and a["from_lane_id"]==arc["to_lane_id"]]
        if len(outgoing)==1 and outgoing[0]["movement"]=="Through":
            nxt=outgoing[0]
            dst=x.lanes[nxt["to_lane_id"]]
            prior=x.lanes[arc["to_lane_id"]]
            if prior["kind"]==dst["kind"] and prior["level_id"]==dst["level_id"]:
                full=np.vstack((x.paths[prior["id"]][:-1],x.local(nxt["points_3d"])[:-1],x.paths[dst["id"]]))
                eline=sp.LineString(full)
                stations=[0.,1.355,3.,4.,6.,9.,12.,18.]
    begin=[sample(sline,sline.length-k) for k in stations if k <= sline.length+.001]
    finish=[sample(eline,k) for k in stations if k <= eline.length+.001]
    extra=[]
    if lane_window:
        # A rear axle may return along a receiving lane before it centers.
        # This certifies only the alternative within-lane motion. Keep each
        # body and its approach within the actual cross-section, with no
        # assumption that the vehicle can stray into an adjacent lane.
        lane=x.lanes[arc["to_lane_id"]]
        margin=max(0.,lane["width_m"]/2.-.92)
        for offset in (.15,-.15,.25,-.25,.5,-.5):
            if abs(offset)>margin:continue
            for k in (4.,5.,6.,9.):
                if k>eline.length:continue
                p,d=sample(eline,k)
                extra.append((p+offset*normal(d),d,offset))
    nominal=[(p,d,0.) for p,d in finish]
    base=[(p,d,0.) for p,d in begin]
    shifted=[]
    if lane_window:
        inlet=x.lanes[arc["from_lane_id"]]
        for offset in (.5,-.5,.25,-.25):
            if abs(offset)>.5*inlet["width_m"]-.92:continue
            for station in (9.,5.,3.):
                if station>sline.length:continue
                p,d=sample(sline,sline.length-station)
                shifted.append((p+offset*normal(d),d,offset))
        for offset in (.5,-.5,.25,-.25):
            if abs(offset)>.5*lane["width_m"]-.92:continue
            for station in (1.,1.355,2.):
                if station>eline.length:continue
                p,d=sample(eline,station)
                extra.append((p+offset*normal(d),d,offset))
    best=None
    for entries,exits in ((base,nominal),(base,extra),(shifted,extra)):
        for rad in [RM+.005,5.5,6.,7.,8.]:
            for a,da,entry in entries:
                for b,db,offset in exits:
                    for sign in [1,-1]:
                        for parts in candidates(a,b,da,db,rad,sign):
                            if any(val is not None and abs(val)>pi*1.43 for _,_,val in parts):
                                continue
                            pp,h=path(parts,rad,.6)
                            if length(pp[-1]-b)>.001:continue
                            rect=footprints(pp,h)
                            if not np.all(sp.contains_xy(x.allowed,rect[...,0],rect[...,1])):continue
                            pp,h=path(parts,rad,.05)
                            area=swept(pp,h)
                            if not sp.covers(x.allowed,area):continue
                            trial=dict(radius=round(rad,3),length=round(float(length(np.diff(pp,axis=0)).sum()),3),
                                       clearance=round(area.distance(x.allowed.boundary),4),
                                       direction=sign,steps=np.round([length(a-start),length(b-end)],3).tolist(),
                                       entry_offset=entry,exit_offset=offset,bounds=np.round(area.bounds,3).tolist())
                            if best is None or trial["clearance"]>best["clearance"]:
                                best=trial
                            if best["clearance"]>=.08:return best
    return best


def audit(label, site, all_reversals=False, lane_window=False):
    x=Street(label,site)
    arcs={str(a["id"]):a for a in x.arc}
    if all_reversals:
        negatives=[i for i,a in arcs.items() if a["legal"] and np.dot(*x.motion(a)[2:])<-.75]
    else:
        proof=root/"logs"/f"sedan-{label}-{site:02}.json"
        if not proof.exists():
            raise FileNotFoundError(f"Run swept_vehicle.py {label} {site} --fast first")
        negatives=[a["id"] for a in json.loads(proof.read_text()) if "path" not in a]
    supported=0
    for i in negatives:
        arc=arcs[i]
        a,b=x.lanes[arc["from_lane_id"]],x.lanes[arc["to_lane_id"]]
        if not arc["legal"] or any(l["kind"] in ("BikeOnly","Tramway","TwoWayLeftTurn") for l in (a,b)):
            continue
        result=feasible(x,arc,lane_window)
        supported+=result is not None
        print(site,i,a["way_id"],b["way_id"],arc["movement"],result,flush=True)
    print(site,"certified additional",supported,"of",len(negatives),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("sites",nargs="+",type=int)
    parser.add_argument("--all-reversals",action="store_true")
    parser.add_argument("--lane-window",action="store_true")
    args=parser.parse_args()
    for site in args.sites:
        audit(args.label,site,args.all_reversals,args.lane_window)

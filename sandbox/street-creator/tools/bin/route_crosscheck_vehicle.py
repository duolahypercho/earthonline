"""Recheck physically reachable sedan movements on exported street patches.

Uses previous verified trajectories only when endpoints and lane identity are
unchanged. Every accepted trajectory receives a fresh full-envelope check.
Separate body feasibility, mapped access, and unresolved solver negatives.
"""
from collections import Counter
import argparse
import json
from pathlib import Path
import numpy as np
import shapely as sp
from swept_vehicle import Street, read, root, length, unit, swept, footprints, curve, RM
from route_crosscheck_reversal import feasible
from route_crosscheck_sweep import solve

def inspect_path(x,arc,p,h):
    # Every old candidate is independently re-swept, including current posts.
    p=np.asarray(p)
    h=np.asarray(h)
    if len(p)<2 or p.shape!=h.shape or not np.isfinite(p).all() or not np.isfinite(h).all():
        return None
    if not np.allclose(length(h),1,atol=1e-4):return None
    q,r,u,v=x.motion(arc)
    start=sp.LineString(x.paths[arc["from_lane_id"]])
    end=sp.LineString(x.paths[arc["to_lane_id"]])
    # Some previous candidates stop one rear-axle offset before the exit.
    # Validate those against the straight lead at the entry to the lane.
    near=sp.union_all([end,sp.LineString([r-2.82*v,r])])
    if start.distance(sp.Point(p[0]))>.001 or near.distance(sp.Point(p[-1]))>.001:return None
    if np.dot(h[0],u)<.85 or np.dot(h[-1],v)<.85:return None
    if np.max(length(np.diff(p,axis=0)))>.20:return None
    if not np.all(sp.contains_xy(x.allowed, footprints(p[::5],h[::5])[...,0],footprints(p[::5],h[::5])[...,1])):return None
    area=swept(p,h)
    if not sp.covers(x.allowed,area):return None
    if area.distance(sp.Point(0.,0.))>x.radius+5.:return None
    return round(float(area.distance(x.allowed.boundary)),5)

def transfer(x,arc,base,record):
    if not record or "path" not in record or record.get("max_steer",1.)>.500001:
        return None
    frm=arc["from_lane_id"]; dst=arc["to_lane_id"]
    if frm not in base or dst not in base:return None
    for lid in (frm,dst):
        old=base[lid]; new=x.lanes[lid]
        if any(old[k]!=new[k] for k in ("way_id","kind","direction","centerline_3d")):return None
    margin=inspect_path(x,arc,record["path"],record["tangent"])
    if margin is None:return None
    return dict(clearance=margin,radius=record["min_radius"],rear_offsets=record["rear_offsets"],handles=record["handles"])

def fast_cubic(x,arc):
    # A local straight-through case can be proved with one cubic before
    # spending time on the larger search. The axes are from the current lanes.
    a,b,va,vb=x.motion(arc)
    span=length(b-a)
    if span<.02:return None
    ratios=np.array([[.35,.2],[.333,.333],[.3,.3],[.4,.4],[.5,.5],[.25,.25],[.15,.4],[.5,.2]])
    z,h,k=curve(a,b,va,vb,span*ratios,65)
    good=np.flatnonzero(np.max(abs(k),axis=1)<=1./RM)
    for i in good:
        body=footprints(z[i,::3],h[i,::3])
        if not np.all(sp.contains_xy(x.allowed,body[...,0],body[...,1])):continue
        p,d,j=curve(a,b,va,vb,span*ratios[[i]],max(200,int(span*18)))
        if np.max(abs(j))>1./RM:continue
        margin=inspect_path(x,arc,p[0],d[0])
        if margin is not None:
            return dict(radius=round(float(1./max(np.max(abs(j)),1.e-9)),4),clearance=margin,handles=(span*ratios[i]).tolist())
    return None

def terminal(x,arc,net):
    dest=x.lanes[arc["to_lane_id"]]
    if any(a["legal"] and a["from_lane_id"]==dest["id"] for a in x.arc):return None
    lane=x.paths[dest["id"]]
    span=float(length(np.diff(lane,axis=0)).sum())
    c=next(c for c in net["corridors"] if c["id"]==dest["corridor_id"])
    cluster=net["clusters"][c["end_cluster" if dest["direction"]>0 else "start_cluster"]]
    arms=[net["corridors"][leg["corridor_idx"]] for leg in cluster["legs"] if leg["corridor_idx"]!=c_index(net,c)]
    if len(arms)==0:kind="dead_end"
    elif all(a["highway"] in {"cycleway","footway","pedestrian","path","steps"} for a in arms):kind="nonmotor_boundary"
    elif all(a["oneway"]!="Both" for a in arms):kind="inbound_only"
    else:kind="unjoined"
    return dict(kind=kind,runout=round(span,3),other_ways=[w for a in arms for w in a["source_way_ids"]])

def c_index(net,c):
    return next(i for i,t in enumerate(net["corridors"]) if t["id"]==c["id"])
def refine(label,site):
    path=root/"logs"/f"route-crosscheck-{label}-{site:02}.json"
    payload=json.loads(path.read_text())
    narrow=[r for r in payload["motions"] if r["status"]=="certified" and r["trajectory"]["clearance"]<.1]
    if not narrow:return
    x=Street(label,site)
    arcs={str(a["id"]):a for a in x.arc}
    for record in narrow:
        a=arcs[record["id"]]
        candidate=x.find(a,False)
        if not candidate or candidate["clearance"]<=record["trajectory"]["clearance"]:continue
        margin=inspect_path(x,a,candidate["path"],candidate["tangent"])
        if margin is None or margin<=record["trajectory"]["clearance"]:continue
        print(site,record["id"],"clearance",record["trajectory"]["clearance"],"→",margin)
        record["method"]="refined_cubic"
        record["trajectory"]={k:candidate[k] for k in ("min_radius","handles","rear_offsets")}
        record["trajectory"]["clearance"]=margin
    path.write_text(json.dumps(payload,separators=(",",":"),allow_nan=False))

def audit(label,site,allow_reuse=True):
    x=Street(label,site)
    net=read(x.folder,"network")
    baseline="crossRefit" if site==1 else "calibrated"
    cached=root/"logs"/f"sedan-{baseline}-{site:02}.json"
    old_lanes={}
    previous={}
    if allow_reuse and cached.exists():
        gp=read(root/f"check/{baseline}/place_{site:02}","contract")["traffic_graph"]
        old_lanes={l["id"]:l for l in gp["lanes"]}
        previous={int(r["id"]):r for r in json.loads(cached.read_bytes())}
    results=[]
    for arc in x.arc:
        if not arc["legal"]:continue
        f,b=x.lanes[arc["from_lane_id"]],x.lanes[arc["to_lane_id"]]
        if any(l["level_id"]!=0 or l["kind"] in ("BikeOnly","Tramway","TwoWayLeftTurn","Rail","LightRail") for l in (f,b)):
            continue
        line=sp.LineString(x.local(arc["points_3d"]))
        if line.distance(sp.Point(0.,0.))>x.radius:continue
        is_bus="BusOnly" in (f["kind"],b["kind"])
        record=dict(id=str(arc["id"]),inbound=f["way_id"],outbound=b["way_id"],
                    mode="bus_only" if is_bus else "motor",movement=arc["movement"],
                    terminal=terminal(x,arc,net),
                    start=np.round(x.motion(arc)[0],4).tolist(),end=np.round(x.motion(arc)[1],4).tolist(),
                    center_clearance=round(float(line.distance(x.allowed.boundary)),5),
                    point_join=line.length<1.e-6)
        result=transfer(x,arc,old_lanes,previous.get(arc["id"]))
        step="rechecked_cubic"
        if result is None:
            result=fast_cubic(x,arc)
            step="axis_cubic"
        if result is None and record["point_join"]:
            p,b0,u,v=x.motion(arc)
            z=np.linspace(p-u*2.,b0+v*2.,101)
            h=unit(np.gradient(z,axis=0))
            area=swept(z,h)
            if np.dot(u,v)>.9999 and sp.covers(x.allowed,area):
                result=dict(clearance=round(float(area.distance(x.allowed.boundary)),5))
                step="continuous_straight"
        if result is None:
            candidate=x.find(arc,False)
            if candidate:
                result={k:candidate[k] for k in ("min_radius","clearance","handles","rear_offsets")}
                step="cubic"
        if result is None:
            result=feasible(x,arc,True)
            step="circular"
        if result is None:
            result=solve(x,arc)
            step="offset_polynomial"
        if result is not None:
            record.update(status="certified",method=step,trajectory=result)
        else:
            record.update(status="unresolved",method=None)
            p,q,u,v=x.motion(arc)
            record["entry_footprint_unsupported_m2"]=round(float(sp.Polygon(footprints(p,u)).difference(x.allowed).area),5)
            record["exit_footprint_unsupported_m2"]=round(float(sp.Polygon(footprints(q,v)).difference(x.allowed).area),5)
            record["heading_change_deg"]=round(float(np.degrees(np.arccos(np.clip(np.dot(u,v),-1.,1.)))),3)
            if record["terminal"] and record["terminal"]["runout"]<4.85:
                record["cause"]="short_terminal"
            elif arc["movement"]=="UTurn":
                record["cause"]="unresolved_reversal"
            else:
                record["cause"]="unresolved_turn"
        results.append(record)
    proof=root/"logs"/f"route-crosscheck-{label}-{site:02}.json"
    payload=dict(site=site,label=label,nominal_radius_m=x.radius,vehicle="4.85 x 1.84 m sedan",min_turn_m=RM,
                 motions=results)
    proof.write_text(json.dumps(payload,separators=(",",":"),allow_nan=False))
    failures=[r for r in results if r["status"]!="certified"]
    print(site,len(results)-len(failures),"/",len(results),"methods",dict(Counter(r["method"] for r in results)),flush=True)
    for r in failures:
        print(" ",r["id"],r["inbound"],r["outbound"],r["movement"],r["cause"],
              r["entry_footprint_unsupported_m2"],r["exit_footprint_unsupported_m2"],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("sites",nargs="+",type=int)
    parser.add_argument("--fresh",action="store_true")
    parser.add_argument("--refine",action="store_true")
    args=parser.parse_args()
    for site in args.sites:
        if args.refine:refine(args.label,site)
        else:audit(args.label,site,not args.fresh)

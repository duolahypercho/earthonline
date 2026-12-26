"""Deterministic, CPU-only replay of the three tight forward U-turns.
Model dimensions come from the sandbox eo-player source, not tuned path inputs.
"""
import json,hashlib,math,re,sys
from pathlib import Path
import numpy as np
import shapely as sp
from swept_vehicle import Street,root,unit,length,normal,footprints

CASES=[
    (3,"armReady",7382737663179234845),
    (3,"armReady",12190034146412972811),
    (5,"joinedFronts",515467836222444906),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spec():
    fleet=root/"native/eo-player/src/vehicle/fleet.rs"
    catalogue=root/"native/eo-player/src/vehicle.rs"
    source=fleet.read_text()
    default=catalogue.read_text().split("pub fn sedan() -> Self {",1)[1].split("pub fn",1)[0]
    def value(s,key):
        return float(re.search(r"\b"+key+r":\s*(-?[\d.]+)",s)[1])
    def array(s,key):
        return [float(x)for x in re.search(r"\b"+key+r":\s*\[([^\]]+)\]",s)[1].split(",")]
    profiles={}
    for name,model in [("HATCH","Hatchback"),("SEDAN","Sedan")]:
        config=source.split(f"const {name}: Powertrain = Powertrain {{",1)[1].split("};",1)[0]
        body=array(config,"body_m")
        wheels=array(config,"wheels_m")
        radius,front,rear,tf,tr=wheels
        wheelbase=front-rear
        circle=value(config,"turning_circle_ft")
        tire=value(config,"front_tire_width_m")
        rear_radius=math.sqrt(((circle*.3048-tire)/2.)**2-wheelbase**2)-tf/2.
        profiles[model]=dict(body=body,wheels=wheels,wheelbase_m=wheelbase,
            min_rear_radius_m=rear_radius,max_steer_rad=math.atan2(wheelbase,rear_radius),
            turning_circle_ft=circle,front_tire_width_m=tire,
            source=str(fleet.relative_to(root)),source_sha256=sha(fleet),definition=name)
    dims=[value(default,key)for key in ["length","width","height"]]
    wheels=[value(default,key)for key in ["wheel_radius","front_axle_z","rear_axle_z","track_front","track_rear"]]
    assert dims==profiles["Sedan"]["body"] and wheels==profiles["Sedan"]["wheels"]
    wheelbase=value(default,"wheelbase")
    lock=value(default,"max_steer_rad")
    profiles["CatalogueSedan"]=dict(body=dims,wheels=wheels,wheelbase_m=wheelbase,
            min_rear_radius_m=wheelbase/math.tan(lock),max_steer_rad=lock,
            source=str(catalogue.relative_to(root)),source_sha256=sha(catalogue),definition="VehicleSpec::sedan")
    return profiles


def fits(envelope,profile):
    a,b,c=profile["body"]
    return (a<=envelope["max_length_m"] and b<=envelope["max_width_m"]
            and c<=envelope["max_height_m"] and profile["min_rear_radius_m"]<=envelope["min_turn_radius_m"])


def replay(x,arc,profile,record):
    p=np.asarray(record["axle_xy"])
    h=np.asarray(record["heading_xy"])
    assert p.shape==h.shape and p.ndim==2 and p.shape[1]==2
    assert np.max(abs(length(h)-1.))<1e-9
    steps=np.diff(p,axis=0)
    ds=length(steps)
    assert np.min(ds)>0. and np.max(ds)<=.025001
    assert np.min(np.sum(unit(steps)*h[:-1],axis=1))>.99999
    curvature=length(np.diff(h,axis=0))/ds
    radius=1./np.max(curvature)
    assert radius>=profile["min_rear_radius_m"]
    steering=math.atan(profile["wheelbase_m"]/radius)
    assert steering<=profile["max_steer_rad"]
    length_m,width,_=profile["body"]
    _,front,rear,tf,tr=profile["wheels"]
    nose=length_m/2.-rear
    tail=length_m/2.+rear
    body=np.array([[nose,width/2],[nose,-width/2],[-tail,-width/2],[-tail,width/2]])
    wheels=np.array([[front-rear,tf/2],[front-rear,-tf/2],[0.,tr/2],[0.,-tr/2]])
    rect=footprints(p,h,body)
    area=sp.union_all(sp.convex_hull(sp.multipoints(np.concatenate([rect[1:],rect[:-1]],axis=1))))
    assert sp.covers(x.allowed,area)
    clearance=float(area.distance(x.allowed.boundary))
    assert clearance>0. and abs(clearance-record["minimum_clearance_m"])<.000001
    tyres=[float(sp.LineString(v).difference(x.allowed).length)for v in footprints(p,h,wheels).transpose(1,0,2)]
    assert max(tyres)==0.
    offsets=[]
    for i,k in [(0,"from_lane_id"),(-1,"to_lane_id")]:
        lane=x.lanes[arc[k]]
        line=sp.LineString(x.paths[arc[k]])
        d=line.distance(sp.Point(p[i]))
        assert d<=lane["width_m"]/2.-width/2.+.000001
        offsets.append(round(float(d),6))
    return dict(samples=len(p),distance_m=float(ds.sum()),min_radius_m=radius,
        steering_deg=math.degrees(steering),clearance_m=clearance,tyre_off_m=tyres,
        endpoint_offsets_m=offsets)


def alternate_exit(x,arc,profile):
    """Rebuild the verified wider sibling without changing the original lane pair."""
    from route_crosscheck_reversal import candidates,path
    from swept_vehicle import swept
    outgoing=x.lanes[arc["to_lane_id"]]
    options=[q for q in x.arc if q["legal"] and q["movement"]=="UTurn"
             and q["from_lane_id"]==arc["from_lane_id"] and q["to_lane_id"]!=arc["to_lane_id"]
             and x.lanes[q["to_lane_id"]]["corridor_id"]==outgoing["corridor_id"]
             and x.lanes[q["to_lane_id"]]["direction"]==outgoing["direction"]]
    if not options:return None
    motions=json.loads((root/f"logs/route-crosscheck-{x.folder.parent.name}-05.json").read_bytes())["motions"]
    for other in options:
        case=next(r for r in motions if r["id"]==str(other["id"]))
        if case["status"]!="certified" or case["method"]!="circular":continue
        trace=case["trajectory"]
        assert trace["entry_offset"]==trace["exit_offset"]==0.
        lead,runout=trace["steps"]
        p,q,u,v=x.motion(other)
        a=p-u*lead
        b=q+v*runout
        radius=profile["min_rear_radius_m"]+.005
        for parts in candidates(a,b,u,v,radius,trace["direction"]):
            if any(t is not None and abs(t)>math.pi*1.43 for _,_,t in parts):continue
            z,h=path(parts,radius,.025)
            area=swept(z,h)
            if not sp.covers(x.allowed,area):continue
            rec=dict(axle_xy=z.tolist(),heading_xy=h.tolist(),minimum_clearance_m=float(area.distance(x.allowed.boundary)))
            proof=replay(x,other,profile,rec)
            proof.update(arc_id=other["id"],to_lane_id=other["to_lane_id"],entry_station_m=lead,exit_station_m=runout,
                         source_permission=True,axle_xy=rec["axle_xy"],heading_xy=rec["heading_xy"])
            return proof
    raise ValueError("No measured alternative passed independent sweep")


def main(label_override=None):
    profiles=spec()
    suffix=f"-{label_override}" if label_override else ""
    catalogue=root/f"logs/route-crosscheck-catalogue{suffix}.json"
    search=json.loads(catalogue.read_bytes())["results"]
    results=[]
    streets={}
    for site,original,turn in CASES:
        label=label_override or original
        if site not in streets:streets[site]=Street(label,site)
        x=streets[site]
        arc=next(a for a in x.arc if a["id"]==turn)
        assert arc["legal"] and arc["movement"]=="UTurn"
        links=[x.lanes[arc[k]]for k in ["from_lane_id","to_lane_id"]]
        assert all(all(fits(entry["envelope"],model)for entry in [arc]+links)for model in profiles.values())
        result=dict(label=label,site=site,arc_id=turn,
            street_sha256=sha(x.folder/"street.glb"),contract_sha256=sha(x.folder/"contract.json"),
            lane_ids=[l["id"]for l in links],source_ways=[l["way_id"]for l in links],
            graph_envelope=arc["envelope"],replay={})
        for model,key in [("Sedan","fleetsedan"),("Hatchback","hatch")]:
            file=root/f"logs/route-crosscheck-{key}-{label}-{site:02}.json"
            rec=json.loads(file.read_bytes())["turns"][str(turn)]
            data=replay(x,arc,profiles[model],rec)
            data.update(path=str(file.relative_to(root)),sha256=sha(file))
            result["replay"][model]=data
            print(site,turn,model,data["samples"],round(data["clearance_m"],6),round(data["min_radius_m"],6))
        fit=search[str(turn)]
        assert fit["street_sha256"]==result["street_sha256"] and fit["contract_sha256"]==result["contract_sha256"]
        assert fit["solution"] is None
        result["CatalogueSedan"]=dict(status="unresolved",graph_envelope_accepts=True,
            evidence="No certified forward path for this lane pair in the finite steering search.",
            search_sha256=sha(catalogue),search_counts={k:fit[k]for k in ("tested","steerable","broad_phase","sample_bound")},
            alternative_receiving_lane=alternate_exit(x,arc,profiles["CatalogueSedan"]))
        results.append(result)
    out=root/f"logs/route-crosscheck-replay{suffix}.json"
    out.write_text(json.dumps(dict(vehicle_specs=profiles,checks=results),sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("DONE",sha(out))


if __name__=="__main__":main(*sys.argv[1:])

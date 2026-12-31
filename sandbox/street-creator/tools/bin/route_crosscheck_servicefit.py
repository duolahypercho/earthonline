"""Fixed directed lane-to-lane fit for a mapped GTFS service movement."""
import sys,json,shutil,hashlib
from pathlib import Path
import numpy as np
import shapely as sp
from route_crosscheck_bus import Street,root,vehicle,sweep,length,unit,footprints
from route_crosscheck_bus_loop import verify_remainder
from route_crosscheck_bus_service import build,sha
from swept_vehicle import curve


def fit(label,name):
    x=Street(label,6)
    old=json.loads((root/"records/joinFit/place_06.service_turns.json").read_text())
    turn=old["turns"][0]
    raw=turn["evidence"]["raw_osm"]
    original=json.loads((root/"records/routedService/place_06.service_turns.json").read_text())
    assert old["feed"]==original["feed"] and raw==original["turns"][0]["evidence"]["raw_osm"]
    assert not any(a["from_lane_id"]==turn["from_lane_id"] and a["to_lane_id"]==turn["to_lane_id"] for a in x.arc)
    assert x.lanes[turn["from_lane_id"]]["role"]=="ThroughOnly"
    a,b,u,v=x.motion(turn)
    record,body,outline,wheels=vehicle()
    distance=length(a-b)
    print("lanes",a,b,"distance",distance,"steer limit",record["wheelbase"],flush=True)
    preferred=[]
    for inset in np.arange(0.,min(6.,distance)+.001,.25):
        p=a-u*inset
        h=np.arange(2.5,distance,.2)
        handles=np.stack(np.meshgrid(h,h),axis=-1).reshape(-1,2)
        pts,tangent,k=curve(p,b,u,v,handles,45)
        steer=np.max(np.abs(k),axis=1)*record["wheelbase"]
        selected=np.flatnonzero(steer<.999)
        if not len(selected):continue
        p1=pts[selected]
        h1=tangent[selected]
        corners=footprints(p1,h1,body)
        ok=sp.contains_xy(x.allowed,corners[...,0],corners[...,1]).all(axis=(1,2))
        for j in selected[ok]:
            preferred.append((abs(steer[j]-.75),inset,handles[j],steer[j]))
    print("coarse candidates",len(preferred),flush=True)
    preferred.sort(key=lambda z:z[0])
    best=None
    for _,inset,h,steer in preferred[:550]:
        pts,tangent,k=curve(a-u*inset,b,u,v,h[None,:],181)
        p,t=pts[0],tangent[0]
        body_fit=sweep(x,p,t,body)
        if body_fit["outside_m2"]!=0:continue
        model=sweep(x,p,t,outline)
        if model["outside_m2"]!=0 or (best and model["clearance_m"]<=best["model"]["clearance_m"]):continue
        tyres=[sp.LineString(q).difference(x.allowed).length for q in footprints(p,t,wheels).transpose(1,0,2)]
        if max(tyres)>0:continue
        best=dict(from_lane=turn["from_lane_id"],to_lane=turn["to_lane_id"],shift=[0.,0.],
                  station=[float(inset),0.],handles=h.tolist(),body=body_fit,model=model,
                  peak_steer_deg=float(np.degrees(np.arctan(np.max(abs(k))*record["wheelbase"]))),
                  tyres_m=tyres,positions=p.tolist(),directions=t.tolist())
        if model["clearance_m"]>.15:break
    if not best:raise ValueError("No fixed-axis turn passes the measured sweep")
    print("first",best["station"],best["handles"],best["body"],best["model"],flush=True)
    best["linked_hypothesis"]=verify_remainder(x,best)
    proof=root/f"logs/route-crosscheck-zoo-loop-{label}.json"
    assert not proof.exists()
    proof.write_text(json.dumps(best,separators=(",",":"),allow_nan=False)+"\n")
    result=build(raw,old["feed"],label)
    dest=root/"records"/name
    dest.mkdir(exist_ok=False)
    for source in ("place_06.json","place_06.stop_controls.json"):
        shutil.copyfile(root/"records/joinFit"/source,dest/source)
    path=dest/"place_06.service_turns.json"
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("DONE",path,sha(path),flush=True)


if __name__=="__main__":fit(*sys.argv[1:])

"""Verify one published service movement using the baked rear-control geometry."""
import json,sys
import numpy as np
from route_crosscheck_bus_loop import verify_remainder
from route_crosscheck_bus import Street,root,vehicle,sweep,length,unit,footprints
from swept_vehicle import read
import shapely as sp


def audit(label):
    x=Street(label,6)
    graph=read(x.folder,"contract")["traffic_graph"]
    service,=graph["service_movements"]
    turn,=[a for a in graph["turn_arcs"] if a["id"]==service["arc_id"]]
    assert not turn["legal"] and turn["movement"]=="Right"
    source,=read(x.folder,"source")["service_turns"]
    assert service["route_id"]==source["route_id"]=="23"
    assert service["shape_id"]==source["shape_id"]=="2352"
    assert service["feed_sha256"]==source["feed_sha256"]
    assert (turn["from_lane_id"],turn["to_lane_id"])==(source["from_lane_id"],source["to_lane_id"])
    a,b,t,d=x.motion(turn)
    q=np.array(service["rear_control_xz"])-x.origin[[0,2]]
    q*=np.array([1,-1])
    assert np.linalg.norm(q[0]-a+t*service["rear_stations_m"][0])<1e-4
    assert np.linalg.norm(q[3]-b)<1e-4
    s=np.linspace(0.,1.,181)[:,None]
    v=1.-s
    p=v**3*q[0]+3*v*v*s*q[1]+3*v*s*s*q[2]+s**3*q[3]
    derivative=3*v*v*(q[1]-q[0])+6*v*s*(q[2]-q[1])+3*s*s*(q[3]-q[2])
    second=6*v*(q[2]-2*q[1]+q[0])+6*s*(q[3]-2*q[2]+q[1])
    k=(derivative[:,0]*second[:,1]-derivative[:,1]*second[:,0])/length(derivative)**3
    h=unit(derivative)
    report,body,outline,wheels=vehicle()
    first=dict(from_lane=turn["from_lane_id"],to_lane=turn["to_lane_id"],
               positions=p.tolist(),directions=h.tolist(),
               peak_steer_deg=float(np.degrees(np.arctan(np.max(abs(k))*report["wheelbase"]))),
               body=sweep(x,p,h,body),model=sweep(x,p,h,outline),
               tyres_m=[sp.LineString(u).difference(x.allowed).length for u in footprints(p,h,wheels).transpose(1,0,2)])
    assert first["body"]["outside_m2"]==first["model"]["outside_m2"]==max(first["tyres_m"])==0.
    assert first["peak_steer_deg"]<45.
    print("arc",turn['id'],"generic vehicle",turn['legal'],"first body",first["body"],"first outline",first["model"])
    full=verify_remainder(x,first)
    result=dict(label=label,service=service,first=first,linked=full)
    (root/f"logs/route-crosscheck-zoo-loop-{label}.json").write_text(json.dumps(result,separators=(",",":"))+"\n")
    print("DONE")

if __name__=="__main__":audit(sys.argv[1])

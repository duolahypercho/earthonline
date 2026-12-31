"""Explore the GTFS 23 zoo loop's unmodeled first right as a physical hypothesis.
No implicit access grant. Check the actual asphalt, bike lane and adjacent banks.
"""
import sys, json, math
import numpy as np
import shapely as sp
from route_crosscheck_bus import *
from swept_vehicle import curve as cubic


def probe(x,target,choice):
    road=x.allowed
    record,body,outline,wheels=vehicle()
    a,b,va,vb=x.motion(dict(from_lane_id=choice,to_lane_id=target))
    start=x.paths[choice]
    end=x.paths[target]
    tests=[]
    for shift_a in (0.,.3,-.3,.45,-.45):
        for shift_b in (0.,.3,-.3,.45,-.45):
            for back in (0.,1.,2.,3.,4.,5.,6.):
                for forward in (0.,1.,2.,3.,4.,6.,8.):
                    p=a+normal(va)*shift_a-va*back
                    q=b+normal(vb)*shift_b+vb*forward
                    span=length(q-p)
                    ratios=np.linspace(.25,.95,15)
                    h=np.stack(np.meshgrid(ratios,ratios),axis=-1).reshape(-1,2)*span
                    v,d,k=cubic(p,q,va,vb,h,37)
                    steer=np.max(np.abs(k),axis=1)*record["wheelbase"]
                    ix=np.flatnonzero(steer<=1.)
                    if not ix.size:continue
                    border=footprints(v[ix,::4],d[ix,::4],np.vstack([body,outline[[0,26,32,34,39]]]))
                    misses=np.count_nonzero(~sp.contains_xy(road,border[...,0],border[...,1]),axis=(1,2))
                    for j in ix[misses==0]:
                        tests.append((steer[j],shift_a,shift_b,back,forward,h[j],p,q))
            if len(tests)>400:break
        if len(tests)>400:break
    tests.sort(key=lambda e:abs(e[0]-.73))
    print("body candidates",len(tests))
    best=None
    for steer,sa,sb,back,forward,h,p,q in tests[:300]:
        v,d,k=cubic(p,q,va,vb,h[None,:],181)
        v,d,k=v[0],d[0],k[0]
        body_fit=sweep(x,v,d,body)
        if body_fit["outside_m2"]!=0.:continue
        outline_fit=sweep(x,v,d,outline)
        if outline_fit["outside_m2"]!=0.:continue
        tyre=[sp.LineString(t).difference(road).length for t in footprints(v,d,wheels).transpose(1,0,2)]
        if max(tyre)>0:continue
        if best and outline_fit["clearance_m"]<=best["model"]["clearance_m"]:continue
        best=dict(from_lane=choice,to_lane=target,shift=[sa,sb],station=[back,forward],handles=h.tolist(),
                  body=body_fit,model=outline_fit,peak_steer_deg=math.degrees(math.atan(steer)),
                  tyres_m=tyre,positions=v.tolist(),directions=d.tolist())
        if outline_fit['clearance_m']>.15:break
    if best:print("Possible",choice,target,best['shift'],best['station'],best['handles'],best['peak_steer_deg'],best['model'])
    return best

def verify_remainder(x,first):
    m=Map(6,x.folder.parent.name)
    # Required directed streets after the first turn are the route's
    # northbound leg, eastbound Wawona, southbound 47th, eastbound Sloat.
    ids=[first["to_lane"]]
    for way,role in (("48435286",None),("255351747",None),("255351747",None),
                     ("257593329","ThroughLeft"),("225840336","ThroughLeft")):
        options=[j for j in m.arcs[ids[-1]] if m.lanes[j]["way_id"]==way and
                 (role is None or m.lanes[j]["role"]==role)]
        if len(options)!=1:raise ValueError((way,role,options))
        ids.append(options[0])
    line=np.vstack([m.path[ids[0]]]+[p for a,b in zip(ids,ids[1:])for p in (m.arcp[a,b],m.path[b])])
    r,body,outline,wheels=vehicle()
    motion=run(x,line,body,outline,wheels,r)
    p=np.array(motion["path"])
    d=np.array(motion["headings"])
    # Fit the second left-turn exit with a limited, smooth lateral offset.
    profile=np.exp(-.5*(length(p-[10,2])/7.)**2)
    q=p+normal(d)*(profile*-.55)[:,None]
    prev=np.array(first["positions"])
    head=np.array(first["directions"])
    delta=prev[-1]-q[0]
    q=q+delta*np.exp(-.5*(length(q-q[0])/7.)**2)[:,None]
    tangent,k=curve(q,.25)
    assert np.linalg.norm(q[0]-prev[-1])<1e-6
    assert abs(np.arccos(tangent[0]@head[-1]))<.01
    q=np.vstack([prev,q[1:]])
    t=np.vstack([head,tangent[1:]])
    fit=sweep(x,q,t,body)
    model=sweep(x,q,t,outline)
    tyres=[sp.LineString(u).difference(x.allowed).length for u in footprints(q,t,wheels).transpose(1,0,2)]
    steer=max(first["peak_steer_deg"],float(np.degrees(np.arctan(np.max(abs(k))*r["wheelbase"]))))
    adjustment=None
    if model.get("obstacles"):
        # A measured median may narrow the return lane while the approved
        # first turn remains fixed. Preserve that entire bus-only movement.
        bounds=np.asarray(model["obstacles"][0][1])
        pivot=bounds[:2]
        original=q.copy()
        best=None
        for scale in (18.,14.,10.,7.):
            for amount in (-.35,.35,-.5,.5,-.6,.6):
                shift=amount*np.exp(-.5*(length(original-pivot)/scale)**2)
                if np.max(abs(shift[:len(prev)]))>.00001:continue
                candidate=original+normal(t)*(shift[:,None])
                candidate[:len(prev)]=prev
                direction,curvature=curve(candidate,.25)
                direction[:len(head)]=head
                steering=max(first["peak_steer_deg"],float(np.degrees(np.arctan(np.max(abs(curvature[len(prev):]))*r["wheelbase"]))))
                if steering>45.:continue
                test=sweep(x,candidate,direction,outline)
                if test["outside_m2"]!=0. or test["clearance_m"] is None:continue
                if best is not None and test["clearance_m"]<=best[0]:continue
                body_test=sweep(x,candidate,direction,body)
                if body_test["outside_m2"]!=0.:continue
                tracks=[sp.LineString(u).difference(x.allowed).length for u in footprints(candidate,direction,wheels).transpose(1,0,2)]
                if max(tracks)>0.:continue
                best=(test["clearance_m"],candidate,direction,steering,body_test,test,tracks,
                      dict(center=pivot.tolist(),scale=scale,offset_m=amount))
                if test["clearance_m"]>=.1:break
            if best is not None and best[0]>=.1:break
        if best is not None:
            _,q,t,steer,fit,model,tyres,adjustment=best
    assert fit["outside_m2"]==model["outside_m2"]==max(tyres)==0. and steer<=45.
    print("Loop",len(q),"poses",fit,model,tyres,"peak steer",steer)
    return dict(remaining_lanes=ids,body=fit,model=model,tyres_m=tyres,peak_steer_deg=steer,
                adjustment=adjustment,positions=q.tolist(),directions=t.tolist())


if __name__=="__main__":
    label=sys.argv[1] if len(sys.argv)>1 else "facing"
    x=Street(label,6)
    start=next(l["id"] for l in x.lanes.values() if l["way_id"]=="396957154" and l["role"]=="ThroughOnly")
    goal=next(l["id"] for l in x.lanes.values() if l["way_id"]=="397160212" and l["direction"]==-1)
    assert not any(a["from_lane_id"]==start and a["to_lane_id"]==goal for a in x.arc)
    candidate=probe(x,goal,start)
    if candidate:
        candidate["linked_hypothesis"]=verify_remainder(x,candidate)
        path=root/f"logs/route-crosscheck-zoo-loop-{label}.json"
        path.write_text(json.dumps(candidate,separators=(",",":"))+"\n")
    print("DONE",flush=True)

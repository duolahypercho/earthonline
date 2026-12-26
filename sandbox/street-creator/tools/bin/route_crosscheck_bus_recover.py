"""Improve the track of the stock bus without changing GTFS joins or lane authorization."""
import sys,json
import numpy as np
import shapely as sp
from route_crosscheck_bus import Street,root,vehicle,smooth,curve,sweep,length,normal,footprints


def refine(x,r,body,outline,wheels,record):
    f=r["verification"]
    p=np.asarray(f["path"])
    h,k=curve(p,.25)
    if f["model"].get("obstacles"):
        box=np.asarray(f["model"]["obstacles"][0][1])
        center=(box[:2]+box[2:])/2
        pivot=p[np.argmin(length(p-center))]
        changes=[(scale,amount) for scale in (9.,12.,15.,18.)for amount in (.2,-.2,.35,-.35,.45,-.45,.55,-.55,.7,-.7)]
        variants=[(p+normal(h)*(np.exp(-.5*(length(p-pivot)/scale)**2)*amount)[:,None],
                   dict(center=pivot.tolist(),delta=amount,scale=scale)) for scale,amount in changes]
    else:
        variants=[(smooth(p,.25,scale),dict(smoothing_m=scale))for scale in (1.5,2.,2.5,3.,3.5,4.,5.,6.)]
    best=None
    for q,change in variants:
        tangent,k=curve(q,.25)
        angle=float(np.degrees(np.arctan(record["wheelbase"]*np.max(abs(k)))))
        if angle>45.:continue
        rect=footprints(q[::2],tangent[::2],body)
        if not sp.contains_xy(x.allowed,rect[...,0],rect[...,1]).all():continue
        actual=sweep(x,q,tangent,outline)
        if actual["outside_m2"]>0. or (best and actual["clearance_m"]<=best["model"]["clearance_m"]):continue
        fit=sweep(x,q,tangent,body)
        if fit["outside_m2"]!=0.:continue
        contact=[float(sp.LineString(u).difference(x.allowed).length) for u in footprints(q,tangent,wheels).transpose(1,0,2)]
        if max(contact)>0.:continue
        best=dict(f,body=fit,model=actual,tyre_off_m=contact,steering_deg=round(angle,3),
                  adjustment=change,extent=[np.round(q[0],2).tolist(),np.round(q[-1],2).tolist()],
                  length_m=round(float(length(np.diff(q,axis=0)).sum()),2),path=q.tolist(),headings=tangent.tolist())
    return best


def solve(label,site):
    x=Street(label,site)
    file=root/f"logs/route-crosscheck-bus-{label}-{site:02}.json"
    data=json.loads(file.read_text())
    record,body,outline,wheels=vehicle()
    for r in data["traversals"]:
        f=r["verification"]
        if f["steering_deg"]<=45. and f["model"]["outside_m2"]==0. and f["body"]["outside_m2"]==0. and max(f["tyre_off_m"])==0.:continue
        result=refine(x,r,body,outline,wheels,record)
        if result:
            r["verification"]=result
            print("PASS",r["routes"],result["steering_deg"],result["body"],result["model"],result["adjustment"],flush=True)
        else:print("OPEN",r["routes"],r["ways"],flush=True)
    dest=root/f"logs/route-crosscheck-bus-refit-{label}-{site:02}.json"
    dest.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    print("DONE")


if __name__=="__main__":solve(sys.argv[1],int(sys.argv[2]))

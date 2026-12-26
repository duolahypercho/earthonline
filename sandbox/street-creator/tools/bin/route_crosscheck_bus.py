"""Check directed GTFS traversals against actual pavement and measured bus geometry."""
import sys, json, math
from pathlib import Path
import numpy as np
import shapely as sp
from route_crosscheck_bus_map import Map, segment, interpolate
from swept_vehicle import Street, root, unit, length, normal, footprints
sys.path.insert(0,str(root/"bin/plates_review"))
from bus_qa import vehicle, union_sweep


def smooth(q,step,radius):
    n=max(1,int(radius*3/step))
    kernel=np.exp(-.5*(np.arange(-n,n+1)*step/radius)**2)
    kernel/=kernel.sum()
    extra=np.arange(1,n+1)[:,None]
    left=q[0]+extra*(q[0]-q[1])
    right=q[-1]+extra*(q[-1]-q[-2])
    expanded=np.vstack([left[::-1],q,right])
    return np.column_stack([np.convolve(v,kernel,mode='valid') for v in expanded.T])


def curve(q,step):
    tangent=unit(np.gradient(q,axis=0))
    heading=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
    k=np.gradient(heading)/np.maximum(length(np.gradient(q,axis=0)),1.e-6)
    return tangent,k


def sweep(x,p,t,shape):
    rect=footprints(p,t,shape)
    hulls=sp.convex_hull(sp.multipoints(np.concatenate((rect[:-1],rect[1:]),axis=1)))
    hits=sp.covers(x.allowed,hulls)
    if hits.all():return dict(outside_m2=0.,clearance_m=round(float(np.min(sp.distance(x.allowed.boundary,hulls))),5))
    lost=sp.union_all(hulls[~hits]).difference(x.allowed)
    chunks=sorted((g for g in sp.get_parts(lost) if g.area>.0001),key=lambda a:-a.area)
    return dict(outside_m2=round(lost.area,5),clearance_m=None,obstacles=[(round(g.area,4),np.round(g.bounds,2).tolist()) for g in chunks[:4]])


def run(x,line,body,outline,wheels,report):
    span=np.r_[0,np.cumsum(length(np.diff(line,axis=0)))]
    pts=sp.points(line)
    mask=length(line)<=121.
    if not np.any(mask):return None
    vals=span[mask]
    start=max(0.,vals[0]-14.)
    end=min(span[-1],vals[-1]+14.)
    station=np.arange(start,end,.25)
    raw=np.column_stack([np.interp(station,span,v) for v in line.T])
    best=None
    for sigma in (1.8,3.,4.5,6.,8.):
        p=smooth(raw,.25,sigma)
        t,k=curve(p,.25)
        indices=np.flatnonzero(length(p)<=120.)
        if len(indices)<2:continue
        sl=slice(indices[0],indices[-1]+1)
        for lateral in (0.,.20,-.20,.4,-.4):
            a=p+normal(t)*lateral
            d,k=curve(a,.25)
            ap,ad=a[sl],d[sl]
            heading=np.max(np.abs(k[sl]))
            steering=np.degrees(np.arctan(report["wheelbase"]*heading))
            if steering>45. and best is not None and best[0][0]==0:continue
            rect=footprints(ap[::3],ad[::3],body)
            violations=int(np.count_nonzero(~sp.contains_xy(x.allowed,rect[...,0],rect[...,1])))
            check=footprints(ap[::3],ad[::3],np.array([[9.4625,-1.4714],[8.847,1.5383],[9.7045,0],[-2.89,1.28],[-2.89,-1.28]]))
            likely=int(np.count_nonzero(~sp.contains_xy(x.allowed,check[...,0],check[...,1])))
            score=(int(steering>45.),violations,likely,round(steering,2),abs(lateral))
            if best is None or score<best[0]:
                best=score,ap,ad,steering,sigma,lateral
            if violations==0 and likely==0 and steering<=45.:
                test=sweep(x,ap,ad,body)
                if test["outside_m2"]==0. and sweep(x,ap,ad,outline)["outside_m2"]==0.:
                    best=score,ap,ad,steering,sigma,lateral
                    break
        if best is not None and best[0][:3]==(0,0,0):break
    if best is None:return None
    _,p,t,steering,sigma,lateral=best
    fit=sweep(x,p,t,body)
    mesh=sweep(x,p,t,outline)
    adjustment=None
    if mesh.get("obstacles") and fit["outside_m2"]==0.:
        # Try a local smooth lane shift when the body clears but a corner
        # of the model's plan-view hull crosses a bank. Validate the actual
        # hull and tyre tracks again using the final sample path.
        box=np.array(mesh["obstacles"][0][1])
        center=(box[:2]+box[2:])/2
        pivot=p[np.argmin(length(p-center))]
        profile=np.exp(-.5*(length(p-pivot)/11.)**2)
        for delta in (-.2,.2,-.3,.3):
            q=p+normal(t)*(profile*delta)[:,None]
            h,k=curve(q,.25)
            steer=np.degrees(np.arctan(report["wheelbase"]*np.max(abs(k))))
            if steer>45.:continue
            trial=sweep(x,q,h,outline)
            if trial["outside_m2"]!=0.:continue
            adjusted=sweep(x,q,h,body)
            if adjusted["outside_m2"]!=0.:continue
            p,t,steering,mesh,fit=q,h,steer,trial,adjusted
            adjustment=dict(center=pivot.tolist(),delta=delta,scale=11.)
            break
    tracks=footprints(p,t,wheels).transpose(1,0,2)
    contact=[round(float(sp.LineString(a).difference(x.allowed).length),4) for a in tracks]
    return dict(body=fit,model=mesh,tyre_off_m=contact,steering_deg=round(steering,3),
                offset=lateral,smoothing_m=sigma,adjustment=adjustment,extent=[np.round(p[0],2).tolist(),np.round(p[-1],2).tolist()],
                length_m=round(float(length(np.diff(p,axis=0)).sum()),2),
                path=p.tolist(),headings=t.tolist())


def test(site,archive,label=None):
    m=Map(site,label)
    record,body,outline,wheels=vehicle()
    label=m.folder.parent.name
    x=Street(label,site)
    routes=archive["sites"][str(site)]
    done={}
    for ix,item in enumerate(routes):
        for v in segment(item["path"],139.):
            ids,line,offset=m.route(v)
            if not ids:
                print(site,ix,"NO DIRECTED ROUTE",flush=True)
                continue
            if ids in done:
                done[ids]["routes"]=sorted(set(done[ids]["routes"])|set(item["routes"]))
                done[ids]["shapes"]+=item["shapes"]
                continue
            fit=run(x,line,body,outline,wheels,record)
            if fit is None:continue
            if (fit["steering_deg"]>45. or fit["body"]["outside_m2"]!=0.
                    or fit["model"]["outside_m2"]!=0. or max(fit["tyre_off_m"])>0.):
                from route_crosscheck_bus_recover import refine
                alternative=refine(x,dict(verification=fit),body,outline,wheels,record)
                if alternative is not None:
                    fit=alternative
            done[ids]=dict(routes=item["routes"],shapes=item["shapes"],lanes=ids,
                           ways=m.describe(ids),shape_offset_m=offset,verification=fit)
            print(site,ix,item["routes"],"length",fit["length_m"],"steer",fit["steering_deg"],
                  "body/model excess",fit["body"]["outside_m2"],fit["model"]["outside_m2"],
                  "tyres",fit["tyre_off_m"],fit["body"].get("obstacles",[])[:2],flush=True)
    out=root/f"logs/route-crosscheck-bus-{label}-{site:02}.json"
    out.write_text(json.dumps(dict(vehicle=record,site=site,archive_sha256=archive["sha256"],
                                   traversals=list(done.values())),separators=(",",":"))+"\n")


if __name__=="__main__":
    archive=json.loads((root/"logs/route-crosscheck-muni.json").read_bytes())
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("sites",nargs="+",type=int)
    parser.add_argument("--label")
    args=parser.parse_args()
    for site in args.sites:test(site,archive,args.label)
    print("DONE",flush=True)

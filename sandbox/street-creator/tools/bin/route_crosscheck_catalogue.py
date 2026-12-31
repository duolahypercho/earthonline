"""Finite forward-only, tangent-locked quartic/quintic search for narrow U-turns."""
from pathlib import Path
import json,math,sys
import numpy as np
import shapely as sp
from swept_vehicle import Street,root,RM,unit,normal,length,footprints,swept,cross,WHEELS
from route_crosscheck_replay import CASES,spec,sha


def samples(x,lane_id,incoming):
    lane=x.lanes[lane_id]
    margin=lane["width_m"]*.5-.92
    axis=sp.LineString(x.paths[lane_id])
    for d in (0.,.25,.5,1.,2.,3.,4.,6.,8.,10.):
        if d>=axis.length:continue
        s=axis.length-d if incoming else d
        p=np.asarray(axis.interpolate(s).coords[0])
        u=unit(np.asarray(axis.interpolate(min(axis.length,s+.10)).coords[0])-np.asarray(axis.interpolate(max(0.,s-.10)).coords[0]))
        for offset in np.unique(np.r_[0.,np.arange(-margin,margin+.001,.37),margin]):
            q=p+normal(u)*offset
            if sp.covers(x.allowed,sp.Polygon(footprints(q,u))):
                yield q,u,float(d),float(offset)


def curve(a,b,u,v,controls,n):
    m,k,bias,skew=controls.T
    t=np.linspace(0,1,n)[None,:,None]
    s=1.-t
    w=normal(unit(b-a))
    h=a+u*m[:,None]
    j=b-v*k[:,None]
    bias=bias[:,None,None]
    skew=skew[:,None,None]
    stretch=bias+skew*(2.*t-1.)
    c=s**3*a+3.*s**2*t*h[:,None,:]+3.*s*t**2*j[:,None,:]+t**3*b+16.*t**2*s**2*stretch*w
    d=3.*s**2*(h-a)[:,None,:]+6.*s*t*(j-h)[:,None,:]+3.*t**2*(b-j)[:,None,:]
    d+=32.*t*s*(1.-2.*t)*stretch*w+32.*t**2*s**2*skew*w
    a2=6.*s*(j-2.*h+a)[:,None,:]+6.*t*(b-2.*j+h)[:,None,:]
    a2+=32.*(1.-6.*t+6.*t*t)*stretch*w+128.*t*s*(1.-2.*t)*skew*w
    radius=length(d)**3/np.maximum(abs(cross(d,a2)),1.e-12)
    return c,unit(d),radius


def heading_bound(start,end):
    # For a monotone heading change no larger than pi, the forward
    # displacement perpendicular to the initial tangent must be at least
    # R*(1-cos(turn)). This is a necessary condition at sampled stations,
    # not an impossibility proof for all trajectories.
    clearances=[]
    for a,u,_,_ in start:
        for b,v,_,_ in end:
            theta=np.arctan2(cross(u,v),u@v)
            clearance=np.sign(theta)*cross(u,b-a)-RM*(1.-np.cos(theta))
            clearances.append(float(clearance))
    return dict(endpoint_pairs=len(clearances),max_transverse_surplus_m=max(clearances),
                monotone_candidates=sum(z>=0. for z in clearances))


def solve(x,arc):
    start=list(samples(x,arc["from_lane_id"],True))
    end=list(samples(x,arc["to_lane_id"],False))
    rng=np.random.default_rng(3102026)
    controls=rng.uniform([3.5,3.5,-2.4,-1.7],[12.,12.,2.4,1.7],size=(105,4))
    controls=np.vstack([controls,[[6.88,6.88,0.,0.],[7.6,7.6,0.,0.],[8.5,8.5,0.,0.]]])
    checked=0
    steerable=0
    supported=0
    best=None
    for a,u,da,oa in start:
        for b,v,db,ob in end:
            q,t,r=curve(a,b,u,v,controls,31)
            checked+=len(controls)
            valid=np.flatnonzero(np.min(r,axis=1)>RM+.002)
            steerable+=len(valid)
            if len(valid)==0:continue
            rect=footprints(q[valid,::4],t[valid,::4])
            keep=sp.contains_xy(x.allowed,rect[...,0],rect[...,1]).all(axis=(1,2))
            for idx in valid[keep]:
                supported+=1
                p,h,rad=curve(a,b,u,v,controls[idx:idx+1],1001)
                p,h,rad=p[0],h[0],rad[0]
                if np.min(rad)<RM:continue
                area=swept(p,h)
                if not sp.covers(x.allowed,area):continue
                wheels=[sp.LineString(q).difference(x.allowed).length for q in footprints(p,h,WHEELS).transpose(1,0,2)]
                if max(wheels)>0.:continue
                clearance=float(area.distance(x.allowed.boundary))
                best=dict(clearance_m=clearance,minimum_radius_m=float(rad.min()),station_m=[da,db],
                   lane_offsets_m=[oa,ob],controls=controls[idx].tolist(),axle_xy=p.tolist(),heading_xy=h.tolist())
                if best:break
            if best:break
        if best:break
    print(arc["id"],"evaluated",checked,"steerable",steerable,"corners",supported,
           "result",None if best is None else best["clearance_m"],flush=True)
    return dict(tested=checked,steerable=steerable,broad_phase=supported,solution=best,
                sample_bound=heading_bound(start,end))


def main(label_override=None):
    suffix=f"-{label_override}" if label_override else ""
    profile=spec()["CatalogueSedan"]
    assert abs(profile["min_rear_radius_m"]-RM)<1e-8
    cache={}
    results={}
    for i,original,k in CASES:
        label=label_override or original
        if i not in cache:cache[i]=Street(label,i)
        x=cache[i]
        arc=next(p for p in x.arc if p["id"]==k)
        assert arc["legal"] and arc["movement"]=="UTurn"
        results[k]=dict(site=i,label=label,street_sha256=sha(x.folder/"street.glb"),
                      contract_sha256=sha(x.folder/"contract.json"),**solve(x,arc))
    out=root/f"logs/route-crosscheck-catalogue{suffix}.json"
    out.write_text(json.dumps(dict(profile=profile,results=results),separators=(",",":"),allow_nan=False)+"\n")
    print("DONE",sha(out))


if __name__=="__main__":main(*sys.argv[1:])

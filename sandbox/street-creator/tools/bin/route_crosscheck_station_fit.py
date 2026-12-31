"""Retain the accepted Forest Hill bus at two stations and fit its adjoining route."""
import json, sys, math
from pathlib import Path
import numpy as np
import shapely as sp
import cv2
from route_crosscheck_station import Street, vehicle, glb_parts, root, unit, length, sweep, footprints
from route_crosscheck_bus import normal


def lift(s,knots):
    delta=np.diff(knots)
    idx=np.clip(np.searchsorted(knots,s,side="right")-1,0,len(knots)-2)
    t=(s-knots[idx])/delta[idx]
    eye=np.eye(len(knots))
    slope=np.gradient(eye,knots,axis=0)
    # Exact fixed station, heading and stationary lateral derivatives.
    for index in (96,218):
        slope[np.argmin(abs(knots-s[index]))]=0
    basis=(1-3*t*t+2*t**3)[:,None]*eye[idx]+(3*t*t-2*t**3)[:,None]*eye[idx+1]
    basis+=((t-2*t*t+t**3)*delta[idx])[:,None]*slope[idx]+((t**3-t*t)*delta[idx])[:,None]*slope[idx+1]
    derivative=((6*t*t-6*t)/delta[idx])[:,None]*(eye[idx]-eye[idx+1])
    derivative+=(1-4*t+3*t*t)[:,None]*slope[idx]+(3*t*t-2*t)[:,None]*slope[idx+1]
    return basis,derivative


def shape_border(shape,step):
    return np.vstack([np.linspace(a,b,max(2,math.ceil(length(b-a)/step)),endpoint=False)
                      for a,b in zip(shape,np.roll(shape,1,axis=0))])


def fit(label):
    cv2.setNumThreads(1)
    x=Street(label,3)
    report,body,outline,wheels=vehicle()
    d=json.loads((root/"logs/plates_review/full_bus_forestFlags.json").read_text())
    p,h=np.array(d["rear_axles"]),np.array(d["headings"])
    s=np.r_[0,np.cumsum(length(np.diff(p,axis=0)))]
    yaw=np.unwrap(np.arctan2(h[:,1],h[:,0]))
    curve=np.gradient(yaw,s)
    knots=s[[0,12,24,36,51,67,83,96,107,118,132,148,164,184,202,218,244,266,284,301,319,336,351,364,377,391,405,419,434]]
    B,D=lift(s,knots)
    hold=set(np.flatnonzero(np.isin(knots,s[[96,218]])))
    cell=.04
    xmin,ymin=np.floor(p.min(axis=0)-10)
    xmax,ymax=np.ceil(p.max(axis=0)+12)
    xs=np.arange(xmin,xmax,cell)
    ys=np.arange(ymin,ymax,cell)
    mask=sp.contains_xy(x.allowed,xs[None,:],ys[:,None]).astype(np.uint8)
    field=(cv2.distanceTransform(mask,cv2.DIST_L2,5)-cv2.distanceTransform(1-mask,cv2.DIST_L2,5))*cell
    def query(pos):
        ex,ey=(pos[...,0]-xmin)/cell,(pos[...,1]-ymin)/cell
        i=np.floor(ex).astype(int)
        j=np.floor(ey).astype(int)
        ax,ay=ex-i,ey-j
        return ((1-ax)*(1-ay)*field[j,i]+ax*(1-ay)*field[j,i+1]+(1-ax)*ay*field[j+1,i]+ax*ay*field[j+1,i+1])
    def pose(c):
        shift=B@c
        gradient=D@c
        pt=p+normal(h)*shift[:,None]
        direction=unit(h*(1.-curve*shift)[:,None]+normal(h)*gradient[:,None])
        k=np.gradient(np.unwrap(np.arctan2(direction[:,1],direction[:,0])),s)
        return pt,direction,k
    low=np.vstack([f.reshape(-1,3) for n,f in glb_parts()[1] if not n.startswith("Tyre_")])
    low=low[low[:,1]<.36,:][:,[2,0]]-[report["rear_z"],0.]
    low_outline=np.asarray(sp.convex_hull(sp.multipoints(low)).exterior.coords)[:-1]
    edge=shape_border(body,.35)
    # Demand clearance on the conservative contact envelope. Upper mirrors
    # may overhang a curb so their clearance is verified separately in 3D.
    shape=np.vstack([edge,wheels,low_outline])
    def cost(c):
        pt,direction,k=pose(c)
        edge_points=footprints(pt,direction,shape)
        margins=query(edge_points).min(axis=1)
        loss=np.maximum(0.,.13-margins)
        steer=np.maximum(0.,abs(k)-.117)
        return float(20*np.sum(loss**2)+12*loss.max()**2+500*np.sum(steer**2)+.04*np.sum(c**2)+.32*np.sum(np.diff(c)**2))
    c=np.array(json.loads((root/f"logs/route-crosscheck-station-fitted2-{label}-03.json").read_text())["shifts"])
    # Two adjacent knots on the entry bend need to move together to retain
    # clearance at the opposite bank as the overhang sweeps past the lip.
    c[2:4]-=.02
    c[2:6]-=[.10,.17,.14,.1]
    c[12:15]-=[.27,.61,.57]
    for scale in ():
        for it in range(4):
            previous=c.copy()
            for i in range(len(c)):
                if i in hold:continue
                old=c[i]
                candidates=[]
                for z in (old-scale,old,old+scale):
                    if abs(z)>.9:continue
                    c[i]=z
                    candidates.append((cost(c),z))
                c[i]=min(candidates)[1]
            if np.array_equal(previous,c):break
        print("step",scale,"cost",round(cost(c),5),np.round(c,3).tolist(),flush=True)
    pt,heading,k=pose(c)
    for idx in (96,218):
        assert np.array_equal(pt[idx],p[idx])
        heading[idx]=h[idx]
    steering=float(np.degrees(np.arctan(np.max(abs(k))*report["wheelbase"])))
    full=sweep(x,pt,heading,body)
    model=sweep(x,pt,heading,outline)
    low_body=sweep(x,pt,heading,low_outline)
    tire_tracks=footprints(pt,heading,wheels)
    tires=[float(sp.LineString(v).difference(x.allowed).length) for v in tire_tracks.transpose(1,0,2)]
    print("result",full,model,low_body,tires,steering)
    out=dict(robot=report,road=str(x.folder.relative_to(root)),rear_axles=pt.tolist(),
             headings=heading.tolist(),anchors=knots.tolist(),shifts=c.tolist(),
             contact_outer_tyres=tire_tracks.tolist(),peak_steer_deg=steering,
             sweep=dict(body=full,model=model,low_body=low_body,tyres_off_m=tires))
    (root/f"logs/route-crosscheck-station-fitted4-{label}-03.json").write_text(json.dumps(out,separators=(",",":"))+"\n")
    print("DONE",flush=True)


if __name__=="__main__":fit(sys.argv[1])

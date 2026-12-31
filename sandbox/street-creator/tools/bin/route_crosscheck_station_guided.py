"""Search paired-yaw and lateral adjustments for the fixed-shot bus."""
import sys,json,math
import numpy as np
import shapely as sp
import cv2
from route_crosscheck_station_fit import lift,shape_border
from route_crosscheck_station import root,glb_parts,sweep,footprints,Street,vehicle,length,unit
from route_crosscheck_bus import normal
from route_crosscheck_station_treads import contact


def solve(label):
    cv2.setNumThreads(1)
    x=Street(label,3)
    source=json.loads((root/"logs/plates_review/full_bus_forestFlags.json").read_text())
    accepted=json.loads((root/f"logs/route-crosscheck-station-fitted3-{label}-03.json").read_text())
    p,h=np.array(source["rear_axles"]),np.array(source["headings"])
    old=np.array(accepted["rear_axles"])
    c=np.array(accepted["shifts"])
    station=np.r_[0,np.cumsum(length(np.diff(p,axis=0)))]
    knots=np.array(accepted["anchors"])
    basis,derivative=lift(station,knots)
    curve=np.gradient(np.unwrap(np.arctan2(h[:,1],h[:,0])),station)
    report,body,outline,wheels=vehicle()
    rear,parts=glb_parts()
    low=np.vstack([v.reshape(-1,3)for k,v in parts if not k.startswith("Tyre_")])
    low=low[low[:,1]<.36,:][:,[2,0]]-[report["rear_z"],0.]
    lower=np.asarray(sp.convex_hull(sp.multipoints(low)).exterior.coords)[:-1]
    envelope=np.asarray(sp.convex_hull(sp.multipoints(np.vstack([body,lower]))).exterior.coords)[:-1]
    shape=shape_border(envelope,.19)
    field_cell=.024
    minx,miny=39.,-80.
    xs=np.arange(minx,94.,field_cell)
    ys=np.arange(miny,-29.,field_cell)
    inside=sp.contains_xy(x.allowed,xs[None,:],ys[:,None]).astype(np.uint8)
    field=(cv2.distanceTransform(inside,cv2.DIST_L2,5)-cv2.distanceTransform(1-inside,cv2.DIST_L2,5))*field_cell
    def query(pos):
        px,py=(pos[...,0]-minx)/field_cell,(pos[...,1]-miny)/field_cell
        i,j=np.floor(px).astype(int),np.floor(py).astype(int)
        a,b=px-i,py-j
        return ((1-a)*(1-b)*field[j,i]+a*(1-b)*field[j,i+1]+(1-a)*b*field[j+1,i]+a*b*field[j+1,i+1])
    def state(c):
        offset=basis@c
        angle=derivative@c
        q=p+normal(h)*offset[:,None]
        t=unit(h*(1.-curve*offset)[:,None]+normal(h)*angle[:,None])
        turn=np.gradient(np.unwrap(np.arctan2(t[:,1],t[:,0])),station)
        return q,t,turn
    def loss(c,selection,indices,offsets,table):
        q,t,k=state(c)
        prof=query(footprints(q[selection],t[selection],shape)).min(axis=1)
        offset=((q-old)*normal(h)).sum(axis=1)[indices]
        target=np.array([np.interp(shift,offsets,row)for shift,row in zip(offset,table)])
        missed=np.maximum(0.,.02-prof)
        wheel=np.maximum(0.,target-.0104)
        steering=np.maximum(0.,abs(k[selection])-.123)
        return (1100*np.sum(missed**2)+45000*np.sum(wheel**2)+6000*np.sum(steering**2)
               +.14*np.sum((c-base)**2)+.7*np.sum(np.diff(c-base)**2))
    base=c.copy()
    c[:7]=[-.29,-.25,-.27,-.205,-.14,-.028,.025]
    c[12:15]=[.08,-.35,-.53]
    for selection,indices,offsets,allowed in [
        (slice(0,98),np.arange(28,74,2),np.arange(-.24,.101,.025),range(0,7)),
        (slice(101,231),np.arange(167,209,2),np.arange(-.9,.21,.075),range(9,15))]:
        table,_=contact(label,"fitted3",(indices,offsets))
        print("base",loss(c,selection,indices,offsets,table),flush=True)
        for step in (.06,.03,.015,.007):
            for count in range(3):
                old_c=c.copy()
                for i in allowed:
                    for j in range(i,min(i+2,allowed.stop)):
                        pool=[]
                        for a in (-step,0.,step):
                            for b in (() if i==j else (-step,0.,step)) if i!=j else (0.,):
                                v=c.copy()
                                v[i]+=a
                                v[j]+=b
                                if np.max(abs(v-base))>.8:continue
                                pool.append((loss(v,selection,indices,offsets,table),v))
                        c=min(pool,key=lambda u:u[0])[1]
                if np.array_equal(old_c,c):break
            print("step",step,round(loss(c,selection,indices,offsets,table),4),np.round(c[allowed.start:allowed.stop],3).tolist(),flush=True)
    q,t,k=state(c)
    for j in (96,218):
        assert np.array_equal(q[j],p[j])
        t[j]=h[j]
    turns=float(np.degrees(np.arctan(np.max(abs(k))*report["wheelbase"])))
    print("body",sweep(x,q,t,body),"lower",sweep(x,q,t,lower),"turns",turns,flush=True)
    out=dict(robot=report,road=str(x.folder.relative_to(root)),rear_axles=q.tolist(),headings=t.tolist(),anchors=knots.tolist(),
             shifts=c.tolist(),peak_steer_deg=turns,contact_outer_tyres=footprints(q,t,wheels).tolist())
    (root/f"logs/route-crosscheck-station-fit6-{label}-03.json").write_text(json.dumps(out,separators=(",",":"))+"\n")
    contact(label,"fit6")
    print("DONE")


if __name__=="__main__":solve(sys.argv[1])

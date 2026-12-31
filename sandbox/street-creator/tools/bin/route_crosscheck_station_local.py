"""Grade-aware local adjustment of a fitted route, with fixed shot poses."""
import sys,json
import numpy as np
from route_crosscheck_station import root,Street,glb_parts,vehicle,sweep,length,unit,footprints
from route_crosscheck_bus import normal
from route_crosscheck_station_treads import contact
from route_crosscheck_station_fit import lift
import shapely as sp


def run(label):
    x=Street(label,3)
    old=json.loads((root/f"logs/route-crosscheck-station-fit6-{label}-03.json").read_text())
    p,h=np.array(old["rear_axles"]),np.array(old["headings"])
    station=np.r_[0,np.cumsum(length(np.diff(p,axis=0)))]
    base=np.unwrap(np.arctan2(h[:,1],h[:,0]))
    k=np.gradient(base,station)
    knots=[0,12,20,28,36,44,51,62,78,96,123,141,156,168,174,182,190,198,204,211,218,240,434]
    weights=np.zeros(len(knots))
    weights[1:7]=[0.,.002,-.016,-.029,-.017,-.005]
    weights[11:20]=[.05,.21,.42,.49,.37,.06,-.18,-.09,-.025]
    # The latter adjustment specifically targets the uneven 172–176 band.
    B,D=lift(station,station[knots])
    def pose(w):
        off=B@w
        slope=D@w
        q=p+normal(h)*off[:,None]
        t=unit(h*(1.-k*off)[:,None]+normal(h)*slope[:,None])
        curve=np.gradient(np.unwrap(np.arctan2(t[:,1],t[:,0])),station)
        return q,t,curve
    r,body,outline,wheels=vehicle()
    rear,parts=glb_parts()
    low=np.vstack([f.reshape(-1,3)for n,f in parts if not n.startswith("Tyre_")])
    low=low[low[:,1]<.36,:][:,[2,0]]-[r['rear_z'],0.]
    shape=np.asarray(sp.convex_hull(sp.multipoints(np.vstack([body,low]))).exterior.coords)[:-1]
    q,t,curve=pose(weights)
    # Use the smooth sinusoidal shift of the station 174–199 bend on a
    # mean-arc reference plane to avoid amplifying old turning curvature.
    s0,s1=station[141],station[218]
    target=np.interp(station,station[knots],weights)
    width=8
    kernel=np.exp(-.5*(np.arange(-3*width,3*width+1)/width)**2)
    kernel/=kernel.sum()
    smooth=np.convolve(target,kernel,mode="same")
    smooth*=np.clip((station-s0)/2,0,1)*np.clip((s1-station)/2,0,1)
    span=slice(141,219)
    q[span]=p[span]+normal(h[span])*smooth[span,None]
    t[span]=unit(np.gradient(q[span],axis=0))
    curve=np.gradient(np.unwrap(np.arctan2(t[:,1],t[:,0])),station)
    for i in (96,218):
        assert np.array_equal(q[i],p[i])
        t[i]=h[i]
    rect=footprints(q,t,shape)
    hulls=sp.convex_hull(sp.multipoints(np.concatenate([rect[:-1],rect[1:]],axis=1)))
    bad=np.flatnonzero(~sp.covers(x.allowed,hulls))
    steering=np.degrees(np.arctan(abs(curve)*r["wheelbase"]))
    print("violations",[(int(i),round(hulls[i].difference(x.allowed).area,4))for i in bad[:15]],'turns',steering.max(),steering.argmax())
    data=dict(robot=r,road=old["road"],rear_axles=q.tolist(),headings=t.tolist(),anchors=station[knots].tolist(),shifts=weights.tolist(),
              contact_outer_tyres=footprints(q,t,wheels).tolist(),peak_steer_deg=float(np.max(steering)))
    (root/f"logs/route-crosscheck-station-fit8-{label}-03.json").write_text(json.dumps(data,separators=(",",":"))+"\n")
    contact(label,"fit8")


if __name__=="__main__":run(sys.argv[1])

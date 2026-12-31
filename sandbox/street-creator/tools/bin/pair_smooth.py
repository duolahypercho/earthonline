"""Check smooth entry and exit of a measured, paired lane change."""
import sys, json, math, hashlib
import numpy as np
import shapely as sp
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from paired_passage import car, sweep
from swept_vehicle import Street,length,unit,normal,root,footprints
from vehicle_motion import path_samples
def solve(p,width,step=.025):
    o,d=np.asarray(p["origin"]), np.asarray(p["axis"])
    n=normal(d)
    a,b=p["bend"]; L=p["along_m"]
    ext=p["tangent_m"]
    offsets=np.array([-.5,.5])*p['lane_spacing_m']
    slope=2*L*a+3*L*L*b
    before=L+ext/math.hypot(1,slope)
    s=np.linspace(before,-6.,1+math.ceil((before+6)/step))
    h=s[0]-s[1]
    # Integrate the analytic tangent field after finite smoothing.
    # Both ends are linear so retain their exact direction and position.
    r=np.clip(s,0,L)
    tan=r*(2*a+3*b*r)
    side=r*r*(a+b*r)+(s-r)*tan
    pad=math.ceil(width*5/h)+3
    Y=np.r_[side[0]+np.arange(pad,0,-1)*h*slope,side,np.zeros(pad)]
    smooth=gaussian_filter1d(Y,width/h,truncate=5.)[pad:-pad]
    slope_new=gaussian_filter1d(tan,width/h,mode="nearest",truncate=5.)
    heading=-unit(d+slope_new[:,None]*n)
    center=o+s[:,None]*d+smooth[:,None]*n
    xy=center[None,:,:]+offsets[:,None,None]*normal(-heading)[None,:,:]
    turn=np.unwrap(np.arctan2(heading[:,1],heading[:,0]))
    dist=length(np.diff(xy,axis=1))
    curvature=np.abs(np.diff(turn))/dist
    snap=1/curvature.max()
    R=p.copy()
    R.update(axle=xy.tolist(),direction=heading.tolist(),min_radius_m=snap,
             max_steer_rad=math.atan(p['vehicle']['wheelbase_m']/snap),
             sagitta_m=float(dist.max()**2/(8*snap)),spread_m=width)
    return R
def measure(street,r):
    xy,h,travel,steer=path_samples(r)
    shape=car(r['vehicle'],r['margin_m'])
    paths=[sweep(axle,h,shape)for axle in xy]
    edges=min(path.distance(street.allowed.boundary) for path in paths)
    gap=paths[0].distance(paths[1])
    assert all(street.allowed.covers(path) for path in paths)
    body=sp.polygons(footprints(xy,h[None],shape));inst=np.min(sp.distance(body[0],body[1]))
    v=np.diff(xy,axis=1)*30
    ratio=unit(v)
    slip=abs((ratio*normal(unit(h[1:]+h[:-1]))[None,:,:]).sum(axis=-1))
    A=np.diff(v,axis=1)*30
    value=dict(radius=r['min_radius_m'],instant=float(inst),sweep_gap=float(gap),edge=float(edges),
               steer=float(np.degrees(abs(steer).max())),steer_rate=float(np.degrees(abs(np.diff(steer))).max()*30),
               peak_accel=float(length(A).max()),slip_mrad=float(1000*slip.max()))
    return value
def certify(street,p,width,path):
    r=solve(p,width)
    measured=measure(street,r)
    pos,head=np.array(r["axle"]),np.array(r["direction"])
    dense=[sweep(track,head,car(r['vehicle'],r['margin_m'])) for track in pos]
    err=r['sagitta_m']
    assert err<.0001 and all(street.allowed.covers(region.buffer(err))for region in dense)
    gap=float(dense[0].distance(dense[1])-2*err)
    edge=float(min(region.distance(street.allowed.boundary)-err for region in dense))
    assert gap>.40 and edge>.48 and measured['steer_rate']<25. and measured["peak_accel"]<1.
    r.update(body_clearance_m=edge,between_cars_m=gap,
             swept=[np.array(region.exterior.coords).tolist() for region in dense],
             inspection=dict(rear_axles_xy=np.array(p['axle'])[:,1].tolist(), heading_xy=p['direction'][1]),
             audit=measured,parent=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),file=path.name))
    return r
if __name__=="__main__":
    tag=sys.argv[1]; p=json.loads((root/'logs'/f'pair-{tag}-01.json').read_bytes());street=Street(tag,1)
    if '--write' in sys.argv:
        result=certify(street,p,.8,root/'logs'/f'pair-{tag}-01.json')
        dest=root/'logs'/f'pair-smooth-{tag}-01.json'
        dest.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
        print(result['audit'],flush=True)
        sys.exit(0)
    for w in (0,.34,.50,.65,.8,1.,1.25):
        r=solve(p,w) if w else p
        v=measure(street,r);print(w,{k:round(x,5)for k,x in v.items()},flush=True)

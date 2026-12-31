"""Sweep two full-size fleet sedans through a multi-lane outlet.

Only QA. No scene or lane is edited. The swept vehicle boxes conservatively
include a pair of mirrors for the entire car length. The rear axles trace
concentric circular arcs tangent to the actual lane centrelines, and carry
on into the straight. This is independent of the movement contract solver.
"""
import argparse,json,math
import numpy as np
import shapely as sp
from shapely.ops import nearest_points
from swept_vehicle import Street, root, normal, unit, length, footprints, swept, read, LOCK

def passage(x,way):
    lanes=[l for l in x.lanes.values() if l['way_id']==way and l['kind']=='Travel']
    assert len(lanes)==2 and lanes[0]['direction']==lanes[1]['direction']
    pts=np.array([x.paths[l['id']][:2] for l in lanes])
    vec=unit(pts[:,0]-pts[:,1])
    assert vec[0]@vec[1]>.99999
    d=vec[0]
    n=normal(d)
    o=pts[:,0].mean(0)
    offsets=np.sort((pts[:,0]-o)@n)
    for j in read(x.folder,'layout')['junctions']:
        for i,m in enumerate(j['leg_mouths']):
            if m['at_start']!=(lanes[0]['direction']==1):continue
            if read(x.folder,'network')['corridors'][m['corridor_idx']]['id']!=lanes[0]['corridor_id']:continue
            def verts(f):return (np.array(f['kerb_points'])-x.origin[[0,2]])*[1,-1]
            left=sp.LineString(verts(j['corner_fillets'][i-1]))
            right=sp.LineString(verts(j['corner_fillets'][i]))
            near=nearest_points(left,right)
            return o,d,n,offsets,np.array([t.coords[0] for t in near])
    raise ValueError(way)

def car(dims,clear=.02):
    # Round up both overhangs for every pose, including tyre and fascia.
    head=dims['length_m']/2+dims['rear_axle_local'][1]+clear
    tail=dims['length_m']/2-dims['rear_axle_local'][1]+clear
    half=dims['width_m']/2+clear
    return np.array([[head,half],[head,-half],[-tail,-half],[-tail,half]])

def sweep(pos,heading,shape):
    rect=footprints(pos,heading,shape)
    outlines=np.concatenate([rect[:-1],rect[1:]],axis=1)
    return sp.union_all(sp.convex_hull(sp.multipoints(outlines)))

def certify(x,way,dims,distance):
    o,d,n,offsets,near=passage(x,way)
    report=dict(origin=o.tolist(),axis=d.tolist(),way=way,kerb_points=near.tolist(),
                min_kerb_span_m=float(length(near[0]-near[1])),
                lane_spacing_m=float(np.ptp(offsets)),vehicle=dims,passage=False)
    shape=car(dims)
    # Conservative non-overlap test. A passing reply must prove clearance
    # between both swept areas, not just between two synchronised cars.
    if report['min_kerb_span_m']<2*dims['width_m']:return report
    top=distance
    limit=np.sin(.89)/top
    best=None
    for k in np.linspace(-limit,limit,233):
        # End incoming sweep at the same axial plane for a full-chord test.
        angles=np.linspace(np.arcsin(k*top),0.,321)
        da=np.cos(angles)[:,None]*d+np.sin(angles)[:,None]*n
        heading=np.vstack((-da,-d))
        if abs(k)>1.e-8:
            center=o+(np.sin(angles)[:,None]*d+(1.-np.cos(angles))[:,None]*n)/k
        else:center=o+np.linspace(top,0.,len(angles))[:,None]*d
        center=np.vstack((center,o-6*d))
        axle=center[None,:,:]+offsets[:,None,None]*normal(-heading)[None,:,:]
        body=footprints(axle[:,::6],heading[None,::6],shape)
        if not np.all(sp.contains_xy(x.allowed,body[...,0],body[...,1])):continue
        regions=[sweep(side,heading,shape) for side in axle]
        if regions[0].intersects(regions[1]) or not all(x.allowed.covers(g) for g in regions):continue
        clearance=min(a.distance(x.allowed.boundary) for a in regions)
        err=max(abs(1./k+t) if abs(k)>1.e-8 else 0. for t in offsets)*(1-np.cos(abs(angles[1]-angles[0])*.5))
        if clearance<err+.001:continue
        if best is not None and clearance<=best[0]:continue
        radius=min(abs(1./k-t) if abs(k)>1.e-8 else 1.e9 for t in offsets)
        steer=math.atan2(dims['wheelbase_m'],radius)
        if steer>LOCK:continue
        best=(clearance,dict(passage=True,curvature=float(k),max_steer_rad=steer,
            min_radius_m=float(radius),margin_m=.020,sagitta_m=float(err),
            body_clearance_m=clearance,between_cars_m=regions[0].distance(regions[1]),
            along_m=top,axle= axle.tolist(),direction=heading.tolist(),
            swept=[list(t.exterior.coords) for t in regions]))
    if best:report.update(best[1])
    return report


def bend(x,way,dims,distance,extension=0.):
    """Offset rear-axle paths for a changing steering angle at a fork.

    s is station along the mouth tangent. Lateral displacement has zero
    intercept and slope at the junction seam. A single cubic admits one
    change of steering. Every point in both conservative rectangles must
    stay in the allowed set including between consecutive samples.
    """
    o,d,n,offsets,near=passage(x,way)
    shape=car(dims)
    report=dict(origin=o.tolist(),axis=d.tolist(),way=way,kerb_points=near.tolist(),
                min_kerb_span_m=float(length(near[0]-near[1])),
                lane_spacing_m=float(np.ptp(offsets)),vehicle=dims,passage=False)
    span=float(np.abs(offsets).max())
    def paths(a,b,count):
        s=np.linspace(distance,0.,count)
        local=s[:,None]*d+(s**2*(a+b*s))[:,None]*n
        centers=o+np.vstack((local,-6*d))
        gradient=(s*(2*a+3*b*s))[:,None]
        direction=-unit(np.vstack((d+gradient*n,d)))
        if extension:
            # Continue along the common tangent through the crossing.
            centers=np.vstack([centers[0]-extension*direction[0],centers])
            direction=np.vstack([direction[0],direction])
        axle=centers[None,:,:]+offsets[:,None,None]*normal(-direction)[None,:,:]
        return axle,direction
    trials=[]
    # Search over analytic start/end second derivatives, then rank by
    # the smallest footprint clearance. The proof uses full 50 mm steps.
    for init in np.linspace(-.045,.115,41):
        for end in np.linspace(-.148,.10,63):
            a=init*.5;b=(end-init)/(6.*distance)
            k=max(abs(init),abs(end))
            radius=(1./max(k,1.e-8))-span
            if radius < dims['wheelbase_m']/np.tan(LOCK): continue
            axle,direction=paths(a,b,25)
            body=footprints(axle,direction[None,:,:],shape)
            if not np.all(sp.contains_xy(x.allowed,body[...,0],body[...,1])):continue
            pts=sp.polygons(body)
            if not np.all(sp.covers(x.allowed,pts)):continue
            margin=sp.distance(x.allowed.boundary,pts).min()
            trials.append((float(margin),a,b,radius,k))
    best=None
    for gap,a,b,radius,k in sorted(trials,reverse=True):
        if best is not None and gap<=best[0]+1.e-6:break
        count=int(np.ceil(distance/.05))+1
        axle,direction=paths(a,b,count)
        regions=[sweep(center,direction,shape) for center in axle]
        if regions[0].intersects(regions[1]) or not all(x.allowed.covers(g) for g in regions):continue
        clearance=min(z.distance(x.allowed.boundary) for z in regions)
        # |phi'| <= k, |phi''| <= 6|b|+k^2 for phi=atan(f').
        # A twice differentiable vertex path deviates from its chord by
        # <= ds^2 max|p''|/8. This also bounds all convex combinations.
        extent=span+float(length(shape).max())
        err=(distance/(count-1))**2/8*(k+extent*(6*abs(b)+2*k*k))
        between=regions[0].distance(regions[1])
        if clearance<err+.001 or between<2*err+.001:continue
        if best and clearance<=best[0]:continue
        best=(clearance,dict(passage=True,bend=[float(a),float(b)],max_steer_rad=math.atan2(dims['wheelbase_m'],radius),
            min_radius_m=float(radius),margin_m=.020,sagitta_m=float(err),tangent_m=extension,
            body_clearance_m=clearance-err,between_cars_m=between-2*err,along_m=distance,
            axle=axle.tolist(),direction=direction.tolist(),swept=[list(t.exterior.coords) for t in regions]))
    if best:report.update(best[1])
    return report

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('site',type=int)
    parser.add_argument('way')
    parser.add_argument('--reach',type=float,default=16.0)
    parser.add_argument('--bend',action='store_true')
    parser.add_argument('--extension',type=float,default=0.)
    args=parser.parse_args()
    x=Street(args.label,args.site)
    dims=json.loads((root/"render/carCheck/place_01/car_scale.json").read_bytes())['vehicle']
    result=bend(x,args.way,dims,args.reach,args.extension) if args.bend else certify(x,args.way,dims,args.reach)
    out=root/'logs'/f'pair-{args.label}-{args.site:02}.json'
    out.write_text(json.dumps(result,separators=(',',':'),allow_nan=False))
    print({k:v for k,v in result.items() if k not in ('vehicle','direction','axle','swept')},flush=True)
    if not result['passage']:raise SystemExit(1)

if __name__=="__main__":main()

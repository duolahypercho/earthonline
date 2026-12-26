"""Independent continuous steering checks for through paths missed by basic cubics.

A quartic lateral displacement and a quintic skew have zero derivatives at
both ends. The alternative curves remain in the real entry and exit lanes
and are judged against the entire swept vehicle envelope.
"""
import argparse
import json
from itertools import product
import numpy as np
import shapely as sp
from swept_vehicle import Street, RM, cross, footprints, length, normal, root, swept, unit


def trajectory(q, r, da, db, params, samples):
    m,n,bias,skew=params
    chord=length(r-q)
    p=q+da*m*chord
    z=r-db*n*chord
    w=normal(unit(r-q))
    t=np.linspace(0.,1.,samples)[:,None]
    s=1.-t
    b=bias+skew*(2.*t-1.)
    curve=s**3*q+3.*s*s*t*p+3.*s*t*t*z+t**3*r+16.*t*t*s*s*b*w
    d1=3.*s*s*(p-q)+6.*s*t*(z-p)+3.*t*t*(r-z)
    d1+=32.*t*s*(1.-2.*t)*b*w+32.*t*t*s*s*skew*w
    d2=6.*s*(z-2.*p+q)+6.*t*(r-2.*z+p)
    d2+=32.*(1.-6.*t+6.*t*t)*b*w+128.*t*s*(1.-2.*t)*skew*w
    curvature=cross(d1,d2)/np.maximum(length(d1)**3,1.e-12)
    return curve,unit(d1),curvature


def solve(x,arc):
    src=x.lanes[arc["from_lane_id"]]
    a,b,va,vb=x.motion(arc)
    line=sp.LineString(x.paths[src["id"]])
    starts=[(a,va,0.,0.)]
    if src["width_m"]>=2.84:
        starts.extend((a+offset*normal(va),va,0.,offset) for offset in (.5,-.5))
    if src["width_m"]>=2.84 and line.length>5.1:
        s=line.length-5.
        p=np.asarray(line.interpolate(s).coords[0])
        d=unit(np.asarray(line.interpolate(s+.1).coords[0])-np.asarray(line.interpolate(s-.1).coords[0]))
        starts.extend((p+offset*normal(d),d,5.,offset) for offset in (.5,-.5))
    # For acute junctions allow a longer asymmetric departure. Reversals
    # use the separate finite-radius circular sweep instead.
    axis=np.dot(va,vb)
    if axis<-.6 or length(a-b)<3.:
        return None
    if axis<.65:
        params=product((.25,.35,.45,.55),(.35,.45,.55,.65),
                       (4.,7.,6.,5.,3.,-4.,-7.,-6.,-5.,-3.),
                       (-6.,-3.,-4.,-5.,0.,3.,4.,5.,6.))
    else:
        params=product((.25,.3,.33,.35,.45,.65),(.25,.3,.33,.35,.45,.65),
                       (3.,4.5,2.5,3.5,4.,5.,5.5,-3.,-4.5,-2.5,-3.5,-4.,-5.,-5.5),
                       (0.,2.,-2.,1.,-1.,3.,-3.))
    options=list(params)
    for q,da,station,offset in starts:
        for p in options:
            path,tangent,k=trajectory(q,b,da,vb,p,41)
            if max(abs(k))>1./RM:continue
            body=footprints(path[::2],tangent[::2])
            if not np.all(sp.contains_xy(x.allowed,body[...,0],body[...,1])):continue
            path,tangent,k=trajectory(q,b,da,vb,p,651)
            if max(abs(k))>1./RM:continue
            area=swept(path,tangent)
            if not sp.covers(x.allowed,area):continue
            return dict(radius=round(float(1./max(abs(k))),4),
                        clearance=round(area.distance(x.allowed.boundary),5),
                        length=round(float(length(np.diff(path,axis=0)).sum()),5),
                        station=station,offset=offset,params=p)
    return None


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("site",type=int)
    parser.add_argument("--arc",type=int,nargs="+")
    args=parser.parse_args()
    x=Street(args.label,args.site)
    ids=args.arc
    if not ids:
        proof=root/"logs"/f"sedan-{args.label}-{args.site:02}.json"
        ids=[int(r["id"]) for r in json.loads(proof.read_text()) if "path" not in r]
    for a in x.arc:
        if a["id"] in ids and a["legal"]:
            print(a["id"],solve(x,a),flush=True)

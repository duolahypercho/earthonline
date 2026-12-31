"""Search a smooth bus rear-axle path with fixed render stations."""
import json,sys
import numpy as np
import shapely as sp
import cv2
from route_crosscheck_station import root,Street,glb_parts,vehicle,sweep,length,unit,footprints
from route_crosscheck_station_treads import contact
from route_crosscheck_station_fit import shape_border
from route_crosscheck_bus import normal


def spline(x,y,dx,ends):
    # Natural cubic with fixed derivative at each end. The basis is linear
    # in knot values, so repeated clearance checks don't re-solve the fit.
    n=len(x)
    m=np.zeros((n,n))
    rhs=np.zeros((n,n+1))
    span=np.diff(x)
    m[0,:2]=[2*span[0],span[0]]
    m[-1,-2:]=[span[-1],2*span[-1]]
    eye=np.eye(n)
    rhs[0,:n]=(eye[1]-eye[0])*6/span[0]
    rhs[0,n]=-6*ends[0]
    rhs[-1,:n]=-(eye[-1]-eye[-2])*6/span[-1]
    rhs[-1,n]=6*ends[-1]
    for i in range(1,n-1):
        a,b=span[i-1:i+1]
        m[i,i-1:i+2]=[a,2*(a+b),b]
        rhs[i,:n]=6*((eye[i+1]-eye[i])/b-(eye[i]-eye[i-1])/a)
    second=np.linalg.solve(m,rhs)
    I=np.column_stack([eye,np.zeros(n)])
    j=np.clip(np.searchsorted(x,dx,side="right")-1,0,n-2)
    h=span[j]
    z=(dx-x[j])/h
    a=1-z
    b=z
    S=(a[:,None]*I[j]+b[:,None]*I[j+1])+((a**3-a)*h*h/6)[:,None]*second[j]+((b**3-b)*h*h/6)[:,None]*second[j+1]
    D=(I[j+1]-I[j])/h[:,None]+((1-3*a*a)*h/6)[:,None]*second[j]+((3*b*b-1)*h/6)[:,None]*second[j+1]
    K=a[:,None]*second[j]+b[:,None]*second[j+1]
    return S,D,K


def solve(label):
    cv2.setNumThreads(1)
    x=Street(label,3)
    old=json.loads((root/f"logs/route-crosscheck-station-fit6-{label}-03.json").read_text())
    p,h=np.array(old["rear_axles"]),np.array(old["headings"])
    report,body,outline,wheels=vehicle()
    rear,parts=glb_parts()
    low=np.vstack([v.reshape(-1,3)for n,v in parts if not n.startswith("Tyre_")])
    low=low[low[:,1]<.36,:][:,[2,0]]-[report["rear_z"],0.]
    hull=np.asarray(sp.convex_hull(sp.multipoints(np.vstack([body,low]))).exterior.coords)[:-1]
    border=shape_border(hull,.26)
    minx,miny=36.,-80.
    cell=.03
    X=np.arange(minx,94.,cell)
    Y=np.arange(miny,0.,cell)
    mask=sp.contains_xy(x.allowed,X[None,:],Y[:,None]).astype(np.uint8)
    raster=(cv2.distanceTransform(mask,cv2.DIST_L2,5)-cv2.distanceTransform(1-mask,cv2.DIST_L2,5))*cell
    def clear(q,t):
        points=footprints(q,t,border)
        X,Y=(points[...,0]-minx)/cell,(points[...,1]-miny)/cell
        i,j=np.floor(X).astype(int),np.floor(Y).astype(int)
        a,b=X-i,Y-j
        if np.max(i)+1>=raster.shape[1] or np.max(j)+1>=raster.shape[0] or np.min(i)<0 or np.min(j)<0:
            return np.full(len(q),-100.)
        field=((1-a)*(1-b)*raster[j,i]+a*(1-b)*raster[j,i+1]+(1-a)*b*raster[j+1,i]+a*b*raster[j+1,i+1])
        return np.min(field,axis=1)
    result=p.copy()
    heading=h.copy()
    for begin,end,knots,targets in [
        (0,96,[0,10,18,25,31,37,43,51,58,66,74,84,96],[(36,-.044),(38,-.052),(40,-.042)]),
        (116,218,[116,125,136,144,152,160,167,173,177,183,190,196,201,207,213,218],[(171,.38),(173,.52),(175,.61),(177,.64),(187,.31),(193,-.02),(196,-.21),(198,-.27),(199,-.28),(200,-.29),(201,-.28)])]:
        static=slice(begin,end+1)
        axis=unit(p[end]-p[begin])
        side=normal(axis)
        reference=(p-p[begin])@axis
        lateral=(p-p[begin])@side
        station=reference[static]
        assert np.min(np.diff(station))>0.
        def slope(i):return float((h[i]@side)/(h[i]@axis))
        S,D,K=spline(reference[knots],lateral[knots],station,(slope(begin),slope(end)))
        base=lateral[knots].copy()
        y=base.copy()
        if begin>0:
            y+=np.interp(knots,[116,140,156,165,173,177,183,190,196,201,207,218],[0.,.02,.15,.3,.52,.56,.36,.04,-.19,-.27,-.12,0.])
        else:
            y+=np.interp(knots,[0,12,20,28,36,42,52,64,96],[0.,0.,0.,-.01,-.05,-.035,-.01,0.,0.])
        ids=np.arange(begin,end+1)
        def apply(y):
            value=np.r_[y,1.]
            q=p[begin]+station[:,None]*axis+(S@value)[:,None]*side
            d=D@value
            t=unit(axis+(d[:,None]*side))
            k=(K@value)/(1.+d*d)**1.5
            return q,t,k
        select=np.array([i-begin for i,z in targets])
        goal=np.array([z for i,z in targets])
        def objective(y):
            q,t,k=apply(y)
            gap=clear(q,t)
            lateral_shift=((q-p[static])*normal(h[static])).sum(axis=1)
            lost=np.maximum(0.,.012-gap)
            over=np.maximum(0.,abs(k)-.129)
            fit=(lateral_shift[select]-goal)
            proximity=abs(lateral_shift).max()
            return np.sum(lost**2)*7500+np.sum(over**2)*34000+np.sum(fit**2)*45+ .05*np.sum(lateral_shift**2)+.1*np.sum(np.diff(k)**2)
        for step in (.15,.07,.034,.016,.008,.004,.002,.001):
            for count in range(6):
                old_y=y.copy()
                for j in range(1,len(knots)-1):
                    pool=[]
                    for a in (0.,-step,step):
                        cand=y.copy();cand[j]+=a
                        if abs(cand[j]-base[j])>.8:continue
                        pool.append((objective(cand),cand))
                    y=min(pool,key=lambda z:z[0])[1]
                if np.array_equal(y,old_y):break
        q,t,k=apply(y)
        print("block",begin,end,"min",round(float(clear(q,t).min()),4),"curvature",np.max(abs(k)),"cost",round(objective(y),4),"offset",np.round(y-base,3).tolist(),flush=True)
        result[static],heading[static]=q,t
        for j in (begin,end):
            result[j]=p[j]
            heading[j]=h[j]
    velocity=np.r_[0,np.cumsum(length(np.diff(result,axis=0)))]
    turns=np.degrees(np.arctan(7.207*np.gradient(np.unwrap(np.arctan2(heading[:,1],heading[:,0])),velocity)))
    chosen=np.array([0,96,218])
    assert np.array_equal(result[chosen],p[chosen]) and np.array_equal(heading[chosen],h[chosen])
    print("actual",sweep(x,result,heading,hull),"peak",abs(turns).max(),np.argmax(abs(turns)))
    data=dict(robot=report,road=old["road"],rear_axles=result.tolist(),headings=heading.tolist(),
              peak_steer_deg=float(abs(turns).max()),contact_outer_tyres=footprints(result,heading,wheels).tolist())
    (root/f"logs/route-crosscheck-station-fit12-{label}-03.json").write_text(json.dumps(data,separators=(",",":"))+"\n")
    contact(label,"fit12")


if __name__=="__main__":solve(sys.argv[1])

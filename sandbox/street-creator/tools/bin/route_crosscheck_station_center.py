import sys,json
from route_crosscheck_station import *
from route_crosscheck_station_treads import contact
from route_crosscheck_station_spline import spline
from route_crosscheck_bus import normal
x=Street('safeWalk',3)
d=json.loads((root/'logs/route-crosscheck-station-fit10-branch-03.json').read_text())
p,h=np.array(d['rear_axles']),np.array(d['headings'])
station=np.r_[0,np.cumsum(length(np.diff(p,axis=0)))]
r,body,outline,wheels=vehicle()
rear,parts=glb_parts()
low=np.vstack([u.reshape(-1,3) for n,u in parts if not n.startswith('Tyre_')])
low=low[low[:,1]<.36,:][:,[2,0]]-[r['rear_z'],0.]
shape=np.asarray(sp.convex_hull(sp.multipoints(low)).exterior.coords)[:-1]
test_shape=np.asarray(sp.convex_hull(sp.multipoints(np.vstack([shape,body]))).exterior.coords)[:-1]
k=np.gradient(np.unwrap(np.arctan2(h[:,1],h[:,0])),station)
v=normal(h)
knots=np.array([0,8,16,24,31,36,42,48,54,61,71,82,90,96,106,113,120,127,134,144,156,170,180,218])
B,D,K=[np.zeros((219,len(knots)+1)) for _ in range(3)]
for start,end in [(0,96),(96,218)]:
 idx=np.flatnonzero((knots>=start)&(knots<=end))
 b,dd,kk=spline(station[knots[idx]],None,station[start:end+1],(0.,0.))
 for src,dst in ((b,B),(dd,D),(kk,K)):
  dst[start:end+1,idx]=src[:,:-1]
def pose(c):
 q=p.copy();t=h.copy()
 z=np.r_[c,1.]
 shift=B@z
 slope=D@z
 q[:219]+=v[:219]*shift[:,None]
 t[:219]=unit(h[:219]*(1.-k[:219]*shift)[:,None]+v[:219]*slope[:,None])
 # Preserve the angular sample on both sides of each photographed pose.
 # Force zero displacement and zero angle change in the locked interval.
 for anchor in (96,218):
  ids=np.arange(max(0,anchor-1),min(len(p),anchor+2))
  q[ids]=p[ids]
  t[ids]=h[ids]
 return q,t
c=np.zeros(len(knots))
areas=sp.box(55,-75,89,-35)
boundary=x.allowed.boundary.intersection(areas)
def test(c,detail=False):
 q,t=pose(c)
 z=footprints(q[:142],t[:142],test_shape)
 hull=sp.convex_hull(sp.multipoints(np.concatenate([z[:-1],z[1:]],axis=1)))
 dist=sp.distance(hull,boundary)
 if detail:print('best',np.min(dist),np.argmin(dist),np.round(dist[[0,21,36,38,54,55,118,121]],5))
 return dist

gap=test(c)
probe=np.flatnonzero(gap<.16)
J=[]
for i in range(len(c)):
 a=c.copy();a[i]=.0005
 J.append((test(a)-gap)/.0005)
J=np.array(J).T
# These points are projected against the local curb geometry only; a positive
# final margin is verified on the complete swept envelope.
base=gap[probe];mat=J[probe]
k0=np.gradient(np.unwrap(np.arctan2(h[:,1],h[:,0])),station)
for distance in (.035,):
 result=np.zeros(len(c))
 for iteration in range(800):
  y=base+mat@result
  loss=np.maximum(distance-y,0)
  k1=k0[:145]+K[:145,:-1]@result
  bad=abs(k1)>.125
  excess=np.maximum(abs(k1)-.125,0.)*np.sign(k1)
  grad=-mat.T@loss+10.*K[:145,:-1].T@excess+.12*result
  result-=grad/1500.
  result[13]=0.;result[17:]=0.
 q,t=pose(result)
 ct=np.gradient(np.unwrap(np.arctan2(t[:,1],t[:,0])),station)
 dist=test(result)
 print(distance,'min',round(float(np.min(dist)),5),'at',int(np.argmin(dist)),'peak',round(float(np.degrees(np.arctan(7.207*np.max(abs(ct))))),2),np.round(result[:17],4).tolist())
assert np.array_equal(q[[96,218]],p[[96,218]]) and np.array_equal(t[[96,218]],h[[96,218]])
assert np.max(abs(ct))<=1./r['wheelbase']
scores={name:sweep(x,q,t,b)for name,b in [('body',body),('low_body',shape)]}
print(scores)
assert all(u["outside_m2"]==0 for u in scores.values())
actual=np.r_[0,np.cumsum(length(np.diff(q,axis=0)))]
steer=np.degrees(np.arctan(7.207*np.gradient(np.unwrap(np.arctan2(t[:,1],t[:,0])),actual)))
print("motion",np.max(length(q-p)),np.max(abs(steer)))
data=dict(robot=r,road=str(x.folder.relative_to(root)),rear_axles=q.tolist(),headings=t.tolist(),peak_steer_deg=float(np.max(abs(steer))),contact_outer_tyres=footprints(q,t,wheels).tolist(),anchors=station[knots].tolist(),shifts=result.tolist(),sweep=scores)
(root/'logs/route-crosscheck-station-centerLock-safeWalk-03.json').write_text(json.dumps(data,separators=(",",":"))+"\n")
contact("safeWalk","centerLock")

"""Cook native, walkable frontage surfaces against the final trimmed facades.
Use the native surveyed-frontage output as a guide. Restrict its reach to
street-facing portions of a lot, cutting to the real wall and sidewalk edges.
"""
import json,sys,math,time,collections
import numpy as np
import shapely as sp
from approaches import entrances
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'pov/builder/scripts'))
from cpu_verifier import load_glb_meshes
opts=json.loads((root/'native/eo-street/data/street-options.json').read_bytes())
def area2(v):
 return v[:,0,0]*(v[:,1,1]-v[:,2,1])+v[:,1,0]*(v[:,2,1]-v[:,0,1])+v[:,2,0]*(v[:,0,1]-v[:,1,1])
def surf(d,mask):
 q=np.concatenate([m['pos'][m['tris']] for m in d.values()if mask(m['tag'])])
 return q[abs(area2(q))>1e-7]
def polygons(q):
 return sp.polygons(q[:,:,:2])
def walk_height(q,p,tree):
 (i,j),dst=tree.query_nearest(sp.points(p),all_matches=False,return_distance=True)
 assert np.array_equal(i,np.arange(len(p)))
 t=q[j]
 edge=np.roll(t,-1,axis=1)-t
 d=p[:,None,:]-t[:,:,:2]
 f=np.clip((edge[:,:,:2]*d).sum(2)/np.maximum(1e-16,(edge[:,:,:2]**2).sum(2)),0.,1.)
 v=t+edge*f[:,:,None]
 idx=((v[:,:,:2]-p[:,None,:])**2).sum(2).argmin(1)
 nearest=v[i,idx]
 return dst,nearest[:,2]
def grade_apron(p,walk,tree,vert,t):
 """Grade the constrained triangulation from the actually built walk edge."""
 d,h=walk_height(walk,vert,tree)
 on_walk=d<.00035
 used,ids=np.unique(t,return_inverse=True)
 v=vert[used]; ids=ids.reshape(-1,3)
 locked=on_walk[used]; y=h[used].copy()
 ds=d[used]
 # Follow the actual graded sidewalk at its back line. Smooth the wall
 # side over the same fan so a corner does not switch between two grades.
 links=np.vstack([ids[:,[0,1]],ids[:,[1,2]],ids[:,[2,0]]])
 links=np.unique(np.sort(links,axis=1),axis=0)
 a,b=np.vstack((links,links[:,::-1])).T
 weights=1./np.maximum(.025,np.linalg.norm(v[a]-v[b],axis=1))
 den=np.bincount(a,weights)
 # At a deep setback use the raw yard grade to avoid a sunken or
 # suspended path if another street on the hill becomes closer.
 terrain=surf(load_glb_meshes(p/'terrain_skirt.glb'),lambda tag:True)
 ground_index=sp.STRtree(polygons(terrain))
 elevated=ds>3
 target=y+.012*ds
 if elevated.any():
  k=np.nonzero(elevated)[0]
  _,samples=walk_height(terrain,v[k],ground_index)
  target[k]+=(samples+.014-target[k])*np.clip((ds[k]-3.)/5.,0.,1.)
  y[k]=target[k]
 for i in range(14):
  z=(np.bincount(a,weights*y[b])+.85*target)/(den+.85)
  y[~locked]=.7*z[~locked]+.3*y[~locked]
 roofs=np.column_stack((v,y))
 # Degenerate joints can otherwise make a vertical spike. Project the
 # unfixed apex into the local plane without moving a street-edge sample.
 for rnd in range(54):
  faces=roofs[ids]
  cr=np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
  slope=np.linalg.norm(cr[:,:2],axis=1)/np.maximum(1e-10,abs(cr[:,2]))
  bad=np.where(slope>.33)[0]
  if len(bad)==0:break
  for j in bad:
   k=ids[j]; u=v[k]
   normal=np.roll(u,-1,axis=0)-np.roll(u,1,axis=0)
   ris=roofs[k,2]@normal
   normal[locked[k]]=0
   norm=np.sum(normal*normal)
   if norm>1e-12:roofs[k,2]-=.8*(normal@ris)/norm
 faces=roofs[ids]
 cr=np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
 slope=np.linalg.norm(cr[:,:2],axis=1)/np.maximum(1e-10,abs(cr[:,2]))
 area=abs(cr[:,2])*.5
 # A steep return needs a real stair or retaining wall at the property line.
 keep=(slope<.44)&(area>1e-6)
 return faces,area,keep,locked,roofs,h,used

def frontage_returns(parts,pads,leads):
 """Omit a pointed fan that only kisses a building corner. Paths always win."""
 # The cook offsets the wall by 1.5 mm. Count distinct points on that
 # offset. A component with only one such point has no wall edge.
 verts,owner=sp.get_coordinates(parts,return_index=True)
 # Measure the buffered polygon itself. A mitred corner is further
 # away from the original wall than its two adjacent straight edges.
 wt=sp.STRtree(pads)
 on_wall=wt.query(sp.points(verts),predicate="dwithin",distance=.0001)[0]
 distinct=np.unique(np.column_stack((owner[on_wall],verts[on_wall])),axis=0)
 counts=np.bincount(distinct[:,0].astype(int),minlength=len(parts))
 retain=counts!=1
 if len(leads):
  retain[sp.STRtree(leads).query(parts,predicate="intersects")[0]]=True
 return retain

def cook(p,apron,output,connected=None,facade_batch='doorSeeds',prior=None):
 data=load_glb_meshes(p/'street.glb')
 if (p/'horizon.glb').is_file():
  extra=load_glb_meshes(p/'horizon.glb')
  for obj in extra.values():obj['tag']=obj['tag'].removeprefix("halo_")
  data.update(extra)
 r=json.loads((p/'metadata.json').read_bytes())["radius_m"]
 blocks=json.loads((p/'buildings.json').read_bytes())["buildings"]
 wall=np.array([sp.make_valid(sp.Polygon(b["footprint_xy"]))for b in blocks])
 wt=sp.STRtree(wall)
 hard=surf(data,lambda tag:tag not in ('rail','retaining_wall','curb_face','curb_face_red')and 'marking' not in tag)
 walk=surf(data,lambda tag:tag in ('sidewalk','driveway_apron'))
 tree=sp.STRtree(polygons(walk))
 native=np.asarray(json.loads(apron.read_bytes()))
 hint=sp.STRtree(polygons(native))
 detail=json.loads((root/'render'/facade_batch/p.name/'scene_audit.json').read_bytes())['buildings']['frontages']
 if prior:
  # A rendered elevation may have omitted an earlier door or garage.
  # Reuse every registered opening as a candidate, but require a fresh
  # wall, street and obstacle fit against this export.
  saved=json.loads((root/'records'/prior/(p.name+'.frontage.json')).read_bytes())['entrances']
  for key,entries in saved.items():
   if key not in detail:continue
   placed=detail[key]['openings']
   for old in entries:
    if any(o['kind']==old['kind'] and math.dist(o['at'][:2],old['at'])<.18 for o in placed):continue
    placed.append(dict(old,width=old['width'] if old['kind']=='garage' else 1.44 if old['kind']=='store_door' else 1.24))
 from driveway_gates import filter_openings
 filter_openings(data,walk,detail)
 props=json.loads((p/'props.json').read_bytes())['props']
 blocked=surf(data,lambda tag:tag in ('asphalt','gutter','bike_lane','junction_pad','median','curb_top','curb_top_red'))
 parcels=json.loads((root/'records/parcel_view'/(p.name+'.json')).read_bytes())['parcels']
 routes,leads,shops,failed=entrances(blocks,wall,polygons(walk),detail,props,opts,polygons(blocked),parcels)
 # Isolate free ground. A 1.5 mm seal at the wall keeps independent
 # rounded building and street exports apart in single-precision clients.
 pads=sp.buffer(wall,.0015,quad_segs=2,join_style='mitre')
 barrier=sp.union_all(np.concatenate([polygons(hard),pads]),grid_size=.00005)
 ground=sp.difference(sp.box(-r-36,-r-36,r+36,r+36),barrier)
 mesh=sp.get_parts(sp.constrained_delaunay_triangles(sp.segmentize(ground,.95)))
 mesh=mesh[(sp.area(mesh)>1e-6)&(sp.area(mesh)<12)]
 xy=sp.get_coordinates(mesh).reshape(-1,4,2)[:,:3]
 vert,idx=np.unique(xy.reshape(-1,2),axis=0,return_inverse=True)
 idx=idx.reshape(-1,3)
 d,h=walk_height(walk,vert,tree)
 (_,owner),w=wt.query_nearest(sp.points(vert),all_matches=False,return_distance=True)
 on_wall=(w<.003)
 on_walk=(d<.00035)
 centroid=xy.mean(1)
 guided=np.zeros(len(mesh),bool)
 guided[hint.query(sp.points(centroid),predicate="intersects")[0]]=True
 reach=opts["options"]["frontageReach"]
 cap=(d[idx].max(1)<=reach+.4)&(w[idx].max(1)<=reach+.4)
 bridge=on_wall[idx].any(1)&on_walk[idx].any(1)
 # Never pave the far side of a traffic lane, the interior of a planting
 # well or an alley running between buildings. Both shores must be present.
 eligible=bridge & cap & (on_wall|on_walk)[idx].all(1)
 lengths=np.linalg.norm(xy-np.roll(xy,1,axis=1),axis=2).max(1)
 eligible &= lengths < reach+.8
 # Only extend wall to wall on a shopfront or a shallow setback.
 # In a residential garden, reserve a separate corridor for the entry.
 shop=(shops[owner[idx]]&on_wall[idx]).any(1)
 close=(d[idx].max(1)<1.55)&(w[idx].max(1)<1.55)
 eligible &= close | (shop & (guided | (lengths<reach+.2)))
 eligible &= (np.linalg.norm(centroid,axis=1)<=r+28)
 # Tiny interstitial returns should not leave pointed grass slivers in an apron.
 additions=sp.union_all([*mesh[eligible],*leads],grid_size=.00005)
 sw=sp.union_all(polygons(walk),grid_size=.00005)
 attached=sp.union_all([sw,additions],grid_size=.00005)
 closed=attached.buffer(.425,join_style='mitre',mitre_limit=1.7).buffer(-.425,join_style='mitre',mitre_limit=1.7)
 seal=sp.intersection(sp.difference(closed,attached,grid_size=.00005).buffer(0),additions.buffer(.9),grid_size=.00005)
 apron=sp.difference(sp.union_all([additions,seal.buffer(0)],grid_size=.00005),barrier,grid_size=.00005)
 parts=sp.get_parts(apron)
 private=sp.union_all([sp.LineString(a["axis"])for v in routes.values()for a in v if a['source']=='shared_yard'])
 tied=sp.distance(parts,sw)<.001
 if not private.is_empty:tied |= sp.intersects(parts,private)
 parts=parts[(sp.area(parts)>.002)&tied]
 parts=parts[frontage_returns(parts,pads,leads)]
 faces=sp.get_parts(sp.constrained_delaunay_triangles(sp.segmentize(parts,.76)))
 faces=faces[(sp.area(faces)>1e-6)]
 xy=sp.get_coordinates(faces).reshape(-1,4,2)[:,:3]
 vert,t=np.unique(xy.reshape(-1,2),axis=0,return_inverse=True)
 t=t.reshape(-1,3)
 (_,owner),w=wt.query_nearest(sp.points(vert),all_matches=False,return_distance=True)
 faces,area,keep,locked,roofs,h,used=grade_apron(p,walk,tree,vert,t)
 report=dict(buildings=len(set(owner[used[~locked]])),triangles=int(sum(keep)),native_suggestions=int(guided[eligible].sum()),
  paving_m2=round(float(area[keep].sum()),3),unresolved_m2=round(float(area[~keep].sum()),4),rejected=int(sum(~keep)),
  locked=int(locked.sum()),seam_mm=round(float(abs(roofs[locked,2]-h[used][locked]).max(initial=0)*1000),6))
 print(p.name,report,flush=True)
 output.mkdir(parents=True,exist_ok=True)
 dest=output/(p.name+'.json')
 dest.write_text(json.dumps(dict(info=report,entrances=routes,unserved=failed,triangles=np.round(faces[keep],7).tolist()),separators=(',',':')))
 connected=connected or root/'records/connected'
 connected.mkdir(exist_ok=True)
 (connected/dest.with_suffix('.frontage.json').name).write_bytes(dest.read_bytes())
if __name__=='__main__':
 for site in sys.argv[2:] or list("123456"):
  name='place_'+site.zfill(2)
  cook(root/'check'/sys.argv[1]/name,root/'records/aprons'/(name+'.json'),root/'records/fronts')

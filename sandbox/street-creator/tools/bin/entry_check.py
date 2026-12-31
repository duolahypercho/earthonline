"""Verify geometric reach and human-scale clear width on the final ENU paving."""
from fronts import *
def check(p,scene=None):
 h=json.loads((p/'frontage.json').read_bytes())
 bl=json.loads((p/'buildings.json').read_bytes())['buildings']
 detail=None if scene is None else json.loads((scene/p.name/'scene_audit.json').read_bytes())['buildings']['frontages']
 data=load_glb_meshes(p/'street.glb')
 if (p/'horizon.glb').exists():data.update(load_glb_meshes(p/'horizon.glb'))
 walk=surf(data,lambda tag:tag.removeprefix("halo_")in ('sidewalk','driveway_apron','plaza','curb_ramp'))
 tree=sp.STRtree(polygons(walk))
 public=sp.union_all(polygons(walk),grid_size=.00005)
 at_door=sp.buffer(public,.003,quad_segs=2)
 # A floor needs to be contiguous across its whole section, including a
 # turn. Test a 1.219m horizontal envelope against the exported triangle union.
 min_width=float(opts['derived']['sidewalkClearPathMinM'])
 sites={b['id']:sp.Polygon(b['footprint_xy'])for b in bl}
 stats=collections.Counter()
 logs=[]
 defects=[]
 inactive=[]
 for bid,b in sites.items():
  routes=h['entrances'].get(bid,[])
  if not any(a['kind']!='garage' for a in routes):
   inactive.append([bid,round(b.area,1),round(b.distance(public),2)])
   continue
  stats['lots']+=1
  for r in routes:
   q=sp.LineString(r['axis'])
   width=r['width']
   stats[r['kind']]+=1
   miss=sp.difference(q,at_door).length
   lines=sp.LineString([q.interpolate(.020), *r["axis"][1:]]) if q.length>.021 else q
   envelope=sp.buffer(lines,min_width/2,cap_style='flat',join_style='mitre')
   cut=sp.difference(envelope,at_door)
   area=cut.area
   at=np.array(r['at'])
   n=np.array(r['out'])
   tangent=np.array([-n[1],n[0]])
   zz=None
   if detail and r['kind']!='garage':
    actual=[v for v in detail.get(bid,{}).get('openings',[])if v['kind']==r['kind']]
    if actual:
     door=min(actual,key=lambda v:np.linalg.norm(np.asarray(v['at'][:2])-at))
     of=float(np.linalg.norm(np.asarray(door['at'][:2])-at))
     at=np.asarray(door['at'][:2]);zz=float(door['at'][2])
    else:of=None
   else:of=None
   points=at[None,:]+.035*n+np.linspace(-.46,.46,7)[:,None]*tangent
   pad,z=walk_height(walk,points,tree)
   # Evaluate the true triangle plane at the door center.
   pt=points[3]; ts=tree.query(sp.Point(pt),predicate="intersects")
   grade=None
   for f in walk[ts]:
    u=np.cross(f[1]-f[0],f[2]-f[0])
    if abs(u[2])>1e-7:grade=float(f[0,2]-(u[:2]@(pt-f[0,:2]))/u[2]);break
   issue=[]
   if miss>.005:issue.append('path_gap')
   if area>.005:issue.append('clear_width')
   if pad.max()>.025:issue.append('landing')
   if detail and r['kind']!='garage':
    if of is None or of>.18:issue.append('door_missing')
    elif grade is None or abs(zz-grade)>.026:issue.append('door_step')
    else:stats['at_grade']+=1
   item=dict(id=bid,kind=r['kind'],axis=r['axis'],length=r['length'],width=width,source=r['source'],
             gap=round(miss,5),edge_loss=round(area,5),grade=grade,offset=of,threshold=zz,issues=issue)
   logs.append(item)
   if issue:defects.append(item)
   else:stats['pass']+=1
   stats.update(issue)
 report=dict(totals=dict(stats),min_clear_width=min_width,unserved=inactive,connections=logs,defects=defects)
 (p/('entry_check.json' if scene is None else 'door_check.json')).write_text(json.dumps(report,indent=2))
 print(p.name,dict(stats),"without route",len(inactive),"misses",[(x['id'],x['issues'])for x in defects[:3]],flush=True)
 return not defects
if __name__=='__main__':
 sites=sorted((root/'check'/sys.argv[1]).glob('place_??'))
 ok=[check(p,root/'render'/sys.argv[2]if len(sys.argv)>2 else None) for p in sites if len(sys.argv)<3 or (root/'render'/sys.argv[2]/p.name/'scene_audit.json').exists()]
 sys.exit(not all(ok) or len(ok)!=6)

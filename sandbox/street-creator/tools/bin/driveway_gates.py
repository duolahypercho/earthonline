"""Only let a procedural bay open onto a continuous dropped driveway."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import shapely as sp

def aprons(layers):
    parts=[]
    for m in layers.values():
        if m['tag'].removeprefix('halo_')!='driveway_apron':continue
        faces=m['pos'][m['tris']][:,:,:2]
        parts.extend(sp.polygons(faces))
    return sp.union_all(parts,grid_size=.00005)

def can_reach(o,public,cut):
    """All three vehicle traces must reach one break in the actual curb."""
    if o['kind']!='garage':return True
    if cut.is_empty or o['width']<2.44:return False
    a=np.asarray(o['at'][:2],float)
    out=np.asarray(o['out'],float)
    out=out/np.linalg.norm(out)
    n=np.array([-out[1],out[0]])
    pavement=public.buffer(.003,quad_segs=2)
    # Check beyond the frontage and up to the inner edge of the flare.
    for apron in sp.get_parts(cut):
        for u in (0.,-1.1,1.1):
            start=a+u*n
            line=sp.LineString([start,start+out*25.])
            crossing=sp.intersection(line,apron)
            if crossing.is_empty or crossing.length<.1:break
            inside=line.project(sp.Point(*sp.shortest_line(sp.Point(start),crossing).coords[-1]))
            probe=sp.intersection(line,public)
            if probe.is_empty:break
            near=sp.Point(start).distance(probe)
            if near>inside+.003:break
            if not pavement.covers(sp.LineString([line.interpolate(near),line.interpolate(inside+.05)])):break
        else:return True
    return False

def filter_openings(data,walk,detail):
    """The facade generator may propose a garage where the street has none."""
    public=sp.union_all(sp.polygons(walk[:,:,:2]),grid_size=.00005)
    cut=aprons(data)
    for block in detail.values():
        block['openings']=[o for o in block.get('openings',[]) if can_reach(o,public,cut)]

def migrate(label,group,dest,idx):
    from fronts import root,load_glb_meshes,surf,polygons
    site='place_'+str(idx).zfill(2)
    out=root/'records'/dest
    out.mkdir(exist_ok=True)
    p=root/'check'/label/site
    src=root/'records'/group
    layers=load_glb_meshes(p/'street.glb')
    layers.update(load_glb_meshes(p/'horizon.glb'))
    cut=aprons(layers)
    public=sp.union_all(polygons(surf(layers,lambda t:t.removeprefix('halo_')in ('sidewalk','driveway_apron'))),grid_size=.00005)
    name=site+'.frontage.json'
    assert not (out/name).exists()
    f=json.loads((src/name).read_bytes())
    removed=[]
    for key,arr in f['entrances'].items():
        refused=[o for o in arr if not can_reach(o,public,cut)]
        removed.extend((key,a)for a in refused)
        f['entrances'][key]=[o for o in arr if o not in refused]
        assert any(o['kind']!='garage'for o in f['entrances'][key])
    # Isolated deeper cuts through lawns are private access spurs. Keep
    # continuous street-front paving intact and clip no shared thresholds.
    tris=sp.polygons(np.array(f['triangles'])[:,:,:2])
    mask=np.zeros(len(tris),bool)
    paved=sp.get_parts(sp.union_all(tris,grid_size=.00001))
    for key,a in removed:
        if a['length']<=1.55:continue
        start=sp.Point(*a['at'])
        island=min(paved,key=lambda g:g.distance(start))
        if island.distance(start)>.01:continue
        protected=[sp.LineString(d['axis'])for v in f['entrances'].values()for d in v]
        if any(island.distance(line)<.01 for line in protected):
            raise RuntimeError('Regenerate the shared lead against a bare export: '+key)
        assert island.area<=a['length']*a['width']*1.1
        mask |= sp.covers(island.buffer(.0001),sp.centroid(tris))
    f['triangles']=[t for t,k in zip(f['triangles'],mask)if not k]
    f['info']['triangles']=len(f['triangles'])
    f['info']['paving_m2']=round(float(sp.area(tris[~mask]).sum()),4)
    for q in src.glob(site+'*.json'):
        if q.name!=name:shutil.copy2(q,out/q.name)
    (out/name).write_text(json.dumps(f,separators=(',',':'),allow_nan=False))
    print(site,'omitted',[(k,a['kind'])for k,a in removed],'spur_m2',round(float(sp.area(tris[mask]).sum()),3),flush=True)

def test():
    door=dict(at=[0.,0.],out=[0.,1.],width=2.6,kind='garage')
    walk=sp.box(-4.,2.,4.,6.)
    cut=sp.box(-2.,5.,2.,6.)
    assert can_reach(door,walk,cut)
    assert not can_reach(door,walk,sp.Polygon())
    assert not can_reach(door,walk,sp.box(0.,5.,4.,6.))
    assert not can_reach(door,walk,sp.box(-2.,7.,2.,9.))
    assert not can_reach(door,walk.difference(sp.box(-2.,3.,2.,4.)),cut)
    assert can_reach(dict(door,kind='door'),walk,sp.Polygon())

if __name__=='__main__':
    test()
    for n in sys.argv[4:]:migrate(*sys.argv[1:4],n)

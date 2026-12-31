"""Independent plan check from door approaches through public paving to street edges."""
from pathlib import Path
import sys,json
import numpy as np
import shapely as sp
from spatial import load_glb_meshes
root=Path(__file__).resolve().parents[1]

def check(p, out):
    data=load_glb_meshes(p/'street.glb')
    data.update(load_glb_meshes(p/'horizon.glb'))
    def shapes(want):
        points=np.concatenate([m['pos'][m['tris']][:,:,:2] for m in data.values()
                      if m['tag'].removeprefix('halo_') in want],axis=0).astype(float)
        geom=sp.polygons(points)
        return geom[sp.area(geom)>1.e-8]
    def merge(polys):
        return sp.union_all(polys,grid_size=.00005)
    access=merge(shapes(('sidewalk','driveway_apron','plaza','curb_ramp')))
    kerbs=shapes(('curb_top','curb_top_red','curb_ramp'))
    ramps=shapes(('curb_ramp',))
    bays=shapes(('gutter','asphalt','junction_pad','bike_lane'))
    roadidx=sp.STRtree(bays)
    bordering=kerbs[sp.distance(kerbs,bays[roadidx.nearest(kerbs)])<=.025]
    # Only a kerb beside a real road surface qualifies as a destination.
    keys={'edge':sp.STRtree(bordering),'ramp':sp.STRtree(ramps),'road':roadidx}
    entries=json.loads((p/'entry_check.json').read_bytes())['connections']
    common=[]
    for radius in (.35,.6095):
        # Sub-millimetre seams at the exported triangle edges are not physical obstacles.
        body=sp.buffer(sp.buffer(access,.001,quad_segs=2),-radius-.001,quad_segs=6)
        areas=sp.get_parts(body)
        tree=sp.STRtree(areas)
        available=sp.area(areas)
        distance={k:sp.distance(areas,t.geometries[t.nearest(areas)]) for k,t in keys.items()}
        records=[]
        for rec in entries:
            end=sp.Point(rec['axis'][-1])
            which=tree.nearest(end)
            e={'id':rec['id'],'kind':rec['kind'],'end':list(end.coords[0]),'component':int(which),
               'area_m2':round(available[which],3),'inside_gap_m':float(round(end.distance(areas[which]),4))}
            for k,d in distance.items():
                e[k+'_gap_m']=float(round(d[which],4))
            records.append(e)
        tip=max(t['inside_gap_m'] for t in records)
        isolated=[r for r in records if r['edge_gap_m']>radius+.025 and r['road_gap_m']>radius+.025]
        print(p.name,radius,len(entries),'components',len(set(r['component'] for r in records)),
              'endpoint within',tip,'to street',len(entries)-len(isolated),'to ramp',sum(t['ramp_gap_m']<=radius+.025 for t in records),
              'isolated',[e['id'] for e in isolated][:8],flush=True)
        common.append(dict(radius=radius,records=records,isolated=isolated))
    out.mkdir(exist_ok=True,parents=True)
    (out/(p.name+'.json')).write_text(json.dumps(common,indent=2))

if __name__=='__main__':
    for p in sorted((root/'check'/sys.argv[1]).glob('place_??')):
        check(p,root/'logs'/'public_access'/sys.argv[1])

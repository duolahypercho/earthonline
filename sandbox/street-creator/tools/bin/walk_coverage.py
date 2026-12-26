"""Which surveyed walking links were folded into a street edge with no equivalent ground?"""
from pathlib import Path
import numpy as np, shapely as sp, json, sys
from spatial import load_glb_meshes
root=Path(__file__).resolve().parents[1]
def check(p,out,records):
    read=lambda k:json.loads((p/(k+'.json')).read_bytes())
    ox,_,oz=read('metadata')['origin_game_xyz']
    line=lambda pts:sp.LineString((np.array(pts)-[ox,oz])*[1,-1])
    src=read('source')
    net=read('network')['corridors']
    scene=load_glb_meshes(p/'street.glb')
    scene.update(load_glb_meshes(p/'horizon.glb'))
    def geom(want):
        faces=np.concatenate([m['pos'][m['tris']][:,:,:2] for m in scene.values()
                      if m['tag'].removeprefix('halo_') in want],axis=0)
        return sp.STRtree(sp.polygons(faces))
    def gap(index,pts):
        return sp.distance(pts,index.geometries[index.nearest(pts)])
    walks=geom(('sidewalk','plaza','driveway_apron','curb_ramp','marking_crosswalk','curb_top','curb_top_red'))
    roads=geom(('junction_pad','gutter','asphalt','bike_lane','parking_lot'))
    walls=sp.STRtree([sp.Polygon(b['footprint_xy'])for b in read('buildings')['buildings']])
    core=float(read('metadata')['radius_m'])
    tags=json.loads((root/'records'/records/(p.name+'.json')).read_bytes())['ways']
    folded={i:c for c in net for i in c['sidewalk_evidence']['folded_footway_ids']}
    represented={i:c for c in net for i in c['source_way_ids']}
    results=[]
    for w in src['ways']:
        if w['highway']not in ('footway','pedestrian','steps','path','cycleway','bridleway','track') or w['layer'] or len(w['points'])<2:continue
        way=w['id']
        path=line(w['points']);t=tags.get(way,{})
        length=path.length
        q=np.arange(.125,length,.25)
        pts=sp.line_interpolate_point(path,q)
        inside=sp.distance(pts,sp.Point([0,0]))<=core
        if not inside.any():continue
        loc=q[inside]
        pts=pts[inside]
        a=gap(walks,pts);b=gap(roads,pts);w0=gap(walls,pts)
        missing=(a>1.5)&(b>1.5)&(w0>.8)
        free_len=sum(missing)*.25
        status='mapped' if way in represented else 'folded' if way in folded else 'dropped'
        via=folded.get(way,{}).get('name','')
        sections=sorted([(float(loc[seg[0]]-.125),float(loc[seg[-1]]+.125)) for seg in np.split(np.flatnonzero(missing),np.flatnonzero(np.diff(np.flatnonzero(missing))>1)+1)if len(seg)],key=lambda w:w[0]-w[1])
        rec=dict(id=way,tag=w['highway'],name=w['name'],surface=t.get('surface'),sidewalk=t.get('footway'),access=t.get('foot',t.get('access')),
            status=status,via=via,points=sp.get_coordinates(path).round(3).tolist(),sampled_m=len(pts)*.25,missing_m=float(free_len),missing=sections,far_m=round(float(a.max()),3))
        results.append(rec)
    important=[v for v in results if v['missing'] and v['missing'][0][1]-v['missing'][0][0]>=1.5]
    out.mkdir(parents=True,exist_ok=True)
    (out/(p.name+'.json')).write_text(json.dumps(results,indent=1))
    print(p.name,len(results),'candidates',len(important),round(sum(v['missing_m']for v in important),1),'m',flush=True)
    for a in sorted(important,key=lambda v:-v['missing_m'])[:9]:print(' ',a['id'],a['name'] or a['sidewalk'] or a['tag'],a['status'],a['via'],a['missing_m'],a['far_m'])
if __name__=='__main__':
    for p in sorted((root/'check'/sys.argv[1]).glob('place_??')):
        check(p,root/'logs'/'walk_coverage'/sys.argv[1],sys.argv[2] if len(sys.argv)>2 else sys.argv[1])

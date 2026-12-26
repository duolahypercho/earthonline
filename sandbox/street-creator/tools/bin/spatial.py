"""Independent polygon checks on the actual emitted triangles in metres."""
import sys,json,collections,math,hashlib
from pathlib import Path
import numpy as np
import shapely as sp
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'pov/builder/scripts'))
from cpu_verifier import load_glb_meshes
def clean(f):
    s=sp.make_valid(sp.Polygon(f))
    return s if s.is_valid else s.buffer(0)
def check(p):
    read=lambda k:json.load(open(p/(k+'.json')))
    rec=json.load(open(root/'records'/(p.name+'.json')))
    x,_,z=read('metadata')['origin_game_xyz']
    bldg=read('buildings')['buildings']
    b=np.array([clean(s['footprint_xy']) for s in bldg],dtype=object)
    bt=sp.STRtree(b)
    bi,bj=bt.query(b,predicate='intersects')
    m=bi<bj
    bb=float(np.sum(sp.area(sp.intersection(b[bi[m]],b[bj[m]]))))
    props=read('props')['props']
    total=collections.Counter()
    checks=collections.Counter()
    sign_pts=np.array([[r['point'][0]-x,z-r['point'][1]] for r in rec.get('survey_signs',[])])
    area=0.;gd=[];lane_roll=collections.Counter()
    surfaces=load_glb_meshes(p/'street.glb')
    if (p/'horizon.glb').is_file():surfaces.update(load_glb_meshes(p/'horizon.glb'))
    for mesh in surfaces.values():
        tag=mesh['tag']
        tris=mesh['pos'][mesh['tris']][:,:,:2]
        ts=sp.polygons(tris)
        ts=ts[sp.area(ts)>1e-8]
        if not len(ts):continue
        ti,bj=bt.query(ts,predicate='intersects')
        if len(bj):
            areas=sp.area(sp.intersection(ts[ti],b[bj]))
            if np.max(areas)>1e-7:total[tag]=float(np.sum(areas))
        checks[tag]=len(ts)
        if tag in ('sidewalk','verge'):gd.append(ts)
        if tag=='rail':lane_roll['rail_triangles']=len(ts)
    feet=np.concatenate(gd)
    if len(sign_pts):
        _,dist=sp.STRtree(feet).query_nearest(sp.points(sign_pts),return_distance=True,all_matches=False)
        lane_roll['raw_sign_distance_to_walk_m']=[round(float(s),3) for s in np.percentile(dist,[50,90,95,100])]
    posts=[]
    for e in props:
        a0=e['pos_xyz']
        if not e.get('radius_m'):continue
        clearance=float(np.min(sp.distance(sp.Point(a0[0],a0[1]),b)))-e['radius_m']
        if clearance<0:posts.append((e['id'],clearance))
    report=dict(buildings=len(b),building_pair_overlap_m2=bb,area_by_tag_m2=dict(total),
        street_overlap_m2=sum(total.values()),projected_triangles=sum(checks.values()),surfaces=dict(checks),props_inside_buildings=posts,**lane_roll)
    (p/'spatial.json').write_text(json.dumps(report,indent=2))
    print(p.name,'footprints',len(b),'tested',sum(checks.values()),'overlap m2',sum(total.values()),'between buildings',round(bb,5),'posts',len(posts),dict(lane_roll),flush=True)
    return not total and bb<1e-5 and not posts
if __name__=='__main__':
    mask=[check(p) for p in sorted((root/'check'/sys.argv[1]).glob('place_*'))]
    sys.exit(len(mask)!=6 or not all(mask))

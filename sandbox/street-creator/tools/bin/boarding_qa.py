"""Walk the mapped connector on the finished product, verify top and both faces."""
from spatial import root,load_glb_meshes
import numpy as np
import shapely as sp
import json,sys,math

def check(p):
    read=lambda k: json.loads((p/(k+'.json')).read_bytes())
    src=read('source')
    areas=[b for m in src['curb_profiles'].values() for b in m.get('trackside',{}).get('boarding',[])]
    if not areas:return []
    x,z=read('metadata')['origin_game_xyz'][::2]
    origin=read('metadata')['origin_game_xyz']
    tags=[];ts=[]
    for m in load_glb_meshes(p/'street.glb').values():
        t=m['pos'][m['tris']]
        ts.append(t)
        tags+=[m['tag']]*len(t)
    ts=np.concatenate(ts).astype(np.float64)
    tags=np.array(tags)
    poly=sp.polygons(ts[:,:,:2]); area=sp.area(poly)
    index=sp.STRtree(poly)
    def hits(point):
        out=[]
        for i in index.query(sp.Point(point),predicate='intersects'):
            if area[i]<1e-7:continue
            t=ts[i]
            z=np.linalg.solve(np.vstack([t[:,:2].T,[1,1,1]]),[*point,1])@t[:,2]
            out.append((tags[i].item(),float(z)))
        return sorted(out,key=lambda a:-a[1])
    report=[];samples=[]
    to_local=lambda pts: (np.array(pts)-[x,z])*[1,-1]
    foot={'sidewalk','curb_top','curb_top_red'}
    road={'asphalt','gutter','junction_pad'}
    for b in areas:
        access=to_local(b['access']);q=to_local(b['corners'])
        center=q.mean(0)
        rays=sp.LineString([*access,center])
        missing=[];overlaps=[];series=[];walk_width=[]
        for ia,(a,c) in enumerate(zip(rays.coords,list(rays.coords)[1:])):
            delta=np.array(c)-a;dist=np.linalg.norm(delta)
            u=np.array([-delta[1],delta[0]])/dist
            n=math.ceil(dist/.05)
            row=[]
            for ix in range(n+1):
                m=np.array(a)+delta*ix/n
                strip=[]
                # Tests a 1.22 m human envelope, including 1.98 m of headroom.
                for lateral in np.linspace(-.61,.61,9):
                    pos=m+u*lateral
                    h=hits(pos)
                    floor=[y for k,y in h if k in foot]
                    if not floor:
                        missing.append((ia,ix,round(float(lateral),3),'paving'))
                        continue
                    if any(k=='handrail' and 0.04<y-floor[0]<1.98 for k,y in h):
                        missing.append((ia,ix,round(float(lateral),3),'guard'))
                    if any(k in road for k,_ in h):overlaps.append((ia,ix))
                    strip.append(floor[0])
                    if abs(lateral)<.0001 and ix%2==0:
                        samples.append(['walk',[float(pos[0]+x),float(floor[0]+origin[1]),float(z-pos[1])]])
                row.append(strip[4] if len(strip)==9 else None)
            slopes=[abs(s0-s1)*n/dist for s0,s1 in zip(row,row[1:]) if s0 is not None and s1 is not None]
            series.append(dict(leg=ia,length=dist,n=n,worst=max(slopes,default=0),start=row[0],end=row[-1]))
        # Measure rail-to-landing and guard-to-landing contact on rendered geometry.
        sample=sp.Polygon(q)
        zone=rays.buffer(1.7).union(sample)
        ids=index.query(zone,predicate='intersects')
        metal=ids[(tags[ids]=='handrail')]
        rails=ids[(tags[ids]=='rail')]
        rail=sp.union_all(poly[rails])
        cut=sp.union_all(poly[ids[np.isin(tags[ids],list(foot))]])
        asphalt=sp.union_all(poly[ids[np.isin(tags[ids],list(road))]])
        overlap=sp.area(cut.intersection(asphalt).intersection(zone))
        posts=ts[metal].reshape(-1,3)
        near_track=[t for m in src['curb_profiles'].values() for t in m.get('trackside',{}).get('track_ids',[])]
        distance=min(sample.distance(sp.LineString(to_local(t['points']))) for t in src['rail_tracks'] if t['id'] in near_track)
        ok=(not missing and not overlaps and len(metal)>40 and max(i['worst'] for i in series)<.084
            and overlap<.01 and sp.area(rail.intersection(cut))<1e-6 and distance>1.2)
        report.append(dict(id=b['platform_id'],all_pass=bool(ok),area_m2=sample.area,
            mapped_height_m=b['height_m'],closest_track_axis_m=distance, asphalt_overlap_m2=overlap,
            legs=series,obstructions=len(missing),missing=missing[:5],buried_road=len(overlaps),
            handrail_triangles=len(metal)))
    (p/'boarding_qa.json').write_text(json.dumps(report,indent=2))
    (p/'boarding_probes.json').write_text(json.dumps(samples))
    return report

if __name__=='__main__':
    reports=[]
    for p in sorted((root/'check'/sys.argv[1]).glob("place_??")):reports.extend(check(p))
    print(json.dumps(reports,sort_keys=True))
    sys.exit(not reports or not all(r['all_pass']for r in reports))

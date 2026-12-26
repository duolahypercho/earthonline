"""Match procedural entrance reveals to the real public path without paving a garden."""
import numpy as np, shapely as sp, math, json
from collections import Counter
def fit_shopfront(opening,wall,used):
    """Project an earlier storefront plan onto its trimmed wall.

    A wider right of way can move the entire facade back and replace a
    straight edge by many short segments. Keep the same side of the shop,
    allow for two real door jambs, and do not cross a corner.
    """
    start=np.asarray(opening['at'][:2],float)
    if opening['kind'] not in ('store_door','door') or not isinstance(wall,sp.Polygon):
        yield opening
        return
    gap=wall.exterior.distance(sp.Point(start))
    if gap < .015:
        yield opening
        return
    old_out=np.asarray(opening['out'],float)
    old_out/=np.linalg.norm(old_out)
    ring=np.asarray(sp.orient_polygons(wall).exterior.coords)
    candidates=[]
    for a,b in zip(ring,ring[1:]):
        length=np.linalg.norm(b-a)
        if length<1.35:continue
        t=(b-a)/length
        n=np.array([t[1],-t[0]])
        if n.dot(old_out)<.95:continue
        # A retreat moves the face inward. A different parallel wall behind
        # the nearest one is never an eligible replacement.
        de=(start-a)@n
        if de<-.002 or de>gap+.12:continue
        margin=min(.38+.5*opening['width'],length*.5)
        u=np.clip((start-a)@t,margin,length-margin)
        q=a+u*t
        shift=abs((q-start)@t)
        # A recessed path cutting into a residential facade may need a
        # full jamb plus one leaf of lateral movement to clear the return.
        allowance=opening['width'] if opening['kind']=='store_door' else opening['width']+margin
        if shift>allowance or any(np.linalg.norm(q-r['at'])<opening['width'] for r in used):
            continue
        candidates.append((shift+de,q,n))
    for _,q,n in sorted(candidates,key=lambda row:row[0]):
        src='refitted_storefront' if opening['kind']=='store_door' else 'refitted_door'
        yield dict(opening,at=q.tolist(),out=n.tolist(),source=src)


def entrances(blocks, wall, walk, data, props, opts, other, parcels):
    # City sidewalk clearance from the native standards table. Leave a jamb's
    # width on each side of a private approach where the parcel permits.
    minimum = float(opts["derived"]["sidewalkClearPathMinM"])
    desired = max(minimum,1.524)
    transit = sp.union_all(walk,grid_size=.00005)
    streets=sp.get_parts(transit)
    sw = sp.STRtree(streets)
    def nearest(p):
        q = sp.Point(p)
        return np.asarray(sp.shortest_line(q,streets[sw.nearest(q)]).coords)[-1]
    wt=sp.STRtree(wall)
    barriers=sp.STRtree(other)
    sp.prepare(transit)
    obstacles=[]
    for prop in props:
        if prop['kind'] not in ('tree','sign','lamp','signal','hydrant','signal_pole'): continue
        at=prop.get('pos_xyz')
        if not at: continue
        obstacles.append(sp.Point(*at[:2]).buffer(.3 if prop["kind"]=="tree" else .1))
    if obstacles:
        obstacles=sp.union_all(obstacles)
        sp.prepare(obstacles)
    def route(o,commercial,allow_obstacle=False):
        start=np.asarray(o['at'][:2],float)
        n=np.asarray(o['out'],float)
        n/=np.linalg.norm(n)
        end=nearest(start)
        dist=np.linalg.norm(end-start)
        if dist>24: return
        # Favor a straight walk orthogonal to the door. Fall back to a jog
        # steering around a corner, and never route across a neighboring lot.
        choices=[]
        cast=sp.intersection(sp.LineString([start,start+n*min(28,3*dist+2)]),transit)
        if not cast.is_empty:
            direct=sp.shortest_line(sp.Point(start),cast)
            f=np.asarray(direct.coords[-1])
            choices.append([start,f])
        if dist>0 and n.dot(end-start)>0.85*dist:
            choices.append([start,end])
        for step in (1.0,1.8,3.0,4.2):
            ahead=start+step*n
            finish=nearest(ahead)
            if (finish-ahead).dot(n) >= -.05 and np.linalg.norm(ahead-finish)>.2:
                choices.append([start,ahead,finish])
        for vertices in choices:
            end=vertices[-1]
            delta=end-vertices[-2]
            length=np.linalg.norm(delta)
            if length<.01:continue
            tangent=delta/length
            line=sp.LineString(vertices)
            if line.length>max(6,dist*1.8+1.2) or line.length>25:continue
            if not sp.intersects(transit,sp.Point(end+tangent*.13)):continue
            if len(vertices)==2 and n.dot(tangent)<.8:continue
            if not allow_obstacle and obstacles and sp.intersects(obstacles,line.buffer(minimum*.50,cap_style='flat').difference(transit)): continue
            # Test the whole clear envelope outside the reveal plane.
            for width in ([max(2.44,o['width'])] if o['kind']=='garage' else [desired,minimum]):
                a=sp.LineString([start+n*.025,*vertices[1:]])
                plan=a.buffer(width*.5,cap_style='flat',join_style='mitre')
                hit=barriers.query(plan,predicate="intersects")
                if len(hit) and sp.area(sp.intersection(other[hit],plan)).sum()>.004:
                    continue
                hit=wt.query(plan,predicate="intersects")
                if len(hit) and sp.area(sp.intersection(wall[hit],plan)).sum()>.008:
                    continue
                opening=sp.LineString([start-n*.08,*vertices[1:-1],end+tangent*.92])
                apron=opening.buffer(width*.5,cap_style='flat',join_style='mitre')
                return dict(at=start.tolist(),out=n.tolist(),kind=o['kind'],width=round(width,4),
                            axis=[x.tolist() for x in vertices],length=round(line.length,4),
                            source=o.get('source','facade')),apron
    def alternatives(w,comm):
        vertices=np.asarray(sp.orient_polygons(w).exterior.coords)
        candidates=[]
        for a,b in zip(vertices,vertices[1:]):
            size=np.linalg.norm(b-a)
            if size<1.315: continue
            outward=np.array([b[1]-a[1],a[0]-b[0]])/size
            for t in ([.5,.3,.7] if size>=5 else [.5]):
                pos=a+t*(b-a)
                vec=nearest(pos)-pos
                if np.dot(outward,vec)<.50*np.linalg.norm(vec):continue
                loss=np.linalg.norm(vec)+.8*abs(t-.5)+.3*abs(vec@np.array([-outward[1],outward[0]]))+max(0.,2.5-size)
                candidates.append((loss,dict(at=list(pos),out=list(outward),kind='store_door' if comm else 'door',width=1.24,source='setback')))
        for _,o in sorted(candidates,key=lambda v:v[0]):
            r=route(o,comm)
            if r: return r
    routes={}; aprons=[]; failed=[]
    commercial=np.array([data.get(b["id"],{}).get("commercial",False) for b in blocks])
    for i,(b,w,c) in enumerate(zip(blocks,wall,commercial)):
        key=b['id']
        entries=data.get(key,{}).get('openings',[])
        picked=[]
        for o in entries:
            for fitted in fit_shopfront(o,w,picked):
                r=route(fitted,c)
                if r:
                    picked.append(r[0]);aprons.append(r[1])
                    break
        if not any(x['kind']!='garage' for x in picked) and isinstance(w,sp.Polygon):
            r=alternatives(w,c)
            if r:
                picked.append(r[0]);aprons.append(r[1])
            else: failed.append(key)
        if picked:routes[key]=picked
    from yard_paths import solve
    outcomes=solve(blocks,wall,parcels,transit,barriers,obstacles,routes,aprons,failed,minimum)
    if outcomes:print('Rear lots',outcomes,flush=True)
    count=Counter(x['kind']for a in routes.values() for x in a)
    count.update(setback=sum(int(x['source']=='setback')for a in routes.values()for x in a))
    print('entrances',len(routes),dict(count),'outside reach',failed,flush=True)
    return routes,aprons,commercial,failed

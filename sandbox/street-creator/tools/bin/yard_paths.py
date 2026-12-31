"""Resolve rear entrances through open, parcel-bounded yard space.
No paths through a neighboring house or across a mapped traffic surface.
"""
import numpy as np,shapely as sp,math,heapq
def axis_in_yard(yard,a,b):
    if not yard.covers(sp.Point(a)) or not yard.covers(sp.Point(b)):return
    if yard.covers(sp.LineString([a,b])):return [a,b]
    coords=sp.get_coordinates(yard.simplify(.025))
    if len(coords)>280:return
    pts=np.vstack((a,b,coords))
    sp.prepare(yard)
    # Exact segment visibility across a conservative, inset free polygon.
    todo=[(0.,0)];path={0:[0]};score={0:0.}
    while todo:
        so,i=heapq.heappop(todo)
        if i==1:return [pts[j]for j in path[i]]
        if so>score[i]:continue
        lengths=np.linalg.norm(pts-pts[i],axis=1)
        options=[j for j,L in enumerate(lengths)if L>.04 and so+L+.08<score.get(j,1e8)]
        if not options:continue
        links=sp.linestrings([[pts[i],pts[j]] for j in options])
        for j,ok in zip(options,sp.covers(yard,links)):
            if not ok:continue
            score[j]=so+lengths[j]+.08;path[j]=path[i]+[j]
            heapq.heappush(todo,(score[j],j))
def door_sites(poly,space):
    v=np.array(sp.orient_polygons(poly).exterior.coords)
    for a,b in zip(v,v[1:]):
        w=np.linalg.norm(a-b)
        if w<2.3:continue
        n=np.array([b[1]-a[1],a[0]-b[0]])/w
        for t in [.5,*([.275,.725]if w>4.8 else []),*([1.18/w,1-1.18/w]if w>7. else [])]:
            point=a+t*(b-a)
            for reach in [1.,.72]:
                pad=point+reach*n
                if space.covers(sp.Point(pad)):
                    yield point,n,pad
                    break
def solve(blocks,wall,records,transit,barriers,obstacles,routes,aprons,failed,minimum):
    if not failed:return {}
    lookup={b['id']:i for i,b in enumerate(blocks)}
    lots=sp.make_valid([sp.Polygon(x['outline'])for x in records])
    lt=sp.STRtree(lots)
    info={}
    for bid in list(failed):
        i=lookup[bid];building=wall[i]
        hits=lt.query(building,predicate='intersects')
        if not len(hits):
            # An un-parcelled park or campus. Clip to the open part of its
            # surroundings only. Do not cross any known property boundary.
            extent=building.buffer(32.,quad_segs=4)
            nearby=lt.query(extent,predicate="intersects")
            area=extent.difference(sp.union_all(lots[nearby]))
            land=next((s for s in sp.get_parts(area) if s.intersects(building)),None)
            if land is None:info[bid]='no open land';continue
            entries=[v for v in sp.get_parts(land.intersection(transit.boundary)) if isinstance(v,sp.LineString) and v.length>1.]
        else:
            j=max(hits,key=lambda j:building.intersection(lots[j]).area)
            land=lots[j]
            if not isinstance(land,sp.Polygon): info[bid]='unresolved parcel outline';continue
            entries=[sp.LineString(x)for x in records[j]['fronts'] if len(x)>1]
        same=[k for k,w in enumerate(wall) if k!=i and w.intersection(land).area>max(6,min(12.,w.area*.1))]
        walls=sp.union_all([w for w in wall if w.distance(land)<.7])
        hard=barriers.geometries[barriers.query(land.buffer(.6))]
        solids=sp.union_all([walls,*hard,*( [obstacles] if obstacles else [] )])
        free=land.difference(solids)
        ways=[]
        for width in (1.524,minimum):
            inset=free.buffer(-width/2-.04,quad_segs=3)
            zones=sp.get_parts(inset)
            for area in zones:
                if not isinstance(area,sp.Polygon) or area.distance(building)>1.1:continue
                exits=[]
                for frontage in entries:
                    if frontage.distance(area)>2.4:continue
                    for d in np.arange(.85,frontage.length-.65,1.1):
                        q=frontage.interpolate(d)
                        f=sp.shortest_line(q,area).coords[-1]
                        e=sp.shortest_line(q,transit).coords[-1]
                        if np.linalg.norm(np.subtract(e,f))>4.6:continue
                        if np.linalg.norm(np.subtract(e,f))<.08:
                            direct=np.array(e)-np.asarray(building.centroid.coords[0])
                            f=np.asarray(e)-direct/np.linalg.norm(direct)*.85
                            if not area.covers(sp.Point(f)): continue
                        exits.append((np.array(e),np.array(f),None,None))
                # If the front of the parcel is occupied, a side-by-side
                # house and outbuilding can share a private rear walk.
                for k in same:
                    parent=blocks[k]['id']
                    if parent not in routes or wall[k].distance(building)>10.:continue
                    for pos,n,last in door_sites(wall[k],area):
                        if any(np.linalg.norm(pos-r['at'])<2.5 for r in routes[parent]):continue
                        exits.append((pos,last,parent,n))
                if len(exits)>25:
                    exits=sorted(exits,key=lambda e:building.distance(sp.Point(e[0])))[:25]
                for at,n,first in door_sites(building,area):
                    for end,last,parent,n2 in exits:
                        if np.linalg.norm(at-end)<1.7:continue
                        if np.linalg.norm(first-last)<.06:continue
                        axis=axis_in_yard(area,first,last)
                        if not axis:continue
                        axis=[at,*axis,end]
                        L=sp.LineString(axis)
                        if not L.is_simple or L.length>38:continue
                        # Keep 1.2 m clear on bends too.
                        clearance=L.buffer(minimum/2+.003,cap_style='flat',join_style='mitre')
                        footprint=L.buffer(width/2,cap_style='flat',join_style='round').union(clearance)
                        if footprint.intersection(solids).area>.003:continue
                        if parent and footprint.difference(land).area>.002:continue
                        if not parent and len(hits):
                            outside=footprint.difference(land.buffer(.04)).difference(transit)
                            if not outside.is_empty and outside.distance(sp.union_all(entries))>1.:continue
                        kind='shared_yard' if parent else 'parcel'
                        score=(100. if parent else 0.)+L.length+max(0,1.52-width)*4.+len(axis)*.2
                        def spec(points,out):
                            return dict(at=points[0].tolist(),out=out.tolist(),kind='door',width=round(width,4),
                                        axis=[e.tolist()for e in points],length=round(L.length,4),source=kind)
                        support=end-last if parent is None else -n2
                        span=sp.LineString([at-.08*n,*axis[1:-1],end+support/np.linalg.norm(support)*(.45 if parent is None else .08)])
                        ways.append((score,spec(axis,n),span.buffer(width/2,cap_style='flat',join_style='round').union(clearance),parent,
                                     spec(axis[::-1],n2)if parent else None))
        if ways:
            _,r,h,parent,r2=min(ways,key=lambda v:v[0])
            routes.setdefault(bid,[]).append(r);aprons.append(h)
            if parent:routes[parent].append(r2)
            failed.remove(bid)
            info[bid]=[r['source'],parent,r['length']]
        else:info[bid]='no clear parcel approach' if entries else 'no open property line'
    return info

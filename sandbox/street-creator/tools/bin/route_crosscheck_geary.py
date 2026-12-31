"""Geary x 26th, overlapping observed right-lane and roadway evidence."""
import json, sys
from pathlib import Path
import numpy as np
import shapely as sp
from route_crosscheck_bus_map import Map, root, read, length, unit, interpolate
from route_crosscheck_muni import project
from swept_vehicle import normal
from spatial import load_glb_meshes


def measure(label):
    m=Map(4,label)
    source=read(m.folder,"source")
    frame=source["frame"]
    geary=next(c for c in read(m.folder,"network")["clusters"]
               if length(np.array(c["center"])-m.origin[[0,2]])<8.)
    anchor=(np.asarray(geary["center"])-m.origin[[0,2]])*[1,-1]
    surveys=json.loads((root/"records/curbs/place_04.curbs.geojson").read_text())
    curbs=[]
    for s in surveys["features"]:
        props=s["properties"]
        if not (props["BLOCKFACE_NAME"] or "").startswith("GEARY-BLVD-6"):continue
        line=sp.LineString(project(np.array(s["geometry"]["coordinates"]),m.origin,frame))
        if line.distance(sp.Point(anchor))<55.:curbs.append(line)
    curb=sp.union_all(curbs)
    markings={}
    for g in load_glb_meshes(m.folder/"street.glb").values():
        if g["tag"] not in ("marking_white","curb_top","curb_top_red","asphalt","gutter","median"):continue
        tri=g["pos"][g["tris"]][:,:,:2]
        shapes=sp.polygons(tri)
        markings[g["tag"]]=sp.union_all(shapes[sp.area(shapes)>1.e-7])
    pavement=sp.union_all([markings[k] for k in ("asphalt","gutter")])
    curb_top=sp.union_all([markings[k] for k in ("curb_top","curb_top_red")])
    selected=[(k,l) for k,l in m.lanes.items() if l["kind"]=="BusOnly" and
              sp.LineString(m.path[k]).distance(sp.Point(anchor))<23.]
    assert len(selected)==4
    rows=[]
    for k,l in selected:
        corridor=l["corridor_id"]
        path=m.path[k]
        center=sp.LineString(path)
        inward=sp.LineString([p for p in path])
        tangent=unit(path[-1]-path[0])
        out=-normal(tangent)
        lane_width=l["width_m"]
        strips=next(q["strips"] for q in read(m.folder,"sections") if q["corridor_id"]==corridor)
        strip=next(s for s in strips if s["kind"]=="BusOnly" and s["direction"]==l["direction"])
        assert abs(strip["u_hi"]-strip["u_lo"]-lane_width)<1.e-8
        item=dict(lane_id=k,way_id=l["way_id"],corridor_id=corridor,direction=l["direction"],
                  travel="east" if tangent[0]>0 else "west",width_m=lane_width,
                  endpoints=np.round(path[[0,-1]],4).tolist(),surveyed_curb_width_m=source["curb_profiles"][str(corridor)]["width_m"],stations=[])
        for s in np.arange(1.5,center.length-1.,.25):
            q=np.array(center.interpolate(s).coords[0])
            axis=sp.LineString([q-out*34.,q+out*12.])
            def intervals(g):
                return sorted((min((np.asarray(t.coords)-q)@out),max((np.asarray(t.coords)-q)@out))
                              for t in sp.get_parts(axis.intersection(g)) if t.geom_type in ("Point","LineString") and not t.is_empty)
            raw=intervals(curb)
            if len(raw)!=2:continue
            rendered=intervals(curb_top)
            bands=intervals(markings["marking_white"])
            marks=[(a+b)*.5 for a,b in bands if b-a<.25]
            possible=[v for v in marks if abs(abs(v)-lane_width*.5)<.45]
            physical=intervals(pavement)
            road=next((v for v in physical if v[0]<=-.1 and v[1]>=.1),None)
            item["stations"].append(dict(xy=np.round(q,3).tolist(),surveyed_width=raw[1][0]-raw[0][0],
                           outboard_survey_curb=raw[1][0],outboard_emitted_curb=min([a for a,b in rendered if a>0],default=None),
                           supported=bool(road and road[0]<-lane_width/2 and road[1]>lane_width/2),
                           stripe_edge_offsets=possible))
        rows.append(item)
        print(item['way_id'],item['travel'],"lane",lane_width,"start/end",item["endpoints"])
        rr=item["stations"]
        print("stations",len(rr),"fully supported",sum(q["supported"] for q in rr))
        for key in ("surveyed_width","outboard_survey_curb","outboard_emitted_curb"):
            vals=[r[key] for r in rr if r[key] is not None]
            if vals:print(key,np.round([np.min(vals),np.median(vals),np.max(vals)],4).tolist())
        mark=[u for r in rr for u in r["stripe_edge_offsets"]]
        print("painted boundaries",len(mark),"offsets",np.round(np.unique(np.round(mark,2)),2).tolist())
    result=root/f"logs/route-crosscheck-geary-{label}.json"
    result.write_text(json.dumps(dict(label=label,rows=rows),separators=(",",":"))+"\n")


if __name__=="__main__":measure(sys.argv[1])

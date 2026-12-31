"""Construct a separate armfit trial from municipal curb and island traces."""
import json,sys,hashlib,shutil,math
from pathlib import Path
from collections import Counter
import numpy as np
import shapely as sp
from route_crosscheck_bus_map import Map,root,read,unit,length
from route_crosscheck_muni import project
from swept_vehicle import normal


def read_json(p):
    return json.loads(p.read_text())


def hash_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def trace(label):
    m=Map(3,label)
    source=read(m.folder,"source")
    inventory=root/"records/mobility/place_03.json"
    records=read_json(inventory)
    frame=source["frame"]
    curbs=root/"records/curbs/place_03.curbs.geojson"
    lines={f["id"]:sp.LineString(project(np.array(f["geometry"]["coordinates"]),m.origin,frame))
           for f in read_json(curbs)["features"]}
    raw=read_json(root/"logs/reference_nodes_03.json")
    assert raw["sha256"]==records["alignment_source"]["sha256"]
    ways={s["id"]:s for s in raw["ways"]}
    mapping={"8916921":([6602853],[6630273]),"49847733":([6602852],[6630273]),
             "8919919":([6606560,6615925],[6636672,6637213,6646486]),
             "29496465":([6617366],[6652627])}
    measurements={}
    for key,(banks,islands) in mapping.items():
        w=ways[key]
        assert w["tags"]==records["ways"][key] and "lanes" not in w["tags"]
        line=sp.LineString(w["xy"])
        stations=[]
        for d in np.arange(7.,line.length-7.,1.):
            q=np.array(line.interpolate(d).coords[0])
            tangent=unit(np.array(line.interpolate(d+.5).coords[0])-np.array(line.interpolate(d-.5).coords[0]))
            side=normal(tangent)
            axis=sp.LineString([q-side*10.,q+side*10.])
            hits=[]
            for k in banks+islands:
                for q1 in sp.get_parts(lines[k].intersection(axis)):
                    if q1.geom_type!="Point" or q1.is_empty:continue
                    offset=float((np.array(q1.coords[0])-q)@side)
                    hits.append((offset,k))
            outer=[v for v in hits if v[1] in banks and -5.5<v[0]<-.5]
            inner=[v for v in hits if v[1] in islands and .5<v[0]<4.]
            if not outer or not inner:continue
            a,b=max(outer),min(inner)
            width=b[0]-a[0]
            if width<2.65 or width>6.:continue
            stations.append(dict(station_m=float(d),point=q.tolist(),width_m=width,left_m=b[0],right_m=-a[0],
                                 island=b[1],curb=a[1]))
        assert len(stations)>=15
        width=float(np.median([s["width_m"] for s in stations]))
        measurements[key]=dict(way_id=key,outer=banks,inner=islands,median_width_m=width,observations=stations)
        print(key,len(stations),"span",np.round(np.percentile([r['width_m']for r in stations],[5,50,95]),3).tolist())
    net=read(m.folder,"network")
    for c in net["corridors"]:
        matching=set(c["source_way_ids"]) & set(measurements)
        if not matching:continue
        way,=matching
        samples=measurements[way]["observations"]
        # Corridor-specific statistics must use the original, untrimmed line.
        q=np.array(c["points"] if "points" in c else c["centerline"])
        span=sp.LineString((q-m.origin[[0,2]])*[1,-1])
        nearby=[r for r in samples if span.distance(sp.Point(r["point"]))<3.5]
        if len(nearby)<4:continue
        w=float(np.median([r["width_m"] for r in nearby]))
        records["curb_profiles"][str(c["id"])]=dict(width_m=w,parking=[False,False],samples=len(nearby))
        print("profile",c['id'],way,round(w,3),len(nearby))
    target=root/"records/armfit"
    target.mkdir(exist_ok=True)
    dest=target/inventory.name
    assert not dest.exists(),"Trial already exists"
    shutil.copyfile(inventory.with_name("place_03.frontage.json"),target/"place_03.frontage.json")
    dest.write_text(json.dumps(records,sort_keys=True,separators=(",",":"))+"\n")
    audit=root/"logs/route-crosscheck-armfit-source03.json"
    audit.write_text(json.dumps(dict(official_curb_sha256=hash_file(curbs),osm_sha256=raw["sha256"],
                previous_record_sha256=hash_file(inventory),trial_record_sha256=hash_file(dest),ways=measurements),indent=2)+"\n")

if __name__=="__main__":trace(sys.argv[1])

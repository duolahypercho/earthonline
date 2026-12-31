"""Build a local, reversible surveyed-arm input from retained source observations."""
import json,sys,hashlib,shutil
import numpy as np
import shapely as sp
from route_crosscheck_bus_map import Map,root,read,length
from route_crosscheck_muni import project
from swept_vehicle import normal,unit
from pathlib import Path


def SHA(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def generate(name):
    m=Map(3,"curb6")
    old=root/"records/mobility"
    source=read(m.folder,"source")
    raw_file=root/"logs/reference_nodes_03.json"
    raw=json.loads(raw_file.read_bytes())
    survey_file=root/"logs/route-crosscheck-armfit-source03.json"
    survey=json.loads(survey_file.read_bytes())
    zone_file=root/"records/curbs/place_03.zones.geojson"
    zones=json.loads(zone_file.read_bytes())["features"]
    source_tags=json.loads((old/"place_03.json").read_bytes())["ways"]
    by_way={w["id"]:w for w in source["ways"]}
    source_nodes={w["id"]:w for w in raw["ways"]}
    target=set(survey["ways"])
    node_points={}
    for k in sorted(target):
        old_way=by_way[k]
        raw_way=source_nodes[k]
        assert source_tags[k]==raw_way["tags"]
        assert "lanes" not in source_tags[k] and old_way["oneway"]=="Forward"
        for node,p in zip((raw_way["refs"][0],raw_way["refs"][-1]),(old_way["points"][0],old_way["points"][-1])):
            if node in node_points:
                assert np.array_equal(node_points[node],p)
            node_points[node]=p
    rows=[]
    for k in sorted(target):
        w=by_way[k]
        raw_way=source_nodes[k]
        s=survey["ways"][k]
        pts=np.array(raw_way["xy"])
        game=pts*[1,-1]+m.origin[[0,2]]
        # Preserve shared raw node identity, and the existing coarser
        # endpoint for an adjacent road that is outside this observation.
        before=np.array(w["points"])
        for i,ref in enumerate(raw_way["refs"]):
            if ref in node_points:
                game[i]=node_points[ref]
        for i in [0,-1]:
            assert np.array_equal(game[i],before[i])
        measured=s["observations"]
        median=float(s["median_width_m"])
        width_range=np.percentile([p["width_m"] for p in measured],[5,95])
        station_axis=sp.LineString(pts)
        raw_centerline=game.copy()
        distance=np.r_[0.,np.cumsum(length(np.diff(pts,axis=0)))]
        survey_dist=np.array([p["station_m"] for p in measured])
        survey_offsets=np.array([(p["left_m"]-p["right_m"])*.5 for p in measured])
        # Interpolate curb midpoint offsets only at original unshared OSM vertices.
        # Median smoothing suppresses short curb cuts. Taper into shared nodes.
        trend=np.array([np.median(survey_offsets[abs(survey_dist-s)<7.]) for s in survey_dist])
        off=np.interp(distance,survey_dist,trend)
        fixed=np.array([ref in node_points for ref in raw_way["refs"]])
        nearest=np.min(abs(distance[:,None]-distance[fixed]),axis=1)
        off*=np.minimum(1.,nearest/10.)
        for i in np.flatnonzero(~fixed):
            a=unit(pts[i]-pts[i-1])
            b=unit(pts[i+1]-pts[i])
            shift=normal(unit(a+b))*off[i]
            game[i]+=shift*[1,-1]
        assert not np.any(length(game-raw_centerline)>1.5)
        assert sp.LineString(game).is_simple
        curb_zones=[]
        for z in zones:
            props=z["properties"]
            if props.get("street_name")!=w["name"].upper().replace("AVENUE","AVE"):continue
            q=project(np.asarray(z["geometry"]["coordinates"]),m.origin,source["frame"])
            line=sp.LineString(q)
            if not station_axis.distance(line)<4.:continue
            curb_zones.append(dict(id=props["objectid"],policy=props["cz_primary_curb_policy"],
                                   spaces=props.get("num_spaces"),side=props["side_of_street"]))
        rows.append(dict(id=k,name=w["name"],source_points=w["points"],centerline_xz=game.tolist(),
                         raw_centerline_xz=raw_centerline.tolist(),centering_offsets_m=off.tolist(),
                         osm_nodes=[int(x)for x in raw_way["refs"]],observed_tags=raw_way["tags"],
                         measured_span_m=median,width_range_m=width_range.tolist(),
                         curb_ids=s["outer"],island_ids=s["inner"],sample_count=len(measured),
                         inferred_lanes=1,parking_zones=curb_zones,
                         inference="Single directional carriageway, limited by surveyed curb and island widths; no two-lane marking or lane count is recorded."))
    output=dict(version=1,osm_sha256=raw["sha256"],curb_sha256=survey["official_curb_sha256"],
                zones_sha256=SHA(zone_file),measurement_sha256=SHA(survey_file),arms=rows)
    target_dir=root/"records"/name
    target_dir.mkdir(exist_ok=True)
    for k in ("place_03.json","place_03.frontage.json"):
        assert not (target_dir/k).exists()
        shutil.copyfile(old/k,target_dir/k)
    file=target_dir/"place_03.armfit.json"
    file.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(file.name, SHA(file),[(row["id"],row["sample_count"],round(row["measured_span_m"],3),len(row["parking_zones"]))for row in rows])
    print("DONE")


if __name__=="__main__":generate(sys.argv[1])

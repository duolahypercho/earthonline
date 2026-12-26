"""Evidence-only provenance sidecar for a scheduled, bus-specific right turn.

The caller supplies local copies of the official Muni feed and the pinned
OSM extract. Fail closed on contradictory restrictions or stale joins.
The sidecar contains no changes to car or bicycle lane assignments.
"""
import csv, gzip, hashlib, io, json, sys, zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from route_crosscheck_bus_map import Map, window
from swept_vehicle import read, root, length, unit

OSM_SHA="adf13b0a70df1c2d0134bf305a52d7589f0e8cd2d9ef3a06646102e60346c7ef"
GTFS_SHA="83902acaa5964eb07784ee5e6def5ac66a121a0fd05c1b126b62cd025f9d3f9e"
BEFORE,AFTER="396957154","397160212"
VIA=65320244


def require(expr,why):
    if not expr:raise ValueError(why)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def osm(path):
    require(sha(path)==OSM_SHA,"Unverified extract")
    ways={}
    restrictions=[]
    via=None
    with gzip.open(path,"rb") as src:
        stream=ET.iterparse(src,events=("start","end"))
        _,r=next(stream)
        for event,item in stream:
            if event!="end":continue
            key=item.get("id")
            if item.tag=="node" and key==str(VIA):
                via=dict(lat=float(item.get("lat")),lon=float(item.get("lon")),
                         tags={t.get("k"):t.get("v") for t in item.findall("tag")})
            if item.tag=="way" and key in (BEFORE,AFTER):
                ways[key]=dict(nodes=[int(t.get("ref")) for t in item.findall("nd")],
                               tags={t.get("k"):t.get("v") for t in item.findall("tag")},
                               version=int(item.get("version")),timestamp=item.get("timestamp"))
            if item.tag=="relation":
                members=[(m.get("ref"),m.get("role")) for m in item.findall("member")]
                if any(a in (BEFORE,AFTER,str(VIA)) for a,b in members):
                    tags={t.get("k"):t.get("v") for t in item.findall("tag")}
                    if tags.get("type","").startswith("restriction") or "restriction" in tags:
                        restrictions.append(dict(id=key,members=members,tags=tags))
            if item.tag in ("node","way","relation"):r.clear()
    require(via is not None and len(ways)==2,"Missing raw turn evidence")
    require(set(ways[BEFORE]["nodes"])&set(ways[AFTER]["nodes"])=={VIA},"Ambiguous shared node")
    require(ways[BEFORE]["nodes"][-1]==ways[AFTER]["nodes"][-1]==VIA,"Incorrect bearing")
    require(not any(any(k==str(VIA) for k,role in relation["members"]) for relation in restrictions),
            "Restriction relation requires review")
    require(ways[BEFORE]["tags"]["turn:lanes"].split("|")==["left","left;through",""],"Changed outer slot")
    require(ways[BEFORE]["tags"]["oneway"]=="yes" and ways[AFTER]["tags"]["lanes:backward"]=="1","Changed direction")
    for item in [via,*ways.values()]:
        require(not any(k in item["tags"] for k in ("access","bus","psv","vehicle","motor_vehicle","barrier","construction")),"Access needs review")
    return dict(sha256=OSM_SHA,via=via,ways=ways,restriction_relations=restrictions,
                attribution="© OpenStreetMap contributors, ODbL-1.0")


def feed(path):
    require(sha(path)==GTFS_SHA,"Unverified feed")
    with zipfile.ZipFile(path) as z:
        def data(key):
            with z.open(key+".txt") as f:yield from csv.DictReader(io.TextIOWrapper(f,encoding="utf-8-sig"))
        route=next(r for r in data("routes") if r["route_id"]=="23")
        require(route["route_type"]=="3" and route["agency_id"]=="SFMTA","Not Muni bus data")
        trips={t["trip_id"]:t for t in data("trips") if t["shape_id"]=="2352"}
        require(len(trips)==158 and all(t["route_id"]=="23" and t["direction_id"]=="1" and
                t["trip_headsign"]=="Bayview District" for t in trips.values()),"Inconsistent trip identity")
        services=Counter(t["service_id"] for t in trips.values())
        calendar=[r for r in data("calendar") if r["service_id"] in services]
        exceptions=[r for r in data("calendar_dates") if r["service_id"] in services]
        active={r["service_id"] for r in calendar}|{r["service_id"] for r in exceptions if r["exception_type"]=="1"}
        require(set(services)==active,"Missing service calendar")
        first={t:[] for t in trips}
        for q in data("stop_times"):
            if q["trip_id"] in trips and q["stop_sequence"] in ("1","2"):
                first[q["trip_id"]].append((int(q["stop_sequence"]),q["stop_id"],q["shape_dist_traveled"]))
        stops=sorted(first[next(iter(trips))])
        require(all(sorted(v)==stops for v in first.values()),"Ambiguous terminal stops")
        require(stops==[(1,"6453","0"),(2,"7208","0.1806147")],"Changed GTFS route endpoints")
        shape=sorted((r for r in data("shapes") if r["shape_id"]=="2352"),key=lambda a:int(a["shape_pt_sequence"]))
        require([r["shape_pt_sequence"] for r in shape[:6]]==["1","4","5","6","7","8"],"Changed first leg")
        require(shape[5]["shape_dist_traveled"]==stops[1][2],"Stop mismatch")
        stop_records=[s for s in data("stops") if s["stop_id"] in ("6453","7208")]
        return dict(sha256=GTFS_SHA,agency="SFMTA",source="muni_gtfs-current.zip",archive_date="2026-08-13",
                    route=route,shape_id="2352",trip_count=len(trips),trip_headsign="Bayview District",
                    direction_id="1",calendar=calendar,calendar_dates=exceptions,service_counts=dict(services),
                    stop_records=stop_records,first_stop_pairs=stops,shape=shape)


def build(raw,gtfs,label="facing"):
    m=Map(6,label)
    f=m.folder
    meta=read(f,"metadata")
    fr=read(f,"source")["frame"]
    source=read(f,"source")
    recorded=json.loads((root/"records/pairedFirst/place_06.json").read_text())
    before,after=raw["ways"][BEFORE],raw["ways"][AFTER]
    require(recorded["ways"][BEFORE]==before["tags"] and recorded["ways"][AFTER]==after["tags"],"Mismatched stored tags")
    require(all(any(x["id"]==s and ["23","3"] in x["routes"] for x in recorded["gtfs"]) for s in ("6453","7208")),"Missing surveyed stop")
    x,y=raw["via"]["lon"],raw["via"]["lat"]
    xy=np.array([(x-fr["center_lon"])*fr["m_per_deg_lon"],(fr["center_lat"]-y)*fr["m_per_deg_lat"]])*fr["scale"]
    src={w["id"]:w for w in source["ways"]}
    loc=np.asarray(src[BEFORE]["points"][-1])
    require(np.array_equal(loc,src[AFTER]["points"][-1]) and length(loc-xy)<.1,"Survey mismatch")
    net=read(f,"network")
    junction=next(j for j in net["clusters"] if length(np.array(j["center"])-loc)<.001)
    ids=[net["corridors"][j["corridor_idx"]]["id"] for j in junction["legs"]]
    a,= [k for k,l in m.lanes.items() if l["way_id"]==BEFORE and l["direction"]==1 and l["role"]=="ThroughOnly" and l["corridor_id"] in ids]
    b,= [k for k,l in m.lanes.items() if l["way_id"]==AFTER and l["direction"]==-1 and l["corridor_id"] in ids]
    require(b not in m.arcs[a],"Existing movement already present")
    proof=root/("logs/route-crosscheck-zoo-loop.json" if label=="facing" else f"logs/route-crosscheck-zoo-loop-{label}.json")
    check=json.loads(proof.read_text())
    require((a,b)==(check["from_lane"],check["to_lane"]),"Stale lane evidence")
    require(check["linked_hypothesis"]["model"]["clearance_m"]>0.,"Swept hull has no positive clearance")
    p,q=m.path[a][-1],m.path[b][0]
    u,v=unit(p-m.path[a][-2]),unit(m.path[b][1]-q)
    h,k=check["handles"]
    def controls(x,y):
        return (np.vstack([x,x+u*h,y-v*k,y])*[1,-1]+m.origin[[0,2]]).tolist()
    rear=controls(p-u*check["station"][0],q+v*check["station"][1])
    require(length(np.array(rear[0])-np.array(check["positions"][0])*[1,-1]-m.origin[[0,2]])<.0001,"Rear tangent offset changed")
    signs=[s for s in recorded["survey_signs"] if length(np.array(s["point"])-loc)<35]
    lower=[s for s in signs if s.get("cnn")=="23496000"]
    require({s["asset_id"] for s in lower}=={"S100225","S212046","56780"} and
            all("LOWER" in s.get("loc_spec","") for s in lower if s["asset_id"]!="56780"),"Unresolved lower approach identity")
    blocked=[s for s in signs if "NO RIGHT" in s["legend"] or "THROUGH ONLY" in s["legend"] or "CLOSED" in s["legend"]]
    require({s["asset_id"] for s in blocked}=={"48541","S277087"} and all(
            s["cnn"]=="11964202" and s["point"][0]<loc[0]-25 and s["streetname"]=="SLOAT BLVD"
            for s in blocked),"Contradictory survey plate")
    nearby_plates=[dict(sign=s["asset_id"],cnn=s.get("cnn"),legend=s["legend"],location=s.get("loc_spec"),
                        point=s["point"],approach=s.get("corner_side_facing"),distance_m=float(length(np.array(s["point"])-loc)))
                   for s in lower+blocked]
    obs=dict(raw_osm=raw,raw_slot="",packed_role=m.lanes[a]["role"],nearby_sign_ids=[s["asset_id"] for s in signs],
             lower_junction_cnn="23496000",nearby_plates=nearby_plates,
             surveyed_ways_sha256=hashlib.sha256(json.dumps(recorded["ways"],sort_keys=True,separators=(",",":")).encode()).hexdigest(),
             survey_signs_sha256=hashlib.sha256(json.dumps(recorded["survey_signs"],sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest(),
             baseline_label=label,record_hashes=read(f,"record_hashes"),source_sha256=sha(f/"source.json"),network_sha256=sha(f/"network.json"),
             contract_sha256=sha(f/"contract.json"),street_sha256=sha(f/"street.glb"),horizon_sha256=sha(f/"horizon.glb"),
             props_sha256=sha(f/"props.json"),swept_proof=str(proof.relative_to(root)),swept_proof_sha256=sha(proof),
             physical_hull_clearance_m=check["linked_hypothesis"]["model"]["clearance_m"],
             rear_steering_limit_deg=45.,peak_steer_deg=check["linked_hypothesis"]["peak_steer_deg"])
    entry=dict(id=f"gtfs:23:2352:{VIA}",route_id="23",shape_id="2352",from_way=BEFORE,to_way=AFTER,
               via_id=VIA,pos=loc.tolist(),junction_id=junction["id"],
               from_corridor_id=m.lanes[a]["corridor_id"],to_corridor_id=m.lanes[b]["corridor_id"],
               from_lane_id=a,to_lane_id=b,from_direction=1,to_direction=-1,movement="Right",vehicle="BusOnly",
               handles_m=check["handles"],rear_stations_m=check["station"],rear_control_xz=rear,
               lane_control_xz=controls(p,q),evidence=obs)
    return dict(schema_version=1,feed=gtfs,turns=[entry])


if __name__=="__main__":
    label=sys.argv[3] if len(sys.argv)>3 else "facing"
    if label=="pairedDrive":
        original=root/"records/routedService/place_06.service_turns.json"
        require(sha(original)=="97bc3d258bdcb438d0c792ccb28fb331c186df2af3211ab3cf730d5760ff04b5","Original evidence changed")
        initial=json.loads(original.read_text())
        gtfs=initial["feed"]
        raw=initial["turns"][0]["evidence"]["raw_osm"]
        require(sha(Path(sys.argv[1]))==gtfs["sha256"]==GTFS_SHA,"Changed GTFS")
        require(sha(Path(sys.argv[2]))==raw["sha256"]==OSM_SHA,"Changed OSM")
    else:
        gtfs=feed(Path(sys.argv[1]))
        raw=osm(Path(sys.argv[2]))
    data=build(raw,gtfs,label)
    directory="routedService2" if label=="pairedDrive" else "routedService"
    target=root/f"records/{directory}/place_06.service_turns.json"
    target.parent.mkdir(exist_ok=True)
    content=json.dumps(data,indent=2,allow_nan=False)+"\n"
    if target.exists():require(target.read_text()==content,"Refusing to overwrite earlier evidence")
    else:target.write_text(content)
    print("DONE",target.name,sha(target),gtfs["service_counts"],raw["restriction_relations"],flush=True)

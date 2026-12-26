"""Read-only OSM transit and access review for a cooked street export.

Run from the sandbox root with qa-py/bin/python -B bin/review_transit.py sixWalks.
The six reports are evidence for review. They do not change traffic rules.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from xml.parsers import expat

import numpy as np
import shapely as sp

ROOT = Path(__file__).resolve().parents[1]
MOTOR = {"Travel", "TurnOnly", "Ramp", "SharedYield", "BusOnly", "Alley", "TunnelBore"}
TRANSIT = {"bus", "trolleybus", "tram", "light_rail", "subway", "train"}
EXEMPT = {"bus", "psv", "trolleybus"}
ALLOW = {"yes", "designated", "permissive", "official"}
DENY = {"no", "private"}
SENSITIVE = {"customers", "delivery", "destination", "permit", "agricultural", "forestry"}
PUBLIC = {"stop_position", "platform", "station", "stop_area", "stop_area_group"}

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def key(value):
    return str(value)

def direction(tags, mode=None):
    values = []
    if mode in ("bus","trolleybus"):
        values.extend(["oneway:bus","oneway:psv"])
    values.append("oneway")
    for field in values:
        value = tags.get(field)
        if value in ("yes","1","true"):
            return 1
        if value in ("-1","reverse"):
            return -1
        if value in ("no","0","false"):
            return 0
        if value:
            return None
    if tags.get("junction") == "roundabout" or tags.get("highway") in ("motorway","motorway_link"):
        return 1
    return 0

def bus_access(tags, sign):
    """OSM's modal precedence, including directional variants."""
    suffix = "forward" if sign == 1 else "backward"
    for mode in ("bus","psv","motor_vehicle","vehicle","access"):
        for name in (mode+":"+suffix, mode):
            if name in tags:
                return name, tags[name]
    return "", ""

def station_item(tags):
    return (tags.get("public_transport") in PUBLIC
            or tags.get("highway") in ("bus_stop","platform")
            or tags.get("railway") in ("station","halt","tram_stop","subway_entrance","platform")
            or tags.get("amenity") == "bus_station"
            or tags.get("entrance") in ("main","yes") and tags.get("subway") == "yes")

def relevant_tags(tags):
    return {k:v for k,v in tags.items() if k in (
        "name","ref","route","type","operator","network","from","to","via","public_transport",
        "highway","railway","station","amenity","bus","psv","trolleybus","tram","access","vehicle",
        "motor_vehicle","oneway","junction","lanes","layer","level","tunnel","bridge","sidewalk",
        "foot","wheelchair","shelter","entrance","restriction","except","direction","service",
        "busway","route_master","local_ref","ref:gtfs","gtfs:stop_id","bicycle","barrier")
        or k.startswith(("restriction:", "oneway:", "bus:", "busway:", "psv:", "access:",
                         "vehicle:", "motor_vehicle:", "turn:lanes", "lanes:bus", "lanes:psv", "foot:"))}

class Site:
    def __init__(self, label, number, pin, records=None):
        self.name = f"place_{number:02d}"
        self.folder = ROOT/"check"/label/self.name
        self.source = read(self.folder/"source.json")
        self.metadata = read(self.folder/"metadata.json")
        self.network = read(self.folder/"network.json")
        self.contract = read(self.folder/"contract.json")["traffic_graph"]
        self.raw_file = ROOT/"logs"/f"reference_nodes_{number:02d}.json"
        raw = read(self.raw_file)
        assert raw["sha256"] == pin["sha256"]
        self.ways = {w["id"]:w for w in raw["ways"]}
        self.ids = set(self.ways)
        self.refs = {ref for way in self.ways.values() for ref in way["refs"]}
        self.source_ways = {w["id"]:w for w in self.source["ways"]}
        self.corridors = {c["id"]:c for c in self.network["corridors"]}
        self.lanes = {l["id"]:l for l in self.contract["lanes"]}
        self.origin = np.array(self.metadata["origin_game_xyz"])[[0,2]]
        self.frame = self.source["frame"]
        self.radius = float(self.metadata["radius_m"])
        self.extent = float(self.metadata.get("context_radius_m",self.radius))
        self.stop_nodes = {}
        self.node_info = {}
        self.archive_ways = {}
        self.relations = {}
        self.flags = []
        self.checked = Counter()
        self.service_path = ROOT/"records"/(records or label)/(self.name+".service_turns.json")
        if records:
            expected=read(self.folder/"record_hashes.json").get(self.service_path.name)
            actual=hashlib.sha256(self.service_path.read_bytes()).hexdigest() if self.service_path.is_file() else None
            if actual!=expected:raise ValueError(f"Wrong service-turn evidence for {self.name}")
        self.transit_turns = read(self.service_path).get("turns",[]) if self.service_path.is_file() else []

    def xz(self,lon,lat):
        f=self.frame
        return np.array([(lon-f["center_lon"])*f["m_per_deg_lon"],
                         (f["center_lat"]-lat)*f["m_per_deg_lat"]])

    def xy(self,coords):
        return (np.asarray(coords)-self.origin)*[1.,-1.]

    def flag(self,code,severity,detail,reason,ways=(),nodes=(),relations=(),lanes=(),turns=(),**data):
        self.flags.append(dict(code=code,severity=severity,detail=detail,reason=reason,
            way_ids=sorted({key(v) for v in ways if v is not None}),
            node_ids=sorted({key(v) for v in nodes if v is not None}),
            relation_ids=sorted({key(v) for v in relations if v is not None}),
            lane_ids=sorted({key(v) for v in lanes if v is not None}),
            turn_ids=sorted({key(v) for v in turns if v is not None}),evidence=data))

def archive(sites,pin):
    """One streaming pass, omitting all author/account fields from the review."""
    game=Path(read(ROOT/"repo.local.json")["asset_root"])
    path=game/"external"/pin["source"]
    if digest(path)!=pin["sha256"]:
        raise ValueError("OSM extract does not match the pinned source digest")
    # Use the raw way IDs as well as actual coordinates. The cropped ways
    # contain neither OSM stop nodes nor route or turn-restriction relations.
    wanted=defaultdict(list)
    for site in sites:
        for way in site.ids | set(site.source_ways):
            wanted[way].append(site)
    first=sites[0].frame
    assert all(s.frame==first for s in sites)
    origins=np.array([s.origin for s in sites])
    extents=np.array([s.extent+70. for s in sites])
    lo=(origins-extents[:,None]).min(0)
    hi=(origins+extents[:,None]).max(0)
    local_nodes=defaultdict(list)
    row=None
    current=None
    def start(tag,attrs):
        nonlocal current,row
        if tag in ("node","way","relation"):
            current=tag
            identifier=attrs["id"]
            row=None
            if tag=="node":
                x=(float(attrs["lon"])-first["center_lon"])*first["m_per_deg_lon"]
                z=(first["center_lat"]-float(attrs["lat"]))*first["m_per_deg_lat"]
                if not (lo[0]<=x<=hi[0] and lo[1]<=z<=hi[1]):
                    return
                xy=np.array([x,z])
                owners=[s for s in sites if np.linalg.norm(s.origin-xy)<=s.extent+70.]
                if not owners:
                    return
                local_nodes[identifier]=owners
                row=dict(id=identifier,xz=xy.tolist(),tags={},stamp=attrs.get("timestamp"),owners=owners)
            elif tag=="way":
                row=dict(id=identifier,refs=[],tags={},stamp=attrs.get("timestamp"))
            else:
                row=dict(id=identifier,members=[],tags={},stamp=attrs.get("timestamp"))
        elif row is not None:
            if tag=="tag":
                row["tags"][attrs["k"]]=attrs["v"]
            elif tag=="nd" and current=="way":
                row["refs"].append(attrs["ref"])
            elif tag=="member" and current=="relation":
                row["members"].append((attrs["type"],attrs["ref"],attrs.get("role","")))
    def end(tag):
        nonlocal row,current
        if tag not in ("node","way","relation") or row is None:
            return
        identifier=row["id"]
        tags=row["tags"]
        if tag=="node":
            for owner in row.pop("owners"):
                owner.node_info[identifier]=row
                if station_item(tags):
                    owner.stop_nodes[identifier]=row
        elif tag=="way":
            owners=set(wanted.get(identifier,()))
            for ref in row["refs"]:
                owners.update(local_nodes.get(ref,()))
            if owners:
                for owner in owners:
                    owner.archive_ways[identifier]=row
        else:
            kind=tags.get("type","")
            if (kind.startswith("restriction") or kind in ("public_transport","route_master")
                or (kind=="route" and tags.get("route") in TRANSIT)):
                for owner in sites:
                    if any((typ=="way" and value in owner.archive_ways) or
                           (typ=="node" and value in owner.node_info) or
                           (typ=="relation" and value in owner.relations)
                           for typ,value,role in row["members"]):
                        owner.relations[identifier]=row
        row=None
        current=None
    parser=expat.ParserCreate()
    parser.StartElementHandler=start
    parser.EndElementHandler=end
    with gzip.open(path,"rb") as stream:
        while chunk:=stream.read(1024*1024):
            parser.Parse(chunk,False)
    parser.Parse(b"",True)
    for owner in sites:
        for identifier,way in owner.ways.items():
            source=owner.archive_ways[identifier]
            assert source["refs"]==way["refs"] and source["tags"]==way["tags"], identifier
        print(owner.name, "OSM ways",len(owner.archive_ways),"nodes",len(owner.node_info),
              "station nodes",len(owner.stop_nodes),"relations",len(owner.relations), flush=True)

def source_line(site,way):
    pieces=[]
    for a,b in zip(way["refs"],way["refs"][1:]):
        if a in site.node_info and b in site.node_info:
            pts=np.array([site.node_info[a]["xz"],site.node_info[b]["xz"]])
            if np.linalg.norm(pts[1]-pts[0])>.001:
                pieces.append((a,b,pts))
    return pieces

def direction_at(site,lane,way):
    # Match the nearest local source segment rather than assuming the first
    # member of a merged dual carriageway represents both directions.
    source=source_line(site,way)
    if not source:
        return None
    p=np.array(lane["centerline_3d"])[:,[0,2]]
    lengths=np.linalg.norm(np.diff(p,axis=0),axis=1)
    if not np.any(lengths>.001):
        return None
    i=int(np.argmax(lengths))
    point=(p[i]+p[i+1])*.5
    heading=(p[i+1]-p[i])/lengths[i]
    def score(segment):
        a,b,coords=segment
        delta=coords[1]-coords[0]
        proj=np.clip((point-coords[0])@delta/(delta@delta),0.,1.)
        gap=np.linalg.norm(point-coords[0]-proj*delta)
        align=float(heading@delta/np.linalg.norm(delta))
        return gap,align,a,b
    return min((score(segment) for segment in source),key=lambda row:row[0])

def tags_for_lane(site,lane):
    corridor=site.corridors[lane["corridor_id"]]
    rows=[]
    for way_id in corridor["source_way_ids"]:
        if way_id not in site.archive_ways:
            continue
        raw=site.archive_ways[way_id]
        info=direction_at(site,lane,raw)
        if not info:
            continue
        gap,alignment,a,b=info
        if abs(alignment)<.70:
            continue
        sign=1 if alignment>0 else -1
        way_dir=direction(raw["tags"],"bus")
        rows.append((way_id,sign,way_dir,gap,(a,b)))
    if not rows:
        return []
    # A way shared by two parallel carriageways must retain the physical
    # direction of the closer member. Use the closest matching same-direction
    # member if the OSM ways were merged into a bidirectional corridor.
    compatible=[r for r in rows if r[2] in (r[1],0)]
    if len(rows)>1 and compatible:
        return [min(compatible,key=lambda row:row[3])]
    return [min(rows,key=lambda row:row[3])]

def modal_count(tags,sign):
    suffix="forward" if sign==1 else "backward"
    for mode in ("bus","psv"):
        for field in (f"lanes:{mode}:{suffix}",f"lanes:{mode}"):
            if tags.get(field,"").isdigit():
                return int(tags[field]),field
        for field in (f"{mode}:lanes:{suffix}",f"{mode}:lanes"):
            if field in tags:
                return sum(value=="designated" for value in tags[field].split("|")),field
    return None,None

def review_lanes(site):
    confirmed=defaultdict(set)
    seen=set()
    for lane in site.lanes.values():
        if lane["kind"] not in MOTOR:
            continue
        center=np.array(lane["centerline_3d"])[:,[0,2]]
        if sp.LineString(center).distance(sp.Point(site.origin))>site.extent+35:
            continue
        rows=tags_for_lane(site,lane)
        if not rows:
            if lane["kind"]=="BusOnly":
                site.flag("unresolved_lane_source","review","A bus-only lane lacks an aligned source segment.",
                          "Check the raw source direction at the junction.",ways=[lane["way_id"]],lanes=[lane["id"]])
            continue
        way_id,sign,way_dir,gap,nodes=rows[0]
        for member in lane_ways(site,lane["id"]):
            if member not in site.archive_ways:
                continue
            source_way=site.archive_ways[member]
            line=sp.LineString(center)
            for a,b,points in source_line(site,source_way):
                segment=sp.LineString(points)
                if segment.distance(line)>12:
                    continue
                middle=segment.interpolate(.5,normalized=True)
                dist=line.project(middle)
                left=np.array(line.interpolate(max(dist-1,0)).coords[0])
                right=np.array(line.interpolate(min(dist+1,line.length)).coords[0])
                delta=points[1]-points[0]
                length=np.linalg.norm(right-left)*np.linalg.norm(delta)
                if length>1e-5:
                    dot=float((right-left)@delta/length)
                    if abs(dot)>=.70:
                        confirmed[member].add(1 if dot>0 else -1)
        if sp.LineString(center).distance(sp.Point(site.origin))>site.extent:
            continue
        raw=site.archive_ways[way_id]
        tags=raw["tags"]
        field,access=bus_access(tags,sign)
        source=site.source_ways.get(way_id,{})
        count,count_field=modal_count(tags,sign)
        bus_role=lane["kind"]=="BusOnly" or lane.get("role")=="BusOnly"
        site.checked["motor_lanes"]+=1
        if bus_role:
            site.checked["bus_only_lanes"]+=1
        def flag(code,level,detail,reason):
            token=(code,way_id,sign)
            if token in seen:
                return
            seen.add(token)
            site.flag(code,level,detail,reason,[way_id],nodes,lanes=[lane["id"]],
                      tag_source=relevant_tags(tags),raw_direction=sign,source_distance_m=round(gap,3))
        if way_dir not in (None,0,sign):
            flag("opposes_osm_oneway","high" if bus_role else "review",
                 "The directed lane runs against the source way's bus direction.",
                 "Confirm the lane-to-way mapping and any contraflow exception.")
        if access in DENY and bus_role:
            flag("bus_access_forbidden","high",f"{field}={access} conflicts with a bus-only lane.",
                 "Verify bus exemption or change the source mapping before treating the lane as available.")
        elif access in DENY and field in ("access","motor_vehicle","vehicle") and lane["kind"]=="Travel" and way_id in site.bus_route_ways:
            flag("restricted_motor_access","review",f"A regular travel lane follows a source way with {field}={access}.",
                 "Determine whether this is a private access or a transit-only way.")
        if tags.get("access")=="no" and tags.get("bus") in ALLOW and not bus_role:
            flag("bus_exception_as_travel","high","A restricted road with a bus exception has a general travel lane.",
                 "Confirm public vehicle exclusion and whether the lane is intended for buses only.")
        if bus_role and count is None and not (tags.get("bus") in ALLOW or tags.get("psv") in ALLOW
                or tags.get("highway")=="busway" or any(k.startswith("busway") for k in tags)):
            flag("bus_lane_silent_source","review","The source has no explicit transit lane designation.",
                 "Check whether a surveyed override, rather than an OSM transit lane, controls this location.")
        if count and not source.get("bus_lane") and not any(source.get("transit_counts",[])):
            flag("transit_lane_count_dropped","review",f"The source marks {count} transit lanes using {count_field}.",
                 "Verify whether the designated lane is carried in the cooked road section.")
        if tags.get("lanes")=="1" and count==1 and lane["kind"]=="Travel":
            flag("single_psv_lane_generalized","review","A single PSV lane is represented as a normal travel lane.",
                 "Determine whether the PSV lane permits other traffic or needs a bus restriction.")
        if any(k.endswith(":conditional") and k.split(":")[0] in ("bus","psv","vehicle","access","motor_vehicle","oneway")
               for k in tags):
            flag("conditional_access","review","Transit access or direction depends on a time or vehicle condition.",
                 "Resolve the condition for the intended operating time.")
        if bus_role and access in SENSITIVE:
            flag("limited_transit_access","review",f"The source limits access via {field}={access}.",
                 "Confirm which service vehicles qualify.")
    return confirmed

def inside(site, node):
    return node in site.node_info and np.linalg.norm(
        np.array(site.node_info[node]["xz"])-site.origin)<=site.extent

def scope(site, node):
    if not inside(site,node):
        return "outside"
    if np.linalg.norm(np.array(site.node_info[node]["xz"])-site.origin)<=site.radius:
        return "core"
    return "context"

def relation_access(tags):
    for tag in ("restriction:bus","restriction:psv","restriction:motor_vehicle","restriction:vehicle","restriction"):
        if tag in tags:
            exceptions=set(re.split(r"[,; ]+",tags.get("except","")))
            if tag not in ("restriction:bus","restriction:psv") and exceptions & EXEMPT:
                return "exempt",tags[tag]
            return "active",tags[tag]
    if any(k.startswith("restriction") and k.endswith(":conditional") for k in tags):
        return "conditional",None
    return "other",None

def lane_ways(site, lane_id):
    lane=site.lanes[lane_id]
    return set(site.corridors[lane["corridor_id"]]["source_way_ids"])

def near_arcs(site, node, start, end):
    point=np.array(site.node_info[node]["xz"])
    arcs=[]
    for arc in site.contract["turn_arcs"]:
        if start not in lane_ways(site,arc["from_lane_id"]):
            continue
        if end is not None and end not in lane_ways(site,arc["to_lane_id"]):
            continue
        center=site.clusters[arc["junction_id"]]["center"]
        gap=np.linalg.norm(point-center)
        if gap<=35:
            arcs.append((gap,arc))
    if not arcs:
        return []
    nearest=min(row[0] for row in arcs)
    return [arc for gap,arc in arcs if gap<=nearest+1.]

def review_restrictions(site):
    rules=defaultdict(list)
    site.restrictions=[]
    for row in site.relations.values():
        tags=row["tags"]
        if not tags.get("type","").startswith("restriction"):
            continue
        start=[x for typ,x,role in row["members"] if role=="from" and typ=="way"]
        end=[x for typ,x,role in row["members"] if role=="to" and typ=="way"]
        vias=[x for typ,x,role in row["members"] if role=="via" and typ=="node"]
        via_ways=[x for typ,x,role in row["members"] if role=="via" and typ=="way"]
        nodes=vias+[n for w in via_ways if w in site.archive_ways for n in site.archive_ways[w]["refs"]]
        if not any(inside(site,n) for n in nodes):
            continue
        if not any(w in site.source_ways for w in start+end+via_ways):
            continue
        status,rule=relation_access(tags)
        evidence=dict(way_ids=start+via_ways+end,node_ids=vias or [n for n in nodes if inside(site,n)],relation_id=row["id"],
                      tags=relevant_tags(tags),bus_status=status,stamp=row["stamp"])
        site.restrictions.append(evidence)
        site.checked["osm_turn_restrictions"]+=1
        def flag(code,severity,detail,reason,arcs=()):
            site.flag(code,severity,detail,reason,start+via_ways+end,evidence["node_ids"],[row["id"]],
                      lanes=[a[k] for a in arcs for k in ("from_lane_id","to_lane_id")],
                      turns=[a["id"] for a in arcs],tags=relevant_tags(tags),
                      via_scope=scope(site,vias[0]) if vias else "way")
        if status=="other":
            continue
        if status=="conditional":
            flag("conditional_turn","review","The source turn restriction depends on a condition.",
                 "Check active times and modes before applying the restriction.")
            continue
        if len(start)!=1 or len(end)!=1 or len(vias)!=1 or via_ways:
            flag("complex_restriction","review","The turn rule has multiple members or a via way.",
                 "Trace the full member sequence before evaluating a single junction.")
            continue
        a,b,node=start[0],end[0],vias[0]
        if a not in site.archive_ways or b not in site.archive_ways:
            flag("missing_restriction_member","review","At least one restriction way is missing from the local extract.",
                 "Confirm whether the way is beyond the analysis boundary.")
            continue
        if any(node not in site.archive_ways[w]["refs"] for w in (a,b)):
            flag("unjoined_restriction","high","The via node is absent from a restriction member.",
                 "Verify the relation against the current way splits.")
            continue
        rules[(a,node)].append((b,status,rule,row["id"]))
        if status=="exempt":
            site.checked["bus_exempt_restrictions"]+=1
        if a not in site.source_ways or b not in site.source_ways:
            flag("uncooked_turn_member","review","A restriction member is outside the cooked source road set.",
                 "Check its road class and whether the cropped topology omits a relevant leg.")
            continue
        if not rule.startswith(("no_","only_")):
            flag("unclassified_turn","review",f"The source uses {rule}.",
                 "Interpret the restriction before applying it to bus service.")
            continue
        if status=="exempt":
            continue
        arcs=near_arcs(site,node,a,None)
        if not arcs:
            flag("turn_unmapped","review","No cooked approach arc could be assigned to this via node.",
                 "Check the junction split and source way membership.")
            continue
        matched=[arc for arc in arcs if b in lane_ways(site,arc["to_lane_id"])]
        if rule.startswith("no_"):
            movement={"no_u_turn":"UTurn","no_left_turn":"Left","no_right_turn":"Right","no_straight_on":"Through"}.get(rule)
            if movement:
                matched=[arc for arc in matched if arc["movement"]==movement]
        if rule.startswith("only_"):
            if not matched:
                flag("only_turn_missing","review","The allowed way has no matching outgoing arc.",
                     "Check whether the junction absorbed the connector or omitted a route.")
                continue
            forbidden=[arc for arc in arcs if arc not in matched]
        else:
            forbidden=matched
            if not matched:
                site.checked["prohibited_turns_without_arc"]+=1
        legal=[arc for arc in forbidden if arc["legal"]]
        if legal:
            confidence="high" if scope(site,node)=="core" and all(
                len(lane_ways(site,arc[field]))==1 for arc in legal for field in ("from_lane_id","to_lane_id")) else "review"
            flag("restricted_arc_open",confidence,"A general legal turn arc conflicts with the source turn rule.",
                 "Check whether a survey override, a merged carriageway or a missing restriction explains the arc.",legal)
        else:
            site.checked["restrictions_without_open_conflict"]+=1
    return rules

def review_service(site,rules):
    site.service=[]
    for row in site.transit_turns:
        a,b,node=[str(row[k]) for k in ("from_way","to_way","via_id")]
        lane_ids=[row["from_lane_id"],row["to_lane_id"]]
        service=dict(id=row["id"],way_ids=[a,b],node_ids=[node],lane_ids=list(map(str,lane_ids)),
                     movement=row["movement"],vehicle=row["vehicle"])
        site.service.append(service)
        site.checked["service_turns"]+=1
        arc=[x for x in site.contract["turn_arcs"] if [x["from_lane_id"],x["to_lane_id"]]==lane_ids
             and x["junction_id"]==row["junction_id"]]
        service["turn_ids"]=[str(x["id"]) for x in arc]
        service["general_arc_legal"]=[x["legal"] for x in arc]
        def flag(code,severity,detail,reason,relations=()):
            site.flag(code,severity,detail,reason,[a,b],[node],relations,lanes=lane_ids,
                      turns=service["turn_ids"],service_id=row["id"])
        if not arc or any(way not in lane_ways(site,lane) for lane,way in zip(lane_ids,(a,b))):
            flag("invalid_service_arc","high","The service exception no longer matches the directed lane graph.",
                 "Reconcile the service turn with the current junction and lane identities.")
        if not inside(site,node) or any(w not in site.archive_ways or node not in site.archive_ways[w]["refs"] for w in (a,b)):
            flag("service_turn_unjoined","review","The service turn cannot be joined through the stated node.",
                 "Check the source junction and raw OSM way membership.")
        for target,status,rule,relation in rules.get((a,node),[]):
            if status=="active" and ((rule.startswith("only_") and target!=b) or (rule.startswith("no_") and target==b)):
                flag("service_restriction_conflict","high","The bus-only exception conflicts with an applicable OSM restriction.",
                     "Verify an explicit transit exemption before permitting the maneuver.",[relation])


def route_join(site,first,second):
    if first not in site.archive_ways or second not in site.archive_ways:
        return None
    before=site.archive_ways[first]["refs"]
    after=site.archive_ways[second]["refs"]
    common=set(before)&set(after)
    if len(common)==1:
        return next(iter(common))
    return None

def route_direction(way,role,entry,exit):
    refs=way["refs"]
    signals=set()
    if role in ("forward","backward"):
        signals.add(1 if role=="forward" else -1)
    if entry in refs and exit in refs and entry!=exit:
        signals.add(1 if refs.index(entry)<refs.index(exit) else -1)
    elif entry in (refs[0],refs[-1]):
        signals.add(1 if entry==refs[0] else -1)
    elif exit in (refs[0],refs[-1]):
        signals.add(1 if exit==refs[-1] else -1)
    return signals

def review_routes(site, confirmed, rules):
    site.routes=[]
    site.route_ids=defaultdict(set)
    seen=set()
    rail_ids={w["id"].removeprefix("rail-") for w in site.source["rail_tracks"]}
    for row in site.relations.values():
        tags=row["tags"]
        mode=tags.get("route")
        if tags.get("type")!="route" or mode not in TRANSIT:
            continue
        bus=mode in ("bus","trolleybus")
        members=[(w,role) for typ,w,role in row["members"] if typ=="way"
                 and not role.startswith(("stop","platform"))]
        local=[w for w,role in members if w in site.archive_ways and
               any(inside(site,n) for n in site.archive_ways[w]["refs"])]
        if not local:
            continue
        site.checked["bus_routes" if bus else "rail_routes"]+=1
        inventory=dict(relation_id=row["id"],stamp=row["stamp"],tags=relevant_tags(tags),
                       way_ids=local,node_ids=[n for typ,n,role in row["members"] if typ=="node" and inside(site,n)],
                       checked_directions=[],checked_turns=[])
        site.routes.append(inventory)
        for identifier in local:
            site.route_ids[identifier].add(row["id"])
        for idx,(w,role) in enumerate(members):
            if w not in local:
                continue
            way=site.archive_ways[w]
            previous=members[idx-1][0] if idx else None
            following=members[idx+1][0] if idx+1<len(members) else None
            entry=route_join(site,previous,w)
            exit=route_join(site,w,following)
            nodes=[n for n in (entry,exit) if inside(site,n)]
            if not nodes:
                continue
            def flag(code,severity,detail,reason,ways=None,relations=(),arcs=()):
                site.flag(code,severity,detail,reason,ways or [w],nodes,[row["id"],*relations],
                          lanes=[a[k] for a in arcs for k in ("from_lane_id","to_lane_id")],
                          turns=[a["id"] for a in arcs],route=tags.get("ref"),mode=mode,
                          source_tags=relevant_tags(way["tags"]))
            if bus and following and following in local and not exit:
                other=site.archive_ways[following]
                if not set(way["refs"]) & set(other["refs"]):
                    near=[(a,b) for a in (way["refs"][0],way["refs"][-1]) for b in (other["refs"][0],other["refs"][-1])
                          if inside(site,a) and inside(site,b)]
                    if near:
                        gap=min(np.linalg.norm(np.array(site.node_info[a]["xz"])-site.node_info[b]["xz"]) for a,b in near)
                        if gap<35:
                            flag("route_member_gap","review","Adjacent route ways do not share a node.",
                                 "Check route order, a missing connector or a separated carriageway.",[w,following])
            directions=route_direction(way,role,entry,exit)
            if len(directions)!=1:
                if len(directions)>1:
                    flag("route_direction_ambiguous","review","The inferred direction and route role disagree.",
                         "Check whether a loop or reversed member changes the route orientation.")
                continue
            sign=directions.pop()
            site.checked["directed_route_members"]+=1
            inventory["checked_directions"].append(dict(way_id=w,sign=sign,node_ids=nodes))
            allowed=direction(way["tags"],mode)
            if allowed not in (None,0,sign):
                flag("route_against_oneway","high","The ordered transit route opposes an explicit one-way tag.",
                     "Verify the route ordering and a possible mode-specific contraflow exception.")
            if not bus:
                if w not in rail_ids and way["tags"].get("railway") in ("tram","light_rail","rail","subway"):
                    if w not in seen:
                        flag("rail_route_not_cooked","review","A local transit route member is absent from the cooked rail tracks.",
                             "Check the level, tunnel treatment and whether this segment is outside the crop.")
                        seen.add(w)
                continue
            field,access=bus_access(way["tags"],sign)
            if access in DENY:
                flag("route_access_conflict","high",f"The ordered bus route follows a way with {field}={access}.",
                     "Check for a missing transit exemption or a stale route relation.")
            elif access in SENSITIVE:
                flag("route_limited_access","review",f"Bus service uses an access-limited way with {field}={access}.",
                     "Confirm whether the restriction applies to this service.")
            if w in site.source_ways and w not in site.absorbed and sign not in confirmed.get(w,set()):
                flag("route_lane_direction_missing","review","No aligned cooked motor lane was found in the bus direction.",
                     "Check the way split, paired carriageway or missing transit connection.")
            if not inside(site,exit) or following==w:
                continue
            inventory["checked_turns"].append(dict(from_way=w,to_way=following,via_id=exit))
            site.checked["bus_route_joins"]+=1
            for target,status,rule,relation in rules.get((w,exit),[]):
                if status!="active":
                    continue
                denied=(rule.startswith("only_") and target!=following) or (rule.startswith("no_") and target==following)
                if denied:
                    flag("route_restriction_conflict","high","An ordered bus route uses a restricted turn.",
                         "Verify an applicable exception or a newer relation.",[w,following],[relation])
            if w not in site.source_ways or following not in site.source_ways:
                continue
            if w in site.absorbed or following in site.absorbed:
                site.checked["absorbed_route_joins"]+=1
                continue
            if any(w in c["source_way_ids"] and following in c["source_way_ids"] for c in site.corridors.values()):
                site.checked["merged_route_joins"]+=1
                continue
            arcs=near_arcs(site,exit,w,following)
            service=any(x["way_ids"]==[w,following] and x["node_ids"]==[exit] for x in site.service)
            if service:
                site.checked["service_route_joins"]+=1
            elif not any(a["legal"] for a in arcs):
                flag("route_arc_unresolved","review","The ordered bus route has no matching legal general turn arc.",
                     "Check for an absorbed connector, a missing junction turn or a transit-only exception.",
                     [w,following],arcs=arcs)


def walking_surfaces(site):
    ped=read(site.folder/"contract.json")["pedestrian_graph"]
    surfaces=[]
    for loop in ped["throughway_loops"]:
        if len(loop)>=3:
            surfaces.append(sp.make_valid(sp.Polygon(loop)))
    for name,field in (("curb_ramps","polygon"),("crosswalks","polygon_2d"),("plazas","polygon")):
        for row in ped[name]:
            if row.get("level_id",0)==0 and len(row.get(field,[]))>=3:
                surfaces.append(sp.make_valid(sp.Polygon(row[field])))
    return sp.union_all(surfaces)

def review_stations(site):
    walk=walking_surfaces(site)
    site.stations=[]
    links=defaultdict(list)
    stop_areas=defaultdict(list)
    for rel in site.relations.values():
        if rel["tags"].get("public_transport")=="stop_area":
            for typ,n,role in rel["members"]:
                if typ=="node":
                    stop_areas[n].append(rel["id"])
    for way in site.archive_ways.values():
        for n in way["refs"]:
            if n in site.stop_nodes:
                links[n].append(way)
    buses={}
    for node,data in site.stop_nodes.items():
        if not inside(site,node):
            continue
        tags=data["tags"]
        point=sp.Point(data["xz"])
        rail=tags.get("railway")
        position=tags.get("public_transport")=="stop_position"
        entrance=rail=="subway_entrance" or tags.get("entrance") in ("yes","main")
        station=tags.get("public_transport")=="station" or rail=="station" or tags.get("amenity")=="bus_station"
        bus=tags.get("highway")=="bus_stop" or tags.get("bus")=="yes"
        gap=round(float(walk.distance(point)),3) if not walk.is_empty else None
        ways=[w["id"] for w in links[node]]
        foot=[w["id"] for w in links[node] if w["tags"].get("highway") in (
            "footway","path","pedestrian","steps","elevator","corridor") and
            w["tags"].get("foot",w["tags"].get("access")) not in DENY]
        transit=[w["id"] for w in links[node] if w["tags"].get("highway")
                 or w["tags"].get("railway") in ("subway","light_rail","tram","rail")]
        evidence=dict(node_id=node,way_ids=ways,stop_area_ids=stop_areas[node],scope=scope(site,node),
                      stamp=data["stamp"],tags=relevant_tags(tags),xz=data["xz"],walk_gap_m=gap,
                      footway_ids=foot,gtfs_stop_ids=[])
        site.stations.append(evidence)
        site.checked["station_nodes"]+=1
        if bus and not position and not station:
            buses[node]=evidence
        def flag(code,detail,reason):
            site.flag(code,"review",detail,reason,ways,[node],stop_areas[node],xz=data["xz"],
                      scope=scope(site,node),tags=relevant_tags(tags),walk_gap_m=gap,footway_ids=foot)
        if position:
            site.checked["stop_positions"]+=1
            if not transit:
                flag("stop_position_unjoined","A stop position does not share a node with a mapped road or track.",
                     "Verify the stopping point, route alignment and track level.")
        elif entrance:
            site.checked["station_entrances"]+=1
            if not foot or gap is None or gap>2.:
                flag("station_access_uncertain","A station entrance lacks a linked pedestrian way or lies over 2 m from the cooked walkable graph.",
                     "Trace the entrance, stairs or lift and check the station frontage at street level.")
        elif station:
            site.checked["station_centroids"]+=1
        elif bus or rail in ("platform","tram_stop") or tags.get("public_transport")=="platform":
            site.checked["platform_nodes"]+=1
            if tags.get("layer","0") in ("0","") and (gap is None or gap>3):
                flag("platform_access_uncertain","A platform marker lies over 3 m from the cooked walkable graph or the graph is empty.",
                     "Check whether the marker is curbside, on a separate island or at another level.")
    for way in site.archive_ways.values():
        tags=way["tags"]
        if not station_item(tags):
            continue
        nearby=[n for n in way["refs"] if inside(site,n)]
        if not nearby:
            continue
        site.checked["platform_ways"]+=1
        levels={k:tags[k] for k in ("level","layer","tunnel","bridge") if k in tags}
        site.stations.append(dict(way_id=way["id"],node_ids=nearby,stamp=way["stamp"],tags=relevant_tags(tags)))
        if any(v not in ("0","no") for v in levels.values()):
            site.flag("platform_level_unverified","review","A station platform has a non-surface level.",
                      "Confirm the vertical pedestrian link to the street before treating the platform as walkable.",
                      [way["id"]],nearby,levels=levels)
    site.gtfs=[]
    for stop in site.source["bus_stops"]:
        point=sp.Point(stop["pos"])
        distances=sorted((point.distance(sp.Point(info["xz"])),n) for n,info in buses.items())
        nearby=[(gap,n) for gap,n in distances if gap<=15]
        gap,node=distances[0] if distances else (None,None)
        walk_gap=round(float(walk.distance(point)),3) if not walk.is_empty else None
        evidence=dict(id=stop["id"],xz=stop["pos"],walk_gap_m=walk_gap,nearby_osm_platform_nodes=[n for gap,n in nearby],
                      closest_platform_m=round(float(gap),3) if gap is not None else None)
        site.gtfs.append(evidence)
        site.checked["gtfs_bus_stops"]+=1
        if len(nearby)==1:
            buses[nearby[0][1]]["gtfs_stop_ids"].append(stop["id"])
            site.checked["single_spatial_candidates"]+=1
        elif len(nearby)>1:
            site.flag("multiple_stop_candidates","review","Multiple OSM platform markers are within 15 m of a GTFS stop.",
                      "Use the stop identifier and boarding side to disambiguate the platform.",
                      nodes=evidence["nearby_osm_platform_nodes"],stop=evidence)
        else:
            site.flag("stop_match_uncertain","review","No OSM bus platform marker is within 15 m of the cooked GTFS stop.",
                      "Check marker placement, stop identity and the OSM coverage boundary.",
                      nodes=[node],stop=evidence)
        if walk_gap is None or walk_gap>3:
            site.flag("gtfs_access_uncertain","review","A GTFS stop is over 3 m from the cooked walkable graph or the graph is empty.",
                      "Confirm the boarding side and whether a usable platform, sidewalk or island reaches the stop.",
                      nodes=evidence["nearby_osm_platform_nodes"],stop=evidence)


def audit(site,pin,label):
    site.flags.clear()
    site.checked.clear()
    site.clusters={c["id"]:c for c in site.network["clusters"]}
    site.bus_route_ways={w for row in site.relations.values() if row["tags"].get("route") in ("bus","trolleybus")
                         for typ,w,role in row["members"] if typ=="way" and not role.startswith(("stop","platform"))}
    site.absorbed={w for c in site.clusters.values() for w in c["absorbed_way_ids"]}
    confirmed=review_lanes(site)
    rules=review_restrictions(site)
    review_service(site,rules)
    review_routes(site,confirmed,rules)
    review_stations(site)
    # Preserve all affected route identities while reporting a shared physical
    # issue once at the same source location.
    issues={}
    for item in site.flags:
        token=(item["code"],tuple(item["way_ids"]),tuple(item["node_ids"]),tuple(item["turn_ids"]))
        if item["code"].startswith("route_") and token in issues:
            first=issues[token]
            first["relation_ids"]=sorted(set(first["relation_ids"]+item["relation_ids"]))
            if "route" in item["evidence"]:
                refs=first["evidence"].setdefault("route_refs",[first["evidence"]["route"]])
                if item["evidence"]["route"] not in refs:
                    refs.append(item["evidence"]["route"])
            continue
        issues[token]=item
    site.flags=list(issues.values())
    site.flags.sort(key=lambda f:(f["severity"],f["code"],f["way_ids"],f["node_ids"],f["relation_ids"]))
    source={f"{k}_sha256":digest(site.folder/(k+".json")) for k in ("source","network","contract","metadata")}
    source.update(osm=pin,reference_sha256=digest(site.raw_file))
    if site.service_path.exists():
        source["service_turns_sha256"]=digest(site.service_path)
    summary=dict(by_severity=dict(Counter(f["severity"] for f in site.flags)),
                 by_code=dict(Counter(f["code"] for f in site.flags)))
    return dict(schema_version=1,label=label,site=site.name,source=source,
                scope=dict(origin_xz=site.origin.tolist(),core_radius_m=site.radius,context_radius_m=site.extent),
                coverage=dict(site.checked),summary=summary,findings=site.flags,
                routes=site.routes,restrictions=site.restrictions,service_turns=site.service,
                stations=site.stations,gtfs_stops=site.gtfs)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--records")
    args=parser.parse_args()
    if args.records and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*",args.records):
        raise ValueError("Invalid inventory name")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*",args.label):
        raise ValueError("Invalid export name")
    pin=next(row for row in read(ROOT/"records/sources.json") if row["source"]=="osm/SanFrancisco.osm.gz")
    sites=[Site(args.label,n,pin,args.records) for n in range(1,7)]
    archive(sites,pin)
    reports=[audit(site,pin,args.label) for site in sites]
    payloads=[json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+"\n" for r in reports]
    folder=ROOT/"logs"/"transit_conflicts"/args.label
    folder.mkdir(parents=True,exist_ok=True)
    for row,payload in zip(reports,payloads):
        (folder/(row["site"]+".json")).write_text(payload)
        print(row["site"],row["summary"]["by_severity"],row["summary"]["by_code"])

if __name__=="__main__":
    main()

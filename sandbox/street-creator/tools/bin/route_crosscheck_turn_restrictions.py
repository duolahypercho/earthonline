"""Dry-run observed traffic prohibitions against the actual emitted lane graph.

Only a clear, unconditional, direction-specific, panel-verified prohibition
can be exported. Never infer a legal closure from the absence of a route.
Writes no input record or street file. Output records match SourceTurnRestriction.
"""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
import shapely as sp

ROOT=Path(__file__).resolve().parents[1]
CARDINAL={"EASTBOUND":(1,0),"WESTBOUND":(-1,0),"NORTHBOUND":(0,-1),"SOUTHBOUND":(0,1)}
BAN={
    ("R3-1","NO RIGHT TURN (SYM)"):("Right",),
    ("R3-2","NO LEFT TURN (SYM)"):("Left",),
    ("R3-4","NO U TURN (SYM)"):("UTurn",),
    ("R3-18","NO LEFT TURN (SYM)/NO U TURN (SYM)"):("Left","UTurn"),
}
NON_DRIVE={"footway","path","steps","cycleway","pedestrian","bridleway","track"}
EQUIVALENTS={"Right":"noRightTurn","Left":"noLeftTurn","UTurn":"noUTurn"}

def read(p,key):
    return json.loads((p/(key+".json")).read_bytes())

def norm(v):
    z=np.asarray(v,dtype=float)
    n=np.linalg.norm(z)
    return z/n if n>1.e-7 else np.zeros(2)

def street_key(name):
    return re.sub(r"\s+(STREET|ST|AVENUE|AVE|BOULEVARD|BLVD|DRIVE|DR|ROAD|RD)$","",name.strip().upper())

def references(row):
    named=(row.get("intersection") or row.get("loc_spec") or "")
    return {street_key(part) for part in re.split(r"\\|/|&",named) if part.strip()}

def material_source(roads, corridor, node):
    # A corridor can also contain a folded footpath, an opposite street
    # or a distant segment. Use only a unique motor way reaching this node.
    hits=[]
    for key in corridor["source_way_ids"]:
        w=roads.get(key)
        if not w or w["highway"] in NON_DRIVE or w["name"]!=corridor["name"]:continue
        if w.get("layer",0)!=0 or w.get("bridge") or w.get("tunnel"):continue
        if sp.LineString(w["points"]).distance(sp.Point(node))<.4:
            hits.append(key)
    return hits[0] if len(hits)==1 else None

def candidates(source,network,contract,raw):
    lanes={l["id"]:l for l in contract["traffic_graph"]["lanes"]}
    corridors={c["id"]:c for c in network["corridors"]}
    roads={w["id"]:w for w in source["ways"]}
    arcs=contract["traffic_graph"]["turn_arcs"]
    posts=defaultdict(list)
    for post in raw["posts"]:
        for plate in post["plates"]:posts[plate["id"]].append((post,plate))
    rows={str(s["asset_id"]):s for s in raw["survey_signs"]}
    warnings=[]
    evidence=defaultdict(list)
    observed=[]
    for key,row in rows.items():
        label=row.get("legend","").strip().upper()
        if not re.match(r"^NO (?:LEFT|RIGHT|U[ -]?TURN|TURNS)",label):continue
        code=row.get("sign_code","").split(".")[0]
        movements=BAN.get((code,label))
        heading=[v for v in CARDINAL if v in row.get("corner_side_facing","")]
        reason=None
        if not movements:
            reason="conditional or unsupported sign legend"
        elif row.get("status_code")!="IS" or row.get("active","1")!="1":
            reason="no active installed status"
        elif len(heading)!=1:
            reason="direction not uniquely registered"
        elif len(posts[key])!=1:
            reason="unplaced or ambiguous support"
        if reason:
            warnings.append(dict(sign=key,legend=label,reason=reason))
            continue
        post,plate=posts[key][0]
        point=np.asarray(row["point"],dtype=float)
        # Plate directions are east/north. The source lane uses x/z with
        # positive z south. Compare both in the same world frame.
        face=norm(np.asarray(plate.get("face",[0,0]))*[1.,-1.])
        direction=np.asarray(CARDINAL[heading[0]])
        if (len(post["plates"])!=1 or plate.get("label","").upper()!=label
                or plate.get("code")!=row["sign_code"] or plate.get("facing_method")!="traffic_approach"
                or np.dot(face,direction)>-.90 or np.linalg.norm(np.asarray(post["anchor"])-point)>.20):
            warnings.append(dict(sign=key,legend=label,reason="panel, mount or directional mismatch"))
            continue
        siblings=[q for q in rows.values() if q["asset_id"]!=key and np.linalg.norm(np.asarray(q["point"])-point)<.50]
        if any(re.search(r"EXCEPT|EXC\b|AM\b|PM\b|ONLY|MON|SUN|BUS|TRUCK|SCHOOL|HOURS",q.get("legend","").upper()) for q in siblings):
            warnings.append(dict(sign=key,legend=label,reason="nearby possible supplementary panel"))
            continue
        records=[s for s in raw["native_signs"] if np.linalg.norm(np.asarray(s["point"])-point)<.25]
        if not any(any(p.get("face") in [EQUIVALENTS[t] for t in movements] for p in s["plates"]) for s in records):
            warnings.append(dict(sign=key,legend=label,reason="no independent inventory match"))
            continue
        if any(p.get("face") in ("regulatory","school","timeRestriction") for s in records for p in s["plates"]):
            warnings.append(dict(sign=key,legend=label,reason="additional inventory panel at mount"))
            continue
        named=references(row)
        near=[]
        for j in network["clusters"]:
            if len(j["legs"])<3 or j["level_id"]!=0:continue
            d=np.linalg.norm(np.asarray(j["center"])-point)
            roads_at_joint={street_key(network["corridors"][leg["corridor_idx"]]["name"]) for leg in j["legs"]}
            if d<25. and len(named&roads_at_joint)>=2:near.append((d,j))
        if len(near)!=1:
            warnings.append(dict(sign=key,legend=label,reason="junction or street names not uniquely matched"))
            continue
        d,joint=near[0]
        near_nodes=[node for node in raw["osm"] if node["tags"].get("highway")=="traffic_signals"
                    and np.linalg.norm(np.asarray(node["point"])-joint["center"])<12.]
        matches=[]
        for arc in arcs:
            if not arc["legal"] or arc["junction_id"]!=joint["id"] or arc["movement"] not in movements:continue
            a,b=(lanes[arc[k]] for k in ("from_lane_id","to_lane_id"))
            if a["kind"] in ("BikeOnly","Tramway"):continue
            q=np.asarray(a["centerline_3d"])[-2:,[0,2]]
            heading_in=norm(q[1]-q[0])
            if np.dot(direction,heading_in)<.90 or np.dot(heading_in,face)>-.90:continue
            if not {street_key(corridors[l["corridor_id"]]["name"]) for l in (a,b)}<=named:continue
            matches.append(arc)
        if not matches:
            observed.append(dict(sign=key,why="no matching permitted arc",junction=joint["id"]))
            continue
        if len(near_nodes)!=1:
            warnings.append(dict(sign=key,legend=label,reason="ambiguous or absent OSM signal node"))
            continue
        if any(lanes[a["from_lane_id"]]["kind"] in ("TurnOnly","BusOnly")
               or lanes[a["to_lane_id"]]["kind"] in ("TurnOnly","BusOnly") for a in matches):
            warnings.append(dict(sign=key,legend=label,reason="would affect a bus lane or dedicated pocket"))
            continue
        node=near_nodes[0]
        via=node["point"]
        pair=set()
        for a in matches:
            c1,c2=(corridors[lanes[a[k]]["corridor_id"]] for k in ("from_lane_id","to_lane_id"))
            pair.add((material_source(roads,c1,via),material_source(roads,c2,via)))
        if len(pair)!=1 or any(v is None for v in next(iter(pair))):
            warnings.append(dict(sign=key,legend=label,reason="ambiguous motor source ways"))
            continue
        src,dst=next(iter(pair))
        if src==dst:
            warnings.append(dict(sign=key,legend=label,reason="same-way turn cannot be isolated"))
            continue
        # Mirror Rust's source-way group and 28 m proximity test. A prohibition
        # may never accidentally suppress an unrelated movement, including a bike.
        expected={a["id"] for a in matches}
        affected=set()
        for a in arcs:
            if not a["legal"]:continue
            other=next((c for c in network["clusters"] if c["id"]==a["junction_id"]),None)
            if other is None or np.linalg.norm(np.asarray(other["center"])-via)>28.:continue
            c1,c2=(corridors[lanes[a[k]]["corridor_id"]] for k in ("from_lane_id","to_lane_id"))
            if src in c1["source_way_ids"] and dst in c2["source_way_ids"]:affected.add(a["id"])
        if affected!=expected:
            warnings.append(dict(sign=key,legend=label,reason="source alias would affect unrelated movements"))
            continue
        if any(not any(r["from_lane_id"]==a["from_lane_id"] and r["legal"] and r["id"] not in affected
                   for r in arcs) for a in matches):
            warnings.append(dict(sign=key,legend=label,reason="would orphan a lane"))
            continue
        previous=[r for r in source["turn_restrictions"] if r["from_way"]==src
                  and np.linalg.norm(np.asarray(r["pos"])-via)<28.]
        if any(r["only"] for r in previous):
            warnings.append(dict(sign=key,legend=label,reason="conflicting existing only restriction"))
            continue
        if any(r["to_way"]==dst for r in previous):
            observed.append(dict(sign=key,why="existing restriction",junction=joint["id"]))
            continue
        proof=dict(sign=key,code=code,legend=label,junction=joint["id"],direction=heading[0],
                   support=post["id"],anchor=row["point"],face=plate["face"],distance_m=round(float(d),4),
                   lane_arcs=sorted(expected),via=via,native_inventory=[s["index"] for s in records])
        evidence[(src,dst,int(node["id"]))].append(proof)
    output=[]
    for (src,dst,via_id),proofs in sorted(evidence.items()):
        if len({(p["junction"],p["direction"],tuple(p["lane_arcs"])) for p in proofs})!=1:
            warnings.append(dict(sign=[p["sign"] for p in proofs],reason="conflicting pair provenance"))
            continue
        record=dict(id=f"survey-turn:{via_id}:{src}:{dst}",via_id=via_id,
                    from_way=src,to_way=dst,pos=proofs[0]["via"],only=False)
        output.append(dict(restriction=record,evidence=proofs))
    return dict(proposals=output,warnings=warnings,observations=observed)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--records",required=True)
    args=parser.parse_args()
    result={}
    for p in sorted((ROOT/"check"/args.label).glob("place_??")):
        rawfile=ROOT/"records"/args.records/(p.name+".json")
        digest=hashlib.sha256(rawfile.read_bytes()).hexdigest()
        if digest!=read(p,"record_hashes")[rawfile.name]:
            raise ValueError(f"Inventory does not match {p.name} export")
        result[p.name]=candidates(read(p,"source"),read(p,"network"),read(p,"contract"),json.loads(rawfile.read_bytes()))
        result[p.name]["inventory_sha256"]=digest
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":main()

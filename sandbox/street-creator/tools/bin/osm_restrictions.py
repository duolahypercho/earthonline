"""Extract narrow unconditional OSM bans for the offline street exporter.

Run with qa-py/bin/python -B bin/osm_restrictions.py sixWalks.
The only new source is the hash-pinned OSM archive. Existing exports supply
the identity and direction checks. Outputs stay in logs/turn_policy/<label>.
"""
import argparse
from collections import Counter
import json
import math
import re

import review_transit as rt

MOVEMENTS = {
    "no_left_turn": "Left", "no_right_turn": "Right", "no_straight_on": "Through",
    "no_u_turn": "UTurn", "only_left_turn": "Left", "only_right_turn": "Right",
    "only_straight_on": "Through", "only_u_turn": "UTurn",
}

def endpoints(way, node, incoming):
    refs=way["refs"]
    if refs.count(node)!=1 or node not in (refs[0],refs[-1]):
        return None
    # An incoming arm ending at the via and an outgoing one starting
    # there are both forward in the original OSM node order.
    sign=1 if (node==refs[-1])==incoming else -1
    if any(rt.direction(way["tags"],mode) not in (0,sign) for mode in (None,"bus")):
        return None
    return sign

def select(site, raw):
    tags=raw["tags"]
    members=raw["members"]
    role={r:[(t,n) for t,n,k in members if k==r] for r in ("from","via","to")}
    nodes=[n for t,n in role["via"] if t=="node" and rt.inside(site,n)]
    nodes.extend(n for t,w in role["via"] if t=="way" and w in site.archive_ways
                 for n in site.archive_ways[w]["refs"] if rt.inside(site,n))
    if not nodes:
        return None
    ways=[n for t,n,r in members if t=="way"]
    if not any(w in site.source_ways for w in ways):
        return None
    result=dict(relation_id=raw["id"],stamp=raw["stamp"],tags=tags,
                members=members,way_ids=ways,node_ids=nodes)
    def reject(reason):
        return dict(result,status="review",reason=reason)
    if tags.get("type")!="restriction" or "except" in tags or any(
        k.startswith("restriction:") or k.endswith(":conditional") for k in tags):
        return reject("Mode-specific, exempt or conditional rule requires separate review.")
    rule=tags.get("restriction")
    if rule not in MOVEMENTS:
        return reject("Unsupported restriction value.")
    if len(members)!=3 or any(len(role[r])!=1 or role[r][0][0]!=typ
                             for r,typ in (("from","way"),("via","node"),("to","way"))):
        return reject("The relation must contain exactly one from way, one via node and one to way.")
    start,via,end=[role[r][0][1] for r in ("from","via","to")]
    if start==end or not all(w in site.source_ways and w in site.archive_ways for w in (start,end)):
        return reject("The member roads are identical or outside the cooked source.")
    a,b=site.archive_ways[start],site.archive_ways[end]
    if any(endpoints(w,via,incoming) is None for w,incoming in ((a,True),(b,False))):
        return reject("The via is not an unambiguous, direction-compatible endpoint on both roads.")
    if any(any(k.startswith(("oneway:","access:","bus:","psv:")) for k in w["tags"]) for w in (a,b)):
        return reject("Directional or conditional access on a member way requires separate review.")
    pos=site.node_info[via]["xz"]
    if any(min(math.dist(pos,p) for p in (site.source_ways[w]["points"][0],
                                          site.source_ways[w]["points"][-1]))>.10 for w in (start,end)):
        return reject("An endpoint moved away from the original via node.")
    only=rule.startswith("only_")
    encoded=dict(id="osm-turn:"+raw["id"],via_id=int(via),from_way=start,to_way=end,pos=pos,only=only)
    prior=[r for r in site.source["turn_restrictions"] if r["from_way"]==start and
           r["to_way"]==end and str(r["via_id"])==via]
    if prior:
        if any(r["only"]!=only or math.dist(r["pos"],pos)>.10 for r in prior):
            return reject("The existing registered turn conflicts with the OSM rule.")
        return dict(result,status="registered",existing_ids=[r["id"] for r in prior])
    joins=[]
    for cluster in site.network["clusters"]:
        if math.dist(cluster["center"],pos)>28:
            continue
        legs=[site.network["corridors"][l["corridor_idx"]] for l in cluster["legs"]]
        incoming=[c for c in legs if start in c["source_way_ids"]]
        outgoing=[c for c in legs if end in c["source_way_ids"]]
        if incoming and (outgoing or only):
            joins.append((cluster,incoming,outgoing))
    if len(joins)!=1:
        return reject("The relevant arms do not identify exactly one junction within the contract search radius.")
    cluster,incoming,outgoing=joins[0]
    if (len(incoming)!=1 or len(outgoing)!=1 or incoming[0]["id"]==outgoing[0]["id"]
        or incoming[0]["source_way_ids"]!=[start] or outgoing[0]["source_way_ids"]!=[end]):
        return reject("An arm is merged, absorbed or ambiguous.")
    if math.dist(cluster["center"],pos)>.1 or any(site.source_ways[w]["layer"]!=cluster["level_id"] for w in (start,end)):
        return reject("The contract junction is not precisely anchored to the via and source level.")
    arcs=[arc for arc in site.contract["turn_arcs"] if arc["junction_id"]==cluster["id"]
          and site.lanes[arc["from_lane_id"]]["corridor_id"]==incoming[0]["id"]]
    target=[arc for arc in arcs if site.lanes[arc["to_lane_id"]]["corridor_id"]==outgoing[0]["id"]]
    if not target or any(arc["movement"]!=MOVEMENTS[rule] for arc in target):
        return reject("The stated maneuver does not match the target movement in the directed graph.")
    if only and not any(arc["legal"] for arc in target):
        return reject("The only allowed arm has no legal turn.")
    blocked=[arc for arc in arcs if (arc not in target)==only]
    if not blocked:
        return reject("The junction has no alternate movement to restrict.")
    if any(site.lanes[arc["from_lane_id"]]["kind"] not in rt.MOTOR or
           site.lanes[arc["to_lane_id"]]["kind"] not in rt.MOTOR for arc in blocked):
        return reject("The generic rule would also change a nonmotor turn.")
    if any((x["from_lane_id"],x["to_lane_id"]) in
           {(arc["from_lane_id"],arc["to_lane_id"]) for arc in blocked} for x in site.transit_turns):
        return reject("The rule would affect a registered service exception.")
    return dict(result,status="apply",restriction=encoded,junction_id=cluster["id"],
                from_corridor_id=incoming[0]["id"],to_corridor_id=outgoing[0]["id"],
                target_arc_ids=[arc["id"] for arc in target],
                blocked_arc_ids=[arc["id"] for arc in blocked],
                open_arc_ids=[arc["id"] for arc in blocked if arc["legal"]])

def policy(site,pin,label):
    entries=[select(site,row) for row in site.relations.values()
             if row["tags"].get("type","").startswith("restriction")]
    entries=[entry for entry in entries if entry is not None]
    return dict(schema_version=1,site=site.name,label=label,osm=pin,
                source_sha256=rt.digest(site.folder/"source.json"),
                contract_sha256=rt.digest(site.folder/"contract.json"),
                network_sha256=rt.digest(site.folder/"network.json"),
                counts=dict(Counter(e["status"] for e in entries)),entries=entries)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    args=parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*",args.label):
        raise ValueError("Invalid export name")
    pin=next(row for row in rt.read(rt.ROOT/"records/sources.json") if row["source"]=="osm/SanFrancisco.osm.gz")
    sites=[rt.Site(args.label,n,pin) for n in range(1,7)]
    rt.archive(sites,pin)
    reports=[policy(site,pin,args.label) for site in sites]
    folder=rt.ROOT/"logs"/"turn_policy"/args.label
    folder.mkdir(parents=True,exist_ok=True)
    for result in reports:
        (folder/(result["site"]+".json")).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(result["site"],result["counts"],[(entry["relation_id"],entry["open_arc_ids"])
              for entry in result["entries"] if entry["status"]=="apply"])

if __name__=="__main__":
    main()

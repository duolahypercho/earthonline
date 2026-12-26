"""Compare OSM control observations, municipal inventory and exported phases.

Run from the sandbox native directory with the export label and optional
record set. Only write review reports under logs/control_conflicts.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
STOP_TYPES = {"STOP", "ALL WAY"}
SIGNAL_TYPES = {"VehicleVertical3", "ProtectedArrow4"}
ROAD_SUFFIXES = {"ST": "STREET", "AVE": "AVENUE", "BLVD": "BOULEVARD",
                 "HWY": "HIGHWAY", "RD": "ROAD", "DR": "DRIVE", "PL": "PLACE"}
# A divided road can have a signal node on either side of the junction.
# This is a review radius, never a rule for placing or removing a sign.
SEARCH_RADIUS_M = 20


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def road_name(name):
    words = name.upper().strip().split()
    if words:
        words[-1] = ROAD_SUFFIXES.get(words[-1], words[-1])
    return " ".join(words)


def signal_nodes(record, plans):
    """Keep the original node IDs and avoid assigning one node to two plans."""
    nodes = defaultdict(list)
    for node in record["osm"]:
        if node["tags"].get("highway") != "traffic_signals":
            continue
        distance, junction = min(
            ((math.dist(node["point"], plan["center_xz"]), jid)
             for jid, plan in plans.items()), default=(math.inf, None)
        )
        if distance <= SEARCH_RADIUS_M:
            nodes[junction].append(node)
    return nodes


def explicit_bike_control(sign):
    """A sign whose inventory explicitly names a bike lane has a separate scope."""
    return bool(re.search(r"\b(?:BIKE|BICYCLE|CYCLE)\s+(?:LANE|TRACK|PATH)\b",
                          sign.get("loc_spec", ""), re.IGNORECASE))


def sign_groups(record, crossings, props, nodes):
    """Keep all plausible junctions when a sign's survey and placement differ."""
    placed = {plate["id"]: post["placed_xz"] for post in props["props"]
              if post["kind"] == "sign" for plate in post["plates"]}
    groups = defaultdict(list)
    for sign in record["survey_signs"]:
        if sign["sign_category"] not in STOP_TYPES or not sign.get("intersection"):
            continue
        if explicit_bike_control(sign):
            continue
        names = {road_name(name) for name in sign["intersection"].split("\\")}
        if len(names) != 2:
            continue
        candidates = {}
        for jid, crossing in crossings.items():
            if not names <= crossing["names"]:
                continue
            center = crossing["center"]
            distances = {"survey_gap_m": round(math.dist(sign["point"], center), 3)}
            if sign["asset_id"] in placed:
                distances["placement_gap_m"] = round(math.dist(placed[sign["asset_id"]], center), 3)
            candidates[jid] = distances
        if not candidates:
            continue
        closest = min(candidates, key=lambda jid: min(candidates[jid].values()))
        if (min(candidates[closest].values()) > SEARCH_RADIUS_M
                and sign.get("sign_support") != "SIGNAL POLE"):
            continue
        # A divided intersection can have two signal plans on the same way.
        # Preserve both associations when proximity cannot determine the leg.
        shared = set(crossings[closest]["ways"])
        alternatives = [
            dict(junction_id=str(jid), osm_node_ids=sorted(node["id"] for node in nodes[jid]),
                 osm_way_ids=crossings[jid]["ways"], **distances)
            for jid, distances in sorted(candidates.items())
            if jid != closest and nodes[jid] and shared.intersection(crossings[jid]["ways"])
        ]
        groups[closest].append(dict(sign, **candidates[closest], alternatives=alternatives))
    return groups


def phase_conflicts(plan, approaches, heads, graph):
    """Require a recorded crossing between legal arcs enabled together.

    Opposing through traffic and permissive turns can share a phase. Flag
    only opposing inward one-way approaches on the same named street.
    """
    lane_ids = defaultdict(set)
    for head in heads:
        if head["kind"] in SIGNAL_TYPES:
            for phase in head["phase_ids"]:
                lane_ids[phase].update(head["lane_ids"])
    arcs = {arc["id"]: arc for arc in graph["turn_arcs"]
            if arc["junction_id"] == plan["junction_id"] and arc["legal"]}
    for phase in plan["phases"]:
        phase_id = phase["id"]
        enabled = set(phase["vehicle_movements"] + phase["protected_turns"]
                      + phase["permissive_turns"])
        for a, b in combinations(approaches, 2):
            if not a["name"] or a["name"] != b["name"]:
                continue
            if math.dist(a["out_dir"], b["out_dir"]) < math.sqrt(3):
                continue
            left = {key for key, arc in arcs.items() if key in enabled
                    and arc["from_lane_id"] in a["lanes"] & lane_ids[phase_id]}
            right = {key for key, arc in arcs.items() if key in enabled
                     and arc["from_lane_id"] in b["lanes"] & lane_ids[phase_id]}
            pairs = [[str(pair["arc_a"]), str(pair["arc_b"])]
                     for pair in graph["conflicts"]
                     if (pair["arc_a"] in left and pair["arc_b"] in right)
                     or (pair["arc_b"] in left and pair["arc_a"] in right)]
            if pairs:
                yield {
                    "phase_id": phase_id,
                    "road": a["name"],
                    "approach_way_ids": sorted(a["ways"] | b["ways"]),
                    "conflicting_arc_pairs": sorted(pairs),
                    "signal_head_ids": sorted(str(h["id"]) for h in heads
                        if phase_id in h["phase_ids"]
                        and (a["lanes"] | b["lanes"]).intersection(h["lane_ids"])),
                }


def audit(folder, record_path):
    record = read(record_path)
    hashes = read(folder / "record_hashes.json")
    if hashes[record_path.name] != digest(record_path):
        raise ValueError(f"Inventory does not match export {folder}")
    network = read(folder / "network.json")
    contract = read(folder / "contract.json")
    graph = contract["traffic_graph"]
    source = read(folder / "source.json")
    ways = {way["id"]: way for way in source["ways"]}
    plans = {plan["junction_id"]: plan for plan in contract["signal_plans"]}
    heads = defaultdict(list)
    for head in contract["signal_heads"]:
        heads[head["junction_id"]].append(head)
    by_corridor = defaultdict(set)
    for lane in graph["lanes"]:
        by_corridor[lane["corridor_id"]].add(lane["id"])
    crossings = {}
    for junction in network["clusters"]:
        jid = junction["id"]
        if not junction["signalized"] or jid not in plans:
            continue
        roads = [network["corridors"][leg["corridor_idx"]] for leg in junction["legs"]]
        incoming = []
        for leg, road in zip(junction["legs"], roads):
            if road["oneway"] != "Forward" or leg["at_start"]:
                continue
            keys = set(road["source_way_ids"])
            if not keys or any(ways.get(key, {}).get("oneway") != "Forward" for key in keys):
                continue
            incoming.append(dict(name=road["name"], out_dir=leg["out_dir"],
                                 ways=keys, lanes=by_corridor[road["id"]]))
        crossings[jid] = dict(center=junction["center"], incoming=incoming,
                              names={road_name(road["name"]) for road in roads},
                              ways=sorted({key for road in roads for key in road["source_way_ids"]
                                           if key.isdigit()}))
    nodes = signal_nodes(record, plans)
    groups = sign_groups(record, crossings, read(folder / "props.json"), nodes)
    flags = []
    for jid, crossing in sorted(crossings.items()):
        if not nodes[jid]:
            continue
        signs = sorted(groups[jid], key=lambda row: row["asset_id"])
        ids = [row["asset_id"] for row in signs]
        inferred = sorted(plate["id"] for post in record["posts"] for plate in post["plates"]
                          if plate["record"] == "INFERRED_STOP" and plate["from_plaque_id"] in ids)
        common = dict(status="review", junction_id=str(jid), center_xz=crossing["center"],
                      osm_node_ids=sorted(node["id"] for node in nodes[jid]),
                      osm_way_ids=crossing["ways"], sign_ids=ids, inferred_sign_ids=inferred)
        if signs:
            observations = [{key: row.get(key) for key in (
                "asset_id", "intersection", "corner_side_facing", "sign_category",
                "orig_install_date", "replacement_date", "status_code", "sign_support",
                "point", "survey_gap_m", "placement_gap_m", "alternatives")}
                for row in signs]
            alternatives = [candidate for row in signs for candidate in row["alternatives"]]
            all_nodes = set(common["osm_node_ids"])
            all_ways = set(common["osm_way_ids"])
            for candidate in alternatives:
                all_nodes.update(candidate["osm_node_ids"])
                all_ways.update(candidate["osm_way_ids"])
            flags.append(dict(common, kind="signal_stop_inventory",
                              osm_node_ids=sorted(all_nodes), osm_way_ids=sorted(all_ways),
                              evidence={"survey_signs": observations,
                                        "inventory_action": "retain_pending_review"}))
        for evidence in phase_conflicts(plans[jid], crossing["incoming"], heads[jid], graph):
            flags.append(dict(common, kind="opposing_oneway_shared_phase", evidence=evidence))
    unmatched = [dict(junction_id=str(jid), center_xz=crossing["center"],
                      osm_way_ids=crossing["ways"])
                 for jid, crossing in sorted(crossings.items()) if not nodes[jid]]
    bicycle = [dict(asset_id=sign["asset_id"], loc_spec=sign["loc_spec"])
               for sign in record["survey_signs"]
               if sign["sign_category"] in STOP_TYPES and explicit_bike_control(sign)]
    return dict(site=folder.name, export=folder.parent.name, record_set=record_path.parent.name,
                inventory_sha256=hashes[record_path.name], signalized_junctions=len(crossings),
                junctions_with_osm_signals=sum(bool(nodes[jid]) for jid in crossings),
                unmatched_signalized_junctions=unmatched, explicit_bicycle_controls=bicycle,
                flags=flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", nargs="?", default="sixWalks")
    parser.add_argument("--records", help="Inventory set matching the export hashes")
    args = parser.parse_args()
    for name in (args.label, args.records or args.label):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            parser.error("Expected a single sandbox label")
    records = ROOT / "records" / (args.records or args.label)
    out = ROOT / "logs/control_conflicts" / args.label
    reports = []
    for index in range(1, 7):
        site = f"place_{index:02d}"
        reports.append(audit(ROOT / "check" / args.label / site, records / (site + ".json")))
    out.mkdir(parents=True, exist_ok=True)
    for report in reports:
        (out / (report["site"] + ".json")).write_text(json.dumps(report, indent=2) + "\n")
        print(report["site"], dict(Counter(flag["kind"] for flag in report["flags"])))


if __name__ == "__main__":
    main()

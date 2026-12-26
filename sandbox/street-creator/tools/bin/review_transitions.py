"""Read-only review of directed OSM lane transitions in a sandbox export.

From native, run ../qa-py/bin/python -B ../bin/review_transitions.py sixWalks
Use --records LABEL when a new export reuses an earlier set of records.
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

BOX = Path(__file__).resolve().parents[1]
ROADS = set(("motorway trunk primary secondary tertiary unclassified residential "
             "living_street service road").split())
MOTOR = set(("Travel TurnOnly BusOnly SharedStreet SharedYield Alley Ramp BridgeDeck "
             "TunnelBore AccelerationLane").split())
# Match the engine's longitudinal continuity eligibility, not a design standard.
MIN_ALIGNMENT = 0.72


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def count(value):
    return int(value) if isinstance(value, str) and value.isdecimal() else None


def directions(tags):
    """Return counts in OSM reference order. None means no explicit count."""
    one = tags.get("oneway")
    if one in ("yes", "1", "true", "-1", "reverse"):
        sign = -1 if one in ("-1", "reverse") else 1
        key = "lanes:forward" if sign == 1 else "lanes:backward"
        total = count(tags.get("lanes"))
        directional = count(tags.get(key))
        if total is not None and directional is not None and total != directional:
            return {1: None, -1: None}
        return {sign: directional if directional is not None else total, -sign: 0}
    if one not in (None, "no", "0", "false"):
        return {1: None, -1: None}
    # A two-way total alone cannot tell us which side gained a lane.
    return {1: count(tags.get("lanes:forward")), -1: count(tags.get("lanes:backward"))}


@dataclass(frozen=True)
class Arm:
    way: str
    sign: int  # +1 points from the node toward the next reference
    xy: tuple
    outward: tuple
    tags: dict

    def lanes(self, arriving):
        return directions(self.tags)[-self.sign if arriving else self.sign]

    def evidence(self, arriving):
        travel = -self.sign if arriving else self.sign
        return dict(way_id=self.way, direction="forward" if travel == 1 else "backward",
                    lanes=self.lanes(arriving),
                    tags={k: v for k, v in self.tags.items()
                          if k in ("oneway", "highway", "name") or "lanes" in k})


def source_nodes(reference, radius):
    """An interior reference contributes two arms even if it belongs to one way."""
    nodes = defaultdict(list)
    for way in reference["ways"]:
        tags = way["tags"]
        if tags.get("highway", "").removesuffix("_link") not in ROADS:
            continue
        refs, points = way["refs"], way["xy"]
        if len(refs) != len(points):
            raise ValueError(f"Reference coordinate count differs for way {way['id']}")
        for i, (node, point) in enumerate(zip(refs, points)):
            if point is None or math.hypot(*point) > radius:
                continue
            for sign in (-1, 1):
                j = i + sign
                if not 0 <= j < len(points):
                    continue
                other = points[j]
                # Reference coordinates are east/north and the engine uses east/south.
                outward = ()
                if other is not None:
                    dx, dz = other[0] - point[0], point[1] - other[1]
                    length = math.hypot(dx, dz)
                    if length:
                        outward = (dx / length, dz / length)
                nodes[str(node)].append(Arm(str(way["id"]), sign, tuple(point), outward, tags))
    return nodes


def joint_matches(network, first, second):
    """Require both source IDs and matching outward directions on distinct legs."""
    corridors = network["corridors"]
    for joint in network["clusters"]:
        for entrance, exit in permutations(joint["legs"], 2):
            a = corridors[entrance["corridor_idx"]]
            b = corridors[exit["corridor_idx"]]
            if first.way not in a["source_way_ids"] or second.way not in b["source_way_ids"]:
                continue
            if (dot(first.outward, entrance["out_dir"]) >= MIN_ALIGNMENT and
                    dot(second.outward, exit["out_dir"]) >= MIN_ALIGNMENT):
                yield joint, (a, entrance), (b, exit)


def directed_lanes(graph, side, arriving):
    corridor, leg = side
    sign = -1 if leg["at_start"] == arriving else 1
    return {lane["id"]: lane for lane in graph["lanes"]
            if lane["corridor_id"] == corridor["id"] and lane["kind"] in MOTOR
            and lane["direction"] == sign}


def terminal_span(lane, start, end):
    """The graph's taper stations follow the incoming planar lane centerline."""
    points = lane["centerline_3d"]
    length = sum(math.dist(a[::2], b[::2]) for a, b in zip(points, points[1:]))
    return 0 <= start < end and math.isclose(end, length, abs_tol=1e-6)


def taper_issue(graph, incoming, outgoing, detail):
    if len(incoming) == 1:
        lane = next(iter(incoming.values()))
        matches = [t for t in graph["tapers"] if t["kind"] == "Split1To2"
                   and t["from_lane_id"] == lane["id"]
                   and len(t["to_lane_ids"]) == 2 and set(t["to_lane_ids"]) == outgoing.keys()]
        if not matches:
            return "missing_split_taper", "No Split1To2 taper binds the source to both receiving lanes."
        if len(matches) != 1 or not terminal_span(
                lane, matches[0]["start_s"], matches[0]["start_s"] + matches[0]["length_m"]):
            return "invalid_split_taper", "Expected one positive split span ending at the source lane mouth."
        detail["taper"] = dict(kind="Split1To2", start_s=matches[0]["start_s"],
                               length_m=matches[0]["length_m"])
        return None

    merges = [m for m in graph["merges"] if
              {m["dropping_lane_id"], m["continuing_lane_id"]} == incoming.keys()]
    if not merges:
        return "missing_merge", "Both incoming lanes reach one destination without a matching merge zone."
    merge = merges[0]
    drop = merge["dropping_lane_id"]
    keep = merge["continuing_lane_id"]
    if len(merges) != 1 or not terminal_span(incoming[drop], merge["start_s"], merge["end_s"]):
        return "invalid_merge", "Expected one positive merge span ending at the dropping lane mouth."
    matches = [t for t in graph["tapers"] if t["kind"] == "Drop2To1"
               and t["from_lane_id"] == drop and t["to_lane_ids"] == [keep]]
    if not matches:
        return "missing_drop_taper", "The merge has no Drop2To1 taper from the dropping to the continuing lane."
    taper = matches[0]
    if (len(matches) != 1 or taper["length_m"] <= 0 or
            not math.isclose(taper["start_s"], merge["start_s"], abs_tol=1e-6) or
            not math.isclose(taper["start_s"] + taper["length_m"], merge["end_s"], abs_tol=1e-6)):
        return "invalid_drop_taper", "The drop taper and merge zone cover different stations."
    detail["taper"] = dict(kind="Drop2To1", start_s=taper["start_s"], length_m=taper["length_m"])
    detail["merge"] = dict(id=str(merge["id"]), dropping_lane_id=str(drop),
                           continuing_lane_id=str(keep), end_s=merge["end_s"])
    return None


def audit(reference, records, network, graph, radius, origin):
    flags, verified, observations = [], [], []
    coverage = Counter()
    ways = records["ways"]
    if any(ways[w["id"]] != w["tags"] for w in reference["ways"] if w["id"] in ways):
        raise ValueError("Record tags disagree with the reference extract")
    for key in ("alignment_source", "crossing_sources"):
        pin = records.get(key, {}).get("sha256" if key == "alignment_source" else "osm")
        if pin and pin != reference["sha256"]:
            raise ValueError("Record and reference OSM digests differ")

    def flag(kind, detail, reason, severity="review"):
        flags.append(dict(kind=kind, detail=detail, reason=reason, severity=severity,
                          osm_node_ids=detail["osm_node_ids"], osm_way_ids=detail["osm_way_ids"]))

    for node, arms in sorted(source_nodes(reference, radius).items()):
        if len(arms) < 2 or len({a.way for a in arms}) < 2:
            continue
        branch = len(arms) > 2
        coverage["branch_nodes" if branch else "two_arm_nodes"] += 1
        for first, second in permutations(arms, 2):
            if first.way == second.way or not {first.way, second.way} <= ways.keys():
                continue
            counts = first.lanes(True), second.lanes(False)
            transition = counts in ((1, 2), (2, 1))
            if not transition and 0 not in counts:
                if None in counts:
                    coverage["unknown_directional_counts"] += 1
                continue
            detail = dict(osm_node_ids=[node], osm_way_ids=[first.way, second.way],
                          incoming=first.evidence(True), outgoing=second.evidence(False),
                          source_arm_count=len(arms), reference_xy=first.xy)
            if not first.outward or not second.outward:
                coverage["missing_tangents"] += 1
                continue
            alignment = -dot(first.outward, second.outward)
            detail["alignment"] = round(alignment, 5)
            if branch:
                if transition:
                    coverage["branch_pairs"] += 1
                    matches = list(joint_matches(network, first, second))
                    if len(matches) == 1:
                        joint, a, b = matches[0]
                        incoming = directed_lanes(graph, a, True)
                        outgoing = directed_lanes(graph, b, False)
                        detail["junction_id"] = str(joint["id"])
                        detail["legal_movements"] = [arc["movement"] for arc in graph["turn_arcs"]
                            if arc["junction_id"] == joint["id"] and arc["legal"]
                            and arc["from_lane_id"] in incoming and arc["to_lane_id"] in outgoing]
                    observations.append(dict(kind="branch", **detail))
                continue
            if alignment < MIN_ALIGNMENT:
                coverage["nonlongitudinal_pairs"] += 1
                continue
            if transition:
                coverage[f"explicit_{counts[0]}_to_{counts[1]}"] += 1
            matches = list(joint_matches(network, first, second))
            if len(matches) != 1:
                if transition:
                    coverage["unresolved_joint"] += 1
                    flag("unresolved_transition", detail,
                         f"Found {len(matches)} aligned built joints for these OSM arms. "
                         "Review corridor consolidation or missing source coverage.")
                continue
            joint, a, b = matches[0]
            detail["junction_id"] = str(joint["id"])
            detail["built_arm_count"] = len(joint["legs"])
            detail["joint_offset_m"] = round(math.dist(joint["center"],
                (origin[0] + first.xy[0], origin[2] - first.xy[1])), 3)
            detail["corridor_ids"] = [str(side[0]["id"]) for side in (a, b)]
            if (len(joint["legs"]) != 2 or joint["kind"] != "ThroughJoint" or joint["signalized"]
                    or any(side[0]["roundabout"] for side in (a, b))
                    or dot(a[1]["out_dir"], b[1]["out_dir"]) > -MIN_ALIGNMENT):
                if transition:
                    coverage["built_intersection"] += 1
                    if len(joint["legs"]) > 2:
                        flag("transition_at_built_intersection", detail,
                             "A two-arm OSM lane change maps to a multi-arm junction. Review the "
                             "turn pocket boundary and nearby side street before judging the taper.")
                    else:
                        observations.append(dict(kind="built_intersection", **detail))
                continue
            incoming = directed_lanes(graph, a, True)
            outgoing = directed_lanes(graph, b, False)
            detail["incoming_lane_ids"] = list(map(str, incoming))
            detail["outgoing_lane_ids"] = list(map(str, outgoing))
            arcs = [arc for arc in graph["turn_arcs"] if arc["junction_id"] == joint["id"]
                    and arc["from_lane_id"] in incoming and arc["to_lane_id"] in outgoing]
            legal = [arc for arc in arcs if arc["legal"]]
            detail["legal_arc_ids"] = [str(arc["id"]) for arc in legal]
            if 0 in counts:
                if any(len(side[0]["source_way_ids"]) > 1 for side in (a, b)):
                    # A divided pair may carry the other carriageway in this direction.
                    coverage["merged_direction_unresolved"] += 1
                    continue
                coverage["oneway_direction_checks"] += 1
                if legal:
                    flag("forbidden_direction", detail, "A legal continuation runs against an explicit one-way.")
                continue
            if (len(incoming), len(outgoing)) != counts:
                flag("lane_count_mismatch", detail, "Directional graph counts differ from explicit OSM tags.")
                continue
            if any(not arc["legal"] for arc in arcs):
                coverage["restricted_pairs"] += 1
                observations.append(dict(kind="restricted", **detail))
                continue
            if any(lane["role"] in ("LeftTurnOnly", "RightTurnOnly") for lane in incoming.values()):
                coverage["turn_pocket_pairs"] += 1
                observations.append(dict(kind="turn_pocket", **detail))
                continue
            expected = {(src, dst) for src in incoming for dst in outgoing}
            pairs = {(arc["from_lane_id"], arc["to_lane_id"]) for arc in legal
                     if arc["movement"] == "Through"}
            if expected != pairs:
                flag("missing_continuation", detail, "At least one required through lane pair has no legal arc.")
                continue
            issue = taper_issue(graph, incoming, outgoing, detail)
            if issue:
                flag(issue[0], detail, issue[1])
                continue
            coverage["verified_transitions"] += 1
            verified.append(detail)
    return dict(coverage=dict(coverage), flags=flags, verified_examples=verified,
                observations=observations, osm_sha256=reference["sha256"],
                attribution=reference["attribution"], radius_m=radius)


def read(path):
    return json.loads(path.read_text())


def label(value):
    if not value or Path(value).name != value or value in (".", ".."):
        raise argparse.ArgumentTypeError("Expected a sandbox label")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", type=label)
    parser.add_argument("--records", type=label)
    args = parser.parse_args()
    records = args.records or args.label
    sites = sorted((BOX / "check" / args.label).glob("place_[0-9][0-9]"))
    if not sites:
        parser.error(f"No sites for {args.label}")
    output = BOX / "logs" / "transition_conflicts" / args.label
    output.mkdir(parents=True, exist_ok=True)
    for site in sites:
        meta = read(site / "metadata.json")
        report = audit(read(BOX / "logs" / f"reference_nodes_{site.name[-2:]}.json"),
                       read(BOX / "records" / records / f"{site.name}.json"),
                       read(site / "network.json"), read(site / "contract.json")["traffic_graph"],
                       meta["radius_m"], meta["origin_game_xyz"])
        report.update(site=site.name, label=args.label, records_label=records)
        (output / f"{site.name}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(site.name, len(report["flags"]), "flags", report["coverage"])


if __name__ == "__main__":
    main()

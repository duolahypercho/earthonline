"""Read-only street graph checks for a six-site export. Run from native."""
import collections
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOTOR = set("Travel TurnOnly BusOnly SharedStreet SharedYield Alley Ramp BridgeDeck "
            "TunnelBore TwoWayLeftTurn AccelerationLane".split())
ONLY = {"RightTurnOnly": "Right", "LeftTurnOnly": "Left",
        "ThroughOnly": "Through", "TwoWayLeftTurn": "Left"}


def near(points, center, radius):
    for a, b in zip(points, points[1:]):
        dx, dz = b[0] - a[0], b[1] - a[1]
        t = ((center[0]-a[0])*dx + (center[1]-a[1])*dz) / max(1e-12, dx*dx + dz*dz)
        t = min(1.0, max(0.0, t))
        if math.dist((a[0]+t*dx, a[1]+t*dz), center) <= radius:
            return True
    return False


def matches_record(actual, expected):
    """Allow only machine precision differences from the JSON round trip."""
    if isinstance(expected, float):
        return isinstance(actual, (float, int)) and math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-10)
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(matches_record(a, b) for a, b in zip(actual, expected)))
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(matches_record(actual[k], value) for k, value in expected.items()))
    return actual == expected


def same_one_way_face(plate, alias, signs):
    """Co-located arrow records must share the complete physical and municipal identity."""
    if plate["category"] != "ONE WAY(RA)" or plate["code"] != "R6-1.0002":
        return False
    if plate["label"] != "ONE WAY (RA)" or plate["size"] != [0.9144, 0.3048]:
        return False
    if plate["facing_method"] != "facing_cross_street" or plate["support"] != "2IN IRON POST":
        return False
    if len(plate["aliases"]) != 1 or plate["id"] == alias["id"] or alias.get("aliases"):
        return False
    if {k: v for k, v in plate.items() if k not in ("id", "aliases")} != {
            k: v for k, v in alias.items() if k != "id"}:
        return False
    first, second = signs[plate["id"]], signs[alias["id"]]
    if first["status_code"] != "IS" or first["active"] != "1" or first["accepted"] != "1":
        return False
    if first["point"] != plate["point"] or first["shape"] != second["shape"]:
        return False
    # Only identifiers and lifecycle timestamps may differ. A different
    # physical location or an unrelated sign at the same block is a failure.
    metadata = {"asset_id", "objectid", "gisobjid", "status_date", "orig_install_date", "loc_spec"}
    if {k: v for k, v in first.items() if k not in metadata} != {
            k: v for k, v in second.items() if k not in metadata}:
        return False
    if not all((first["sign_size"] == "36X12", first["sign_support"] == plate["support"],
                first["streetname"] == plate["street"], first["corner_side_facing"] == plate["corner"])):
        return False
    # OPP. CENTER LINE OF <street> ST. and OPP. CEN LINE <street> STREET
    # denote one station. Match the crossing name to the source's block end.
    def crossing(row):
        match = re.fullmatch(
            r"OPP\.?\s+(?:CEN|CENTER)\s+LINE\s+(?:OF\s+)?(.+?)\s+(?:ST\.?|STREET)",
            row["loc_spec"].strip().upper())
        return match.group(1) + " ST" if match else None

    station = crossing(first)
    return station is not None and station == crossing(second) and station in (first["from_st"], first["to_st"])


def verify(path):
    def load(name):
        return json.loads((path / (name + ".json")).read_text())

    meta, source, network = map(load, ("metadata", "source", "network"))
    contract, sections, props = map(load, ("contract", "sections", "props"))
    layout, structures = map(load, ("layout", "structures"))
    center = meta["origin_game_xyz"][::2]
    radius = meta["radius_m"]
    counts = collections.Counter()
    errors = []

    def check(ok, *message):
        if not ok:
            errors.append(message)

    graph = contract["traffic_graph"]
    lanes = {l["id"]: l for l in graph["lanes"]}
    corridors = network["corridors"]
    ids = {c["id"]: i for i, c in enumerate(corridors)}
    by_road = collections.defaultdict(list)
    for lane in lanes.values():
        by_road[lane["corridor_id"]].append(lane)
    check(len(lanes) == len(graph["lanes"]), "duplicate lane ids")
    check(len(corridors) == len(sections) == len(layout["trimmed_corridors"]), "section counts")
    check(not any(w["bridge"] for w in source["ways"]), "bridge in source")
    check(not any(c["level_kind"] == "BridgeDeck" for c in corridors), "bridge in network")
    check(not any(s["regime"] == "BridgeDeck" for s in structures["corridors"]), "bridge in structures")
    counts["tunnel_sources"] = sum(w["tunnel"] for w in source["ways"])
    # A motorway link is a connection, not by itself an elevated structure.
    # Compare the serialized handoff at every level, even outside the walk.
    handoff = {s["corridor_id"]: s for s in structures["corridors"]}
    check(len(handoff) == len(corridors) and set(handoff) == set(ids), "structure ids")
    for corridor in corridors:
        cid = corridor["id"]
        kind = corridor["level_kind"]
        regime = {"Ground": "Ground", "BridgeDeck": "Deck", "TunnelBore": "Tunnel",
                  "CutAndCover": "CutAndCover"}.get(kind)
        if kind == "Ramp":
            flat = corridor["level_id"] == 0 and corridor["end_levels"] == [0, 0]
            regime = "Ground" if flat else "Deck"
        entry = handoff.get(cid, {})
        check(regime and entry.get("regime") == regime, "structure class", cid,
              kind, regime, entry.get("regime"))
        check(entry.get("level_id") == corridor["level_id"], "structure level", cid)
        counts[f"structure_{regime}"] += 1
    for i, (road, section, trim) in enumerate(zip(corridors, sections, layout["trimmed_corridors"])):
        cid = road["id"]
        check(section["corridor_idx"] == i == trim["corridor_idx"] and cid == trim["corridor_id"], "section mismatch", i)
        if section["corridor_id"] != cid:
            counts["stale_section_ids"] += 1
            check(False, "stale section id", i)
        if not near(road["points"], center, radius):
            continue
        strips = section["strips"]
        physical = [s for s in strips if s["kind"] in MOTOR]
        actual = by_road[cid]
        drive = [l for l in actual if l["kind"] in MOTOR]
        counts["sidewalk_strips"] += sum(s["kind"] == "SidewalkThroughway" for s in strips)
        counts["bike_strips"] += sum(s["kind"] == "BikeOnly" for s in strips)
        counts["bus_strips"] += sum(s["kind"] == "BusOnly" for s in strips)
        if not physical:
            if road["highway"] == "cycleway":
                check(any(l["kind"] == "BikeOnly" for l in actual), "cycleway missing", i)
                check(all(l["kind"] == "BikeOnly" for l in actual), "cycleway motor lanes", i)
                counts["cycleways"] += 1
            continue
        counts["roads"] += 1
        if road["lanes"] is not None:
            check(len(physical) == road["lanes"], "physical count", i)
        expected = {"Forward": {1}, "Reverse": {-1}, "Both": {-1, 1}}[road["oneway"]]
        check({l["direction"] for l in drive} - {0} == expected, "one way", i)
        for direction, key in [(1, "lanes_forward"), (-1, "lanes_backward")]:
            if road[key]:
                check(sum(l["direction"] == direction for l in drive) == road[key], key, i)
        if road["bike_left"] or road["bike_right"]:
            check(any(l["kind"] == "BikeOnly" for l in actual), "bike missing", i)
        if road["bus_lane"]:
            check(any(l["kind"] == "BusOnly" for l in actual), "bus missing", i)
        for s in physical:
            if s["kind"] == "SharedYield":
                shared = [l for l in drive if l["kind"] == "SharedYield"]
                check(len(shared) == 2 and {l["direction"] for l in shared} == {-1, 1}
                      and shared[0]["centerline_3d"] == shared[1]["centerline_3d"][::-1],
                      "shared yield", i)
                counts["shared_yield"] += 1
        for lane in actual:
            check(lane["level_id"] == road["level_id"], "lane level", i)
            if lane["kind"] in ("BikeOnly", "BusOnly"):
                check(lane["role"] == lane["kind"], "mode role", i)
        for side, key in [(1, "turn_lanes_forward"), (-1, "turn_lanes_backward")]:
            roles = road[key]
            if "BusOnly" not in roles:
                continue
            same_direction = [s for s in physical if s["direction"] == side]
            same_direction.sort(key=lambda s: side * s["u_lo"])
            check([s["role"] for s in same_direction] == roles,
                  "transit order", i, roles, [s["role"] for s in same_direction])
            counts["bus_directions"] += 1

    clusters = network["clusters"]
    joints = {j["id"]: i for i, j in enumerate(clusters)}
    lane_pairs = set()
    for arc in graph["turn_arcs"]:
        a, b = lanes[arc["from_lane_id"]], lanes[arc["to_lane_id"]]
        j = joints.get(arc["junction_id"])
        if j is None or math.dist(clusters[j]["center"], center) > radius:
            continue
        if not arc["legal"]:
            counts["prohibited"] += 1
            continue
        counts["arcs"] += 1
        pair = (a["id"], b["id"])
        check(pair not in lane_pairs, "duplicate", j, pair)
        lane_pairs.add(pair)
        for kind in ("BikeOnly", "Tramway"):
            check((a["kind"] == kind) == (b["kind"] == kind), "mode leak", j, kind)
        check(a["direction"] and b["direction"], "direction zero", j)
        check(a["level_id"] == b["level_id"], "cross level", j)
        points = arc["points_3d"]
        error = max(math.dist(points[0], a["centerline_3d"][-1]),
                    math.dist(points[-1], b["centerline_3d"][0]))
        check(error < 1e-6, "end gap", j, round(error, 3))
        check(all(math.isfinite(x) for p in points for x in p), "nonfinite", j)
        check(arc["movement"] == ONLY.get(a["role"], arc["movement"]),
              "turn-only movement", j, a["role"], arc["movement"])
        if a["role"] == "ThroughLeft":
            check(arc["movement"] in ("Through", "Left"), "turn-left role", j)
        if a["role"] == "ThroughRight":
            check(arc["movement"] in ("Through", "Right"), "turn-right role", j)
        if a["kind"] == "BikeOnly":
            counts["bike_arcs"] += 1

    for i, joint in enumerate(clusters):
        if math.dist(joint["center"], center) > radius:
            continue
        legs = joint["legs"]
        for leg in legs:
            check(corridors[leg["corridor_idx"]]["level_id"] == joint["level_id"], "level", i)
        if len(legs) != 2 or joint["kind"] != "ThroughJoint" or joint["signalized"]:
            continue
        if sum(a*b for a,b in zip(legs[0]["out_dir"], legs[1]["out_dir"])) > -.72:
            continue
        for enter, leave in (legs, legs[::-1]):
            a, b = (corridors[l["corridor_idx"]] for l in (enter, leave))
            if a["roundabout"] or b["roundabout"]:
                continue
            incoming = [l for l in by_road[a["id"]] if l["direction"] == (-1 if enter["at_start"] else 1)]
            outgoing = [l for l in by_road[b["id"]] if l["direction"] == (1 if leave["at_start"] else -1)]
            for kinds in (MOTOR, {"BikeOnly"}, {"Tramway"}):
                ins = [l for l in incoming if l["kind"] in kinds]
                outs = [l for l in outgoing if l["kind"] in kinds]
                if not ins or not outs:
                    continue
                counts["continuations"] += 1
                if kinds == MOTOR:
                    counts["motor_continuations"] += 1
                else:
                    counts["bike_continuations"] += 1
                if len(ins) != len(outs):
                    counts["transitions"] += 1
                if (len(ins), len(outs)) in ((1,2), (2,1)):
                    counts["%d_to_%d" % (len(ins), len(outs))] += 1
                for l in ins:
                    targets = [m for m in outs if (l["id"], m["id"]) in lane_pairs]
                    check(targets, "missing outgoing", i, ids[a["id"]], l["role"])
                    if l["kind"] == "BusOnly" and any(m["kind"] == "BusOnly" for m in outs):
                        check(all(m["kind"] == "BusOnly" for m in targets), "bus spill", i)
                    if len(targets) > 1 and kinds == MOTOR:
                        check(any(t["from_lane_id"] == l["id"] and t["kind"] == "Split1To2"
                                  and set(t["to_lane_ids"]) == {m["id"] for m in targets}
                                  for t in graph["tapers"]), "missing split taper", i)
                for m in outs:
                    sources = [l for l in ins if (l["id"], m["id"]) in lane_pairs]
                    check(sources, "missing incoming", i, ids[b["id"]], m["role"])
                    if len(sources) > 1 and kinds == MOTOR:
                        src_ids = {l["id"] for l in sources}
                        check(any(t["dropping_lane_id"] in src_ids and t["continuing_lane_id"] in src_ids
                                  and t["start_s"] < t["end_s"] for t in graph["merges"]),
                              "missing merge", i)

    measured = json.loads((ROOT / "records/measured" / (path.name + ".json")).read_text())
    signals = {f"signal_{i}" for i, h in enumerate(contract["signal_heads"])
               if math.dist(h["pole_pos_3d"][::2], center) <= radius}
    if any(p.get("ped_attachment") for p in props["props"]):
        from plates_review.halo_evidence import verified_signals
        signals.update(verified_signals(path))
    actual_signals = {s["id"] for s in props["props"] if s["id"].startswith("signal_")}
    check(signals == actual_signals, "signal inventory", signals - actual_signals)
    counts["signals"] = len(signals)
    bus_stops = set()
    for stop in measured["gtfs"]:
        if stop["d_m"] > radius:
            continue
        modes = {kind for _, kind in stop["routes"]}
        if modes & {"3", "5", "11"} or ("0" in modes and any(
                r["level"] == 0 and near(r["points"], stop["point"], 20.0)
                for r in measured["rails"])):
            bus_stops.add("gtfs-" + stop["id"])
    from source_check import transit_inventory
    # One timetable record must appear exactly once, whether it has its
    # own pole or shares an individually matched municipal flag.
    mounts = [p for p in props["props"] if p.get("plates")]
    flags, attached, problems = transit_inventory(mounts, measured, collections.Counter(bus_stops))
    check(not problems and flags == collections.Counter(bus_stops), "transit stops", problems)
    counts["transit_stops"] = sum(flags.values())
    counts["transit_on_surveyed_flag"] = attached
    walk = load("walk_telemetry")
    check(walk["frame_count"] == walk["hit_frames"] and walk["gap_frames"] == 0
          and walk["fall_frames"] == 0, "walk gaps")
    counts["walk_hits"] = walk["hit_frames"]
    # Compare against the actual frozen input, and independently compare the
    # untouched inventory to the original municipal extract below.
    import hashlib
    filename = path.name + ".json"
    expected = load("record_hashes")[filename]
    inputs = [candidate for candidate in (ROOT / "records").glob("*/" + filename)
              if hashlib.sha256(candidate.read_bytes()).hexdigest() == expected]
    if not inputs:
        raise ValueError(f"missing recorded sign source {filename} {expected}")
    paired = json.loads(inputs[0].read_bytes())
    check(paired["survey_signs"] == measured["survey_signs"], "survey inventory changed")
    check(not paired["unplaced"], "unplaced signs", paired["unplaced"])
    expected_posts = {post["id"]: post["plates"] for post in paired["posts"]}
    # Curb arrows come from each inventory row, independently of a shared
    # regulation's text. Compare the exported panel including that direction.
    arrow_by_id = {row["asset_id"]:row["arrow_dir"].strip()
                   for row in measured["survey_signs"] if (row.get("arrow_dir") or "").strip()}
    for mounted in expected_posts.values():
        for panel in mounted:
            if panel["record"]=="SFMTA" and panel["id"] in arrow_by_id:
                panel["arrow_dir"]=arrow_by_id[panel["id"]]
    actual_posts = [post for post in props["props"] if post.get("plates")]
    check(collections.Counter(post["id"] for post in actual_posts)
          == collections.Counter(post["id"] for post in paired["posts"]), "physical supports")
    supports = {p["id"]: p for p in props["props"] if p["kind"] == "signal_mast_arm"}
    for post in actual_posts:
        arm = post.get("mast_attachment")
        if arm:
            # Reconstruct the mounted position from the carrier. A roadside
            # default height is superseded only on a surveyed overhead plate.
            original = expected_posts[post["id"]]
            assert len(original) == 1 and original[0]["support"] == "OVERHEAD MAST ARM"
            carrier = supports[arm["signal_id"]]
            heads = [s for s in supports.values() if s["pos_xyz"] == carrier["pos_xyz"]]
            beam = max(h["head_xyz"][2]+(.792 if h["subtype"]=="ProtectedArrow4" else .617)
                       for h in heads)+.18
            base = carrier["pos_xyz"]
            check(post["pos_xyz"] == base and abs(arm["beam_xyz"][2]-beam)<1e-6,
                  "detached carrier",post["id"])
            expected_posts[post["id"]] = [dict(original[0],center_m=beam-base[2],
                support_offset_m=math.dist(post["placed_xz"],original[0]["point"]))]
        check(matches_record(post["plates"], expected_posts.get(post["id"])), "physical plates", post["id"])
    signs = {s["asset_id"]: s for s in measured["survey_signs"]}
    plates = [p for support in props["props"] for p in support.get("plates", [])
              if p["record"] == "SFMTA"]
    hardware = props["other_inventory_hardware"]
    expected = collections.Counter(s["asset_id"] for s in measured["survey_signs"])
    aliases = [a for plate in plates for a in plate.get("aliases", [])]
    actual = collections.Counter(p["id"] for p in plates + aliases + hardware)
    check(actual == expected, "inventory", "missing", list(expected - actual), "extra", list(actual - expected))
    for plate in plates:
        for alias in plate.get("aliases", []):
            stop_alias = (alias["category"] == plate["category"] == "STOP" and
                          all(alias[k] == plate[k] for k in ("face", "code", "size", "center_m", "corner", "street", "support"))
                          and math.dist(alias["point"], plate["point"]) <= 2.0)
            ped_alias = False
            if plate.get("facing_method") == "pedestrian_signal":
                from plates_review.junction_halo import same_pedestrian_face
                ped_alias = same_pedestrian_face(plate, alias, signs)
            check(stop_alias or same_one_way_face(plate, alias, signs) or ped_alias,
                  "invalid alias", plate["id"], alias["id"])
    for plate in plates + aliases:
        source_sign = signs.get(plate["id"])
        if source_sign is None:
            continue
        check(plate["label"] == source_sign.get("legend", "").strip()
              and plate["code"] == source_sign.get("sign_code", "")
              and plate["category"] == source_sign["sign_category"]
              and math.dist(plate["point"], source_sign["point"]) <= 1e-4,
              "sign position or text", plate["id"])
    counts["signs"] = len(plates)
    counts["aliases"] = len(aliases)
    counts["supports"] = len(actual_posts)
    counts["hardware"] = len(hardware)
    tracks = {r["id"]: r for r in source["rail_tracks"]}
    for rail in measured["rails"]:
        if rail["d_m"] > radius:
            continue
        track = tracks[rail["id"]]
        check(track["level_id"] == rail["level"], "rail level", rail["id"])
        gauge = rail["tags"].get("gauge", "").split(";")[0]
        if gauge.isdigit():
            check(abs(track["gauge_m"] * 1000 - int(gauge)) < 1e-3, "rail gauge", rail["id"])
        counts["rail_surface" if rail["level"] == 0 else "rail_separated"] += 1
    print(path.name, dict(counts), "issues", len(errors))
    for error in errors:
        print(" ", *error)
    return counts, len(errors)


if __name__ == "__main__":
    folders = sorted((ROOT / "check" / sys.argv[1]).glob("place_*"))
    assert len(folders) == 6
    total, issues = collections.Counter(), 0
    for folder in folders:
        counts, errors = verify(folder)
        total.update(counts)
        issues += errors
    print("total", dict(total), "issues", issues)
    sys.exit(issues != 0)

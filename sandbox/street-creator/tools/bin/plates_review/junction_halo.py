"""Independently validate survey-bound signs at an exterior signalized junction."""
from collections import Counter
import json
import math
from pathlib import Path
import re

import numpy as np

HEAD_TOP = .261
MOUNT_GAP = .05
FACE_OFFSET = .09115
METHOD = "arrow_legal_direction_conflicts_recorded_approach"
CARDINAL = {"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}


def local(point, origin):
    return np.array([point[0] - origin[0], origin[2] - point[-1]])


def direction(head):
    yaw = head["face_yaw_rad"]
    return np.array([math.sin(yaw), -math.cos(yaw)])


def check_approach(row, post, survey, network, graph, ways, origin):
    """Require both legs, an eastbound-only street and the actual receiving lanes."""
    plate, = post["plates"]
    way_id = row["way_id"]
    joint = next(j for j in network["clusters"] if j["id"] == row["junction_id"])
    assert joint["level_id"] == 0 and joint["signalized"]
    center = local(joint["center"], origin)
    assert np.allclose(center, row["station_xy"], atol=1e-8, rtol=0)
    assert math.dist(center, local(survey["point"], origin)) < 3.
    assert math.dist(center, local(post["point"], origin)) < 18.
    assert ways[way_id]["oneway"] == "yes"
    legs = [(leg, network["corridors"][leg["corridor_idx"]]) for leg in joint["legs"]]
    crossing = [(leg, road) for leg, road in legs if way_id in road["source_way_ids"]]
    assert len(crossing) == 2 and {leg["at_start"] for leg, _ in crossing} == {True, False}
    assert all(road["oneway"] == "Forward" and road["name"] == ways[way_id]["name"]
               for _, road in crossing)
    assert all(road["name"].upper().split()[0] in survey["intersection"] for _, road in legs)
    outgoing = next(road for leg, road in crossing if leg["at_start"])
    axis = local(outgoing["points"][1], origin) - center
    axis /= np.linalg.norm(axis)
    road_ids = {road["id"] for _, road in crossing}
    crossing_lanes = [lane for lane in graph["lanes"] if lane["corridor_id"] in road_ids
                      and lane["kind"] == "Travel"]
    assert {lane["corridor_id"] for lane in crossing_lanes} == road_ids
    for lane in crossing_lanes:
        assert lane["way_id"] == way_id and lane["direction"] == 1
        line = lane["centerline_3d"]
        assert (local(line[-1], origin) - local(line[0], origin)) @ axis > 0
    assert plate["facing_method"] == METHOD and plate["code"].startswith("R6-1.")
    assert plate["category"] in ("ONE WAY(LA)", "ONE WAY(RA)")
    assert plate["label"] == "ONE WAY " + plate["category"][-4:]
    face = np.array(plate["face"])
    arrow = np.array([-face[1], face[0]]) * (1 if plate["label"].endswith("(RA)") else -1)
    assert arrow @ axis > .99
    recorded = CARDINAL[survey["corner_side_facing"].split(", ")[1][0]]
    assert face @ recorded > .95
    chosen = [lane for lane in graph["lanes"] if lane["id"] in row["approach_lane_ids"]]
    assert chosen and Counter(lane["id"] for lane in chosen) == Counter(row["approach_lane_ids"])
    exits = {lane["id"] for lane in crossing_lanes if lane["corridor_id"] == outgoing["id"]}
    assert any(arc["legal"] and arc["junction_id"] == joint["id"]
               and arc["from_lane_id"] in row["approach_lane_ids"] and arc["to_lane_id"] in exits
               for arc in graph["turn_arcs"])
    for lane in chosen:
        assert lane["kind"] == "Travel" and lane["level_id"] == 0
        assert lane["approach_control"]["Signal"]["junction_id"] == joint["id"]
        assert ways[lane["way_id"]]["name"].upper().split()[0] == survey["streetname"].split()[0]
        line = lane["centerline_3d"]
        toward = local(line[-1], origin) - local(line[-2], origin)
        assert toward @ face / np.linalg.norm(toward) < -.99
    return center


def check_plate(post, survey, center, origin):
    plate, = post["plates"]
    assert post["anchor"] == survey["point"] == plate["point"]
    assert plate["record"] == "SFMTA" and survey["status_code"] == "IS"
    assert plate["support"] == survey["sign_support"] and plate["corner"] == survey["corner_side_facing"]
    assert plate["code"] == survey["sign_code"] and plate["label"] == survey["legend"]
    assert plate["category"] == survey["sign_category"] and plate["street"] == survey["streetname"]
    assert math.dist(plate["size"], [float(v) * .0254 for v in survey["sign_size"].split("X")]) < 1e-10
    assert math.isclose(math.hypot(*plate["face"]), 1., abs_tol=1e-8)
    offset = math.dist(post["point"], survey["point"])
    assert abs(offset - post["offset_m"]) < .0005 and post["offset_m"] == plate["support_offset_m"]
    corner = plate["corner"].split(",")[0].split()
    assert corner[-1] == "CORNER" and len(corner) == 3
    delta = local(post["point"], origin) - center
    assert all(delta @ CARDINAL[side[0]] > 3. for side in corner[:2])


def same_pedestrian_face(plate, alias, survey):
    """The receiver and pedestrian note identify the face despite a traffic field conflict."""
    if (plate.get("facing_method") != "pedestrian_signal" or plate["code"] != "R62(SF).0002"
            or plate["category"] != "PEDESTRIAN" or len(plate.get("aliases", [])) != 1
            or alias.get("aliases") or plate["id"] == alias["id"]):
        return False
    fields = ("asset_name", "intersection", "cnn", "from_st", "legend", "point", "shape",
              "sign_category", "sign_class", "sign_code", "sign_size", "sign_support",
              "status_code", "streetname", "orig_install_date", "loc_spec")
    first, second = survey[plate["id"]], survey[alias["id"]]
    if any(first.get(k) != second.get(k) for k in fields):
        return False
    if not re.fullmatch(r"ABOVE PED SIGNAL FOR [NESW]B PED TRAFFIC", first["loc_spec"]):
        return False
    if first["corner_side_facing"].split(",")[0] != second["corner_side_facing"].split(",")[0]:
        return False
    for p, row in ((plate, first), (alias, second)):
        if (p["corner"] != row["corner_side_facing"] or p["support"] != row["sign_support"]
                or p["point"] != row["point"] or p["code"] != row["sign_code"]):
            return False
    excluded = {"id", "aliases", "corner"}
    return {k: v for k,v in plate.items() if k not in excluded} == {
        k: v for k,v in alias.items() if k not in excluded}


def check_signals(folder, data, proof, origin, *, exported=False):
    """Prove each carrier by stable head, actual street band, endpoint and face."""
    contract = json.loads((folder / "contract.json").read_bytes())
    network = json.loads((folder / "network.json").read_bytes())
    heads = {f"signal_{i}": head for i, head in enumerate(contract["signal_heads"])}
    crossings = {c["id"]: c for c in contract["pedestrian_graph"]["crosswalks"]}
    centers = {j["id"]: local(j["center"], origin) for j in network["clusters"]}
    posts = {p["id"]: p for p in data["posts"]}
    survey = {r["asset_id"]: r for r in data["survey_signs"]}
    signals = {}
    endpoints = set()
    for row in proof.get("pedestrian_signals", []):
        sid = row["signal_id"]
        assert sid not in signals
        head = heads[sid]
        assert head["id"] == row["head_id"] and head["kind"] == "PedCountdown"
        assert head["arm_length_m"] == 0. and head["level_id"] == 0
        assert head["pole_pos_3d"][::2] == head["head_pos_3d"][::2]
        if row.get("core"):
            assert row["core"] is True and math.dist(row["point"], head["pole_pos_3d"][::2]) < 3.6
        else:
            assert row["point"] == head["pole_pos_3d"][::2]
        band = crossings[row["crosswalk_id"]]
        assert band["signalized"] and band["cluster_id"] == head["junction_id"]
        xy = local(row["point"], origin)
        ends = [local(p, origin) for p in band["center_line"]]
        end = int(math.dist(xy, ends[1]) < math.dist(xy, ends[0]))
        assert (band["id"], end) not in endpoints and math.dist(xy, ends[end]) < 3.
        endpoints.add((band["id"], end))
        assert direction(head) @ (ends[1 - end] - ends[end]) / band["length_m"] > .999
        signals[sid] = row
    approved = {}
    used = set()
    for post in posts.values():
        if "ped_attachment" not in post:
            continue
        attachment = post["ped_attachment"]
        sid = attachment["signal_id"]
        assert sid not in used and sid in signals
        used.add(sid)
        row = signals[sid]
        head = heads[sid]
        assert attachment == {k: row[k] for k in ("signal_id", "head_id", "crosswalk_id")} | {
            "face_offset_m": FACE_OFFSET}
        assert post["point"] == row["point"] and "mast_attachment" not in post
        plate, = post["plates"]
        source = survey[plate["id"]]
        check_plate(post, source, centers[head["junction_id"]], origin)
        for alias in plate.get("aliases", []):
            assert same_pedestrian_face(plate, alias, survey)
        if plate["category"] == "STREET NAME":
            assert row.get("core") and plate["support"] == "SIGNAL POLE"
            assert source["loc_spec"] == "ABOVE PED LIGHT" and plate["code"].startswith("D3-1.")
            assert plate["label"] in [name.strip() for name in source["intersection"].split(chr(92))]
            assert not plate.get("aliases") and plate["size"] == [.9144, .2032]
            road = network["corridors"][crossings[row["crosswalk_id"]]["corridor_idx"]]
            assert road["name"].upper().split()[0] == plate["label"].split()[0]
        else:
            assert plate["category"] == "PEDESTRIAN" and plate["support"] in ("LIGHT POLE", "SIGNAL POLE")
            note = re.fullmatch(r"ABOVE PED SIGNAL FOR ([NESW])B PED TRAFFIC", source["loc_spec"])
            assert note and direction(head) @ CARDINAL[note[1]] < -.95
        assert plate["facing_method"] == "pedestrian_signal"
        assert math.dist(local(source["point"], origin), centers[head["junction_id"]]) < 3.
        assert math.dist(plate["face"], direction(head)) < 1e-8
        z = head["head_pos_3d"][1] - head["pole_pos_3d"][1]
        bottom = plate["center_m"] - plate["size"][1] / 2
        assert abs(bottom - z - HEAD_TOP - MOUNT_GAP) < 1e-8
        assert bottom + plate["size"][1] < post["height_m"]
        approved[post["id"]] = dict(row, post_id=post["id"], plate_ids=[plate["id"]])
    assert all(sid in used for sid, row in signals.items() if row.get("core"))
    for row in proof.get("junction_signs", []):
        post = posts[row["post_id"]]
        plate, = post["plates"]
        assert post["id"] not in approved and post["point"] == row["point"]
        assert row["plate_ids"] == [plate["id"]]
        source = survey[plate["id"]]
        center = check_approach(row, post, source, network, contract["traffic_graph"], data["ways"], origin)
        check_plate(post, source, center, origin)
        approved[post["id"]] = row
    if exported:
        props = json.loads((folder / "props.json").read_bytes())["props"]
        physical = {p["id"]: p for p in props}
        assert len(physical) == len(props)
        for sid, row in signals.items():
            prop = physical[sid]
            head = heads[sid]
            assert prop["kind"] == "signal_pole" and prop["subtype"] == "PedCountdown"
            assert prop["crosswalk_id"] == row["crosswalk_id"]
            assert abs(prop["yaw_rad"] + head["face_yaw_rad"]) < 1e-8
            assert math.dist(prop["pos_xyz"][:2], local(row["point"], origin)) < 1e-8
            assert math.dist(prop["head_xyz"][:2], prop["pos_xyz"][:2]) < 1e-8
            assert abs(prop["head_xyz"][2] - prop["pos_xyz"][2] -
                       (head["head_pos_3d"][1] - head["pole_pos_3d"][1])) < 1e-8
        for post in posts.values():
            if "ped_attachment" not in post:
                continue
            prop = physical[post["id"]]
            pole = physical[post["ped_attachment"]["signal_id"]]
            assert prop["ped_attachment"] == post["ped_attachment"]
            assert prop["placed_xz"] == post["point"] and prop["pos_xyz"] == pole["pos_xyz"]
            assert prop["plates"] == post["plates"] and prop["height_m"] == pole["height_m"]
    return approved

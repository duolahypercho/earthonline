"""Forward-only hatchback sweeps with stop and signal checks on the original arcs."""
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
import shapely as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swept_vehicle import Street, cross, footprints, length, normal, read, root, unit
from route_crosscheck_reversal_limits import exact_support, limit_line
from route_crosscheck_replay import fits, replay, sha, spec

STEP = .01
SPEED = .6
HATCH = spec()["Hatchback"]
W = HATCH["body"][1] / 2
NOSE = HATCH["body"][0] / 2 - HATCH["wheels"][2]
TAIL = HATCH["body"][0] - NOSE
BODY = np.array([[NOSE, W], [NOSE, -W], [-TAIL, -W], [-TAIL, W]])


def glb_envelopes(asset_root):
    """Project the shipped shell and both mirror assemblies onto the road plane."""
    manifest = read(root / "native/eo-agents/data", "fleet-v4")
    lod = manifest["vehicles"]["compactHatch"]["lods"][0]
    path = asset_root / "public" / lod["url"].lstrip("/")
    data = path.read_bytes()
    assert sha(path) == lod["sha256"] and len(data) == lod["bytes"]
    size = struct.unpack_from("<I", data, 12)[0]
    glb = json.loads(data[20:20+size])
    bounds = {}

    def visit(index, parent):
        node = glb["nodes"][index]
        assert not any(s in node for s in ("rotation", "matrix", "scale"))
        offset = parent + np.asarray(node.get("translation", [0., 0., 0.]))
        name = node["name"]
        if "mesh" in node:
            for primitive in glb["meshes"][node["mesh"]]["primitives"]:
                accessor = glb["accessors"][primitive["attributes"]["POSITION"]]
                bounds.setdefault(name, []).extend([offset + accessor["min"], offset + accessor["max"]])
        if name in ("Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"):
            _, front, rear, tf, tr = HATCH["wheels"]
            axle, track = (front, tf) if name.startswith("Wheel_F") else (rear, tr)
            assert abs(offset[2] - axle) < 1e-6 and abs(abs(offset[0]) - track / 2) < 1e-6
            assert abs(offset[1] - HATCH["wheels"][0]) < 1e-6
        for child in node.get("children", []):
            visit(child, offset)

    for index in glb["scenes"][glb["scene"]]["nodes"]:
        visit(index, np.zeros(3))
    rear = HATCH["wheels"][2]
    shapes = {}
    for part, prefix in [("shell", ""), ("left_mirror", "Mirror_L_"), ("right_mirror", "Mirror_R_")]:
        points = np.array([v for name, pts in bounds.items() if
                           (name.startswith(prefix) if prefix else not name.startswith("Mirror_")) for v in pts])
        lo, hi = np.min(points, axis=0), np.max(points, axis=0)
        shapes[part] = np.array([[hi[2]-rear, hi[0]], [hi[2]-rear, lo[0]],
                                 [lo[2]-rear, lo[0]], [lo[2]-rear, hi[0]]])
    widths = [float(np.ptp(np.asarray(bounds["Wheel_" + k + "_Tyre"])[:, 0])) for k in ("FL", "FR", "RL", "RR")]
    return shapes, widths, lod


def hull(rect):
    return sp.union_all(sp.convex_hull(sp.multipoints(np.concatenate([rect[:-1], rect[1:]], axis=1))))


def visual_proof(x, road, poses, headings, shapes, error):
    result = {}
    for part, shape in shapes.items():
        area = hull(footprints(poses, headings, shape))
        assert x.allowed.covers(area)
        gap = float(area.distance(x.allowed.boundary))
        assert gap > error
        raw = road.covers(area)
        if part == "shell":
            assert raw
        minimum = float(area.distance(road.boundary)) if raw else None
        if raw:
            assert minimum > error
        else:
            # Only an airborne mirror may project across sub-mm open seams.
            # Verify each aperture's maximum span across its narrow dimension.
            for patch in sp.get_parts(area.difference(road)):
                frame = np.asarray(patch.minimum_rotated_rectangle.exterior.coords)
                assert np.min(length(np.diff(frame, axis=0))) < .00055
        result[part] = dict(envelope_xy_m=shape.tolist(), clearance_m=gap, raw_clearance_m=minimum,
                            raw_open_area_m2=float(area.difference(road).area))
    return result


def steering_limits():
    source = root / "native/eo-player/src/vehicle.rs"
    text = source.read_text()

    def scalar(name):
        return float(re.search(r"const " + name + r": f64 = ([0-9.]+)", text)[1])

    scale = (HATCH["wheelbase_m"] / scalar("STEER_RACK_REFERENCE_WHEELBASE_M")) ** scalar("STEER_RACK_WHEELBASE_EXPONENT")
    rise = scalar("ROAD_STEER_RISE_SECONDS") * scale
    release = scalar("ROAD_STEER_RELEASE_SECONDS") * scale
    return dict(source=str(source.relative_to(root)), source_sha256=sha(source), rise_s=rise,
                release_s=release, max_rate_rad_s=HATCH["max_steer_rad"] / max(rise, release),
                wheelbase_scale=scale, conservative_ramp_s=scalar("STEER_RISE_SECONDS"))


def straight(p, h, span):
    s = np.linspace(0., span, math.ceil(span / STEP) + 1)
    return p + s[:, None] * h, np.repeat(h[None, :], len(s), axis=0)


def bend(p, h, angle, radius, ramp):
    # Linear curvature ramps meet a circular middle at constant steering.
    flat = radius * abs(angle) - ramp
    assert flat > 0
    total = flat + 2 * ramp
    s = np.concatenate([np.linspace(a, b, math.ceil((b - a) / STEP) + 1)[:-1]
                        for a, b in ((0., ramp), (ramp, total - ramp), (total - ramp, total))] + [[total]])

    def heading(t):
        end = np.maximum(t - (total - ramp), 0.)
        phase = (np.minimum(t, ramp)**2 / (2 * ramp) + np.clip(t - ramp, 0., flat)
                 + end - end**2 / (2 * ramp)) * np.sign(angle) / radius
        return np.cos(phase)[:, None] * h + np.sin(phase)[:, None] * normal(h)

    mid = heading((s[1:] + s[:-1]) / 2)
    q = np.vstack([p, p + np.cumsum(mid * np.diff(s)[:, None], axis=0)])
    # Composite midpoint bound for the integral of the unit heading.
    err = total * STEP**2 * (1 / radius**2 + 1 / (radius * ramp)) / 24
    return q, heading(s), err


def trajectory(x, arc, site):
    a, b, u, v = x.motion(arc)
    theta = math.atan2(cross(u, v), u @ v) % (2 * math.pi)
    pieces, errors = [], []
    radius, ramp = 3.75, .35
    if site == 3 and arc["id"] == 7382737663179234845:
        # The inside halves of both mouths avoid the narrow raw mesh seams.
        start = a - 7.20 * u + 1.15 * normal(u)
        ramp = .22
        pieces.append(straight(start, u, 9.4))
        angles = [-.52, theta + .52 + .47, -.47, -.14, .14]
        for angle in angles:
            p, h, err = bend(pieces[-1][0][-1], pieces[-1][1][-1], angle, radius, ramp)
            pieces.append((p, h))
            errors.append(err)
        runout = (b - p[-1]) @ v
        assert runout > 0
        pieces.append(straight(p[-1], h[-1], runout))
    elif site == 3:
        radius = 3.9
        angles = [theta]
        p, h, err = bend(a, u, theta, radius, ramp)
        pieces.append((p, h))
        errors.append(err)
        pieces.append(straight(p[-1], h[-1], (b - p[-1]) @ v))
    else:
        # Solve backwards from the actual outgoing lane, upstream of its signal.
        angles = [theta]
        radius = 3.72
        q, h, err = bend(np.zeros(2), u, theta, radius, ramp)
        errors.append(err)
        end = b - .40 * normal(v)
        start_turn = end - q[-1]
        line, _ = limit_line(x, arc["from_lane_id"])
        lead = (start_turn - line) @ u + NOSE + .10
        assert lead > 0
        pieces.append(straight(start_turn - lead * u, u, lead))
        pieces.append((q + start_turn, h))
    poses, headings = (np.vstack([piece[i][int(j > 0):] for j, piece in enumerate(pieces)])
                        for i in range(2))
    assert np.linalg.norm(headings[0] - u) < 1e-9 and np.linalg.norm(headings[-1] - v) < 1e-9
    assert abs((poses[-1] - b) @ v) < 1e-9
    # The maximum acceleration of a rotating corner bounds deviations from
    # endpoint chords, including the change in steering along each ramp.
    extent = np.max(length(BODY)) + .10
    err = sum(errors) + STEP**2 / 8 * (1 / radius + extent * (1 / radius**2 + 1 / (radius * ramp)))
    return poses, headings, dict(angles_rad=angles, radius_m=radius, ramp_m=ramp,
                                  entry_straight_m=float(length(pieces[0][0][-1] - poses[0])),
                                  error_bound_m=err, speed_mps=SPEED,
                                  lock_ramp_seconds=ramp / SPEED)


def controls(x, arc, contract, rect, area, error):
    result = []
    for role, idx in (("from_lane_id", 0), ("to_lane_id", -1)):
        lane = arc[role]
        ctl = x.lanes[lane]["approach_control"]
        if ctl == "Uncontrolled":
            assert idx == 0
            result.append(dict(lane=lane, control=ctl, release="yield to conflicting traffic"))
            continue
        line, direction = limit_line(x, lane)
        margin = float(np.min((line - rect[idx]) @ direction))
        assert margin > error
        record = dict(lane=lane, control=ctl, modeled_line_margin_m=margin)
        if "Stop" in ctl:
            signs = [s for s in contract["signs"] if lane in s["lane_ids"] and s["kind"] == "Stop"]
            assert len(signs) == 1
            if idx == 0:
                assert signs[0]["junction_id"] == arc["junction_id"]
            record.update(stop_sign=signs[0]["id"], required_speed_mps=0., release="after stop and yielding")
        if idx == -1:
            # A downstream line controls its own approach, not the parallel
            # upstream lane. Clip the swept hull to that finite approach strip.
            half = x.lanes[lane]["width_m"] / 2 + error
            span = float(np.max(length(rect - line))) + 1.
            strip = sp.Polygon([line + s * direction + t * normal(direction)
                                for s, t in [(-span, -half), (span, -half), (span, half), (-span, half)]])
            q = sp.get_coordinates(area.intersection(strip))
            if not len(q):
                q = sp.get_coordinates(area)
            margin_all = float(np.min((line - q) @ direction))
            assert margin_all > error
            record["whole_sweep_line_margin_m"] = margin_all
            if "Signal" in ctl:
                jid = ctl["Signal"]["junction_id"]
                through = next(a for a in x.arc if a["from_lane_id"] == lane and a["movement"] == "Through"
                               and a["legal"] and a["junction_id"] == jid)
                plan = next(s for s in contract["signal_plans"] if s["junction_id"] == jid)
                phase = next(p for p in plan["phases"] if through["id"] in p["vehicle_movements"])
                heads = [s["id"] for s in contract["signal_heads"] if lane in s["lane_ids"]
                         and s["junction_id"] == jid and phase["id"] in s["phase_ids"]]
                assert heads and phase["green_s"] > 0
                record.update(through_arc=through["id"], signal_heads=heads, green_phase=phase["id"],
                              green_s=phase["green_s"], required_speed_mps=0.,
                              release="hold before line until through green")
        bars = []
        for mark in contract["markings"]:
            if mark["kind"] != "StopBar":
                continue
            pts = (np.asarray(mark["points"]) - x.origin[[0, 2]]) * [1, -1]
            local = pts - line
            across = local @ normal(direction)
            if np.min(across) > W or np.max(across) < -W or np.min(length(local)) > 8:
                continue
            if abs(unit(pts[-1] - pts[0]) @ direction) > .2:
                continue
            # Use the closest projection of the entire painted bar, including
            # half its stroke, not just the center point of its first segment.
            fore = local @ direction
            edge = float(np.min(fore) - mark["width_m"] / 2)
            assert margin + edge > error
            bar = sp.LineString(pts).buffer(mark["width_m"] / 2, cap_style="flat", join_style="mitre")
            painted_gap = float(sp.Polygon(rect[idx]).distance(bar))
            assert painted_gap > error
            bars.append(dict(id=mark["id"], centerline_relative_m=[float(min(fore)), float(max(fore))],
                             upstream_edge_margin_m=margin + edge, painted_gap_m=painted_gap))
        painted = arc["id"] == 7382737663179234845 or "Signal" in ctl
        assert len(bars) == int(painted)
        record["painted_bars"] = bars
        result.append(record)
    return result


def verify(x, site, arc_id, label, shapes, tyre_widths, limits):
    arc = next(t for t in x.arc if t["id"] == arc_id)
    assert arc["legal"] and arc["movement"] == "UTurn" and fits(arc["envelope"], HATCH)
    incoming, outgoing = (x.lanes[arc[k]] for k in ("from_lane_id", "to_lane_id"))
    network = read(x.folder, "network")
    corridors = {c["id"]: c for c in network["corridors"]}
    a, b = [corridors[lane["corridor_id"]] for lane in (incoming, outgoing)]
    assert a["name"] == b["name"] and a["oneway"] == b["oneway"] == "Forward"
    assert incoming["role"] == "AllMovements" and not (a["roundabout"] or b["roundabout"])
    joint = next(j for j in network["clusters"] if j["id"] == arc["junction_id"])
    source = read(x.folder, "source")
    assert not any(r["from_way"] == incoming["way_id"] and math.dist(r["pos"], joint["center"]) <= 28.
                   for r in source["turn_restrictions"])
    ledger = read(root / "records" / label, x.folder.name)
    assert not any(math.dist(r["point"], joint["center"]) < 35. and
                   ("U TURN" in r["legend"] or r["sign_code"].startswith(("R3-4.", "R3-18.")))
                   for r in ledger["survey_signs"])
    poses, headings, params = trajectory(x, arc, site)
    rect = footprints(poses, headings, BODY)
    error = params["error_bound_m"]
    area = hull(rect)
    shell = footprints(poses, headings, shapes["shell"])
    shell_area = hull(shell)
    proof = controls(x, arc, read(x.folder, "contract"), shell, shell_area, error)
    road = exact_support(x, arc)
    assert road.covers(area)
    exact = float(area.distance(road.boundary))
    assert exact > error
    visual = visual_proof(x, road, poses, headings, shapes, error)
    record = dict(axle_xy=poses.tolist(), heading_xy=headings.tolist(),
                  minimum_clearance_m=float(area.distance(x.allowed.boundary)))
    check = replay(x, arc, HATCH, record)
    assert check["clearance_m"] > error
    _, front, rear, tf, tr = HATCH["wheels"]
    wheels = np.array([[front - rear, tf / 2], [front - rear, -tf / 2], [0., tr / 2], [0., -tr / 2]])
    tracks = footprints(poses, headings, wheels).transpose(1, 0, 2)
    tyre_margin = [float(sp.LineString(track).distance(road.boundary)) - max(HATCH["front_tire_width_m"], width) / 2 - error
                   for track, width in zip(tracks, tyre_widths)]
    assert min(tyre_margin) > 0
    margins = [float(lane["width_m"] / 2 - np.max(abs((shell[i] - pos) @ normal(h))))
               for lane, i, pos, h in zip((incoming, outgoing), (0, -1), x.motion(arc)[:2], x.motion(arc)[2:])]
    assert min(margins) > error
    a0, b0, u0, v0 = x.motion(arc)
    for i, lane, pos, axis in [(0, incoming, a0, u0), (-1, outgoing, b0, v0)]:
        span = max(np.max(abs((footprints(poses[i], headings[i], shape) - pos) @ normal(axis)))
                   for shape in shapes.values())
        assert span + error < lane["width_m"] / 2
        proof[0 if i == 0 else 1]["visual_lane_edge_m"] = float(lane["width_m"] / 2 - span)
    step = length(np.diff(poses, axis=0))
    change = np.arctan2(cross(headings[:-1], headings[1:]), np.sum(headings[:-1] * headings[1:], axis=1))
    steer = np.arctan(HATCH["wheelbase_m"] * change / step)
    rate = float(np.max(abs(np.diff(steer)) * SPEED / ((step[1:] + step[:-1]) / 2)))
    assert rate < limits["max_rate_rad_s"] and params["lock_ramp_seconds"] > limits["conservative_ramp_s"]
    print(site, a["name"], arc_id, "raw", exact, "controls", [p.get("modeled_line_margin_m") for p in proof],
          "lane edges", margins, "rate", rate, flush=True)
    hashes = {s: sha(x.folder / s) for s in ("street.glb", "horizon.glb", "contract.json", "props.json",
                                              "network.json", "source.json")}
    return dict(site=site, arc=arc_id, street=a["name"], model="Hatchback", source_permission=True,
                from_lane_id=incoming["id"], to_lane_id=outgoing["id"], junction_id=arc["junction_id"],
                controls=proof, hashes=hashes, steering=params, peak_steering_rate_rad_s=rate,
                visual_envelopes=visual,
                exact_surface_m=exact, certified_clearance_m=exact-error, tyre_margin_m=tyre_margin,
                endpoint_lane_edge_m=margins, **check, **record)


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "sixWalks"
    source = Path(sys.argv[2]) if len(sys.argv) > 2 else root
    shapes, widths, lod = glb_envelopes(source)
    limits = steering_limits()
    cases = [(3, 7382737663179234845), (3, 12190034146412972811), (5, 515467836222444906)]
    streets = {site: Street(label, site) for site in (3, 5)}
    results = [verify(streets[site], site, arc, label, shapes, widths, limits) for site, arc in cases]
    goal = root / "logs" / "path_audit" / (label + "_stopped_hatch.json")
    goal.write_text(json.dumps(dict(label=label, profile=HATCH, asset=lod, tyre_widths_m=widths, rack=limits, results=results), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

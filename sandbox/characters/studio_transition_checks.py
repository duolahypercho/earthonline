# SPDX-License-Identifier: Apache-2.0
"""Check saved, level 60 Hz studio transitions without a renderer."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


STAGES = (("start", 45), ("walk", 120), ("decelerate", 180), ("stop", 240),
          ("standing_turn", 300), ("settle", 360), ("restart", 405),
          ("resumed_walk", 450), ("curve", 510), ("exit", 540))
LODS = ("lod0", "lod1")
# npc_live_motion::audit_pose_frames, inclusive. These telemetry gates are
# separate from the stricter fitted mesh checks in check_drawn_tread.
LIMITS = dict(max_foot_slide_cm=1.5, max_ground_err_cm=1.5, max_bone_drift_mm=1.,
              max_joint_vel_deg_s=900., hyper_ext_count=0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vector(values, n):
    return len(values) == n and all(math.isfinite(x) for x in values)


def f32(value):
    # Native float32s may be serialized as short decimal strings. Recover
    # their exact values before subtracting two nearby world coordinates.
    return struct.unpack("<f", struct.pack("<f", value))[0]


def rotations(rows, parents):
    """Get parent-relative rotation matrices from the first 55 skin transforms."""
    bases = [list(zip(*(row[:3] for row in rows[i:i+3]))) for i in range(0, 165, 3)]
    identity = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    for j, parent in enumerate(parents):
        columns = identity if parent is None else bases[parent]
        yield [a*x + b*y + c*z for a, b, c in columns for x, y, z in bases[j]]


def pose(frame, previous, names, parents):
    tick = frame["tick"]
    rows = frame["skin_rows"]
    require(len(rows) == 384 and all(vector(r, 4) for r in rows), f"Invalid palette at {tick}")
    packed = b"".join(struct.pack("<4f", *r) for r in rows)
    require(hashlib.sha256(packed).hexdigest() == frame["pose_rows_sha256"],
            f"Palette hash mismatch at {tick}")
    points = frame["joint_world_m"]
    require(len(points) == 55 and all(vector(p, 3) for p in points)
            and vector(frame["pos_scale"], 4) and frame["pos_scale"][3] > 0
            and vector(frame["rot_xyzw"], 4) and math.isfinite(frame["speed_m_s"])
            and math.isfinite(frame["heading_deg"]), f"Invalid world coordinates at {tick}")
    peaks = {}
    for key in ("joint_speed_m_s", "joint_deg_s"):
        speeds = frame[key]
        require(vector(speeds, 55) and min(speeds) >= 0, f"Invalid {key} at {tick}")
        index = max(range(55), key=speeds.__getitem__)
        peaks[key] = dict(value=speeds[index], joint=names[index], tick=tick)
    points = [tuple(map(f32, p)) for p in points]
    local = list(rotations(rows, parents))
    if previous:
        velocities = []
        for i, (a, b) in enumerate(zip(previous[0], points)):
            require(math.isclose(math.dist(a, b) * 60, frame["joint_speed_m_s"][i],
                                 rel_tol=1e-5, abs_tol=1e-5),
                    f"World velocity mismatch at {tick}, {names[i]}")
            # ||R1 - R0||_F = sqrt(8) * sin(theta / 2). This does not use
            # Rust's quaternion conversion or its reported angular velocities.
            sine = math.dist(previous[1][i], local[i]) / math.sqrt(8)
            velocities.append(math.degrees(2 * math.asin(min(1, sine))) * 60)
        i = max(range(55), key=velocities.__getitem__)
        peaks["matrix_deg_s"] = dict(value=velocities[i], joint=names[i], tick=tick)
    # Tick zero's predecessor is in the warmup, outside the saved recording.
    return peaks, (points, local)


def telemetry(frame, anchors):
    """Recreate the native anchor slide, preserving stance over segment changes."""
    tel = frame["telemetry"]
    slide = tel["planted_foot_slide_cm"]
    for side in ("l", "r"):
        if tel[side + "_contact"]:
            x, _, z = map(f32, tel[side + "_foot_world"])
            require(math.isfinite(x) and math.isfinite(z), f"Invalid {side} anchor")
            start = anchors.setdefault(side, (x, z))
            slide = max(slide, math.dist(start, (x, z)) * 100)
        else:
            anchors.pop(side, None)
    metrics = {k: tel[k] for k in LIMITS if k not in ("max_foot_slide_cm", "max_ground_err_cm")}
    metrics.update(max_foot_slide_cm=slide, max_ground_err_cm=tel["ground_err_cm"])
    require(all(math.isfinite(v) and v >= 0 for v in metrics.values()),
            f"Invalid native telemetry at {frame['tick']}")
    return metrics


def tread(frame, lod, plants, stopped):
    """Follow each contacting vertex, already in world space, until it lifts."""
    tick = frame["tick"]
    shoe = frame["tread"][lod]
    lows, touching = shoe["low_m"], shoe["touching"]
    require(vector(lows, 2) and len(touching) == 2 and shoe["vertices_checked"] > 0,
            f"Invalid {lod} tread at {tick}")
    current, pairs, worst = {}, [0, 0], None
    for side, points in enumerate(touching):
        require(bool(points) == (lows[side] <= 1e-5), f"Inconsistent {lod} contact at {tick}")
        for vertex, p in points:
            require(vector(p, 3) and lows[side] <= p[1] <= 1e-5 and vertex not in current,
                    f"Invalid {lod} vertex {vertex} at {tick}")
            current[vertex] = plants.get(vertex, (tick, p))
            if vertex in plants:
                pairs[side] += 1
                start, first = plants[vertex]
                drift = math.dist(first, p) * 1000
                if worst is None or drift > worst["mm"]:
                    worst = dict(mm=drift, tick=tick, start=start, vertex=vertex,
                                 foot=("left", "right")[side],
                                 horizontal_mm=1000 * math.hypot(first[0]-p[0], first[2]-p[2]))
        if points:
            require(min(p[1] for _, p in points) == lows[side], f"Wrong {lod} low at {tick}")
    require(len(current) <= shoe["vertices_checked"], f"Invalid {lod} count at {tick}")
    plants.clear()
    plants.update(current)
    return dict(tick=tick, pairs=pairs, worst=worst, low=lows, double=all(touching),
                missing=not any(touching), waiting=stopped > 40 and max(lows) >= 1e-4)


def summarize_tread(samples, whole):
    worst = max((s["worst"] for s in samples if s["worst"]),
                key=lambda w: w["mm"], default=None)
    support = max(samples, key=lambda s: abs(min(s["low"])))
    error = abs(min(support["low"]))
    waiting = [s["tick"] for s in samples if s["waiting"]]
    pairs = [sum(s["pairs"][i] for s in samples) for i in (0, 1)]
    lift = [max(s["low"][i] for s in samples) * 1000 for i in (0, 1)]
    # The bilateral lift and continued-vertex counts cover the whole run.
    # A single stationary stage need not lift either foot.
    passed = (not worst or worst["mm"] < 1) and error < 1e-4 and not waiting
    if whole:
        passed = passed and min(pairs) > 15 and min(lift) > 10
    return dict(passed=passed, vertex_pairs_lr=pairs, max_lift_mm_lr=lift,
                worst_plant=worst, max_support_error_mm=error * 1000, support_tick=support["tick"],
                support_low_mm_lr=[v * 1000 for v in support["low"]],
                max_support_gap_mm=max(0, max(min(s["low"]) for s in samples)) * 1000,
                max_penetration_mm=max(0, -min(min(s["low"]) for s in samples)) * 1000,
                double_support_ticks=[s["tick"] for s in samples if s["double"]],
                no_contact_ticks=[s["tick"] for s in samples if s["missing"]],
                unsettled_ticks=waiting)


def summarize(samples, whole=False):
    summary = {lod: summarize_tread([s[lod] for s in samples], whole) for lod in LODS}
    for key in ("joint_speed_m_s", "joint_deg_s", "matrix_deg_s"):
        summary[key] = max((s[key] for s in samples if key in s), key=lambda p: p["value"])
    metrics, violations = {}, {}
    for key, limit in LIMITS.items():
        peak = max(samples, key=lambda s: s["native"][key])
        value = peak["native"][key]
        if key == "hyper_ext_count":
            value = sum(s["native"][key] for s in samples)
        metrics[key] = value
        if value > limit:
            violations[key] = peak["tick"]
    summary.update(telemetry=metrics, violation_peak_ticks=violations,
                   passed=not violations and all(summary[lod]["passed"] for lod in LODS)
                   and max(summary[k]["value"] for k in ("joint_deg_s", "matrix_deg_s"))
                   <= LIMITS["max_joint_vel_deg_s"])
    return summary


def diagnostics(frames, names, samples):
    """Observations only. Contacts and motion continue across stage boundaries."""
    gaps = {}
    for lod in LODS:
        gaps[lod] = {}
        for i, side in enumerate(("left", "right")):
            touching = [bool(f["tread"][lod]["touching"][i]) for f in frames]
            gaps[lod][side] = [t for t in range(1, len(frames)-1)
                               if touching[t-1] and not touching[t] and touching[t+1]]

    crossings = []
    for t in range(1, len(frames)):
        before, after = frames[t-1]["speed_m_s"], frames[t]["speed_m_s"]
        if (before < 0.15) == (after < 0.15):
            continue
        # The first tick on the new side of the threshold is the crossing.
        peaks = []
        for sample in samples[max(0, t-2):t+3]:
            peak = sample["joint_deg_s"]
            peaks.append(dict(tick=peak["tick"], name=peak["joint"], value=peak["value"]))
        crossings.append(dict(tick=t, before_m_s=before, after_m_s=after, peak_joint_deg_s=peaks))

    feet = {}
    for i, name in enumerate(names):
        if name in ("LeftFoot", "RightFoot"):
            a, b = (frames[t]["joint_world_m"][i] for t in (494, 495))
            delta = [1000 * (f32(y) - f32(x)) for x, y in zip(a, b)]
            feet[name] = dict(parent_relative_deg_s=frames[495]["joint_deg_s"][i],
                              world_delta_mm=delta, world_displacement_mm=math.hypot(*delta))
    return dict(one_tick_contact_gaps=gaps, crossings_0_15_m_s=crossings,
                curve=dict(from_tick=494, tick=495, feet=feet))


def analyze(data):
    frames, names = data["frames"], data["joint_names"]
    require(data["hz"] == 60 and len(frames) == STAGES[-1][1] + 1, "Expected ticks 0 to 540 at 60 Hz")
    require(len(names) == len(set(names)) == 55, "Expected 55 distinct joints")
    parents = data["joint_parents"]
    require(len(parents) == 55 and parents[0] is None and all(0 <= parents[j] < j
            for j in range(1, 55)), "Invalid joint hierarchy")
    samples, segments, anchors = [], {}, {}
    plants = {lod: {} for lod in LODS}
    # Mesh-local vertex numbers identify the same point only for a fixed draw.
    draws = {lod: {key: frames[0]["tread"][lod][key]
                   for key in ("mesh_id", "vertices_checked", "vertex_set_sha256")} for lod in LODS}
    require(draws["lod0"]["mesh_id"] != draws["lod1"]["mesh_id"], "Duplicate LOD draws")
    stopped, previous = 0, None
    for stage, end in STAGES:
        start = len(samples)
        for tick in range(start, end + 1):
            frame = frames[tick]
            require(frame["tick"] == tick and frame["segment"] == stage,
                    f"Expected {stage} at tick {tick}")
            require(math.isclose(frame["telemetry"]["dt_s"], 1/60, rel_tol=1e-5)
                    and frame["motion"]["controller"] == "player_body_loco"
                    and frame["motion"]["sample_tick"] == tick + data["performance"]["warmup_ticks"],
                    f"Unexpected controller or tick rate at {tick}")
            sample, previous = pose(frame, previous, names, parents)
            sample.update(tick=tick, native=telemetry(frame, anchors))
            # A turn in place is active motion even at zero path speed.
            still = frame["speed_m_s"] == 0 and stage != "standing_turn"
            stopped = stopped + 1 if still else 0
            for lod in LODS:
                require(all(frame["tread"][lod][k] == v for k, v in draws[lod].items()),
                        f"{lod} draw changed at tick {tick}")
                sample[lod] = tread(frame, lod, plants[lod], stopped)
            samples.append(sample)
        segments[stage] = summarize(samples[start:])
    overall = summarize(samples, whole=True)
    audit = data["audit"]
    require(audit["frame_count"] == len(frames), "Wrong native audit length")
    mismatches = [k for k in LIMITS if not math.isclose(
        audit[k], overall["telemetry"][k], rel_tol=1e-5, abs_tol=1e-6)]
    passed = (overall["passed"] and audit["passed"] is True and not mismatches
              and all(0 <= audit[k] <= v for k, v in LIMITS.items()))
    return dict(passed=passed, native_audit=audit, audit_mismatches=mismatches, draws=draws,
                identical_vertex_set=all(f["tread"]["identical_vertex_set"] for f in frames),
                identical_positions=all(f["tread"]["identical_positions"] for f in frames),
                overall=overall, segments=segments, diagnostics=diagnostics(frames, names, samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    actors = {}
    for folder in sorted(args.directory.glob("actor-*")):
        if not folder.is_dir():
            continue
        try:
            data = json.loads((folder / "transitions.json").read_bytes())
            require(data["subject"] == folder.name, "Actor directory and subject differ")
            actors[folder.name] = analyze(data)
            del data
        except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, struct.error) as e:
            actors[folder.name] = dict(passed=False, error=str(e))
    passed = bool(actors) and all(a["passed"] for a in actors.values())
    print(json.dumps(dict(passed=passed, actors=actors), allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

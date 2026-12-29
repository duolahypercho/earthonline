# SPDX-License-Identifier: Apache-2.0
"""Inspect continuous-test or studio_controller CPU traces, optionally as a pair.

Run with BASELINE [CANDIDATE] directories. Positions are the recorded world
metres including root travel. Differences use the ending tick at 60 Hz.
The published 30 mm screen uses second differences on wrap+1 through wrap+4.
Jerk is reported separately as the third difference times 60**3 in m/s³.
No frame alignment, origin recentering, pose generation or file writes.
"""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path


ORIGINS = ("local", "powell")
KNEES = ("LeftLeg", "RightLeg")
ROW = struct.Struct("<12f")


def peak(group, key, value, tick, joint=None):
    if key not in group or value > group[key]["value"]:
        group[key] = dict(value=value, tick=tick)
        if joint:
            group[key]["joint"] = joint


def difference(current, previous):
    return [(x-a, y-b, z-c) for (x, y, z), (a, b, c) in zip(current, previous)]


def contact(frame, floor, previous, report):
    tick = frame["tick"]
    low = frame["world_low"]
    gap = min(low) * 1000
    support = "".join(side for side, h in zip("LR", low) if h <= 1e-5)
    report["support"][support or "none"] += 1
    if not support:
        report["no_contact"].append(dict(tick=tick, lower_gap_mm=gap))
    peak(report, "max_floor_miss_mm", abs(gap), tick)
    report["over_0_1_mm"] += abs(gap) > 0.1
    report["max_penetration_mm"] = max(report["max_penetration_mm"], -gap)
    # Mesh indices identify a material point only within a take, across adjacent ticks.
    touching = {}
    for side, candidates in zip("LR", frame["contact_candidates"]):
        for uid, _, world in candidates:
            if world[1] - floor <= 1e-5:
                key = (side, uid)
                touching[key] = world
                if key in previous:
                    x, _, z = previous[key]
                    mm = 1000 * math.hypot(x-world[0], z-world[2])
                    report["same_vertex_adjacent_pairs"] += 1
                    peak(report, "max_adjacent_horizontal_mm", mm, tick)
    if set(support) != {side for side, _ in touching}:
        raise ValueError(f"Contact candidates disagree with outsole minima at tick {tick}")
    return touching, support


def rotations(rows, frame, previous, names, motion, wrap):
    data = rows.read(384 * 16)
    if len(data) != 6144 or hashlib.sha256(data).hexdigest() != frame["pose_sha256"]:
        raise ValueError(f"Invalid palette at tick {frame['tick']}")
    matrices = list(ROW.iter_unpack(data[:55 * ROW.size]))
    if previous:
        for joint, a, b in zip(names, matrices, previous):
            # Frobenius distance between rotations. Skip the fourth (translation) column.
            d2 = sum((a[i]-b[i])**2 for i in (0, 1, 2, 4, 5, 6, 8, 9, 10))
            angle = 2 * math.degrees(math.asin(min(1., math.sqrt(d2 / 8))))
            motion["rotation_over_20_deg"] += angle > 20
            if wrap:
                motion["max_at_wrap_degrees"] = max(motion["max_at_wrap_degrees"], angle)
            peak(motion["all_joints"], "step_degrees", angle, frame["tick"], joint)
            if joint in KNEES:
                peak(motion["knees"], "step_degrees", angle, frame["tick"], joint)
    return matrices


def trace(directory, origin, meta):
    base = dict(meta["origins"])[origin]
    names = meta["names"]
    right = names.index("RightLeg")
    wraps, phases, supports, post, focus = [], [], [], [], []
    motion = dict(wrap_ticks=wraps, all_joints={}, knees={}, LeftLeg={}, RightLeg={},
                  max_at_wrap_mm=0., step_over_100_mm=0, max_at_wrap_degrees=0., rotation_over_20_deg=0)
    tread = dict(support=dict(L=0, R=0, LR=0, none=0), no_contact=[], over_0_1_mm=0,
                 max_penetration_mm=0., same_vertex_adjacent_pairs=0)
    points, steps, second, angles, touching = [], [], [], [], {}
    with (directory / f"{origin}.jsonl").open(encoding="utf-8-sig") as stream, (
        directory / f"{origin}-rows.f32le"
    ).open("rb") as rows:
        for t, line in enumerate(stream):
            frame = json.loads(line)
            phase = frame["phase_frame"]
            world = [pair[1] for pair in frame["joint_pair"]]
            expected = (base[0], base[1], base[2] + t * 1.3 / 60)
            if (frame["tick"] != t or frame["sample"] != t + meta["warmup"] or not math.isfinite(phase)
                    or math.dist(expected, frame["command"]) > 1e-8 or len(world) != 55
                    or not all(len(p) == 3 and all(map(math.isfinite, p)) for p in world)
                    or not all(math.isfinite(v) for v in frame["world_low"])):
                raise ValueError(f"Invalid continuous fixture at {origin} tick {t}")
            wrap = t > 0 and phase < phases[-1]
            if wrap:
                wraps.append(t)
                post.append(0.)
            phases.append(phase)
            angles = rotations(rows, frame, angles, names, motion, wrap)
            touching, support = contact(frame, base[1], touching, tread)
            supports.append(support)
            v = difference(world, points)
            a = difference(v, steps)
            j = difference(a, second)
            for i, delta in enumerate(v):
                joint = names[i]
                mm = 1000 * math.hypot(*delta)
                if wrap:
                    motion["max_at_wrap_mm"] = max(motion["max_at_wrap_mm"], mm)
                motion["step_over_100_mm"] += mm > 100
                groups = [motion["all_joints"]]
                if joint in KNEES:
                    groups.extend((motion["knees"], motion[joint]))
                for group in groups:
                    peak(group, "step_mm", mm, t, joint)
                    if a:
                        peak(group, "second_difference_mm", 1000 * math.hypot(*a[i]), t, joint)
                    if j:
                        peak(group, "jerk_m_s3", 60**3 * math.hypot(*j[i]), t, joint)
            if wraps and 1 <= t - wraps[-1] <= 4:
                post[-1] = max(post[-1], 1000 * math.hypot(*a[right]))
            if 294 <= t <= 296:
                focus.append(v[right][2] * 1000)
            points, steps, second = world, v, a
        if len(phases) != 1801 or rows.read(1) or not wraps or wraps[-1] + 4 >= len(phases):
            raise ValueError(f"Incomplete or mismatched {origin} trace")
    motion["right_knee_post_wrap"] = dict(
        peak_second_difference_mm_per_wrap_first_4=post, peaks_above_30_mm=sum(p > 30 for p in post),
        max_second_difference_mm=max(post), worst_wrap_tick=wraps[post.index(max(post))],
        z_steps_mm_ticks_293_to_296=focus, wrap_count=len(wraps))
    return dict(motion=motion, world_contact=tread), phases, supports


def read(directory):
    meta = json.loads((directory / "run.json").read_bytes())
    warmup = meta["warmup"]
    if (type(warmup) is not int or not 60 <= warmup <= 660
            or ("start" in meta and (type(meta["start"]) is not int or meta["start"] + 60 != warmup))
            or (meta["hz"], meta["end_tick"]) != (60, 1800)
            or not math.isclose(meta["speed"], 1.3, abs_tol=1e-7)
            or len(meta["names"]) != 55 or not set(KNEES).issubset(meta["names"])):
        raise ValueError("Expected the continuous 55-joint, 1.30 m/s, 60 Hz fixture")
    runs, phase, support = {}, {}, {}
    for origin in ORIGINS:
        runs[origin], phase[origin], support[origin] = trace(directory, origin, meta)
    if phase["local"] != phase["powell"]:
        raise ValueError("Phase changed with origin")
    mismatch = sum(a != b for a, b in zip(support["local"], support["powell"]))
    return dict(runs=runs, support_mismatches_between_origins=mismatch), meta, phase["local"]


def compare(baseline, candidate):
    before, spec, phase = baseline
    after, trial, other_phase = candidate
    for key in ("fit", "clip", "names", "citizen", "warmup"):
        if spec[key] != trial[key]:
            raise ValueError(f"Different {key} in the two takes")
    if not math.isclose(spec["phase"], trial["phase"], abs_tol=1e-8):
        raise ValueError("Different starting phase in the two takes")
    for origin in ORIGINS:
        if math.dist(dict(spec["origins"])[origin], dict(trial["origins"])[origin]) > 1e-8:
            raise ValueError(f"Different {origin} origin")
    delta = {}
    for origin in ORIGINS:
        a, b = (take["runs"][origin] for take in (before, after))
        old, new = a["motion"], b["motion"]
        if old["wrap_ticks"] != new["wrap_ticks"]:
            raise ValueError(f"Different {origin} wrap ticks, cannot pair directly")
        key = "peak_second_difference_mm_per_wrap_first_4"
        x, y = (motion["right_knee_post_wrap"][key] for motion in (old, new))
        delta[origin] = dict(wrap_peaks_reduced=sum(i > j for i, j in zip(x, y)),
                             change_in_max_post_wrap_mm=max(y)-max(x),
                             largest_paired_delta_mm=max(j-i for i, j in zip(x, y)),
                             knee_jerk_change_m_s3=new["knees"]["jerk_m_s3"]["value"]
                             - old["knees"]["jerk_m_s3"]["value"],
                             no_contact_change=len(b["world_contact"]["no_contact"])
                             - len(a["world_contact"]["no_contact"]))
    return dict(baseline=before, candidate=after, candidate_minus_baseline=delta,
                max_phase_frame_delta=max(abs(x-y) for x, y in zip(phase, other_phase)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", nargs="?", type=Path)
    args = parser.parse_args()
    baseline = read(args.baseline)
    report = compare(baseline, read(args.candidate)) if args.candidate else baseline[0]
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

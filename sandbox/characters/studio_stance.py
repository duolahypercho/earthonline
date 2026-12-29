# SPDX-License-Identifier: Apache-2.0
"""Compare two saved five-person, 60 Hz level walks. No rendering or gate changes.

Ticks are inclusive. A transfer needs an indexed LOD1 vertex behind the incoming
ankle and one beyond the outgoing ToeBase. Single support defines the opposite
leg's swing. A knee's longest run within 1 degree of its least single-support
flexion indicates a possible plateau, not mechanical stiffness. Runs stop at
recording boundaries. Arm rates are parent-relative and labelled by end tick.
Toe changes compare world forward positions and three-tick displacements
at matching ticks, restoring straight-line travel separately for each take.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from studio_transition_checks import rotations
from studio_weight import _bend, _spans


SIDES = ("Left", "Right")
TICKS = range(61)


def read(folder):
    frames = [json.loads((folder / f"tick-{t:03}.json").read_bytes()) for t in TICKS]
    for t, f in enumerate(frames):
        shoe = f["tread_lods"]["lod1"]
        if (f["tick"] != t or f["subject"] != folder.name or f["speed_m_s"] != 1.3
                or f["heading_deg"] != 0 or not f["live_motion"]
                or [bool(p) for p in shoe["touching"]] != [y <= 1e-5 for y in shoe["low_m"]]):
            raise ValueError(f"Invalid straight walk or tread at {folder.name} tick {t}")
    return frames


def rates(local, index, swing):
    speed = {}
    for t in range(1, 61):
        sine = math.dist(local[t-1][index], local[t][index]) / math.sqrt(8)
        speed[t] = 60 * math.degrees(2 * math.asin(min(1, sine)))
    samples = [t for t in speed if t in swing and t-1 in swing]
    peak = max(speed, key=speed.get)
    result = dict(peak_deg_s=round(speed[peak], 2), peak_tick=peak)
    if samples:
        peak = max(samples, key=speed.get)
        result.update(swing_peak_deg_s=round(speed[peak], 2), swing_peak_tick=peak,
                      swing_median_deg_s=round(median(speed[t] for t in samples), 2))
    return result


def measure(frames):
    joints = frames[0]["joints"]
    parents = [j["parent"] for j in joints]
    names = [j["name"] for j in joints]
    local = [list(rotations(f["skin_rows"], parents)) for f in frames]
    xyz = [{j["name"]: j["xyz"] for j in f["joints"]} for f in frames]
    touch = [f["tread_lods"]["lod1"]["touching"] for f in frames]
    report = dict(double_support=_spans(t for t in TICKS if all(touch[t])),
                  no_support=_spans(t for t in TICKS if not any(touch[t])))
    toes = {}
    for i, side in enumerate(SIDES):
        other = SIDES[1-i]
        single = [t for t in TICKS if touch[t][i] and not touch[t][1-i]]
        transfer = [t for t in TICKS
                    if any(p[2] < xyz[t][side+"Foot"][2] for _, p in touch[t][i])
                    and any(p[2] > xyz[t][other+"ToeBase"][2] for _, p in touch[t][1-i])]
        knee = [_bend(j[side+"UpLeg"], j[side+"Leg"], j[side+"Foot"]) for j in xyz]
        swing = [knee[t] for t in TICKS if not touch[t][i]]
        z = [(j[side+"ToeBase"][2] + frames[t]["speed_m_s"] * t / 60) * 1000
             for t, j in enumerate(xyz)]
        toes[side] = z
        foot = dict(incoming_heel_opposite_toe=_spans(transfer), single_support=_spans(single),
                    swing_peak_flex_deg=round(max(swing), 2) if swing else None,
                    hand=rates(local, names.index(side+"Hand"), single),
                    elbow=rates(local, names.index(side+"ForeArm"), single),
                    peak_toe_3tick_mm=round(max(z[t]-z[t-3] for t in range(3, 61)), 3))
        if single:
            low = min(knee[t] for t in single)
            high = max(knee[t] for t in single)
            spans = _spans(t for t in single if knee[t] <= low + 1)
            run = max(spans, key=lambda p: p[1]-p[0])
            foot.update(single_flex_deg=[round(low, 2), round(high, 2)],
                        near_min_run=run, near_min_samples=run[1]-run[0]+1)
        report[side] = foot
    return report, toes


def compare(before, after, actor):
    first, second = read(before / actor), read(after / actor)
    for t, (a, b) in enumerate(zip(first, second)):
        if (any(a[k] != b[k] for k in ("fit", "manifest", "model", "scale"))
                or any(a["motion"][k] != b["motion"][k] for k in ("performance", "second"))):
            raise ValueError(f"Mismatched fitted actor or motion at {actor} tick {t}")
    baseline, old = measure(first)
    candidate, new = measure(second)
    delta = {}
    for side in SIDES:
        dz = [b-a for a, b in zip(old[side], new[side])]
        peak = max(range(3, 61), key=lambda t: abs(dz[t]-dz[t-3]))
        delta[side] = dict(max_abs_z_mm=round(max(map(abs, dz)), 4),
                           max_abs_3tick_travel_mm=round(abs(dz[peak]-dz[peak-3]), 4),
                           end_tick=peak)
    match = all(baseline[k] == candidate[k] for k in ("double_support", "no_support"))
    for side in SIDES:
        for key in ("incoming_heel_opposite_toe", "single_support"):
            match &= baseline[side][key] == candidate[side][key]
    return dict(baseline=baseline, candidate=candidate, same_contact_timing=match, toe_change=delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    actors = {name: compare(args.baseline, args.candidate, name)
              for name in (f"actor-{i}" for i in range(1, 6))}
    print(json.dumps(dict(hz=60, actors=actors), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()

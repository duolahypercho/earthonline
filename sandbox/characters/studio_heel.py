# SPDX-License-Identifier: Apache-2.0
"""Inspect fitted studio transitions from saved 60 Hz receipts without gate changes.

Intervals are inclusive, differences labelled by end tick. The two hold windows
are observation periods, not required contact schedules. Heel and forefoot use
the native bind-space zones. Their minima measure clearance, not contact area,
pressure or load. A 2 mm proximity band is reported separately from contact.
"""
import argparse
import json
import math
from pathlib import Path

from studio_transition_checks import STAGES, rotations, tread
from studio_weight import _spans


WINDOWS = {"brake_and_settle": (121, 197), "held_stop": (198, 240),
           "pivot_and_settle": (241, 323), "held_after_turn": (324, 369),
           "restart_step": (370, 405)}
CONTACT = 1e-5


def spans(ticks, condition):
    return _spans(t for t in ticks if condition(t))


def peak(ticks, value):
    high, t = max(((value(t), t) for t in ticks), key=lambda pair: pair[0])
    return dict(value=round(high, 4), tick=t)


def ankle(ticks, xyz, local, j):
    # Parent-relative rotations from the final palette avoid quantization of
    # small native quaternion angles. World locations already include travel.
    def rate(t):
        sine = math.dist(local[t-1][j], local[t][j]) / math.sqrt(8)
        return 120 * math.degrees(math.asin(min(1, sine)))

    def step(t):
        return [1000 * (b-a) for a, b in zip(xyz[t-1][j], xyz[t][j])]

    return dict(peak_deg_s=peak(ticks, rate),
                above_900_deg_s=spans(ticks, lambda t: rate(t) > 900),
                rate_change_deg_s=peak(ticks, lambda t: abs(rate(t)-rate(t-1))),
                world_step_mm=peak(ticks, lambda t: math.hypot(*step(t))),
                step_change_mm=peak(ticks, lambda t: math.dist(step(t), step(t-1))))


def foot(ticks, shoes, i):
    contacts = {t: {tuple(p) for _, p in shoes[t]["touching"][i]} for t in ticks}
    supported = [t for t in ticks if contacts[t]]
    heel = [s["heel_low_m"][i] for s in shoes]
    fore = [s["forefoot_low_m"][i] for s in shoes]
    result = dict(air=spans(ticks, lambda t: not contacts[t]),
                  penetration_mm=round(1000*max(0, -min(shoes[t]["low_m"][i] for t in ticks)), 4),
                  one_point=spans(ticks, lambda t: len(contacts[t]) == 1),
                  max_unique_contact_points=max(len(contacts[t]) for t in ticks))
    for name, gap in (("heel", heel), ("forefoot", fore)):
        missing = spans(ticks, lambda t: gap[t] is None)
        if missing:
            result[name] = dict(unmeasured=missing)
            continue
        out = dict(touch=spans(ticks, lambda t: gap[t] <= CONTACT))
        if supported:
            values = [gap[t]*1000 for t in supported]
            out["supported_gap_mm"] = [round(min(values), 4), round(max(values), 4)]
        key = name + "_points"
        if supported and all(key in shoes[t] for t in ticks):
            counts = [shoes[t][key][i] for t in supported]
            if any((count > 0) != (gap[t] <= CONTACT) or count > len(contacts[t])
                   for t, count in zip(supported, counts)):
                raise ValueError(f"Inconsistent {name} contact patch")
            out["unique_points_while_supported"] = [min(counts), max(counts)]
        if gap[ticks.start-1] is not None:
            out["step_mm"] = peak(ticks, lambda t: 1000*abs(gap[t]-gap[t-1]))
        result[name] = out
    if not any(heel[t] is None or fore[t] is None for t in ticks):
        result["both_zones_touch"] = spans(supported, lambda t: max(heel[t], fore[t]) <= CONTACT)
        result["both_zones_within_2mm"] = spans(
            supported, lambda t: max(abs(heel[t]), abs(fore[t])) <= .002)
    return result


def draw(frames, lod):
    shoes = [f["tread"][lod] for f in frames]
    keys = ("mesh_id", "base_vertex", "vertices_checked", "vertex_set_sha256")
    identity = {k: shoes[0][k] for k in keys}
    samples, plants = [], {}
    for t, (f, s) in enumerate(zip(frames, shoes)):
        if s["reduced_live_mesh"] != (lod == "lod1") or any(s[k] != identity[k] for k in keys):
            raise ValueError(f"Unexpected {lod} mesh at tick {t}")
        for key in ("heel_low_m", "forefoot_low_m"):
            if key not in s or len(s[key]) != 2:
                raise ValueError(f"Need measured {lod} {key} at tick {t}")
            for v, low in zip(s[key], s["low_m"]):
                if v is not None and (not math.isfinite(v) or v < low):
                    raise ValueError(f"Inconsistent {lod} {key} at tick {t}")
        # Follow the same indexed material point across window boundaries.
        samples.append(tread(f, lod, plants, 0))
    windows = {}
    for label, (a, b) in WINDOWS.items():
        ticks = range(a, b+1)
        worst = max((samples[t]["worst"] for t in ticks if samples[t]["worst"]),
                    key=lambda x: x["mm"], default=None)
        # Index numbers are draw-local. Compare the resulting measurements.
        drift = {k: v for k, v in worst.items() if k != "vertex"} if worst else None
        windows[label] = dict(left=foot(ticks, shoes, 0), right=foot(ticks, shoes, 1),
                              worst_continuing_vertex=drift)
    return dict(draw=identity, windows=windows,
                both_shoes=spans(range(121, 406), lambda t: samples[t]["double"]),
                no_support=spans(range(121, 406), lambda t: samples[t]["missing"]))


def step_quality(frames, names, xyz):
    """Inspect the heel approach and flat last step of the scripted stop."""
    feet = [names.index(s+"Foot") for s in ("Left", "Right")]
    def shoe(t):
        return frames[t]["tread"]["lod1"]

    stop, leaving = range(173, 191), range(381, 401)
    def arc(window, key):
        return max((0, 1), key=lambda side: max(shoe(t)[key][side] for t in window))

    side = arc(stop, "low_m")
    j = feet[side]
    def at(t):
        x, _, z = xyz[t][j]
        return (1000*x, 1000*z)

    def delta(t):
        return [a-b for a, b in zip(at(t), at(t-1))]

    def lift(t):
        return 1000*shoe(t)["low_m"][side]

    final = at(stop.stop-1)
    settle = dict(foot=names[j], apex_mm=peak(stop, lift),
                  travel_mm=round(math.dist(at(stop.start), final), 4),
                  horizontal_step_mm=peak(stop, lambda t: math.hypot(*delta(t))),
                  step_change_mm=peak(stop, lambda t: math.dist(delta(t), delta(t-1))),
                  hovering=spans(stop, lambda t: lift(t) > 10 and math.dist(at(t), final) < 2))
    front = arc(leaving, "forefoot_low_m")
    lead = feet[front]
    def pitch(t):
        # The skin rotation maps the forward bind axis into actor space.
        basis = frames[t]["skin_rows"]
        v = [basis[3*lead+k][2] for k in range(3)]
        return math.degrees(math.atan2(v[1], math.hypot(v[0], v[2])))

    restart = dict(foot=names[lead], pitch_deg=peak(leaving, pitch),
                   forefoot_mm=peak(leaving, lambda t: 1000*shoe(t)["forefoot_low_m"][front]),
                   heel_step_mm=peak(leaving, lambda t:
                                     1000*abs(shoe(t)["heel_low_m"][front]-shoe(t-1)["heel_low_m"][front])),
                   heel_contact=spans(leaving, lambda t: shoe(t)["heel_low_m"][front] <= CONTACT))
    return dict(stop=settle, restart=restart)


def recovery(frames, names, xyz):
    """Check the last step of the fixed 90-degree turn, including the swing."""
    left, right = (names.index(side+"Foot") for side in ("Left", "Right"))
    ticks = range(304, 322)
    # At this point +X is forward. +Z is the lateral axis. Distance to
    # the supporting ankle is a balance cue only, not measured loading.
    def gap(t):
        return 1000 * frames[t]["tread"]["lod1"]["low_m"][1]

    def xz(t, j):
        p = xyz[t][j]
        return (1000*p[0], 1000*p[2])

    def yaw(t):
        # Use the projected ankle-to-ball vector for shoe direction.
        x, z = xz(t, right)
        u, v = xz(t, right+1)
        return math.degrees(math.atan2(u-x, v-z))

    travel = {}
    for name in ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"):
        j = names.index(name)
        travel[name] = {}
        for n in (1, 4):
            def delta(t):
                return math.dist(xyz[t-n][j], xyz[t][j])*1000

            travel[name][str(n)] = peak(range(n, len(frames)), delta)
    # At each alternating swing apex measure the distance along the
    # actor's lateral axis to the ankle which is actually supporting it.
    # Ignore a step if both or neither foot is supported at the peak.
    support = []
    for begin, end in ((253,270), (270,287), (287,304), (304,321)):
        t = max(range(begin, end+1), key=lambda u: max(frames[u]["tread"]["lod1"]["low_m"]))
        shoes = frames[t]["tread"]["lod1"]["touching"]
        if sum(bool(p) for p in shoes) != 1:
            continue
        j = left if shoes[0] else right
        heading = math.radians(frames[t]["heading_deg"])
        a, b = xz(t, j)
        p, q = xz(t, 0)
        offset = abs((a-p)*math.cos(heading) - (b-q)*math.sin(heading))
        support.append(dict(tick=t, support=names[j], lateral_to_pelvis_mm=round(offset, 4)))
    return dict(clearance_mm=peak(ticks, gap), support_at_apex=support,
                planted_left_travel_mm=peak(ticks, lambda t: math.dist(xz(304, left), xz(t, left))),
                horizontal_mm=round(math.dist(xz(304, right), xz(321, right)), 4),
                rotation_deg=round(math.remainder(yaw(321)-yaw(304), 360), 4),
                last_adjustment_tick=max((t for t in ticks
                                          if math.dist(xz(t, right), xz(321, right)) > 1.
                                          or abs(math.remainder(yaw(t)-yaw(321), 360)) > 1.), default=None),
                pelvis_to_left_lateral_mm=peak(ticks, lambda t: abs(xz(t, left)[1]-xz(t, 0)[1])),
                ankle_and_toe_full_trace_mm=travel)


def analyze(data):
    frames, names = data["frames"], data["joint_names"]
    if (data["hz"] != 60 or len(frames) != 541 or len(names) != len(set(names)) or len(names) != 55
            or len(bytes.fromhex(data["fit"])) != 32):
        raise ValueError("Expected one fitted 55-joint studio transition at 60 Hz")
    for t, f in enumerate(frames):
        if f["tick"] != t or f["segment"] != next(k for k, end in STAGES if t <= end):
            raise ValueError(f"Wrong transition sequence at tick {t}")
    xyz = [f["joint_world_m"] for f in frames]
    local = [list(rotations(f["skin_rows"], data["joint_parents"])) for f in frames]
    ankles = {label: {side.lower(): ankle(range(a, b+1), xyz, local, names.index(side+"Foot"))
                       for side in ("Left", "Right")} for label, (a, b) in WINDOWS.items()}
    full, reduced = (draw(frames, lod) for lod in ("lod0", "lod1"))
    if any(full["draw"][key] == reduced["draw"][key] for key in ("base_vertex", "mesh_id")):
        raise ValueError("Duplicate portrait draws")
    return dict(subject=data["subject"], fit=data["fit"], model=data["model"],
                stepping_turn=spans(range(121, 406), lambda t: frames[t]["motion"]["stepping_turn"]),
                ankle=ankles, lod0=full, lod1=reduced, recovery=recovery(frames, names, xyz),
                steps=step_quality(frames, names, xyz),
                same_drawn_points=all(f["tread"]["identical_positions"] for f in frames),
                same_window_metrics=full["windows"] == reduced["windows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--require-planted", action="store_true",
                        help="Fail if a settled hold lacks multiple contacts in either zone")
    args = parser.parse_args()
    path = args.recording
    if path.is_dir() and (path / "transitions.json").exists():
        path = path / "transitions.json"
    files = [path] if path.is_file() else sorted(path.glob("actor-*/transitions.json"))
    if not files:
        parser.error("Expected transitions.json or a studio transition directory")
    actors = {}
    for file in files:
        data = json.loads(file.read_bytes())
        if data["subject"] != file.parent.name:
            raise ValueError("Actor directory and subject differ")
        actors[data["subject"]] = analyze(data)
    warnings = []
    for actor, result in actors.items():
        for draw_name in ("lod0", "lod1"):
            for hold in ("held_stop", "held_after_turn"):
                window = result[draw_name]["windows"][hold]
                for side in ("left", "right"):
                    foot = window[side]
                    # Sparse one-point touches during rolling are valid. Require
                    # a broad base only in the two designated settled holds.
                    if (foot.get("both_zones_touch") != [list(WINDOWS[hold])]
                            or any(foot[z].get("unique_points_while_supported", [0])[0] < 2
                                   for z in ("heel", "forefoot"))):
                        warnings.append(dict(actor=actor, draw=draw_name, hold=hold, side=side))
    print(json.dumps(dict(hz=60, windows=WINDOWS, actors=actors, patch_warnings=warnings),
                     allow_nan=False, separators=(",", ":")))
    if args.require_planted and warnings:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

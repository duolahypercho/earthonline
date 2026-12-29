# SPDX-License-Identifier: Apache-2.0
"""One registered base cycle on the flat stage at the native sample rate."""

import json
import math

import studio_splice

from studio_cycle_support import check as check_contact
from studio_interval import DRIFT_MM
from studio_roll import inspect_cycle


def duration_ticks(motion):
    if not motion.get("clip") or motion.get("transition"):
        raise ValueError("Choose a looping registered base motion")
    duration = 60. * motion["seconds"] / motion.get("base_rate", 1.)
    if not math.isfinite(duration) or not 2 <= duration <= 119:
        raise ValueError("A full cycle must fit in 120 samples")
    fixed = motion.get("cycle_ticks")
    if fixed is not None:
        if type(fixed) is not int or not 2 <= fixed <= 119 or abs(fixed - duration) > .00001:
            raise ValueError("Inconsistent export period")
        return fixed
    return duration


def whole_ticks(motion):
    """Smallest whole period at the stage speed or just below it."""
    period = duration_ticks(motion)
    if motion["clip"][0] != 0 or not math.isfinite(motion.get("speed", 0.)) or motion["speed"] <= 0.:
        raise ValueError("Choose a registered walking or running gait")
    # A float32 duration may miss an exact 60 Hz period by a few μs.
    return math.ceil(period - .00001)


def timing(q, motion):
    if not q.get("align_cycle"):
        return motion
    if q.get("check_loop") is not True:
        raise ValueError("Whole tick export needs a loop check")
    ticks = whole_ticks(motion)
    rate = motion["seconds"] * 60. / ticks
    speed = min(3.6, motion["speed"] * rate)
    if not (0. < speed <= 3.6) or abs(speed * ticks / 60. - motion["seconds"] * motion["speed"]) > .00001:
        raise ValueError("Invalid stage stride")
    return dict(motion, base_rate=rate, cycle_ticks=ticks, stage_speed=speed)


def validate(q, motion):
    motion = timing(q, motion)
    ticks = duration_ticks(motion)
    if (q.get("upper") is not None or q["terrain"] != "Flat" or q["fps"] != 60
            or q["count"] != math.ceil(ticks) + 1):
        raise ValueError("Loop checks require a full base cycle on flat ground at 60 Hz")
    return ticks


def _unit(q):
    length = math.hypot(*q)
    if len(q) != 4 or not .995 < length < 1.005:
        raise ValueError("Invalid local rotation")
    return [v / length for v in q]


def _mix(a, b, t):
    return [x + t * (y - x) for x, y in zip(a, b, strict=True)]


def _end_angle(q, a, b, t):
    q, a, b = map(_unit, (q, a, b))
    dot = math.sumprod if hasattr(math, "sumprod") else lambda x, y: sum(u*v for u, v in zip(x, y))
    if dot(a, b) < 0.:
        b = [-x for x in b]
    # The last two native frames bracket a fractional seam. Use the
    # short arc, never extrapolate or assume an integer stride.
    angle = math.acos(min(1., dot(a, b)))
    if angle > 1e-6:
        w = math.sin(angle)
        end = [(x*math.sin((1.-t)*angle) + y*math.sin(t*angle)) / w for x, y in zip(a, b)]
    else:
        end = _mix(a, b, t)
    return math.degrees(2.*math.acos(min(1., abs(dot(q, _unit(end))))))


def _relative(frame, xyz):
    x, y, z = xyz
    if frame["studio_floor"]:
        z -= frame["tick"] * frame["speed_m_s"] / 60.
    if not all(map(math.isfinite, (x, y, z))):
        raise ValueError("Non-finite position")
    return [x, y, z]


def _check_aligned(samples, ticks, motion, frames):
    """Require a native clock on every draw and the independent endpoint."""
    n = motion.get("cycle_ticks")
    if n is None:
        for row in samples:
            clock = row["motion"].get("base_clock")
            if isinstance(clock, dict) and clock.get("cycle_ticks") is not None:
                raise ValueError("Unexpected aligned native clock")
        return
    if motion["clip"][0] != 0 or duration_ticks(motion) != ticks:
        raise ValueError("Unexpected aligned period")
    period = n / 60.
    speed = motion["stage_speed"]
    expected = dict(source_m_s=motion["speed"], stage_m_s=speed, base_rate=motion["seconds"]/period,
                    period_s=period, cadence_spm=120./period, travel_per_cycle_m=period*speed)

    def matches(value, target):
        # The native stage uses f32 speed. Match its stride tolerance.
        return (type(value) in (int, float) and math.isfinite(value)
                and math.isclose(value, target, rel_tol=0., abs_tol=.00001))

    def peak(report, key, tick, threshold):
        p = report.get(key)
        if not isinstance(p, dict) or type(p.get("tick")) is not int or p["tick"] != tick:
            return False
        value, index = p.get("value"), p.get("index")
        return (type(index) is int and 0 <= index < 55
                and p.get("joint") == samples[0]["joints"][index]["name"]
                and type(value) in (int, float) and math.isfinite(value) and value >= 0.
                and (value <= threshold or bool(report["issues"])))

    if not (0. < speed <= 3.6 and matches(speed, motion["speed"] * expected["base_rate"])
            and matches(motion["base_rate"], expected["base_rate"])):
        raise ValueError("Unexpected aligned stride")
    for i, (row, frame) in enumerate(zip(samples, frames, strict=True)):
        clock = row["motion"].get("base_clock")
        if (not isinstance(clock, dict) or type(clock.get("cycle_ticks")) is not int
                or clock["cycle_ticks"] != n or not matches(row.get("speed_m_s"), speed)
                or any(not matches(clock.get(k), v) for k, v in expected.items())):
            raise ValueError("Missing or inconsistent native clock")
        limits, audit = frame.get("limits"), frame.get("interval")
        if (not isinstance(limits, dict) or not isinstance(limits.get("issues"), list)
                or limits.get("complete") is not True or limits.get("pass") is not (len(limits["issues"]) == 0)
                or not isinstance(audit, dict) or not isinstance(audit.get("issues"), list)
                or audit.get("contact_status") not in ("start", "native")):
            raise ValueError("Missing aligned frame measurements")
        # A second stride may include history before its first sample. Only
        # require speeds and middle-tick accelerations within this window.
        tick = row["tick"]
        if i and (any(type(d.get("interval_ticks")) is not int or d["interval_ticks"] != 1
                      for d in (limits, audit))
                  or audit.get("sample_hz") != 60 or audit["contact_status"] != "native"
                  or not peak(limits, "peak_deg_s", tick, studio_splice.SPEED_LIMIT)):
            raise ValueError("Missing native speed or contact interval")
        if i >= 2 and not peak(audit, "peak_snap_deg_s2", tick-1, studio_splice.SNAP_LIMIT):
            raise ValueError("Missing native acceleration interval")


def compare(samples, ticks, motion, frames):
    if len(samples) != math.ceil(ticks)+1 or len(frames) != len(samples):
        raise ValueError("Incomplete cycle")
    slot = motion["clip"][0]
    count = motion["cycle_frames"]
    first = samples[0]
    names = [j["name"] for j in first["joints"]]
    if len(names) != 55 or len(set(names)) != 55 or count < 1:
        raise ValueError("Missing rig or cycle metadata")
    _check_aligned(samples, ticks, motion, frames)
    phases = []
    for i, (r, f) in enumerate(zip(samples, frames)):
        if (r["tick"] != first["tick"] + i or f["tick"] != r["tick"]
                or any(r[k] != first[k] for k in ("fit", "studio_floor", "speed_m_s"))
                or not f.get("limits", {}).get("complete")
                or len(r["local_xyzw"]) != 55 or names != [j["name"] for j in r["joints"]]):
            raise ValueError("Incomplete native sample")
        src = r["motion"]["first" if slot else "second"]
        if src["slot"] != slot or src["loop"] != motion["name"] or r["motion"].get("upper"):
            raise ValueError("Unexpected sampled motion")
        phase = float(src["frame"])
        if not math.isfinite(phase):
            raise ValueError("Invalid phase")
        phases.append(phase)
    # Use the phase width of the stored cycle. The two guard samples
    # keep GPU interpolation inside the same registered loop.
    steps = [(y-x)/(count-.002) for x, y in zip(phases, phases[1:])]
    phase_error = max(abs(math.remainder(step-1./ticks, 1.)) for step in steps)
    a, b = samples[-2:]
    t = ticks - (len(samples)-2)
    gap, angle = [], []
    for j in range(55):
        start, p, q = [_relative(r, r["joints"][j]["xyz"]) for r in (first, a, b)]
        gap.append(1000.*math.dist(start, _mix(p, q, t)))
        angle.append(_end_angle(*[r["local_xyzw"][j] for r in (first, a, b)], t))
    instance = _end_angle(*(r["instance_xyzw"] for r in (first, a, b)), t)
    j = names[gap.index(max(gap))]
    k = names[angle.index(max(angle))]
    issues = []
    if max(gap) > 5.:
        issues.append(f"{j} gap {max(gap):.1f} mm")
    if max(angle) > 3.:
        issues.append(f"{k} mismatch {max(angle):.1f}°")
    if instance > 1.:
        issues.append(f"Root turn {instance:.1f}°")
    if phase_error > .001:
        issues.append("Native sampling rate changed")
    if any(f["limits"]["issues"] or f.get("interval", {}).get("issues") for f in frames):
        issues.append("Check movement warnings in this cycle")
    return {"complete": True, "pass": not issues, "issues": issues, "joint": j, "max_mm": max(gap),
            "rotation_joint": k, "max_deg": max(angle), "instance_deg": instance,
            "phase_error": phase_error, "ticks": ticks, "interpolation": t, "scope": "full_body_pose"}


def evaluate(samples, ticks, motion, frames):
    """Require closure of the complete pose and independent support evidence."""
    result = compare(samples, ticks, motion, frames)
    splice = studio_splice.check(samples, ticks)
    result["splice"] = splice
    if splice["tested"]:
        result["pass"] &= splice["pass"]
        result["issues"].extend(splice["issues"])
    if motion["clip"][0] == 0:
        support = check_contact(samples, motion)
        if support["complete"]:
            inspect_cycle(samples, support, DRIFT_MM)
        if splice["tested"] and support["complete"]:
            from studio_cycle_support import replay
            replay_support = replay(samples, ticks)
            support["replay"] = replay_support
            support["complete"] &= replay_support["complete"]
            support["pass"] &= replay_support["pass"]
            support["issues"].extend(replay_support["issues"])
        result["support"] = support
        result["complete"] &= support["complete"]
        result["pass"] &= support["pass"]
        result["issues"].extend(support["issues"])
    return result


def review(folder, spec, q, motion, frames):
    ticks = validate(q, motion)
    try:
        samples = [json.loads((folder / (shot["name"] + ".json")).read_bytes()) for shot in spec["shots"]]
        import studio_key
        result = evaluate(samples, ticks, timing(q, motion), frames)
        if q.get("align_cycle") and not q.get("floor"):
            face = studio_key.face_boundary(samples, spec["shots"], ticks)
            result["face"] = face
            result["complete"] &= face["complete"]
            result["pass"] &= face["pass"]
            result["issues"].extend(face["issues"])
        image = studio_key.inspect(folder, q, ticks, frames)
        if image is not None:
            result["key"] = image
            result["complete"] &= image["complete"]
            result["pass"] &= image["pass"]
            result["issues"].extend(image["issues"])
        return result
    except (ValueError, KeyError, TypeError, ArithmeticError, IndexError):
        return {"complete": False, "pass": False, "issues": ["Loop measurements incomplete"],
                "joint": None, "max_mm": None}

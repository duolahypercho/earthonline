# SPDX-License-Identifier: Apache-2.0
"""Cross-check an observed walking command against its native replay.

The recording supplies only motion over the ground and a partner gaze
envelope. Optional rich-state inputs are test signals, never observations.
"""
import math
from statistics import median


def _integer(x):
    return type(x) is int and 0 <= x <= 0xffff_ffff


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(routes, i, data, hz):
    route = routes[i]
    track = route.get("observed")
    if track is None:
        _require(not any(p.get("observed") is not None for p in data), "missing recorded route")
        return None
    samples = track["samples"]
    reactions = track.get("reaction")
    start = track["source_tick"]
    peer = track["partner"]
    _require(hz == 60 and _integer(start) and _integer(track["source_actor"])
             and _integer(peer) and peer != i and peer < len(routes)
             and len(data) == len(samples) <= 901 and _integer(start + len(data) - 1)
             and route.get("loop_ticks") is None
             and (reactions is None or len(reactions) == len(data)), "invalid recorded clock or partner")
    previous = None
    distances, speeds, phase_steps = [], [], []
    for t, (row, p) in enumerate(zip(samples, data, strict=True)):
        error = f"unverified recorded command for {route['id']} at tick {t}"
        _require(len(row) == 5 and all(map(_finite, row)), error)
        x, z, yaw, speed, gaze = row
        _require(abs(x) <= 128 and abs(z) <= 128 and 0 <= speed <= 1.6 and 0 <= gaze <= 1., error)
        proof = p.get("observed")
        _require(isinstance(proof, dict) and proof.get("actor") == track["source_actor"]
                 and proof.get("tick") == start + t and _finite(proof.get("gaze"))
                 and abs(proof["gaze"] - gaze) < 1.e-6 and "experimental_reaction" in proof
                 and p.get("partner") == (routes[peer]["id"] if gaze > 0 else None), error)
        reaction = proof["experimental_reaction"]
        if reactions is None:
            _require(reaction is None, error)
        else:
            expected = reactions[t]
            _require(len(expected) == 2 and all(map(_finite, expected))
                     and -1 <= expected[0] <= 1 and 0 <= expected[1] <= 1
                     and reaction is not None and len(reaction) == 2
                     and all(map(_finite, reaction)) and math.dist(expected, reaction) < 1.e-6, error)
        _require(_finite(p.get("heading")) and abs(yaw - math.radians(p["heading"])) < 1.e-7, error)
        distances.append(1000 * math.dist([x, 0., z], p["origin"]))
        speeds.append(abs(p["speed"] - speed))
        _require(distances[-1] < .0001 and speeds[-1] < 1.e-7, error)
        if previous is not None:
            px, pz, angle = samples[t - 1][:3]
            mismatch = math.hypot((x-px)*hz - math.sin(yaw)*speed,
                                  (z-pz)*hz - math.cos(yaw)*speed)
            _require(mismatch < 1.e-5 and abs(yaw - angle) < math.pi, error)
            # Below the native stop request threshold the passing-point
            # settle owns phase. Full-speed windows use the step odometer.
            if speed >= .12 and min(p["weight"], previous["weight"]) >= .9999:
                stride = p["gait"]["stride_m"]
                _require(_finite(stride) and 0 < stride < 3, error)
                inc = (p["phase"] - previous["phase"]) % 1.
                phase_steps.append((inc, speed, stride))
        previous = p
    # One registered base walk per route. An isolated change in native
    # stride must not hide a discontinuity in phase progression.
    base = median(x[2] for x in phase_steps) if phase_steps else None
    phase_error = max((abs(inc - speed / (hz * base)) for inc, speed, _ in phase_steps), default=None)
    _require(phase_error is None or phase_error <= .001, "recorded walk departs from odometer")
    return dict(source_actor=track["source_actor"], source_tick=start, samples=len(data),
                experimental_reaction=reactions is not None, stride_m=base, phase_checks=len(phase_steps),
                phase_error=phase_error, speed_error_m_s=max(speeds), origin_error_mm=max(distances))


def window(route, frames, tick, hz, stride):
    """Return expected phase, change in speed, and acceleration of the command."""
    rows = route["observed"]["samples"]
    prev, now = rows[tick - 1], rows[tick]
    if now[3] < .12 or not stride:
        raise ValueError("no observed walking odometer for a moving wrap")
    delta = None
    if tick - 2 in frames:
        past = rows[tick - 2]
        delta = [now[0] - 2*prev[0] + past[0], 0., now[1] - 2*prev[1] + past[1]]
    return now[3] / (hz * stride), now[3] - prev[3], delta

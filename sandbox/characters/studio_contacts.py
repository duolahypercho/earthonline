# SPDX-License-Identifier: Apache-2.0
"""Measure the 60 Hz studio walk from its 20 Hz native pose receipts."""
from math import dist, isfinite


_JOINTS = ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")
# npc_live_motion.rs uses these bind-space ankle lifts for entering and
# retaining stance. Applying them to final joint heights (including toes)
# estimates contact independently of the horizontal drift we want to measure.
_ENTER_MM, _RELEASE_MM = 5.5, 15.0
# Native slide and ground error limits are in world units. These warnings
# cannot substitute for finish_tread's rolling shoe support measurements.
_WARNING_MM = 15.0


def _peak(samples):
    if not samples:
        return {"samples": 0, "max": None, "tick": None}
    tick, mm = max(samples, key=lambda sample: sample[1])
    return {"samples": len(samples), "max": round(mm, 3), "tick": tick}


def _joint(name, samples, scale, warnings):
    plants, adjacent, penetrations, swing = [], [], [], []
    previous = anchor = None
    worst = None
    for tick, position, height in samples:
        if height < 0:
            penetrations.append((tick, -height))
        threshold = _ENTER_MM if previous is None else _RELEASE_MM
        if height >= threshold * scale:
            swing.append((tick, height))
            previous = anchor = None
            continue
        plants.append(tick)
        if previous is None:
            anchor = (tick, position)
        else:
            delta = dist(previous[1], position)
            adjacent.append([previous[0], tick, round(delta, 3)])
            drift = dist(anchor[1], position)
            if worst is None or drift > worst[0]:
                worst = (drift, anchor[0], tick)
        previous = (tick, position)

    if worst is None:
        warnings.append(f"{name} has no adjacent planted samples")
    elif worst[0] > _WARNING_MM:
        warnings.append(f"{name} drift {worst[0]:.3f} mm from tick {worst[1]} to {worst[2]}")
    if penetrations:
        tick, depth = max(penetrations, key=lambda sample: sample[1])
        if depth > _WARNING_MM:
            warnings.append(f"{name} penetration {depth:.3f} mm at tick {tick}")
    if not swing:
        warnings.append(f"{name} has no swing samples")
    return {
        "planted_ticks": plants,
        "adjacent_drift_mm": adjacent,
        "max_adjacent_drift_mm": max((pair[2] for pair in adjacent), default=None),
        "max_stance_drift_mm": round(worst[0], 3) if worst else None,
        "worst_stance_ticks": list(worst[1:]) if worst else None,
        "penetration_mm": _peak(penetrations),
        "swing_clearance_mm": _peak(swing),
    }


def measure(frames):
    """Return joint-based contact diagnostics for the straight 1.30 m/s walk."""
    if [f["tick"] for f in frames] != list(range(0, 61, 3)):
        raise ValueError("Expected ticks 0 through 60 at three-tick intervals")
    scale = frames[0]["scale"]
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Invalid actor scale")
    tracks = {name: [] for name in _JOINTS}
    for frame in frames:
        tick = frame["tick"]
        if frame["speed_m_s"] != 1.30 or frame["heading_deg"] != 0 or frame["scale"] != scale:
            raise ValueError(f"Expected a straight 1.30 m/s walk at constant scale at tick {tick}")
        # portrait.rs recenters the actor at every shot. studio.rs already
        # subtracts terrain and scaled bind height from the Y coordinate.
        travel = frame["speed_m_s"] * tick / 60
        joints = {j["name"]: j for j in frame["joints"]}
        for name in _JOINTS:
            joint = joints[name]
            x, y, z = joint["xyz"]
            height = joint["clearance"]
            if not all(isfinite(v) for v in (x, y, z, height)):
                raise ValueError(f"Nonfinite {name} at tick {tick}")
            tracks[name].append((tick, (x * 1000, (z + travel) * 1000), height * 1000))

    warnings = []
    return {
        "method": "Bind-relative joint estimates. Shoe roll can move a joint during tread contact.",
        "enter_mm": _ENTER_MM * scale,
        "release_mm": _RELEASE_MM * scale,
        "warning_mm": _WARNING_MM,
        "joints": {name: _joint(name, samples, scale, warnings) for name, samples in tracks.items()},
        "warnings": warnings,
    }

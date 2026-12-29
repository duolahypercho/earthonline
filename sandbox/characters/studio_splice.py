# SPDX-License-Identifier: Apache-2.0
"""Check the two velocity intervals and two accelerations across a 60 Hz replay cut."""
import math

HZ = 60
SPEED_LIMIT = 900.
SNAP_LIMIT = HZ * SPEED_LIMIT


def _unit(q):
    if (not isinstance(q, (list, tuple)) or len(q) != 4
            or not all(type(x) in (int, float) and math.isfinite(x) for x in q)):
        raise ValueError("Invalid splice rotation")
    length = math.hypot(*q)
    if not math.isclose(length, 1., rel_tol=8 * 2**-23):
        raise ValueError("Non-unit splice rotation")
    return tuple(x / length for x in q)


def _increment(a, b):
    # Same parent-space b * inverse(a) and shortest arc as studio_interval.
    x, y, z, w = a
    u, v, s, t = b
    q = (w*u - t*x + y*s - z*v, w*v - t*y + z*u - x*s,
         w*s - t*z + x*v - y*u, x*u + y*v + z*s + w*t)
    return tuple(-x for x in q) if q[3] < 0 else q


def _degrees(q):
    return 2 * math.degrees(math.atan2(math.hypot(*q[:3]), abs(q[3])))


def check(samples, ticks):
    """Require N+1 ordered receipts. N is the independent witness, never replayed.

    Source ticks in the returned peaks refer to recorded frames. Speed belongs
    to the arriving frame and snap to the middle frame. Fractional periods
    retain the caller's continuous comparison but have no discrete splice test.
    """
    if type(ticks) not in (int, float) or not math.isfinite(ticks) or ticks < 2:
        raise ValueError("Invalid splice period")
    n = math.ceil(ticks)
    if not isinstance(samples, (list, tuple)) or len(samples) != n + 1:
        raise ValueError("Incomplete splice history")
    if n != ticks:
        return {"tested": False, "complete": False, "pass": None, "issues": [],
                "reason": "Fractional period", "joint": None, "peak_deg_s": None,
                "peak_snap_deg_s2": None}

    rotations = {}
    for i, row in enumerate(samples):
        if not isinstance(row, dict) or type(row.get("tick")) is not int:
            raise ValueError("Missing native splice tick")
        joints, local = row.get("joints"), row.get("local_xyzw")
        if (not isinstance(joints, (list, tuple)) or len(joints) != 55
                or not isinstance(local, (list, tuple)) or len(local) != 55):
            raise ValueError("Expected 55 joints and local rotations")
        labels = [j.get("name") if isinstance(j, dict) else None for j in joints]
        if not all(isinstance(s, str) and s for s in labels) or len(set(labels)) != 55:
            raise ValueError("Incomplete splice rig")
        actor = tuple(row.get(k) for k in ("subject", "model", "fit", "manifest"))
        if i == 0:
            first, names, identity = row["tick"], labels, actor
        if row["tick"] != first+i or labels != names or actor != identity:
            raise ValueError("Discontinuous splice history or changed actor")
        normalized = [_unit(q) for q in local]
        if i in (n-2, n-1, 0, 1):
            rotations[i] = normalized

    sequence = (n-2, n-1, 0, 1)
    steps = [[_increment(a, b) for a, b in zip(rotations[i], rotations[j])]
             for i, j in zip(sequence, sequence[1:])]

    def peak(values, at, span):
        j = max(range(55), key=values.__getitem__)
        return dict(value=values[j], joint=names[j], index=j, tick=first+at,
                    source_ticks=[first+t for t in span])

    speeds, snaps, issues = [], [], []
    for k in (1, 2):
        rate = peak([HZ*_degrees(q) for q in steps[k]], sequence[k+1], sequence[k:k+2])
        acc = peak([HZ*HZ*_degrees(_increment(a, b)) for a, b in zip(steps[k-1], steps[k])],
                   sequence[k], sequence[k-1:k+2])
        speeds.append(rate)
        snaps.append(acc)
        if rate["value"] > SPEED_LIMIT:
            issues.append(f"Splice {rate['joint']} {rate['value']:.2f}°/s at tick {rate['tick']}")
        if acc["value"] > SNAP_LIMIT:
            issues.append(f"Splice {acc['joint']} snap {acc['value']:.0f}°/s² at tick {acc['tick']}")
    speed = max(speeds, key=lambda p: p["value"])
    snap = max(snaps, key=lambda p: p["value"])
    worst = speed if speed["value"]/SPEED_LIMIT >= snap["value"]/SNAP_LIMIT else snap
    return {"tested": True, "complete": True, "pass": not issues, "issues": issues,
            "joint": worst["joint"], "peak_deg_s": speed, "peak_snap_deg_s2": snap,
            "speeds": speeds, "snaps": snaps}

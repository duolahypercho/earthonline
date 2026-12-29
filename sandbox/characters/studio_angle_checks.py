# SPDX-License-Identifier: Apache-2.0
"""Audit final 55-joint poses from consecutive native ensemble samples.

local_xyzw is already parent-relative (root in rig space). Speed is the
shortest rotation per interval, reported at its arrival tick. Snap compares
successive rotation increments in the same parent space at the middle tick.
It measures a second difference, in degrees/s², including direction changes.
XYZ hinge angles are diagnostics. Gate local rotation speed, a one-tick
change of that velocity, and absolute final pose bone length error. Invalid inputs raise
ValueError rather than producing a misleading pass.
"""
import math


MAX_DEG_S = 900.
MAX_STRETCH_MM = 1.
NAMES = ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "Jaw", "LeftEye", "RightEye")
for _side in ("Left", "Right"):
    NAMES += tuple(_side + part for part in ("Shoulder", "Arm", "ForeArm", "Hand"))
    NAMES += tuple(f"{_side}Hand{digit}{i}" for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky")
                   for i in (1, 2, 3))
NAMES += tuple(s + part for s in ("Left", "Right") for part in ("UpLeg", "Leg", "Foot", "ToeBase"))
# Proximal joint, hinge, distal joint in the native joint order.
LIMBS = {"left_elbow": (10, 11, 12), "right_elbow": (29, 30, 31),
         "left_knee": (47, 48, 49), "right_knee": (51, 52, 53)}


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _array(values, n):
    return isinstance(values, (list, tuple)) and len(values) == n


def _rotation(q, at):
    if not _array(q, 4) or not all(map(_finite, q)):
        raise ValueError(f"Invalid XYZW at {at}")
    norm = math.hypot(*q)
    # The source is a unit f32 quaternion. Allow conversion roundoff only.
    if not math.isclose(norm, 1., rel_tol=8 * 2**-23):
        raise ValueError(f"Non-unit XYZW at {at} (norm {norm})")
    return tuple(v / norm for v in q)


def _increment(a, b):
    """b * conjugate(a), choosing the shortest hemisphere."""
    x, y, z, w = a
    u, v, s, t = b
    q = (w*u - t*x + y*s - z*v, w*v - t*y + z*u - x*s,
         w*s - t*z + x*v - y*u, x*u + y*v + z*s + w*t)
    return tuple(-c for c in q) if q[3] < 0 else q


def _degrees(q):
    return 2 * math.degrees(math.atan2(math.hypot(*q[:3]), abs(q[3])))


def _included(xyz, indices, at):
    a, hinge, b = (xyz[j] for j in indices)
    arms = []
    for point in (a, b):
        v = tuple(x - y for x, y in zip(point, hinge))
        n = math.hypot(*v)
        if not math.isfinite(n) or n == 0:
            raise ValueError(f"Degenerate limb at {at}")
        arms.append(tuple(x / n for x in v))
    # Half-angle formula remains well conditioned for almost straight limbs.
    u, v = arms
    return 2 * math.degrees(math.atan2(math.dist(u, v), math.hypot(*(x+y for x, y in zip(u, v)))))


def _peak(row, field, value, tick, j, minimum=False):
    old = row.get(field)
    if old is None or (value < old["value"] if minimum else value > old["value"]):
        row[field] = dict(value=value, tick=tick, joint=NAMES[j], index=j)


def _audit_one(samples, hz):
    report = dict(samples=len(samples), peak_deg_s=None, peak_snap_deg_s2=None,
                  peak_stretch_mm=None, speed_violations=[], stretch_violations=[],
                  limbs={name:dict(local_speed_flag=False, flexion_speed_flag=False)
                         for name in LIMBS})
    previous = prior_step = None
    last_flex = {}
    for tick, actor in samples:
        at = f"{actor['id']} tick {tick}"
        xyz, stretch, raw = (actor.get(k) for k in ("xyz", "stretch", "local_xyzw"))
        if not all(_array(v, 55) for v in (xyz, stretch, raw)):
            raise ValueError(f"Expected 55 xyz, stretch and local_xyzw entries at {at}")
        current, steps, speeds = [], [], []
        for j, name in enumerate(NAMES):
            where = f"{at} {name}"
            if not _array(xyz[j], 3) or not all(map(_finite, xyz[j])):
                raise ValueError(f"Non-finite or incomplete xyz at {where}")
            error = stretch[j]
            if not _finite(error) and not (j == 0 and error is None):
                raise ValueError(f"Invalid bone stretch at {where}")
            if j:
                mm = 1000 * abs(error)
                _peak(report, "peak_stretch_mm", mm, tick, j)
                if mm > MAX_STRETCH_MM:
                    report["stretch_violations"].append(dict(tick=tick, joint=name, index=j, mm=mm))
            q = _rotation(raw[j], where)
            current.append(q)
            if previous is None:
                continue
            step = _increment(previous[j], q)
            steps.append(step)
            speed = hz * _degrees(step)
            speeds.append(speed)
            _peak(report, "peak_deg_s", speed, tick, j)
            if speed > MAX_DEG_S:
                report["speed_violations"].append(dict(tick=tick, joint=name, index=j, deg_s=speed))
            if prior_step is not None:
                snap = hz * hz * _degrees(_increment(prior_step[j], step))
                _peak(report, "peak_snap_deg_s2", snap, tick - 1, j)
        for name, chain in LIMBS.items():
            row = report["limbs"][name]
            joint = chain[1]
            angle = _included(xyz, chain, f"{at} {name}")
            flexion = 180. - angle
            for field, value in (("included_deg", angle), ("flexion_deg", flexion)):
                _peak(row, "min_" + field, value, tick, joint, minimum=True)
                _peak(row, "max_" + field, value, tick, joint)
            if previous is not None:
                rate = hz * abs(flexion - last_flex[name])
                _peak(row, "peak_flexion_deg_s", rate, tick, joint)
                _peak(row, "peak_local_deg_s", speeds[joint], tick, joint)
                row["local_speed_flag"] |= speeds[joint] > MAX_DEG_S
                row["flexion_speed_flag"] |= rate > MAX_DEG_S
            last_flex[name] = flexion
        previous, prior_step = current, steps or None
    # A direction reversal may stay under the rate ceiling on each
    # side. Budget one full velocity change per native 60 Hz tick.
    peak = report["peak_snap_deg_s2"]
    report["snap_pass"] = peak is None or peak["value"] <= 60. * MAX_DEG_S
    report["pass"] = report["snap_pass"] and not report["speed_violations"] and not report["stretch_violations"]
    return report


def audit_angles(frames, routes, parents, hz=60):
    """Return one result per route id. Flexion is 180° minus included angle."""
    if not _finite(hz) or hz <= 0:
        raise ValueError("Expected a positive finite sampling rate")
    if (not _array(parents, 55) or parents[0] not in (None, -1)
            or any(type(p) is not int or not 0 <= p < i for i, p in enumerate(parents[1:], 1))
            or any(parents[b] != a or parents[c] != b for a, b, c in LIMBS.values())):
        raise ValueError("Expected the native 55-joint parent hierarchy")
    tracks = {}
    for route in routes:
        key = route.get("id") if isinstance(route, dict) else None
        if not isinstance(key, str) or not key or key in tracks:
            raise ValueError("Missing or duplicate route id")
        tracks[key] = []
    if not tracks:
        raise ValueError("No routes to audit")
    last = None
    for frame in frames:
        tick = frame.get("tick")
        if type(tick) is not int or (last is not None and tick != last + 1):
            raise ValueError(f"Expected consecutive integer ticks, got {tick} after {last}")
        people = frame.get("people")
        if not _array(people, len(tracks)):
            raise ValueError(f"Incomplete ensemble at tick {tick}")
        seen = set()
        for actor in people:
            key = actor.get("id")
            if not isinstance(key, str) or key not in tracks or key in seen:
                raise ValueError(f"Unknown or duplicate actor at tick {tick}")
            seen.add(key)
            tracks[key].append((tick, actor))
        last = tick
    if any(len(series) < 2 for series in tracks.values()):
        raise ValueError("At least two consecutive samples are needed to audit angular speed")
    return {key:_audit_one(samples, hz) for key, samples in tracks.items()}


if __name__ == "__main__":
    # Same rotation in opposite hemispheres, followed by an injected knee spike.
    routes = [{"id": "synthetic"}]
    parents = [None] + list(range(54))
    frames = [{"tick":t, "people":[dict(id="synthetic", xyz=[[0., j, 0.] for j in range(55)],
               stretch=[None] + [0.] * 54, local_xyzw=[[0., 0., 0., w] for _ in range(55)])]}
              for t, w in enumerate((1., -1., 1.))]
    def run():
        return audit_angles(frames, routes, parents)["synthetic"]
    clean = run()
    assert clean["pass"] and clean["peak_deg_s"]["value"] == 0.
    assert clean["limbs"]["left_knee"]["max_flexion_deg"]["value"] == 0.
    mid = frames[1]["people"][0]
    mid["local_xyzw"][48] = [math.sin(math.radians(10.)), 0., 0., math.cos(math.radians(10.))]
    changed = run()
    assert not changed["pass"] and changed["limbs"]["left_knee"]["local_speed_flag"]
    assert [r["tick"] for r in changed["speed_violations"]] == [1, 2]
    assert math.isclose(changed["peak_deg_s"]["value"], 1200.)
    assert math.isclose(changed["peak_snap_deg_s2"]["value"], 144000.)
    assert changed["peak_snap_deg_s2"]["tick"] == 1
    mid["local_xyzw"][48] = [0., 0., 0., 1.]
    mid["local_xyzw"][48] = [math.sin(math.radians(5.)), 0., 0., math.cos(math.radians(5.))]
    reversal = run()
    assert not reversal["speed_violations"] and not reversal["snap_pass"] and not reversal["pass"]
    mid["local_xyzw"][48] = [0., 0., 0., 1.]
    mid["stretch"][11] = -.0011
    assert not run()["pass"] and run()["peak_stretch_mm"]["index"] == 11
    print("Synthetic hemisphere, knee reversal and stretch checks passed.")

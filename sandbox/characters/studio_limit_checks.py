# SPDX-License-Identifier: Apache-2.0
"""Final fitted pose checks in degrees. Local XYZW is relative to the rig parent.

Shoulder swing uses Spine2 down. Elbow and knee flexion are zero at extension.
A reliable reversed knee receives a negative sign. The wrist uses the measured
middle and outer knuckles and the native signed, coupled bend/deviation limit.
Legacy XYZ-only samples report partial measurements and cannot pass.
"""
import math


TOL = .05
KNEE = (math.degrees(.055), math.degrees(2.45))
ELBOW = (4.3, 142.)
SHOULDER = (0., 165.)
DEVIATION = (-30., 20.)
BEND = (-60., 60.)


def _sub(a, b):
    return tuple(x-y for x,y in zip(a,b))


def _dot(a, b):
    return sum(x*y for x,y in zip(a,b))


def _cross(a, b):
    x,y,z = a
    i,j,k = b
    return y*k-z*j, z*i-x*k, x*j-y*i


def _unit(v):
    n = math.hypot(*v)
    if not math.isfinite(n) or n < 1e-8:
        raise ValueError("Degenerate direction")
    return tuple(x/n for x in v)


def _angle(a, b):
    return math.degrees(math.atan2(math.hypot(*_cross(a,b)), _dot(a,b)))


def _vector(v, n):
    return (isinstance(v, (list,tuple)) and len(v)==n
            and all(type(x) in (float,int) and math.isfinite(x) for x in v))


def _rotate(q, v):
    # Quaternion action on one axis without forming an Euler decomposition.
    x = q[:3]
    t = _cross(x, v)
    return tuple(a + 2*(q[3]*b+c) for a,b,c in zip(v,t,_cross(x,t)))


def _world_axis(local, rotation, parents, joint, axis):
    while joint is not None and joint >= 0:
        axis = _rotate(local[joint], axis)
        joint = parents[joint]
    return _unit(_rotate(rotation, axis))


def _wrist(p, hand):
    arm = _unit(_sub(p[hand],p[hand-1]))
    palm = _unit(_sub(p[hand+7],p[hand]))
    across = _sub(p[hand+4],p[hand+13])
    along = _dot(across,palm)
    side = _unit(tuple(x-along*y for x,y in zip(across,palm)))
    # Parallel transport along the shortest arc from palm to arm, independently
    # of the engine's quaternion construction. Antipodes have no unique axis.
    den = 1+_dot(arm,palm)
    if den < 1e-10:
        raise ValueError("Ambiguous opposite forearm and palm")
    k = _dot(side,arm)/den
    radial = _unit(tuple(x-k*(y+z) for x,y,z in zip(side,palm,arm)))
    normal = _unit(_cross(arm,radial))
    bend = math.degrees(math.atan2(_dot(palm,normal), _dot(palm,arm)))
    dev = math.degrees(math.asin(max(-1.,min(1.,_dot(palm,radial)))))
    amount = math.hypot(bend/BEND[1], dev/DEVIATION[dev>0])
    # Tolerance is in degrees of correction along the native ellipse radius.
    excess = math.hypot(dev,bend)*(1-1/amount) if amount>1 else 0.
    return dev, bend, amount, excess


def _record(report, label, value, tick, limits=None):
    row = report["ranges"].setdefault(label, {})
    if "min" not in row or value < row["min"]:
        row.update(min=value,min_tick=tick)
    if "max" not in row or value > row["max"]:
        row.update(max=value,max_tick=tick)
    if limits is not None:
        lo,hi = limits
        row["limits"] = [lo,hi]
        if value < lo-TOL or value > hi+TOL:
            issue = report["violations"].setdefault(label,dict(first_tick=tick,count=0))
            issue.update(last_tick=tick, count=issue["count"]+1)


def _sample(report, actor, tick, parents):
    p = actor.get("xyz")
    if not isinstance(p,(list,tuple)) or len(p)!=55 or not all(_vector(x,3) for x in p):
        raise ValueError("Expected 55 world XYZ joints")
    raw = actor.get("local_xyzw")
    if raw is not None:
        if not isinstance(raw,(list,tuple)) or len(raw)!=55:
            raise ValueError("Expected 55 parent-local XYZW rotations")
        quats = [*raw,actor.get("rotation")]
        if any(not _vector(q,4) or abs(math.hypot(*q)-1)>1e-5 for q in quats):
            raise ValueError("Non-unit or missing XYZW rotation")
        local = [_unit(q) for q in raw]
        rotation = _unit(quats[-1])
        down = _world_axis(local,rotation,parents,3,(0.,-1.,0.))
    else:
        report["missing_rotation_samples"] += 1
    for side,a,h in (("left",10,47),("right",29,51)):
        def add(name, value, limits=None):
            _record(report, side+"_"+name, value, tick, limits)
        humerus = _unit(_sub(p[a+1],p[a]))
        forearm = _unit(_sub(p[a+2],p[a+1]))
        elbow = _angle(humerus, forearm)
        if raw is not None:
            axis = _world_axis(local, rotation, parents, a, (-1., 0., 0.))
            if _dot(_cross(humerus, forearm), axis) < 0:
                elbow = -elbow
        add("elbow_flex_deg", elbow, ELBOW)
        dev,bend,amount,excess = _wrist(p,a+2)
        add("wrist_deviation_deg",dev,DEVIATION)
        add("wrist_bend_deg",bend,BEND)
        add("wrist_ratio",amount)
        add("wrist_excess_deg",excess,(0.,0.))
        thigh = _unit(_sub(p[h+1],p[h]))
        shin = _unit(_sub(p[h+2],p[h+1]))
        flex = _angle(thigh,shin)
        if raw is not None:
            add("shoulder_swing_deg",_angle(down,humerus),SHOULDER)
            axis = _world_axis(local,rotation,parents,h,(1.,0.,0.))
            normal = _cross(thigh,shin)
            length = math.hypot(*normal)
            alignment = _dot(normal,axis)/length if length>1e-7 else 0.
            add("knee_axis_cos",alignment)
            # Preserve the actual XYZ bend magnitude. A weakly aligned hinge
            # normal cannot establish direction or justify an extension pass.
            if abs(alignment)<.5:
                report["uncertain_knee_sign"][side] += 1
            elif alignment<0:
                flex = -flex
        add("knee_flex_deg",flex,KNEE)
    report["samples"] += 1


def audit_limits(frames, routes, parents, hz=60):
    """Return {actor_id: {pass, complete, ranges, violations, ...}}."""
    if type(hz) not in (int,float) or not math.isfinite(hz) or hz<=0:
        raise ValueError("Expected positive finite Hz")
    if (not isinstance(parents,(list,tuple)) or len(parents)!=55 or parents[0] not in (None,-1)
            or any(type(p) is not int or not 0<=p<j for j,p in enumerate(parents[1:],1))
            or any(parents[j]!=j-1 for j in (1,2,3,11,12,30,31,48,49,52,53))
            or parents[47]!=0 or parents[51]!=0):
        raise ValueError("Expected native 55-joint hierarchy")
    result = {}
    for route in routes:
        key = route.get("id") if isinstance(route,dict) else None
        if not isinstance(key,str) or not key or key in result:
            raise ValueError("Missing or duplicate route id")
        result[key] = dict(samples=0,tolerance_deg=TOL,ranges={},violations={},
                           missing_rotation_samples=0,uncertain_knee_sign=dict(left=0,right=0))
    last = None
    for frame in frames:
        t = frame.get("tick")
        if type(t) is not int or (last is not None and t!=last+1):
            raise ValueError("Expected consecutive integer ticks")
        seen = set()
        for actor in frame.get("people",()):
            key = actor.get("id")
            if not isinstance(key,str) or key not in result or key in seen:
                raise ValueError(f"Unknown or duplicate actor at tick {t}")
            seen.add(key)
            try:
                _sample(result[key],actor,t,parents)
            except ValueError as e:
                raise ValueError(f"{key} tick {t}: {e}") from e
        if seen != result.keys():
            raise ValueError(f"Incomplete ensemble at tick {t}")
        last = t
    if last is None or not result:
        raise ValueError("No poses to audit")
    for r in result.values():
        r["complete"] = not r["missing_rotation_samples"] and not any(r["uncertain_knee_sign"].values())
        r["pass"] = r["complete"] and not r["violations"]
    return result

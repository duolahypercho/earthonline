# SPDX-License-Identifier: Apache-2.0
"""Inspect native ensemble gait wraps. No capture, playback or resampling.

Coordinates and contact points are world metres. Only the commanded origin
is subtracted for body motion. loop_ticks=[a,N] plays [a,a+N), with the real
sample at a+N required as an independent witness. No pose registration.
"""
import math
from statistics import median

import studio_observed


_BODY = (0, *range(1, 6), *range(9, 55))  # EO 55: omit jaw and both eyes
_GAIT = (0, *range(47, 55))
_KNEE = 52  # RightLeg
_LODS = ("lod0", "lod1")


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def _angle(a, b):
    # Relative rotations are already in parent space. Ignore q <-> -q flips.
    cosine = abs(sum(x*y for x, y in zip(a, b, strict=True))) / (math.hypot(*a)*math.hypot(*b))
    return math.degrees(2*math.acos(min(1., cosine)))


def _metric(report, name, value, tick, limit=None, **where):
    peaks = report["metrics"]
    if name not in peaks or value > peaks[name]["value"]:
        peaks[name] = dict(value=value, tick=tick, **where)
        if limit is not None:
            peaks[name]["limit"] = limit
    strict = name.startswith(("lod0_", "lod1_")) and name.endswith("_mm")
    if limit is not None and (value > limit or (strict and value == limit)):
        report["issues"].setdefault(name, tick)


def _action(route, samples, ticks):
    listen = route.get("listen")
    for t in ticks:
        p = samples[t]
        u = p.get("upper") or route.get("upper")
        if (p.get("partner") is not None or (listen and listen[1] <= t <= listen[2])
                or (u and u.get("weight", 1) > 0 and u.get("start_tick", 0) <= t <= u.get("end_tick", t))):
            return True
    return False


def _outside(route, samples, first, last):
    """Eligibility uses authored transitions, never the quality of the splice."""
    if first < 0 or last >= len(samples):
        return "incomplete"
    if first < route.get("start", -1) + route.get("ramp", 0):
        return "entry"
    stop = route.get("stop")
    resume = route.get("resume")
    if stop and last > stop[0] and (resume is None or first < resume + route.get("ramp", 0)):
        return "stop_or_restart"
    frame_range = samples[first:last+1]
    if any(p.get("blocked") or p.get("barrier_hit") or p.get("barrier") is True for p in frame_range):
        return "blocked"
    if max(p["speed"] for p in frame_range) <= .08:
        return "idle"
    if any(p.get("weight", 1.) < .9999 for p in frame_range):
        return "blended"
    return None


def _contacts(report, previous, current, t, offset, *, closure=False):
    # A seam maps current into the preceding cycle's world frame. An ID is
    # meaningful only within its own mesh, level, side and actor.
    for lod in _LODS:
        a, b = (p["soles"][lod] for p in (previous, current))
        if a.get("mesh_id") != b.get("mesh_id") or a.get("vertex_set_sha256") != b.get("vertex_set_sha256"):
            raise ValueError(f"changed {lod} shoe mesh at tick {t}")
        for m, tick in ((a, t if closure else t-1), (b, t)):
            if len(m["low_m"])!=2 or len(m["touching"])!=2 or not all(map(math.isfinite,m["low_m"])):
                raise ValueError(f"invalid {lod} support at {tick}")
            if not any(m["touching"]):
                report["issues"].setdefault("missing_support_"+lod, tick)
            if any(bool(points)!=(gap<=1e-5) for points,gap in zip(m["touching"],m["low_m"])):
                report["issues"].setdefault("contact_mismatch_"+lod, tick)
            error = abs(min(m["low_m"]))
            for points, low in zip(m["touching"], m["low_m"]):
                if not points:
                    continue
                if any(len(p) != 3 or not all(map(math.isfinite, p)) for _, p in points):
                    raise ValueError(f"invalid {lod} contact at {tick}")
                height = min(p[1] for _, p in points)
                if abs(height - low) > 1e-5 or any(p[1] > 1e-5 for _, p in points):
                    report["issues"].setdefault("contact_mismatch_"+lod, tick)
                error = max(error, -height)
            _metric(report, lod+"_floor_mm", error*1000, tick, .1)
        for side in range(2):
            left, right = (dict(m["touching"][side]) for m in (a, b))
            if closure and bool(left) != bool(right):
                report["issues"].setdefault("closure_support_"+lod, t)
            shared = left.keys() & right.keys()
            if left and right and not shared:
                report["unverified"][lod] += 1
                if closure:
                    report["issues"].setdefault("closure_ids_"+lod, t)
            for uid in shared:
                d = _sub(_sub(left[uid], right[uid]), offset)
                key = lod+("_closure_mm" if closure else "_drift_mm")
                _metric(report, key, 1000*math.hypot(*d), t, 1., side=side, vertex=uid)


def _window(data, route, report, t, hz, start=None):
    """Compare the seam with adjacent uninterrupted motion at native cadence."""
    splice = start is not None
    n = t-start if splice else len(data)
    lo = max(0, t-min(6, n))
    hi = t+min(4, n-1) if splice else min(t+4, len(data)-1)
    index = lambda k: start+k-t if splice and k >= t else k
    frames = {k:data[index(k)] for k in range(lo, hi+1)}
    # An explicitly authored replay always claims the whole moving body.
    # At an ordinary gait wrap a greeting has its own clock.
    actions = not splice and _action(route, data, [index(k) for k in frames]+[t])
    joints = _GAIT if actions else _BODY
    if actions:
        report["gait_only_ticks"].append(t)
    zero = (0., 0., 0.)
    offset = _sub(data[t]["origin"], frames[t]["origin"]) if splice else zero
    if splice:
        a, b = frames[t], data[t]
        report.update(translation_m=offset, scope="gait" if actions else "body")
        # Compare stitched successor with the real continuation, after the
        # known route translation. Preserve measured pelvis motion and yaw.
        _metric(report, "closure_phase", abs(math.remainder(a["phase"]-b["phase"], 1)), t, .001)
        _metric(report, "closure_speed_m_s", abs(a["speed"]-b["speed"]), t, .01)
        _metric(report, "closure_instance_deg", _angle(a["rotation"], b["rotation"]), t, 1.)
        _metric(report, "closure_root_mm",
                1000*math.dist(_sub(b["position_scale"][:3], a["position_scale"][:3]), offset), t, 1.)
        for j in joints:
            _metric(report, "closure_mm", 1000*math.dist(_sub(b["xyz"][j], a["xyz"][j]), offset),
                    t, 5., joint=j)
            _metric(report, "closure_deg", _angle(a["local_xyzw"][j], b["local_xyzw"][j]),
                    t, 3., joint=j)
        _contacts(report, b, a, t, offset, closure=True)
    # Use raw adjacent phase increments to detect discontinuities in the
    # command itself. A real stride is not generally an integer number of ticks.
    steps = {}
    for k in range(lo+1, hi+1):
        a,b = frames[k-1],frames[k]
        steps[k] = (b["phase"]-a["phase"]) % 1.
    ref_phase = median(v for k,v in steps.items() if k!=t)
    root_steps, velocities = {}, {}
    anchors = {}
    for k,p in frames.items():
        shift = offset if k>=t else zero
        continuing = {}
        for lod in _LODS:
            for side,points in enumerate(p["soles"][lod]["touching"]):
                for uid,pos in points:
                    if len(pos)!=3 or not all(map(math.isfinite,pos)):
                        raise ValueError(f"invalid contact at {k}")
                    ref=(lod,side,uid)
                    world=tuple(x+d for x,d in zip(pos,shift))
                    since,base=anchors.get(ref,(k,world))
                    continuing[ref]=(since,base)
                    if since<t<=k:
                        _metric(report,lod+"_anchored_mm",1000*math.dist(base,world),k,1.,side=side,vertex=uid)
        anchors=continuing
    for k in range(lo+1, hi+1):
        a,b=frames[k-1],frames[k]
        shift = offset if k==t else zero
        delta = _sub(b["origin"], a["origin"])
        travel = tuple(v+w for v,w in zip(delta,shift))
        root_steps[k] = travel
        velocities[k] = {j:_sub(_sub(b["xyz"][j], a["xyz"][j]), delta) for j in joints}
        if k<t-1:
            continue
        # Constant-speed scripts use the neighboring cadence. Recorded
        # encounters can brake mid-stride. Verify those commands against the
        # actual input tape, retaining the same residual limits and every
        # post-wrap body and shoe test.
        phase, dv, d2 = ref_phase, 0., zero
        if route.get("observed") is not None:
            phase, dv, d2 = studio_observed.window(route, frames, k, hz, report["recording"]["stride_m"])
            _metric(report, "requested_speed_change_m_s", abs(dv), k)
            if d2 is not None:
                _metric(report, "requested_command_d2_mm", 1000*math.hypot(*d2), k)
        _metric(report, "phase_error", abs(steps[k]-phase), k, .001)
        _metric(report, "speed_change_m_s", abs(b["speed"]-a["speed"]-dv), k, .01)
        _metric(report, "travel_error_mm", 1000*abs(math.hypot(*travel)-b["speed"]/hz), k, .5)
        if k-1 in root_steps:
            _metric(report, "command_d2_mm", 1000*math.dist(_sub(travel, root_steps[k-1]), d2), k, .5)
        _metric(report, "instance_deg_s", hz*_angle(a["rotation"],b["rotation"]), k, 900.)
        for j,v in velocities[k].items():
            _metric(report, "body_step_mm", 1000*math.hypot(*v), k, 100.*60/hz, joint=j)
            _metric(report, "world_step_mm", 1000*math.hypot(*(x+y for x,y in zip(v,travel))), k, joint=j)
            _metric(report, "local_deg_s", hz*_angle(a["local_xyzw"][j],b["local_xyzw"][j]),
                    k, 900., joint=j)
        _contacts(report,a,b,k,shift)
    for j in joints:
        acc = {k:1000*math.dist(v[j], velocities[k-1][j]) for k,v in velocities.items() if k-1 in velocities}
        reference = [x for k,x in acc.items() if k<t or k>t+1]
        for k,mm in acc.items():
            if k<t:
                continue
            _metric(report, "body_d2_mm", mm, k, joint=j)
            if j==_KNEE and 1<=k-t<=4:
                _metric(report, "right_knee_post_mm", mm, k, 30.*(60/hz)**2, joint=j)
            if k<=t+1 and reference:
                excess = max(0.,mm-max(reference))
                _metric(report, "seam_excess_d2_mm", excess, k, 30.*(60/hz)**2, joint=j)


def _report():
    return dict(metrics={}, issues={}, gait_only_ticks=[], unverified={level:0 for level in _LODS})


def audit_cycles(frames, routes, parents, hz=60):
    """Return per-ID results. No observed cruise wrap is explicitly untested.

    A pass without coverage means no detected failure, never proof of a loop.
    Ineligible explicit replays fail closed. Malformed data raises ValueError.
    Tick numbers on the replay timeline continue forward across the join.
    """
    if (not frames or not routes or not math.isfinite(hz) or hz<=0 or len(parents)!=55
            or any(not 0<=p<i for i,p in enumerate(parents) if i)
            or len({r["id"] for r in routes})!=len(routes)):
        raise ValueError("expected a nonempty 55-joint ensemble with unique route IDs")
    if any(f["tick"]!=t or len(f["people"])!=len(routes) for t,f in enumerate(frames)):
        raise ValueError("missing native tick or person")
    result={}
    for i,route in enumerate(routes):
        key=route["id"]
        data=[f["people"][i] for f in frames]
        for t,p in enumerate(data):
            if (p["id"]!=key or not 0<=p["phase"]<1 or not math.isfinite(p["speed"])
                    or any(p.get(field)!=data[0].get(field) for field in ("key","model"))
                    or len(p["position_scale"])!=4 or not all(map(math.isfinite,p["position_scale"]))
                    or len(p["xyz"])!=55 or len(p["local_xyzw"])!=55
                    or any(len(q)!=4 or not .999<=math.hypot(*q)<=1.001
                           for q in (*p["local_xyzw"],p["rotation"]))
                    or any(len(v)!=3 or not all(map(math.isfinite,v)) for v in (*p["xyz"],p["origin"]))):
                raise ValueError(f"bad pose for {key} at {t}")
        wraps=[t for t in range(1,len(data)) if data[t-1]["phase"]-data[t]["phase"]>.5]
        row=_report()
        recorded = studio_observed.validate(routes, i, data, hz)
        if recorded is not None:
            row["recording"] = recorded
        row.update(observed=bool(wraps),wrap_ticks=wraps,cruise_ticks=[],excluded=[],replay=None)
        for t in wraps:
            reason=_outside(route,data,max(0,t-2),min(t+4,len(data)-1))
            if t<2 or t+4>=len(data):
                reason=reason or "incomplete"
            if reason:
                row["excluded"].append(dict(tick=t,reason=reason))
            else:
                row["cruise_ticks"].append(t)
                _window(data,route,row,t,hz)
        row["tested"]=bool(row["cruise_ticks"])
        row["pass"]=not row["issues"]
        if route.get("loop_ticks") is not None:
            start,period=route["loop_ticks"]
            if not all(type(x) is int for x in (start,period)) or start<0 or period<5:
                raise ValueError("loop_ticks requires a nonnegative start and at least five ticks")
            end=start+period
            replay=_report()
            reason=_outside(route,data,start,end)
            replay.update(start=start,period=period,end=end,tested=not reason,reason=reason)
            if not reason:
                _window(data,route,replay,end,hz,start)
            replay["pass"]=not reason and not replay["issues"]
            row["replay"]=replay
            row["pass"] &= replay["pass"]
        result[key]=row
    return result


if __name__=="__main__":
    from copy import deepcopy
    import unittest

    class CycleTests(unittest.TestCase):
        def setUp(self):
            self.parents=[None]+list(range(54))
            self.route=dict(id="walker",loop_ticks=[0,20])
            self.frames=[]
            for t in range(45):
                # One stride per 20 ticks. Alternating stationary contacts.
                x=.01*t
                foot=(t+5)//10
                sole=dict(low_m=[.03,.03],touching=[[],[]])
                sole["low_m"][foot%2]=0.
                sole["touching"][foot%2].append([4,[.1*foot,0.,0.]])
                person=dict(id="walker", phase=(t%20)/20, speed=.6, origin=[x,0,0],
                            position_scale=[x,0,0,1], rotation=[0,0,0,1],
                            xyz=[[x,1,0] for _ in range(55)], local_xyzw=[[0,0,0,1] for _ in range(55)],
                            soles={level:deepcopy(sole) for level in _LODS})
                self.frames.append(dict(tick=t,people=[person]))

        def audit(self):
            return audit_cycles(self.frames,[self.route],self.parents)["walker"]

        def test_closed_translation_and_face(self):
            p=self.frames[0]["people"][0]
            p["local_xyzw"][3][-1]=-1
            p["local_xyzw"][7]=[1,0,0,0]
            row=self.audit()
            self.assertEqual(row["cruise_ticks"],[20,40])
            self.assertTrue(row["pass"])
            self.assertLess(row["replay"]["metrics"]["lod1_anchored_mm"]["value"],1e-6)

        def test_actual_successor(self):
            self.frames[0]["people"][0]["xyz"][0][1]+=.01
            row=self.audit()
            self.assertFalse(row["pass"])
            self.assertEqual(row["replay"]["issues"]["closure_mm"],20)

        def test_knee_and_stance(self):
            p=self.frames[22]["people"][0]
            p["xyz"][_KNEE][1]+=.035
            p["soles"]["lod1"]["touching"][0][0][1][0]+=.002
            issues=self.audit()["issues"]
            self.assertIn("right_knee_post_mm",issues)
            self.assertIn("lod1_drift_mm",issues)

        def test_gesture_and_stop(self):
            self.route["listen"]=[1,0,3]
            self.frames[0]["people"][0]["xyz"][12][1]+=.25
            self.assertEqual(self.audit()["replay"]["scope"],"body")
            self.assertFalse(self.audit()["pass"])
            self.route["stop"]=[14,8]
            self.assertFalse(self.audit()["replay"]["tested"])

        def test_idle_is_untested(self):
            del self.route["loop_ticks"]
            for f in self.frames:
                f["people"][0].update(phase=.1,speed=0.)
            row=self.audit()
            self.assertFalse(row["observed"] or row["tested"])

        def test_replay_requires_true_successor(self):
            self.route["loop_ticks"]=[25,20]
            row=self.audit()
            self.assertFalse(row["pass"])
            self.assertEqual(row["replay"]["reason"],"incomplete")

        def test_no_lod1_contact(self):
            self.frames[20]["people"][0]["soles"]["lod1"]=dict(low_m=[.002,.01],touching=[[],[]])
            row=self.audit()
            self.assertEqual(row["issues"]["missing_support_lod1"],20)
            self.assertNotIn("missing_support_lod0",row["issues"])

        def test_cumulative_stance_slip(self):
            for t,f in enumerate(self.frames[17:25]):
                f["people"][0]["soles"]["lod0"]["touching"][0][0][1][0]+=.00023*t
            row=self.audit()
            self.assertIn("lod0_anchored_mm",row["issues"])
            self.assertNotIn("lod0_drift_mm",row["issues"])
            self.assertNotIn("lod1_anchored_mm",row["issues"])

    unittest.main()

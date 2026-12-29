# SPDX-License-Identifier: Apache-2.0
"""Review repeated footfall timing in a native ensemble. Run with -B for self-checks."""
from itertools import combinations
import math


def _contact(person):
    """Left/right sole and heel near the surface. Any LOD disagreement breaks the run."""
    try:
        def flags(lod):
            sole = person["soles"][lod]
            values = [sole[k] for k in ("low_m", "heel_low_m")]
            if any(len(v) != 2 or any(type(x) not in (int, float) or not math.isfinite(x)
                                     for x in v) for v in values):
                return None
            return tuple((s <= .003, h <= .003) for s, h in zip(*values))
        a = flags("lod0")
        if a == flags("lod1") and a and all(s or not h for s, h in a):
            return a
    except (TypeError, KeyError):
        pass
    return None


def _events(track, a, b):
    # Each landing needs observed swing. A heel rock on a planted toe is not a step.
    out = []
    for j, side in enumerate("LR"):
        air = 0
        for t in range(a, b):
            if not track[t][j][0]:
                air += 1
                continue
            if air >= 6:
                h = t
                while h < b and track[h][j] == (True, False):
                    h += 1
                heel = h if h < b and track[h][j][1] else None
                out.append((t, heel, side))
            air = 0
    return sorted(out, key=lambda item: item[0])


def _runs(left, right, channel):
    """Match consecutive alternating events once. Never skip an intervening landing."""
    i = j = 0
    run = []
    while i < len(left) and j < len(right):
        x, y = left[i][channel], right[j][channel]
        if x is None or y is None or abs(x-y) > 2:
            if run:
                yield tuple(run)
                run = []
            if x is None or (y is not None and x < y):
                i += 1
            else:
                j += 1
            continue
        sides = left[i][2] + right[j][2]
        if run and (x <= run[-1][0] or y <= run[-1][1]
                    or any(u == v for u, v in zip(sides, run[-1][2]))):
            yield tuple(run)
            run = []
        run.append((x, y, sides))
        i += 1
        j += 1
    if run:
        yield tuple(run)


def audit(ensemble):
    """Use already loaded JSON. Invalid or unmeasured evidence never certifies independence."""
    result = dict(review_only=True, attention=[], short=[], measured=False)
    try:
        frames = ensemble["frames"]
        if ensemble["hz"] != 60 or not frames or len(frames[0]["people"]) < 2:
            raise ValueError("expected a 60 Hz ensemble")
        tracks, previous, gaps = {}, {}, {}
        for t, frame in enumerate(frames):
            if type(frame["tick"]) is not int or frame["tick"] != t:
                raise ValueError(f"expected consecutive tick {t}")
            members = frame["people"]
            ids = [(p["id"], p["key"], p["model"], p.get("bind_sha256")) for p in members]
            if t == 0:
                if (any(not isinstance(name, str) or not name or type(key) is not int
                        or type(model) is not int for name, key, model, _ in ids)
                        or any(len({v[j] for v in ids}) != len(ids) for j in range(3))
                        or ensemble.get("models", [v[2] for v in ids]) != [v[2] for v in ids]):
                    raise ValueError("invalid or duplicate cast identity")
                cast = ids
            if ids != cast:
                raise ValueError(f"changed cast at tick {t}")
            for p in members:
                name, speed, origin = p["id"], p["speed"], p["origin"]
                if (type(speed) not in (int, float) or not math.isfinite(speed) or speed < 0
                        or len(origin) != 3 or not all(map(math.isfinite, origin))):
                    raise ValueError(f"bad route at tick {t}")
                pos = origin[0], origin[2]
                walking = (speed >= .6 and not p.get("paused") and not frame.get("paused")
                           and (not t or math.dist(pos, previous[name]) > 1e-6))
                previous[name] = pos
                row = _contact(p) if walking else None
                if walking and row is None:
                    gaps[name] = gaps.get(name, 0) + 1
                tracks.setdefault(name, []).append(row)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        result["invalid"] = str(exc)
        return result

    result.update(hz=60, lod_missing_or_disagree_ticks=gaps,
                  rule=">=4 alternating onsets within 2 ticks, both moving >=0.60 m/s, both LODs <=3 mm after >=6 clear sole ticks",
                  evidence="[tick A, tick B, sides AB]. Short lists the longest 1-3 hit observation per pair without a longer run.")
    for first, second in combinations(tracks, 2):
        x, y = tracks[first], tracks[second]
        runs = {}
        start = 0
        for end in range(len(x)+1):
            if end < len(x) and x[end] and y[end]:
                continue
            if end-start >= 7:
                l, r = _events(x, start, end), _events(y, start, end)
                if l and r:
                    result["measured"] = True
                for channel, kind in enumerate(("sole", "heel")):
                    for run in _runs(l, r, channel):
                        runs.setdefault(run, []).append(kind)
            start = end+1
        if not runs:
            continue
        best = max(runs, key=len)
        for run, kinds in runs.items():
            if len(run) < 4 and (len(best) >= 4 or run != best):
                continue
            sides = run[0][2]
            bucket = "attention" if len(run) >= 4 else "short"
            result[bucket].append(dict(pair=[first, second], channels=kinds, count=len(run),
                                       relation="same" if sides[0] == sides[1] else "opposite",
                                       onsets=list(run)))
    return result


# Supplemental engineering bound on a three-sample, 60 Hz world-space
# second difference. Keep checking in swing, through contact loss and at cuts.
FOOT_D2_MM = 50.


def displacement_passed(report):
    """Older reports already contain these three peaks, even without foot_changes."""
    if not report or report.get("passed") is not True or report.get("complete") is not True:
        return False
    for k, cap in (("knees", 30.), ("ankles", FOOT_D2_MM), ("toes", FOOT_D2_MM)):
        value = (report.get("peak", {}).get(k) or {}).get("mm")
        if type(value) not in (int, float) or not 0. <= value <= cap:
            return False
    return not report.get("knee_changes") and not report.get("foot_changes")


def player_cuts(data, slot, routed=False):
    """Remove route travel for the same all-joint cut test as a solo Player."""
    from studio_stride import SeamAudit
    class RouteSeams(SeamAudit):
        # Real baked idle frames are not hero database matches. Keep the original
        # seam audit and include every switch into or out of this separate source.
        def _marker(self, frame):
            if "rest" not in frame:
                return super()._marker(frame)
            item = frame["rest"]
            return dict(idle=item["loop"], frame=item["frame"])

        def _join(self, a, b):
            if "idle" in a or "idle" in b:
                return a.get("idle") != b.get("idle") or not 0. < b["frame"]-a["frame"] <= 3.
            return super()._join(a,b)

    audit = (RouteSeams if routed else SeamAudit)(player=True)
    for frame in data["frames"]:
        p = frame["people"][slot]
        joints = [dict(name=name, xyz=[x-o for x,o in zip(point, p["origin"], strict=True)])
                  for name, point in zip(data["names"], p["xyz"], strict=True)]
        proof = p["player"]
        sample = dict(tick=frame["tick"], hz=data["hz"], joints=joints)
        if routed and proof["regime"] == "Idle":
            sample["rest"] = proof["idle_input"]
        else:
            sample["matched"] = proof["matched"]
        audit.sample(sample)
    issues = []
    report = audit.finish(issues)
    # Keep every offending joint at each measured cut, including a second
    # limb hidden by the worst joint in the concise individual summary.
    violations = []
    for event in report["events"]:
        if event["peak"] is None:
            continue
        for j, name in enumerate(data["names"]):
            ref = max(audit.d2[k][j] for k in event["reference"])
            t = max(event["centres"], key=lambda k: audit.d2[k][j])
            value = audit.d2[t][j]
            if value-ref > report["limit_mm"]:
                violations.append(dict(join=event["tick"], tick=t, index=j, joint=name,
                                       d2_mm=value, reference_mm=ref, excess_mm=value-ref))
    return dict(report, issues=issues, violations=violations)


"""Peak change of 60 Hz displacement and the affected interval."""
def peaks(names, samples):
    if len(names) != 55 or names[48] != "LeftLeg" or names[52] != "RightLeg":
        raise ValueError("Need the native fitted joint order")
    ranges = dict(hips=(0,), spine=(1, 2, 3), head=(4, 5), face=(6, 7, 8), shoulders=(9, 10, 28, 29),
                  elbows=(11, 30), wrists=(12, 31), fingers=(*range(13, 28), *range(32, 47)),
                  thighs=(47, 51), knees=(48, 52), ankles=(49, 53), toes=(50, 54))
    worst = {k: None for k in ranges}
    highest = {}
    faults, foot_faults = [], []
    previous = velocity = None
    for t, sample in enumerate(samples):
        x = sample["xyz"]
        if len(x) != 55 or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in x):
            raise ValueError(f"Missing final pose at tick {t}")
        if previous is not None:
            v = [(a[0]-b[0], a[1]-b[1], a[2]-b[2]) for a, b in zip(x, previous)]
            if velocity is not None:
                for key, indices in ranges.items():
                    for i in indices:
                        change = math.dist(v[i], velocity[i])*1000.
                        if change > highest.get(key, -1):
                            highest[key] = change
                            worst[key] = dict(tick=t-1, joint=names[i], mm=change)
                        if key == "knees" and change > 30.:
                            faults.append(dict(tick=t-1, joint=names[i], mm=change))
                        if key in ("ankles", "toes") and change > FOOT_D2_MM:
                            foot_faults.append(dict(tick=t-1, joint=names[i], mm=change))
            velocity = v
        previous = x
    return dict(peak=worst, knee_changes=faults, foot_changes=foot_faults,
                foot_limit_mm=FOOT_D2_MM, complete=bool(highest),
                passed=bool(highest) and not faults and not foot_faults)


# Additional engineering check at 60 Hz. Only double support on a
# stationary route qualifies. An independent head turn is not a body shift.
STANCE_MM = 8.


def _support_complete(row):
    return (row.get("displacement_change", {}).get("complete") is True
            and row.get("contact_pass") is True
            and all(row.get("rolling", {}).get(lod, {}).get(k) is True
                    for lod in ("lod0", "lod1") for k in ("complete", "pass")))


def stationary_transfer(samples, hips, head, row):
    """Use material intervals already checked on every native tick by measure()."""
    n = len(samples)
    report = dict(frames=n, hz=60, limit_mm=STANCE_MM, windows=0, tested=False,
                  peak=None, issues=[], complete=False, passed=False)
    if n < 3 or n != row.get("poses") or not _support_complete(row):
        report["issues"].append("Incomplete motion or continuous support evidence")
        return report
    previous = velocity = None
    for tick, p in enumerate(samples):
        speed, origin, position = p["speed"], p["origin"], p["position_scale"]
        if (len(origin) != 3 or len(position) != 4 or type(speed) not in (float,int)
                or not all(map(math.isfinite, (speed,*origin,*position))) or speed < 0.):
            raise ValueError(f"Invalid stance transform at tick {tick}")
        # Both loaded patches have already passed native height, material,
        # rolling pivot and slip checks. A material change need not break contact.
        loaded = all(all(p["soles"][lod]["touching"]) for lod in ("lod0","lod1"))
        if speed > 1e-6 or not loaded:
            previous = velocity = None
            continue
        if previous is None or math.dist(origin, mark) > 1e-6 or math.dist(position[:3], root) > 1e-6:
            start, mark, root = tick, origin, position[:3]
            previous = velocity = None
        points = p["xyz"][hips], p["xyz"][head]
        if previous is not None:
            step = [tuple(1000.*(v-u) for u,v in zip(a,b,strict=True))
                    for a,b in zip(previous,points)]
            if velocity is not None:
                hip, crown = [tuple(v-u for u,v in zip(a,b)) for a,b in zip(velocity, step)]
                hm, cm = math.hypot(*hip), math.hypot(*crown)
                # Smaller positive projection of the two world second differences.
                mm = max(0., sum(x*y for x,y in zip(hip,crown))/max(1e-12,hm,cm))
                if not all(map(math.isfinite, (hm, cm, mm))):
                    raise ValueError("Non-finite stance displacement")
                report["windows"] += 1
                event = dict(tick=tick-1, since=start, mm=mm, hips_mm=hm, head_mm=cm)
                if report["peak"] is None or mm > report["peak"]["mm"]:
                    report["peak"] = event
                if mm > STANCE_MM:
                    report["issues"].append(event)
            velocity = step
        previous = points
    report.update(complete=True, tested=report["windows"]>0, passed=not report["issues"])
    return report


def stationary_passed(row):
    """Archived reports need measure() on their raw 60 Hz rehearsal before filming."""
    s = row.get("stationary_transfer")
    if not (isinstance(s, dict) and s.get("complete") is True and s.get("passed") is True
            and s.get("hz") == 60 and s.get("issues") == [] and s.get("limit_mm") == STANCE_MM
            and type(row.get("poses")) is int and s.get("frames") == row["poses"] >= 3
            and type(s.get("windows")) is int and 0 <= s["windows"] <= row["poses"]-2
            and s.get("tested") is bool(s["windows"]) and "peak" in s and _support_complete(row)):
        return False
    peak = s["peak"]
    if not s["windows"]:
        return peak is None
    return (isinstance(peak, dict) and type(peak.get("tick")) is int
            and 1 <= peak["tick"] < row["poses"]-1
            and type(peak.get("mm")) in (float,int) and 0. <= peak["mm"] <= STANCE_MM)


def test_stationary_transfer():
    def trial(shift=.005, gaze=None, gap=False, moving=False):
        clips = []
        for i in range(5):
            soles = {key:dict(touching=[[i+1], [i+2]]) for key in ("lod0","lod1")}
            if gap and i == 2:
                soles["lod1"]["touching"][1] = []
            h = shift if i == 2 else 0.
            g = h if gaze is None else (gaze if i == 2 else 0.)
            origin = [0., 0., i*.01 if moving else 0.]
            clips.append(dict(speed=0., origin=origin, position_scale=origin+[1.],
                              xyz=[(h,1.,0.), (g,1.6,0.)], soles=soles))
        row = dict(poses=5, contact_pass=True, displacement_change=dict(complete=True),
                   rolling={lod:{"pass":True, "complete":True} for lod in ("lod0","lod1")})
        row["stationary_transfer"] = stationary_transfer(clips, 0, 1, row)
        return row

    pulse = trial()["stationary_transfer"]
    assert pulse["windows"] == 3 and not pulse["passed"]
    assert [(x["tick"],x["mm"]) for x in pulse["issues"]] == [(2,10.)]
    assert stationary_passed(trial(.004)) and not stationary_passed(trial(.00401))
    assert stationary_passed(trial(0.,.02)) and stationary_passed(trial(.01,-.01))
    for case in (trial(gap=True), trial(moving=True)):
        assert not case["stationary_transfer"]["tested"] and stationary_passed(case)
    prior = trial(0.)
    del prior["stationary_transfer"]
    assert not stationary_passed(prior)
    partial = trial(0.)
    partial["rolling"]["lod1"]["complete"] = False
    assert not stationary_passed(partial)


def test_displacements():
    names = [f"j{i}" for i in range(55)]
    names[48], names[52] = "LeftLeg", "RightLeg"

    def trial(joint=None):
        for t in range(19):
            yield {"xyz": [(0., .017 if (i == joint and t == 14) else 0., .02*t)
                            for i in range(55)]}

    assert peaks(names, trial())["passed"]
    assert not peaks(names, list(trial())[:2])["complete"]
    for j in (48, 52):
        result = peaks(names, trial(j))
        assert not result["passed"]
        assert result["knee_changes"] == [dict(tick=14, joint=names[j], mm=34.)]
    assert peaks(names, trial(31))["peak"]["wrists"]["tick"] == 14
    try:
        peaks(names, [{"xyz": [(0.,0.,0.)]*54}])
    except ValueError:
        pass
    else:
        raise AssertionError("missing foot accepted")


def test_foot_and_player_changes():
    names = [f"j{i}" for i in range(55)]
    names[48:51] = ["LeftLeg", "LeftFoot", "LeftToeBase"]
    names[52:] = ["RightLeg", "RightFoot", "RightToeBase"]
    # A 5-degree shin excursion clears the floor by just 1.71 mm. It
    # passes the 100 mm one-tick travel bound and leaves the knee fixed.
    theta = math.radians(5.)
    pulse = (0., .45*(1.-math.cos(theta)), -.45*math.sin(theta))
    for j in (49, 50, 53, 54):
        samples = [{"xyz": [(0.,0.,0.)]*55} for _ in range(7)]
        samples[3]["xyz"][j] = pulse
        out = peaks(names, samples)
        fault, = out["foot_changes"]
        assert not displacement_passed(out) and not out["passed"] and not out["knee_changes"]
        assert fault["tick"] == 3 and fault["joint"] == names[j] and 78.5 < fault["mm"] < 78.6
        archived = dict(out, passed=True)
        del archived["foot_changes"]
        assert not displacement_passed(archived)

    def cut(advance, tick=8, pop=False):
        data = dict(names=names, hz=60, frames=[])
        for t in range(18):
            src = 10. + t + (advance-1. if t >= tick else 0.)
            mark = dict(clip="walk", mirrored=False, db_frame=src)
            origin = [t*.02, 0., 0.]
            xyz = [origin]*55
            if pop and t == tick:
                for j in (0, 54):
                    xyz[j] = [origin[0], .017, 0.]
            actor = dict(origin=origin, xyz=xyz, player=dict(matched=mark))
            data["frames"].append(dict(tick=t, people=[actor]))
        return player_cuts(data, 0)

    for advance in (.01, 1., 3.):
        assert cut(advance)["observed"] == 0
    for advance in (-3., -1., 0., 3.01):
        out = cut(advance)
        assert out["passed"] and out["tested"] == 1 and out["events"][0]["tick"] == 8
    assert not cut(0., tick=1)["complete"]
    out = cut(-1., pop=True)
    assert not out["passed"] and [v["index"] for v in out["violations"]] == [0,54]


def _check():
    def sample(invert):
        frames = []
        for t in range(100):
            people = []
            for i in range(2):
                heights = [.03, .03]
                for n in range(4):
                    if 10+20*n+2*i <= t < 22+20*n+2*i:
                        heights[(n+i*invert) % 2] = 0.
                soles = {lod: dict(low_m=heights[:], heel_low_m=heights[:]) for lod in ("lod0", "lod1")}
                people.append(dict(id=str(i), key=i, model=i, speed=1., origin=[i, 0., t/60], soles=soles))
            frames.append(dict(tick=t, people=people))
        return dict(hz=60, frames=frames)

    for opposite, label in enumerate(("same", "opposite")):
        data = sample(opposite)
        run, = audit(data)["attention"]
        assert run["count"] == 4 and run["relation"] == label and run["channels"] == ["sole", "heel"]
    for change in ("stop", "paused", "lod", "wrong_tick", "changed_key", "short"):
        data = sample(True)
        frame = data["frames"][45]
        p = frame["people"][0]
        if change == "stop":
            p["speed"] = 0.
        elif change == "paused":
            frame["paused"] = True
        elif change == "lod":
            p["soles"]["lod1"]["low_m"][1] = 0.
        elif change == "wrong_tick":
            frame["tick"] += 1
        elif change == "changed_key":
            p["key"] = 8
        else:
            data["frames"] = data["frames"][:69]
        review = audit(data)
        assert not review["attention"]
        assert ("invalid" in review) == (change in ("wrong_tick", "changed_key"))
        if change == "short":
            assert review["short"][0]["count"] == 3


if __name__ == "__main__":
    _check()
    test_displacements()
    test_foot_and_player_changes()
    test_stationary_transfer()
    print("beat and whole-take movement checks passed")

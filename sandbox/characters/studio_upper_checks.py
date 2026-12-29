# SPDX-License-Identifier: Apache-2.0
"""Check one mixed cast with and without live greetings and nods."""
import math
from pathlib import Path

from studio_group_check import _check_cast, _cuts_passed, _pair_read, require


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(row, n):
    return isinstance(row, list) and len(row) == n and all(_finite(x) for x in row)


def _valid_sample(sample, label):
    require(all(_finite(sample[k]) for k in ("speed", "heading", "phase"))
            and _vector(sample["origin"], 3) and _vector(sample["rotation"], 4)
            and _vector(sample["position_scale"], 4)
            and len(sample["xyz"]) == len(sample["local_xyzw"]) == 55
            and all(_vector(q, 3) for q in sample["xyz"])
            and all(_vector(q, 4) and abs(math.hypot(*q) - 1.) < 1.e-4
                    for q in sample["local_xyzw"]), "Invalid pose " + label)
    for key in ("lod0", "lod1"):
        lod = sample["soles"][key]
        low, touching = lod["low_m"], lod["touching"]
        require(_vector(low, 2) and len(touching) == 2 and any(touching)
                and abs(min(low)) < 0.0001, "Missing support " + label)
        for h, patch in zip(low, touching, strict=True):
            require(isinstance(patch, list) and (h <= 1.e-5) == bool(patch)
                    and all(type(i) is int and i >= 0 and _vector(at, 3) and at[1] <= 1.e-5
                            for i, at in patch)
                    and (not patch or abs(min(p[1] for _, p in patch)-h) < 1.e-5),
                    "Invalid support " + label)


def _nod_pitch(a, b):
    # Twist of the relative rotation about the fitted head's local X.
    # q and -q give the same pitch. Ignore a side look or pure roll.
    i, j, k, l = a
    x, y, z, w = b
    pitch = 2. * math.atan2(l*x - i*w - j*z + k*y, i*x + j*y + k*z + l*w)
    return math.degrees(math.remainder(pitch, 2. * math.pi))


def _composed_pitch(sample):
    # The solved joint rotations are parent-relative. Include the actor
    # transform as well as Hips, Spine, Spine1, Spine2, Neck and Head.
    # The forward axis is +Z. A side glance alone cannot lower it.
    i, j, k, l = sample["rotation"]
    for x, y, z, w in sample["local_xyzw"][:6]:
        i, j, k, l = (l*x + i*w + j*z - k*y, l*y - i*z + j*w + k*x,
                      l*z + i*y - j*x + k*w, l*w - i*x - j*y - k*z)
    norm = i*i + j*j + k*k + l*l
    require(abs(norm-1.) < 0.002, "Invalid head chain")
    return math.degrees(math.asin(max(-1., min(1., 2.*(l*i - j*k)/norm))))


def _reversal(points, peak_only=False):
    # Require travel in both directions over at least four samples on
    # each side. Separate high-hand runs rather than joining across a drop.
    best, at = 0., None
    for i in range(4, len(points)-4):
        t, x = points[i]
        before = [points[k][1] for k in range(i-3)
                  if t-points[k][0] == i-k]
        after = [points[k][1] for k in range(i+4, len(points))
                 if points[k][0]-t == k-i]
        if not before or not after:
            continue
        sweep = min(x-min(before), x-min(after))
        if not peak_only:
            sweep = max(sweep, min(max(before)-x, max(after)-x))
        if sweep > best:
            best, at = sweep, t
    return best, at


def _trace(points, hand, kind, tick, a, b, value):
    if kind == "BriefNod":
        points.append((tick, _composed_pitch(b)-_composed_pitch(a)))
    elif value > 200.:
        # World coordinates already contain the route. Use the elbow as
        # reference so walking across the frame cannot imitate a wave.
        arm = [x-y for x,y in zip(b["xyz"][31], b["xyz"][30], strict=True)]
        if arm[1] > 0.08:
            yaw = math.radians(b["heading"])
            def lateral(v):
                return 1000.*(math.cos(yaw)*v[0] - math.sin(yaw)*v[2])
            points.append((tick, lateral(arm)))
            # An elbow swivel can move the forearm around a stationary hand.
            # Verify the wrist also travels relative to the shoulder.
            reach = [x-y for x,y in zip(b["xyz"][31], b["xyz"][29], strict=True)]
            hand.append((tick, lateral(reach)))


def _shoulder_sweep(sample):
    # The shoulders turn with the chest. A reach fixed to the chest can
    # appear to wave on the route axis even when the arm has no lateral arc.
    xyz = sample["xyz"]
    left, right, wrist = xyz[10], xyz[29], xyz[31]
    span = math.dist(left, right)
    require(math.isfinite(span) and span > 0., "Missing shoulder axis")
    mm = 1000. * sum((x-r)*((l-r)/span) for x,l,r in zip(wrist, left, right, strict=True))
    require(math.isfinite(mm), "Invalid shoulder sweep")
    return mm


def _common_reversal(traces, nod):
    # One actual movement must account for all the measured reversals.
    # Use the same before, turn and return ticks in all three channels.
    rows = {}
    for samples in zip(*traces, strict=True):
        tick = samples[0][0]
        require(all(t == tick for t,_ in samples), "Mismatched gesture samples")
        rows[tick] = tuple(v for _,v in samples)
    best = None
    for tick, centre in rows.items():
        if nod and (centre[0] <= 2. or centre[1] <= 2.):
            continue  # Both the local head and the relative face must dip.
        for direction in ((1,) if nod else (1, -1)):
            def extent(step):
                value, at = 0., None
                other = tick + step
                while other in rows:  # A lowered hand breaks the interval.
                    if abs(tick-other) >= 4:
                        span = min(direction*(x-y) for x,y in zip(centre,rows[other],strict=True))
                        if span > value:
                            value, at = span, other
                    other += step
                return value, at
            before, first = extent(-1)
            after, last = extent(1)
            value = min(before, after)
            if value > (best["value"] if best else 0.):
                best = dict(value=value, tick=tick, before=first, after=last, direction=direction)
    return best


def _compare(base, acted, routes):
    require(base["hz"] == acted["hz"] == 60
            and len(base["frames"]) == len(acted["frames"]) == 361
            and all(base[k] == acted[k] for k in ("fit", "manifest", "models", "names", "parents"))
            and len(base["parents"]) == len(base["names"]) == 55
            and base["names"][0] == "Hips" and base["names"][5] == "Head"
            and base["parents"][1:6] == [0,1,2,3,4]
            and base["names"][10] == "LeftArm"
            and base["names"][29:32] == ["RightArm", "RightForeArm", "RightHand"]
            and base["names"][47:] == [s+b for s in ("Left", "Right")
                                        for b in ("UpLeg", "Leg", "Foot", "ToeBase")],
            "Different source, rig or clock")
    require(len(routes) == 5 and len({r["id"] for r in routes}) == 5, "Expected five actors")
    result = {}
    lower = (0, *range(47, 55))
    for i, r in enumerate(routes):
        who, cue = r["id"], r.get("cue")
        kind = cue["kind"] if cue else "None"
        peak, when, run, longest = 0., None, 0, 0
        points, swing, pivot = [], 0., None
        hand, wave = [], None
        relative, observed = [], []
        shoulder_sweep = acted_dip = common = None
        floor = 200. if kind == "WarmGreet" else 2.
        for tick, (p, q) in enumerate(zip(base["frames"], acted["frames"], strict=True)):
            require(p["tick"] == q["tick"] == tick and len(p["people"]) == len(q["people"]) == 5,
                    f"Missing cast sample at {tick}")
            a, b = p["people"][i], q["people"][i]
            place = f"{who} at {tick}"
            require(a["id"] == b["id"] == who, "Different actor " + place)
            _valid_sample(a, place)
            _valid_sample(b, place)
            if i == 4:
                require(a == b and "player" in a, "Player changed " + place)
                continue
            require(all(a[k] == b[k] for k in (
                "key", "model", "bind_sha256", "origin", "heading", "speed", "phase", "weight",
                "idle", "walk_anim", "gait", "recovery", "walk_transfer", "position_scale", "rotation")),
                "Changed base walk " + place)
            for field in ("local_xyzw", "xyz"):
                require(len(a[field]) == len(b[field]) == 55 and
                        all(a[field][j] == b[field][j] for j in lower),
                        f"Changed lower {field} {place}")
            require(a["soles"] == b["soles"], "Changed tread " + place)
            require(cue and kind in ("WarmGreet", "BriefNod"), "Unexpected cue " + who)
            if tick == cue["begin"]-1:
                require(a["xyz"] == b["xyz"], "Response before the cue " + place)
            if cue["begin"] < tick < cue["end"]:
                value = (1000.*(b["xyz"][31][1] - a["xyz"][31][1]) if kind == "WarmGreet"
                         else _nod_pitch(a["local_xyzw"][5], b["local_xyzw"][5]))
                _trace(points, hand, kind, tick, a, b, value)
                if kind == "BriefNod":
                    relative.append((tick, value))
                    observed.append((tick, _composed_pitch(b)))
                elif points and points[-1][0] == tick:
                    observed.append((tick, _shoulder_sweep(b)))
                run = run+1 if value > floor else 0
                longest = max(run, longest)
                if value > peak:
                    peak, when = value, tick
        if i != 4:
            require(longest >= 3, "Absent response " + who)
            nod = kind == "BriefNod"
            swing, pivot = _reversal(points, nod)
            require(swing > (2. if nod else 20.), "No visible reversal for " + kind + " " + who)
            if nod:
                require(max(v for _,v in points) > 2., "Missing downward nod " + who)
                # A control looking up must not turn a still face into a nod.
                dip, at = _reversal(observed, True)
                require(dip > 2., "No downward and returning head movement " + who)
                acted_dip = dict(degrees=dip, tick=at)
                channels = (relative, points, observed)
            else:
                sweep, turn = _reversal(hand)
                require(sweep > 20., "Missing wrist sweep " + who)
                wave = dict(mm=sweep, tick=turn)
                travel, at = _reversal(observed)
                require(travel > 20., "No wrist reversal across the shoulders " + who)
                shoulder_sweep = dict(mm=travel, tick=at)
                channels = (points, hand, observed)
            common = _common_reversal(channels, nod)
            require(common and common["value"] > (2. if nod else 20.),
                    "No shared gesture reversal " + who)
        result[who] = dict(matched_lower=361, response_ticks=longest, reaction=kind,
                           peak=peak, tick=when, reversal=swing, reversal_tick=pivot, wrist_sweep=wave,
                           shoulder_sweep=shoulder_sweep, acted_dip=acted_dip, common_reversal=common,
                           unit="mm" if kind == "WarmGreet" else "degrees" if kind == "BriefNod" else None)
    return result


def check_upper_pair(control, gestures, expected):
    """After the normal two rehearsal screens, compare the original receipts."""
    left, right = Path(control).resolve(), Path(gestures).resolve()
    require(left != right and left.parent == right.parent, "Choose distinct local rehearsals")
    evidence, hashes = [], []
    for folder, recipe in zip((left, right), expected, strict=True):
        spec, card = _pair_read(folder / "session.json")
        require(spec == recipe and spec["studio_poses_only"]
                and spec["studio_group"]["player_slot"] == 4, "Different cue or route")
        record, digest = _pair_read(folder / "ensemble.json")
        require(_cuts_passed(_check_cast(spec, record)), "Missing matched Player cuts")
        hashes.append(dict(session=card, ensemble=digest))
        evidence.append(record)
    tracks = _compare(*evidence, expected[1]["studio_group"]["routes"])
    return dict(inputs=hashes, hz=60, identical_lower_samples=1805, tracks=tracks)

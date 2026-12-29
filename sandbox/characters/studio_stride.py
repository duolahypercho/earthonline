# SPDX-License-Identifier: Apache-2.0
"""Observed straight strides from native shoe contact, in the movement frame."""
import math
import re
import struct
from statistics import median

import studio_routes



class SeamAudit:
    """Single steady take. The first frame of the new source is the join.

    A second difference is labelled by its centre. The native recorder has
    already removed commanded travel from XYZ. Keep it out of this residual,
    as in studio_cycle_checks._window. Measure all 55 joints, even the face.
    """
    LIMIT_MM = 30.0  # seam_excess_d2_mm, native 60 Hz

    def __init__(self, player):
        self.player = player
        self.names = self.marker = self.previous = self.step = None
        self.count = 0
        self.events = []
        self.d2 = {}

    def _marker(self, frame):
        def scalar(x):
            return type(x) in (int, float) and math.isfinite(x)

        if self.player:
            m = frame["matched"]
            clip, mirror, src = m["clip"], m["mirrored"], m["db_frame"]
            if (not isinstance(clip, str) or not clip.strip() or type(mirror) is not bool
                    or not scalar(src) or src < 0.):
                raise ValueError("Invalid Player seam evidence")
            return dict(clip=clip, mirrored=mirror, db_frame=src)

        phase, src = frame["phase"], frame["source"]["frame"]
        if not (scalar(phase) and 0. <= phase < 1. and scalar(src) and src >= 0.):
            raise ValueError("Invalid Resident seam evidence")
        # motion::walk_anim packs 32 samples and one closing copy per
        # style. The native phase is inset .001 sample at each end.
        if abs(src % 33. - (.001 + 31.998*min(phase, .99999))) > .001:
            raise ValueError("Resident gait and sampled source disagree")
        return dict(phase=phase, frame=src)

    def _join(self, a, b):
        if self.player:
            advance = b["db_frame"] - a["db_frame"]
            return (a["clip"] != b["clip"] or a["mirrored"] != b["mirrored"]
                    or not 0. < advance <= 3.)
        # The gait phase is per stride. source.phase is packed across
        # styles and cannot be used as a normalized stride clock.
        advance = (b["phase"] - a["phase"]) % 1.
        wrap = b["phase"] < a["phase"]
        if (not 0. < advance < .5 or b["frame"] == a["frame"]
                or wrap != (b["frame"] < a["frame"])):
            raise ValueError("Inconsistent Resident phase and Neutral frames")
        return wrap

    def sample(self, frame):
        t = frame["tick"]
        if type(t) is not int or t != self.count or frame["hz"] != 60:
            raise ValueError("Expected consecutive 60 Hz samples")
        marker = self._marker(frame)
        names = tuple(j["name"] for j in frame["joints"])
        xyz = tuple(tuple(j["xyz"]) for j in frame["joints"])
        if (len(names) != 55 or len(set(names)) != 55 or self.names not in (None, names)
                or any(not isinstance(n, str) or not n for n in names)
                or any(len(p) != 3 or not all(type(x) in (float, int) and math.isfinite(x)
                                                for x in p) for p in xyz)):
            raise ValueError("Invalid 55-joint seam evidence")
        join = self.marker is not None and self._join(self.marker, marker)
        if join:
            self.events.append(dict(tick=t, before=self.marker, after=marker))
        if self.previous is not None:
            step = [tuple(x-y for x, y in zip(a, b)) for a, b in zip(xyz, self.previous)]
            if self.step is not None:
                acc = [1000.*math.dist(a, b) for a, b in zip(step, self.step)]
                if not all(map(math.isfinite, acc)):
                    raise ValueError("Non-finite seam motion")
                self.d2[t-1] = acc
            self.step = step
        self.previous, self.marker, self.names = xyz, marker, names
        self.count += 1
        return join

    def finish(self, issues):
        # A one-tick displacement also affects the two neighbouring
        # differences. No tested pulse may supply its own reference, even
        # when two changes of source land in the same short window.
        excluded = {k for e in self.events for k in range(e["tick"]-2, e["tick"]+3)}
        rows, worst = [], None
        checked = 0
        if not self.events:
            issues.append([0, ["No Player match change" if self.player else "No Resident wrap"]])
        for event in self.events:
            t = event["tick"]
            centres = [t-1, t, t+1]
            # The existing [t-6, t+4] sample window supplies centres t-5..t+3.
            reference = [k for k in range(t-5, t+4) if k in self.d2 and k not in excluded]
            row = dict(event, centres=centres, reference=reference, peak=None)
            rows.append(row)
            if not reference or any(k not in self.d2 for k in centres):
                issues.append([t, ["Missing complete seam or uninterrupted reference"]])
                continue
            checked += 1
            for j, name in enumerate(self.names):
                ref = max(self.d2[k][j] for k in reference)
                k = max(centres, key=lambda i: self.d2[i][j])
                value = self.d2[k][j]
                excess = max(0., value-ref)
                if row["peak"] is None or excess > row["peak"]["excess_mm"]:
                    row["peak"] = dict(joint=name, index=j, tick=k, d2_mm=value,
                                       reference_mm=ref, excess_mm=excess)
            p = row["peak"]
            if worst is None or p["excess_mm"] > worst["excess_mm"]:
                worst = dict(p, join=t)
            if p["excess_mm"] > self.LIMIT_MM:
                issues.append([p["tick"], [
                    f"{p['joint']} seam excess {p['excess_mm']:.3f} mm at join {t}"]])
        complete = bool(rows) and checked == len(rows)
        return dict(kind="player_match" if self.player else "resident_wrap",
                    joints=55, frames=self.count, observed=len(rows), tested=checked,
                    limit_mm=self.LIMIT_MM, peak=worst, events=rows, complete=complete,
                    passed=complete and worst["excess_mm"] <= self.LIMIT_MM)


def verify_recipe(spec, expected):
    """Tie saved controller, speed, upper layer and performance to the selected walk."""
    # Older aligned captures have a skeletal period but no facial
    # fade. Keep their body readings. The separate face test reports
    # missing closure. Never infer a marker from a subsequent frame.
    old = spec["shots"]
    new = expected["shots"]
    if (old and new and all("cycle_start" not in s["take"] for s in old)
            and all(s["take"].get("cycle_start") == new[0]["tick"]
                    and "cycle_ticks" in s["take"] for s in new)):
        expected = dict(expected, shots=[
            dict(s, take={k:v for k,v in s["take"].items() if k != "cycle_start"})
            for s in new])
    # Plain dict equality treats a boolean as an integer and 3.0 as tick 3.
    for shots in (old, new):
        for shot in shots:
            layer = shot["take"].get("upper")
            if isinstance(layer, dict) and "weight_keys" in layer:
                weight_keys(layer["weight_keys"], layer.get("start_tick"), layer.get("end_tick"))
    for key in ("shots", "studio", "studio_floor", "people_motions", "live_motion",
                "hero_locomotion", "studio_activities"):
        if spec[key] != expected[key]:
            raise ValueError("Saved walk differs from the requested take")
    for key in ("name", "performance"):
        if spec["subjects"][0][key] != expected["subjects"][0][key]:
            raise ValueError("Saved walk uses a different performance")


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _near(value, target):
    return type(value) in (int, float) and math.isfinite(value) and abs(value-target) <= 1.e-5


def weight_keys(points, start, end):
    """Validate and copy the original, absolute 60 Hz schedule without resampling."""
    if type(points) is list and not points:
        return []
    if (type(points) is not list or not 2 <= len(points) <= 16
            or type(start) is not int or type(end) is not int or not 0 <= start < end <= 900):
        raise ValueError("Use 2 to 16 upper weight keys in a nonempty interval from tick 0 to 900")
    keys = []
    for pair in points:
        if type(pair) is not list or len(pair) != 2:
            raise ValueError("Each upper weight key needs [tick, gain]")
        tick, gain = pair
        if (type(tick) is not int or not start <= tick <= end or (keys and tick <= keys[-1][0])
                or type(gain) not in (int, float) or not 0 <= gain <= 1):
            raise ValueError("Use increasing integer ticks and finite upper gains from 0 to 1")
        keys.append([tick, float(gain)])
    if keys[0][0] != start or keys[-1][0] != end:
        raise ValueError("The first and last upper keys must match the layer start and end ticks")
    return keys


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _key_gain(tick, keys):
    if tick <= keys[0][0]:
        return keys[0][1]
    for (a, x), (b, y) in zip(keys, keys[1:]):
        if tick == b:
            return y
        if tick < b:
            u = (tick - a) / (b - a)
            return x + (y - x) * (u * u * (3. - 2. * u))
    return keys[-1][1]


def upper_matches(tick, upper, actual):
    """Check the native Layer::envelope on this shot's original 60 Hz clock."""
    if upper is None or actual is None:
        return upper is actual
    if not isinstance(upper, dict) or not isinstance(actual, dict):
        return False
    if (type(tick) is not int or upper.get("clip") is None or actual.get("clip") != upper["clip"]
            or any(type(upper.get(k)) is not int or type(actual.get(k)) is not int
                   or actual[k] != upper[k] for k in ("start_tick", "end_tick"))
            or any(type(upper.get(k)) not in (int, float) or not _near(actual.get(k), upper[k])
                   for k in ("rate", "offset", "fade_in", "fade_out"))):
        return False
    # Check every key even at zero weight or between two exported samples.
    start, end = upper["start_tick"], upper["end_tick"]
    try:
        keys = weight_keys(upper.get("weight_keys", []), start, end)
        if bool(keys) != ("weight_keys" in actual):
            return False
        if keys:
            received = weight_keys(actual["weight_keys"], start, end)
            # The session retains the submitted numbers. Layer stores gains
            # as f32. Accept only the exact schedule or its native encoding.
            native = [[t, _f32(v)] for t, v in keys]
            if "weight" not in upper or received not in (keys, native):
                return False
    except ValueError:
        return False
    # Older stride-only fixtures can compare clocks without a recorded mix.
    # Never accept a missing sample for a weighted take.
    if "weight" not in upper:
        return "weight" not in actual
    mix, sampled = upper["weight"], actual.get("weight")
    if (not all(type(w) in (int, float) and 0 <= w <= 1 for w in (mix, sampled))
            or not 0 <= upper["start_tick"] <= upper["end_tick"]
            or not all(0 <= upper[k] <= 2 for k in ("fade_in", "fade_out"))):
        return False

    def edge(age, seconds):
        if age < 0:
            return 0.
        if seconds == 0:
            return 1.
        u = min(1., age / (60. * seconds))
        return u * u * (3. - 2. * u)

    fade = edge(tick - upper["start_tick"], upper["fade_in"])
    fade *= edge(upper["end_tick"] - tick, upper["fade_out"])
    if keys:
        faded = _f32(_f32(mix) * _f32(fade))
        expected = _f32(faded * _f32(_key_gain(tick, native)))
        return math.isclose(sampled, expected, rel_tol=3.e-7, abs_tol=0.)
    # Native mix, fade product and final weight each round to f32.
    return math.isclose(sampled, mix * fade, rel_tol=3.e-7, abs_tol=0.)


def _straight(data, shot, spec):
    take = shot["take"]
    motion = data["motion"]
    level = take.get("level")
    speed = shot["speed"]
    hero = spec["hero_locomotion"]
    live = not hero
    floor = spec["studio_floor"]
    person = spec["subjects"][0]
    key, proof = person["performance"], motion["performance"]
    if (type(hero) is not bool or type(floor) is not bool
            or spec["live_motion"] is not live or spec["people_motions"] is not True
            or data["live_motion"] is not spec["live_motion"] or data["studio_floor"] is not floor
            or data["subject"] != person["name"] or data["name"] != shot["name"]
            or data["tick"] != shot["tick"] or data["replayed_palette"] is not False
            or proof["citizen_key"] != str(key["citizen_key"])
            or proof["start_tick"] != key.get("start_tick", 0)
            or proof["sample_tick"] != 60 + proof["start_tick"] + shot["tick"]
            or not _near(proof["initial_stride_phase"], key["stride_phase"])
            or level not in (None, "steady") or type(speed) not in (float, int) or not 0. < speed < 2.6
            or not _near(data["speed_m_s"], speed) or not _near(data["heading_deg"], 0.)
            or take["grade"] or take["step"] or any(any(take[k]) for k in ("hips", "knees", "elbows"))
            or any(take.get(k) for k in ("pause", "profile_mm", "source_contact", "source_release",
                                         "source_balance", "source_brake", "reference_pose"))):
        return None
    studio_routes.verify((level, speed) if level else None, shot, data)
    rotation = data["instance_xyzw"]
    if (len(rotation) != 4 or not _near(math.hypot(*rotation), 1.)
            or not _near(math.remainder(2*math.atan2(rotation[1], rotation[3]), math.tau), 0.)):
        return None
    if not upper_matches(shot["tick"], take.get("upper"), motion.get("upper")):
        return None
    # The visible floor already includes translation. Chroma removes it once.
    z = 0. if floor else shot["tick"] * speed / 60.
    if not all(_near(a, b) for a, b in zip(data["track_origin_m"], (0., 0., z), strict=True)):
        return None
    if take.get("clip") is not None:
        if (hero or level or take.get("fit_registered") is not True or take["clip"][0] != 0
                or motion["second"]["loop"] != "HoldWalkEveryday"):
            return None
        role = "everyday"
    else:
        if (take.get("biomechanics") is not True or motion["gait"]["level_walk"] is not True
                or motion["gait"]["movement"] not in ("walk", "slow_walk")):
            return None
        role = "player" if hero else "resident"
    if hero:
        if (level or motion["controller"] != "hero_locomotion" or motion["regime"] != "Walk"
                or not motion["matched"]["clip"] or not _digest(motion["matched"]["sha256"])):
            return None
    elif (motion["controller"] != "player_body_loco" or motion["second"]["slot"] != 0
          or not _digest(motion["second"]["sha256"])
          or (role == "resident" and motion["second"]["loop"] == "HoldWalkEveryday")):
        return None
    return role


def probe(data, frame, shot, spec):
    """Omit the measurement on missing or contradictory native evidence."""
    try:
        role = _straight(data, shot, spec)
        walking, interval = frame["walking"], frame["interval"]
        if (not role or role != frame["walk_transfer"] or role != data["motion"]["walk_transfer"]
                or not _near(frame["heading_rad"], 0.)
                or not _digest(frame["pose_hash"]) or frame["camera_status"] != "verified"
                or frame["pose_hash"] != data["motion"]["pose_rows_sha256"]
                or not frame["body"] or frame["limits"]["pass"] is not True
                or walking["complete"] is not True or walking["issues"] != [] or interval["issues"] != []
                or interval["contact_status"] not in ("start", "native")
                or type(frame["tick"]) is not int or frame["tick"] != data["tick"]
                or not _digest(data["fit"]) or not _digest(data["manifest"])):
            return None
        origin = data["track_origin_m"]
        heading = frame["heading_rad"]
        sole = data["sole"]
        loaded = walking["loaded"]
        if (len(loaded) != 2 or not any(loaded) or not all(type(n) is int and n >= 0 for n in loaded)
                or list(loaded) != [len(patch) for patch in sole["touching"]]
                or sole["mesh"] not in ("lod0", "lod1") or sole["mesh"] != frame["shoe_mesh"]
                or not _digest(sole["vertex_set_sha256"])):
            return None

        def forward(foot):
            ankle = data["joints"][foot]["xyz"]
            x, _, z = (a+b for a, b in zip(ankle, origin, strict=True))
            return x*math.sin(heading) + z*math.cos(heading)

        feet = forward(49), forward(53)
        if not all(math.isfinite(x) for x in (*feet, heading, frame["body"]["spine_lean"])):
            return None
        identity = (data["subject"], data["model"], data["fit"], data["manifest"], data["scale"],
                    sole["mesh"], sole["vertex_set_sha256"], role, shot["speed"], data["studio_floor"])
        return frame["tick"], identity, heading, tuple(bool(n) for n in loaded), feet
    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError, AttributeError):
        return None



def _passages(frames, contact, landings):
    """A timing landmark, not an estimate of force or the body's centre of mass.

    Match each support ankle crossing to continuous single support. Preserve
    left and right timing separately, never infer a peak at a window edge.
    """
    rows = []
    for (start, side), (end, other) in zip(landings, landings[1:]):
        stance = [k for k in range(start, end) if contact[k][side] and not contact[k][other]]
        if not stance or len(stance) != stance[-1] - stance[0] + 1:
            continue
        direction = 1 if side == 0 else -1
        prefix = ("left_", "right_")[side]
        opposite = ("left_", "right_")[other]

        def value(i, key):
            v = frames[i]["body"].get(key)
            if type(v) not in (int, float) or not math.isfinite(v):
                raise ValueError("Incomplete passage")
            return v

        try:
            z = [value(i, prefix+"ankle_mm") for i in stance]
            through = [j for j in range(1, len(z)) if z[j-1] >= 0. > z[j]]
            if len(through) != 1:
                continue
            j = through[0]
            k = stance[j-1] if abs(z[j-1]) < abs(z[j]) else stance[j]
            row = dict(foot="LR"[side], landing=frames[start]["tick"], tick=frames[k]["tick"],
                       next_landing=frames[end]["tick"],
                       arm_lead_deg=value(start, opposite+"arm") - value(start, prefix+"arm"))
            for part in ("hip", "chest", "head"):
                x = [direction * value(i, part+"_side_mm") for i in stance]
                peak = x.index(max(x))
                row[part+"_mm"] = direction * value(k, part+"_side_mm")
                row[part+"_peak_delay_ticks"] = (
                    stance[peak]-k if 0 < peak < len(stance)-1 and x.count(x[peak]) == 1 else None)
            rows.append(row)
        except ValueError:
            continue
    return rows


def attach(frames, samples):
    """Use entire same-foot cycles. Contact is geometric, without inferred force."""
    if frames:
        frames[0].pop("observed_walk", None)
    if len(frames) != len(samples) or not samples or not all(samples):
        return
    start, identity, heading, _, _ = samples[0]
    if any(t != start+i or t != frames[i]["tick"] or k != identity or abs(h-heading) > 1.e-5
           for i, (t, k, h, _, _) in enumerate(samples)):
        return
    contact = [v[3] for v in samples]
    landings = []
    for i in range(1, len(samples)):
        for side in (0, 1):
            if contact[i][side] and not contact[i-1][side]:
                if i < 3 or i+1 == len(samples):
                    continue
                # A one-tick gap during a toe roll cannot prove a new step.
                if any(c[side] for c in contact[i-3:i]) or not contact[i+1][side]:
                    return
                if landings and landings[-1][1] == side:
                    return
                landings.append((i, side))
    if len(landings) < 3:
        return
    # A final opposite touchdown would add half a stride to the denominator.
    if len(landings) % 2 == 0:
        landings.pop()
    measured = []
    for (i, a), (j, b) in zip(landings, landings[2:]):
        distance = samples[j][4][a] - samples[i][4][a]
        if a != b or not math.isfinite(distance) or distance <= 0. or j <= i:
            return
        measured.append(dict(foot="LR"[a], start=start+i, end=start+j,
                             cadence_spm=7200./(j-i), stride_m=distance))
    # The ending touchdown belongs to the next stride. Keep the guide,
    # but do not double count its contact or its lean in the current stride.
    lo, hi = landings[0][0], landings[-1][0]
    frames[0]["observed_walk"] = dict(
        contacts=[[start+i, "LR"[s]] for i, s in landings], strides=measured,
        passages=_passages(frames, contact, landings),
        cadence_spm=median(v["cadence_spm"] for v in measured),
        stride_m=median(v["stride_m"] for v in measured),
        both_pct=100.*sum(all(v) for v in contact[lo:hi])/(hi-lo),
        lean_deg=sum(f["body"]["spine_lean"] for f in frames[lo:hi])/(hi-lo),
    )

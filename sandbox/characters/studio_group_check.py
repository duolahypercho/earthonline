# SPDX-License-Identifier: Apache-2.0
"""Check each final camera submission against the independent 60 Hz rehearsal."""
import argparse
import hashlib
from pathlib import Path
import json
import math


def load(path):
    return json.loads(path.read_bytes())


def require(condition, text):
    if not condition:
        raise ValueError(text)


def _rolling_contacts(frames, actor_index, level, switches, shared):
    """Verify every loaded interval on one indexed mesh with the studio reviewer."""
    from studio_interval import IntervalAudit
    from studio_roll import _record

    history = IntervalAudit()
    measured = [[], []]
    intervals = [0, 0]
    bindings = {}
    witnessed = missing = 0
    peaks = {"worst_roll": None, "worst_pivot": None}
    incomplete = failure = None

    def peak(name, info, side, tick):
        old = peaks[name]
        if old is None or info["least_mm"] > old["least_mm"]:
            peaks[name] = dict(least_mm=info["least_mm"], side=("left", "right")[side],
                               start=info.get("start", tick - 1), tick=tick)

    for frame in frames:
        tick = frame["tick"]
        actor = frame["people"][actor_index]
        sole = actor["soles"][level]
        # The ensemble already skins in world coordinates. The per-instance
        # translation, rotation and scale are also in the foot columns.
        sample = dict(subject=actor["id"], model=actor.get("model"), tick=tick,
                      track_origin_m=(0., 0., 0.), studio_floor=True,
                      sole=dict(sole, mesh=sole["mesh_id"]))
        for side, points in enumerate(sole["touching"]):
            if not points:
                continue
            try:
                # Independently reconstruct the entire loaded patch. This also
                # catches partial data on ticks without a change of vertex.
                _record(sample, side)
                if any(p[1] > 1.e-5 for _, p in points) or abs(
                        min(p[1] for _, p in points) - sole["low_m"][side]) > 1.e-5:
                    raise ValueError("Inconsistent flat contact height")
                for vertex, xyz, weight in sole["material"][side]:
                    key = side, vertex
                    material = tuple(xyz), weight
                    if bindings.setdefault(key, material) != material:
                        raise ValueError("Changed shoe material")
                witnessed += 1
            except (TypeError, ArithmeticError, KeyError, IndexError, ValueError):
                missing += 1
                incomplete = incomplete or f"Missing or invalid shoe witness at tick {tick}, side {side}"
        result = history.sample(sample)
        if result["contact_status"] != ("native" if tick else "start"):
            incomplete = incomplete or f"Interrupted shoe evidence at tick {tick}"
            continue
        if result["issues"] and failure is None:
            failure = f"{result['issues'][0]} at tick {tick}"
        if tick == 0:
            continue
        for side in (0, 1):
            roll = result["roll"][side]
            if roll and roll["least_mm"] is not None:
                measured[side].append(tick)
                peak("worst_roll", roll, side, tick)
            pivot = result["pivot"][side]
            if pivot and pivot["least_mm"] is not None:
                intervals[side] += 1
                if pivot["rolled"]:
                    peak("worst_pivot", pivot, side, tick)

    expected = [shared[i] + len(switches[i]) for i in (0, 1)]
    if measured != switches or intervals != expected:
        incomplete = incomplete or "Missing loaded pivot intervals"
    if incomplete:
        # The original shared-vertex distances remain useful. A partial
        # pivot history cannot establish a worst value for the whole take.
        peaks = dict.fromkeys(peaks)
    return {"complete": incomplete is None, "pass": incomplete is None and failure is None,
            "unverified": incomplete, "first_warning": failure,
            "witnessed_patches": witnessed, "missing_patches": missing,
            "measured_switches": list(map(len, measured)), "measured_intervals": intervals,
            "expected_intervals": expected, **peaks}


def require_motion(report):
    from studio_timing import displacement_passed, stationary_passed
    # An archived motion_pass predating material tracking cannot certify a film.
    failed = [key for key, row in report.items() if not (
        row.get("motion_pass") and row.get("contact_pass")
        and displacement_passed(row.get("displacement_change"))
        and stationary_passed(row)
        and ("player" not in row or _cuts_passed(row["player"])) and all(
            row.get("rolling", {}).get(level, {}).get(field) is True
            for level in ("lod0", "lod1") for field in ("complete", "pass")))]
    require(report and not failed, "Motion checks failed or unverified for " + ", ".join(failed))


def measured_gait(samples, level, hz):
    """Count new loaded feet. Measure root travel between same-foot events."""
    contact = [tuple(map(bool, p["soles"][level]["touching"])) for p in samples]
    strikes = [(t, side) for t in range(1, len(contact)) for side in range(2)
               if contact[t][side] and not contact[t-1][side]]
    strides, ticks = [], []
    previous = {}
    for t, side in strikes:
        if side in previous:
            prior = previous[side]
            strides.append(math.dist(samples[t]["origin"], samples[prior]["origin"]))
            ticks.append(t-prior)
        previous[side] = t
    return dict(strikes=strikes, complete_strides=len(ticks),
                cadence_spm=120*hz*len(ticks)/sum(ticks) if ticks else None,
                stride_m=sum(strides)/len(strides) if strides else None,
                double_support_samples=sum(all(p) for p in contact), samples=len(contact))


def _pair_read(path):
    """Hash the exact bytes parsed for this decision."""
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _pair_inputs(private, subjects, control, routes, header):
    # Check the indexed collection against the actual single-person sources.
    require(len(subjects) == 1 and subjects[0]["name"] == "group"
            and subjects[0]["hair"] == "source", "Expected the source-haired cast")
    group = private / "sandbox" / "grp24b"
    actor, fit = (Path(subjects[0][k]).resolve() for k in ("actor", "fit"))
    require(actor == (group / "actor").resolve() and fit == (group / "fit").resolve(),
            "Wrong fitted collection")
    cast, manifest = _pair_read(actor / "cast.json")
    fitted, digest = _pair_read(fit / "fit.json")
    card, card_hash = _pair_read(private / "cards" / "tempo27.json")
    require(header["manifest"] == manifest == fitted["cast_sha256"] and header["fit"] == digest
            and len(cast["actors"]) == len(fitted["targets"]) == len(card["subjects"]) == 5,
            "Native cast or fitted collection differs from local inputs")
    for i, (subject, old, new) in enumerate(zip(card["subjects"], control, routes, strict=True)):
        single = load(Path(subject["actor"]) / "cast.json")
        expected = subject["performance"]
        require(len(single["actors"]) == 1 and
                single["actors"][0]["sha256"] == cast["actors"][i]["sha256"]
                and subject["name"] == old["id"] == new["id"]
                and old["performance"] == expected
                and new["performance"] == (dict(expected, start_tick=0, stride_phase=0.)
                                           if i == 4 else expected),
                f"Different actor or calibrated timing at slot {i}")
    return dict(manifest=manifest, fit=digest, performance=card_hash)


def _pair_route(route, player):
    start, ramp = (-103, 0) if player else (-35, 24)
    x = -3.90 + 1.30 * (start + ramp / 2) / 60.
    require(route["start"] == start and route["ramp"] == ramp
            and route["heading"] == 90 and route["pace"] == 1.30
            and math.dist(route["start_xz"], [x, 1.98]) < 1e-9
            and not route.get("stride_only") and not route.get("free_arm_deg", 0.)
            and all(route.get(k) is None for k in
                    ("stop", "resume", "upper", "listen", "observed", "loop_ticks")),
            "Different fifth walker path or cue")


def _resident_sample(p, tick):
    tel = p.get("telemetry")
    return ("player" not in p and p.get("walk_transfer") != "player"
            and isinstance(tel, dict)
            and abs(tel["time_s"] - (103 + tick) / 60.) < 1e-6
            and abs(tel["dt_s"] - 1. / 60.) < 1e-7)


def check_pair(control, mixed):
    """The six-second control and mixed pair, after both full motion checks."""
    control, mixed = Path(control).resolve(), Path(mixed).resolve()
    require(control != mixed and control.parent == mixed.parent, "Different rehearsal roots")
    private = control.parent.parent
    a, ca = _pair_read(control / "session.json")
    b, cb = _pair_read(mixed / "session.json")
    base, ea = _pair_read(control / "ensemble.json")
    candidate, eb = _pair_read(mixed / "ensemble.json")
    g, h = a["studio_group"], b["studio_group"]
    before, after = g["routes"], h["routes"]
    slot = h["player_slot"]
    require(g.get("player_slot") is None and slot == 4 and len(before) == len(after) == 5
            and g["preroll"] == h["preroll"] == 103 and before[:4] == after[:4]
            and {k:v for k,v in g.items() if k not in ("routes", "player_slot")} ==
                {k:v for k,v in h.items() if k not in ("routes", "player_slot")}
            and a["studio_poses_only"] and b["studio_poses_only"]
            and {k:v for k,v in a.items() if k != "studio_group"} ==
                {k:v for k,v in b.items() if k != "studio_group"}
            and [s["tick"] for s in b["shots"]] == list(range(0, 361, 2))
            and base["hz"] == candidate["hz"] == 60
            and len(base["frames"]) == len(candidate["frames"]) == 361
            and len(base["names"]) == len(base["parents"]) == 55
            and all(base[k] == candidate[k] for k in ("fit", "manifest", "names", "parents")),
            "Different cast, controller, camera or clock")
    from studio_group_trace import audit_handsets
    audit_handsets(a, base)
    audit_handsets(b, candidate)
    require(before[slot].get("read_screen") == after[slot].get("read_screen"),
            "Different fifth walker phone request")
    _pair_route(before[slot], False)
    _pair_route(after[slot], True)
    inputs = _pair_inputs(private, a["subjects"], before, after, base)
    models = base["models"]
    require(type(models) is list and models == candidate["models"], "Different native cast order")
    player = _check_cast(b, candidate)
    require(_cuts_passed(player), "Unverified or discontinuous Player match in pair")
    from studio import NATIVE
    source, inputs["hero_manifest"] = _pair_read(NATIVE / "assets" / "hero-motions-manifest.json")
    known = {(f["clip"], f["path"], f["sha256"]) for f in source["files"]
             if f.get("clip") and not (f.get("role") or "").startswith("npc_")}
    changed = unchanged = run = longest = 0
    travel = 0.
    for tick, (old, new) in enumerate(zip(base["frames"], candidate["frames"], strict=True)):
        require(old["tick"] == new["tick"] == tick and len(old["people"]) == len(new["people"]) == 5,
                f"Missing native sample at tick {tick}")
        for i, (left, right) in enumerate(zip(old["people"], new["people"], strict=True)):
            require(all(left[k] == right[k] for k in ("model", "id", "key", "bind_sha256", "speed", "heading"))
                    and _resident_sample(left, tick), f"Different owner at tick {tick}, slot {i}")
            displacement = math.dist(left["origin"], right["origin"])
            require(displacement < 1e-6, f"Changed path at tick {tick}, slot {i}")
            travel = max(travel, displacement * 1000)
            if i != slot:
                require(_resident_sample(right, tick) and all(left[k] == right[k] for k in
                        ("telemetry", "bone_sha256", "rotation", "position_scale", "xyz", "soles")),
                        f"Resident changed at tick {tick}, slot {i}")
                unchanged += 1
                continue
            expected = [-3.90 + 1.30 * tick / 60., 0., 1.98]
            require(all(math.dist(p["origin"], expected) < 1e-9
                        and math.dist(p["position_scale"][:3], expected) < 1e-6
                        and len(p["xyz"]) == 55 and all(len(j) == 3 and all(map(math.isfinite,j))
                                                       for j in p["xyz"]) for p in (left,right))
                    and left["position_scale"][3] == right["position_scale"][3],
                    f"Wrong fifth walker transform at tick {tick}")
            match = right["player"]["matched"]
            require(match["revision"] == source["source"]["revision"]
                    and (match["clip"], match["path"], match["sha256"]) in known,
                    f"Unregistered Player clip at tick {tick}")
            # Ignore mere rounding changes in the uploaded bone palette.
            different = left["bone_sha256"] != right["bone_sha256"] and any(
                math.dist(x, y) > .0001 for x,y in zip(left["xyz"], right["xyz"], strict=True))
            changed += int(different)
            run = 0 if different else run + 1
            longest = max(longest, run)
    # A sustained replacement must change at least 95% of samples and
    # cannot disappear for four consecutive ticks (1/15 s).
    require(changed >= math.ceil(.95 * 361) and longest < 4,
            "Player change is transient or interrupted")
    from studio_timing import audit
    beats = {"control": audit(base), "mixed": audit(candidate)}
    return dict(player=player, beats=beats, residents_unchanged=unchanged, changed_player_poses=changed,
                max_path_error_mm=travel, longest_unchanged_run=longest, models=models,
                native_inputs=inputs, frames=361, hz=60,
                receipts={"control":dict(session=ca, ensemble=ea), "mixed":dict(session=cb, ensemble=eb)})



def _route_player(spec, frames, slot, bindings):
    """Validate controller evidence, not just the requested trajectory."""
    from studio import NATIVE
    from studio_routes import expected

    group = spec["studio_group"]
    direction, r = group["player_route"], group["routes"][slot]
    pace = r["pace"]
    require(direction in ("left","right") and len(frames)==541
            and (spec["shots"][0]["tick"],spec["shots"][-1]["tick"])==(0,540)
            and type(pace) in (float,int) and 1. <= pace <= 1.55 and r["heading"]==0
            and (r["start"], r["ramp"], r["stop"], r["resume"])==(0,45,[120,60],360)
            and not any(r.get(k) is not None for k in ("observed","listen","upper","cue","walk_style","loop_ticks"))
            and not r.get("stride_only") and not r.get("free_arm_deg")
            and r["performance"]["start_tick"]==r["performance"]["stride_phase"]==0,
            "Invalid scheduled Player route")

    def manifest(pack):
        m = load(NATIVE / "assets" / (pack + "-motions-manifest.json"))
        return m["source"]["revision"], {a["path"]:a for a in m["files"]}

    def registered(item, registry):
        revision, catalog = registry
        file = catalog.get(item.get("path"))
        return file and item.get("revision")==revision and item.get("sha256")==file["sha256"]

    def near(x, y):
        return type(x) in (float,int) and math.isfinite(x) and abs(x-y)<1e-5

    def equal_vec(a,b):
        return isinstance(a,list) and len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))

    hero, people = manifest("hero"), manifest("people")
    changes, issues, sources, regimes = [], [], {}, []
    previous, old_v = None, (0.,0.)

    # Only the live mixed Player uses player_body_loco on this route.
    # The preroll and tick zero are stationary on the initial heading.
    live = spec.get("live_motion") and group.get("biomechanics")
    shown = forward_acc = yaw_rate = pitch = bank = last_speed = last_yaw = 0.

    def ease(old, target, tau):
        return old + (target - old) * -math.expm1(-1. / (60 * tau))

    idle_count = 0
    settled = {"lod0":[], "lod1":[]}
    for tick, frame in enumerate(frames):
        person = frame["people"][slot]
        proof = person.get("player")
        tag = f"Player route at tick {tick}"
        require(frame["tick"]==tick and len(frame["people"])==len(group["routes"])
                and "telemetry" not in person and person.get("walk_transfer") in (None, "player")
                and isinstance(proof,dict) and proof.get("controller")=="hero_locomotion", tag)
        step = proof.get("route")
        stage, position, yaw, speed = expected(direction,pace,tick)
        # Predict LocomotionState::step from the independent clock, never
        # from the measured heading, acceleration or instance quaternion.
        sy, cy = math.sin(yaw / 2), math.cos(yaw / 2)
        rotation = [0., sy, 0., cy]
        if live:
            shown = ease(shown, speed, .11 if speed > shown else .22)
            forward_acc = ease(forward_acc, max(-12., min(12., 60*(speed-last_speed))), .14)
            # The scheduled pivot is continuous and stays inside +/- pi/2.
            yaw_rate = ease(yaw_rate, 60*(yaw-last_yaw), .09)
            last_speed, last_yaw = speed, yaw
            gate = min(1., shown / 1.2)
            pitch = ease(pitch, max(-.06, min(.08, .014*forward_acc*gate)), .10)
            bank = ease(bank, max(-.15, min(.15, -shown*yaw_rate*.55*gate/9.81)), .10)
            sx, cx = math.sin(pitch / 2), math.cos(pitch / 2)
            sz, cz = math.sin(bank / 2), math.cos(bank / 2)
            # Quaternion order Y * Z * X, in native xyzw storage.
            rotation = [cy*cz*sx + sy*sz*cx, sy*cz*cx + cy*sz*sx,
                        cy*sz*cx - sy*cz*sx, cy*cz*cx - sy*sz*sx]
        sn, cs = math.sin(yaw), math.cos(yaw)
        vel = (sn*speed, cs*speed)
        accel = [(v-u)*60 for v,u in zip(vel, old_v)]
        old_v = vel
        origin = [position[0]+r["start_xz"][0], 0., position[2]+r["start_xz"][1]]
        require(isinstance(step,dict) and step.get("segment")==stage and step.get("route")==direction
                and near(step.get("pace_m_s"),pace) and equal_vec(step.get("position_m"),position)
                and near(step.get("heading_rad"),yaw) and near(step.get("speed_m_s"),speed)
                and near(person.get("speed"),speed) and near(person.get("heading"),math.degrees(yaw))
                and equal_vec(person.get("origin"),origin) and equal_vec(person["position_scale"][:3],origin)
                and equal_vec(proof.get("accel_xz"),accel)
                and equal_vec(person.get("rotation"),rotation),
                "Incorrect travel, heading or acceleration on " + tag)
        regime = proof.get("regime")
        require(regime in ("Idle","Walk","Stop","TurnInPlace") and proof.get("fitted") is True,
                "Unverified fitted " + tag)
        regimes.append(regime)
        idle = proof["idle_input"]
        require(registered(idle,people) and idle.get("slot")==1 and idle.get("loop")=="idle-a"
                and type(idle.get("frame")) in (int,float) and 0<=idle["frame"]<math.inf,
                "Missing registered idle for "+tag)
        if regime=="Idle":
            require("matched" not in proof, "Unexpected matched idle on " + tag)
            marker = ("idle",idle["loop"],idle["frame"])
            idle_count += 1
        else:
            m = proof.get("matched")
            require(isinstance(m,dict) and registered(m,hero) and m.get("clip")
                    and hero[1][m["path"]].get("clip")==m["clip"]
                    and type(m.get("mirrored")) is bool and type(m.get("db_frame")) in (int,float)
                    and 0<=m["db_frame"]<math.inf and sources.setdefault(m["clip"],m["sha256"])==m["sha256"],
                    "Missing motion match on " + tag)
            marker = (m["clip"],m["mirrored"],m["db_frame"])
        if previous and (previous[:2]!=marker[:2] or not 0. < marker[-1]-previous[-1] <= 3.):
            changes.append(tick)
        previous = marker
        if 60<=tick<=120 or tick>=420:
            if regime!="Walk" or person.get("walk_transfer")!="player":
                issues.append([tick, "Missing fitted Player cruise"])
        for lod, table in settled.items():
            sole = person["soles"][lod]
            touches, low = sole["touching"], sole["low_m"]
            require(len(touches)==len(low)==2 and all(type(h) in (int,float) and math.isfinite(h) for h in low)
                    and all(isinstance(points,list) and bool(points)==(h<=1e-5)
                            and all(type(index) is int and index>=0 and len(xyz)==3
                                    and all(math.isfinite(x) for x in xyz) and abs(xyz[1])<.0001
                                    for index,xyz in points)
                            for points,h in zip(touches,low)), "Bad shoe evidence on "+tag)
            if not any(touches) or abs(min(low))>=.0001:
                issues.append([tick, lod+" missing support"])
            if 210<=tick<=240 or 330<=tick<=360:
                if regime=="Idle" and all(touches):
                    table.append(tick)
                else:
                    issues.append([tick, lod+" missing settled Idle and double support"])
    for start, end, kind in ((0,0,"Idle"),(121,180,"Stop"),(241,300,"TurnInPlace")):
        if kind not in regimes[start:end+1]:
            issues.append([start,"Missing "+kind])
    return dict(slot=slot, matched=len(frames)-idle_count, idle_frames=idle_count,
                binds=bindings, sources=sources, source_changes=changes,
                phase_scope="Realized Player motion, no loop requested",
                route={"direction":direction, "settled_ticks":settled, "issues":issues, "pass":not issues,
                       "regimes":[[i,k] for i,k in enumerate(regimes) if not i or k!=regimes[i-1]]})


def check_player(spec, frames, models=None):
    """Verify who owns each pose. Controller phase is only an input on a Player."""
    group = spec["studio_group"]
    slot = group.get("player_slot")
    routes = group["routes"]
    route_mode = group.get("player_route") is not None
    if slot is None:
        require(not route_mode, "Player route without a controller")
        require(not any("player" in p for f in frames for p in f["people"]),
                "Unexpected Player in a Resident rehearsal")
        return None
    require(type(slot) is int and 0 <= slot < len(routes) and group["biomechanics"]
            and spec["live_motion"] and not spec.get("hero_locomotion"),
            "Invalid mixed cast")
    # Earlier mixed receipts used the original contiguous cast order.
    # New native exports provide the actual model numbers in route order.
    if models is None:
        models = list(range(len(routes)))
    require(len(models) == len(routes) and all(type(m) is int and m >= 0 for m in models)
            and len(set(models)) == len(routes), "Invalid native model map")
    route = routes[slot]
    bindings = {}
    sources = {}
    changes = []
    last = None
    for tick, frame in enumerate(frames):
        for i, p in enumerate(frame["people"]):
            binding = p["bind_sha256"]
            require(p["id"] == routes[i]["id"] and p["key"] == routes[i]["performance"]["citizen_key"]
                    and type(p["model"]) is int and p["model"] == models[i] and len(binding) == 64
                    and all(c in "0123456789abcdef" for c in binding)
                    and bindings.setdefault(i, binding) == binding,
                    f"Unexpected cast binding at tick {tick}, slot {i}")
            if i != slot:
                require("player" not in p and p.get("telemetry") is not None
                        and p.get("walk_transfer") != "player",
                        f"Resident lost ownership at tick {tick}, slot {i}")
                continue
            if route_mode:
                continue  # Checked as a continuous route after common cast identity checks.
            proof = p["player"]
            match = proof["matched"]
            clip, digest = match["clip"], match["sha256"]
            frame_id = match["db_frame"]
            require(p["walk_transfer"] == "player" and "telemetry" not in p
                    and proof["controller"] == "hero_locomotion" and proof["regime"] == "Walk"
                    and type(frame_id) in (int, float) and 0 <= frame_id < math.inf
                    and type(match["mirrored"]) is bool and clip and len(digest) == 64
                    and all(c in "0123456789abcdef" for c in digest)
                    and sources.setdefault(clip, digest) == digest
                    and p["speed"] == route["pace"] and p["heading"] == route["heading"],
                    f"Unverified Player pose at tick {tick}")
            if last and (last["mirrored"] != match["mirrored"] or last["clip"] != clip
                         or not 0. < frame_id - last["db_frame"] <= 3.):
                changes.append(tick)
            last = match
    if route_mode:
        return _route_player(spec, frames, slot, bindings)
    return dict(slot=slot, matched=len(frames), binds=bindings, sources=sources, source_changes=changes,
                phase_scope="Controller input, no loop requested")


def check_attention(spec, data):
    """Verify the partner and the full envelope including both zero boundaries."""
    frames = data["frames"]
    group = spec["studio_group"]
    if "attention_envelopes" not in data:
        require(not any("partner_attention" in a for f in frames for a in f["people"]),
                "Missing partner attention version")
        return  # legacy recording
    require(data["attention_envelopes"] is True, "Unexpected partner attention version")
    routes = group["routes"]
    for i, route in enumerate(routes):
        recorded, listen = route.get("observed"), route.get("listen")
        for t, f in enumerate(frames):
            actor = f["people"][i]
            hint = f"partner at tick {t}, slot {i}"
            partner = fraction = None
            if recorded:
                v = recorded["samples"][t][4]
                if v > 0.:
                    samples = recorded["samples"]
                    # Minima outside the recorded take have zero attention.
                    fraction = min(v, (t+1)/15., (len(samples)-t)/15.,
                                   *(samples[j][4] + abs(t-j)/15.
                                     for j in range(max(t-14, 0), min(t+15, len(samples)))))
                    partner = recorded["partner"]
            elif listen and listen[1] <= t <= listen[2]:
                partner, a, b = listen
                fraction = min(1., (t-a)/24., (b-t)/24.)
            if partner is not None:
                require(actor.get("partner") == routes[partner]["id"], "Wrong " + hint)
            else:
                require("partner" not in actor, "Unscheduled " + hint)
            if partner is None or not group.get("biomechanics"):
                require("partner_attention" not in actor, "Unexpected gaze envelope for " + hint)
            else:
                value = actor.get("partner_attention")
                require(type(value) in (int,float) and 0. <= value <= 1.
                        and (value == 0) == (fraction == 0)
                        and abs(value - fraction) < 1e-6, "Wrong gaze envelope for " + hint)


def check_reactions(spec, frames):
    """Confirm native NPC inputs and the actual preceding eye coordinates."""
    for i, route in enumerate(spec["studio_group"]["routes"]):
        cue = route.get("cue")
        for t, frame in enumerate(frames):
            actual = frame["people"][i].get("scripted_reaction")
            tag = f"reaction at tick {t}, slot {i}"
            if cue is None:
                require(actual is None, "unexpected " + tag)
                continue
            a, b = cue["begin"], cue["end"]
            active = a <= t <= b
            kind = cue["kind"] if active else "None"
            slot = cue.get("target")
            u = min(1., max(0., min(t - a, b - t) / 12.)) if slot is not None else 0.
            weight = u*u*(3.-2.*u)
            require(isinstance(actual, dict) and actual["kind"] == kind
                    and abs(actual["weight"] - weight) <= 1e-6, tag)
            if weight > 0:
                eyes = frames[t-1]["people"][slot]["xyz"][7:9]
                midpoint = [(x+y)/2 for x, y in zip(*eyes, strict=True)]
                require(actual["partner"] == slot and actual["target_tick"] == t-1
                        and math.dist(actual["target"], midpoint) < 1e-5, "wrong target for " + tag)
            else:
                require(all(actual[k] is None for k in ("partner", "target_tick", "target")),
                        "inactive target for " + tag)


def _check_cast(spec, data):
    """Ownership and source changes come from the actual matched clip samples."""
    check_reactions(spec, data["frames"])
    check_attention(spec, data)
    player = check_player(spec, data["frames"], data.get("models"))
    if player is not None:
        from studio_timing import player_cuts
        player["seams"] = player_cuts(data, player["slot"], routed="route" in player)
    return player


def _cuts_passed(player):
    # A saved Player result without the cut witnesses needs remeasurement.
    seams = player.get("seams", {})
    count = player.get("matched", 0)
    if "route" in player:
        witness = player["route"]
        if (witness.get("pass") is not True or witness.get("issues") != []
                or set(witness.get("settled_ticks",{})) != {"lod0","lod1"}
                or any(v != [*range(210,241),*range(330,361)] for v in witness["settled_ticks"].values())
                or not {"Idle","Walk","Stop","TurnInPlace"} <= {r[1] for r in witness.get("regimes",[]) }
                or not 0 < player.get("idle_frames",0) < 541 or count+player["idle_frames"] != 541):
            return False
        count += player["idle_frames"]
    return (seams.get("passed") is True and seams.get("complete") is True
            and seams.get("joints") == 55 and seams.get("frames") == count
            and seams["observed"] == seams["tested"] == len(seams["events"]) > 0
            and [e["tick"] for e in seams["events"]] == player["source_changes"]
            and not seams["issues"] and not seams["violations"])


# Slot 0 of the standard fitted palette starts with motion::STYLES.
# Exclude the occupied-arm and phone takes. Rich and HOLD palettes are separate.
FREE_WALKS = dict(Neutral=0, Proud=4, Rushed=5, Depressed=6, CrowdAvoidance=7,
                  Followed=8, Strutting=9, DuckFoot=10)


def require_free_walk(spec, slot, name):
    group = spec["studio_group"]
    routes = group["routes"]
    require(isinstance(name, str) and name in FREE_WALKS,
            "Choose the exact name of a free walk from " + ", ".join(FREE_WALKS))
    require(spec.get("live_motion") and group.get("biomechanics")
            and slot != group.get("player_slot") and routes[slot]["pace"] > 0
            and all(r.get("observed") is None and r.get("loop_ticks") is None
                    and not r.get("stride_only") for r in routes),
            "Choose a moving Resident on a scheduled route without loops or measured tracks")


def check_walk_sources(spec, frames):
    """Verify the selected slot, packed phase and active stride even between film frames."""
    routes = spec["studio_group"]["routes"]
    manifest = count = None
    results = {}
    for i, route in enumerate(routes):
        if "walk_style" not in route:
            require(all("walk_source" not in f["people"][i] for f in frames),
                    f"Unexpected walk source at slot {i}")
            continue
        name = route["walk_style"]
        require_free_walk(spec, i, name)
        if manifest is None:
            from studio import NATIVE
            manifest = load(NATIVE / "assets" / "100style-manifest.json")
        path = f"skeleton/{name}_FW/{name}_FW_skeleton.glb"
        matches = [item for item in manifest["files"] if item["path"] == path]
        require(len(matches) == 1, f"Missing or ambiguous walk {name}")
        digest = matches[0]["sha256"]
        revision = manifest["source"]["revision"]
        index = FREE_WALKS[name]
        previous = None
        moving = 0
        for t, frame in enumerate(frames):
            tag = f"{name} at tick {t}, slot {i}"
            p = frame["people"][i]
            proof = p.get("walk_source")
            require(frame["tick"] == t and p["id"] == route["id"]
                    and p["key"] == route["performance"]["citizen_key"] and "player" not in p
                    and isinstance(proof, dict) and proof.get("name") == name
                    and type(proof.get("index")) is int and proof["index"] == index
                    and type(proof.get("style_count")) is int and proof["style_count"] > index,
                    "Wrong walk assignment for " + tag)
            if count is None:
                count = proof["style_count"]
            src = proof.get("source")
            require(proof["style_count"] == count and isinstance(src, dict)
                    and type(src.get("slot")) is int and src["slot"] == 0
                    and src.get("loop") == name and src.get("path") == path
                    and src.get("sha256") == digest and src.get("revision") == revision,
                    "Unregistered walk source for " + tag)
            phase, anim = p.get("phase"), p.get("walk_anim")
            stride, pace = proof.get("stride_m"), proof.get("natural_pace")
            speed, gait = p.get("speed"), p["gait"]
            length, cadence = gait.get("stride_m"), gait.get("cadence_spm")
            require(all(type(x) in (float, int) and math.isfinite(x)
                        for x in (phase, anim, src.get("phase"), src.get("frame"), stride,
                                  pace, speed, length, cadence))
                    and 0 <= phase < 1 and 0 <= anim < 1 and min(stride, pace) > 0
                    and min(speed, length, cadence) >= 0, "Invalid walk values for " + tag)
            # motion::walk_anim stores 32 samples plus a closing copy per walk.
            expected = 33 * index + .001 + min(phase, .99999) * 31.998
            require(src["phase"] == anim and abs(src["frame"] - expected) < .0001
                    and abs(src["frame"] - anim * count * 33) < .0001,
                    "Wrong packed walk phase for " + tag)
            if previous is None:
                results[i] = dict(name=name, index=index, style_count=count, stride_m=stride,
                                  natural_pace=pace, path=path, sha256=digest, revision=revision)
            require(stride == results[i]["stride_m"] and pace == results[i]["natural_pace"],
                    "Walk calibration changed for " + tag)
            if speed > .0001:
                moving += 1
                require(length == stride and cadence > 0 and abs(cadence*stride - 120*speed) < .001,
                        "Wrong active walk stride or cadence for " + tag)
            else:
                require(length == cadence == 0, "Nonzero idle gait for " + tag)
            # Below the stop threshold the controller may still settle to a passing pose.
            if previous is not None and speed > .12:
                travel = math.dist(previous["origin"][::2], p["origin"][::2])
                advance = (phase - previous["phase"]) % 1.
                require(abs(advance * stride - travel) < 1e-6, "Walk clock disagrees with travel for " + tag)
            previous = p
        require(moving, f"No moving frames for {name} at slot {i}")
        results[i].update(verified_ticks=len(frames), moving_ticks=moving)
    return results


def check_filmed_walk(saved, actor, which):
    if "walk_source" not in actor:
        require("walk_source" not in saved, "Unexpected filmed walk at " + which)
        return
    fields = ("id", "key", "model", "speed", "phase", "walk_anim", "gait", "walk_source")
    require(all(saved.get(k) == actor[k] for k in fields)
            and json.dumps(saved["walk_source"], sort_keys=True, allow_nan=False)
            == json.dumps(actor["walk_source"], sort_keys=True, allow_nan=False),
            "Unmatched filmed walk at " + which)


def measure(rehearsal):
    """Inspect the two indexed soles and final joints through the unsaved ticks."""
    spec = load(rehearsal / "session.json")
    data = load(rehearsal / "ensemble.json")
    frames = data["frames"]
    routes = spec["studio_group"]["routes"]
    require(spec["studio_poses_only"] and data["hz"] == 60
            and len(frames) == spec["shots"][-1]["tick"] + 1
            and all(t == f["tick"] and len(f["people"]) == len(routes)
                    for t, f in enumerate(frames)), "incomplete rehearsal")
    from studio_group_trace import audit_handsets
    audit_handsets(spec, data)
    player = _check_cast(spec, data)
    walks = check_walk_sources(spec, frames)
    head = data["names"].index("Head")
    hips = data["names"].index("Hips")
    report = {}
    for i, route in enumerate(routes):
        key = route["id"]
        yaw = math.radians(route["heading"])
        start, span = route["stop"] or (len(frames), 0)
        stop = min(route["resume"] or len(frames), start + span + 16)
        contacts = {}
        drift = gap = drop = reverse = stretch = 0.
        support = 0
        foot_travel = 0.
        patches = {}
        rolls = {level: [[], []] for level in ("lod0", "lod1")}
        shared = {level: [0, 0] for level in rolls}
        meshes = {}
        previous = []
        for t, frame in enumerate(frames):
            actor = frame["people"][i]
            require(actor["id"] == key and actor["key"] == route["performance"]["citizen_key"],
                    f"wrong identity at {key}, tick {t}")
            require(len(actor["xyz"]) == len(actor["uv"]) == 55
                    and all(0 < u < 1 and 0 < v < 1 for u, v in actor["uv"]),
                    f"joint outside the camera at {key}, tick {t}")
            stretch = max(stretch, max(abs(delta or 0.) for delta in actor["stretch"]))
            current = {}
            planted = True
            for level in ("lod0", "lod1"):
                sole = actor["soles"][level]
                mesh = tuple(sole[k] for k in ("mesh_id", "vertex_set_sha256", "base_vertex"))
                require(meshes.setdefault(level, mesh) == mesh, f"changed mesh {key} {level} at {t}")
                require(len(sole["low_m"]) == len(sole["touching"]) == 2
                        and all(math.isfinite(x) for x in sole["low_m"]), f"invalid sole at {key} {t}")
                gap = max(gap, abs(min(sole["low_m"])))
                planted &= any(sole["touching"])
                for side, points in enumerate(sole["touching"]):
                    ids = {vertex for vertex, _ in points}
                    require(len(ids) == len(points) and bool(ids) == (sole["low_m"][side] <= 1.e-5),
                            f"invalid contact set at {key} {t}")
                    # Rolling to new material is not evidence of no slip.
                    # Record every interval lacking a persistent vertex.
                    prior = patches.get((level, side))
                    if prior and ids:
                        if prior.isdisjoint(ids):
                            rolls[level][side].append(t)
                        else:
                            shared[level][side] += 1
                    patches[level, side] = ids
                    for vertex, position in points:
                        require(len(position) == 3 and all(map(math.isfinite, position)),
                                f"invalid contact position at {key} {t}")
                        # Test every measured depth independently of the summary.
                        gap = max(gap, -position[1])
                        ref = (level, side, vertex)
                        origin = contacts.get(ref, position)
                        drift = max(drift, math.dist(origin, position))
                        current[ref] = origin
            contacts = current
            support += int(planted)
            xyz = actor["xyz"]
            if previous:
                # Also catch jumps across missing or changing support IDs.
                foot_travel = max(foot_travel, *(math.dist(previous[-1][j], xyz[j])
                                                 for j in (49, 50, 53, 54)))
            if start < t < stop:
                before, after = previous[-1][head], xyz[head]
                reverse = max(reverse, (before[0] - after[0]) * math.sin(yaw)
                              + (before[2] - after[2]) * math.cos(yaw))
                if t >= start + 8:
                    drop = max(drop, previous[-8][hips][1] - xyz[hips][1])
            previous.append(xyz)
        rolling = {lod: _rolling_contacts(frames, i, lod, rolls[lod], shared[lod])
                   for lod in rolls}
        report[key] = dict(poses=len(frames), supported_both_meshes=support, rolling=rolling,
                           nearest_error_mm=1000 * gap, continuous_point_drift_mm=1000 * drift,
                           max_bone_length_error_mm=1000 * stretch,
                           braking_hip_drop_8_ticks_mm=1000 * drop,
                           braking_head_reverse_1_tick_mm=1000 * reverse,
                           contact_switch_ticks=rolls, shared_contact_intervals=shared,
                           max_foot_step_mm=1000 * foot_travel,
                           contact_pass=(gap < .0001 and drift < .001 and foot_travel <= .100
                                         and all(all(counts) for counts in shared.values())
                                         and support == len(frames)
                                         and all(v["pass"] for v in rolling.values())))
        if i in walks:
            report[key]["walk_source"] = walks[i]
        if any(not v["complete"] for v in rolling.values()):
            report[key]["unverified"] = "missing or inconsistent rolling contact evidence"
    # Archived receipts still support the original position measurements.
    # They are missing bone orientations and cannot clear a new film.
    if "parents" not in data:
        for row in report.values():
            row.update(motion_pass=False, unverified="legacy receipt without rotations")
        return report

    from studio_timing import peaks, stationary_transfer, stationary_passed
    from studio_angle_checks import audit_angles
    from studio_cycle_checks import audit_cycles
    from studio_limit_checks import audit_limits

    args = (frames, routes, data["parents"], data["hz"])
    angles, limits, cycles = audit_angles(*args), audit_limits(*args), audit_cycles(*args)
    for i, route in enumerate(routes):
        key = route["id"]
        row = report[key]
        samples = [f["people"][i] for f in frames]
        acceleration = peaks(data["names"], samples)
        row.update(angles=angles[key], limits=limits[key], cycles=cycles[key],
                   displacement_change=acceleration)
        row["stationary_transfer"] = stationary_transfer(samples, hips, head, row)
        if spec["studio_group"].get("biomechanics"):
            row["gait_profiles"] = sorted({p["gait"]["movement"] for p in samples})
            row["recovery_ticks"] = sum(max(p["recovery"]) > 0 for p in samples)
            is_player = player is not None and i == player["slot"]
            if is_player:
                row["player"] = player
            if route.get("loop_ticks") or is_player:
                # Do not count a stationary turn or the long halt as a stride.
                measured = samples[405:] if is_player and "route" in player else samples
                row["measured"] = {level: measured_gait(measured, level, data["hz"])
                                   for level in ("lod0", "lod1")}
                if measured is not samples:
                    for stat in row["measured"].values():
                        stat["start_tick"] = 405
                        stat["strikes"] = [(405+t, side) for t,side in stat["strikes"]]
                require(all(v["complete_strides"] for v in row["measured"].values()),
                        f"no same-foot stride events at {key}")
            for p in samples:
                gait = p["gait"]
                cadence = gait["cadence_spm"]
                stride = gait["stride_m"]
                require(math.isfinite(gait["lean_deg"]) and min(cadence, stride) >= 0
                        and abs(cadence * stride - 120 * p["speed"]) < .001,
                        f"inconsistent gait at {key}")
                for leg, value in enumerate(p["recovery"]):
                    require(0 <= value <= 1 and (value == 0 or
                            all(not p["soles"][lod]["touching"][leg]
                                and p["soles"][lod]["touching"][1-leg] for lod in ("lod0", "lod1"))),
                            f"recovery during support or flight at {key}")
        row["motion_pass"] = (row["contact_pass"] and angles[key]["pass"]
                              and acceleration["passed"] and stationary_passed(row)
                              and ("player" not in row or _cuts_passed(row["player"]))
                              and limits[key]["pass"] and cycles[key]["pass"])
    return report


def compare(rehearsal, film):
    spec = load(rehearsal / "session.json")
    require(spec["studio_poses_only"], "missing CPU reference")
    spec["studio_poses_only"] = False
    require(load(film / "session.json") == spec, "different choreography or camera")
    data = load(rehearsal / "ensemble.json")
    frames = data["frames"]
    require(data["hz"] == 60 and len(frames) == spec["shots"][-1]["tick"] + 1,
            "incomplete rehearsal")
    routes = spec["studio_group"]["routes"]
    if spec["studio_group"].get("player_slot") is not None:
        require(_cuts_passed(_check_cast(spec, data)), "Unverified Player match in film")
    from studio_group_trace import audit_handsets
    check_props = audit_handsets(spec, data)
    from studio_group_trace import require_read_exposures
    verified_phone_ticks = []
    check_walk_sources(spec, frames)
    lods = {}
    worst = 0.
    for shot in spec["shots"]:
        tick = shot["tick"]
        record = load(film / (shot["name"] + ".json"))
        check_props(tick, record)
        verified_phone_ticks.append(record["tick"])
        png = film / (shot["name"] + ".png")
        with png.open("rb") as stream:
            header = stream.read(24)
        require(header.startswith(b"\x89PNG\r\n\x1a\n") and
                int.from_bytes(header[16:20], "big") == spec["width"] and
                int.from_bytes(header[20:24], "big") == spec["height"], f"bad picture at {tick}")
        frame = frames[tick]
        actors = frame["people"]
        draws = sorted(record["draws"], key=lambda row: row["agent_index"])
        require(frame["tick"] == record["tick"] == tick and record["drawn"] == list(range(len(routes)))
                and len(draws) == len(routes) and math.isfinite(record["exposure"])
                and record["exposure"] > 0, f"incomplete group at {tick}")
        for i, (route, actor, draw) in enumerate(zip(routes, actors, draws, strict=True)):
            which = f"{tick}, slot {i}"
            check_filmed_walk(record["agents"][i], actor, which)
            require(all(record["agents"][i].get(k) == actor.get(k)
                        for k in ("partner", "partner_attention")), "unmatched partner at " + which)
            require(record["agents"][i].get("scripted_reaction") == actor.get("scripted_reaction"),
                    "unmatched behavior input at " + which)
            if spec["studio_group"].get("player_slot") is not None:
                saved = record["agents"][i]
                require(saved["id"] == actor["id"] and saved["key"] == actor["key"]
                        and saved["model"] == actor["model"]
                        and saved["bind_sha256"] == actor["bind_sha256"]
                        and saved.get("player") == actor.get("player")
                        and saved["walk_transfer"] == actor["walk_transfer"],
                        f"unmatched controller at {which}")
            require(draw["agent_index"] == i and draw["model"] == actor["model"]
                    and route["id"] == actor["id"] and draw["pose_status"] == "complete"
                    and draw["pose_upload"]["bone_sha256"] == actor["bone_sha256"]
                    and draw["position_scale"] == actor["position_scale"]
                    and draw["rotation"] == actor["rotation"]
                    and draw["encoded"]["morph_skin"] and draw["encoded"]["skin_cloth_indices"] > 0,
                    f"unmatched draw at {which}")
            require(all(0 < u < 1 and 0 < v < 1 for u, v in actor["uv"]),
                    f"joint outside the camera at {which}")
            lod = "lod" + str(draw["lod"])
            sole = actor["soles"][lod]
            require(draw["mesh_slice"][0] == sole["base_vertex"], f"unmeasured mesh at {which}")
            require(len(sole["touching"]) == len(sole["low_m"]) == 2 and any(sole["touching"]),
                    f"missing shown shoe support at {which}")
            for points, low in zip(sole["touching"], sole["low_m"]):
                require(math.isfinite(low) and bool(points) == (low <= 1.e-5)
                        and all(len(p) == 3 and math.isfinite(p[1]) and p[1] <= 1.e-5 for _, p in points),
                        f"invalid shown shoe support at {which}")
                if points:
                    depth = min(p[1] for _, p in points)
                    require(abs(depth - low) <= 1.e-5, f"inconsistent shown sole at {which}")
                    worst = max(worst, -depth * 1000.)
            worst = max(worst, abs(min(sole["low_m"])) * 1000.)
            lods[lod] = lods.get(lod, 0) + 1
    require(worst < 0.1, f"shown sole gap of {worst:.4f} mm")
    result = dict(frames=len(spec["shots"]), draws=sum(lods.values()), lods=lods,
                  shown_nearest_gap_mm=worst, hz=data["hz"], actors=len(routes))
    evidence = require_read_exposures(routes, verified_phone_ticks)
    if evidence:
        result["full_read_submission_ticks"] = evidence
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rehearsal", type=Path)
    parser.add_argument("film", type=Path, nargs="?")
    args = parser.parse_args()
    result = compare(args.rehearsal, args.film) if args.film else measure(args.rehearsal)
    print(json.dumps(result, indent=2))
    require_motion(measure(args.rehearsal) if args.film else result)

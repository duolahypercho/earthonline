# SPDX-License-Identifier: Apache-2.0
"""Rehearse the fitted group on CPU first. Film the identical route on the shared stage."""
from pathlib import Path
from studio_group_check import compare, measure, require_motion, FREE_WALKS, require_free_walk
import argparse
import json
import secrets
import subprocess
import studio


def production_take(spec, take):
    """Fit the two-person lens or the full cast around one 60 Hz route."""
    group = spec["studio_group"]
    routes = group["routes"]
    pair = take.startswith("pair")
    if not take.endswith("-before"):
        group.update(planned_walk=True, greet_partner=True)
        routes[0]["upper"].update(weight=.90, start_tick=42, fade_in=.47, fade_out=.59, rate=1.10)
        routes[1]["upper"].update(fade_in=.49, fade_out=.61, rate=1.04)
    if pair:
        group.update(routes=routes[:2], focus=[-.12, .63, 4.225], elevation=5.)
        spec["subjects"] = [dict(spec["subjects"][0], actor=str(studio.PRIVATE / "sandbox/pair24b/actor"),
                                 fit=str(studio.PRIVATE / "sandbox/pair24b/fit"))]
    spec.update(width=1920, height=832 if pair else 1080)
    camera = dict(side_deg=24., distance_m=7.4, fov_deg=22.) if pair else {}
    shot = dict(spec["shots"][0], **camera)
    spec["shots"] = [dict(shot, name=f"g{t:04}", tick=t) for t in range(0, 361, 2)]
    return spec


def brakes(spec, case):
    """Vary phase, pace and available warning without editing the controller clock."""
    if case not in range(12):
        raise ValueError("Choose a braking case from 0 through 11")
    group = spec["studio_group"]
    group.update(planned_walk=True, focus=[0, .73, 1.75], elevation=23.)
    for i, r in enumerate(group["routes"]):
        speed = 1.30
        if case < 6:
            start, ramp, stop, span, hold = 23, 42, 113 + 6*case, 48, 48
        elif case < 9:
            j = case - 6
            speed = [.78, .98, 1.18, 1.38, 1.54][(i + case) % 5]
            start, ramp, stop, span, hold = 24, [45, 33, 35][j], 122 + 7*j, [60, 42, 30][j], [20, 31, 42][j]
        else:
            start, ramp, stop, span, hold = 22, 34, 103 + 9*(case - 9), [12, 6, 1][case - 9], 50
        r.update(upper=None, listen=None, start_xz=[(i-2)*1.15, 0.], heading=0., start=start,
                 ramp=ramp, pace=speed, stop=[stop, span], resume=stop + span + hold)
    end = (stop + span + hold + ramp + 23) // 3 * 3
    spec["shots"] = [dict(spec["shots"][0], tick=t, name=f"g{t:04}") for t in range(0, end+1, 3)]
    return spec


def mixed_walk(control=False):
    """A steady fifth walker crossing four independently timed Residents."""
    spec = rehearsal("ensemble")
    group = spec["studio_group"]
    route = group["routes"][4]
    speed = 1.30
    # Travel from x=-3.90 to +3.90 on the clear strip between the pairs.
    # Choose the same position at tick zero after each role's own preroll.
    preroll = 103
    group["preroll"] = preroll
    start, ramp = (-35, 24) if control else (-preroll, 0)
    route.update(heading=90., pace=speed, start=start, ramp=ramp,
                 start_xz=[-3.90 + speed * (start + ramp/2) / 60., 1.98])
    if not control:
        group["player_slot"] = 4
        route["performance"] = dict(route["performance"], start_tick=0, stride_phase=0.)
    return spec


REACTIONS = studio.REACTIONS


def reactions(control=False):
    """Keep the same paths and Player. Follow each partner’s solved eyes."""
    spec = mixed_walk()
    cast = spec["studio_group"]["routes"]
    for route in cast[:4]:
        route.update(upper=None, listen=None)
    actions = (("WarmGreet", 22, 99, 1), ("BriefNod", 51, 110, 0),
               ("WarmGreet", 85, 202, 3), ("BriefNod", 159, 242, 2))
    for route, (kind, a, b, target) in zip(cast[:4], actions, strict=True):
        route["cue"] = dict(kind="None" if control else kind, begin=a, end=b, target=target)
    return spec


def set_cues(spec, settings):
    """Select a real live reaction by name on a free scheduled walker."""
    if not settings:
        return
    group = spec["studio_group"]
    if not spec["studio_poses_only"] or not spec["live_motion"] or not group.get("biomechanics"):
        raise ValueError("Choose a fitted CPU rehearsal with live motion")
    routes = group["routes"]
    slots = {str(r["performance"]["citizen_key"]): i for i, r in enumerate(routes)}
    if len(slots) != len(routes):
        raise ValueError("Duplicate citizen keys")
    pending = {}
    for item in settings:
        key, sep, value = item.partition("=")
        fields = value.split(",")
        if not sep or key not in slots or key in pending or len(fields) not in (3, 4):
            raise ValueError("Choose one CITIZEN=KIND,BEGIN,END[,PARTNER] per slot")
        kind, begin, end, *partner = fields
        if kind not in REACTIONS:
            raise ValueError("Choose one of " + ", ".join(REACTIONS))
        if not (begin.isdecimal() and end.isdecimal() and
                0 <= int(begin) < int(end) <= spec["shots"][-1]["tick"]):
            raise ValueError("Use increasing in-range ticks for the reaction")
        i = slots[key]
        if group.get("player_slot") == i or int(key) > 0xffffffff or any(
            routes[i].get(k) is not None for k in ("upper", "listen", "observed", "loop_ticks")
        ) or routes[i].get("stride_only"):
            raise ValueError("Use an unoccupied Resident, for example on --take reactions-control")
        if partner and (partner[0] not in slots or partner[0] == key):
            raise ValueError("The partner must be a different cast member")
        pending[key] = dict(kind=kind, begin=int(begin), end=int(end),
                            target=slots[partner[0]] if partner else None)
    for key, cue in pending.items():
        routes[slots[key]]["cue"] = cue


def rehearsal(take="crossing"):
    if take in ("reactions", "reactions-control"):
        return reactions(take == "reactions-control")
    if take in ("mixed", "mixed-control"):
        return mixed_walk(take == "mixed-control")
    if take in ("pair", "pair-before", "ensemble", "ensemble-before"):
        return production_take(rehearsal("crossing"), take)
    if len(studio.PEOPLE) != 5:
        raise ValueError("A rehearsal requires the five registered fitted actors on a private studio card.")
    cast = studio.PRIVATE / "sandbox" / "grp24b"
    subject = dict(name="group", actor=str(cast / "actor"), fit=str(cast / "fit"), hair="source")

    def wave(start, end, rate=.9):
        return dict(clip=[3, 3], weight=.92, offset=.12, rate=rate,
                    start_tick=start, end_tick=end, fade_in=.50, fade_out=.60)

    def route(index, xz, heading, pace, start, ramp, stop, resume=None, upper=None, listen=None):
        actor = studio.PEOPLE[index]
        return dict(id=actor["name"], performance=actor["performance"], start_xz=xz,
                    heading=heading, pace=pace, start=start, ramp=ramp, stop=stop, resume=resume,
                    upper=upper, listen=listen)

    routes = [
        route(0, [-2.98, 5.3], 90, 1.30, -35, 42, [174, 60], 299),
        route(1, [2.50, 3.15], -90, 1.30, 11, 45, [191, 60], 306,
              upper=wave(23, 133), listen=[0, 0, 132]),
        route(2, [-4.24, .35], 79, .98, 13, 42, [94, 48],
              upper=wave(86, 204, .83), listen=[3, 42, 355]),
        route(3, [1.17, .10], -73, 1.08, 40, 36, [126, 48],
              upper=wave(157, 275, .97), listen=[2, 36, 360]),
        route(4, [2.60, -.95], 16, .94, -12, 54, [161, 54], 275),
    ]
    if take in ("crossing", "reference"):
        # Keep one continuous passer while the others exchange greetings.
        routes[0].update(resume=319, listen=[1, 18, 118],
                         upper=dict(wave(55, 141, 1.04), weight=.71, offset=.17,
                                    fade_in=.46, fade_out=.55))
        routes[1].update(resume=277)
        routes[2]["upper"].update(start_tick=110, end_tick=225)
        routes[3]["upper"].update(start_tick=190, end_tick=305)
        routes[4].update(pace=.78, stop=None, resume=None, heading=12)
    group = dict(focus=[0., .8, 3.1], elevation=26., finish_step=True, routes=routes,
                 biomechanics=take != "reference")
    end = 360
    if take in ("cycle", "loop"):
        # These are horizontal 24b stride metres. At 60 ticks per stride
        # four strides span a full respiratory cycle to within a few ticks.
        # The real continuation at the endpoint is the splice witness.
        stride = 1.3342061042785645
        loop = take == "loop"
        group["focus"] = [0., .8, 3.4 if loop else 1.5]
        end = 306 if loop else 150
        for i, r in enumerate(routes):
            r.update(start=-35, ramp=20, upper=None, listen=None, stop=None, resume=None,
                     start_xz=[(i-2)*1.42, -.65], heading=0., pace=stride if loop else stride*60/63,
                     loop_ticks=[60, 240] if loop else [63, 63], stride_only=not loop)
    shots = [dict(name=f"g{t:04}", hour=12.5, side_deg=0, distance_m=9., fov_deg=50. if take == "loop" else 34.,
                  full=True, game_camera=True, tick=t) for t in range(0, end+1, 3)]
    return dict(width=960, height=540, studio=True, studio_transitions=True, studio_group=group,
                studio_poses_only=True, screen_lighting=True, people_motions=True, live_motion=True,
                subjects=[subject], shots=shots)


def set_walk_styles(spec, settings):
    """Select a free base walk. Leave the citizen's gesture and gaze inputs alone."""
    if not settings:
        return
    if not spec["studio_poses_only"]:
        raise ValueError("Set walks on a new CPU rehearsal before filming")
    routes = spec["studio_group"]["routes"]
    slots = {str(r["performance"]["citizen_key"]): i for i, r in enumerate(routes)}
    if len(slots) != len(routes):
        raise ValueError("Citizen keys must be unique")
    pending = {}
    for item in settings:
        key, sep, name = item.partition("=")
        if not sep or key not in slots or slots[key] in pending:
            raise ValueError("Use each cast member once, as CITIZEN=STYLE")
        slot = slots[key]
        require_free_walk(spec, slot, name)
        pending[slot] = name
    for slot, name in pending.items():
        routes[slot]["walk_style"] = name


def set_arm_swing(spec, settings):
    """Key changes to this cast. Replaying a saved film never changes them."""
    if not settings:
        return
    group = spec["studio_group"]
    if not spec["studio_poses_only"] or not group.get("biomechanics"):
        raise ValueError("Free arm swing requires a new fitted walking rehearsal")
    routes = {str(r["performance"]["citizen_key"]): r for r in group["routes"]}
    if len(routes) != len(group["routes"]):
        raise ValueError("Citizen keys must be unique")
    pending = {}
    for item in settings:
        key, sep, amount = item.partition("=")
        if not sep or key not in routes or key in pending:
            raise ValueError("Use each cast member once, as CITIZEN=DEGREES")
        slot = group.get("player_slot")
        if slot is not None and group["routes"][slot] is routes[key]:
            raise ValueError("Free arm overrides apply to Residents only")
        swing = float(amount)
        if not -2. <= swing <= 2.:
            raise ValueError("Free swing must be between -2 and 2 degrees")
        pending[key] = swing
    for key, swing in pending.items():
        routes[key]["free_arm_deg"] = swing


def run(spec, name, binary):
    if not spec["studio_poses_only"]:
        from studio_group_trace import require_read_exposures
        require_read_exposures(spec["studio_group"]["routes"], [s["tick"] for s in spec["shots"]])
        return studio.capture(spec, name, binary)
    card = studio.PRIVATE / "cards" / (name + ".json")
    with card.open("x") as f:
        json.dump(spec, f, indent=2)
    out = studio.PRIVATE / "renders" / name
    subprocess.run([binary, card, out], env=studio.ENV, cwd=studio.NATIVE, check=True)
    return out


PRESET_TAKES = ("mixed", "mixed-control", "reactions", "reactions-control")



FREE_SCENES = {"free-walk": "mixed-control", "free-mixed": "mixed",
               "line-walk": "mixed-control"}
DESK_TAKES = (*PRESET_TAKES, *FREE_SCENES)
BEARINGS = ("Natural", "Forward", "Upright", "Firm", "Relaxed")


class DeskInput(ValueError):
    """Only fixed, user-facing messages may cross the local review boundary."""


def posture_recipe(take, people):
    """Start from a fresh registered session. No caller-supplied routes or file names."""
    if take not in DESK_TAKES:
        raise DeskInput("Choose a five-person scene.")
    spec = rehearsal(FREE_SCENES.get(take, take))
    group = spec["studio_group"]
    routes = {r["id"]: r for r in group["routes"]}
    if take in FREE_SCENES:
        group["biomechanics"] = True
        for r in routes.values():
            r.update(upper=None, listen=None)
    if take == "line-walk":
        # End the acceleration before the first displayed frame. Travel
        # starts at z=0 on the flat floor at 1.30 m/s and ends at z=3.90.
        # Keep all five registered identities, gait phases and start times.
        group.update(focus=[0., .90, 2.05], elevation=7., greet_partner=False)
        for i, r in enumerate(routes.values()):
            r.update(start_xz=[(i-2)*1.04, -.65], heading=0., pace=1.30,
                     start=-42, ramp=24, stop=None, resume=None)
        spec["shots"] = [dict(s, side_deg=0., distance_m=9., fov_deg=34.)
                         for s in spec["shots"] if s["tick"] <= 180]
    if type(people) is not dict or not people.keys() <= routes.keys():
        raise DeskInput("Choose only members of this five-person cast.")
    last = spec["shots"][-1]["tick"]
    # Each registered body may append one prop. A peer looking
    # toward the reader does not consume the reader's own controls.
    for actor, item in people.items():
        r = routes[actor]
        if type(item) is not dict or not item or not item.keys() <= {"posture", "read_screen"}:
            raise DeskInput("Each edited person needs posture or a phone interval.")
        if "posture" in item:
            p = item["posture"]
            if (type(p) is not dict or set(p) != {"bearing", "mix", "spine_deg", "neck_deg"}
                    or p["bearing"] not in BEARINGS):
                raise DeskInput("Choose a bearing, its mix, and both angle offsets.")
            for key, lo, hi in (("mix", 0, 1), ("spine_deg", -4, 8), ("neck_deg", -4, 8)):
                if type(p[key]) not in (int, float) or not lo <= p[key] <= hi:
                    raise DeskInput("Use a mix from 0 to 100% and offsets from −4° to +8°.")
            if p["bearing"] != "Natural" or p["spine_deg"] or p["neck_deg"]:
                r["posture"] = p.copy()
        if "read_screen" in item:
            if (not group.get("biomechanics") or any(r.get(k) is not None for k in
                    ("cue", "upper", "listen", "observed", "loop_ticks")) or r.get("stride_only")):
                raise DeskInput("A phone needs a free route without cues, gaze, recorded input or a stride loop. Try Free walk.")
            ticks = item["read_screen"]
            if type(ticks) is not list or len(ticks) != 4 or not all(type(t) is int for t in ticks):
                raise DeskInput("Enter four whole display ticks for the phone.")
            a, b, c, d = ticks
            if a < 0 or d > last or b-a < 15 or c-b < 1 or d-c < 15:
                raise DeskInput(f"Use ticks 0–{last}. Allow ≥15 ticks to look down, ≥1 to read and ≥15 to return.")
            r["read_screen"] = ticks[:]
    return spec


def desk_recipe(spec):
    """Expose a small replayable recipe only if it reconstructs the exact checked card."""
    import studio_group_index as index

    people = {}
    for r in spec["studio_group"]["routes"]:
        fields = {k: r[k] for k in ("posture", "read_screen") if r.get(k) is not None}
        if fields:
            people[r["id"]] = fields
    encoded = index._encode(spec)
    for take in DESK_TAKES:
        try:
            if index._encode(posture_recipe(take, people)) == encoded:
                return dict(take=take, **({"people": people} if people else {}))
        except DeskInput:
            continue
    return None


def _bearing_view(p, spec):
    """Report what the final skeleton did, in degrees. Positive is forward or down."""
    import math

    def cross(a, b):
        return [a[i-2]*b[i-1]-a[i-1]*b[i-2] for i in range(3)]

    def rotate(q, v):
        t = cross(q[:3], v)
        return [x + 2*(q[3]*y+z) for x,y,z in zip(v, t, cross(q[:3], t))]

    face = [0., 0., 1.]
    for j in (5, 4, 3, 2, 1, 0):
        face = rotate(p["local_xyzw"][j], face)
    face = rotate(p["rotation"], face)
    yaw = math.radians(p["heading"])
    x,y,z = (a-b for a,b in zip(p["xyz"][4], p["xyz"][0]))
    view = dict(lean=math.degrees(math.atan2(x*math.sin(yaw)+z*math.cos(yaw), y)),
                pitch=math.degrees(math.atan2(-face[1], math.hypot(face[0], face[2]))))
    h = p.get("handset")
    if h is None:
        return view

    # Tight display bounds, including the chamfered corners. This projects
    # the verified 3D receipt onto the same native pinhole camera as the rig.
    g, shot = spec["studio_group"], spec["shots"][0]
    a, b = math.radians(shot["side_deg"]), math.radians(g["elevation"])
    s,c,k,l = math.sin(a), math.cos(a), math.cos(b), math.sin(b)
    f = .5 / math.tan(.5*math.radians(shot["fov_deg"]))

    def uv(point):
        x,y,z = (v-u for v,u in zip(point, g["focus"]))
        w = shot["distance_m"] - k*(x*s+z*c) - l*y
        if w < .035:
            raise ValueError("Screen behind camera")
        return [.5 + f*spec["height"]/spec["width"] * (c*x-s*z)/w,
                .5 - f*(k*y-l*(s*x+c*z))/w]

    if any(math.dist(uv(p["xyz"][j]), p["uv"][j]) > 1e-5 for j in (7, 8, 31)):
        raise ValueError("Hand or eye projection does not match the shot")
    centre, rot = h["screen_m"], h["rot_xyzw"]
    corners = [uv([v+d for v,d in zip(centre, rotate(rot, [x*.03245, y*.06975, 0.]))])
               for x,y in ((-1,-1),(1,-1),(1,1),(-1,1))]
    aim = [x+u*h["distance_m"] for x,u in zip(h["eyes_m"], h["optical_axis"])]
    view.update(face=corners, screen=uv(centre), eye=uv(h["eyes_m"]), aim=uv(aim),
                error=math.degrees(math.acos(h["aim_cos"])))
    return view


def desk_preview(spec, data, receipt, match):
    """Expose projected markers only. Never treat CPU rows as exposures."""
    import studio_group_trace as trace

    g = spec["studio_group"]
    routes, models, frames = g["routes"], data["models"], data["frames"]
    parents, player = data["parents"][:], g.get("player_slot")
    if parents[0] is None:
        parents[0] = -1
    trace.audit_handsets(spec, data)
    recipe = desk_recipe(spec)
    trace._require(recipe and data["hz"] == 60 and type(data["hz"]) is int
                   and len(frames) == spec["shots"][-1]["tick"] + 1
                   and len(routes) == len(models) == len(set(models)) == 5
                   and data["names"] == trace._NAMES and parents == trace._PARENTS
                   and all(type(p) is int for p in parents), "wrong rehearsal")
    ids = [(r["id"], r["performance"]["citizen_key"], models[i],
            frames[0]["people"][i]["bind_sha256"]) for i, r in enumerate(routes)]
    # Native appends props after all bodies, in cast order, even
    # outside the active read windows. JSON object order is immaterial.
    slots = {r["id"]: slot for slot, r in enumerate(
        (r for r in routes if r.get("read_screen") is not None), start=len(routes))}
    rows = []
    for tick, f in enumerate(frames):
        trace._require(type(f["tick"]) is int and f["tick"] == tick and len(f["people"]) == len(routes),
                       "missing rehearsal tick")
        people = []
        for i, p in enumerate(f["people"]):
            trace._actor(p, ids[i], i == player, (tick + g.get("preroll", 95)) / 60)
            route = routes[i]
            request, clock = route.get("posture"), route.get("read_screen")
            if clock is not None and request is None:
                request = dict(bearing="Natural", mix=1., spine_deg=0., neck_deg=0.)
            observed, handset = p.get("posture"), p.get("handset")
            if request is not None:
                trace._require(type(observed) is dict and observed["bearing"] == request["bearing"]
                               and all(trace._number(observed[k]) and abs(observed[k]-request[k]) <= 1e-6
                                       for k in ("mix", "spine_deg", "neck_deg")), "wrong posture")
            else:
                trace._require(observed is None, "unexpected posture")
            trace._require(p.get("read_screen") == clock, "wrong phone interval")
            if clock is None:
                trace._require(handset is None, "unexpected handset")
            else:
                trace._require(type(handset) is dict and trace._uint(handset["owner_index"])
                               and handset["owner_index"] == i and trace._uint(handset["agent_index"])
                               and handset["agent_index"] == slots[route["id"]], "wrong phone holder or slot")
            row = dict(id=p["id"], speed=p["speed"], uv=p["uv"])
            if request is not None:
                row["bearing"] = dict(_bearing_view(p, spec), owner_index=i, tick=tick)
            people.append(row)
        rows.append(dict(tick=tick, people=people))
    return dict(id=receipt, title="CPU rehearsal", width=spec["width"], height=spec["height"],
                cast=[dict(id=r["id"], role="Player" if i == player else "NPC")
                      for i, r in enumerate(routes)], hz=60, ticks=list(range(len(rows))),
                frames=rows, names=data["names"], parents=parents, recipe=recipe, match=match)


class PresetFailure(Exception):
    def __init__(self, message, status, receipt):
        self.status = status
        self.public = {"error": message}
        if receipt is not None:
            self.public["cpu"] = receipt
            self.public["error"] += f" CPU rehearsal saved as {receipt}."
        super().__init__(self.public["error"])


def render_preset(take, binary, *, people=None, preview=False, match=None):
    """One fixed cast, one checked rehearsal, then the ordinary guarded capture."""
    import os
    import studio_group_index as index
    import studio_tape

    if take not in DESK_TAKES:
        raise ValueError("Unknown group film preset")
    receipt = None
    message, status = "Group rehearsal could not start.", 500
    try:
        root = index._root()
        index._stat(studio.PRIVATE / "cards", directory=True)
        spec = posture_recipe(take, {} if people is None else people)
        if spec["studio_poses_only"] is not True or len(spec["studio_group"]["routes"]) != 5:
            raise ValueError("Expected a five-person CPU rehearsal")
        prefix = "group-" + studio_tape.label(spec)

        def fresh():
            name = prefix + secrets.token_hex(6)
            if not index.NAME.fullmatch(name) or os.path.lexists(root / name):
                raise ValueError("Expected a fresh private group folder")
            return name

        name = fresh()
        message = "The native group rehearsal did not finish."
        cpu = run(spec, name, binary)
        if cpu != root / name or index._folder(root, cpu) != cpu:
            raise ValueError("Unexpected rehearsal output")
        message, status = "The rehearsal did not match the selected preset.", 422
        recorded = index._json(index._read(cpu / "session.json", 4*index.MB))
        size = index._stat(cpu / "ensemble.json").st_size
        if size > 0:
            receipt = name
        if index._encode(recorded) != index._encode(spec) or not 0 < size <= 192*index.MB:
            raise ValueError("Unexpected native rehearsal")
        message = "The group motion or contact checks did not pass."
        metrics = measure(cpu)
        studio_tape.verify(cpu, recorded)
        with (cpu / "motion-checks.json").open("x", encoding="utf8") as output:
            json.dump(metrics, output, indent=2, allow_nan=False)
        require_motion(metrics)
        if preview or match is not None:
            message = "Cannot verify the rehearsal, posture or phone evidence."
            raw = index._read(cpu / "ensemble.json", 192*index.MB)
            # Repeat the guarded CPU run in a fresh directory on capture. Require
            # byte-identical native evidence and an identical registered session.
            proof = index._sha(index._encode([recorded, index._sha(raw)]))
            if preview:
                return desk_preview(recorded, index._json(raw), receipt, proof)
            if proof != match:
                message = "The motion changed since playback. Rehearse this scene again."
                raise ValueError("Rehearsal changed")
        from studio_group_trace import require_read_exposures
        message, status = "Extend the reading interval to include a film frame for every phone.", 422
        require_read_exposures(recorded["studio_group"]["routes"], [s["tick"] for s in recorded["shots"]])
        message, status = "The guarded group capture did not finish.", 500
        name = fresh()
        # run routes film requests through studio.capture and studio-render.ps1.
        film = run(dict(recorded, studio_poses_only=False), name, binary)
        if film != root / name:
            raise ValueError("Unexpected film output")
        message, status = "The film could not be verified against its rehearsal.", 422
        return index.register(cpu, film)
    except Exception as cause:
        raise PresetFailure(message, status, receipt) from cause


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=studio.BINARY)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--take", choices=["pause", "crossing", "reference", "cycle", "loop",
                                      "pair", "pair-before", "ensemble", "ensemble-before",
                                      "mixed", "mixed-control", "reactions", "reactions-control"],
                      default="crossing")
    mode.add_argument("--brakes", action="store_true", help="Sweep all 12 planned stop cases on CPU")
    mode.add_argument("--brake", type=int, choices=range(12), help="One planned stop case on CPU")
    mode.add_argument("--film", type=Path, help="Folder of a completed CPU rehearsal")
    mode.add_argument("--register", type=Path, nargs=2, metavar=("CPU", "FILM"),
                      help="Check two existing private group folders for playback, without rendering")
    mode.add_argument("--suite", action="store_true", help="Check cycles, crossing, matched casts and independent upper reactions")
    mode.add_argument("--reaction-checks", action="store_true",
                      help="Pair all nine live Resident cues with matching controls on CPU")
    mode.add_argument("--encounter", type=Path,
                      help="Local 60 Hz JSON tape with tracks and optional registered fit names")
    parser.add_argument("--experiment", choices=["neutral", "pulse", "dodge"],
                        help="Add synthetic reaction inputs to --encounter only")
    parser.add_argument("--npc-walk", action="append", default=[], metavar="CITIZEN=STYLE",
                        help="Choose a free Resident walk per citizen from " + ", ".join(FREE_WALKS))
    parser.add_argument("--arm-swing", action="append", default=[], metavar="CITIZEN=DEGREES",
                        help="Adjust free walking swing by up to 2 degrees for this citizen")
    parser.add_argument("--npc-cue", action="append", default=[],
                        metavar="CITIZEN=KIND,BEGIN,END[,PARTNER]",
                        help="Script a live NPC reaction. Choose " + ", ".join(REACTIONS))
    args = parser.parse_args()
    if not args.register:
        try:
            if len(studio.PEOPLE) != 5:
                parser.error("The five-person studio card is required. See MOTION.md.")
            studio.prepare_outputs()
        except (OSError, ValueError):
            parser.error("Check the private studio card and output directories.")
    if args.register:
        if args.experiment or args.npc_walk or args.arm_swing or args.npc_cue:
            parser.error("Registration accepts finished recordings only")
        import studio_group_index
        print(json.dumps(studio_group_index.register(*args.register), allow_nan=False))
        raise SystemExit(0)
    if args.reaction_checks and (args.npc_walk or args.npc_cue or args.arm_swing):
        parser.error("--reaction-checks uses fixed routes, cues and arm settings")
    if args.npc_walk and (args.film or args.suite or args.brakes or args.encounter):
        parser.error("Use --npc-walk on one new scheduled rehearsal")
    if args.npc_cue and (args.film or args.suite or args.encounter):
        parser.error("Use --npc-cue on a new scheduled rehearsal")
    if args.arm_swing and args.film:
        parser.error("Set arm swing on the source rehearsal before filming")
    if args.experiment and not args.encounter:
        parser.error("--experiment requires --encounter")
    import studio_tape
    cases = ("cycle", "loop", "crossing", "mixed-control", "mixed", "reactions-control", "reactions") if args.suite else (args.take,)
    control = None
    if args.brakes or args.brake is not None:
        cases = range(12) if args.brakes else (args.brake,)
    if args.reaction_checks:
        from studio_reaction_checks import schedules, check_reaction_pair
        cases = schedules(rehearsal, brakes, set_cues, REACTIONS)
        failed_pairs = []
    for take in cases:
        if args.reaction_checks:
            case, active, spec = take
        elif args.encounter:
            spec = studio_tape.build(studio_tape.read(args.encounter), rehearsal, args.experiment)
        else:
            spec = brakes(rehearsal(), take) if isinstance(take, int) else rehearsal(take)
        try:
            set_arm_swing(spec, args.arm_swing)
            set_walk_styles(spec, args.npc_walk)
            set_cues(spec, args.npc_cue)
        except ValueError as error:
            parser.error(str(error))
        if args.film:
            spec = json.loads((args.film / "session.json").read_bytes())
            metrics = measure(args.film)
            studio_tape.verify(args.film, spec)
            require_motion(metrics)
            spec["studio_poses_only"] = False
        folder = run(spec, "group-" + studio_tape.label(spec) + secrets.token_hex(6), args.binary.resolve())
        print(folder, flush=True)
        if args.film:
            print(json.dumps(compare(args.film, folder), indent=2))
        else:
            if args.npc_walk and json.loads((folder / "session.json").read_bytes()) != spec:
                raise ValueError("Different native rehearsal inputs")
            metrics = measure(folder)
            studio_tape.verify(folder, spec)
            with (folder / "motion-checks.json").open("x", encoding="utf8") as f:
                json.dump(metrics, f, indent=2, allow_nan=False)
            print(json.dumps({k: v["motion_pass"] for k, v in metrics.items()}))
            require_motion(metrics)

            if args.reaction_checks:
                if not active:
                    quiet, plain_spec = folder, spec
                    continue
                result = check_reaction_pair(case, quiet, folder, [plain_spec, spec])
                with (folder / "reaction-checks.json").open("x", encoding="utf8") as f:
                    json.dump(result, f, indent=2, allow_nan=False)
                print(json.dumps(result, allow_nan=False), flush=True)
                if not result["pass"]:
                    failed_pairs.append(f"case {case} in {folder}")
                continue
            if args.suite and take == "mixed-control":
                control = folder
            if args.suite and take == "mixed":
                from studio_group_check import check_pair
                result = check_pair(control, folder)
                with (folder / "ownership.json").open("x", encoding="utf8") as f:
                    json.dump(result, f, indent=2, allow_nan=False)
                print(json.dumps(result))
            if args.suite and take == "reactions-control":
                quiet = folder
                plain_spec = spec
            if args.suite and take == "reactions":
                from studio_upper_checks import check_upper_pair
                result = check_upper_pair(quiet, folder, [plain_spec, spec])
                with (folder / "upper-layers.json").open("x", encoding="utf8") as f:
                    json.dump(result, f, indent=2, allow_nan=False)
                print(json.dumps(result))
            if take in ("cycle", "loop"):
                for key, row in metrics.items():
                    cycle = row["cycles"]
                    if (not cycle["tested"] or not cycle["replay"] or not cycle["replay"]["pass"]
                            or not row.get("recovery_ticks")):
                        raise ValueError(f"Missing verified loop or leg recovery for {key}")
    if args.reaction_checks and failed_pairs:
        raise ValueError("Reaction comparison failed for " + ", ".join(failed_pairs))

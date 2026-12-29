# SPDX-License-Identifier: Apache-2.0
"""Join a verified 60 Hz ensemble to its native film without exposing paths or pose palettes."""

import math
import re


_NAMES = "Hips Spine Spine1 Spine2 Neck Head Jaw LeftEye RightEye".split()
for _side in ("Left", "Right"):
    _NAMES.extend(_side + bone for bone in ("Shoulder", "Arm", "ForeArm", "Hand"))
    _NAMES.extend(f"{_side}Hand{digit}{n}" for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky")
                  for n in (1, 2, 3))
_NAMES.extend(side + bone for side in ("Left", "Right") for bone in ("UpLeg", "Leg", "Foot", "ToeBase"))
_PARENTS = [-1, 0, 1, 2, 3, 4, 5, 5, 5,
            3, 9, 10, 11, 12, 13, 14, 12, 16, 17, 12, 19, 20, 12, 22, 23, 12, 25, 26,
            3, 28, 29, 30, 31, 32, 33, 31, 35, 36, 31, 38, 39, 31, 41, 42, 31, 44, 45,
            0, 47, 48, 49, 0, 51, 52, 53]


def _require(ok, what):
    if not ok:
        raise ValueError(what)


def _uint(x):
    return type(x) is int and x >= 0


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _vec(v, n):
    return isinstance(v, list) and len(v) == n and all(map(_number, v))


def _quat(v):
    return _vec(v, 4) and abs(sum(x*x for x in v) - 1) < 1.e-4


def _sha(v):
    return isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) is not None


def _phone_digest(h):
    # GpuAgent is 64 bytes, little endian. Group clears owner flags and
    # preserves opaque alpha, so the native Phone is white with AGENT_PLAYER.
    import hashlib
    import struct
    return hashlib.sha256(struct.pack("<3fI4fII5fI", *h["pos_m"], h["model"], *h["rot_xyzw"],
                                      0xffffffff, 1 << 16, 0., 0., 0., h["scale"], 0., 0)).hexdigest()


def _check_phone_pose(actor, h, camera, where):
    """Reconstruct the final pose axes, not a requested gaze or wrist target."""
    def add(a, b, s=1.):
        return [x+s*y for x, y in zip(a, b)]

    def cross(a, b):
        return [a[i-2]*b[i-1] - a[i-1]*b[i-2] for i in range(3)]

    def unit(a):
        d = math.hypot(*a)
        _require(d > 1e-7 and math.isfinite(d), "invalid phone direction " + where)
        return [x/d for x in a]

    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))

    def rotate(q, v):
        _require(_quat(q), "bad phone or eye quaternion " + where)
        t = cross(q[:3], v)
        return add(add(v, t, 2*q[3]), cross(q[:3], t), 2.)

    def gaze(i):
        ray = [0., 0., 1.]
        while i >= 0:
            ray = rotate(actor["local_xyzw"][i], ray)
            i = _PARENTS[i]
        return rotate(actor["rotation"], ray)

    xyz, root = actor["xyz"], actor["position_scale"]
    _require(len(xyz) == len(actor["local_xyzw"]) == 55 and _vec(root, 4) and root[3] > 0
             and all(_vec(xyz[i], 3) for i in (7, 8, 12, 31, 35, 38, 44))
             and all(_vec(h[k], 3) for k in ("pos_m", "screen_m", "screen_normal", "eyes_m", "optical_axis"))
             and _quat(h["rot_xyzw"]) and _number(h["scale"]) and h["scale"] == 1.
             and type(h["wrists_m"]) is list and len(h["wrists_m"]) == 2
             and all(_vec(p, 3) and math.dist(p, xyz[i]) <= 5e-5
                     for p, i in zip(h["wrists_m"], (12, 31))), "invalid handset pose " + where)
    normal = rotate(h["rot_xyzw"], [0., 0., 1.])
    screen = add(h["pos_m"], normal, .00432)
    eyes = add(xyz[7], add(xyz[8], xyz[7], -1.), .5)
    optical = unit(add(gaze(7), gaze(8)))
    focus = unit(add(screen, eyes, -1.))
    for key, expected in (("eyes_m", eyes), ("optical_axis", optical),
                          ("screen_normal", normal), ("screen_m", screen)):
        _require(math.dist(h[key], expected) <= 5e-5, "inconsistent " + key + " " + where)
    for key, expected in (("distance_m", math.dist(eyes, screen)), ("aim_cos", dot(optical, focus)),
                          ("facing_cos", -dot(normal, focus)),
                          ("camera_cos", dot(normal, unit(add(camera, screen, -1.))))):
        _require(_number(h[key]) and abs(h[key]-expected) <= 5e-5
                 and (key == "distance_m" or -1. <= h[key] <= 1.), "inconsistent " + key + " " + where)
    # Derive the live right grip from wrist, middle, index and little finger
    # bases. Allow either native socket at the f32 edge-grip boundary.
    wrist, s = xyz[31], root[3]
    f = unit(add(xyz[38], wrist, -1.))
    n = unit(cross(unit(add(xyz[35], xyz[44], -1.)), f))
    edge = unit(cross(f, n))
    up = rotate(h["rot_xyzw"], [0., 1., 0.])
    def seated(axis, along, rise):
        y = axis if axis[1] >= -.35 else [-x for x in axis]
        centre = add(add(add(wrist, f, along*s), n, .021*s+.0039), y, rise*s)
        return math.dist(up, y) <= .001 and math.dist(h["pos_m"], centre) <= .00015
    margin = max(abs(n[1])-.35, .75-abs(edge[1]), abs(f[1])-.25)
    _require(math.dist(n, normal) <= .001 and (
        (margin >= -.0001 and seated(f, .076, 0.)) or (margin <= .0001 and seated(edge, .060, .024))),
        "phone off the right socket " + where)
    _require(_sha(h["gpu_agent_sha256"]) and _phone_digest(h) == h["gpu_agent_sha256"],
             "invalid phone upload digest " + where)


def _reader_only(row, where):
    # Group rows store the active layers directly. A solo receipt stores
    # scripted_prop under motion. Neither belongs on this fitted reader.
    busy = ("upper", "observed", "scripted_prop", "scripted_reaction", "partner", "partner_attention")
    motion = row.get("motion", {})
    _require(type(motion) is dict and not any(k in row or k in motion for k in busy),
             "conflicting reader input " + where)


def require_read_exposures(routes, ticks):
    """One actual camera sample per reader during the inclusive full-weight hold.

    Callers can also preflight a shot plan. Only compare returns evidence,
    after matching pose, instance identity and draw counts on the saved film.
    These ticks show submission, not visibility or successful fixation.
    """
    evidence = {}
    for i, route in enumerate(routes):
        span = route.get("read_screen")
        if span is None:
            continue
        _require(type(span) is list and len(span) == 4 and all(map(_uint, span)),
                 f"invalid read interval for slot {i}")
        first, full, back, level = span
        _require(full-first >= 15 and back > full and level-back >= 15 and level <= 900,
                 f"invalid read interval for slot {i}")
        hits = [t for t in ticks if _uint(t) and full <= t <= back]
        _require(hits, f"no film sample during full read for slot {i}, ticks {full} through {back}")
        evidence[route["id"]] = hits
    return evidence


def audit_handsets(spec, data):
    """Verify every CPU tick and return a join for actual camera exposures."""
    import json

    def same(x, y):
        return json.dumps(x, sort_keys=True, allow_nan=False) == json.dumps(y, sort_keys=True, allow_nan=False)

    group, frames = spec["studio_group"], data["frames"]
    routes = group["routes"]
    n = len(routes)
    readers = [i for i, r in enumerate(routes) if r.get("read_screen") is not None]
    # The native group appends the props in route order after every fitted body.
    phone_slots = {owner: n+j for j, owner in enumerate(readers)}
    incoming = {}
    fields = ("handset", "read_mix", "read_screen", "posture")
    props = ("prop_drawn", "prop_draws", "prop_counts")
    phone_model = mesh = None
    if readers:
        _require(group.get("biomechanics") is True and data["hz"] == 60 and _uint(data["hz"])
                 and len(frames) == spec["shots"][-1]["tick"]+1
                 and data["names"] == _NAMES and data["parents"][0] in (-1, None)
                 and data["parents"][1:] == _PARENTS[1:] and len(data["models"]) == n
                 and len(set(data["models"])) == len({r["id"] for r in routes}) == n,
                 "incomplete handset cast, clock or skeleton")
        for i, route in enumerate(routes):
            if i in phone_slots:
                span = route["read_screen"]
                _require(type(span) is list and len(span) == 4 and all(map(_uint, span)),
                         "invalid handset request")
                first, full, back, level = span
                _require(full-first >= 15 and back > full and 15 <= level-back and level < len(frames)
                         and not route.get("stride_only") and all(route.get(k) is None
                         for k in ("cue", "upper", "listen", "observed", "loop_ticks", "prop_story", "scripted_prop")),
                         f"conflicting or invalid handset request for slot {i}")
            # A listener may watch a reader. This drives the listener alone.
            listen = route.get("listen")
            if listen is not None:
                _require(type(listen) is list and len(listen) == 3 and all(map(_uint, listen))
                         and listen[0] < n and listen[0] != i and listen[1] < listen[2] <= 900,
                         "invalid partner listener")
                if listen[0] in phone_slots:
                    incoming[i] = listen
            for kind, key in (("cue", "target"), ("observed", "partner")):
                other = route.get(kind)
                # Only the viewer owns this gaze. Another person's phone does
                # not consume the viewer's eyes or hand.
                _require(other is None or (type(other) is dict and (
                        other.get(key) is None or _uint(other[key]) and other[key] < n and other[key] != i)),
                         "invalid reaction or recorded target")
        shot = spec["shots"][0]
        h, a, d = math.radians(group["elevation"]), math.radians(shot["side_deg"]), shot["distance_m"]
        _require(_vec(group["focus"], 3) and _number(d) and d > 0, "missing handset camera")
        camera = [x+d*r for x, r in zip(group["focus"], (math.sin(a)*math.cos(h),
                                                           math.sin(h), math.cos(a)*math.cos(h)))]
    try:
        for tick, frame in enumerate(frames):
            people = frame["people"]
            _require(len(people) == n and not any(k in frame for k in props), "bad prop cast")
            for i, actor in enumerate(people):
                if i in incoming:
                    peer, start, end = incoming[i]
                    if start <= tick <= end:
                        expected = min(1., (tick-start)/24., (end-tick)/24.)
                        value = actor.get("partner_attention")
                        _require(actor.get("partner") == routes[peer]["id"]
                                 and _number(value) and 0. <= value <= 1.
                                 and (value == 0.) == (expected == 0.) and abs(value-expected) < 1e-6,
                                 f"wrong attention to phone reader at {tick}, slot {i}")
                    else:
                        _require("partner" not in actor and "partner_attention" not in actor,
                                 f"unscheduled attention to phone reader at {tick}, slot {i}")
                if i not in phone_slots:
                    _require("handset" not in actor and actor.get("read_screen") is None
                             and actor.get("read_mix") is None, f"unexpected phone at {tick}, slot {i}")
                    continue
                where = f"at {tick}, slot {i}"
                route = routes[i]
                span = route["read_screen"]
                first, full, back, level = span
                _reader_only(actor, where)
                h = actor["handset"]
                u = min(1., max(0., min((tick-first)/(full-first), (level-tick)/(level-back))))
                _require(_uint(frame["tick"]) and frame["tick"] == tick and actor["id"] == route["id"]
                         and _uint(actor["key"]) and actor["key"] == route["performance"]["citizen_key"]
                         and _uint(actor["model"]) and actor["model"] == data["models"][i]
                         and same(actor["read_screen"], span)
                         and _number(actor["read_mix"]) and 0 <= actor["read_mix"] <= 1
                         and (not full <= tick <= back or actor["read_mix"] == 1.)
                         and abs(actor["read_mix"]-u*u*(3-2*u)) <= 1e-6, "bad phone clock " + where)
                _require(type(h) is dict and h["hand"] == "right" and _uint(h["owner_index"])
                         and h["owner_index"] == i and _uint(h["agent_index"]) and h["agent_index"] == phone_slots[i]
                         and _uint(h["model"]) and h["model"] < 0xffffffff and h["model"] not in data["models"]
                         and phone_model in (None, h["model"]), "bad handset identity " + where)
                phone_model = h["model"]
                _check_phone_pose(actor, h, camera, where)
    except (KeyError, TypeError, IndexError, OverflowError, AttributeError) as exc:
        raise ValueError("Incomplete CPU phone receipt") from exc

    def exposure(tick, record):
        nonlocal mesh
        _require(_uint(tick) and tick < len(frames) and _uint(record["tick"]) and record["tick"] == tick
                 and len(record["agents"]) == n, "invalid film phone clock or cast")
        for cpu, saved in zip(frames[tick]["people"], record["agents"]):
            for key in fields:
                _require((key in cpu) == (key in saved) and (key not in cpu or same(cpu[key], saved[key])),
                         f"unmatched filmed {key} at {tick}")
        if not readers:
            _require(not any(k in record for k in props), "unexpected prop evidence")
            return
        count = len(readers)
        _require(same(record.get("prop_drawn"), list(phone_slots.values()))
                 and type(record.get("prop_draws")) is list and len(record["prop_draws"]) == count,
                 f"wrong camera handset list at {tick}")
        # Scatter order can change with camera sorting. Join by the actual
        # instance index, never by model alone (all phones share one GLB).
        submitted = {}
        for draw in record["prop_draws"]:
            index = draw["agent_index"]
            _require(_uint(index) and n <= index < n+count and index not in submitted,
                     f"duplicate or invalid phone instance at {tick}")
            submitted[index] = draw
        people = frames[tick]["people"]
        for listener in incoming:
            live = people[listener]
            saved = record["agents"][listener]
            _require(all(same(live.get(k), saved.get(k)) and (k in live) == (k in saved)
                         for k in ("id", "key", "model", "partner", "partner_attention")),
                     f"wrong filmed listener at {tick}, slot {listener}")
        for owner, index in phone_slots.items():
            cpu, agent = people[owner], record["agents"][owner]
            _reader_only(agent, f"in film at {tick}, slot {owner}")
            h, draw = cpu["handset"], submitted[index]
            _require(all(same(agent[k], cpu[k]) for k in ("id", "key", "model"))
                     and all(same(draw[k], h[k]) for k in ("agent_index", "owner_index", "model", "pos_m",
                                                          "rot_xyzw", "scale", "gpu_agent_sha256"))
                     and _uint(draw["lod"]) and draw["lod"] < 4 and _uint(draw["mesh"])
                     and draw["mesh"] < 0xffffffff and draw["opaque_indices"] > 0
                     and all(_uint(draw[k]) and draw[k] % 3 == 0 and draw[k] <= 0xffffffff
                             for k in ("opaque_indices", "glass_indices")),
                     f"incorrect camera handset at {tick}, slot {owner}")
            current = (draw["mesh"], draw["opaque_indices"], draw["glass_indices"])
            _require(mesh in (None, current) and all(draw["mesh"] != m["mesh_id"]
                     for person in people for m in person["soles"].values()
                     if type(m) is dict and "mesh_id" in m), f"wrong handset geometry at {tick}")
            mesh = current
        _require(same(record.get("prop_counts"), dict(uploaded_agents=n+count, uploaded_heroes=n,
                 submitted_props=count, opaque_instances=count, glass_instances=count if mesh[2] else 0)),
                 f"wrong handset counts at {tick}")

    def check(tick, record):
        try:
            exposure(tick, record)
        except (KeyError, TypeError, IndexError, OverflowError, AttributeError) as exc:
            raise ValueError(f"Incomplete filmed phone receipt at {tick}") from exc
    return check


def check_clock(ticks, group):
    """The full-rate study is exactly nine seconds including both endpoints."""
    count = len(group["routes"])
    _require(count in (2, 5) and 2 <= len(ticks) <= 541
             and all(_uint(t) and t <= 900 for t in ticks), "invalid cast or film clock")
    if group.get("player_route") is not None:
        slot = group.get("player_slot")
        _require(group["player_route"] in ("left", "right") and _uint(slot) and slot < count
                 and ticks[-1] == 540, "incomplete Player turn")
    step = ticks[1]
    if step == 1:
        _require(count == 2 and ticks == list(range(541)), "expected an entire 60 fps pair route")
    else:
        _require(step in (2, 3) and ticks == [*range(0, ticks[-1], step), ticks[-1]],
                 "inconsistent 20 or 30 fps clock")


def _film(record, shot, tick, slots):
    _require(_uint(shot["tick"]) and _uint(record["tick"]) and shot["tick"] == record["tick"] == tick
             and shot["name"] == f"g{tick:04}", "wrong film tick")
    _require(record["drawn"] == list(slots) and all(map(_uint, record["drawn"]))
             and len(record["draws"]) == len(record["agents"]) == len(slots)
             and _number(record["exposure"]) and record["exposure"] > 0, "incomplete film")
    # Upload order is camera dependent. Never zip the unsorted draws with people.
    draws = {}
    for draw in record["draws"]:
        i = draw["agent_index"]
        _require(_uint(i) and i in slots and i not in draws, "bad draw identity")
        draws[i] = draw
    return draws


def _actor(a, expected, player, time_s):
    _require(_uint(a["key"]) and _uint(a["model"]) and _sha(a["bind_sha256"])
             and (a["id"], a["key"], a["model"], a["bind_sha256"]) == expected, "wrong fitted actor")
    if player:
        _require(a["player"]["controller"] == "hero_locomotion", "missing Player")
    else:
        tel = a["telemetry"]
        _require("player" not in a and _number(tel["time_s"]) and _number(tel["dt_s"])
                 and abs(tel["time_s"] - time_s) < 1.e-6 and abs(tel["dt_s"] - 1/60) < 1.e-7,
                 "wrong Resident clock")
    _require(_sha(a["bone_sha256"]) and _number(a["speed"]) and a["speed"] >= 0
             and _vec(a["origin"], 3) and _number(a["heading"]) and _number(a["phase"]) and _quat(a["rotation"])
             and _vec(a["position_scale"], 4) and a["position_scale"][3] > 0, "invalid pose transform")
    _require(len(a["uv"]) == len(a["xyz"]) == len(a["local_xyzw"]) == len(a["stretch"]) == len(_NAMES)
             and a["stretch"][0] is None and all(map(_number, a["stretch"][1:]))
             and all(_vec(p, 2) and 0 < p[0] < 1 and 0 < p[1] < 1 for p in a["uv"])
             and all(_vec(p, 3) for p in a["xyz"]) and all(map(_quat, a["local_xyzw"])),
             "incomplete or invalid projected skeleton")


def _match(a, agent, draw, slot, meshes):
    _require(all(agent[k] == a[k] for k in ("id", "key", "model", "bind_sha256", "origin",
                                            "heading", "speed", "phase", "walk_transfer"))
             and _uint(agent["key"]) and _uint(agent["model"]) and _number(agent["speed"])
             and _number(agent["heading"]) and _number(agent["phase"]) and _vec(agent["origin"], 3)
             and agent.get("player") == a.get("player") and agent.get("telemetry") == a.get("telemetry"),
             "film metadata differs from the native pose")
    encoded = draw["encoded"]
    _require(_uint(draw["model"]) and draw["model"] == a["model"]
             and _uint(draw["joints"]) and draw["joints"] == len(_NAMES)
             and draw["complete_pose"] is True and draw["pose_status"] == "complete"
             and draw["body_in_frustum"] is True and draw["head_in_frustum"] is True
             and draw["pose_upload"]["bone_sha256"] == a["bone_sha256"]
             and all(_vec(draw[k], 4) and draw[k] == a[k] for k in ("position_scale", "rotation"))
             and encoded["morph_skin"] is True and _uint(encoded["skin_cloth_indices"])
             and encoded["skin_cloth_indices"] > 0, "unmatched fitted draw")
    lod = draw["lod"]
    _require(_uint(lod) and lod in (0, 1), "unsupported draw LOD")
    sole, span = a["soles"][f"lod{lod}"], draw["mesh_slice"]
    _require(len(span) == 4 and all(map(_uint, span)) and span[3] == slot
             and _uint(sole["base_vertex"]) and span[0] == sole["base_vertex"]
             and _uint(sole["vertex_count"]) and 0 < sole["vertex_count"] <= span[1]
             and _uint(sole["mesh_id"]) and _uint(sole["vertices_checked"]) and sole["vertices_checked"] > 0
             and draw["reduced_live_mesh"] is sole["reduced_live_mesh"] is bool(lod)
             and _sha(sole["vertex_set_sha256"]) and _sha(sole["posed_sha256"]), "unmeasured draw LOD")
    mesh = (sole["mesh_id"], span[:2], sole["vertex_count"], sole["vertex_set_sha256"])
    _require(meshes.setdefault((slot, lod), mesh) == mesh, "changed draw mesh")
    # The full ground and drift audits run in measure/compare. Require witnesses
    # from this actual LOD, never substitute the other mesh for missing support.
    low, patches = sole["low_m"], sole["touching"]
    _require(_vec(low, 2) and abs(min(low)) < .0001 and len(patches) == 2 and any(patches),
             "missing measured support")
    for height, patch in zip(low, patches):
        _require(isinstance(patch, list) and bool(patch) == (height <= 1.e-5)
                 and all(_uint(i) and i < sole["vertex_count"] and _vec(x, 3)
                         and -.0001 < x[1] <= 1.e-5 for i, x in patch)
                 and (not patch or abs(min(x[1] for _, x in patch) - height) <= 1.e-5),
                 "invalid measured support")


def make(spec, data, shots):
    """Return image-aligned joint UVs in cast order. Ticks retain the CPU clock."""
    where = "header"
    try:
        group = spec["studio_group"]
        routes, models = group["routes"], data["models"]
        frames, plan = data["frames"], spec["shots"]
        player, preroll = group.get("player_slot"), group.get("preroll", 95)
        count = len(routes)
        ticks = [shot["tick"] for shot in plan]
        check_clock(ticks, group)
        slots = range(count)
        _require(spec["studio_poses_only"] is True and _uint(data["hz"]) and data["hz"] == 60
                 and _uint(preroll) and len(plan) == len(shots) >= 2
                 and len(frames) == ticks[-1]+1, "incomplete native rehearsal or film")
        _require(count == len(models) == len(set(models)) and all(map(_uint, models))
                 and (player is None or (_uint(player) and player in slots)), "invalid cast")
        parents = data["parents"][:]
        if parents[0] is None:
            parents[0] = -1
        _require(data["names"] == _NAMES and parents == _PARENTS and all(type(p) is int for p in parents),
                 "wrong native skeleton")
        cast = [(route["id"], route["performance"]["citizen_key"], models[i],
                 frames[0]["people"][i]["bind_sha256"]) for i, route in enumerate(routes)]
        _require(all(isinstance(name, str) and re.fullmatch("[A-Za-z0-9_-]+", name) and _uint(key)
                     for name, key, _, _ in cast)
                 and len({p[0] for p in cast}) == len({p[1] for p in cast}) == count, "invalid identities")
        check_props = audit_handsets(spec, data)
        result, meshes = [], {}
        for tick, frame in enumerate(frames):
            where = f"tick {tick}"
            _require(_uint(frame["tick"]) and frame["tick"] == tick and len(frame["people"]) == count,
                     "missing CPU frame or actor")
            # Check every pose. Join only an actual exposure, including
            # an off-cadence final endpoint on a short recorded tape.
            index = len(result)
            pictured = tick == ticks[index]
            if pictured:
                record = shots[index]
                check_props(tick, record)
                draws = _film(record, plan[index], tick, slots)
                people = []
            for i, a in enumerate(frame["people"]):
                where = f"tick {tick}, slot {i}"
                _actor(a, cast[i], i == player, (tick + preroll) / 60)
                if pictured:
                    _match(a, record["agents"][i], draws[i], i, meshes)
                    people.append(dict(id=a["id"], speed=a["speed"], uv=[xy[:] for xy in a["uv"]]))
            if pictured:
                result.append(dict(tick=tick, people=people))
        _require(len(result) == len(plan), "missing recorded exposure")
        require_read_exposures(routes, [row["tick"] for row in result])
        return dict(names=_NAMES[:], parents=parents, frames=result)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Invalid group trace at {where}: {exc}") from exc

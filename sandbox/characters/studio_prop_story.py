# SPDX-License-Identifier: Apache-2.0
"""Validate an isolated NPC prop rehearsal and its native object emission."""
import hashlib
import math
import struct

LABELS = {"None": "Matched prop control", "CartPush": "Push cart",
          "FilmPhone": "Film with phone", "CoffeeSip": "Carry coffee"}
KINDS = tuple(LABELS)
# The rich palette selects roles by identity. A drink role still has a
# chest-level cup grip. No verification here establishes a sip or a grip force.
_MODES = {"None": "control", "CartPush": "rolling_cart",
          "FilmPhone": "paired_filming", "CoffeeSip": "carry_only"}
_ITEMS = {"CartPush": ("ShoppingCart", 1, ("trolley-idle",)),
          "FilmPhone": ("Phone", 3, ("photo",)),
          "CoffeeSip": ("CoffeeCup", 1, ("drink-idle", "drink-sip"))}


def window(value):
    if value is None:
        return None
    if type(value) is not dict or set(value) != {"kind", "begin", "end"}:
        raise ValueError("A prop rehearsal needs kind, begin and end")
    kind, a, b = value["kind"], value["begin"], value["end"]
    if kind not in KINDS or type(a) is not int or type(b) is not int or not 0 <= a < b <= 900:
        raise ValueError("Choose a supported prop and increasing whole ticks from 0 to 900")
    return dict(kind=kind, begin=a, end=b)


def selection(q, motion, activities):
    if any(k in q for k in ("studio_group", "routes", "people", "read_screen", "read_mix",
                             "posture", "handset", "listen", "observed", "cue", "free_arm_deg",
                             "walk_style", "loop_ticks", "stride_only", "player_slot", "player_route",
                             "prop_drawn", "prop_draws", "prop_counts")):
        raise ValueError("Group settings cannot be applied to a solo take")
    cue = window(q.get("prop_story"))
    if cue is None:
        return None
    if activities is not True:
        raise ValueError("Start the studio with --activities for prop rehearsals")
    walk = (motion.get("name"), motion.get("speed")) == ("Walk", 1.30)
    wait = (motion.get("name"), motion.get("speed")) == ("Wait", 0.)
    kind = cue["kind"]
    if (motion.get("family") != "NPC" or motion.get("clip") is not None
            or not ((walk and kind in ("None", "CartPush"))
                    or (wait and kind in ("None", "CoffeeSip", "FilmPhone")))):
        raise ValueError("Choose NPC Walk for the cart or NPC Wait for the phone or coffee")
    if (q.get("terrain") != "Flat" or any(k in q for k in ("route", "pace", "player_pace"))
            or any(q.get(k) is not None for k in (
                "story", "reaction", "upper", "upper_key", "partner", "speech", "speech_path",
                "cycle_start", "cycle_ticks", "reference_pose", "level", "clip", "pause"))
            or any(q.get(k) is not None and q[k] is not False for k in (
                "floor", "tracked", "align_cycle", "check_loop", "cycle", "source_contact",
                "source_wave", "source_balance", "source_brake", "source_release", "blocked"))
            or any(not _vector(q.get(k), 2) or q[k] != [0, 0] for k in ("hips", "knees", "elbows"))):
        raise ValueError("Choose Flat green screen with no other actions, routes, markers or edits")
    return cue


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _vector(v, n):
    return type(v) is list and len(v) == n and all(_number(x) for x in v)


def _near(a, b):
    return _number(a) and _number(b) and abs(a-b) < 2e-6


def _emission(p, raw, kind, speed):
    held, slot, roles = _ITEMS[kind]
    motion = raw["motion"]
    clock = motion["performance"]
    if (p["held_prop"] != held or p["role"] not in roles
            or type(p["clip"]) is not int or p["clip"] != slot or clock["clip"] != slot
            or not _near(p["clip_phase"], clock["clip_phase"]) or not 0 <= p["clip_phase"] < 1):
        return False
    # A fully weighted walk can leave the standing source out of
    # the regular proof. The prop layer still samples that registered slot.
    if "first" in motion:
        base = motion["first"]
        if (base["slot"] != slot or base["loop"] != p["role"]
                or not _near(base["phase"], p["clip_phase"])):
            return False
    item = p["item"]
    if (type(item) is not dict or set(item) != {"model", "pos_m", "rot_xyzw", "scale",
                                               "attachment", "gpu_agent_sha256"}
            or type(item["model"]) is not int or not 0 <= item["model"] < 0xffffffff
            or item["model"] == raw["model"] or not _near(item["scale"], 1.)
            or not _vector(item["pos_m"], 3) or not _vector(item["rot_xyzw"], 4)
            or not _near(math.hypot(*item["rot_xyzw"]), 1.)):
        return False
    wrists = p["wrists_m"]
    if type(wrists) is not list or len(wrists) != 2 or len(raw["joints"]) != 55:
        return False
    for wrist, idx, name in zip(wrists, (12, 31), ("LeftHand", "RightHand")):
        hand = raw["joints"][idx]
        if (not _vector(wrist, 3) or hand["name"] != name or not _vector(hand["xyz"], 3)
                or math.dist(wrist, hand["xyz"]) > .002):
            return False
    # A floor cart travels at the controller speed. The phone and cup
    # publish a stationary rigid item from the final hand sockets.
    scale = raw["scale"]
    if not _number(scale) or scale <= 0:
        return False
    if kind == "CartPush":
        if (item["attachment"] != "floor" or math.dist(item["pos_m"], [0., 0., .44*scale]) > .001
                or abs(item["rot_xyzw"][3]) < .99999):
            return False
    else:
        left = kind == "FilmPhone" and wrists[0][1] > wrists[1][1] + .10*scale
        if (item["attachment"] != "live_hands"
                or math.dist(item["pos_m"], wrists[0 if left else 1]) > .20*scale):
            return False
    # Exact 64-byte eo_agents::GpuAgent ordinary emission, little-endian.
    # The actor has full alpha and no bore flag in this isolated rehearsal.
    packed = struct.pack("<3fI4fII5fI", *item["pos_m"], item["model"], *item["rot_xyzw"],
                         0xffffffff, 1 << 16, 0., 0., speed, item["scale"], 0., 0)
    return item["gpu_agent_sha256"] == hashlib.sha256(packed).hexdigest()


def proof(cue, tick, raw, speed, performance=None):
    """Return only verified, path-free values from the current native frame."""
    cue = window(cue)
    error = f"Missing or inconsistent native prop rehearsal at tick {tick}"
    try:
        motion = raw.get("motion") or {}
        if cue is None:
            if "scripted_prop" in motion:
                raise ValueError(error)
            return None
        p = motion["scripted_prop"]
        requested = cue["kind"]
        begin, end = cue["begin"], cue["end"]
        kind = requested if begin <= tick <= end else "None"
        active = kind != "None"
        fields = {"requested_kind", "kind", "begin", "end", "active", "phase",
                  "held_prop", "reaction", "mode", "item"}
        if active:
            fields.update(("role", "clip", "clip_phase", "wrists_m"))
        if (type(p) is not dict or set(p) != fields or p["requested_kind"] != requested
                or p["kind"] != kind or p["mode"] != _MODES[requested] or p["active"] is not active
                or any(type(p[k]) is not int or p[k] != cue[k] for k in ("begin", "end"))
                or not _near(p["phase"], (tick-begin)/(end-begin) if active else 0.)
                or p["reaction"] != ("PauseInspectOrFilm" if kind == "FilmPhone" else "None")
                or any(k in motion for k in ("scripted_story", "scripted_reaction", "upper", "level"))
                or (not active and (p["held_prop"] != "None" or p["item"] is not None))):
            raise ValueError(error)
        clock = motion["performance"]
        if (type(tick) is not int or type(raw["tick"]) is not int or raw["tick"] != tick
                or not 0 <= tick <= 900 or raw["live_motion"] is not True
                or not _near(raw["heading_deg"], 0.) or not _near(raw["speed_m_s"], speed)
                or raw.get("studio_floor", False) is not False or raw.get("surface_markers") is not None
                or raw.get("replayed_palette", False) is not False
                or motion["controller"] != "player_body_loco"
                or type(clock["start_tick"]) is not int or not 0 <= clock["start_tick"] <= 600
                or type(clock["sample_tick"]) is not int or clock["sample_tick"] != 60+clock["start_tick"]+tick
                or clock.get("partner_eye_world_m") is not None or clock.get("listening_engagement") is not None):
            raise ValueError(error)
        if performance is not None and (
                clock["start_tick"] != performance.get("start_tick", 0)
                or clock["citizen_key"] != str(performance["citizen_key"])
                or not _near(clock["initial_stride_phase"], performance["stride_phase"])):
            raise ValueError(error)
        walk = speed != 0.
        if walk:
            if (requested not in ("None", "CartPush") or not .78 <= speed <= 1.54
                    or not _number(motion["walk_weight"]) or not 0. < motion["walk_weight"] <= 1.
                    or motion["second"]["slot"] != 0):
                raise ValueError(error)
        elif requested == "CartPush" or not _near(motion["walk_weight"], 0.) or not motion["first"] or motion.get("second"):
            raise ValueError(error)
        if active and not _emission(p, raw, kind, speed):
            raise ValueError(error)
        return p.copy()
    except (KeyError, IndexError, AttributeError, ArithmeticError, TypeError, struct.error):
        raise ValueError(error) from None

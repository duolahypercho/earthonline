# SPDX-License-Identifier: Apache-2.0
"""Direct an existing idle NPC action and verify the submitted native cue."""
import math

# These are names in NpcActionCue. The three props that the actor feed
# handles separately need their own objects and do not select choreography.
KINDS = ("None", "WallLean", "SmokePuff", "UnhousedSit", "BuskerPlay", "AudienceClap",
         "ShoveRecoil", "PushBack", "BrawlGuard", "BrawlWindup", "BrawlStrike",
         "HandsUpSurrender", "CrouchCover", "CarDoorStruggle", "CurbTumble",
         "Dial911", "BrandishThreat", "PanicCower")
_VARIANTS = dict(WallLean="WallLeanRelaxed", SmokePuff="SmokePuffIdle",
                 UnhousedSit="UnhousedSitRest", BrandishThreat="BrawlGuard",
                 CrouchCover="CrouchTakeCover", PanicCower="CrouchTakeCover",
                 Dial911="Dial911Covert")
_CYCLIC = {"WallLean", "UnhousedSit", "BuskerPlay", "AudienceClap", "BrawlGuard",
           "BrandishThreat", "CarDoorStruggle", "Dial911"}


def window(value):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"kind", "begin", "end"}:
        raise ValueError("A solo NPC action needs kind, begin and end")
    kind, begin, end = value["kind"], value["begin"], value["end"]
    if (kind not in KINDS or type(begin) is not int or type(end) is not int
            or not 0 <= begin < end <= 900):
        raise ValueError("Choose an NPC body action and an increasing pair of ticks from 0 to 900")
    return dict(kind=kind, begin=begin, end=end)


def selection(q, motion):
    event = window(q.get("story"))
    if event is None:
        return None
    if ((motion["family"], motion["name"], motion["speed"]) != ("NPC", "Wait", 0.)
            or motion.get("clip") is not None or q.get("terrain") != "Flat"
            or any(q.get(k) is not None for k in ("upper", "reaction", "partner",
                "route", "pace", "player_pace", "cycle_start", "cycle_ticks"))
            or any(q.get(k) for k in ("align_cycle", "check_loop", "cycle",
                   "source_contact", "source_wave", "source_balance", "source_brake", "source_release"))
            or any(q.get(k) != [0, 0] for k in ("hips", "knees", "elbows"))):
        raise ValueError("For a story action use an unedited NPC Wait on Flat with no other layers")
    return event


def _value(x, lo=0., hi=1.):
    return type(x) in (int, float) and lo <= x <= hi


def _close(x, v):
    return type(x) in (int, float) and math.isclose(x, v, abs_tol=2e-6, rel_tol=1e-6)


def _parameters(p, kind, phase, sample):
    variant = _VARIANTS.get(kind, kind)
    if p["variant"] != variant:
        return False
    values = p["parameters"]
    if kind == "None":
        return values is None
    if not isinstance(values, dict):
        return False
    if kind == "HandsUpSurrender":
        tremble = p["fear_terror"] if p["fear_terror"] > .01 else .65
        return set(values) == {"tremble"} and _close(values["tremble"], tremble)
    if kind == "ShoveRecoil":
        if (set(values) != {"phase", "dir_local_xz", "intensity"}
                or not _close(values["phase"], phase) or not _value(values["intensity"])):
            return False
        direction = values["dir_local_xz"]
        return (isinstance(direction, list) and len(direction) == 2
                and all(_value(x, -1., 1.) for x in direction)
                and _close(values["intensity"], .75) and _close(direction[0], 0.)
                and _close(direction[1], -1.))
    if set(values) != {"phase"}:
        return False
    if kind in _CYCLIC:
        # The resolver uses the existing continuous clock on these poses.
        return _close(values["phase"], sample / 60.)
    smoke = p["smoke_phase"]
    expected = smoke % 1. if kind == "SmokePuff" and smoke > 0. else phase
    return _close(values["phase"], expected)


def proof(event, tick, raw):
    event = window(event)
    result = (raw.get("motion") or {}).get("scripted_story")
    if event is None:
        if result is not None:
            raise ValueError(f"Unexpected NPC story at tick {tick}")
        return None
    error = f"Missing or inconsistent native NPC action at tick {tick}"
    if (type(tick) is not int or type(raw.get("tick")) is not int or raw["tick"] != tick
            or not isinstance(raw.get("motion"), dict)):
        raise ValueError(error)
    first, last = event["begin"], event["end"]
    kind = event["kind"] if first <= tick <= last else "None"
    phase = (tick-first)/(last-first) if kind != "None" else 0.
    clock = raw["motion"].get("performance") or {}
    start = clock.get("start_tick")
    sample = clock.get("sample_tick")
    direction = [0., -1.] if kind == "ShoveRecoil" else [0., 0.]
    if (type(start) is not int or start < 0 or type(sample) is not int or sample != start + tick + 60
            or not _close(raw.get("speed_m_s"), 0.) or not _close(raw.get("heading_deg"), 0.)
            or raw.get("live_motion") is not True or raw["motion"].get("controller") != "player_body_loco"
            or not _close(raw["motion"].get("walk_weight"), 0.)
            or not raw["motion"].get("first") or raw["motion"].get("second")):
        raise ValueError(error)
    fields = {"requested_kind", "kind", "begin", "end", "phase", "variant", "parameters",
              "smoke_phase", "action_dir_xz", "shove_pain", "fear_terror", "held_prop", "missing_phone"}
    if (not isinstance(result, dict) or set(result) != fields
            or any(type(result[k]) is not int or result[k] != event[k] for k in ("begin", "end"))
            or result["requested_kind"] != event["kind"] or result["kind"] != kind
            or not _close(result["phase"], phase) or result["held_prop"] != "None"
            or result["missing_phone"] is not (event["kind"] == "Dial911")
            or not all(_value(result[k]) for k in ("smoke_phase", "shove_pain", "fear_terror"))
            or not isinstance(result["action_dir_xz"], list) or len(result["action_dir_xz"]) != 2
            or not all(_value(x, -1., 1.) for x in result["action_dir_xz"])
            or result["action_dir_xz"] != direction
            or not _close(result["smoke_phase"], phase % 1. if kind == "SmokePuff" else 0.)
            or not _close(result["fear_terror"], .88 if kind == "PanicCower" else 0.)
            or not _close(result["shove_pain"], .75 if kind == "ShoveRecoil" else 0.)
            or not _parameters(result, kind, phase, sample)):
        raise ValueError(error)
    return result.copy()

# SPDX-License-Identifier: Apache-2.0
"""Bind the individual walking controls to the native controller's world-space evidence."""
import math


PACES = (.78, .98, 1.18, 1.30, 1.38, 1.54)
ROUTES = {"steady": "Steady", "restart": "Stop and restart", "right": "Turn right",
          "left": "Turn left", "arc_right": "Moving right", "arc_left": "Moving left"}


def settings(q, motion, last_tick):
    if "route" not in q and "pace" not in q:
        return None
    route = q.get("route")
    pace = q.get("pace")
    if not isinstance(route, str) or route not in ROUTES or type(pace) not in (int, float) or pace not in PACES:
        raise ValueError("Choose a supported controller route and walking pace")
    if (motion["family"] != "NPC" or motion["name"] != "Walk" or q["terrain"] != "Flat"
            or q.get("biomechanics") is not True
            or any(q.get(k) for k in ("align_cycle", "check_loop", "source_contact",
                                     "source_balance", "source_release", "source_brake"))
            or any(q.get(k) != [0, 0] for k in ("hips", "knees", "elbows"))):
        raise ValueError("Choose unedited NPC Walk with biomechanics on flat ground")
    if route != "steady" and max(last_tick, q.get("end", last_tick)) > 540:
        raise ValueError("Keep the stop and restart within ticks 0–540")
    return route, pace


def _near(value, target, tol=1e-5):
    return type(value) in (int, float) and abs(value - target) <= tol


def expected(route, pace, tick):
    """Independent receipt check, using elapsed ticks and integrated speed in ticks."""
    if route == "steady":
        return "walk", [0., 0., pace * tick / 60], 0., pace

    def ramp(age, length):
        u = max(0., min(1., age / length))
        return (3 - 2*u)*u*u, max(0, age-length) + length*u**3*(2-u)/2

    forward, distance = ramp(min(180, tick), 45)
    slowing, loss = ramp(min(180, tick)-120, 60)
    restarting, distance2 = ramp(tick-360, 45)
    moving = route.startswith("arc_")
    turn = route in ("left", "right")
    side = 1 if route.endswith("left") else -1
    x, z, heading = 0., (distance-loss)*pace/60., 0.
    if turn:
        heading = side * math.pi/2 * ramp(tick-240, 60)[0]
        x = side * pace * distance2 / 60.
    elif moving and tick > 450:
        theta = min(tick-450, 60) / 50.
        heading = side * theta
        after = max(0, tick-510)
        x = side * pace * (50*(1-math.cos(theta)) + after*math.sin(theta))/60.
        z += pace * (67.5 + 50*math.sin(theta) + after*math.cos(theta))/60.
    else:
        z += pace * distance2 / 60.
    if tick <= 45:
        segment = "start"
    elif tick <= 120:
        segment = "walk"
    elif tick <= 180:
        segment = "brake"
    elif tick <= 360:
        segment = "stop" if tick <= 240 or not turn else "pivot" if tick <= 300 else "settle"
    elif tick <= 405:
        segment = "restart"
    elif moving and tick > 450:
        segment = "curve" if tick <= 510 else "exit"
    else:
        segment = "resumed walk"
    return segment, [x, 0., z], heading, pace*(forward-slowing+restarting)


def verify(selected, shot, raw):
    """Do not certify a cached walk when the request, fitted pose and world disagree."""
    declared = (shot.get("take") or {}).get("level")
    proof = (raw.get("motion") or {}).get("level")
    if selected is None:
        if declared is not None or proof is not None:
            raise ValueError("Missing route")
        return
    route, pace = selected
    stage, xyz, heading, speed = expected(route, pace, shot["tick"])
    if (declared != route or raw.get("tick") != shot["tick"] or shot.get("speed") != pace
            or not isinstance(proof, dict) or proof.get("route") != route or proof.get("pace_m_s") != pace
            or raw["motion"].get("controller") != "player_body_loco"
            or not _near(raw.get("speed_m_s"), speed) or not _near(proof.get("speed_m_s"), speed)
            or not _near(raw.get("heading_deg"), math.degrees(heading))
            or not _near(proof.get("heading_rad"), heading) or proof.get("segment") != stage
            or len(proof["position_m"]) != 3
            or not all(_near(proof["position_m"][k], xyz[k]) for k in range(3))):
        raise ValueError("Mismatched native controller route")
    q = raw.get("instance_xyzw", raw.get("rot_xyzw"))
    if (len(q) != 4 or not _near(math.hypot(*q), 1., 2e-6)
            or not _near(math.remainder(2*math.atan2(q[1],q[3])-heading, math.tau), 0.)):
        raise ValueError("Wrong actor rotation")
    if route == "steady":
        preserved = [0., 0., 0.] if raw.get("studio_floor") else xyz
        if len(raw["track_origin_m"]) != 3 or not all(_near(u, v) for u, v in zip(raw["track_origin_m"], preserved)):
            raise ValueError("Wrong steady travel")
        return
    drawn = raw["level_origin_m"]
    if (raw.get("track_origin_m") != [0, 0, 0] or not _near(raw.get("camera_heading_deg"), 0)
            or len(drawn) != 3 or not all(_near(drawn[k], xyz[k]) for k in range(3))):
        raise ValueError("Wrong world position or bearing")

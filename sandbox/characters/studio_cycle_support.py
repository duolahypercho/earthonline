# SPDX-License-Identifier: Apache-2.0
"""Additional shoe checks for one explicit slot-0 cycle on the flat 60 Hz stage.

Call alongside studio_loop_review.compare, once per drawn mesh. Pose closure,
phase, joint limits and other interval checks remain the caller's gates.
"""

import math


# Current slot-0 registry, including phone and carry variants after "+".
# GaitKind::is_run includes jogs. Stage speed may have been capped.
_RUNS = {"NeutralJog", "ProudJog", "RushedRun", "RushedSprint",
         "HoldRunEasyJog", "HoldRunTempoJog", "HoldRunUrgent", "HoldRunSprint"}
_SIDES = ("left", "right")
_TOUCH_M = 1e-5       # studio_lod::measure
_DRIFT_MM = 1.0       # studio_interval, adjacent and anchored
_DEPTH_M = .0001     # studio_group_check, flat ground


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _vector(x, size):
    return isinstance(x, (list, tuple)) and len(x) == size and all(map(_number, x))


def _patch(rows, low, origin):
    if not isinstance(rows, (list, tuple)) or bool(rows) != (low <= _TOUCH_M):
        raise ValueError("Missing or inconsistent contact set")
    points = {}
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Invalid contact row")
        vertex, pos = row
        if type(vertex) is not int or vertex < 0 or vertex in points or not _vector(pos, 3):
            raise ValueError("Invalid contact vertex")
        world = tuple(a + b for a, b in zip(pos, origin))
        if not _vector(world, 3) or world[1] > _TOUCH_M:
            raise ValueError("Invalid flat contact position")
        points[vertex] = world
    if points and abs(min(p[1] for p in points.values()) - low) > _TOUCH_M:
        raise ValueError("Inconsistent flat contact height")
    return points


def _sample(data, name):
    source = data["motion"]["second"]
    if (source["slot"] != 0 or source["loop"] != name or data["motion"].get("upper")
            or data.get("terrain", "Flat") != "Flat" or data.get("fps", 60) != 60):
        raise ValueError("Expected one flat base gait at 60 Hz")
    origin, sole = data["track_origin_m"], data["sole"]
    if (not _vector(origin, 3) or type(data["studio_floor"]) is not bool
            or not _number(data["speed_m_s"]) or not _vector(sole["low_m"], 2)
            or not isinstance(sole["touching"], (list, tuple)) or len(sole["touching"]) != 2):
        raise ValueError("Missing flat shoe measurements")
    mesh = sole["mesh"]
    if not ((type(mesh) is int and mesh >= 0) or (isinstance(mesh, str) and mesh.strip())):
        raise ValueError("Missing shoe mesh")
    # GPU slots and posed hashes can change every tick. Source indices cannot.
    identity = (tuple(data.get(k) for k in ("subject", "model", "fit", "manifest",
                                             "studio_floor", "speed_m_s")),
                tuple((data.get("mesh") or ())[:2]),
                tuple(sole.get(k) for k in ("mesh", "mesh_id", "base_vertex",
                                             "vertex_count", "vertex_set_sha256")))
    return identity, [_patch(rows, low, origin)
                      for rows, low in zip(sole["touching"], sole["low_m"])]


def _side():
    return dict(contact_frames=0, landings=[], shared_intervals=0, roll_intervals=0,
                max_drift_mm=None, worst_tick=None)


def _advance(side, tick, points, previous, first):
    if points:
        side["contact_frames"] += 1
        if previous is not None and not previous:
            side["landings"].append(tick)
    if previous and points:
        shared = previous.keys() & points.keys()
        if shared:
            side["shared_intervals"] += 1
            drift = 1000 * max(math.dist(points[v], ref[v])
                               for v in shared for ref in (first, previous))
            if not math.isfinite(drift):
                raise ValueError("Invalid contact displacement")
            if side["max_drift_mm"] is None or drift > side["max_drift_mm"]:
                side.update(max_drift_mm=drift, worst_tick=tick)
        else:
            # Moving from heel to toe changes material. Never compare centroids.
            side["roll_intervals"] += 1
    # Keep an anchor only while that exact vertex remains in contact.
    return {v: first.get(v, p) for v, p in points.items()}


def _loaded_seam(start, a, b, period, speed):
    """Compare identical loaded material at phase zero and its exact return."""
    fraction = period - math.floor(period)
    # b is the final sample, exactly on an integer seam. In that case a
    # may still be in swing and its contact IDs have no bearing on closure.
    shared = start.keys() & b.keys()
    if fraction:
        shared.intersection_update(a)
    if not shared:
        airborne = not start and not b and (not fraction or not a)
        return dict(status="airborne" if airborne else "unknown",
                    shared=0, gap_mm=None, vertex=None)

    # _patch has already restored travel to green receipts. Floor vertices
    # are in world coordinates. Advance the start by precisely one stride
    # along +Z in both cases, independent of the starting tick.
    travel = period * speed / 60.
    largest = -1.
    for v in sorted(shared):
        x, y, z = start[v]
        end = b[v]
        if fraction:
            end = tuple(p + fraction * (q - p) for p, q in zip(a[v], b[v]))
        gap = 1000. * math.dist((x, y, z + travel), end)
        if not math.isfinite(gap):
            raise ValueError("Invalid loaded seam displacement")
        if gap > largest:
            largest, vertex = gap, v
    return dict(status="matched", shared=len(shared), gap_mm=largest, vertex=vertex)


def check(samples, motion):
    """Return JSON-friendly evidence. No contact is a measured failure, not zero drift."""
    result = dict(complete=False, issues=[], left=_side(), right=_side(),
                  flight_frames=0, first_flight_tick=None, double_frames=0)
    result["pass"] = False
    issues = result["issues"]
    previous, anchors = [None, None], [{}, {}]
    lowest, deepest_tick = 0., None
    tick = None
    try:
        seconds, rate, name = motion["seconds"], motion.get("base_rate", 1.), motion["name"]
        clip = motion["clip"]
        if (not isinstance(clip, (list, tuple)) or len(clip) != 2
                or not all(type(x) is int and x >= 0 for x in clip) or clip[0] != 0
                or motion.get("transition") or not isinstance(name, str) or not name
                or not _number(seconds) or seconds <= 0 or not _number(rate) or rate <= 0):
            raise ValueError("Expected a looping registered base gait")
        period = 60. * seconds / rate
        if "cycle_ticks" in motion:
            aligned = motion["cycle_ticks"]
            if type(aligned) is not int or abs(aligned - period) > .00001:
                raise ValueError("Cycle length differs from recorded cadence")
            period = aligned
        if not 2 <= period <= 119 or len(samples) != math.ceil(period) + 1:
            raise ValueError("Expected one full cycle at 60 Hz")
        result["running"] = name.rsplit("+", 1)[-1] in _RUNS
        for i, data in enumerate(samples):
            tick = data["tick"]
            if type(tick) is not int or tick != samples[0]["tick"] + i:
                raise ValueError("Missing consecutive native tick")
            key, patches = _sample(data, name)
            if not i:
                identity = key
                start_patches = patches
            elif key != identity:
                raise ValueError("Changed mesh, actor or stage")
            # The contact consistency tolerance cannot relax the depth limit.
            low = min((p[1] for patch in patches for p in patch.values()), default=0.)
            low = min(low, *data["sole"]["low_m"])
            if low < lowest:
                lowest, deepest_tick = low, tick
            if not any(patches):
                result["flight_frames"] += 1
                if result["first_flight_tick"] is None:
                    result["first_flight_tick"] = tick
            result["double_frames"] += int(all(patches))
            for s, side in enumerate(_SIDES):
                anchors[s] = _advance(result[side], tick, patches[s], previous[s], anchors[s])
            if i == len(samples) - 1:
                for index, label in enumerate(_SIDES):
                    result[label]["seam"] = _loaded_seam(
                        start_patches[index], previous[index], patches[index],
                        period, data["speed_m_s"])
            previous = patches
    except (AttributeError, IndexError, KeyError, TypeError, ArithmeticError, ValueError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else "Incomplete shoe measurements"
        issues.append(reason if type(tick) is not int else f"{reason} at tick {tick}")
        return result

    result["complete"] = True
    if lowest <= -_DEPTH_M:
        issues.append(f"Shoe penetration {-1000*lowest:.3f} mm at tick {deepest_tick}")
    if not result["running"] and result["flight_frames"]:
        issues.append(f"Both shoes airborne in walk at tick {result['first_flight_tick']}")
    for side in _SIDES:
        stats = result[side]
        seam = stats["seam"]
        if seam["status"] == "unknown":
            result["complete"] = False
            issues.append(f"{side.title()} shoe seam unknown, no matching loaded vertex")
        elif seam["gap_mm"] is not None and seam["gap_mm"] >= _DRIFT_MM:
            issues.append(f"{side.title()} loaded seam gap {seam['gap_mm']:.3f} mm "
                          f"at vertex {seam['vertex']}")
        if not stats["contact_frames"]:
            issues.append(f"{side.title()} shoe never contacts the ground")
        elif not stats["landings"]:
            issues.append(f"No observed {side} landing")
        if stats["contact_frames"] and not stats["shared_intervals"]:
            issues.append(f"No shared {side} contact vertex across ticks")
            result["complete"] = False
        if stats["max_drift_mm"] is not None and stats["max_drift_mm"] >= _DRIFT_MM:
            issues.append(f"{side.title()} contact drift {stats['max_drift_mm']:.3f} mm "
                          f"at tick {stats['worst_tick']}")
    result["pass"] = result["complete"] and not issues
    return result


def replay(samples, period):
    """Test the displayed splice, excluding the extra phase witness.

    First replay a complete history so that a foot already on the floor
    carries its landing into the next lap. Translate every contact, link
    basis and loaded point by the same stride through track_origin_m.
    The original floor/green receipts stay immutable.
    """
    from studio_interval import IntervalAudit
    n = int(period)
    if n != period or n < 2 or len(samples) != n + 1:
        raise ValueError("A replay cut needs a whole stride and one witness")
    audit = IntervalAudit()
    for r in samples[:-1]:
        audit.sample(r)
    offset = period * samples[0]["speed_m_s"] / 60.
    complete, issues, peak, tick, rolls = True, [], [None, None], [None, None], [0, 0]
    for i, r in enumerate(samples[:-1]):
        x, y, z = r["track_origin_m"]
        frame = dict(r, tick=r["tick"] + n, track_origin_m=(x, y, z + offset))
        interval = audit.sample(frame)
        if interval["contact_status"] != "native":
            complete = False
            issues.append(f"Missing loaded contact interval at replay tick {r['tick']}")
            break
        for side, name in enumerate(_SIDES):
            roll = interval["roll"][side]
            value = interval["drift_mm"][side]
            pivot = interval["pivot"][side]
            if pivot:
                if pivot["least_mm"] is None:
                    complete = False
                    issues.append(f"Missing {name} pivot history at replay tick {r['tick']}")
                elif pivot["rolled"]:
                    value = max(value or 0., pivot["least_mm"])
            if roll is not None:
                rolls[side] += 1
                if roll["least_mm"] is not None:
                    value = max(value or 0., roll["least_mm"])
                else:
                    complete = False
                    issues.append(f"Missing {name} pivot at replay tick {r['tick']}")
            if value is not None and (peak[side] is None or value > peak[side]):
                peak[side], tick[side] = value, r["tick"]
        for warning in interval["issues"]:
            # studio_splice owns cut angular speed and acceleration.
            if " snap " not in warning:
                issues.append(f"{warning} at replay tick {r['tick']}")
    return dict(complete=complete, **{"pass": complete and not issues},
                issues=issues, from_tick=samples[-2]["tick"], to_tick=samples[0]["tick"],
                stride_m=offset, peak_mm=peak, peak_tick=tick, rolls=rolls)

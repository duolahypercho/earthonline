# SPDX-License-Identifier: Apache-2.0
"""Read native pose-only terrain receipts and print a 60 Hz JSON audit.

python -B studio_terrain_audit.py EXPORT_DIR [--require-all]

Each actor-N/<route>-<tick>.json is an independently centred straight walk.
Distances are in mm. Interval peaks use the arriving tick. Gap travel includes
the departure and landing intervals where recorded, even for a one-tick gap.
"""
import argparse
import json
import math
from pathlib import Path
import sys

if __package__:
    from .studio_transition_checks import rotations, vector
else:
    from studio_transition_checks import rotations, vector


HZ = 60
BAND = 1e-5
NEAR = .0055
SHORT_TICKS = 6  # 100 ms observation window, not a pass/fail criterion
ROUTES = {"flat": (0., 0.), "up": (.12, 0.), "down": (-.12, 0.),
          "rise": (0., .15), "fall": (0., -.15)}
ACTORS = tuple(f"actor-{i}" for i in range(1, 6))
SIDES = ("left", "right")


def ground(route, z):
    grade, step = ROUTES[route]
    return grade * z + step * math.floor(z / .32 + .5)


def peak(summary, key, value, tick, **details):
    if summary.get(key) is None or summary[key]["value"] < value:
        summary[key] = dict(value=value, tick=tick, **details)


def spans(ticks):
    result = []
    for tick in ticks:
        if not result or tick != result[-1][1] + 1:
            result.append([tick, tick])
        else:
            result[-1][1] = tick
    return result


def gap_travel(start, end, points, clearance):
    """Points are the actual joint centres, independent of changing sole IDs."""
    a, b = max(start - 1, min(points)), min(end + 1, max(points))
    complete = a < start and end < b
    top = max(range(start, end + 1), key=clearance.__getitem__)
    # Include the contact edges only if the shoe is not buried. Never bridge
    # portions of a swing above the proximity threshold with an XZ chord.
    near = spans(t for t in range(a, b + 1) if -BAND <= clearance[t] < NEAR)
    short = complete and end - start + 1 <= SHORT_TICKS
    result = dict(gap_ticks=[start, end], measured_ticks=[a, b], complete=complete,
                  air_frames=end - start + 1, peak_clearance_mm=1000 * clearance[top],
                  peak_clearance_tick=top, near_ground_ranges=near, short_gap=short,
                  low_handoff=short and near == [[a, b]])
    for j, name in enumerate(("ankle", "toe")):
        line = [points[t][j] for t in range(a, b + 1)]
        steps = [1000 * math.dist(p, q) for p, q in zip(line, line[1:])]
        delta = [1000 * (q - p) for p, q in zip(line[0], line[-1])]
        xz = {t: (p[0], p[2]) for t, p in enumerate(line, a)}
        near_steps, drift = [], []
        for first, last in near:
            for t in range(first + 1, last + 1):
                near_steps.append(1000 * math.dist(xz[t - 1], xz[t]))
                drift.append(1000 * math.dist(xz[first], xz[t]))
        result[name] = dict(displacement_mm=1000 * math.dist(line[0], line[-1]),
                            travel_mm=sum(steps), delta_mm=delta,
                            displacement_xz_mm=math.hypot(delta[0], delta[2]),
                            near_ground_intervals=len(near_steps),
                            near_ground_travel_xz_mm=sum(near_steps) if near_steps else None,
                            near_ground_max_drift_xz_mm=max(drift, default=None),
                            max_step_mm=max(steps, default=None),
                            max_step_tick=a + 1 + steps.index(max(steps)) if steps else None)
    return result


def loaded_patch(samples):
    """Geometric support only. Each sample counts distinct posed positions."""
    result = dict(frames=len(samples), one_point_frames=sum(n == 1 for n, _, _ in samples),
                  heel_frames=sum(h > 0 for _, h, _ in samples),
                  forefoot_frames=sum(f > 0 for _, _, f in samples),
                  both_zones_frames=sum(bool(h and f) for _, h, f in samples))
    for j, name in enumerate(("unique_points", "heel_points", "forefoot_points")):
        values = [sample[j] for sample in samples]
        result[name] = [min(values), max(values)] if values else None
    return result


def root_motion(positions):
    """Distinguish the terrain-following instance origin from the posed hips."""
    first, last = min(positions), max(positions)
    result = dict(delta_y_mm=1000 * (positions[last][1] - positions[first][1]))
    for t in range(first + 1, last + 1):
        a, b = positions[t - 1], positions[t]
        dy = b[1] - a[1]
        peak(result, "max_world_speed_m_s", HZ * math.dist(a, b), t)
        peak(result, "max_vertical_speed_m_s", HZ * abs(dy), t)
        peak(result, "max_vertical_step_mm", 1000 * abs(dy), t, signed_mm=1000 * dy)
    return result


def slide(stats, previous, contacts, tick):
    # Rebuild the set on every tick. A vertex coming back into contact starts
    # a new stance, even if a different vertex kept the foot on the floor.
    current = {}
    for index, xyz in contacts.items():
        start, anchor, last = previous.get(index, (tick, xyz, xyz))
        current[index] = start, anchor, xyz
        if start == tick:
            continue
        stats["vertex_intervals"] += 1
        for key, origin in (("max_step_xz_mm", last), ("max_drift_xz_mm", anchor)):
            distance = math.hypot(xyz[0] - origin[0], xyz[2] - origin[2])
            peak(stats, key, 1000 * distance, tick, vertex=index, planted_tick=start)
        peak(stats, "max_drift_xyz_mm", 1000 * math.dist(xyz, anchor), tick,
             vertex=index, planted_tick=start)
    return current


def slide_stats():
    return dict(vertex_intervals=0, max_step_xz_mm=None, max_drift_xz_mm=None,
                max_drift_xyz_mm=None)


def audit(actor, route, samples):
    samples = sorted(samples)
    first, last = samples[0][0], samples[-1][0]
    if len(samples) < 2 or any(t != first + i for i, (t, _) in enumerate(samples)):
        raise ValueError(f"{actor}/{route} requires consecutive unique 60 Hz ticks")
    result = dict(ticks=[first, last], frames=len(samples), intervals=last - first,
                  penetration_frames=0, penetration_beyond_band_frames=0,
                  lod_position_mismatch_frames=0)
    feet = [dict(contact_frames=0, in_band_frames=0, slide=slide_stats(),
                 in_band_slide=slide_stats()) for _ in SIDES]
    points, gaps = [{}, {}], [[], []]
    clearance, patches = [{}, {}], [[], []]
    root, hips = {}, {}
    planted, clean = [{}, {}], [{}, {}]
    air, double, in_band_double, valid_double, invalid_support = [], [], [], [], []
    prior = None
    for tick, path in samples:
        frame = json.loads(path.read_bytes())
        speed, joints, rows = frame["speed_m_s"], frame["joints"], frame["skin_rows"]
        lods = frame["tread_lods"]
        tread = lods["lod1"]
        low = tread["low_m"]
        if (frame["tick"] != tick or frame["subject"] != actor or frame["heading_deg"] != 0
                or not math.isfinite(speed) or not vector(frame["pos_scale"], 4)
                or frame["pos_scale"][3] <= 0 or not vector(low, 2)
                or len(joints) != 55 or len(rows) != 384 or not all(vector(r, 4) for r in rows)):
            raise ValueError(f"Invalid straight-walk pose at {path.name}")
        skeleton = [(j["name"], j["parent"]) for j in joints]
        identity = (speed, frame["fit"], frame["model"], skeleton, tread["mesh_id"],
                    tread["vertex_set_sha256"], tread["vertices_checked"])
        if prior is None:
            initial = identity
            result.update(speed_m_s=speed, indexed_vertices=tread["vertices_checked"])
            names, parents = zip(*skeleton)
            pelvis = names.index("Hips")
            legs = [[names.index(side.title() + part) for part in ("Leg", "Foot", "ToeBase")]
                    for side in SIDES]
        elif identity != initial:
            raise ValueError(f"Changed speed, actor, skeleton or tread at {path.name}")

        # studio.rs::trace and studio_lod.rs have already applied pos_scale,
        # rotation and skinning. Restore only the offset removed by perform().
        travel = tick * speed / HZ
        height = ground(route, travel)

        def world(p):
            if not vector(p, 3):
                raise ValueError(f"Invalid position at {path.name}")
            return p[0], p[1] + height, p[2] + travel

        xyz = [world(j["xyz"]) for j in joints]
        root[tick] = world(frame["pos_scale"][:3])
        hips[tick] = xyz[pelvis]
        for j in joints:
            if j["parent"] is not None:
                drift = j["stretch"]
                if drift is None or not math.isfinite(drift):
                    raise ValueError(f"Missing bind-length error at {path.name}")
                peak(result, "max_bone_drift_mm", 1000 * abs(drift), tick, joint=j["name"])
        if any(abs(ground(route, p[2]) - height - j["ground"]) > 1e-6
               for p, j in zip(xyz, joints)):
            raise ValueError(f"Route does not match recorded terrain at {path.name}")
        local = list(rotations(rows, parents))
        if prior:
            previous, previous_local = prior
            # Frobenius distance between rotations = sqrt(8) * sin(angle / 2).
            angles = [HZ * math.degrees(2 * math.asin(min(1., math.dist(a, b) / math.sqrt(8))))
                      for a, b in zip(previous_local, local)]
            fastest = angles.index(max(angles))
            peak(result, "max_local_deg_s", angles[fastest], tick, joint=names[fastest])

        result["lod_position_mismatch_frames"] += not lods["identical_positions"]
        result["penetration_frames"] += min(low) < 0
        result["penetration_beyond_band_frames"] += min(low) < -BAND
        peak(result, "max_penetration_mm", 1000 * max(0., -min(low)), tick,
             side=SIDES[low.index(min(low))])
        peak(result, "max_both_feet_gap_mm", 1000 * max(0., min(low)), tick)
        for side, foot in enumerate(feet):
            knee, ankle, toe = legs[side]
            points[side][tick] = xyz[ankle], xyz[toe]
            clearance[side][tick] = low[side]
            if prior:
                for j, name in zip((knee, ankle, toe), ("knee", "ankle", "toe")):
                    peak(foot, f"max_{name}_step_mm", 1000 * math.dist(previous[j], xyz[j]), tick)
                    peak(foot, f"max_{name}_deg_s", angles[j], tick)
            peak(foot, "max_gap_mm", 1000 * max(0., low[side]), tick)
            peak(foot, "max_penetration_mm", 1000 * max(0., -low[side]), tick)
            contacts, band = {}, {}
            minimum = math.inf
            for index, point in tread["touching"][side]:
                p = world(point)
                gap = p[1] - ground(route, p[2])
                minimum = min(minimum, gap)
                if index in contacts or gap > BAND + 1e-9:
                    raise ValueError(f"Invalid indexed tread at {path.name}")
                contacts[index] = p
                if gap >= -BAND:
                    band[index] = p
            if (bool(contacts) != (low[side] <= BAND)
                    or (contacts and abs(minimum - low[side]) > 1e-9)):
                raise ValueError(f"Missing or inconsistent contact at {path.name}")
            if not contacts:
                gaps[side].append(tick)
            elif low[side] >= -BAND:
                # Native heel/forefoot counts include penetrated material.
                # Only use them when the entire sole clears the lower bound.
                total = len(set(contacts.values()))
                zones = []
                for zone in ("heel", "forefoot"):
                    count = tread[zone + "_points"][side]
                    gap = tread[zone + "_low_m"][side]
                    if not 0 <= count <= total or bool(count) != (gap is not None and gap <= BAND):
                        raise ValueError(f"Inconsistent {zone} patch at {path.name}")
                    zones.append(count)
                patches[side].append((total, *zones))
            foot["contact_frames"] += bool(contacts)
            foot["in_band_frames"] += bool(band)
            planted[side] = slide(foot["slide"], planted[side], contacts, tick)
            clean[side] = slide(foot["in_band_slide"], clean[side], band, tick)
        if not any(planted):
            air.append(tick)
        if all(planted):
            double.append(tick)
        if all(clean):
            in_band_double.append(tick)
        # A shoe can have one vertex right at the surface while many others
        # are buried. Count support by sole minima separately from both sets.
        if all(abs(v) <= BAND for v in low):
            valid_double.append(tick)
        if not any(abs(v) <= BAND for v in low):
            invalid_support.append(tick)
        prior = xyz, local
    result.update(instance_root=root_motion(root), hips=root_motion(hips),
                  no_support_frames=len(air), no_support_ranges=spans(air),
                  double_support_frames=len(double), double_support_ranges=spans(double),
                  double_support_in_band_frames=len(in_band_double),
                  double_support_in_band_ranges=spans(in_band_double),
                  double_support_sole_minima_frames=len(valid_double),
                  double_support_sole_minima_ranges=spans(valid_double),
                  neither_sole_minimum_in_band_frames=len(invalid_support),
                  neither_sole_minimum_in_band_ranges=spans(invalid_support))
    for side, name in enumerate(SIDES):
        foot = result[name] = feet[side]
        foot["loaded_patch"] = loaded_patch(patches[side])
        foot["gaps"] = [gap_travel(a, b, points[side], clearance[side])
                        for a, b in spans(gaps[side])]
        foot["short_gap_ranges"] = [g["gap_ticks"] for g in foot["gaps"] if g["short_gap"]]
        foot["low_handoff_ranges"] = [g["gap_ticks"] for g in foot["gaps"] if g["low_handoff"]]
    return result


def report(root, require_all=False):
    subjects = {}
    missing = []
    for actor in ACTORS:
        paths = {route: [] for route in ROUTES}
        for path in (root / actor).glob("*.json"):
            route, _, tick = path.stem.rpartition("-")
            if route in paths:
                paths[route].append((int(tick), path))
        for route, samples in paths.items():
            if samples:
                subjects.setdefault(actor, {})[route] = audit(actor, route, samples)
            else:
                missing.append(f"{actor}/{route}")
    if not subjects or (require_all and missing):
        raise ValueError("Missing pose sequences " + ", ".join(missing))
    if require_all and len({tuple(r["ticks"]) for s in subjects.values() for r in s.values()}) != 1:
        raise ValueError("Mismatched tick ranges")
    return dict(hz=HZ, contact_band_mm=BAND * 1000, indexed_tread="lod1",
                support="Native touching includes penetration. In-band requires a vertex within ±0.01 mm.",
                loaded_patch="Sole minimum within band. Point ranges count distinct positions.",
                near_ground_mm=NEAR * 1000, short_gap_max_frames=SHORT_TICKS,
                low_handoff="Complete short gap below 5.5 mm with both contact edges within band.",
                missing=missing, subjects=subjects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-all", action="store_true",
                        help="Require five actors and all five routes with matching tick ranges")
    args = parser.parse_args()
    try:
        json.dump(report(args.root, args.require_all), sys.stdout, allow_nan=False, indent=2)
        print()
    except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
        parser.error(str(exc))

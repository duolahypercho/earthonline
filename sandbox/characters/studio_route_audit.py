# SPDX-License-Identifier: Apache-2.0
"""Trace a single centred, variable-speed or nonplanar walking trial.

    python -B studio_route_audit.py ACTOR_DIRECTORY rise

Use native 60 Hz pose-only receipts with <route>-000.json through
<route>-NNN.json. The world offset is the actual route distance and height
recorded by the controller. Support and drift are computed separately.
"""
import json
import math
from pathlib import Path
import re
import sys

from studio_terrain_audit import (BAND, HZ, SIDES, gap_travel, peak, rotations,
                                  slide, slide_stats, spans, vector)


def audit(frames, route):
    report = dict(route=route, hz=HZ, band_mm=BAND * 1000, frames=0,
                  lod_mismatch_frames=0, penetration_beyond_band_frames=0)
    soles = [dict(support_frames=0, both_zones_frames=0, toe_only_frames=0,
                  verified_intervals=0, unverified_intervals=0,
                  same_id=slide_stats(), held_ankle_drift_mm=None,
                  planted_ankle_drift_mm=None, departures=[]) for _ in SIDES]
    xyz, lows = [{}, {}], [{}, {}]
    miss, unverified = [[], []], [[], []]
    contacts, anchors, flat, angle = [{}, {}], [None]*2, [None]*2, [None]*2
    no_support, double, held = [], [], []
    last_offset = last_rot = None
    for t, f in enumerate(frames):
        if "route_offset" not in f:
            raise ValueError(f"Missing route_offset at tick {t}. A pause needs accumulated travel.")
        offset, joints, rows = f["route_offset"], f["joints"], f["skin_rows"]
        lods = f["tread_lods"]
        mesh = lods["lod1"]
        names = [j["name"] for j in joints]
        parents = [j["parent"] for j in joints]
        key = (f["subject"], f["fit"], f["model"], mesh["mesh_id"],
               mesh["vertex_set_sha256"], names, parents)
        if t == 0:
            identity = key
            report["actor"] = f["subject"]
            report["mesh"] = mesh["mesh_id"]
        if (f["tick"] != t or key != identity or not vector(offset, 3)
                or len(joints) != 55 or len(rows) != 384 or not all(vector(r, 4) for r in rows)
                or not vector(mesh["low_m"], 2)):
            raise ValueError(f"Invalid frame or changed rig at {t}")

        def world(p):
            if not vector(p, 3):
                raise ValueError(f"Invalid coordinates at {t}")
            return tuple(a+b for a, b in zip(p, offset))

        report["frames"] += 1
        report["lod_mismatch_frames"] += not lods["identical_positions"]
        report["penetration_beyond_band_frames"] += min(mesh["low_m"]) < -BAND
        local = list(rotations(rows, parents))
        if last_rot is not None:
            for name, a, b in zip(names, last_rot, local):
                speed = HZ * math.degrees(2 * math.asin(min(1., math.dist(a, b)/math.sqrt(8))))
                peak(report, "peak_local_deg_s", speed, t, joint=name)
        paused = last_offset is not None and math.dist(offset, last_offset) < 1e-8
        if paused:
            if not held or held[-1] != t-1:
                pause_start = t-1
            held.append(t)
        last_offset, last_rot = offset, local
        for i, side in enumerate(SIDES):
            foot = soles[i]
            ankle, toe = xyz[i][t] = tuple(world(joints[names.index(side.title()+part)]["xyz"])
                                           for part in ("Foot", "ToeBase"))
            low = lows[i][t] = mesh["low_m"][i]
            peak(report, "peak_penetration_mm", max(0., -1000*low), t, side=side)
            points = mesh["touching"][i]
            patch = {index: world(p) for index, p in points}
            if len(patch) != len(points) or bool(patch) != (low <= BAND):
                raise ValueError(f"Inconsistent {side} support at {t}")
            # Native touching also lists buried vertices. Exclude the whole
            # shoe from support when its lowest point fails the lower bound.
            if low < -BAND:
                patch.clear()
            previous = contacts[i]
            if t:
                for name, p, q in zip(("ankle", "toe"), xyz[i][t-1], (ankle, toe)):
                    peak(foot, "peak_"+name+"_step_mm", 1000*math.dist(p, q), t,
                         includes_gap=not (previous and patch))
                if paused:
                    peak(foot, "held_clearance_mm", abs(1000 * low), t)
                    peak(foot, "held_ankle_drift_mm", 1000*math.dist(ankle, xyz[i][pause_start][0]),
                         t, start=pause_start)
            if patch and previous:
                if previous.keys() & patch.keys():
                    foot["verified_intervals"] += 1
                else:
                    foot["unverified_intervals"] += 1
                    unverified[i].append(t)
            contacts[i] = slide(foot["same_id"], previous, patch, t)
            slope = math.degrees(math.atan2(ankle[1]-toe[1],
                                  math.hypot(toe[0]-ankle[0], toe[2]-ankle[2])))
            if patch:
                foot["support_frames"] += 1
                heel, fore = (mesh[z+"_points"][i] > 0 for z in ("heel", "forefoot"))
                foot["both_zones_frames"] += heel and fore
                foot["toe_only_frames"] += fore and not heel
                if not previous:
                    anchors[i] = (t, ankle)
                start, anchor = anchors[i]
                peak(foot, "planted_ankle_drift_mm", 1000*math.dist(anchor, ankle), t, start=start)
                if heel and fore:
                    flat[i] = slope
            else:
                if low > BAND:
                    miss[i].append(t)
                if previous and low > BAND:
                    foot["departures"].append(dict(last_contact=t-1, slope_deg=angle[i],
                        first_air_slope_deg=slope,
                        roll_from_last_two_zone_deg=None if flat[i] is None else angle[i]-flat[i]))
                flat[i] = None
            angle[i] = slope
        if not any(contacts):
            no_support.append(t)
        if all(contacts):
            double.append(t)
    if report["frames"] < 2:
        raise ValueError("Need at least two consecutive frames starting at tick 000")
    report.update(supported_frames=report["frames"]-len(no_support), no_support=spans(no_support),
                  double_support_frames=len(double), double_support=spans(double),
                  holds=[[a-1, b] for a, b in spans(held)])
    for i, side in enumerate(SIDES):
        report[side] = soles[i]
        soles[i]["unverified_arrivals"] = spans(unverified[i])
        soles[i]["gaps"] = [gap_travel(a, b, xyz[i], lows[i]) for a, b in spans(miss[i])]
    return report


def read(folder, route):
    pattern = re.compile(re.escape(route) + r"-(\d{3,})\.json")
    files = sorted((int(m[1]), p) for p in folder.iterdir() if (m := pattern.fullmatch(p.name)))
    for t, (tick, path) in enumerate(files):
        if tick != t:
            raise ValueError(f"Expected tick {t}, got {path.name}")
        yield json.loads(path.read_bytes())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    folder, route = sys.argv[1:]
    print(json.dumps(audit(read(Path(folder), route), route), allow_nan=False))

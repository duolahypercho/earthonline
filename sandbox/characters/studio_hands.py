# SPDX-License-Identifier: Apache-2.0
"""Screen both arms, wrists and all fingers in a studio_controller turn directory.

Every interval is labelled by its ending tick. World steps include root travel
and instance rotation. Step change is the absolute change in step length.
Second difference is the length of the change in the displacement vector.
Angular steps are degrees per 60 Hz interval. Attachment tests whether each
child centre follows its rotated parent bind offset within 1 mm. The traces
do not identify held objects. No joints or intervals are excluded by attachment.

The default |delta steer| >= 0.25 selects abrupt controller changes for
inspection, not an acceptance threshold. Always include free ticks 326..331
for comparison to recovery/hand.json, even if steering becomes smooth.
"""
import argparse
import json
import math
from pathlib import Path
import struct

if __package__:
    from . import studio_powell as replay
    from .studio_transition_checks import rotations
else:
    import studio_powell as replay
    from studio_transition_checks import rotations


def angle(a, b):
    return math.degrees(2 * math.asin(min(1., math.dist(a, b) / math.sqrt(8))))


def world_rotations(rows, q):
    # Rotate each column of the skin basis by the instance quaternion.
    # Flatten column-major for the Frobenius distance and bind offset check.
    for i in range(0, 165, 3):
        columns = zip(*(r[:3] for r in rows[i:i+3]))
        yield tuple(x for col in columns for x in replay.rotate(q, col))


def delta(a, b):
    return tuple(x-y for x, y in zip(a, b))


def attachment(world, positions, bind, parents, j, scale):
    parent = parents[j]
    offset = delta(bind[j], bind[parent])
    basis = world[parent]
    expected = [scale * sum(x*y for x, y in zip(basis[i::3], offset)) for i in range(3)]
    return 1000 * math.dist(expected, delta(positions[j], positions[parent]))


def peak(peaks, name, value, tick, joint):
    if name not in peaks or peaks[name]["value"] < value:
        peaks[name] = dict(value=value, tick=tick, joint=joint)


def measure(track, palettes, meta, jump, extra_ticks=()):
    names, parents, bind = (meta[k] for k in ("names", "parents", "bind"))
    groups = {}
    for side in ("Left", "Right"):
        groups[side + "Arm"] = [names.index(side + part) for part in ("Shoulder", "Arm", "ForeArm")]
        wrist = side + "Hand"
        groups[wrist] = [names.index(wrist)]
        digits = [i for i, name in enumerate(names) if name.startswith(wrist) and name != wrist]
        if len(digits) != 15:
            raise ValueError(f"Expected 15 finger joints on {wrist}")
        groups[side + "Fingers"] = digits
    category = {i: g for g, ids in groups.items() for i in ids}
    watched = [names.index(k) for k in ("Hips", "Spine2", "Head")] + list(category)
    impacts = {t: f["steer"] - track[t-1]["steer"] for t, f in enumerate(track)
               if t and abs(f["steer"]-track[t-1]["steer"]) >= jump}
    near = {t for event in impacts for t in range(event-3, event+4) if 0 < t < len(track)}
    focus = near | set(extra_ticks)
    focus.update(range(326, 332) if track[0]["trial"] == "free" else range(103, 106))
    report = dict(ticks=len(track), steer_jumps=impacts, peaks={}, near_steer_peaks={},
                  attachment={}, detail={})
    previous = None
    for t, f in enumerate(track):
        start = t * replay.ROW_BYTES
        rows = list(struct.iter_unpack("<4f", palettes[start:start+165*16]))
        if not all(math.isfinite(x) for row in rows for x in row):
            raise ValueError(f"Invalid rotations at tick {t}")
        xyz = [pair[1] for pair in f["joint_pair"]]
        if not all(len(p) == 3 and all(map(math.isfinite, p)) for p in xyz):
            raise ValueError(f"Invalid joint centres at tick {t}")
        world = list(world_rotations(rows, f["rotation"]))
        local = list(rotations(rows, parents))
        for j in category:
            error = attachment(world, xyz, bind, parents, j, f["pos_scale"][3])
            peak(report["attachment"], "parent_offset_error_mm", error, t, names[j])
        changes = {}
        if previous:
            pos, w, l, old = previous
            if t in focus:
                record = dict(animation=f["animation"], steer=f["steer"], yaw=f["yaw"],
                              status=f["status"], world={}, parent_relative_deg={})
                report["detail"][t] = record
            for j in watched:
                step = delta(xyz[j], pos[j])
                changes[j] = step
                mm = 1000 * math.hypot(*step)
                degrees = angle(world[j], w[j])
                relative = angle(local[j], l[j])
                stats = dict(step_mm=mm, step_deg=degrees)
                if j in old:
                    stats.update(step_change_mm=abs(mm - 1000 * math.hypot(*old[j])),
                                 second_difference_mm=1000 * math.dist(step, old[j]))
                if t in focus:
                    record["world"][names[j]] = stats
                    record["parent_relative_deg"][names[j]] = relative
                if j in category:
                    regions = ("peaks", "near_steer_peaks") if t in near else ("peaks",)
                    for region in regions:
                        peaks = report[region].setdefault(category[j], {})
                        for key, value in stats.items():
                            peak(peaks, key, value, t, names[j])
                        peak(peaks, "parent_relative_deg", relative, t, names[j])
        previous = xyz, world, local, changes
    report["attachment"]["within_1_mm"] = report["attachment"]["parent_offset_error_mm"]["value"] <= 1
    return report


def examine(directory, jump=0.25, extra_ticks=()):
    meta = json.loads((directory / "run.json").read_bytes())
    rows = (directory / "group-rows.f32le").read_bytes()
    tracks = replay.decode((directory / "group.jsonl").read_bytes(), rows)
    replay.check_replay(tracks, meta)
    if (len(meta["parents"]) != 55 or len(meta["bind"]) != 55
            or meta["parents"][0] is not None
            or not all(0 <= meta["parents"][j] < j for j in range(1, 55))
            or not all(len(p) == 3 and all(map(math.isfinite, p)) for p in meta["bind"])):
        raise ValueError("Expected the 55-joint fitted hierarchy")
    result = dict(hz=meta["hz"], input_sha256=meta["input_sha256"], fit=meta["fit"],
                  min_steer_jump=jump, near_radius_ticks=3, trials={})
    index = 0
    for trial, track in tracks.items():
        end = index + len(track) * replay.ROW_BYTES
        result["trials"][trial] = measure(track, memoryview(rows)[index:end], meta, jump, extra_ticks)
        index = end
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jump", type=float, default=0.25, help="Minimum absolute steer change")
    parser.add_argument("--tick", type=int, action="append", default=[],
                        help="Include another interval ending at this tick where present. Repeatable.")
    args = parser.parse_args()
    if not math.isfinite(args.jump) or args.jump <= 0:
        parser.error("--jump must be positive and finite")
    print(json.dumps(examine(args.directory, args.jump, args.tick), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()

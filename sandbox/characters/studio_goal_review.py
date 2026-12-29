# SPDX-License-Identifier: Apache-2.0
"""Compare the free and blocked Goal trials from two native turn recordings."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

from studio_transition_checks import rotations
from studio_transition_review import PRIVATE, TEMPLATE, embed, millimetres, require


# Goal fields plus the command delivered to player_body_loco. The resulting
# animation, contact decisions and controller telemetry may legitimately differ.
INPUTS = ("trial", "tick", "id", "actor_slot", "manifest", "fit", "fixture",
          "verified_street", "world_m", "origin_xz", "yaw", "speed", "status",
          "goal", "gait", "sample", "time_s", "command", "model", "fit_index")


def measure(frame, palette, meta, previous):
    label = f"{frame['trial']} tick {frame['tick']}"
    require(len(palette) == 6144 and hashlib.sha256(palette).hexdigest()
            == frame["pose_sha256"] == frame["pose"], f"Pose hash mismatch at {label}")
    rows = list(struct.iter_unpack("<4f", palette))
    require(all(math.isfinite(x) for row in rows for x in row), f"Invalid palette at {label}")
    local = list(rotations(rows, meta["parents"]))
    points = [world for _, world in frame["joint_pair"]]
    require(len(points) == 55, f"Incomplete joints at {label}")
    ankles = [points[meta["names"].index(side+"Foot")] for side in ("Left", "Right")]
    tread = frame["tread"]
    lows = tread["low_m"]
    contact = [bool(side) for side in tread["touching"]]
    require(tread["vertices_checked"] == meta["shoe_vertices"] and len(lows) == 2
            and lows == frame["world_low"] and contact == [y <= 1e-5 for y in lows],
            f"Inconsistent LOD0 tread at {label}")

    # The two recordings start with independent pose pools. There is no
    # predecessor for tick zero, even at the free-to-block file boundary.
    peak = joint = None
    step = [None, None]
    travel = [0., 0.]
    if previous:
        prev_local, prev_ankles, prev_contact, prev_travel = previous
        # ||R1 - R0||_F = sqrt(8) * sin(theta / 2), independent of root yaw.
        rates = [math.degrees(2 * math.asin(min(1., math.dist(a, b) / math.sqrt(8)))) * meta["hz"]
                 for a, b in zip(prev_local, local)]
        joint = max(range(55), key=rates.__getitem__)
        peak = rates[joint]
        for i in (0, 1):
            step[i] = math.dist(prev_ankles[i], ankles[i]) * 1000
            # Include the step into the air and the step back onto the floor.
            if not prev_contact[i]:
                travel[i] = prev_travel[i] + step[i]
            elif not contact[i]:
                travel[i] = step[i]
    track = dict(xyz=[millimetres(p) for p in points], contact=contact,
                 lows=[v * 1000 for v in lows], peak=peak, joint=joint,
                 drift=frame["telemetry"]["max_bone_drift_mm"], ankle=step, air=travel)
    return track, (local, ankles, contact, travel)


def samples(root, meta):
    with (root / "group.jsonl").open("rb") as source, (root / "group-rows.f32le").open("rb") as rows:
        for trial, count in meta["trials"]:
            previous = None
            for tick in range(count):
                frame = json.loads(source.readline())
                require(frame["trial"] == trial and frame["tick"] == frame["sample"] == tick
                        and frame["id"] == meta["citizen"] and frame["manifest"] == meta["cast"]
                        and all(frame[k] == meta[k] for k in ("fit", "fit_index", "model", "actor_slot",
                                                             "fixture", "verified_street"))
                        and math.isclose(frame["time_s"], tick / meta["hz"]),
                        f"Unexpected identity or timing at {trial} tick {tick}")
                track, previous = measure(frame, rows.read(meta["palette_bytes"]), meta, previous)
                yield {k: frame[k] for k in INPUTS}, track
        require(not source.read(1) and not rows.read(1), "Unexpected extra Goal samples")


def recording(baseline, current):
    meta, other = (json.loads((root / "run.json").read_bytes()) for root in (baseline, current))
    require(meta == other, "Goal runs have different input, fit, source or rig metadata")
    require(meta["mode"] == "turn" and meta["controller"] == "player_body_loco"
            and meta["fixture"] == "flat CPU only" and not meta["verified_street"]
            and meta["hz"] == 60 and meta["palette_bytes"] == 6144
            and meta["trials"] == [["free", 371], ["block", 426]], "Expected both 60 Hz Goal trials")
    names, parents = meta["names"], meta["parents"]
    require(len(names) == len(set(names)) == len(parents) == 55 and parents[0] is None
            and all(n.isascii() and n.replace("_", "").isalnum() for n in names)
            and all(type(p) is int and 0 <= p < i for i, p in enumerate(parents) if i),
            "Invalid Goal skeleton")
    trials = []
    for (a, before), (b, now) in zip(samples(baseline, meta), samples(current, meta), strict=True):
        trial, tick = a["trial"], a["tick"]
        require(a == b, f"Routing inputs differ at {trial} tick {tick}")
        if tick == 0:
            trials.append(dict(name=trial.title(), frames=[]))
        trials[-1]["frames"].append(dict(
            tick=tick, segment=f"{a['status']} · Goal {a['goal']}", speed=a["speed"],
            yaw=math.degrees(a["yaw"]), origin=millimetres(a["command"]), before=before, now=now))
    return dict(names=names, parents=parents, actors=trials, goal=True, initialActor=1, initialTick=104)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = args.output.resolve()
        require(output.suffix.lower() == ".html" and output.is_relative_to(PRIVATE.resolve())
                and not output.exists(), "Choose a new HTML file under Portrait-Private")
        data = recording(args.baseline, args.current)
        page = embed(TEMPLATE.read_text(encoding="utf-8"), data)
        with output.open("x", encoding="utf-8") as f:
            f.write(page)
        print(output)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()

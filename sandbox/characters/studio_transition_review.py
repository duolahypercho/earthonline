# SPDX-License-Identifier: Apache-2.0
"""Pair two private transition recordings for offline skeletal review."""
import argparse
import json
import math
from pathlib import Path


TEMPLATE = Path(__file__).with_suffix(".html")
PRIVATE = Path(__file__).resolve().parents[3] / "Portrait-Private"
IDENTITY = ("subject", "manifest", "fit", "hz", "performance", "sources",
            "joint_names", "joint_parents")
INPUTS = ("tick", "segment", "speed_m_s", "heading_deg", "pos_scale", "rot_xyzw")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def millimetres(point):
    require(len(point) == 3, "Expected three world coordinates")
    return [round(x * 1000) for x in point]


def track(frame):
    points = frame["joint_world_m"]
    velocities = frame["joint_deg_s"]
    shoe = frame["tread"]["lod1"]
    require(len(points) == len(velocities) == 55
            and all(math.isfinite(v) and v >= 0 for v in velocities)
            and len(shoe["low_m"]) == len(shoe["touching"]) == 2,
            f"Invalid pose or shoe data at tick {frame['tick']}")
    joint = max(range(55), key=velocities.__getitem__)
    # Keep measured shoe gaps separate from the rounded skeleton display.
    return dict(xyz=[millimetres(p) for p in points],
                lows=[v * 1000 for v in shoe["low_m"]],
                contact=[bool(points) for points in shoe["touching"]],
                peak=velocities[joint], joint=joint, drift=frame["telemetry"]["max_bone_drift_mm"])


def pair(baseline, current, name):
    a, b = (json.loads((root / name / "transitions.json").read_bytes())
            for root in (baseline, current))
    for key in IDENTITY:
        require(a[key] == b[key], f"{name} has mismatched {key}")
    require(a["subject"] == name and a["hz"] == 60, f"Expected {name} at 60 Hz")
    require(len(a["frames"]) == len(b["frames"]) == 541, f"{name} needs ticks 0 through 540")
    frames = []
    for tick, (before, now) in enumerate(zip(a["frames"], b["frames"])):
        require(before["tick"] == tick, f"{name} missing tick {tick}")
        for key in INPUTS:
            require(before[key] == now[key], f"{name} has mismatched {key} at tick {tick}")
        frames.append(dict(tick=tick, segment=now["segment"], speed=now["speed_m_s"],
                           yaw=now["heading_deg"], origin=millimetres(now["pos_scale"][:3]),
                           before=track(before), now=track(now)))
    return a["joint_names"], a["joint_parents"], dict(name=name, frames=frames)


def recording(baseline, current):
    old, new = ({d.name for d in root.glob("actor-*") if d.is_dir()}
                for root in (baseline, current))
    require(old == new and len(old) == 5, "Expected five matching actor directories")
    actors = []
    for name in sorted(old):
        names, parents, actor = pair(baseline, current, name)
        if not actors:
            require(len(names) == len(set(names)) == len(parents) == 55
                    and all(isinstance(n, str) and n.isascii() and n.replace("_", "").isalnum() for n in names) and parents[0] is None
                    and all(type(p) is int and 0 <= p < i for i, p in enumerate(parents) if i),
                    "Expected a 55-joint hierarchy")
            result = dict(names=names, parents=parents, actors=actors)
        require(names == result["names"] and parents == result["parents"],
                f"{name} has a different skeleton")
        actors.append(actor)
    return result


def embed(template, data):
    require(template.count("__RECORDING__") == 1, "Expected one recording placeholder")
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    # Safe inside an inline script even when a string contains a closing tag.
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return template.replace("__RECORDING__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = args.output.resolve()
        require(output.suffix.lower() == ".html" and output.is_relative_to(PRIVATE.resolve()),
                "Choose a new HTML file under Portrait-Private")
        require(not output.exists(), "Review output already exists")
        page = embed(TEMPLATE.read_text(encoding="utf-8"), recording(args.baseline, args.current))
        with output.open("x", encoding="utf-8") as f:
            f.write(page)
        print(output)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()

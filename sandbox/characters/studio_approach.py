# SPDX-License-Identifier: Apache-2.0
"""Read-only LOD1 landing diagnostics for straight, constant-speed studio walks.

Velocity is world ToeBase Z travel per interval, labelled by its ending tick.
Use up to ten intervals ending at first LOD1 tread contact, limited by visible swing history.
Deceleration is the largest positive velocity drop per second in that window.
"""
import argparse
import json
import math
from pathlib import Path


HZ = 60
SIDES = ("Left", "Right")


def approach(z, first_air, landing):
    start = max(first_air, landing - 10)
    speed = {t: (z[t] - z[t - 1]) * HZ for t in range(start + 1, landing + 1)}
    braking = {t: max(0., speed[t - 1] - speed[t]) * HZ for t in range(start + 2, landing + 1)}
    peak = max(speed, key=speed.get)
    brake = max(braking, key=braking.get, default=None)
    return dict(tick=landing, first_air_tick=first_air, intervals=landing - start,
                peak_forward_m_s=round(speed[peak], 4), speed_tick=peak,
                peak_decel_m_s2=round(braking[brake], 3) if brake is not None else None,
                decel_tick=brake)


def examine(folder):
    frames = [json.loads(path.read_bytes()) for path in sorted(folder.glob("tick-*.json"))]
    if not frames or [f["tick"] for f in frames] != list(range(len(frames))):
        raise ValueError(f"{folder.name} needs consecutive 60 Hz receipts starting at tick 0")
    speed = frames[0]["speed_m_s"]
    if not math.isfinite(speed) or any(f["subject"] != folder.name or f["heading_deg"] != 0
                                       or f["speed_m_s"] != speed for f in frames):
        raise ValueError(f"{folder.name} needs one straight, constant-speed walk")
    contacts = [f["tread_lods"]["lod1"]["touching"] for f in frames]
    report = dict(no_contact_ticks=[t for t, pair in enumerate(contacts) if not any(pair)],
                  interrupted_contacts=[])
    for i, side in enumerate(SIDES):
        z = [next(j["xyz"][2] for j in f["joints"] if j["name"] == side + "ToeBase")
             + speed * t / HZ for t, f in enumerate(frames)]
        landings = []
        first_air = None
        for t, pair in enumerate(contacts):
            if not pair[i]:
                if first_air is None:
                    first_air = t
            elif first_air is not None:
                if first_air > 0 and first_air == t - 1:
                    report["interrupted_contacts"].append(dict(side=side, tick=first_air))
                else:
                    landings.append(approach(z, first_air, t))
                first_air = None
        report[side.lower()] = landings
        if folder.name == "actor-1":
            starts = (36, 39) if side == "Left" else (6, 9)
            report.setdefault("toe_travel_mm", {})[side.lower()] = {
                f"{t}-{t+3}": round((z[t+3] - z[t]) * 1000, 3)
                for t in starts if t + 3 < len(z)
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory.resolve()
    folders = [root] if (root / "tick-000.json").is_file() else sorted(
        p for p in root.glob("actor-*") if p.is_dir())
    if not folders:
        parser.error("Expected actor-*/tick-NNN.json receipts")
    report = dict(hz=HZ, actors={p.name: examine(p) for p in folders})
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()

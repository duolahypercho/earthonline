#!/usr/bin/env python3
"""The long frames of a game log, by what the player was doing and by the step that grew.

    python3 native/tools/stutter.py engine.log [--since SECONDS] [--worst 10]

Reads the per-frame `metal_frame` lines (`--perf-tags draws` with
`EO_LAB_FRAME_DETAIL=1 EO_METAL_FRAME_TIMES=1`, as the shared engine runs).
A long frame is 16 ms or more over the middle of the 60 frames before it.
Each frame is one of:
  job     the 90 frames after a record over 1 s long, a gap, or a jump of over
          8 m: a lab job held the loop or moved the camera (also a teleport)
  moving  the eye moved since the last frame: what walking and driving meet
  still   the rest
The step named is the one that grew most over its own middle value, when it
holds 40 % of the excess; `cpu` is that step's time on a processor, so a step
with little of it was waiting.
"""
import argparse
import collections
import json
import math
import re
import statistics
from pathlib import Path

LINE = re.compile(r"^\+\s*([\d.]+)s \[PERF:DRAWS\] metal_frame (\{.*)")
LONG_MS, JOB_FRAMES, JUMP_M, STILL_M = 16.0, 90, 8.0, 0.005


def read(path, since=0.0):
    frames = []
    with open(path, errors="replace") as f:
        for line in f:
            if not (m := LINE.match(line)) or float(m[1]) < since:
                continue
            try:
                v = json.loads(m[2])
            except ValueError:
                continue
            steps = {p["phase"]: (p["wall_ms"], p["active_ms"]) for p in (v.get("phase_detail") or {}).get("phases", [])}
            frames.append(dict(t=float(m[1]), frame=v["frame"], eye=v["eye"], wall=v["wall_ms"], steps=steps,
                               gpu=(v.get("gpu") or {}).get("union_ms") or 0.0))
    return frames


def classify(frames):
    """Adds to each frame: ctx, excess, and the step that made it long."""
    since_job, prev = JOB_FRAMES, None
    window = collections.deque(maxlen=60)
    for f in frames:
        step = math.dist(f["eye"], prev["eye"]) if prev else 0.0
        gap = f["t"] - prev["t"] - f["wall"] / 1e3 if prev else 0.0
        if gap > 1.0 or step > JUMP_M or f["wall"] > 1000 or (prev and prev["wall"] > 1000):
            since_job = 0
        f["ctx"] = "job" if since_job < JOB_FRAMES else "moving" if step > STILL_M else "still"
        since_job += 1
        f["excess"] = f["wall"] - (statistics.median(q["wall"] for q in window) if window else f["wall"])
        f["cause"] = None
        if f["excess"] >= LONG_MS:
            over = {k: v[0] - statistics.median(q["steps"].get(k, (0, 0))[0] for q in window) for k, v in f["steps"].items()}
            name, ms = max(over.items(), key=lambda kv: kv[1], default=("", 0.0))
            f["cause"] = name if ms >= 0.4 * f["excess"] else "mixed"
        window.append(f)
        prev = f
    return frames


def at(values, share):
    s = sorted(values)
    return s[min(len(s) - 1, int(share * len(s)))] if s else 0.0


def report(frames, worst=10):
    out = []
    for ctx in ("moving", "still", "job"):
        mine = [f for f in frames if f["ctx"] == ctx]
        long = [f for f in mine if f["cause"]]
        out.append(f"{ctx}: {len(mine)} frames, middle {at([f['wall'] for f in mine], .5):.1f} ms, "
                   f"{len(long)} long, {sum(f['excess'] for f in long) / 1000:.1f} s over")
        by = collections.defaultdict(list)
        for f in long:
            by[f["cause"]].append(f)
        for name, v in sorted(by.items(), key=lambda kv: -sum(f["excess"] for f in kv[1])):
            out.append(f"  {name:40s} {len(v):5d}  over p50 {at([f['excess'] for f in v], .5):7.1f} max {max(f['excess'] for f in v):8.1f}"
                       f"  cpu p50 {at([f['steps'].get(name, (0, 0))[1] for f in v], .5):6.1f}  card p50 {at([f['gpu'] for f in v], .5):6.1f}")
    if not any(f["ctx"] == "moving" for f in frames):
        out.append("No frame with the eye moving: this log says nothing about walking or driving.")
    for f in sorted((f for f in frames if f["cause"] and f["ctx"] != "job"), key=lambda f: -f["excess"])[:worst]:
        out.append(f"  t={f['t']:.1f}s frame {f['frame']} {f['ctx']}: {f['wall']:.0f} ms, {f['cause']}, card {f['gpu']:.0f} ms, "
                   f"eye {','.join(f'{x:.0f}' for x in f['eye'])}")
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log", type=Path)
    p.add_argument("--since", type=float, default=0.0)
    p.add_argument("--worst", type=int, default=10)
    a = p.parse_args()
    print(report(classify(read(a.log, a.since)), a.worst), end="")


if __name__ == "__main__":
    main()

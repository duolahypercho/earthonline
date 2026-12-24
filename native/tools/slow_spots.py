#!/usr/bin/env python3
"""The slow places the game wrote down (`--slow-spots` with `--perf-log`), worst first.

    python3 native/tools/slow_spots.py                     the shared game's log
    python3 native/tools/slow_spots.py play.log other.log --cost-table tables.md --top 5

Records within 40 m of each other that look the same way (45 degrees) are one
place. Each place gets the earth_ab.py line that goes back there. With a cost
table, the systems over their share are named: only rows marked usable set a
share, and the table's times are passes run alone, so the comparison is rough.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

MOVE_M, TURN_DEG = 40.0, 45.0
LINE = re.compile(r"\[PERF:SLOW\] (\{.*\})\s*$")
# the cost table's feature (its name up to any colon) -> the game's stamped passes
PASSES = {
    "city materials": ["city", "late_city"],
    "city faces and culls": ["cull", "pyramid_late_cull"],
    "cascades": ["shadow_cull", "shadow_depth"],
    "lamps": ["sky_lights"],
    "glass and water": ["liquid_sim", "water_fft", "water_ppr", "water_and_glass"],
    "light field and occlusion": ["ao"],
    "sky, fog, post": ["cloud_shadow", "sky_fx", "sky_volume", "sky_resolve", "sky_bloom", "wire_overlay", "scene_meter", "post"],
}


def records(paths):
    out = []
    for path in paths:
        with open(path, errors="replace") as f:
            for line in f:
                if m := LINE.search(line):
                    try:
                        out.append(json.loads(m[1]))
                    except ValueError:
                        print(f"{path}: a record is cut off, skipped", file=sys.stderr)
    return out


def view(r):
    d = [t - e for e, t in zip(r["eye"], r["target"])]
    n = math.hypot(*d) or 1.0
    return [v / n for v in d]


def near(a, b):
    turn = math.degrees(math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(view(a), view(b)))))))
    return a.get("coords") == b.get("coords") and math.dist(a["eye"], b["eye"]) <= MOVE_M and turn <= TURN_DEG


def places(found):
    """[(worst record, how many)], the most over the limit first."""
    out = []
    for r in sorted(found, key=lambda r: -r["over_ms"]):
        same = next((p for p in out if near(p[0], r)), None)
        if same:
            same[1] += 1
        else:
            out.append([r, 1])
    return out


def replay_line(r):
    at = lambda v: ",".join(f"{x:g}" for x in v)
    # (= so that a negative first number is not read as an option)
    parts = ["python3 native/tools/earth_ab.py --null", f"--eye={at(r['eye'])}", f"--target={at(r['target'])}",
             f"--fov {r['fov_deg']:g}", f"--hour {r['hour']:g}"]
    if r.get("weather") not in (None, "schedule"):
        parts.append(f"--weather {r['weather']}")
    parts += [f"--toggle {name.replace('-', '_')}={int(on)}" for name, on in r.get("changed", {}).items()]
    return " ".join(parts)


def limits(path):
    """feature -> limit ms, from the cost table's usable rows."""
    out = {}
    head = None
    for line in Path(path).read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[:1] == ["feature"] and "verdict" in cells:
            head = cells
        elif head and len(cells) == len(head):
            row = dict(zip(head, cells))
            if row["verdict"] == "usable":
                name = row["feature"].split(":")[0]
                out[name] = max(out.get(name, 0.0), float(row["limit ms"]))
        elif not line.startswith("|"):
            head = None
    return out


def systems(r, share):
    """[(feature, ms here, share or None)] of the stamped passes, over share or unjudged, largest first."""
    passes = (r.get("gpu") or {}).get("passes_ms", {})
    out = []
    for name, mine in PASSES.items():
        ms = sum(passes.get(p, 0.0) for p in mine)
        if name in share and ms > share[name]:
            out.append((name, ms, share[name]))
    lumen = sum(ms for p, ms in passes.items() if "lumen" in p.lower())
    if "Lumen probes" in share and lumen > share["Lumen probes"]:
        out.append(("Lumen probes", lumen, share["Lumen probes"]))
    return sorted(out, key=lambda x: -(x[1] - x[2]))


def report(found, share, top):
    if not found:
        return "No slow places recorded. Start the game with --slow-spots --perf-log PATH.\n"
    out = [f"{len(found)} records, {len(places(found))} places."]
    for i, (r, n) in enumerate(places(found)[:top], 1):
        gpu = "not stamped" if r.get("gpu_ms") is None else f"{r['gpu_ms']:.1f} ms"
        out += ["", f"{i}. {r['over_ms']:.1f} ms over {r['limit_ms']:g} (graphics {gpu}, processor {r['cpu_ms']:.1f} ms), "
                f"{n} record(s), commit {r['commit'][:9]}" + (", tiles were still loading" if r.get("loading") else "")]
        if r.get("coords") != "city_plan":
            out.append(f"   not a city view (coords {r.get('coords')}): earth_ab.py cannot go back there")
        else:
            out.append("   " + replay_line(r))
        passes = sorted((r.get("gpu") or {}).get("passes_ms", {}).items(), key=lambda kv: -kv[1])[:4]
        if passes:
            out.append("   largest passes: " + ", ".join(f"{p} {ms:.1f}" for p, ms in passes))
        phases = sorted(r.get("cpu_phases_ms", {}).items(), key=lambda kv: -kv[1])[:3]
        if phases:
            out.append("   processor: " + ", ".join(f"{p} {ms:.1f}" for p, ms in phases))
        if share:
            over = systems(r, share)
            out.append("   over their share: " + (", ".join(f"{f} {ms:.1f} ms (share {s:.1f})" for f, ms, s in over) or "none of the usable rows"))
            unjudged = sorted(set(PASSES) - set(share))
            if unjudged:
                out.append("   no usable row, not judged: " + ", ".join(unjudged))
        out += [f"   missing: {m}" for m in r.get("missing", [])]
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="*", type=Path, default=[Path.home() / ".cache/earth-online/performance/play.log"])
    p.add_argument("--cost-table", type=Path)
    p.add_argument("--top", type=int, default=10)
    a = p.parse_args()
    try:
        print(report(records(a.logs), limits(a.cost_table) if a.cost_table else {}, a.top), end="")
    except OSError as e:
        sys.exit(f"slow_spots: {e}")


if __name__ == "__main__":
    main()

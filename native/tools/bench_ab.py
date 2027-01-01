#!/usr/bin/env python3
"""A/B the frame cost of a change from `eo-app --bench` results, on a busy machine.

A frame-total median moves by a millisecond or more when other work shares the CPU,
so waiting for an idle machine was the only way to read it, and with several sessions
on one computer that wait never ends. Two numbers per bench path hold up under load:

  GPU     the sum of the path's `gpu_serial_ms`: each GPU pass's serial share (its end
          minus the previous pass's end), median per pass. They add up to the GPU frame,
          the water + glass, sky, AO and probe passes included. (`used_split_ms_median`
          leaves those out; `frame_ms_cull_begin_to_post_end` carries CPU submit gaps.)
  CPU     the fastest measured render-thread frame, including the streaming pump,
          encode, submit and any charged submission work.

The noise is measured, not assumed: with two or more runs a side, a path's noise is the
largest spread between runs of one side, never less than a floor measured between runs of
one build (GPU 0.2 ms, CPU 0.35 ms), and a delta inside it is "within noise".

CPU load leaves the GPU number alone, but another process drawing on the GPU at the same
time does not: measured 2026-12-08 on the M5 Ultra, clean repeats of a path agreed within
0.15 ms while a second bench drawing alongside added 1.1 to 1.9 ms. Interference only adds
time, so a run more than --disturbed-ms (0.5) above the lowest run of its side is set aside
as disturbed. `run` then repeats just those paths (`--segments`, base and change again)
until each side has two clean runs, at most --retries times.

From native/:

  python3 tools/bench_ab.py compare --base A1.json A2.json --new B1.json B2.json
  python3 tools/bench_ab.py run --out DIR --rounds 2 \\
      --base "./target/release/eo-app --bench --play-look --no-<feature>" \\
      --new  "./target/release/eo-app --bench --play-look"

`run` appends `--out DIR/<side>-<n> --label <side>-<n>` to each command, runs the rounds
in A B B A order (a drift over time lands on both sides alike) and then compares. Set
EO_RUN_WRAPPER to a command that should start each run (a local queue or memory guard).
With a wrapper, every run starts at once: the local wrapper gives eo-app turns on the GPU
(EO_GPU_GATE, a bench path at a time), so the runs load together and never draw together.
Without one they run one by one.
A JSON or a directory of `bench-*.json` can stand for a run. Standard library only.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

# Settings two runs must share for their timings to be compared.
DISTURBED_MS = 0.5  # between 0.15 ms (clean repeats) and 1.1 ms (least added by a second GPU process)
# Two runs a side understate the noise. The floor is the largest difference between two runs
# of one build measured on 2026-12-08 (M5 Ultra, five paths, alone and side by side), rounded
# up: GPU 0.15 ms, CPU minimum 0.31 ms. Without it a build compared with itself read "saving".
NOISE_FLOOR_MS = {"gpu": 0.2, "cpu": 0.35, "frame": 0.0}
MATCH = (("adapter", "name"), ("settings", "width"), ("settings", "height"), ("settings", "msaa"),
         ("settings", "object_multiplier"), ("look", "render_size"), ("look", "render_scale"))


def load_run(path: str) -> dict:
    p = Path(path)
    if p.is_dir():
        found = sorted(glob.glob(str(p / "bench-*.json")))
        if len(found) != 1:
            raise SystemExit(f"{p}: expected one bench-*.json, found {len(found)}")
        p = Path(found[0])
    with open(p) as f:
        run = json.load(f)
    run["_path"] = str(p)
    return run


def gpu_ms(seg: dict) -> float | None:
    serial = seg.get("gpu_serial_ms")
    return sum(serial.values()) if serial else None


def cpu_ms(seg: dict) -> float:
    enc = seg["cpu_encode_submit_ms"]["min"]
    # Native bench.rs times t0..t2, starting before streaming. The separate
    # pump distribution describes part of that same interval. Only the
    # split-only report format lacks the native frame definition.
    definition = seg.get("budget", {}).get("frame_total_definition")
    if definition is not None:
        if definition == "wall interval (no timestamps)" or definition.startswith("CPU (streaming pump + encode + submit)"):
            return enc
        raise ValueError(f"Unknown benchmark CPU timing definition: {definition!r}")
    pump = (seg.get("cpu_streaming_pump_ms") or {}).get("min", 0.0)
    return enc + pump


def frame_ms(seg: dict) -> float:
    return seg["budget"]["frame_total_ms"]["median"]


def throughput(runs: list[dict], name: str) -> dict | None:
    """Use every measured interval, including hitches and disturbed runs."""
    frames, elapsed, rates, tails = 0, 0.0, [], []
    for run in runs:
        segs = [s for s in run["segments"] if s["name"] == name]
        if not segs:
            # Interference retries only run the affected paths.
            continue
        if len(segs) != 1:
            return None
        wall = segs[0].get("wall_interval_ms_two_frames_in_flight") or {}
        count, ms, p99 = (wall.get(k) for k in ("n", "elapsed_ms", "p99"))
        if type(count) is not int or count <= 0 or any(
                type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in (ms, p99)):
            return None
        frames += count
        elapsed += ms
        rates.append(1000 * count / ms)
        tails.append(p99)
    if not frames:
        return None
    return {"fps": 1000 * frames / elapsed, "frames": frames, "elapsed_ms": elapsed,
            "runs_fps": rates, "worst_run_p99_ms": max(tails)}


def fmt_throughput(row: dict) -> list[str]:
    wall = row.get("wall")
    if not wall:
        return ["-", "-"]
    def rate(side):
        rates = side["runs_fps"]
        span = f" [{min(rates):.1f}–{max(rates):.1f}]" if len(rates) > 1 else ""
        return f'{side["fps"]:.1f}{span} ({side["frames"]})'
    a, b = wall["base"], wall["new"]
    return [f"{rate(a)} -> {rate(b)}",
            f'{a["worst_run_p99_ms"]:.2f} -> {b["worst_run_p99_ms"]:.2f}']


def mismatches(runs: list[dict]) -> list[str]:
    out = []
    for a, b in MATCH:
        seen = {json.dumps((r.get(a) or {}).get(b)) for r in runs}
        if len(seen) > 1:
            out.append(f"{a}.{b} differs between runs: {', '.join(sorted(seen))}")
    return out


def side_values(runs: list[dict], name: str, fn) -> list[float]:
    vals = []
    for r in runs:
        seg = next((s for s in r["segments"] if s["name"] == name), None)
        if seg is not None:
            v = fn(seg)
            if v is not None:
                vals.append(v)
    return vals


def spread(v: list[float]) -> float | None:
    return max(v) - min(v) if len(v) >= 2 else None


def split_disturbed(vals: list[float], threshold: float) -> tuple[list[float], list[float]]:
    """Clean runs and disturbed runs: interference only adds time, so measure from the lowest."""
    if not vals:
        return [], []
    lo = min(vals)
    return [v for v in vals if v - lo <= threshold], [v for v in vals if v - lo > threshold]


def verdict(delta: float, noise: float | None) -> str:
    if noise is None:
        return "unmeasured"
    if delta > noise:
        return "cost"
    if delta < -noise:
        return "saving"
    return "within noise"


def top_pass(base: list[dict], new: list[dict], name: str) -> tuple[str, float] | None:
    """Attribute movement without changing the main timestamp sum used for cost."""
    coarse = ("water_fft", "water_copy_and_ppr", "water_and_glass")
    finer = ("lighting_before_composite", "rt_composite", "city_rest", *coarse)

    def samples(runs):
        for run in runs:
            for seg in run["segments"]:
                if seg["name"] != name:
                    continue  # A retry of a different route.
                serial = seg.get("gpu_serial_ms") or {}
                detail = seg.get("late_to_water_serial_ms") or {}
                count = (seg.get("wall_interval_ms_two_frames_in_flight") or {}).get("n")
                split = {}
                if type(count) is int and count > 0 and all(k in serial for k in coarse):
                    for key in finer:
                        part = detail.get(key) or {}
                        value = part.get("median")
                        if (part.get("n") == count and type(value) in (float, int)
                                and math.isfinite(value) and value >= 0):
                            split[key] = value
                yield serial, split

    left, right = list(samples(base)), list(samples(new))
    # A partial split or an older run requires the same coarse groups on both sides.
    complete = all(len(split) == len(finer) for _, split in left + right)

    def per_pass(rows):
        acc = {}
        for serial, split in rows:
            if complete:
                serial = {**serial, **split}
            for k, v in serial.items():
                acc.setdefault(k, []).append(v)
        return {k: statistics.median(v) for k, v in acc.items()}

    a, b = per_pass(left), per_pass(right)
    moves = [(k, b[k] - a.get(k, 0.0)) for k in b]
    return max(moves, key=lambda kv: abs(kv[1])) if moves else None


def compare(base: list[dict], new: list[dict], disturbed_ms: float = DISTURBED_MS) -> dict:
    names = [s["name"] for s in base[0]["segments"]]
    rows = []
    for name in names:
        row = {"segment": name, "disturbed": {"base": [], "new": []}}
        for key, fn in (("gpu", gpu_ms), ("cpu", cpu_ms), ("frame", frame_ms)):
            a, b = side_values(base, name, fn), side_values(new, name, fn)
            if not a or not b:
                row[key] = None
                continue
            if key == "gpu":
                a, row["disturbed"]["base"] = split_disturbed(a, disturbed_ms)
                b, row["disturbed"]["new"] = split_disturbed(b, disturbed_ms)
                row["needs_rerun"] = bool(row["disturbed"]["base"] or row["disturbed"]["new"]) and (len(a) < 2 or len(b) < 2)
            na, nb = spread(a), spread(b)
            noise = None if na is None or nb is None else max(na, nb, NOISE_FLOOR_MS[key])
            delta = statistics.median(b) - statistics.median(a)
            row[key] = {"base": statistics.median(a), "new": statistics.median(b), "delta": delta,
                        "noise": noise, "verdict": verdict(delta, noise)}
        before, after = throughput(base, name), throughput(new, name)
        paired = before and after and len(before["runs_fps"]) == len(after["runs_fps"])
        row["wall"] = {"base": before, "new": after} if paired else None
        row["top_pass"] = top_pass(base, new, name)
        budget = base[0]["segments"][names.index(name)]["budget"].get("budget_ms")
        if row["gpu"] and row["cpu"] and budget:
            row["unloaded_frame_estimate_ms"] = row["gpu"]["new"] + row["cpu"]["new"]
            row["budget_ms"] = budget
        rows.append(row)
    return {"disturbed_ms": disturbed_ms,"base": [r["_path"] for r in base], "new": [r["_path"] for r in new],
            "mismatches": mismatches(base + new), "segments": rows}


def fmt(cell: dict | None) -> str:
    if cell is None:
        return "-"
    noise = "?" if cell["noise"] is None else f"{cell['noise']:.2f}"
    return f"{cell['base']:.2f} -> {cell['new']:.2f} ({cell['delta']:+.2f} ±{noise})"


def report(res: dict, markdown: bool) -> str:
    lines = []
    for m in res["mismatches"]:
        lines.append(f"WARNING: {m}")
    head = ["Path", "GPU ms (serial sum)", "", "CPU ms (min)", "", "Most moved pass", "Set aside (GPU interference)", "Frame median (load-sensitive)",
            "Wall FPS [run range] (frames)", "Worst run p99 wall ms"]
    body = []
    for r in res["segments"]:
        tp = r["top_pass"]
        over = r.get("unloaded_frame_estimate_ms", 0) >= r.get("budget_ms", float("inf"))
        d = r["disturbed"]
        aside = ", ".join(f"{side} {v:.2f}" for side in ("base", "new") for v in d[side]) or "-"
        body.append([r["segment"] + (" (over budget unloaded)" if over else ""),
                     fmt(r["gpu"]), r["gpu"]["verdict"] if r["gpu"] else "-",
                     fmt(r["cpu"]), r["cpu"]["verdict"] if r["cpu"] else "-",
                     f"{tp[0]} {tp[1]:+.2f}" if tp else "-", aside, fmt(r["frame"]), *fmt_throughput(r)])
    if markdown:
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|" + "---|" * len(head))
        lines += ["| " + " | ".join(row) + " |" for row in body]
    else:
        widths = [max(len(str(x)) for x in col) for col in zip(head, *body)]
        for row in [head] + body:
            lines.append("  ".join(str(x).ljust(w) for x, w in zip(row, widths)).rstrip())
    costs = [r["segment"] for r in res["segments"] if any(r[k] and r[k]["verdict"] == "cost" for k in ("gpu", "cpu"))]
    lines.append("")
    rerun = [r["segment"] for r in res["segments"] if r.get("needs_rerun")]
    if rerun:
        lines.append(f"Fewer than two clean runs a side after interference: {', '.join(rerun)} (run them again)")
    if any(r["gpu"] and r["gpu"]["noise"] is None for r in res["segments"]):
        lines.append("Noise unmeasured: one run a side. Run two or more a side (run --rounds 2) for a verdict.")
    else:
        lines.append(f"Paths with a cost beyond noise: {', '.join(costs) if costs else 'none'}")
    return "\n".join(lines)


def run_jobs(jobs: list[tuple[str, list[str], Path, Path]], together: bool = True) -> None:
    """Run (label, cmd, dest, log) jobs: all at once when `together` (a run wrapper gives the
    runs turns on the GPU, a path at a time, so none draws beside another), else one by one."""
    running: list[tuple[str, subprocess.Popen, object]] = []
    rcs: dict[str, int] = {}

    def reap() -> None:
        for job in running[:]:
            rc = job[1].poll()
            if rc is not None:
                job[2].close()
                rcs[job[0]] = rc
                running.remove(job)

    try:
        for label, cmd, dest, log in jobs:
            while running and not together:
                reap()
                if running:
                    time.sleep(POLL_S)
            print(f"bench_ab: {label}: {shlex.join(cmd)}", file=sys.stderr, flush=True)
            f = open(log, "w")
            running.append((label, subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT), f))
        while running:
            reap()
            if running:
                time.sleep(POLL_S)
    except BaseException:
        for job in running:
            job[1].terminate()
        raise
    for label, _, dest, log in jobs:
        # --check-max exits 1 on a worst-frame spike and still writes its result.
        if not glob.glob(str(dest / "bench-*.json")):
            raise SystemExit(f"bench_ab: {label} wrote no result (exit {rcs.get(label)}); see {log}")


POLL_S = 2.0


def run_ab(out: Path, base_cmd: str, new_cmd: str, rounds: int, retries: int = 2,
           disturbed_ms: float = DISTURBED_MS, overlap: bool = True) -> tuple[list[str], list[str]]:
    wrapper = shlex.split(os.environ.get("EO_RUN_WRAPPER", ""))
    if overlap and not wrapper and rounds >= 1:
        print("bench_ab: EO_RUN_WRAPPER is unset; running sequentially without GPU gate coordination "
              "(set EO_RUN_WRAPPER to overlap runs cleanly)", file=sys.stderr, flush=True)
    done = {"base": [], "new": []}

    def phase(order: list[tuple[str, str]], extra: list[str]) -> None:
        t0 = time.monotonic()
        jobs = []
        for side, label in order:
            dest = out / label
            dest.mkdir(parents=True, exist_ok=True)
            cmd = wrapper + shlex.split(base_cmd if side == "base" else new_cmd) + extra + ["--out", str(dest), "--label", label]
            jobs.append((label, cmd, dest, out / f"{label}.log"))
        run_jobs(jobs, overlap and bool(wrapper))
        waits = []
        for (side, _), job in zip(order, jobs):
            done[side].append(str(job[2]))
            w = (load_run(str(job[2])).get("load_ms") or {}).get("gpu_turn_wait")
            if isinstance(w, (int, float)):
                waits.append(w / 1000.0)
        wall_s = time.monotonic() - t0
        wait_note = f", max gpu_turn_wait {max(waits):.1f} s" if waits else ""
        print(f"bench_ab: phase done in {wall_s:.1f} s ({len(jobs)} runs{wait_note})", file=sys.stderr, flush=True)

    phase([(side, f"{side}-{i}") for i in range(1, rounds + 1)
           for side in (("base", "new") if i % 2 else ("new", "base"))], [])
    for k in range(1, retries + 1):
        res = compare([load_run(p) for p in done["base"]], [load_run(p) for p in done["new"]], disturbed_ms)
        again = [r["segment"] for r in res["segments"] if r.get("needs_rerun")]
        if not again:
            break
        print(f"bench_ab: GPU interference on {', '.join(again)}; running those paths again", file=sys.stderr, flush=True)
        phase([(side, f"{side}-retry{k}") for side in (("new", "base") if k % 2 else ("base", "new"))],
              ["--segments", ",".join(again)])
    return done["base"], done["new"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="compare existing bench results")
    c.add_argument("--base", nargs="+", required=True)
    c.add_argument("--new", nargs="+", required=True)
    r = sub.add_parser("run", help="run the benches A B B A, then compare")
    r.add_argument("--out", required=True)
    r.add_argument("--base", required=True, help="the eo-app command without the change")
    r.add_argument("--new", required=True, help="the eo-app command with the change")
    r.add_argument("--rounds", type=int, default=2)
    r.add_argument("--retries", type=int, default=2, help="re-runs of paths left with fewer than two clean runs a side")
    r.add_argument("--no-overlap", action="store_true",
                   help="start each run only when the one before it has ended (with EO_RUN_WRAPPER set, "
                        "every run starts at once by default)")
    for p in (c, r):
        p.add_argument("--md", action="store_true", help="Markdown table")
        p.add_argument("--disturbed-ms", type=float, default=DISTURBED_MS,
                       help="a run this far above its side's lowest is set aside as GPU interference")
        p.add_argument("--json", help="also write the comparison here")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if a.rounds < 1:
            ap.error("--rounds must be at least 1")
        a.base, a.new = run_ab(Path(a.out), a.base, a.new, a.rounds, a.retries, a.disturbed_ms, not a.no_overlap)
    res = compare([load_run(p) for p in a.base], [load_run(p) for p in a.new], a.disturbed_ms)
    print(report(res, a.md))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

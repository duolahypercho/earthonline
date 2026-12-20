"""Use the project's comparison and noise rules for live jobs and saved A/B runs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import bench_ab

SIDES = ("base", "new")
MEMORY = ("total_allocated_by_renderer", "wgpu_allocator_total_allocated", "wgpu_allocator_total_reserved")


class ComparisonError(ValueError):
    """An actionable diagnostic safe to send to every subscriber."""


def load(folder: Path) -> dict:
    # A successful exit and plausible timings are possible even when Metal
    # invalidates a submit. Check worker logs on re-import as well.
    log_path = folder.with_name(folder.name + ".log")
    if log_path.is_file():
        with log_path.open("rb") as lines:
            for line in lines:
                if any(issue in line for issue in (b"uncaptured error:", b"XPC_ERROR_CONNECTION_INTERRUPTED", b"agents: renderer failed:")):
                    raise ComparisonError("GPU rejected a command. Discarding this run. Check the worker log.")
                if b"Metal interrupted agent pipeline compilation" in line:
                    raise ComparisonError("Renderer switched to compact agent lighting. Register both sides with --compact.")
    try:
        raw = bench_ab.load_run(str(folder))
    except SystemExit as exc:
        raise ComparisonError("Expected one completed JSON report per run") from exc
    # City reports can be tens of megabytes. Retain only data needed for comparison.
    segments = []
    for seg in raw["segments"]:
        total = seg["budget"]["frame_total_ms"]
        if not all(math.isfinite(total[k]) and total[k] > 0 for k in ("median", "p95", "max")):
            raise ComparisonError("Invalid frame timing")
        route = {k: seg.get(k) for k in ("camera_path", "frames_measured", "pace", "warmup_frames", "realtime_camera")}
        segments.append(dict(name=seg["name"], route=route, gpu_serial_ms=seg.get("gpu_serial_ms"),
                             cpu_encode_submit_ms=seg["cpu_encode_submit_ms"],
                             cpu_streaming_pump_ms=seg.get("cpu_streaming_pump_ms"),
                             budget=dict(frame_total_ms=total, budget_ms=seg["budget"].get("budget_ms"),
                                         frame_total_definition=seg["budget"].get("frame_total_definition"))))
    return dict(_path=folder.name, settings=raw["settings"], adapter=raw["adapter"], look=raw["look"],
                segments=segments, memory={k: raw.get("vram_bytes", {}).get(k) for k in MEMORY})


def compare(runs, expected=None):
    a, b = (runs[side] for side in SIDES)
    if len(a) < 2 or len(b) < 2:
        raise ComparisonError("Need two complete runs per side")
    paths = [s["name"] for s in a[0]["segments"]]
    if not paths or len(paths) != len(set(paths)) or (expected and set(paths) != set(expected)):
        raise ComparisonError("Missing, extra or duplicate benchmark paths")
    routes = {seg["name"]: seg["route"] for seg in a[0]["segments"]}
    for side in (a, b):
        for i, run in enumerate(side):
            names = [seg["name"] for seg in run["segments"]]
            if not names or len(set(names)) != len(names) or not set(names) <= set(paths) or (i < 2 and names != paths):
                raise ComparisonError("Mismatched benchmark paths")
            if any(s["route"] != routes[s["name"]] for s in run["segments"]):
                raise ComparisonError("Mismatched camera path or frame counts")
            if run["adapter"] != a[0]["adapter"]:
                raise ComparisonError("Mismatched GPU adapter or driver")
    summary = bench_ab.compare(a, b)
    if summary["mismatches"]:
        raise ComparisonError("Incompatible settings for " + ", ".join(m.split(" differs")[0] for m in summary["mismatches"]))
    for key in ("quality", "vsync", "present", "fov_y_deg", "near_m", "far_m"):
        if any(r["settings"].get(key) != a[0]["settings"].get(key) for r in a + b):
            raise ComparisonError(f"Mismatched {key}")
    for row in summary["segments"]:
        row["runs"] = {}
        for side in SIDES:
            frames = []
            for run in runs[side]:
                seg = next((s for s in run["segments"] if s["name"] == row["segment"]), None)
                if seg:
                    stats = seg["budget"]["frame_total_ms"]
                    frames.append(dict(run=run["_path"], median_ms=stats["median"], p95_ms=stats["p95"],
                                       max_ms=stats["max"], fps_at_median_ms=round(1000 / stats["median"], 2)))
            row["runs"][side] = frames
    incomplete = any(row.get("needs_rerun") or any(not row[k] or row[k]["noise"] is None for k in ("cpu", "gpu"))
                     for row in summary["segments"])
    settings = a[0]["settings"]
    summary.update(comparison="inconclusive" if incomplete else "measured",
                   note="Relative timing only. FPS is derived from median frame cost. Absolute budgets require idle verification.",
                   settings={k: settings.get(k) for k in ("width", "height", "msaa", "quality")},
                   adapter=a[0]["adapter"].get("name"),
                   vram_bytes={run["_path"]: run["memory"] for run in a + b})
    json.dumps(summary, allow_nan=False)
    return summary


def import_runs(folder):
    runs = {}
    for side in SIDES:
        dirs = [folder / f"{side}-1", folder / f"{side}-2"]
        dirs += sorted(path for path in folder.glob(f"{side}-retry[0-9]*") if path.is_dir())
        runs[side] = [load(d) for d in dirs]
    return compare(runs)

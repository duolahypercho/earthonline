"""One on-demand CPU snapshot, restricted to engine tools in known checkouts."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from . import health, release


def directories(pids):
    if not pids:
        return {}
    if sys.platform == "darwin":
        output = subprocess.run(["lsof", "-nP", "-a", "-p", ",".join(map(str, pids)), "-d", "cwd", "-Fpn"],
                                capture_output=True, text=True, timeout=2, errors="replace")
        result = {}
        pid = None
        for line in output.stdout.splitlines():
            if line.startswith("p") and line[1:].isdigit():
                pid = int(line[1:])
            elif line.startswith("n/") and pid in pids:
                result[pid] = Path(line[1:])
        return result
    result = {}
    for pid in pids:
        try:
            result[pid] = Path(os.readlink(f"/proc/{pid}/cwd"))
        except OSError:
            continue  # exited or inaccessible
    return result


def snapshot(report):
    # comm, never args or environments. Never infer a worktree from a process
    # name alone, and keep the shared game's CPU separate from its callers.
    names = health.session_names(report)
    if report.get("engine"):
        names[report["engine"]] = "Shared engine"
    roots = {Path(root): label for root, label in names.items()}
    game_pid = report.get("game_pid")
    if not roots and not game_pid:
        return dict(state="unavailable", usage=[])
    try:
        listing = subprocess.check_output(["ps", "-xww", "-o", "pid=,ppid=,pcpu=,comm="],
                                          text=True, errors="replace", timeout=2)
        candidates = {}
        for pid, _, cpu, executable in release.ps_rows(listing):
            name = Path(executable).name
            if pid == game_pid:
                if release.GPU_NAME.fullmatch(name):
                    candidates[pid] = (name, cpu)
            elif cpu > 0 and (name in {"cargo", "rustc", "ld", "rust-lld", "clang", "Blender", "blender"}
                              or release.GPU_NAME.fullmatch(name)):
                candidates[pid] = (name, cpu)
        paths = directories(candidates.keys() - {game_pid})
    except (OSError, subprocess.SubprocessError):
        return dict(state="unavailable", usage=[])
    totals = {}
    for pid, (name, cpu) in candidates.items():
        if pid == game_pid:
            session = "Shared engine"
        elif pid in paths:
            directory = paths[pid]
            session = next((roots[p] for p in (directory, *directory.parents) if p in roots), None)
            if not session:
                continue
        else:
            continue
        row = totals.setdefault(session, dict(session=session, cpu_pct=0, processes={}))
        row["cpu_pct"] = round(row["cpu_pct"] + cpu, 1)
        row["processes"][name] = row["processes"].get(name, 0) + 1
    return dict(state="partial" if candidates.keys() - {game_pid} - paths.keys() else "sampled",
                usage=sorted(totals.values(), key=lambda r: -r["cpu_pct"]))

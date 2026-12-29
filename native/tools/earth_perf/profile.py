"""Measure a live layer's reversible GPU inputs without rebuilding or editing the checkout."""
from __future__ import annotations

from functools import lru_cache
import json
import os
import re
import tempfile

from . import ab

SHADERS = "live shader subset"
TOGGLE = "feature off vs live"
TOGGLE_CALL = re.compile(rb'\btoggle_bool\(\s*"([a-zA-Z0-9_.-]+)"\s*,')


def inputs(engine, root):
    """Only take exclusive edits. Another layer's sources stay identical on both sides."""
    others = {name for key, item in engine.layers.items() if key != root for name in item.files}
    shaders, switches = {}, set()
    for name in sorted(engine.layers[root].files):
        if name in others or name not in engine.live:
            continue
        old, live = engine.originals[name], engine.live[name]
        if not live or old == live:
            continue
        if name.startswith(ab.SHADERS) and name.endswith(".wgsl") and old is not None:
            shaders[name] = old
        elif name.endswith(".rs"):
            switches.update(set(TOGGLE_CALL.findall(live)) - set(TOGGLE_CALL.findall(old or b"")))
    return shaders, sorted(s.decode() for s in switches)


def subset(engine, root, segments, rounds):
    """Caller holds the shared join lock. This never removes files or swaps Rust."""
    shaders, switches = inputs(engine, root)
    if not shaders and len(switches) != 1:
        return None
    from .sync import digest
    label = "sync-gpu-" + digest(root.encode())[:10]
    if shaders:
        job = ab.submit_snapshot(engine.home, label, shaders, {}, segments, rounds=rounds)
        job["inputs"] = sorted(shaders)
        return job, SHADERS
    # The game reports an unused toggle. Never force an inactive feature on.
    job = ab.submit(engine.home, dict(name=label, base=dict(toggles={switches[0]: False}),
                                      captures=False, segments=segments, rounds=rounds))
    job["inputs"] = switches
    return job, TOGGLE


def record_path(home, root):
    from .sync import digest
    return home / "sync" / "profiles" / (digest(root.encode()) + ".json")


def identity(report):
    return [report["revision"], report["game_pid"], report["watcher"]]


def submit(home, branch):
    """Allow a new adapter to diagnose a running older watcher, once per revision."""
    from . import sync_client
    from .sync import Integration

    with ab.Lock(home, say=lambda _: None):
        report = sync_client.live_status(home)
        if report.get("state") != "watching" or (home / "sync/restart.active").exists():
            raise ValueError("Wait for the watcher to finish applying or measuring edits.")
        roots = [r for r, item in report["sessions"].items()
                 if r == branch or (branch != "detached" and item["branch"] == branch)]
        if len(roots) != 1 or report["sessions"][roots[0]]["state"] != "live":
            raise ValueError("Choose one live branch or its exact worktree from earth_sync_status.")
        root = roots[0]
        prior = report.get("profiles", {}).get(root) or report.get("benchmarks", {}).get(root)
        if prior and prior.get("comparison") in (SHADERS, TOGGLE) and prior["state"] != "failed":
            return prior
        engine = Integration(home, report["baseline"])
        if engine.revision != report["revision"] or engine.journal.exists() or root not in engine.layers:
            raise ValueError("Worktrees changed. Refresh earth_sync_status.")
        engine.connect()
        if engine.host[0] != report["game_pid"]:
            raise ValueError("The shared engine restarted. Refresh earth_sync_status.")
        pair = subset(engine, root, report["segments"], report["rounds"])
        if not pair:
            raise ValueError("No exclusive reversible shader edits or unique added lab toggle. Check the full session comparison.")
        job, mode = pair
        entry = dict(identity=identity(report), job=job["job"], state="queued", comparison=mode, inputs=job["inputs"])
        path = record_path(home, root)
        path.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
            json.dump(entry, out)
        os.replace(out.name, path)
        return entry


@lru_cache(maxsize=16)
def completed(home, job):
    # An engine result is immutable once renamed into place.
    return ab.status(home, job)


def current(home, report):
    """Never carry evidence over a restart, new composition or rejected save."""
    found = {}
    if not (home / "sync/profiles").is_dir():
        return found
    for root, item in report.get("sessions", {}).items():
        if item["state"] != "live":
            continue
        try:
            entry = json.loads(record_path(home, root).read_text())
            job = entry["job"]
            if entry["identity"] != identity(report) or not ab.NAME.fullmatch(job):
                continue
            if (home / "ab/out" / job / "result.json").is_file():
                entry.update(completed(home, job))
            found[root] = entry
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return found

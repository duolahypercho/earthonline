"""One writer for the shared checkout. Coalesce saves before submitting A/B work."""
from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import threading
import time

from . import ab, discovery, game, health, profile, restart
from .sync import Integration, digest, read_file, save, vehicle_files

ERRORS = (ValueError, OSError, subprocess.SubprocessError)


class Monitor:
    def __init__(self, engine, segments, rounds=2, quiet=5):
        self.engine, self.segments, self.rounds, self.quiet = engine, segments, rounds, quiet
        self.observed = {}
        self.rejected = {}
        self.deferred = {}
        self.actor = os.urandom(16).hex()
        self.next_check = 0
        self.notes = []
        self.results = {}
        self.pending = []
        self.needs_layout = set()
        self.active = None
        self.due = 0
        self.archived = False
        self.harness = {name: digest(read_file(engine.tree / name))
                        for name in ("native/eo-app/src/bench.rs", "native/eo-app/src/bench/lab.rs")}

    def publish(self, state, **more):
        current = self.engine
        items = {}
        for root in sorted(self.observed.keys() | current.layers.keys()):
            accepted = current.layers.get(root)
            seen = self.observed.get(root)
            item = seen or accepted
            error = item.error or self.rejected.get(root, "") or self.deferred.get(root, "")
            if root in self.deferred:
                label = "deferred"
            elif error:
                label = "blocked"
            elif seen != accepted and (accepted or item.files):
                label = "pending"
            elif accepted:
                label = "live"
            else:
                label = "skipped" if item.skipped else "idle"
            files = {}
            for name in sorted(item.files.keys() | (accepted.files.keys() if accepted else set())):
                last = accepted.files.get(name) if accepted else None
                files[name] = dict(state="accepted" if last and item.files.get(name) == last else label,
                                   active=last is not None)
            files.update({name: dict(state="skipped", active=False) for name in item.skipped})
            items[root] = dict(branch=item.branch, since=item.since, head=item.head, dirty=item.dirty,
                               files=files, error=error, state=label,
                               live_files=sorted(accepted.files) if accepted else [],
                               observed_files=sorted(item.files), skipped=item.skipped)
        report = dict(
            state=state, watcher=os.getpid(), updated=time.time(), baseline=current.baseline,
            engine=str(current.tree), game_pid=current.host[0] if current.host else None,
            revision=current.revision, sessions=items, notes=self.notes, benchmarks=self.results,
            last_restart=current.last_restart, restart_reason=current.restart_reason,
            segments=self.segments, rounds=self.rounds, harness_sha256=self.harness, **more)
        from .sessions import version
        report["selection"] = version(current.state)
        verified = read_file(current.state / "verified.json")
        if verified:
            import json
            report["verified"] = json.loads(verified)["commit"]
        report["health"] = health.worktrees(report)
        if self.results and not self.archived and not self.pending and self.active is None and state == "watching":
            history = current.state / "reports"
            history.mkdir(exist_ok=True)
            save(history / f"{current.revision}.json", report)
            self.archived = True
        save(current.state / "status.json", report)

    def schedule(self):
        self.needs_layout.clear()
        self.pending = [None, *sorted(self.engine.layers)] if self.engine.layers else []
        self.results = {root or "combined": dict(state="pending") for root in self.pending}
        self.due = time.monotonic() + self.quiet
        self.active = None
        self.archived = False

    def benchmark(self):
        if not self.pending or time.monotonic() < self.due:
            return
        root = self.pending.pop(0)
        key = root or "combined"
        if (root and len(self.engine.layers) == 1 and "job" in self.results["combined"]
                and not (self.results["combined"]["comparison"].startswith("combined timing only")
                         and any(profile.inputs(self.engine, root)))):
            # Identical inputs, including the assigned worktree. Reuse the measured run.
            session = dict(self.results["combined"])
            if session["comparison"].startswith("combined timing only"):
                session["comparison"] = session["comparison"].replace("combined timing", "session timing", 1)
                for metric in ("gpu", "cpu_main_thread"):
                    if metric in session:
                        session[metric] = {path: dict(session_ms=timing["combined_ms"])
                                           for path, timing in session[metric].items()}
            self.results[key] = session
            return
        self.results[key] = dict(state="preparing")
        self.publish("benchmarking")
        try:
            job, comparison = self.engine.submit(root, self.segments, self.rounds)
            self.results[key] = dict(state="queued", job=job["job"], comparison=comparison)
            if job.get("inputs"):
                self.results[key]["inputs"] = job["inputs"]
            if job.get("coverage_warning"):
                self.results[key]["warnings"] = [job["coverage_warning"]]
            self.active = key
        except ERRORS as exc:
            self.results[key] = dict(state="not measured", error=str(exc))
            if isinstance(exc, ab.RestartRequired) and root and len(self.engine.layers) == 2:
                self.needs_layout.add(key)
                self.reuse_session_timing()

    def reuse_session_timing(self):
        """With A and B, 'combined without B' is exactly A. Either may finish first."""
        for key in tuple(self.needs_layout):
            other, = self.engine.layers.keys() - {key}
            sample = self.results[other]
            if sample.get("comparison") != "combined without session vs combined" or sample["state"] != "ready":
                continue
            result = dict(state="ready", job=sample["job"], comparison="session timing only (Rust layout changed)",
                          warnings=[self.results[key]["error"], "Measured on the base side of the other worktree's comparison.",
                                    *sample.get("warnings", [])[1:]])
            for metric in ("gpu", "cpu_main_thread"):
                if metric in sample:
                    result[metric] = {path: dict(session_ms=t["base_ms"]) for path, t in sample[metric].items()}
            self.results[key] = result
            self.needs_layout.remove(key)

    def collect(self):
        if self.active is None:
            return
        entry = self.results[self.active]
        try:
            report = ab.status(self.engine.home, entry["job"])
            if report["state"] in ("queued", "running", "restarting"):
                return
            if report["state"] == "ready" and not report.get("gpu"):
                report["state"] = "not measured"
            if entry["comparison"].startswith("combined timing only"):
                # This is the real combined scene timed twice. A delta would only be noise.
                for key in ("gpu", "cpu_main_thread"):
                    for path, timing in report.get(key, {}).items():
                        report[key][path] = dict(combined_ms=timing["new_ms"])
            elif entry["comparison"].startswith("session timing only"):
                for key in ("gpu", "cpu_main_thread"):
                    for path, timing in report.get(key, {}).items():
                        report[key][path] = dict(session_ms=timing["base_ms"])
            if entry.get("warnings"):
                report["warnings"] = entry["warnings"] + report.get("warnings", [])
            entry.update(report)
        except ERRORS as exc:
            entry.update(state="failed", error=str(exc))
        self.active = None
        self.reuse_session_timing()

    def integrate(self, edits):
        layers = dict(self.engine.layers)
        affected = {name for root in edits if root in layers for name in layers[root].files}
        for root, item in edits.items():
            if item and item.files:
                layers[root] = item
            else:
                layers.pop(root, None)
        self.publish("applying", applying=sorted(edits))
        self.engine.on_restart = lambda reason, built: self.publish(
            "restarting", applying=sorted(edits), reason=reason, build_s=round(built, 2))
        try:
            self.notes = self.engine.apply(layers)
        except restart.Deferred as exc:
            self.deferred.update({root: str(exc) for root in edits})
            self.next_check = time.monotonic() + 3
            return
        except ERRORS as exc:
            if self.engine.journal.exists():
                raise
            if len(edits) == 1:
                self.rejected[next(iter(edits))] = str(exc)
                return
            # A bad save must not hold up other sessions. Try withdrawals first.
            for root, item in sorted(edits.items(), key=lambda pair: bool(pair[1] and pair[1].files)):
                self.integrate({root: item})
            return
        # Retry conflicts when another author changes the same file. An unrelated
        # save should never repeat a costly build that failed on a different file.
        for root, item in edits.items():
            self.rejected.pop(root, None)
            if item:
                affected.update(item.files)
        for root in list(self.rejected):
            if root in self.observed and affected.intersection(self.observed[root].files):
                self.rejected.pop(root)
        self.schedule()

    def tick(self, observed):
        previous, self.observed = self.observed, observed
        if self.engine.connect():
            with ab.Lock(self.engine.home):
                self.engine.promote(vehicle_files(self.engine.live))
            self.schedule()
        request = self.engine.state / "retry"
        if request.exists() and self.active is None:
            request.unlink()
            self.rejected.clear()
            self.deferred.clear()
            self.schedule()
        self.collect()
        if self.deferred and self.active is None and time.monotonic() >= self.next_check:
            self.next_check = time.monotonic() + 3
            if not restart.blocked(game.request(self.engine.home, self.actor, "earth_status", {})):
                self.deferred.clear()
        edits = {}
        for root in sorted(observed.keys() | self.engine.layers.keys() | self.rejected.keys()):
            item = observed.get(root)
            if previous.get(root) != item:
                self.rejected.pop(root, None)
                self.deferred.pop(root, None)
                self.due = time.monotonic() + self.quiet
                continue
            if root in self.deferred or root in self.rejected or (item and item.error):
                continue
            desired = item if item and item.files else None
            if self.engine.layers.get(root) != desired:
                edits[root] = desired
        if edits and self.active is None:
            self.integrate(edits)
        elif self.active is None and observed == previous:
            self.benchmark()
        self.engine.prune()
        self.publish("benchmarking" if self.active is not None else "watching")


def watch(home, repo, segments, rounds):
    state = home / "sync"
    engine = state / "engine"
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    with (state / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        baseline = ab.git(engine, "rev-parse", "HEAD").decode().strip()
        if engine.resolve() != engine or ab.git(engine, "branch", "--show-current").strip():
            raise ValueError("Sync needs its own detached engine checkout")
        source = discovery.Discovery(repo, engine, baseline, state)
        monitor = Monitor(Integration(home, baseline), segments, rounds)
        try:
            while not stop.is_set():
                try:
                    if (state / "promotion.json").exists():
                        stop.wait(1)
                        continue
                    pin = (state / "baseline").read_text().strip()
                    if pin != baseline:
                        if ab.git(engine, "rev-parse", "HEAD").decode().strip() != pin:
                            raise ValueError("Managed tree changed without a verified pin")
                        source = discovery.Discovery(repo, engine, pin, state)
                        monitor = Monitor(Integration(home, pin), segments, rounds)
                        baseline = pin
                    observed = source.scan()
                    monitor.engine.selection = source.selection
                    monitor.tick(observed)
                except ERRORS as exc:
                    monitor.publish("waiting", error=str(exc))
                stop.wait(1)
        finally:
            monitor.publish("offline")

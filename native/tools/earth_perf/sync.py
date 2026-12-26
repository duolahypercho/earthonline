"""Integrate worktrees in the shared game. Source checkouts are read-only.

Each input is a diff from its own merge base. Always compose from the pinned
commit, even for undo. Only the difference from the last good composition is
sent to the running game. All A/B sides refer to those same frozen bytes.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from . import ab, discovery, game, hot, resident


def write(path, data):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save(path, value):
    write(path, json.dumps(value, sort_keys=True).encode())


def digest(data):
    return hashlib.sha256(data).hexdigest() if data is not None else None


def checked(tree, name):
    if not discovery.supported(name):
        raise ValueError(f"Unsupported live file {name}")
    path = tree / name
    if ".." in Path(name).parts or path.resolve() != path:
        raise ValueError(f"Unsafe live file {name}")
    return path


def source_files(files):
    return {n: v for n, v in files.items() if not n.endswith(".glb")}


def vehicle_files(files):
    return {n: v for n, v in files.items() if n.endswith(".glb")}


def changes(before, after, originals):
    plan = {}
    for name in sorted(before.keys() | after.keys()):
        a, b = before.get(name, originals[name]), after.get(name, originals[name])
        if a != b:
            plan[name] = (a, b)
    return plan


def compose(home, originals, layers):
    """Three-way merge across worktrees. Never silently choose a winner."""
    result = {}
    for root in sorted(layers):
        for name, (ancestor, edit) in layers[root].files.items():
            original = originals[name]
            current = result.get(name, original)
            if current == edit or ancestor == edit:
                continue
            if current == ancestor:
                value = edit
            elif None in (ancestor, current, edit) or name.endswith(".glb"):
                raise ValueError(f"Conflicting add, removal or binary edit to {name} in {root}")
            else:
                value = ab.merge(home, current, ancestor, edit, name)
            if value == original:
                result.pop(name, None)
            else:
                result[name] = value
    return result


def read_file(path):
    return path.read_bytes() if path.is_file() else None


def recover(home, engine):
    """Before a boot, undo an interrupted swap or temporary A/B side build."""
    state = home / "sync"
    journal = state / "transaction.json"
    if not journal.exists():
        return
    record = json.loads(journal.read_text())
    accepted = state / "accepted.json"
    if digest(read_file(accepted)) == record["previous"]:
        restore = {}
        for name, (old, *allowed) in record["paths"].items():
            path = checked(engine, name)
            current = digest(read_file(path))
            if current == old:
                continue
            if current not in allowed:
                raise ValueError(f"Unexpected edit during recovery: {path}")
            data = (state / "blobs" / old).read_bytes() if old else None
            if digest(data) != old:
                raise ValueError(f"Damaged saved copy of {path}")
            restore[name] = (None, data)
        ab.put(engine, restore, 1)
    journal.unlink()


class Integration:
    def __init__(self, home, baseline):
        self.home, self.baseline = home, baseline
        self.state = home / "sync"
        self.tree = self.state / "engine"
        self.blobs = self.state / "blobs"
        self.blobs.mkdir(exist_ok=True)
        self.accepted = self.state / "accepted.json"
        self.journal = self.state / "transaction.json"
        self.originals = {}
        self.layers = {}
        self.restart_reason = ""
        self.last_restart = None
        self.previous_module = {}
        self.on_restart = None
        if self.accepted.exists():
            record = json.loads(self.accepted.read_text())
            self.restart_reason = record.get("restart_reason", "")
            self.last_restart = record.get("last_restart")
            if record["baseline"] != baseline:
                raise ValueError("Saved session inputs belong to a different engine commit")
            for root, info in record["sessions"].items():
                files = {n: tuple(self.load(key) for key in pair) for n, pair in info["files"].items()}
                self.layers[root] = discovery.Snapshot(branch=info["branch"], since=info["since"], files=files,
                                                       skipped=info["skipped"])
                self.remember(files)
        self.live = compose(home, self.originals, self.layers)
        self.revision = digest(read_file(self.accepted)) or baseline
        self.host = None
        self.vehicles = {}

    def load(self, key):
        if key is None:
            return None
        data = (self.blobs / key).read_bytes()
        if digest(data) != key:
            raise ValueError("Damaged worktree snapshot")
        return data

    def freeze(self, data):
        key = digest(data)
        if key and not (self.blobs / key).exists():
            write(self.blobs / key, data)
        return key

    def remember(self, files):
        missing = sorted(files.keys() - self.originals.keys())
        for name in missing:
            checked(self.tree, name)
        self.originals.update(discovery.originals(self.tree, self.baseline, missing))
        for name in vehicle_files(files):
            if self.originals[name] is None or files[name][1] is None:
                raise ValueError(f"Only replacement vehicles can be swapped live: {name}")

    def checkpoint(self, layers):
        sessions = {}
        for root, item in layers.items():
            files = {n: [self.freeze(b) for b in pair] for n, pair in item.files.items()}
            sessions[root] = dict(branch=item.branch, since=item.since, skipped=item.skipped, files=files)
        save(self.accepted, dict(baseline=self.baseline, sessions=sessions,
                                 restart_reason=self.restart_reason, last_restart=self.last_restart))
        self.revision = digest(self.accepted.read_bytes())

    def protect(self, *sides):
        if self.journal.exists():
            raise ValueError("Incomplete engine transaction. Restart the managed engine for recovery.")
        paths = {}
        for side in sides:
            for name, data in source_files(side).items():
                old = self.live.get(name, self.originals[name])
                if read_file(checked(self.tree, name)) != old:
                    raise ValueError(f"Outside edit in managed engine: {name}")
                paths.setdefault(name, [self.freeze(old)]).append(digest(data))
        save(self.journal, dict(previous=digest(read_file(self.accepted)), paths=paths))

    def build_with_recovery(self, repo, source, build):
        """Refresh one previously accepted input before a game can start.

        The launcher holds both exclusive leases. A failed build or an
        interrupted write follows the watcher's usual rollback path.
        """
        source = Path(source).absolute()
        if source.resolve(strict=True) != source or not source.is_file():
            raise ValueError("Expected an existing worktree file without symbolic links")
        owners = [(root, item, name) for root, item in self.layers.items()
                  for name in item.files if Path(root) / name == source]
        if len(owners) != 1 or not source.name.endswith((".rs", ".wgsl")):
            raise ValueError("Only an accepted Rust or shader input can be refreshed")
        root, item, name = owners[0]
        if Path(root) == self.tree or dict(discovery.worktrees(repo)).get(root, (None,))[0] != item.branch:
            raise ValueError("The original worktree or branch is no longer registered")
        ancestor, previous = item.files[name]
        if previous is None or discovery.originals(repo, item.since, [name])[name] != ancestor:
            raise ValueError("The original source snapshot is unavailable")
        data = checked(Path(root), name).read_bytes()
        if data == previous:
            return build()
        files = dict(item.files)
        files[name] = (ancestor, data)
        updated = dict(self.layers)
        updated[root] = discovery.Snapshot(item.branch, item.since, files, item.skipped)
        target = compose(self.home, self.originals, updated)
        plan = changes(self.live, target, self.originals)
        if set(plan) != {name}:
            raise ValueError("Recovery must change exactly one source in the shared build")
        print(f"Refreshing {name} from {item.branch} for startup", flush=True)
        self.protect({name: plan[name][1]})
        try:
            ab.put(self.tree, plan, 1)
            build()
            if read_file(checked(self.tree, name)) != plan[name][1]:
                raise ValueError("Shared source changed during the build")
            self.checkpoint(updated)
            self.live, self.layers = target, updated
        finally:
            recover(self.home, self.tree)

    def connect(self, expected=None):
        status, source = ab.engine(self.home)
        if source.resolve() != self.tree / "native":
            raise ValueError("Another engine owns the game. Sync waits for the managed checkout.")
        if not hot.ready(self.home):
            raise ValueError("Waiting for the engine's live patch runtime")
        # The lab derives "started" from two clock reads on every status update.
        identity = (status["pid"], (game.launch_id(self.home) or {}).get("launch"))
        if self.host != identity:
            if (self.home / "ab/hold").exists():
                raise ValueError("Waiting for the supervisor to restore the scene")
            if ab.git(self.tree, "rev-parse", "HEAD").decode().strip() != self.baseline:
                raise ValueError("Managed engine moved from its pinned commit")
            for name, data in source_files(self.live if expected is None else expected).items():
                if read_file(checked(self.tree, name)) != data:
                    raise ValueError(f"Live files differ from last accepted snapshot: {name}")
            self.host = identity
            self.vehicles = {}
            return True
        return False

    def promote(self, vehicles):
        plan = changes(self.vehicles, vehicles, self.originals)
        if not plan:
            return
        desired = {n: vehicles.get(n, self.originals[n]) for n in self.vehicles.keys() | vehicles.keys()}
        queued = ab.submit_snapshot(self.home, "sync-vehicles", {}, desired, ["kit_street"],
                                    timing=False, keep_new=True)
        answer = ab.status(self.home, queued["job"], 400)
        if answer["state"] != "ready" or not answer.get("kept"):
            raise ValueError(f"Vehicle swap failed: {answer}")
        self.vehicles = vehicles

    def apply(self, layers):
        for item in layers.values():
            self.remember(item.files)
        target = compose(self.home, self.originals, layers)
        plan = source_files(changes(self.live, target, self.originals))
        with ab.Lock(self.home):
            self.connect()
            self.protect({n: pair[1] for n, pair in plan.items()})
            try:
                answer = ab.apply_plan(self.home, self.tree / "native", plan, restart=True,
                                       on_restart=self.on_restart) if plan else {}
                try:
                    if answer.get("restarted"):
                        self.connect(expected=target)
                    self.promote(vehicle_files(target))
                except Exception:
                    if plan:
                        undo = {name: (b, a) for name, (a, b) in plan.items()}
                        ab.apply_plan(self.home, self.tree / "native", undo, restart=True)
                    raise
                if answer.get("restarted"):
                    self.restart_reason = answer["restart_reason"]
                    self.last_restart = dict(answer["restoration"], build_s=answer["build_s"])
                if not any(n.endswith(".rs") for n in target):
                    self.restart_reason = ""
                self.checkpoint(layers)
                self.previous_module = {
                    name: pair[0] for name, pair in plan.items()
                    if answer.get("resident") and name in resident.SOURCES and pair[0] is not None
                }
                self.live, self.layers = target, layers
            finally:
                if all(read_file(checked(self.tree, n)) == self.live.get(n, self.originals[n]) for n in plan):
                    self.journal.unlink(missing_ok=True)
        return answer.get("notes", [])

    def prune(self):
        """Keep exactly the blobs needed to restore the last successful save."""
        if self.journal.exists() or not self.accepted.exists():
            return
        record = json.loads(self.accepted.read_text())
        keep = {key for item in record["sessions"].values() for pair in item["files"].values() for key in pair}
        for path in self.blobs.iterdir():
            if len(path.name) == 64 and path.name not in keep:
                path.unlink(missing_ok=True)

    def _queue_sides(self, root, base, new, segments, rounds):
        label = digest(root.encode())[:10] if root else "combined"
        self.protect(base, new)
        try:
            return ab.submit_snapshot(self.home, f"sync-{label}", base, new, segments, rounds=rounds)
        finally:
            if all(read_file(checked(self.tree, n)) == self.live.get(n, self.originals[n])
                   for n in source_files({**base, **new})):
                self.journal.unlink(missing_ok=True)

    def submit(self, root, segments, rounds):
        """Use the pin when both sides can run in this world, otherwise keep its layout fixed."""
        with ab.Lock(self.home):
            if self.connect():
                raise ValueError("Engine restarted during comparison")
            single = self.live if root is None else compose(self.home, self.originals, {root: self.layers[root]})
            if not single:
                raise ValueError("Identical to the pinned commit")
            base = {n: self.originals[n] for n in self.live.keys() | single.keys()}
            mixed = vehicle_files(base) and source_files(base)
            reason = self.restart_reason
            if not (mixed or reason):
                new = {n: pair[1] for n, pair in changes(self.live, single, self.originals).items()}
                new.update({n: single.get(n, b) for n, b in vehicle_files(base).items()})
                try:
                    job = self._queue_sides(root, base, new, segments, rounds)
                    return job, "pinned vs session" if root else "pinned vs combined"
                except ab.RestartRequired as exc:
                    # The running binary may have loaded an old checkpoint without a layout marker.
                    # Do not rebuild the same impossible reverse side for every remaining session.
                    reason = str(exc)
                    if self.journal.exists():
                        raise
                    if root is None:
                        self.restart_reason = reason

            why = "Rust layout changed" if reason else "mixed vehicle and pipeline changes"
            warning = f"Pinned comparison unavailable. {reason or why}."
            if root is None:
                if self.previous_module:
                    # An old pin may predate the entire module. Keep the host
                    # fixed and label the two independent CPU replay inputs.
                    job = self._queue_sides(root, self.previous_module, {}, segments, rounds)
                    job["coverage_warning"] = warning + " GPU timing uses the live world. CPU replay compares the preceding gameplay generation to the new one."
                    return job, f"combined timing only ({why})"
                job = ab.submit(self.home, dict(name="sync-combined", null_test=True, captures=False,
                                                segments=segments, rounds=rounds))
                job["coverage_warning"] = warning + " Both runs time the live combined world."
                return job, f"combined timing only ({why})"

            # Hold every other session fixed. Undoing the only source of a new layout
            # would require restarting the game just to run the old side.
            rest = {r: item for r, item in self.layers.items() if r != root}
            without = compose(self.home, self.originals, rest)
            base = {n: pair[1] for n, pair in changes(self.live, without, self.originals).items()}
            new = {n: self.live.get(n, self.originals[n]) for n in vehicle_files(base)}
            try:
                if reason and any(n.endswith(".rs") for n in base) and not any(n.endswith(".rs") for n in without):
                    raise ab.RestartRequired(reason)
                job = self._queue_sides(root, base, new, segments, rounds)
            except ab.RestartRequired as exc:
                if len(rest) == 1 or self.journal.exists():
                    # The other session's comparison already draws this one alone.
                    raise ab.RestartRequired(f"Removing this session requires a restart. {exc}") from exc
                # Keep the layout owner, take out every other session instead.
                # This can still fail if a second session also changed the layout.
                base = {n: pair[1] for n, pair in changes(self.live, single, self.originals).items()}
                new = {n: self.live.get(n, self.originals[n]) for n in vehicle_files(base)}
                job = self._queue_sides(root, base, new, segments, rounds)
                job["coverage_warning"] = warning + " The base side times this worktree alone."
                return job, "session timing only (Rust layout changed)"
            job["coverage_warning"] = warning + " The delta includes interactions with other live sessions."
            return job, "combined without session vs combined"

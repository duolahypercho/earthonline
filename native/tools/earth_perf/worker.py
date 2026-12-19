"""Owner-side A/B runs. The stdio tool surface cannot invoke the worker or supply paths."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

from . import ab, game, release, reports, store, telemetry


def status(home, live=None):
    """Describe the shared host and the release schedule independently."""
    if live is None or live.get("state") == "offline":
        try:
            host, source = ab.engine(home)
        except (ValueError, KeyError, TypeError, OSError):
            live = live or dict(state="offline", start="Run tools/one_engine.sh from native/")
        else:
            live = dict(state="live", game_pid=host["pid"], source=str(source))
    return dict(live, release=release.summary())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(root):
    """Identify the actual executable separately from the source checkout beside it."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)

    head = git("rev-parse", "HEAD").decode().strip()
    tracked = git("diff", "--no-ext-diff", "--name-only", "-z", "HEAD", "--", "native", "public")
    added = git("ls-files", "-z", "--others", "--exclude-standard", "--", "native", "public")
    changes = hashlib.sha256()
    for name in sorted(set((tracked + added).split(b"\0")) - {b""}):
        path = root / os.fsdecode(name)
        value = sha256(path) if path.is_file() else "missing"
        changes.update(name + b"\0" + value.encode())
    return dict(checkout=head, dirty_sha256=changes.hexdigest() if tracked or added else None,
                executable_sha256=sha256(root / "native/target/release/eo-app"))


def register(db, name, base, new, without, paths, size, compact=False):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("Give the case a short alphanumeric name")
    if without and not re.fullmatch(r"no-[a-z0-9-]+", without):
        raise ValueError("Supply a no-feature switch without leading dashes")
    if compact and without and "--" + without in game.COMPACT:
        raise ValueError("That feature is already off on both compact runs")
    roots = {"base": str(base.resolve()), "new": str(new.resolve())}
    builds = {side: identity(Path(root)) for side, root in roots.items()}
    if not without and builds["base"] == builds["new"]:
        raise ValueError("Select different builds or a switch to disable on the base side")
    spec = dict(roots=roots, builds=builds, without=without, segments=paths or release.STANDARD_PATHS,
                size=size, look="play", rounds=2, switches=game.COMPACT if compact else [])
    return store.register(db, name, spec)


def run_case(db, home, job, spec, lock):
    """One GPU child at a time, using the same comparison and disturbance rules as bench_ab."""
    runs = {side: [] for side in reports.SIDES}
    width, height = spec["size"]
    wrapper = shlex.split(os.environ.get("EO_RUN_WRAPPER", ""))
    out = home / "runs" / job

    def draw(side, number, paths):
        root = Path(spec["roots"][side])
        if identity(root) != spec["builds"][side]:
            raise reports.ComparisonError("Build or checkout changed since registration. Register the current inputs again.")
        if telemetry.read(db, home, "performance.live", {})["state"] == "live":
            raise reports.ComparisonError("Play resumed during comparison. Retry when the GPU is free.")
        label = f"{side}-{number}"
        if not store.update(db, job, "running", label):
            return False
        dest = out / label
        dest.mkdir(parents=True)
        cmd = wrapper + [str(root / "native/target/release/eo-app"), "--bench", "--play-look",
                         "--width", str(width), "--height", str(height), "--segments", ",".join(paths)]
        cmd.extend(spec.get("switches", []))
        if side == "base" and spec["without"]:
            cmd.append("--" + spec["without"])
        cmd.extend(["--out", str(dest), "--label", label])
        env = release.run_env(os.environ, root)
        if spec.get("switches"):
            env["EO_COMPACT_AGENT_PIPELINES"] = "1"
        if os.environ.get("EO_GPU_GATE"):
            env["EO_GPU_GATE"] = os.environ["EO_GPU_GATE"]
        # Keep the dispatch lock held if the worker exits before its child.
        with (out / f"{label}.log").open("wb") as log:
            subprocess.run(cmd, cwd=root / "native", env=env, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT, check=True, pass_fds=(lock.fileno(),))
        if identity(root) != spec["builds"][side]:
            raise reports.ComparisonError("Build or checkout changed during measurement. Discard the partial comparison.")
        report = reports.load(dest)
        if [report["settings"][k] for k in ("width", "height")] != [width, height]:
            raise reports.ComparisonError("Requested resolution missing from report")
        if sorted(s["name"] for s in report["segments"]) != sorted(paths):
            raise reports.ComparisonError("Requested paths missing from report")
        runs[side].append(report)
        return True

    paths = spec["segments"]
    for side, n in (("base", 1), ("new", 1), ("new", 2), ("base", 2)):
        if not draw(side, n, paths):
            return None
    result = reports.compare(runs, paths)
    for retry in (1, 2):
        again = [s["segment"] for s in result["segments"] if s.get("needs_rerun")]
        if not again:
            break
        for side in (("new", "base") if retry == 1 else ("base", "new")):
            if not draw(side, f"retry{retry}", again):
                return None
        result = reports.compare(runs, paths)
    return result


def drain(db, home):
    """Drain only work already queued when the owner starts this worker."""
    with (home / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (home / "game.lock").open("a") as game_lock:
            try:
                fcntl.flock(game_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("Game running. Remaining jobs stay queued.", file=sys.stderr)
                return 2
            return drain_locked(db, home, game_lock)


def drain_locked(db, home, lock):
    with db:
        db.execute("UPDATE jobs SET state='failed', progress='worker interrupted', updated=? WHERE state='running'",
                   (time.time(),))
    pending = db.execute("SELECT id, spec FROM jobs WHERE state='queued' ORDER BY rowid").fetchall()
    failures = 0
    for row in pending:
        if telemetry.read(db, home, "performance.live", {})["state"] == "live":
            print("Active game telemetry. Remaining jobs stay queued.", file=sys.stderr)
            return 2
        job = row["id"]
        with db:
            if not db.execute("UPDATE jobs SET state='running', updated=? WHERE id=? AND state='queued'",
                              (time.time(), job)).rowcount:
                continue
        try:
            current = db.execute("""SELECT 1 FROM jobs JOIN cases USING(name, signature)
                                    WHERE jobs.id=?""", (job,)).fetchone()
            if not current:
                raise reports.ComparisonError("Case replaced since submission. Refresh benchmark.list.")
            result = run_case(db, home, job, json.loads(row["spec"]), lock)
            if result:
                store.update(db, job, "done", "complete", result)
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            print(f"{job}: {exc}", file=sys.stderr)
            reason = str(exc) if isinstance(exc, reports.ComparisonError) else f"{type(exc).__name__}. See local worker log."
            store.update(db, job, "failed", reason)
            failures += 1
    return int(bool(failures))


def watch(db, home):
    """Optional owner process. Sleep in the kernel until work arrives."""
    path = home / "dispatch.sock"
    with (home / "dispatch.lock").open("a") as lock, socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as wake:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.is_socket():
            path.unlink()
        wake.bind(str(path))
        try:
            print("Earth benchmark worker ready", flush=True)
            while True:
                try:
                    deferred = drain(db, home) == 2
                except BlockingIOError:
                    deferred = True
                if deferred:
                    # Wait outside the database until play releases its lease.
                    with (home / "game.lock").open("a") as lease:
                        fcntl.flock(lease, fcntl.LOCK_EX)
                    if telemetry.read(db, home, "performance.live", {})["state"] == "live":
                        time.sleep(telemetry.STALE_S + 0.1)
                    continue
                wake.recv(1)
        except KeyboardInterrupt:
            return 0
        finally:
            path.unlink(missing_ok=True)

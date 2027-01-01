"""A bounded, read-only projection of the task journal for the native play window."""
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time

from . import store, tasks

FILE = "editor-work.json"


def snapshot(db, repo, now):
    with db:
        db.execute("BEGIN")
        rows = list(tasks.view(db, repo).values())
        activity = db.execute(
            "SELECT seq,stamp,task,actor,action,note FROM task_events "
            "WHERE repo=? AND action NOT IN ('seed','add') ORDER BY seq DESC LIMIT 32",
            (repo,)).fetchall()
    # Keep busy work and review failures visible even with a large catalogue.
    priority = {"active": 0, "review": 1, "blocked": 2, "expired": 3, "ready": 4, "waiting": 5}
    rows.sort(key=lambda r: (priority.get(r["state"], 6), -r["seq"]))
    selected = []
    for r in rows[:512]:
        files = [p for lease in r["leases"] for kind, p in lease["writes"] if kind == "file"]
        selected.append(dict(id=r["id"][:48], title=r["title"][:128], state=r["state"],
                             actor=(r["assignee"] or "")[:80], seq=r["seq"], stamp=r["stamp"],
                             note=(r["note"] or r["goal"])[:250], files=[s[:120] for s in files[:3]],
                             count=len(files), waits=r["waiting"][:6]))
    return dict(version=1, time=now, total=len(rows), tasks=selected,
                activity=[dict(seq=r["seq"], task=r["task"], actor=r["actor"][:80],
                               action=r["action"], note=r["note"][:250], stamp=r["stamp"])
                          for r in activity])


def publish(home, payload):
    dest = Path(home) / FILE
    fd, tmp = tempfile.mkstemp(dir=home, prefix=".editor-work-")
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(payload, out, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        os.replace(tmp, dest)
    finally:
        Path(tmp).unlink(missing_ok=True)


@contextmanager
def writer(home):
    """Only one dashboard or supervisor publishes to this performance home."""
    import fcntl
    with (Path(home) / ".editor-work.lock").open("a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def serve(home, repo, stopped):
    while not stopped.is_set():
        with writer(home) as acquired:
            if acquired:
                return run(home, repo, stopped)
        stopped.wait(2)


def run(home, repo, stopped):
    # This runs off the game thread. Data-version observes commits from other
    # Codex and Claude processes. Refresh expiry and liveness on quiet boards.
    with closing(store.connect(home)) as db:
        version, refresh = None, 0
        while not stopped.is_set():
            try:
                current = db.execute("PRAGMA data_version").fetchone()[0]
                if current != version or time.monotonic() >= refresh:
                    publish(home, snapshot(db, repo, time.time()))
                    version, refresh = current, time.monotonic() + 5
            except (OSError, sqlite3.Error, ValueError):
                version = None
            stopped.wait(1)


@contextmanager
def active(home, repo):
    stop, thread = start(home, repo)
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2)


def start(home, repo):
    stop = threading.Event()
    thread = threading.Thread(target=serve, args=(home, repo, stop), name="editor-work", daemon=True)
    thread.start()
    return stop, thread

"""Shared local queue. SQLite serializes admission, never a build or GPU run."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import secrets
import socket
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS feed (
    singleton INTEGER PRIMARY KEY, file TEXT, size INTEGER, modified INTEGER,
    session TEXT, pos INTEGER, tail BLOB, elapsed REAL
);
CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT, tag TEXT, elapsed REAL, seen REAL, data TEXT
);
CREATE TABLE IF NOT EXISTS cases (
    name TEXT PRIMARY KEY, signature TEXT, spec TEXT
);
CREATE TABLE IF NOT EXISTS checkpoints (
    name TEXT PRIMARY KEY, revision TEXT, created REAL, snapshot TEXT
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, name TEXT, signature TEXT, spec TEXT, state TEXT,
    created REAL, updated REAL, progress TEXT, result TEXT
);
CREATE TABLE IF NOT EXISTS subscriptions (
    ticket TEXT PRIMARY KEY, job TEXT REFERENCES jobs(id) ON DELETE CASCADE, actor TEXT,
    UNIQUE(job, actor)
);
CREATE TABLE IF NOT EXISTS work_claims (
    id INTEGER PRIMARY KEY AUTOINCREMENT, repo TEXT, root TEXT, branch TEXT, head TEXT,
    task TEXT, actor TEXT, created REAL, expires REAL, released REAL, proposal TEXT
);
CREATE INDEX IF NOT EXISTS work_by_repo ON work_claims(repo, released, expires);
CREATE TABLE IF NOT EXISTS task_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, repo TEXT NOT NULL, task TEXT NOT NULL,
    stamp REAL NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL, note TEXT NOT NULL,
    record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS task_history ON task_events(repo,task,seq);
CREATE UNIQUE INDEX IF NOT EXISTS active ON jobs(signature) WHERE state IN ('queued', 'running');
"""


def connect(home: Path):
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = home.lstat()
    if home.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("Use a private, owner-only state directory (mode 0700)")
    db = sqlite3.connect(home / "performance.sqlite", timeout=5)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    # Serialize the first-time migration, including a burst of new MCP clients.
    with (home / "init.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)
    return db


def register(db, name, spec):
    data = json.dumps(spec, sort_keys=True)
    digest = hashlib.sha256(data.encode()).hexdigest()
    with db:
        db.execute("REPLACE INTO cases VALUES (?, ?, ?)", (name, digest, data))
    return digest


def checkpoints(db):
    return [dict(row) for row in db.execute(
        "SELECT name, revision, created FROM checkpoints ORDER BY created DESC")]


def checkpoint(db, name, revision, values):
    if not name.isascii() or not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Use letters, digits, hyphens or underscores for a checkpoint")
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM checkpoints WHERE name=?", (name,)).fetchone():
            raise ValueError("That checkpoint already exists. Choose another name.")
        encoded = json.dumps(values, allow_nan=False, separators=(",", ":"))
        if len(encoded) > 512 * 1024:
            raise ValueError("Scene exceeds the 512 KiB checkpoint limit")
        db.execute("INSERT INTO checkpoints VALUES (?,?,?,?)", (name, revision, time.time(), encoded))
        db.execute("DELETE FROM checkpoints WHERE rowid IN (SELECT rowid FROM checkpoints ORDER BY rowid DESC LIMIT -1 OFFSET 64)")
    return dict(name=name, revision=revision, fields=len(values))


def restore_patch(db, name, values):
    row = db.execute("SELECT snapshot FROM checkpoints WHERE name=?", (name,)).fetchone()
    if not row:
        raise ValueError("Unknown or expired checkpoint")
    prior = json.loads(row[0])
    delta = {k: v for k, v in prior.items() if values.get(k) != v}
    for k in values.keys() - prior.keys():
        if k.startswith(("object.", "light.")) or (k.startswith("vehicle.") and ".parts." in k):
            delta[k] = None
    if len(delta) > 128:
        raise ValueError("Restore exceeds 128 changed fields. No changes applied.")
    return delta


def notify_worker(home):
    # The database is authoritative, including when dispatch is offline.
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as wake:
        wake.setblocking(False)
        try:
            wake.sendto(b"+", str(home / "dispatch.sock"))
        except OSError:
            pass


def public_spec(spec):
    return {key: value for key, value in json.loads(spec).items() if key != "roots"}


def catalog(db):
    cases = [dict(name=r["name"], signature=r["signature"], **public_spec(r["spec"]))
             for r in db.execute("SELECT * FROM cases ORDER BY name")]
    recent = [dict(row) for row in db.execute(
        "SELECT id, name, signature, state, updated FROM jobs ORDER BY rowid DESC LIMIT 32")]
    return dict(cases=cases, recent=recent, execution="Owner-dispatched worker only")


def create(db, name, signature, spec, result=None):
    job = secrets.token_hex(12)
    now = time.time()
    db.execute("INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
               (job, name, signature, spec, "done" if result else "queued", now, now,
                "imported" if result else "waiting for worker", json.dumps(result, allow_nan=False) if result else None))
    db.execute("""DELETE FROM jobs WHERE rowid IN (
        SELECT rowid FROM jobs WHERE state IN ('done','cancelled','failed') ORDER BY rowid DESC LIMIT -1 OFFSET 128
    )""")
    return job


def submit(db, name, signature, actor, reuse_seconds=0):
    with db:
        db.execute("BEGIN IMMEDIATE")
        case = db.execute("SELECT * FROM cases WHERE name=?", (name,)).fetchone()
        if not case or signature != case["signature"]:
            raise ValueError("Unknown or changed case. Refresh benchmark.list")
        active = db.execute("SELECT id FROM jobs WHERE signature=? AND state IN ('queued','running')",
                            (signature,)).fetchone()
        if active:
            job = active["id"]
        else:
            if reuse_seconds:
                previous = db.execute("""SELECT id, result FROM jobs WHERE signature=? AND state='done'
                                         AND updated>=? ORDER BY updated DESC LIMIT 1""",
                                      (signature, time.time() - reuse_seconds)).fetchone()
                if previous and json.loads(previous["result"])["comparison"] == "measured":
                    return dict(status(db, previous["id"]), reused=True)
            if db.execute("SELECT count(*) FROM jobs WHERE state='queued'").fetchone()[0] >= 64:
                raise ValueError("Queue full. Retry after a job finishes")
            job = create(db, name, signature, case["spec"])
        db.execute("INSERT OR IGNORE INTO subscriptions VALUES (?, ?, ?)", (secrets.token_hex(16), job, actor))
        ticket = db.execute("SELECT ticket FROM subscriptions WHERE job=? AND actor=?", (job, actor)).fetchone()[0]
        return dict(status(db, job), ticket=ticket, shared=bool(active))


def status(db, job, results=False):
    row = db.execute("""SELECT *, (SELECT count(*) FROM subscriptions WHERE job=j.id) AS subscribers,
        (SELECT count(*) FROM jobs WHERE rowid<j.rowid AND state IN ('queued','running')) AS ahead
        FROM jobs j WHERE id=?""", (job,)).fetchone()
    if not row:
        raise ValueError("Unknown or expired job")
    info = {k: row[k] for k in ("id", "name", "state", "signature", "created", "updated", "progress", "subscribers")}
    if row["state"] == "queued":
        info["ahead"] = row["ahead"]
    if results:
        info["inputs"] = public_spec(row["spec"])
        info["result"] = json.loads(row["result"]) if row["result"] else None
    return info


def cancel(db, job, ticket):
    with db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("DELETE FROM subscriptions WHERE job=? AND ticket=?", (job, ticket)).rowcount:
            raise ValueError("No active subscription with that ticket")
        if not status(db, job)["subscribers"]:
            db.execute("""UPDATE jobs SET state='cancelled', progress='no subscribers', updated=?
                          WHERE id=? AND state IN ('queued','running')""", (time.time(), job))
        return status(db, job)


def update(db, job, state, progress, result=None):
    with db:
        return db.execute("""UPDATE jobs SET state=?, progress=?, updated=?, result=?
                             WHERE id=? AND state='running'""",
                          (state, progress, time.time(), json.dumps(result, allow_nan=False) if result else None,
                           job)).rowcount == 1

"""Read eo-app's opt-in --perf-log once across stdio clients. Never return raw log lines."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import sqlite3
import time
from pathlib import Path

HISTORY = 512
MAX_BYTES = 128 * 1024
STALE_S = 5
LINE = re.compile(r"^\+\s*(\d+\.\d+)s \[PERF:(CPU|GPU|CONFIG|WINDOW|HITCH|SLOW)\] (.*)$")
CPU = re.compile(
    r"n=(\d+) fps=([\d.]+) wall_ms\(min/med/max\)=([\d.]+)/([\d.]+)/([\d.]+) "
    r"present_wait\(med/max\)=([\d.]+)/([\d.]+) cpu_work\(med/max\)=([\d.]+)/([\d.]+)"
)
GPU = re.compile(
    r"n=(\d+) skip=(\d+) gpu_tot\(min/med/max\)=([\d.]+)/([\d.]+)/([\d.]+) "
    r"serial_sum\(min/med\)=([\d.]+)/([\d.]+) gap_med=([\d.]+)"
)


def pairs(text):
    return {k: float(v) for k, v in re.findall(r"(?:^| )([a-zA-Z0-9_.-]{1,50})=([\d.]+)(?= |$)", text)}


def parse(line):
    match = LINE.match(line)
    if not match:
        return None
    elapsed, tag, body = match.groups()
    if tag == "CPU" and (m := CPU.match(body)):
        n, fps, low, med, high, wait, wait_max, work, work_max = m.groups()
        data = dict(frames=int(n), fps=float(fps), wall_ms=dict(min=float(low), median=float(med),
                    max=float(high)), present_wait_ms=float(wait), present_max_ms=float(wait_max),
                    work_ms=float(work), work_max_ms=float(work_max))
        if p := re.search(r"\bwall_p95_ms=([\d.]+)", body):
            data["wall_ms"]["p95"] = float(p[1])
        if h := re.search(r"\bhitches=(\d+)", body):
            data["hitches"] = int(h[1])
        if phases := re.search(r"avg_phases=\[(.*?)\]", body):
            data["avg_phases_ms"] = pairs(phases[1])
    elif tag == "GPU" and (m := GPU.match(body)):
        n, skipped, low, med, high, serial_min, serial, gap = m.groups()
        data = dict(frames=int(n), skipped=int(skipped),
                    total_ms=dict(min=float(low), median=float(med), max=float(high)),
                    serial_median_ms=float(serial), serial_min_ms=float(serial_min), gap_ms=float(gap))
        # Per-pass timestamp intervals may overlap. The serial ranking
        # below instead shows successive end times on one median frame.
        detail = body[m.end():].partition("top_serial=")[0]
        direct = {}
        if early := re.search(r"early\(min/med\)=[\d.]+/([\d.]+)(?= |$)", detail):
            direct["city"] = float(early[1])
        names = {"pyr": "pyramid_late_cull", "late": "late_city",
                 "water": "water_and_glass", "ao": "ao", "post": "post"}
        direct.update({names[k]: v for k, v in pairs(detail).items() if k in names})
        if direct:
            data["direct_median_ms"] = direct
        if top := re.search(r"top_serial=\[(.*?)\]", body):
            passes, _, lights = top[1].partition(" | lx:")
            data.update(top_serial_ms=pairs(passes), lighting_ms=pairs(lights))
    elif tag == "HITCH" and (m := re.match(r"frame=(\d+) wall=([\d.]+)ms", body)):
        data = dict(frame=int(m[1]), wall_ms=float(m[2]))
    elif tag == "SLOW" and body.startswith("{"):
        # the game's own record of a slow place (--slow-spots)
        data = json.loads(body)
    elif tag in ("CONFIG", "WINDOW"):
        data = dict(re.findall(r"(?:^| )(mode|size|quality|timestamps|msaa|res|vsync|present|play_look)=([\w.-]+)", body))
        if not data:
            return None
    else:
        return None
    return tag.lower(), float(elapsed), data


def refresh(db: sqlite3.Connection, path: Path):
    """A short write transaction advances one common cursor, including after rotation."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    key = f"{stat.st_dev}:{stat.st_ino}"
    version = (key, stat.st_size, stat.st_mtime_ns)
    last = db.execute("SELECT file, size, modified, session FROM feed").fetchone()
    if last and tuple(last[:3]) == version:
        return last[3]

    # Block on one kernel lock on a cache miss. Waiting readers recheck the
    # cursor without competing for SQLite's write transaction or its busy timer.
    with (path.parent / "feed.lock").open("a") as lock, db:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return ingest(db, path)


def ingest(db, path):
    with path.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        key = f"{stat.st_dev}:{stat.st_ino}"
        last = db.execute("SELECT file, size, modified, session, pos, tail, elapsed FROM feed").fetchone()
        if last and tuple(last[:3]) == (key, stat.st_size, stat.st_mtime_ns):
            return last[3]
        db.execute("BEGIN IMMEDIATE")
        pos = last["pos"] if last else 0
        stream.seek(max(0, pos - 64))
        tail = hashlib.sha256(stream.read(min(pos, 64))).digest()
        rotated = not last or key != last["file"] or stat.st_size < pos or tail != last["tail"]
        if rotated or stat.st_size - pos > MAX_BYTES:
            pos = max(0, stat.st_size - MAX_BYTES)
            db.execute("DELETE FROM samples")
            session, elapsed = secrets.token_hex(8), 0.0
        else:
            session, elapsed = last["session"], last["elapsed"]
        stream.seek(pos)
        chunk = stream.read(stat.st_size - pos)
        complete = chunk[:chunk.rfind(b"\n") + 1]
        pos += len(complete)
        for line in complete.splitlines():
            if len(line) > 8192:
                continue
            try:
                sample = parse(line.decode("utf-8", "replace"))
                if sample is None:
                    continue
                tag, stamp, fields = sample
                encoded = json.dumps(fields, allow_nan=False)
                if not math.isfinite(stamp):
                    continue
            except ValueError:
                continue
            if tag == "config" or stamp + 1 < elapsed:
                db.execute("DELETE FROM samples")
                session = secrets.token_hex(8)
            elapsed = stamp
            db.execute("INSERT INTO samples(tag, elapsed, seen, data) VALUES (?, ?, ?, ?)",
                       (tag, stamp, stat.st_mtime, encoded))
        db.execute("DELETE FROM samples WHERE id <= (SELECT max(id) FROM samples) - ?", (HISTORY,))
        stream.seek(max(0, pos - 64))
        tail = hashlib.sha256(stream.read(min(pos, 64))).digest()
        db.execute("REPLACE INTO feed VALUES (1, ?, ?, ?, ?, ?, ?, ?)",
                   (key, stat.st_size, stat.st_mtime_ns, session, pos, tail, elapsed))
        return session


def unpack(row):
    return dict(id=row["id"], elapsed_s=row["elapsed"], tag=row["tag"], **json.loads(row["data"]))


def read(db, home, tool, args):
    if not refresh(db, home / "play.log"):
        return {"state": "unavailable", "reason": "No play.log. Enable --perf-log on the game to share samples."}
    with db:
        db.execute("BEGIN")
        feed = db.execute("SELECT * FROM feed").fetchone()
        age = max(0, time.time() - feed["modified"] / 1e9)
        latest = {}
        for row in db.execute("SELECT * FROM samples WHERE id IN (SELECT max(id) FROM samples GROUP BY tag)"):
            sample = unpack(row)
            # A partial line or an unrelated shader message cannot refresh old FPS.
            sample["age_s"] = round(max(time.time() - row["seen"], age + feed["elapsed"] - row["elapsed"], 0), 3)
            latest[row["tag"]] = sample
        state = "waiting"
        tags = {"performance.cpu_timings": ("cpu",), "performance.gpu_passes": ("gpu",)}
        ages = [latest[t]["age_s"] for t in tags.get(tool, ("cpu", "gpu")) if t in latest]
        if ages:
            state = "live" if min(ages) <= STALE_S else "stale"
        result = dict(state=state, session=feed["session"], source="eo-app --perf-log", stale_after_s=STALE_S)
        if tool == "performance.live":
            fresh = [tag for tag in ("cpu", "gpu") if tag in latest and latest[tag]["age_s"] <= STALE_S]
            result["fresh_intervals"] = fresh
            if "cpu" in fresh and "gpu" not in fresh:
                result["warning"] = ("CPU frame pacing only. No recent GPU timings. Check earth_logs and "
                                     "earth_frame before reporting rendered FPS.")
        if tool == "performance.history":
            after = args.get("after", 0)
            limit = args.get("limit", 20)
            start = db.execute("SELECT min(id) FROM samples").fetchone()[0]
            rows = db.execute("SELECT * FROM samples WHERE id > ? ORDER BY id LIMIT ?", (after, limit))
            samples = [unpack(r) for r in rows]
            result.update(samples=samples, next=samples[-1]["id"] if samples else after,
                          gap=bool(after and start and after < start - 1))
        elif tool == "performance.compare":
            ids = args["before"], args["after"]
            rows = {r["id"]: unpack(r) for r in db.execute("SELECT * FROM samples WHERE id IN (?, ?)", ids)}
            if len(rows) != 2 or ids[0] >= ids[1]:
                raise ValueError("Use two distinct retained samples in chronological order")
            a, b = (rows[i] for i in ids)
            if a["tag"] != b["tag"] or a["tag"] not in ("cpu", "gpu"):
                raise ValueError("Choose two CPU or two GPU intervals")
            keys = ("fps", "work_ms") if a["tag"] == "cpu" else ("serial_median_ms", "gap_ms")
            result.update(before=a, after=b, delta={k: round(b[k] - a[k], 4) for k in keys},
                          measurement="Live intervals only. The scene and machine load may differ.")
        else:
            result.update({tag: latest.get(tag) for tag in tags.get(tool, ("cpu", "gpu", "window", "config", "hitch", "slow"))})
        return result

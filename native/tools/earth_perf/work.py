"""Worktree coordination in the existing local performance store.

A reservation controls admission to a proposed change, never a live write or Git.
"""
from __future__ import annotations

from contextlib import closing
import json
import math
import re
import sqlite3
import time

from . import discovery

LAYER = "eo-scoped-settings/1"


def repository(root):
    return str(discovery.Discovery._common(root))


def distinct(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key}")
        result[key] = value
    return result


def load_layer(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=distinct)


def scope_parts(scope):
    """Restrict the local proposal route to explicit object and building targets."""
    parts = scope.split("@")
    kinds = tuple(part.partition("/")[0] for part in parts)
    if kinds not in (("object",), ("building",), ("asset", "building"), ("material", "building")):
        raise ValueError(f"{scope}: use an object, building, or an asset or material within a building")
    for part in parts:
        ident = part.partition("/")[2]
        if not ident.strip() or ident != ident.strip() or len(ident.encode()) > 200:
            raise ValueError(f"Invalid target: {scope}")
    return kinds


def check_value(p, value):
    def number(x):
        return (type(x) in (int, float) and math.isfinite(x)
                and ("bounds" not in p or p["bounds"][0] <= x <= p["bounds"][1]))

    kind = p["kind"]
    if kind == "number":
        return number(value)
    if kind == "flag":
        return type(value) is bool
    if kind == "numbers" and isinstance(value, list):
        n = len(p.get("value") or [])
        lo, hi = p.get("count", (n, n))
        return lo <= len(value) <= hi and all(map(number, value))
    if kind == "color":
        return isinstance(value, str) and re.fullmatch("#[0-9a-fA-F]{6}", value)
    return (kind == "name" and isinstance(value, str) and bool(value.strip())
            and (not p.get("choices") or value in p["choices"]))


def fields(layer, settings):
    """Validate descriptors. The native loader still validates scene IDs and coupled constraints."""
    if (not isinstance(layer, dict) or layer.get("schema") != LAYER
            or set(layer) - {"schema", "at", "about"} or not isinstance(layer.get("at"), dict)
            or not layer["at"] or not isinstance(layer.get("about", ""), str)):
        raise ValueError("Expected a nonempty scoped settings layer")
    result = []
    for target, edits in layer["at"].items():
        kinds = scope_parts(target)
        if not isinstance(edits, dict) or not edits:
            raise ValueError(f"No fields at {target}")
        for key, value in edits.items():
            p = settings.get(key)
            if not p:
                raise ValueError(f"Unknown setting: {key}")
            for kind in kinds:
                if kind not in p["scopes"] and not (kind == "building" and "place" in p["scopes"]):
                    raise ValueError(f"{key} cannot be set at {target}")
            if not check_value(p, value):
                raise ValueError(f"{key}: check type, range and choices")
            result.append((target, key))
    return sorted(result)


def template(layer, targets, settings):
    fields(layer, settings)
    if len(layer["at"]) != 1 or not targets or len(set(targets)) != len(targets):
        raise ValueError("Use a single source target and distinct destination targets")
    source, = layer["at"]
    if any(scope_parts(t) != scope_parts(source) for t in targets):
        raise ValueError("Keep the source scope kind when applying a template")
    out = dict(schema=LAYER, at={t: dict(layer["at"][source]) for t in targets})
    fields(out, settings)
    return out


def active(db, repo, now, history=False):
    query = "SELECT * FROM work_claims WHERE repo = ?"
    args = (repo,)
    if not history:
        query += " AND released IS NULL AND expires > ?"
        args += (now,)
    for row in db.execute(query + " ORDER BY id DESC", args):
        state = "released" if row["released"] is not None else "expired" if row["expires"] <= now else "active"
        yield dict(id=row["id"], task=row["task"], actor=row["actor"], branch=row["branch"],
                   root=row["root"], head=row["head"], expires=row["expires"], state=state,
                   created=row["created"], released=row["released"], **json.loads(row["proposal"]))


def summary(home, root):
    """Session reads must also work before the first reservation or during an upgrade."""
    path = home / "performance.sqlite"
    if not path.is_file():
        return []
    if path.is_symlink() or home.is_symlink():
        raise ValueError("Refusing redirected work store")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='work_claims'").fetchone():
            return []
        return [{k: v for k, v in row.items() if k not in ("root", "layer")}
                for row in active(db, repository(root), time.time())]


def reserve(db, repo, root, branch, head, task, actor, proposal, seconds):
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM task_events WHERE repo=? AND task=? LIMIT 1", (repo, task)).fetchone():
            raise ValueError("Use tasks claim for a tracked task")
        return reserve_locked(db, repo, root, branch, head, task, actor, proposal, seconds)


def reserve_locked(db, repo, root, branch, head, task, actor, proposal, seconds):
    """The caller owns the write transaction, including any task assignment."""
    if not task.strip() or not actor.strip() or seconds <= 0:
        raise ValueError("Name a task, an actor and a positive lease duration")
    encoded = json.dumps(proposal, sort_keys=True, allow_nan=False)
    normalized = json.loads(encoded)
    now = time.time()
    wanted = set(map(tuple, proposal["writes"]))
    if not wanted:
        raise ValueError("At least one write is required")
    related = []
    for other in active(db, repo, now):
        common = wanted.intersection(map(tuple, other["writes"]))
        if common:
            if (other["root"], other["actor"], other["task"], other["head"]) == (root, actor, task, head):
                if all(other[k] == normalized[k] for k in proposal):
                    return dict(id=other["id"], expires=other["expires"], reused=True)
            raise ValueError(f"{sorted(common)} reserved by {other['actor']} on {other['task']} "
                             f"(claim {other['id']}). Coordinate or keep a private alternative.")
        if set(other["uses"]) & set(proposal["uses"]):
            related.append(other["id"])
    cursor = db.execute("""INSERT INTO work_claims
        (repo, root, branch, head, task, actor, created, expires, proposal)
        VALUES (?,?,?,?,?,?,?,?,?)""", (repo, root, branch, head, task, actor, now, now + seconds, encoded))
    return dict(id=cursor.lastrowid, expires=now + seconds, related=related, reused=False)


def update(db, repo, root, claim, seconds=None):
    with db:
        db.execute("BEGIN IMMEDIATE")
        now = time.time()
        tracked = db.execute("""SELECT 1 FROM work_claims w JOIN task_events t
            ON t.repo=w.repo AND t.task=w.task WHERE w.repo=? AND w.id=? LIMIT 1""", (repo, claim))
        if tracked.fetchone():
            raise ValueError("Update the tracked task with tasks progress or tasks release")
        column = "released" if seconds is None else "expires"
        changed = db.execute(f"""UPDATE work_claims SET {column} = ?
            WHERE repo = ? AND root = ? AND id = ? AND released IS NULL AND expires > ?""",
                             (now + (seconds or 0), repo, root, claim, now))
        if not changed.rowcount:
            raise ValueError("Expired, released or foreign reservation")
        return {"id": claim, column: now + (seconds or 0)}


def compose(db, repo, ids, settings):
    """Produce a detached preview from named active proposals. Never mutate the live project."""
    proposals = {row["id"]: row for row in active(db, repo, time.time())}
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Select distinct active claims")
    result = dict(schema=LAYER, at={})
    for ident in ids:
        row = proposals.get(ident)
        if not row or not row.get("layer"):
            raise ValueError(f"Claim {ident} is not an active layer")
        layer = row["layer"]
        for target, key in fields(layer, settings):
            values = result["at"].setdefault(target, {})
            if key in values:
                raise ValueError(f"Two proposals write {target} {key}")
            values[key] = layer["at"][target][key]
    return result

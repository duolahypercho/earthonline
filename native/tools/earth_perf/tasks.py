"""Shared task journal. One serializable transaction per command, no lock during work."""
from __future__ import annotations

import json
import re
import time

from . import work

SATISFIED = {"available", "accepted"}
OPS = ("add", "assign", "claim", "progress", "release", "block", "submit", "accept", "reject", "reopen")


def text(value, label, limit=2000):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"Supply {label} (1–{limit} characters)")
    return value.strip()


def latest(db, repo):
    query = """SELECT e.* FROM task_events e JOIN
        (SELECT max(seq) AS seq FROM task_events WHERE repo=? GROUP BY task) x ON e.seq=x.seq"""
    return {r["task"]: dict(json.loads(r["record"]), seq=r["seq"], stamp=r["stamp"],
                             note=r["note"], by=r["actor"]) for r in db.execute(query, (repo,))}


def history(db, repo, key):
    return [dict(seq=r["seq"], stamp=r["stamp"], actor=r["actor"], action=r["action"],
                 note=r["note"], task=r["task"], record=json.loads(r["record"]))
            for r in db.execute("SELECT * FROM task_events WHERE repo=? AND task=? ORDER BY seq", (repo, key))]


def write(db, repo, row, actor, action, note):
    data = {k: v for k, v in row.items() if k not in ("seq", "stamp", "note", "by", "waiting", "leases")}
    if data["state"] not in ("review", "accepted"):
        data.pop("candidate", None)
        data.pop("evidence", None)
    stamp = time.time()
    seq = db.execute("""INSERT INTO task_events (repo,task,stamp,actor,action,note,record)
                        VALUES (?,?,?,?,?,?,?)""", (repo, row["id"], stamp, actor, action, note,
                                                     json.dumps(data, allow_nan=False))).lastrowid
    return dict(data, seq=seq, stamp=stamp, note=note, by=actor)


def seed(db, ctx, definitions):
    """Import missing definitions only. Other checkouts cannot rewind local decisions."""
    repo = ctx["repo"]
    with db:
        db.execute("BEGIN IMMEDIATE")
        rows = latest(db, repo)
        added = []
        todo = {d["id"]: d for d in definitions if d["id"] not in rows}
        while todo:
            next_rows = [d for d in todo.values() if set(d["needs"]) <= rows.keys()]
            if not next_rows:
                raise ValueError(f"Invalid prerequisites: {sorted(todo)}")
            for item in next_rows:
                row = dict(item, assignee="", claims=[], head=ctx["head"])
                if row["state"] in SATISFIED and any(rows[i]["state"] not in SATISFIED for i in row["needs"]):
                    row["state"] = "open"
                key = row["id"]
                rows[key] = write(db, repo, row, "catalogue", "seed", row.pop("proof", ""))
                del todo[key]
                added.append(key)
        return added


def view(db, repo):
    rows = latest(db, repo)
    leases = {c["id"]: c for c in work.active(db, repo, time.time())}
    for row in rows.values():
        row["waiting"] = [i for i in row["needs"] if rows[i]["state"] not in SATISFIED]
        row["leases"] = [{k: leases[i][k] for k in ("id", "expires", "writes", "uses", "branch", "head")}
                         for i in row["claims"] if i in leases]
        if row["state"] == "active" and (not row["leases"] or len(row["leases"]) != len(row["claims"])):
            row["state"] = "expired"
        if row["state"] == "open":
            row["state"] = "waiting" if row["waiting"] else "ready"
    return rows


def snapshot(db, repo):
    with db:
        db.execute("BEGIN")
        return sorted(view(db, repo).values(), key=lambda r: r["id"])


def end_claims(db, repo, row, now):
    for claim in row["claims"]:
        db.execute("UPDATE work_claims SET released=? WHERE repo=? AND id=? AND released IS NULL",
                   (now, repo, claim))
    row["claims"] = []


def invalidate(db, repo, rows, key, actor, now):
    changed = {key}
    while True:
        more = [r for r in rows.values() if r["id"] not in changed and changed.intersection(r["needs"])]
        if not more:
            return
        for row in more:
            changed.add(row["id"])
            if row["state"] in SATISFIED | {"active", "review", "expired"}:
                end_claims(db, repo, row, now)
                row.update(state="open", assignee="", evidence="")
                write(db, repo, row, actor, "invalidate", f"Recheck after {key} reopened")


def change(db, ctx, op, key, actor, seq, *, title="", goal="", area="Custom", needs=None,
           note="", assignee="", proposal=None, minutes=30):
    key = text(key, "task ID", 48)
    if not re.fullmatch("[A-Z][A-Z0-9_-]*", key) or op not in OPS:
        raise ValueError("Use an uppercase task ID and a supported operation")
    actor = text(actor, "actor", 96)
    repo = ctx["repo"]
    if type(minutes) is not int or not 1 <= minutes <= 1440:
        raise ValueError("Choose 1–1440 minutes")
    if note or op in ("progress", "block", "submit", "accept", "reject", "reopen"):
        note = text(note, "evidence or reason")
    elif not isinstance(note, str):
        raise ValueError("Expected a text note")
    with db:
        db.execute("BEGIN IMMEDIATE")
        now = time.time()
        rows = view(db, repo)
        row = rows.get(key)
        if type(seq) is not int or seq != (row["seq"] if row else 0):
            raise ValueError("Stale task version. Read the latest task before retrying")
        if op == "add":
            if row:
                raise ValueError("Task already exists")
            needs = [] if needs is None else needs
            if (not isinstance(needs, list) or not all(isinstance(i, str) and i in rows for i in needs)
                    or len(set(needs)) != len(needs)):
                raise ValueError("Choose distinct existing prerequisites")
            row = dict(id=key, title=text(title, "title", 160), area=text(area, "area", 60),
                       goal=text(goal, "acceptance check"), needs=needs, assignee="", claims=[],
                       state="open", head=ctx["head"])
            if any(c["task"] == key for c in work.active(db, repo, now)):
                raise ValueError("This ID already has a standalone reservation")
            return write(db, repo, row, actor, op, note)
        if not row:
            raise ValueError("Unknown task")
        state = row["state"]
        owner = row["assignee"]
        if op == "claim" and state in ("ready", "expired"):
            if state == "ready" and owner and owner != actor:
                raise ValueError(f"Assigned to {owner}")
            end_claims(db, repo, row, now)
            previous = [c for c in work.active(db, repo, now) if c["task"] == key]
            if previous:
                if proposal or any((c["actor"], c["root"], c["head"], c["branch"]) !=
                                   (actor, ctx["root"], ctx["head"], ctx["branch"]) for c in previous):
                    raise ValueError("Check existing work claims for this task")
                ids = [c["id"] for c in previous]
            else:
                if not proposal:
                    raise ValueError("Specify files, a scoped layer, or an explicit read-only check")
                claim = work.reserve_locked(db, repo, ctx["root"], ctx["branch"], ctx["head"],
                                            key, actor, proposal, minutes * 60)
                ids = [claim["id"]]
            row.update(assignee=actor, root=ctx["root"], branch=ctx["branch"], head=ctx["head"],
                       state="active", claims=ids, evidence="")
        elif op == "assign" and state in ("ready", "waiting", "expired"):
            end_claims(db, repo, row, now)
            row.update(state="open", assignee=text(assignee, "assignee", 96) if assignee else "")
        elif op in ("progress", "release", "block", "submit") and state == "active":
            if owner != actor or row["root"] != ctx["root"] or row["branch"] != ctx["branch"]:
                raise ValueError("Only the current worker from the claiming worktree may update this task")
            if op == "progress":
                for claim in row["claims"]:
                    db.execute("UPDATE work_claims SET expires=? WHERE repo=? AND id=?",
                               (now + minutes * 60, repo, claim))
            else:
                end_claims(db, repo, row, now)
                if op == "submit":
                    row.update(state="review", evidence=note, candidate=ctx["head"])
                else:
                    row.update(state="blocked" if op == "block" else "open", assignee="")
        elif op in ("accept", "reject") and state == "review":
            if actor.casefold() == owner.casefold():
                raise ValueError("A different reviewer must decide")
            if op == "reject":
                row.update(state="open", assignee="")
            else:
                row["state"] = "accepted"
        elif op == "reopen" and state in SATISFIED | {"blocked", "deferred", "review"}:
            row.update(state="open", assignee="", evidence="")
            invalidate(db, repo, rows, key, actor, now)
        else:
            raise ValueError(f"Cannot {op} {key} while {state}")
        return write(db, repo, row, actor, op, note)

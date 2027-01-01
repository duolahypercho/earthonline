#!/usr/bin/env python3
"""Manage engine work across checkouts, even when the game is offline."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine_inspector as inspector
import engine_work
import engine_production
from earth_perf import discovery, store, tasks, work


def definitions(*, original=False):
    reg = inspector.REG
    board = inspector.board((inspector.ROOT / "Docs/ENGINE-INFRASTRUCTURE-BLUEPRINT.md").read_text())
    items = inspector.read(reg / "migrations.json")["items"]
    switches = {r["feature"] for r in inspector.read(reg / "switches.json")["switches"]}
    inspector.validate(items, inspector.read(reg / "products.json"), switches)
    groups = {"N": "Nanite", "L": "Lumen", "M": "MegaLights", "V": "Virtual shadows"}
    result = []
    for r in board + items:
        key = r["id"]
        state = {"verified": "accepted", "active": "open", "keep-native": "available"}.get(r["state"], r["state"])
        proof = r["evidence"]
        result.append(dict(id=key, title=r["name"].split(" · ", 1)[-1], area=groups.get(key[0], r["owner"]),
                           goal=r.get("verify", r.get("outcome")), needs=r["needs"], state=state,
                           detail=r.get("current", ""), control=r.get("control", ""),
                           proof=" ".join(proof) if isinstance(proof, list) else proof.strip("—")))
    result.extend(engine_production.definitions([row for row in result if row["area"] in groups.values() and row["id"][0] in groups], original=original))
    inspector.unique(result, "id")
    return result


def separate_timing(db, repo, actor):
    """Migrate only unreviewed, unmodified production goals on explicit request."""
    actor = tasks.text(actor, "actor", 96)
    old = {r["id"]: r for r in definitions(original=True)}
    revisions = {r["id"]: r for r in definitions() if r["goal"] != old[r["id"]]["goal"]}
    changed = []
    with db:
        db.execute("BEGIN IMMEDIATE")
        rows = tasks.latest(db, repo)
        for key, new in revisions.items():
            row = rows.get(key)
            if not row or row["goal"] == new["goal"]:
                continue
            first = tasks.history(db, repo, key)[0]
            # The initial shared batch predates seeding. Only its original
            # author can migrate manually created, otherwise identical goals.
            owned = first["action"] == "add" and first["actor"] == actor
            if (row["state"] not in ("open", "active", "blocked")
                    or any(row[f] != old[key][f] for f in ("title", "area", "goal"))
                    or sorted(row["needs"]) != sorted(old[key]["needs"])
                    or not (first["action"] == "seed" or owned)):
                raise ValueError(f"Cannot migrate a customized or reviewed task {key}")
            row["goal"] = new["goal"]
            tasks.write(db, repo, row, actor, "schedule",
                        "Phase 1 checks functional integration. Phase 4 retains the full performance requirements.")
            changed.append(key)
    return changed


def context(root=inspector.ROOT):
    root = Path(root).resolve()
    tree = dict(discovery.worktrees(inspector.ROOT)).get(str(root))
    if not tree:
        raise ValueError("Run from a registered Earth checkout")
    return dict(repo=work.repository(inspector.ROOT), root=str(root), branch=tree[0], head=tree[1])


def listing(db, repo, state="", actor="", area=""):
    rows = tasks.snapshot(db, repo)
    counts = Counter(t["state"] for t in rows)
    return dict(counts=counts, tasks=[t for t in rows if (not state or t["state"] == state)
                                      and (not actor or t["assignee"] == actor)
                                      and (not area or t["area"].lower() == area.lower())])


def execute(db, ctx, data):
    if not isinstance(data, dict):
        raise ValueError("Expected a task command")
    d = data.copy()
    op = d.pop("op", "")
    key = d.pop("id", "")
    actor = d.pop("actor", "")
    seq = d.pop("seq", 0)
    if set(d) - {"note", "minutes", "needs", "assignee", "area", "goal", "title", "file", "use",
                 "reason", "route", "read_only", "layer"}:
        raise ValueError("Unexpected task field")
    if op == "claim":
        fields = {k: d.pop(k, None) for k in ("file", "use", "reason", "route", "layer")}
        if d.pop("read_only", False):
            if any(fields.values()):
                raise ValueError("A read-only check cannot reserve files or fields")
            d["proposal"] = dict(writes=[["review", key]], route="review", uses=[])
        elif any(fields.values()):
            if fields["route"] not in (None, "engine", "extension", "project"):
                raise ValueError("Unknown write route")
            for k in ("file", "use"):
                if fields[k] is not None and (not isinstance(fields[k], list)
                                              or not all(isinstance(s, str) for s in fields[k])):
                    raise ValueError("Expected file and capability lists")
            settings = inspector.unique(inspector.settings(), "name")
            d["proposal"] = engine_work.proposal(argparse.Namespace(**fields), settings)
    if set(d) - {"note", "minutes", "needs", "assignee", "area", "goal", "title", "proposal"}:
        raise ValueError("Reserve files only when claiming")
    tasks.change(db, ctx, op, key, actor, seq, **d)
    return next(r for r in tasks.snapshot(db, ctx["repo"]) if r["id"] == key.strip())


def adapter(db, home, actor, name, args):
    identity = "mcp-" + actor
    data = args.copy()
    root = data.pop("worktree", inspector.ROOT)
    if not isinstance(root, (str, Path)):
        raise ValueError("Use a registered worktree path")
    ctx = context(root)
    if name == "earth_task_update":
        if (not discovery.eligible(Path(ctx["root"])) or home / "sync" in Path(ctx["root"]).parents
                or data.get("op") not in ("claim", "progress", "submit", "release", "block")):
            raise ValueError("Unsupported worker operation or worktree")
        return execute(db, ctx, dict(data, actor=identity))
    if not isinstance(data.get("area", ""), str):
        raise ValueError("Expected a text area")
    r = listing(db, ctx["repo"], state=data.get("state", ""), area=data.get("area", ""))
    if "id" in data:
        task = next((t for t in r["tasks"] if t["id"] == data["id"]), None)
        if not task:
            raise ValueError("Unknown task in this selection")
        return dict(actor=identity, task=task, events=tasks.history(db, ctx["repo"], data["id"])[-10:])
    start = data.get("offset", 0)
    if type(start) is not int or start < 0:
        raise ValueError("Expected a nonnegative offset")
    rows = [{k: t[k] for k in ("id", "title", "area", "seq", "state", "waiting", "assignee")}
            for t in r["tasks"][start:start + 32]]
    return dict(actor=identity, counts=r["counts"], tasks=rows,
                next=start + 32 if len(r["tasks"]) > start + 32 else None)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, default=Path(os.environ.get(
        "EO_PERF_HOME", Path.home() / ".cache/earth-online/performance")))
    p.add_argument("--worktree", type=Path, default=inspector.ROOT, help="Registered worker checkout")
    cmds = p.add_subparsers(dest="op", required=True)
    init = cmds.add_parser("init", help="Import missing blueprint and renderer tasks")
    init.add_argument("--separate-timing", metavar="ACTOR", help="Move existing production timing requirements to Phase 4")
    ls = cmds.add_parser("list")
    for arg in ("state", "actor", "area"):
        ls.add_argument("--" + arg, default="")
    ls.add_argument("--json", action="store_true")
    cmds.add_parser("show").add_argument("id")
    cmds.add_parser("serve").add_argument("--port", type=int, default=8766)
    for op in tasks.OPS:
        c = cmds.add_parser(op)
        c.add_argument("id")
        c.add_argument("--actor", required=True)
        c.add_argument("--note", default="")
        if op != "add":
            c.add_argument("--seq", type=int, required=True, help="Version from list or show")
        if op == "add":
            c.add_argument("--title", required=True)
            c.add_argument("--goal", required=True)
            c.add_argument("--area", default="Custom")
            c.add_argument("--needs", action="append")
        if op == "assign":
            c.add_argument("--assignee", required=True)
        if op in ("claim", "progress"):
            c.add_argument("--minutes", type=int, default=30)
        if op == "claim":
            c.add_argument("--read-only", action="store_true")
            c.add_argument("--layer", type=Path)
            c.add_argument("--file", action="append")
            c.add_argument("--route", choices=("engine", "project", "extension"))
            c.add_argument("--use", action="append")
            c.add_argument("--reason")
    return p


def main():
    args = parser().parse_args()
    ctx = context(args.worktree)
    home = args.home.expanduser().absolute()
    if args.op not in ("show", "list") and (not discovery.eligible(Path(ctx["root"]))
                                             or home / "sync" in Path(ctx["root"]).parents):
        raise ValueError("Manage tasks from a developer worktree")
    if args.op == "serve":
        from earth_perf.task_server import serve
        serve(home, args.port, lambda: context(args.worktree), execute)
        return
    with closing(store.connect(home)) as db:
        repo = ctx["repo"]
        if args.op == "init":
            result = dict(imported=tasks.seed(db, ctx, definitions()))
            if args.separate_timing:
                result["rescheduled"] = separate_timing(db, repo, args.separate_timing)
        elif args.op == "list":
            result = listing(db, repo, args.state, args.actor, args.area)
            if not args.json:
                print("   ".join(f"{n} {k}" for k, n in sorted(result["counts"].items())) or "Run tasks init")
                for t in result["tasks"]:
                    print(f'{t["id"]:12} {t["seq"]:5}  {t["state"]:10} {t["assignee"] or "-":16} '
                          f'{t["title"]}  {", ".join(t["waiting"])}')
                return
        elif args.op == "show":
            row = next((r for r in tasks.snapshot(db, repo) if r["id"] == args.id), None)
            if not row:
                raise ValueError("Unknown task")
            result = dict(task=row, events=tasks.history(db, repo, args.id))
        else:
            result = execute(db, ctx, {k: v for k, v in vars(args).items() if k not in ("home", "worktree")})
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (OSError, sqlite3.Error, ValueError) as exc:
        sys.exit(f"engine_tasks: {exc}")

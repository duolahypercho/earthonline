#!/usr/bin/env python3
"""Discover existing capabilities and coordinate edits across registered worktrees."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine_inspector as inspector  # noqa: E402
from earth_perf import discovery, store, work  # noqa: E402


def catalogue(settings):
    """Reuse inspector IDs. No separate feature definitions or defaults."""
    known = {"setting:" + k: dict(scopes=p["scopes"], apply=p["apply"], note=p.get("about"))
             for k, p in settings.items()}
    for row in inspector.read(inspector.REG / "products.json"):
        known["output:" + row["output"]] = row
    for row in inspector.read(inspector.REG / "switches.json")["switches"]:
        known["control:" + row["feature"]] = dict(files=row["files"], issues=row["status"])
    for name in inspector.tracked("native/eo-*/src/*.rs", "native/eo-*/src/*.wgsl", "native/tools/*.py"):
        known["source:" + name] = {}
    return known


def search(known, query):
    words = query.lower().split()
    if not words:
        raise ValueError("Describe the capability to find")
    results = {}
    for key, value in known.items():
        terms = (key + " " + json.dumps(value)).lower().replace("_", "-")
        if all(word.replace("_", "-") in terms for word in words):
            results[key] = value
    return results


def proposal(args, settings):
    if args.layer:
        if args.file or args.use or args.route or args.reason:
            raise ValueError("Claim a layer separately from file changes")
        layer = work.load_layer(args.layer)
        writes = work.fields(layer, settings)
        return dict(route="local", layer=layer, writes=writes, uses=sorted({"setting:" + k for _, k in writes}))
    if not args.file or not args.use or not args.route or not (args.reason or "").strip():
        raise ValueError("File changes require --file, --route, --use from work find, and --reason")
    missing = set(args.use) - catalogue(settings).keys()
    if missing:
        raise ValueError(f"Check work find for existing entries: {sorted(missing)}")
    files = set()
    for name in args.file:
        path = Path(name)
        if (not name or path.is_absolute() or any(p in ("", ".", "..", ".git") for p in name.split("/"))
                or (inspector.ROOT / path).resolve() != inspector.ROOT / path):
            raise ValueError(f"Use a canonical repository-relative path: {name}")
        if args.route == "project" and (name.startswith(("native/eo-", "native/tools/"))
                                        or name in ("native/Cargo.toml", "native/Cargo.lock")):
            raise ValueError("A project content task cannot claim engine sources or defaults")
        files.add(("file", name))
    return dict(route=args.route, writes=sorted(files), uses=sorted(set(args.use)), reason=args.reason)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, default=Path(os.environ.get(
        "EO_PERF_HOME", Path.home() / ".cache/earth-online/performance")))
    commands = p.add_subparsers(dest="action", required=True)
    commands.add_parser("find").add_argument("query")
    commands.add_parser("list").add_argument("--history", action="store_true")
    template = commands.add_parser("template")
    template.add_argument("layer", type=Path)
    template.add_argument("targets", nargs="+")
    claim = commands.add_parser("claim")
    claim.add_argument("task")
    claim.add_argument("--actor", required=True)
    claim.add_argument("--layer", type=Path)
    claim.add_argument("--file", action="append")
    claim.add_argument("--route", choices=("project", "extension", "engine"))
    claim.add_argument("--use", action="append")
    claim.add_argument("--reason")
    commands.add_parser("compose").add_argument("ids", nargs="+", type=int)
    renew = commands.add_parser("renew")
    for op in (renew, commands.add_parser("release")):
        op.add_argument("id", type=int)
    for op in (claim, renew):
        op.add_argument("--minutes", type=int, default=30)
    return p


def run(args):
    settings = inspector.unique(inspector.settings(), "name")
    if args.action == "find":
        return search(catalogue(settings), args.query)
    if args.action == "template":
        return work.template(work.load_layer(args.layer), args.targets, settings)
    root = inspector.ROOT
    repo = work.repository(root)
    home = args.home.expanduser().absolute()
    if args.action in ("claim", "renew") and not 1 <= args.minutes <= 1440:
        raise ValueError("Choose 1–1440 minutes")
    if args.action == "claim":
        entry = proposal(args, settings)
        branch, head = dict(discovery.worktrees(root))[str(root)]
        if not discovery.eligible(root) or home / "sync" in root.parents:
            raise ValueError("Claim from a developer worktree")
    with closing(store.connect(home)) as db:
        if args.action == "claim":
            return work.reserve(db, repo, str(root), branch, head, args.task, args.actor, entry, args.minutes * 60)
        if args.action == "list":
            return list(work.active(db, repo, time.time(), args.history))
        if args.action == "compose":
            return work.compose(db, repo, args.ids, settings)
        seconds = args.minutes * 60 if args.action == "renew" else None
        return work.update(db, repo, str(root), args.id, seconds)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        print(json.dumps(run(parser().parse_args()), indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, OverflowError, sqlite3.Error) as exc:
        sys.exit(f"engine_work: {exc}")

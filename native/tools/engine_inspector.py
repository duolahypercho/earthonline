#!/usr/bin/env python3
"""Build the engine inspection report from the existing censuses. No server or engine writes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import statistics
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from collections import Counter, defaultdict

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
REG = TOOLS / "registry"
sys.path.insert(0, str(TOOLS))
import switch_registry  # noqa: E402


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tracked(*patterns):
    return subprocess.check_output(["git", "ls-files", "-z", "--", *patterns],
                                   cwd=ROOT).decode().strip("\0").split("\0")


def unique(rows, key):
    result = {}
    for row in rows:
        name = row[key]
        if not name or name in result:
            raise ValueError(f"Missing or duplicate {key}: {name}")
        result[name] = row
    return result


def validate(items, products, names):
    tasks = unique(items, "id")
    unique(products, "output")
    for row in products:
        if not row["controls"] or not row["contract"] or not row["quality"]:
            raise ValueError(f"Incomplete contract: {row['output']}")
        missing = set(row["controls"]) - names
        if missing or not (ROOT / row["owner"]).is_file():
            raise ValueError(f"Check owner or controls for {row['output']}: {sorted(missing)}")
    seen = set()

    def visit(key, path):
        if key in seen:
            return
        if key not in tasks or key in path:
            raise ValueError(f"Unknown or cyclic prerequisite: {path + [key]}")
        row = tasks[key]
        if (not re.fullmatch("[NLVM][0-9]{2,}", key) or not row["verify"] or not row["current"]
                or not (ROOT / "native" / row["owner"] / "Cargo.toml").is_file()
                or row["control"] not in names or not row["source"]
                or any(not (ROOT / f).is_file() for f in row["source"])):
            raise ValueError(f"Missing source, control, owner or verification for {key}")
        if row["state"] not in ("open", "active", "blocked", "verified", "keep-native", "deferred"):
            raise ValueError(f"Invalid state for {key}")
        if row["state"] not in ("open", "active") and not any(s.strip() for s in row["evidence"]):
            raise ValueError(f"{key} needs a reason or evidence")
        for dep in row["needs"]:
            visit(dep, path + [key])
            if row["state"] == "verified" and tasks[dep]["state"] not in ("verified", "keep-native"):
                raise ValueError(f"{key} depends on unfinished {dep}")
        seen.add(key)

    for key in tasks:
        visit(key, [])


def board(text):
    """Initial definitions for the local task journal and the offline report."""
    rows = []
    table = text.split("## Implementation board\n", 1)[1].split("\n\n**Start in parallel", 1)[0]
    for line in table.splitlines():
        if not line.startswith("|") or line.startswith(("| ID ", "| ---")):
            continue
        ident, state, owner, deps, title, outcome, proof = [x.strip() for x in line.strip("|").split("|")]
        if not re.fullmatch("B[0-9]{2,}", ident) or not owner or not title or not outcome:
            raise ValueError(f"Malformed task: {line}")
        if state not in ("open", "active", "available", "verified", "blocked", "deferred"):
            raise ValueError(f"Unknown task state: {state}")
        if state in ("available", "verified", "blocked", "deferred") and proof in ("", "—"):
            raise ValueError(f"Task {ident} needs evidence or a reason")
        rows.append(dict(id=ident, name=f"{ident} · {title}", state=state, owner=owner, outcome=outcome,
                         needs=[] if deps == "—" else [x.strip() for x in deps.split(",")],
                         evidence=re.sub(r"\[([^]]+)\]\(([^)]+)\)", r"\1 · \2", proof)))
    by_id = unique(rows, "id")
    pending = set(by_id)
    while pending:
        ready = {key for key in pending if set(by_id[key]["needs"]) <= by_id.keys() - pending}
        if not ready:
            raise ValueError(f"Unknown or cyclic task dependencies: {sorted(pending)}")
        for key in ready:
            row = by_id[key]
            row["waiting"] = [k for k in row["needs"] if by_id[k]["state"] not in ("available", "verified")]
            if row["waiting"] and row["state"] in ("available", "verified"):
                raise ValueError(f"{key} has incomplete prerequisites")
        pending -= ready
    return rows


def tier_values():
    """The documented numeric recipes are distinct from boolean readback."""
    result = {}
    for line in (ROOT / "native/README.md").read_text(encoding="utf-8").splitlines():
        if re.match(r"^\| `(low|medium|high|hyper)`", line):
            _, label, options, budget, _ = line.split("|")
            tier = label.split("`")[1]
            result[tier] = dict(budget=float(budget), values=dict(
                re.findall(r"`--([a-z0-9-]+) ([a-z0-9.]+)`", options)))
    return result


def controls(reg, decisions):
    """Preserve parser spelling, defaults, resolution and missing observations separately."""
    rows = unique(reg["switches"], "feature")
    launch = reg["launch"]
    profiles = launch["profiles"]
    names = set(rows)
    for p in profiles.values():
        names.update(p["resolved"])
    choices = switch_registry.decisions(decisions)
    names.update(choices)
    result = []
    for name in sorted(names):
        row = rows.get(name, {})
        target = launch["aliases"].get(name, name)
        resolved, inserted, blocked = {}, {}, {}
        needs = launch["prerequisites"].get(target, [])
        for k, p in profiles.items():
            if target in p["resolved"]:
                resolved[k] = p["resolved"][target]
            for word in p["inserted"]:
                if word in ("--" + name, "--no-" + name):
                    inserted[k] = word == "--" + name
            missing = [dep for dep in needs if p["resolved"].get(dep) is False]
            if missing and resolved.get(k) is True:
                blocked[k] = missing
        kind = "Registered" if row else ("Profile only" if resolved else "Decision only")
        result.append(dict(row, name=name, kind=kind, alias=launch["aliases"].get(name),
                           decision=choices.get(target), resolved=resolved,
                           inserted=inserted, needs=needs, blocked=blocked))
    return result


def settings():
    result = []
    for group in read(ROOT / "native/eo-assets/data/settings.json")["records"]:
        for key, param in group["params"].items():
            val = param["value"]
            kind = param.get("kind") or {float: "number", int: "number", list: "numbers",
                                         str: "color", bool: "flag"}[type(val)]
            result.append(dict(param, kind=kind, name=group["id"] + "." + key,
                               group=group["id"], about=group.get("note"), apply=param.get("apply", "live")))
    unique(result, "name")
    return result


def assets():
    # Reuse the download planner without touching the network or inspecting user files.
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        setup = runpy.run_path(str(ROOT / "scripts/setup-assets.py"))
    finally:
        sys.path.pop(0)
    for pack, _, path in setup["SETS"]:
        for item in setup["PLANS"][pack](read(ROOT / path)):
            if item.kind != "skip":
                yield dict(name=f"external/{pack}/{item.rel}", kind="Optional", manifest=path,
                           bytes=item.bytes, sha256=item.sha256)
    lock = "artifacts/ASSETS.lock.json"
    for row in read(ROOT / lock)["files"]:
        yield dict(name=row["path"], kind="Source store", manifest=lock,
                   bytes=row["bytes"], sha256=row["sha256"])
    for f in tracked("public/assets"):
        path = ROOT / f
        if path.suffix.lower() not in (".glb", ".jpg", ".jpeg", ".png", ".wav", ".bin", ".webp", ".ktx2"):
            continue
        yield dict(name=f, kind="Shipped", bytes=path.stat().st_size)


def repeated_code(path, source, groups):
    """Find matching text, including tests. This cannot establish repeated execution."""
    lines = source.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^( *)(?:pub(?:\([^)]*\))? )?(?:async )?fn (\w+)\b.*\{\s*$", line)
        if not m:
            continue
        body = []
        for j in range(i + 1, min(i + 501, len(lines))):
            raw = lines[j]
            if raw.rstrip() == m[1] + "}":
                if len(body) >= 12:
                    digest = hashlib.sha256("\n".join(body).encode()).hexdigest()
                    groups[(path.rsplit(".", 1)[1], m[2], len(body), digest)].append((path, i + 1, j + 1))
                break
            if not raw.strip() or raw.lstrip().startswith("//"):
                continue
            if not raw.startswith(m[1] + " "):
                break
            body.append(raw.strip())


def work_snapshot(report, claims):
    from earth_perf import health
    historical = report["state"] in ("offline", "restarting", "revision preview")
    peers = defaultdict(set)
    sessions = report.get("sessions", {})
    for root, r in sessions.items():
        for path in r.get("observed_files", []):
            peers[path].add(root)
    result = [dict(name=f'#{r["id"]} · {r["task"]}', kind="Reserved", **r) for r in claims]
    for root, row in sessions.items():
        issue, path = health.problem(row["error"]) if row.get("error") else ("", "")
        files = row.get("observed_files", [])
        overlaps = {name: sorted(sessions[k]["branch"] for k in peers[name] - {root})
                    for name in files if len(peers[name]) > 1}
        result.append(dict(name=row["branch"], kind=("Past · " if historical else "") + row["state"],
                           head=row.get("head"), observed=files, accepted=row.get("live_files", []),
                           overlaps=overlaps, skipped=row.get("skipped", []), issue=issue, path=path))
    return result


def timing_snapshot(samples):
    rows = []
    for sample in reversed(samples):
        tag = sample["tag"]
        if tag not in ("cpu", "gpu") or not sample["frames"]:
            continue
        rate = str(sample["fps"]) + " FPS" if tag == "cpu" else str(sample["serial_median_ms"]) + " ms"
        rows.append(dict(sample, kind=tag.upper(), name=f'{sample["elapsed_s"]} s · {tag.upper()} · {rate}'))
    totals = {}
    for tag, field in (("cpu", "fps"), ("gpu", "serial_median_ms")):
        values = [r for r in rows if r["tag"] == tag]
        if values:
            totals[tag] = dict(count=len(values), frames=sum(s["frames"] for s in values),
                               median=statistics.median(s[field] for s in values))
    return rows, totals


def include_sessions(data, home):
    from contextlib import closing
    from earth_perf import store, sync_client, telemetry, work
    report = sync_client.live_status(home)
    data["sessions"] = work_snapshot(report, work.summary(home, ROOT))
    data["watcher"] = dict(state=report["state"], updated=report.get("updated"))
    with closing(store.connect(home)) as db:
        history = telemetry.read(db, home, "performance.history", {"limit": telemetry.HISTORY})
    data["timings"], totals = timing_snapshot(history.get("samples", [])[-256:])
    data["timing"] = dict(state=history["state"], totals=totals, session=history.get("session"))


def program_index(rows, sites):
    """Find unregistered code too. A literal mention is only a lead for the reviewer."""
    bound = defaultdict(list)
    by_name = {r["name"]: r for r in rows}
    for row in rows:
        for path in row.get("files", []):
            bound[path].append(row["name"])
    passes = Counter(s["file"] for s in sites)
    files = []
    groups = defaultdict(list)
    for path in tracked("native/eo-*/src/*.rs", "native/eo-*/src/*.wgsl"):
        source = (ROOT / path).read_text(encoding="utf-8")
        repeated_code(path, source, groups)
        doc = []
        for line in source.lstrip().splitlines()[:8]:
            if not line.startswith("//"):
                break
            doc.append(line.lstrip("/! ").strip())
        names = set(re.findall(r"--(?:no-)?([a-z][a-z0-9-]*)\b", source)) & by_name.keys()
        for name in names:
            if name not in bound[path]:
                by_name[name].setdefault("mentions", []).append(path)
        files.append(dict(name=path, crate=path.split("/")[1], kind=Path(path).suffix[1:],
                          summary=" ".join(doc)[:340], switches=bound[path], mentions=sorted(names),
                          sites=passes[path]))
    clones = [dict(name=name, kind=lang, count=count, sites=sites)
              for (lang, name, count, _), sites in groups.items() if len({s[0] for s in sites}) > 1]
    return files, sorted(clones, key=lambda r: -r["count"] * (len(r["sites"]) - 1))


def sample(home):
    from earth_perf import game, proof
    actor = "engine-inspector"
    pair = proof.paired_sample(home, actor)
    features = pair["earth_features"]
    a = features["rendering"]["activation"]
    # The paged library is a separate observation. Its residency is not a visibility test.
    keys = []
    total = None
    while True:
        page = game.request(home, actor, "earth_assets", {"prefix": "", "offset": len(keys)})
        if total is not None and page["total"] != total:
            raise ValueError("Asset catalog changed during paging")
        total = page["total"]
        keys.extend(page["assets"])
        if page.get("next") is None:
            break
        if page["next"] != len(keys) or len(keys) >= total or not page["assets"]:
            raise ValueError("Asset catalog changed during paging")
    if len(keys) != total or len(keys) != len(set(keys)):
        raise ValueError("Inconsistent asset catalog")
    fields = ("initialized", "scene_eligible", "last_effect", "fallback", "inactive_reason",
              "resolved", "requested", "requested_by", "requires_restart", "field")
    return dict(frame=features["presented_frame"], revision=a["revision"], tier=a["quality"],
                features={k: {f: v.get(f) for f in fields} for k, v in a["features"].items()},
                assets=keys)


def collect(observation=None):
    s = read(REG / "switches.json")
    if not s["census_ran"]:
        raise ValueError("Run the parser census first")
    rows = controls(s, read(REG / "decisions.json"))
    ledger = read(REG / "migrations.json")
    products = read(REG / "products.json")
    validate(ledger["items"], products, {r["feature"] for r in s["switches"]})
    timers = read(REG / "pass-timers.json")
    labels = Counter(site["label"] for site in timers["sites"] if site["label"])
    for site in timers["sites"]:
        site.update(name=site["label"] or "(dynamic label)", repeated=labels[site["label"]] > 1)
    files, clones = program_index(rows, timers["sites"])
    packed = list(assets())
    if observation:
        packed.extend(dict(name=k, kind="Live library") for k in observation["assets"])
    for row in rows:
        if observation:
            row["live"] = observation["features"].get(row["alias"] or row["name"])
        canonical = row["alias"] or row["name"]
        row["outputs"] = [p["output"] for p in products if {canonical, row["name"]}.intersection(p["controls"])]
        row["migrations"] = [m["id"] for m in ledger["items"] if m["control"] in (canonical, row["name"])]
    profiles = {name: dict(quality=p["quality"], arguments=p["arguments"],
                           total=len(p["resolved"]), enabled=sum(p["resolved"].values()),
                           inserted=len(p["inserted"]))
                for name, p in s["launch"]["profiles"].items()}
    return dict(revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                 text=True).strip(),
                profiles=profiles, controls=rows, counts=s["counts"], modules=files, clones=clones,
                board=board((ROOT / "Docs/ENGINE-INFRASTRUCTURE-BLUEPRINT.md").read_text(encoding="utf-8")),
                recipes=tier_values(),
                settings=settings(), materials=[dict(x, name=x["id"]) for x in
                read(ROOT / "native/eo-assets/data/materials.json")["records"]],
                assets=packed, passes=timers["sites"], timers=timers["counts"],
                migrations=ledger["items"], products=[dict(p, name=p["output"]) for p in products],
                documented=s["documented"], live={k: observation[k] for k in ("tier", "revision", "frame")}
                if observation else None)


def matrix(data, path):
    profiles = list(data["profiles"])
    recipes = data["recipes"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Control", "Origin", "Owner", "Decision", "Reader", "Prerequisites",
                         "Related output", "Sources", "Test", "Issue", "Alias of", "Crates", "Migration IDs",
                         *[f"{k} recipe" for k in recipes], *profiles,
                         *[f"{k} inserted" for k in profiles]])
        for row in data["controls"]:
            decision = row["decision"] or {}
            writer.writerow([row["name"], row["kind"], decision.get("owner"), decision.get("decision"),
                             row.get("read_by"), ", ".join(row["needs"]), ", ".join(row["outputs"]),
                             ", ".join(row.get("files", [])), decision.get("test"),
                             ", ".join(row.get("status", [])), row["alias"], ", ".join(row.get("crates", [])),
                             ", ".join(row["migrations"]),
                             *[spec["values"].get(row["name"]) for spec in recipes.values()],
                             *[row["resolved"].get(k, "unknown") for k in profiles],
                             *[row["inserted"].get(k, "") for k in profiles]])


def html(data):
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return (TOOLS / "earth_perf/inspector.html").read_text(encoding="utf-8").replace("__REPORT__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "tmp/engine-inspector")
    parser.add_argument("--sessions", action="store_true", help="Include local claims, watcher branches and retained timings")
    parser.add_argument("--live", action="store_true", help="Read the shared full renderer and model catalog")
    parser.add_argument("--home", type=Path, default=Path(os.environ.get("EO_PERF_HOME",
                                                    Path.home() / ".cache/earth-online/performance")))
    args = parser.parse_args()
    data = collect(sample(args.home) if args.live else None)
    if args.sessions:
        include_sessions(data, args.home.expanduser().absolute())
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "index.html").write_text(html(data), encoding="utf-8")
    matrix(data, args.out / "quality.csv")
    print(args.out / "index.html")
    print({k: len(data[k]) for k in ("board", "controls", "modules", "assets", "profiles", "settings",
                                      "materials", "passes", "migrations", "products", "clones", "sessions", "timings") if k in data}, data["live"])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The capture log check (plan step TL7): no pair is judged from a bad capture.

    python3 native/tools/critic/capture_check.py CAPTURE_DIR
    python3 native/tools/critic/capture_check.py BEFORE_DIR AFTER_DIR --feature=--my-switch [--feature=...]

A capture folder holds PNGs with a JSON beside each (eo-app `--shots` or
`--scene-cards`), their logs (`*.log`), and optionally `DONE`, `flags.txt`
and `commit.txt` as the engine loop's capture script writes them. It may hold
sub-folders of shots (`cards/`, `corridor/`); every JSON with a `settle`
record anywhere under it is a shot.

One capture is refused when:
- it has no log (`*.log`): then nothing above could be checked;
- it has no `DONE` (the run never reached its end), or `DONE` does not say
  `exit 0`;
- it has a `WARN.txt` (the capture script's warnings: the shared cache,
  panics, unsettled shots);
- any text file in it (a log, `*.out`, `*.txt`) says `panicked`, or a log
  says `did not settle` or `props settled false`;
- a log names the shared cache (`Library/Caches/earth-online-cache`) or a
  cache folder other than the one `flags.txt` records (`EO_NATIVE_CACHE`),
  whether or not the capture script wrote a `WARN.txt` about it;
- a log's `switch report:` line (`--switch-report`) names a switch the
  registry does not hold (`unregistered N` with N above 0), or a given
  switch the registry marks as read by nothing (`read by nothing N`):
  such a capture cannot show that switch, unless `--inert-test` (QA12's
  dynamic census, which captures inert switches on purpose);
- `DONE`'s count of PNGs differs from the PNGs in the set folders, or a set
  `DONE` gives time to has no folder or no log;
- a log says it wrote a picture (`wrote X.png and X.json`) that is not in
  the folder, or a shot in the folder no log says it wrote;
- a shot's `settle.settled` is not true, or it says the eye is blocked or
  inside a building (`blocked_view`, `eye_inside_building`, or a note);
- a shot has no picture, or a picture no record; a JSON beside a picture
  with no `settle` record is a shot whose record is broken, not a non-shot;
- its shots disagree on the build commit or the image size;
- the binary's build commit is not the checkout's (`build.checkout_commit`)
  or `commit.txt`'s: the shots do not show that commit's code;
- the checkout had changed tracked files (`checkout_changed_tracked_files`,
  or lines in `dirty.txt`), unless `--allow-dirty`: no commit holds what
  was drawn.

A pair is refused when either capture is refused, when its two captures come
from different builds (unless `--builds-differ REASON` names why), or when
they differ in
image size, in the list and order of shots, in a shot's place, time, asked
weather (the sky's measured values, such as the drawn exposure, may differ),
in the people's clock (`agents.sim_time_s`, the crowd's warm-up: where it
differs every walker has moved; a pose's `agent_sim_time_s` does not pin it), in the sky's switches when no feature is named, or
in the command line other than the binary, the output folder and the
switches named with `--feature`.

It prints a JSON report and exits 0 (accepted) or 1 (refused, with reasons).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

LOG_FAULTS = [
    ("panicked", re.compile(r"panicked")),
    ("did not settle", re.compile(r"did not settle")),
    ("props settled false", re.compile(r"props settled false")),
]
SWITCH_REPORT = re.compile(r"switch report: .*?unregistered (\d+)(?: \[([^\]]*)\])?")
# command-line words whose value is a path that differs between any two runs
PATH_VALUED = {"--out", "--shots", "--scene-cards-out", "--label"}


SHARED_CACHE = "Library/Caches/earth-online-cache"
WROTE = re.compile(r"^wrote (\S+\.png) and (\S+\.json)", re.M)
READ_BY_NOTHING = re.compile(r"read by nothing (\d+)(?: \[([^\]]*)\])?")
DONE_LINE = re.compile(r"captured (\d+) PNGs .*?\(exit (-?\d+); (.*)\)")
CACHE_PATH = re.compile(r"(/\S*?/(?:cache|earth-online-cache)(?:/[^/\s:,)]+)?)")
BINARY_SUFFIXES = {".png", ".jpg", ".jpeg", ".exr", ".bin", ".gz", ".npy"}


def in_bin(p: Path, root: Path) -> bool:
    return "bin" in p.relative_to(root).parts[:-1]


def shots(root: Path) -> list[Path]:
    """Every shot record: a JSON with a `settle` record, or a JSON beside a picture."""
    out = []
    for j in sorted(root.rglob("*.json")):
        if in_bin(j, root):
            continue
        try:
            d = json.loads(j.read_text())
        except (OSError, ValueError):
            d = None
        beside_picture = j.with_suffix(".png").exists() or (j.with_suffix("").is_dir() and any(j.with_suffix("").glob("*.png")))
        if (isinstance(d, dict) and ("settle" in d or "settle_at_start" in d)) or beside_picture:
            out.append(j)
    return out


def tail_match(written: str, have: set[str]) -> bool:
    """Whether a path a log names is one of the folder's files (the folder may have been copied)."""
    parts = Path(written).parts
    return any("/".join(parts[-k:]) in have for k in range(1, min(4, len(parts)) + 1))


def normalise_cmd(cmd: list[str], features: set[str]) -> list[str]:
    """The command line without the binary, path values, and the pair's own switches."""
    out = []
    skip_next = False
    for i, a in enumerate(cmd):
        if i == 0:
            continue  # the binary (a per-capture clone)
        if skip_next:
            skip_next = False
            continue
        if a in PATH_VALUED:
            out.append(a)
            skip_next = True
            continue
        if a in features:
            continue
        out.append(a)
    return out


def check_one(root: Path, allow_dirty: bool = False, inert_test: bool = False) -> dict:
    reasons: list[str] = []
    counts = {"shots": 0, "pngs": 0, "logs": 0, "switch_reports": 0}
    if not root.is_dir():
        return {"dir": str(root), "accepted": False, "reasons": [f"no folder {root}"], "counts": counts}
    flags = (root / "flags.txt").read_text(errors="replace") if (root / "flags.txt").exists() else ""
    m_cache = re.search(r"EO_NATIVE_CACHE=(\S+)", flags)
    own_cache = m_cache.group(1).rstrip("/") if m_cache else None
    written: list[str] = []
    for f in sorted(root.rglob("*")):
        if not f.is_file() or in_bin(f, root) or f.suffix.lower() in BINARY_SUFFIXES or f.suffix == ".json":
            continue
        try:
            text = f.read_text(errors="replace")
        except OSError:
            continue
        rel = f.relative_to(root)
        is_log = f.suffix == ".log"
        if is_log:
            counts["logs"] += 1
        for label, pat in LOG_FAULTS:
            if not is_log and label != "panicked":
                continue
            if f.name == "WARN.txt":
                continue  # its own reason below
            n = len(pat.findall(text))
            if n:
                reasons.append(f"{rel}: {n}x {label}")
        if not is_log:
            continue
        if SHARED_CACHE in text:
            reasons.append(f"{rel}: names the shared cache ({SHARED_CACHE}): the capture did not use its own cache")
        elif own_cache:
            others = sorted({c for c in CACHE_PATH.findall(text) if "/engine-loop/cache/" in c and not c.startswith(own_cache)})
            if others:
                reasons.append(f"{rel}: names a cache other than flags.txt's {own_cache}: {others[:2]}")
        written += [w for w, _ in WROTE.findall(text)]
        for m in SWITCH_REPORT.finditer(text):
            counts["switch_reports"] += 1
            if int(m.group(1)):
                reasons.append(f"{rel}: {m.group(1)} unregistered switch(es) given: {m.group(2)}")
        for m in READ_BY_NOTHING.finditer(text):
            if int(m.group(1)):
                counts["inert_given"] = max(counts.get("inert_given", 0), int(m.group(1)))
                if not inert_test:
                    reasons.append(f"{rel}: {m.group(1)} given switch(es) the registry marks as read by nothing: {m.group(2)} (this capture cannot show them; QA12's census pairs pass --inert-test)")
    if counts["logs"] == 0:
        reasons.append("no logs: panics and unsettled streaming cannot be checked")
    done = root / "DONE"
    if not done.exists():
        reasons.append("no DONE: the capture never reached its end")
    elif "exit 0" not in done.read_text():
        reasons.append(f"DONE does not say exit 0: {done.read_text().strip()[:200]}")
    done_m = DONE_LINE.search(done.read_text()) if done.exists() else None
    warn = root / "WARN.txt"
    if warn.exists():
        lines = [ln for ln in warn.read_text(errors="replace").splitlines() if ln.strip()]
        reasons.append(f"WARN.txt: {'; '.join(lines[:3]) or '(empty)'}")
    commit_txt = (root / "commit.txt").read_text().strip() if (root / "commit.txt").exists() else None
    dirty_txt = [ln for ln in (root / "dirty.txt").read_text().splitlines() if ln.strip()] if (root / "dirty.txt").exists() else []
    if dirty_txt and not allow_dirty:
        reasons.append(f"dirty.txt: {len(dirty_txt)} changed tracked files ({dirty_txt[0].strip()}): no commit holds what was drawn")
    checkouts = set()
    dirty_shots = 0
    commits, sizes = set(), set()
    records = {}
    for j in shots(root):
        d = json.loads(j.read_text())
        counts["shots"] += 1
        rel = j.relative_to(root).with_suffix("").as_posix()
        # a frame sequence (card8) records the settle at its first frame
        s = d.get("settle") or d.get("settle_at_start") or {}
        if s.get("settled") is not True:
            reasons.append(f"{rel}: not settled ({s.get('unsettled')})")
        if d.get("blocked_view"):
            reasons.append(f"{rel}: blocked view {d['blocked_view']}")
        if d.get("eye_inside_building"):
            reasons.append(f"{rel}: eye inside a building {d['eye_inside_building']}")
        for n in d.get("notes") or []:
            if re.search(r"blocked|inside a building", str(n)):
                reasons.append(f"{rel}: note: {n}")
        png = j.with_suffix(".png")
        frames_dir = j.with_suffix("")
        if not png.exists() and not (frames_dir.is_dir() and any(frames_dir.glob("*.png"))):
            reasons.append(f"{rel}: no picture")
        build = d.get("build") or {}
        commits.add(build.get("commit"))
        if build.get("checkout_commit"):
            checkouts.add(build["checkout_commit"])
        if build.get("checkout_changed_tracked_files"):
            dirty_shots += 1
        sizes.add((d.get("width"), d.get("height")))
        sky = d.get("sky") if isinstance(d.get("sky"), dict) else {}
        records[rel] = {
            "cmd": d.get("command_line") or [],
            # what was asked for: never what the frame measured (the sky record also holds the
            # drawn exposure, the lamp count and the bytes, which vary run to run)
            "where": {**{k: d.get(k) for k in ("input", "card", "time_of_day", "weather")}, "sky_weather": sky.get("weather")},
            # the sky's switches: these may differ only when the pair names its features
            "sky_options": sky.get("options"),
            # the people's clock as the shot's warm-up left it (recorded before any `agent_sim_time_s`
            # override, which sets the clock but not where the crowd stands): it varies run to run,
            # and where it differs every walker has moved
            "people_s": (d.get("agents") or {}).get("sim_time_s") if isinstance(d.get("agents"), dict) else None,
        }
    have: set[str] = set()
    for png in sorted(root.rglob("*.png")):
        if in_bin(png, root):
            continue
        if png.parent == root:
            continue  # contact sheets at the top are not shots
        counts["pngs"] += 1
        rel = png.relative_to(root).as_posix()
        have.add(rel)
        have.add(f"{root.name}/{rel}")
        rec = png.with_suffix(".json") if png.with_suffix(".json").exists() else png.parent.with_suffix(".json")
        if not rec.exists():
            reasons.append(f"{rel}: picture with no record")
    if done_m:
        want = int(done_m.group(1))
        if want != counts["pngs"]:
            reasons.append(f"DONE counts {want} PNGs, the set folders hold {counts['pngs']}: pictures were added or lost after the run")
        for set_name, secs in re.findall(r"([a-z0-9_-]+) (\d+) s", done_m.group(3)):
            if int(secs) > 0 and not (root / set_name).is_dir():
                reasons.append(f"DONE gives the set {set_name} {secs} s, and the folder has no {set_name}/")
            if int(secs) > 0 and not (root / f"{set_name}.log").exists():
                reasons.append(f"DONE gives the set {set_name} {secs} s, and there is no {set_name}.log")
    written_rel = set()
    for w in written:
        if not tail_match(w, have):
            reasons.append(f"a log says it wrote {Path(w).name}, and the folder does not hold it")
        written_rel.add("/".join(Path(w).parts[-2:]))
    if written:
        for j in shots(root):
            png = j.with_suffix(".png")
            if png.exists():
                key = "/".join(png.relative_to(root).parts[-2:]) if len(png.relative_to(root).parts) > 1 else png.name
                if key not in written_rel and png.name not in {Path(w).name for w in written}:
                    reasons.append(f"{png.relative_to(root)}: no log says it wrote this picture")
    if counts["shots"] == 0:
        reasons.append("no shots")
    if len(commits) > 1:
        reasons.append(f"shots from {len(commits)} builds: {sorted(map(str, commits))}")
    if len(sizes) > 1:
        reasons.append(f"shots at {len(sizes)} sizes: {sorted(map(str, sizes))}")
    if len(commits) == 1:
        c = next(iter(commits))
        for what, other in [("the checkout", sorted(checkouts)), ("commit.txt", [commit_txt] if commit_txt else [])]:
            for o in other:
                if not (c and o and (o.startswith(c) or c.startswith(o))):
                    reasons.append(f"the binary was built at {str(c)[:8]}, {what} is at {str(o)[:8]}: the shots do not show that commit's code (rebuild, then capture)")
    if dirty_shots and not allow_dirty:
        reasons.append(f"{dirty_shots} shots record changed tracked files in the checkout: no commit holds what was drawn")
    return {
        "dir": str(root),
        "accepted": not reasons,
        "reasons": reasons,
        "counts": counts,
        "commit": next(iter(commits)) if len(commits) == 1 else None,
        "size": list(next(iter(sizes))) if len(sizes) == 1 else None,
        "_records": records,
    }


def check_pair(before: Path, after: Path, features: list[str], builds_differ: str | None = None, allow_dirty: bool = False, inert_test: bool = False) -> dict:
    a, b = check_one(before, allow_dirty, inert_test), check_one(after, allow_dirty, inert_test)
    reasons = [f"before: {r}" for r in a["reasons"]] + [f"after: {r}" for r in b["reasons"]]
    if a.get("commit") != b.get("commit") and not builds_differ:
        reasons.append(f"the captures come from different builds ({str(a.get('commit'))[:8]} vs {str(b.get('commit'))[:8]}): a pair that tests a switch uses one binary; name why with --builds-differ")
    if a["size"] != b["size"]:
        reasons.append(f"sizes differ: {a['size']} vs {b['size']}")
    ra, rb = a.pop("_records"), b.pop("_records")
    if list(ra) != list(rb):
        reasons.append(f"shot lists differ: only before {sorted(set(ra) - set(rb))}, only after {sorted(set(rb) - set(ra))}")
    fs = set(features)
    for k in ra:
        if k not in rb:
            continue
        if ra[k]["where"] != rb[k]["where"]:
            reasons.append(f"{k}: place, time, weather or sky differ")
        pa, pb = ra[k]["people_s"], rb[k]["people_s"]
        if pa is not None and pb is not None and abs(pa - pb) > 1e-6:
            reasons.append(f"{k}: the people's clock differs ({pa:.3f} s vs {pb:.3f} s): the crowd stands elsewhere, so this shot cannot show a switch's effect")
        if not fs and ra[k]["sky_options"] != rb[k]["sky_options"]:
            reasons.append(f"{k}: sky switches differ and the pair names no feature")
        ca, cb = normalise_cmd(ra[k]["cmd"], fs), normalise_cmd(rb[k]["cmd"], fs)
        if ca != cb:
            only_a = [x for x in ca if x not in cb]
            only_b = [x for x in cb if x not in ca]
            reasons.append(f"{k}: command lines differ beyond the feature: before {only_a}, after {only_b}")
    for side, root in (("before", before), ("after", after)):
        fl = root / "flags.txt"
        if fl.exists():
            env = [ln for ln in fl.read_text().splitlines() if ln.startswith("EO_NATIVE_CACHE")]
            if env:
                (a if side == "before" else b)["env"] = re.sub(r"EO_NATIVE_CACHE=\S+ ?", "", env[0])
    if a.get("env") is not None and b.get("env") is not None and a["env"] != b["env"]:
        reasons.append(f"capture settings differ: {a['env']} vs {b['env']}")
    return {"pair": True, "features": features, "accepted": not reasons, "reasons": reasons, "before": a, "after": b,
            "same_build": a.get("commit") == b.get("commit"), "builds_differ": builds_differ}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--feature", action="append", default=[], help="a switch the pair differs by, as --feature=--name (repeatable)")
    ap.add_argument("--builds-differ", metavar="REASON", help="accept a pair from two builds (base vs branch), and say why")
    ap.add_argument("--allow-dirty", action="store_true", help="accept shots drawn from a checkout with changed tracked files")
    ap.add_argument("--inert-test", action="store_true", help="accept switches the registry marks as read by nothing (QA12's census pairs)")
    a = ap.parse_args(argv)
    if len(a.dirs) == 1:
        rep = check_one(a.dirs[0], a.allow_dirty, a.inert_test)
        rep.pop("_records", None)
    elif len(a.dirs) == 2:
        rep = check_pair(a.dirs[0], a.dirs[1], a.feature, a.builds_differ, a.allow_dirty, a.inert_test)
    else:
        ap.error("one capture folder, or a before and an after")
    print(json.dumps(rep, indent=1))
    return 0 if rep["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())

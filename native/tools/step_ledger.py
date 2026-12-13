#!/usr/bin/env python3
"""The step ledger (plan step QA10): every step of the plan at its rung.

    python3 native/tools/step_ledger.py build   # writes Docs/STEP-LEDGER.md
    python3 native/tools/step_ledger.py check   # fails on a bad row or a stale page

The step list is read from Docs/EARTH-ENGINE-PLAN.md (every table row whose
first cell is a bold step id such as `**EN12**` or `**V2a**`). The rungs come
from Docs/step-ledger.json, which holds only the steps that have climbed:
for each, the rung its builder claims, the commit, the evidence bundle, who
built it, and, from rung 7, who confirmed it and when. A row may carry
`reviews`: an independent check (a critic, a second session, CI) that names
the rung it found, its date and its evidence. A step with no row is at rung
0 (Planned).

The step's standing rung is the rung its latest review found (by date; on
one date the later row), when it has reviews: a step falls when a later
review finds less and rises again when a later review finds more. With no
review it is the builder's claim, and the page marks it as a claim.

Who is who: a name is compared without case, punctuation, spacing or a
round mark (`r2`, `round 3`), so `Proof track r2` and `proof-track r3` are
one builder, and neither may review the other's rows.

`check` refuses:
- a row for a step the plan does not have, or two rows for one step;
- a rung outside 0 to 9;
- a row at rung 1 or above without a commit and an evidence path, or (in a
  full clone) with a commit the repository does not hold;
- a row at rung 3 or above without its `proof`: the number the rung's check
  measured (the pair's difference over the noise, the coverage count, the
  proof number against the reference);
- a row at rung 7 or above without a confirmer other than the builder, the
  date and the confirmer's evidence;
- a review by the builder, or one without a rung, a date or evidence;
- the words done, works or complete in a row's note (the ladder's rule);
- a page that differs from a fresh build.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "Docs" / "EARTH-ENGINE-PLAN.md"
LEDGER = ROOT / "Docs" / "step-ledger.json"
PAGE = ROOT / "Docs" / "STEP-LEDGER.md"
RUNGS = ["Planned", "Written", "Reachable", "Effective", "Complete", "True", "Affordable", "Confirmed", "Judged", "Kept"]
ROW = re.compile(r"^\| \*\*([A-Z]{1,2}\d+[a-z]?)\*\*\s*([^|]*)\|([^|]*)\|")
BANNED = re.compile(r"\b(done|works|complete)\b", re.I)
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def commit_missing(c: str) -> bool | None:
    """True when the repository lacks the commit; None in a shallow clone (cannot tell)."""
    try:
        if subprocess.run(["git", "rev-parse", "--is-shallow-repository"], cwd=ROOT, capture_output=True, text=True).stdout.strip() == "true":
            return None
        return subprocess.run(["git", "cat-file", "-e", f"{c}^{{commit}}"], cwd=ROOT, capture_output=True).returncode != 0
    except OSError:
        return None


def who(name: str | None) -> str:
    """A name as compared: no case, punctuation, spacing or round mark."""
    n = re.sub(r"[^a-z0-9 ]+", " ", str(name or "").lower())
    n = re.sub(r"\b(?:r|round)\s*\d+\b", " ", n)
    return " ".join(n.split())


def standing(r: dict) -> tuple[int, str]:
    """The step's standing rung and how it is known: reviewed, fallen or claimed."""
    claim = r.get("rung", 0)
    revs = [(str(v.get("on", "")), i, v["rung"]) for i, v in enumerate(r.get("reviews") or []) if isinstance(v.get("rung"), int)]
    if not revs:
        return claim, "claimed"
    latest = max(revs)[2]
    return latest, ("reviewed" if latest >= claim else "fallen")


def plan_steps(text: str) -> list[dict]:
    steps, seen = [], set()
    for no, line in enumerate(text.splitlines(), 1):
        m = ROW.match(line)
        if not m or m.group(1) in seen:
            continue
        seen.add(m.group(1))
        title = m.group(2).strip() or m.group(3).strip()
        title = re.sub(r"\s+", " ", title)
        if len(title) > 70:
            title = title[:67].rstrip() + "..."
        sid = m.group(1)
        stream = "VG" if re.match(r"V\d", sid) else re.match(r"[A-Z]+", sid).group(0)
        steps.append({"id": sid, "stream": stream, "title": title, "plan_line": no})
    return steps


def validate(steps: list[dict], rows: list[dict], commits: bool = True) -> list[str]:
    ids = {s["id"] for s in steps}
    errs = []
    seen: set = set()
    for r in rows:
        sid = r.get("id")
        if sid in seen:
            errs.append(f"{sid}: two rows for one step (the page would keep only one)")
        seen.add(sid)
        if sid not in ids:
            errs.append(f"{sid}: not a step of the plan")
        rung = r.get("rung")
        if not isinstance(rung, int) or not 0 <= rung <= 9:
            errs.append(f"{sid}: rung {rung!r} is not 0 to 9")
            continue
        if rung >= 1 and not (r.get("commit") and r.get("evidence")):
            errs.append(f"{sid}: rung {rung} needs a commit and an evidence path")
        if rung >= 1 and r.get("commit") and commits and commit_missing(r["commit"]):
            errs.append(f"{sid}: commit {r['commit']} is not in the repository")
        if rung >= 3 and not r.get("proof"):
            errs.append(f"{sid}: rung {rung} needs its proof: the number its check measured")
        if rung >= 7 and (not r.get("confirmed_by") or who(r.get("confirmed_by")) == who(r.get("built_by"))):
            errs.append(f"{sid}: rung {rung} needs a confirmer who is not the builder")
        if rung >= 7 and not (DATE.match(str(r.get("confirmed_on", ""))) and r.get("confirm_evidence")):
            errs.append(f"{sid}: rung {rung} needs the confirmation's date and the confirmer's evidence")
        for v in r.get("reviews") or []:
            if not who(v.get("by")) or who(v.get("by")) == who(r.get("built_by")):
                errs.append(f"{sid}: a review needs a reviewer who is not the builder")
            if not isinstance(v.get("rung"), int) or not 0 <= v["rung"] <= 9 or not DATE.match(str(v.get("on", ""))) or not v.get("evidence"):
                errs.append(f"{sid}: a review needs a rung, a date and its evidence")
            elif v["rung"] >= 7 and not (r.get("confirmed_by") and who(r.get("confirmed_by")) == who(v.get("by"))):
                errs.append(f"{sid}: a review at rung {v['rung']} is a confirmation: its reviewer must be the row's confirmer")
        if BANNED.search(r.get("note", "")):
            errs.append(f"{sid}: the note says done, works or complete; name the rung instead")
    return errs


def page(steps: list[dict], rows: list[dict]) -> str:
    by_id = {r["id"]: r for r in rows}
    counts = [[0, 0] for _ in range(10)]  # reviewed, claimed only
    for s in steps:
        r = by_id.get(s["id"])
        if r is None:
            counts[0][0] += 1
            continue
        rung, how = standing(r)
        counts[rung][0 if how != "claimed" else 1] += 1
    out = [
        "# Step ledger",
        "",
        "Generated by `native/tools/step_ledger.py build` from the plan's step tables and `Docs/step-ledger.json`. Do not edit by hand.",
        "The rungs are the plan's proof ladder (part 2). A step with no row stands at 0, Planned. A builder's rung is a claim. "
        "A step's standing rung is the rung its latest independent review found; with no review it is the claim, marked as such. Only a confirmer moves a step to rung 7.",
        "",
        "| Rung | Steps (reviewed or never claimed) | Steps (builder's claim only) |",
        "| --- | ---: | ---: |",
    ]
    out += [f"| {i} {RUNGS[i]} | {counts[i][0]} | {counts[i][1]} |" for i in range(10)]
    out += ["", f"{len(steps)} steps.", "", "| Step | Stream | What | Standing | Claimed | Reviews | Commit | Evidence | Built by | Confirmed by | Note |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in steps:
        r = by_id.get(s["id"], {})
        rung = r.get("rung", 0)
        stand, how = standing(r) if r else (0, "")
        conf = r.get("confirmed_by") or ""
        if conf and r.get("confirmed_on"):
            conf += f" ({r['confirmed_on']})"
        revs = "; ".join(f"{v['by']} {v['on']}: {v['rung']}" for v in r.get("reviews") or [])
        out.append(
            f"| {s['id']} | {s['stream']} | {s['title']} | {stand} {RUNGS[stand]}{' (' + how + ')' if how else ''} | {rung if r else ''} | {revs} | {r.get('commit', '')} | {r.get('evidence', '')} | {r.get('built_by', '')} | {conf} | {r.get('note', '')} |"
        )
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "build"
    steps = plan_steps(PLAN.read_text())
    rows = json.loads(LEDGER.read_text())["steps"] if LEDGER.exists() else []
    errs = validate(steps, rows)
    text = page(steps, rows)
    if cmd == "build":
        for e in errs:
            print(e, file=sys.stderr)
        if errs:
            return 1
        PAGE.write_text(text)
        print(f"{len(steps)} steps, {len(rows)} above rung 0; written {PAGE.relative_to(ROOT)}")
        return 0
    if cmd == "check":
        if not PAGE.exists() or PAGE.read_text() != text:
            errs.append(f"{PAGE.relative_to(ROOT)} is stale: run step_ledger.py build")
        for e in errs:
            print(e, file=sys.stderr)
        return 1 if errs else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))

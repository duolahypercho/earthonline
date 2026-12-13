#!/usr/bin/env python3
"""Which GPU passes carry a timer (plan step PF2, the census before the work).

    python3 native/tools/pass_timer_census.py            # prints the counts
    python3 native/tools/pass_timer_census.py --write    # also writes native/tools/registry/pass-timers.json
    python3 native/tools/pass_timer_census.py --check    # fails when the tracked file is stale

The tracked file holds no line numbers (an edit that moves a pass does not
make it stale); a site is named by its file, kind, label and its place among
that file's sites.

Every `begin_render_pass(` and `begin_compute_pass(` in the crates' non-test
code is a pass site. Its `timestamp_writes` decides its state:
- `timed`: a literal `Some(..)`;
- `conditional`: an `Option` expression (`tw`, `ts.map(..)`,
  `compute_writes(ts, ..)`): timed only when its caller hands it a query
  set, which only a run can show (the bench's per-pass times);
- `untimed`: `None`, or a name the same function binds to `None` with
  nothing assigning it again (`let tw = None;`): an `Option` that is never
  filled is not a timer;
- `unknown`: no `timestamp_writes` field in the descriptor it was given (a
  descriptor built elsewhere).

    python3 native/tools/pass_timer_census.py --check --base REV

also fails when a file holds more untimed or unknown sites than it did at
REV: the untimed list only shrinks.

PF2's proof (pass times sum to the frame within 5 %) needs every pass timed;
this file lists the ones that are not.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "native"
SITE = re.compile(r"\bbegin_(render|compute)_pass\s*\(")
STATES = ("timed", "conditional", "untimed", "unknown")
RULE = 2  # 2: an Option expression is `conditional`, not `timed`; `let x = None` is untimed


def strip_tests(text: str) -> str:
    m = re.search(r"^#\[cfg\(test\)\]\s*\n\s*mod tests", text, re.M)
    return text[: m.start()] if m else text


def timer_state(val: str, text: str, at: int) -> str:
    if val == "None":
        return "untimed"
    if val.startswith("Some("):
        return "timed"
    name = re.match(r"([a-z_][a-z0-9_]*)$", val)
    if name:
        # the function the site is in: from its last `fn` before the site
        fn_at = max(text.rfind("\nfn ", 0, at), text.rfind(" fn ", 0, at))
        body = text[max(fn_at, 0):at]
        binds = list(re.finditer(rf"\blet\s+(?:mut\s+)?{name.group(1)}\b\s*(?::[^=;]*)?=\s*([^;]+);", body))
        assigns = re.findall(rf"(?<![.\w]){name.group(1)}\s*=\s*(?!=)", body)
        if binds and binds[-1].group(1).strip() == "None" and len(assigns) <= len(binds):
            return "untimed"
    return "conditional"


def census() -> dict:
    sites = []
    for crate in sorted(NATIVE.glob("eo-*")):
        src = crate / "src"
        if not src.is_dir():
            continue
        for f in sorted(src.rglob("*.rs")):
            text = strip_tests(f.read_text(errors="replace"))
            for m in SITE.finditer(text):
                # the call's argument: up to the matching close paren
                i, depth = m.end(), 1
                while i < len(text) and depth:
                    depth += {"(": 1, ")": -1}.get(text[i], 0)
                    i += 1
                arg = text[m.end(): i - 1]
                label = re.search(r'label:\s*Some\(\s*"([^"]+)"', arg)
                tw = re.search(r"timestamp_writes\s*(?::\s*([^,}]+))?", arg)
                if tw is None:
                    state = "unknown"
                else:
                    val = (tw.group(1) or "timestamp_writes").strip()
                    state = timer_state(val, text, m.start())
                sites.append({
                    "file": f.relative_to(ROOT).as_posix(),
                    "n": sum(1 for s in sites if s["file"] == f.relative_to(ROOT).as_posix()) + 1,
                    "kind": m.group(1),
                    "label": label.group(1) if label else None,
                    "timer": state,
                })
    counts = {k: sum(s["timer"] == k for s in sites) for k in STATES}
    by_file: dict[str, dict] = {}
    for s in sites:
        c = by_file.setdefault(s["file"], {k: 0 for k in STATES})
        c[s["timer"]] += 1
    return {
        "generated_by": "native/tools/pass_timer_census.py --write",
        "rule": RULE,
        "note": "static: a site is one place in code that begins a pass; a site may run many times a frame or not at all.",
        "counts": {"sites": len(sites), **counts},
        "by_file": dict(sorted(by_file.items(), key=lambda kv: -kv[1]["untimed"])),
        "sites": sites,
    }


OUT = NATIVE / "tools" / "registry" / "pass-timers.json"


def ratchet(new: dict, base: dict | None) -> list[str]:
    """Files whose untimed or unknown sites grew since `base`."""
    if base is None or base.get("rule") != new.get("rule"):
        return []
    errs = []
    for f, c in new["by_file"].items():
        b = base.get("by_file", {}).get(f, {})
        for k in ("untimed", "unknown"):
            if c.get(k, 0) > b.get(k, 0):
                errs.append(f"{f}: {k} pass sites grew from {b.get(k, 0)} to {c[k]} (time the new pass: the list only shrinks)")
    return errs


def at_rev(rev: str) -> dict | None:
    import subprocess
    r = subprocess.run(["git", "show", f"{rev}:{OUT.relative_to(ROOT).as_posix()}"], cwd=ROOT, capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else None


def main(argv: list[str]) -> int:
    known = {"--write", "--check", "--base"}
    for i, a in enumerate(argv[1:], 1):
        if a not in known and argv[i - 1] != "--base":
            print(f"unknown argument {a!r} (pass_timer_census.py [--write] [--check [--base REV]])", file=sys.stderr)
            return 2
    c = census()
    print(json.dumps(c["counts"]))
    if "--write" in argv:
        OUT.write_text(json.dumps(c, indent=1) + "\n")
        print(f"written {OUT.relative_to(ROOT)}")
    if "--check" in argv:
        old = json.loads(OUT.read_text()) if OUT.exists() else None
        if old != c:
            print(f"{OUT.relative_to(ROOT)} is stale: run pass_timer_census.py --write", file=sys.stderr)
            return 1
        if "--base" in argv:
            base = at_rev(argv[argv.index("--base") + 1])
            if base is None or base.get("rule") != c.get("rule"):
                print("pass-timer ratchet: the base census is missing or was written under another rule: not compared")
            errs = ratchet(c, base)
            for e in errs:
                print(e, file=sys.stderr)
            if errs:
                return 1
        print("pass-timer census fresh")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

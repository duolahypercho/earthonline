#!/usr/bin/env python3
"""Run `cargo test`, keep its full output in a log, print only the verdict.

A test run's output is read by whoever started it, and an agent pays for every line it
reads. The summary is a few lines: the result per test binary, each failing test's name
with the first lines of its panic, the first compile errors, and where the full log is.

  # From native/
  python3 tools/cargo_test_summary.py --log target/placement.log -- cargo test --release -p eo-assets placement_matches_the_js_registry

Exit status is cargo's. Standard library only.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

RUNNING = re.compile(r"^\s+(Running|Doc-tests)\s+(.*?)(?:\s+\((?:[^)]*/)?([A-Za-z0-9_]+)-[0-9a-f]{16}\))?\s*$")
RESULT = re.compile(r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; (\d+) filtered out")
STDOUT = re.compile(r"^---- (.+?) stdout ----$")
FAIL_LINE = re.compile(r"^test (.+?) \.\.\. FAILED$")


def summarize(text: str, panic_lines: int = 6, max_failures: int = 20, max_errors: int = 3) -> tuple[str, bool]:
    """The verdict lines for a cargo test run's output, and whether it failed."""
    lines = text.splitlines()
    binaries: list[str] = []
    failed_names: list[str] = []
    panics: dict[str, list[str]] = {}
    errors: list[list[str]] = []
    current = "?"
    totals = [0, 0, 0, 0]
    stopped_early = False
    i = 0
    while i < len(lines):
        ln = lines[i]
        m = RUNNING.match(ln)
        if m:
            current = f"{m.group(2)}" + (f" ({m.group(3)})" if m.group(3) else "")
            if m.group(1) == "Doc-tests":
                current = f"doc-tests {m.group(2)}"
        m = RESULT.match(ln)
        if m:
            p, f, ig, filt = (int(m.group(k)) for k in (2, 3, 4, 5))
            totals = [totals[0] + p, totals[1] + f, totals[2] + ig, totals[3] + filt]
            if p or f:
                binaries.append(f"  {current}: {p} passed" + (f", {f} FAILED" if f else "") + (f", {ig} ignored" if ig else ""))
        m = FAIL_LINE.match(ln)
        if m and m.group(1) not in failed_names:
            failed_names.append(m.group(1))
        m = STDOUT.match(ln)
        if m:
            body = []
            j = i + 1
            while j < len(lines) and not STDOUT.match(lines[j]) and lines[j].strip() != "failures:":
                if lines[j].strip() and not lines[j].startswith("note: run with `RUST_BACKTRACE"):
                    body.append(lines[j])
                j += 1
            panics[m.group(1)] = body[:panic_lines]
            i = j
            continue
        if ln.startswith("error: test failed, to rerun pass"):
            stopped_early = True
        elif ln.startswith("error") and not ln.startswith("error: test failed") and not ln.startswith("error: could not compile"):
            block = [ln]
            j = i + 1
            while j < len(lines) and len(block) < 8 and not lines[j].startswith(("error", "warning")):
                block.append(lines[j])
                j += 1
            errors.append(block)
        i += 1

    failed = bool(failed_names or errors or totals[1] or stopped_early)
    out = []
    if errors and not binaries:
        out.append(f"cargo test: did not compile ({len(errors)} error(s))")
    else:
        out.append(f"cargo test: {'FAILED' if failed else 'ok'}: {totals[0]} passed, {totals[1]} failed, "
                   f"{totals[2]} ignored, {totals[3]} filtered out, {len(binaries)} test binaries")
    out += binaries
    if failed_names:
        out.append("Failed tests:")
        for name in failed_names[:max_failures]:
            out.append(f"  {name}")
            out += [f"      {x.strip()}" for x in panics.get(name, [])]
        if len(failed_names) > max_failures:
            out.append(f"  ... and {len(failed_names) - max_failures} more (see the log)")
    for block in errors[:max_errors]:
        out += block
    if len(errors) > max_errors:
        out.append(f"... and {len(errors) - max_errors} more errors (see the log)")
    if stopped_early:
        out.append("cargo stopped at the first failing test binary; add --no-fail-fast to run the rest")
    return "\n".join(out), failed


def run(cmd: list[str], cwd: str | Path | None, log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with open(log, "w") as f:
        rc = subprocess.call(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    text = log.read_text(errors="replace")
    summary, _ = summarize(text)
    print(summary)
    print(f"exit {rc} in {time.monotonic() - t0:.0f} s; full log: {log}")
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, help="where the full output goes")
    ap.add_argument("--cwd", default=None)
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- cargo test ...")
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("give the command after --")
    return run(cmd, a.cwd, Path(a.log))


if __name__ == "__main__":
    sys.exit(main())

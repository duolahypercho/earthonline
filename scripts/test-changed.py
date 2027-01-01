#!/usr/bin/env python3
"""Run cargo tests only for crates affected by current git changes.

Uses Python 3 standard library only. Maps changed files to workspace crates via
`cargo metadata` and runs `cargo test` only for affected crates (and optionally
their reverse dependencies).

Examples:
    python3 scripts/test-changed.py                  # dev tests for changed crates + dependents
    python3 scripts/test-changed.py --direct --lib   # fastest: unit tests of touched crates only
    python3 scripts/test-changed.py --release        # release tests (matches AGENTS.md matrix)
    python3 scripts/test-changed.py --base main      # compare against main
    python3 scripts/test-changed.py --dry-run        # show what would run
    python3 scripts/test-changed.py --check-listed   # fail on a tests/*.rs no test binary builds
    python3 scripts/test-changed.py --summary        # print the verdict only; full output to a log
    python3 scripts/test-changed.py --base origin/main --list   # the crates only, one per line (CI)

Before running anything it fails on a file in a crate's tests/ that no test
target builds: with `autotests = false` a crate builds only its
tests/integration.rs, so a file not listed there as `mod <name>;` never runs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import deque
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_DIR = REPO_ROOT / "native"


def run_capture(cmd: list[str], cwd: Path = REPO_ROOT) -> str:
    res = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if res.returncode != 0:
        sys.stderr.write(f"Command failed ({res.returncode}): {' '.join(cmd)}\n")
        if res.stderr:
            sys.stderr.write(res.stderr)
        sys.exit(res.returncode)
    return res.stdout


def get_changed_files(base: str | None) -> tuple[set[str], str]:
    files: set[str] = set()
    # Unstaged + staged + untracked
    for cmd in (
        ["git", "diff", "--name-only"],
        ["git", "diff", "--name-only", "--cached"],
        ["git", "ls-files", "--others", "--exclude-standard"],
    ):
        out = run_capture(cmd)
        files.update(line.strip() for line in out.splitlines() if line.strip())

    if base:
        out = run_capture(["git", "diff", "--name-only", f"{base}...HEAD"])
        files.update(line.strip() for line in out.splitlines() if line.strip())
    elif not files:
        # Clean working tree and no explicit --base: fall back to main...HEAD if main exists
        check = subprocess.run(
            ["git", "rev-parse", "--verify", "main"],
            cwd=REPO_ROOT,
            capture_output=True,
        )
        if check.returncode == 0:
            base = "main"
            out = run_capture(["git", "diff", "--name-only", "main...HEAD"])
            files.update(line.strip() for line in out.splitlines() if line.strip())

    return files, base or "HEAD"


DECISIONS = "native/tools/registry/decisions.json"
CONTROLS = {DECISIONS, "native/tools/registry/switches.json", "native/tools/switch_registry.py"}


def review_crates(before: list[dict], after: list[dict]) -> set[str]:
    """A review-only change must run the census and the behavior it names."""
    previous = {name: group for group in before for name in group["features"]}
    crates = {"eo-app"}
    for group in after:
        if all(previous.get(name) == group for name in group["features"]):
            continue
        crates.add(group["owner"])
        source = Path(group["test"].partition("#")[0])
        if len(source.parts) < 3 or source.parts[0] != "native":
            raise ValueError(f"Invalid behavior test path in {DECISIONS}: {source}")
        crates.add(source.parts[1])
    return crates


def control_targets(files: set[str], base: str) -> set[str]:
    if not files.intersection(CONTROLS):
        return set()
    if DECISIONS not in files:
        return {"eo-app"}
    ancestor = run_capture(["git", "merge-base", base, "HEAD"]).strip()
    prior = run_capture(["git", "ls-tree", "--name-only", ancestor, "--", DECISIONS])
    before = json.loads(run_capture(["git", "show", f"{ancestor}:{DECISIONS}"])) if prior else []
    current = REPO_ROOT / DECISIONS
    return review_crates(before, json.loads(current.read_text()) if current.exists() else [])


def load_metadata() -> dict:
    raw = run_capture(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=NATIVE_DIR,
    )
    return json.loads(raw)


MOD_LINE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", re.MULTILINE
)


def unlisted_test_files(meta: dict) -> list[Path]:
    """Files directly in a crate's tests/ that no test target builds.

    A file there is built if it is a test target's root or a `mod <name>;` of a
    root in the same folder (subfolders are modules, not test files).
    """
    unlisted: list[Path] = []
    for pkg in meta["packages"]:
        tests_dir = Path(pkg["manifest_path"]).resolve().parent / "tests"
        if not tests_dir.is_dir():
            continue
        roots = [Path(t["src_path"]).resolve() for t in pkg["targets"] if "test" in t["kind"]]
        built = set(roots)
        for root in roots:
            if root.parent == tests_dir:
                built.update(tests_dir / f"{m}.rs" for m in MOD_LINE.findall(root.read_text()))
        unlisted.extend(f for f in sorted(tests_dir.glob("*.rs")) if f.resolve() not in built)
    return unlisted


def report_unlisted(meta: dict) -> int:
    unlisted = unlisted_test_files(meta)
    if not unlisted:
        return 0
    sys.stderr.write("error: no test binary builds these files, so they never run:\n")
    for f in unlisted:
        sys.stderr.write(f"  {f.relative_to(REPO_ROOT).as_posix()}\n")
    sys.stderr.write("List each as `mod <name>;` in its crate's tests/integration.rs.\n")
    return 1


def load_workspace_graph(meta: dict) -> tuple[dict[str, Path], dict[str, set[str]]]:
    crate_dirs: dict[str, Path] = {}
    workspace_names: set[str] = set()
    for pkg in meta["packages"]:
        name = pkg["name"]
        manifest_dir = Path(pkg["manifest_path"]).parent
        crate_dirs[name] = manifest_dir
        workspace_names.add(name)

    # Reverse dependency map: dep -> {crates that depend on dep}
    rev_deps: dict[str, set[str]] = {name: set() for name in workspace_names}
    for pkg in meta["packages"]:
        name = pkg["name"]
        for dep in pkg.get("dependencies", []):
            dep_name = dep["name"]
            if dep_name in workspace_names:
                rev_deps[dep_name].add(name)

    return crate_dirs, rev_deps


def map_files_to_crates(
    changed_files: set[str],
    crate_dirs: dict[str, Path],
) -> tuple[set[str], bool]:
    """Return (directly_touched_crates, all_crates_needed)."""
    touched: set[str] = set()
    all_crates = False

    # Precompute relative prefixes for each crate
    crate_prefixes: list[tuple[str, str]] = []
    for name, cdir in crate_dirs.items():
        rel = cdir.relative_to(REPO_ROOT).as_posix().rstrip("/") + "/"
        crate_prefixes.append((rel, name))

    for rel_path in changed_files:
        norm = rel_path.replace("\\", "/")
        if norm in ("native/Cargo.toml", "native/Cargo.lock") or norm.startswith("native/vendor/"):
            all_crates = True
            continue
        if norm.startswith("public/data/sf/") or norm.startswith("scripts/world-data/sources/"):
            touched.add("eo-data")
            continue
        if norm.startswith("public/assets/") or norm.startswith("native/assets/"):
            touched.add("eo-assets")
            continue
        for prefix, name in crate_prefixes:
            if norm.startswith(prefix):
                touched.add(name)
                break

    return touched, all_crates


def expand_dependents(seeds: set[str], rev_deps: dict[str, set[str]]) -> set[str]:
    visited = set(seeds)
    queue = deque(seeds)
    while queue:
        cur = queue.popleft()
        for dep in rev_deps.get(cur, ()):
            if dep not in visited:
                visited.add(dep)
                queue.append(dep)
    return visited


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run cargo test only for crates affected by git changes."
    )
    parser.add_argument(
        "--base",
        help="Git ref to diff against (e.g. main). Defaults to uncommitted changes, or main if clean.",
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Only test directly modified crates (skip reverse dependents).",
    )
    parser.add_argument(
        "--lib",
        "--unit",
        dest="lib_only",
        action="store_true",
        help="Run only unit tests (--lib), skipping integration test binaries.",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Run with --release (default uses dev profile with opt-level=2 deps).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print affected crates and cargo command without executing.",
    )
    parser.add_argument(
        "--check-listed",
        action="store_true",
        help="Only check that a test target builds every tests/*.rs file, then exit.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print the crates to test, one per line (`--workspace` for all of them; "
        "nothing when no crate is affected), then exit.",
    )
    parser.add_argument(
        "--summary",
        nargs="?",
        const=str(NATIVE_DIR / "target" / "test-changed.log"),
        metavar="LOG",
        help="Print only the verdict (counts, failing tests and their panics, compile errors); "
        "the full output goes to LOG (default native/target/test-changed.log).",
    )
    parser.add_argument(
        "extra",
        nargs=argparse.REMAINDER,
        help="Extra arguments passed through to cargo test (prefix with --).",
    )
    args = parser.parse_args()

    if args.check_listed:
        return report_unlisted(load_metadata())

    changed, base = get_changed_files(args.base)
    if not changed:
        if not args.list:
            print("No changed files detected. Nothing to test.")
        return 0

    meta = load_metadata()
    if report_unlisted(meta):
        return 1
    crate_dirs, rev_deps = load_workspace_graph(meta)
    direct, all_crates = map_files_to_crates(changed, crate_dirs)
    reviews = control_targets(changed, base)
    if missing := reviews - crate_dirs.keys():
        print(f"Unknown crates in {DECISIONS}: {', '.join(sorted(missing))}", file=sys.stderr)
        return 1
    direct.update(reviews)

    if all_crates:
        targets = sorted(crate_dirs.keys())
    elif not direct:
        if not args.list:
            print("Changed files do not affect any Rust crate. Nothing to test.")
        return 0
    elif args.direct:
        targets = sorted(direct)
    else:
        targets = sorted(expand_dependents(direct, rev_deps))

    if args.list:
        print("--workspace" if all_crates else "\n".join(targets))
        return 0

    cmd = ["cargo", "test"]
    if args.release:
        cmd.append("--release")
    if args.lib_only:
        cmd.append("--lib")
    if all_crates:
        cmd.append("--workspace")
    else:
        for crate in targets:
            cmd.extend(["-p", crate])

    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra = extra[1:]
    cmd.extend(extra)

    print(f"Directly touched crates: {', '.join(sorted(direct)) or '(workspace-wide)'}")
    print(f"Testing {len(targets)} crate(s): {', '.join(targets)}")
    print(f"Command (in native/): {' '.join(cmd)}")

    if args.dry_run:
        return 0

    if args.summary:
        sys.path.insert(0, str(NATIVE_DIR / "tools"))
        import cargo_test_summary

        return cargo_test_summary.run(cmd, NATIVE_DIR, Path(args.summary))
    res = subprocess.run(cmd, cwd=NATIVE_DIR)
    return res.returncode


if __name__ == "__main__":
    sys.exit(main())

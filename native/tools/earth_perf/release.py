#!/usr/bin/env python3
"""Release checks for the shared engine. Compare pull requests with main.

Every five minutes launchd runs an installed copy, including when the live game
is offline. Each tick checks the eligible pull requests. For each new head it

  1. merges the head onto main in its own worktree (the build a merge would ship),
  2. builds `eo-app` release there (one shared CARGO_TARGET_DIR, so builds are incremental),
  3. runs the bench through run-eo.sh (the perf queue: one bench at a time on this Mac)
     with a low ticket, so it takes the GPU only when no session's bench is waiting, on
     the selected paths and resolutions, ROUNDS times, sampling `ps` for other GPU programs while
     each path runs,
  4. re-runs, alone, any path another GPU program shared, when none is drawing as the run
     ends (it does not wait for one to end: the comment marks a path that stays shared),
  5. compares with main's runs using native/tools/bench_ab.py (main is built and benched
     once per (main SHA, bench args, machine) and cached), and
  6. posts one comment on the pull request, edited in place for each new head SHA.

A head that changes no built file since the last benched head (a README or docs push) is
not benched again: the result is carried to it, also when it lands while a bench runs.
A line `bench-args: --subway --subway-art` in the pull request's body adds those switches
to both sides' runs (main's runs are cached per switch set), for a change that sits behind
a switch the standard runs leave off.

Only pull requests whose head branch is in this repository are benched, never a fork's
(this runs the branch's code on the owner's Mac), and only those whose author is listed.

  tools/one_engine.sh bench install | update
  tools/one_engine.sh bench plan     # fetch the plan without building or posting
  tools/one_engine.sh bench status | pause | resume | uninstall

The installed copy is self-contained. Keep it on the standard library (Python 3.9).
The bot folder holds config, state, logs, the PAUSE file, builds and results.
The worktree exists only during a tick that needs to build or measure.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import fcntl
import glob
import hashlib
import json
import logging
import logging.handlers
import os
import plistlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = "duolahypercho/earthonline"
LABEL = "local.earth-online.bench-bot"
MARKER = "<!-- earth-online-bench-bot -->"
SKIP_LABEL = "no-bench"
BENCH_ARGS = ["--bench", "--play-look"]
# Full coverage uses eo-app's STANDARD_SEGMENTS (native/eo-app/src/bench.rs), the
# ones its frame budget is enforced on. Every path would hold the GPU about twice as long
# (the play-look startup is about 280 s of a run either way).
STANDARD_PATHS = ["street_walk", "elevated_sweep", "authored_street", "kit_street", "sidewalk_walk"]
ROUNDS = 2
MAX_ATTEMPTS = 3
# A head SHA in one of these states is never benched again.
TERMINAL = {"done", "carried", "skipped", "conflict", "build_failed"}
# Paths under native/ that are not built into eo-app.
NOT_BUILT = ("native/tools/",)
NOT_BUILT_DIRS = {"docs", "doc", "tests", "benches"}
# Other programs that share the GPU: eo-app copies of any name, the test binaries that
# draw (eo-app's and eo-render's), and Blender while it renders.
GPU_NAME = re.compile(r"^(eo-app[\w.+-]*|eo_(app|render)-[0-9a-f]{8,}|integration-[0-9a-f]{8,})$")
BLENDER = re.compile(r"/MacOS/Blender(\s|$)")
BLENDER_BUSY_PCT = 50.0
# An eo-app or test binary below this CPU share is waiting (in run-eo.sh's queue, at its GPU
# gate, or a paused or closed-off window), not drawing: a drawing eo-app encodes every frame
# on the CPU, far above it. A waiting one is not counted as sharing the GPU.
IDLE_PCT = 5.0
# A pull request's extra switches for both sides' runs: a body line "bench-args: --subway".
BENCH_ARGS_LINE = re.compile(r"^[ \t>*-]*bench-args:[ \t]*(.*)$", re.I | re.M)
SWITCH = re.compile(r"^--[a-z0-9][a-z0-9-]*$")
# The switches that steer the run itself (what it draws, where it writes, its mode), never
# taken from a pull request's body.
RUN_CONTROL = {"--bench", "--out", "--label", "--segments", "--frames", "--warmup", "--drive-frames", "--pace",
               "--worst-frames", "--capture", "--check-max", "--check-budget", "--shots", "--clip", "--play",
               "--connect", "--server", "--width", "--height", "--budget-ms"}
MAX_PR_SWITCHES = 12
# The line each bench path prints when it ends: "[street_walk] BUDGET 10 ms ...".
PATH_LINE = re.compile(r"^\[([A-Za-z0-9_.:-]+)\] ")
# run-eo.sh's own settings; every other EO_ variable is dropped so a run sees only the
# worktree and its external/ link.
RUN_EO_VARS = {"EO_CRITIC_DIR", "EO_MIN_FREE_PCT", "EO_GPU_LOCK", "EO_RUN_PRIORITY"}

log = logging.getLogger("bench_bot")


class BotError(Exception):
    pass


# ---------------------------------------------------------------- selection (pure)


def eligible(pr: dict, repo: str, authors: list[str]) -> tuple[bool, str]:
    """Whether a pull request may be benched here. Fails closed on missing fields."""
    owner = repo.split("/")[0].lower()
    if pr.get("isCrossRepository") is not False:
        return False, "head is in a fork"
    head_repo = ((pr.get("headRepository") or {}).get("nameWithOwner") or "").lower()
    head_owner = ((pr.get("headRepositoryOwner") or {}).get("login") or "").lower()
    if head_repo != repo.lower() or head_owner != owner:
        return False, f"head is in {head_repo or 'an unknown repository'}"
    if pr.get("baseRefName") != "main":
        return False, f"base is {pr.get('baseRefName')}, not main"
    author = ((pr.get("author") or {}).get("login") or "").lower()
    if authors and author not in {a.lower() for a in authors}:
        return False, f"author {author or '?'} is not listed"
    if any(lb.get("name") == SKIP_LABEL for lb in pr.get("labels") or []):
        return False, f"labelled {SKIP_LABEL}"
    if not re.fullmatch(r"[0-9a-f]{40}", pr.get("headRefOid") or ""):
        return False, "no head SHA"
    return True, ""


def touches_build(files: list[str]) -> bool:
    """True when a change reaches what eo-app is built from: a file under native/
    other than Markdown, docs folders, tests, benches and native/tools/."""
    for f in files:
        if not f.startswith("native/") or f.startswith(NOT_BUILT):
            continue
        parts = f.split("/")
        if f.lower().endswith(".md") or NOT_BUILT_DIRS & {p.lower() for p in parts[1:-1]}:
            continue
        return True
    return False


STREET = {"street_walk", "sidewalk_walk"}
TARGETS = {
    "eo-street": STREET, "eo-streetscape": STREET, "eo-props": STREET, "eo-agents": STREET,
    "eo-frontage": {"kit_street", "sidewalk_walk"},
    "eo-kit": {"kit_street", "elevated_sweep"},
    "eo-assets": {"authored_street", "kit_street"},
    "eo-hills": {"elevated_sweep", "sidewalk_walk"},
    "eo-landmarks": {"street_walk", "elevated_sweep"},
    "eo-structures": {"street_walk", "elevated_sweep"},
    "eo-farshore": {"elevated_sweep"},
}
CPU_ONLY = {"eo-net", "eo-server", "eo-player", "eo-sim", "eo-audio", "eo-ui"}
CORE = {"native/eo-render/src/" + name for name in
        ("draw.wgsl", "look_light.wgsl", "scene.rs")}
SIZES = {"1080p": (1920, 1080), "4K": (3840, 2160)}


def scope_request(body: str | None) -> str:
    m = re.search(r"(?im)^\s*bench-scope:[ \t]*(full|major)\s*$", body or "")
    return m[1].lower() if m else ""


def benchmark_plan(files: list[str], body: str = "") -> dict[str, list[str]]:
    """Union of affected paths. Unknown runtime files keep full 1080p coverage."""
    scope = scope_request(body)
    major = scope == "major"
    paths = set()
    placements = 0
    for f in files:
        if f.startswith(("public/assets/", "public/data/sf/")):
            if not f.endswith((".NOTICE.txt", ".provenance.json", ".md")):
                paths.update({"lawn_walk", "park_trail"} if "/ground/" in f else STANDARD_PATHS)
            continue
        if not touches_build([f]) or f.endswith(("_tests.rs", "_test.rs")):
            continue
        crate = f.split("/")[1]
        if f.endswith((".wgsl", "Cargo.toml", "Cargo.lock")) or f in CORE:
            major |= f in CORE
            paths.update(STANDARD_PATHS)
        elif crate in CPU_ONLY or f in {"native/eo-app/src/net.rs", "native/eo-app/src/audio.rs",
                                       "native/eo-app/src/game_lane.rs", "native/eo-app/src/play/counters.rs"}:
            continue
        elif re.fullmatch(r"native/assets/blender-buildings/b[0-9]+\.js", f):
            placements += 1
        elif f.startswith(("native/assets/audio", "native/assets/radio", "native/assets/animal-sounds")):
            continue
        elif f.startswith(("native/eo-app/src/props/vegetation/", "native/eo-props/src/ground_plants/")):
            paths.update({"park_trail", "hill_scrub", "lawn_walk"})
        elif f.startswith(("native/eo-app/src/props/", "native/eo-app/src/props.rs")):
            paths.update(STREET)
        elif f.startswith("native/assets/") and "manifest" in f:
            paths.update(STREET | {"kit_street", "authored_street"})
        elif crate in {"eo-render", "eo-props", "eo-app"} and any(
                word in f for word in ("vegetation/", "trees", "arbor/", "canopy", "veg_", "ground_plants", "lawn", "sward")):
            paths.update({"tree_street", "under_crown", "lawn_walk", "park_trail"})
        elif crate == "eo-render" and Path(f).stem in {"front_yard", "cc0", "cc0_decals"}:
            paths.update(STREET | {"kit_street", "authored_street"})
        else:
            paths.update(TARGETS.get(crate, STANDARD_PATHS))
    if placements > 1:
        paths.add("authored_street")
    if scope:
        paths.update(STANDARD_PATHS)
    if not paths:
        return {}
    ordered = [p for p in STANDARD_PATHS if p in paths] + sorted(paths.difference(STANDARD_PATHS))
    return {name: ordered for name in SIZES if major or name == "1080p"}


def sha_needs_work(pr_state: dict | None, sha: str, switches: list[str] | tuple = (), scope: str = "") -> bool:
    """Reconsider a completed head when the requested coverage changes."""
    entry = ((pr_state or {}).get("shas") or {}).get(sha)
    if entry is None:
        return True
    if entry.get("status") == "skipped":
        return bool(scope and scope != entry.get("scope"))
    if entry.get("status") in TERMINAL:
        return entry.get("status") in ("done", "carried") and (
            entry.get("switches", []) != list(switches) or entry.get("scope", "") != scope)
    return entry.get("attempts", 0) < MAX_ATTEMPTS


def pr_switches(body: str | None) -> tuple[list[str], list[str]]:
    """The extra switches a pull request's body names on a `bench-args:` line, and the words
    on it that are not taken (not a bare `--switch`, one that steers the run, or past the cap)."""
    m = BENCH_ARGS_LINE.search(body or "")
    if not m:
        return [], []
    taken, ignored = [], []
    for word in m.group(1).replace("`", " ").split():
        if SWITCH.match(word) and word not in RUN_CONTROL and len(taken) < MAX_PR_SWITCHES:
            if word not in taken:
                taken.append(word)
        else:
            ignored.append(word)
    return taken, ignored


def select(prs: list[dict], state: dict, repo: str, authors: list[str]) -> list[dict]:
    """The pull requests whose current head still needs a bench, the longest-waiting first."""
    out = []
    for pr in prs:
        if not eligible(pr, repo, authors)[0]:
            continue
        if sha_needs_work(state.get("prs", {}).get(str(pr["number"])), pr["headRefOid"], pr_switches(pr.get("body"))[0], scope_request(pr.get("body"))):
            out.append(pr)
    def first_seen(pr):
        entry = state.get("prs", {}).get(str(pr["number"]), {}).get("shas", {}).get(pr["headRefOid"], {})
        return entry.get("first_seen", float("inf"))
    return sorted(out, key=lambda p: (first_seen(p), p["number"]))


def recover(state: dict) -> list[str]:
    """Marks runs a dead bot left as "running" as interrupted (only one bot runs; the
    caller holds the lock), so they are retried up to MAX_ATTEMPTS."""
    fixed = []
    for n, pr in state.get("prs", {}).items():
        for sha, entry in pr.get("shas", {}).items():
            if entry.get("status") == "running":
                entry["status"] = "interrupted"
                fixed.append(f"#{n} {sha[:10]}")
    return fixed


def run_args(cfg: dict, switches: list[str] | tuple = ()) -> list[str]:
    """The bench arguments, a pull request's extra switches, and the paths to draw
    (`--segments`), unless "segments" is "all"."""
    segs = cfg.get("segments", STANDARD_PATHS)
    args = list(cfg["bench_args"]) + list(switches)
    if segs and segs != "all":
        args += ["--segments", ",".join(segs)]
    return args


def run_env(environ: dict, wt: Path) -> dict:
    """A bench's environment: no EO_ variable but run-eo.sh's own, the worktree as the
    repository root, and a low ticket in run-eo.sh's queue (a session's bench goes first)."""
    env = {k: v for k, v in environ.items() if not k.startswith("EO_") or k in RUN_EO_VARS}
    env["EO_REPO_ROOT"] = str(wt)
    env["EO_RUN_PRIORITY"] = "low"
    return env


@contextmanager
def release_window(home: Path, wrapper: Path):
    """Give the central worker the single release slot. Never evict a live game."""
    if wrapper.name != "run-eo.sh":
        yield
        return
    # The router checks both leases against this worker and its children.
    if not active_tick(home) or (home / "bot.lock").read_text().split()[0] != str(os.getpid()):
        raise BotError("A release window requires the central worker lease")
    live = Path.home() / ".cache/earth-online/performance"
    live.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (live / "release-window.lock").open("a+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        lease.seek(0)
        lease.truncate()
        lease.write(str(os.getpid()))
        lease.flush()
        try:
            yield
        finally:
            lease.seek(0)
            lease.truncate()
            lease.flush()


def release_env(home: Path, wt: Path) -> dict:
    env = run_env(dict(os.environ), wt)
    env.update(EO_RUN_FINAL="1", EO_CENTRAL_RELEASE=str(os.getpid()), EO_RELEASE_BOT_HOME=str(home))
    return env


def main_key(main_sha: str, bench_args: list[str], machine: str, external: bool) -> str:
    blob = json.dumps([main_sha, list(bench_args), machine, bool(external)])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- disturbance (pure)


def ps_rows(text: str) -> list[tuple[int, int, float, str]]:
    """Rows of `ps -axww -o pid=,ppid=,pcpu=,args=`."""
    rows = []
    for line in text.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        try:
            rows.append((int(parts[0]), int(parts[1]), float(parts[2]), parts[3]))
        except ValueError:
            continue
    return rows


def descendants(rows: list[tuple[int, int, float, str]], root: int) -> set[int]:
    kids: dict[int, list[int]] = {}
    for pid, ppid, _, _ in rows:
        kids.setdefault(ppid, []).append(pid)
    out, todo = set(), [root]
    while todo:
        p = todo.pop()
        if p in out:
            continue
        out.add(p)
        todo += kids.get(p, [])
    return out


def gpu_users(rows: list[tuple[int, int, float, str]], own: set[int]) -> list[str]:
    """Other programs on the GPU, each as "name arg arg" (at most three arguments)."""
    found = []
    for pid, _, cpu, args in rows:
        if pid in own:
            continue
        argv = args.split()
        name = os.path.basename(argv[0]) if argv else ""
        if (GPU_NAME.match(name) and cpu >= IDLE_PCT) or (BLENDER.search(args) and cpu >= BLENDER_BUSY_PCT):
            short = "Blender" if BLENDER.search(args) else name
            found.append(" ".join([short] + [a for a in argv[1:] if a.startswith("--")][:3]))
    return sorted(set(found))


def path_windows(lines: list[tuple[float, str]], names: list[str], t_start: float) -> list[tuple[str, float, float]]:
    """Each bench path's (name, start, end) in wall time, from the run's timestamped
    output: a path ends at its first "[name] ..." line and the next starts there."""
    wanted, seen, out = set(names), set(), []
    prev = t_start
    for t, line in lines:
        if line.startswith("startup: segments"):
            prev = t
            continue
        m = PATH_LINE.match(line)
        if not m or m.group(1) not in wanted:
            continue
        if m.group(1) not in seen:
            seen.add(m.group(1))
            out.append((m.group(1), prev, t))
        prev = t
    return out


def disturbed_paths(windows: list[tuple[str, float, float]], samples: list[tuple[float, list[str]]],
                    names: list[str], pad: float) -> dict[str, list[str]]:
    """The paths another GPU program shared, and which programs. A path whose window
    is unknown counts as shared when anything was seen during the run."""
    out: dict[str, list[str]] = {}
    known = {w[0] for w in windows}
    for name, t0, t1 in windows:
        hits = sorted({p for t, procs in samples if t0 - pad <= t <= t1 + pad for p in procs})
        if hits:
            out[name] = hits
    anything = sorted({p for _, procs in samples for p in procs})
    if anything:
        for name in names:
            if name not in known:
                out[name] = anything
    return out


def splice(run: dict, rerun: dict, names: list[str]) -> dict:
    """`run` with the named paths' results taken from `rerun`."""
    out = json.loads(json.dumps(run))
    fresh = {s["name"]: s for s in rerun.get("segments", [])}
    took = []
    for i, seg in enumerate(out.get("segments", [])):
        if seg["name"] in names and seg["name"] in fresh:
            out["segments"][i] = dict(fresh[seg["name"]], bench_bot_rerun=True)
            took.append(seg["name"])
    out.setdefault("bench_bot", {})["rerun_paths"] = took
    return out


# ---------------------------------------------------------------- comment (pure)


def sanitize(text: str, home: str) -> str:
    return text.replace(home.rstrip("/") + "/", "~/").replace(home, "~")


def comment_body(r: dict, history: list[dict], home: str) -> str:
    """The pull request comment for result `r` (see Bot.bench_pr for its fields)."""
    head, main = r["head"][:10], r.get("main", "")[:10]
    lines = [MARKER, f"### Frame cost: `{head}` merged onto main `{main}`", ""]
    status = r["status"]
    if r.get("coverage"):
        lines += [r["coverage"], ""]
    if status == "queued":
        lines.append(f"Queued for the local bench bot (position {r.get('position', '?')}). "
                     "This comment is edited when the bench starts and when it ends; no session needs to bench this head.")
    elif status == "running":
        lines.append(f"Bench running since {r['started']} ({r.get('plan', '')}). This comment is edited when it ends.")
    elif status == "done":
        if r.get("carried_to"):
            lines += [f"Head `{r['carried_to'][:10]}` changes no file eo-app is built from since `{head}`, "
                      "so this result is its result too; it was not benched again.", ""]
        lines.append(r.get("verdict", ""))
        lines += ["", r["table"].strip(), ""]
        if r.get("disturbed"):
            lines.append("**Paths another GPU program shared** (re-run alone once when it had gone; "
                         "still marked here if the re-run was shared too or could not run):")
            for run, paths in r["disturbed"].items():
                for path, procs in sorted(paths.items()):
                    lines.append(f"- {run}: `{path}`: {', '.join(f'`{p}`' for p in procs)}")
            lines.append("")
        if r.get("reruns"):
            lines.append("Re-run alone (clean): " + "; ".join(f"{k}: {', '.join(v)}" for k, v in sorted(r["reruns"].items()) if v))
            lines.append("")
    elif status == "skipped":
        lines.append(r.get("reason", "Not benched."))
    else:  # conflict, build_failed, error
        lines.append(f"**Not benched: {status.replace('_', ' ')}.** {r.get('reason', '')}")
        if r.get("log_tail"):
            lines += ["", "<details><summary>Log tail</summary>", "", "```", r["log_tail"].strip(), "```", "", "</details>"]
    lines.append("")
    facts = [
        ("Head", f"`{r['head']}`" + (f" (PR #{r['number']})" if r.get("number") else "")),
        ("Main", f"`{r.get('main', '?')}`"),
    ]
    if r.get("switches") or r.get("ignored_switches"):
        facts.append(("Extra switches", (" ".join(f"`{x}`" for x in r.get("switches", [])) or "none")
                      + " (the PR body's `bench-args:` line, on both sides)"
                      + (f"; not taken: {' '.join(f'`{x}`' for x in r['ignored_switches'])}" if r.get("ignored_switches") else "")))
    if r.get("machine"):
        facts.append(("Machine", r["machine"]))
    if r.get("baseline"):
        facts.append(("Main runs", r["baseline"]))
    if r.get("new_runs"):
        facts.append(("Head runs", r["new_runs"]))
    if r.get("bench_ab"):
        facts.append(("bench_ab.py", r["bench_ab"]))
    if r.get("assets"):
        facts.append(("Assets", r["assets"]))
    lines += [f"- {k}: {v}" for k, v in facts]
    if r.get("commands"):
        lines += ["", "<details><summary>Commands</summary>", "", "```sh"] + r["commands"] + ["```", "", "</details>"]
    if history:
        lines += ["", "<details><summary>Earlier heads</summary>", ""]
        lines += [f"- `{h['head'][:10]}` on main `{h.get('main', '')[:10]}` ({h.get('when', '')}): {h.get('summary', '')}" for h in history[-8:]]
        lines += ["", "</details>"]
    lines += ["", "<sub>Engine release check (`native/tools/earth_perf/release.py`): GPU = sum of each pass's `gpu_serial_ms`, "
              "CPU = fastest encode + submit + streaming pump; noise = largest spread between runs of one side. "
              f"Label a pull request `{SKIP_LABEL}` to skip it; add a line `bench-args: --switch ...` to its body "
              "to bench both sides with switches the standard runs leave off.</sub>"]
    body = sanitize("\n".join(lines), home)
    return body if len(body) < 60000 else body[:60000] + "\n\n(truncated)"


def budget_failures(runs):
    """Check the final path samples, including any spliced reruns."""
    failed = set()
    for folder in runs:
        report = load_json(next(Path(folder).glob("bench-*.json")), {})
        for segment in report["segments"]:
            if any(segment["budget"].get(key) != "PASS" for key in ("median_verdict", "p95_verdict", "max_verdict")):
                failed.add(segment["name"])
    return sorted(failed)


def verdict_line(table: str) -> str:
    for line in table.splitlines():
        if line.startswith("Paths with a cost beyond noise:") or line.startswith("Noise unmeasured"):
            return line
    return ""


# ---------------------------------------------------------------- helpers


def now() -> float:
    return time.time()


def stamp(t: float | None = None) -> str:
    return dt.datetime.fromtimestamp(t or now()).astimezone().strftime("%Y-%m-%d %H:%M %Z")


def sh(cmd: list, cwd=None, env=None, check=True, timeout=None, input=None) -> subprocess.CompletedProcess:
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, input=input, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise BotError(f"{shlex.join(str(c) for c in cmd)} exited {r.returncode}: {(r.stderr or r.stdout).strip()[-1500:]}")
    return r


def tail(path: Path, n: int = 40) -> str:
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""


def kill_tree(pid: int) -> None:
    try:
        rows = ps_rows(sh(["ps", "-axww", "-o", "pid=,ppid=,pcpu=,args="], check=False).stdout)
    except Exception:
        rows = []
    for p in sorted(descendants(rows, pid), reverse=True):
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass


def machine_info() -> str:
    def q(*cmd):
        try:
            return sh(list(cmd), check=False).stdout.strip()
        except Exception:
            return "?"
    mem = q("sysctl", "-n", "hw.memsize")
    mem_gb = f"{int(mem) / 2**30:.0f} GB" if mem.isdigit() else "?"
    return (f"{q('sysctl', '-n', 'hw.model')}, {q('sysctl', '-n', 'machdep.cpu.brand_string')}, {mem_gb}, "
            f"macOS {q('sw_vers', '-productVersion')} ({q('sw_vers', '-buildVersion')})")


def load_json(path: Path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


# ---------------------------------------------------------------- GitHub


class GitHub:
    def __init__(self, gh: str, repo: str, dry: bool = False):
        self.gh, self.repo, self.dry = gh, repo, dry
        self._me = None

    def run(self, *args, payload: dict | None = None) -> str:
        r = sh([self.gh, *args], input=json.dumps(payload) if payload is not None else None, timeout=120)
        return r.stdout

    def open_prs(self) -> list[dict]:
        fields = ("number,title,headRefName,headRefOid,baseRefName,isCrossRepository,headRepository,"
                  "headRepositoryOwner,author,isDraft,labels,state,body")
        return json.loads(self.run("pr", "list", "--repo", self.repo, "--state", "open", "--limit", "100", "--json", fields))

    def pr(self, n: int) -> dict:
        return json.loads(self.run("pr", "view", str(n), "--repo", self.repo, "--json", "state,headRefOid"))

    def me(self) -> str:
        if self._me is None:
            self._me = self.run("api", "user", "--jq", ".login").strip()
        return self._me

    def find_comment(self, n: int) -> int | None:
        out = self.run("api", "--paginate", f"repos/{self.repo}/issues/{n}/comments",
                       "--jq", f'.[] | select(.user.login == "{self.me()}") | select(.body | contains("{MARKER}")) | .id')
        ids = [int(x) for x in out.split()]
        return ids[0] if ids else None

    def upsert_comment(self, n: int, cid: int | None, body: str) -> int | None:
        if self.dry:
            log.info("dry run: would post on #%d:\n%s", n, body)
            return cid
        if cid is None:
            cid = self.find_comment(n)
        if cid is not None:
            try:
                self.run("api", "-X", "PATCH", f"repos/{self.repo}/issues/comments/{cid}", "--input", "-", payload={"body": body})
                return cid
            except BotError as e:
                log.warning("editing comment %s failed (%s); posting a new one", cid, e)
        out = self.run("api", "-X", "POST", f"repos/{self.repo}/issues/{n}/comments", "--input", "-", payload={"body": body})
        return int(json.loads(out)["id"])


# ---------------------------------------------------------------- the bot


class Paused(Exception):
    pass


class Superseded(Exception):
    pass


class Bot:
    def __init__(self, cfg: dict, dry: bool = False):
        self.cfg = cfg
        self.home = Path(cfg["home"]).expanduser()
        self.repo_dir = Path(cfg["repo_dir"]).expanduser()
        self.dry = dry
        self.gh = GitHub(cfg.get("gh") or shutil.which("gh") or "gh", cfg["repo"], dry)
        self.state_path = self.home / "state.json"
        self.state = load_json(self.state_path, {})
        self.state.setdefault("prs", {})
        self.state.setdefault("main_cache", {})
        self.child: subprocess.Popen | None = None
        self._machine: str | None = None
        self._checkout: Path | None = None

    # -- plumbing

    @property
    def machine(self) -> str:
        if self._machine is None:
            self._machine = machine_info()
        return self._machine

    def save(self) -> None:
        if not self.dry:
            save_json(self.state_path, self.state)

    def paused(self) -> bool:
        return (self.home / "PAUSE").exists()

    def check_pause(self) -> None:
        if self.paused():
            raise Paused()

    def git(self, *args, cwd: Path | None = None, check=True, timeout=600) -> str:
        return sh(["git", "-C", cwd or self.repo_dir, *args], check=check, timeout=timeout).stdout.strip()

    def fetch(self, src: str, dst: str) -> str:
        self.git("fetch", "--quiet", "--no-write-fetch-head", "--no-tags", "origin", f"+{src}:{dst}")
        return self.git("rev-parse", dst)

    def pr_state(self, n: int) -> dict:
        return self.state["prs"].setdefault(str(n), {"shas": {}, "history": []})

    def builds_same(self, old: str, new: str) -> bool:
        """True when `new` changes no file eo-app is built from since `old` (both fetched);
        False when git cannot tell (an object gone), so the head is benched."""
        r = sh(["git", "-C", self.repo_dir, "diff", "--name-only", "--no-renames", "-z", old, new], check=False, timeout=120)
        return r.returncode == 0 and not any(
            touches_build([f]) or f.startswith(("public/assets/", "public/data/sf/"))
            for f in r.stdout.split("\0"))

    # -- worktrees and builds

    def worktree(self, sha: str) -> Path:
        """Main runs finish before the trial merge. Never adopt a pre-existing tree."""
        if self._checkout is None:
            wt = Path(tempfile.mkdtemp(prefix=".earth-release-", dir=self.home))
            try:
                self.git("worktree", "add", "--detach", "--quiet", str(wt), sha)
            except BaseException:
                if wt.is_dir() and not any(wt.iterdir()):
                    wt.rmdir()
                raise
            self._checkout = wt
            ext = self.cfg.get("external")
            link = wt / "external"
            if ext and Path(ext).expanduser().is_dir() and not os.path.lexists(link):
                link.symlink_to(Path(ext).expanduser())
        else:
            wt = self._checkout
            self.check_checkout(wt)
            self.git("checkout", "--quiet", "--detach", "--no-overwrite-ignore", sha, cwd=wt)
        return wt

    def check_checkout(self, wt: Path) -> None:
        if (wt.is_symlink() or not (wt / ".git").is_file()
                or self.git("rev-parse", "--abbrev-ref", "HEAD", cwd=wt) != "HEAD"
                or self.git("status", "--porcelain", "--untracked-files=normal", cwd=wt)):
            raise BotError(f"Release checkout changed. Preserving {wt}")

    def cleanup(self) -> None:
        wt = self._checkout
        if wt is not None:
            self.check_checkout(wt)
            self.git("worktree", "remove", str(wt))
            self._checkout = None

    def merge(self, wt: Path, head: str) -> bool:
        r = sh(["git", "-C", wt, "-c", "user.name=bench-bot", "-c", "user.email=bench-bot@localhost",
                "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
                "merge", "--no-ff", "--no-edit", "--quiet", head], check=False, timeout=600)
        if r.returncode != 0:
            self.git("merge", "--abort", cwd=wt, check=False)
            return False
        return True

    def build(self, wt: Path, side: str, out: Path) -> Path:
        target = self.home / "target"
        env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_BUILD_JOBS=str(self.cfg.get("jobs", 6)))
        cargo = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo")
        out.mkdir(parents=True, exist_ok=True)
        blog = out / f"build-{side}.log"
        t0 = now()
        with open(blog, "w") as f:
            rc = subprocess.call(["nice", "-n", "10", cargo, "build", "--release", "-p", "eo-app"],
                                 cwd=wt / "native", env=env, stdout=f, stderr=subprocess.STDOUT,
                                 timeout=self.cfg.get("build_timeout_s", 7200))
        log.info("build %s: exit %d in %.0f s", side, rc, now() - t0)
        if rc != 0:
            raise BuildFailed(blog)
        bins = self.home / "bins"
        bins.mkdir(exist_ok=True)
        dest = bins / f"eo-app-{side}"
        shutil.copy2(target / "release" / "eo-app", dest)
        return dest

    # -- one bench run, watched

    def bench_once(self, binary: Path, wt: Path, out: Path, label: str, extra: list[str] | None = None,
                   switches: list[str] | tuple = ()) -> dict:
        """Runs one bench through run-eo.sh and returns {dir, json, disturbed, seconds}."""
        dest = out / label
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        env = release_env(self.home, wt)
        # A re-run names its own paths.
        args = [*self.cfg["bench_args"], *switches] if extra and "--segments" in extra else run_args(self.cfg, switches)
        cmd = [str(Path(self.cfg["run_eo"]).expanduser()), str(binary), *args, *(extra or []),
               "--out", str(dest), "--label", label]
        log.info("bench %s: %s", label, shlex.join(cmd))
        lines: list[tuple[float, str]] = []
        samples: list[tuple[float, list[str]]] = []
        poll = float(self.cfg.get("poll_s", 2.0))
        t0 = now()
        with open(out / f"{label}.log", "w") as flog:
            self.child = subprocess.Popen(cmd, cwd=wt / "native", env=env, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
            child = self.child
            done = threading.Event()

            def sampler():
                me = os.getpid()
                while not done.wait(poll):
                    try:
                        rows = ps_rows(sh(["ps", "-axww", "-o", "pid=,ppid=,pcpu=,args="], check=False, timeout=30).stdout)
                    except Exception:
                        continue
                    own = descendants(rows, me)
                    # Only while our eo-app is up: the queue wait does not count.
                    ours = [a for p, _, _, a in rows if p in own and os.path.basename(a.split()[0]) == binary.name]
                    if ours:
                        samples.append((now(), gpu_users(rows, own)))

            th = threading.Thread(target=sampler, daemon=True)
            th.start()
            limit = float(self.cfg.get("run_timeout_s", 3 * 3600))

            def overrun():
                log.error("bench %s: over %.0f s (queue wait included); stopping it", label, limit)
                kill_tree(child.pid)

            watchdog = threading.Timer(limit, overrun)
            watchdog.daemon = True
            watchdog.start()
            try:
                for line in child.stdout:
                    t = now()
                    flog.write(f"{t:.3f} {line}")
                    if line.startswith("[") or line.startswith("startup: segments"):
                        lines.append((t, line.rstrip("\n")))
                rc = child.wait()
            finally:
                watchdog.cancel()
                done.set()
                th.join(timeout=10)
                if child.poll() is None:
                    kill_tree(child.pid)
                child.stdout.close()
                self.child = None
        found = sorted(glob.glob(str(dest / "bench-*.json")))
        if rc != 0 or len(found) != 1:
            raise RunFailed(label, rc, out / f"{label}.log")
        result = load_json(Path(found[0]), {})
        names = [s["name"] for s in result.get("segments", [])]
        expected = args + (extra or [])
        for flag in ("--width", "--height"):
            if flag in expected and result.get("settings", {}).get(flag[2:]) != int(expected[expected.index(flag) + 1]):
                raise BotError(f"{label}: unexpected {flag} in benchmark output")
        if "--segments" in expected and set(names) != set(expected[expected.index("--segments") + 1].split(",")):
            raise BotError(f"{label}: incomplete benchmark paths: {names}")
        windows = path_windows(lines, names, t0)
        busy = [s for s in samples if s[1]]
        disturbed = disturbed_paths(windows, busy, names, pad=poll)
        log.info("bench %s: exit %d in %.0f s, %d paths, %d shared", label, rc, now() - t0, len(names), len(disturbed))
        return {"dir": str(dest), "json": found[0], "disturbed": disturbed, "seconds": now() - t0}

    def gpu_quiet(self, wait_s: float) -> bool:
        """Waits up to wait_s for no other GPU program; True when there is none."""
        end = now() + wait_s
        while True:
            rows = ps_rows(sh(["ps", "-axww", "-o", "pid=,ppid=,pcpu=,args="], check=False).stdout)
            if not gpu_users(rows, descendants(rows, os.getpid())):
                return True
            if now() > end:
                return False
            self.check_pause()
            time.sleep(15)

    def bench_side(self, binary: Path, wt: Path, out: Path, side: str, head_check=None,
                   switches: list[str] | tuple = ()) -> tuple[list[str], dict, dict]:
        """ROUNDS runs of one side; a path another GPU program shared is re-run alone
        once, after that program ends, and spliced in when the re-run was not shared.
        Returns (run dirs for bench_ab, disturbed {run: {path: procs}}, re-run {run: paths})."""
        with release_window(self.home, Path(self.cfg["run_eo"])):
            return self.bench_rounds(binary, wt, out, side, head_check, switches)

    def bench_rounds(self, binary, wt, out, side, head_check, switches):
        dirs, disturbed, reruns = [], {}, {}
        for i in range(1, int(self.cfg.get("rounds", ROUNDS)) + 1):
            self.check_pause()
            if head_check:
                head_check()
            label = f"{side}-{i}"
            r = self.bench_once(binary, wt, out, label, switches=switches)
            run_dir, shared = r["dir"], r["disturbed"]
            if shared and self.cfg.get("rerun_disturbed", True):
                names = sorted(shared)
                if self.gpu_quiet(self.cfg.get("quiet_wait_s", 0)):
                    rr = self.bench_once(binary, wt, out, f"{label}-rerun", ["--segments", ",".join(names)], switches)
                    clean = [n for n in names if n not in rr["disturbed"]]
                    if clean:
                        merged = splice(load_json(Path(r["json"]), {}), load_json(Path(rr["json"]), {}), clean)
                        mdir = out / f"{label}-merged"
                        mdir.mkdir(exist_ok=True)
                        save_json(mdir / f"bench-{label}-merged.json", merged)
                        run_dir = str(mdir)
                        reruns[label] = clean
                        shared = {n: p for n, p in shared.items() if n not in clean}
                else:
                    log.info("%s: another program is still drawing; keeping the shared paths flagged", label)
            if shared:
                disturbed[label] = shared
            dirs.append(run_dir)
        return dirs, disturbed, reruns

    # -- bench_ab

    def bench_ab(self) -> tuple[Path, str]:
        """bench_ab.py from the first ref that has it (main once it merges, else its branch)."""
        for ref in self.cfg.get("bench_ab_refs", ["refs/bench-bot/main", "refs/heads/tools/bench-ab"]):
            r = sh(["git", "-C", self.repo_dir, "rev-parse", "--verify", "--quiet", f"{ref}:native/tools/bench_ab.py"], check=False)
            if r.returncode == 0:
                blob = r.stdout.strip()
                commit = self.git("rev-parse", "--short=10", ref)
                path = self.home / "bench_ab.py"
                path.write_text(self.git("cat-file", "blob", blob) + "\n")
                return path, f"`{ref.replace('refs/heads/', '').replace('refs/bench-bot/', 'origin/')}` at `{commit}` (blob `{blob[:10]}`)"
        raise BotError("no bench_ab.py in " + ", ".join(self.cfg.get("bench_ab_refs", [])))

    def compare(self, base: list[str], new: list[str], out: Path) -> tuple[str, str]:
        script, desc = self.bench_ab()
        cmd = [sys.executable, "-I", str(script), "compare", "--base", *base, "--new", *new, "--md", "--json", str(out / "compare.json")]
        r = sh(cmd, timeout=300)
        table = r.stdout.replace(" (over budget unloaded)", "") if out.name == "4K" else r.stdout
        (out / "compare.md").write_text(table)
        return table, desc

    # -- main's runs, once per key

    def cached_baseline(self, main_sha: str, switches: list[str] | tuple = ()) -> tuple[str, dict | None]:
        key = main_key(main_sha, run_args(self.cfg, switches), self.machine, bool(self.cfg.get("external")))
        entry = self.state["main_cache"].get(key)
        max_age = float(self.cfg.get("main_max_age_h", 48)) * 3600
        if entry and entry.get("runs") and all(Path(d).exists() for d in entry["runs"]) and now() - entry["when"] < max_age \
                and len(entry["runs"]) >= int(self.cfg.get("rounds", ROUNDS)):
            return key, entry
        return key, None

    def baseline(self, main_sha: str, switches: list[str] | tuple = ()) -> dict:
        key, entry = self.cached_baseline(main_sha, switches)
        if entry:
            return entry
        external = bool(self.cfg.get("external"))
        out = self.home / "results" / "main" / f"{main_sha[:12]}-{key}-{int(now())}"
        log.info("main %s: no cached runs (key %s); building and benching main", main_sha[:10], key)
        wt = self.worktree(main_sha)
        try:
            binary = self.build(wt, "main", out)
        except BuildFailed as e:
            raise BotError(f"main `{main_sha[:10]}` does not build:\n{tail(e.log, 15)}")
        dirs, disturbed, reruns = self.bench_side(binary, wt, out, "main", switches=switches)
        entry = {"main": main_sha, "args": run_args(self.cfg, switches), "machine": self.machine, "external": external,
                 "runs": dirs, "disturbed": disturbed, "reruns": reruns, "when": now(), "key": key}
        self.state["main_cache"] = {k: v for k, v in self.state["main_cache"].items() if now() - v.get("when", 0) < 7 * 86400}
        self.state["main_cache"][key] = entry
        self.save()
        return entry

    # -- one pull request

    def post(self, pr: dict, r: dict) -> None:
        ps = self.pr_state(pr["number"])
        body = comment_body(dict(r, number=pr["number"]), ps.get("history", []), str(Path.home()))
        try:
            ps["comment_id"] = self.gh.upsert_comment(pr["number"], ps.get("comment_id"), body)
        except BotError as e:
            log.error("posting on #%d failed: %s", pr["number"], e)
        self.save()

    @contextmanager
    def profile(self, name, paths):
        original = self.cfg
        width, height = SIZES[name]
        args = [*original["bench_args"], "--width", str(width), "--height", str(height)]
        self.cfg = dict(original, bench_args=args, segments=paths)
        try:
            yield
        finally:
            self.cfg = original

    def bench_pr(self, pr: dict, main_sha: str) -> None:
        n, head = pr["number"], pr["headRefOid"]
        switches, ignored = pr_switches(pr.get("body"))
        ps = self.pr_state(n)
        entry = ps["shas"].setdefault(head, {"first_seen": now()})
        entry.update(status="running", started=now(), attempts=entry.get("attempts", 0) + 1, main=main_sha, pid=os.getpid(),
                     switches=switches)
        self.save()
        out = self.home / "results" / f"pr-{n}" / f"{head[:12]}-{main_sha[:12]}"
        out.mkdir(parents=True, exist_ok=True)
        rounds = int(self.cfg.get("rounds", ROUNDS))
        profiles = pr["profiles"]
        coverage = " / ".join(f"{name} · {', '.join(paths)}" for name, paths in profiles.items())
        base = {"head": head, "main": main_sha, "machine": self.machine, "started": stamp(),
                "switches": switches, "ignored_switches": ignored, "profiles": profiles, "coverage": coverage,
                "assets": ("`external/` linked (the live checkout's optional assets)" if self.cfg.get("external")
                           else "no `external/` (no people, CC0 scans or sign art)"),
                "plan": f"{rounds} runs per resolution against matching main runs"}

        follow = {"head": head}

        def head_check():
            cur = self.gh.pr(n)
            if cur.get("state") != "OPEN":
                raise Superseded()
            new = cur.get("headRefOid")
            if new == follow["head"]:
                return
            # A push that changes no built file (a README fix) keeps the bench: its result is the new head's too.
            if new and self.fetch(f"refs/pull/{n}/head", f"refs/bench-bot/pr-{n}") == new and self.builds_same(head, new):
                log.info("#%d: head moved to %s, no built file changed since %s; benching on", n, new[:10], head[:10])
                follow["head"] = new
                return
            raise Superseded()

        self.post(pr, dict(base, status="running"))
        try:
            baselines = {}
            for name, paths in profiles.items():
                head_check()
                with self.profile(name, paths):
                    baselines[name] = self.baseline(main_sha, switches)
            head_check()
            wt = self.worktree(main_sha)
            if not self.merge(wt, head):
                return self.finish(pr, entry, dict(base, status="conflict",
                                   reason=f"The head does not merge cleanly onto main `{main_sha[:10]}`; merge main into the branch and push."))
            merged = self.git("rev-parse", "HEAD", cwd=wt)
            binary = self.build(wt, "pr", out)
            tables, verdicts = [], []
            cmds = [f"git merge --no-ff {head[:10]}   # onto main {main_sha[:10]} -> {merged[:10]}",
                    "cargo build --release -p eo-app"]
            all_disturbed, all_reruns = {}, {}
            for name, paths in profiles.items():
                mainrun = baselines[name]
                folder = out / name
                folder.mkdir(exist_ok=True)
                with self.profile(name, paths):
                    args = shlex.join(run_args(self.cfg, switches))
                    cmds.append(f"EO_RUN_FINAL=1 EO_RUN_PRIORITY=low {self.cfg['run_eo']} eo-app {args}  # {rounds} runs per side")
                    dirs, disturbed, reruns = self.bench_side(binary, wt, folder, "new", head_check, switches)
                table, ab = self.compare(mainrun["runs"], dirs, folder)
                if name == "1080p":
                    failures = budget_failures(dirs)
                    table += "\n\n1080p median, p95 or max over budget (load-sensitive): " + (", ".join(failures) or "none")
                title = name if name == "1080p" else "4K (diagnostic only)"
                tables.append(f"#### {title}\n\n{table}")
                verdicts.append(f"{name} {verdict_line(table)}")
                for result, field, current in [(all_disturbed, "disturbed", disturbed), (all_reruns, "reruns", reruns)]:
                    result.update({f"{name} main {k}": v for k, v in mainrun[field].items()})
                    result.update({f"{name} {k}": v for k, v in current.items()})
            table = "\n\n".join(tables)
            verdict = " / ".join(verdicts)
            try:
                head_check()  # a last look: a docs push in the final minutes is carried too
            except Superseded:
                pass  # a code push in the final minutes: this head's result stands; the new head is benched next
            if follow["head"] != head:
                base["carried_to"] = follow["head"]
                ps["shas"][follow["head"]] = {"first_seen": now(), "status": "carried", "from": head,
                                               "switches": switches, "scope": entry.get("scope", ""), "ended": now()}
            self.finish(pr, entry, dict(
                base, status="done", table=table, verdict=f"**{verdict}**" if verdict else "",
                disturbed=all_disturbed, reruns=all_reruns, bench_ab=ab, commands=cmds,
                baseline=", ".join(f"{key} {stamp(val['when'])}" for key, val in baselines.items()),
                new_runs=f"{rounds} runs per resolution, ended {stamp()}"), summary=verdict or "done")
        except BuildFailed as e:
            self.finish(pr, entry, dict(base, status="build_failed", reason="`cargo build --release -p eo-app` failed on the merge.",
                                        log_tail=tail(e.log)))
        except RunFailed as e:
            entry["status"] = "error"
            log.error("#%d: %s", n, e)
            self.post(pr, dict(base, status="error", reason=f"The bench run {e.label} failed or wrote no unique result (exit {e.rc}); "
                               f"it is retried, {MAX_ATTEMPTS} attempts at most.", log_tail=tail(e.log)))
        except Superseded:
            entry["status"] = "superseded"
            log.info("#%d: head moved or the PR closed while %s was benched", n, head[:10])
            self.save()
        except Paused:
            entry.update(status="paused", attempts=entry["attempts"] - 1)
            self.save()
            raise
        except (BotError, OSError, subprocess.TimeoutExpired) as e:
            entry["status"] = "error"
            log.error("#%d: %s", n, e)
            self.post(pr, dict(base, status="error", reason=f"{e}"[:1500] + f" (retried, {MAX_ATTEMPTS} attempts at most)"))

    def finish(self, pr: dict, entry: dict, r: dict, summary: str | None = None) -> None:
        entry.update(status=r["status"], ended=now())
        self.post(pr, r)
        ps = self.pr_state(pr["number"])
        if r["status"] == "done":
            ps["last"] = r  # carried to a later head that changes no built file
        ps["history"] = [h for h in ps.get("history", []) if h["head"] != r["head"]] + [
            {"head": r["head"], "main": r.get("main", ""), "when": stamp(), "summary": summary or r["status"].replace("_", " ")}]
        self.save()

    # -- a tick

    def plan(self) -> tuple[str, list[dict]]:
        """Fetch main and eligible heads and select comparisons from the full PR diff."""
        prs = self.gh.open_prs()
        main_sha = self.fetch("refs/heads/main", "refs/bench-bot/main")
        open_numbers = {str(p["number"]) for p in prs}
        for ref in self.git("for-each-ref", "--format=%(refname)", "refs/bench-bot/").split():
            m = re.fullmatch(r"refs/bench-bot/pr-(\d+)", ref)
            if m and m.group(1) not in open_numbers and not self.dry:
                self.git("update-ref", "-d", ref)
        for pr in prs:
            ok, why = eligible(pr, self.cfg["repo"], self.cfg.get("authors", []))
            if not ok:
                log.debug("#%s: not benched: %s", pr.get("number"), why)
        todo = []
        for pr in select(prs, self.state, self.cfg["repo"], self.cfg.get("authors", [])):
            n, head = pr["number"], pr["headRefOid"]
            got = self.fetch(f"refs/pull/{n}/head", f"refs/bench-bot/pr-{n}")
            if got != head:
                log.info("#%d: fetched %s, listed %s; next tick", n, got[:10], head[:10])
                continue
            entry = self.pr_state(n)["shas"].setdefault(head, {"first_seen": now()})
            mb = self.git("merge-base", "refs/bench-bot/main", head)
            files = self.git("diff", "--name-only", "--no-renames", "-z", mb, head).strip("\0").split("\0")
            plan = benchmark_plan(files, pr.get("body"))
            scope = scope_request(pr.get("body"))
            switches = pr_switches(pr.get("body"))[0]
            if entry.get("scope", "") != scope or entry.get("switches", []) != switches:
                entry.update(status="queued", attempts=0)
            entry.update(scope=scope, switches=switches)
            pr["profiles"] = plan
            if not plan:
                entry.update(status="skipped", reason="no scene benchmark needed", ended=now())
                log.info("#%d %s: skipped (no scene benchmark needed)", n, head[:10])
                if self.dry:
                    print(f"#{n} {head[:10]} skip scene benchmark")
                continue
            last = self.pr_state(n).get("last") or {}
            if (last.get("head") not in (None, head) and last.get("switches", []) == switches
                    and last.get("profiles") == plan and self.builds_same(last["head"], head)):
                entry.update(status="carried", ended=now(), **{"from": last["head"]})
                log.info("#%d %s: carried from %s (no built file changed)", n, head[:10], last["head"][:10])
                self.post(pr, dict(last, carried_to=head))
                continue
            todo.append(pr)
        self.save()
        return main_sha, todo

    def nightly(self, main_sha, clock):
        """Refresh full baselines once in the local overnight window, after PRs."""
        if not 2 <= clock.hour < 6:
            return
        day = clock.date().isoformat()
        for name in SIZES:
            history = self.state.setdefault("nightly", {})
            previous = history.get(name, {})
            if previous.get("day") == day:
                continue
            if self.dry:
                print(f"nightly main {day} {name}")
                continue
            self.check_pause()
            with self.profile(name, STANDARD_PATHS):
                # Reuse today's PR baseline if one was already measured.
                self.cfg["main_max_age_h"] = clock.hour + clock.minute / 60
                current = self.baseline(main_sha)
            out = self.home / "results" / "nightly" / day / name
            out.mkdir(parents=True, exist_ok=True)
            result = dict(current, day=day)
            if name == "1080p":
                result["budget_failures"] = budget_failures(current["runs"])
            if (previous.get("runs") and previous.get("machine") == current.get("machine")
                    and previous.get("args") == current.get("args") and previous.get("external") == current.get("external")
                    and all(Path(d).exists() for d in previous["runs"])):
                table, _ = self.compare(previous["runs"], current["runs"], out)
                result["comparison"] = verdict_line(table)
            save_json(out / "summary.json", result)
            history[name] = result
            self.save()
            log.info("nightly %s %s: %s", day, name, out)

    def tick(self) -> int:
        try:
            return self._tick()
        finally:
            self.cleanup()

    def _tick(self) -> int:
        fixed = recover(self.state)
        if fixed:
            log.warning("interrupted runs from a previous bot: %s", ", ".join(fixed))
            self.save()
        if self.paused():
            log.info("paused (%s); nothing started", self.home / "PAUSE")
            return 0
        main_sha, todo = self.plan()
        for pos, pr in enumerate(todo, 1):
            ps = self.pr_state(pr["number"])
            entry = ps["shas"][pr["headRefOid"]]
            if entry.get("announced") != main_sha and pos > 1:
                self.post(pr, {"status": "queued", "head": pr["headRefOid"], "main": main_sha, "position": pos})
                entry["announced"] = main_sha
        if self.dry:
            self.nightly(main_sha, dt.datetime.now())
            for pr in todo:
                print(f"#{pr['number']} {pr['headRefOid'][:10]} {pr['title']} {pr['profiles']}")
            return 0
        for pr in todo:
            self.check_pause()
            cur = self.gh.pr(pr["number"])
            if cur.get("state") != "OPEN" or cur.get("headRefOid") != pr["headRefOid"]:
                continue
            log.info("#%d %s: bench against main %s", pr["number"], pr["headRefOid"][:10], main_sha[:10])
            self.bench_pr(pr, main_sha)
        self.nightly(main_sha, dt.datetime.now())
        return 0


class BuildFailed(Exception):
    def __init__(self, log_path: Path):
        super().__init__(str(log_path))
        self.log = log_path


class RunFailed(Exception):
    def __init__(self, label: str, rc: int, log_path: Path):
        super().__init__(f"{label} wrote no result (exit {rc})")
        self.label, self.rc, self.log = label, rc, log_path


# ---------------------------------------------------------------- config, lock, install


def default_config(home: Path, repo_dir: Path | None) -> dict:
    ext = repo_dir / "external" if repo_dir else None
    return {
        "repo": REPO,
        "repo_dir": str(repo_dir) if repo_dir else "",
        "home": str(home),
        "run_eo": str(Path.home() / "Code/earth/eo-critic/tools/run-eo.sh"),
        "external": str(ext) if ext and ext.is_dir() else "",
        "bench_args": BENCH_ARGS,
        "rounds": ROUNDS,
        "authors": [REPO.split("/")[0]],
        "jobs": 6,
        "main_max_age_h": 48,
        "rerun_disturbed": True,
        "quiet_wait_s": 0,  # re-run shared paths only if nothing draws as the run ends
        "poll_s": 2.0,
        "build_timeout_s": 7200,
        "run_timeout_s": 3 * 3600,
        "bench_ab_refs": ["refs/bench-bot/main", "refs/heads/tools/bench-ab"],
        "interval_s": 300,
    }


def repo_root_of(path: Path) -> Path | None:
    r = sh(["git", "-C", path, "rev-parse", "--path-format=absolute", "--git-common-dir"], check=False)
    return Path(r.stdout.strip()).parent if r.returncode == 0 else None


def setup_logging(home: Path, verbose: bool) -> None:
    home.mkdir(parents=True, exist_ok=True)
    h = logging.handlers.RotatingFileHandler(home / "bot.log", maxBytes=5 << 20, backupCount=3)
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(h)
    s = logging.StreamHandler(sys.stderr)
    s.setFormatter(logging.Formatter("bench_bot: %(message)s"))
    log.addHandler(s)
    log.setLevel(logging.DEBUG if verbose else logging.INFO)


def take_lock(home: Path, *, wait=False):
    """An exclusive lock for the whole tick; released by the kernel if the bot dies."""
    f = open(home / "bot.lock", "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.seek(0)
        holder = f.read().strip()
        f.close()
        return None, holder
    f.seek(0)
    f.truncate()
    f.write(f"{os.getpid()} {stamp()}\n")
    f.flush()
    return f, ""


def plist_text(template: str, cfg: dict, script: Path) -> str:
    path = os.pathsep.join(dict.fromkeys([str(Path.home() / ".cargo/bin"), str(Path.home() / ".local/bin"),
                                          "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"]))
    subs = {"LABEL": LABEL, "PYTHON": shutil.which("python3") or sys.executable, "SCRIPT": str(script), "HOME_DIR": cfg["home"],
            "PATH": path, "INTERVAL": str(int(cfg.get("interval_s", 300)))}
    for k, v in subs.items():
        template = template.replace("{{" + k + "}}", v.replace("&", "&amp;").replace("<", "&lt;"))
    return template


def publish_worker(script: Path) -> None:
    """A tick can start at any moment. Publish only a complete, standalone file."""
    source = Path(__file__).read_bytes()
    compile(source, str(script), "exec")
    with tempfile.TemporaryDirectory(dir=script.parent) as staging:
        candidate = Path(staging) / script.name
        candidate.write_bytes(source)
        os.replace(candidate, script)


def install(cfg_path: Path, cfg: dict) -> int:
    home = Path(cfg["home"]).expanduser()
    home.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve()
    script = home / "bench_bot.py"
    publish_worker(script)
    if not cfg_path.exists():
        save_json(cfg_path, cfg)
    template = (here.parents[1] / "bench-bot.plist.template").read_text()
    agents = Path.home() / "Library/LaunchAgents"
    agents.mkdir(parents=True, exist_ok=True)
    plist = agents / f"{LABEL}.plist"
    plist.write_text(plist_text(template, load_json(cfg_path, cfg), script))
    domain = f"gui/{os.getuid()}"
    sh(["launchctl", "bootout", f"{domain}/{LABEL}"], check=False)
    sh(["launchctl", "bootstrap", domain, plist])
    print(f"installed {script}\nconfig {cfg_path}\nagent {plist} (every {cfg.get('interval_s', 300)} s)")
    return 0


def uninstall() -> int:
    sh(["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"], check=False)
    plist = Path.home() / f"Library/LaunchAgents/{LABEL}.plist"
    if plist.exists():
        plist.unlink()
    print(f"agent {LABEL} unloaded; the bot folder is kept")
    return 0


def default_home() -> Path:
    return Path(os.environ.get("BENCH_BOT_HOME", Path.home() / "Code/earth/bench-bot")).expanduser()


def active_tick(home: Path) -> bool:
    """The pid text can be stale. Read the lease without rewriting it."""
    try:
        with (home / "bot.lock").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        pass
    except BlockingIOError:
        return True
    return False


def agent_loaded(home: Path) -> bool:
    plist = Path.home() / f"Library/LaunchAgents/{LABEL}.plist"
    if not shutil.which("launchctl") or not plist.is_file():
        return False
    args = plistlib.loads(plist.read_bytes()).get("ProgramArguments", [])
    return (str(home / "bench_bot.py") in args
            and sh(["launchctl", "print", f"gui/{os.getuid()}/{LABEL}"], check=False, timeout=3).returncode == 0)


def summary() -> dict:
    """Bounded local results for the engine status command, even without a game."""
    home = default_home()
    try:
        if not (home / "config.json").exists():
            return {"state": "unconfigured"}
        path = home / "state.json"
        state = json.loads(path.read_text()) if path.exists() else {}
        running = active_tick(home)
        result = dict(state="running" if running else "idle", paused=(home / "PAUSE").exists(),
                      agent_loaded=agent_loaded(home), nightly={})
        for name, info in state.get("nightly", {}).items():
            result["nightly"][name] = {k: info[k] for k in ("day", "main", "comparison", "budget_failures") if k in info}
        latest = 0
        for number, pr in state.get("prs", {}).items():
            for head, entry in pr.get("shas", {}).items():
                when = entry.get("ended") or entry.get("started") or entry.get("first_seen") or 0
                if when > latest:
                    latest = when
                    status = entry.get("status", "queued")
                    if status == "running" and not running:
                        status = "interrupted"
                    result["latest_pr"] = dict(number=int(number), head=head, main=entry.get("main"),
                                               status=status, when=stamp(when))
        return result
    except (OSError, ValueError, TypeError, AttributeError, OverflowError, plistlib.InvalidFileException,
            subprocess.TimeoutExpired):
        return {"state": "unavailable"}


def status(cfg: dict) -> int:
    home = Path(cfg["home"]).expanduser()
    state = load_json(home / "state.json", {})
    print(f"bot folder {home}")
    print("PAUSED" if (home / "PAUSE").exists() else "not paused")
    print("a tick is running" if active_tick(home) else "no tick running now")
    print(f"launchd agent {LABEL}: {'loaded' if agent_loaded(home) else 'not loaded'}")
    for n, pr in sorted(state.get("prs", {}).items(), key=lambda kv: int(kv[0])):
        for sha, e in pr.get("shas", {}).items():
            when = stamp(e.get("ended") or e.get("started") or e.get("first_seen"))
            print(f"  #{n} {sha[:10]} {e.get('status', '?'):12} attempts {e.get('attempts', 0)}  {when}")
    for name, e in state.get("nightly", {}).items():
        print(f"nightly {e['day']} {name} {e['main'][:10]} {e.get('comparison', '')} "
              f"budget failures: {e.get('budget_failures', 'diagnostic only')}")
    for key, e in state.get("main_cache", {}).items():
        print(f"  main {e['main'][:10]} {key} {len(e['runs'])} runs {stamp(e['when'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tick", "plan", "install", "update", "uninstall", "status", "pause", "resume"])
    ap.add_argument("--home", default=str(default_home()),
                    help="the bot folder (default ~/Code/earth/bench-bot)")
    ap.add_argument("--repo-dir", help="the local clone the worktrees come from (default: this script's)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    home = Path(a.home).expanduser().absolute()
    cfg_path = home / "config.json"
    repo_dir = Path(a.repo_dir) if a.repo_dir else repo_root_of(Path(__file__).resolve().parent)
    cfg = default_config(home, repo_dir)
    cfg.update(load_json(cfg_path, {}))
    if a.repo_dir:
        cfg["repo_dir"] = a.repo_dir
    if Path(cfg["home"]).expanduser().resolve() != home.resolve():
        ap.error("config.json must describe the selected bot folder")
    if a.cmd == "install":
        if not cfg.get("repo_dir"):
            ap.error("run install from a checkout, or pass --repo-dir")
        return install(cfg_path, cfg)
    if a.cmd == "update":
        script = home / "bench_bot.py"
        if not cfg_path.is_file() or not script.is_file() or script.is_symlink():
            ap.error("no installed worker here, use install first")
        publish_worker(script)
        print(f"updated {script} for the next tick")
        return 0
    if a.cmd == "uninstall":
        return uninstall()
    if a.cmd == "status":
        return status(cfg)
    if a.cmd == "pause":
        home.mkdir(parents=True, exist_ok=True)
        (home / "PAUSE").write_text(f"paused {stamp()}\n")
        print(f"paused: no new bench starts (a running one finishes its current run); remove {home / 'PAUSE'} or run resume")
        return 0
    if a.cmd == "resume":
        (home / "PAUSE").unlink(missing_ok=True)
        print("resumed")
        return 0
    setup_logging(home, a.verbose)
    if not cfg.get("repo_dir"):
        log.error("no repo_dir in %s", cfg_path)
        return 2
    lock, holder = take_lock(home)
    if lock is None:
        log.info("another bot holds the lock (%s); exiting", holder)
        return 0
    bot = Bot(cfg, dry=(a.cmd == "plan"))

    def on_term(signum, _frame):
        log.warning("signal %d: stopping", signum)
        if bot.child is not None and bot.child.poll() is None:
            kill_tree(bot.child.pid)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    try:
        return bot.tick()
    except Paused:
        log.info("paused; stopping between runs")
        return 0
    except Exception:
        log.exception("tick failed")
        return 1
    finally:
        for e in (pr_e for pr in bot.state.get("prs", {}).values() for pr_e in pr.get("shas", {}).values()):
            if e.get("status") == "running" and e.get("pid") == os.getpid():
                e["status"] = "interrupted"
        bot.save()
        lock.close()


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Run the workspace's test binaries and check every result against a list.

CI (.github/workflows/tests.yml) runs this on Linux runners with no GPU, the
tests split over several jobs:

    python3 scripts/ci/run-tests.py --plan pr -p eo-street -p eo-app   # how many jobs
    python3 scripts/ci/run-tests.py --mode pr --shard 2/3 --report test-report -- -p eo-street -p eo-app
    python3 scripts/ci/run-tests.py --mode full --shard 2/6 --report test-report
    python3 scripts/ci/run-tests.py --merge reports/*                   # one verdict for all jobs

Each job builds the test binaries (`cargo test --release --locked --no-run`
and the cargo arguments, `--workspace` by default), lists each binary's
tests, takes its share (by the recorded times in scripts/ci/test-times.tsv,
so the jobs end together), runs each binary on its share, and reads each
test's result and time from the test harness's JSON events.

City-scale tests are those whose recorded time is CITY_S or more. A pull
request's run (`--mode pr`) leaves them out; the full run (`--mode full`,
nightly on main and by hand) runs each alone in its own process, after the
rest of its binary, so its memory is its own.

A test must pass unless scripts/ci/test-expectations.txt records it:

    fails       the test fails on main today, an open defect the owner
                approved recording (adding a line is the same decision as
                loosening a test: AGENTS.md, "Stop and ask")
    needs-gpu   the test needs a GPU adapter, which the runner does not have;
                it still runs, and must fail with a message naming the adapter
    flaky       a known flaky test (native/README.md): when it fails in the
                full run it runs again alone, and must pass then
    timing      a test with a time limit that the shared runner misses on
                some runs: it may pass, or fail with the limit's own message,
                the text after the test name (`timing <package> <target>
                <test> <message>`); any other failure fails the run. Local
                runs still hold it to the limit.
    gpu-bench   the whole binary launches the real program on a GPU; CI does
                not run it (the test name is `*`)

The same file sets how CI runs a binary (not a result):

    threads     the binary's test threads (the last column), for binaries
                whose tests together need more memory than the runner has

The run fails on
  * a test that fails and has no line (a new failure),
  * a `fails` or `needs-gpu` test that passes (fixed, or it never needed a
    GPU: delete its line),
  * a `needs-gpu` test whose failure does not name the adapter,
  * a `timing` test whose failure is not its time limit's message,
  * a `flaky` test that fails again when it runs alone,
  * a line whose test or binary is gone (delete the line),
  * a binary that crashed, hung past --timeout, or printed no results.

A binary the kernel kills for memory has its unfinished tests run again on
one thread; the run passes if they do, with a note to lower its threads.

Other arguments go to cargo (for example `-p eo-look`); by default the
whole workspace is built. `--times REPORT...` rewrites test-times.tsv from
the reports of a full CI run. Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import codecs
import errno
import json
import os
import re
import selectors
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
NATIVE_DIR = REPO_ROOT / "native"
DEFAULT_EXPECT = REPO_ROOT / "scripts" / "ci" / "test-expectations.txt"
DEFAULT_TIMES = REPO_ROOT / "scripts" / "ci" / "test-times.tsv"
OUTCOMES = ("fails", "needs-gpu", "flaky", "timing", "gpu-bench")
SETTINGS = ("threads",)
# What a test that needs a GPU prints when there is none: eo-render's test
# helpers say "a GPU adapter is required", wgpu says "No suitable adapter".
ADAPTER_WORDS = ("adapter",)
SLOW_S = 60.0
# A test that took this long in CI is city-scale (see the docstring).
CITY_S = 60.0
# A city-scale test alone may run this long before it counts as hung; the
# longest that pass take about 15 minutes in CI.
ALONE_TIMEOUT_S = 3600.0
# Right after the kernel kills a test for memory, starting the next binary
# has failed with ENOMEM (2026-12-10, three jobs ended there): try this many
# times, this many seconds apart, before giving up.
SPAWN_TRIES, SPAWN_WAIT_S = 30, 2.0
# A pull request's run aims at about this many seconds of tests per job,
# in at most PR_SHARDS jobs; the full run always uses FULL_SHARDS.
PR_TARGET_S = 300.0
PR_SHARDS = 6
FULL_SHARDS = 6
DEFAULT_THREADS = 4
# A test with no recorded time counts as this many seconds when the shards
# share out the tests.
UNKNOWN_S = 5.0
SAMPLE_S = 2.0


@dataclass
class Binary:
    package: str
    target: str  # lib, bin:<name> or test:<name>
    exe: str
    cwd: Path
    version: str

    @property
    def key(self) -> str:
        return f"{self.package} {self.target}"


@dataclass
class Expect:
    outcome: str
    package: str
    target: str
    test: str
    line: int
    message: str = ""  # a `timing` line: the time limit's message

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.package, self.target, self.test)


@dataclass
class Result:
    binary: Binary
    name: str
    status: str  # ok, failed, ignored, hung
    seconds: float | None = None
    output: str = ""
    alone: str = ""  # a flaky test's result when it ran again alone
    peak_mib: float | None = None  # the process's largest memory while this test ran
    oom_kills: int = 0  # cgroup kills during an isolated test, including its children


@dataclass
class Run:
    binary: Binary
    seconds: float
    exit_code: int | None
    tests: list[Result] = field(default_factory=list)
    suite_seen: bool = False
    note: str = ""
    peak_mib: float | None = None
    threads: int | None = None
    oom: bool = False
    oom_kills: int = 0


def read_expectations(path: Path) -> tuple[list[Expect], dict[tuple[str, str], int], list[Expect]]:
    """The recorded outcomes, the thread settings, and the settings' lines."""
    out: list[Expect] = []
    threads: dict[tuple[str, str], int] = {}
    settings: list[Expect] = []
    if not path.exists():
        return out, threads, settings
    for i, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(maxsplit=4)
        if parts[0] == "timing":
            if len(parts) != 5:
                sys.exit(f"{path}:{i}: `timing` takes the time limit's message after the test name, got: {raw}")
            out.append(Expect(*parts[:4], i, message=parts[4]))
            continue
        if len(parts) != 4 or parts[0] not in OUTCOMES + SETTINGS:
            sys.exit(f"{path}:{i}: expected `<{'|'.join(OUTCOMES + SETTINGS)}> <package> <target> <test|n>`, got: {raw}")
        if parts[0] == "threads":
            if not parts[3].isdigit() or int(parts[3]) < 1:
                sys.exit(f"{path}:{i}: `threads` takes a whole number of threads")
            if (parts[1], parts[2]) in threads:
                sys.exit(f"{path}:{i}: a second `threads` line for {parts[1]} {parts[2]}")
            threads[(parts[1], parts[2])] = int(parts[3])
            settings.append(Expect(*parts, i))
            continue
        if (parts[0] == "gpu-bench") != (parts[3] == "*"):
            sys.exit(f"{path}:{i}: `gpu-bench` names a whole binary (`*`), the other outcomes one test")
        out.append(Expect(parts[0], parts[1], parts[2], parts[3], i))
    seen: dict[tuple[str, str, str], int] = {}
    for e in out:
        if e.key in seen:
            sys.exit(f"{path}:{e.line}: duplicate of line {seen[e.key]}")
        seen[e.key] = e.line
    return out, threads, settings


def read_times(path: Path) -> dict[tuple[str, str, str], float]:
    times: dict[tuple[str, str, str], float] = {}
    if path.exists():
        for raw in path.read_text().splitlines():
            if raw.startswith("#") or not raw.strip():
                continue
            package, target, name, seconds = raw.split("\t")
            times[(package, target, name)] = float(seconds)
    return times


def killable() -> None:
    """Child processes: undo the runner's protection from the OOM killer.

    CI protects this script (oom_score_adj -1000) so that when the tests
    reach the cgroup's memory limit the kernel kills a test, not the runner.
    """
    try:
        with open("/proc/self/oom_score_adj", "r+") as f:
            if int(f.read().strip() or 0) < 0:
                f.seek(0)
                f.write("0")
    except OSError:
        pass


def build(cargo_args: list[str], native: Path) -> tuple[list[Binary], float, bool]:
    meta = json.loads(
        subprocess.run(
            ["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"],
            cwd=native, check=True, capture_output=True, text=True,
        ).stdout
    )
    pkgs = {p["id"]: p for p in meta["packages"]}
    cmd = ["cargo", "test", "--release", "--locked", "--no-run", "--no-fail-fast", "--message-format=json-render-diagnostics", *cargo_args]
    print("+ " + " ".join(cmd), flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=native, stdout=subprocess.PIPE, text=True, preexec_fn=killable)
    binaries: list[Binary] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("reason") != "compiler-artifact" or not msg.get("executable") or not msg["profile"]["test"]:
            continue
        pkg = pkgs.get(msg["package_id"])
        if pkg is None:
            continue
        kind = msg["target"]["kind"][0]
        target = "lib" if kind in ("lib", "rlib", "cdylib", "proc-macro") else f"{kind}:{msg['target']['name']}"
        binaries.append(Binary(pkg["name"], target, msg["executable"], Path(pkg["manifest_path"]).parent, pkg["version"]))
    # With --no-fail-fast a binary that does not build is reported and the
    # others still run.
    built_all = proc.wait() == 0
    binaries.sort(key=lambda b: (b.package, b.target))
    return binaries, time.monotonic() - t0, built_all


def test_env(b: Binary, *, city_scale: bool = False) -> dict[str, str]:
    env = dict(os.environ)
    if city_scale and sys.platform == "linux" and env.get("GITHUB_ACTIONS") == "true":
        # A single city fixture can exhaust a 13.3 GiB job even when run
        # alone. Return allocations >= 128 KiB to Linux sooner and cap
        # glibc arenas at two. Keep the build and ordinary tests unchanged.
        env.update(MALLOC_ARENA_MAX="2", MALLOC_MMAP_THRESHOLD_="131072", MALLOC_TRIM_THRESHOLD_="131072")
    # Stable libtest reads RUSTC_BOOTSTRAP at run time to accept its JSON
    # output; the binaries were built without it.
    env["RUSTC_BOOTSTRAP"] = "1"
    env.update({
        "CARGO_MANIFEST_DIR": str(b.cwd),
        "CARGO_MANIFEST_PATH": str(b.cwd / "Cargo.toml"),
        "CARGO_PKG_NAME": b.package,
        "CARGO_PKG_VERSION": b.version,
        "CARGO_CRATE_NAME": b.package.replace("-", "_"),
    })
    return env


def list_tests(b: Binary) -> list[str] | None:
    res = subprocess.run([b.exe, "--list", "--format", "terse"], cwd=b.cwd, env=test_env(b),
                         capture_output=True, text=True)
    if res.returncode != 0:
        print(f"{b.key}: listing its tests failed (exit {res.returncode}):\n{res.stdout[-2000:]}{res.stderr[-2000:]}", flush=True)
        return None
    return [line[: -len(": test")] for line in res.stdout.splitlines() if line.endswith(": test")]


def test_cost(times, threads, package: str, target: str, name: str) -> float:
    """A test's share of a job's time: its recorded seconds over its binary's
    threads, or all of them for a city-scale test (it runs alone)."""
    s = times.get((package, target, name), UNKNOWN_S)
    return min(s, ALONE_TIMEOUT_S) if s >= CITY_S else s / (threads.get((package, target)) or DEFAULT_THREADS)


def share_out(lists: dict[str, list[str]], binaries: dict[str, Binary], times, threads, shards: int) -> list[dict[str, list[str]]]:
    """Split every binary's tests over the shards, longest first (LPT).

    Every shard computes the same split from the same build and times file.
    """
    items = []
    for key, names in lists.items():
        b = binaries[key]
        for name in names:
            items.append((test_cost(times, threads, b.package, b.target, name), key, name))
    items.sort(key=lambda it: (-it[0], it[1], it[2]))
    loads = [0.0] * shards
    out: list[dict[str, list[str]]] = [{} for _ in range(shards)]
    for cost, key, name in items:
        k = min(range(shards), key=lambda i: (loads[i], i))
        loads[k] += cost
        out[k].setdefault(key, []).append(name)
    for part in out:
        for names in part.values():
            names.sort()
    return out


def cgroup_dir() -> Path | None:
    try:
        rel = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1]
    except (OSError, IndexError):
        return None
    d = Path("/sys/fs/cgroup") / rel.lstrip("/")
    return d if (d / "memory.events").exists() else None


def oom_kills() -> int | None:
    """Processes the kernel has killed for memory in this process's cgroup.

    CI runs the tests in a cgroup with a memory limit below the runner's RAM,
    so a test that takes too much is killed instead of the runner itself.
    """
    d = cgroup_dir()
    if d is None:
        return None
    for line in (d / "memory.events").read_text().splitlines():
        key, value = line.split()
        if key == "oom_kill":
            return int(value)
    return None


def memory_stat() -> str:
    d = cgroup_dir()
    if d is None:
        return ""
    keep = ("anon", "file", "kernel", "shmem", "file_dirty", "file_writeback", "slab", "sock")
    parts = []
    for line in (d / "memory.stat").read_text().splitlines():
        key, value = line.split()
        if key in keep:
            parts.append(f"{key} {int(value) >> 20} MiB")
    return ", ".join(parts)


def rss_mib(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def spawn(cmd: list[str], b: Binary, *, city_scale: bool = False) -> subprocess.Popen:
    for attempt in range(SPAWN_TRIES):
        try:
            return subprocess.Popen(cmd, cwd=b.cwd, env=test_env(b, city_scale=city_scale), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    start_new_session=True, preexec_fn=killable)
        except OSError as e:
            if e.errno != errno.ENOMEM or attempt + 1 == SPAWN_TRIES:
                raise
            print(f"    cannot start it yet, out of memory ({memory_stat() or 'no cgroup'}); again in {SPAWN_WAIT_S:.0f} s", flush=True)
            time.sleep(SPAWN_WAIT_S)
    raise AssertionError("unreachable")


def run_binary(b: Binary, timeout: float, threads: int | None, names: list[str] | None = None,
               label: str = "", *, city_scale: bool = False) -> Run:
    cmd = [b.exe, "-Z", "unstable-options", "--format", "json", "--report-time"]
    if threads:
        cmd += ["--test-threads", str(threads)]
    if names is not None:
        cmd += ["--exact", *names]
    print(f"\n=== {b.key} ({Path(b.exe).name}){label}"
          f"{f', {len(names)} tests' if names is not None else ''}{f', {threads} threads' if threads else ''}", flush=True)
    run = Run(b, 0.0, None, threads=threads)
    ooms = oom_kills()
    started: dict[str, float] = {}
    peaks: dict[str, float] = {}
    proc = spawn(cmd, b, city_scale=city_scale)
    t0 = time.monotonic()
    assert proc.stdout is not None
    deadline = t0 + timeout
    decode = codecs.getincrementaldecoder("utf-8")("replace")
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ)
    buf = ""
    timed_out = False
    next_sample = t0
    while True:
        now = time.monotonic()
        if now >= next_sample:
            # Which tests were running when the process was this large.
            rss = rss_mib(proc.pid)
            if rss is not None:
                for name in started:
                    peaks[name] = max(peaks.get(name, 0.0), rss)
            next_sample = now + SAMPLE_S
        left = deadline - now
        if left <= 0:
            timed_out = True
            break
        if not sel.select(timeout=min(left, SAMPLE_S)):
            continue
        chunk = os.read(proc.stdout.fileno(), 1 << 16)
        if not chunk:
            break
        buf += decode.decode(chunk)
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            handle_line(line, run, started, peaks)
    if timed_out:
        os.killpg(proc.pid, signal.SIGKILL)
        run.note = f"killed after {timeout:.0f} s"
    sel.close()
    proc.stdout.close()
    # wait4 gives this binary's own peak memory (KiB on Linux, bytes on macOS).
    _, status, usage = os.wait4(proc.pid, 0)
    proc.returncode = run.exit_code = os.waitstatus_to_exitcode(status)
    run.peak_mib = usage.ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10)
    if buf:
        handle_line(buf, run, started, peaks)
    run.seconds = time.monotonic() - t0
    for name, at in started.items():
        run.tests.append(Result(b, name, "hung", time.monotonic() - at, "still running when the binary ended", peak_mib=peaks.get(name)))
    killed = run.exit_code < 0 and not timed_out
    if killed:
        run.note = f"ended by signal {-run.exit_code}"
    if killed or city_scale:
        after = oom_kills()
        if ooms is not None and after is not None and after > ooms:
            run.oom_kills = after - ooms
            run.oom = killed
            run.note = (run.note + f" (out of memory, cgroup kill count {run.oom_kills})").strip()
            print(f"    cgroup memory: {memory_stat()}", flush=True)
    print(f"    {b.key}: {run.seconds:.1f} s, peak {run.peak_mib:.0f} MiB{', ' + run.note if run.note else ''}", flush=True)
    return run


def run_city_test(run: Run, name: str, timeout: float) -> None:
    """Keep one result even if the test's child dies before it can report."""
    b = run.binary
    one = run_binary(b, min(timeout, ALONE_TIMEOUT_S), 1, [name], label=" city-scale, alone", city_scale=True)
    run.seconds += one.seconds
    run.peak_mib = max(run.peak_mib or 0.0, one.peak_mib or 0.0)
    if not one.suite_seen or len(one.tests) != 1 or one.tests[0].name != name:
        message = f"no exact result for {name} ({one.note or f'exit {one.exit_code}'})"
        result = Result(b, name, "failed", one.seconds, message, peak_mib=one.peak_mib)
    else:
        result = one.tests[0]
        if one.exit_code and result.status == "ok":
            result.status = "failed"
            result.output = f"test process exited with status {one.exit_code} after reporting success"
    result.oom_kills = one.oom_kills
    if one.oom_kills:
        result.status = "failed"
    run.tests.append(result)


def handle_line(line: str, run: Run, started: dict[str, float], peaks: dict[str, float]) -> None:
    s = line.strip()
    if not s.startswith("{"):
        if s:
            print(f"  | {s[:300]}")
        return
    try:
        ev = json.loads(s)
    except json.JSONDecodeError:
        print(f"  | {s[:300]}")
        return
    kind, event = ev.get("type"), ev.get("event")
    if kind == "suite" and event in ("ok", "failed"):
        run.suite_seen = True
    if kind != "test":
        return
    name = ev.get("name", "")
    if event == "started":
        started[name] = time.monotonic()
    elif event == "timeout":
        print(f"  slow: {name} has run for over {SLOW_S:.0f} s", flush=True)
    elif event in ("ok", "failed", "ignored"):
        started.pop(name, None)
        r = Result(run.binary, name, event, ev.get("exec_time"), ev.get("stdout", ""), peak_mib=peaks.get(name))
        run.tests.append(r)
        if event == "failed":
            print(f"  FAILED {name} ({fmt_s(r.seconds)})", flush=True)


def finish_after_kill(run: Run, names: list[str] | None, timeout: float) -> None:
    """A binary killed for memory: run its unfinished tests again on one thread."""
    b = run.binary
    finished = {t.name for t in run.tests if t.status != "hung"}
    todo = [n for n in (names if names is not None else list_tests(b) or []) if n not in finished]
    if not todo:
        return
    again = run_binary(b, timeout, 1, todo, label=" again on one thread")
    run.tests = [t for t in run.tests if t.status != "hung"] + again.tests
    run.seconds += again.seconds
    run.peak_mib = max(run.peak_mib or 0.0, again.peak_mib or 0.0)
    run.suite_seen = again.suite_seen
    run.note += f"; {len(todo)} unfinished tests ran again on one thread"
    if again.note:
        run.note += f" ({again.note})"
        run.oom = again.oom


def fmt_s(s: float | None) -> str:
    return "-" if s is None else f"{s:.1f} s"


def first_panic(output: str) -> str:
    lines = output.splitlines()
    for i, l in enumerate(lines):
        if "panicked at" in l:
            msg = []
            for m in lines[i + 1:]:
                if not m.strip() or m.startswith(("note:", "stack backtrace")):
                    break
                msg.append(m.strip())
            return " ".join(msg or [l.strip()])[:300]
    return (lines[-1].strip() if lines else "")[:300]


def reported_panic(output: str) -> str:
    """Give reviewers a source location and wgpu cause without changing the verdict."""
    message = first_panic(output)
    lines = output.splitlines()
    for i, line in enumerate(lines):
        if "panicked at" not in line:
            continue
        location = re.search(r"(eo-[\w-]+/(?:src|tests)/[\w./-]+\.rs:\d+:\d+):", line)
        if message.endswith("Validation Error"):
            # wgpu separates its reason from the headline with a blank line.
            rest = iter(lines[i+1:])
            next((l for l in rest if l.strip() == message), None)
            first = next((l for l in rest if l.strip()), "")
            if first.strip() == "Caused by:":
                for detail in rest:
                    if not detail.strip() or detail.startswith(("note:", "stack backtrace", "thread ")):
                        break
                    message += " " + detail.strip()
                    if len(message) >= 400:
                        break
        if location:
            message = f"{location.group(1)} {message}"
        break
    return message[:480]


def check(runs: list[Run], expects: list[Expect], mine: set[tuple[str, str, str]], skipped: list[Binary]) -> tuple[list[str], list[str], dict]:
    """Problems (the run fails), notes, counts. `mine`: the lines this shard checks."""
    problems: list[str] = []
    notes: list[str] = []
    by_key = {e.key: e for e in expects}
    seen: set[tuple[str, str, str]] = set()
    counts = {"passed": 0, "ignored": 0, "known_failures": 0, "needs_gpu": 0, "flaky_retried": 0, "timing_misses": 0, "unexpected": 0}
    for b in skipped:
        seen.add((b.package, b.target, "*"))
    for run in runs:
        b = run.binary
        if not run.suite_seen:
            problems.append(f"{b.key}: the binary ended without a result ({run.note or f'exit {run.exit_code}'})")
        elif run.note:
            notes.append(f"{b.key}: {run.note}" + (" — lower its `threads` line" if "one thread" in run.note else ""))
        for t in run.tests:
            key = (b.package, b.target, t.name)
            seen.add(key)
            e = by_key.get(key)
            if t.oom_kills:
                counts["unexpected"] += 1
                problems.append(f"{b.key} {t.name}: out of memory during the isolated run "
                                f"(cgroup kill count {t.oom_kills}). {first_panic(t.output)}".strip())
            elif t.status == "ignored":
                counts["ignored"] += 1
                if e is not None and e.outcome == "needs-gpu":
                    counts["unexpected"] += 1
                    problems.append(f"{b.key} {t.name}: ignored instead of checking for a GPU adapter")
            elif t.status == "ok":
                counts["passed"] += 1
                if e is not None and e.outcome not in ("flaky", "timing"):
                    problems.append(f"{b.key} {t.name}: passes but line {e.line} records `{e.outcome}`; delete the line")
            else:  # failed or hung
                if e is not None and e.outcome == "flaky":
                    counts["flaky_retried"] += 1
                    if t.alone != "ok":
                        problems.append(f"{b.key} {t.name}: flaky, but failed again alone ({t.alone or 'did not run'}): {first_panic(t.output)}")
                elif e is None:
                    counts["unexpected"] += 1
                    problems.append(f"{b.key} {t.name}: {t.status}, not recorded: {first_panic(t.output)}")
                elif e.outcome == "needs-gpu":
                    counts["needs_gpu"] += 1
                    if not any(w in t.output.lower() for w in ADAPTER_WORDS):
                        problems.append(f"{b.key} {t.name}: recorded as needs-gpu but failed for another reason: {first_panic(t.output)}")
                elif e.outcome == "timing":
                    if e.message in first_panic(t.output):
                        counts["timing_misses"] += 1
                    else:
                        problems.append(f"{b.key} {t.name}: {t.status}, recorded as `timing` (`{e.message}`) but for another reason: {first_panic(t.output) or 'no message'}")
                else:
                    counts["known_failures"] += 1
    for e in expects:
        if e.key in mine and e.key not in seen:
            problems.append(f"line {e.line}: `{e.outcome} {e.package} {e.target} {e.test}` did not run; delete or fix the line")
    return problems, notes, counts


def summary_md(title, runs, skipped, problems, notes, counts, build_s, run_s, expects) -> str:
    out: list[str] = []
    verdict = "FAIL" if problems else "PASS"
    out.append(f"## {title}: {verdict}\n")
    out.append(
        f"{counts['passed']} passed, {counts['known_failures']} recorded failures, "
        f"{counts['needs_gpu']} need a GPU, {counts['flaky_retried']} flaky failed and ran again alone, "
        f"{counts['timing_misses']} missed a time limit, "
        f"{counts['ignored']} ignored in source, "
        f"{counts['unexpected']} unexpected. {len(runs)} binaries run, {len(skipped)} GPU bench binaries not run. "
        f"Build {build_s / 60:.1f} min, tests {run_s / 60:.1f} min.\n"
    )
    if problems:
        out.append("### Problems\n")
        out += [f"- {p}" for p in problems]
        out.append("")
    if notes:
        out.append("### Notes\n")
        out += [f"- {n}" for n in notes]
        out.append("")
    out.append("### Binaries\n")
    out.append("| Binary | Passed | Failed | Ignored | Threads | Wall | Peak memory |")
    out.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sorted(runs, key=lambda r: -r.seconds):
        n = lambda s: sum(1 for t in r.tests if t.status == s)
        peak = "-" if r.peak_mib is None else f"{r.peak_mib / 1024:.1f} GiB"
        out.append(f"| {r.binary.key} | {n('ok')} | {n('failed') + n('hung')} | {n('ignored')} | {r.threads or 'default'} | {r.seconds:.1f} s | {peak} |")
    for b in skipped:
        out.append(f"| {b.key} | not run (gpu-bench) | | | | | |")
    out.append("")
    tests = [t for r in runs for t in r.tests if t.status != "ignored"]
    timed = sorted((t for t in tests if t.seconds is not None), key=lambda t: -(t.seconds or 0))
    out.append(f"### Slowest tests ({sum(1 for t in timed if (t.seconds or 0) >= SLOW_S)} over {SLOW_S:.0f} s)\n")
    out.append("| Test | Result | Time | Memory while it ran |")
    out.append("| --- | --- | ---: | ---: |")
    for t in timed[:30]:
        mem = "-" if t.peak_mib is None else f"{t.peak_mib / 1024:.1f} GiB"
        out.append(f"| {t.binary.key} `{t.name}` | {t.status} | {fmt_s(t.seconds)} | {mem} |")
    out.append("")
    known = [(t, r) for r in runs for t in r.tests if t.status in ("failed", "hung")]
    if known:
        out.append("### Failures\n")
        out.append("| Test | Recorded | Message |")
        out.append("| --- | --- | --- |")
        by_key = {e.key: e for e in expects}
        for t, r in known:
            e = by_key.get((r.binary.package, r.binary.target, t.name))
            msg = reported_panic(t.output).replace("|", "\\|")
            rec = (e.outcome + (f", alone: {t.alone or 'did not run'}" if e.outcome == "flaky" else "")) if e else "**no**"
            out.append(f"| {r.binary.key} `{t.name}` | {rec} | {msg} |")
        out.append("")
    return "\n".join(out)


def run_record(r: Run) -> dict:
    return {"package": r.binary.package, "target": r.binary.target, "seconds": r.seconds, "exit_code": r.exit_code,
            "peak_mib": r.peak_mib, "threads": r.threads, "note": r.note,
            "tests": [{"name": t.name, "status": t.status, "seconds": t.seconds, "peak_mib": t.peak_mib, "oom_kills": t.oom_kills,
                       "message": reported_panic(t.output) if t.status != "ok" else "", "alone": t.alone} for t in r.tests]}


def write_times(reports: list[Path], path: Path) -> int:
    """Rewrite the times file from CI reports (results.json or progress.jsonl)."""
    times = read_times(path)
    n = 0
    for d in reports:
        files = [d] if d.is_file() else [d / "results.json"] if (d / "results.json").exists() else [d / "progress.jsonl"]
        for f in files:
            if f.suffix == ".json":
                records = json.loads(f.read_text())["binaries"]
            else:
                records = [json.loads(l) for l in f.read_text().splitlines() if l.startswith('{"package"')]
            for r in records:
                for t in r["tests"]:
                    if t["seconds"] is not None and t["status"] != "ignored":
                        times[(r["package"], r["target"], t["name"])] = t["seconds"]
                        n += 1
    lines = ["# Seconds each test took in CI, for sharing the tests out between jobs.",
             "# Rewritten by `python3 scripts/ci/run-tests.py --times <report folders>`;",
             "# a stale or missing time only makes the jobs end less evenly."]
    lines += [f"{p}\t{t}\t{name}\t{s:.2f}" for (p, t, name), s in sorted(times.items())]
    path.write_text("\n".join(lines) + "\n")
    return n


def scope_packages(cargo_args: list[str]) -> set[str] | None:
    """The packages `-p` names, or None for the whole workspace."""
    pkgs = {a for prev, a in zip(cargo_args, cargo_args[1:]) if prev in ("-p", "--package")}
    pkgs |= {a.split("=", 1)[1] for a in cargo_args if a.startswith("--package=")}
    return pkgs or None


def plan(mode: str, cargo_args: list[str], times, threads) -> int:
    """GitHub step outputs: whether to run, how many jobs, the cargo scope."""
    if cargo_args[:1] == ["--"]:
        cargo_args = cargo_args[1:]
    pkgs = scope_packages(cargo_args)
    if not cargo_args:
        shards, est = 1, 0.0
    elif mode == "full":
        shards = FULL_SHARDS
        est = sum(test_cost(times, threads, *k) for k in times)
    else:
        known = [k for k, s in times.items() if (pkgs is None or k[0] in pkgs) and s < CITY_S]
        est = sum(test_cost(times, threads, *k) for k in known)
        shards = max(1, min(PR_SHARDS, round(est / PR_TARGET_S + 0.5)))
    run = bool(cargo_args)
    scope = " ".join(cargo_args)
    print(f"mode={mode}\nrun={'true' if run else 'false'}\nscope={scope}\nshards={json.dumps(list(range(1, shards + 1)) if run else [1])}"
          f"\ncount={shards}\nestimate_s={est:.0f}")
    print(f"{mode} run of {scope or 'no crates'}: about {est / 60:.0f} min of tests over {shards} jobs" if run
          else "no crate is affected: no Rust tests run", file=sys.stderr)
    return 0


def merge_reports(dirs: list[Path], expected: int | None) -> int:
    """One verdict for a run's jobs, from each job's results.json."""
    results = []
    missing = []
    for d in dirs:
        f = d / "results.json" if d.is_dir() else d
        if f.exists():
            results.append(json.loads(f.read_text()))
        else:
            missing.append(str(d))
    problems = [f"no report from {m} (the job ended early: its log says why)" for m in missing]
    if expected is not None and len(results) < expected:
        problems.append(f"{expected - len(results)} of {expected} jobs left no report (the job ended early: its log says why)")
    counts: dict[str, int] = {}
    notes: list[str] = []
    for r in sorted(results, key=lambda r: r["shard"]):
        problems += [f"job {r['shard']}: {p}" for p in r["problems"]]
        notes += [f"job {r['shard']}: {n}" for n in r["notes"]]
        for k, v in r["counts"].items():
            counts[k] = counts.get(k, 0) + v
    verdict = "FAIL" if problems else "PASS"
    out = [f"## Tests: {verdict}\n"]
    if results:
        mode = results[0].get("mode", "")
        out.append(f"{mode} run, {len(results)} jobs: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in counts.items()) + ".")
        city = sum(r.get("city_scale_left_out", 0) for r in results)
        if city:
            out.append(f"{city} city-scale tests (each {CITY_S:.0f} s or more in CI) left to the nightly full run.")
        out.append("")
        out.append("| Job | Build | Tests | Problems |")
        out.append("| --- | ---: | ---: | ---: |")
        for r in sorted(results, key=lambda r: r["shard"]):
            out.append(f"| {r['shard']} | {r['build_seconds'] / 60:.1f} min | {r['run_seconds'] / 60:.1f} min | {len(r['problems'])} |")
        out.append("")
    if problems:
        out.append("### Problems\n")
        out += [f"- {p}" for p in problems]
        out.append("")
    if notes:
        out.append("### Notes\n")
        out += [f"- {n}" for n in notes]
        out.append("")
    md = "\n".join(out)
    print(md)
    step = os.environ.get("GITHUB_STEP_SUMMARY")
    if step:
        with open(step, "a") as f:
            f.write(md + "\n")
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expect", type=Path, default=DEFAULT_EXPECT, help="the recorded list (default: %(default)s)")
    ap.add_argument("--times-file", type=Path, default=DEFAULT_TIMES, help="recorded test times (default: %(default)s)")
    ap.add_argument("--times", type=Path, nargs="+", metavar="REPORT", help="rewrite the times file from these reports and exit")
    ap.add_argument("--plan", choices=("pr", "full"), help="print the run's GitHub step outputs (jobs, scope) and exit")
    ap.add_argument("--merge", type=Path, nargs="+", metavar="REPORT", help="one verdict from the jobs' reports, then exit")
    ap.add_argument("--jobs", type=int, help="with --merge: how many reports there should be")
    ap.add_argument("--mode", choices=("pr", "full"), default="full",
                    help="pr: leave city-scale tests out; full: run each alone (default: %(default)s)")
    ap.add_argument("--report", type=Path, help="folder for summary.md and results.json")
    ap.add_argument("--shard", default="1/1", help="K/N: run the K-th of N shares of the tests (default: %(default)s)")
    ap.add_argument("--timeout", type=float, default=3600, help="seconds one binary may run (default: %(default)s)")
    ap.add_argument("--test-threads", type=int, help="threads per binary (default: the list's, else the harness's own)")
    ap.add_argument("--workspace-dir", type=Path, default=NATIVE_DIR, help=argparse.SUPPRESS)
    ap.add_argument("--only", action="append", default=[], help="run only binaries whose `<package> <target>` contains this")
    args, cargo_args = ap.parse_known_args()
    if args.times:
        n = write_times(args.times, args.times_file)
        print(f"{args.times_file}: {n} times from {len(args.times)} reports")
        return 0
    if args.merge:
        return merge_reports(args.merge, args.jobs)
    expects, threads, settings = read_expectations(args.expect)
    times = read_times(args.times_file)
    if args.plan:
        return plan(args.plan, cargo_args, times, threads)
    if cargo_args[:1] == ["--"]:
        cargo_args = cargo_args[1:]
    if not cargo_args:
        cargo_args = ["--workspace"]
    whole = scope_packages(cargo_args) is None and not args.only
    k, n = (int(x) for x in args.shard.split("/"))
    if not 1 <= k <= n:
        sys.exit(f"--shard {args.shard}: K must be 1 to N")

    benches = {(e.package, e.target) for e in expects if e.outcome == "gpu-bench"}
    binaries, build_s, built_all = build(cargo_args, args.workspace_dir)
    run_list = [b for b in binaries if (b.package, b.target) not in benches]
    skipped = [b for b in binaries if (b.package, b.target) in benches]
    if args.only:
        run_list = [b for b in run_list if any(o in b.key for o in args.only)]
        skipped = []
    by_key = {b.key: b for b in run_list}
    listed = {b.key: list_tests(b) for b in run_list}
    unlisted = [key for key, names in listed.items() if names is None]
    lists = {key: names for key, names in listed.items() if names is not None}
    city = lambda b, name: times.get((b.package, b.target, name), 0.0) >= CITY_S
    left_out: set[tuple[str, str, str]] = set()
    if args.mode == "pr":
        left_out = {(by_key[key].package, by_key[key].target, name) for key, names in lists.items()
                    for name in names if city(by_key[key], name)}
        lists = {key: [nm for nm in names if not city(by_key[key], nm)] for key, names in lists.items()}
    shares = share_out(lists, by_key, times, threads, n)
    share = shares[k - 1]
    every = {(b.package, b.target, name) for b in run_list for name in lists.get(b.key, [])}
    mine = {(by_key[key].package, by_key[key].target, name) for key, names in share.items() for name in names}
    built = {(b.package, b.target) for b in binaries}
    built_pkgs = {b.package for b in binaries}
    # Lines naming no test of a built binary are checked by the first shard;
    # a line for a test this run leaves out, or a crate it did not build, is not.
    if k == 1:
        mine |= {e.key for e in expects if e.key not in every and e.outcome != "gpu-bench"
                 and e.key not in left_out and (whole or e.package in built_pkgs)}
    if args.only:
        mine &= every

    t0 = time.monotonic()
    runs: list[Run] = []
    if args.report:
        args.report.mkdir(parents=True, exist_ok=True)
        (args.report / "progress.jsonl").write_text(json.dumps({"build_seconds": build_s, "shard": args.shard}) + "\n")
    flaky = {e.key for e in expects if e.outcome == "flaky"}
    for b in run_list:
        names = share.get(b.key)
        if not names:
            continue
        t = args.test_threads or threads.get((b.package, b.target))
        group = [nm for nm in names if not city(b, nm)]
        alone = [nm for nm in names if city(b, nm)]
        run = Run(b, 0.0, 0, suite_seen=True, threads=t)
        if group:
            run = run_binary(b, args.timeout, t, group, label=f", shard {args.shard}")
            if run.oom:
                finish_after_kill(run, group, args.timeout)
        for nm in alone:
            run_city_test(run, nm, args.timeout)
        for r in run.tests:
            if r.status in ("failed", "hung") and (b.package, b.target, r.name) in flaky:
                again = run_binary(b, args.timeout, 1, [r.name], label=f" {r.name} alone")
                r.alone = next((x.status for x in again.tests if x.name == r.name), "")
        runs.append(run)
        if args.report:
            # One line per binary as it ends, so a cancelled job still leaves its timings.
            with (args.report / "progress.jsonl").open("a") as f:
                f.write(json.dumps(run_record(run)) + "\n")
    run_s = time.monotonic() - t0
    problems, notes, counts = check(runs, expects, mine, skipped if k == 1 else [])
    if k == 1 and whole:
        for e in expects:
            if e.outcome == "gpu-bench" and (e.package, e.target) not in built:
                problems.append(f"line {e.line}: `gpu-bench {e.package} {e.target}` names no test binary; delete or fix the line")
        for e in settings:
            if (e.package, e.target) not in built:
                problems.append(f"line {e.line}: `threads {e.package} {e.target}` names no test binary; delete or fix the line")
    if k == 1:
        problems += [f"{key}: listing its tests failed (the log has its output)" for key in unlisted]
        if left_out:
            notes.append(f"{len(left_out)} city-scale tests (each {CITY_S:.0f} s or more in CI) left out; the nightly full run runs them")
    if not built_all:
        problems.insert(0, "`cargo test --no-run` failed: a test binary did not build (the compiler's errors are in the log)")
    title = f"Tests ({args.mode} run, {' '.join(cargo_args)})" + (f", job {args.shard}" if n > 1 else "")
    md = summary_md(title, runs, skipped if k == 1 else [], problems, notes, counts, build_s, run_s, expects)
    print("\n" + md)
    if args.report:
        args.report.mkdir(parents=True, exist_ok=True)
        (args.report / "summary.md").write_text(md + "\n")
        (args.report / "results.json").write_text(json.dumps({
            "shard": args.shard,
            "mode": args.mode,
            "scope": cargo_args,
            "build_seconds": build_s,
            "run_seconds": run_s,
            "city_scale_left_out": len(left_out) if k == 1 else 0,
            "problems": problems,
            "notes": notes,
            "counts": counts,
            "binaries": [run_record(r) for r in runs],
        }, indent=1) + "\n")
    step = os.environ.get("GITHUB_STEP_SUMMARY")
    if step:
        with open(step, "a") as f:
            f.write(md + "\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

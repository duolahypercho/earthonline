"""Run a manual release check on a clean commit through the central worker.

The scheduled PR queue may remain paused. This command never publishes a
result, changes the worker configuration or stops an active game.
"""
import argparse
import fcntl
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

from . import release


def revision(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], text=True).strip()
    if Path(git("rev-parse", "--show-toplevel")).resolve() != root or git("status", "--porcelain"):
        raise ValueError(f"Release proof needs a clean worktree at {root}")
    return git("rev-parse", "HEAD")


def build(root):
    env = {k: v for k, v in os.environ.items() if not k.startswith("EO_")
           and k not in ("CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR")}
    subprocess.run(["cargo", "build", "--release", "--locked", "-p", "eo-app"],
                   cwd=root / "native", env=env, check=True)
    return root / "native/target/release/eo-app"


def mode(args):
    modes = set(args) & {"--bench", "--play", "--shots", "--capture-ui", "--ui-bench"}
    if len(modes) != 1 or any(x in args for x in ("--out", "--live-restart", "--resident")):
        raise ValueError("Choose a single release check and let the worker set its output directory")
    return modes.pop()


def execute(home, wrapper, root, report, args, settings=None, against=None, base=None, *, wait_for_worker=False):
    """Build before reserving the GPU. Keep both halves of an A/B in one window."""
    task = mode(args)
    if not wrapper.is_file():
        raise ValueError(f"Missing release queue at {wrapper}")
    if against is not None and (task != "--bench" or mode(against) != "--bench"):
        raise ValueError("Paired comparisons require --bench on both sides")
    if base and against is None:
        raise ValueError("Specify --against when using --base-root")
    base = base or root
    roots = list(dict.fromkeys([root, base]))
    commits = {str(r): revision(r) for r in roots}
    report.mkdir(parents=True)
    release.save_json(report / "inputs.json", dict(commits=commits, args=args, against=against))
    if settings:
        shutil.copyfile(settings, report / "settings.json")
    binaries = {r: build(r) for r in roots}

    def verify():
        if any(revision(r) != commits[str(r)] for r in roots):
            raise ValueError("Release inputs changed during proof")

    verify()
    worker, owner = release.take_lock(home, wait=wait_for_worker)
    if worker is None:
        raise ValueError(f"The central worker is busy ({owner})")
    with worker, release.release_window(home, wrapper), tempfile.TemporaryDirectory() as live:
        # A worktree may have changed while another proof held the worker.
        if wait_for_worker:
            verify()
        game = Path.home() / ".cache/earth-online/performance/game.lock"
        game.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with game.open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            env = release.release_env(home, root)
            env["EO_UI_SETTINGS"] = str(report / "settings.json")
            if against is not None:
                def side(tree, switches):
                    return shlex.join(["env", f"EO_REPO_ROOT={tree}", str(wrapper),
                                       str(binaries[tree]), *switches])
                cmd = [sys.executable, "-I", Path(__file__).parents[1] / "bench_ab.py", "run",
                       "--no-overlap", "--rounds", "2", "--out", report, "--md",
                       "--json", report / "comparison.json", "--base", side(base, against),
                       "--new", side(root, args)]
            else:
                cmd = [wrapper, binaries[root], *args]
                if task == "--play":
                    env.update(EO_LIVE="read", EO_LIVE_DIR=live, EO_LIVE_OFFSCREEN="1",
                               EO_LIVE_TEST_SECONDS="8")
                else:
                    cmd.extend(["--out", report])
            log = report / "result.log"
            with log.open("w") as out:
                rc = subprocess.call(cmd, env=env, cwd=root / "native", stdout=out, stderr=subprocess.STDOUT)
            verify()
            if task == "--play" and not rc and "Earth live READY" not in log.read_text(errors="replace"):
                raise ValueError(f"No playable frame recorded in {log}")
            print(f"Release proof exited {rc}, see {log}")
            return rc


def run(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd().parent)
    parser.add_argument("--report", type=Path, required=True, help="new directory outside tracked files")
    parser.add_argument("--settings", type=Path, help="copy an existing profile into the report")
    parser.add_argument("--wait-for-worker", action="store_true",
                        help="wait for the current release to finish, without polling or stopping a game")
    parser.add_argument("--against", help="base bench arguments, for example '--bench --no-fog'")
    parser.add_argument("--base-root", type=Path, help="optional clean worktree for the base")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    opts = parser.parse_args(argv)
    home = release.default_home().resolve()
    home.mkdir(parents=True, exist_ok=True)
    root = opts.root.resolve()
    config = release.default_config(home, root)
    config.update(release.load_json(home / "config.json", {}))
    try:
        return execute(home, Path(config["run_eo"]).expanduser().resolve(), root, opts.report.resolve(),
                       opts.args[1:] if opts.args[:1] == ["--"] else opts.args, opts.settings,
                       shlex.split(opts.against) if opts.against else None,
                       opts.base_root.resolve() if opts.base_root else None,
                       wait_for_worker=opts.wait_for_worker)
    except (ValueError, OSError, subprocess.CalledProcessError, release.BotError) as e:
        parser.error(str(e))

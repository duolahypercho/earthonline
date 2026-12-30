"""Own the one-engine launch, from the incremental build through the last live swap."""

import fcntl
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
from contextlib import ExitStack

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args]).decode().strip()


def primary(root):
    first = git(root, "worktree", "list", "--porcelain", "-z").split("\0", 1)[0]
    return Path(first.removeprefix("worktree ")).resolve()


def baseline(repo):
    main = git(repo, "rev-parse", "--verify", "refs/heads/main")
    remote = "refs/remotes/origin/main"
    if not subprocess.call(["git", "-C", repo, "show-ref", "--verify", "--quiet", remote]):
        head = git(repo, "rev-parse", remote)
        if not subprocess.call(["git", "-C", repo, "merge-base", "--is-ancestor", main, head]):
            return head
    return main


def managed_tree(home, repo):
    """Keep the pin, working files, incremental target and world cache across launches."""
    state = home / "sync"
    tree = state / "engine"
    pin = state / "baseline"
    if state.is_symlink() or tree.is_symlink() or pin.is_symlink():
        raise ValueError("Use a private sync directory with no redirects")
    state.mkdir(exist_ok=True)
    sha = pin.read_text().strip() if pin.exists() else baseline(repo)
    if not tree.exists():
        if pin.exists():
            raise ValueError(f"Missing the managed checkout at {tree}. Restore it before restarting.")
        git(repo, "worktree", "add", "--detach", "--quiet", str(tree), sha)
    if ((tree / ".git").is_symlink() or not (tree / ".git").is_file() or primary(tree) != repo
            or Path(git(tree, "rev-parse", "--show-toplevel")).resolve() != tree
            or git(tree, "rev-parse", "--abbrev-ref", "HEAD") != "HEAD"
            or git(tree, "rev-parse", "HEAD") != sha):
        raise ValueError(f"Expected the dedicated detached worktree at {tree} pinned to {sha}")
    if not pin.exists():
        if git(tree, "status", "--porcelain"):
            raise ValueError(f"Cannot adopt a modified worktree at {tree}")
        pin.write_text(sha + "\n")
    link = tree / "external"
    if (repo / "external").is_dir() and not os.path.lexists(link):
        git(tree, "check-ignore", "--quiet", "external")
        link.symlink_to(repo / "external", target_is_directory=True)
    return tree


def exclusive(file):
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def prepare(home, repo):
    from earth_perf.sync import recover

    tree = managed_tree(home, repo)
    print(f"Shared engine at {tree}, base {git(tree, 'rev-parse', '--short', 'HEAD')}", flush=True)
    recover(home, tree)
    # Both launch leases are held. No previous supervisor can finish these.
    for name in ("restart.active", "restart.request"):
        (home / "sync" / name).unlink(missing_ok=True)
    subprocess.run([tree / "native/tools/engine_build.sh"], cwd=tree / "native",
                   env=dict(os.environ, EO_RESIDENT_HOST="1"), check=True)
    return tree


def run(home, args):
    """Restore a frozen preview only after its game and launch have stopped."""
    from earth_perf import revision_preview

    stack = ExitStack()
    try:
        return run_host(home, args, stack)
    finally:
        _, _, journal = revision_preview.locations(home)
        if journal.is_file():
            with (home / "game.lock").open("a") as game:
                if not exclusive(game):
                    raise ValueError("Revision preview recovery waits for the shared game lease")
                stack.close()
        else:
            stack.close()


def run_host(home, args, stack):
    from earth_perf import ab, revision_preview

    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    sync, offscreen, resume, revision = True, [], False, None
    while args and args[0] in ("--no-sync", "--hidden", "--window", "--resume", "--revision"):
        switch = args.pop(0)
        if switch == "--no-sync":
            sync = False
        elif switch == "--resume":
            resume = True
        elif switch == "--revision":
            if not args or revision is not None:
                raise ValueError("Specify one full commit SHA after --revision")
            revision = args.pop(0)
        else:
            offscreen = ["--offscreen"] if switch == "--hidden" else []
    if revision:
        from earth_perf import release

        if not sync:
            raise ValueError("--revision must use the managed supervisor")
        bot = release.default_home()
        if not (bot / "PAUSE").is_file():
            raise ValueError("Pause the idle central release worker before a revision preview")
        # Keep the release worker's own lease for the short preview, so it
        # cannot begin a new tick between preparation and scene restoration.
        bot_lock = stack.enter_context((bot / "bot.lock").open("a+"))
        if not exclusive(bot_lock):
            raise ValueError("The central release worker is still active")
    default = Path.home() / "Code/earth/eo-critic/tools/run-eo.sh"
    wrapper = os.environ.get("EO_RUN_WRAPPER", shlex.quote(str(default)) if default.is_file() else "")
    quality = os.environ.get("EO_ENGINE_QUALITY", "high")
    native_frame = bool(offscreen) and os.environ.get("EO_LIVE_FRAME_EDGE") == "1920"
    for key in list(os.environ):
        if key.startswith("EO_") or key in ("CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR",
                                            "GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            del os.environ[key]

    root = TOOLS.parent.parent
    # Also exclude games and offline workers started without this launcher.
    with (home / "game.lock").open("a") as game:
        if not exclusive(game):
            raise ValueError("A shared game or benchmark already owns this workspace")
        repo = primary(root)
        if (home / "sync/promotion.json").exists():
            from earth_perf import promotion
            if promotion.recover(home, repo):
                resume = True
        revision_preview.restore(home, repo)
        if revision:
            root = stack.enter_context(revision_preview.admit(home, repo, revision))
            print(f"Managed revision preview at {root}, commit {revision}", flush=True)
            subprocess.run([root / "native/tools/engine_build.sh"], cwd=root / "native",
                           env=dict(os.environ, EO_RESIDENT_HOST="1"), check=True)
            sync = False
        elif sync:
            root = prepare(home, repo)
        if stopped.is_set():
            return 0
        # A process killed during restart can leave the queue paused with code
        # laid out for the old process and snapshots of a different generation.
        ab.stale(home, set(), code=True)
        (home / "ab/hold").unlink(missing_ok=True)
    settings = home / "engine-settings.json"
    if not settings.exists():
        settings.write_text("{}")
    env = dict(os.environ, EO_RUN_WRAPPER=wrapper, EO_LIVE_AB="1", EO_LIVE_GAME="1",
               EO_REPO_ROOT=str(root), EO_UI_SETTINGS=str(settings))
    if native_frame:
        env["EO_LIVE_FRAME_EDGE"] = "1920"
    if resume:
        if not (home / "restart-snapshot.json").is_file():
            raise ValueError("No saved scene is available to resume")
        env["EO_LIVE_RESUME_AT_START"] = "1"
        (home / "ab").mkdir(exist_ok=True)
        (home / "ab/hold").touch()
    adapter = [sys.executable, "-I", "-B", TOOLS / "earth_perf_mcp.py", "--home", home, *offscreen,
               "--live-restart", root, "--play", "--play-look", "--quality", quality,
               "--devlogs", "--no-audio", *args]

    def finished(child):
        child.wait()
        stopped.set()

    watcher = None
    host = subprocess.Popen(adapter, cwd=root / "native", env=env, start_new_session=True)
    try:
        threading.Thread(target=finished, args=(host,), daemon=True).start()
        if sync:
            watcher = subprocess.Popen([sys.executable, "-I", "-B", TOOLS / "earth_sync.py", "--home",
                                        home, "--repo", repo, "watch"], cwd=root / "native")
            threading.Thread(target=finished, args=(watcher,), daemon=True).start()
        stopped.wait()
    finally:
        # Give an in-flight swap time to finish with its game and compiler intact.
        if watcher and watcher.poll() is None:
            watcher.terminate()
            watcher.wait()
        if host.poll() is None:
            try:
                os.killpg(host.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            host.wait()
    print(f"Host exited {host.returncode}, watcher {watcher.returncode if watcher else 'off'}", flush=True)
    return (watcher and watcher.returncode) or host.returncode


def main(args):
    os.umask(0o077)
    home = Path(os.environ.get("EO_PERF_HOME", Path.home() / ".cache/earth-online/performance")).absolute()
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    if home.is_symlink() or home.stat().st_uid != os.getuid() or home.stat().st_mode & 0o077:
        raise ValueError("Use a private, owner-only state directory (mode 0700)")
    home = home.resolve()
    log = home / "engine.log"
    if args == ["log"]:
        return subprocess.call(["tail", "-n", "40", log])
    if args == ["status"]:
        return subprocess.call([sys.executable, "-I", "-B", TOOLS / "earth_sync.py", "--home", home, "status"])
    if args[:1] == ["--child"]:
        # The inherited descriptor holds the launch lock until this process exits.
        if (len(args) < 2 or not os.path.samefile(int(args[1]), home / "engine.pid")
                or not exclusive(int(args[1]))):
            raise ValueError("Missing launcher lock")
        return run(home, args[2:])
    with (home / "engine.pid").open("a+") as lock:
        if not exclusive(lock):
            lock.seek(0)
            pid = lock.read().strip()
            if args == ["stop"]:
                if not pid.isdigit() or int(pid) <= 1 or os.getpgid(int(pid)) != int(pid):
                    raise ValueError("Launcher is still starting, retry stop")
                os.kill(int(pid), signal.SIGTERM)
                fcntl.flock(lock, fcntl.LOCK_EX)
                print("stopped")
            else:
                print(f"the shared engine already runs (pid {pid}, log {log})")
            return 0
        if args == ["stop"]:
            print("not running")
            return 0
        # Report another owner to the caller before rotating its log. The
        # detached process checks again and holds the lease during preparation.
        with (home / "game.lock").open("a") as game:
            if not exclusive(game):
                raise ValueError("A shared game or benchmark already owns this workspace")
        if log.exists():
            log.replace(home / "engine.log.1")
        lock.truncate(0)
        fd = lock.fileno()
        with log.open("w") as output:
            child = subprocess.Popen([sys.executable, "-I", __file__, "--child", str(fd), *args],
                                     stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                     pass_fds=(fd,), start_new_session=True)
        lock.write(f"{child.pid}\n")
        print(f"shared engine starting (pid {child.pid}, log {log})")
        return 0


if __name__ == "__main__":
    # Launching from a contributor checkout must leave its source tree untouched.
    sys.dont_write_bytecode = True
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"one_engine: {exc}")

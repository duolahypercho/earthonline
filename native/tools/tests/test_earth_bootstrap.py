"""Exercise one_engine's checkout and process lifetimes with a tiny Git repo and fake children."""

import fcntl
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from earth_perf import bootstrap  # noqa: E402


# Write lifecycle events to a private pipe so tests need no time-based polling.
CHILD = """
import json, os, signal, sys
from pathlib import Path
home = Path(sys.argv[sys.argv.index("--home") + 1])
role = "watch" if sys.argv[-1] == "watch" else "host"
if sys.argv[-1] == "status":
    sys.exit(0)
def report(event):
    (home / (role + "-edge")).write_text(os.environ.get("EO_LIVE_FRAME_EDGE", ""))
    with (home / "events").open("a") as out:
        print(json.dumps([event, sys.argv[1:], os.environ.get("EO_REPO_ROOT"), os.getcwd()]), file=out)
def stop(*_):
    report(role + "-stop")
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
report(role)
if "--fail" in sys.argv:
    (home / "fail").read_bytes()
    sys.exit(9)
signal.pause()
"""


class BootstrapTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name).resolve() / "source"
        self.tools = self.repo / "native/tools"
        self.home = self.repo.parent / "private state"
        self.home.mkdir(mode=0o700)
        (self.tools / "earth_perf").mkdir(parents=True)
        shutil.copyfile(bootstrap.__file__, self.tools / "earth_perf/bootstrap.py")
        shutil.copyfile(TOOLS / "earth_perf/revision_preview.py", self.tools / "earth_perf/revision_preview.py")
        (self.tools / "earth_perf/release.py").write_text(
            "import os\nfrom pathlib import Path\ndef default_home(): return Path(os.environ['BENCH_BOT_HOME'])\n")
        self.bot = self.home / "test-bench-bot"
        self.bot.mkdir()
        (self.tools / "earth_perf/sync.py").write_text(
            "def recover(home, tree): (tree / 'recovered').touch()\n")
        shutil.copyfile(TOOLS / "earth_perf/ab.py", self.tools / "earth_perf/ab.py")
        (self.tools / "earth_perf/game.py").touch()
        (self.tools / "earth_sync.py").write_text(CHILD)
        (self.tools / "earth_perf_mcp.py").write_text(CHILD)
        build = self.tools / "engine_build.sh"
        build.write_text("#!/bin/sh\ntest -f ../recovered && touch ../built\n")
        build.chmod(0o755)
        (self.repo / ".gitignore").write_text("/external\n")
        (self.repo / "external").mkdir()
        self.git("init", "-q", "-b", "main")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.tree = self.home / "sync/engine"

    def git(self, *args):
        return subprocess.check_output(["git", "-C", self.repo, "-c", "user.name=test",
                                        "-c", "user.email=test@test", "-c", "commit.gpgsign=false",
                                        *args], text=True).strip()

    def test_pin_fast_forward_keep_changes_and_ignore_later_branch_movement(self):
        self.git("switch", "-qc", "ahead")
        self.git("commit", "--allow-empty", "-qm", "later")
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("switch", "-q", "main")
        tree = bootstrap.managed_tree(self.home, self.repo)
        self.assertEqual(bootstrap.primary(tree), self.repo)
        self.assertEqual(tree, self.tree)
        self.assertEqual(self.git("-C", tree, "rev-parse", "HEAD"), self.git("rev-parse", "origin/main"))
        self.assertEqual((tree / "external").resolve(), self.repo / "external")
        (tree / "uncommitted").write_text("keep")
        self.git("commit", "--allow-empty", "-qm", "diverged")
        self.assertEqual(bootstrap.baseline(self.repo), self.git("rev-parse", "HEAD"))
        self.assertEqual(bootstrap.managed_tree(self.home, self.repo), tree)
        self.assertEqual((tree / "uncommitted").read_text(), "keep")
        self.git("-C", tree, "switch", "-qc", "someones-work")
        with self.assertRaises(ValueError):
            bootstrap.managed_tree(self.home, self.repo)

    def test_reject_redirect_to_developer_tree(self):
        self.tree.parent.mkdir()
        self.tree.symlink_to(self.repo)
        with self.assertRaises(ValueError):
            bootstrap.managed_tree(self.home, self.repo)
        self.assertEqual(self.git("status", "--porcelain"), "")

    def command(self, *args, check=True):
        env = dict(os.environ, EO_PERF_HOME=str(self.home), EO_ENGINE_QUALITY="hyper",
                   EO_LIVE_FRAME_EDGE="1920", BENCH_BOT_HOME=str(self.bot))
        return subprocess.run([sys.executable, "-I", self.tools / "earth_perf/bootstrap.py", *args],
                              env=env, capture_output=True, check=check, text=True, timeout=15)

    def pipe(self):
        os.mkfifo(self.home / "events")
        self.events = os.open(self.home / "events", os.O_RDWR)
        self.addCleanup(os.close, self.events)
        self.addCleanup(self.command, "stop")

    def event(self):
        if not select.select([self.events], [], [], 10)[0]:
            self.fail((self.home / "engine.log").read_text())
        line = bytearray()
        while not line.endswith(b"\n"):
            line.extend(os.read(self.events, 1))
        return json.loads(line)

    def test_single_launch_watch_and_stop(self):
        self.pipe()
        queue = self.home / "ab/queue"
        queue.mkdir(parents=True)
        for name, side in [("prior", {"code": "old"}), ("sync-before", {}), ("plain", {})]:
            (queue / (name + ".json")).write_text(json.dumps(dict(name=name, base={}, new=side)))
        (self.home / "ab/hold").touch()
        self.command("--hidden", "--no-trains")
        events = {kind: (args, root, cwd) for kind, args, root, cwd in (self.event(), self.event())}
        self.assertEqual(set(events), {"host", "watch"})
        args, root, cwd = events["host"]
        self.assertIn("--offscreen", args)
        self.assertEqual((self.home / "host-edge").read_text(), "1920")
        self.assertEqual((self.home / "watch-edge").read_text(), "")
        self.assertIn("--no-trains", args)
        self.assertEqual(args[args.index("--quality") + 1], "hyper")
        self.assertEqual(root, str(self.tree))
        self.assertEqual(cwd, str(self.tree / "native"))
        self.assertEqual(events["watch"][0], ["--home", str(self.home), "--repo", str(self.repo), "watch"])
        self.assertTrue((self.tree / "built").is_file())
        self.assertEqual(list(queue.iterdir()), [queue / "plain.json"])
        self.assertFalse((self.home / "ab/hold").exists())
        self.assertIn("already runs", self.command().stdout)
        self.assertIn("stopped", self.command("stop").stdout)
        self.assertEqual([self.event()[0], self.event()[0]], ["watch-stop", "host-stop"])
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_host_failure_closes_watcher(self):
        self.pipe()
        os.mkfifo(self.home / "fail")
        self.command("--fail")
        self.assertEqual({self.event()[0], self.event()[0]}, {"host", "watch"})
        (self.home / "fail").write_bytes(b"fail")
        self.assertEqual(self.event()[0], "watch-stop")

    def test_frozen_revision_launches_one_managed_host_and_restores(self):
        self.pipe()
        old = self.git("rev-parse", "HEAD")
        bootstrap.managed_tree(self.home, self.repo)
        (self.home / "sync/pause").touch()
        (self.bot / "PAUSE").touch()
        (self.tree / "original-overlay").write_text("accepted")
        (self.repo / "native/tools/engine_build.sh").write_text("#!/bin/sh\ntouch ../built\n")
        (self.repo / "manifest.json").write_text("candidate")
        self.git("add", ".")
        self.git("commit", "-qm", "complete revision")
        revision = self.git("rev-parse", "HEAD")
        self.command("--revision", revision, "--hidden")
        role, args, root, _ = self.event()
        self.assertEqual((role, root), ("host", str(self.tree)))
        self.assertIn("--live-restart", args)
        self.assertEqual((self.tree / "manifest.json").read_text(), "candidate")
        self.assertFalse((self.tree / "original-overlay").exists())
        self.assertEqual((self.home / "sync/baseline").read_text().strip(), old)
        self.assertIn("stopped", self.command("stop").stdout)
        self.assertEqual(self.event()[0], "host-stop")
        self.assertEqual((self.tree / "original-overlay").read_text(), "accepted")
        self.assertFalse((self.tree / "manifest.json").exists())
        self.assertTrue((self.home / "sync/pause").exists())

    def test_no_sync_skips_watcher_and_managed_build(self):
        self.pipe()
        self.command("--no-sync")
        role, args, root, _ = self.event()
        self.assertEqual((role, root), ("host", str(self.repo)))
        self.assertNotIn("--no-sync", args)
        self.assertEqual((self.home / "host-edge").read_text(), "")
        self.assertFalse(self.tree.exists())
        self.command("stop")
        self.assertEqual(self.event()[0], "host-stop")

    def test_another_game_keeps_its_hold(self):
        (self.home / "ab").mkdir()
        hold = self.home / "ab/hold"
        hold.touch()
        with (self.home / "game.lock").open("a") as game:
            fcntl.flock(game, fcntl.LOCK_EX)
            result = self.command(check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already owns", result.stderr)
        self.assertTrue(hold.exists())
        self.assertFalse(self.tree.exists())

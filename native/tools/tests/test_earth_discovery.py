"""Worktree discovery against real, isolated Git checkouts."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf.discovery import Discovery  # noqa: E402

SHADER = "native/eo-render/src/scene.wgsl"
RUST = "native/eo-app/src/bench/mod.rs"
CAR = "public/assets/vehicles/fleet-v4/car.glb"


def write(root, file, data):
    path = root / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=T", "-c", "user.email=t@t",
                           "-c", "commit.gpgsign=false", *args], check=True,
                          capture_output=True, text=True).stdout.strip()


class Worktrees(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        self.repo = self.folder / "main"
        self.repo.mkdir()
        self.engine = self.folder / "engine"
        self.state = self.folder / "sync"
        git(self.repo, "init", "-b", "main")
        write(self.repo, SHADER, b"initial shader")
        write(self.repo, RUST, b"initial rust")
        write(self.repo, CAR, b"\0base\n")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-m", "initial")
        self.base = git(self.repo, "rev-parse", "HEAD")

    def add(self, name, *args):
        path = self.folder / name
        git(self.repo, "worktree", "add", *args, str(path), "HEAD")
        return path

    def discovery(self):
        return Discovery(self.repo, self.engine, self.base, self.state)

    def test_new_worktree_committed_uncommitted_removed(self):
        scan = self.discovery().scan
        scan()
        tree = self.add("worker space", "-b", "feat/color")
        write(tree, SHADER, b"new")
        git(tree, "commit", "-am", "shader")
        new_file = "native/eo-render/src/new.rs"
        write(tree, new_file, b"module")
        (tree / RUST).unlink()
        write(tree, CAR, b"model\0")
        write(tree, "native/eo-render/tests/test.rs", b"test")
        write(tree, "native/eo-render/build.rs", b"build")
        write(tree, "public/data/city.json", b"{}")
        write(tree, "native/target-dev/build.rs", b"ignored")
        before = git(tree, "status", "--porcelain")
        found = scan()[str(tree)]
        self.assertEqual((found.branch, found.since, found.error), ("feat/color", self.base, ""))
        self.assertEqual(found.files, {SHADER: (b"initial shader", b"new"), RUST: (b"initial rust", None),
                                       new_file: (None, b"module"), CAR: (b"\0base\n", b"model\0")})
        self.assertEqual(found.skipped, ["native/eo-render/build.rs", "public/data/city.json"])
        self.assertEqual(before, git(tree, "status", "--porcelain"))
        write(tree, SHADER, b"initial shader")
        self.assertNotIn(SHADER, scan()[str(tree)].files)
        git(self.repo, "worktree", "remove", "--force", str(tree))
        self.assertNotIn(str(tree), scan())

    def test_committing_on_main_keeps_edits_and_detached_sessions(self):
        tree = self.add("detached", "--detach")
        write(tree, RUST, b"branch edit")
        write(self.repo, SHADER, b"committed locally")
        git(self.repo, "commit", "-am", "main moved")
        write(self.repo, RUST, b"main edit")
        found = self.discovery().scan()
        self.assertEqual(found[str(tree)].branch, "detached")
        self.assertEqual(found[str(tree)].files[RUST], (b"initial rust", b"branch edit"))
        self.assertEqual(found[str(self.repo)].files, {RUST: (b"initial rust", b"main edit"),
                                                       SHADER: (b"initial shader", b"committed locally")})

    def test_recent_divergent_commit_is_discovered(self):
        tree = self.add("saved", "-b", "saved")
        write(tree, RUST, b"committed")
        git(tree, "commit", "-am", "work")
        found = self.discovery().scan()
        self.assertEqual(found[str(tree)].files[RUST], (b"initial rust", b"committed"))

    def test_older_checkout_cannot_revert_unrelated_baseline_edits(self):
        newer = self.add("newer", "--detach")
        write(newer, SHADER, b"newer shader")
        git(newer, "commit", "-am", "ahead")
        baseline = git(newer, "rev-parse", "HEAD")
        write(self.repo, RUST, b"work")
        scan = Discovery(self.repo, newer, baseline, self.state).scan
        found = scan()[str(self.repo)]
        self.assertEqual(found.since, self.base)
        self.assertEqual(found.files, {RUST: (b"initial rust", b"work")})

    def test_dormant_resumes_and_survives_restart(self):
        tree = self.add("inactive", "--detach")
        old = write(tree, SHADER, b"old experiment")
        os.utime(old, (1, 1))
        scan = self.discovery().scan
        self.assertNotIn(str(tree), scan())
        write(tree, SHADER, b"current work")
        with patch("earth_perf.discovery.time.monotonic", return_value=time.monotonic() + 30):
            self.assertIn(str(tree), scan())
        os.utime(old, (1, 1))
        self.assertIn(str(tree), self.discovery().scan())

    def test_config_includes_only_registered_trees_and_respects_exclusions(self):
        scan = self.discovery().scan
        cold = self.add("cold", "--detach")
        os.utime(write(cold, SHADER, b"old"), (1, 1))
        hidden = self.add("hidden", "--detach")
        others = [hidden, self.add("engine", "--detach"), self.add("bench-bot/pr-wt", "--detach"),
                  self.add("engine-live", "--detach"), self.add("custom/.earth-release-abc", "--detach"),
                  self.folder / "not-registered"]
        for path in others:
            write(path, SHADER, b"not allowed")
        settings = {"include": [str(path) for path in [cold, *others]], "exclude": [str(hidden)]}
        (self.state / "worktrees.json").write_text(json.dumps(settings))
        self.assertEqual(set(scan()), {str(self.repo), str(cold)})

    def test_rejects_bad_config_without_forgetting_active_worktrees(self):
        scan = self.discovery().scan
        session = self.add("detached", "--detach")
        write(session, RUST, b"pending")
        first = scan()
        config = self.state / "worktrees.json"
        config.write_text(json.dumps({"include": ["../other"]}))
        with self.assertRaisesRegex(ValueError, "absolute paths"):
            scan()
        config.unlink()
        self.assertEqual(scan(), first)

    def test_symlink_cannot_escape_an_active_worktree_and_recovers(self):
        scan = self.discovery().scan
        tree = self.add("session", "--detach")
        shader = write(tree, SHADER, b"first")
        self.assertEqual(scan()[str(tree)].files[SHADER][1], b"first")
        shader.unlink()
        shader.symlink_to(write(self.folder, "outside", b"outside"))
        refused = scan()[str(tree)]
        self.assertIn("symlink", refused.error)
        self.assertFalse(refused.files)
        shader.unlink()
        write(tree, SHADER, b"fixed")
        self.assertEqual(scan()[str(tree)].files[SHADER][1], b"fixed")


if __name__ == "__main__":
    unittest.main()

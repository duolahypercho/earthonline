"""A revision preview must restore the managed worktree and editor state."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from earth_perf import bootstrap, promotion, restart, revision_preview, sessions, sync_client  # noqa: E402


class RevisionPreviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name).resolve() / "repo"
        self.repo.mkdir()
        self.home = self.repo.parent / "state"
        self.home.mkdir(mode=0o700)
        self.git("init", "-qb", "main")
        (self.repo / ".gitignore").write_text("external/\n")
        (self.repo / "native").mkdir()
        (self.repo / "native/README.md").write_text("native workspace")
        (self.repo / "source.rs").write_text("original")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.old = self.git("rev-parse", "HEAD")
        self.tree = bootstrap.managed_tree(self.home, self.repo)
        (self.tree / "source.rs").write_text("accepted overlay")
        (self.home / "sync/accepted.json").write_text('{"accepted":true}')
        (self.home / "sync/pause").touch()
        (self.home / "restart-snapshot.json").write_text("original scene")
        (self.home / "hot").mkdir()
        (self.home / "hot/original").write_text("accepted ABI")
        (self.tree / "native/target/release").mkdir(parents=True)
        (self.tree / "native/target/release/old-build").write_text("before")
        (self.repo / "manifest.json").write_text('{"data":"candidate"}')
        (self.repo / "source.rs").write_text("new commit")
        self.git("add", ".")
        self.git("commit", "-qm", "candidate")
        self.candidate = self.git("rev-parse", "HEAD")

    def git(self, *args):
        return subprocess.check_output(["git", "-C", self.repo,
                                        "-c", "user.name=test", "-c", "user.email=test@test",
                                        "-c", "commit.gpgsign=false", *args], text=True).strip()

    def assert_restored(self):
        self.assertEqual((self.tree / "source.rs").read_text(), "accepted overlay")
        self.assertFalse((self.tree / "manifest.json").exists())
        self.assertEqual((self.home / "sync/baseline").read_text().strip(), self.old)
        self.assertEqual((self.home / "sync/accepted.json").read_text(), '{"accepted":true}')
        self.assertEqual((self.home / "restart-snapshot.json").read_text(), "original scene")
        self.assertTrue((self.home / "sync/pause").exists())
        self.assertFalse((self.home / "engine-settings.json").exists())
        self.assertEqual((self.home / "hot/original").read_text(), "accepted ABI")
        self.assertFalse((self.home / "hot/preview").exists())
        self.assertEqual((self.tree / "native/target/release/old-build").read_text(), "before")
        _, saved, journal = revision_preview.locations(self.home)
        self.assertFalse(saved.exists())
        self.assertFalse(journal.exists())

    def test_full_commit_visible_then_original_dirty_overlay_restored(self):
        with revision_preview.admit(self.home, self.repo, self.candidate) as tree:
            self.assertEqual(tree, self.tree)
            self.assertEqual((tree / "source.rs").read_text(), "new commit")
            self.assertEqual(json.loads((tree / "manifest.json").read_text())["data"], "candidate")
            self.assertEqual(revision_preview.status(self.home)["revision"], self.candidate)
            (self.home / "hot").mkdir()
            (self.home / "hot/preview").write_text("preview ABI")
            cache = tree / "native/target/release/old-build"
            if cache.is_file():
                self.assertEqual(cache.read_text(), "before")
                cache.write_text("preview build")
            (self.home / "restart-snapshot.json").write_text("preview scene")
            (self.home / "engine-settings.json").write_text("preview settings")
        self.assert_restored()

    def test_build_failure_restores_original(self):
        with self.assertRaisesRegex(RuntimeError, "compile failed"):
            with revision_preview.admit(self.home, self.repo, self.candidate):
                raise RuntimeError("compile failed")
        self.assert_restored()

    def stage(self, fail=False):
        (self.repo / ".gitignore").write_text("external/\nnative/target/\n")
        script = self.repo / "native/tools/engine_build.sh"
        script.parent.mkdir()
        script.write_text("#!/bin/sh\n" + ("exit 1\n" if fail else
                          "mkdir -p target/release && echo staged > target/release/eo-app && chmod +x target/release/eo-app\n"))
        script.chmod(0o755)
        self.git("add", ".")
        self.git("commit", "-qm", "candidate builder")
        self.candidate = self.git("rev-parse", "HEAD")
        self.git("update-ref", "refs/remotes/origin/main", self.candidate)
        state = self.home / "sync"
        return promotion.prepare(self.home, self.repo, self.candidate, sessions.version(state)["token"])

    def test_promotion_build_failure_leaves_live_checkout_intact(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.stage(fail=True)
        self.assert_restored()
        self.assertFalse(list((self.home / "sync").glob("promotion-*/candidate")))

    def test_changed_executable_cannot_become_the_new_pin(self):
        plan = self.stage()
        new = promotion.folder(self.home / "sync", plan["token"]) / "candidate"
        (new / "native/target/release/eo-app").write_text("another build")
        with self.assertRaisesRegex(ValueError, "staged build"):
            promotion.activate(self.home, self.repo, plan)
        self.assert_restored()

    def test_promotion_stops_if_a_save_arrived_during_build(self):
        plan = self.stage()
        (self.home / "sync/accepted.json").write_text('{"accepted":"new edit"}')
        with self.assertRaisesRegex(ValueError, "Stale session"):
            promotion.activate(self.home, self.repo, plan)
        self.assertEqual((self.tree / "source.rs").read_text(), "accepted overlay")
        self.assertFalse((self.home / "sync/promotion.json").exists())

    def test_killed_during_promotion_recovers_even_a_partial_pin_write(self):
        plan = self.stage()
        promotion.activate(self.home, self.repo, plan)
        (self.home / "sync/baseline").write_text(self.candidate)
        (self.home / "sync/accepted.json").unlink()
        (self.home / "hot").mkdir()
        (self.home / "hot/preview").write_text("bad ABI")
        self.assertTrue(promotion.recover(self.home, self.repo))
        self.assertFalse(promotion.recover(self.home, self.repo))
        self.assert_restored()

    def run_promotion(self, fail=False, moved=False, changed=False):
        plan = self.stage()
        (self.home / "ab/queue").mkdir(parents=True)
        (self.home / "ab/hold").touch()
        (self.home / "ab/queue/old.json").write_text('{"name":"preview","base":{},"new":{}}')
        state = self.home / "sync"
        (state / "restart.request").write_text(json.dumps(
            dict(token="test", launch="before", reason="verified", promotion=plan)))
        host = Mock(home=self.home, launch="before", binary=self.tree / "native/target/release/eo-app")
        host.proc.poll.return_value = None
        def swap(reason, snapshot, install):
            install()
            self.assertEqual(sync_client.live_status(self.home)["state"], "restarting")
            self.assertEqual((state / "baseline").read_text().strip(), self.old)
            self.assertEqual((self.tree / "source.rs").read_text(), "new commit")
            if moved:
                self.git("update-ref", "refs/remotes/origin/main", self.old)
            if changed:
                host.binary.write_text("a different binary")
            if fail:
                raise ValueError("bad first frame")
            return dict(launch="after", feet_error_m=0)
        host.swap.side_effect = swap
        restart.serve(host)
        result = json.loads((state / "restart.result").read_text())
        self.assertEqual(result["token"], "test")
        self.assertFalse((state / "promotion.json").exists())
        if fail or moved or changed:
            self.assertEqual(result["state"], "recovered", result)
            host.start.assert_called_once_with(resume=True)
            host.restore.assert_called_once_with(host.save.return_value)
            self.assert_restored()
        else:
            self.assertEqual(result["state"], "restored", result)
            self.assertEqual((state / "baseline").read_text().strip(), self.candidate)
            receipt = json.loads((state / "verified.json").read_text())
            self.assertEqual(receipt["restored"]["launch"], "after")
            self.assertEqual((Path(receipt["backup"]) / "previous/source.rs").read_text(), "accepted overlay")
            self.assertFalse((state / "accepted.json").exists())
            self.assertFalse((self.home / "ab/queue/old.json").exists())
            self.assertEqual(bootstrap.managed_tree(self.home, self.repo), self.tree)

    def test_promote_only_after_first_frame_and_drop_old_measurements(self):
        self.run_promotion()

    def test_failed_scene_restore_restarts_previous_build(self):
        self.run_promotion(fail=True)

    def test_promotion_cannot_land_on_a_moving_target(self):
        self.run_promotion(moved=True)

    def test_restore_rechecks_the_binary_before_writing_the_pin(self):
        self.run_promotion(changed=True)

    def test_requires_full_sha_and_explicit_pause(self):
        with self.assertRaises(ValueError):
            with revision_preview.admit(self.home, self.repo, self.candidate[:8]):
                self.fail("abbreviated revision admitted")
        (self.home / "sync/pause").unlink()
        with self.assertRaises(ValueError):
            with revision_preview.admit(self.home, self.repo, self.candidate):
                self.fail("running watcher admitted")

    def test_recovery_after_abrupt_process_exit(self):
        # Leave the context while the Python process is killed, so its finally
        # block cannot run. The next supervisor must restore the original.
        script = "\n".join((
            "import sys, os",
            "from pathlib import Path",
            f"sys.path.insert(0, {str(TOOLS)!r})",
            "from earth_perf import revision_preview",
            f"with revision_preview.admit(Path({str(self.home)!r}), Path({str(self.repo)!r}), {self.candidate!r}):",
            "    os._exit(7)",
        ))
        child = subprocess.run([sys.executable, "-I", "-c", script], check=False)
        self.assertEqual(child.returncode, 7)
        self.assertEqual((self.tree / "source.rs").read_text(), "new commit")
        revision_preview.restore(self.home, self.repo)
        self.assert_restored()


if __name__ == "__main__":
    unittest.main()

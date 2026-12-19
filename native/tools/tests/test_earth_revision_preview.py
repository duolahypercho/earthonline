"""A revision preview must restore the managed worktree and editor state."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from earth_perf import bootstrap, revision_preview  # noqa: E402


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

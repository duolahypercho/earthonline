"""Fast offline checks for the resident source handoff."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare


def digest(data):
    return hashlib.sha256(data).hexdigest()


class PackageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="eo-resident-package-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.module = self.root / "source/native/eo-sim/src/room.rs"
        self.module.parent.mkdir(parents=True)
        self.module.write_bytes(b"pub const ROOM: usize = 7;\n")
        self.patch = self.root / "edits/eo-sim.patch"
        self.patch.parent.mkdir()
        self.patch.write_bytes(
            b"diff --git native/eo-sim/src/lib.rs native/eo-sim/src/lib.rs\n"
            b"--- native/eo-sim/src/lib.rs\n+++ native/eo-sim/src/lib.rs\n"
            b"@@ -0,0 +1 @@\n+mod room;\n"
        )
        self.files = [
            {"path": "native/eo-sim/src/room.rs", "before": None,
             "sha256": digest(self.module.read_bytes())},
            {"path": "native/eo-sim/src/lib.rs", "before": digest(b""),
             "sha256": digest(b"mod room;\n")},
        ]
        self.index = {
            "version": 1, "base": prepare.BASE, "files": self.files,
            "patches": [{"file": "edits/eo-sim.patch", "sha256": digest(self.patch.read_bytes())}],
        }

    def verify(self):
        (self.root / "inventory.json").write_text(json.dumps(self.index), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            return prepare.verify_package(self.root)

    def test_valid_and_reconstructed(self):
        self.assertEqual(self.verify(), self.index)
        result = self.root / "result"
        for item, blob in zip(self.files, [self.module.read_bytes(), b"mod room;\n"]):
            target = result / item["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob)
        with contextlib.redirect_stdout(io.StringIO()):
            prepare.verify_result(result, self.index)
        target.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            prepare.verify_result(result, self.index)

    def test_does_not_replace_an_existing_directory(self):
        sentinel = self.root / "previous"
        sentinel.write_bytes(b"existing")
        with self.assertRaisesRegex(ValueError, "already exists"):
            prepare.prepare(self.root, self.index)
        self.assertEqual(sentinel.read_bytes(), b"existing")

    def test_does_not_patch_this_checkout(self):
        with self.assertRaisesRegex(ValueError, "outside this repository"):
            prepare.prepare(prepare.REPO / "native", self.index)

    def test_wrong_source_revision(self):
        self.index["base"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "base"):
            self.verify()

    def test_changed_module(self):
        self.module.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.verify()

    def test_changed_patch(self):
        self.patch.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.verify()

    def test_changed_adapter_target(self):
        self.files[1]["path"] = "native/eo-sim/src/other.rs"
        with self.assertRaisesRegex(ValueError, "Unexpected change"):
            self.verify()

    def test_ambiguous_filename_on_case_insensitive_systems(self):
        self.files.append(dict(self.files[0], path="native/eo-sim/src/Room.rs"))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.verify()

    def test_unlisted_module(self):
        self.module.with_name("extra.rs").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Unlisted"):
            self.verify()

    def test_only_local_relative_source_paths(self):
        for name in ["../other", "native/../bad", "native/.git/x", "d:/doc", r"native\room.rs", "/file"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                prepare.child(self.root, name)


if __name__ == "__main__":
    unittest.main()

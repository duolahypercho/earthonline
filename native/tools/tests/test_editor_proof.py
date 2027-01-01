"""Private play proof must reject a stale image and refuse any non-play host."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import editor_proof, proof


class EditorProofTests(unittest.TestCase):
    def test_reject_stale_missing_or_invalid_presentation(self):
        row = dict(revision="play-4", presented_revision="play-4", presented_frame=42)
        self.assertEqual(editor_proof.presented(row, "play-4"), "play-4")
        for bad in (dict(presented_frame=0), dict(presented_frame=True),
                    dict(presented_revision="play-3"), dict(revision=None)):
            with self.assertRaises(ValueError):
                editor_proof.presented({**row, **bad})
        with self.assertRaises(ValueError):
            editor_proof.presented(row, "play-2")

    def test_does_not_replace_read_only_checks(self):
        for args in (["--play"], ["--play","--no-smooth-time","--switch-report"],
                     ["--play","--no-smooth-time","--no-live-editor"], ["--bench"]):
            with self.assertRaisesRegex(ValueError, "editor-check"):
                proof.execute(None, None, None, None, args, editor_check=True)

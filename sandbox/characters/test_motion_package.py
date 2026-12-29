# SPDX-License-Identifier: Apache-2.0
"""Check the source package without accessing private media or starting the host."""
from email.message import Message
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import studio
import studio_group
import studio_verify


class OfflineStudio(unittest.TestCase):
    def setUp(self):
        self.host = "127.0.0.1:12345"
        for key, value in (("host", self.host), ("motions", []), ("TAKES", {}), ("TITLES", {})):
            p = patch.object(studio, key, value, create=True)
            p.start()
            self.addCleanup(p.stop)

    def request(self, path):
        handler = object.__new__(studio.Review)
        handler.path = path
        handler.headers = Message()
        for key, value in (
            ("Host", self.host), ("Origin", "http://" + self.host),
            ("Content-Type", "application/json"), ("Content-Length", "2"), ("X-Studio", studio.TOKEN)
        ):
            handler.headers[key] = value
        handler.rfile = BytesIO(b"{}")
        handler.send_error = lambda code, *args: setattr(handler, "result", (code, None))
        handler.reply = lambda body, code=200: setattr(handler, "result", (code, json.loads(body)))
        return handler

    def test_import_and_help_do_not_require_a_cast(self):
        source = Path(studio.__file__).resolve().parent
        command = [
            sys.executable, "-B", "-S", "-c",
            "from pathlib import Path\n"
            "from unittest.mock import patch\n"
            "with patch.object(Path,'read_text',side_effect=AssertionError('import read a local file')):\n"
            " import studio, studio_group\n"
            " assert studio.local_card.cache_info().currsize == 0",
        ]
        # unittest.mock itself is a standard library module.
        subprocess.run(command, check=True, cwd=source)
        for tool in ("studio.py", "studio_group.py"):
            result = subprocess.run([sys.executable, "-B", "-S", tool, "--help"], check=True,
                                    cwd=source, capture_output=True)
            self.assertIn(b"usage:", result.stdout)

    def test_missing_private_card_stops_rehearsal(self):
        studio.local_card.cache_clear()
        self.addCleanup(studio.local_card.cache_clear)
        with patch.object(Path, "read_text", side_effect=FileNotFoundError):
            self.assertEqual(list(studio.PEOPLE), [])
            with self.assertRaisesRegex(ValueError, "registered fitted actors"):
                studio_group.posture_recipe("line-walk", {})
        studio.local_card.cache_clear()
        with patch.object(Path, "read_text", return_value='{"subjects":[{}],"shots":[]}'):
            with self.assertRaisesRegex(ValueError, "Invalid studio card"):
                list(studio.PEOPLE)

    def test_private_card_rejects_missing_timing_and_ambiguous_ownership(self):
        member = dict(name="actor-1", actor="body", fit="fit")
        valid = dict(citizen_key=65, stride_phase=0.1, start_tick=30)
        self.addCleanup(studio.local_card.cache_clear)
        for perf in (None, {}, dict(valid, citizen_key=True), dict(valid, stride_phase=1),
                     dict(valid, start_tick=601), dict(valid, start_tick=-1), valid):
            people = [dict(member, performance=perf)]
            if perf == valid:
                people.append(dict(people[0], name="actor-2"))
            studio.local_card.cache_clear()
            with patch.object(Path, "read_text", return_value=json.dumps(dict(subjects=people, shots=[]))):
                with self.assertRaises(ValueError):
                    list(studio.PEOPLE)

    def test_dialogue_can_be_unavailable_on_a_walking_card(self):
        with patch.object(studio, "local_card", return_value=dict(shots=[])):
            with self.assertRaisesRegex(studio.SelectionError, "reply-00"):
                studio.dialogue_source()
        line = dict(name="reply-00", partner={"target": 1}, speech_path=[{}])
        with patch.object(studio, "local_card", return_value=dict(shots=[line])):
            self.assertEqual(studio.dialogue_source(), line)

    def test_prepare_only_the_private_render_folder(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            with patch.object(studio, "PRIVATE", root):
                with self.assertRaises(OSError):
                    studio.prepare_outputs()
                self.assertEqual(list(root.iterdir()), [])
                (root / "cards").mkdir()
                self.assertEqual(studio.prepare_outputs(), root / "renders")
                self.assertTrue(studio.prepare_outputs().is_dir())
                self.assertEqual(list((root / "renders").iterdir()), [])

    def test_local_library_only_exposes_labels(self):
        with patch.object(studio, "PEOPLE", [{"name": "actor-1", "actor": "opaque-folder/body"}]):
            request = self.request("/library")
            request.do_GET()
            code, data = request.result
            self.assertEqual((code, data["people"], data["person_keys"]), (200, ["Actor 1"], ["actor-1"]))
            self.assertNotIn("opaque-folder", json.dumps(data))
            request.headers.replace_header("Origin", "https://example.invalid")
            request.do_GET()
            self.assertEqual(request.result, (403, None))

    def test_solo_error_does_not_send_private_paths(self):
        for problem in (FileNotFoundError("local-folder/fit"), ValueError("local-folder/fit")):
            request = self.request("/render")
            with patch.object(studio, "render", side_effect=problem) as export:
                request.do_POST()
                export.assert_called_once_with({})
            self.assertEqual(request.result[0], 400)
            self.assertNotIn("local-folder", json.dumps(request.result))
            self.assertFalse(studio.RENDER.locked())

    def test_bad_client_token_cannot_queue_a_take(self):
        request = self.request("/render")
        request.headers.replace_header("X-Studio", "invalid")
        with patch.object(studio, "render") as export:
            request.do_POST()
            export.assert_not_called()
        self.assertEqual(request.result, (403, None))

    def test_missing_capture_guard_cannot_start_a_process(self):
        with patch.object(studio.shutil, "which", return_value=None), patch.object(subprocess, "run") as runner:
            with self.assertRaisesRegex(RuntimeError, "PowerShell"):
                studio.capture({}, "invalid", "invalid")
            runner.assert_not_called()

    def test_reject_truncated_patch(self):
        path = "sandbox/characters/portrait.rs"
        entries = {path: dict(base="old", result="new", patch="bad.patch")}
        diff = (f"diff --git a/{path} b/{path}\nindex old..new 100644\n"
                f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-removed\n").encode()
        with patch.object(studio_verify, "unix", return_value=diff):
            with self.assertRaisesRegex(ValueError, "Truncated"):
                studio_verify.check_patch("bad.patch", entries, None)


if __name__ == "__main__":
    unittest.main()

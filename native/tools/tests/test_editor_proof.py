"""Private play proof must reject a stale image and refuse any non-play host."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import editor_proof, proof


class EditorProofTests(unittest.TestCase):
    def test_feed_comes_from_the_scene_store_not_the_release_coordinator(self):
        from unittest.mock import patch
        with patch.dict("os.environ", {"EO_PERF_HOME": "shared-scene", "BENCH_BOT_HOME": "proof"}):
            self.assertEqual(proof.editor_home(), Path("shared-scene").absolute())

    def test_rows_must_match_the_presented_page_and_report_refusals(self):
        check = editor_proof.check_panel
        panel = dict(title="Errors", rows=[dict(value="refused", note="invalid fov")])
        check(panel, "Errors")
        for invalid in [None, dict(panel, title="Tasks"), dict(panel, rows=[]),
                        dict(panel, rows=[dict(value="No errors")])]:
            with self.assertRaises(ValueError):
                check(invalid, "Errors")
        with self.assertRaises(ValueError):
            check(panel, None)
        with self.assertRaises(ValueError):
            check(dict(panel, title="Tasks", task_seq=7, warning="stale"), "Tasks")

    def test_selected_light_cannot_be_replaced_by_its_page_name(self):
        panel = dict(title="Point lights", rows=[dict(label="Light", value="inspection")])
        editor_proof.check_panel(panel, "Point lights", {"Light": "inspection"})
        panel["rows"][0]["value"] = "—"
        with self.assertRaises(ValueError):
            editor_proof.check_panel(panel, "Point lights", {"Light": "inspection"})

    def test_private_reconnect_preserves_the_live_producer_and_observes_new_work(self):
        from tempfile import TemporaryDirectory
        from earth_perf import task_feed
        import json
        import time

        with TemporaryDirectory() as temp:
            base = Path(temp)
            live = base / "private"
            live.mkdir()
            source = base / task_feed.FILE
            target = live / task_feed.FILE
            target.symlink_to(source)
            task_feed.publish(base, dict(time=time.time(), tasks=[dict(seq=1)]))
            frame = 0

            def status():
                nonlocal frame
                frame += 1
                snap = json.loads(target.read_text())
                stale = time.time() - snap["time"] > 15
                if stale:
                    self.assertFalse(target.is_symlink())
                    self.assertLess(time.time() - json.loads(source.read_text())["time"], 15)
                    task_feed.publish(base, dict(time=time.time(), tasks=[dict(seq=2)]))
                return dict(presented_frame=frame, editor_panel=dict(
                    title="Tasks", rows=[dict(label="In progress")], task_seq=snap["tasks"][0]["seq"],
                    warning="Task feed stale" if stale else None))

            editor_proof.check_feed(live, base, status)
            self.assertTrue(target.is_symlink())
            events = json.loads((base / "editor-feed.json").read_text())
            self.assertEqual([e["seq"] for e in events], [1, 1, 2])

    def test_reject_stale_missing_or_invalid_presentation(self):
        row = dict(revision="play-4", presented_revision="play-4", presented_frame=42)
        self.assertEqual(editor_proof.presented(row, "play-4"), "play-4")
        for bad in (dict(presented_frame=0), dict(presented_frame=True),
                    dict(presented_revision="play-3"), dict(revision=None)):
            with self.assertRaises(ValueError):
                editor_proof.presented({**row, **bad})
        with self.assertRaises(ValueError):
            editor_proof.presented(row, "play-2")

    def test_retry_must_retain_the_session_change_and_first_frame(self):
        row = dict(revision="play-5", presented_revision="play-5", presented_frame=15,
                   actor="owner", applied={"fov": 50}, change=5, presentation="presented")
        replay = dict(row, replayed=True)
        editor_proof.check_replay(row, replay)
        for bad in (dict(actor="another"), dict(presented_frame=16), dict(change=6),
                    dict(replayed=False), dict(superseded=["fov"]), dict(applied={"fov": 65})):
            with self.assertRaisesRegex(ValueError, "Replay"):
                editor_proof.check_replay(row, dict(replay, **bad))

    def test_session_and_field_must_match_the_presented_change(self):
        trace = [dict(change=1, actor="one", presented_frame=10, applied={"at.asset/a": 2}),
                 dict(change=2, actor="two", presented_frame=11, applied={"at.asset/b": 3})]
        a = dict(id=1, actor="one", presented_frame=10, fields=["at.asset/a"])
        b = dict(id=2, actor="two", presented_frame=11, fields=["at.asset/b"])
        self.assertEqual(editor_proof.check_events(trace, dict(gap=False, events=[a, b])), [a, b])
        for changed in [dict(actor="two"), dict(presented_frame=9), dict(fields=["at.asset/b"]),
                        dict(superseded=["at.asset/a"])]:
            with self.assertRaisesRegex(ValueError, "session"):
                editor_proof.check_events(trace, dict(gap=False, events=[{**a, **changed}, b]))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            editor_proof.check_events(trace, dict(gap=True, events=[a, b]))

    def test_scope_readback_rejects_unrelated_edits_and_wrong_inheritance(self):
        before = [("asset/a", "gloss"), ("table", None)]
        a = {"from": "asset/a", "value": "gloss"}
        b = {"from": "table", "value": None}
        editor_proof.validate_scope(a, b, before)
        for wrong in (a, {"from": "world", "value": None}, {"from": "table"}):
            with self.assertRaisesRegex(ValueError, "Scoped edit"):
                editor_proof.validate_scope(a, wrong, before)

    def test_does_not_replace_read_only_checks(self):
        for args in (["--play"], ["--play","--no-smooth-time","--switch-report"],
                     ["--play","--no-smooth-time","--no-live-editor"], ["--bench"]):
            with self.assertRaisesRegex(ValueError, "editor-check"):
                proof.execute(None, None, None, None, args, editor_check=True)

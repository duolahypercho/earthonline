from pathlib import Path
from contextlib import closing
import json
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import store, tasks, task_feed


class Feed(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "native game supervisor uses Unix sockets")
    def test_dashboard_and_supervisor_share_one_publisher_and_hand_off(self):
        with tempfile.TemporaryDirectory() as temp:
            with task_feed.writer(temp) as first:
                self.assertTrue(first)
                with task_feed.writer(temp) as second:
                    self.assertFalse(second)
            with task_feed.writer(temp) as replacement:
                self.assertTrue(replacement)


    def test_snapshot_preserves_actor_files_and_rejection_without_other_projects(self):
        with tempfile.TemporaryDirectory() as temp, closing(store.connect(Path(temp))) as db:
            ctx = dict(repo="one", root="checkout", branch="dev", head="e" * 40)
            tasks.change(db, dict(ctx, repo="two"), "add", "B", "other", 0, title="Other", goal="Private")
            row = tasks.change(db, ctx, "add", "A", "lead", 0, title="Doors", goal="Scope to one item")
            unassigned = task_feed.snapshot(db, "one", time.time())["tasks"][0]
            self.assertEqual(unassigned["actor"], "")
            self.assertGreater(unassigned["stamp"], 0)
            nxt = tasks.change(db, ctx, "claim", "A", "agent", row["seq"],
                               proposal=dict(writes=[["file","one.rs"]], uses=[], route="engine"))
            s = task_feed.snapshot(db, "one", time.time())
            self.assertEqual(s["total"], 1)
            self.assertEqual(s["tasks"][0]["files"], ["one.rs"])
            self.assertEqual(s["activity"][0]["actor"], "agent")
            self.assertEqual(s["tasks"][0]["actor"], "agent")
            self.assertEqual(s["activity"][0]["stamp"], s["tasks"][0]["stamp"])
            task_feed.publish(temp, s)
            receipt = tasks.change(db, ctx, "submit", "A", "agent", nxt["seq"], note="Check")
            tasks.change(db, ctx, "reject", "A", "lead", receipt["seq"], note="No play frame")
            task_feed.publish(temp, task_feed.snapshot(db, "one", time.time()))
            end = json.loads((Path(temp) / task_feed.FILE).read_text())
            self.assertEqual(end["activity"][0]["note"], "No play frame")
            self.assertEqual(end["activity"][0]["action"], "reject")
            self.assertEqual(end["tasks"][0]["files"], [])
            self.assertEqual(end["tasks"][0]["state"], "ready")

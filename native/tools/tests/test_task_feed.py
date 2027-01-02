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


    def test_all_task_pages_preserve_available_work_and_board_totals(self):
        with tempfile.TemporaryDirectory() as temp, closing(store.connect(Path(temp))) as db:
            ctx = dict(repo="one", root="checkout", branch="dev", head="e" * 40)
            rows = [dict(id=f"T{i}", title="Door", state="accepted", needs=[], goal="Scope")
                    for i in range(533)]
            rows[0]["state"] = "available"
            rows[1]["state"] = "open"
            rows[4]["state"] = "open"
            rows[5].update(state="open", needs=["T4"])
            rows[6]["state"] = "blocked"
            rows[7]["state"] = "review"
            rows[8]["state"] = "active"  # No lease remains.
            tasks.seed(db, ctx, rows)
            first = tasks.view(db, "one")["T1"]
            tasks.change(db, ctx, "claim", "T1", "mcp-ada", first["seq"],
                         proposal=dict(writes=[["file", "file.rs"]], uses=[], route="engine"))
            task_feed.publish(temp, task_feed.snapshot(db, "one", time.time()))
            head = json.loads((Path(temp) / task_feed.FILE).read_text())
            self.assertEqual(head["counts"], {"active": 1, "available": 1, "accepted": 526,
                                              "blocked": 1, "review": 1, "ready": 1,
                                              "waiting": 1, "expired": 1})
            self.assertEqual(head["assignments"], {"mcp-ada": ["T1"]})
            self.assertEqual(head["total"], 533)
            found = list(head["tasks"])
            self.assertEqual([r["id"] for r in found[:7]],
                             ["T1", "T7", "T6", "T4", "T0", "T8", "T5"])
            size = head["page_size"]
            self.assertEqual(len(found), size)
            for start in range(size, head["total"], size):
                path = Path(temp) / f"editor-work-{start // size}.json"
                self.assertLessEqual(path.stat().st_size, 2_000_000)
                page = json.loads(path.read_text())
                self.assertEqual(page["page"], start // size)
                self.assertEqual(page["time"], head["time"])
                self.assertEqual(page["total"], head["total"])
                self.assertLessEqual(len(page["tasks"]), size)
                found.extend(page["tasks"])
            self.assertCountEqual([r["id"] for r in found], [r["id"] for r in rows])
            self.assertEqual(head["latest_seq"], max(r["seq"] for r in found))
            self.assertEqual(found[-1]["id"], "T2")
            self.assertEqual(head["task_pages"], {r["id"]: i // size for i, r in enumerate(found)})
            # A private recording can replace only its link with a stale index.
            if sys.platform != "win32":
                with tempfile.TemporaryDirectory() as live:
                    private = Path(live) / task_feed.FILE
                    private.symlink_to(Path(temp) / task_feed.FILE)
                    task_feed.publish(live, dict(head, time=0))
                    self.assertEqual(json.loads(private.read_text())["time"], 0)
                    self.assertEqual(json.loads((Path(temp) / task_feed.FILE).read_text()), head)
                    self.assertTrue((Path(temp) / "editor-work-1.json").is_file())
            # Swapping to a smaller journal does not leave old pages behind.
            task_feed.publish(temp, task_feed.snapshot(db, "two", time.time()))
            self.assertFalse(list(Path(temp).glob("editor-work-*.json")))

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

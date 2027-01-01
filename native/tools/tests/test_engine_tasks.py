"""Work from different checkout processes reaches one ordered task journal."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import store, tasks, work
import engine_tasks


def edit(name):
    return dict(writes=[["file", name]], uses=["control:lumen"], route="engine", reason="Depth reuse")


class Tasks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.db = store.connect(self.home)
        self.addCleanup(self.db.close)
        self.ctx = dict(repo="shared", root="tree", branch="topic", head="1" * 40)
        self.change("add", title="Depth", goal="Match every level")

    def rows(self):
        return {t["id"]: t for t in tasks.snapshot(self.db, "shared")}

    def change(self, op, key="A", actor="one", **kw):
        seq = self.rows().get(key, {}).get("seq", 0)
        return tasks.change(self.db, self.ctx, op, key, actor, kw.pop("seq", seq), **kw)

    def test_two_workers_same_task_only_one_admitted(self):
        seq = self.rows()["A"]["seq"]

        def take(i):
            with closing(store.connect(self.home)) as db:
                try:
                    tasks.change(db, dict(self.ctx, root=str(i)), "claim", "A", str(i), seq,
                                 proposal=edit(str(i)))
                    return True
                except ValueError:
                    return False
        with ThreadPoolExecutor(6) as pool:
            self.assertEqual(sum(pool.map(take, range(8))), 1)
        self.assertEqual(self.rows()["A"]["state"], "active")
        self.assertEqual(len(list(work.active(self.db, "shared", 0))), 1)
        self.assertEqual(tasks.snapshot(self.db, "other"), [])

    def test_expired_owner_cannot_submit_or_replay(self):
        with patch("time.time", return_value=50):
            self.change("claim", proposal=edit("file"))
            before = self.rows()["A"]["seq"]
            self.change("progress", note="Building")
            with self.assertRaises(ValueError):
                self.change("progress", seq=before, note="Old message")
        self.assertEqual(self.rows()["A"]["state"], "expired")
        with self.assertRaises(ValueError):
            self.change("submit", note="stale")
        self.change("claim", actor="two", proposal=edit("file"))
        with self.assertRaises(ValueError):
            self.change("release")
        self.change("block", actor="two", note="missing GPU")
        self.assertEqual(self.rows()["A"]["state"], "blocked")
        self.change("reopen", note="GPU available")
        self.assertEqual(self.rows()["A"]["state"], "ready")

    def test_file_conflict_rolls_back_claim_and_journal(self):
        self.change("add", "B", title="Other", goal="Match every level")
        self.change("claim", proposal=edit("shared.rs"))
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.change("claim", "B", actor="two", proposal=edit("shared.rs"))
        self.assertEqual(self.rows()["B"]["state"], "ready")
        self.assertEqual(len(tasks.history(self.db, "shared", "B")), 1)
        self.change("release")
        self.change("claim", "B", actor="two", proposal=edit("shared.rs"))

    def test_review_is_independent_and_reopening_invalidates_dependents(self):
        self.change("add", "B", title="Verify", goal="Matched replay", needs=["A"])
        with self.assertRaises(ValueError):
            self.change("claim", "B", proposal=edit("other.rs"))
        self.change("assign", assignee="one")
        with self.assertRaises(ValueError):
            self.change("claim", actor="two", proposal=edit("other.rs"))
        for key in ["A", "B"]:
            self.change("claim", key, proposal=edit("shared.rs"))
            with self.assertRaises(ValueError):
                self.change("submit", key)
            self.change("submit", key, note="Report 100")
            with self.assertRaises(ValueError):
                self.change("accept", key, note="Self approval")
            self.change("accept", key, actor="reviewer", note="Matched report 100")
            self.assertEqual(self.rows()[key]["state"], "accepted")
        self.change("reopen", note="Depth format changed")
        self.assertEqual(self.rows()["B"]["state"], "waiting")
        self.assertEqual(tasks.history(self.db, "shared", "B")[-1]["action"], "invalidate")

    def test_changed_branch_cannot_publish_previous_claim(self):
        self.change("claim", proposal=edit("file"))
        self.ctx["branch"] = "unrelated"
        with self.assertRaises(ValueError):
            self.change("submit", note="Different checkout")
        self.ctx["branch"] = "topic"
        self.change("release")

    def test_claim_routes_cannot_bypass_task_state(self):
        self.change("claim", proposal=edit("file"))
        with self.assertRaises(ValueError):
            work.reserve(self.db, "shared", "other", "b", "h", "A", "two", edit("other"), 90)
        with self.assertRaises(ValueError):
            work.update(self.db, "shared", "tree", self.rows()["A"]["claims"][0])
        self.assertEqual(self.rows()["A"]["state"], "active")

    def test_returned_work_has_no_current_candidate(self):
        self.change("claim", proposal=edit("file"))
        self.change("submit", note="version 1")
        self.change("reject", actor="another", note="wrong build")
        self.change("claim", proposal=edit("file"))
        self.assertNotIn("candidate", self.rows()["A"])
        self.assertEqual(tasks.history(self.db, "shared", "A")[2]["record"]["candidate"], self.ctx["head"])

    def test_import_is_idempotent_and_keeps_open_work(self):
        defs = engine_tasks.definitions()
        tasks.seed(self.db, self.ctx, defs)
        self.change("assign", "N01", assignee="Ada")
        tasks.seed(self.db, self.ctx, defs)
        rows = self.rows()
        self.assertEqual(rows["N01"]["assignee"], "Ada")
        self.assertTrue({"L21", "B56", "V01", "M01"} <= rows.keys())
        self.assertEqual(len(rows), len(defs) + 1)

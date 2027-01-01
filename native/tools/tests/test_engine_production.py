from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_tasks
from earth_perf import store, tasks


class Production(unittest.TestCase):
    def test_timing_moves_once_and_preserves_claims_and_verification(self):
        ctx = dict(repo="test", root="tree", branch="topic", head="a" * 40)
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        db = store.connect(Path(home.name))
        self.addCleanup(db.close)
        original = engine_tasks.definitions(original=True)
        manual = next(r for r in original if r["id"] == "P-N05")
        tasks.change(db, ctx, "add", "P-N05", "lead", 0, title=manual["title"],
                     area=manual["area"], goal=manual["goal"])
        tasks.seed(db, ctx, original)
        with self.assertRaisesRegex(ValueError, "P-N05"):
            engine_tasks.separate_timing(db, "test", "unrelated")
        before = tasks.latest(db, "test")
        tasks.change(db, ctx, "claim", "P-M05", "owner", before["P-M05"]["seq"],
                     proposal=dict(writes=[["review", "P-M05"]], uses=[], route="review"))
        active = tasks.latest(db, "test")["P-M05"]
        changed = engine_tasks.separate_timing(db, "test", "lead")
        self.assertEqual(engine_tasks.separate_timing(db, "test", "lead"), [])
        current = tasks.latest(db, "test")
        self.assertEqual(current["M05"], before["M05"])
        for field in ("claims", "assignee", "head", "state", "needs"):
            self.assertEqual(current["P-M05"][field], active[field])
        self.assertIn("stress occlusion", current["P-M05"]["goal"])
        self.assertNotIn("p99", current["P-M05"]["goal"])
        self.assertIn("p99", current["PHASE-4"]["goal"])
        for key in changed:
            if key.startswith("P-"):
                self.assertIn(key, current["PHASE-4"]["goal"])
        self.assertEqual(current["PHASE-1"]["needs"], before["PHASE-1"]["needs"])
        self.assertEqual(len(current["PHASE-1"]["needs"]), 56)
        self.assertTrue(all(current[r["id"]]["goal"] == r["goal"] for r in engine_tasks.definitions()))

    def test_migration_refuses_partial_changes_if_phase_four_was_customized(self):
        ctx = dict(repo="test", root="tree", branch="topic", head="a" * 40)
        with tempfile.TemporaryDirectory() as home:
            db = store.connect(Path(home))
            try:
                rows = engine_tasks.definitions(original=True)
                next(r for r in rows if r["id"] == "PHASE-4")["goal"] = "Project-specific gate"
                tasks.seed(db, ctx, rows)
                before = tasks.latest(db, "test")
                with self.assertRaisesRegex(ValueError, "PHASE-4"):
                    engine_tasks.separate_timing(db, "test", "lead")
                self.assertEqual(tasks.latest(db, "test"), before)
            finally:
                db.close()

    def test_implementation_is_separate_and_blocks_the_next_phase(self):
        catalogue = {r["id"]: r for r in engine_tasks.definitions()}
        checks = {k for k in catalogue if k[:1] in "NLMV" and k[1:].isdigit() and k != "M01"}
        work = {"P-" + k for k in checks}
        self.assertEqual(len(work), 48)
        self.assertTrue(all(catalogue[k]["state"] not in tasks.SATISFIED for k in work))
        first = set(catalogue["PHASE-1"]["needs"])
        self.assertTrue(work <= first)
        self.assertTrue({"E-DOCK", "E-FEED", "E-LIVE", "E-EDIT", "E-POV", "E-LOG", "E-HOST"} <= first)
        self.assertFalse(checks & first)
        for n in (2, 3, 4):
            self.assertEqual(catalogue[f"PHASE-{n}"]["needs"], [f"PHASE-{n - 1}"])

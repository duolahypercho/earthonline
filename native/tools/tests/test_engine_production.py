from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_tasks
from earth_perf import tasks


class Production(unittest.TestCase):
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

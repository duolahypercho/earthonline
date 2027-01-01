"""Engine inspection must preserve unknowns, raw evidence and stable task identities."""
import copy
import csv
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_inspector as inspector  # noqa: E402


class Inspector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = inspector.collect()
        cls.names = {r["name"] for r in cls.data["controls"]}

    def test_all_sources_and_profiles_are_represented(self):
        reg = inspector.read(inspector.REG / "switches.json")
        rows = inspector.unique(self.data["controls"], "name")
        self.assertTrue({r["feature"] for r in reg["switches"]} <= self.names)
        for k, p in reg["launch"]["profiles"].items():
            for name, flag in p["resolved"].items():
                self.assertIs(rows[name]["resolved"][k], flag, (name, k))
        self.assertEqual(set(self.data["recipes"]), {"low", "medium", "high", "hyper"})
        self.assertEqual(len(self.data["passes"]), self.data["timers"]["sites"])
        self.assertIsNone(self.data["live"])
        self.assertTrue(any(not row["switches"] for row in self.data["modules"]))

    def test_insertion_and_alias_do_not_fabricate_a_resolution(self):
        reg = {"switches": [{"feature": "a"}, {"feature": "b"}],
               "launch": {"aliases": {"alt": "a"}, "prerequisites": {"a": ["other"]},
                          "profiles": {"play": {"inserted": ["--b", "--no-a"],
                                                "resolved": {"a": True, "other": False}}}}}
        reg["switches"].append({"feature": "alt"})
        rows = inspector.unique(inspector.controls(reg, []), "name")
        self.assertTrue(rows["b"]["inserted"]["play"])
        self.assertEqual(rows["b"]["resolved"], {})
        self.assertIs(rows["a"]["inserted"]["play"], False)
        self.assertIs(rows["alt"]["resolved"]["play"], True)
        self.assertEqual(rows["a"]["blocked"]["play"], ["other"])
        self.assertEqual(rows["other"]["kind"], "Profile only")

    def test_board_and_migration_ids_survive_regeneration(self):
        board = inspector.unique(self.data["board"], "id")
        self.assertTrue({f"B{i:02}" for i in range(1, 37)} <= board.keys())
        items = inspector.unique(self.data["migrations"], "id")
        for prefix, n in (("N", 18), ("L", 21)):
            self.assertTrue({f"{prefix}{i:02}" for i in range(1, n + 1)} <= items.keys())
        text = (inspector.ROOT / "Docs/ENGINE-INFRASTRUCTURE-BLUEPRINT.md").read_text()
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if "://" not in link and not link.startswith("#"):
                self.assertTrue((inspector.ROOT / "Docs" / link.split("#")[0]).exists(), link)
        with self.assertRaisesRegex(ValueError, "cyclic"):
            inspector.board(text.replace("| B01 | available | Tools | — |", "| B01 | available | Tools | B01 |"))

    def test_reject_duplicate_owners_unknown_inputs_and_false_closure(self):
        products = self.data["products"]
        with self.assertRaisesRegex(ValueError, "duplicate output"):
            inspector.validate([], products + [products[0]], self.names)
        for change in (dict(needs=["N01"]), dict(needs=["nobody"]),
                       dict(state="verified", evidence=[]), dict(control="unknown-control")):
            items = copy.deepcopy(self.data["migrations"])
            items[0].update(change)
            with self.assertRaises(ValueError):
                inspector.validate(items, products, self.names)

    def test_live_report_uses_paired_observations_and_checks_pages(self):
        from earth_perf import game

        survey = dict(revision="R", presented_revision="R", presented_frame=19,
                      rendering={"gpu": True}, feature_rendering={"activation": dict(
                          revision="R", quality="high", features={"lumen": {"resolved": True}})})
        first = dict(assets=["one"], total=2, next=1)
        last = dict(assets=["two"], total=2, next=None)
        with patch.object(game, "request", side_effect=[survey, first, last]) as request:
            live = inspector.sample(None)
            self.assertEqual([c.args[2] for c in request.call_args_list],
                             ["earth_status", "earth_assets", "earth_assets"])
            self.assertEqual(request.call_args.args[3]["offset"], 1)
            self.assertEqual(live["assets"], ["one", "two"])
            self.assertEqual(live["frame"], 19)
            self.assertTrue(live["features"]["lumen"]["resolved"])
            self.assertIsNone(live["features"]["lumen"]["last_effect"])
        for responses in ([dict(survey, presented_revision="old")],
                          [survey, first, dict(last, assets=["one"])],
                          [survey, dict(first, total=3), last],
                          [survey, dict(first, next=0)]):
            with patch.object(game, "request", side_effect=responses), self.assertRaises(ValueError):
                inspector.sample(None)

    def test_report_is_safe_and_matrix_keeps_unknowns(self):
        text = inspector.html({"test": "</script><script>unsafe"})
        self.assertNotIn("</script><script>unsafe", text)
        page = inspector.html(self.data)
        payload = page.split('id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(payload)["board"], self.data["board"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "matrix.csv"
            inspector.matrix(self.data, path)
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(self.names))
            self.assertIn("unknown", {r["high"] for r in rows})
            by_name = inspector.unique(rows, "Control")
            for item in self.data["migrations"]:
                self.assertIn(item["id"], by_name[item["control"]]["Migration IDs"].split(", "))
            for tier, spec in self.data["recipes"].items():
                for key, value in spec["values"].items():
                    self.assertEqual(by_name[key][tier + " recipe"], value)


if __name__ == "__main__":
    unittest.main()

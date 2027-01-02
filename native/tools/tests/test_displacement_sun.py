"""Bounded source time, identity and overflow for the static height pair."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import displacement_sun as sun
if __package__:
    from .test_displacement_pair import fixture
else:
    from test_displacement_pair import fixture


def projected_fixture(folder, active):
    fixture(folder, active)
    meta = json.loads((folder / "inputs.json").read_text())
    meta["args"] += ["--bounded-draws", "--no-indirect-count"]
    (folder / "inputs.json").write_text(json.dumps(meta))
    doc = json.loads((folder / "bend.json").read_text())
    doc["command_line"][5:-2] = meta["args"][2:]
    row = doc["frames"][1]
    c = row["cluster_geometry"]
    frame = 101 if active else 523
    item = dict(slot=0, object=18 if active else 7, kind=9, group=0, role=0,
                material=3 if active else 1, base_vertex=5, source_first=15, first=15,
                source_count=36 if active else 9, count=24 if active else 9,
                leaves=2 if active else 0, bank=None, min=[0, -.01 if active else 0, 0], max=[1, 0, 1])
    special = dict(spans=[item], omitted=dict.fromkeys(sun.BINS, 0))
    source = dict(serial=c["submitted_serial"], view=0, valid=True, bound=4, commands=1,
                  planes=[[1, 0, 0, 4]]*6, spans=[deepcopy(item)] if active else [],
                  omitted=dict.fromkeys(sun.secondary.BINS, 0), projected=special)
    c["secondary_views"] = dict(frame=frame, sun=dict(frame=frame, cascade_mask=1, sources=[source],
        trimmed=[int(active), 0, 0], rejected=0, within_bounds=True))
    return doc


def sun_view(doc):
    return doc["frames"][1]["cluster_geometry"]["secondary_views"]


def put(folder, doc):
    (folder / "bend.json").write_text(json.dumps(doc))


class ProjectedSun(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.on, self.off = Path(d.name) / "on", Path(d.name) / "off"
        self.a, self.b = projected_fixture(self.on, True), projected_fixture(self.off, False)
        put(self.on, self.a)
        put(self.off, self.b)

    def test_pairs_trimmed_and_ordinary_casters_by_source_and_clock(self):
        result = sun.compare(self.on, self.off)
        self.assertEqual((result["state"], result["paired"]), ("observed", 1))
        example, = result["clips"]["bend"]["examples"]
        self.assertEqual(example["tick"], 30)
        self.assertEqual(example["active"]["span"]["count"], 24)
        self.assertEqual(example["control"]["span"]["count"], 9)

    def test_missing_omitted_or_different_views_cannot_imply_a_draw(self):
        for case in ("missing", "no_caster", "plane", "other", "delayed"):
            doc = deepcopy(self.b)
            view = sun_view(doc)
            source = view["sun"]["sources"][0]
            if case == "missing":
                source.pop("projected")
            elif case == "plane":
                source["planes"][0][3] = 5
            elif case == "delayed":
                view["sun"]["frame"] -= 1
                source["serial"] -= 1
            elif case == "other":
                source["projected"]["spans"][0]["object"] += 5
            else:
                source["projected"]["spans"].clear()
            put(self.off, doc)
            with self.subTest(case=case):
                self.assertEqual(sun.compare(self.on, self.off)["state"], "incomplete")

    def test_static_sample_can_only_omit_a_projected_draw_when_full(self):
        source = sun_view(self.a)["sun"]["sources"][0]
        source["commands"] += 1
        source["spans"][0].update(slot=1, object=45)
        put(self.on, self.a)
        with self.assertRaisesRegex(ValueError, "missing companion"):
            sun.compare(self.on, self.off)

    def test_invalid_counts_clocks_overlap_or_addresses_are_rejected(self):
        for case in ("duplicate", "serial", "wrong_count", "omitted", "stale", "overlap",
                     "clock", "material", "bounds", "vertex", "count", "shape"):
            doc = deepcopy(self.b)
            view = sun_view(doc)
            source = view["sun"]["sources"][0]
            p = source["projected"]
            item = p["spans"][0]
            if case == "duplicate":
                p["spans"].append(item.copy())
            elif case == "serial":
                source["serial"] += 1
            elif case == "wrong_count":
                source["commands"] = 0
            elif case == "omitted":
                p["omitted"]["ordinary"] = 2
            elif case == "stale":
                view["sun"]["frame"] -= 5
            elif case == "overlap":
                source["spans"] = [dict(item, kind=4)]
                source["commands"] = 2
            elif case == "clock":
                view["sun"]["frame"] += 1
            elif case == "material":
                item["material"] += 1
            elif case == "bounds":
                item["max"][0] += .01
            elif case == "vertex":
                item["base_vertex"] += 3
            elif case == "count":
                item["count"] = 6
            else:
                item["kind"] = 4
            put(self.off, doc)
            with self.subTest(case=case), self.assertRaises(ValueError):
                sun.compare(self.on, self.off)


if __name__ == "__main__":
    unittest.main()

"""Offline projected-ray receipt checks using the native paired clip fixture."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import displacement_ray as ray

if __package__:
    from .test_displacement_pair import fixture
    from .test_lumen_receipts import observation, still
else:
    from test_displacement_pair import fixture
    from test_lumen_receipts import observation, still


def write(folder, active):
    fixture(folder, active)
    flags = ["--rt-gi", "--lumen-screen-probes", "--lumen-surface-cache", "--devlogs",
             "--gi-contact", "--scene-light-capture", "--no-rt-shadows", "--no-dynamic-res",
             "--bounded-draws", "--no-indirect-count"]
    meta = json.loads((folder / "inputs.json").read_bytes())
    meta.update(lumen_clip_evidence=True)
    meta["args"].extend(flags)
    (folder / "inputs.json").write_text(json.dumps(meta))
    path = folder / "bend.json"
    doc = json.loads(path.read_bytes())
    doc["command_line"][-2:-2] = flags
    y = -.005 if active else 0
    for row in doc["frames"]:
        tick = row["sim_frame"]
        e = still(observation())
        e.update(shot_frame=tick, gi_trace=tick + 31)
        e["draw_submissions"]["shot_frame"] = tick
        sample = dict(kind=9, material=3 if active else 1, material_layer=-2 if active else -1,
                      first_index=15, base_vertex=5, tlas_slot=3, custom=4, geometry=700, primitive=2,
                      triangle_first=21, front_face=True, t=1-y, t_min=.001, t_max=5, max_axis_error_m=0,
                      origin=[.25, 1, .25], direction=[0, -1, 0], hit=[.25, y, .25],
                      barycentrics=[.25, .25], triangle=[[0, y, 0], [0, y, 1], [1, y, 0]])
        e["projected_height"] = dict(hits=3, sample=sample, reason=None)
        row["lumen_evidence"] = e
    path.write_text(json.dumps(doc))


class ProjectedRays(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.on, self.off = Path(t.name) / "on", Path(t.name) / "off"
        write(self.on, True)
        write(self.off, False)

    def edit(self, folder, change):
        path = folder / "bend.json"
        doc = json.loads(path.read_bytes())
        for i, row in enumerate(doc["frames"]):
            change(i, row["lumen_evidence"])
        path.write_text(json.dumps(doc))

    def compare(self):
        return ray.compare(self.on, self.off)

    def test_only_frame_matched_hits_on_the_covered_source_count(self):
        result = self.compare()
        self.assertEqual(result["state"], "observed")
        self.assertEqual(result["clips"]["bend"]["paired_frames"], [1, 2])
        pair = result["clips"]["bend"]["first_pair"]
        self.assertEqual(pair["active"]["sample"]["geometry"], 700)
        self.assertEqual(pair["active"]["object"], 18)
        self.assertEqual(pair["control"]["object"], 7)
        self.assertEqual(pair["active"]["tick"], 30)

    def test_control_query_only_when_no_camera_sample(self):
        def miss(i, evidence):
            if i:
                evidence["projected_height"].update(hits=0, sample=None, reason="no committed hit")
        self.edit(self.off, miss)
        result = self.compare()
        self.assertEqual(result["state"], "incomplete")
        self.assertEqual(result["paired_frames"], 0)

    def test_missing_witness_is_not_inferred_from_other_gi_counters(self):
        self.edit(self.on, lambda i, e: e.pop("projected_height"))
        result = self.compare()
        self.assertEqual(result["state"], "incomplete")
        self.assertIn("active bend lacks projected ray evidence", result["gaps"])

    def test_wrong_primitive_static_owner_or_intersection_is_invalid(self):
        for changes in [dict(primitive=3, triangle_first=24), dict(custom=1 << 23), dict(material=3),
                        dict(material_layer=-2), dict(base_vertex=7), dict(t=1.01), dict(t=True),
                        dict(geometry=False), dict(barycentrics=[.7, .7]), dict(origin=[.2, 1, .25]),
                        dict(triangle=[[0, 0, 0]]*3), dict(triangle=[[0, 0, 0], [0, 0, 1], [1, -.01, 0]])]:
            path = self.off / "bend.json"
            saved = path.read_bytes()
            self.edit(self.off, lambda i, e: e["projected_height"]["sample"].update(changes))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.compare()
            path.write_bytes(saved)

    def test_wrong_saved_draw_or_stale_gi_trace(self):
        self.edit(self.on, lambda i, e: e.update(gi_trace=31))
        with self.assertRaisesRegex(ValueError, "GI trace"):
            self.compare()
        self.edit(self.on, lambda i, e: e.update(shot_frame=8))
        with self.assertRaisesRegex(ValueError, "wrong projected ray draw"):
            self.compare()

    def test_hit_count_and_payload_must_agree(self):
        self.edit(self.on, lambda i, e: e["projected_height"].update(hits=0))
        with self.assertRaisesRegex(ValueError, "stale projected"):
            self.compare()


if __name__ == "__main__":
    unittest.main()

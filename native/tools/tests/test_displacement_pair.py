"""Synthetic native clip receipts. Never starts a renderer."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import displacement_pair as dp

if __package__:
    from .test_graph_compare import write
else:
    from test_graph_compare import write


def fixture(folder, active):
    write(folder, "graph")
    meta = json.loads((folder / "inputs.json").read_bytes())
    meta["args"] += ["--uv0-maps", "--material-parallax", "--park-aaa-assets"]
    if not active:
        meta["args"].append("--no-nanite-displacement")
    (folder / "inputs.json").write_text(json.dumps(meta))
    record = json.loads((folder / "bend.json").read_bytes())
    record["command_line"] = ["app", "--sealed-rooms", "--measured-defaults", "--clip",
                              str(folder / "capture/clip.json"), *meta["args"][2:], "--out", str(folder)]
    for i, row in enumerate(record["frames"]):
        c = row["cluster_geometry"]
        if active:
            c["visible_samples"][0]["object"] = 18
        pages = c["nanite_pages"]
        cook = dict.fromkeys(dp.COUNTS, int(active))
        cook.update(state="adaptive_patches" if active else "disabled", projected_missing=0,
                    triangles=12 if active else 0,
                    projected_binding=dict(state="uploaded_4k", bytes=1024, material_parallax=True))
        pages["displacement"] = cook
        if active:
            pages["runtime"].update(tessellated_patches=3, tessellated_triangles=9,
                                    tessellated_visible_samples=4 + i, shortened_visible_samples=1,
                                    tessellated_samples_by_scene_row=[[18, 3, i], [29, 5, 4]])
    (folder / "bend.json").write_text(json.dumps(record))
    obj = dict(object=18 if active else 7, material=3 if active else 1, source_material=1,
               source_name="stone", source_material_sha256="b"*64, source_sha256="a"*64,
               selected_sha256=("c" if active else "a")*64, source_triangles=3, base_vertex=5,
               first_index=15, index_count=36 if active else 9, min=[0, -.01 if active else 0, 0],
               max=[1, 0, 1], bounds_cover_source=True, border_edges=6 if active else 3,
               border_matches=True, binding_matches=True, material_layer=-2 if active else -1,
               geometric_height=active, clustered=True, adaptive_candidate=active)
    scan = dict(projection="world_xz", scan_id="stone", scan_layer=2, height_sha256="d"*64,
                size_m=1.5, depth_m=.02, height_range=[0, 1], planar_y=.9, recorded_cells=1, objects=[obj])
    (folder / "result.log").write_text(dp.PREFIX + json.dumps(scan) + "\n")


class DisplacementPair(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.on, self.off = Path(temp.name) / "on", Path(temp.name) / "off"
        fixture(self.on, True)
        fixture(self.off, False)

    def compare(self):
        return dp.compare(self.on, self.off)

    def edit(self, folder, change):
        path = folder / "bend.json"
        doc = json.loads(path.read_bytes())
        change(doc)
        path.write_text(json.dumps(doc))

    def runtime(self, **updates):
        self.edit(self.on, lambda doc: doc["frames"][1]["cluster_geometry"]["nanite_pages"]["runtime"].update(updates))

    def test_source_identity_survives_reindexing_and_zero_count_rows(self):
        data = self.compare()
        self.assertEqual(data["state"], "observed")
        self.assertEqual(data["projected_pre_depth_samples"], {18: 3})
        clip = data["clips"]["bend"]
        self.assertEqual(clip["other_pre_depth_samples"], 12)
        self.assertEqual([r["frame"] for r in clip["covered"]], [1, 2])
        self.assertTrue(clip["covered"][0]["control_static_selection"])

    def test_multiple_clips_and_explicit_enable(self):
        for folder in (self.on, self.off):
            spec = folder / "capture/clip.json"
            plan, = json.loads(spec.read_bytes())
            spec.write_text(json.dumps([plan, dict(plan, name="far")]))
            meta = json.loads((folder / "inputs.json").read_bytes())
            meta["camera"]["sha256"] = hashlib.sha256(spec.read_bytes()).hexdigest()
            if folder == self.on:
                meta["args"].append("--nanite-displacement")
                self.edit(folder, lambda doc: doc["command_line"].insert(-2, "--nanite-displacement"))
            (folder / "inputs.json").write_text(json.dumps(meta))
            shutil.copytree(folder / "bend", folder / "far")
            clip = json.loads((folder / "bend.json").read_bytes())
            clip["name"] = "far"
            for frame in clip["frames"]:
                frame["file"] = frame["file"].replace("bend", "far")
                if folder == self.on:
                    frame["cluster_geometry"]["nanite_pages"]["runtime"].update(
                        tessellated_samples_by_scene_row=[[18, 3, 0], [29, 5, 4]], tessellated_visible_samples=4)
            (folder / "far.json").write_text(json.dumps(clip))
        data = self.compare()
        self.assertEqual(data["state"], "observed")
        self.assertEqual(data["clips"]["far"]["covered"], [])

    def test_wrong_hash_binding_bounds_or_topology(self):
        path = self.on / "result.log"
        original = path.read_text()
        for change in (dict(source_sha256="e"*64), dict(source_material_sha256="e"*64),
                       dict(binding_matches=False), dict(material_layer=-1), dict(border_matches=False),
                       dict(border_edges=5), dict(index_count=12), dict(min=[0, -.1, 0])):
            data = json.loads(original[len(dp.PREFIX):])
            data["objects"][0].update(change)
            path.write_text(dp.PREFIX + json.dumps(data))
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.compare()

    def test_rows_must_conserve_total_and_match_selected_material(self):
        for rows in ([[18, 2, 5]], [[18, 3, 6]], [[18, 3, 1], [18, 3, 4]], [[18, 3, True]]):
            self.runtime(tessellated_samples_by_scene_row=rows)
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.compare()

    def test_aggregate_and_unrelated_samples_are_insufficient(self):
        def replace(doc):
            for i, frame in enumerate(doc["frames"]):
                rt = frame["cluster_geometry"]["nanite_pages"]["runtime"]
                rt["tessellated_samples_by_scene_row"] = [[29, 5, 4+i]] if i else None
        self.edit(self.on, replace)
        data = self.compare()
        self.assertEqual(data["state"], "incomplete")
        self.assertIn("active no per-material patch readback", data["gaps"])
        self.assertEqual(data["projected_pre_depth_samples"], {})

    def test_nonprojected_materials_may_share_an_object(self):
        self.runtime(tessellated_samples_by_scene_row=[[18, 3, 1], [29, 5, 2], [29, 6, 2]])
        self.assertEqual(self.compare()["projected_pre_depth_samples"], {18: 3})

    def test_diced_area_must_fit_measured_cook(self):
        def change(doc):
            for frame in doc["frames"]:
                frame["cluster_geometry"]["nanite_pages"]["displacement"].update(triangles=8)
        self.edit(self.on, change)
        with self.assertRaisesRegex(ValueError, "reported cook"):
            self.compare()

    def test_stale_camera_counter(self):
        self.edit(self.off, lambda doc: doc["frames"][1]["cluster_geometry"]["nanite_pages"]
                  ["runtime"]["feedback"].update(source_serial=1))
        with self.assertRaisesRegex(ValueError, "stale"):
            self.compare()

    def test_control_must_be_off(self):
        self.edit(self.off, lambda doc: doc["frames"][1]["cluster_geometry"]["nanite_pages"]
                  ["runtime"].update(tessellated_patches=1))
        with self.assertRaisesRegex(ValueError, "control"):
            self.compare()

    def test_unmatched_camera_or_command(self):
        self.edit(self.on, lambda doc: doc["frames"][0].update(eye=[1, 1, 1]))
        with self.assertRaisesRegex(ValueError, "camera"):
            self.compare()
        self.edit(self.on, lambda doc: doc["command_line"].insert(-2, "--no-nanite-city"))
        with self.assertRaisesRegex(ValueError, "switch"):
            self.compare()

    def test_placeholder_missing_startup_and_runtime_fallback(self):
        def replace(doc):
            for frame in doc["frames"]:
                d = frame["cluster_geometry"]["nanite_pages"]["displacement"]
                d["projected_binding"].update(state="placeholder")
        self.edit(self.off, replace)
        (self.on / "result.log").write_text("")
        self.runtime(fallback="capacity")
        data = self.compare()
        self.assertEqual(data["state"], "incomplete")
        self.assertTrue(any("placeholder" in msg for msg in data["gaps"]))
        self.assertIn("active missing projected source records", data["gaps"])
        self.assertIn("active runtime capacity", data["gaps"])


if __name__ == "__main__":
    unittest.main()

"""Paired native clip fixtures for the camera page to ray hit join."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import model_hits as check

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_card_receipts import motion
from test_light_receipts import save


def rays(row):
    return row["lumen_evidence"]["surface_cache"]["counters"]["nanite_models"]


def clip(folder, enabled):
    motion(folder, True)
    (folder / "result.log").write_text("capture complete\n")
    info = json.loads((folder / "inputs.json").read_bytes())
    info["args"].extend(["--virtual-geometry", "--shared-geometry", "--cluster-view",
                         "--nanite-lod", "--nanite-pages", "--nanite-city" if enabled else "--no-nanite-city"])
    save(folder / "inputs.json", info)
    doc = json.loads((folder / "road.json").read_bytes())
    doc["command_line"] = info["args"]
    lo, hi = [0., 0., -4.], [1., 1., -3.]
    raw = check.feedback.CLUSTER.pack(*lo, 0, *hi, 24., 0, 3, 0, 6, 0, 0, 0, 0)
    bank = dict(first_serial=7, bank=0, source="Model", object=22)
    identity = dict(object="a"*16, original_material=17, resolved_material=99, part=2)
    asset = dict(identity, source="facade.glb", scene_id=22, revision="d"*64, first_index=999,
                 index_count=6, upload_sha256="c"*64, material_matches=True)
    source = dict(bank, tile=20, clusters_le=raw.hex(), pinned_bytes=12, page_bytes=[8],
                  sha256=hashlib.sha256(raw + struct.pack("<2I", 12, 8)).hexdigest())
    for i, row in enumerate(doc["frames"]):
        counters = row["lumen_evidence"]["surface_cache"]["counters"]
        counters["nanite_models"] = dict(hits=0, slot_plus_one=0, geometry=0)
        if not enabled:
            continue
        rays(row).update(hits=2, slot_plus_one=8 + i, geometry=1, witness=dict(
            base=20, object=22, publication=4, custom=912, tlas_slot=7+i, geometry=1,
            camera_parent_offered=True))
        serial = 73 + row["sim_frame"]
        stamp = dict(submitted_serial=serial, consumed_serial=serial)
        model = dict(bank, clusters=1, pages=1, resident_pages=1, ray_model_triangles=11)
        ray = dict(resident_models=1, resident_triangles=11, published=4, retired=3, unsupported=0,
                   pending=0, disabled=0, cancelled=0)
        common = dict(ray_models=ray, model_pages_enabled=True, camera=True, camera_fallback=None)
        roster = dict(common, active=[dict(model, tile=20, model_cook=dict(asset=asset, path="paged"))],
                      banks=16, static_clusters=0, bank_clusters=128, bank_pages=13, cluster_capacity=2048)
        coverage = dict(common, parked=False, active_model_owners=1, active_models_without_ray_export=0,
                        active=[dict(model, registered=True, owner=20, asset=identity)],
                        frame=dict(stamp, diagnostics=True))
        runtime = dict(feedback=dict(stamp, state="measured", source_serial=serial, source_shading_active=True))
        level = "fine" if i else "fallback"
        projected = check.feedback.camera(doc, row, doc["height"])(lo, hi, True) * 24.
        row["cluster_geometry"] = dict(stamp, roster=roster, shared_geometry=True, bank_sources=[source] if not i else [],
            nanite_pages=dict(coverage=coverage, runtime=runtime, nanite_lod=True, applied=True),
            visible=1, fine=int(bool(i)), fallback=int(not i), kit_fine=0, kit_visible=0,
            visible_samples=[dict(id=0, object=22, min=lo, max=hi, error_px=projected, level=level)])
    save(folder / "road.json", doc)
    return json.loads((folder / "road.json").read_bytes())


class ModelHits(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = [Path(tmp.name) / n for n in ("on", "off")]
        self.doc = clip(self.on, True)
        self.control = clip(self.off, False)

    def test_same_part_and_page_survive_changing_tlas_slot(self):
        out = check.verify(self.on, self.off)
        self.assertEqual(out["state"], "observed")
        event, = out["clips"]["road"]["examples"]
        self.assertFalse(event["before"]["resident"])
        self.assertTrue(event["after"]["resident"])
        self.assertEqual(event["asset"]["part"], 2)
        self.assertEqual(event["after"]["geometry"], 1)

    def test_camera_and_ray_contradictions(self):
        edits = [
            lambda c: c["nanite_pages"]["runtime"]["feedback"].update(source_serial=3),
            lambda c: c["roster"]["active"][0].update(first_serial=98),
            lambda c: c["roster"]["active"][0]["model_cook"]["asset"].update(resolved_material=18),
            lambda c: c["roster"]["active"][0]["model_cook"]["asset"].update(material_matches=False),
            lambda c: c["nanite_pages"]["coverage"]["active"][0].update(owner=22),
            lambda c: c["visible_samples"][0].update(object=23),
            lambda c: c["roster"]["active"][0]["model_cook"]["asset"].update(index_count=3),
            lambda c: c["nanite_pages"].update(applied=False),
            lambda c: c["visible_samples"][0].update(error_px=16),
            lambda c: c["roster"]["ray_models"].update(published=9),
            lambda c: c["bank_sources"].append({}),
        ]
        for edit in edits:
            doc = deepcopy(self.doc)
            edit(doc["frames"][1]["cluster_geometry"])
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                check.compare(doc, self.control)
        for change in (dict(publication=1), dict(publication=5), dict(tlas_slot=1),
                       dict(geometry=0), dict(base=19), dict(camera_parent_offered=False)):
            doc = deepcopy(self.doc)
            rays(doc["frames"][1])["witness"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                check.compare(doc, self.control)

    def test_missing_samples_are_incomplete_even_with_post_upload_residency(self):
        for choice in ("no_missing_page", "missing_witness", "missing_control", "table_changed"):
            doc, control = deepcopy(self.doc), deepcopy(self.control)
            row = doc["frames"][0]
            if choice == "no_missing_page":
                c = row["cluster_geometry"]
                c["visible_samples"][0]["level"] = "fine"
                c.update(fine=1, fallback=0)
            elif choice == "missing_witness":
                row["lumen_evidence"]["surface_cache"]["counters"].pop("nanite_models")
            elif choice == "missing_control":
                control["frames"][0]["lumen_evidence"]["surface_cache"]["counters"].pop("nanite_models")
            else:
                rays(row)["witness"]["custom"] += 1
            with self.subTest(choice=choice):
                self.assertFalse(check.compare(doc, control)["examples"])

    def test_reassignment_needs_a_new_current_table_and_cannot_bridge_pages(self):
        frames = self.doc["frames"]
        source = deepcopy(frames[0]["cluster_geometry"]["bank_sources"][0])
        for row in frames[1:]:
            c = row["cluster_geometry"]
            for report in (c["roster"], c["nanite_pages"]["coverage"]):
                report["active"][0]["first_serial"] = 79
        with self.assertRaisesRegex(ValueError, "missing bank source"):
            check.compare(self.doc, self.control)
        source["first_serial"] = 79
        frames[1]["cluster_geometry"]["bank_sources"] = [source]
        self.assertFalse(check.compare(self.doc, self.control)["examples"])

    def test_disabled_camera_cannot_keep_a_model_even_if_no_hit_is_counted(self):
        self.control["frames"][1]["cluster_geometry"] = self.doc["frames"][1]["cluster_geometry"]
        with self.assertRaisesRegex(ValueError, "disabled control"):
            check.compare(self.doc, self.control)

    def test_reject_foreign_controls(self):
        for change in ("camera", "revision", "ray", "log"):
            control = deepcopy(self.control)
            if change == "camera":
                control["frames"][1]["eye"][2] += 1
            elif change == "revision":
                control["build"]["checkout_commit"] = "b" * 40
            elif change == "ray":
                rays(control["frames"][1]).update(rays(self.doc["frames"][1]))
            else:
                (self.off / "result.log").write_text("Uncaptured error\n")
            save(self.off / "road.json", control)
            with self.subTest(change=change), self.assertRaises(ValueError):
                check.verify(self.on, self.off)


if __name__ == "__main__":
    unittest.main()

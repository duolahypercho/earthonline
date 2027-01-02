"""Matched native clip fixtures with small remapped D16 page interiors."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.earth_perf import virtual_depth as check
from tools.earth_perf.test_sun_casters import pair, receipt, save


TILE = 10
WIDTH = TILE*4
REQUEST = dict(kind="virtual_sun", view=0, start=6, end=12)
VP = [[int(i == j) for j in range(4)] for i in range(4)]


def schedule(root, requests):
    path = root / "capture/clip.json"
    spec, = json.loads(path.read_bytes())
    spec["secondary_layers"] = requests
    save(path, [spec])
    info = root / "inputs.json"
    meta = json.loads(info.read_bytes())
    meta["camera"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    save(info, meta)


def frame(doc):
    return doc["frames"][1]


def layer(doc):
    return frame(doc)["secondary_layers"][0]


def fixture(root, posed):
    pair(root, "culled" if posed else "full", name="cross")
    args = ["--cluster-view", "--bounded-draws", "--no-indirect-count"]
    meta = json.loads((root / "inputs.json").read_bytes())
    meta["args"].extend(args)
    save(root / "inputs.json", meta)
    schedule(root, [REQUEST])
    doc = json.loads((root / "cross.json").read_bytes())
    doc["command_line"][-2:-2] = args
    for item in doc["frames"]:
        t = item["sim_frame"]
        item["cluster_geometry"] = dict(submitted_serial=100+t, secondary_views=dict(frame=200+t))
        pages = item["virtual_shadow_maps"]
        pages.update(tile_px=TILE, atlas_bytes=2*WIDTH*WIDTH)
        table = pages["c0_table"]
        table.update(view_proj_columns=VP, forward=[0, 0, -1])
        if not posed:
            cells = table["cell_slots"]
            cells[0][0], cells[5][0] = cells[5][0], cells[0][0]
        receipt(pages, posed, over=False)
    pages = frame(doc)["virtual_shadow_maps"]
    table = pages["c0_table"]
    # The proof copy succeeds even if the ordinary delayed ring is full.
    table["feedback_recorded"] = False
    same = deepcopy(pages["caster_feedback"])
    same["serial"] = table["serial"]
    same["source_classes"]["static_redraw_mask"] = table["static_redraw_mask"]
    vsm = dict(layout="two_level", tile_px=TILE, border_px=4, table=table,
               overflow_mask=0, caster_feedback=same)
    image = dict(kind="virtual_sun", view=0, request=REQUEST, frame=206, serial=106, sim_frame=6,
                 width=WIDTH, height=WIDTH, clear_depth=1, depth_format="Depth16Unorm", reversed_z=False,
                 color_format=None, view_projection_columns=VP, vsm=vsm)
    # Deliberately different borders. Same world tile moves from slot 5 to slot 0.
    atlas = [33 if posed else 45] * WIDTH**2
    for slot in range(8):
        for dynamic in (0, 1):
            values = [65535]*4
            if slot == (0 if posed else 5):
                if dynamic:
                    values = [5, 65535, 40, 41] if posed else [65535, 600, 40, 46]
                else:
                    values = [100 if posed else 105, 200, 65535, 400]
            for i, code in enumerate(values):
                x = (slot % 4)*TILE + 4 + i%2
                y = (slot//4 + 2*dynamic)*TILE + 4 + i//2
                atlas[y*WIDTH+x] = code
    path = root / "cross/layer-0006-virtual_sun-0-depth.bin"
    data = struct.pack("<" + str(WIDTH**2) + "H", *atlas)
    path.write_bytes(data)
    image["depth"] = dict(file=path.name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    frame(doc)["secondary_layers"] = [image]
    save(root / "cross.json", doc)
    return json.loads((root / "cross.json").read_bytes())


class VirtualSun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = [Path(tmp.name) / name for name in ("on", "off")]
        self.culled = fixture(self.on, True)
        self.full = fixture(self.off, False)

    def verify(self):
        return check.verify(self.on, self.off)

    def test_remapped_slots_compare_interiors_in_both_halves(self):
        result = self.verify()
        self.assertEqual(result["state"], "observed")
        row, = result["clips"]["cross"]
        self.assertEqual(row["compared_cells"], 8)
        cell, = [c for c in row["cells"] if c["culled_slot"] == 0]
        self.assertEqual(cell["full_slot"], 5)
        static, posed = result["depth"]["static"], result["depth"]["posed"]
        self.assertEqual((static["pixels"], static["depth_changes"], static["silhouette_changes"]), (32, 1, 0))
        self.assertEqual((posed["pixels"], posed["nearer"], posed["gained"], posed["lost"]), (32, 1, 1, 1))
        self.assertEqual(cell["posed"]["max_abs_depth_delta"], 5/65535)

    def test_terrain_attribution_requires_an_exclusive_redraw_with_real_depth(self):
        # Old and new slot zero have different world cells. The full arm's
        # three covered samples in slot five have no fresh terrain command.
        result = self.verify()
        self.assertEqual(result["totals"]["culled_exclusive_terrain_pixels"], 0)
        for doc, folder in ((self.culled, self.on), (self.full, self.off)):
            src = layer(doc)["vsm"]["caster_feedback"]["source_classes"]
            src["static"]["single_range"] = dict(candidates=0, accepted=0, rejected=0)
            save(folder / "cross.json", doc)
        result = self.verify()
        row, = result["clips"]["cross"]
        on, = [c for c in row["cells"] if c["culled_slot"] == 0]
        off, = [c for c in row["cells"] if c["full_slot"] == 0]
        self.assertEqual(on["terrain_depth"]["culled"], dict(state="observed", pixels=3))
        self.assertEqual(off["terrain_depth"]["full"], dict(state="clear", pixels=0))
        self.assertEqual(result["totals"]["culled_exclusive_terrain_pixels"], 3)
        self.assertEqual(result["totals"]["full_exclusive_terrain_pixels"], 0)
        # A future source class must not silently inherit terrain ownership.
        src = layer(self.culled)["vsm"]["caster_feedback"]["source_classes"]
        src["static"]["unknown"] = dict(candidates=1, accepted=1, rejected=0)
        save(self.on / "cross.json", self.culled)
        self.assertEqual(self.verify()["totals"]["culled_exclusive_terrain_pixels"], 0)

    def test_same_submit_overflow_excludes_both_halves_without_borrowing_old_receipt(self):
        doc = self.culled
        pages = deepcopy(frame(doc)["virtual_shadow_maps"])
        receipt(pages, True, over=True)
        same = pages["caster_feedback"]
        same["serial"] = pages["c0_table"]["serial"]
        same["source_classes"]["static_redraw_mask"] = 255
        layer(doc)["vsm"].update(overflow_mask=1, caster_feedback=same)
        save(self.on / "cross.json", doc)
        result = self.verify()
        self.assertEqual(result["state"], "partial")
        self.assertEqual(result["totals"]["culled_overflows"], 1)
        self.assertEqual(result["totals"]["compared_cells"], 7)
        for counters in result["depth"].values():
            self.assertEqual((counters["pixels"], counters["both_clear"]), (28, 28))

    def test_missing_and_extra_cells_remain_distinct(self):
        doc = self.full
        table = frame(doc)["virtual_shadow_maps"]["c0_table"]
        table["cell_slots"][2][0] = 3
        meta = layer(doc)["vsm"]
        meta["table"] = deepcopy(table)
        meta["caster_feedback"]["source_classes"]["slot_cells"][2] = 3
        save(self.off / "cross.json", doc)
        row, = self.verify()["clips"]["cross"]
        self.assertEqual(row["compared_cells"], 7)
        self.assertEqual(len(row["missing_cells"]), 1)
        self.assertEqual(len(row["extra_cells"]), 1)
        self.assertNotEqual(row["missing_cells"], row["extra_cells"])

    def test_projection_difference_is_not_a_depth_comparison(self):
        doc = self.full
        image = layer(doc)
        image["view_projection_columns"][0][0] = 2
        image["vsm"]["table"]["view_proj_columns"][0][0] = 2
        frame(doc)["virtual_shadow_maps"]["c0_table"]["view_proj_columns"][0][0] = 2
        save(self.off / "cross.json", doc)
        result = self.verify()
        self.assertEqual(result["state"], "partial")
        self.assertFalse(result["totals"]["compared_cells"])

    def test_missing_unsupported_or_late_layer(self):
        doc = deepcopy(self.culled)
        del frame(doc)["secondary_layers"]
        save(self.on / "cross.json", doc)
        with self.assertRaisesRegex(ValueError, "unaccounted"):
            self.verify()
        doc["missing_secondary_layers"] = [REQUEST]
        save(self.on / "cross.json", doc)
        self.assertEqual(self.verify()["state"], "partial")
        for root, original in ((self.on, self.culled), (self.off, self.full)):
            early = dict(REQUEST, start=0)
            schedule(root, [early])
            layer(original)["request"] = early
            save(root / "cross.json", original)
        with self.assertRaisesRegex(ValueError, "late"):
            self.verify()

    def test_unavailable_data_corruption_and_unrelated_layers_cannot_pass(self):
        for path, value in (("depth.sha256", "0"*64), ("depth.bytes", 7), ("depth.file", "../image"),
                            ("serial", 206), ("frame", 106), ("sim_frame", 7), ("view", 1),
                            ("request.kind", "sun"), ("vsm.layout", "clipmap"), ("vsm.tile_px", 11),
                            ("vsm.border_px", 3), ("vsm.table.owner", 33), ("vsm.overflow_mask", 2),
                            ("vsm.caster_feedback.owner", 33), ("vsm.caster_feedback.serial", 14),
                            ("vsm.caster_feedback.source_classes.static_redraw_mask", 3),
                            ("depth_format", "Depth32Float"), ("reversed_z", True), ("clear_depth", 0)):
            doc = deepcopy(self.culled)
            obj = layer(doc)
            keys = path.split(".")
            for k in keys[:-1]:
                obj = obj[k]
            obj[keys[-1]] = value
            save(self.on / "cross.json", doc)
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.verify()

    def test_no_culling_fallback_remains_partial(self):
        src = layer(self.culled)["vsm"]["caster_feedback"]["source_classes"]
        src.update(prop_evaluated_mask=0, agent_evaluated_mask=0, agents=None, indexed_props=None)
        save(self.on / "cross.json", self.culled)
        result = self.verify()
        self.assertEqual(result["totals"]["compared_cells"], 8)
        self.assertEqual(result["totals"]["evaluated_cells"], 0)
        self.assertEqual(result["state"], "partial")

    def test_clipmap_with_other_scheduled_views_uses_all_six_levels(self):
        for folder, doc in ((self.on, self.culled), (self.off, self.full)):
            extra = dict(kind="sun", view=0, start=6, end=12)
            schedule(folder, [REQUEST, extra])
            doc["missing_secondary_layers"] = [extra]
            meta = json.loads((folder / "inputs.json").read_bytes())
            for args in (meta["args"], doc["command_line"]):
                args[args.index("--no-sun-clipmap")] = "--sun-clipmap"
                args[args.index("--no-keep-sun-pages")] = "--keep-sun-pages"
            save(folder / "inputs.json", meta)
            for row in doc["frames"]:
                vsm = row["virtual_shadow_maps"]
                table = vsm.pop("c0_table")
                vsm.update(layout="clipmap", clipmap_table=table)
                table.update(span_m=check.sun.SPANS["clipmap"], origin=[[-4,-4]]*6)
                table["cell_slots"][7][0] = 5*64 + 12
                receipt(vsm, folder == self.on, over=False)
            vsm = frame(doc)["virtual_shadow_maps"]
            image = layer(doc)["vsm"]
            image.update(layout="clipmap", table=vsm["clipmap_table"])
            source = image["caster_feedback"]["source_classes"]
            source.update(origin=image["table"]["origin"], span_m=image["table"]["span_m"])
            source["slot_cells"][7] = 5*64 + 12
            save(folder / "cross.json", doc)
        report = self.verify()
        self.assertEqual(report["state"], "observed")
        self.assertIn((5, 0, -3), [c["world_cell"] for c in report["clips"]["cross"][0]["cells"]])

    def test_different_source_epochs_and_discontinuous_clocks_are_not_compared(self):
        doc = deepcopy(self.full)
        image = layer(doc)
        image["vsm"]["table"]["source_epoch"] += 1
        frame(doc)["virtual_shadow_maps"]["c0_table"]["source_epoch"] += 1
        save(self.off / "cross.json", doc)
        self.assertIn("epochs", self.verify()["clips"]["cross"][0]["gap"])
        image["serial"] += 1
        frame(doc)["cluster_geometry"]["submitted_serial"] += 1
        save(self.off / "cross.json", doc)
        with self.assertRaisesRegex(ValueError, "discontinuous"):
            self.verify()

    def test_requires_bounded_match_and_frozen_release(self):
        for flag in ("--no-indirect-count", "--bounded-draws", "--cluster-view"):
            path = self.on / "inputs.json"
            original = path.read_bytes()
            meta = json.loads(original)
            meta["args"].remove(flag)
            save(path, meta)
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "bounded"):
                self.verify()
            path.write_bytes(original)
        self.full["build"]["exe_sha256"] = "c"*64
        save(self.off / "cross.json", self.full)
        with self.assertRaisesRegex(ValueError, "executable"):
            self.verify()


if __name__ == "__main__":
    unittest.main()

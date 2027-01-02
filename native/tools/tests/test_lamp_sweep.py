"""Drive both sides of the private lamp sweep through the existing editor test wire."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __package__:
    from . import test_lamp_series as wire
else:
    import test_lamp_series as wire
from earth_perf import lamp_series as series, lamp_sweep as sweep, light_receipts, proof


def plan():
    return dict(wire.plan(), relative_height=True, sweep=dict(step=2, spacing_m=.1))


class Editor(wire.Editor):
    def __init__(self, enabled, limit):
        super().__init__(history=True)
        self.enabled, self.limit = enabled, limit
        del self.values["light.existing"]
        self.first_counters = True
        self.interrupt = False

    def request(self, live, actor, op, args, timeout):
        if op == "earth_features":
            state = super().request(live, actor, "earth_status", args, timeout)
            return {**state, "light.<id>": {"limit": self.limit}, "change_limit": 128}
        reply = super().request(live, actor, op, args, timeout)
        lamps = [v for k, v in self.values.items() if k.startswith("light.light_1_s")]
        if not lamps or op != "earth_frame":
            return reply
        if self.interrupt and len(lamps) == 8:
            raise ValueError("Disconnected after applying eight lamps")
        rendering, samples = wire.lighting(self.frame+100, self.history, lamps[0])
        rendering["lamp_series"] = reply["rendering"]["lamp_series"]
        rendering["lamp_series"]["samples"] = samples
        reply["rendering"] = rendering
        # The fixture probes a single point even with 64 placed lamps.
        samples["di_clip"]["taps"][0]["raw"][0] = 1 + self.frame % 3
        self.stage(reply, samples, len(self.events))
        if len(lamps) == 1:
            stage = samples["lamp_receivers"]
            stage.update(point_range=lamps[0]["position"]+[lamps[0]["range"]], source_slot=4)
            person_stage = stage["receivers"]["people"]
            if lamps[0]["position"][0] == 1:
                person_stage.update(state="positive", positive=1, admitted=1, peak_rgb=.25)
            else:
                person_stage.update(state="blocked", blocked=1)
        vsm = dict(active=False, allocated=False, fallback_reason="disabled")
        if self.enabled:
            table = dict(serial=self.frame, owner=7, eye=reply["camera"]["eye_m"],
                         cell_slots=[[0, 0]], origin=[[0, 0], [0, 0]], axes=[[1, 0, 0], [0, 0, 1]],
                         span_m=[6, 12], view_proj_columns=[[1, 0, 0, 0]]*4, source_epoch=1,
                         static_redraw_mask=1)
            vsm = dict(active=True, allocated=True, fallback_reason=None, capacity=8, c0_table=table,
                       requested=1, mapped=1, layout="two_level", static_redraws=1,
                       posed_redraws=1, static_reuse=0)
        rendering["virtual_shadow_maps"] = vsm
        return reply


class Sweep(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.on, self.off = Path(folder.name) / "on", Path(folder.name) / "off"

    def capture(self, folder, enabled, limit=64, interrupt=False):
        grid = folder / "capture/light-grid.json"
        grid.parent.mkdir(parents=True)
        grid.write_text(json.dumps(proof.CLIP_LIGHT_GRID))
        args = ("--play --devlogs --scene-light-capture --light-samples --restir-di --restir-ordered-proposals "
                "--restir-final-visibility --restir-split-direct --lamp-pick-fresh --no-smooth-time "
                "--lamp-shadow-history").split()
        args.append("--virtual-shadow-maps" if enabled else "--no-virtual-shadow-maps")
        meta = dict(editor_check=True, commits={"app": "e"*40}, args=args, lamp_series=plan(),
                    clip_light_grid=dict(path="capture/light-grid.json", sha256=light_receipts.digest(grid.read_bytes())))
        (folder / "inputs.json").write_text(json.dumps(meta))
        editor = Editor(enabled, limit)
        editor.interrupt = interrupt
        before = copy.deepcopy(editor.values)
        try:
            with patch.object(series.game, "request", editor.request):
                series.inspect(folder / "live", folder)
        finally:
            self.assertEqual(editor.values, before)
        return json.loads((folder / "lamp-sweep.json").read_text())

    def test_plan_checks_indices_offset_precision_spacing_and_floor(self):
        p = plan()
        series.validate(p)
        translated = dict(sweep.layouts(series.resolve_height(p, 2)))['translated']
        self.assertEqual(next(iter(translated.values()))["position"], [2, 6, 3])
        p["sweep"] = dict(offset_m=[0, -1, 4])
        translated = dict(sweep.layouts(series.resolve_height(p, 2)))['translated']
        self.assertEqual(next(iter(translated.values()))["position"], [1, 5, 7])
        for option in ([], {}, dict(step=1), dict(step=3), dict(step=True), dict(step=2, spacing_m=0),
                       dict(step=2, offset_m=[1, 0, 0]), dict(offset_m=[1e-10, 0, 0]), dict(offset_m=[1, 2])):
            with self.subTest(option=option), self.assertRaises(ValueError):
                series.validate(dict(p, sweep=option))

    def test_layouts_reject_reassigned_positions_at_gpu_precision(self):
        # The original one-metre move assigned old addresses to different IDs.
        for option in (dict(step=2), dict(offset_m=[1, 0, 0]),
                       dict(offset_m=[1.00000001, 0, 0])):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "overlap"):
                series.validate(dict(plan(), sweep=option))

    def test_portal_move_keeps_all_64_positions_disjoint(self):
        p = plan()
        p["sweep"] = dict(step=2)
        p["lamp"]["position"] = [1833.70833, 2.25, -961.04167]
        p["steps"][2]["lamp_position"] = [1829.67278, 2.25, -958.86222]
        series.validate(p)
        groups = dict(sweep.layouts(series.resolve_height(p, 2)))
        self.assertEqual(set(groups["origin"]), set(groups["translated"]))
        self.assertEqual(len({sweep.point(lamp["position"]) for row in groups.values()
                              for lamp in row.values()}), 128)

    def test_inactive_position_matches_signed_zero_but_not_unrelated_city_sources(self):
        active = dict(plan()["lamp"], position=[1, 4, 3])
        former = dict(active, position=[0., 4, 3])
        reserved = {sweep.address(active), sweep.address(former)}
        _, samples = wire.lighting(1, True, dict(former, position=[-0., 4, 3]))
        row = dict(light_samples=samples)
        lamps = {"light.current": active}
        with self.assertRaisesRegex(ValueError, "inactive staged position"):
            sweep.sources(lamps, row, reserved)
        words = samples["di_clip"]["sources"]["0"]["words"]
        words[13] = 4
        self.assertEqual(sweep.sources(lamps, row, reserved), ({}, set()))
        words[13] = 2
        words[7] = sweep.address(dict(former, range=6))[-1]
        self.assertEqual(sweep.sources(lamps, row, reserved), ({}, set()))

    def test_unmoved_sample_cannot_prove_a_new_layout(self):
        data = self.capture(self.on, True, 8)

        def words(stage):
            reply = data["stages"][stage]["frames"][1]
            return reply["rendering"]["lamp_series"]["samples"]["di_clip"]["sources"]["0"]["words"]

        words(3)[:3] = words(2)[:3]
        (self.on / "lamp-sweep.json").write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "inactive staged position"):
            sweep.read(self.on, True)

    def test_all_eligible_points_are_independent_of_sparse_selections(self):
        with patch.object(Editor, "request", wire.clocked(Editor.request)):
            document = self.capture(self.on, True)
            self.capture(self.off, False)
        report = sweep.verify(self.on, self.off)
        for n in sweep.COUNTS:
            name = f"{n:02}-origin"
            row = report["on"]["stages"][name]
            self.assertEqual(row["eligible_every_draw"], n)
            self.assertEqual([r["eligible"] for r in row["samples"]], [n]*4)
            self.assertEqual(row["sampled"], 1)
            if n > 1:
                self.assertIn(name + "_not_all_lamps_sampled", report["gaps"])
        samples = document["stages"][-1]["frames"][-1]["rendering"]["lamp_series"]["samples"]
        di = samples["di_clip"]
        # The sparse pick is still valid, but an unselected rank has
        # been reassigned to the same raw slot as another point.
        rows = [source for k, source in di["point_table"]["points"].items() if k not in di["sources"]]
        rows[0]["raw"] = rows[1]["raw"]
        (self.on / "lamp-sweep.json").write_text(json.dumps(document))
        with self.assertRaises(ValueError):
            sweep.verify(self.on, self.off)

    def test_paired_counts_and_temporal_samples_keep_unsampled_lights_unknown(self):
        saved = self.capture(self.on, True)
        self.capture(self.off, False)
        self.assertEqual(len(saved["stages"]), 8)
        self.assertEqual(len(saved["events"]), 9)
        self.assertEqual(saved["restore"]["values"], {})
        report = sweep.verify(self.on, self.off)
        self.assertEqual(report["single_lamp_blocked_lane"], "people")
        self.assertEqual(report["state"], "partial")
        for n in sweep.COUNTS:
            for site in ("origin", "translated"):
                key = f"{n:02}-{site}"
                stage = report["on"]["stages"][key]
                self.assertEqual((stage["placed"], stage["sampled"]), (n, 1))
                self.assertEqual(len(stage["unsampled"]), n - 1)
                self.assertEqual(len(stage["samples"]), 4)
                self.assertEqual(report["matched"][key]["matched_cells"], 1)
                self.assertAlmostEqual(stage["stability"]["raw"]["mean_temporal_variance"],
                                       2/3 * light_receipts.LW[0]**2)
                self.assertEqual(stage["stability"]["filtered"]["mean_temporal_variance"], 0)
                if n > 1:
                    self.assertEqual(stage["samples"][0]["response"]["state"], "no_staged_lamp")

    def test_room_exclusions_cannot_mix_with_a_blocked_or_visible_sample(self):
        self.capture(self.on, True, 1)
        saved = self.capture(self.off, False, 1)
        for stage in (0, 1):
            data = copy.deepcopy(saved)
            row = data["stages"][stage]["frames"][2]
            samples = row["rendering"]["lamp_series"]["samples"]
            samples["lamp_receivers"]["receivers"]["people"].update(visits=2, outside=1)
            (self.off / "lamp-sweep.json").write_text(json.dumps(data))
            with self.subTest(stage=stage):
                report = sweep.verify(self.on, self.off)
                self.assertIn("no_single_lamp_positive_and_blocked_receiver", report["gaps"])
                self.assertIsNone(report["single_lamp_blocked_lane"])

    def test_ordinary_actor_cannot_claim_skin_or_groom_from_another_draw(self):
        captures = [(folder, self.capture(folder, enabled, 1))
                    for folder, enabled in ((self.on, True), (self.off, False))]
        for lane in ("hero_skin", "strands"):
            for folder, saved in captures:
                data = copy.deepcopy(saved)
                for stage in data["stages"]:
                    for row in stage["frames"]:
                        samples = row["rendering"]["lamp_series"]["samples"]
                        lanes = samples["lamp_receivers"]["receivers"]
                        lanes[lane], lanes["people"] = lanes["people"], lanes[lane]
                        lanes[lane].update(agent_index_min=7, agent_index_max=7)
                        lanes["people"].update(visits=1, state="lamp_not_evaluated")
                (folder / "lamp-sweep.json").write_text(json.dumps(data))
            with self.subTest(lane=lane):
                report = sweep.verify(self.on, self.off)
                self.assertIn("no_single_lamp_positive_and_blocked_receiver", report["gaps"])
                self.assertIsNone(report["single_lamp_blocked_lane"])
                # Identical counters qualify once that receiver belongs to
                # the actor in every draw on both sides.
                records = [sweep.read(self.on, True)[1], sweep.read(self.off, False)[1]]
                for arm in records:
                    for frames in arm.values():
                        for row in frames:
                            row["actor"] = dict(state="live", hero_skin=True, strands=lane == "strands", agent_index=7)
                self.assertEqual(sweep.occlusion(*records), (lane, "translated"))
                one = records[1]["01-translated"][-1]["stages"]["receivers"][lane]
                one["agent_index_max"] = 11
                self.assertEqual(sweep.occlusion(*records), (None, None))
                one["agent_index_min"] = 11
                self.assertEqual(sweep.occlusion(*records), (None, None))
                del one["agent_index_min"]
                self.assertEqual(sweep.occlusion(*records), (None, None))

    def test_live_actor_cannot_claim_nearby_ordinary_receivers(self):
        records = []
        for folder, enabled in ((self.on, True), (self.off, False)):
            self.capture(folder, enabled, 1)
            records.append(sweep.read(folder, enabled)[1])
        self.assertEqual(sweep.occlusion(*records), ("people", "translated"))
        for frames in records[1].values():
            for row in frames:
                row["actor"] = dict(state="live", hero_skin=True, strands=False)
        self.assertEqual(sweep.occlusion(*records), (None, None))

    def test_zero_capacity_records_all_counts_as_unavailable(self):
        saved = self.capture(self.on, True, 0)
        self.assertEqual(saved["events"], [])
        _, _, report = sweep.read(self.on, True)
        self.assertEqual(report["unsupported_counts"], list(sweep.COUNTS))
        self.assertEqual(report["stages"], {})

    def test_stable_but_different_receiver_surface_has_no_matched_variance(self):
        self.capture(self.on, True, 1)
        data = self.capture(self.off, False, 1)
        for row in data["stages"][0]["frames"]:
            row["rendering"]["lamp_series"]["samples"]["di_clip"]["taps"][0]["surface"][3] = 3
        (self.off / "lamp-sweep.json").write_text(json.dumps(data))
        report = sweep.verify(self.on, self.off)
        self.assertIn("01-origin_no_matched_sequence", report["gaps"])
        self.assertIsNone(report["matched"]["01-origin"]["on"]["raw"])
        self.assertEqual(report["matched"]["01-translated"]["matched_cells"], 1)

    def test_low_capacity_and_fallback_cannot_imply_a_completed_sweep(self):
        data = self.capture(self.on, True, 7)
        self.capture(self.off, False, 7)
        for stage in data["stages"]:
            for row in stage["frames"]:
                row["rendering"]["virtual_shadow_maps"] = dict(active=False, allocated=True,
                                                              fallback_reason="no_current_c0")
        (self.on / "lamp-sweep.json").write_text(json.dumps(data))
        report = sweep.verify(self.on, self.off)
        self.assertIn("VSM_no_current_c0", report["gaps"])
        self.assertEqual(report["on"]["unsupported_counts"], [8, 32, 64])
        self.assertEqual(report["matched"]["01-origin"]["matched_cells"], 0)

    def test_stale_edits_receivers_images_and_page_tables_are_rejected(self):
        original = self.capture(self.on, True, 1)
        for mutate in (
            lambda row: row.update(actor="other"),
            lambda row: row.update(sha256="old"),
            lambda row: row.update(presented_revision="stale"),
            lambda row: row["rendering"]["lamp_series"]["samples"]["lamp_receivers"].update(change=1),
            lambda row: row["rendering"]["lamp_series"]["values"]["light.light_1_s00"].update(candela=6),
            lambda row: row["rendering"]["lamp_series"]["samples"]["di_clip"]["sources"]["0"]["words"].__setitem__(9, 0),
            lambda row: row["rendering"]["virtual_shadow_maps"]["c0_table"].update(serial=1),
            lambda row: row["rendering"]["virtual_shadow_maps"]["c0_table"].update(eye=[1, 0, 0]),
        ):
            data = copy.deepcopy(original)
            mutate(data["stages"][0]["frames"][1])
            (self.on / "lamp-sweep.json").write_text(json.dumps(data))
            with self.subTest(line=mutate.__code__.co_firstlineno), self.assertRaises(ValueError):
                sweep.read(self.on, True)

    def test_mixed_release_and_wrong_switch_fail(self):
        self.capture(self.on, True, 1)
        self.capture(self.off, False, 1)
        path = self.off / "inputs.json"
        meta = json.loads(path.read_text())
        meta["commits"]["app"] = "b"*40
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "matching runs"):
            sweep.verify(self.on, self.off)
        with self.assertRaises(ValueError):
            sweep.control(meta["args"] + ["--virtual-shadow-maps"])

    def test_disconnect_after_larger_patch_restores_only_staging(self):
        with self.assertRaisesRegex(ValueError, "Disconnected"):
            self.capture(self.on, True, interrupt=True)
        self.assertFalse((self.on / "lamp-sweep.json").exists())


if __name__ == "__main__":
    unittest.main()

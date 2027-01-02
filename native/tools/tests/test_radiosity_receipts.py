"""Comparisons preserve emitter response, page identity and frozen settings."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import lumen_receipts as lumen, radiosity_receipts as rr
if __package__:
    from .test_light_receipts import clip_fixture, save
    from .test_lumen_receipts import observation, still
else:
    from test_light_receipts import clip_fixture, save
    from test_lumen_receipts import observation, still


def probe():
    return dict(page=5, source={"source": {"rt_key": "Static(10)"}, "slot": 6}, face=1, primitive=8,
                material=2, normal=120, flags=3, geometry=4, depth=.5, position_m=[1., 2., 3.], direct=[1.]*3,
                indirect=[.5]*3, integrated=True, changes=0, history="retained")


def clip():
    return [dict(view=dict(camera=[0]*5, time_of_day=14), frame=i, card_probes=dict(samples=[probe()]))
            for i in range(7)]


def capture(root, enabled, *, shared=True):
    """Exercise the native receipt reader, including frozen layers and executable checks."""
    clip_fixture(root)
    meta = lumen.read(root / "inputs.json")
    path = root / "capture/settings-layer.json"
    save(path, dict(schema="eo-scoped-settings/1", at=dict(world={
        rr.MULTIVIEW: int(enabled), rr.DIRECT: int(shared)})))
    meta["args"].extend(["--devlogs", "--light-samples", "--scene-light-capture", "--lumen-radiosity",
                         "--gi-contact", "--settings-layer", "layer"])
    meta.update(layer=dict(path="capture/settings-layer.json", sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
                lumen_clip_evidence=True)
    save(root / "inputs.json", meta)
    doc = lumen.read(root / "road.json")
    doc["build"].update(commit="a"*40, exe_sha256="e"*64)
    args = meta["args"].copy()
    args[1], args[-1] = str(root / "capture/clip.json"), str(path)
    doc["command_line"] = ["app", "--measured-defaults", *args, "--out", str(root)]
    for i, row in enumerate(doc["frames"]):
        tick = row["sim_frame"]
        e = still(observation())
        e["shot_frame"] = e["draw_submissions"]["shot_frame"] = tick
        cache = e["surface_cache"]
        cache["lifecycle"]["atlas"] = 1
        cache["frames"] += tick
        e["draw_submissions"]["passes"]["surface_cache"].update(before=30+tick, after=31+tick)
        cache["capture_settings"] = dict(multiview=enabled, shared_lights=shared, fallback=None)
        cache["lifecycle"]["visibility"].update(recaptured_pages=1, reused_pages=1)
        cache["multiview"]["active"] = enabled and i == 0
        c = cache["counters"]
        if not shared:
            c["direct_lighting"].update(binned_tiles=0, unbinned_tiles=8, prepared_words=0,
                                        shared_word_reads=0, point_word_reads=3)
        m = c["multiview"]
        if not enabled or i:
            c["visibility"]["retraced_texels"] += m["raster_hits"]
            m.update(covered_texels=0, raster_hits=0, ray_fallbacks=0, confirmed_hits=0)
        m.update(retained_raster_hits=int(enabled and i == 1), retained_confirmed_hits=int(enabled and i == 2))
        sample = dict(probe(), page=0, projection=[0, 0, 0, 1, 1065353216, 1065353216, 1065353216, 6])
        miss = dict(source=sample["source"], face=0, page=1, projection=None, reason="miss")
        cache["radiosity"].update(filter=dict(effective=1., fallback=None),
            probes=dict(frame=cache["frames"], atlas=1, probe=[2, 2], samples=[sample], rejected=[miss]))
        cache["radiosity"]["counts"]["filter_changed"] = False
        layers = {key: dict(size=[1, 1], patches=[dict(pixel=[0, 0], rgba=[1., .5, .2, .9])])
                  for key in ("normal", "environment", "gi_depth", "gi_irradiance")}
        row.update(lumen_evidence=e, lumen_denoiser={}, light_samples=dict(uv=[[0, 0]], layers=layers, frame=81+tick),
                   lumen=dict(final_gather=dict(owner="lumen-restir-gather", restir=dict(active=True),
                              lite=dict(active=False)), probe_sampling={}, history=None))
    save(root / "road.json", doc)
    return doc


class MultiviewPair(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = (Path(tmp.name) / name for name in ("on", "off"))
        self.doc = capture(self.on, True)
        self.control = capture(self.off, False)

    def run_gate(self, *args, expected=1):
        with redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(lumen.main([*map(str, args), "--require", "P-L07"]), expected)
        return json.loads(stream.getvalue())

    def test_requires_opposite_control_and_reports_cold_warm_and_confirmation_only(self):
        self.run_gate(self.on)
        a = self.run_gate(self.on, "--against", self.off, expected=0)
        b = self.run_gate(self.off, "--against", self.on, expected=0)
        self.assertEqual(a["multiview_pair"], b["multiview_pair"])
        self.assertEqual(a["multiview_pair"]["raster_frames"], 2)
        self.assertEqual(a["multiview_pair"]["confirmation_only_frames"], 1)
        self.assertEqual(a["comparison"][0]["card_capture"]["frames"][0]["multiview"]["paired_static"], 1)
        with self.assertRaisesRegex(ValueError, "explicit lighting switch"):
            lumen.verify(self.on, self.on)

    def test_confirmed_only_never_passes(self):
        for row in self.doc["frames"]:
            c = row["lumen_evidence"]["surface_cache"]["counters"]
            m = c["multiview"]
            c["visibility"]["retraced_texels"] += m["raster_hits"]
            m.update(confirmed_hits=m["confirmed_hits"] + m["raster_hits"], raster_hits=0,
                     retained_confirmed_hits=m["retained_confirmed_hits"] + m["retained_raster_hits"],
                     retained_raster_hits=0)
        save(self.on / "road.json", self.doc)
        summary = self.run_gate(self.on, "--against", self.off)["multiview_pair"]
        self.assertEqual((summary["raster_frames"], summary["confirmation_only_frames"]), (0, 3))

    def test_an_unmatched_frame_cannot_hide_behind_other_frames(self):
        def check(gap, edit):
            doc = deepcopy(self.control)
            cache = doc["frames"][1]["lumen_evidence"]["surface_cache"]
            probes = cache["radiosity"]["probes"]
            edit(cache, probes, probes["samples"][0])
            save(self.off / "road.json", doc)
            report = self.run_gate(self.on, "--against", self.off)
            self.assertEqual(report["multiview_pair"]["incomplete_frames"], 1)
            self.assertIn(gap, report["comparison"][0]["card_capture"]["frames"][1]["multiview"]["gaps"])

        def change_coverage(c, p, t):
            c["counters"].update(valid_texels=17, invalid_texels=479)
            c["counters"]["coverage_by_class"]["static"]["captured_texels"] = 17

        check("valid", change_coverage)
        check("missing_probes", lambda c, p, t: c["radiosity"].pop("probes"))
        check("direct_rgb", lambda c, p, t: t.update(direct=[1.7152, .7874, 1.]))
        check("surface_changed", lambda c, p, t: t.update(primitive=9))
        check("static_coverage", lambda c, p, t: t["source"]["source"].update(rt_key="Static(11)"))
        check("static_coverage", lambda c, p, t: t["projection"].__setitem__(0, 1))
        check("static_coverage", lambda c, p, t: t.update(projection=None))
        check("incomplete_or_ambiguous_probes", lambda c, p, t: p.update(samples=[]))
        check("reused_pages", lambda c, p, t: c["lifecycle"]["visibility"].update(recaptured_pages=2, reused_pages=0))
        check("moving_queries", lambda c, p, t: c["counters"]["visibility"].update(moving_queries=3))
        check("invalid", lambda c, p, t: c["counters"].update(invalid_texels=479, outside_depth=17))

    def test_stale_atlas_cannot_supply_a_current_draw(self):
        self.control["frames"][1]["lumen_evidence"]["surface_cache"]["radiosity"]["probes"]["atlas"] = 2
        save(self.off / "road.json", self.control)
        with self.assertRaisesRegex(ValueError, "Stale multiview probe atlas"):
            lumen.verify(self.on, self.off)

    def test_rejects_wrong_effective_lighting_mode_and_release(self):
        settings = self.control["frames"][0]["lumen_evidence"]["surface_cache"]["capture_settings"]
        for key, reason in (("shared_lights", "Point lookup"), ("multiview", "Wrong card capture control")):
            settings[key] = not settings[key]
            save(self.off / "road.json", self.control)
            with self.assertRaisesRegex(ValueError, reason):
                lumen.verify(self.on, self.off)
            settings[key] = not settings[key]
        self.control["build"]["exe_sha256"] = "b"*64
        save(self.off / "road.json", self.control)
        with self.assertRaisesRegex(ValueError, "executable changed"):
            lumen.verify(self.on, self.off)


class DirectPair(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = (Path(tmp.name) / name for name in ("shared", "point"))
        self.doc = capture(self.on, True)
        self.control = capture(self.off, True, shared=False)
        self.reset_lamps()

    @staticmethod
    def tap(doc, n):
        return doc["frames"][n]["lumen_evidence"]["surface_cache"]["radiosity"]["probes"]["samples"][0]

    def reset_lamps(self, edit=None):
        for folder, doc, route in ((self.on, self.doc, "shared"), (self.off, self.control, "point")):
            for i in range(len(doc["frames"])):
                tap = self.tap(doc, i)
                tap["lamp_rays"] = [dict(role="key", kind=1, vehicle=66, route=route,
                                         position_m=[5. + i, 3., 2.], clip=[3.+i, 1., 1., 2.],
                                         end_m=4.+i, selected_rgb=[.5, .3, .1], visible=i != 1)]
                if edit:
                    edit(i, tap["lamp_rays"][0])
            save(folder / "road.json", doc)

    def verify(self, *args, expected=1):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(lumen.main([*map(str, args), "--require", "P-L09"]), expected)
        return json.loads(output.getvalue())

    def test_counters_alone_do_not_certify_tile_lighting(self):
        self.assertIn("P-L09", self.verify(self.on)["observations"][0]["measured"])
        first = self.on.parent / "first"
        capture(first, False)
        self.assertNotIn("card_direct_pair", self.verify(self.on, "--against", first))
        for folder, doc in ((self.on, self.doc), (self.off, self.control)):
            for i in range(len(doc["frames"])):
                del self.tap(doc, i)["lamp_rays"]
            save(folder / "road.json", doc)
        a = self.verify(self.on, "--against", self.off)
        b = self.verify(self.off, "--against", self.on)
        summary = a["card_direct_pair"]
        self.assertEqual(summary, b["card_direct_pair"])
        self.assertEqual(summary["state"], "partial")
        self.assertEqual(summary["gap_counts"]["missing_lamp_rays"], 3)
        self.assertEqual((summary["shared_reads"], summary["point_fallback_reads"], summary["reference_reads"]),
                         (3, 6, 9))
        self.assertEqual((summary["paired_samples"], summary["different_rgb"], summary["stale_words"]), (3, 0, 0))
        self.assertIsNone(summary["moving_light_visibility"])
        self.assertIsNone(summary["offscreen_light_visibility"])
        self.assertNotIn("multiview_pair", a)

    def test_exact_shared_segments_match_the_current_point_cursor_in_either_order(self):
        a = self.verify(self.on, "--against", self.off, expected=0)["card_direct_pair"]
        b = self.verify(self.off, "--against", self.on, expected=0)["card_direct_pair"]
        self.assertEqual(a, b)
        self.assertEqual(a["state"], "measured")
        self.assertEqual(a["moving_light_visibility"]["matched_moves"], 2)
        self.assertEqual(a["offscreen_light_visibility"]["matched_rays"], 3)
        self.assertEqual(a["offscreen_light_visibility"]["visible"], 2)
        self.assertEqual(a["moving_light_visibility"]["example"]["before"]["vehicle"], 66)

    def test_motion_requires_a_known_vehicle_and_kind_on_two_ticks(self):
        for change in (lambda i, x: x.update(vehicle=27+i),
                       lambda i, x: x.update(vehicle=None),
                       lambda i, x: x.update(position_m=[5., 3., 2.]),
                       lambda i, x: x.update(kind=7 if i else 1, vehicle=27 if i==2 else 66)):
            self.reset_lamps(change)
            report = self.verify(self.on, "--against", self.off)["card_direct_pair"]
            self.assertIsNone(report["moving_light_visibility"])
            self.assertGreater(report["offscreen_light_visibility"]["visible"], 0)

    def test_in_view_or_fallback_or_untraced_never_establishes_outside_visibility(self):
        for change in (lambda i, x: x.update(clip=[1., 2., 1., 2.]),
                       lambda i, x: x.update(route="point"),
                       lambda i, x: x.update(route="sequential"),
                       lambda i, x: x.update(end_m=.005)):
            self.reset_lamps(change)
            report = self.verify(self.on, "--against", self.off)["card_direct_pair"]
            self.assertIsNone(report["offscreen_light_visibility"])
        self.reset_lamps(lambda i, x: x.update(visible=False))
        report = self.verify(self.on, "--against", self.off)["card_direct_pair"]
        self.assertEqual(report["offscreen_light_visibility"]["visible"], 0)
        self.assertEqual(report["moving_light_visibility"]["visible_at_either_end"], 0)
        self.reset_lamps(lambda i, x: x.update(clip=[0., 0., 1., -2.]))
        self.verify(self.on, "--against", self.off, expected=0)

    def test_missing_or_disagreeing_selected_arms_cannot_hide_behind_equal_direct_rgb(self):
        for key, changes in (("lamp_selection", dict(role="residual")),
                             ("lamp_visibility", dict(visible=True)),
                             ("lamp_visibility", dict(vehicle=91)),
                             ("lamp_visibility", dict(position_m=[1., 2., 3.])),
                             ("lamp_visibility", dict(selected_rgb=[1., .1, .3])),
                             ("lamp_route", dict(route="shared"))):
            doc = deepcopy(self.control)
            self.tap(doc, 1)["lamp_rays"][0].update(changes)
            save(self.off / "road.json", doc)
            report = self.verify(self.on, "--against", self.off)["card_direct_pair"]
            self.assertEqual(report["gap_counts"][key], 1)

    def test_conflicting_lenses_are_not_motion(self):
        for folder, doc in ((self.on, self.doc), (self.off, self.control)):
            for i in range(len(doc["frames"])):
                rays = self.tap(doc, i)["lamp_rays"]
                rays.append(dict(rays[0], role="fill", position_m=[4., 5., 6.]))
            save(folder / "road.json", doc)
        report = self.verify(self.on, "--against", self.off)["card_direct_pair"]
        self.assertEqual(report["gap_counts"]["conflicting_lamp_positions"], 3)

    def test_each_draw_needs_shared_work_and_the_same_number_of_grid_requests(self):
        tile = self.doc["frames"][1]["lumen_evidence"]["surface_cache"]["counters"]["direct_lighting"]
        for key, changes in (("no_shared_reads", dict(shared_word_reads=0, point_word_reads=3)),
                             ("word_requests", dict(shared_word_reads=2, point_word_reads=2))):
            tile.update(changes)
            save(self.on / "road.json", self.doc)
            report = self.verify(self.on, "--against", self.off)["card_direct_pair"]
            self.assertEqual(report["gap_counts"], {key: 1})
            self.assertEqual(report["incomplete_frames"], 1)
        tile.update(stale_words=1)
        save(self.on / "road.json", self.doc)
        with self.assertRaisesRegex(ValueError, "Stale or invalid tile words"):
            lumen.verify(self.on, self.off)

    def test_older_rows_without_coverage_and_projections_remain_incomplete(self):
        rows = [lumen.verify(root)["observations"][0] for root in (self.on, self.off)]
        for row in rows:
            del row["tasks"]["P-L07"]["counters"]["invalid"]
            del row["card_probes"]["rejected"]
        report = rr.direct_frame(*rows, enabled=True)
        self.assertEqual(report["state"], "partial")
        self.assertIn("invalid", report["gaps"])
        self.assertIn("incomplete_or_ambiguous_probes", report["gaps"])

    def test_equal_luminance_empty_probes_and_changed_receivers_are_insufficient(self):
        for gap, edit in (
            ("direct_rgb", lambda p: p["samples"][0].update(direct=[1.7152, .7874, 1.])),
            ("surface_changed", lambda p: p["samples"][0].update(material=99)),
            ("static_coverage", lambda p: p["samples"][0].update(projection=None)),
            ("incomplete_or_ambiguous_probes", lambda p: p.update(samples=[])),
            ("rejected_rays", lambda p: p["rejected"][0].update(reason="other_owner")),
        ):
            doc = deepcopy(self.control)
            edit(doc["frames"][1]["lumen_evidence"]["surface_cache"]["radiosity"]["probes"])
            save(self.off / "road.json", doc)
            with self.subTest(gap=gap):
                report = self.verify(self.on, "--against", self.off)["card_direct_pair"]
                self.assertEqual(report["gap_counts"][gap], 1)

    def test_control_cannot_reuse_a_different_release_or_card_grid(self):
        for error, edit in (
            ("executable changed", lambda d: d["build"].update(exe_sha256="b"*64)),
            ("play defaults", lambda d: d["command_line"].insert(1, "--early-tests")),
            ("native command", lambda d: d["command_line"].__setitem__(-3, "unfrozen")),
            ("Wrong card capture control", lambda d: d["frames"][1]["lumen_evidence"][
                "surface_cache"]["capture_settings"].update(shared_lights=True)),
        ):
            doc = deepcopy(self.control)
            edit(doc)
            save(self.off / "road.json", doc)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                lumen.verify(self.on, self.off)

    def test_an_unprojected_tap_cannot_hide_an_rgb_difference(self):
        for root, doc in ((self.on, self.doc), (self.off, self.control)):
            probes = doc["frames"][0]["lumen_evidence"]["surface_cache"]["radiosity"]["probes"]
            probes["rejected"].clear()
            probes["samples"].append(dict(probe(), page=1, face=0, projection=None, lamp_rays=[],
                                           direct=[1., 1., int(root == self.on)]))
            save(root / "road.json", doc)
        result = self.verify(self.on, "--against", self.off)["card_direct_pair"]
        self.assertEqual((result["paired_samples"], result["different_rgb"]), (4, 1))
        self.assertEqual(result["gap_counts"], {"direct_rgb": 1})

    def test_a_duplicated_explicit_switch_breaks_exact_pairing(self):
        meta = lumen.read(self.off / "inputs.json")
        # Adding a duplicate to both the request and the recorded command
        # leaves the effective toggle unchanged but breaks exact pairing.
        meta["args"].append("--lumen-radiosity")
        self.control["command_line"].insert(-2, "--lumen-radiosity")
        save(self.off / "inputs.json", meta)
        save(self.off / "road.json", self.control)
        with self.assertRaisesRegex(ValueError, "Different card lighting request"):
            lumen.verify(self.on, self.off)


class CardProbe(unittest.TestCase):
    def test_returned_source_and_response_are_independent_of_steady_variance(self):
        a = clip()
        for row in a[3:]:
            row["card_probes"]["samples"][0].update(direct=[2.]*3, history="capture_changed")
        b = deepcopy(a)
        for row in b[3:]:
            row["card_probes"]["samples"][0]["indirect"] = [1.]*3
        a[4]["card_probes"]["samples"][0]["indirect"] = [.6]*3
        b[5]["card_probes"]["samples"][0]["source"]["source"]["rt_key"] = "Static(1)"
        report = rr.compare(a, b)
        self.assertEqual(report["classes"]["static"]["count"], 6)
        self.assertEqual(report["classes"]["returned"]["count"], 1)
        self.assertEqual(report["light_changes"][0]["response_ticks"], 1)
        self.assertEqual(report["steady"][0]["variance"], 0.)
        a[3]["card_probes"]["samples"][0]["history"] = "retained"
        with self.assertRaisesRegex(ValueError, "Changed light"):
            rr.compare(a, b)

    def test_invalid_history_or_missing_owner_never_establishes_a_match(self):
        tap = probe()
        radio = dict(filter=dict(effective=1., fallback=None), counts=dict(filter_changed=False),
                     probes=dict(frame=3, probe=[2,2], samples=[tap]))
        row = dict(lumen_evidence=dict(surface_cache=dict(radiosity=radio, frames=3, cards=6)))
        out = dict(state="recorded", submissions=dict(radiosity="submitted"))
        rr.attach(out, row, True)
        for bad in (dict(changes=2), dict(source={"source":{"model":6}}), dict(page=6), dict(direct=[None]*3)):
            tap.clear()
            tap.update(probe())
            tap.update(bad)
            with self.assertRaises(ValueError):
                rr.attach(out, row, True)
        tap.update(probe())
        radio["filter"]["effective"] = 0.
        with self.assertRaisesRegex(ValueError, "history"):
            rr.attach(out, row, False)
        radio["probes"]["frame"] = 2
        with self.assertRaisesRegex(ValueError, "Stale"):
            rr.attach(out, row, False)

    def test_pairs_only_the_same_card_surface_and_requires_selected_control(self):
        a = clip()[0]
        a.update(state="recorded", card_settings=dict(multiview=True, fallback=None), tasks={
            "P-L07":dict(counters=dict(multiview={}, pages=10, valid=17)), "P-L09":dict(counters={})})
        rr.verify_controls(a, {"lighting/cards.multiview":True})
        with self.assertRaisesRegex(ValueError, "Wrong card"):
            rr.verify_controls(a, {"lighting/cards.multiview":False})
        b = deepcopy(a)
        b["card_probes"]["samples"][0]["direct"] = [2.]*3
        row = rr.compare_capture([a], [b])["frames"][0]
        self.assertEqual((row["state"], row["different"]), ("matched", 1))
        b["card_probes"]["samples"][0]["position_m"][0] += .01
        b["tasks"]["P-L07"]["counters"]["pages"] += 1
        row = rr.compare_capture([a], [b])["frames"][0]
        self.assertEqual((row["state"], row["paired"]), ("page_count_changed", 0))

    def test_frozen_layer_compares_only_strength(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            dest = root / "capture/settings-layer.json"
            dest.parent.mkdir()

            def normalize(value, other):
                doc = dict(schema="eo-scoped-settings/1", at=dict(world={rr.KEY:value,"other":other}))
                dest.write_text(json.dumps(doc))
                meta = dict(path="capture/settings-layer.json", sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
                flags, args = {}, ["--settings-layer", "route.json"]
                rr.layer(root, dict(layer=meta), args, flags)
                self.assertIs(flags[rr.KEY], bool(value))
                dest.write_text("{}")
                with self.assertRaisesRegex(ValueError, "Changed"):
                    rr.layer(root, dict(layer=meta), args, flags)
                return args
            self.assertEqual(normalize(1, 1), normalize(0, 1))
            self.assertNotEqual(normalize(1, 1), normalize(0, 2))

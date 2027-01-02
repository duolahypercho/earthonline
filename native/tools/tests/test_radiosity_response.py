"""Validate card measurements independently of scene scheduling or a GPU."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import radiosity_response as rr


STEP = dict(name="step", time_of_day=16, hour_end=20, hour_step_at_s=3/60)


def clips():
    def run(enabled):
        rows = []
        for i in range(9):
            tap = dict(page=1, source={"source": {"rt_key": "Tile(10)"}, "slot": 6}, face=1, primitive=8,
                       material=2, normal=120, flags=3, geometry=4, depth=.5, position_m=[1., 2., 3.],
                       direct=[1. if i < 3 else 2.]*3, indirect=[1. if i < (5 if enabled else 3) else 2.]*3,
                       integrated=True, changes=2 if i == 3 else 0,
                       history=("capture_changed" if i == 3 else "retained") if enabled else "uncached")
            rows.append(dict(frame=i, state="recorded",
                             view=dict(camera=[0]*5, lens=None, time_of_day=16 if i < 3 else 20),
                             card_probes=dict(atlas=1 if enabled else 4, samples=[tap])))
        return rows
    return run(True), run(False)


def tap(row):
    return row["card_probes"]["samples"][0]


class Response(unittest.TestCase):
    def test_rising_and_falling_response_and_steady_noise_are_distinct(self):
        for direction in (-1, 1):
            a, b = clips()
            for r in a + b:
                p = tap(r)
                p["indirect"] = [3. + direction * y for y in p["indirect"]]
            tap(a[0])["indirect"][0] += .1
            report = rr.compare(STEP, a, b)
            event, = report["light_steps"]
            self.assertEqual((event["tick"], event["on_ticks"], event["off_ticks"], event["extra_ticks"]), (3, 2, 0, 2))
            self.assertAlmostEqual(event["reference_delta"], direction)
            baseline, = report["stationary_windows"]
            self.assertEqual((baseline["start"], baseline["end"], baseline["off_variance"]), (0, 2, 0.))
            self.assertGreater(baseline["on_variance"], 0.)

    def test_isolated_spike_or_last_sample_is_not_a_response(self):
        a, b = clips()
        for r in a[3:]:
            tap(r)["indirect"] = [2. if r["frame"] in (4, 8) else 1.]*3
        event, = rr.compare(STEP, a, b)["light_steps"]
        self.assertIsNone(event["on_ticks"])
        self.assertIsNone(event["extra_ticks"])
        self.assertEqual(event["observed_through_ticks"], 5)

    def test_control_needs_observed_direct_and_separated_indirect_holds(self):
        a, b = clips()
        tap(b[-1])["indirect"] = [1.]*3
        self.assertFalse(rr.compare(STEP, a, b)["light_steps"])
        a, b = clips()
        for row in a + b:
            tap(row)["direct"] = [1.]*3
        self.assertFalse(rr.compare(STEP, a, b)["light_steps"])

    def test_unmatched_tick_camera_clock_or_retained_change_fails(self):
        for mutate in (lambda r: r.update(frame=4), lambda r: r["view"].update(camera=[1]*5),
                       lambda r: tap(r).update(history="retained")):
            a, b = clips()
            mutate(a[3])
            with self.assertRaises(ValueError):
                rr.compare(STEP, a, b)
        a, b = clips()
        for r in a[3], b[3]:
            r["view"]["time_of_day"] = 17
        with self.assertRaisesRegex(ValueError, "sun clock"):
            rr.compare(STEP, a, b)
        self.assertFalse(rr.compare({"name": "ramp"}, a, b)["light_steps"])

    def test_no_bridge_across_fallback_eviction_duplicate_or_pose_change(self):
        for mutate in (lambda r: r.update(state="no_card_capture"),
                       lambda r: r["card_probes"].update(atlas=7),
                       lambda r: r["card_probes"]["samples"].append(deepcopy(tap(r))),
                       lambda r: tap(r).update(integrated=False),
                       lambda r: tap(r).update(position_m=[5., 2., 3.]),
                       lambda r: r["view"].update(camera=[2]*5)):
            a, b = clips()
            for r in a[1], b[1]:
                mutate(r)
            report = rr.compare(STEP, a, b)
            self.assertFalse(report["light_steps"])
            self.assertFalse(report["stationary_windows"])

    def test_control_never_becomes_enabled_and_a_return_starts_a_fresh_hold(self):
        a, b = clips()
        tap(b[2])["history"] = "retained"
        with self.assertRaisesRegex(ValueError, "disabled history"):
            rr.compare(STEP, a, b)
        a, b = clips()
        a[5].update(state="gi_not_traced")
        report = rr.compare({"name": "static"}, a, b)
        self.assertEqual(report["unavailable"], 1)
        self.assertEqual([(w["start"], w["end"]) for w in report["stationary_windows"]], [(0, 2), (6, 8)])

    def test_nonstatic_slots_are_not_motion_or_visibility_evidence(self):
        a, b = clips()
        for r in a + b:
            tap(r)["source"]["source"] = dict(model=1, skinned_actor=2)
            tap(r)["position_m"][0] += r["frame"]
        a[2]["card_probes"]["samples"] = []
        report = rr.compare(STEP, a, b)
        self.assertEqual(report["nonstatic_pairs"], 8)
        self.assertFalse(report["stationary_windows"] or report["light_steps"])

    def test_frozen_clip_pair_only_allows_filter_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "capture").mkdir()

            def capture(name, data):
                dest = root / "capture" / name
                dest.write_text(json.dumps(data))
                return dict(path=f"capture/{name}", sha256=hashlib.sha256(dest.read_bytes()).hexdigest())

            def prepare(enabled, other):
                layer = {"schema": "eo-scoped-settings/1", "at": {"world": {rr.radio.KEY: int(enabled),
                         "lighting/cards.multiview": other}}}
                meta = dict(camera=capture("clip.json", [STEP]), layer=capture("settings-layer.json", layer),
                            args=["--clip", "a", "--play-look", "--virtual-shadow-maps", "--light-samples",
                                  "--scene-light-capture", "--devlogs", "--lumen-radiosity", "--settings-layer", "b"],
                            commits={"engine": "c"*40}, lumen_clip_evidence=True)
                (root / "inputs.json").write_text(json.dumps(meta))
                return rr.inputs(root, enabled)
            self.assertEqual(prepare(True, 1), prepare(False, 1))
            self.assertNotEqual(prepare(True, 1), prepare(False, 0))
            with self.assertRaisesRegex(ValueError, "explicit filter"):
                rr.inputs(root, True)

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


def reveal_clips():
    on, off = clips()
    for rows in (on, off):
        for i, row in enumerate(rows):
            row["view"]["time_of_day"] = 16
            probes = row["card_probes"]
            t = tap(row)
            t["source"]["custom"] = 84
            t.update(projection=[0, 0, 0, 1, 1065353216, 1065353216, 1065353216, 6],
                     direct=[1.]*3, changes=2 if i == 4 else 0,
                     history=("capture_changed" if i == 4 else "retained") if rows is on else "uncached",
                     indirect=[0.2 if rows is on and i == 4 else 1.]*3)
            probes.update(rejected=[], frame=20+i)
            if i in (2, 3):
                hit = {k: t[k] for k in ("page", "face", "projection", "source")}
                hit.update(reason="other_owner", hit_slot=8, hit_custom=92,
                           hit_depth=0.2 if i == 2 else 0.3, changes=2 if i == 2 else 0)
                probes.update(samples=[], rejected=[hit])
    return on, off


def blocker(row):
    return row["card_probes"]["rejected"][0]


def events(on, off):
    return rr.compare({"name": "visibility"}, on, off)["card_reveals"]


class CardReveal(unittest.TestCase):
    def test_first_clear_and_recovery_use_control_in_card_space(self):
        a, b = reveal_clips()
        event, = events(a, b)
        self.assertEqual((event["last_visible_tick"], event["blocked_ticks"], event["clear_tick"]), (1, 2, 4))
        self.assertEqual((event["on_ticks"], event["off_ticks"], event["extra_ticks"]), (1, 0, 1))
        self.assertAlmostEqual(event["first_on"], .2)
        self.assertAlmostEqual(event["first_off"], 1.)
        self.assertAlmostEqual(event["first_error"], -.8)
        self.assertLess(event["farthest_blocker"], event["target_depth"])
        self.assertEqual(event["target_slot"], 6)
        self.assertEqual(event["blockers"], [dict(tick=2, slot=8, custom=92, depth=.2),
                                             dict(tick=3, slot=8, custom=92, depth=.3)])

    def test_rejects_unproven_or_more_distant_blockers(self):
        for change in (dict(reason="backface"), dict(reason="miss"), dict(reason="unidentified"),
                       dict(reason="outside"), dict(reason="unsupported"), dict(hit_depth=.5),
                       dict(hit_depth=.7), dict(hit_depth=-.1), dict(hit_depth=None),
                       dict(hit_depth=float("nan")), dict(hit_slot=6), dict(hit_slot=None),
                       dict(projection=None), dict(changes=0)):
            with self.subTest(change=change):
                a, b = reveal_clips()
                for row in a[2], b[2]:
                    blocker(row).update(change)
                self.assertFalse(events(a, b))

    def test_no_reveal_across_camera_only_return_or_unpaired_gaps(self):
        for change in (dict(hit_custom=21), dict(hit_slot=10), dict(hit_depth=.3), dict(page=2)):
            a, b = reveal_clips()
            blocker(a[2]).update(change)
            self.assertFalse(events(a, b))
        a, b = reveal_clips()
        for row in a[2], b[2], a[3], b[3]:
            row["view"]["camera"] = [1]*5
            row["card_probes"]["rejected"] = []
        self.assertFalse(events(a, b))

    def test_invalidated_discontinuous_or_changed_target_does_not_match(self):
        for alter in (lambda r: r[2]["card_probes"].update(atlas=7),
                      lambda r: r[3]["card_probes"].update(frame=21),
                      lambda r: r[2]["view"].update(time_of_day=14),
                      lambda r: blocker(r[2])["projection"].__setitem__(0, 1065353216),
                      lambda r: tap(r[1])["source"]["source"].update(rt_key="Tile(11)"),
                      lambda r: tap(r[4]).update(primitive=2),
                      lambda r: tap(r[4]).update(integrated=False),
                      lambda r: tap(r[4]).update(changes=0),
                      lambda r: tap(r[4]).update(direct=[0.]*3),
                      lambda r: tap(r[4]).update(projection=None)):
            a, b = reveal_clips()
            alter(a)
            alter(b)
            self.assertFalse(events(a, b))
        a, b = reveal_clips()
        for history in ("retained", "ray_changed"):
            tap(a[4]).update(history=history)
            self.assertFalse(events(a, b))

    def test_ambiguous_or_corrupt_projection(self):
        a, b = reveal_clips()
        duplicate = deepcopy(blocker(a[3]))
        duplicate["page"] = 9
        a[3]["card_probes"]["rejected"].append(duplicate)
        self.assertFalse(events(a, b))
        duplicate["page"] = 1
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            events(a, b)
        for i, value in [(3, 5), (7, 8), (2, 2**32), (4, 0), (0, 2139095040)]:
            a, b = reveal_clips()
            blocker(a[2])["projection"][i] = value
            with self.assertRaisesRegex(ValueError, "projection|bounds"):
                events(a, b)

    def test_unobserved_recovery_is_not_zero_lag(self):
        a, b = reveal_clips()
        for rows in (a, b):
            for row in rows[4:]:
                tap(row)["indirect"] = [0.]*3
        event, = events(a, b)
        self.assertEqual(event["first_error"], 0.)
        self.assertIsNone(event["extra_ticks"])
        a, b = reveal_clips()
        event, = events(a[:5], b[:5])
        self.assertEqual(event["observed_through_ticks"], 0)
        self.assertIsNone(event["extra_ticks"])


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

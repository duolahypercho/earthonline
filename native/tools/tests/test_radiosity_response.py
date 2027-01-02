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


def reveal_step(edge=10):
    on, off = reveal_clips()
    for rows in (on, off):
        for i in range(len(rows), edge + 6):
            row = deepcopy(rows[-1])
            row["frame"] = i
            row["card_probes"]["frame"] = 20 + i
            rows.append(row)
        for i in range(edge, len(rows)):
            rows[i]["view"]["time_of_day"] = 20
            tap(rows[i]).update(direct=[2.]*3, changes=2 if i == edge else 0,
                                history=("capture_changed" if i == edge else "retained") if rows is on else "uncached",
                                indirect=[1. if rows is on and i < edge + 2 else 2.]*3)
    return dict(STEP, hour_step_at_s=edge/60), on, off


class ExposedResponse(unittest.TestCase):
    def test_distinct_recovery_noise_and_actual_light_change_on_one_card(self):
        spec, on, off = reveal_step()
        tap(on[8])["indirect"] = [.8]*3
        report = rr.compare(spec, on, off)
        self.assertFalse(report["light_steps"])  # the same step cannot also satisfy static
        event, = report["card_reveals"]
        self.assertEqual(event["extra_ticks"], 1)
        hold = event["held_noise"]
        self.assertEqual((hold["start"], hold["end"]), (7, 9))
        self.assertGreater(hold["on_variance"], 0)
        self.assertEqual(hold["off_variance"], 0)
        step = event["light_step"]
        self.assertEqual(step["held_noise"], hold)
        self.assertEqual((step["tick"], step["extra_ticks"]), (10, 2))
        self.assertEqual(rr.reveal_summary([event])["state"], "measured")

    def test_no_clock_step_or_early_step_does_not_turn_recovery_into_light_lag(self):
        spec, on, off = reveal_step()
        event, = events(on[:10], off[:10])
        self.assertIsNotNone(event["held_noise"])
        self.assertIsNone(event["light_step"])
        short, = rr.compare(*reveal_step(9))["card_reveals"]
        self.assertIsNone(short["held_noise"])
        self.assertEqual(rr.reveal_summary([event, short])["state"], "incomplete")

    def test_no_step_across_lost_surface_changed_projection_or_view(self):
        for edit in (lambda row: row["card_probes"].update(frame=100),
                     lambda row: row["view"].update(camera=[.5]*5),
                     lambda row: tap(row).update(primitive=99),
                     lambda row: tap(row)["projection"].__setitem__(0, 1065353216),
                     lambda row: tap(row).update(geometry=4, integrated=False)):
            spec, on, off = reveal_step()
            edit(on[11])
            edit(off[11])
            event, = rr.compare(spec, on, off)["card_reveals"]
            self.assertIsNone(event["light_step"])
            self.assertEqual(rr.reveal_summary([event])["state"], "incomplete")

    def test_uncertain_or_censored_receiver_cannot_borrow_a_different_static_response(self):
        spec, on, off = reveal_step()
        for rows in (on, off):
            base = deepcopy(tap(rows[0]))
            for i, row in enumerate(rows):
                other = deepcopy(base)
                other["source"]["slot"] = other["projection"][7] = 18
                other["source"]["source"]["rt_key"] = "Tile(22)"
                other.update(page=9, direct=[1. if i < 10 else 2.]*3, indirect=[1. if i < 10 else 2.]*3,
                             history=("capture_changed" if i == 10 else "retained") if rows is on else "uncached",
                             changes=2 if i == 10 else 0)
                row["card_probes"]["samples"].append(other)
        for row in on[10:]:
            tap(row)["indirect"] = [1.]*3
        result = rr.compare(spec, on, off)
        static, = result["light_steps"]
        self.assertEqual(static["extra_ticks"], 0)
        event, = result["card_reveals"]
        self.assertEqual(event["extra_ticks"], 1)
        self.assertIsNone(event["light_step"]["extra_ticks"])
        summary = rr.reveal_summary([event])
        self.assertEqual((summary["state"], summary["censored_steps"]), ("incomplete", 1))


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


def vehicles():
    on, off = clips()
    for side, rows in enumerate((on, off)):
        for i, row in enumerate(rows):
            sample = tap(row)
            # Reorder TLAS slots and physical card pages on each side.
            x = 1000.0 + i * 0.25
            sample.update(page=i+side, position_m=[x + .125, 2., 3.], history="uncached",
                          source=dict(slot=i*2+side, custom=i+1, source=dict(rigid_kind=2, model=5),
                                      actor=dict(kind="vehicle", id=0),
                                      rigid_transform=[1.,0.,0.,x, 0.,1.,0.,0., 0.,0.,1.,0.]))
    return on, off


class VehicleResponse(unittest.TestCase):
    def test_translating_panel_follows_actor_and_local_surface_through_reorder(self):
        result = rr.compare(STEP, *vehicles())
        self.assertFalse(result["stationary_windows"] or result["light_steps"])
        row, = result["moving"]["steady_windows"]
        self.assertEqual((row["actor"], row["travel_m"], row["residual_variance"]), (0, .5, 0.))
        change, = result["moving"]["light_steps"]
        self.assertEqual((change["on_ticks"], change["off_ticks"], change["extra_ticks"]), (2, 0, 2))
        self.assertEqual(change["observed_through_ticks"], 5)
        self.assertEqual(change["held_noise"], {k: row[k] for k in change["held_noise"]})
        a, b = vehicles()
        tap(a[4])["indirect"] = [2.] * 3
        change, = rr.compare(STEP, a, b)["moving"]["light_steps"]
        self.assertEqual(change["extra_ticks"], 1)

    def test_held_response_stops_at_a_gap_and_never_bridges_camera_or_lens_motion(self):
        for field, changed in (("camera", [1]*5), ("lens", {"focus_m": 5.})):
            a, b = vehicles()
            for rows in (a, b):
                rows[1]["view"][field] = changed
            self.assertEqual(rr.compare(STEP, a, b)["moving"], dict(steady_windows=[], light_steps=[]))
            a, b = vehicles()
            for rows in (a, b):
                rows[6]["view"][field] = changed
            event, = rr.compare(STEP, a, b)["moving"]["light_steps"]
            self.assertIsNone(event["extra_ticks"])
            self.assertEqual(event["observed_through_ticks"], 2)
        a, b = vehicles()
        for rows in (a, b):
            tap(rows[6])["direct"][0] = 0.
        event, = rr.compare(STEP, a, b)["moving"]["light_steps"]
        self.assertIsNone(event["extra_ticks"])

    def test_same_numeric_slot_or_model_does_not_establish_a_moving_surface(self):
        for alter in (lambda t: t["source"]["actor"].update(id=3),
                      lambda t: t["source"].update(actor=None),
                      lambda t: t["source"].update(rigid_transform=None),
                      lambda t: t["source"]["source"].update(model=7),
                      lambda t: t.update(primitive=9), lambda t: t.update(integrated=False),
                      lambda t: t["position_m"].__setitem__(0, 1001.),
                      lambda t: t["source"]["rigid_transform"].__setitem__(slice(0, 3), [-1., 0., 0.])):
            on, off = vehicles()
            for rows in (on, off):
                alter(tap(rows[1]))
            result = rr.compare(STEP, on, off)["moving"]
            self.assertFalse(result["light_steps"] or result["steady_windows"])

    def test_static_duplicate_or_gapped_vehicle_does_not_bridge_a_step(self):
        for missing in ("duplicate", "gap", "still", "atlas", "different"):
            a, b = vehicles()
            probes = a[1]["card_probes"]
            if missing == "duplicate":
                probes["samples"].append(deepcopy(tap(a[1])))
            if missing == "gap":
                a[1]["state"] = "unavailable"
            if missing == "still":
                for rows in (a,b):
                    tap(rows[1]).update(deepcopy(tap(rows[0])))
            if missing == "atlas":
                probes["atlas"] += 1
            if missing == "different":
                tap(a[1])["direct"][1] += .1
            self.assertFalse(rr.compare(STEP, a, b)["moving"]["light_steps"])

    def test_moving_history_or_degenerate_transform_is_invalid(self):
        for change in (lambda t: t.update(history="retained"),
                       lambda t: t["source"]["rigid_transform"].__setitem__(0, 0)):
            a, b = vehicles()
            change(tap(a[1]))
            with self.assertRaises(ValueError):
                rr.compare(STEP, a, b)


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
            self.assertEqual(event["held_noise"], {k: baseline[k] for k in event["held_noise"]})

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

# SPDX-License-Identifier: Apache-2.0
"""Headless checks for stride review. Run with python -B studio_stride_checks.py."""
from copy import deepcopy
import unittest

import studio_stride


def sample(i, role="resident", floor=False, level=None):
    """A straight walk with four touchdowns and a longer second double contact."""
    tick = i+30
    hero = role == "player"
    pace = 1.3
    z = tick*pace/60
    take = dict(grade=0, step=0, hips=[0, 0], knees=[0, 0], elbows=[0, 0],
                biomechanics=True, clip=None)
    shot = dict(name=str(i), take=take, speed=pace, tick=tick)
    person = dict(name="subject", performance=dict(citizen_key=17, start_tick=11, stride_phase=0.))
    spec = dict(studio=True, subjects=[person], shots=[shot], studio_floor=floor, studio_activities=False,
                people_motions=True, hero_locomotion=hero, live_motion=not hero)
    performance = dict(citizen_key="17", start_tick=11, sample_tick=71+tick, initial_stride_phase=0.)
    motion = dict(controller="hero_locomotion" if hero else "player_body_loco",
                  performance=performance, walk_transfer=role, pose_rows_sha256="d"*64,
                  gait=dict(level_walk=True, movement="walk"))
    if hero:
        motion.update(regime="Walk", matched=dict(clip="walk", sha256="a"*64))
    else:
        motion["second"] = dict(slot=0, loop="Neutral", sha256="a"*64)
    if role == "everyday":
        take.update(clip=[0, 12], fit_registered=True)
        motion["second"]["loop"] = "HoldWalkEveryday"
        del motion["gait"]
    if level:
        take["level"] = level
        motion["level"] = dict(route=level, pace_m_s=pace, speed_m_s=pace, segment="walk",
                               position_m=[0., 0., z], heading_rad=0.)
    loaded = [int(4 <= i < 40 or 64 <= i < 100), int(i < 10 or 34 <= i < 72 or i >= 94)]
    sole = dict(mesh="lod1", vertex_set_sha256="a"*64, touching=[[0]*n for n in loaded])
    origin = [0., 0., 0. if floor else z]
    joints = [dict(xyz=[0., .1, z if floor else 0.]) for _ in range(55)]
    data = dict(name=shot["name"], subject=person["name"], model=3, scale=1., tick=tick, motion=motion,
                instance_xyzw=[0., 0., 0., 1.], track_origin_m=origin, studio_floor=floor,
                speed_m_s=pace, heading_deg=0., live_motion=not hero, replayed_palette=False,
                fit="b"*64, manifest="c"*64, joints=joints, sole=sole)
    frame = dict(tick=tick, heading_rad=0., shoe_mesh="lod1", pose_hash="d"*64, camera_status="verified",
                 walk_transfer=role, limits={"pass": True}, body=dict(spine_lean=2. if 4 <= i < 64 else 5.),
                 walking=dict(loaded=loaded, complete=True, issues=[]),
                 interval=dict(contact_status="native" if i else "start", issues=[]))
    return data, frame, shot, spec


def sequence(**args):
    samples, frames = [], []
    for i in range(100):
        row = sample(i, **args)
        frames.append(row[1])
        samples.append(studio_stride.probe(*row))
    return frames, samples


class PackedUpperClock(unittest.TestCase):
    def setUp(self):
        import studio_catalogue as catalogue
        self.verify = catalogue.upper_phase_matches
        gait = [dict(name=f"g{i}", family="Gait", clip=[0, i], seconds=2., cycle_frames=8,
                     base_rate=.45) for i in range(2)]
        acts = [dict(name=f"a{i}", family="Action", clip=[1, i], seconds=2., cycle_frames=n,
                     transition=i == 2) for i, n in enumerate((10, 14, 5))]
        extra = dict(name="extra", family="Action", clip=[1, 0], seconds=1.,
                     cycle_frames=3, transition=False)
        self.motions = catalogue.combine(gait + acts, gait + [extra] +
                                         [dict(row, clip=[1, i+1]) for i, row in enumerate(acts)])

    @staticmethod
    def sample(pair, name, phase, frame):
        layer = dict(clip=pair, start_tick=30, end_tick=300, offset=.25, rate=1.5)
        src = dict(slot=pair[0], loop=name, frame=frame, phase=phase)
        return layer, dict(layer, source=src, phase=phase)

    def test_nonzero_start_relative_rate_wrap_and_one_shot_hold(self):
        # At tick 130 the upper clock has completed 1.5 turns. Slot 1
        # contains 32 samples on standard and 36 on the expanded palette.
        for expanded, sample in (
                (False, self.sample([0, 1], "g1", .7222222089767456, 13.)),
                (False, self.sample([1, 1], "a1", .5625, 18.)),
                (True, self.sample([1, 2], "a1", .6111111044883728, 22.)),
                (False, self.sample([1, 2], "a2", .9686874747276306, 30.99799919128418))):
            self.assertTrue(self.verify(self.motions, expanded, 130, *sample))
        sample = self.sample([1, 1], "a1", .3437812626361847, 11.00100040435791)
        self.assertTrue(self.verify(self.motions, False, 90, *sample))
        self.assertFalse(self.verify(self.motions, False, 91, *sample))

    def test_missing_or_tampered_sample_cannot_certify_a_phase(self):
        layer, actual = self.sample([1, 1], "a1", .5625, 18.)
        for key in ("phase", "source", "rate", "offset", "clip", "start_tick", "end_tick"):
            bad = dict(actual)
            bad.pop(key)
            self.assertFalse(self.verify(self.motions, False, 130, layer, bad))
        for key, value in (("slot", True), ("loop", "a0"), ("phase", .5625000596046448),
                           ("frame", 18.000001), ("seconds", 1.5)):
            bad = deepcopy(actual)
            bad["source"][key] = value
            self.assertFalse(self.verify(self.motions, False, 130, layer, bad))
            bad["source"].pop(key)
            if key != "seconds":
                self.assertFalse(self.verify(self.motions, False, 130, layer, bad))
        changed = dict(actual, phase=.5625000596046448)
        self.assertFalse(self.verify(self.motions, False, 130, layer, changed))
        changed.update(source=dict(actual["source"], phase=changed["phase"], frame=18.000001907348633))
        self.assertFalse(self.verify(self.motions, False, 130, layer, changed))
        for key in ("transition", "cycle_frames", "seconds"):
            motions = deepcopy(self.motions)
            next(m for m in motions if m.get("name") == "a1").pop(key)
            self.assertFalse(self.verify(motions, False, 130, layer, actual))


class Strides(unittest.TestCase):
    def test_complete_contact_window_on_both_stages(self):
        for kind in ({}, {"level": "steady"}, {"role": "player"}, {"role": "everyday"}):
            for floor in (False, True):
                with self.subTest(floor=floor, **kind):
                    frames, samples = sequence(floor=floor, **kind)
                    studio_stride.attach(frames, samples)
                    result = frames[0]["observed_walk"]
                    self.assertEqual(result["contacts"], [[34, "L"], [64, "R"], [94, "L"]])
                    self.assertEqual(result["both_pct"], 20.)
                    self.assertEqual(result["lean_deg"], 2.)
                    self.assertEqual(result["cadence_spm"], 120.)
                    self.assertAlmostEqual(result["stride_m"], 1.3)

    def test_incomplete_or_discontinuous_evidence_clears_old_result(self):
        for case in ("partial", "skip", "missing", "changed fit", "single-tick gap"):
            with self.subTest(case=case):
                frames, samples = sequence()
                studio_stride.attach(frames, samples)
                self.assertIn("observed_walk", frames[0])
                if case == "partial":
                    frames, samples = frames[:65], samples[:65]
                elif case == "skip":
                    frames.pop(20)
                    samples.pop(20)
                elif case == "missing":
                    samples[44] = None
                elif case == "changed fit":
                    data, *rest = sample(33)
                    data["fit"] = "e"*64
                    samples[33] = studio_stride.probe(data, *rest)
                else:
                    tick, identity, angle, _, feet = samples[6]
                    samples[6] = tick, identity, angle, (False, True), feet
                studio_stride.attach(frames, samples)
                self.assertNotIn("observed_walk", frames[0])

    def test_contradictory_native_data(self):
        for key, value in (("controller", "player_body_loco"), ("matched", None),
                           ("regime", "Idle"), ("walk_transfer", "resident"), ("performance", {})):
            with self.subTest(key=key):
                data, *rest = sample(37, "player")
                data["motion"][key] = value
                self.assertIsNone(studio_stride.probe(data, *rest))
        for key, value in (("replayed_palette", True), ("speed_m_s", 1.1),
                           ("instance_xyzw", [0., 1., 0., 0.]),
                           ("live_motion", False), ("track_origin_m", [0., 0., 0.]),
                           ("studio_floor", True), ("manifest", None)):
            with self.subTest(key=key):
                data, *rest = sample(37)
                data[key] = value
                self.assertIsNone(studio_stride.probe(data, *rest))
        for key, value in (("camera_status", "missing"), ("pose_hash", "e"*64),
                           ("limits", {"pass": False}), ("walking", {"complete": False}),
                           ("interval", dict(contact_status="native", issues=["pivot drift"]))):
            with self.subTest(key=key):
                data, frame, shot, spec = sample(37)
                frame[key] = value
                self.assertIsNone(studio_stride.probe(data, frame, shot, spec))

    def test_wrong_route_or_source(self):
        self.assertIsNone(studio_stride.probe(*sample(37, level="right")))
        data, *rest = sample(37, level="steady")
        data["motion"]["level"]["position_m"][2] += .1
        self.assertIsNone(studio_stride.probe(data, *rest))
        data, *rest = sample(37, role="everyday")
        data["motion"]["second"]["loop"] = "Neutral"
        self.assertIsNone(studio_stride.probe(data, *rest))

    def test_upper_keys_use_absolute_ticks_and_both_fades(self):
        upper = dict(clip=[2, 1], weight=.8, start_tick=10, end_tick=46, rate=1.5, offset=.3,
                     fade_in=.2, fade_out=.2, weight_keys=[[10, 0], [22, 1], [46, .2]])
        for tick, weight in ((9, 0), (10, 0), (13, .01953125), (16, .2), (22, .8),
                             (28, .7), (34, .48), (40, .13), (46, 0), (47, 0)):
            actual = dict(upper, weight=weight)
            with self.subTest(tick=tick):
                self.assertTrue(studio_stride.upper_matches(tick, upper, actual))
                self.assertFalse(studio_stride.upper_matches(tick, upper, dict(actual, weight=weight+.001)))
        last = dict(upper, fade_out=0)
        self.assertTrue(studio_stride.upper_matches(46, last, dict(last, weight=.16)))

    def test_upper_key_shape_and_clock(self):
        keys = studio_stride.weight_keys
        self.assertEqual(keys([], 900, 900), [])
        full = [[i*60, i/15] for i in range(16)]
        self.assertEqual(keys(full, 0, 900), full)
        for bad in (None, False, 0, "", {}, (), [1, 2], [[0, 1]], [[0, 0, 0], [900, 0]],
                    [[0, 0], (900, 1)], [[False, 0], [900, 1]], [[0., 0], [900, 1]],
                    [[0, True], [900, 1]], [[0, "1"], [900, 0]], [[0, 0], [900, -.01]],
                    [[0, float("nan")], [900, 1]], [[0, 1.01], [900, 0]], [[0, 0], [900, float("inf")]],
                    [[0, 1], [0, 1], [900, 1]], [[0, 0], [7, 0], [6, 0], [900, 0]],
                    [[1, 1], [900, 0]], [[0, 0], [899, 1]], [[0, 1], [901, 0]],
                    full[:-1] + [[898, 1], [900, 1]]):
            with self.subTest(keys=bad), self.assertRaises(ValueError):
                keys(bad, 0, 900)

    def test_upper_key_proof_includes_unsampled_keys(self):
        base = dict(clip=[2, 1], weight=.7, start_tick=0, end_tick=90,
                    rate=1., offset=0., fade_in=.1, fade_out=.1)
        keys = [[0, 1], [41, .42], [90, 1]]
        upper = dict(base, weight_keys=keys)
        zero = dict(base, weight=0)
        check = studio_stride.upper_matches
        self.assertTrue(check(0, base, zero))
        self.assertFalse(check(0, upper, zero))
        self.assertFalse(check(0, base, dict(zero, weight_keys=[])))
        self.assertFalse(check(0, base, dict(zero, weight_keys=keys)))
        native = [[0, 1], [41, .41999998688697815], [90, 1]]
        self.assertTrue(check(41, upper, dict(base, weight_keys=native, weight=.2939999997615814)))
        for bad in (None, [], [[0, 1], [90, 1]], [[0, 1], [40, .42], [90, 1]],
                    [[0, 1], [41, .4200000001], [90, 1]], [[0, 1], [41., .42], [90, 1]],
                    [[0, True], [41, .42], [90, 1]]):
            self.assertFalse(check(0, upper, dict(zero, weight_keys=bad)))
        unweighted = upper.copy()
        unweighted.pop("weight")
        self.assertFalse(check(0, unweighted, unweighted))
        *_, expected = sample(37, "player")
        expected["shots"][0]["take"]["upper"] = upper
        saved = deepcopy(expected)
        saved["shots"][0]["take"]["upper"]["weight_keys"][1][0] = 41.
        with self.assertRaises(ValueError):
            studio_stride.verify_recipe(saved, expected)

    def test_upper_must_match_but_player_can_change_source(self):
        data, frame, shot, spec = sample(37, "player")
        shot["take"]["upper"] = dict(clip=[2, 0], rate=1., offset=.1, fade_in=.5,
                                     fade_out=.3, start_tick=30, end_tick=129)
        self.assertIsNone(studio_stride.probe(data, frame, shot, spec))
        data["motion"]["upper"] = deepcopy(shot["take"]["upper"])
        self.assertIsNotNone(studio_stride.probe(data, frame, shot, spec))
        data["motion"]["upper"]["offset"] = .8
        self.assertIsNone(studio_stride.probe(data, frame, shot, spec))
        frames, samples = sequence(role="player")
        data, *rest = sample(37, "player")
        data["motion"]["matched"].update(clip="other", sha256="f"*64)
        samples[37] = studio_stride.probe(data, *rest)
        studio_stride.attach(frames, samples)
        self.assertIn("observed_walk", frames[0])

    def test_legacy_clock_can_share_body_but_not_another_start(self):
        *_, saved = sample(37, "everyday")
        start = saved["shots"][0]["tick"]
        saved["shots"][0]["take"]["cycle_ticks"] = 64
        target = deepcopy(saved)
        target["shots"][0]["take"]["cycle_start"] = start
        studio_stride.verify_recipe(saved, target)
        saved["shots"][0]["take"]["cycle_start"] = start+1
        with self.assertRaises(ValueError):
            studio_stride.verify_recipe(saved, target)

    def test_recipe_includes_ordinary_walk_and_upper_layer(self):
        for level in (None, "steady"):
            *_, spec = sample(37, level=level)
            studio_stride.verify_recipe(spec, deepcopy(spec))
            for field in ("upper", "performance", "speed", "controller"):
                saved = deepcopy(spec)
                if field == "upper":
                    saved["shots"][0]["take"]["upper"] = dict(clip=[2, 1])
                elif field == "performance":
                    saved["subjects"][0]["performance"]["start_tick"] += 1
                elif field == "speed":
                    saved["shots"][0]["speed"] = 1.1
                else:
                    saved.update(hero_locomotion=True, live_motion=False)
                with self.assertRaises(ValueError):
                    studio_stride.verify_recipe(saved, spec)



class ContinuousSeams(unittest.TestCase):
    def run_take(self, player=False, tick=None, joint=12, delta=.029, duration=116):
        audit = studio_stride.SeamAudit(player)
        for i in range(duration):
            phase = ((i+5) % 60)/60.
            joints = [dict(name=f"j{j}", xyz=[0., 0., i/500.]) for j in range(55)]
            if tick == i:
                joints[joint]["xyz"][0] += delta
            row = dict(tick=i, hz=60, joints=joints, phase=phase,
                       source=dict(frame=.001+31.998*phase),
                       matched=dict(clip="one" if i < 20 else "two",
                                    mirrored=i >= 56, db_frame=i+(100 if i >= 96 else 0)))
            audit.sample(row)
        issues = []
        return audit.finish(issues), issues

    def test_clean_and_late_join_snap(self):
        for player, joins in ((False, [55, 115]), (True, [20, 56, 96])):
            with self.subTest(player=player):
                result, issues = self.run_take(player, duration=122)
                self.assertEqual(issues, [])
                self.assertTrue(result["passed"])
                self.assertEqual([x["tick"] for x in result["events"]], joins)
                self.assertEqual(result["tested"], len(joins))
                for offset, joint in ((-1, 6), (0, 12), (1, 54)):
                    t = joins[-1]+offset
                    bad, issues = self.run_take(player, t, joint, duration=122)
                    self.assertTrue(issues)
                    self.assertFalse(bad["passed"])
                    self.assertEqual(bad["peak"]["index"], joint)
                    self.assertEqual(bad["peak"]["tick"], t)
                    self.assertAlmostEqual(bad["peak"]["excess_mm"], 58.)

    def test_missing_or_invalid_seam_evidence(self):
        for length in (24, 116):
            result, issues = self.run_take(duration=length)
            self.assertTrue(issues)
            self.assertFalse(result["complete"])
            self.assertFalse(result["passed"])
        audit = studio_stride.SeamAudit(False)
        row = dict(tick=0, hz=60, phase=.99, source=dict(frame=.001+31.998*.99),
                   joints=[dict(name=str(j), xyz=[0., 0., 0.]) for j in range(55)])
        audit.sample(row)
        with self.assertRaises(ValueError):
            audit.sample(dict(row, tick=1, phase=.01, source=dict(frame=31.9)))
        with self.assertRaises(ValueError):
            audit.sample(dict(row, tick=1, phase=float("nan")))
        with self.assertRaises(ValueError):
            audit.sample(dict(row, tick=1, joints=row["joints"][:-1]))


if __name__ == "__main__":
    unittest.main()

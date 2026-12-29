# SPDX-License-Identifier: Apache-2.0
"""Offline line-walk recipe and phone tests. Run with python -m unittest test_motion_line."""

from copy import deepcopy
import json
import math
import unittest
from unittest.mock import patch

import studio_group as group
import studio_group_trace as trace


def posture(bearing="Natural", mix=1., spine_deg=0., neck_deg=0.):
    return dict(bearing=bearing, mix=mix, spine_deg=spine_deg, neck_deg=neck_deg)


def line(people):
    return group.posture_recipe("line-walk", people)


class LineWalkTest(unittest.TestCase):
    def setUp(self):
        # Non-sorted keys ensure the route and prop slots follow cast order.
        self.cast = [
            dict(name=f"actor-{i+1}", performance=dict(citizen_key=key, stride_phase=i/5., start_tick=i))
            for i, key in enumerate((31, 14, 57, 92, 26))
        ]
        actors = patch.object(group.studio, "PEOPLE", deepcopy(self.cast))
        actors.start()
        self.addCleanup(actors.stop)

    def test_matched_routes_and_shot_clock(self):
        spec = line({})
        g = spec["studio_group"]
        self.assertTrue(g["biomechanics"])
        self.assertIsNone(g.get("player_slot"))
        ticks = [s["tick"] for s in spec["shots"]]
        self.assertEqual(ticks, list(range(0, 181, 2)))
        trace.check_clock(ticks, g)
        self.assertEqual(len(g["routes"]), 5)
        for i, r in enumerate(g["routes"]):
            self.assertEqual((r["id"], r["performance"]), (self.cast[i]["name"], self.cast[i]["performance"]))
            self.assertEqual((r["heading"], r["pace"]), (0., 1.30))
            self.assertLessEqual(r["start"] + r["ramp"], 0)
            x, z = r["start_xz"]
            self.assertAlmostEqual(x, (i-2)*1.04)
            start = z + (-r["start"] - r["ramp"]/2)*r["pace"]/60
            self.assertAlmostEqual(start, 0.)
            self.assertAlmostEqual(start + ticks[-1]*r["pace"]/60, 3.90)
            for field in ("stop", "resume", "listen", "upper", "cue", "loop_ticks", "posture", "read_screen"):
                self.assertIsNone(r.get(field), field)

    def test_neutral_is_no_op_and_explicit_zero_mix_survives(self):
        baseline = line({})
        self.assertEqual(group.desk_recipe(baseline), {"take": "line-walk"})
        for mix in (0., 1.):
            self.assertEqual(line({"actor-1": {"posture": posture(mix=mix)}}), baseline)
        custom = {"actor-2": {"posture": posture("Forward", 0., -4., 8.)}}
        self.assertEqual(group.desk_recipe(line(custom))["people"], custom)
        self.assertEqual(line({}), baseline)

    def test_saved_draft_round_trip(self):
        people = {"actor-5": {"posture": posture("Upright")},
                  "actor-3": {"read_screen": [30, 60, 120, 150]},
                  "actor-1": {"posture": posture("Firm")},
                  "actor-4": {"posture": posture("Relaxed")},
                  "actor-2": {"posture": posture("Forward")}}
        original = deepcopy(people)
        spec = line(people)
        self.assertEqual(people, original)
        for r in spec["studio_group"]["routes"]:
            self.assertEqual({k: r[k] for k in ("posture", "read_screen") if k in r}, original[r["id"]])
        people["actor-3"]["read_screen"][1] = 80
        people["actor-1"]["posture"]["mix"] = .5
        draft = group.desk_recipe(json.loads(json.dumps(spec)))
        self.assertEqual(draft, {"take": "line-walk", "people": original})
        self.assertEqual(group.posture_recipe(**draft), spec)
        spec["studio_group"]["routes"][3]["pace"] += .01
        self.assertIsNone(group.desk_recipe(spec))

    def test_invalid_edits(self):
        for p in (posture("Other"), posture(mix=True), posture(mix=float("nan")),
                  posture(mix=1.01), posture(spine_deg=-4.1), posture(neck_deg=8.1)):
            with self.subTest(posture=p), self.assertRaises(group.DeskInput):
                line({"actor-1": {"posture": p}})
        for edit in ({"actor-6": {"posture": posture()}}, {"actor-1": {"upper": {}}}):
            with self.subTest(edit=edit), self.assertRaises(group.DeskInput):
                line(edit)
        for window in ([-1, 15, 16, 31], [0, 14, 16, 31], [0, 15, 15, 31], [0, 15, 16, 30],
                       [0, 15, 16, 181], [False, 15, 16, 31], [0, 15., 16, 31], [0, 15, 31]):
            with self.subTest(window=window), self.assertRaises(group.DeskInput):
                line({"actor-3": {"read_screen": window}})

    def test_independent_full_read_exposures(self):
        spec = line({"actor-5": {"read_screen": [149, 164, 165, 180]},
                     "actor-1": {"read_screen": [0, 15, 16, 31]}})
        routes = spec["studio_group"]["routes"]
        ticks = [s["tick"] for s in spec["shots"]]
        self.assertEqual(trace.require_read_exposures(routes, ticks), {"actor-1": [16], "actor-5": [164]})
        for missing in (16, 164):
            with self.subTest(tick=missing), self.assertRaises(ValueError):
                trace.require_read_exposures(routes, [t for t in ticks if t != missing])

    def test_phone_owner_and_conflicts(self):
        spec = line({"actor-3": {"read_screen": [0, 15, 165, 180]}})
        data = self.reader_samples(spec)
        trace.audit_handsets(spec, data)
        owner = data["frames"][60]["people"][2]
        for item, changes in (
            (owner["handset"], {"owner_index": 3}), (owner["handset"], {"agent_index": 6}),
            (owner, {"motion": {"scripted_prop": {}}}), (owner, {"upper": {}}),
            (owner, {"partner": "actor-4"}), (owner, {"read_mix": .9999999}),
        ):
            with self.subTest(changes=changes), patch.dict(item, changes), self.assertRaises(ValueError):
                trace.audit_handsets(spec, data)
        route = spec["studio_group"]["routes"][2]
        for field in ("cue", "upper", "listen", "observed", "loop_ticks", "stride_only"):
            with self.subTest(field=field), patch.dict(route, {field: True}), self.assertRaises(ValueError):
                trace.audit_handsets(spec, data)

    @staticmethod
    def reader_samples(spec):
        """A stationary synthetic right grip and fixed gaze isolate identity and schedule checks."""
        g = spec["studio_group"]
        xyz = [[0., 0., 0.] for _ in trace._NAMES]
        xyz[7], xyz[8] = [.032, 0., 1.], [-.032, 0., 1.]
        xyz[31], xyz[35], xyz[44] = [0., -.076, 0.], [.02, 0., 0.], [-.02, 0., 0.]
        q = [0., 0., 0., 1.]
        local = [q for _ in xyz]
        local[7] = local[8] = [0., 1., 0., 0.]
        d, a = spec["shots"][0]["distance_m"], math.radians(g["elevation"])
        y, z = g["focus"][1] + d*math.sin(a), g["focus"][2] + d*math.cos(a) - .02922
        phone = dict(owner_index=2, agent_index=5, hand="right", model=20, pos_m=[0., 0., .0249],
                     rot_xyzw=q, scale=1., wrists_m=[xyz[12], xyz[31]], screen_m=[0., 0., .02922],
                     screen_normal=[0., 0., 1.], eyes_m=[0., 0., 1.], optical_axis=[0., 0., -1.],
                     distance_m=.97078, aim_cos=1., facing_cos=1., camera_cos=z/math.hypot(y, z))
        phone["gpu_agent_sha256"] = trace._phone_digest(phone)
        frames = []
        for t in range(181):
            people = [dict(id=r["id"], key=r["performance"]["citizen_key"], model=i)
                      for i, r in enumerate(g["routes"])]
            u = min(t/15, (180-t)/15, 1.)
            people[2].update(read_screen=[0, 15, 165, 180], read_mix=u*u*(3.-2.*u), handset=phone.copy(),
                             xyz=xyz, rotation=q, local_xyzw=local, position_scale=[0., 0., 0., 1.])
            frames.append(dict(tick=t, people=people))
        return dict(hz=60, frames=frames, names=trace._NAMES, parents=trace._PARENTS, models=list(range(5)))


if __name__ == "__main__":
    unittest.main()

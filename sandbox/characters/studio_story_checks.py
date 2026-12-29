# SPDX-License-Identifier: Apache-2.0
"""Offline contract tests for timing, actual choreography and incomplete receipts."""
import copy
import unittest
import sys
from studio_cue_contract import CONTRACT, HOST, sources, verify

STRICT_HOST = None
from studio_story import KINDS, proof, selection, window


class Test(unittest.TestCase):
    def test_simulation_cue_coverage(self):
        # A new behavior must reach a selector or get a specific
        # exception with a reason. Check names rather than ordinals.
        import ast
        import re
        from pathlib import Path
        import studio_prop_story

        here = Path(__file__).resolve().parent
        checked = sources(here, STRICT_HOST)
        if STRICT_HOST is not None:
            self.assertTrue(checked, "strict host coverage requires real declarations")

        def host_variants(name, definitions):
            import re
            body = re.search(r"pub enum " + name + r"\s*\{([^}]*)\}", definitions)
            self.assertIsNotNone(body, name)
            result = re.findall(r"(?m)^\s*([A-Z]\w*)\s*=\s*\d+\s*,", body[1])
            self.assertEqual(len(result), len(set(result)))
            self.assertIn("None", result)
            return set(result)

        def variants(name):
            expected = set(CONTRACT[name])
            for definitions in checked:
                self.assertEqual(host_variants(name, definitions), expected)
            return expected

        tree = ast.parse((here / "studio.py").read_text("utf8"))
        reactions, = [ast.literal_eval(node.value) for node in tree.body
                      if isinstance(node, ast.Assign) and any(
                          isinstance(key, ast.Name) and key.id == "REACTIONS" for key in node.targets)]
        objects = set(studio_prop_story.KINDS)
        stories = set(KINDS)
        self.assertEqual(stories & objects, {"None"})
        self.assertEqual(variants("NpcActionCue"), stories | objects)
        self.assertEqual(variants("NpcReactionKind"), set(reactions))
        self.assertEqual(len(reactions), len(set(reactions)))
        self.assertEqual(len(KINDS), len(stories))
        self.assertEqual(len(studio_prop_story.KINDS), len(objects))

        # Semantic receipts and blend behavior have separate tests.
        # This check catches a silently missing picker entry.
        html = (here / "studio.html").read_text("utf8")
        for label, keys in (("reactionNames", set(reactions)), ("storyLabels", stories), ("props", objects)):
            obj = re.search(r"const " + label + r"\s*=\s*\{(.*?)\};", html, re.S)
            self.assertIsNotNone(obj, label)
            found = set(re.findall(r'(?:^|,)\s*"?([A-Z]\w*)"?\s*:', obj[1]))
            self.assertEqual(found, keys, label)

    def setUp(self):
        self.wait = dict(name="Wait", family="NPC", speed=0.)
        self.base = dict(terrain="Flat", upper=None, hips=[0, 0], knees=[0, 0], elbows=[0, 0])

    def test_base(self):
        self.assertIsNone(selection(self.base, self.wait))
        for name in KINDS:
            cue = dict(kind=name, begin=0, end=900)
            self.assertEqual(selection(dict(self.base, story=cue), self.wait), cue)
            for other in ({"name":"Walk"}, {"clip":[0, 0]}, {"family":"Player"}, {"speed":.1}):
                with self.assertRaises(ValueError):
                    selection(dict(self.base, story=cue), dict(self.wait, **other))
            for alternate in (dict(upper=0), dict(terrain="Uphill"), dict(route="steady"),
                              dict(reaction=cue), dict(partner={}), dict(hips=[1, 0]), dict(check_loop=True)):
                with self.assertRaises(ValueError):
                    selection(dict(self.base, story=cue, **alternate), self.wait)

    def test_fields(self):
        for extra in (dict(kind="CartPush"), dict(kind="CoffeeSip"), dict(kind="FilmPhone"),
                      dict(kind="Cool"), dict(begin=False), dict(begin=-1), dict(end=1),
                      dict(end=901), dict(end=7.), dict(target=2)):
            with self.assertRaises(ValueError):
                window(dict(dict(kind="ShoveRecoil", begin=1, end=5), **extra))

    def test_native_clock(self):
        for name in KINDS:
            for t in [11, 12, 48, 87, 88]:
                active = name != "None" and 12 <= t <= 87
                kind = name if active else "None"
                phase = (t - 12)/75 if active else 0.
                cue = dict(kind=name, begin=12, end=87)
                target = dict(WallLean="WallLeanRelaxed", SmokePuff="SmokePuffIdle",
                              UnhousedSit="UnhousedSitRest", BrandishThreat="BrawlGuard",
                              CrouchCover="CrouchTakeCover", PanicCower="CrouchTakeCover",
                              Dial911="Dial911Covert").get(kind, kind)
                pain = .75 if kind == "ShoveRecoil" else 0.
                fear = .88 if kind == "PanicCower" else 0.
                smoke = phase % 1. if kind == "SmokePuff" else 0.
                direction = [0., -1.] if pain else [0., 0.]
                params = None if not active else dict(phase=phase)
                if kind == "HandsUpSurrender":
                    params = dict(tremble=.65)
                if kind == "ShoveRecoil":
                    params.update(intensity=pain, dir_local_xz=direction)
                if target in ("WallLeanRelaxed", "UnhousedSitRest", "BuskerPlay", "AudienceClap",
                              "BrawlGuard", "CarDoorStruggle", "Dial911Covert"):
                    params = dict(phase=(t+71)/60.)
                p = dict(cue, requested_kind=name, kind=kind, phase=phase, variant=target,
                         parameters=params, smoke_phase=smoke, held_prop='None', action_dir_xz=direction,
                         missing_phone=name=="Dial911", shove_pain=pain, fear_terror=fear)
                source = dict(controller="player_body_loco", walk_weight=0., first=dict(slot=1),
                              scripted_story=p, performance=dict(start_tick=11, sample_tick=71+t))
                raw = dict(tick=t, live_motion=True, speed_m_s=0., heading_deg=0., motion=source)
                self.assertEqual(proof(cue, t, raw), p)
                with self.assertRaises(ValueError):
                    proof(None, t, raw)
                for k, value in (("phase", phase+.02), ("variant", "?"), ("requested_kind", "?"),
                                 ("parameters", {}), ("begin", 4), ("missing_phone", None),
                                 ("held_prop", "Phone"), ("smoke_phase", float('nan'))):
                    bad = copy.deepcopy(raw)
                    bad["motion"]["scripted_story"][k] = value
                    with self.assertRaises(ValueError):
                        proof(cue, t, bad)
                bad = copy.deepcopy(raw)
                bad["motion"]["performance"]["sample_tick"] += 1
                with self.assertRaises(ValueError):
                    proof(cue, t, bad)


    def test_complete_cue_contract(self):
        # Generate test declarations from data. A missing value must never
        # disappear through a regex which only finds numbered variants.
        def declaration(name, values):
            lines = [f"    {key} = {value}," for key, value in values.items()]
            return "\n".join(["#[repr(u8)]", f"pub enum {name} {{", "    #[default]", *lines, "}"])

        parts = [declaration(k, v) for k, v in CONTRACT.items()]
        good = "\n".join(parts)
        verify(good)
        for bad in ["", *parts, good + "\n" + parts[0],
                    good.replace("WarmGreet = 1,", ""),
                    good.replace("Dial911 = 17,", "Dial911,"),
                    good.replace("PanicCower = 20,", "PanicCower = 19,"),
                    good.replace("None = 0,", "None = 0,\n    Unexpected,"),
                    good.replace("pub enum NpcActionCue", "enum NpcActionCue")]:
            with self.assertRaises(ValueError):
                verify(bad)


if __name__ == "__main__":
    # Supply the host output.rs, or pipe its contents to --host -.
    if sys.argv[1:2] == ["--host"]:
        if len(sys.argv) != 3:
            raise SystemExit("usage: studio_story_checks.py --host OUTPUT_RS_OR_DASH")
        STRICT_HOST = sys.argv[2]
        del sys.argv[1:]
    mode = "strict host" if STRICT_HOST is not None else "portable contract and local sources"
    print(f"Cue coverage ({mode}) against {HOST}", file=sys.stderr)
    unittest.main()

"""Tests for the pair verdicts of daylight_samples.py (matched, scene-equal, unmatched).

Place beside the tool as native/tools/critic/test_daylight_pairs.py and run from native/:
    python -I tools/critic/test_daylight_pairs.py
Until the patch is applied, EO_DAYLIGHT_SAMPLES_DIR points at the folder of a patched copy.
"""

import copy
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.environ.get("EO_DAYLIGHT_SAMPLES_DIR") or str(Path(__file__).resolve().parent))
import daylight_samples as tool  # noqa: E402

PATCHES = 4
LAYER_NAMES = ("raster", "environment", "ray_radiance", "composite", "scene", "resolved", "display")


def shot(flag):
    """A still's sidecar with only the fields the pair checks read."""
    layers = {name: {"patches": [{"y": 0.25 * (i + 1)} for i in range(PATCHES)]} for name in LAYER_NAMES}
    build = {
        "exe_sha256": "82ae", "profile": "release", "commit": "8f77", "checkout_commit": "8f77",
        "checkout_changed_tracked_files": 240,
        "tables": [{"path": "eo-landmarks/data/ferry-building.json", "copy": "checkout", "sha256": "f87b", "builtin_sha256": None}],
    }
    return {
        "build": build, "input": {"name": "pose"}, "resolved": {"eye": [1.0, 2.0, 3.0]},
        "weather": "clear", "time_of_day": 13.0, "day_of_year": 172,
        "settle": {"kit_packs": [[10, 0, 54], [11, 2, 28]], "street_packs": [[5323, 3, True]], "kit_workers": 1},
        "agents": {"sync_capture": True, "sim_time_s": 12.0, "instances": 9, "vehicles": 5, "people": 4},
        "command_line": ["eo-app", "--shots", "card.json", "--sync-capture", flag, "--out", "/somewhere/" + flag],
        "sky": {"drawn_exposure": 1.0},
        "light_samples": {"uv": [[0.1 * i, 0.5] for i in range(PATCHES)], "meter": {"gain": 1.0}, "layers": layers},
    }


def both():
    return shot("--no-shadow-grain"), shot("--shadow-grain")


def scale(side, layer, patch, stops):
    side["light_samples"]["layers"][layer]["patches"][patch]["y"] *= 2.0 ** stops


def other_packs(side):
    side["settle"]["kit_packs"] = [[10, 0, 54], [12, 2, 31]]
    side["settle"]["street_packs"] = [[5323, 3, False]]


class Verdicts(unittest.TestCase):
    def test_equal_packs_are_matched(self):
        a, b = both()
        result = tool.verdict(a, b, "shadow-grain", post_only=True)
        self.assertEqual(result["verdict"], "matched")
        self.assertEqual(result["packs"], {})
        self.assertEqual(tool.describe(result), "matched")

    def test_pair_stays_strict_by_default(self):
        a, b = both()
        tool.pair(a, b, "shadow-grain")
        other_packs(b)
        with self.assertRaisesRegex(ValueError, "^mismatched kit_packs$"):
            tool.pair(a, b, "shadow-grain")
        tool.pair(a, b, "shadow-grain", packs=False)

    def test_different_packs_without_post_only_are_unmatched(self):
        a, b = both()
        other_packs(b)
        with self.assertRaisesRegex(ValueError, "^mismatched kit_packs$"):
            tool.verdict(a, b, "shadow-grain")

    def test_only_street_packs_named(self):
        a, b = both()
        b["settle"]["street_packs"] = [[5323, 3, False]]
        with self.assertRaisesRegex(ValueError, "^mismatched street_packs$"):
            tool.verdict(a, b, "shadow-grain")

    def test_different_packs_equal_scene_is_scene_equal_never_matched(self):
        a, b = both()
        other_packs(b)
        scale(b, "resolved", 2, 0.0062)  # the largest difference between B37 runs whose pictures agree
        scale(b, "display", 1, 0.5)  # the switch itself: after the scene, not judged here
        result = tool.verdict(a, b, "shadow-grain", post_only=True)
        self.assertEqual(result["verdict"], "scene-equal")
        self.assertAlmostEqual(result["worst_st"], 0.0062, places=6)
        self.assertEqual((result["worst_layer"], result["worst_point"]), ("resolved", 2))
        self.assertEqual(result["packs"]["kit_packs"], {"only_base": [(11, 2, 28)], "only_candidate": [(12, 2, 31)]})
        self.assertEqual(result["packs"]["street_packs"], {"only_base": [(5323, 3, True)], "only_candidate": [(5323, 3, False)]})
        text = tool.describe(result)
        self.assertTrue(text.startswith("scene-equal at 4 patches"))
        self.assertNotIn("matched", text)
        self.assertIn("0.0062 st at patch 2 in resolved", text)

    def test_different_packs_different_scene_is_unmatched(self):
        a, b = both()
        other_packs(b)
        scale(b, "scene", 3, 0.1424)  # B37 02-stockton-approach, day-base against day-sg
        with self.assertRaisesRegex(ValueError, r"mismatched kit_packs; scene differs 0\.1424 st at patch 3 in scene"):
            tool.verdict(a, b, "shadow-grain", post_only=True)

    def test_tolerance_is_a_limit_not_a_target(self):
        a, b = both()
        other_packs(b)
        scale(b, "composite", 0, -(tool.SCENE_TOL_ST - 1e-4))
        self.assertEqual(tool.verdict(a, b, "shadow-grain", post_only=True)["verdict"], "scene-equal")
        scale(b, "composite", 0, -2e-4)
        with self.assertRaisesRegex(ValueError, "scene differs"):
            tool.verdict(a, b, "shadow-grain", post_only=True)

    def test_camera_gain_must_agree(self):
        a, b = both()
        other_packs(b)
        b["light_samples"]["meter"]["gain"] = 2.0 ** 0.0135  # B37 02-stockton-approach
        with self.assertRaisesRegex(ValueError, r"mismatched kit_packs; camera gain differs \+0\.0135 st"):
            tool.verdict(a, b, "shadow-grain", post_only=True)

    def test_post_only_checks_the_scene_with_equal_packs_too(self):
        a, b = both()
        scale(b, "scene", 1, 0.05)  # a walker in another pose on a patch
        with self.assertRaisesRegex(ValueError, r"^equal packs; scene differs 0\.0500 st at patch 1 in scene"):
            tool.verdict(a, b, "shadow-grain", post_only=True)

    def test_a_lighting_switch_may_change_the_scene(self):
        a, b = both()
        scale(b, "scene", 1, 2.4)
        result = tool.verdict(a, b, "shadow-grain")
        self.assertEqual(result["verdict"], "matched")
        self.assertAlmostEqual(result["worst_st"], 2.4, places=6)

    def test_terms_before_composition_are_reported_not_decisive(self):
        a, b = both()
        other_packs(b)
        scale(b, "environment", 2, 0.30)  # B37 mission-sidewalk patch 28: replaced by the traced reflection
        scale(b, "raster", 2, 0.098)
        result = tool.verdict(a, b, "shadow-grain", post_only=True)
        self.assertEqual(result["verdict"], "scene-equal")
        self.assertAlmostEqual(result["upstream_worst_st"], 0.30, places=6)
        self.assertEqual(result["upstream_worst_layer"], "environment")
        self.assertIn("before composition 0.3000 st in environment", tool.describe(result))

    def test_dark_patches_do_not_invent_stops(self):
        a, b = both()
        other_packs(b)
        for side, y in ((a, 0.0), (b, 1e-9)):
            side["light_samples"]["layers"]["scene"]["patches"][0]["y"] = y
        self.assertEqual(tool.verdict(a, b, "shadow-grain", post_only=True)["verdict"], "scene-equal")
        for side in (a, b):
            for patch in side["light_samples"]["layers"]["resolved"]["patches"]:
                patch["y"] = 0.0
        self.assertEqual(tool.verdict(a, b, "shadow-grain", post_only=True)["verdict"], "scene-equal")

    def test_invalid_luminance_raises(self):
        a, b = both()
        b["light_samples"]["layers"]["scene"]["patches"][0]["y"] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid Y in scene"):
            tool.verdict(a, b, "shadow-grain", post_only=True)

    def test_other_mismatches_still_raise(self):
        for change, message in (
            (lambda s: s["agents"].update(people=5), "mismatched people"),
            (lambda s: s.update(time_of_day=14.0), "mismatched time_of_day"),
            (lambda s: s["settle"].update(kit_workers=6), "mismatched kit_workers"),
            (lambda s: s["command_line"].insert(1, "--shade-tone"), "more than one switch changed"),
        ):
            a, b = both()
            other_packs(b)
            change(b)
            with self.assertRaisesRegex(ValueError, message):
                tool.verdict(a, b, "shadow-grain", post_only=True)

    def test_capture_lock_must_have_held(self):
        a, b = both()
        for side in (a, b):
            side["settle"]["lock"] = {"locked": True}
        self.assertEqual(tool.verdict(a, b, "shadow-grain", post_only=True)["verdict"], "matched")
        b["settle"]["lock"] = {"locked": False, "changes": 3}
        with self.assertRaisesRegex(ValueError, "capture lock did not hold"):
            tool.verdict(a, b, "shadow-grain", post_only=True)
        with self.assertRaisesRegex(ValueError, "capture lock did not hold"):
            tool.pair(a, b, "shadow-grain")

    def test_agent_poses_must_agree_when_recorded(self):
        a, b = both()
        a["agents"]["pose_digest"] = "00000000000000aa"
        b["agents"]["pose_digest"] = "00000000000000aa"
        tool.pair(a, b, "shadow-grain")
        b["agents"]["pose_digest"] = "00000000000000ab"
        with self.assertRaisesRegex(ValueError, "mismatched pose_digest"):
            tool.verdict(a, b, "shadow-grain", post_only=True)

    def test_checkout_state_is_a_note_not_a_mismatch(self):
        a, b = both()
        self.assertEqual(tool.pair(a, b, "shadow-grain"), [])
        b["build"]["checkout_changed_tracked_files"] = 244  # B38 day-sg-tone: other work edited the shared checkout
        note = "build checkout_changed_tracked_files 240 against 244"
        self.assertEqual(tool.pair(a, b, "shadow-grain"), [note])
        result = tool.verdict(a, b, "shadow-grain", post_only=True)
        self.assertEqual((result["verdict"], result["notes"]), ("matched", [note]))
        self.assertEqual(tool.describe(result), f"matched [note: {note}]")
        b["build"]["checkout_commit"] = "9a00"
        self.assertEqual(len(tool.pair(a, b, "shadow-grain")), 2)
        other_packs(b)
        text = tool.describe(tool.verdict(a, b, "shadow-grain", post_only=True))
        self.assertTrue(text.startswith("scene-equal at 4 patches") and note in text)

    def test_another_binary_or_table_is_a_mismatch(self):
        for change, message in (
            (lambda build: build.update(exe_sha256="0000"), "^mismatched build exe_sha256$"),
            (lambda build: build.update(profile="debug"), "^mismatched build profile$"),
            (lambda build: build["tables"][0].update(sha256="0000"), "^mismatched build tables$"),
            (lambda build: build["tables"].append({"path": "x.json", "copy": "builtin", "sha256": "1", "builtin_sha256": "1"}),
             "^mismatched build tables$"),
        ):
            a, b = both()
            change(b["build"])
            with self.assertRaisesRegex(ValueError, message):
                tool.pair(a, b, "shadow-grain")
            with self.assertRaisesRegex(ValueError, message):
                tool.verdict(a, b, "shadow-grain", post_only=True)

    def test_a_build_without_a_binary_hash_must_be_identical(self):
        a, b = both()
        for side in (a, b):
            del side["build"]["exe_sha256"]
        self.assertEqual(tool.pair(a, b, "shadow-grain"), [])
        b["build"]["checkout_changed_tracked_files"] = 244
        with self.assertRaisesRegex(ValueError, "^mismatched build exe_sha256$"):
            tool.pair(a, b, "shadow-grain")
        del b["build"]
        with self.assertRaisesRegex(ValueError, "^mismatched build$"):
            tool.pair(a, b, "shadow-grain")

    def test_inputs_are_not_changed(self):
        a, b = both()
        other_packs(b)
        before = copy.deepcopy((a, b))
        tool.verdict(a, b, "shadow-grain", post_only=True)
        self.assertEqual((a, b), before)


if __name__ == "__main__":
    unittest.main()

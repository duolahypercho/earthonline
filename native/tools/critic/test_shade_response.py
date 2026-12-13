"""Controls for the fixed-camera lighting comparisons, independent of the GPU."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import unittest

from shade_response import bore_balance, check_debug, qualify, report_sources, validate


def shot(active):
    toggle = "--source-lighting" if active else "--no-source-lighting"
    return {
        "command_line": ["eo-app", "--play-look", toggle, "--out", str(active)],
        "build": {"hash": "fixed"},
        "input": {}, "resolved": {}, "weather": "clear", "time_of_day": 13, "day_of_year": 265,
        "switches": {"look": "rt_gi: false, path_trace: false"},
        "look_debug": None,
        "optics": {"rt_reflect": {"asked": False, "live": True},
                   "shader_features": {"source_lighting": active, "radiance_cache": False,
                                       "dynamic_lighting": False, "glass_rt": True}},
        "agents": {"sync_capture": True, "sim_time_s": 11, "instances": 4, "people": 3, "vehicles": 1},
        "lighting_state": {"history_valid": True, "camera": True, "history_frames": 30,
                           "drawn_exposure": 2, "mouth_light": False, "portal_exposure": False},
        "settle": {"kit_packs": [1], "street_packs": [2], "kit_workers": 1,
                   "kit_deferred": 0, "street_deferred": 0},
        "light_lists": {"inactive_gathered_sources": 0},
        "light_sources": {"rim_rgb": [0, 0, 0]},
        "light_samples": {"layers": {
            name: {"patches": [{"mean": [0.5, 0.5, 1.0, 0.6]} for _ in range(32)]}
            for name in ("raster", "environment", "normal", "specular_factor")}},
    }


class ShadeResponse(unittest.TestCase):
    def test_pair_rejects_configuration_and_history_drift(self):
        before, after = shot(False), shot(True)
        validate(before, after, "source-lighting")
        for field, key, value in [
            ("build", "hash", "another"), ("agents", "sim_time_s", 12),
            ("lighting_state", "history_valid", False), ("lighting_state", "drawn_exposure", 3),
            ("optics", "rt_reflect", {"asked": False, "live": False}),
            ("settle", "kit_packs", [3]), ("settle", "kit_deferred", 1),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = deepcopy(after)
                bad[field][key] = value
                validate(before, bad, "source-lighting")
        for key in ("source_lighting", "glass_rt", "radiance_cache"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = deepcopy(after)
                flags = bad["optics"]["shader_features"]
                flags[key] = not flags[key]
                validate(before, bad, "source-lighting")
        after["command_line"].append("--no-sky-vis")
        with self.assertRaises(ValueError):
            validate(before, after, "source-lighting")

    def test_optional_date_requires_matching_active_sun(self):
        base, probe = shot(False), shot(False)
        probe["look_debug"] = "22"
        for data in (base, probe):
            del data["day_of_year"]
            data["light_sources"].update(sun_altitude_deg=40., key_direction=[0., 0.6, 0.8], key_rgb=[6., 5., 4.])
        check_debug(base, probe, "22")
        for key, value in [("key_direction", [0., 0.8, 0.6]), ("key_rgb", None),
                           ("sun_altitude_deg", 42.), ("day_of_year", 151.)]:
            bad = deepcopy(probe)
            bad["light_sources"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_debug(base, bad, "22")
        with self.assertRaisesRegex(ValueError, "did not instrument"):
            report_sources("03-stockton-interior", base, probe)
        probe["day_of_year"] = 265
        with self.assertRaises(ValueError):
            check_debug(base, probe, "22")

    def test_tunnel_power_control_requires_the_resolved_state(self):
        a, b = shot(False), shot(False)
        for v, opt in [(a, "--no-tunnel-lamps"), (b, "--tunnel-lamps")]:
            v["command_line"][2] = opt
            v["lighting_state"].update(physical_portal_sky=False, portal_sky=True, bore_depth_m=15.,
                                       bore_lamp_units=0. if v is a else 0.04, threshold_prior=1.)
        validate(a, b, "tunnel-lamps")
        for key, value in (("bore_lamp_units", 0.), ("portal_sky", False), ("bore_depth_m", None)):
            bad = deepcopy(b)
            bad["lighting_state"][key] = value
            with self.assertRaises(ValueError):
                validate(a, bad, "tunnel-lamps")

    def test_bore_balance_rejects_uninstrumented_rgb_and_excess_light(self):
        base, split, lamps = (shot(True) for _ in range(3))
        split["look_debug"], lamps["look_debug"] = "24", "25"
        for v in (base, split, lamps):
            v["light_sources"]["bore_probe"] = (v is not base)
            v["lighting_state"]["mouth_light"] = True
        for i in range(4):
            base["light_samples"]["layers"]["raster"]["patches"][i]["y"] = 0.1
            split["light_samples"]["layers"]["raster"]["patches"][i]["mean"] = [0.06, 0.03, 0.01, 1.]
        with redirect_stdout(io.StringIO()):
            bore_balance(base, split, lamps)
            bad = deepcopy(split)
            bad["light_sources"]["bore_probe"] = False
            with self.assertRaisesRegex(ValueError, "missing bore"):
                bore_balance(base, bad, lamps)
            bad = deepcopy(split)
            bad["light_samples"]["layers"]["raster"]["patches"][2]["mean"][2] = 0.02
            with self.assertRaisesRegex(ValueError, "unexplained bore"):
                bore_balance(base, bad, lamps)

    def test_incident_probe_is_for_the_same_capture(self):
        base, probe = shot(True), shot(True)
        probe["look_debug"] = "22"
        with redirect_stdout(io.StringIO()):
            report_sources("market-court", base, probe)
            for field, key, value in [
                ("light_lists", "inactive_gathered_sources", 1),
                ("light_sources", "rim_rgb", [0.1, 0, 0]),
                ("agents", "sync_capture", False),
            ]:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    bad = deepcopy(probe)
                    bad[field][key] = value
                    report_sources("market-court", base, bad)
        with self.assertRaises(ValueError):
            check_debug(base, probe, "20")

    def test_road_control_rejects_specular_drift_and_missing_geometry(self):
        base, color, terms = shot(False), shot(False), shot(False)
        color["look_debug"], terms["look_debug"] = "18", "20"
        terms["light_samples"]["layers"]["raster"]["patches"][5]["mean"] = [0., 0.1, 0.01, 1.]
        with redirect_stdout(io.StringIO()):
            qualify(base, color, terms, "02-stockton-approach")
            for layer, channel in (("specular_factor", 1), ("normal", 3)):
                bad = deepcopy(base)
                bad["light_samples"]["layers"][layer]["patches"][5]["mean"][channel] = 0.
                with self.subTest(layer=layer), self.assertRaises(ValueError):
                    qualify(bad, color, terms, "02-stockton-approach")

    def test_shadow_comparison_rejects_wrong_material_or_residual_sun(self):
        base, color, terms = shot(False), shot(False), shot(False)
        color["look_debug"], terms["look_debug"] = "18", "20"
        for i in (26, 27):
            terms["light_samples"]["layers"]["raster"]["patches"][i]["mean"] = [0, 0.1, 0.02, 1]
        with redirect_stdout(io.StringIO()):
            qualify(base, color, terms)
            for which, layer, component in ((base, "normal", 0), (base, "environment", 3),
                                            (color, "raster", 0), (terms, "raster", 0)):
                with self.subTest(layer=layer), self.assertRaises(ValueError):
                    b, c, t = deepcopy((base, color, terms))
                    altered = b if which is base else c if which is color else t
                    altered["light_samples"]["layers"][layer]["patches"][26]["mean"][component] = 0.8
                    qualify(b, c, t)


if __name__ == "__main__":
    unittest.main()

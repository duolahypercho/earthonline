"""Panel shape in the vehicle exporter. Plain Python or Blender:

python3 scripts/assets/test_earth_vehicle_export.py
blender -b --factory-startup --python-exit-code 1 --python scripts/assets/test_earth_vehicle_export.py
"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    import bpy
except ImportError:
    bpy = None
    props = SimpleNamespace(**dict.fromkeys(("BoolProperty", "EnumProperty", "StringProperty"), lambda **k: None))
    types = SimpleNamespace(Operator=object, Panel=object)
    sys.modules.update({"bpy": SimpleNamespace(types=types, props=props), "bpy.props": props})

spec = importlib.util.spec_from_file_location(
    "earth_vehicle_export", Path(__file__).with_name("earth_vehicle_export.py"))
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)

PANEL = {"panel": "Door_FL/VehiclePaint/0", "place": "left front door", "group": "skin", "area_m2": 0.8, "shortest_wave_mm": 254.0}
SHAPE = {
    "verdict": "fail", "other_verdict": "check by eye",
    "panels": [
        {**PANEL, "verdict": "fail"}, {**PANEL, "verdict": "too coarse", "place": "roof"},
        {**PANEL, "verdict": "check by eye", "group": "other"},
    ],
    "findings": [{
        "kind": "surface ripple", "verdict": "fail", "panel": PANEL["panel"], "place": "left front door, upper rear",
        "position_m": [1.0, 0.5, -0.25], "amplitude_mm": 0.52, "slope_deg": 0.79,
        "group": "skin", "second_look": {"amplitude_mm": 0.6, "slope_deg": 0.7},
    }, {
        "kind": "surface ripple", "verdict": "check by eye", "panel": "Sill/VehicleTrimBlack/0", "place": "left side",
        "position_m": [1.0, 0.2, 0.0], "amplitude_mm": 0.83, "slope_deg": 0.94,
        "group": "other", "second_look": {"amplitude_mm": 1.88, "slope_deg": 2.54},
    }],
}


class PanelShape(unittest.TestCase):
    def check(self, output, strict=False, code=0):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "native/target/release/examples"
            folder.mkdir(parents=True)
            for name in ("vehicle_presets", "vehicle_presets.exe"):
                (folder / name).touch()
            done = subprocess.CompletedProcess([], code, json.dumps(output), "Panel shape: fail")
            with mock.patch.object(export, "checkout", lambda: Path(root)), \
                    mock.patch.object(export.subprocess, "run", return_value=done) as run:
                result = export.check_vehicle(Path(root) / "body.glb", "my-car", strict)
            return result, run.call_args[0][0]

    def test_shape_comes_with_the_roles(self):
        (roles, shape), command = self.check({"materials": ["VehiclePaint"], "panel_quality": SHAPE})
        self.assertEqual((roles, shape["verdict"]), (["VehiclePaint"], "fail"))
        self.assertNotIn("strict", command)

    def test_an_older_checker_still_registers(self):
        (roles, shape), _ = self.check({"materials": ["VehiclePaint"]})
        self.assertIsNone(shape)
        self.assertIn("not measured", export.shape_lines(shape)[0])

    def test_strict_stops_the_export(self):
        with self.assertRaisesRegex(ValueError, "Panel shape: fail"):
            self.check({"materials": ["VehiclePaint"], "panel_quality": SHAPE}, strict=True, code=2)

    def test_lines_name_the_panel_and_the_place_in_blender(self):
        lines = export.shape_lines(SHAPE)
        self.assertEqual(lines[0], "Panel shape: fail (1 fail, 1 too coarse)")
        self.assertIn("left front door, upper rear [Door_FL/VehiclePaint/0] 0.52 mm, 0.79 deg", lines[1])
        self.assertIn("X 1.000, Y 0.250, Z 0.500", lines[1])
        self.assertIn("roof", lines[2])
        self.assertEqual(lines[3], "Trim, wood and parts behind others: check by eye (1 check by eye)")
        self.assertIn("0.83 mm, 0.94 deg (second look 1.88 mm, 2.54 deg)", lines[4])

    @unittest.skipUnless(bpy, "needs Blender")
    def test_the_operator_shows_and_keeps_the_list(self):
        export.register()
        try:
            with mock.patch.object(export, "publish", return_value=(Path("body.glb"), SHAPE)) as publish:
                self.assertEqual(bpy.ops.export_scene.earth_vehicle(vehicle_id="my-car", strict=True), {"FINISHED"})
            self.assertIs(publish.call_args[0][3], True)
            self.assertIn("left front door, upper rear", bpy.data.texts[export.SHAPE_TEXT].as_string())
        finally:
            export.unregister()


if __name__ == "__main__":
    result = unittest.main(argv=[__file__], exit=False).result
    sys.exit(not result.wasSuccessful())

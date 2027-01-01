"""Check the offline volume reader against the renderer's EOAV v8 layout."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import software_wall as wall


def sha(data):
    return hashlib.sha256(data).hexdigest()


class SoftwareWall(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.report = Path(tmp.name)
        self.root = self.report / "cache dir" / "ambient"
        self.camera = self.report / "capture/shots.json"
        self.camera.parent.mkdir()
        self.camera.write_bytes(b'[{"name":"near"}]')
        info = {"commits": {"checkout": "1" * 40},
                "args": ["--shots", "test.json", "--software-rays-only"],
                "camera": {"path": "capture/shots.json", "sha256": sha(self.camera.read_bytes())}}
        (self.report / "inputs.json").write_text(json.dumps(info))
        self.log = self.report / "result.log"
        self.log.write_text(
            "ambient: 1 level(s) (cell m, ring tiles, reach m) [(4.0, 8, 432.0)] "
            "with the ground bounce's open ground; volume 256 x 256 x 48 (12.6 MB)\n"
            "ambient: setup 17 ms: 99 prisms, 12 deck pieces, plane 512 x 512 cells of 8 m "
            f"from (-500, -500), 16 blocks; keys {'a'*16} (plane {'c'*16}); cache {self.root}\n")
        self.path = self.root / ("a" * 16) / "-2_7.eoav"
        self.path.parent.mkdir(parents=True)

    def write(self, *, side=32, layers=48, layer=0, x=-2, version=8, delta=0, nan=False):
        payload = bytearray(8 * side * side * layers)
        # Asymmetric coordinates expose transposed axes and a wrong row stride.
        index = 8 * ((layer * side + 2) * side + 5)
        struct.pack_into("<4e", payload, index, .5, -.5, .25, float("nan") if nan else .125)
        if layers == 48:
            struct.pack_into("<4e", payload, index + len(payload) // 2, .5, .25, -.5, 0.)
        body = struct.pack("<4sIiiIIQ", b"EOAV", version, x, 7, side, layers, len(payload)+delta) + payload
        self.path.write_bytes(body + hashlib.sha256(body).digest())

    def read(self, **options):
        return wall.inspect(self.report, (-2, 7), [(5, 2), (2, 5)], **options)

    def test_receiver_coordinates_quantization_and_saved_pin(self):
        self.write()
        row = self.read()
        self.assertEqual(row["sha256"], sha(self.path.read_bytes()))
        self.assertEqual((row["file_bytes"], row["payload_bytes"]), (393280, 393216))
        self.assertEqual(self.read(sha256=row["sha256"]), row)
        first, second = row["receivers"]
        self.assertEqual(first["world_xz_m"], [-234., 906.])
        self.assertEqual(first["sky"]["rgba16f"], [.5, -.5, .25, .125])
        self.assertEqual(first["sky"]["rgba8snorm_codes"], [64, -64, 32, 16])
        self.assertEqual(first["sky"]["axis_shares"]["-x"], 1)
        self.assertEqual(first["sky"]["axis_shares"]["+x"], 0)
        self.assertEqual(first["open_ground"]["axis_shares"]["+x"], .5)
        self.assertEqual(first["open_ground"]["axis_shares"]["+y"], 0)
        self.assertEqual(second["sky"]["rgba16f"], [0.] * 4)
        self.write(layer=1)
        with self.assertRaisesRegex(ValueError, "saved pin"):
            self.read(sha256=row["sha256"])

    def test_near_volume_and_coarse_layer_without_ground(self):
        self.log.write_text(self.log.read_text().replace("1 level(s)", "2 level(s)")
                            .replace("with the ground bounce's open ground", "")
                            .replace("keys ", "keys " + "b"*16 + ", "))
        self.write(side=64, layers=24, layer=16)
        row = self.read(level=1, layer=16)
        self.assertEqual((row["cell_m"], row["layer_height_m"]), (2., 35))
        first = row["receivers"][0]
        self.assertEqual(first["sky"]["rgba16f"][1], -.5)
        self.assertIsNone(first["open_ground"])
        with self.assertRaises(FileNotFoundError):
            self.read(level=0)

    def test_corrupt_previous_version_and_misaddressed_cache_rejected(self):
        for change in (dict(x=2), dict(version=7), dict(layers=24), dict(side=64), dict(delta=1), dict(nan=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.write(**change)
                self.read()
        self.write()
        self.path.write_bytes(b"X" + self.path.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, "digest"):
            self.read()

    def test_no_aliasing_or_fallback_to_another_run(self):
        self.write()
        with self.assertRaises(ValueError):
            wall.inspect(self.report, (-2, 7), [(-1, 0)])
        for change in (dict(layer=-1), dict(layer=24), dict(level=1)):
            with self.assertRaises(ValueError):
                self.read(**change)
        content = self.log.read_text()
        for bad in ("", content + content, content.replace(str(self.root), "off")):
            self.log.write_text(bad)
            with self.assertRaises(ValueError):
                self.read()
        self.log.write_text(content)
        self.camera.write_bytes(b"[]")
        with self.assertRaisesRegex(ValueError, "camera pin"):
            self.read()


if __name__ == "__main__":
    unittest.main()

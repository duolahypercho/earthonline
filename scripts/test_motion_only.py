"""Exercise motion installation without the optional packs or network access."""

import hashlib
import io
import json
from pathlib import Path
import runpy
import struct
import tempfile
import unittest

from motion_only import extract


setup = runpy.run_path(str(Path(__file__).with_name("setup-assets.py")))


def source():
    # The animation and unrelated image bytes share a buffer, as in the pack.
    data = b"DROPmotion!!"
    extension = "EXT_meshopt_compression"
    doc = {
        "nodes": [{"name": "mesh", "mesh": 0}, {"name": "Bip01", "children": [0, 2]},
                  {"name": "Bip01 Pelvis", "translation": [0, 1, 0]}],
        "scenes": [{"nodes": [1]}], "scene": 0,
        "images": [{"bufferView": 0}], "meshes": [{}], "skins": [{}],
        "accessors": [{"bufferView": 0}, {"bufferView": 1}, {"bufferView": 1}],
        "bufferViews": [{"byteLength": 4}, {"byteLength": 8, "extensions": {
            extension: {"buffer": 0, "mode": "ATTRIBUTES", "byteOffset": 4, "byteLength": 8}}}],
        "animations": [{"name": "clip", "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}],
                        "samplers": [{"input": 1, "output": 2, "interpolation": "LINEAR"}]}],
    }
    meta = json.dumps(doc).encode()
    meta += b" " * (-len(meta) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(meta) + len(data), len(meta), b"JSON")
            + meta + struct.pack("<I4s", len(data), b"BIN\0") + data)


class MotionOnly(unittest.TestCase):
    def test_removes_geometry_and_remaps_tracks(self):
        raw = extract(source())
        size = struct.unpack_from("<I", raw, 12)[0]
        doc = json.loads(raw[20:20+size])
        self.assertEqual(raw[28+size:], b"motion!!")
        self.assertEqual(doc["nodes"][0]["children"], [1])
        self.assertEqual(doc["animations"][0]["channels"][0]["target"]["node"], 1)
        self.assertEqual(doc["animations"][0]["samplers"][0]["input"], 0)
        self.assertEqual(doc["animations"][0]["samplers"][0]["output"], 1)
        self.assertEqual(len(doc["bufferViews"]), 1)
        self.assertFalse({"meshes", "skins", "images"} & doc.keys())

    def test_migration_and_corruption(self):
        raw = source()
        cooked = extract(raw)
        record = {"clip": "clip", "path": "clip.glb", "url": "unused",
                  "source_bytes": len(raw), "source_sha256": hashlib.sha256(raw).hexdigest(),
                  "bytes": len(cooked), "sha256": hashlib.sha256(cooked).hexdigest()}
        item, = setup["plan_motions"]({"files": [record]})
        install = setup["install_motion"]

        class Net:
            def open(self, url):
                return io.BytesIO(raw[:-1] + b"X")

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / item.rel
            dest.write_bytes(raw)
            install(Net(), item, dest)
            self.assertEqual(dest.read_bytes(), cooked)
            with self.assertRaises(setup["Refused"]):
                install(Net(), item, dest)
            self.assertEqual(dest.read_bytes(), cooked)
            record["sha256"] = "0" * 64
            dest.write_bytes(raw)
            with self.assertRaises(setup["Refused"]):
                install(Net(), item, dest)
            self.assertEqual(dest.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()

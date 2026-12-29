# SPDX-License-Identifier: Apache-2.0
"""Check private single-person replay using temporary synthetic records."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import studio_solo as solo


class SoloRecording(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.actor = "actor-1"
        self.people = [{"name": self.actor}, {"name": "actor-2"}]
        self.name = "studio-0123456789ab"
        self.folder = self.root / self.name / self.actor
        self.folder.mkdir(parents=True)
        self.record = self.folder.parent / "review.json"
        self.record.write_text(json.dumps({"name": self.name, "settings": {}}), encoding="utf8")
        self.session = self.folder.parent / "session.json"
        self.session.write_bytes(b"{}")
        self.table = solo.OpenImages()
        self.images = []
        for i in range(2):
            frame = self.folder / f"frame-{i:04}"
            frame.with_suffix(".json").write_bytes(b"{}")
            file = frame.with_suffix(".png")
            file.write_bytes(solo._PNG + bytes([i]))
            self.images.append(file)

    def bind(self):
        images = []
        whole = solo.recording(self.folder, 2, images)
        h = hashlib.sha256(self.session.read_bytes())
        for image in self.images:
            h.update(hashlib.sha256(b"{}").digest())
            h.update(hashlib.sha256(image.read_bytes()).digest())
        self.assertEqual(h.hexdigest(), whole)
        self.table.bind(self.root, self.name, self.folder, 2, images)
        return images

    def get(self, index):
        return self.table.get(self.root, self.name, self.folder, index)

    def test_recheck_bytes_for_every_displayed_frame(self):
        self.assertEqual(solo.history(self.root, self.people), {self.name: (self.folder, 2)})
        self.assertEqual(solo.saved(self.root, self.name, self.folder)["name"], self.name)
        self.bind()
        for i, p in enumerate(self.images):
            self.assertEqual(p.read_bytes(), self.get(str(i)))
        self.images[1].write_bytes(self.images[0].read_bytes())
        with self.assertRaises(ValueError):
            self.get("1")
        with self.assertRaises(ValueError):
            self.bind()
        self.assertEqual(self.images[0].read_bytes(), self.get("0"))

    def test_opened_legacy_and_missing_images(self):
        self.table.bind(self.root, self.name, self.folder, 2, [])
        for key in ("2", "-1", "01", "1.0", "image", "../1"):
            with self.assertRaises(ValueError):
                self.get(key)
        self.assertEqual(self.images[1].read_bytes(), self.get("1"))
        self.images[0].unlink()
        with self.assertRaises(OSError):
            self.get("0")
        self.assertFalse(solo.history(self.root, self.people))

    def test_take_and_actor_must_match(self):
        for name, actor in [("studio-aaaaaaaaaaaa", self.actor), (self.name, "actor-2")]:
            self.record.write_text(json.dumps({"name": name, "settings": {"person_key": actor}}), encoding="utf8")
            with self.assertRaises(ValueError):
                solo.saved(self.root, self.name, self.folder)

    def test_ambiguous_actor_and_unrelated_names_do_not_enter_history(self):
        other = self.folder.parent / "actor-2"
        other.mkdir()
        (other / self.images[0].name).write_bytes(solo._PNG)
        self.assertFalse(solo.history(self.root, self.people))
        other.rename(self.folder.parent / "actor-other")
        self.assertFalse(solo.history(self.root, self.people))
        self.folder.parent.rename(self.root / "studio-unrelated")
        self.assertFalse(solo.history(self.root, self.people))

    def test_changed_path_or_image_type_is_rejected(self):
        self.bind()
        with self.assertRaises(ValueError):
            self.table.get(self.root / "sibling", self.name, self.folder, "0")
        self.images[0].write_bytes(b"not an image")
        with self.assertRaises(ValueError):
            self.get("0")


if __name__ == "__main__":
    unittest.main()

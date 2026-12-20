"""CPU tests for the optional single-actor inventory. No private data required."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import metahuman_manifest as m


class InventoryTests(unittest.TestCase):
    def test_public_inventory(self):
        data = m.read(m.MANIFEST)
        self.assertEqual(data["provenance"]["terms_sha256"], m.digest(m.ROOT / m.TERMS))
        self.assertFalse(data["automatic_download"])
        self.assertEqual({r["path"] for r in data["outputs"] if r["path"].startswith("1/")},
                         {"1/" + name for name in m.PARTS})
        seen = {}
        for group in (data["gitdeps"]["inputs"], data["gitdeps"]["graph_references"],
                      data["engine"]["source_references"], data["offline"]["sources"], data["outputs"]):
            for row in group:
                name, digest = m.relative(row["path"]), m.hexdigest(row["sha256"])
                self.assertEqual(seen.setdefault(name, digest), digest)
                self.assertGreater(row["bytes"], 0)
        self.assertEqual(len(data["gitdeps"]["inputs"]), 63)
        self.assertEqual(len(data["outputs"]), 17)
        self.assertNotRegex(json.dumps(data), r"(/Users/|/home/|file:|[A-Za-z]:\\)")

    def test_reject_local_paths(self):
        for name in ("", "x//y", "/etc/key", r"C:\work", "keys/../file", "a/.", "a?k=b"):
            with self.assertRaises(ValueError, msg=name):
                m.relative(name)

    def test_changed_bytes_and_replaced_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            terms = m.digest(m.ROOT / m.TERMS)
            (root / "licenses").mkdir()
            (root / f"licenses/{terms}.txt").write_bytes((m.ROOT / m.TERMS).read_bytes())
            (root / "1").mkdir()
            parts = {}
            for name in sorted(m.PARTS):
                part = root / "1" / name
                part.write_bytes(name.encode())
                parts[name] = m.digest(part)
            cast = root / "cast.json"
            row = {"actors": [{"sha256": parts}], "pivots": [[0, 0, 0]] * 55}
            cast.write_text(json.dumps(row))
            ref = root / "ref.json"
            ref.write_text(json.dumps({"schema": 1, "provenance": {"terms_sha256": terms},
                                       "outputs": m.outputs(root, terms)}))
            args = ["check", "--pack", str(root), "--manifest", str(ref)]
            with patch("sys.argv", args):
                m.main()
                (root / "1/head.eom").write_bytes(b"different")
                with self.assertRaisesRegex(ValueError, "head.eom"):
                    m.main()
                parts["head.eom"] = hashlib.sha256(b"different").hexdigest()
                cast.write_text(json.dumps(row))
                with self.assertRaisesRegex(ValueError, "pinned pack"):
                    m.main()


if __name__ == "__main__":
    unittest.main()

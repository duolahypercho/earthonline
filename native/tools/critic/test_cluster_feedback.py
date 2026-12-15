"""Synthetic positive and negative controls for camera evidence replay."""
import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

import cluster_feedback as replay


class Feedback(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        (self.folder / "kit").mkdir()
        key = b"k" * 32
        data = key + struct.pack("<QIQ", 1, 0, 2)
        samples = []
        for i, (error, level) in enumerate([(2., "fine"), (.5, "coarse")]):
            lo, hi = [-1., -1., -3.], [1., 1., -2.]
            data += replay.CLUSTER.pack(*lo, 0, *hi, error, i*3, 3, 0, 6, 0, 0, 0, 0)
            samples.append(dict(id=384+i, object=23, level=level, error_px=error, min=lo, max=hi))
        surface = struct.pack("<Q6I", 6, 0, 1, 3, 1, 2, 3)
        data += surface + struct.pack("<QQ3fII", 2**64-1, 1, 0., 1., 2., 3, 4) + surface
        self.path = self.folder / "kit" / ("clusters-" + key.hex() + ".bin")
        self.path.write_bytes(data + hashlib.sha256(data).digest())
        parent = dict(bank=3, tile=4, object=23, first_serial=2, clusters=2, pages=1, cache=key.hex())
        layout = dict(static_objects=0, static_clusters=0, static_pages=0, static_cache=None,
                      banks=16, active=[parent], sample_stride=1, cluster_capacity=2048,
                      page_capacity=208)
        pinned = 16 * 128 * 128 * 12
        self.c = dict(roster=layout, slots=2, slot_bytes=16384, clusters=2, pages=1, objects=1,
                      consumed_serial=2, visible=2, fine=1, coarse=1, fallback=0, triangles=3,
                      kit_objects=1, kit_tiles=1, kit_visible=2, kit_fine=1, kit_parent_triangles=4,
                      kit_source_triangles=4, kit_triangles=3, pinned_index_bytes=pinned,
                      gpu_buffer_bytes=pinned + 32768, resident_pages=1, peak_resident_pages=1,
                      requested_pages=1, missing_pages=0, uploaded_pages=0, bytes_streamed=24,
                      visible_samples=samples, max_error_px=2.)

    def verify(self):
        mesh = replay.load_roster(self.folder, self.c)
        unsupported = set()
        replay.counters(self.c, mesh, {}, unsupported)
        _, mixed, n = replay.selections(self.c, mesh, lambda lo, hi: 1., unsupported)
        self.assertEqual((mixed, n, unsupported), ({23}, 2, set()))

    def test_vertex_pages_replay_and_reject_bad_addresses(self):
        data = self.path.read_bytes()[:-32]
        packet = data[-32:] + struct.pack("<Q", 4) + bytes(80)
        def write(root):
            raw = data[:-32] + struct.pack("<Q", 2**64-2) + root + packet + data[-32:]
            self.path.write_bytes(raw + hashlib.sha256(raw).digest())
            replay.cook.cache_clear()

        write(packet)
        self.c.update(vertex_capacity_bytes=164000, pinned_vertex_bytes=80, vertex_bytes_streamed=80,
                      assembled_index_bytes=48)
        self.c["gpu_buffer_bytes"] += 164048
        self.verify()
        self.c["vertex_bytes_streamed"] = 140
        with self.assertRaisesRegex(ValueError, "vertex upload"):
            self.verify()
        write(packet[:8] + struct.pack("<I", 4) + packet[12:])
        with self.assertRaisesRegex(ValueError, "packet vertex"):
            self.verify()

    def test_shared_source_faces_with_no_vertex_pool(self):
        raw = self.path.read_bytes()[:-64] + struct.pack("<QQ2I", 2**64-3, 2, 0, 3)
        self.path.write_bytes(raw + hashlib.sha256(raw).digest())
        self.c.update(shared_geometry=True, vertex_capacity_bytes=0, pinned_vertex_bytes=0,
                      vertex_bytes_streamed=0, assembled_index_bytes=48, bytes_streamed=8)
        self.c["gpu_buffer_bytes"] += 48
        self.verify()
        for field in ("vertex_capacity_bytes", "pinned_vertex_bytes", "vertex_bytes_streamed"):
            self.c[field] = 20
            with self.assertRaisesRegex(ValueError, "duplicated vertices"):
                self.verify()
            self.c[field] = 0

    def test_bank_rebase_and_replay(self):
        self.verify()

    def test_refinement_replay_rejects_overlap_and_missing_parent(self):
        # Two child draws share one page with their parent's packet.
        mesh = replay.load_roster(self.folder, self.c)
        rows = mesh[0]
        for i in (384, 385):
            rows[i][13] = 387
        parent = rows[384].copy()
        parent[7] = 4.
        parent[13:] = [0, 2, 12]
        rows[386] = parent
        self.c.update(clusters=3, groups_refined=1, source_triangles=4, max_error_px=4.)
        samples = self.c["visible_samples"]
        samples.append(dict(samples[0], id=386, level="split", error_px=4.))
        def verify():
            return replay.selections(self.c, mesh, lambda lo, hi: 1., set())
        self.assertEqual(verify()[0]["split"], 1)
        samples[2].update(level="fallback")
        parent[12] = 1
        mesh[2][1] = 24
        with self.assertRaisesRegex(ValueError, "both drawn"):
            verify()
        samples.pop()
        self.c.update(groups_refined=0, max_error_px=2.)
        with self.assertRaisesRegex(ValueError, "without refined parent"):
            verify()

    def test_unassigned_bank(self):
        self.c["visible_samples"][0]["id"] = 0
        with self.assertRaisesRegex(ValueError, "unassigned"):
            self.verify()

    def test_stale_bank(self):
        self.c["consumed_serial"] = 1
        with self.assertRaisesRegex(ValueError, "future bank"):
            self.verify()

    def test_impossible_hits(self):
        self.c.update(requested_pages=134, missing_pages=4, uploaded_pages=4,
                      pages=134, resident_pages=4, peak_resident_pages=4, slots=32)
        with self.assertRaisesRegex(ValueError, "too many page hits"):
            replay.counters(self.c, None, {}, set())

    def test_cold_and_retired_uploads_are_distinct(self):
        self.c.update(fine=0, coarse=2, fallback=1, kit_fine=0, triangles=2, kit_triangles=2,
                      missing_pages=1, uploaded_pages=1, evicted_pages=1, bytes_streamed=48)
        self.c["visible_samples"][0]["level"] = "fallback"
        mesh = replay.load_roster(self.folder, self.c)
        replay.counters(self.c, mesh, {}, set())
        replay.selections(self.c, mesh, lambda lo, hi: 1., set())
        self.c["evicted_pages"] = 0
        with self.assertRaisesRegex(ValueError, "cold upload"):
            replay.selections(self.c, mesh, lambda lo, hi: 1., set())

    def test_swapped_cook(self):
        self.c["roster"]["active"][0]["cache"] = "a" * 64
        self.assertIsNone(replay.load_roster(self.folder, self.c))

    def test_wrong_kit_counter(self):
        self.c["kit_triangles"] = 2
        with self.assertRaisesRegex(ValueError, "wrong replay count"):
            self.verify()


if __name__ == "__main__":
    unittest.main()

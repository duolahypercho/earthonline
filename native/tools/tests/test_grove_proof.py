"""Exercise grove identity, fallback and motion across fixed-light camera pairs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import grove_proof as proof


def frame(enabled=True, source=4, gen=5):
    pair = dict(source=source, slot=1, generation=gen, camera=True, c0=True, history=True)
    lanes = {k+"_sources": [source] for k in proof.PASSES}
    base = dict(requested=2, original_fallback=1, pairs=[pair], **lanes)
    packed = dict(pairs=[dict(pair, samples=31, pages=2)] if enabled else [],
                  original_fallback_sources=[10], triangle_fallback_sources=[] if enabled else [source],
                  stale_rejections=[], reasons={} if enabled else {"disabled": 1},
                  **(lanes if enabled else {k: [] for k in lanes}))
    voxel = dict(requested=enabled, prepared=int(enabled), samples=31 if enabled else 0,
                 species={"tea": packed}, triangle_fallback=int(not enabled), original_fallback=1,
                 stale_rejections=0, fallback="one pending", **{k+"_draws": int(enabled) for k in proof.PASSES})
    return dict(species={"tea": base}, sources=12, serial=12, slots=2, active_pairs=1,
                worker_lost=False, parked=False, requested=2, original_fallback=1, voxels=voxel)


def check(data, enabled=True, generations=None):
    return proof.register(data, enabled, {} if generations is None else generations, {})


class GroveTests(unittest.TestCase):
    def test_disabled_retains_original_and_paired_triangles(self):
        row = check(frame(False), False)
        self.assertEqual(row["species"]["tea"]["control_camera"], [4])
        self.assertEqual(row["counts"]["original_fallback"], 1)
        self.assertRaises(ValueError, check, frame(), False)

    def test_generation_cannot_change_owner_until_retired(self):
        slots = {}
        check(frame(), generations=slots)
        self.assertRaises(ValueError, check, frame(source=3), True, slots)
        row = check(frame(source=3, gen=11), generations=slots)
        self.assertEqual(row["species"]["tea"]["slots_changed"], 1)
        self.assertRaises(ValueError, check, frame(), True, slots)

    def test_no_partial_stale_duplicate_or_overlapping_ownership(self):
        for name, data in (("camera_sources", [4, 4]), ("c0_sources", [1]),
                           ("virtual_page_sources", []), ("velocity_sources", []),
                           ("original_fallback_sources", [4]), ("triangle_fallback_sources", [4]),
                           ("stale_rejections", [4]), ("pairs", [])):
            with self.subTest(name=name):
                f = frame()
                f["voxels"]["species"]["tea"][name] = data
                self.assertRaises(ValueError, check, f)
        f = frame()
        f["voxels"]["species"]["tea"]["pairs"][0]["generation"] = 6
        self.assertRaises(ValueError, check, f)

    def test_velocity_requires_camera_history(self):
        f = frame()
        f["voxels"]["species"]["tea"]["pairs"][0]["history"] = False
        f["species"]["tea"]["pairs"][0]["history"] = False
        self.assertRaises(ValueError, check, f)

    def test_only_same_camera_owner_at_two_wind_clocks_counts(self):
        def pose(clock):
            return dict(wind=dict(active=True, amplitude=0.1, speed_norm=0.3, clock_s=clock),
                        on=check(frame()), off=check(frame(False), False))
        rows = [pose(0), pose(0)]
        self.assertEqual(proof.coverage(rows)["moving_species"], [])
        rows[1]["wind"]["clock_s"] = 1.25
        self.assertEqual(proof.coverage(rows)["moving_species"], ["tea"])
        self.assertEqual(proof.coverage(rows)["state"], "partial")
        rows[1]["off"]["species"]["tea"]["control_camera"] = [8]
        self.assertEqual(proof.coverage(rows)["moving_species"], [])

    def test_isolated_switch_and_prerequisites(self):
        args = "--shots cam --nanite-pages --nanite-lod --nanite-foliage --grove-trees --nanite-groves --sync-capture".split()
        self.assertEqual(proof.common(args+["--grove-voxels"], True),
                         proof.common(args+["--no-grove-voxels"], False))
        for flags in (args, args+["--grove-voxels", "--no-grove-voxels"],
                      args[:-1]+["--grove-voxels"]):
            self.assertRaises(ValueError, proof.common, flags, True)

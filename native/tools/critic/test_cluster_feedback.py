"""Synthetic positive and negative controls for camera evidence replay."""
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

import cluster_feedback as replay
import nanite_play as play


class Feedback(unittest.TestCase):
    def test_unculled_camera_separates_occluded_geometry_from_missing_owners(self):
        owners = dict(live_owners=1, reference_owners=1, live_only=0, reference_only=0)
        raw = dict(owners, live_pixels=6, reference_pixels=7, same_owner_depth=6, different_pixels=1)
        camera = dict(owners, same_at_depth=6, live_behind=0, reference_behind=1, live_in_front=0,
                      reference_in_front=0, different_behind=1, different_at_or_in_front=0,
                      different_depth_or_missing=0, equal_depth_different_owner=0, missing_in_front=0,
                      missing_at_tied_depth=0, unexpected=0, live_only_example=None, reference_only_example=None)
        receipt = dict(registered=3, lod_selected=2, selected_ranges=5, unsupported_ranges=1,
                       invalid=0, issued_overflow=False, extent=[5, 2], raw=raw, camera=camera, witness=None)
        runtime = dict(winner_comparison=dict(extent=[5, 2]))
        c = dict(nanite_pages=dict(runtime=runtime))
        winners = dict(hybrid_covered=6)
        self.assertIsNone(replay.camera_unculled(c, winners))
        runtime["unculled_reference"] = receipt
        self.assertEqual(replay.camera_unculled(c, winners)["hidden_differences"], 1)
        with self.assertRaisesRegex(ValueError, "hardware replay"):
            replay.camera_unculled(c, None)
        for patch in (dict(issued_overflow=True), dict(extent=[2, 5]), dict(raw=dict(raw, live_pixels=7)),
                      dict(camera=dict(camera, live_only=1)), dict(witness=dict(xy=[1, 2])),
                      dict(camera=dict(camera, different_behind=0, different_at_or_in_front=1,
                                       reference_behind=0, reference_in_front=1,
                                       different_depth_or_missing=1, missing_in_front=1))):
            runtime["unculled_reference"] = dict(receipt, **patch)
            with self.assertRaises(ValueError):
                replay.camera_unculled(c, winners)

    def test_hardware_replay_accounts_for_all_exact_winners_and_rejects_stale_or_missing_pixels(self):
        active = dict(state="measured", source_serial=2, submitted_serial=2, consumed_serial=2)
        runtime = dict(feedback=active)
        c = dict(submitted_serial=2, consumed_serial=2, nanite_pages=dict(runtime=runtime))
        self.assertIsNone(replay.camera_winners(c))
        w = dict(extent=[5, 2], issued_overflow=False, hybrid_covered=9, reference_covered=9,
                 missing=0, unexpected=0, invalid=0, face_mismatches=0, depth_bit_mismatches=0,
                 object_mismatches=0, material_mismatches=0, different_pixels=0, witness=None,
                 kit_stamp_mismatch=0, kit_incomplete_at_equal_depth=0,
                 tiny=dict(equal=1, nearer=1, behind=0), retained_hardware=dict(equal=6, nearer=1, behind=0),
                 kit_completed=dict(equal=2, nearer=1, behind=0))
        runtime["winner_comparison"] = w
        self.assertEqual(replay.camera_winners(c)["tiny_equal"], 1)
        for patch in (dict(material_mismatches=1), dict(missing=1), dict(issued_overflow=True),
                      dict(depth_bit_mismatches=1), dict(kit_stamp_mismatch=1),
                      dict(kit_completed=dict(equal=8, nearer=0, behind=0)),
                      dict(reference_covered=8), dict(witness=dict(xy=[1, 2]))):
            runtime["winner_comparison"] = dict(w, **patch)
            with self.assertRaises(ValueError):
                replay.camera_winners(c)
        runtime["winner_comparison"] = w
        active["source_serial"] = 1
        with self.assertRaisesRegex(ValueError, "stale camera"):
            replay.camera_winners(c)

    def material_camera(self):
        def depth(equal, nearer=0):
            return dict(equal=equal, nearer=nearer, behind=0)
        def row(n):
            return dict(visible=n+1, entered=n, completed=n, duplicate_entries=0, duplicate_returns=0,
                        replaced_before_entry=0, replaced_after_entry=0, wrong_owner=0,
                        stamped=depth(n, 1), returned=depth(n), stamp_mismatch=0, incomplete=0)
        tiny, retained = row(14), row(21)
        retained.update(visible=24, entered=22, completed=22, replaced_before_entry=1, replaced_after_entry=1)
        a = dict(tiny=tiny, retained_hardware=retained, kit_stamped=depth(2),
                 unstamped=depth(0), unstamped_tiny=0)
        w = dict(extent=[10, 5], issued_overflow=False, hybrid_covered=39, reference_covered=39,
                 missing=0, unexpected=0, invalid=0, face_mismatches=0, depth_bit_mismatches=0,
                 object_mismatches=0, material_mismatches=0, different_pixels=0, witness=None,
                 kit_stamp_mismatch=0, kit_incomplete_at_equal_depth=0, non_kit_material=a,
                 tiny=depth(14, 1), retained_hardware=depth(23, 1), kit_completed=depth(2))
        feedback = dict(state="measured", source_serial=2, submitted_serial=2, consumed_serial=2,
                        source_shading_active=True)
        runtime = dict(feedback=feedback, winner_comparison=w, tiny_samples=30, tiny_visible_samples=15,
                       hybrid_passes=2, raster_path="hybrid")
        c = dict(submitted_serial=2, consumed_serial=2, nanite_pages=dict(runtime=runtime))
        return c, runtime, a

    def bin_camera(self):
        c, runtime, audit = self.material_camera()
        w = runtime["winner_comparison"]
        # A late replacement before any call is harmless. A different owner
        # can also win a tie without overwriting the camera's stamped face.
        audit["retained_hardware"].update(visible=23, entered=21, completed=21, replaced_after_entry=0)
        kit = dict(entered=2, completed=2, duplicate_entries=0, duplicate_returns=0,
                   replaced_before_entry=0, replaced_after_entry=0, never_entered=0,
                   no_return=0, returned_without_paint=0, compute_compared=1,
                   paint_bit_mismatches=0, wrong_owner=0)
        route = dict(active=True, ownership_binding=True, fallback=None)
        runtime.update(city_bins=route, kit_paint_samples=dict(
            material=kit, visible=2, compute_reads=1, fragment_decodes=1))
        owners = dict(invalid=0, unstamped=0, unowned_entries=0, masked=0, masked_selected=0)
        for kind in ("kit", "tiny", "retained_hardware"):
            row = w["kit_completed"] if kind == "kit" else audit[kind]["returned"]
            owners[kind] = dict(selected=row.copy(), returned=row.copy())
        w["bin_owners"] = owners
        return dict(city_bin_draw=route.copy(), cluster_geometry=c), runtime, owners

    def test_opaque_bin_owners_distinguish_winner_lifetimes_and_ties(self):
        frame, runtime, owners = self.bin_camera()
        totals = replay.camera_bin_owners(frame)
        self.assertEqual((totals["selected"], totals["returned_equal"]), (37, 37))
        self.assertEqual(totals["replaced_before_entry"], 1)
        self.assertFalse(replay.bin_gaps(totals, 1))
        self.assertIn("opaque bin owners unavailable", replay.bin_gaps(totals, 2))
        row = runtime["winner_comparison"]["non_kit_material"]["retained_hardware"]
        row.update(visible=24, entered=22, completed=22, replaced_after_entry=1)
        gaps = replay.bin_gaps(replay.camera_bin_owners(frame), 1)
        self.assertIn("material entered before replacement", gaps)
        row.update(entered=21, completed=21, replaced_after_entry=0, visible=23)
        owners["retained_hardware"]["selected"]["equal"] -= 1
        owners["retained_hardware"]["returned"]["equal"] -= 1
        with self.assertRaisesRegex(ValueError, "unowned calls"):
            replay.camera_bin_owners(frame)
        owners["unowned_entries"] = 1
        self.assertIn("material returns outside selected bins", replay.bin_gaps(replay.camera_bin_owners(frame), 1))
        row.update(entered=20, completed=20)
        row["returned"]["equal"] -= 1
        owners["unowned_entries"] = 0
        self.assertFalse(replay.bin_gaps(replay.camera_bin_owners(frame), 1))

    def test_bin_owners_refuse_unmatched_receipts_and_malformed_counts(self):
        for key, value in (("active", False), ("ownership_binding", False), ("fallback", "VT")):
            frame, runtime, owners = self.bin_camera()
            frame["city_bin_draw"][key] = value
            with self.assertRaisesRegex(ValueError, "bound camera"):
                replay.camera_bin_owners(frame)
        frame, runtime, owners = self.bin_camera()
        runtime["city_bins"]["active"] = False
        with self.assertRaisesRegex(ValueError, "bound camera"):
            replay.camera_bin_owners(frame)
        runtime["city_bins"]["active"] = True
        runtime["feedback"]["source_serial"] -= 1
        with self.assertRaisesRegex(ValueError, "stale camera"):
            replay.camera_bin_owners(frame)
        for key, value in (("invalid", True), ("unstamped", 1), ("masked_selected", 1), ("masked", -1)):
            frame, runtime, owners = self.bin_camera()
            owners[key] = value
            with self.assertRaises(ValueError):
                replay.camera_bin_owners(frame)
        for key in ("selected", "returned"):
            frame, runtime, owners = self.bin_camera()
            owners["kit"][key]["equal"] += 1
            with self.assertRaisesRegex(ValueError, "unbalanced kit"):
                replay.camera_bin_owners(frame)
        frame, runtime, owners = self.bin_camera()
        m = runtime["kit_paint_samples"]
        m["visible"] += 1
        m["material"]["never_entered"] += 1
        with self.assertRaisesRegex(ValueError, "kit bin calls"):
            replay.camera_bin_owners(frame)

    def test_masked_hidden_or_missing_bin_calls_and_unavailable_controls_remain_partial(self):
        frame, runtime, owners = self.bin_camera()
        def gaps():
            return replay.bin_gaps(replay.camera_bin_owners(frame), 1)
        a = runtime["winner_comparison"]["non_kit_material"]
        row = a["tiny"]
        owners["tiny"]["selected"]["nearer"] = 1
        self.assertIn("selected bin faces without material returns", gaps())
        owners["tiny"]["returned"]["nearer"] = row["returned"]["nearer"] = 1
        row.update(entered=15, completed=15)
        self.assertIn("nearer post-city depth after material return", gaps())
        a["retained_hardware"]["stamped"]["nearer"] -= 1
        a["retained_hardware"]["visible"] -= 1
        a["unstamped"]["nearer"] = 1
        owners["masked"] = 1
        self.assertIn("masked winners outside opaque proof", gaps())
        del runtime["winner_comparison"]["bin_owners"]
        self.assertIn("opaque bin owners unavailable", gaps())
        frame["city_bin_draw"].update(active=False, ownership_binding=False, fallback="VT")
        self.assertEqual(replay.camera_bin_owners(frame)["fallback"], 1)
        del frame["city_bin_draw"]
        self.assertIn("missing active bin ownership binding", gaps())

    def test_tiny_coverage_attempts_are_not_material_calls(self):
        c, runtime, audit = self.material_camera()
        for passes in (2, 1):
            runtime.update(hybrid_passes=passes, tiny_samples=15 * passes)
            totals = replay.Counter()
            replay.camera_winners(c, totals)
            self.assertEqual(totals["tiny_coverage_attempts"], 15 * passes)
            self.assertEqual(totals["tiny_returned_equal"], 14)
            self.assertEqual(totals["retained_hardware_returned_equal"], 21)
            self.assertEqual(totals["retained_hardware_completed"], 22)
            self.assertFalse(replay.shade_gaps(totals, 1))
        runtime["tiny_samples"] = 14
        with self.assertRaisesRegex(ValueError, "invalid tiny coverage"):
            replay.camera_winners(c)

    def test_non_kit_rejects_duplicates_stale_owner_and_missing_or_replaced_calls(self):
        for kind in ("tiny", "retained_hardware"):
            for field in ("entered", "completed", "duplicate_entries", "duplicate_returns", "wrong_owner",
                          "stamp_mismatch", "incomplete", "replaced_before_entry", "replaced_after_entry"):
                with self.subTest(kind=kind, field=field):
                    c, runtime, audit = self.material_camera()
                    audit[kind][field] += 1
                    with self.assertRaises(ValueError):
                        replay.camera_winners(c)
        c, runtime, audit = self.material_camera()
        audit["unstamped"]["nearer"] = 1
        with self.assertRaisesRegex(ValueError, "stamp partition"):
            replay.camera_winners(c)
        audit["unstamped"]["nearer"] = 0
        audit["unstamped_tiny"] = 1
        with self.assertRaisesRegex(ValueError, "missing tiny stamp"):
            replay.camera_winners(c)
        audit["unstamped_tiny"] = 0
        runtime["feedback"]["source_shading_active"] = False
        with self.assertRaisesRegex(ValueError, "without active camera"):
            replay.camera_winners(c)
        runtime["feedback"]["source_shading_active"] = True
        runtime["feedback"]["source_serial"] = 1
        with self.assertRaisesRegex(ValueError, "stale camera"):
            replay.camera_winners(c)

    def test_unobserved_non_kit_shader_and_legacy_receipts_remain_partial(self):
        c, runtime, audit = self.material_camera()
        audit["tiny"]["returned"]["equal"] = 0
        audit["tiny"].update(entered=0, completed=0)
        totals = replay.Counter()
        replay.camera_winners(c, totals)
        self.assertIn("missing tiny non-kit return at camera depth", replay.shade_gaps(totals, 1))
        del runtime["winner_comparison"]["non_kit_material"]
        totals.clear()
        self.assertEqual(replay.camera_winners(c, totals)["tiny_equal"], 14)
        self.assertIn("non-kit material stamps unavailable", replay.shade_gaps(totals, 1))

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

    def test_mixed_sources_keep_kit_and_total_draws_distinct(self):
        # One streamed kit and a second bank over the same local topology.
        # Both contribute to scene counts, only the first to the kit tile.
        active = self.c["roster"]["active"]
        active[0]["source"] = "Kit"
        active.append(dict(active[0], bank=5, object=41, tile=17, source="Model"))
        self.c.update(objects=2, clusters=4, pages=2, visible=4, fine=2, coarse=2,
                      triangles=6, resident_pages=2, peak_resident_pages=2,
                      requested_pages=2, bytes_streamed=48)
        samples = self.c["visible_samples"]
        samples.extend([dict(s, id=s["id"] + 256, object=41) for s in samples])
        mesh = replay.load_roster(self.folder, self.c)
        replay.counters(self.c, mesh, {}, set())
        counts, mixed, n = replay.selections(self.c, mesh, lambda lo, hi: 1., set())
        self.assertEqual((counts["fine"], mixed, n), (2, {23, 41}, 4))
        self.c["kit_tiles"] = 2
        with self.assertRaisesRegex(ValueError, "tile roster"):
            replay.load_roster(self.folder, self.c)
        self.c.update(kit_tiles=1, kit_objects=2)
        with self.assertRaisesRegex(ValueError, "object roster"):
            replay.load_roster(self.folder, self.c)

    def test_missing_cook_keeps_bank_identity_and_count_checks(self):
        active = self.c["roster"]["active"]
        active[0].update(source="Landmark", cache=None)
        self.c.update(kit_objects=0, kit_tiles=0, kit_visible=0, kit_fine=0,
                      kit_triangles=0, kit_source_triangles=0, kit_parent_triangles=0)
        self.assertIsNone(replay.load_roster(self.folder, self.c))
        unsupported = set()
        replay.selections(self.c, None, None, unsupported)
        self.assertIn("draw replay", unsupported)
        self.c["kit_visible"] = 1
        with self.assertRaisesRegex(ValueError, "kit_visible"):
            replay.selections(self.c, None, None, set())
        self.c["kit_visible"] = 0
        self.c["visible_samples"][0]["object"] = 12
        with self.assertRaisesRegex(ValueError, "wrong bank object"):
            replay.selections(self.c, None, None, set())
        active.append(dict(active[0], bank=2, object=47, source="Building", first_serial=3))
        with self.assertRaisesRegex(ValueError, "future bank"):
            replay.load_roster(self.folder, self.c)
        active[1].update(first_serial=1, source="Unknown")
        with self.assertRaisesRegex(ValueError, "unknown bank source"):
            replay.load_roster(self.folder, self.c)
        active[1].pop("source")
        with self.assertRaisesRegex(ValueError, "unknown bank source"):
            replay.load_roster(self.folder, self.c)

    def test_sphere_at_world_offset_matches_gpu_and_keeps_camera_sensitivity(self):
        # A recorded near tangent whose x midpoint is between two f32 values.
        frame = dict(eye=[-5019., 101.09161376953125, 1136.5277099609375],
                     yaw_rad=.2214440256357193, pitch_rad=-.2691977918148041)
        doc = dict(sequence=dict(fov_deg=65))
        lo = [-5020.2216796875, 85.13549041748047, 1114.5828857421875]
        hi = [-4992.53955078125, 85.62281036376953, 1134.6954345703125]
        scale = replay.camera(doc, frame, 1080)(lo, hi, True)
        self.assertAlmostEqual(scale, 15441.2, delta=.1)
        frame["eye"][0] += .01
        shifted = replay.camera(doc, frame, 1080)(lo, hi, True)
        self.assertGreater(abs(shifted - scale), scale * 1e-4)

    def test_peak_replays_f32_millipixels_and_rejects_one_unit_drift(self):
        self.c["visible_samples"][0]["error_px"] = 127830.5
        self.c["max_error_px"] = 127830.496
        replay.selections(self.c, None, None, set())
        self.c["max_error_px"] += .001
        with self.assertRaisesRegex(ValueError, "peak error"):
            replay.selections(self.c, None, None, set())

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
        self.c["roster"]["active"][0]["clusters"] = 3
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


class PhysicalStream(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / ("clusters-" + "ab"*32 + ".pages")
        self.key = b"p"*32
        self.lo, self.hi = [-1., -1., -3.], [1., 1., -2.]
        self.write()

    def write(self, strip=True, offset=0):
        # One coarse triangle in the pinned roots and a two-face detail page.
        row = replay.CLUSTER.pack(*self.lo, 23, *self.hi, 2., 0, 3, offset, 6, 0, 0, 0, 0)
        roots = (struct.pack("<QH3B", 3, 3, 0, 2, 2) if strip
                 else struct.pack("<Q3I", 3, 0, 1, 2))
        page = struct.pack("<QH2B", 2, 2, 0, 6)
        digest = hashlib.sha256(struct.pack("<2I", 0, 3)).digest()
        directory = (struct.pack("<6Q", 4, 1, 8, 8, 12, 1) + row + roots
                     + struct.pack("<Q4I", 1, 0, 6, 0, 3)
                     + struct.pack("<QII32s", 1, len(page), 2, digest))
        tag = b"EOpage02" if strip else b"EOpage01"
        sha = hashlib.sha256((tag if strip else b"") + self.key + directory).digest()
        self.path.write_bytes(tag + self.key + struct.pack("<Q", len(directory)) + sha + directory + page)
        layout = dict(static_objects=1, static_clusters=1, static_pages=1, static_cache=self.key.hex(),
                      banks=0, active=[], sample_stride=1, cluster_capacity=1, page_capacity=1)
        reads = dict(directory_bytes=80+len(directory), stored_root_bytes=len(roots),
                     stored_page_bytes=len(page), active=True, uploaded_pages=1)
        cut = dict(supplier="physical_cache", verified_uploads_before_draw=1, pinned_triangles=0,
                   resident_leaf_detail_triangles=2, resident_child_triangles=0,
                   packed_resident_triangles=0, miss_fallback_triangles=0)
        feedback = dict(state="measured", source_serial=3, consumed_serial=3, submitted_serial=3)
        runtime = dict(fine_reads=reads, static_assembly=cut, feedback=feedback)
        sample = dict(id=0, object=23, level="fine", min=self.lo, max=self.hi, error_px=2.)
        self.c = dict(roster=layout, consumed_serial=3, submitted_serial=3, kit_objects=0, kit_tiles=0, objects=1, clusters=1, pages=1,
                      shared_geometry=True, nanite_pages=dict(runtime=runtime, applied=True, nanite_lod=True),
                      visible_samples=[sample], visible=1, fine=1, fallback=0, triangles=2,
                      source_triangles=2, requested_pages=1, kit_visible=0, kit_fine=0,
                      kit_triangles=0, kit_source_triangles=0)

    def test_static_replay_by_header_key_and_explicit_path(self):
        for strip in (True, False):
            self.write(strip=strip)
            mesh = replay.load_roster(self.folder, self.c)
            self.assertEqual(mesh, replay.load_roster(self.path, self.c))
            self.assertEqual((mesh.pinned, mesh.sizes), (12, [8]))
            unsupported = set()
            counts, _, n = replay.selections(self.c, mesh, lambda lo, hi, sphere: 1., unsupported)
            self.assertEqual((counts["fine"], n, unsupported), (1, 1, set()))
            self.c["nanite_pages"]["runtime"]["static_assembly"]["resident_leaf_detail_triangles"] = 0
            with self.assertRaisesRegex(ValueError, "wrong static assembly"):
                replay.selections(self.c, mesh, lambda lo, hi, sphere: 1., set())

    def bank(self, serial=2, exact=True):
        ident = dict(bank=3, tile=11, object=52, first_serial=serial, source="Model")
        lengths = [] if exact else [8]
        row = replay.CLUSTER.pack(*self.lo, 0, *self.hi, 0. if exact else 2.,
                                  0, 3, 0, 0 if exact else 6, replay.PINNED if exact else 0, 0, 0, 0)
        pinned = 4 if exact else 12
        digest = hashlib.sha256(row + struct.pack(f"<{len(lengths)+1}I", pinned, *lengths))
        self.c["roster"].update(banks=16, active=[dict(ident, clusters=1, pages=len(lengths))],
                                cluster_capacity=2049, page_capacity=209)
        sample = dict(id=385, object=52, level="pinned" if exact else "fine",
                      min=list(self.lo), max=list(self.hi), error_px=0. if exact else 2.)
        self.c["visible_samples"][1:] = [sample]
        self.c.update(objects=2, clusters=2, pages=1+len(lengths), visible=2, fine=1+len(lengths),
                      triangles=3+len(lengths), source_triangles=3+len(lengths), requested_pages=1+len(lengths),
                      bank_sources=[dict(ident, clusters_le=row.hex(), page_bytes=lengths,
                                         pinned_bytes=pinned, sha256=digest.hexdigest())])

    def test_material_counts_exclude_depth_rejections_and_replaced_winners(self):
        self.assertIsNone(replay.camera_material(self.c))
        audit = dict(entered=7, completed=7, duplicate_entries=0, duplicate_returns=0,
                     replaced_before_entry=1, replaced_after_entry=1, never_entered=3, no_return=0,
                     returned_without_paint=0, compute_compared=5, paint_bit_mismatches=0, wrong_owner=0)
        self.c["nanite_pages"]["runtime"]["kit_paint_samples"] = dict(
            visible=11, compute_reads=5, fragment_decodes=2, material=audit)
        self.assertEqual(replay.camera_material(self.c)["completed"], 7)
        for k in ("completed", "paint_bit_mismatches", "duplicate_entries", "duplicate_returns",
                  "wrong_owner", "compute_compared", "never_entered", "returned_without_paint"):
            audit[k] += 1
            with self.assertRaisesRegex(ValueError, "camera material"):
                replay.camera_material(self.c)
            audit[k] -= 1
        self.c["consumed_serial"] -= 1
        with self.assertRaisesRegex(ValueError, "stale material"):
            replay.camera_material(self.c)

    def test_mixed_bank_replay_includes_exact_and_paged_sources(self):
        history = {}
        for serial, exact in ((2, True), (3, False)):
            self.bank(serial, exact)
            mesh = replay.load_roster(self.folder, self.c, history)
            self.assertTrue(mesh.bank_replay)
            self.assertEqual(mesh.rows[385][12], replay.PINNED if exact else 40)
            self.c["bank_sources"] = []
            self.assertEqual(mesh, replay.load_roster(self.folder, self.c, history))
            _, _, n = replay.selections(self.c, mesh, lambda *args: 1., set())
            self.assertEqual(n, 1 if exact else 2)
            self.c["visible_samples"][1]["min"][0] -= 0.1
            with self.assertRaisesRegex(ValueError, "mismatched bounds"):
                replay.selections(self.c, mesh, lambda *args: 1., set())

    def test_reused_address_cannot_keep_an_old_source(self):
        self.bank()
        history = {}
        replay.load_roster(self.folder, self.c, history)
        with self.assertRaisesRegex(ValueError, "repeated bank"):
            replay.load_roster(self.folder, self.c, history)
        self.c["roster"]["active"][0]["first_serial"] = 3
        with self.assertRaisesRegex(ValueError, "stale or missing"):
            replay.load_roster(self.folder, self.c, history)
        self.c["bank_sources"] = []
        with self.assertRaisesRegex(ValueError, "stale or missing"):
            replay.load_roster(self.folder, self.c, history)
        del self.c["bank_sources"]
        self.assertFalse(replay.load_roster(self.folder, self.c, history).bank_replay)
        self.assertFalse(history)

    def test_internal_rejection_cannot_mark_one_sibling_inactive(self):
        self.c["clip_planes"] = [[1., 0., 0., 2.]] * 6
        row = replay.load_roster(self.folder, self.c)[0][0]
        mesh = ([row, row],)
        self.c["rejected_samples"] = [dict(id=1, object=row[3], reason="inactive object")]
        with self.assertRaisesRegex(ValueError, "inconsistent object route"):
            replay.camera_partition(self.c, mesh, set())
        self.c["visible_samples"] = []
        self.c["rejected_samples"].append(dict(id=0, object=row[3], reason="inactive object"))
        self.assertEqual(replay.camera_partition(self.c, mesh, set()), {"inactive object": 2})

    def parent_samples(self):
        self.c["clip_planes"] = [[1., 0., 0., 2.]] * 6
        row = replay.load_roster(self.folder, self.c)[0][0]
        self.c.update(parent_rejection_causes=True, visible_samples=[],
                      rejected_samples=[dict(id=i, object=row[3], reason="inactive object",
                                             parent_reason="occluded by HZB", min=self.lo, max=self.hi)
                                        for i in (0, 1)])
        return ([row, row],)

    def test_rejected_siblings_share_one_parent_decision(self):
        mesh = self.parent_samples()
        totals = replay.Counter()
        reasons = replay.camera_partition(self.c, mesh, set(), controls=["--no-cluster-hzb"],
                                           parent_totals=totals)
        self.assertEqual(reasons, {"inactive object": 2})
        self.assertEqual(totals, {"occluded by HZB": 1})
        with self.assertRaisesRegex(ValueError, "occlusion disabled"):
            replay.camera_partition(self.c, mesh, set(), controls=["--cluster-hzb", "--no-occlusion"])
        second = self.c["rejected_samples"][1]
        second.update(parent_reason="ordinary index range")
        with self.assertRaisesRegex(ValueError, "contradictory parent"):
            replay.camera_partition(self.c, mesh, set())
        second.update(parent_reason="occluded by HZB", max=[1., 2., -2.])
        with self.assertRaisesRegex(ValueError, "wrong rejected bounds"):
            replay.camera_partition(self.c, mesh, set())

    def test_missing_parent_storage_never_invents_a_rejection_cause(self):
        mesh = self.parent_samples()
        self.c["parent_rejection_causes"] = False
        with self.assertRaisesRegex(ValueError, "without parent diagnostics"):
            replay.camera_partition(self.c, mesh, set())
        for s in self.c["rejected_samples"]:
            s["parent_reason"] = "unknown"
        unsupported = set()
        replay.camera_partition(self.c, mesh, unsupported)
        self.assertIn("unavailable parent rejection cause", unsupported)

    def test_ordinary_control_keeps_unknown_parent_counts_without_diagnostics(self):
        mesh = self.parent_samples()
        self.c["roster"]["camera"] = False
        self.c["parent_rejection_causes"] = False
        for s in self.c["rejected_samples"]:
            s["parent_reason"] = "unknown"
        unsupported, totals = set(), replay.Counter()
        replay.camera_partition(self.c, mesh, unsupported, parent_totals=totals)
        self.assertEqual(totals, {"unknown": 1})
        self.assertFalse(unsupported)
        del self.c["parent_rejection_causes"]
        with self.assertRaisesRegex(ValueError, "missing parent diagnostics capability"):
            replay.camera_partition(self.c, mesh, unsupported)

    def test_cluster_size_and_cone_rejections_do_not_claim_parent_culling(self):
        mesh = self.parent_samples()
        for s in self.c["rejected_samples"]:
            s.update(reason="below pixel threshold", parent_reason=None)
        replay.camera_partition(self.c, mesh, set(), scale=lambda lo, hi: 0.4)
        with self.assertRaisesRegex(ValueError, "oversized"):
            replay.camera_partition(self.c, mesh, set(), scale=lambda lo, hi: 0.5)
        with self.assertRaisesRegex(ValueError, "screen cull disabled"):
            replay.camera_partition(self.c, mesh, set(), controls=["--no-screen-cull"])
        self.c["rejected_samples"][0]["reason"] = "backface cone"
        with self.assertRaisesRegex(ValueError, "cone test disabled"):
            replay.camera_partition(self.c, mesh, set(), controls=["--no-cluster-hzb"])
        self.c["rejected_samples"][0]["parent_reason"] = "occluded by HZB"
        with self.assertRaisesRegex(ValueError, "parent reason on active"):
            replay.camera_partition(self.c, mesh, set())

    def test_complete_pre_cull_set_survives_camera_turn(self):
        self.bank()
        mesh = replay.load_roster(self.folder, self.c)
        self.c["clip_planes"] = [[1., 0., 0., 2.]] * 6
        self.assertFalse(replay.camera_partition(self.c, mesh, set()))
        self.c["clip_planes"][0] = [-1., 0., 0., -2.]
        with self.assertRaisesRegex(ValueError, "frustum disagrees"):
            replay.camera_partition(self.c, mesh, set())
        visible = self.c.pop("visible_samples")
        self.c["rejected_samples"] = [dict(s, reason="outside frustum") for s in visible]
        self.assertEqual(replay.camera_partition(self.c, mesh, set()), {"outside frustum": 2})
        self.c["rejected_samples"].pop()
        with self.assertRaisesRegex(ValueError, "unaccounted camera"):
            replay.camera_partition(self.c, mesh, set())
        self.c["rejected_samples"] *= 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            replay.camera_partition(self.c, mesh, set())

    def test_bad_bank_extent_hash_and_draw_count(self):
        self.bank(exact=False)
        update = self.c["bank_sources"][0]
        update["page_bytes"] = [0]
        with self.assertRaisesRegex(ValueError, "bad bank source extent"):
            replay.load_roster(self.folder, self.c)
        update["page_bytes"] = [4]
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            replay.load_roster(self.folder, self.c)
        update["page_bytes"] = [8]
        mesh = replay.load_roster(self.folder, self.c)
        self.c["triangles"] += 1
        with self.assertRaisesRegex(ValueError, "triangle count mismatch"):
            replay.selections(self.c, mesh, lambda *args: 1., set())

    def test_old_camera_copy_cannot_prove_current_assembly(self):
        mesh = replay.load_roster(self.folder, self.c)
        self.c["nanite_pages"]["runtime"]["feedback"]["source_serial"] -= 1
        with self.assertRaisesRegex(ValueError, "stale static assembly"):
            replay.selections(self.c, mesh, lambda lo, hi, sphere: 1., set())

    def test_replaced_stream_and_wrong_directory_or_page_fail(self):
        replay.load_roster(self.path, self.c)
        original = self.path.read_bytes()
        for pos, reason in [(8, "stream identity"), (80, "directory digest"), (-1, "page digest")]:
            bad = bytearray(original)
            bad[pos] ^= 1
            self.path.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, reason):
                replay.load_roster(self.path, self.c)
        self.path.write_bytes(original + b"x")
        with self.assertRaisesRegex(ValueError, "file extent"):
            replay.load_roster(self.path, self.c)

    def test_invalid_address_and_duplicate_key_are_rejected(self):
        self.write(offset=1)
        with self.assertRaisesRegex(ValueError, "detail address"):
            replay.load_roster(self.path, self.c)
        self.write()
        (self.folder / "clusters-second.pages").write_bytes(self.path.read_bytes())
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            replay.load_roster(self.folder, self.c)

    def test_strip_edges_references_literals_and_bounds(self):
        encoded = struct.pack("<QH", 7, 10) + bytes([0, 2, 2, 224, 193, 230]) + struct.pack("<I", 500)
        decoded, end = replay.strip_words(encoded, 0, 7)
        self.assertEqual(end, len(encoded))
        self.assertEqual(struct.unpack("<7I", decoded), (0, 1, 2, 0, 2, 0, 500))
        for invalid in (192, 224, 230, 231):
            with self.assertRaisesRegex(ValueError, "invalid strip"):
                replay.strip_words(struct.pack("<QHB", 1, 1, invalid), 0, 1)
        with self.assertRaisesRegex(ValueError, "strip extent"):
            replay.strip_words(encoded, 0, 6)

    def test_perspective_lod_sphere_near_plane_and_tangent(self):
        camera = replay.camera({}, dict(eye=[0, 0, 0], forward=[0, 0, -1], fov_y_deg=90), 100)
        self.assertAlmostEqual(camera([-1, 0, -5], [1, 0, -5], True), 50/(4*(24/25)**.5))
        self.assertAlmostEqual(camera([-1, 0, -5], [1, 0, -5]), 10)
        self.assertEqual(camera([0, 0, 1], [0, 0, 2], True), float("inf"))


class EditorPlay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = Path(tmp.name) / "on", Path(tmp.name) / "off"
        for folder, active in ((self.on, True), (self.off, False)):
            folder.mkdir()
            args = ["--play", "--nanite-pages" if active else "--no-nanite-pages"]
            (folder / "inputs.json").write_text(json.dumps(dict(
                args=args, commits={"worktree": "a" * 40}, editor_check=True)))
            log = "Earth live READY\n"
            if active:
                log += "Nanite camera: 2 rigid UV0 cutout slots registered for hardware visibility\n"
            (folder / "result.log").write_text(log)
            trace = []
            for i, name in enumerate(play.VIEWS):
                frame = 40 + i * 10
                trace.append(dict(image=name, frame=frame + 2, revision="city",
                                  camera=dict(eye_m=[1, 2, 3], forward=[1, 0, 0], fov_y_deg=65),
                                  viewport=[64, 48]))
                feedback = dict(submitted_serial=frame, submitted_frame=frame,
                                submitted_revision="city", submitted_copy_skipped=False,
                                consumed_serial=frame - 1, state="measured",
                                source_frame=frame - 1, source_revision="city")
                pages = dict(applied=True, requested=True, nanite_lod=True,
                             displacement=dict(state="adaptive_patches", clustered=1,
                                               adaptive_charts=1, adaptive_patches=12),
                             runtime=dict(feedback=feedback, compressed_clusters=15,
                                          graph_partition=dict(state="active", parents=3),
                                          fine_reads=dict(active=True, uploaded_pages=2, completed=2,
                                                          directory_bytes=24, frame_bytes_read=64,
                                                          verified_bytes=128, peak_depth=2, queue_limit=2,
                                                          upload_limit=1, peak_uploads_per_update=1)),
                             coverage=dict(active_banks=dict(kit=2), frame=dict(visible=1)))
                n = dict(observed_frame=frame, observed_serial=frame, consumed_serial=frame - 1,
                         observed_revision="city", retired_through=0, source_shading_active=True,
                         tessellated_patches=8, tessellated_triangles=17,
                         visited=20, candidates=4, decoded=3, overflow=0, cross_page_selected=1,
                         static_assembly=dict(supplier="physical_cache", verified_uploads_before_draw=1,
                                              pinned_triangles=2, resident_child_triangles=7,
                                              resident_leaf_detail_triangles=0, miss_fallback_triangles=0,
                                              packed_resident_triangles=3),
                         visibility_input=9, shading_triangles=8, tiny_samples=6, tiny_visible_samples=4, tiny_triangles=1,
                         hardware_triangles=8, hybrid_passes=1, cutout_visible_samples=8, kit_paint_decodes=2,
                         kit_paint_samples=dict(visible=20, compute_reads=12, fragment_decodes=8, ordinary_decodes=5))
                row = dict(presented_frame=frame, presented_revision="city", revision="city", same_frame=True)
                activation = dict(revision="city", features={
                    "nanite-pages": dict(launch_request=active, resolved=active)})
                camera = dict(frames=frame, meshes=3, leaves=6, live_palette=dict(model=1, uploads=9, valid=True),
                              sample=dict(age=3, commands=2, instances=3, trimmed_commands=1,
                                          omitted_triangles=3, live_source_commands=2, live_omitted_triangles=3,
                                          live_bounds_commands=1, live_fallback_commands=1,
                                          palette_at_cull=dict(model=1, uploads=6, valid=True)))
                base = dict(nanite_pages=pages if active else None,
                            posed_page_cull=dict(skinned_camera=camera if active else None))
                doc = dict(earth_status=dict(row, rendering=dict(base, nanite_observation=n if active else None)),
                           earth_features=dict(row, rendering=dict(base, activation=activation)))
                (folder / (name + ".renderer.json")).write_text(json.dumps(doc))
            (folder / "editor.json").write_text(json.dumps(trace))

    def change(self, callback, folder=None):
        for path in (folder or self.on).glob("*.renderer.json"):
            data = json.loads(path.read_text())
            callback(data)
            path.write_text(json.dumps(data))

    def compare(self):
        return play.compare(self.on, self.off)

    def test_distinct_image_and_feedback_frames_and_off_control(self):
        report = self.compare()
        self.assertEqual(report["status"], "ACTIVITY_ONLY")
        row = report["enabled"]["views"]["01-play"]
        self.assertEqual((row["frame"], row["image_frame"], row["consumed"]["frame"]), (40, 42, 39))
        self.assertEqual(row["observation"]["paint"]["compute_reads"], 12)
        self.assertEqual(row["observation"]["cutout_visible_samples"], 8)
        self.assertEqual(report["disabled"]["views"]["01-play"]["pages"], "off")

    def test_registered_charts_without_emitted_indices_are_partial(self):
        key = "P-N10 adaptive camera indices"
        self.assertEqual(self.compare()["views_with_activity"][key], len(play.VIEWS))
        def change(**counts):
            self.change(lambda d: d["earth_status"]["rendering"]["nanite_observation"].update(counts))
        change(tessellated_patches=None, tessellated_triangles=None)
        self.assertIn(key, self.compare()["gaps"])
        change(tessellated_patches=0, tessellated_triangles=0)
        self.assertIn(key, self.compare()["gaps"])
        for impossible in (1, 9):
            change(tessellated_patches=2, tessellated_triangles=impossible)
            with self.assertRaisesRegex(ValueError, "adaptive topology"):
                self.compare()

    def test_live_cull_is_delayed_and_current_pose_cannot_fill_a_gap(self):
        bounds, omissions = "P-N15 delayed live bounds", "P-N15 delayed live omissions"
        report = self.compare()
        camera = report["enabled"]["views"]["01-play"]["skinned_camera"]
        self.assertEqual(camera["sample"]["palette_at_cull"]["uploads"], 6)
        self.assertEqual(report["views_with_activity"][omissions], len(play.VIEWS))
        def change(**counts):
            self.change(lambda d: d["earth_status"]["rendering"]["posed_page_cull"]["skinned_camera"]
                        ["sample"].update(counts))
        change(live_omitted_triangles=0)
        report = self.compare()
        self.assertIn(omissions, report["gaps"])
        self.assertNotIn(bounds, report["gaps"])
        change(palette_at_cull=None)
        self.assertIn(bounds, self.compare()["gaps"])
        change(palette_at_cull=dict(model=1, uploads=5, valid=False),
               live_bounds_commands=0, live_fallback_commands=2)
        self.assertIn(bounds, self.compare()["gaps"])
        change(live_bounds_commands=1)
        with self.assertRaisesRegex(ValueError, "fallback counts"):
            self.compare()
        change(live_fallback_commands=1)
        with self.assertRaisesRegex(ValueError, "invalid pose"):
            self.compare()

    def test_tiny_emission_without_winners_is_partial(self):
        self.assertEqual(self.compare()["views_with_activity"]["P-N07 hybrid winners"], len(play.VIEWS))
        self.change(lambda d: d["earth_status"]["rendering"]["nanite_observation"].pop("tiny_visible_samples"))
        report = self.compare()
        self.assertEqual(report["status"], "PARTIAL")
        self.assertIn("P-N07 hybrid winners", report["gaps"])
        self.assertNotIn("P-N07 hybrid samples", report["gaps"])
        self.change(lambda d: d["earth_status"]["rendering"]["nanite_observation"].update(tiny_visible_samples=0))
        self.assertIn("P-N07 hybrid winners", self.compare()["gaps"])
        self.change(lambda d: d["earth_status"]["rendering"]["nanite_observation"].update(tiny_visible_samples=7))
        with self.assertRaisesRegex(ValueError, "tiny winners"):
            self.compare()

    def test_resident_child_is_credited_without_a_fine_leaf(self):
        report = self.compare()
        row = report["enabled"]["views"]["01-play"]
        self.assertEqual(row["observation"]["static_assembly"]["resident_triangles"], 7)
        self.assertEqual(row["observation"]["static_assembly"]["verified_uploads_before_draw"], 1)
        self.assertEqual(row["reads"]["uploaded_pages"], 2)
        self.assertEqual(report["views_with_activity"]["P-N03 bounded verified page consumption"],
                         len(play.VIEWS))

    def test_pinned_decodes_and_uploads_alone_do_not_establish_consumption(self):
        def cold(doc):
            n = doc["earth_status"]["rendering"]["nanite_observation"]
            n["static_assembly"].update(verified_uploads_before_draw=0, resident_child_triangles=0,
                                        packed_resident_triangles=0, miss_fallback_triangles=2)
        self.change(cold)
        report = self.compare()
        self.assertEqual(report["status"], "PARTIAL")
        self.assertIn("P-N01 physical cache consumption", report["gaps"])
        self.assertIn("P-N03 bounded verified page consumption", report["gaps"])
        self.assertNotIn("P-N03 fine uploads", report["gaps"])

    def test_older_receipts_cannot_borrow_assembly_from_the_previous_frame(self):
        def old(doc):
            assembly = doc["earth_status"]["rendering"]["nanite_observation"].pop("static_assembly")
            for row in doc.values():
                runtime = row["rendering"]["nanite_pages"]["runtime"]
                runtime["static_assembly"] = assembly
                runtime["fine_reads"].pop("upload_limit")
                runtime["fine_reads"].pop("peak_uploads_per_update")
        self.change(old)
        report = self.compare()
        self.assertEqual(report["status"], "PARTIAL")
        self.assertIn("static camera page consumption unmeasured", report["gaps"])
        self.assertIsNone(report["enabled"]["views"]["01-play"]["observation"]["static_assembly"])

    def test_repacked_cache_can_supply_verified_indices_without_physical_directory(self):
        def repack(doc):
            n = doc["earth_status"]["rendering"]["nanite_observation"]
            n["static_assembly"].update(supplier="repacked_cache", resident_child_triangles=0,
                                        resident_leaf_detail_triangles=6)
            for row in doc.values():
                row["rendering"]["nanite_pages"]["runtime"]["fine_reads"].update(directory_bytes=0)
        self.change(repack)
        report = self.compare()
        self.assertIn("P-N01 physical cache consumption", report["gaps"])
        self.assertNotIn("P-N03 bounded verified page consumption", report["gaps"])

    def test_impossible_upload_queue_and_assembly_are_rejected(self):
        def invalid(doc, **counts):
            doc["earth_status"]["rendering"]["nanite_observation"]["static_assembly"].update(counts)
        self.change(lambda doc: invalid(doc, verified_uploads_before_draw=0))
        with self.assertRaisesRegex(ValueError, "prior verified uploads"):
            self.compare()
        self.change(lambda doc: invalid(doc, verified_uploads_before_draw=1, packed_resident_triangles=8))
        with self.assertRaisesRegex(ValueError, "assembly subsets"):
            self.compare()
        self.change(lambda doc: invalid(doc, packed_resident_triangles=2))
        def outside(doc, **counts):
            for row in doc.values():
                row["rendering"]["nanite_pages"]["runtime"]["fine_reads"].update(counts)
        self.change(lambda doc: outside(doc, peak_depth=3))
        with self.assertRaisesRegex(ValueError, "exceeds queue_limit"):
            self.compare()
        self.change(lambda doc: outside(doc, peak_depth=2, peak_uploads_per_update=2))
        with self.assertRaisesRegex(ValueError, "exceeds upload_limit"):
            self.compare()

    def test_zero_activity_and_absent_paint_are_not_credit(self):
        def clear(doc):
            n = doc["earth_status"]["rendering"]["nanite_observation"]
            n.pop("kit_paint_samples")
            n.update(cutout_visible_samples=0, decoded=0, visibility_input=0, shading_triangles=0)
        self.change(clear)
        report = self.compare()
        self.assertEqual(report["status"], "PARTIAL")
        self.assertEqual(report["enabled"]["registered_cutout_slots"], 2)
        self.assertIn("P-N08 UV0 mask winners", report["gaps"])
        self.assertIn("P-N09 paint consumers", report["gaps"])
        self.assertIn("no winning camera triangles", report["gaps"])

    def test_lagging_feedback_cannot_fill_a_missing_observation(self):
        def lag(doc):
            doc["earth_status"]["rendering"]["nanite_observation"] = None
            for row in doc.values():
                runtime = row["rendering"]["nanite_pages"]["runtime"]
                runtime.update(cutout_visible_samples=917, tessellated_patches=16, tessellated_triangles=64)
                feedback = runtime["feedback"]
                feedback.update(age_frames=1, source_serial=feedback["consumed_serial"], source_shading_active=True)
        self.change(lag)
        report = self.compare()
        view = report["enabled"]["views"]["01-play"]
        self.assertIsNone(view["observation"])
        self.assertEqual(view["consumed"]["delayed"]["cutout_visible_samples"], 917)
        self.assertEqual(view["consumed"]["delayed"]["tessellated_triangles"], 64)
        self.assertIn("P-N08 UV0 mask winners", report["gaps"])
        self.assertIn("P-N10 adaptive camera indices", report["gaps"])

    def test_corrupt_pending_copy_and_mismatched_feature_frame(self):
        self.change(lambda d: d["earth_status"]["rendering"]["nanite_observation"].update(observed_frame=5))
        with self.assertRaisesRegex(ValueError, "stale pending"):
            self.compare()
        self.change(lambda d: d["earth_features"].update(presented_frame=8))
        with self.assertRaisesRegex(ValueError, "different presented_frame"):
            self.compare()

    def test_consumed_copy_needs_same_revision_and_serial(self):
        def consume(doc):
            status = doc["earth_status"]
            sample = status["rendering"].pop("nanite_observation")
            for row in doc.values():
                runtime = row["rendering"]["nanite_pages"]["runtime"]
                runtime.update(sample)
                f = runtime["feedback"]
                f.update(source_frame=status["presented_frame"], age_frames=0, source_shading_active=True,
                         consumed_serial=f["submitted_serial"], source_serial=f["submitted_serial"])
        self.change(consume)
        view = self.compare()["enabled"]["views"]["01-play"]
        self.assertEqual(view["observation"]["source"], "consumed")
        self.assertEqual(view["observation"]["cutout_visible_samples"], 8)

    def test_reports_fallback_and_rejects_negative_samples(self):
        def fallback(doc):
            for row in doc.values():
                row["rendering"]["nanite_pages"].update(applied=False, fallback="layout unavailable")
        self.change(fallback)
        result = self.compare()
        self.assertEqual(result["status"], "PARTIAL")
        self.assertIn("layout unavailable", result["enabled"]["views"]["01-play"]["reasons"])
        self.change(lambda d: d["earth_status"]["rendering"]["nanite_observation"]
                    .update(cutout_visible_samples=-7))
        with self.assertRaisesRegex(ValueError, "invalid count"):
            self.compare()

    def test_off_control_must_be_disabled(self):
        self.change(lambda d: d["earth_features"]["rendering"]["activation"]["features"]
                    ["nanite-pages"].update(resolved=True), self.off)
        with self.assertRaisesRegex(ValueError, "still active"):
            self.compare()

    def test_invalid_gpu_after_ready_and_camera_mismatch(self):
        trace = self.off / "editor.json"
        entries = json.loads(trace.read_text())
        entries[0]["camera"]["eye_m"][0] += 1
        trace.write_text(json.dumps(entries))
        with self.assertRaisesRegex(ValueError, "different editor cameras"):
            self.compare()
        (self.off / "result.log").write_text("Earth live READY\n[DEV:GPU][ERR] wgpu uncaptured error\n")
        with self.assertRaisesRegex(ValueError, "invalid renderer"):
            self.compare()


if __name__ == "__main__":
    unittest.main()

"""Matched native clip fixtures with small remapped D16 page interiors."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.earth_perf import virtual_depth as check
from tools.earth_perf.test_sun_casters import pair, receipt, save


TILE = 10
WIDTH = TILE*4
REQUEST = dict(kind="virtual_sun", view=0, start=6, end=12)
VP = [[int(i == j) for j in range(4)] for i in range(4)]


def schedule(root, requests):
    path = root / "capture/clip.json"
    spec, = json.loads(path.read_bytes())
    spec["secondary_layers"] = requests
    save(path, [spec])
    info = root / "inputs.json"
    meta = json.loads(info.read_bytes())
    meta["camera"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    save(info, meta)


def frame(doc):
    return doc["frames"][1]


def layer(doc):
    return frame(doc)["secondary_layers"][0]


def fixture(root, posed):
    pair(root, "culled" if posed else "full", name="cross")
    args = ["--cluster-view", "--bounded-draws", "--no-indirect-count"]
    meta = json.loads((root / "inputs.json").read_bytes())
    meta["args"].extend(args)
    save(root / "inputs.json", meta)
    schedule(root, [REQUEST])
    doc = json.loads((root / "cross.json").read_bytes())
    doc["command_line"][-2:-2] = args
    for item in doc["frames"]:
        t = item["sim_frame"]
        item["cluster_geometry"] = dict(submitted_serial=100+t, secondary_views=dict(frame=200+t))
        pages = item["virtual_shadow_maps"]
        pages.update(tile_px=TILE, atlas_bytes=2*WIDTH*WIDTH)
        table = pages["c0_table"]
        table.update(view_proj_columns=VP, forward=[0, 0, -1])
        if not posed:
            cells = table["cell_slots"]
            cells[0][0], cells[5][0] = cells[5][0], cells[0][0]
        receipt(pages, posed, over=False)
    pages = frame(doc)["virtual_shadow_maps"]
    table = pages["c0_table"]
    # The proof copy succeeds even if the ordinary delayed ring is full.
    table["feedback_recorded"] = False
    same = deepcopy(pages["caster_feedback"])
    same["serial"] = table["serial"]
    same["source_classes"]["static_redraw_mask"] = table["static_redraw_mask"]
    vsm = dict(layout="two_level", tile_px=TILE, border_px=4, table=table,
               overflow_mask=0, caster_feedback=same)
    image = dict(kind="virtual_sun", view=0, request=REQUEST, frame=206, serial=106, sim_frame=6,
                 width=WIDTH, height=WIDTH, clear_depth=1, depth_format="Depth16Unorm", reversed_z=False,
                 color_format=None, view_projection_columns=VP, vsm=vsm)
    # Deliberately different borders. Same world tile moves from slot 5 to slot 0.
    atlas = [33 if posed else 45] * WIDTH**2
    for slot in range(8):
        for dynamic in (0, 1):
            values = [65535]*4
            if slot == (0 if posed else 5):
                if dynamic:
                    values = [5, 65535, 40, 41] if posed else [65535, 600, 40, 46]
                else:
                    values = [100 if posed else 105, 200, 65535, 400]
            for i, code in enumerate(values):
                x = (slot % 4)*TILE + 4 + i%2
                y = (slot//4 + 2*dynamic)*TILE + 4 + i//2
                atlas[y*WIDTH+x] = code
    path = root / "cross/layer-0006-virtual_sun-0-depth.bin"
    data = struct.pack("<" + str(WIDTH**2) + "H", *atlas)
    path.write_bytes(data)
    image["depth"] = dict(file=path.name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    frame(doc)["secondary_layers"] = [image]
    save(root / "cross.json", doc)
    return json.loads((root / "cross.json").read_bytes())


def locked(root):
    meta = json.loads((root / "inputs.json").read_bytes())
    meta["args"].append("--capture-lock")
    save(root / "inputs.json", meta)
    doc = json.loads((root / "cross.json").read_bytes())
    doc["command_line"][-2:-2] = ["--capture-lock"]
    doc["agents"] = dict(on=False)
    doc["settle_at_start"] = dict(
        settled=True, stale_left=0, uploads_pending=0, kit_packs=[[5120, 2, 42]],
        street_packs=[[5671, 3, True]], kit_deferred=1, street_deferred=0,
        lock=dict(locked=True, flushed=True, rounds=12, stable_rounds=8,
                  stable_rounds_needed=8, pack_digest="1234567890abcdef"))
    for row in doc["frames"]:
        row.update(streaming_settled=True, uploads_pending=0, bytes_uploaded=2199480)
    save(root / "cross.json", doc)
    return doc


def locked_with_poses(root, enabled=True):
    doc = locked(root)
    if enabled:
        doc["agents"].update(on=True, ready=True, sync_capture=True, feed_late_steps=0,
                             pose_digest="fedcba9876543210")
    for row in doc["frames"]:
        row["agent_pose"] = (dict(state="submitted", count=1, feed_current=True,
                                  sim_time_s=row["sun_sim_time_s"],
                                  sha256=hashlib.sha256(bytes([row["frame"]])*64).hexdigest())
                             if enabled else dict(state="disabled"))
    save(root / "cross.json", doc)
    return doc


class VirtualSun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = [Path(tmp.name) / name for name in ("on", "off")]
        self.culled = fixture(self.on, True)
        self.full = fixture(self.off, False)

    def verify(self):
        return check.verify(self.on, self.off)

    def controls(self):
        ordinary = self.off.parent / "ordinary"
        pair(ordinary, "ordinary", name="cross")
        schedule(ordinary, [REQUEST])
        for role, root in enumerate((self.on, self.off, ordinary)):
            doc = json.loads((root / "cross.json").read_bytes())
            extra = ["--scene-light-capture", "--light-samples", "--rt-gi",
                     "--no-restir-di", "--no-dynamic-res"]
            if role == 2:
                extra[:0] = ["--cluster-view", "--bounded-draws", "--no-indirect-count"]
            meta = json.loads((root / "inputs.json").read_bytes())
            meta["args"].extend(extra)
            save(root / "inputs.json", meta)
            doc["command_line"][-2:-2] = extra
            if role == 0:
                pages = deepcopy(frame(doc)["virtual_shadow_maps"])
                receipt(pages, True, over=True)
                same = pages["caster_feedback"]
                same["serial"] = pages["c0_table"]["serial"]
                same["source_classes"]["static_redraw_mask"] = 255
                layer(doc)["vsm"].update(overflow_mask=1, caster_feedback=same)
            for item in doc["frames"]:
                tick = item["sim_frame"]
                item.setdefault("cluster_geometry", dict(submitted_serial=100+tick))
                tap = dict(state="no_inline_sun", candidates=1, full_xy=[0, 0])
                if tick == 6:
                    tap.update(state=["overflow_cascade", "page_address", "ordinary_cascade"][role],
                               depth=.4, normal_rgb10=1, response=[1, 0, 0, 0], world_m=[1.5, 0, -5],
                               geometric_normal=[0, 1, 0], fine_slot=[0, 5, None][role], coarse_slot=None,
                               overflow_mask=int(role == 0), rejected_mask=int(role == 0),
                               cascade_visibility=.3, mixed_visibility=.3, visibility=.3, sun_strength=1)
                    tap["class"] = "opaque"
                record = dict(state="recorded", size=[1, 1], capacity=8, scene_frame=tick+100, samples=[tap])
                item["light_samples"] = dict(frame=tick+100, uv=[[.5, .5]], sun_receivers=record,
                    layers=dict(normal=dict(patches=[dict(pixel=[0, 0], rgba=[1/1023, 0, 0, 2/3])]),
                                diffuse_factor=dict(patches=[dict(pixel=[0, 0], rgba=[1, 0, 0, 0])])))
            save(root / "cross.json", doc)
        return ordinary

    def test_requested_lock_matches_resident_and_deferred_packs_in_all_three_controls(self):
        ordinary = self.controls()
        for root in (self.on, self.off, ordinary):
            doc = locked(root)
        report = check.verify(self.on, self.off, ordinary=ordinary)
        self.assertEqual(report["capture_locks"]["cross"], dict(
            pack_digest="1234567890abcdef", arms=3, saved_frames_per_arm=len(doc["frames"])))
        self.assertEqual(report["overflow_fallback"]["state"], "observed")
        for change in (
                lambda s: s["lock"].update(pack_digest="1234567890abcdee"),
                lambda s: s.update(kit_packs=[[5120, 2, 43]]),
                lambda s: s.update(street_packs=[[5671, 3, False]]),
                lambda s: s.update(kit_deferred=0)):
            changed = deepcopy(doc)
            change(changed["settle_at_start"])
            save(ordinary / "cross.json", changed)
            with self.assertRaisesRegex(ValueError, "different capture lock packs"):
                check.verify(self.on, self.off, ordinary=ordinary)

    def test_camera_phase_compares_actual_jitter_and_clock_even_between_depth_samples(self):
        arms = [locked_with_poses(root) for root in (self.on, self.off)]
        for doc in arms:
            for r in doc["frames"]:
                r["camera_phase"] = dict(period=8, frame=(7 + r["sim_frame"]) % 8, jitter_ndc=[0.001, 0.0])
        report = check.check_capture_lock(["--capture-lock"], arms)
        self.assertEqual(report["camera_phase"], dict(period=8, initial_phase=7, matched_draws=3))
        for mutate in (lambda r: r.pop("camera_phase"),
                       lambda r: r["camera_phase"].update(jitter_ndc=[0.0, 0.0]),
                       lambda r: r["camera_phase"].update(period=True),
                       lambda r: r["camera_phase"].update(frame=(r["camera_phase"]["frame"] + 1) % 8)):
            changed = deepcopy(arms)
            mutate(changed[1]["frames"][1])
            with self.assertRaisesRegex(ValueError, "camera phase"):
                check.check_capture_lock(["--capture-lock"], changed)

    def test_camera_phase_requires_ordinary_control_and_continuity_on_non_depth_ticks(self):
        ordinary = self.controls()
        roots = (self.on, self.off, ordinary)
        docs = [locked_with_poses(root) for root in roots]
        for root, doc in zip(roots, docs):
            for row in doc["frames"]:
                tick = row["sim_frame"]
                row["camera_phase"] = dict(period=16384, frame=65 + tick,
                                           jitter_ndc=[0.001, -0.00001 * tick])
            save(root / "cross.json", doc)

        report = check.verify(self.on, self.off, ordinary=ordinary)
        self.assertEqual(report["capture_locks"]["cross"]["camera_phase"],
                         dict(period=16384, initial_phase=65, matched_draws=3))
        self.assertEqual(report["overflow_fallback"]["state"], "observed")
        self.assertEqual([row["sim_frame"] for row in docs[0]["frames"] if row.get("secondary_layers")], [6])

        for index, mutate in ((0, lambda row: row.pop("camera_phase")),
                              (2, lambda row: row["camera_phase"].update(jitter_ndc=[0.0, 0.0]))):
            changed = deepcopy(docs[2])
            mutate(changed["frames"][index])
            save(ordinary / "cross.json", changed)
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "camera phase"):
                check.verify(self.on, self.off, ordinary=ordinary)

        # An extra update on every arm preserves pairwise equality but breaks the clip clock.
        for root, doc in zip(roots, docs):
            doc["frames"][-1]["camera_phase"]["frame"] += 1
            save(root / "cross.json", doc)
        with self.assertRaisesRegex(ValueError, "camera phase"):
            check.verify(self.on, self.off, ordinary=ordinary)

    def test_every_saved_agent_pose_matches_across_virtual_and_ordinary_controls(self):
        ordinary = self.controls()
        for root in (self.on, self.off, ordinary):
            doc = locked_with_poses(root)
        doc["agents"]["pose_digest"] = "0" * 16
        save(ordinary / "cross.json", doc)
        report = check.verify(self.on, self.off, ordinary=ordinary)
        poses = report["capture_locks"]["cross"]["agent_poses"]
        self.assertEqual(poses["state"], "submitted")
        self.assertFalse(poses["initial_poses_match"])
        self.assertEqual(poses["initial_pose_digests"][-1], "0" * 16)
        self.assertEqual(poses["matched_draws"], 3)
        self.assertNotIn("secondary_layers", doc["frames"][-1])
        for i, field, value in ((0, "count", 2), (1, "sha256", "b"*64), (2, "sim_time_s", .25)):
            changed = deepcopy(doc)
            row = changed["frames"][i]
            row["agent_pose"][field] = value
            if field == "sim_time_s":
                row["sun_sim_time_s"] = value
            save(ordinary / "cross.json", changed)
            with self.assertRaisesRegex(ValueError, f"different submitted agent poses at tick {i*6} arm 3"):
                check.verify(self.on, self.off, ordinary=ordinary)

    def test_matching_draws_do_not_excuse_late_or_unavailable_initial_placement(self):
        locked_with_poses(self.on)
        doc = locked_with_poses(self.off)
        for change in (dict(ready=False), dict(sync_capture=False), dict(feed_late_steps=1),
                       dict(feed_late_steps=False), dict(pose_digest="missing")):
            changed = deepcopy(doc)
            changed["agents"].update(change)
            save(self.off / "cross.json", changed)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "agent"):
                self.verify()

    def test_initial_placement_cannot_substitute_for_current_primary_uploads(self):
        for root in (self.on, self.off):
            doc = locked_with_poses(root)
            for row in doc["frames"]:
                row.pop("agent_pose")
            save(root / "cross.json", doc)
        with self.assertRaisesRegex(ValueError, "missing .*agent pose at tick 0"):
            self.verify()

    def test_identically_stale_or_malformed_agent_uploads_fail_even_without_a_depth_request(self):
        docs = [locked_with_poses(root) for root in (self.on, self.off)]
        for change in (
                dict(state="disabled"), dict(feed_current=1), dict(feed_current=False),
                dict(count=True), dict(count=-1), dict(count=0), dict(sha256="g"*64),
                dict(sha256="a"*63), dict(sha256=hashlib.sha256(b"").hexdigest()),
                dict(sim_time_s=True), dict(sim_time_s=.1), dict(sim_time_s=float("nan"))):
            for root, doc in zip((self.on, self.off), docs):
                changed = deepcopy(doc)
                changed["frames"][-1]["agent_pose"].update(change)
                save(root / "cross.json", changed)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "agent pose"):
                self.verify()

    def test_empty_street_requires_published_empty_bytes_and_an_advancing_clock(self):
        for root in (self.on, self.off):
            doc = locked_with_poses(root)
            for row in doc["frames"]:
                row["agent_pose"].update(count=0, sha256=hashlib.sha256(b"").hexdigest())
            save(root / "cross.json", doc)
        poses = self.verify()["capture_locks"]["cross"]["agent_poses"]
        self.assertTrue(poses["initial_poses_match"])
        self.assertEqual(poses["matched_draws"], 3)
        for root in (self.on, self.off):
            doc = json.loads((root / "cross.json").read_bytes())
            row = doc["frames"][1]
            row["agent_pose"]["sim_time_s"] = row["sun_sim_time_s"] = 0
            save(root / "cross.json", doc)
        with self.assertRaisesRegex(ValueError, "agent pose clock"):
            self.verify()

    def test_disabled_pose_needs_consistent_active_state_across_controls(self):
        locked_with_poses(self.on, False)
        full = locked_with_poses(self.off, False)
        poses = self.verify()["capture_locks"]["cross"]["agent_poses"]
        self.assertEqual(poses, dict(state="disabled", matched_draws=3))
        for change in (lambda d: d.pop("agents"), lambda d: d["agents"].update(on=0),
                       lambda d: d["agents"].update(on=True), lambda d: d["frames"][0].pop("agent_pose"),
                       lambda d: frame(d).update(agent_pose=None),
                       lambda d: frame(d)["agent_pose"].update(count=5)):
            changed = deepcopy(full)
            change(changed)
            save(self.off / "cross.json", changed)
            with self.assertRaisesRegex(ValueError, "agent"):
                self.verify()
        with self.assertRaisesRegex(ValueError, "agent state mismatch"):
            check.check_capture_lock(["--capture-lock", "--agents"], [full, full])

    def test_lock_must_have_flushed_settled_and_stayed_current(self):
        locked(self.on)
        full = locked(self.off)
        for change in (
                lambda s: s.pop("lock"),
                lambda s: s.pop("street_packs"),
                lambda s: s.update(kit_packs=[[5120, 2, True]]),
                lambda s: s.update(settled=False),
                lambda s: s.update(uploads_pending=1),
                lambda s: s.update(stale_left=1),
                lambda s: s["lock"].update(locked=False),
                lambda s: s["lock"].update(flushed=False),
                lambda s: s["lock"].update(stable_rounds=7),
                lambda s: s["lock"].update(pack_digest="01234")):
            changed = deepcopy(full)
            change(changed["settle_at_start"])
            save(self.off / "cross.json", changed)
            with self.assertRaisesRegex(ValueError, "capture lock"):
                self.verify()
        for index, changes in ((1, dict(uploads_pending=1)), (0, dict(streaming_settled=False)),
                               (1, dict(uploads_pending=False)), (1, dict(streaming_settled=None))):
            changed = deepcopy(full)
            changed["frames"][index].update(changes)
            save(self.off / "cross.json", changed)
            with self.assertRaisesRegex(ValueError, "lost streaming stability"):
                self.verify()

    def test_unlocked_crossing_does_not_require_a_fixed_set_of_resident_packs(self):
        frame(self.full).update(streaming_settled=False, uploads_pending=4)
        save(self.off / "cross.json", self.full)
        result = self.verify()
        self.assertNotIn("capture_locks", result)
        self.assertEqual(result["state"], "observed")

    def test_receiver_parity_does_not_replace_excluded_atlas_depth(self):
        result = check.verify(self.on, self.off, ordinary=self.controls())
        proof = result["overflow_fallback"]
        self.assertEqual(proof["state"], "observed")
        self.assertEqual(proof["totals"]["confirmed"], 1)
        self.assertEqual(proof["samples"][0]["rejected_mask"], 1)
        self.assertEqual(result["totals"]["compared_cells"], 7)
        self.assertEqual(result["state"], "partial")

    def test_missing_stale_wrong_slot_and_different_receiver_are_not_fallback(self):
        ordinary = self.controls()
        path = self.on / "cross.json"
        raw = json.loads(path.read_bytes())
        for field, changed in [("world_m", [1.5, 0, -6]), ("mixed_visibility", .9),
                               ("visibility", .1), ("sun_strength", .5)]:
            doc = deepcopy(raw)
            frame(doc)["light_samples"]["sun_receivers"]["samples"][0][field] = changed
            save(path, doc)
            out = check.verify(self.on, self.off, ordinary=ordinary)["overflow_fallback"]
            self.assertEqual(out["state"], "mismatch" if "visibility" in field else "unmeasured")
        doc = deepcopy(raw)
        del frame(doc)["light_samples"]["sun_receivers"]
        save(path, doc)
        self.assertEqual(check.verify(self.on, self.off, ordinary=ordinary)["overflow_fallback"]["state"],
                         "unmeasured")
        for corrupt in (
                lambda r: r.update(scene_frame=105),
                lambda r: r["samples"][0].update(overflow_mask=255),
                lambda r: r["samples"][0].update(candidates=9),
                lambda r: r["samples"][0].update(normal_rgb10=2),
                lambda r: r["samples"][0].update(coarse_slot=0, fine_slot=None),
                lambda r: r["samples"][0].update(fine_slot=None, rejected_mask=0)):
            doc = deepcopy(raw)
            corrupt(frame(doc)["light_samples"]["sun_receivers"])
            save(path, doc)
            with self.assertRaises(ValueError):
                check.verify(self.on, self.off, ordinary=ordinary)

    def test_replayed_samples_and_wrong_ordinary_controls_are_rejected(self):
        ordinary = self.controls()
        path = ordinary / "cross.json"
        raw = json.loads(path.read_bytes())
        doc = deepcopy(raw)
        for item in doc["frames"]:
            lights = item["light_samples"]
            lights["frame"] += 1
            lights["sun_receivers"]["scene_frame"] += 1
        save(path, doc)
        with self.assertRaisesRegex(ValueError, "stale sun frame"):
            check.verify(self.on, self.off, ordinary=ordinary)
        save(path, raw)
        with self.assertRaisesRegex(ValueError, "wrong ordinary"):
            check.verify(self.on, self.off, ordinary=self.on)

    def test_partial_overflow_or_no_actual_lookup_is_unmeasured(self):
        ordinary = self.controls()
        path = self.on / "cross.json"
        doc = json.loads(path.read_bytes())
        tap = frame(doc)["light_samples"]["sun_receivers"]["samples"][0]
        tap.update(fine_slot=None, rejected_mask=0, state="no_page_address")
        save(path, doc)
        out = check.verify(self.on, self.off, ordinary=ordinary)["overflow_fallback"]
        self.assertEqual(out["state"], "unmeasured")
        tap.update(fine_slot=0, coarse_slot=1, rejected_mask=1, state="partial_overflow")
        save(path, doc)
        frames = check.receiver_frames(doc)[1]
        proof = check.collect({"secondary_layers": [REQUEST]}, doc, True)[1]
        _, slots, _ = proof[("virtual_sun", 0, 6, 12)]
        del slots[next(cell for cell, slot in slots.items() if slot == 1)]
        slots[(1, 1, 1)] = 1
        with self.subTest("valid coarse lookup survives fine rejection"):
            references = json.loads((ordinary / "cross.json").read_bytes())
            totals, rows = check.fallback_pairs("cross", [doc, references, references], [proof, {}])
            self.assertEqual(frames[6]["samples"][0]["state"], "partial_overflow")
            self.assertEqual(totals["partial_overflow"], 1)
            self.assertFalse(rows)

    def test_remapped_slots_compare_interiors_in_both_halves(self):
        result = self.verify()
        self.assertEqual(result["state"], "observed")
        row, = result["clips"]["cross"]
        self.assertEqual(row["compared_cells"], 8)
        cell, = [c for c in row["cells"] if c["culled_slot"] == 0]
        self.assertEqual(cell["full_slot"], 5)
        static, posed = result["depth"]["static"], result["depth"]["posed"]
        self.assertEqual((static["pixels"], static["depth_changes"], static["silhouette_changes"]), (32, 1, 0))
        self.assertEqual((posed["pixels"], posed["nearer"], posed["gained"], posed["lost"]), (32, 1, 1, 1))
        self.assertEqual(cell["posed"]["max_abs_depth_delta"], 5/65535)

    def test_terrain_attribution_requires_an_exclusive_redraw_with_real_depth(self):
        # Old and new slot zero have different world cells. The full arm's
        # three covered samples in slot five have no fresh terrain command.
        result = self.verify()
        self.assertEqual(result["totals"]["culled_exclusive_terrain_pixels"], 0)
        for doc, folder in ((self.culled, self.on), (self.full, self.off)):
            src = layer(doc)["vsm"]["caster_feedback"]["source_classes"]
            src["static"]["single_range"] = dict(candidates=0, accepted=0, rejected=0)
            save(folder / "cross.json", doc)
        result = self.verify()
        row, = result["clips"]["cross"]
        on, = [c for c in row["cells"] if c["culled_slot"] == 0]
        off, = [c for c in row["cells"] if c["full_slot"] == 0]
        self.assertEqual(on["terrain_depth"]["culled"], dict(state="observed", pixels=3))
        self.assertEqual(off["terrain_depth"]["full"], dict(state="clear", pixels=0))
        self.assertEqual(result["totals"]["culled_exclusive_terrain_pixels"], 3)
        self.assertEqual(result["totals"]["full_exclusive_terrain_pixels"], 0)
        # A future source class must not silently inherit terrain ownership.
        src = layer(self.culled)["vsm"]["caster_feedback"]["source_classes"]
        src["static"]["unknown"] = dict(candidates=1, accepted=1, rejected=0)
        save(self.on / "cross.json", self.culled)
        self.assertEqual(self.verify()["totals"]["culled_exclusive_terrain_pixels"], 0)

    def test_same_submit_overflow_excludes_both_halves_without_borrowing_old_receipt(self):
        doc = self.culled
        pages = deepcopy(frame(doc)["virtual_shadow_maps"])
        receipt(pages, True, over=True)
        same = pages["caster_feedback"]
        same["serial"] = pages["c0_table"]["serial"]
        same["source_classes"]["static_redraw_mask"] = 255
        layer(doc)["vsm"].update(overflow_mask=1, caster_feedback=same)
        save(self.on / "cross.json", doc)
        result = self.verify()
        self.assertEqual(result["state"], "partial")
        self.assertEqual(result["totals"]["culled_overflows"], 1)
        self.assertEqual(result["totals"]["compared_cells"], 7)
        for counters in result["depth"].values():
            self.assertEqual((counters["pixels"], counters["both_clear"]), (28, 28))

    def test_missing_and_extra_cells_remain_distinct(self):
        doc = self.full
        table = frame(doc)["virtual_shadow_maps"]["c0_table"]
        table["cell_slots"][2][0] = 3
        meta = layer(doc)["vsm"]
        meta["table"] = deepcopy(table)
        meta["caster_feedback"]["source_classes"]["slot_cells"][2] = 3
        save(self.off / "cross.json", doc)
        row, = self.verify()["clips"]["cross"]
        self.assertEqual(row["compared_cells"], 7)
        self.assertEqual(len(row["missing_cells"]), 1)
        self.assertEqual(len(row["extra_cells"]), 1)
        self.assertNotEqual(row["missing_cells"], row["extra_cells"])

    def test_projection_difference_is_not_a_depth_comparison(self):
        doc = self.full
        image = layer(doc)
        image["view_projection_columns"][0][0] = 2
        image["vsm"]["table"]["view_proj_columns"][0][0] = 2
        frame(doc)["virtual_shadow_maps"]["c0_table"]["view_proj_columns"][0][0] = 2
        save(self.off / "cross.json", doc)
        result = self.verify()
        self.assertEqual(result["state"], "partial")
        self.assertFalse(result["totals"]["compared_cells"])

    def test_missing_unsupported_or_late_layer(self):
        doc = deepcopy(self.culled)
        del frame(doc)["secondary_layers"]
        save(self.on / "cross.json", doc)
        with self.assertRaisesRegex(ValueError, "unaccounted"):
            self.verify()
        doc["missing_secondary_layers"] = [REQUEST]
        save(self.on / "cross.json", doc)
        self.assertEqual(self.verify()["state"], "partial")
        for root, original in ((self.on, self.culled), (self.off, self.full)):
            early = dict(REQUEST, start=0)
            schedule(root, [early])
            layer(original)["request"] = early
            save(root / "cross.json", original)
        with self.assertRaisesRegex(ValueError, "late"):
            self.verify()

    def test_unavailable_data_corruption_and_unrelated_layers_cannot_pass(self):
        for path, value in (("depth.sha256", "0"*64), ("depth.bytes", 7), ("depth.file", "../image"),
                            ("serial", 206), ("frame", 106), ("sim_frame", 7), ("view", 1),
                            ("request.kind", "sun"), ("vsm.layout", "clipmap"), ("vsm.tile_px", 11),
                            ("vsm.border_px", 3), ("vsm.table.owner", 33), ("vsm.overflow_mask", 2),
                            ("vsm.caster_feedback.owner", 33), ("vsm.caster_feedback.serial", 14),
                            ("vsm.caster_feedback.source_classes.static_redraw_mask", 3),
                            ("depth_format", "Depth32Float"), ("reversed_z", True), ("clear_depth", 0)):
            doc = deepcopy(self.culled)
            obj = layer(doc)
            keys = path.split(".")
            for k in keys[:-1]:
                obj = obj[k]
            obj[keys[-1]] = value
            save(self.on / "cross.json", doc)
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.verify()

    def test_no_culling_fallback_remains_partial(self):
        src = layer(self.culled)["vsm"]["caster_feedback"]["source_classes"]
        src.update(prop_evaluated_mask=0, agent_evaluated_mask=0, agents=None, indexed_props=None)
        save(self.on / "cross.json", self.culled)
        result = self.verify()
        self.assertEqual(result["totals"]["compared_cells"], 8)
        self.assertEqual(result["totals"]["evaluated_cells"], 0)
        self.assertEqual(result["state"], "partial")

    def test_clipmap_with_other_scheduled_views_uses_all_six_levels(self):
        for folder, doc in ((self.on, self.culled), (self.off, self.full)):
            extra = dict(kind="sun", view=0, start=6, end=12)
            schedule(folder, [REQUEST, extra])
            doc["missing_secondary_layers"] = [extra]
            meta = json.loads((folder / "inputs.json").read_bytes())
            for args in (meta["args"], doc["command_line"]):
                args[args.index("--no-sun-clipmap")] = "--sun-clipmap"
                args[args.index("--no-keep-sun-pages")] = "--keep-sun-pages"
            save(folder / "inputs.json", meta)
            for row in doc["frames"]:
                vsm = row["virtual_shadow_maps"]
                table = vsm.pop("c0_table")
                vsm.update(layout="clipmap", clipmap_table=table)
                table.update(span_m=check.sun.SPANS["clipmap"], origin=[[-4,-4]]*6)
                table["cell_slots"][7][0] = 5*64 + 12
                receipt(vsm, folder == self.on, over=False)
            vsm = frame(doc)["virtual_shadow_maps"]
            image = layer(doc)["vsm"]
            image.update(layout="clipmap", table=vsm["clipmap_table"])
            source = image["caster_feedback"]["source_classes"]
            source.update(origin=image["table"]["origin"], span_m=image["table"]["span_m"])
            source["slot_cells"][7] = 5*64 + 12
            save(folder / "cross.json", doc)
        report = self.verify()
        self.assertEqual(report["state"], "observed")
        self.assertIn((5, 0, -3), [c["world_cell"] for c in report["clips"]["cross"][0]["cells"]])

    def test_different_source_epochs_and_discontinuous_clocks_are_not_compared(self):
        doc = deepcopy(self.full)
        image = layer(doc)
        image["vsm"]["table"]["source_epoch"] += 1
        frame(doc)["virtual_shadow_maps"]["c0_table"]["source_epoch"] += 1
        save(self.off / "cross.json", doc)
        self.assertIn("epochs", self.verify()["clips"]["cross"][0]["gap"])
        image["serial"] += 1
        frame(doc)["cluster_geometry"]["submitted_serial"] += 1
        save(self.off / "cross.json", doc)
        with self.assertRaisesRegex(ValueError, "discontinuous"):
            self.verify()

    def test_requires_bounded_match_and_frozen_release(self):
        for flag in ("--no-indirect-count", "--bounded-draws", "--cluster-view"):
            path = self.on / "inputs.json"
            original = path.read_bytes()
            meta = json.loads(original)
            meta["args"].remove(flag)
            save(path, meta)
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "bounded"):
                self.verify()
            path.write_bytes(original)
        self.full["build"]["exe_sha256"] = "c"*64
        save(self.off / "cross.json", self.full)
        with self.assertRaisesRegex(ValueError, "executable"):
            self.verify()


if __name__ == "__main__":
    unittest.main()

"""Exercise paired release clips through the same reader as the native captures."""
import json
from pathlib import Path
import tempfile
import unittest

from tools.tests.test_light_receipts import replace, save
from . import sun_casters as check
from .test_sun_reuse import render


def receipt(vsm, posed, over=True):
    table = vsm.get("clipmap_table") or vsm["c0_table"]
    table["feedback_recorded"] = True
    mask = int(over)
    vsm["last_overflow_pages"] = mask
    vsm["overflow_receipt"]["mask"] = mask

    def slots(candidates):
        return dict(candidates=candidates, accepted=candidates & ~mask, rejected=candidates & mask)

    src = {k: table[k] for k in ("origin", "eye", "span_m", "axes")}
    src.update(slot_cells=[c for c, _ in table["cell_slots"]], static_redraw_mask=3,
               static=dict(terrain=slots(3), lod_near=slots(2), lod_far=slots(2),
                           lod_reduced=slots(0), single_range=slots(1)),
               prop_evaluated_mask=255 if posed else 0, agent_evaluated_mask=255 if posed else 0,
               indexed_props=dict(c0_cutout_input=3, cutout=slots(3), opaque=slots(5)) if posed else None,
               agents=dict(c0_bounded_skinned_input=7, bounded_skinned=slots(5),
                           unbounded=slots(2)) if posed else None)
    vsm["caster_feedback"].update(source_classes=src, terrain_candidates=3, terrain_accepted=3 & ~mask,
                                  redraw_commands=[512+mask, 512] + [0]*6, cascade_fallback=mask)


def pair(folder, role, *, walk=False, name="fixed"):
    posed = role != "full"
    render(folder, "ordinary" if role == "ordinary" else "kept" if walk else "two_level", [name])
    path = folder / (name + ".json")
    doc = json.loads(path.read_bytes())
    extra = ["--no-rt-shadows", check.POSED[0 if posed else 1]]
    args = json.loads((folder / "inputs.json").read_bytes())["args"] + extra
    doc["command_line"][-2:-2] = extra
    plan = folder / "capture/clip.json"
    if walk:
        replace(plan, lambda specs: specs[0].update(player=dict(steps=[dict(do="walk")])))
        doc["settle_at_start"] = dict(settled=True)
    for i, row in enumerate(doc["frames"]):
        if walk:
            row.update(player=dict(mode="foot", body=True, feet=[i, 1, 0], step=0),
                       posed_page_cull=dict(asked=posed, active=posed))
        if role != "ordinary":
            receipt(row["virtual_shadow_maps"], posed)
    replace(folder / "inputs.json", lambda data: data.update(
        args=args, camera=dict(path="capture/clip.json", sha256=check.sun.clip.digest(plan.read_bytes()))))
    save(path, doc)


class CasterCheck(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.on, self.full, self.off = [self.root / name for name in ("culled", "full", "ordinary")]
        for path in (self.on, self.full, self.off):
            pair(path, path.name)

    def edit(self, fn, i=0, folder=None):
        replace((folder or self.on) / "fixed.json", lambda data: fn(data["frames"][i]["virtual_shadow_maps"]))

    def test_ordinary_control_must_use_matching_release_and_defaults(self):
        path = self.off / "fixed.json"
        replace(path, lambda doc: doc["command_line"].insert(1, "--additional-lighting"))
        with self.assertRaisesRegex(ValueError, "defaults"):
            check.verify(self.on, self.full, ordinary=self.off)
        replace(path, lambda doc: doc["command_line"].pop(1))
        replace(path, lambda doc: doc["build"].update(exe_sha256="d"*64))
        with self.assertRaisesRegex(ValueError, "executable"):
            check.verify(self.on, self.full, ordinary=self.off)

    def test_overflow_excludes_entire_slot_and_counts_only_commands(self):
        data = check.verify(self.on, self.full, ordinary=self.off)
        self.assertEqual(data["gaps"], [] if data["clips"][0]["comparisons"]["ordinary"]
                         ["mean_abs_rgb8"] is not None else ["pixel_comparison_needs_pillow"])
        self.assertEqual(data["depth_and_alpha"], "unmeasured")
        self.assertEqual(data["paired_slot_counts"]["over_cap_slots"], 2)
        runs = data["clips"][0]["runs"]
        a = runs["culled"]["frames"][1]["casters"]
        self.assertEqual((a["accepted_commands"], a["rejected_commands"]), (512, 513))
        self.assertEqual(a["source_serial"], a["draw_serial"] - 1)
        self.assertIsNone(a["source_sim_frame"])
        self.assertEqual(a["classes"]["terrain"], dict(candidates=2, accepted=1, rejected=1))
        self.assertEqual(a["classes"]["cutout"]["rejected"], 1)
        self.assertEqual(a["classes"]["bounded_skinned"]["accepted"], 1)
        self.assertNotIn("cutout", runs["full"]["frames"][1]["casters"]["classes"])
        self.assertEqual(runs["ordinary"]["fallback_frames"], {"disabled": 3})

    def test_exact_capacity_is_not_overflow_and_mask_input_alone_is_not_acceptance(self):
        def no_overflow(vsm):
            receipt(vsm, True, over=False)
            c = vsm["caster_feedback"]["source_classes"]
            c["indexed_props"]["cutout"] = c["static"]["lod_reduced"]
            c["static"]["lod_far"] = c["static"]["lod_reduced"]
            c.update(agents=None, agent_evaluated_mask=0)
        for i in range(3):
            self.edit(no_overflow, i)
        report = check.verify(self.on, self.full)
        self.assertEqual(report["state"], "partial")
        self.assertTrue({"no_over_cap_slots", "no_cutout", "no_bounded_skinned", "no_lod_far"}
                        .issubset(report["gaps"]))

    def test_physical_slots_and_window_origin_can_differ_for_the_same_world_cells(self):
        def remap(v):
            row = v["caster_feedback"]
            src = row["source_classes"]
            src["origin"][0][0] -= 1
            cells = [c + 1 for c in src["slot_cells"]]
            cells[0], cells[1] = cells[1], cells[0]
            src["slot_cells"] = cells
            row["redraw_commands"][:2] = [512, 513]
            v["overflow_receipt"]["mask"] = row["cascade_fallback"] = 2
            row["terrain_accepted"] = 1
            for group in src["static"].values():
                for key, value in group.items():
                    group[key] = (value & 1) << 1 | (value & 2) >> 1
        for i in (1, 2):
            self.edit(remap, i, self.full)
        data = check.verify(self.on, self.full, ordinary=self.off)
        clip = data["clips"][0]
        self.assertEqual(clip["paired_draws"], [6, 12])
        self.assertEqual(clip["unmatched_draws"], [])
        for kind in (*check.REQUIRED, "over_cap_slots"):
            self.assertEqual(data["paired_slot_counts"][kind], 2, kind)

    def test_different_control_cells_static_classes_or_counts_do_not_earn_credit(self):
        original = (self.full / "fixed.json").read_bytes()
        for field, change in (
                ("missing_full", lambda r, src: src["origin"][0].__setitem__(0, 8)),
                ("missing_full", lambda r, src: src["slot_cells"].__setitem__(0, 68)),
                ("redraw", lambda r, src: src.update(static_redraw_mask=7)),
                ("commands", lambda r, src: r["redraw_commands"].__setitem__(1, 511)),
                ("static", lambda r, src: src["static"]["lod_far"].update(candidates=0, accepted=0)),
                ("overflow", None)):
            with self.subTest(field=field, change=change):
                (self.full / "fixed.json").write_bytes(original)

                def substitute(v):
                    if change is None:
                        receipt(v, False, over=False)
                    else:
                        row = v["caster_feedback"]
                        change(row, row["source_classes"])
                for i in (1, 2):
                    self.edit(substitute, i, self.full)
                data = check.verify(self.on, self.full)
                self.assertIn("fixed:unmatched_caster_cells", data["gaps"])
                self.assertEqual(data["clips"][0]["paired_draws"], [])
                self.assertEqual(sum(data["paired_slot_counts"].values()), 0)
                self.assertEqual([m["sim_frame"] for m in data["clips"][0]["unmatched_draws"]], [6, 12])
                for mismatch in data["clips"][0]["unmatched_draws"]:
                    self.assertTrue(any(field in c["differences"] for c in mismatch["cells"]))

    def test_good_receipt_cannot_hide_a_static_mismatch_on_another_tick(self):
        self.edit(lambda v: v["caster_feedback"]["redraw_commands"].__setitem__(0, 514), 1, self.full)
        data = check.verify(self.on, self.full)
        self.assertEqual(data["state"], "partial")
        self.assertEqual(data["clips"][0]["paired_draws"], [12])
        self.assertIn("fixed:unmatched_caster_cells", data["gaps"])
        for kind in (*check.REQUIRED, "over_cap_slots"):
            self.assertEqual(data["paired_slot_counts"][kind], 1, kind)

    def test_unknown_static_classes_cannot_match_a_known_command(self):
        self.edit(lambda v: v["caster_feedback"]["source_classes"]["static"].update(
            unknown=dict(candidates=2, accepted=2, rejected=0)), 1, self.full)
        with self.assertRaisesRegex(ValueError, "unknown or missing static"):
            check.verify(self.on, self.full)

    def test_shared_overflow_only_draws_confirm_fallback_without_successful_casters(self):
        def all_rejected(v):
            v["last_overflow_pages"] = 8
            v["overflow_receipt"]["mask"] = 255
            row = v["caster_feedback"]
            row.update(cascade_fallback=255, redraw_commands=[513]*8, terrain_candidates=255, terrain_accepted=0)
            src = row["source_classes"]
            src["static_redraw_mask"] = 255
            src["static"]["terrain"]["candidates"] = 255
            for name in ("static", "indexed_props", "agents"):
                for group in (src[name] or {}).values():
                    if isinstance(group, dict):
                        group.update(accepted=0, rejected=group["candidates"])
        for folder in (self.on, self.full):
            for i in (1, 2):
                self.edit(all_rejected, i, folder)
        data = check.verify(self.on, self.full, ordinary=self.off)
        self.assertEqual(data["state"], "partial")
        self.assertEqual(data["clips"][0]["overflow_only_draws"], [6, 12])
        self.assertEqual(data["clips"][0]["paired_draws"], [])
        self.assertEqual(data["paired_slot_counts"]["over_cap_slots"], 16)
        for name in check.REQUIRED:
            self.assertIn("no_" + name, data["gaps"])
        # A second, successful route can cover commands alongside this fallback.
        a, b = self.root / "a", self.root / "b"
        pair(a, "culled", name="route")
        pair(b, "full", name="route")
        data = check.verify(self.on, self.full, also=[(a, b)])
        self.assertEqual(data["gaps"], [] if data["clips"][0]["comparisons"]["full"]
                         ["mean_abs_rgb8"] is not None else ["pixel_comparison_needs_pillow"])
        self.assertEqual(data["paired_slot_counts"]["terrain"], 2)
        self.assertEqual(data["paired_slot_counts"]["over_cap_slots"], 18)

    def test_effective_capture_lock_in_native_defaults_requires_evidence(self):
        for folder in (self.on, self.full):
            replace(folder / "fixed.json", lambda d: d["command_line"].insert(1, "--capture-lock"))
        with self.assertRaisesRegex(ValueError, "capture lock started"):
            check.verify(self.on, self.full)

    def test_lock_matches_packs_streaming_and_submitted_agents_including_ordinary(self):
        from tools.tests.test_virtual_depth import locked_with_poses

        a, b, off = [self.root / ("locked-" + role) for role in ("culled", "full", "ordinary")]
        for folder, role in zip((a, b, off), ("culled", "full", "ordinary")):
            pair(folder, role, name="cross")
            locked_with_poses(folder)
        data = check.verify(a, b, ordinary=off)
        lock = data["clips"][0]["capture_lock"]
        self.assertEqual(lock["arms"], 3)
        self.assertEqual(lock["agent_poses"]["matched_draws"], 3)
        for root, error, change in (
                (off, "different capture lock", lambda d: d["settle_at_start"]["lock"].update(pack_digest="a"*16)),
                (a, "did not hold", lambda d: d["settle_at_start"]["lock"].update(flushed=False)),
                (b, "lost streaming stability", lambda d: d["frames"][1].update(uploads_pending=1)),
                (off, "stale submitted", lambda d: d["frames"][1]["agent_pose"].update(feed_current=False))):
            with self.subTest(error=error):
                path = root / "cross.json"
                original = path.read_bytes()
                replace(path, change)
                with self.assertRaisesRegex(ValueError, error):
                    check.verify(a, b, ordinary=off)
                path.write_bytes(original)

    def test_tampered_command_or_fallback_is_invalid(self):
        for change in (
                lambda r: r["redraw_commands"].__setitem__(0, 512),
                lambda r: r.update(cascade_fallback=0),
                lambda r: r.update(terrain_accepted=3),
                lambda r: r["source_classes"]["indexed_props"]["cutout"].update(accepted=3),
                lambda r: r["source_classes"]["agents"].update(c0_bounded_skinned_input=0),
                lambda r: r["source_classes"]["static"]["lod_near"].update(candidates=7),
                lambda r: r["source_classes"].update(static_redraw_mask=1),
                lambda r: r["source_classes"].update(slot_cells=[0]*8),
                lambda r: r["source_classes"].update(agent_evaluated_mask=0),
                lambda r: r["source_classes"].pop("indexed_props")):
            with self.subTest(change=change):
                def edit(vsm):
                    receipt(vsm, True)
                    change(vsm["caster_feedback"])
                self.edit(edit)
                with self.assertRaises(ValueError):
                    check.verify(self.on, self.full)

    def test_missing_or_stale_feedback_cannot_pass(self):
        for i in range(3):
            self.edit(lambda v: v.update(caster_feedback=None, overflow_receipt=None,
                                         feedback_age=None, last_overflow_pages=0), i)
        report = check.verify(self.on, self.full)
        self.assertIn("fixed:culled:missing_feedback", report["gaps"])
        self.assertEqual(report["clips"][0]["paired_draws"], [])

    def test_stale_owner_is_invalid(self):
        self.edit(lambda v: v["caster_feedback"].update(owner=2))
        with self.assertRaisesRegex(ValueError, "stale"):
            check.verify(self.on, self.full)

    def test_receipt_matches_the_saved_source_not_the_current_slot_assignment(self):
        def delayed(v):
            v["feedback_age"] = 6
            v["overflow_receipt"]["serial"] = 9
            v["caster_feedback"]["serial"] = 9
        self.edit(delayed, 1)
        with self.assertRaisesRegex(ValueError, "differs from saved submission"):
            check.verify(self.on, self.full)

    def test_control_must_change_only_posed_lists(self):
        replace(self.full / "inputs.json", lambda data: data["args"].append("--no-nanite-city"))
        with self.assertRaisesRegex(ValueError, "unmatched full"):
            check.verify(self.on, self.full)

    def test_forced_shadow_switch_and_control_roles(self):
        with self.assertRaisesRegex(ValueError, "wrong full"):
            check.verify(self.on, self.on)
        replace(self.on / "inputs.json", lambda data: data["args"].append("--rt-shadows"))
        with self.assertRaisesRegex(ValueError, "wrong culled"):
            check.verify(self.on, self.full)

    def test_c0_reference_cannot_claim_a_page_list(self):
        self.edit(lambda v: receipt(v, True), folder=self.full)
        with self.assertRaisesRegex(ValueError, "evaluated|slot mask"):
            check.verify(self.on, self.full)

    def test_paired_walk_is_allowed_but_must_have_the_same_body(self):
        a, b = self.root / "walk", self.root / "walk-full"
        pair(a, "culled", walk=True, name="route")
        pair(b, "full", walk=True, name="route")
        result = check.verify(self.on, self.full, also=[(a, b)])
        self.assertEqual(result["clips"][1]["paired_draws"], [6, 12])
        replace(b / "route.json", lambda d: d["frames"][1]["player"].update(feet=[8, 0, 0]))
        with self.assertRaisesRegex(ValueError, "unmatched player"):
            check.verify(self.on, self.full, also=[(a, b)])

    def test_lagged_receipts_are_reported_but_different_sources_do_not_count(self):
        def older(v):
            v["feedback_age"] += 1
            v["overflow_receipt"]["serial"] -= 1
            v["caster_feedback"]["serial"] -= 1
        self.edit(older, 1)
        self.edit(lambda v: v["caster_feedback"]["source_classes"].update(eye=[0, 2, 0]), 2)
        data = check.verify(self.on, self.full)
        run = data["clips"][0]
        self.assertEqual(run["paired_draws"], [])
        self.assertEqual(run["runs"]["culled"]["frames"][1]["casters"]["over_cap_slots"], 1)
        self.assertIn("no_over_cap_slots", data["gaps"])

    def test_saved_source_requires_a_recorded_readback(self):
        def prior(v):
            v["feedback_age"] = 6
            v["overflow_receipt"].update(serial=9, mask=0)
            v["last_overflow_pages"] = 0
            c = v["caster_feedback"]
            c.update(serial=9, terrain_candidates=0, terrain_accepted=0,
                     redraw_commands=[0]*8, cascade_fallback=0)
            src = c["source_classes"]
            src.update(static_redraw_mask=0, indexed_props=None, agents=None,
                       prop_evaluated_mask=0, agent_evaluated_mask=0)
            for group in src["static"].values():
                group.update(candidates=0, accepted=0, rejected=0)
        self.edit(prior, 1)
        data = check.verify(self.on, self.full)
        frames = data["clips"][0]["runs"]["culled"]["frames"]
        self.assertEqual(frames[1]["casters"]["source_sim_frame"], 0)
        self.edit(lambda v: v["c0_table"].update(feedback_recorded=False))
        with self.assertRaisesRegex(ValueError, "saved submission"):
            check.verify(self.on, self.full)

    def test_changed_release_and_inactive_walk_are_rejected(self):
        a, b = self.root / "walk", self.root / "walk-full"
        pair(a, "culled", walk=True, name="route")
        pair(b, "full", walk=True, name="route")
        replace(a / "route.json", lambda data: data["frames"][0]["posed_page_cull"].update(active=False))
        with self.assertRaisesRegex(ValueError, "walk page lists"):
            check.verify(self.on, self.full, also=[(a, b)])
        replace(a / "inputs.json", lambda data: data.update(commits={"test": "b"*40}))
        with self.assertRaisesRegex(ValueError, "different release"):
            check.verify(self.on, self.full, also=[(a, b)])

    def test_no_double_credit_for_repeated_submission_or_clip(self):
        row = json.loads((self.on / "fixed.json").read_bytes())["frames"][0]
        reader = check.Receipts(True)
        self.assertEqual(reader(row)["state"], "recorded")
        self.assertEqual(reader(row)["state"], "repeated")
        with self.assertRaisesRegex(ValueError, "duplicate caster clip"):
            check.verify(self.on, self.full, also=[(self.on, self.full)])

"""Small synthetic sidecars for the native clip reader. No game or device needed."""

import copy
import unittest

import population as pop


def plan():
    keys = [{"t": t, "eye": [t, 2, 3], "look_at": [t, 1, 0]} for t in (0, 1)]
    return [dict(name=pop.name(n), walker_pool=n, walker_cap=n, seconds=1, fps=1,
                 fov=48, time_of_day=12.5, day_of_year=265, world_time_s=0,
                 sky="cirrus", weather="clear", keys=copy.deepcopy(keys)) for n in pop.LOADS]


def capture(n=10):
    path = pop.validate_plan(plan())
    rows = [
        dict(frame=i, simulation_step=i + 120, feed_publication=i + 300,
             simulated_walkers=n, feed_walker_slots=n, active_high_detail_poses=2,
             delayed_start_ms=0, gpu_backpressure_wait_ms=1, frame_work_to_submit_ms=9,
             frame_service_to_submit_ms=10, simulation_step_cpu_ms=2, simulation_step_wall_ms=1,
             agent_pump_ms=1, agent_feed_catchup_ms=2, feed_build_ms=1.8, live_pose_batch_ms=0.7)
        for i in pop.WINDOW
    ]
    timing = dict(mode="moving simulation and clip camera, readback excluded", samples=32, warmup=16,
                  gpu_ms=list(range(1, 33)), cpu_update_to_submit_ms=[2] * 32,
                  pass_names=["cull", "post"], gpu_serial_ms=[[1, i] for i in range(32)])
    for key in ("gpu", "cpu_update_to_submit"):
        stats = pop.summary(timing[key + "_ms"])
        stats["median"] = stats.pop("p50")
        timing[key + "_summary_ms"] = stats
    walkers = [dict(id=i, model=i % 2, scale=1, color=((i % 256) << 24) | (0xffffff - i % 2)) for i in range(n)]
    gpu = dict(
        hero_instances=2, camera_cull_people_instances=3,
        camera_nonempty_agent_indirect_draws=dict(opaque=8, transparent=5, people_opaque=2, people_transparent=1),
        hero_camera_direct_draw_calls=dict(forward_indexed=4, post_indexed=1, subsurface_mask_indexed=2,
                                           subsurface_resolve=1, velocity_indexed=2),
        people_camera_color_geometry_draws_excluding_strands=8,
        strand_color_draw_calls=dict(core=2, fringe=1, resolved=1, stacks=False),
        camera_walker_submissions=dict(indirect_walker_keys=[2, 3], hero_walker_keys=[0, 1],
                                       walker_keys=[0, 1, 2, 3], unique_walkers=4, pixel_visible_walkers=None),
    )
    receipt = dict(frame=47, exact=True, active=n, requested=n, available=n, selected=n, walker_slots=n,
                   feed_instances=n + 4, uploaded_instances=n + 6,
                   truncated=0, shortfall=0, walkers=walkers, gpu=gpu,
                   identity_counts=dict(uploaded_walker_keys=n, verified_source_heads=1, fitted_heads=2,
                                        model_and_palette_variants=2, walkers_without_source_receipt=0))
    memory = dict(process=dict(resident=1024, peak_resident=2048, private_bytes_or_physical_footprint=512),
                  gpu=dict(wgpu_allocated=None, wgpu_reserved=None, city_renderer_buffers_and_textures=0,
                           agent_buffers_and_textures=512, of_which_high_detail_actor_buffers_and_textures=128))
    crowd = dict(walker_cap=n, walker_pool=n, adapter=dict(name="device", backend="Dx12"),
                 dynamic_resolution=False, timestamps_supported=True, timing=timing,
                 readbacks_before_the_last_measured_frame=0, measured_frames=rows,
                 measured_population=dict(all_frames_exact_sim_population=True, all_frames_exact_walker_slots=True,
                                          advanced_one_fixed_step_per_sample=True,
                                          simulated_walkers_min=n, simulated_walkers_max=n),
                 measured_frame_draw_and_identity_receipt=receipt,
                 memory_bytes=dict(before_clip=memory, after_clip=copy.deepcopy(memory)))
    pipeline = dict(pipeline="full", fallback_reason=None,
                    metahuman_actor=dict(agents_enabled=True, hero_feature_bits=0x9bf, fit_sha256="fit",
                                         manifest_sha256="actor"),
                    metahuman_crowd=dict(manifest_sha256="crowd", members=[{"model": 1}]))
    return dict(
        mode="clip", name=pop.name(n), width=1920, height=1080, **pop.scene(path),
        sky_state_input=path["sky_state_input"], crowd=crowd,
        command_line=["eo-app", *pop.REQUIRED, "--render-scale", "1", "--resident-seed", "42"],
        build=dict(profile="release", commit="commit", exe_sha256="a" * 64),
        switches=dict(play_look=True, agents=True, people_motions=True, ground_plan_scale=1, look_digest="look"),
        agents=dict(ready=True, sync_capture=True, feed_late_steps=0, people_drawable=True,
                    people_source="metahuman", people_fallback=None),
        settle_at_start=dict(settled=True, stale_left=0, lock=dict(locked=True, flushed=True, pack_digest="pack")),
        rendering_at_clip_end=dict(agents=pipeline, planet=None, gpu_passes=dict(rt_gi=True)),
        sequence=dict(seconds=1, sim_fps=60, written_fps=1, written_frames=2,
                      keys=path["keys"], fov_deg=path["fov_deg"]),
        frames=[dict(sim_frame=i) for i in (0, 60)],
    )


class Population(unittest.TestCase):
    def test_controlled_plan_requires_distinct_pools_matched_moving_views_and_sparse_readbacks(self):
        for key, value in (("walker_pool", 640), ("fps", 10), ("fov", 60), ("seconds", 0.75)):
            clips = plan()
            clips[0][key] = value
            with self.assertRaises(ValueError):
                pop.validate_plan(clips)
        clips = plan()
        clips[2]["keys"][1]["eye"] = clips[2]["keys"][0]["eye"]
        with self.assertRaises(ValueError):
            pop.validate_plan(clips)

    def test_summary_keeps_identity_and_draw_counts_distinct(self):
        path = pop.validate_plan(plan())
        result = pop.compare([pop.report(capture(n), n, path) for n in pop.LOADS])
        self.assertTrue(result["valid"], [r["errors"] for r in result["runs"]])
        row = result["runs"][0]
        self.assertEqual(row["metrics"]["timing_ms"]["gpu_ms"]["p95"], 30)
        self.assertEqual(row["metrics"]["timing_ms"]["gpu_ms"]["p50"], 17)
        self.assertEqual(row["metrics"]["timing_ms"]["submit_interval_ms"]["n"], 31)
        self.assertAlmostEqual(row["metrics"]["timing_ms"]["submit_interval_ms"]["p95"], 1000 / 60)
        self.assertEqual(row["receipt"]["camera_submitted_unique_walkers"], 4)
        self.assertIsNone(row["receipt"]["pixel_visible_walkers"])
        self.assertEqual(row["receipt"]["identity_counts"]["wardrobe_codes"], 1)
        self.assertIn("10 | 32 | 10–10 | 10–10 | 2–2 | 10 | 4 | 10 | 1 | 2 | 1 | 2", pop.markdown(result))

    def test_missing_samples_are_null_and_zero_waits_remain_zero(self):
        data = capture()
        data["crowd"]["timing"] = None
        data["crowd"]["measured_frames"][0]["live_pose_batch_ms"] = None
        row = pop.report(data, 10)
        self.assertTrue(row["errors"])
        times = row["metrics"]["timing_ms"]
        self.assertIsNone(times["gpu_ms"])
        self.assertIsNone(times["live_pose_batch_ms"])
        self.assertEqual(times["delayed_start_ms"]["max"], 0)
        self.assertEqual(row["memory_bytes"]["after_clip"]["gpu"]["city_renderer_buffers_and_textures"], 0)

    def test_underfill_stale_feed_and_warmup_contamination_fail_even_with_positive_receipts(self):
        for key, value in (("simulated_walkers", 9), ("feed_walker_slots", 9), ("frame", 15),
                           ("simulation_step", 0), ("feed_publication", 0), ("frame_service_to_submit_ms", 1)):
            data = capture()
            data["crowd"]["measured_frames"][0][key] = value
            self.assertTrue(pop.report(data, 10)["errors"], key)
        data = capture()
        data["crowd"]["readbacks_before_the_last_measured_frame"] = 1
        self.assertIn("timed readbacks", pop.report(data, 10)["errors"])

    def test_zero_gpu_and_inconsistent_serial_passes_fail(self):
        data = capture()
        data["crowd"]["timing"]["gpu_ms"][0] = 0
        errors = pop.report(data, 10)["errors"]
        self.assertIn("zero gpu_ms sample", errors)
        self.assertIn("GPU serial passes do not reconcile with frame timestamps", errors)

    def test_duplicate_or_unuploaded_camera_keys_fail(self):
        for keys in ([1, 1], [1, 99]):
            data = capture()
            gpu = data["crowd"]["measured_frame_draw_and_identity_receipt"]["gpu"]
            gpu["camera_walker_submissions"]["hero_walker_keys"] = keys
            self.assertTrue(pop.report(data, 10)["errors"])
        gpu.pop("camera_walker_submissions")
        row = pop.report(data, 10)
        self.assertIsNone(row["receipt"]["camera_submitted_unique_walkers"])
        self.assertTrue(row["errors"])

    def test_reduced_lighting_and_mixed_builds_invalidate_comparison(self):
        data = capture()
        data["command_line"].remove("--people-shading")
        self.assertTrue(pop.report(data, 10)["errors"])
        data = capture()
        data["rendering_at_clip_end"]["agents"]["pipeline"] = "compact"
        self.assertTrue(pop.report(data, 10)["errors"])
        data = capture()
        data["rendering_at_clip_end"]["agents"]["metahuman_actor"]["hero_feature_bits"] &= ~32
        self.assertIn("inactive play-look hero features", pop.report(data, 10)["errors"])
        rows = [pop.report(capture(n), n) for n in pop.LOADS]
        rows[-1]["controls"]["executable_sha256"] = "b" * 64
        self.assertFalse(pop.compare(rows)["valid"])


    def test_reduced_world_is_separate_explicit_and_matched(self):
        rows = []
        for n in pop.LOADS:
            data = capture(n)
            data["command_line"] += ["--no-subway-art", "--no-load-tile-hold", "--stream-radius", "650"]
            self.assertTrue(pop.report(data, n)["errors"])
            rows.append(pop.report(data, n, reduced_world=True))
        result = pop.compare(rows)
        self.assertTrue(result["valid"], result["errors"])
        self.assertIn("Reduced world", pop.markdown(result))
        self.assertIn("--no-subway-art", pop.markdown(result))
        rows[-1]["controls"]["world"]["setup"]["--stream-radius"] = 220
        self.assertFalse(pop.compare(rows)["valid"])
        data["command_line"] += ["--no-structures"]
        rows[-1] = pop.report(data, 500, reduced_world=True)
        self.assertFalse(rows[-1]["errors"])
        self.assertFalse(pop.compare(rows)["valid"])

    def test_street_run_cannot_disable_render_passes_or_restore_omitted_features(self):
        for option in ("--no-people-eyes", "--no-realtime-gi", "--quality",
                       "--no-radiance-cache", "--no-subway-art", "--subway-art"):
            data = capture()
            data["command_line"] += ["--no-subway-art", option]
            self.assertTrue(pop.report(data, 10, reduced_world=True)["errors"], option)
        self.assertTrue(pop.report(capture(), 10, reduced_world=True)["errors"])

    def test_street_only_requires_the_declared_omissions_and_keeps_character_checks(self):
        rows = []
        flags = sorted(pop.STREET_ONLY)
        for n in pop.LOADS:
            data = capture(n)
            data["command_line"] += flags + ["--no-structures", "--no-load-tile-hold"]
            self.assertTrue(pop.report(data, n)["errors"])
            self.assertTrue(pop.report(data, n, reduced_world=True)["errors"])
            rows.append(pop.report(data, n, street_only=True))
        result = pop.compare(rows)
        self.assertTrue(result["valid"], rows[0]["errors"])
        self.assertIn("Street only", pop.markdown(result))
        self.assertTrue(all(f in pop.markdown(result) for f in flags))
        for option in ("--no-people-motion", "--no-sky", "--no-streets", "--no-ambient-volume",
                       "--cc0-res", "--models", "--no-water"):
            broken = copy.deepcopy(data)
            broken["command_line"].append(option)
            self.assertTrue(pop.report(broken, 500, street_only=True)["errors"], option)
        for missing in flags:
            broken = copy.deepcopy(data)
            broken["command_line"].remove(missing)
            self.assertTrue(pop.report(broken, 500, street_only=True)["errors"], missing)

    def test_mesh_decal_omission_requires_an_explicit_matched_profile(self):
        rows = []
        omitted = sorted(pop.STREET_ONLY) + ["--no-decals-by-cause"]
        for n in pop.LOADS:
            data = capture(n)
            data["command_line"] += omitted
            for profile in ({}, {"reduced_world": True}, {"street_only": True}):
                self.assertTrue(pop.report(data, n, **profile)["errors"])
            rows.append(pop.report(data, n, street_no_mesh_decals=True))
        result = pop.compare(rows)
        self.assertTrue(result["valid"], rows[0]["errors"])
        self.assertIn("Street without mesh decals", pop.markdown(result))
        self.assertIn("--no-decals-by-cause", pop.markdown(result))
        for flag in omitted:
            bad = copy.deepcopy(data)
            bad["command_line"].remove(flag)
            self.assertTrue(pop.report(bad, n, street_no_mesh_decals=True)["errors"])
        for flag in ("--decals-by-cause", "--no-decals-by-cause", "--no-streets", "--no-people-motion"):
            bad = copy.deepcopy(data)
            bad["command_line"].append(flag)
            self.assertTrue(pop.report(bad, n, street_no_mesh_decals=True)["errors"])
        data["command_line"].remove("--no-decals-by-cause")
        rows[-1] = pop.report(data, n, street_only=True)
        self.assertFalse(pop.compare(rows)["valid"])

    def test_memory_constrained_street_profiles(self):
        for profile, options in pop.STREET_MEMORY.items():
            rows = []
            omitted = sorted(pop.STREET_ONLY | {pop.MESH_DECALS_OFF} | options)
            for n in pop.LOADS:
                data = capture(n)
                data["command_line"] += omitted + ["--no-audio"]
                rows.append(pop.report(data, n, street_memory=profile))
                self.assertTrue(pop.report(data, n, street_no_mesh_decals=True)["errors"])
            result = pop.compare(rows)
            self.assertTrue(result["valid"], rows[0]["errors"])
            self.assertTrue(all(flag in pop.markdown(result) for flag in omitted))
            for required in omitted:
                broken = copy.deepcopy(data)
                broken["command_line"].remove(required)
                self.assertTrue(pop.report(broken, n, street_memory=profile)["errors"], required)
            for flag in ("--no-props2", "--no-shadows", "--no-streets", "--no-people-motion",
                         "--no-audio", "--audio", "--no-agents", "--no-people-lamps"):
                broken = copy.deepcopy(data)
                broken["command_line"].append(flag)
                self.assertTrue(pop.report(broken, n, street_memory=profile)["errors"], flag)
            data["command_line"].remove("--no-audio")
            changed = pop.report(data, n, street_memory=profile)
            self.assertFalse(changed["errors"])
            self.assertFalse(pop.compare(rows[:-1] + [changed])["valid"])

    def test_portrait_profile_checks_launch_runtime_and_draws(self):
        data = capture()
        self.assertTrue(pop.report(data, 10, require_portrait=True)["errors"])
        data["command_line"] += list(pop.PORTRAIT_FLAGS)
        pipe = data["rendering_at_clip_end"]["agents"]
        for state in (data["switches"], pipe):
            state.update(npc_live_motion=True, npc_realism=True)
        pipe["metahuman_actor"]["hero_feature_bits"] = pop.PORTRAIT_BITS
        pipe["people_wardrobe_upload"] = {"accepted": 2, "residents": []}
        row = pop.report(data, 10, require_portrait=True)
        self.assertFalse(row["errors"], row["errors"])
        self.assertEqual(row["receipt"]["hero_camera_walkers"], 2)
        for key in ("npc_live_motion", "npc_realism", "people_wardrobe_upload"):
            dropped = copy.deepcopy(data)
            dropped["rendering_at_clip_end"]["agents"].pop(key)
            self.assertTrue(pop.report(dropped, 10)["errors"], key)
        for bit in (10, 13, 14, 15, 16, 17):
            dropped = copy.deepcopy(data)
            dropped["rendering_at_clip_end"]["agents"]["metahuman_actor"]["hero_feature_bits"] ^= 1 << bit
            self.assertTrue(pop.report(dropped, 10)["errors"], bit)
        for flag in ("--human-proportions", "--resident-variants", "--people-portrait"):
            dropped = copy.deepcopy(data)
            dropped["command_line"].remove(flag)
            self.assertTrue(pop.report(dropped, 10, require_portrait=True)["errors"], flag)
        data["command_line"].append("--npc-behavior")
        self.assertTrue(pop.report(data, 10)["errors"])

    def test_strand_draws_add_to_geometry_only_for_measured_passes(self):
        data = capture()
        gpu = data["crowd"]["measured_frame_draw_and_identity_receipt"]["gpu"]
        row = pop.report(data, 10)
        self.assertEqual(row["receipt"]["people_color_commands"], 12)
        self.assertEqual(row["receipt"]["people_color_commands_excluding_strands"], 8)
        gpu["strand_color_draw_calls"]["stacks"] = True
        self.assertIsNone(pop.report(data, 10)["receipt"]["people_color_commands"])
        self.assertTrue(any("strand" in e for e in pop.report(data, 10, require_depth=True)["errors"]))
        gpu["strand_color_draw_calls"]["resolved"] = -1
        self.assertTrue(pop.report(data, 10)["errors"])
        gpu.pop("strand_color_draw_calls")
        self.assertIsNone(pop.report(data, 10)["receipt"]["people_color_commands"])

    def test_opaque_depth_measurement_distinguishes_missing_hidden_and_untested(self):
        data = capture()
        coverage = data["crowd"]["measured_frame_draw_and_identity_receipt"]["gpu"]["camera_walker_submissions"]
        self.assertIsNone(pop.report(data, 10)["receipt"]["opaque_camera_depth"])
        self.assertTrue(pop.report(data, 10, require_depth=True)["errors"])
        evidence = dict(method=pop.DEPTH_METHOD, viewport=[1920, 1080], queries=6, tested_walker_keys=[0, 1, 2],
                        tested_opaque_walkers=3, ordinary_visible_keys=[], hero_visible_keys=[],
                        visible_walker_keys=[], visible_opaque_walkers=0)
        coverage["opaque_depth_visibility"] = evidence
        row = pop.report(data, 10, require_depth=True)
        self.assertFalse(row["errors"])
        self.assertEqual(row["receipt"]["opaque_camera_depth"],
                         dict(tested=3, visible=0, ordinary=0, hero=0, untested=1, queries=6))
        evidence.update(ordinary_visible_keys=[2], hero_visible_keys=[1],
                        visible_walker_keys=[1, 2], visible_opaque_walkers=2)
        self.assertFalse(pop.report(data, 10, require_depth=True)["errors"])
        for key, value in (("method", "estimate"), ("viewport", [960, 540]), ("queries", 2),
                           ("tested_walker_keys", [1, 2, 9]), ("tested_opaque_walkers", 4),
                           ("hero_visible_keys", [2]), ("ordinary_visible_keys", [2, 2]),
                           ("visible_walker_keys", [1, 0]), ("visible_opaque_walkers", 3),
                           ("hero_visible_keys", [True]), ("visible_walker_keys", [1, 2, 2])):
            coverage["opaque_depth_visibility"] = dict(evidence, **{key: value})
            self.assertTrue(pop.report(data, 10)["errors"], key)
        coverage["opaque_depth_visibility"] = dict(evidence, tested_walker_keys=[], tested_opaque_walkers=0,
                                                   queries=0, visible_opaque_walkers=0, visible_walker_keys=[],
                                                   ordinary_visible_keys=[], hero_visible_keys=[])
        self.assertFalse(pop.report(data, 10)["errors"])
        self.assertTrue(pop.report(data, 10, require_depth=True)["errors"])

    def test_depth_paths_are_a_union_even_when_the_same_key_uses_both(self):
        data = capture()
        coverage = data["crowd"]["measured_frame_draw_and_identity_receipt"]["gpu"]["camera_walker_submissions"]
        coverage["indirect_walker_keys"].append(0)
        coverage["opaque_depth_visibility"] = dict(
            method=pop.DEPTH_METHOD, viewport=[1920, 1080], queries=6, tested_walker_keys=[0, 1, 2],
            tested_opaque_walkers=3, ordinary_visible_keys=[0], hero_visible_keys=[0],
            visible_walker_keys=[0], visible_opaque_walkers=1)
        row = pop.report(data, 10, require_depth=True)
        self.assertFalse(row["errors"])
        self.assertEqual(row["receipt"]["opaque_camera_depth"]["visible"], 1)
        self.assertIsNone(row["receipt"]["pixel_visible_walkers"])

    def test_pose_uploads_and_camera_walkers_are_separate(self):
        data = capture(50)
        data["crowd"]["measured_frames"][0]["active_high_detail_poses"] = 13
        self.assertTrue(pop.report(data, 50)["errors"])
        data = capture()
        gpu = data["crowd"]["measured_frame_draw_and_identity_receipt"]["gpu"]
        gpu["camera_walker_submissions"].update(hero_walker_keys=[], unique_walkers=2, walker_keys=[2, 3])
        self.assertTrue(pop.report(data, 10)["errors"])


if __name__ == "__main__":
    unittest.main()

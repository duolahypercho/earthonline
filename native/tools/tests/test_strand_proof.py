"""Negative cases for native strand receipt comparisons. No renderer required."""
import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import strand_proof as proof

COMMIT = "e" * 40
SIZE = [17, 13]
EXPECTED = (92, 39, 0)


def sample(enabled, *, away=False, steps=120, distance=1.25, side=22, frame=72, name="front", ordered=False):
    active = enabled and not away
    switches = ["--shots", "shots.json", "--play-look", "--sync-capture", "--capture-lock",
                "--restir-di", "--scene-light-capture", "--light-samples", "--devlogs",
                "--strand-stacks", "--strand-depth-order", "--people-live-pose", "--people-hd-head",
                "--people-hair-hq", "--metahuman-actor", "--lumen-screen-probes", "--lumen-surface-cache",
                "--strand-hair" if enabled else "--no-strand-hair"]
    if ordered:
        switches[switches.index("--strand-stacks")] = "--no-strand-stacks"
    flags = proof.HEAD | (proof.HAIR if enabled else 0)
    submitted = dict(status="submitted", requested=True, pipeline_attached=True, before=20, after=21, delta=1)
    disabled = dict(status="disabled", requested=False, pipeline_attached=False, before=None, after=None, delta=None)
    passes = {k: dict(submitted if k in ("surface_cache", "screen_probes") else disabled)
              for k in proof.lumen.PASSES}
    submissions = dict(shot_frame=72, same_view=True, regional=False, trace_scene_attached=True,
                       trace_camera_supported=True, trace_scene_live=True, passes=passes)
    none = dict(queries=0, attenuated=0, radiance_changed=0, max_loss=None)
    lane = dict(queries=40, attenuated=7, radiance_changed=5, max_loss=.5) if active else dict(none)
    cache = dict(generation=8, ready=True, observed=True, bound=True, frames=21,
                 lifecycle=dict(awaiting_sync=False, visibility=dict(visible=8)),
                 counters=dict(groom=dict(screen=none, traced=lane)))
    receivers = dict(shot_frame=72, awaiting_sync=False, card_generation=8, page_activity=dict(visible=8),
                     trace_submissions=dict(ray_gi=21))
    evidence = dict(status="recorded", shot_frame=72, regional=False, gi_trace=21,
                    draw_submissions=submissions, receivers=receivers, surface_cache=cache)
    hair = dict(active=active, scope="probe_rays_only", representation="visible_hero_four_light_space_slabs",
                fallback_reason=None if active else ("no_current_groom_or_probe_dispatch" if enabled
                                                     else "strand_hair_disabled"))
    gpu = dict(rt_gi=True, lumen_screen_probes=True, lumen_surface_cache=True, lumen_hair=hair,
               restir_receivers=dict(hair=dict(owner="material", reason="strand_lobe")))
    n = (3100 if distance < 6 else 1900) if active else 0
    upload = dict(slot=2, agent_index=9, pose_slot=4, joints=55, vertices=120, hd_head=True,
                  morphs=True, walker_id=92, position_scale=[0., 0., 0., 1.], scheduled_strands=n)
    tile = dict(source_frame=frame-2, stack_draws_ago=2, tile_capacity=6, tiles=4, recorded=43,
                blended=43, ordered_fallback=False)
    curve = dict(encoded=True, tile_side=8, frame=frame, latest_completed=tile)
    if ordered:
        curve = dict(encoded=False, reason="stack_pipeline_unavailable")
    encoded = dict(morph_skin=True, skin_cloth_indices=18, sss_mask_indices=12, measured_scalp=active)
    draw = dict(slot=2, model=39, agent_index=9, pose_slot=4, joints=55, complete_pose=True,
                pose_status="complete", body_in_frustum=True, head_in_frustum=True,
                pose_upload=dict(bone_sha256="a"*64 if steps == 120 else "e"*64, morph_sha256="b"*64),
                mesh_slice=[48, 120, 0, 9], encoded=encoded, scheduled_strands=n, reduced_live_mesh=False,
                head_world_m=[0., 1.6, 0.], head_distance_m=distance, position_scale=[0., 0., 0., 1.],
                curve_tiles=curve if active else None)
    member = dict(model=39, name="head", hair="source", base_vertex=48, uploaded=None if away else upload)
    actor = dict(agents_enabled=True, in_city_view=True, hero_feature_bits=flags, members=[member],
                 manifest_sha256="c"*64, fit_sha256="d"*64, portrait_draws=[] if away else [draw])
    rendering = dict(agents=dict(pipeline="full", fallback_reason=None, metahuman_actor=actor), gpu_passes=gpu)
    shot = dict(mode="shots", name=name, file=name+".png", command_line=switches,
                build=dict(commit=COMMIT, checkout_commit=COMMIT, exe_sha256="f"*64,
                           checkout_changed_tracked_files=0, profile="release"),
                input=dict(name=name, agent_steps=steps), blocked_view=None, eye_inside_building=None,
                agents=dict(on=True, ready=True, steps=steps, sim_time_s=(600+steps)/60, focus=[0, 1, 2],
                            sync_capture=True), time_of_day=10.5, weather="clear",
                resolved=dict(eye=[0, 1.6, 2], yaw_rad=0, pitch_rad=0, fov_y_deg=48),
                light_truth=dict(sun_drawn=dict(azimuth_deg=0, altitude_deg=40)),
                taa=dict(lumen_evidence=evidence, frames=72, fixed_frames=72),
                rendering_at_shot_end=rendering)
    if not away:
        shot["input"]["frame"] = dict(npc="portrait", portrait_slot=0, follow_eyes=True,
                                      side_deg=side, distance_m=distance)
        shot["framed"] = dict(npc="portrait", portrait_slot=0, walker_id=92, model=39,
                              found=True, clear_view=True, side_deg=side, distance_m=distance)
        shot["resolved_framed"] = dict(eye=[0., 1.6, distance], yaw_rad=0 if side == 22 else 3.14,
                                      pitch_rad=0)
        shot["taa"]["portrait_skin"] = dict(model=39, agent_index=9, slot=2, skin_visible=True)
    return shot


def actor(shot):
    return shot["rendering_at_shot_end"]["agents"]["metahuman_actor"]


def groom(shot):
    return shot["taa"]["lumen_evidence"]["surface_cache"]["counters"]["groom"]


def pixels(x=2.):
    return [x] * (SIZE[0]*SIZE[1])


def compare(on, off, expected=EXPECTED, *, ordered=None):
    views = []
    shots = [on, off]
    images = [pixels(), pixels(1.)]
    if ordered is not None:
        shots.append(ordered)
        images.append(pixels())
    for shot in shots:
        cam = {**shot["resolved"], **shot.get("resolved_framed", {})}
        views.append(dict(frame=72, camera=[*cam["eye"], cam["yaw_rad"], cam["pitch_rad"], 48],
                          time_of_day=10.5, weather="clear", name=shot["name"], size=SIZE))
    return proof.compare(shots, views, images, expected)


def write_run(folder, enabled, *, ordered=False):
    folder.mkdir()
    (folder / "capture").mkdir()
    inputs, checks = [], []
    for i, kwargs in enumerate([{}, dict(steps=132), dict(side=-98), dict(distance=6.75), dict(away=True)]):
        name, frame = f"pose{i}", 72*(i+1)
        shot = sample(enabled, name=name, frame=frame, ordered=ordered, **kwargs)
        inputs.append(shot["input"])
        checks.append(dict(name=name, frame=frame))
        grey = 2. if enabled else 1.
        stats = {k: grey for k in ("p01", "p10", "p50", "p90", "p99")}
        scene = dict(png=name+".png", source="17x13 Rgba16Float", frames_noted=frame,
                     cd_per_unit=1, luminance_cd_m2=dict(n=221, **stats))
        shot["taa"].update(scene_light=scene, feedback=dict(virtual_shadow_maps={}))
        shot["direct_lighting"] = dict(vsm={})
        (folder / (name+".scene.json")).write_text(json.dumps(scene))
        (folder / (name+".json")).write_text(json.dumps(shot))
        (folder / (name+".png")).write_bytes(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"+struct.pack(">II", *SIZE))
        (folder / (name+".scene.pfm")).write_bytes(b"PF\n17 13\n-1.0\n"+struct.pack("<f", grey)*663)
    data = json.dumps(inputs).encode()
    (folder / "capture/shots.json").write_bytes(data)
    meta = dict(reference=False, frames=72, poses=[s["name"] for s in inputs], probes="renderer defaults")
    plan = dict(camera=dict(path="capture/shots.json", sha256=proof.lights.digest(data)),
                args=shot["command_line"], commits=dict(local=COMMIT), light_check=meta)
    (folder / "inputs.json").write_text(json.dumps(plan))
    (folder / "light-check.json").write_text(json.dumps(checks))


class StrandProof(unittest.TestCase):
    def test_matched_release_files_and_changed_pose_receipt(self):
        # Exercise the native fixed-light plan, sidecar, PFM and pose readers.
        # Direct-illumination and shadow page accounting have their own suites.
        with tempfile.TemporaryDirectory() as root, patch.object(proof.lights, "pages"), \
                patch.object(proof.lights, "lighting"):
            a, b = Path(root)/"a", Path(root)/"b"
            write_run(a, True)
            write_run(b, False)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(proof.main([str(a), str(b), "--walker", "92", "--model", "39", "--slot", "0"]), 0)
            report = json.loads(out.getvalue())
            self.assertEqual(report["missing"], [])
            self.assertEqual(report["runs"][0]["poses"][0]["tiles"]["blended"], 43)
            p = b/"pose2.json"
            shot = json.loads(p.read_text())
            shot["resolved_framed"]["eye"][0] = 1
            p.write_text(json.dumps(shot))
            with self.assertRaisesRegex(ValueError, "camera"):
                proof.pair(a, b, EXPECTED)
            (b/"capture/shots.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "digest"):
                proof.pair(a, b, EXPECTED)

    def test_ordered_native_third_arm_and_mismatched_release_inputs(self):
        with tempfile.TemporaryDirectory() as root, patch.object(proof.lights, "pages"), \
                patch.object(proof.lights, "lighting"):
            a, b, c = (Path(root) / name for name in ("on", "off", "ordered"))
            write_run(a, True)
            write_run(b, False)
            write_run(c, True, ordered=True)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(proof.main([str(a), str(b), "--ordered", str(c), "--walker", "92",
                                             "--model", "39", "--slot", "0"]), 0)
            report = json.loads(out.getvalue())
            self.assertFalse(report["missing"])
            self.assertTrue(report["checks"]["ordered_probe_radiance"])
            rows = report["runs"][0]["poses"]
            self.assertEqual(rows[0]["ordered"]["route"], "ordered_without_stacks")
            self.assertEqual(rows[0]["ordered"]["strands"], rows[0]["strands"])
            self.assertEqual(rows[0]["ordered"]["difference"]["frame"]["changed"], 0)
            self.assertEqual(rows[-1]["ordered"]["route"], "away")
            self.assertIsNone(rows[-1]["ordered"]["difference"]["head"]["mean_abs_cd_m2"])
            with self.assertRaisesRegex(ValueError, "prerequisites"):
                proof.pair(a, b, EXPECTED, ordered=a)
            p = c / "inputs.json"
            source = p.read_bytes()
            for extra in ("--strand-stacks", "--no-strand-depth-order", "--other-light"):
                plan = json.loads(source)
                plan["args"].append(extra)
                p.write_text(json.dumps(plan))
                with self.subTest(extra=extra), self.assertRaises(ValueError):
                    proof.pair(a, b, EXPECTED, ordered=c)
            p.write_bytes(source)
            p = c / "pose2.json"
            source = p.read_bytes()
            for key in ("camera", "commit", "binary", "stacks", "hair", "order"):
                shot = json.loads(source)
                if key == "camera":
                    shot["resolved_framed"]["yaw_rad"] += 1
                elif key == "commit":
                    shot["build"]["checkout_commit"] = "0" * 40
                elif key == "binary":
                    shot["build"]["exe_sha256"] = "0" * 64
                else:
                    shot["command_line"].append(dict(stacks="--strand-stacks", hair="--no-strand-hair",
                                                       order="--no-strand-depth-order")[key])
                p.write_text(json.dumps(shot))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    proof.pair(a, b, EXPECTED, ordered=c)

    def test_ordered_requires_same_measured_groom_pose_and_material(self):
        for key in ("hair", "manifest", "walker", "bones", "morph", "strands", "skin", "mask", "lod", "light", "rays"):
            third = sample(True, ordered=True)
            cast = actor(third)
            member = cast["members"][0]
            draw = cast["portrait_draws"][0]
            if key == "hair":
                member["hair"] = "other"
            elif key == "manifest":
                cast["manifest_sha256"] = "1"*64
            elif key == "walker":
                member["uploaded"]["walker_id"] = third["framed"]["walker_id"] = 90
            elif key == "bones":
                draw["pose_upload"]["bone_sha256"] = "5"*64
            elif key == "morph":
                draw["pose_upload"]["morph_sha256"] = "5"*64
            elif key == "strands":
                draw["scheduled_strands"] = member["uploaded"]["scheduled_strands"] = 42
            elif key == "skin":
                draw["encoded"]["skin_cloth_indices"] += 2
            elif key == "mask":
                draw["encoded"]["sss_mask_indices"] += 1
            elif key == "lod":
                draw["lod"] = 2
            elif key == "light":
                third["rendering_at_shot_end"]["gpu_passes"]["restir_receivers"]["hair"]["owner"] = "raster"
            else:
                groom(third)["traced"] = groom(sample(False))["traced"]
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(sample(True), sample(False), ordered=third)

    def test_ordered_rejects_idle_stacks_overflow_and_missing_scalp(self):
        for curve in (None, {}, dict(encoded=False, reason="disabled"),
                      dict(encoded=True, reason="stack_pipeline_unavailable"),
                      dict(encoded=False, reason="stack_pipeline_unavailable", latest_completed={}),
                      dict(encoded=False, frame=71, latest_completed=None),
                      dict(encoded=False, latest_completed=dict(ordered_fallback=True)),
                      actor(sample(True))["portrait_draws"][0]["curve_tiles"]):
            third = sample(True, ordered=True)
            actor(third)["portrait_draws"][0]["curve_tiles"] = curve
            with self.subTest(curve=curve), self.assertRaises(ValueError):
                compare(sample(True), sample(False), ordered=third)
        third = sample(True, ordered=True)
        actor(third)["portrait_draws"][0]["encoded"]["measured_scalp"] = False
        with self.assertRaises(ValueError):
            compare(sample(True), sample(False), ordered=third)
        away = sample(True, ordered=True, away=True)
        actor(away)["portrait_draws"] = actor(sample(True, ordered=True))["portrait_draws"]
        with self.assertRaises(ValueError):
            compare(sample(True, away=True), sample(False, away=True), ordered=away)

    def test_ordered_crops_are_separate_from_probe_and_full_frame_differences(self):
        a, b, c = pixels(), pixels(1.), pixels()
        c[0] += 4
        c[SIZE[0] * 5 + 4] -= 1
        result = proof.ordered_differences([a, b, c], SIZE, (4, 5, 6, 7))
        self.assertEqual(result["frame"]["changed"], 2)
        self.assertEqual(result["head"], dict(pixels=4, changed=1, mean_abs_cd_m2=0.25, max_abs_cd_m2=1))
        self.assertEqual(result["outside_head"]["changed"], 1)
        self.assertEqual(result["outside_head"]["max_abs_cd_m2"], 4)
        self.assertEqual(result["head_vs_disabled_cd_m2"], 0.75)
        for image in (c[:-1], pixels(float("nan"))):
            with self.assertRaises(ValueError):
                proof.ordered_differences([a, b, image], SIZE)
        third = sample(True, ordered=True)
        groom(third)["traced"]["radiance_changed"] = 0
        row = compare(sample(True), sample(False), ordered=third)
        row["ordered"]["difference"]["head_vs_disabled_cd_m2"] = 0
        report = proof.coverage([dict(commit=COMMIT, poses=[row])])
        self.assertTrue({"ordered_probe_radiance", "ordered_head_change", "ordered_away"} <= set(report["missing"]))

    def test_same_static_view_does_not_establish_motion_distance_or_backlight(self):
        result = compare(sample(True), sample(False))
        report = proof.coverage([dict(commit=COMMIT, poses=[result, result])])
        self.assertEqual(set(report["missing"]), {"away_fallback", "changed_live_pose", "backlight",
                                                   "reduced_at_distance"})

    def test_wrong_person_pose_or_skin(self):
        for expected in ((91, 39, 0), (92, 38, 0), (92, 39, 1)):
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                compare(sample(True), sample(False), expected)
        for field in ("bone_sha256", "morph_sha256"):
            off = sample(False)
            actor(off)["portrait_draws"][0]["pose_upload"][field] = "3"*64
            with self.assertRaisesRegex(ValueError, "pose"):
                compare(sample(True), off)
        for change in (dict(walker_id=91), dict(agent_index=32), dict(joints=0),
                       dict(pose_slot=2), dict(scheduled_strands=0)):
            on = sample(True)
            actor(on)["members"][0]["uploaded"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(on, sample(False))
        for change in (dict(slot=0), dict(skin_visible=False), dict(agent_index=10), dict(model=38)):
            on = sample(True)
            on["taa"]["portrait_skin"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(on, sample(False))

    def test_no_depth_sample_never_counts_as_visible(self):
        on, off = sample(True), sample(False)
        for shot in (on, off):
            del shot["taa"]["portrait_skin"]
        result = compare(on, off)
        self.assertIn("visible_skin", proof.coverage([dict(commit=COMMIT, poses=[result])])["missing"])

    def test_rejects_old_empty_oversize_and_partially_blended_tiles(self):
        for change in (dict(tiles=0), dict(recorded=0), dict(tiles=7), dict(tile_capacity=20),
                       dict(blended=41), dict(source_frame=73), dict(source_frame=68), dict(tiles=True),
                       dict(ordered_fallback=True), dict(source_frame=0, stack_draws_ago=72),
                       dict(source_frame=72, stack_draws_ago=0)):
            on = sample(True)
            actor(on)["portrait_draws"][0]["curve_tiles"]["latest_completed"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(on, sample(False))

    def test_disabled_and_away_must_not_reuse_groom(self):
        off = sample(False)
        groom(off)["traced"] = groom(sample(True))["traced"]
        with self.assertRaisesRegex(ValueError, "groom rays"):
            compare(sample(True), off)
        away = sample(True, away=True)
        actor(away)["portrait_draws"] = actor(sample(True))["portrait_draws"]
        with self.assertRaisesRegex(ValueError, "stale portrait"):
            compare(away, sample(False, away=True))

    def test_groom_ray_counts_require_real_radiance_changes_and_material_owner(self):
        on = sample(True)
        groom(on)["traced"]["radiance_changed"] = 0
        result = compare(on, sample(False))
        self.assertIn("changed_probe_radiance", proof.coverage([dict(commit=COMMIT, poses=[result])])["missing"])
        for change in (dict(attenuated=3), dict(attenuated=41), dict(max_loss=1.0), dict(queries=-1)):
            on = sample(True)
            groom(on)["traced"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(on, sample(False))
        on = sample(True)
        on["rendering_at_shot_end"]["gpu_passes"]["restir_receivers"]["hair"]["owner"] = "raster"
        with self.assertRaisesRegex(ValueError, "material"):
            compare(on, sample(False))

    def test_rejects_old_gather_or_rendering_fallback(self):
        for changes in (dict(shot_frame=71), dict(awaiting_sync=True), dict(card_generation=4)):
            on = sample(True)
            on["taa"]["lumen_evidence"]["receivers"].update(changes)
            with self.assertRaisesRegex(ValueError, "stale"):
                compare(on, sample(False))
        for changes in (dict(ready=False), dict(bound=False), dict(frames=20)):
            on = sample(True)
            on["taa"]["lumen_evidence"]["surface_cache"].update(changes)
            with self.assertRaisesRegex(ValueError, "stale"):
                compare(on, sample(False))
        on = sample(True)
        on["rendering_at_shot_end"]["gpu_passes"]["lumen_hair"]["active"] = False
        with self.assertRaisesRegex(ValueError, "fallback"):
            compare(on, sample(False))


if __name__ == "__main__":
    unittest.main()

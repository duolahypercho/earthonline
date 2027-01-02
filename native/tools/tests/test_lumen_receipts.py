"""Check the two native receipt formats, including their different frame clocks."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from earth_perf import lumen_receipts as verify


def observation():
    # Same draw as live::Readback. One updater match and one GI gather match.
    submitted = dict(status="submitted", requested=True, pipeline_attached=True, before=30, after=31, delta=1)
    off = dict(status="disabled", requested=False, pipeline_attached=False, before=None, after=None, delta=None)
    passes = {k: dict(submitted) for k in ("screen_probes", "surface_cache", "radiosity", "radiance_cache")}
    passes.update({k: dict(off) for k in ("probe_visibility", "screen_trace_gi", "screen_trace_reflections",
        "reflections", "rt_reflection_trace", "rt_glass_trace", "rt_sun_shadow_trace")})
    draw = dict(shot_frame=72, same_view=True, regional=False, trace_scene_attached=True,
                trace_camera_supported=True, trace_scene_live=True, passes=passes)
    classes = {k: dict(captured_texels=0, lookups=0, matched=0, fallback=0)
               for k in ("static", "rigid", "skinned", "leaf", "posed_person", "other")}
    classes["static"].update(captured_texels=16, lookups=3, matched=2, fallback=1)
    bent = dict(pixel=[3, 4], normal=[0, 1, 0], bent_normal=[.6, .8, 0],
                residual=.4, relative_luma_loss=.2)
    correction = dict(schema="eo-gi-contact/1", receivers=5, stencil_fallback=1, ineligible=1,
                      clear=1, already_covered=1, corrected=1, bent=1, darkened=1, bounce_fallback=0,
                      mean_bend_deg=37., mean_relative_luma_loss=.2, mean_residual=.4, bent_sample=bent)
    counters = dict(valid_texels=16, invalid_texels=480, outside_depth=16, lookups=3,
                    matched=2, fallback=1, unsupported=0, unregistered=1, outside_bounds=0, no_coverage=0,
                    visibility=dict(reused_texels=200, retraced_texels=308, moving_queries=2, moving_overlaps=1),
                    multiview=dict(covered_texels=6, raster_hits=4, confirmed_hits=1, ray_fallbacks=1),
                    direct_lighting=dict(binned_tiles=3, unbinned_tiles=5, shared_word_reads=1,
                                         point_word_reads=2, prepared_words=3, stale_words=0),
                    coverage_by_class=classes, gi_contact=correction)
    cache = dict(ready=True, observed=True, bound=True, generation=4, frames=31, cards=2, side_texels=16,
                 lifecycle=dict(visibility=dict(active=True), awaiting_sync=False),
                 multiview=dict(active=True), mesh_cards=1, rigid_dynamic=0, supported_candidates=1,
                 population=dict(submitted=1, capacity=50, over_capacity=0, unavailable=0,
                                 leaf_instances=0, skinned_instances=0, skinned_admitted=0,
                                 shadow_leaf_twins=0, geometric_blades=0, admitted_blades=0,
                                 posed_figures_and_groves=0, invalid_bounds_or_unsupported=0),
                 registration_by_class={
                     kind: dict(submitted=int(kind == "static"), admitted=int(kind == "static"), fallback=0)
                     for kind in ("static", "rigid", "skinned", "leaf", "posed_people",
                                  "skinned_figures_and_groves", "other_or_invalid")})
    radio = dict(rays=32, cache_hits=6, sky_misses=24, uncached_hits=2, integrated=12,
                 temporal=dict(active=True, retained=1, new_or_dynamic=1, capture_changed=0, ray_changed=0))
    split = dict(cache_sum=[65536, 0], cache_y=[32768, 0], hardware_before_y=[65536, 0], hardware_residual_y=[0, 0])
    weights = dict(full=1, partial=0, cache_sum=1, cache_y=.5, hardware_before_y=1,
                   hardware_residual_y=0, q16_low_high=split, out_of_range=0)
    radiance = dict(rays=64, attempted=2, accepted=1, matched_cards=1, weights=weights,
                    reject=dict(unsupported=0, near=1, unavailable=0, projection=0, visibility_class=0,
                                blocked=0, outside=0, stale_motion=0, moving_owner=0),
                    refinement=dict(active=True, retained=3, moving=1, depth_or_backface=0, new_or_disabled=60))
    return dict(state="recorded", frame=72, regional=False, submissions=draw, revision=23, cards=cache,
                counters=counters, radiosity=radio, radiance=radiance, gi_card_matches=1,
                final_gather=dict(lite_receivers=0, lite_fallback=0, restir_receivers=4, restir_fallback=1))


def surfaces(*kinds):
    s = observation()
    cache, counters = s["cards"], s["counters"]
    reg, population = cache["registration_by_class"], cache["population"]
    # A pose proxy and a shadow-only twin are always fallback, even near the eye.
    reg["posed_people"].update(submitted=1, fallback=1)
    reg["leaf"].update(submitted=1, fallback=1)
    population.update(leaf_instances=1, shadow_leaf_twins=1, invalid_bounds_or_unsupported=1,
                      unavailable=2, submitted=3 + len(kinds))
    for kind in kinds:
        reg[kind].update(submitted=reg[kind]["submitted"] + 1, admitted=1)
        counters["coverage_by_class"][kind].update(captured_texels=1, lookups=2, matched=1, fallback=1)
    cache.update(mesh_cards=1 + len(kinds), supported_candidates=1 + len(kinds),
                 rigid_dynamic=int("rigid" in kinds))
    if "skinned" in kinds:
        population.update(skinned_instances=1, skinned_admitted=1)
    if "leaf" in kinds:
        population.update(leaf_instances=2, geometric_blades=1, admitted_blades=1)
    counters["coverage_by_class"]["static"]["captured_texels"] -= len(kinds)
    counters.update(lookups=3 + 2 * len(kinds), matched=2 + len(kinds),
                    fallback=1 + len(kinds), no_coverage=len(kinds))
    s["radiance"]["matched_cards"] += len(kinds)
    return s


def glass_layers():
    sample = dict(pixel=[1, 0], depth_m=[.5, .8], opaque_depth_m=1., mirror_m=[2., 3.],
                  selected_mirror_m=2., through=[.5, .25], combined_through=.125,
                  front_shift_px=[0., 1.], rear_shift_px=[1., 0.], backing_rgb=[1., 0., 0.],
                  straight_term_rgb=[.125, 0., 0.], resolved_term_rgb=[0., .125, 0.])
    double = dict(sample, exit_depth_m=[.6, .9], face_through=[1., .5, .5, .5])
    return dict(state="measured", size=[32, 18], no_writer=574, single=0, ordered=2, more_than_two=0,
                invalid_pair=0, mirror_selected=1, nonzero_slab_shift=2, changed_backing=2,
                ordered_sample=sample, changed_sample=sample, closed_slabs=1, double_shift=1,
                double_changed=1, double_changed_sample=double)


def frozen_surfaces(folder, enabled, crowd=("skinned",), *, glass=None):
    from earth_perf.light_receipts import digest

    def save(path, data):
        (folder / path).write_text(json.dumps(data))

    (folder / "capture").mkdir(parents=True, exist_ok=True)
    names = ["grove", "crowd"]
    poses = [dict(name=k) for k in names]
    save("capture/shots.json", poses)
    camera = "capture/shots.json"
    args = ["--shots", camera, "--play-look", "--scene-light-capture", "--light-samples",
            "--restir-di", "--rt-gi", "--lumen-surface-cache" if enabled else "--no-lumen-surface-cache"]
    if glass is not None:
        args.extend(["--rt-reflect", "--glass-rt", "--lumen-reflections",
                     "--glass-reproject" if glass else "--no-glass-reproject"])
    save("inputs.json", dict(args=args, commits={"native": "a"*40},
         camera=dict(path=camera, sha256=digest((folder / camera).read_bytes())),
         light_check=dict(reference=False, poses=names, frames=72, probes="renderer defaults")))
    checks = []
    for i, spec in enumerate(poses):
        name, frame = spec["name"], (i + 1)*72
        sample = surfaces("rigid", "leaf") if i == 0 else surfaces(*crowd)
        sample["radiance"].update(matched_cards=1, misses=63, backfaces=0)
        sample["gi_card_matches"] = sample["counters"]["matched"] - 1
        sample["counters"]["lookup_owners"] = {
            kind: dict(updater_lookups=int(kind=="static"), updater_matches=int(kind=="static"),
                       gi_lookups=row["lookups"]-int(kind=="static"), gi_matches=row["matched"]-int(kind=="static"))
            for kind, row in sample["counters"]["coverage_by_class"].items()
        }
        receipt = still(sample)
        if not enabled:
            draw = sample["submissions"]
            draw["passes"]["surface_cache"] = draw["passes"]["probe_visibility"]
            draw["passes"]["radiosity"] = draw["passes"]["probe_visibility"]
            receipt = dict(status="no_surface_cache_or_gi", regional=False, shot_frame=72,
                           draw_submissions=draw)
        if glass is not None:
            passes = receipt["draw_submissions"]["passes"]
            for k in ("reflections", "rt_reflection_trace", "rt_glass_trace"):
                passes[k] = dict(passes["surface_cache"])
            support = receipt["receivers"]
            support["trace_submissions"].update(ray_glass="submitted", ray_reflections="submitted")
            support["glass_layers"] = (glass_layers() if glass else
                                       dict(state="unavailable", reason="lumen_glass_reprojection_unavailable"))
        scene = dict(png=name + ".png", frames_noted=frame)
        save(name + ".scene.json", scene)
        save(name + ".json", dict(file=scene["png"], name=name, input=spec, weather="clear",
             build=dict(commit="a"*40, checkout_commit="a"*40, profile="release",
                        checkout_changed_tracked_files=0, exe_sha256="e"*64),
             command_line=["eo-app", "--rt-scene-match", "--nanite-pages", "--nanite-lod",
                           "--nanite-foliage", "--nanite-groves", "--grove-trees",
                           "--shots", str(folder / camera), *args[2:], "--out", str(folder)],
             time_of_day=21, width=32, height=18,
             rt=dict(gi=dict(asked=True, live=True, config={}), shot=dict(gi=dict(frames=72, traced_frames=72))),
             resolved=dict(eye=[0, i, 3], yaw_rad=0, pitch_rad=0, fov_y_deg=50),
             taa=dict(frames=72, fixed_frames=72, scene_light=scene, lumen_evidence=receipt)))
        checks.append(dict(name=name, frame=frame))
    save("light-check.json", checks)


def editor(s):
    survey = dict(revision="abc-23", presented_revision="abc-23", same_frame=True, presented_frame=75)
    gpu = dict(rt_gi=True, lumen_surface_cache=True)
    status = dict(survey, rendering=dict(lumen_observation=deepcopy(s), gpu_passes=gpu))
    features = dict(survey, rendering=dict(activation=dict(revision="abc-23")))
    return dict(revision="abc-23", presented_frame=75, sample=s, camera=dict(fov_y_deg=60),
                renderer=dict(earth_status=status, earth_features=features))


def still(s):
    cache = dict(s["cards"], counters=s["counters"], radiance_cache=s["radiance"],
                 radiosity=dict(counts=s["radiosity"]), final_gather=s["final_gather"])
    support = dict(shot_frame=72, card_generation=4, page_activity=cache["lifecycle"]["visibility"],
                   awaiting_sync=False, trace_submissions=dict(ray_gi=31), gi=dict(size=[5, 5], valid=17, no_result=8),
                   reflections=None, thin_sheet_front=None)
    return dict(shot_frame=72, regional=s["regional"], status="recorded", draw_submissions=s["submissions"],
                surface_cache=cache, gi_card_matches=s["gi_card_matches"], gi_trace=31, receivers=support)


def light(receipt, scene_frame=144):
    spec = dict(name="shop")
    shot = dict(name="shop", input=spec, taa=dict(frames=72, fixed_frames=72,
                scene_light=dict(frames_noted=scene_frame), lumen_evidence=receipt))
    return verify.light(shot, spec, dict(name="shop", frame=144), 72)


def adaptive_clip():
    sample = observation()
    sample["final_gather"].update(restir_receivers=0, restir_fallback=0)
    sample["counters"].pop("gi_contact", None)
    passes = sample["submissions"]["passes"]
    passes["probe_visibility"] = dict(passes["screen_probes"])
    probes = dict(gi_frame=35, adaptive=dict(requested=True, active=True),
                  filter=dict(active=False), filter_mode=0,
                  placements=dict(gi_frame=35, refused=36, children=3))
    return dict(sim_frame=72, lumen_evidence=still(sample), lumen_denoiser={},
                lumen=dict(final_gather=dict(owner="screen probes", restir=dict(active=False),
                                             lite=dict(active=False)), probe_sampling=probes, history=None))


def paired_gi_clip(folder, switch, enabled):
    if __package__:
        from .test_light_receipts import clip_fixture, save
    else:
        from test_light_receipts import clip_fixture, save
    import hashlib

    clip_fixture(folder)
    meta = verify.read(folder / "inputs.json")
    doc = verify.read(folder / "road.json")
    args = meta["args"]
    args.extend(["--light-samples", "--scene-light-capture", "--devlogs", "--radiance-cache",
                 "--no-lumen-fallback-list", "--no-lumen-adaptive-probes", "--no-lumen-lite",
                 ("--" if enabled else "--no-") + switch])
    meta["lumen_clip_evidence"] = True
    if switch == verify.GATHER:
        path = folder / meta["camera"]["path"]
        spec, = verify.read(path)
        spec.pop("hour_end")
        spec["keys"][1].update(eye=[0, 1, 0], look_at=[0, 1, -1])
        doc["sequence"]["keys"] = spec["keys"]
        save(path, [spec])
        meta["camera"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        doc["sun_clock"] = "fixed"
        for row in doc["frames"]:
            row.update(eye=[0, 1, 0], time_of_day=14, sun_sim_time_s=row["t_s"])
    save(folder / "inputs.json", meta)
    doc["build"].update(commit="a"*40, exe_sha256="e"*64)
    doc["command_line"] = ["app", "--measured-defaults", "--clip", str(folder / "capture/clip.json"),
                           *args[2:], "--out", str(folder)]
    gather = switch == verify.GATHER and enabled
    field = switch == verify.FIELD and enabled
    for i, row in enumerate(doc["frames"]):
        tick = row["sim_frame"]
        clock = 31 + tick
        receipt = still(observation())
        receipt.update(shot_frame=tick, gi_trace=clock)
        receipt["draw_submissions"]["shot_frame"] = tick
        passes = receipt["draw_submissions"]["passes"]
        passes["probe_visibility"] = dict(passes["screen_probes"])
        for route in passes.values():
            if route["status"] == "submitted":
                route.update(before=clock-1, after=clock)
        cache = receipt["surface_cache"]
        cache.update(frames=clock)
        cache["counters"].pop("gi_contact")
        if not gather:
            cache["final_gather"].update(restir_receivers=0, restir_fallback=0)
        status = dict(requested=field, supported=True, active=field, submitted_frames=clock if field else 0,
                      reason=None if field else "not requested")
        restir = dict(requested=gather, supported=True, specialized=gather, active=gather,
                      submitted_frames=clock if gather else 0, reason=None if gather else "not requested",
                      history=dict(full=True, bytes=16) if gather else None)
        lumen = dict(final_gather=dict(owner=verify.GATHER if gather else "screen probes", restir=restir,
                                      lite=dict(active=False)), probe_sampling={}, history=None, radiance_cache=status)
        if field:
            if not i:
                cache["radiance_cache"]["refinement"].update(active=False, retained=0, new_or_disabled=63)
            grid = dict(cells=8, scheduled_since_placement=4, coverage=.5, pending_cells=4, scrolled_cells=0,
                        scheduled_rays=0, rays_per_cell=0)
            grids = [dict(grid, scheduled_rays=64, rays_per_cell=8, scrolled_cells=4 if i else 0), grid, dict(grid)]
            lumen["radiance_coverage"] = dict(active=True, frames=clock, first_cell=[[i, 0, 0], [0]*3, [0]*3],
                grids=[[2]*3]*3, spacing_m=[1, 2, 4], last_updates=[1, 0, 0], pending_cells=12,
                history=dict(last_reset_frame=31, frames_without_reset=tick), refinement=dict(eligible=i > 0),
                cascade_schedule=dict(valid=True, grids=grids, unassigned_rays=0))
        else:
            passes["radiance_cache"] = dict(passes["screen_trace_gi"], before=0, after=0, delta=0)
            cache["radiance_cache"] = None
            receipt["gi_card_matches"] = 2
        layers = {k: dict(size=[1, 1], patches=[dict(pixel=[0, 0], rgba=[1.]*4)])
                  for k in ("normal", "environment", "gi_depth", "gi_irradiance")}
        if enabled and i == 1:
            layers["gi_irradiance"]["patches"][0]["rgba"] = [4.]*4
        key = 1 if gather else 3
        layers["gi_depth"]["patches"][0]["rgba"][2] = key
        donor = dict(raster_pixel=[0, 0], half_pixel=[0, 0], donor_key=key, ownership_mask=1,
                     owns_pixel=True, gather="screen_probes",
                     filtered_rgb=layers["gi_irradiance"]["patches"][0]["rgba"][:3])
        route = dict(active=[1, 1], frame=clock, patches=[donor], status="recorded")
        row.update(lumen_evidence=receipt, lumen=lumen, lumen_denoiser={},
                   radiance_cache=dict(frames=clock, traced_frames=clock, probes_updated=clock),
                   light_samples=dict(uv=[[0, 0]], frame=81+tick, layers=layers, gi_route=route))
    save(folder / "road.json", doc)
    return doc


class PairedGameplayGI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = (Path(tmp.name) / name for name in ("on", "off"))

    def pair(self, switch):
        self.doc = paired_gi_clip(self.on, switch, True)
        self.control = paired_gi_clip(self.off, switch, False)

    def gate(self, task, expected, paired=True):
        output = io.StringIO()
        extra = ["--against", str(self.off)] if paired else []
        with redirect_stdout(output):
            self.assertEqual(verify.main([str(self.on), *extra, "--require", task]), expected)
        return json.loads(output.getvalue())

    def test_gather_needs_its_matched_sampler_and_stationary_energy(self):
        self.pair(verify.GATHER)
        self.gate("P-L12", 1, paired=False)
        self.gate("P-L13", 1)
        report = self.gate("P-L12", 0)
        self.assertEqual(report["gather_pair"]["state"], "measured")
        result, = report["comparison"]
        hold, = result["stationary"]
        self.assertAlmostEqual(hold["variance"], 2.)
        self.assertEqual(hold["reference_variance"], 0.)
        self.assertAlmostEqual(hold["mean_signed"], 1.)
        self.control["frames"][1]["light_samples"]["layers"]["gi_depth"]["patches"][0]["rgba"][0] = 2.
        (self.off / "road.json").write_text(json.dumps(self.control))
        self.gate("P-L12", 1)

    def test_cold_field_draws_can_precede_real_retention_and_scroll(self):
        self.pair(verify.FIELD)
        report = self.gate("P-L13", 0)
        self.assertEqual(report["observations"][0]["tasks"]["P-L13"]["state"], "fallback")
        pair = report["comparison"][0]["gi_pair"]
        self.assertEqual((pair["cold_frames"], pair["reuse_frames"]), (1, 2))
        self.assertAlmostEqual(pair["scroll_comparisons"][0]["change_vs_control"]["mean_signed"], 3.)
        self.gate("P-L12", 1)
        self.gate("P-L13", 1, paired=False)


    def test_gather_refuses_spatial_only_fallback_and_changed_lens(self):
        self.pair(verify.GATHER)
        for row in self.doc["frames"]:
            row["lumen"]["final_gather"]["restir"]["history"]["full"] = False
        (self.on / "road.json").write_text(json.dumps(self.doc))
        report = self.gate("P-L12", 1)
        self.assertEqual(report["comparison"][0]["gi_pair"]["incomplete_frames"], [0, 6, 12])
        for row in self.doc["frames"]:
            row["lumen"]["final_gather"]["restir"]["history"]["full"] = True
            row["lumen_evidence"]["surface_cache"]["final_gather"].update(restir_receivers=0, restir_fallback=5)
        (self.on / "road.json").write_text(json.dumps(self.doc))
        self.gate("P-L12", 1)
        for row in self.doc["frames"]:
            row["lumen_evidence"]["surface_cache"]["final_gather"].update(restir_receivers=4, restir_fallback=1)
        for folder, doc in ((self.on, self.doc), (self.off, self.control)):
            doc["frames"][1]["lens"] = dict(focus_m=4., f_number=2.)
            (folder / "road.json").write_text(json.dumps(doc))
        self.gate("P-L12", 1)

    def test_gather_rejects_disabled_owner_drift_stale_history_and_extra_settings(self):
        self.pair(verify.GATHER)
        for enabled, path, wrong, reason in (
                (False, "lumen.final_gather.restir.requested", True, "request"),
                (False, "lumen.final_gather.restir.specialized", True, "Disabled"),
                (True, "lumen.final_gather.restir.submitted_frames", 31, "submission"),
                (True, "lumen.final_gather.restir.history.bytes", 32, "allocation")):
            folder, doc = (self.on, self.doc) if enabled else (self.off, self.control)
            copy = deepcopy(doc)
            mutate(copy["frames"][1], path, wrong)
            (folder / "road.json").write_text(json.dumps(copy))
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, reason):
                verify.verify(self.on, self.off)
            (folder / "road.json").write_text(json.dumps(doc))
        self.control["command_line"].insert(-2, "--no-rt-gi")
        (self.off / "road.json").write_text(json.dumps(self.control))
        with self.assertRaisesRegex(ValueError, "wrong rendered switch"):
            verify.verify(self.on, self.off)

    def test_gather_global_receivers_cannot_credit_a_fallback_pixel_or_multi_donor_stencil(self):
        self.pair(verify.GATHER)
        sample = self.doc["frames"][1]["light_samples"]
        patch = sample["gi_route"]["patches"][0]
        depth = sample["layers"]["gi_depth"]["patches"][0]["rgba"]
        patch.update(gather="per_receiver", donor_key=0)
        depth[2] = 0
        (self.on / "road.json").write_text(json.dumps(self.doc))
        self.gate("P-L12", 1)
        patch.update(gather="screen_probes", donor_key=3)
        depth[2] = 3
        (self.on / "road.json").write_text(json.dumps(self.doc))
        with self.assertRaisesRegex(ValueError, "selected donor mask"):
            verify.verify(self.on, self.off)

    def test_requested_gather_using_the_ordinary_sampler_reports_hardware_fallback(self):
        self.pair(verify.GATHER)
        self.doc["frames"] = self.control["frames"]
        for row in self.doc["frames"]:
            row["lumen"]["final_gather"]["restir"].update(requested=True, supported=False, reason="binding unavailable")
        (self.on / "road.json").write_text(json.dumps(self.doc))
        comparison, = self.gate("P-L12", 1)["comparison"]
        self.assertEqual(comparison["gi_pair"]["draws"][0]["enabled"]["gap"], "binding unavailable")

    def test_gather_compared_with_fallback_list_is_a_mixed_control(self):
        self.pair(verify.GATHER)
        for folder in (self.on, self.off):
            for filename in ("inputs.json", "road.json"):
                path = folder / filename
                path.write_text(path.read_text().replace("--no-lumen-fallback-list", "--lumen-fallback-list"))
        self.gate("P-L12", 1)

    def test_field_requires_non_reset_scroll_and_measured_warm_energy(self):
        self.pair(verify.FIELD)
        for kind in ("reset", "stationary", "unretained"):
            copy = deepcopy(self.doc)
            for row in copy["frames"]:
                coverage = row["lumen"]["radiance_coverage"]
                if kind == "reset":
                    # A reset after the preceding saved sample permits a later warm draw.
                    coverage["history"].update(last_reset_frame=coverage["frames"]-1 if row["sim_frame"] else 31,
                                               frames_without_reset=1 if row["sim_frame"] else 0)
                elif kind == "stationary":
                    coverage["first_cell"][0][0] = 0
                else:
                    decisions = row["lumen_evidence"]["surface_cache"]["radiance_cache"]["refinement"]
                    decisions.update(active=False, retained=0, new_or_disabled=63)
            (self.on / "road.json").write_text(json.dumps(copy))
            with self.subTest(kind=kind):
                self.gate("P-L13", 1)

    def test_scroll_can_retain_directions_without_a_successful_gather(self):
        self.pair(verify.FIELD)
        _, scroll, warm = self.doc["frames"]
        field = scroll["lumen_evidence"]["surface_cache"]["radiance_cache"]
        field.update(accepted=0, attempted=1)
        field["weights"].update(full=0, cache_sum=0, cache_y=0)
        field["weights"]["q16_low_high"].update(cache_sum=[0, 0], cache_y=[0, 0])
        coverage = warm["lumen"]["radiance_coverage"]
        coverage["first_cell"][0][0] = 1
        coverage["cascade_schedule"]["grids"][0]["scrolled_cells"] = 0
        (self.on / "road.json").write_text(json.dumps(self.doc))
        report = self.gate("P-L13", 0)
        pair = report["comparison"][0]["gi_pair"]
        self.assertEqual((pair["reuse_frames"], len(pair["scroll_comparisons"])), (1, 1))
        self.assertEqual(pair["draws"][1]["enabled"]["state"], "fallback")

    def test_field_rejects_old_or_native_control_and_retention_on_a_reset(self):
        self.pair(verify.FIELD)
        for enabled, path, wrong, reason in (
                (False, "radiance_cache.traced_frames", 31, "Stale shared"),
                (False, "lumen.radiance_cache.active", True, "still active"),
                (True, "lumen.radiance_cache.submitted_frames", 31, "Stale native"),
                (True, "lumen.radiance_coverage.history.last_reset_frame", 36, "reset age"),
                (True, "lumen.radiance_coverage.history", dict(last_reset_frame=37, frames_without_reset=0), "cold")):
            folder, doc = (self.on, self.doc) if enabled else (self.off, self.control)
            copy = deepcopy(doc)
            mutate(copy["frames"][1], path, wrong)
            (folder / "road.json").write_text(json.dumps(copy))
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, reason):
                verify.verify(self.on, self.off)
            (folder / "road.json").write_text(json.dumps(doc))


class LumenReceipts(unittest.TestCase):
    def test_rebase_requires_cold_capture_then_warm_reuse_across_presented_cells(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            info = dict(commits={"game": "d"*40}, region_crossing=True)
            (root / "inputs.json").write_text(json.dumps(info))
            for i, name in enumerate(("region", "region-across", "region-return")):
                frame = i + 3
                cut = dict(active=False, leaves=0)
                planet = dict(cell="aba"[i], package_revision="p")
                gpu = dict(status="recorded", same_encoder=True, copy_attempted=True, submitted=True,
                           cluster_status=cut, schema="regional-selector-readback-v2", presented_frame=frame,
                           presented_revision="flight", copied=False, header=[], selected_leaves=0,
                           selected_triangles=0, submitted_draws=0, command_slots=0, buffer_bytes=112,
                           command_words_le_hex="", submitted_words_le_hex="", planet=planet, **planet,
                           readback_sha256=hashlib.sha256(bytes(112)).hexdigest())
                history = dict(ready=True, fallback=None, atlas=i+2, previous_atlas=i+1 if i else None,
                               invalidations=0, cut="tangent frame changed" if i else "entered region",
                               first_capture=dict(frame=1, reused_pages=0, recaptured_pages=4),
                               last_capture=dict(frame=3, reused_pages=3, recaptured_pages=1))
                lighting = dict(attached=True, live=True, card_history=history)
                reply = dict(presented_frame=frame, presented_revision="flight", revision="flight",
                             rendering=dict(regional_clusters_gpu=gpu, planet=dict(clusters=cut, lighting=lighting)))
                path = root / (name+".json")
                path.write_text(json.dumps(reply))

            def read_states(**changes):
                lighting["card_history"] = dict(history, **changes)
                path.write_text(json.dumps(reply))
                return [o["tasks"]["P-L06"]["state"] for o in verify.verify(root)["observations"]]

            self.assertEqual(read_states(), ["measured"] * 3)
            self.assertEqual(read_states(previous_atlas=2)[2], "unmeasured")
            self.assertEqual(read_states(last_capture=history["first_capture"])[2], "unmeasured")
            self.assertEqual(read_states(ready=False, fallback="disabled")[2], "fallback")
            with self.assertRaisesRegex(ValueError, "stale cards"):
                read_states(first_capture=dict(frame=1, reused_pages=1, recaptured_pages=3))
            with self.assertRaisesRegex(ValueError, "inactive regional atlas"):
                read_states(atlas=2)
            gpu.update(presented_frame=4)
            with self.assertRaisesRegex(ValueError, "different camera"):
                read_states()

    def test_ray_confirmation_is_classified_separately_from_raster_capture(self):
        s = observation()
        m = s["counters"]["multiview"]
        m.update(raster_hits=0, confirmed_hits=6, ray_fallbacks=0)
        s["counters"]["visibility"]["retraced_texels"] += 4
        task = light(still(s))["tasks"]["P-L07"]
        self.assertEqual(task["state"], "fallback")
        self.assertEqual(task["counters"]["multiview"]["confirmed_hits"], 6)

    def test_warm_multiview_has_a_real_owner_and_point_mode_avoids_tile_reads(self):
        s = observation()
        m = s["counters"]["multiview"]
        m.update(covered_texels=0, raster_hits=0, confirmed_hits=0, ray_fallbacks=0,
                 retained_raster_hits=1, retained_confirmed_hits=1)
        s["counters"]["visibility"]["retraced_texels"] += 4
        s["cards"]["multiview"]["active"] = False
        control = dict(multiview=True, shared_lights=True, fallback=None)
        s["cards"]["capture_settings"] = control
        self.assertEqual(light(still(s))["tasks"]["P-L07"]["state"], "measured")
        m["retained_raster_hits"] = 200
        with self.assertRaisesRegex(ValueError, "exceeds"):
            light(still(s))
        m["retained_raster_hits"] = 0
        self.assertEqual(light(still(s))["tasks"]["P-L07"]["state"], "fallback")
        control["multiview"] = False
        with self.assertRaisesRegex(ValueError, "Disabled multiview"):
            light(still(s))
        m["retained_confirmed_hits"] = 0
        control["shared_lights"] = False
        with self.assertRaisesRegex(ValueError, "Point lookup"):
            light(still(s))
        s["counters"]["direct_lighting"].update(prepared_words=0, shared_word_reads=0,
                                                binned_tiles=0, unbinned_tiles=8)
        self.assertEqual(light(still(s))["tasks"]["P-L09"]["state"], "fallback")

    def test_radiance_schedule_keeps_world_overlap_separate_from_reuse(self):
        grid = dict(cells=8, scheduled_since_placement=4, coverage=.5, pending_cells=4, scrolled_cells=1,
                    scheduled_rays=64, rays_per_cell=8)
        coverage = dict(active=True, frames=31, history=dict(last_reset_frame=0), refinement={},
                        first_cell=[[0, 0, 0] for _ in range(3)], grids=[[2]*3]*3, spacing_m=[2, 4, 8],
                        last_updates=[1]*3, pending_cells=12, cascade_schedule=dict(
                            valid=True, grids=[dict(grid) for _ in range(3)], unassigned_rays=64))
        counters = dict(rays=256, refinement={"retained": 0})

        def draw():
            return dict(frame=coverage["frames"], tasks={"P-L13": dict(counters=counters)},
                        radiance_schedule=verify.radiance_schedule(coverage, counters, coverage["frames"]))
        first = draw()
        coverage["first_cell"][0] = [-1, 0, 0]
        coverage["first_cell"][2] = [0, 2, 0]
        coverage.update(frames=32, history=dict(last_reset_frame=32))
        moved = draw()
        events = verify.radiance_scroll([first, moved])
        self.assertEqual([(e["level"], e["common_world_cells"]) for e in events], [(0, 4), (2, 0)])
        self.assertTrue(all(e["reset"] and not e["decisions"]["retained"] for e in events))
        self.assertEqual(verify.radiance_scroll([first, {}, moved]), [])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            verify.radiance_scroll([moved, moved])
        with self.assertRaisesRegex(ValueError, "Stale"):
            verify.radiance_schedule(coverage, counters, 31)
        with self.assertRaisesRegex(ValueError, "observed trace"):
            verify.radiance_schedule(coverage, dict(rays=192), 32)
        for key, bad in (("cells", 9), ("rays_per_cell", 9), ("coverage", 1.), ("scheduled_rays", 0)):
            invalid = deepcopy(coverage)
            invalid["cascade_schedule"]["grids"][1][key] = bad
            with self.assertRaisesRegex(ValueError, "Invalid cascade"):
                verify.radiance_schedule(invalid, counters, 32)

    def test_ordered_glass_checks_depth_and_serial_transmission(self):
        data = still(observation())
        sample = dict(pixel=[1, 0], depth_m=[0.5, 0.8], opaque_depth_m=1, mirror_m=[2, 3],
                      selected_mirror_m=2, through=[.5, .25], combined_through=.125,
                      front_shift_px=[0, 1], rear_shift_px=[0, 0], backing_rgb=[1, 0, 0],
                      straight_term_rgb=[.125, 0, 0], resolved_term_rgb=[0, .125, 0])
        v = dict(state="measured", size=[2, 2], no_writer=1, single=1, ordered=1, more_than_two=1,
                 invalid_pair=0, mirror_selected=1, nonzero_slab_shift=1, changed_backing=1,
                 ordered_sample=sample, changed_sample=sample)
        data["receivers"]["glass_layers"] = v
        self.assertEqual(light(data)["tasks"]["P-L18"]["state"], "measured")
        for bad in (dict(pixel=[2, 0]), dict(depth_m=[1, .8]), dict(combined_through=.75),
                    dict(straight_term_rgb=[.5, 0, 0]), dict(selected_mirror_m=4),
                    dict(resolved_term_rgb=[.125, 0, 0]), dict(front_shift_px=[0, 0])):
            v["changed_sample"] = dict(sample, **bad)
            with self.assertRaises(ValueError):
                light(data)
        v["changed_sample"] = sample
        double = dict(sample, exit_depth_m=[.6, .9], face_through=[1, .5, .5, .5], rear_shift_px=[1, 0])
        v.update(closed_slabs=1, double_shift=1, double_changed=1, double_changed_sample=double)
        self.assertEqual(light(data)["tasks"]["P-L18"]["state"], "measured")
        for bad in (dict(double_changed=0), dict(closed_slabs=0), dict(double_shift=0),
                    dict(double_changed_sample=None), dict(changed_backing=0, changed_sample=None)):
            with self.assertRaises(ValueError):
                verify.pane_observation(dict(v, **bad))
        for bad in (dict(exit_depth_m=[.8, .9]), dict(exit_depth_m=[.7, 1]),
                    dict(face_through=[.5, .5, 1, .5]), dict(face_through=[1, .5, 1.25, .2]),
                    dict(rear_shift_px=[0, 0]), dict(resolved_term_rgb=sample["straight_term_rgb"])):
            with self.assertRaises(ValueError):
                verify.pane_observation(dict(v, double_changed_sample=dict(double, **bad)))
        v["ordered"] = 2
        with self.assertRaises(ValueError):
            light(data)

    def test_glass_requires_dominant_mirror_and_real_transmission_at_the_double_sample(self):
        def inspect(**edits):
            v = glass_layers()
            v["double_changed_sample"].update(edits)
            return verify.closed_panes(verify.pane_observation(v))["state"]

        self.assertEqual(inspect(), "measured")
        self.assertEqual(inspect(selected_mirror_m=0.), "unmeasured")
        self.assertEqual(inspect(resolved_term_rgb=[0., 0., 0.]), "unmeasured")
        with self.assertRaisesRegex(ValueError, "dominant"):
            inspect(selected_mirror_m=3.)
        # A back pane may dominate after attenuation. At equal weights the front wins.
        rear = dict(face_through=[1., .75, 1., .5], through=[.75, .5],
                    combined_through=.375, straight_term_rgb=[.375, 0., 0.])
        self.assertEqual(inspect(**rear, selected_mirror_m=3.), "measured")
        with self.assertRaisesRegex(ValueError, "dominant"):
            inspect(**rear)
        tie = dict(face_through=[1., .625, 1., .4], through=[.625, .4],
                   combined_through=.25, straight_term_rgb=[.25, 0., 0.])
        self.assertEqual(inspect(**tie), "measured")
        with self.assertRaisesRegex(ValueError, "dominant"):
            inspect(**tie, selected_mirror_m=3.)
        # Small inconsistent products must not slip through a fixed absolute tolerance.
        with self.assertRaisesRegex(ValueError, "energy"):
            inspect(face_through=[1., .5, 1., 1e-7], through=[.5, 1e-7],
                    combined_through=1e-7, straight_term_rgb=[1e-7, 0., 0.])

    def test_glass_paired_cli_rejects_an_ordered_archive_as_two_closed_panes(self):
        with tempfile.TemporaryDirectory() as temp:
            on, off = Path(temp) / "on", Path(temp) / "off"
            frozen_surfaces(on, True, glass=True)
            frozen_surfaces(off, True, glass=False)

            def run(*extra):
                with redirect_stdout(io.StringIO()) as stream:
                    code = verify.main([str(on), "--require", "P-L18", *extra])
                return code, json.loads(stream.getvalue())

            self.assertEqual(run()[0], 1)
            code, report = run("--against", str(off))
            self.assertEqual(code, 0)
            self.assertFalse(report["surface_classes"]["paired"])
            for pose in report["observations"]:
                self.assertEqual(pose["glass_control"]["scene_frame"], pose["scene_frame"])
                self.assertIn("P-L18", pose["measured"])
            path = on / "crowd.json"
            data = verify.read(path)
            v = data["taa"]["lumen_evidence"]["receivers"]["glass_layers"]
            for field in ("closed_slabs", "double_shift", "double_changed", "double_changed_sample"):
                del v[field]
            path.write_text(json.dumps(data))
            # Preserve the depth-only survey, fail strict comparison even if the other pose passed.
            self.assertIn("P-L18", run()[1]["observations"][1]["measured"])
            code, report = run("--against", str(off))
            self.assertEqual(code, 1)
            self.assertNotIn("P-L18", report["observations"][1]["measured"])

    def test_glass_control_rejects_unmatched_and_stale_views(self):
        with tempfile.TemporaryDirectory() as temp:
            on, off = Path(temp) / "on", Path(temp) / "off"
            for enabled, path, value in (
                (False, "resolved.eye", [0, 0, 0]),
                (False, "build.exe_sha256", "f"*64),
                (False, "taa.lumen_evidence.receivers.glass_layers", glass_layers()),
                (False, "taa.lumen_evidence.receivers.glass_layers.reason", "texture_atomics_unavailable"),
                (True, "taa.lumen_evidence.receivers.trace_submissions.ray_glass", "disabled"),
                (True, "taa.lumen_evidence.receivers.glass_layers.size", [18, 32]),
            ):
                frozen_surfaces(on, True, glass=True)
                frozen_surfaces(off, True, glass=False)
                shot = (on if enabled else off) / "grove.json"
                doc = verify.read(shot)
                row = doc
                *prefix, key = path.split(".")
                for part in prefix:
                    row = row[part]
                row[key] = value
                shot.write_text(json.dumps(doc))
                with self.subTest(path=path), self.assertRaises(ValueError):
                    verify.verify(on, off)

    def test_integrated_fog_requires_a_current_lit_and_attenuated_cell(self):
        data = still(observation())
        sample = dict(cell=[0, 1, 0], linear_rgb=[.25, 0, .5], transmission=.6)
        v = dict(state="measured", owner="lit_fog_sky_resolve", cells=4, dims=[1, 2, 2], lit=2,
                 attenuated=3, lit_and_attenuated=1, transmission_range=[.6, 1], sample=sample)
        data["receivers"]["translucency_volume"] = v
        self.assertEqual(light(data)["tasks"]["P-L17"]["state"], "measured")
        for bad in (dict(lit=3), dict(dims=[2, 2, 2]), dict(owner="second_fog"),
                    dict(sample=None), dict(transmission_range=[.7, 1]),
                    dict(sample=dict(sample, cell=[1, 1, 0])), dict(state="unavailable", reason="disabled")):
            data["receivers"]["translucency_volume"] = dict(v, **bad)
            with self.assertRaises(ValueError):
                light(data)
        data["receivers"]["translucency_volume"] = dict(state="unavailable", reason="disabled")
        self.assertEqual(light(data)["tasks"]["P-L17"]["state"], "fallback")

    def test_world_reads_require_reuse_and_an_active_clock(self):
        sample = dict(frame=19, hits=2, misses=0, writers=2, shared=0, retained=0)
        world = dict(active=True, requested=True, compiled=True, reason=None, reset=None,
                     cold_frames=1, warm_frames=20, observation_epoch=3, observation_frame=21,
                     cell_answers=dict(probes=sample, listed=None))
        out = dict(tasks={})
        verify.world_counters(out, world)
        self.assertEqual(out["tasks"]["P-L14"]["state"], "unmeasured")
        sample["shared"] = 3
        verify.world_counters(out, world)
        self.assertEqual(out["tasks"]["P-L14"]["state"], "measured")
        self.assertEqual(out["tasks"]["P-L14"]["counters"]["probes"]["age"], 2)
        for bad in (dict(observation_frame=24), dict(observation_frame=18), dict(active=False),
                    dict(reset="frame gap"), dict(requested=False), dict(observation_epoch=None)):
            with self.assertRaises(ValueError):
                verify.world_counters(out, dict(world, **bad))
        sample.update(writers=0, hits=0, shared=0, retained=1, frame=2**32-1)
        verify.world_counters(out, dict(world, observation_frame=1))
        self.assertEqual(out["tasks"]["P-L14"]["counters"]["probes"]["age"], 2)
        with self.assertRaises(ValueError):
            verify.world_counters(out, dict(world, observation_frame=2**32-1, reset="static scene changed"))
        verify.world_counters(out, dict(world, active=False, reason="no probes", observation_frame=None,
                                       observation_epoch=None, cell_answers=None))
        self.assertEqual(out["tasks"]["P-L14"]["state"], "fallback")
        old = dict(tasks={})
        verify.world_counters(old, dict(active=True, cell_answers=world["cell_answers"]))
        self.assertNotIn("P-L14", old["tasks"])

    def test_clip_only_accepts_the_current_gather_and_draw(self):
        row = dict(sim_frame=72, lumen_evidence=still(observation()), lumen_denoiser={},
                   lumen=dict(final_gather=dict(owner="lumen-restir-gather", restir=dict(active=True),
                                               lite=dict(active=False)), probe_sampling={}, history=None))
        self.assertEqual(verify.clip_observation(row)["tasks"]["P-L12"]["state"], "measured")
        row["sim_frame"] -= 1
        with self.assertRaisesRegex(ValueError, "Wrong clip draw"):
            verify.clip_observation(row)
        row["sim_frame"] = 72
        row["lumen"]["final_gather"].update(owner="screen probes", restir=dict(active=False))
        with self.assertRaisesRegex(ValueError, "ownership mismatch"):
            verify.clip_observation(row)

    def test_only_same_frame_adaptive_placements_are_attributed(self):
        row = adaptive_clip()
        probes = row["lumen"]["probe_sampling"]
        sample = probes["placements"]
        # GI attempts are not the successful-trace, clip or scene clock.
        out = verify.clip_observation(row, adaptive_requested=True)
        self.assertEqual(out["probes"]["placements"], sample)
        self.assertEqual(out["probes"]["placement_provenance"]["state"], "current")
        self.assertEqual(out["tasks"]["P-L16"]["state"], "unmeasured")
        sample.update(refused=0, children=0)
        self.assertEqual(verify.clip_observation(row)["probes"]["placements"]["children"], 0)
        sample["gi_frame"] -= 1
        delayed = verify.clip_observation(row)["probes"]
        self.assertIsNone(delayed["placements"])
        self.assertEqual(delayed["placement_provenance"], dict(state="delayed", source_gi_frame=34))
        probes["placements"] = None
        self.assertEqual(verify.clip_observation(row)["probes"]["placement_provenance"]["state"], "pending")
        probes["adaptive"]["active"] = False
        self.assertEqual(verify.clip_observation(row)["probes"]["placement_provenance"]["state"], "inactive")

    def test_unstamped_and_survey_placements_are_context_only(self):
        row = adaptive_clip()
        probes = row["lumen"]["probe_sampling"]
        record = editor(observation())
        record["renderer"]["earth_status"]["rendering"]["lumen"] = dict(probe_sampling=probes)
        survey = verify.editor(record)["survey_only"]["probe_sampling"]
        self.assertEqual(survey["placement_provenance"]["state"], "survey_only")
        self.assertIsNone(survey["placements"])
        del probes["gi_frame"], probes["placements"]["gi_frame"]
        for report in [verify.clip_observation(row)["probes"],
                       verify.editor(record)["survey_only"]["probe_sampling"]]:
            self.assertIsNone(report["placements"])
            self.assertEqual(report["placement_provenance"]["state"], "unknown")
        self.assertEqual(probes["placements"]["children"], 3)

    def test_invalid_adaptive_samples_cannot_claim_a_draw(self):
        for key, value in (("gi_frame", 36), ("gi_frame", 0), ("gi_frame", True),
                           ("children", 37), ("children", False), ("refused", -1)):
            with self.subTest(key=key, value=value):
                row = adaptive_clip()
                row["lumen"]["probe_sampling"]["placements"][key] = value
                self.assertRaises(ValueError, verify.clip_observation, row)
        for change in (lambda p: p.pop("gi_frame"), lambda p: p["placements"].pop("gi_frame"),
                       lambda p: p.update(gi_frame=30), lambda p: p.update(gi_frame=None),
                       lambda p: p["adaptive"].update(active=False),
                       lambda p: p["adaptive"].update(requested=False),
                       lambda p: p["filter"].update(active=True)):
            row = adaptive_clip()
            change(row["lumen"]["probe_sampling"])
            self.assertRaises(ValueError, verify.clip_observation, row)
        row = adaptive_clip()
        self.assertRaises(ValueError, verify.clip_observation, row, adaptive_requested=False)
        row["lumen"]["final_gather"]["owner"] = "other"
        self.assertRaises(ValueError, verify.clip_observation, row)
        row = adaptive_clip()
        counters = row["lumen_evidence"]["surface_cache"]["counters"]
        counters["probe_filter"] = dict(cells=3, shared=2, positive_taps=5, radiance_changed=1)
        self.assertRaisesRegex(ValueError, "adaptive gather owner", verify.clip_observation, row)
        del counters["probe_filter"]
        counters["gi_contact"] = observation()["counters"]["gi_contact"]
        self.assertRaisesRegex(ValueError, "adaptive gather owner", verify.clip_observation, row)

    def test_adaptive_clock_cannot_repeat_across_new_clip_draws(self):
        row = adaptive_clip()
        prior = verify.clip_observation(row)
        row["sim_frame"] = row["lumen_evidence"]["shot_frame"] = 73
        row["lumen_evidence"]["draw_submissions"]["shot_frame"] = 73
        row["lumen_evidence"]["gi_trace"] += 1
        with self.assertRaisesRegex(ValueError, "GI clock"):
            verify.clip_observation(row, previous=prior)
        row["lumen"]["probe_sampling"]["gi_frame"] += 1
        self.assertIsNone(verify.clip_observation(row, previous=prior)["probes"]["placements"])

    def test_clip_comparison_rejects_moving_receivers_and_reports_variance(self):
        def layer(pixel, value, alpha=1.):
            return dict(size=[16, 16], patches=[dict(pixel=[pixel]*2, rgba=[value]*3+[alpha])])
        samples = dict(uv=[[.5, .5]], layers=dict(normal=layer(8, .5), environment=layer(8, .5, -.01),
                       gi_depth=layer(4, 2), gi_irradiance=layer(4, 2), ray_depth=layer(4, 1),
                       ray_radiance=layer(4, 1)))
        row = dict(view=dict(camera=[0., 0., 0.], time_of_day=15.), uv=samples["uv"],
                   taps=verify.clip_taps(samples))
        control = [deepcopy(row) for _ in range(5)]
        observed = deepcopy(control)
        observed[1]["taps"][0]["gi"] += 3
        for rows in (observed, control):
            rows[3]["taps"][0]["roughness"] = .5
        observed[4]["taps"][0]["depth"] = 10
        report = verify.temporal_comparison(observed, control)
        self.assertEqual(report["gi"], dict(count=4, mean_absolute=.75, mean_signed=.75))
        self.assertEqual(report["rejected"], 1)
        self.assertAlmostEqual(report["stationary"][0]["variance"], 2.)
        self.assertEqual(report["stationary"][0]["reference_variance"], 0.)
        self.assertEqual(report["transitions"][0]["before"], "mirror")
        self.assertEqual(report["transitions"][0]["after"], "rough")
        observed[0]["view"]["time_of_day"] += 1
        with self.assertRaisesRegex(ValueError, "Unmatched clip"):
            verify.temporal_comparison(observed, control)
        samples["layers"]["ray_depth"] = layer(8, 1)
        with self.assertRaisesRegex(ValueError, "Misaligned reflection"):
            verify.clip_taps(samples)

    def test_real_declarations_and_delayed_editor_match_fixed_shot(self):
        registry = json.loads((TOOLS / "registry/migrations.json").read_bytes())
        tasks = {"P-" + item["id"] for item in registry["items"] if item["id"].startswith("L")}
        sample = surfaces("rigid", "skinned", "leaf")
        row = verify.editor(editor(sample))
        shot = light(still(sample))
        self.assertEqual(row["tasks"], shot["tasks"])
        self.assertEqual(set(row["tasks"]), tasks)
        self.assertEqual((row["frame"], row["survey_frame"], shot["scene_frame"]), (72, 75, 144))
        self.assertEqual(shot["depth_support"]["gi"]["valid"], 17)
        self.assertEqual(shot["cards"]["gi_gather_matches"], 1)
        self.assertEqual(shot["tasks"]["P-L15"]["counters"]["bent_sample"]["pixel"], [3, 4])
        self.assertEqual([k for k, v in row["tasks"].items() if v["state"] == "measured"],
                         ["P-L06", "P-L07", "P-L08", "P-L09", "P-L10", "P-L12", "P-L13", "P-L15"])

    def test_surface_registration_rejects_false_owners_and_unbalanced_population(self):
        for path, wrong in (("cards.population.shadow_leaf_twins", 2),
                            ("cards.population.admitted_blades", True),
                            ("cards.population.skinned_instances", 3),
                            ("cards.population.posed_figures_and_groves", 1),
                            ("cards.population.over_capacity", 1), ("cards.population.submitted", 9),
                            ("cards.mesh_cards", 3), ("cards.rigid_dynamic", 0),
                            ("cards.registration_by_class.leaf.fallback", 0),
                            ("cards.registration_by_class.skinned_figures_and_groves.fallback", 1),
                            ("cards.registration_by_class.other_or_invalid.fallback", -1)):
            s = surfaces("rigid", "skinned", "leaf")
            mutate(s, path, wrong)
            with self.subTest(path=path), self.assertRaises(ValueError):
                light(still(s))
        s = surfaces("leaf")
        s["cards"]["population"].update(geometric_blades=0, shadow_leaf_twins=2)
        with self.assertRaisesRegex(ValueError, "Shadow-only"):
            light(still(s))
        s = surfaces("skinned")
        s["cards"]["registration_by_class"]["posed_people"].update(admitted=1, fallback=0)
        with self.assertRaisesRegex(ValueError, "posed_people"):
            light(still(s))
        for kind in ("posed_person", "other", "leaf"):
            s = surfaces("skinned")
            classes = s["counters"]["coverage_by_class"]
            classes[kind], classes["skinned"] = classes["skinned"], classes[kind]
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "attribution"):
                light(still(s))

    def test_legacy_twins_never_supply_leaf_coverage(self):
        for has_blades in (False, True):
            s = surfaces("leaf") if has_blades else surfaces("rigid")
            for key in ("geometric_blades", "admitted_blades", "shadow_leaf_twins"):
                del s["cards"]["population"][key]
            if has_blades:
                with self.assertRaisesRegex(ValueError, "blade registration"):
                    light(still(s))
            else:
                self.assertEqual(light(still(s))["tasks"]["P-L08"]["matched_classes"], ["rigid"])

    def test_surface_classes_need_captured_matches_gather_activity_and_fallback(self):
        self.assertEqual(light(still(observation()))["tasks"]["P-L08"]["state"], "partial")
        s = surfaces("rigid", "skinned", "leaf")
        s.update(gi_card_matches=0)
        s["radiance"]["matched_cards"] += 1
        self.assertEqual(light(still(s))["tasks"]["P-L08"]["matched_classes"], [])
        s = surfaces("rigid", "skinned", "leaf")
        classes = s["counters"]["coverage_by_class"]
        classes["leaf"].update(lookups=1, fallback=0)
        classes["static"].update(lookups=4, fallback=2)
        self.assertEqual(light(still(s))["tasks"]["P-L08"]["state"], "partial")
        classes["leaf"]["captured_texels"] = 0
        classes["static"]["captured_texels"] += 1
        with self.assertRaisesRegex(ValueError, "leaf attribution"):
            light(still(s))

    def test_gi_class_gate_rejects_radiance_only_hits_fallback_and_unscoped_archives(self):
        with tempfile.TemporaryDirectory() as temp:
            on, off = Path(temp) / "cards", Path(temp) / "direct"
            frozen_surfaces(on, True)
            frozen_surfaces(off, False)
            path = on / "crowd.json"
            original = verify.read(path)
            def report(change):
                shot = deepcopy(original)
                sample = shot["taa"]["lumen_evidence"]
                change(sample["surface_cache"])
                path.write_text(json.dumps(shot))
                return verify.verify(on, off)["surface_classes"]

            # Keep aggregate hits, lookups, captures and directional totals
            # identical, moving only the owner of one match or fallback.
            def shift(cache, hit):
                owners = cache["counters"]["lookup_owners"]
                owners["static"].update(updater_lookups=0, updater_matches=0, gi_lookups=3, gi_matches=2)
                owners["skinned"].update(updater_lookups=1, updater_matches=hit, gi_lookups=1, gi_matches=1-hit)
                if not hit:
                    # Keep the single directional hit on static and move only a miss.
                    owners["static"].update(updater_lookups=1, updater_matches=1, gi_lookups=2, gi_matches=1)
                    cache["radiance_cache"]["misses"] -= 1
            for hit, label in ((1,"matched_poses"),(0,"fallback_poses")):
                result = report(lambda c: shift(c, hit))
                self.assertEqual(result["state"], "partial")
                self.assertEqual(result["classes"]["skinned"][label], [])
                self.assertEqual(result["missing"], ["skinned"])
            result = report(lambda c: c["counters"].pop("lookup_owners"))
            self.assertEqual(result["unscoped_poses"], ["crowd"])
            self.assertEqual(result["state"], "partial")
            with self.assertRaisesRegex(ValueError, "partition"):
                report(lambda c: c["counters"]["lookup_owners"]["skinned"].update(gi_lookups=1))
            with self.assertRaisesRegex(ValueError, "directional"):
                report(lambda c: c["radiance_cache"].update(misses=0))

    def test_surface_coverage_requires_a_control_even_for_a_complete_single_run(self):
        with tempfile.TemporaryDirectory() as temp:
            on = Path(temp) / "cards"
            frozen_surfaces(on, True)
            # Archives without a release stamp still support class inspection.
            shot = on / "crowd.json"
            data = verify.read(shot)
            del data["build"]
            shot.write_text(json.dumps(data))
            with redirect_stdout(io.StringIO()) as stream:
                self.assertEqual(verify.main([str(on), "--require", "P-L08"]), 1)
            coverage = json.loads(stream.getvalue())["surface_classes"]
            self.assertEqual(coverage["state"], "measured")
            self.assertFalse(coverage["paired"])
            off = Path(temp) / "direct"
            frozen_surfaces(off, False)
            with self.assertRaisesRegex(ValueError, "build"):
                verify.verify(on, off)

    def test_surface_control_uses_the_same_clean_executable_for_every_pose(self):
        with tempfile.TemporaryDirectory() as temp:
            on, off = Path(temp) / "cards", Path(temp) / "direct"
            frozen_surfaces(on, True)
            for key, wrong in (("checkout_commit", "f"*40), ("commit", "b"*40), ("profile", "debug"),
                               ("checkout_changed_tracked_files", 1), ("exe_sha256", "f"*64)):
                frozen_surfaces(off, False)
                for path in (off / "grove.json", off / "crowd.json"):
                    data = verify.read(path)
                    data["build"][key] = wrong
                    path.write_text(json.dumps(data))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    verify.verify(on, off)
            # Matching a pair at every pose is insufficient when the second
            # camera was taken with another executable on both sides.
            frozen_surfaces(off, False)
            for folder in (on, off):
                shot = folder / "crowd.json"
                data = verify.read(shot)
                data["build"]["exe_sha256"] = "f"*64
                shot.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "between poses"):
                verify.verify(on, off)

    def test_surface_control_checks_actual_commands_against_the_frozen_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            on, off = Path(temp) / "cards", Path(temp) / "direct"
            for change in ("tail", "camera", "defaults", "--no-rt-scene-match", "--no-nanite-groves"):
                for folder, enabled in ((on, True), (off, False)):
                    frozen_surfaces(folder, enabled)
                    for name in ("grove", "crowd"):
                        path = folder / (name + ".json")
                        data = verify.read(path)
                        argv = data["command_line"]
                        if change == "tail":
                            argv.insert(-2, "--no-rt-people-receivers")
                        elif change == "camera":
                            argv[argv.index("--shots")+1] = str(folder / "other.json")
                        elif change == "defaults":
                            if name == "crowd":
                                argv.insert(1, "--ground-bounce")
                        else:
                            argv.insert(argv.index("--shots"), change)
                        path.write_text(json.dumps(data))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    verify.verify(on, off)

    def test_surface_control_compares_staged_settings_by_content(self):
        from earth_perf.light_receipts import digest

        def stage(folder, enabled, value):
            frozen_surfaces(folder, enabled)
            layer = "capture/settings-layer.json"
            (folder / layer).write_text(json.dumps(value))
            info = verify.read(folder / "inputs.json")
            info["args"].extend(["--settings-layer", layer])
            info["layer"] = dict(path=layer, sha256=digest((folder / layer).read_bytes()))
            (folder / "inputs.json").write_text(json.dumps(info))
            for name in ("grove", "crowd"):
                shot = folder / (name + ".json")
                data = verify.read(shot)
                data["command_line"][-2:-2] = ["--settings-layer", str(folder / layer)]
                shot.write_text(json.dumps(data))

        with tempfile.TemporaryDirectory() as temp:
            on, off = Path(temp) / "cards", Path(temp) / "direct"
            stage(on, True, {})
            stage(off, False, {})
            self.assertTrue(verify.verify(on, off)["surface_classes"]["paired"])
            stage(off, False, {"different": True})
            with self.assertRaisesRegex(ValueError, "control inputs"):
                verify.verify(on, off)

    def test_only_matching_camera_sets_can_cover_surface_classes_across_poses(self):
        with tempfile.TemporaryDirectory() as temp:
            on, off = Path(temp) / "cards", Path(temp) / "direct"
            frozen_surfaces(on, True)
            frozen_surfaces(off, False)

            def run(*extra):
                with redirect_stdout(io.StringIO()) as stream:
                    code = verify.main([str(on), "--against", str(off), "--require", "P-L08", *extra])
                return code, json.loads(stream.getvalue())

            code, report = run()
            self.assertEqual(code, 0)
            self.assertTrue(report["surface_classes"]["paired"])
            self.assertEqual(report["exe_sha256"], "e"*64)
            self.assertEqual(report["surface_classes"]["classes"]["skinned"]["matched_poses"], ["crowd"])
            for pose in report["observations"]:
                self.assertNotIn("P-L08", pose["measured"])
                self.assertEqual(pose["surface_control"]["surface_cache"], "disabled")
            self.assertEqual(run("--require", "P-L01")[0], 1)
            frozen_surfaces(on, True, crowd=())
            code, report = run()
            self.assertEqual((code, report["surface_classes"]["missing"]), (1, ["skinned"]))
            with self.assertRaisesRegex(ValueError, "complete surface"):
                verify.verify(on / "grove.json", off)
            for file, key, wrong in (("inputs", "commits.native", "b"*40),
                                     ("crowd", "resolved.yaw_rad", .5),
                                     ("grove", "time_of_day", 11),
                                     ("grove", "rt.shot.gi.traced_frames", 0),
                                     ("grove", "taa.lumen_evidence.draw_submissions.trace_scene_live", False),
                                     ("grove", "taa.lumen_evidence.draw_submissions.passes.surface_cache.requested", True)):
                frozen_surfaces(off, False)
                path = off / (file + ".json")
                data = verify.read(path)
                mutate(data, key, wrong)
                path.write_text(json.dumps(data))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    verify.verify(on, off)
            frozen_surfaces(off, False)
            shot = off / "crowd.json"
            data = verify.read(shot)
            data["command_line"].insert(-2, "--no-rt-people-receivers")
            shot.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "command changed"):
                verify.verify(on, off)
            frozen_surfaces(off, True)
            with self.assertRaisesRegex(ValueError, "explicit surface-cache"):
                verify.verify(on, off)

    def test_stale_survey_counters_and_wrong_scene_or_shot_frame(self):
        for path, wrong in (("sample.revision", 22), ("sample.frame", 76),
                            ("renderer.earth_status.presented_frame", 74),
                            ("renderer.earth_features.rendering.activation.revision", "abc-22"),
                            ("renderer.earth_status.rendering.lumen_observation.revision", 22),
                            ("renderer.earth_status.rendering.gpu_passes.rt_gi", False)):
            record = editor(observation())
            mutate(record, path, wrong)
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify.editor(record)
        for path in ("shot_frame", "draw_submissions.shot_frame", "receivers.shot_frame",
                     "receivers.card_generation", "surface_cache.frames"):
            receipt = still(observation())
            mutate(receipt, path, 144)
            with self.subTest(path=path), self.assertRaises(ValueError):
                light(receipt)
        with self.assertRaises(ValueError):
            light(still(observation()), 72)

    def test_contact_corner_requires_two_faces_and_the_same_irradiance_pair(self):
        record = observation()
        c = record["counters"]["gi_contact"]
        s = dict(c["bent_sample"], blocker_normals=[[1, 0, 0], [0, 0, 1]], before_luma=5., after_luma=4.)
        corners = dict(schema="eo-gi-contact-corners/1", corrected=1, bent=1, already_covered=1,
                       bent_and_darkened=1, sample=s)
        c["corners"] = corners
        self.assertIn("two blocker normals", light(still(record))["tasks"]["P-L15"]["scope"])
        for path, value in (("bent", 0), ("already_covered", 2), ("bent_and_darkened", 0),
                            ("sample.blocker_normals", [[1, 0, 0], [-1, 0, 0]]),
                            ("sample.bent_normal", [0, 1, 0]), ("sample.after_luma", 3.5),
                            ("sample.residual", 0), ("sample.before_luma", float("inf"))):
            changed = deepcopy(record)
            mutate(changed["counters"]["gi_contact"]["corners"], path, value)
            with self.subTest(path=path), self.assertRaises(ValueError):
                light(still(changed))
        corners.update(bent_and_darkened=0, sample=None)
        self.assertIn("no matched corner", light(still(record))["tasks"]["P-L15"]["scope"])

    def test_no_support_or_double_counting(self):
        for path, wrong in (("submissions.trace_camera_supported", False),
                            ("submissions.passes.surface_cache.delta", 0),
                            ("submissions.passes.screen_probes.requested", False),
                            ("cards.observed", False), ("cards.lifecycle.awaiting_sync", True),
                            ("cards.registration_by_class.static.admitted", 0),
                            ("counters.visibility.moving_overlaps", 3), ("counters.multiview.raster_hits", 5),
                            ("counters.direct_lighting.stale_words", 1), ("gi_card_matches", 2),
                            ("counters.coverage_by_class.static.matched", True),
                            ("radiosity.temporal.retained", 0), ("radiance.weights.cache_sum", .6),
                            ("radiance.weights.out_of_range", 1), ("final_gather.lite_receivers", 1),
                            ("final_gather.restir_receivers", 3), ("counters.gi_contact.already_covered", 2),
                            ("counters.gi_contact.bent", 0), ("counters.gi_contact.bent_sample.normal", [0, 0, 0])):
            sample = observation()
            mutate(sample, path, wrong)
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify.editor(editor(sample))

    def test_residency_and_submissions_cannot_claim_hits(self):
        for state in ("waiting", "residency", "unavailable"):
            s = dict(state=state, revision=23, reason="no surface cache or gi", cards=dict(cards=64))
            result = verify.editor(editor(s))
            self.assertFalse(any(row["state"] == "measured" for row in result["tasks"].values()))
            if state == "residency":
                self.assertEqual(result["resident_pages"], 64)
        self.assertEqual(light(None)["state"], "unmeasured")
        s = observation()
        s.update(gi_card_matches=0)
        s["radiance"]["matched_cards"] = 2
        s["counters"]["visibility"].update(reused_texels=0, retraced_texels=508)
        s["counters"]["direct_lighting"]["shared_word_reads"] = 0
        s["counters"]["gi_contact"] = None
        s["final_gather"].update(restir_receivers=0, restir_fallback=5)
        result = light(still(s))
        self.assertEqual(result["cards"]["gi_gather_matches"], 0)
        for key in ("P-L06", "P-L09", "P-L12", "P-L15"):
            self.assertNotEqual(result["tasks"][key]["state"], "measured")

    def test_explicit_software_fallback_never_reports_contact_or_probe_work(self):
        sample = observation()
        draw = sample["submissions"]
        disabled = draw["passes"]["probe_visibility"]
        draw.update(trace_scene_attached=False, trace_camera_supported=False, trace_scene_live=False)
        draw["passes"] = dict.fromkeys(draw["passes"], disabled)
        shot = dict(status="no_surface_cache_or_gi", regional=False, shot_frame=72, draw_submissions=draw)
        self.assertEqual(light(shot)["tasks"]["P-L15"]["state"], "fallback")
        shot["surface_cache"] = sample["cards"]
        with self.assertRaises(ValueError):
            light(shot)

    def test_spatial_filter_needs_positive_neighbours_and_a_stored_change(self):
        s = observation()
        p = s["counters"]["probe_filter"] = dict(cells=12, shared=8, positive_taps=30, radiance_changed=0)
        self.assertEqual(light(still(s))["tasks"]["P-L16"]["state"], "fallback")
        p["radiance_changed"] = 5
        shot = light(still(s))["tasks"]["P-L16"]
        self.assertEqual(shot, verify.editor(editor(s))["tasks"]["P-L16"])
        self.assertEqual(shot["state"], "measured")
        with self.assertRaises(ValueError):
            verify.probe_filter(p, False)
        for key, wrong in (("cells", 7), ("radiance_changed", 9), ("positive_taps", 7),
                           ("positive_taps", 65), ("shared", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.probe_filter(dict(p, **{key: wrong}), True)

    def test_hair_needs_current_probe_light_before_reporting_a_change(self):
        s = observation()
        self.assertEqual(light(still(s))["tasks"]["P-L05"]["state"], "unmeasured")
        lanes = s["counters"]["groom"] = {
            lane: dict(queries=0, attenuated=0, radiance_changed=0, max_loss=None)
            for lane in ("screen", "traced")}

        def state():
            frame = light(still(s))["tasks"]["P-L05"]
            self.assertEqual(frame, verify.editor(editor(s))["tasks"]["P-L05"])
            return frame["state"]

        self.assertEqual(state(), "unmeasured")
        lanes["traced"].update(queries=6, max_loss=0.)
        self.assertEqual(state(), "fallback")
        lanes["traced"].update(attenuated=4, max_loss=55050 / 65535)
        self.assertEqual(state(), "partial")
        lanes["traced"]["radiance_changed"] = 1
        self.assertEqual(state(), "measured")
        lanes["traced"]["radiance_changed"] = 0
        lanes["screen"].update(queries=2, attenuated=1, radiance_changed=1, max_loss=.1)
        with self.assertRaisesRegex(ValueError, "without a screen trace"):
            state()
        passes = s["submissions"]["passes"]
        passes["screen_trace_gi"] = dict(passes["screen_probes"])
        self.assertEqual(state(), "measured")
        with self.assertRaises(ValueError):
            verify.groom(lanes, False, True)
        for path, wrong in (("traced.queries", 3), ("screen.radiance_changed", 2),
                            ("traced.max_loss", float("nan")), ("screen.max_loss", None),
                            ("screen.max_loss", .99), ("traced.queries", True)):
            bad = deepcopy(lanes)
            mutate(bad, path, wrong)
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify.groom(bad, True, True)

    def test_far_field_requires_both_lanes_and_actual_rgb_changes(self):
        s = observation()
        passes = s["submissions"]["passes"]
        passes["rt_reflection_trace"] = dict(passes["surface_cache"])
        s["radiance"]["misses"] = 5
        lanes = dict(schema="eo-far-field/1",
                     diffuse_probes=dict(queries=3, misses=1, triangle_hits=2, used=1, changed=1),
                     reflections=dict(queries=4, misses=2, triangle_hits=2, used=1, changed=1))
        s["counters"]["far_field"] = lanes
        self.assertEqual(light(still(s))["tasks"]["P-L03"]["state"], "measured")
        self.assertEqual(verify.editor(editor(s))["tasks"]["P-L03"]["state"], "measured")
        for path, wrong in (("radiance.misses", 2), ("regional", True),
                            ("submissions.passes.rt_reflection_trace", passes["probe_visibility"]),
                            ("counters.far_field.reflections.changed", 2),
                            ("counters.far_field.diffuse_probes.misses", 2)):
            altered = deepcopy(s)
            mutate(altered, path, wrong)
            altered["submissions"]["regional"] = altered["regional"]
            with self.subTest(path=path), self.assertRaises(ValueError):
                light(still(altered))
        lanes["reflections"]["changed"] = 0
        self.assertEqual(light(still(s))["tasks"]["P-L03"]["state"], "partial")
        lanes["diffuse_probes"]["changed"] = 0
        self.assertEqual(light(still(s))["tasks"]["P-L03"]["state"], "fallback")
        for lane in ("reflections", "diffuse_probes"):
            lanes[lane] = dict.fromkeys(lanes[lane], 0)
        self.assertEqual(light(still(s))["tasks"]["P-L03"]["state"], "unmeasured")

    def test_lite_has_only_one_owner(self):
        s = observation()
        p = s["submissions"]["passes"]
        p["screen_probes"] = p["probe_visibility"]
        s["counters"]["gi_contact"] = None
        s["final_gather"].update(restir_receivers=0, restir_fallback=0, lite_receivers=2)
        self.assertEqual(light(still(s))["tasks"]["P-L11"]["state"], "measured")

    def test_require_never_promotes_a_fallback_or_unsupported_feature(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            directory = Path(d)
            (directory / "inputs.json").write_text(json.dumps(dict(editor_check=True, commits={"run": "a"*40})))
            path = directory / "04-light.lumen.json"
            path.write_text(json.dumps(editor(observation())))
            self.assertEqual(verify.main([str(path)]), 0)
            self.assertEqual(verify.main([str(path), "--require", "P-L15"]), 1)
            self.assertEqual(verify.main([d, "--require", "P-L04"]), 1)
            path.write_text(json.dumps(editor(dict(state="unavailable", reason="no surface cache or gi", revision=23))))
            self.assertEqual(verify.main([d]), 1)


def mutate(value, path, wrong):
    *keys, last = path.split(".")
    for key in keys:
        value = value[key]
    value[last] = wrong

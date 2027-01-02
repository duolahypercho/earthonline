"""Four-arm probe and paired Lite release evidence, including the native history reset."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import light_receipts, lumen_receipts as verify
from earth_perf.proof import CLIP_LIGHT_GRID
if __package__:
    from .test_lumen_receipts import paired_gi_clip
    from .test_light_receipts import save
else:
    from test_lumen_receipts import paired_gi_clip
    from test_light_receipts import save


def fixture(folder, role):
    doc = paired_gi_clip(folder, verify.FIELD, True)
    meta = verify.read(folder / "inputs.json")
    grid = folder / "capture/light-grid.json"
    save(grid, CLIP_LIGHT_GRID)
    meta["clip_light_grid"] = dict(path="capture/light-grid.json", sha256=hashlib.sha256(grid.read_bytes()).hexdigest())
    probing = role not in ("lite", "base")
    lite, adaptive, guided, spatial = (role == k for k in ("lite", "adaptive", "guided", "spatial"))
    options = {"lumen-lite": lite, "lumen-adaptive-probes": adaptive, "probe-aim-rays": guided,
               "probe-spatial-filter": spatial, "lumen-screen-probes": probing, "lumen-probe-visibility": probing,
               "lumen-fallback-list": probing, "lumen-isolated-gather": probing, "lumen-probe-cull": False,
               "lumen-restir-gather": False, "dynamic-res": False, "room-contact-shade": False, "gi-contact": False,
               "rt-gi": True, "light-field": True, "ray-waves": True, "lumen-radiance-cache": True,
               "radiance-cache": True, "scene-light-capture": True, "light-samples": True, "devlogs": True}
    args = meta["args"] = meta["args"][:4] + [("--" if yes else "--no-")+key for key, yes in options.items()]
    path = folder / meta["camera"]["path"]
    spec, = verify.read(path)
    spec.pop("hour_end")
    spec.update(seconds=.1, fps=60, keys=[dict(t=t/60, eye=[x, 1, 0], look_at=[x, 1, -1])
                                          for t, x in [(0, 0), (1, 30), (2, 31), (3, 31), (4, 31), (6, 31)]])
    save(path, [spec])
    meta["camera"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    save(folder / "inputs.json", meta)
    doc["command_line"] = ["app", "--measured-defaults", "--clip", str(path), *args[2:], "--out", str(folder)]
    doc["sequence"].update(keys=spec["keys"], seconds=.1, written_fps=60, written_frames=7)
    doc.update(width=160, height=120, sun_clock="fixed")
    png = (folder / "road/0000.png").read_bytes()
    template = doc["frames"][1]
    doc["frames"] = []
    for t in range(7):
        clock = 31+t
        reset = t == 1
        row = deepcopy(template)
        name = f"road/{t:04}.png"
        (folder / name).write_bytes(png[:16]+struct.pack(">II", 160, 120)+png[24:])
        row.update(file=name, frame=t, sim_frame=t, t_s=t/60, sun_sim_time_s=t/60, time_of_day=14,
                   eye=light_receipts.clip_camera(spec["keys"], t/60)[:3])
        row["radiance_cache"].update(frames=clock, traced_frames=clock, probes_updated=clock)
        receipt = row["lumen_evidence"]
        receipt.update(shot_frame=t, gi_trace=clock)
        receipt["draw_submissions"]["shot_frame"] = t
        passes = receipt["draw_submissions"]["passes"]
        if not probing:
            for key in ("screen_probes", "probe_visibility"):
                passes[key] = passes["screen_trace_gi"]
        for p in passes.values():
            if p["status"] == "submitted":
                p.update(before=clock-1, after=clock)
        info = row["lumen"]
        info["radiance_cache"]["submitted_frames"] = clock
        grid_status = info["radiance_coverage"]
        grid_status["frames"] = clock
        grid_status["history"].update(last_reset_frame=30, frames_without_reset=t+1)
        cache = receipt["surface_cache"]
        cache["frames"] = clock
        if lite:
            cache["final_gather"].update(lite_receivers=1200, lite_fallback=100)
        if spatial:
            cache["counters"]["probe_filter"] = dict(cells=60, shared=14, positive_taps=17, radiance_changed=4)
        if probing:
            cache["counters"]["probe_trace"] = dict(tiles=80, probes=12, rays=768, child_probes=int(adaptive),
                                                     child_elected=2*int(adaptive), child_attempts=14*int(adaptive),
                                                     child_rays=64*int(adaptive), child_receivers=7*int(adaptive))
        info["final_gather"]["owner"] = "screen probes" if probing else "lumen-lite" if lite else "receiver rays"
        info["final_gather"]["lite"].update(requested=lite, specialized=lite, active=lite, supported=True,
                                             submitted_frames=clock if lite else 0, reason=None if lite else "not requested")
        def route(on):
            return dict(requested=on, active=on, reason=None if on else "not requested")
        plan = dict(gi_frame=clock, rays=768, even_rays=768, probes=12, probes_without_last_frame=12 if reset else 1,
                    same_ray_count=True, shared_blocks=0 if reset else 4, cells_with_more_rays=0 if reset else 4)
        info["probe_sampling"] = dict(gi_frame=clock if probing else None, waves=probing, guided=route(guided),
                                      adaptive=route(adaptive), filter=route(spatial), filter_mode=2 if spatial else 0,
                                      placements=dict(gi_frame=clock, refused=14, children=2) if adaptive else None,
                                      guided_plan=plan if guided else None)
        layers = {k: dict(size=([160,120] if not k.startswith("gi_") else [80,60]), side=4, patches=[])
                  for k in ("normal", "environment", "diffuse_factor", "gi_depth", "gi_irradiance", "gi_moments")}
        stamp = dict(scene_frame=81+t, gi_trace=clock, gi_frame=clock, submitted_frames=0, active=False,
                     light_field=True, room_shade_made=False)
        gi_route = dict(frame=clock, active=[160,120], status="recorded", patches=[], contact=stamp)
        adds = dict(state="recorded", scene_frame=81+t, size=[160,120], taps=[])
        for index, uv in enumerate(CLIP_LIGHT_GRID):
            pixel = light_receipts.address(uv, [160,120])
            hp = [v//2 for v in pixel]
            donor = int(probing and index != 0)
            value = 1. + float(lite or adaptive and not donor or spatial or guided and not reset)
            rgb = [value]*3
            age = 1 if reset else 3
            for k, layer in layers.items():
                rgba = dict(normal=[1.]*4, environment=[1.]*4, diffuse_factor=[1.]*4, gi_depth=[3., 1., donor, 1],
                            gi_irradiance=[*rgb, 0.], gi_moments=[age, 0., 0., 0.])[k]
                layer["patches"].append(dict(pixel=hp if k.startswith("gi_") else pixel, rgba=rgba,
                                             origin=[v-2 for v in hp]))
            adds["taps"].append(dict(pixel=pixel, adds=1, ao=1., fade=1., support=1.))
            patch = dict(raster_pixel=pixel, half_pixel=hp, trace_pixel=pixel, filtered_rgb=rgb,
                         effective_history_frames=age, lite_field=lite if not probing else None,
                         gather=("screen_probes" if donor else "per_receiver") if probing else "unclassified",
                         donor_key=donor if probing else None, ownership_mask=1 if probing else None,
                         owns_pixel=True if probing else None)
            if not probing:
                patch["edge"] = dict(near=dict(half_pixel=hp.copy(), depth=3., rgb=rgb, lite_field=lite),
                                     far=dict(half_pixel=[hp[0]+1, hp[1]], depth=4., rgb=[3.]*3, lite_field=lite))
            gi_route["patches"].append(patch)
        row["light_samples"] = dict(uv=CLIP_LIGHT_GRID, frame=81+t, layers=layers, gi_route=gi_route,
                                     contact_composite=adds)
        doc["frames"].append(row)
    save(folder / "road.json", doc)
    return doc


class ProbeReceipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make(self, *roles):
        self.inputs = {k:self.root/k for k in roles}
        self.docs = {k:fixture(self.inputs[k], k) for k in roles}

    def gate(self, expected, *, partial=False):
        for k, doc in self.docs.items():
            save(self.inputs[k]/"road.json", doc)
        names = list(map(str, self.inputs.values()))
        args = [names[0], "--against", names[1]]
        if not partial and len(names) == 4:
            args += ["--probe-arms", *names[2:]]
        output = io.StringIO()
        error = io.StringIO()
        with redirect_stdout(output), redirect_stderr(error):
            code = verify.main([*args, "--require", "P-L11" if len(names)==2 else "P-L16"])
        self.assertEqual(code, expected, error.getvalue())
        return json.loads(output.getvalue()) if code < 2 else error.getvalue()

    def test_lite_needs_an_actual_field_tap_and_matched_edge(self):
        self.make("lite", "base")
        report = self.gate(0)
        self.assertEqual(report["comparison"][0]["boundary"]["mean_contrast_delta"], -1.)
        for frame in self.docs["lite"]["frames"]:
            for p in frame["light_samples"]["gi_route"]["patches"]:
                p["lite_field"] = False
                p["edge"]["near"]["lite_field"] = False
        self.gate(1)

    def test_all_probe_owners_share_a_fixed_reference(self):
        self.make("adaptive", "fixed", "spatial", "guided")
        self.assertEqual(self.gate(0)["comparison"][0]["resets"], 1)
        self.gate(1, partial=True)
        self.docs["guided"]["frames"][2]["lumen"]["probe_sampling"]["guided_plan"]["gi_frame"] -= 1
        self.gate(1)

    def test_boundary_requires_the_same_surfaces_and_actual_darker_field_side(self):
        self.make("lite", "base")
        for row in self.docs["lite"]["frames"]:
            for tap in row["light_samples"]["gi_route"]["patches"]:
                tap["edge"]["far"]["depth"] += 1
        self.gate(1)
        for doc in self.docs.values():
            for row in doc["frames"]:
                for tap in row["light_samples"]["gi_route"]["patches"]:
                    tap["edge"]["far"]["depth"] = 4.
                    tap["edge"]["near"]["lite_field"] = False
                    tap["edge"]["near"]["half_pixel"][1] -= 1
                    tap["edge"]["far"]["half_pixel"][1] -= 1
        self.gate(1)
        tap["edge"]["far"]["half_pixel"][0] += 5
        self.assertIn("Invalid Lite edge", self.gate(2))

    def test_history_and_control_do_not_accept_a_single_aggregate(self):
        self.make("lite", "base")
        sample = self.docs["lite"]["frames"][0]["light_samples"]
        sample["gi_route"]["patches"][0]["lite_field"] = None
        self.gate(1)
        self.docs["base"]["frames"][0]["light_samples"]["gi_route"]["patches"][1]["lite_field"] = True
        self.assertIn("receiver-ray control", self.gate(2))

    def test_spatial_only_and_mismatched_material_cannot_pass(self):
        self.make("adaptive", "fixed", "spatial", "guided")
        on, off = (str(self.inputs[k]) for k in ("spatial", "fixed"))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(verify.main([on, "--against", off, "--require", "P-L16"]), 1)
        for p in self.docs["guided"]["frames"][3]["light_samples"]["layers"]["diffuse_factor"]["patches"]:
            p["rgba"][0] = 0.
        self.assertIn("no common traced receiver", str(self.gate(1)["probe_pair"]["gaps"]))

    def test_count_is_the_current_uniform_direction_budget(self):
        self.make("adaptive", "fixed", "spatial", "guided")
        def trace(role):
            return self.docs[role]["frames"][2]["lumen_evidence"]["surface_cache"]["counters"]["probe_trace"]
        trace("fixed")["rays"] -= 1
        self.assertIn("Fixed uniform", self.gate(2))
        trace("fixed")["rays"] += 1
        trace("guided")["rays"] -= 1
        self.assertIn("Guided counts", self.gate(2))
        trace("guided")["rays"] += 1
        trace("adaptive")["child_receivers"] = 15
        self.assertIn("Child probes", self.gate(2))

    def test_fixed_grid_must_match_each_role_on_motion_and_reset(self):
        self.make("adaptive", "fixed", "spatial", "guided")
        for role, doc in self.docs.items():
            for tick in (1, 2):
                with self.subTest(role=role, tick=tick):
                    row = doc["frames"][tick]
                    original = deepcopy(row)
                    trace = row["lumen_evidence"]["surface_cache"]["counters"]["probe_trace"]
                    trace.update(probes=11, rays=704)
                    if role == "guided":
                        plan = row["lumen"]["probe_sampling"]["guided_plan"]
                        plan.update(probes=11, rays=704, even_rays=704, probes_without_last_frame=11 if tick == 1 else 1)
                    self.assertIn("Uniform probe grid", self.gate(2))
                    doc["frames"][tick] = original

    def test_uniform_grid_can_change_across_a_cut_when_all_arms_agree(self):
        self.make("adaptive", "fixed", "spatial", "guided")
        for doc in self.docs.values():
            row = doc["frames"][1]
            row["lumen_evidence"]["surface_cache"]["counters"]["probe_trace"].update(probes=9, rays=576)
        plan = self.docs["guided"]["frames"][1]["lumen"]["probe_sampling"]["guided_plan"]
        plan.update(probes=9, probes_without_last_frame=9, rays=576, even_rays=576)
        result = self.gate(0)["comparison"][0]
        reset, = result["reset_checks"]
        self.assertEqual(reset["frame"], 1)
        self.assertEqual(reset["fixed_rays"], 576)
        self.assertEqual(reset["guided_rays"], 576)
        self.assertEqual(reset["adaptive_extra_rays"], 64)
        self.assertGreater(reset["matched_receivers"], 0)
        self.assertEqual(result["draws"][2]["directions"]["fixed_rays"], 768)

    def test_guided_shortfall_and_child_cost_are_separate_from_the_fixed_control(self):
        self.make("adaptive", "fixed", "spatial", "guided")
        for tick, row in enumerate(self.docs["guided"]["frames"]):
            if tick == 1:
                continue
            # Four shared blocks free twelve directions, but only three
            # bright recipients can take extra samples on this draw.
            plan = row["lumen"]["probe_sampling"]["guided_plan"]
            plan.update(rays=765, same_ray_count=False, cells_with_more_rays=3)
            row["lumen_evidence"]["surface_cache"]["counters"]["probe_trace"]["rays"] = 765
        result = self.gate(0)["comparison"][0]
        self.assertEqual(result["resets"], 1)
        self.assertGreater(result["recovered_frames"], 0)
        for tick, draw in enumerate(result["draws"]):
            self.assertIs(draw["reset"], tick == 1)
            counts = draw["directions"]
            self.assertEqual((counts["tiles"], counts["probes"], counts["fixed_rays"]), (80, 12, 768))
            self.assertEqual(counts["guided_even_rays"], 768)
            self.assertEqual(counts["guided_unused"], 0 if tick == 1 else 3)
            for role, m in counts["measured"].items():
                self.assertEqual(m["uniform_rays"], 765 if role == "guided" and tick != 1 else 768)
                self.assertEqual(m["child_rays"], 64 if role == "adaptive" else 0)
                self.assertEqual(m["total_rays"], m["uniform_rays"] + m["child_rays"])
                self.assertEqual(m["total_minus_fixed"], m["total_rays"] - 768)
        # The trace and plan can agree yet claim an impossible number of
        # reallocated slots under the unculled 2x2 sharing rule.
        plan["cells_with_more_rays"] = 4
        self.assertIn("Guided counts", self.gate(2))

    def test_wrong_owner_cannot_hide_behind_matching_totals(self):
        self.make("adaptive", "fixed", "spatial", "guided")
        fixed = self.docs["fixed"]["frames"][1]
        selected = fixed["lumen"]["probe_sampling"]["guided"]
        selected.update(active=True, reason=None)
        self.assertIn("Wrong guided control", self.gate(2))
        selected.update(active=False, reason="not requested")
        trace = fixed["lumen_evidence"]["surface_cache"]["counters"]["probe_trace"]
        trace.update(child_attempts=1, child_elected=1, child_probes=1, child_rays=64, child_receivers=1)
        self.assertIn("Impossible probe counts", self.gate(2))

    def test_no_child_response_no_guidance_or_no_positive_filter(self):
        self.make("adaptive", "fixed", "spatial", "guided")
        for frame in self.docs["adaptive"]["frames"]:
            counters = frame["lumen_evidence"]["surface_cache"]["counters"]
            counters["probe_trace"]["child_receivers"] = 0
        for frame in self.docs["spatial"]["frames"]:
            frame["lumen_evidence"]["surface_cache"]["counters"]["probe_filter"]["radiance_changed"] = 0
        for frame in self.docs["guided"]["frames"]:
            frame["lumen"]["probe_sampling"]["guided_plan"].update(shared_blocks=0, cells_with_more_rays=0)
        gaps = self.gate(1)["probe_pair"]["gaps"]
        for role in ("adaptive", "spatial", "guided"):
            self.assertIn("no matched " + role, str(gaps))

    def test_camera_cut_requires_fresh_gi_and_an_empty_guide(self):
        self.make("adaptive", "fixed", "spatial", "guided")
        row = self.docs["guided"]["frames"][1]
        row["lumen"]["probe_sampling"]["guided_plan"]["probes_without_last_frame"] -= 1
        self.assertIn("Guided history crossed", self.gate(2))
        row["lumen"]["probe_sampling"]["guided_plan"]["probes_without_last_frame"] += 1
        samples = row["light_samples"]
        samples["layers"]["gi_moments"]["patches"][0]["rgba"][0] = 4.
        samples["gi_route"]["patches"][0]["effective_history_frames"] = 4.
        self.assertIn("history survived", self.gate(2))

    def test_foreign_executable_and_different_hidden_control_are_rejected(self):
        self.make("adaptive", "fixed", "spatial", "guided")
        self.docs["guided"]["build"]["exe_sha256"] = "d"*64
        self.assertIn("executable changed", self.gate(2))
        path = self.inputs["guided"] / "inputs.json"
        meta = verify.read(path)
        meta["args"].append("--new-control")
        save(path, meta)
        self.assertIn("Changed probe control", self.gate(2))

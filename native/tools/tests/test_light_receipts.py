"""Functional checks for the native fixed-light receipt verifier."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import light_receipts as check

if __package__:
    from .test_lumen_receipts import observation, still
else:
    from test_lumen_receipts import observation, still


def save(path, value):
    path.write_text(json.dumps(value))


def replace(path, edit):
    data = json.loads(path.read_text())
    edit(data)
    save(path, data)


def fixture(root, reference=False, *, vsm=True, defaults=(), contact=None):
    poses = [{"name": "street", "time_of_day": 14}, {"name": "shop", "time_of_day": 22}]
    (root / "capture").mkdir(parents=True)
    camera = root / "capture/shots.json"
    save(camera, poses)
    args = ["--shots", "plan", "--play-look", "--light-samples", "--scene-light-capture",
            "--virtual-shadow-maps" if vsm else "--no-virtual-shadow-maps",
            "--no-restir-di" if reference else "--restir-di"]
    if contact is not None:
        args.extend(["--devlogs", "--no-room-contact-shade", "--gi-contact" if contact else "--no-gi-contact"])
    command = ["app", "--rt-people-receivers", "--physical-materials", "--rt-gi", "--rt-reflect",
               *defaults, "--shots", str(camera), *args[2:], "--out", str(root)]
    save(root / "inputs.json", dict(args=args, commits={"test": "a"*40},
         camera=dict(path="capture/shots.json", sha256=hashlib.sha256(camera.read_bytes()).hexdigest()),
         light_check=dict(reference=reference, frames=72, poses=["street", "shop"], probes="renderer defaults")))
    receipts = []
    for i, spec in enumerate(poses):
        name = spec["name"]
        frame = (i+1)*72
        entry = dict(name=name, frame=frame)
        receipts.append(entry)
        # Grayscale ramp. The first stored PFM row is the bottom of the image.
        add = 0 if reference else 2
        values = [float(x + add) for x in range(100)]
        pfm = b"PF\n10 10\n-1.0\n" + b"".join(struct.pack("<fff", v, v, v) for v in values)
        (root / (name+".scene.pfm")).write_bytes(pfm)
        (root / (name+".png")).write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", 10, 10))
        luminance = {f"p{q:02d}": values[math.floor(99*q/100+0.5)] for q in (1, 10, 50, 90, 99)}
        scene = dict(source="10x10 Rgba16Float mips 1", frames_noted=frame, png=name+".png",
                     cd_per_unit=1, luminance_cd_m2=dict(n=100, **luminance))
        save(root / (name+".scene.json"), scene)
        sample = dict(stride=8, candidates=30, mapped=27, misses=3, overflow=1)
        counters = dict(plans=72, requested=76, mapped=68, unmapped=8, allocations=5,
                        invalidated=3, evicted=1, static_redraws=8, static_reuse=60,
                        posed_redraws=68, receipts=70, depth_samples=sample)
        pages = dict(active=True, allocated=True, fallback_reason="projected_c0_overlap",
                     mapped=1, requested=2, totals=dict(counters, held=4),
                     shot=dict(counters, held_before=3, held_after=4))
        taa = dict(frames=72, fixed_frames=72, scene_light=scene, feedback=dict(virtual_shadow_maps=pages))
        full_pixels = [[5, 5], [5, 8], [3, 8], [8, 8]]
        half_pixels = [[3, 3], [3, 4], [1, 4], [4, 4]]
        layer = dict(size=[10, 10], side=1, patches=[dict(pixel=p, origin=p, rgba=[1, 0, 0, .5]) for p in full_pixels])
        samples = dict(frame=frame, uv=check.UV, layers=dict(normal=layer, diffuse_factor=layer, resolved=layer))
        masks = dict(frame=frame, count=4, opaque=15, glass=0, no_primary=0,
                     opaque_with_response=15, nonzero_di_texel=None)
        sources = dict(attempted=1, kept=1, overflow=0, capacity=1024, eligible=1,
                       eligible_words=[1], eligible_by_kind={"0": 1}, clustered_eligible=1,
                       unclustered_eligible=0)
        routes = dict(active=not reference, fallback_reason="disabled" if reference else None,
                      path="clustered" if reference else "stochastic", source_list="sky_frame",
                      eligible_diffuse_routes=dict(stochastic=0 if reference else 15,
                                                   clustered=15 if reference else 0, path_trace=0))
        bits = dict(opaque=1, props=2, vehicles=4, people=8)
        routes["eligible_diffuse_routes"]["bits"] = bits
        for key in bits:
            routes[key] = dict(owner="raster" if reference else "megalights")
        routes["people"]["reason"] = "disabled" if reference else "opaque_diffuse"
        routes.update(translucent=dict(owner="forward", reason="no_opaque_diffuse"),
                      hair=dict(owner="material", reason="strand_lobe", opaque_people_base=routes["people"]),
                      vehicle_slots=0 if reference else 1,
                      history_validation="unavailable" if reference else "raw_slot_payload",
                      shadow_history=False, tube_shadows=False, top_shadows=False)
        if reference:
            routes.update(dispatch=None, ordered=False, fresh_pick=False, final_visibility=False)
            entry.update(reference=True)
        else:
            masks.update(nonzero_di_texel=15)
            samples["layers"]["restir_diffuse"] = dict(size=[5, 5], side=1,
                patches=[dict(pixel=p, origin=p, rgba=[2, 2, 2, 1]) for p in half_pixels])
            size = [5, 5, 10, 10]
            views = []
            data = bytearray()
            for index in range(72):
                views.append(dict(active=[10, 10], allocation=[10, 10], previous=[10, 10],
                                  had_history=index > 0, parity=index%2))
                data.extend(bytes(144) + struct.pack("<5I", *size, i*72+index)
                            + bytes(44) + struct.pack("<I", 1) + bytes(64))
            data.extend(bytes(8*4*64))
            path = root / (name+".restir.bin")
            path.write_bytes(data)
            sha = hashlib.sha256(data).hexdigest()
            taps = [[2, 2], [2, 4], [1, 4], [4, 4]]
            entry.update(sha256=sha, schema="restir-shot-v1", probes=taps, min_lights=1, max_lights=1)
            routes.update(dispatch=frame-1, active_size=[10, 10], allocation_size=[10, 10],
                          ordered=False, fresh_pick=False, final_visibility=False)
            taa["restir_inputs"] = dict(counts=[1]*72, views=views, first_seed=i*72, file=path.name,
                bytes=len(data), sha256=sha, source="standalone_restir_di", scene_frame=frame,
                frames=72, size=size, half_xy=taps, ordered_proposals=False, split_direct=False,
                schema="restir-shot-v1", merged=False, final_visibility=False, sample_from=65,
                final_list=sources)
        direct = dict(routes=routes, receiver_probes=masks, sky_frame=sources,
                      local_atlas=dict(active=False, fallback_reason="disabled"),
                      source_status="standalone_inactive" if reference else "sky_frame",
                      vsm=dict(active=True, fallback_reason="projected_c0_overlap", mapped=1))
        if not vsm:
            direct["vsm"] = dict(active=False, fallback_reason="disabled", mapped=None)
            taa["feedback"]["virtual_shadow_maps"] = dict(direct["vsm"], allocated=False, shot=None)
        inactive = dict(requested=False, active=False, reason="not requested")
        extra = dict(rendering_at_shot_end=dict(gi_contact=False, room_contact_shade=0,
                                               lumen=dict(gi_contact=inactive)))
        if contact is not None:
            receipt = observation()
            if not contact:
                del receipt["counters"]["gi_contact"]
            taa["lumen_evidence"] = still(receipt)
            status = dict(requested=contact, compiled=contact, active=contact,
                          submitted_frames=frame if contact else 0, reason=None if contact else "not requested")
            extra.update(rendering_at_shot_end=dict(gi_contact=contact, lumen=dict(gi_contact=status),
                                                   room_contact_shade=0),
                         rt=dict(gi=dict(asked=True, live=True, stats=dict(gi_contact_frames=status["submitted_frames"]),
                                         config=dict(weight=1.0)), shot=dict(gi=dict(frames=72, traced_frames=72))))
        save(root / (name+".json"), dict(name=name, file=name+".png", input=spec, weather="clear",
            command_line=command, build=dict(commit="a"*40, checkout_commit="a"*40, profile="release",
                checkout_changed_tracked_files=0, exe_sha256="e"*64), **extra,
            time_of_day=spec["time_of_day"], resolved=dict(eye=[i, 2, 3], yaw_rad=0, pitch_rad=0, fov_y_deg=60),
            taa=taa, light_samples=samples, light_lists=dict(gathered_by_kind={"0": 1}),
            direct_lighting=direct))
    save(root / "light-check.json", receipts)
    return root


class LightingReceipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on = fixture(Path(tmp.name) / "on")
        self.off = fixture(Path(tmp.name) / "off", reference=True)
        self.path = self.on / "shop.json"

    def test_two_poses_full_and_half_addressing_and_bottom_row(self):
        result = check.verify(self.on, self.off)
        street, shop = result["poses"]
        for got, expected in zip(street["shot"]["linear"]["probes_cd_m2"], [47, 17, 15, 20]):
            self.assertAlmostEqual(got, expected, places=12)
        self.assertEqual(shop["shot"]["frame"], 144)
        self.assertAlmostEqual(shop["linear_difference_cd_m2"]["mean_signed"], 2)
        self.assertEqual(shop["shot"]["vsm"]["returned_depth_samples"]["misses"], 3)
        self.assertEqual(shop["shot"]["vsm"]["fallback"], "projected_c0_overlap")
        self.assertFalse(shop["against"]["lights"]["active"])

    def test_exactly_one_explicit_switch(self):
        csm = fixture(self.on.parent / "csm", vsm=False)
        self.assertEqual(check.verify(csm, self.on)["contrast"], "virtual-shadow-maps")
        self.assertEqual(check.verify(self.on, self.off)["contrast"], "restir-di")
        for left, right in ((self.off, csm), (self.on, self.on)):
            with self.assertRaisesRegex(ValueError, "exactly one"):
                check.verify(left, right)
        replace(csm / "inputs.json", lambda r: r["args"].append("--virtual-shadow-maps"))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            check.verify(csm, self.on)
        replace(csm / "inputs.json", lambda r: r.update(
            args=[a for a in r["args"] if "virtual-shadow-maps" not in a]))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            check.verify(csm, self.on)

    def test_reference_requires_clustered_owners_and_no_traced_submission(self):
        path = self.off / "shop.json"
        old = path.read_bytes()
        for edit in (lambda r: r.update(path="path_trace"),
                     lambda r: r["eligible_diffuse_routes"].update(path_trace=15, clustered=0),
                     lambda r: r["people"].update(owner="megalights"),
                     lambda r: r.update(dispatch=0),
                     lambda r: r.update(fallback_reason="no_live_scene")):
            path.write_bytes(old)
            replace(path, lambda row: edit(row["direct_lighting"]["routes"]))
            with self.assertRaises(ValueError):
                check.verify(self.on, self.off)

    def test_active_receivers_disagree_with_recorded_command_or_owner(self):
        old = self.path.read_bytes()
        for edit in (lambda row: row["command_line"].remove("--restir-di"),
                     lambda row: row["build"].update(exe_sha256="f"*64),
                     lambda row: row["rendering_at_shot_end"].update(room_contact_shade=15),
                     lambda row: row["direct_lighting"]["routes"]["props"].update(owner="raster"),
                     lambda row: row["direct_lighting"]["routes"].update(vehicle_slots=0),
                     lambda row: row["direct_lighting"]["routes"].update(shadow_history=True),
                     lambda row: row["direct_lighting"]["routes"].update(tube_shadows=True),
                     lambda row: row["direct_lighting"]["routes"]["eligible_diffuse_routes"]["bits"].update(props=8)):
            self.path.write_bytes(old)
            replace(self.path, edit)
            with self.assertRaises(ValueError):
                check.verify(self.on, self.off)

    def test_split_requires_observed_route_or_reports_missing_support(self):
        defaults = ["--restir-ordered-proposals", "--restir-final-visibility", "--restir-split-direct"]
        run = fixture(self.on.parent / "limited", defaults=defaults)
        ref = fixture(self.on.parent / "reference", defaults=defaults, reference=True)

        def fallback(row):
            row["direct_lighting"]["routes"].update(final_visibility=True, history_validation="fresh_only_device_limits")
            row["taa"]["restir_inputs"].update(final_visibility=True)

        with self.assertRaisesRegex(ValueError, "expected split_direct"):
            check.verify(run, ref)
        for name in ("street", "shop"):
            replace(run / (name+".json"), fallback)
        result = check.verify(run, ref)
        self.assertEqual(result["state"], "partial")
        self.assertIn("fresh_only_device_limits", result["gaps"])
        self.assertEqual(result["poses"][0]["shot"]["lights"]["path"], "stochastic")
        # The sidecar and route agree with each other, but cannot claim a split pipeline.
        replace(run / "shop.json", lambda row: row["direct_lighting"]["routes"].update(path="split_direct"))
        replace(run / "shop.json", lambda row: row["taa"]["restir_inputs"].update(split_direct=True))
        with self.assertRaisesRegex(ValueError, "expected stochastic"):
            check.verify(run, ref)

    def test_gi_contact_needs_measured_correction_and_matched_traced_control(self):
        on = fixture(self.on.parent / "contact", contact=True)
        off = fixture(self.on.parent / "no-contact", contact=False)
        result = check.verify(on, off)
        self.assertEqual(result["contrast"], "gi-contact")
        self.assertEqual(result["state"], "observed")
        self.assertEqual(result["poses"][1]["shot"]["gi_contact"]["correction"]["state"], "measured")

        def counters(row):
            return row["taa"]["lumen_evidence"]["surface_cache"]["counters"]

        for target, edit in (
            (on, lambda r: counters(r).pop("gi_contact")),
            (on, lambda r: counters(r)["gi_contact"].update(bent=0, bent_sample=None)),
            (on, lambda r: r["taa"]["lumen_evidence"].update(shot_frame=71)),
            (off, lambda r: counters(r).update(gi_contact=observation()["counters"]["gi_contact"])),
            (off, lambda r: r["rendering_at_shot_end"].update(room_contact_shade=15)),
            (off, lambda r: r["rt"]["gi"]["config"].update(weight=0)),
            (off, lambda r: r["rt"]["shot"]["gi"].update(traced_frames=71)),
            (off, lambda r: r["rendering_at_shot_end"]["lumen"]["gi_contact"].update(active=True)),
        ):
            path = target / "shop.json"
            old = path.read_bytes()
            replace(path, edit)
            with self.assertRaises(ValueError):
                check.verify(on, off)
            path.write_bytes(old)

    def test_per_receiver_support_keeps_raw_identity_and_centre_visibility(self):
        lamp = dict(raw_slot=0, position=[0, 0, 0], kind=0, unshadowed_rgb=[1, 2, 3], centre_visible=False)
        di = json.loads(self.path.read_text())["taa"]["restir_inputs"]
        taps = [dict(half_xy=p, full_xy=[2*n for n in p], state="no_primary_receiver",
                     evaluated_slots=1, prefilter_rgba=[0]*4, filtered_rgba=[0]*4) for p in di["half_xy"]]
        first = dict(taps[0], state="measured", world=[1, 0, 2], normal=[0, 1, 0], sources=[lamp],
                     unshadowed_rgb=[1, 2, 3], centre_visible_rgb=[0, 0, 0])
        taps[0] = first
        record = dict(state="measured", scene_frame=144, roster_slots=1, samples=taps, prefilter="shaded_rgb")

        def read():
            replace(self.path, lambda data: data["taa"]["restir_inputs"].update(
                shadow_history=False, source_probes=record))
            return check.verify(self.on)["poses"][1]["shot"]["lights"]["source_probes"]["samples"]

        self.assertEqual(read()[0]["occluded"], 1)
        self.assertEqual(read()[1]["state"], "no_primary_receiver")
        for bad in (dict(half_xy=[1, 1]), dict(full_xy=[5, 5]), dict(centre_visible_rgb=[1, 2, 3]),
                    dict(evaluated_slots=0), dict(sources=[lamp, lamp]), dict(sources=[dict(lamp, kind=1)]),
                    dict(sources=[dict(lamp, position=[1, 2, 3])]), dict(sources=[dict(lamp, centre_visible=0)])):
            taps[0] = dict(first, **bad)
            with self.assertRaises(ValueError):
                read()
        taps[0] = dict(first, sources=[dict(lamp, centre_visible=True)], centre_visible_rgb=[1, 2, 3])
        self.assertEqual(read()[0]["centre_visible"], 1)
        record.update(scene_frame=143)
        with self.assertRaises(ValueError):
            read()

    def test_source_probes_use_one_mover_encoding_for_all_receivers(self):
        lamp = dict(raw_slot=0, position=[0, 0, 0], kind=0, unshadowed_rgb=[1, 0, 0], centre_visible=True)
        points = [[0, 0], [1, 0]]
        taps = [dict(half_xy=xy, full_xy=[xy[0]*2, 0], state="measured", world=[0, 0, 1],
                     normal=[0, 1, 0], evaluated_slots=1, sources=[lamp], unshadowed_rgb=[1, 0, 0],
                     centre_visible_rgb=[1, 0, 0], prefilter_rgba=[1, 0, 0, 2.25],
                     current_share=.25, filtered_rgba=[.25, 0, 0, 1]) for xy in points]
        record = dict(state="measured", scene_frame=1, roster_slots=1, samples=taps,
                      prefilter="unshadowed_rgb_and_encoded_share")
        di = dict(final_list=dict(kept=1, eligible_words=[1]), shadow_history=True, source_probes=record)

        def read():
            return check.source_probes(di, bytes(64), 0, 1, points)["samples"]

        self.assertEqual(read()[0]["current_share"], .25)
        taps[0]["prefilter_rgba"][3] = -.25
        with self.assertRaisesRegex(ValueError, "legacy DI share"):
            read()
        record["mover_encoding"] = "signed"
        with self.assertRaisesRegex(ValueError, "signed DI share"):
            read()
        taps[1]["prefilter_rgba"][3] = 2
        taps[1]["current_share"] = 0
        self.assertEqual([t["current_share"] for t in read()], [.25, 0])
        taps[0]["prefilter_rgba"][3] = -(2**-24)
        taps[0]["current_share"] = 0
        with self.assertRaisesRegex(ValueError, "current share"):
            read()
        taps[0]["current_share"] = 2**-24
        self.assertEqual(read()[0]["current_share"], 2**-24)
        taps[1]["mover_encoding"] = "offset"
        with self.assertRaisesRegex(ValueError, "mover encoding"):
            read()

    def test_composite_energy_requires_matching_even_pixel_and_material_gain(self):
        tap = dict(full_xy=[4, 8], state="accepted_lit", response_gain=[.5, .25, .25],
                   upsampled_rgb=[2, 1, 0], contribution_rgb=[1, .25, 0])
        tap["class"] = "people"
        record = dict(samples=[tap], classes=dict(people=dict(positive=1)))
        check.composite_probes(record, [[2, 4]])
        for bad in ([], [dict(tap, full_xy=[4, 9])], [dict(tap, contribution_rgb=[1, .5, 0])],
                    [dict(tap, state="accepted_dark")], [dict(tap, state="no_composite_sample")]):
            with self.assertRaises(ValueError):
                check.composite_probes(dict(record, samples=bad), [[2, 4]])

    def install_clustered_pair(self):
        points = ([4, 4], [4, 8], [2, 8], [8, 8])
        taps = [dict(full_xy=xy, state="accepted_lit", depth=.25, normal_rgb10=1023, response=[1, 0, 0, .5],
                     **{"class": "opaque"}) for xy in points]
        raster = [dict(t, candidates=1, terms=2, diffuse_rgb=[3, 0, 0], gain=.5,
                       contribution_rgb=[1.5, 0, 0]) for t in taps]
        ray = [dict(t, response_gain=[1, 0, 0], upsampled_rgb=[2, 1, 0],
                    contribution_rgb=[2, 0, 0]) for t in taps]
        empty = dict(state="no_pixels", pixels=0, no_response=0, dark_footprint=0, rejected_taps=0,
                     accepted_dark=0, positive=0, nearest_accepted=0, sample=None)
        classes = dict(opaque=dict(empty, state="positive", pixels=4, positive=4,
                                   sample=dict(pixel=points[0], linear_rgb=[2, 0, 0])),
                       props=empty, vehicles=empty, people=empty)
        active = dict(state="measured", scene_frame=144, size=[10, 10], tagged=True, classes=classes,
                      vehicle_slots=1, eligible_lights=1, glass_excluded=0, no_primary=96, samples=ray)
        off = dict(state="recorded", scene_frame=144, size=[10, 10], capacity=16, samples=raster)
        replace(self.path, lambda s: s["taa"]["restir_inputs"].update(receiver_contributions=active))
        replace(self.off / "shop.json", lambda s: s["light_samples"].update(clustered_receivers=off))

    def install_energy_pair(self):
        self.install_clustered_pair()
        sha = check.digest(bytes(64))

        def reference(shot):
            shot["direct_lighting"]["sky_frame"]["eligible_payload_sha256"] = sha
            for tap in shot["light_samples"]["clustered_receivers"]["samples"]:
                tap.update(terms=1, diffuse_rgb=[4, 0, 0], contribution_rgb=[2, 0, 0])

        path = self.off / "shop.json"
        replace(path, reference)
        retained = json.loads(path.read_bytes())["light_samples"]["clustered_receivers"]
        retained["role"] = "retained"
        for tap in retained["samples"]:
            tap.update(state="accepted_dark", diffuse_rgb=[0]*3, contribution_rgb=[0]*3)

        def active(shot):
            shot["direct_lighting"]["sky_frame"]["eligible_payload_sha256"] = sha
            di = shot["taa"]["restir_inputs"]
            di["final_list"]["eligible_payload_sha256"] = sha
            di.update(shadow_history=False, clustered_receivers=retained)
            lamp = dict(raw_slot=0, position=[0]*3, kind=0, unshadowed_rgb=[1, 2, 3], centre_visible=True)
            taps = [dict(half_xy=p, full_xy=[2*x for x in p], state="measured", evaluated_slots=1,
                         world=[1, 0, 2], normal=[0, 1, 0], sources=[lamp], unshadowed_rgb=[1, 2, 3],
                         centre_visible_rgb=[1, 2, 3], prefilter_rgba=[1, 2, 3, 1], filtered_rgba=[2, 1, 0, 1])
                    for p in di["half_xy"]]
            di["source_probes"] = dict(state="measured", scene_frame=144, roster_slots=1,
                                       samples=taps, prefilter="shaded_rgb")
        replace(self.path, active)

    def test_combined_direct_energy_observes_transferred_terms_and_separates_earlier_stages(self):
        self.install_energy_pair()
        for left, right in ((self.on, self.off), (self.off, self.on)):
            result = check.verify(left, right)["poses"][1]["combined_energy"]
            self.assertEqual((result["state"], result["matched"], result["lit_both"]), ("equal", 4, 4))
            self.assertEqual(result["ownership"], "single")
            first = result["samples"][0]
            self.assertEqual(first["combined_rgb"], [2, 0, 0])
            self.assertEqual(first["retained_terms"], 1)
            self.assertFalse(first["overlap"])
            self.assertEqual(first["projected"]["centre_visible_combined_rgb"], [1, 0, 0])
            self.assertEqual(first["projected"]["prefilter_minus_clustered_rgb"], [-1, 0, 0])
            self.assertEqual(first["projected"]["filtered_minus_clustered_rgb"], [0, 0, 0])

    def test_combined_direct_energy_tracks_the_actual_split_path(self):
        self.install_energy_pair()
        controls = ["--restir-ordered-proposals", "--restir-final-visibility",
                    "--restir-split-direct", "--lamp-pick-fresh"]
        def enable(shot):
            shot["command_line"][1:1] = controls
        for root in (self.on, self.off):
            for pose in ("street", "shop"):
                replace(root / (pose + ".json"), enable)
        for i, pose in enumerate(("street", "shop")):
            binary = self.on / (pose + ".restir.bin")
            old = binary.read_bytes()
            new = b"".join(old[n*276:(n+1)*276] + bytes(4) for n in range(72)) + bytes(8*4*32)
            binary.write_bytes(new)
            fields = dict(schema="restir-shot-v4", sha256=check.digest(new))
            replace(self.on / "light-check.json", lambda report: report[i].update(fields))

            def split(shot):
                shot["direct_lighting"]["routes"].update(path="split_direct", ordered=True, fresh_pick=True,
                    final_visibility=True, history_validation="fresh_only")
                shot["taa"]["restir_inputs"].update(**fields, bytes=len(new), ordered_proposals=True,
                                                    final_visibility=True, split_direct=True)
            replace(self.on / (pose + ".json"), split)
        result = check.verify(self.on, self.off)["poses"][1]["combined_energy"]
        self.assertEqual((result["state"], result["path"]), ("equal", "split_direct"))

    def test_residual_forward_diffuse_is_a_duplicate_even_if_total_matches(self):
        self.install_energy_pair()
        for gain in (.5, 0.):
            def overlap(shot):
                di = shot["taa"]["restir_inputs"]
                di["clustered_receivers"]["samples"][1].update(
                    state="accepted_lit" if gain else "accepted_dark", gain=gain,
                    diffuse_rgb=[2, 0, 0], contribution_rgb=[2*gain, 0, 0])
                value = [2-2*gain, 0, 0]
                di["receiver_contributions"]["samples"][1].update(upsampled_rgb=value, contribution_rgb=value)
            replace(self.path, overlap)
            result = check.verify(self.on, self.off)
            pose = result["poses"][1]["combined_energy"]
            self.assertEqual(pose["state"], "overlap")
            self.assertEqual(pose["samples"][1]["combined_minus_clustered_rgb"], [0]*3)
            self.assertIn("shop: overlap", result["gaps"])

    def test_combined_energy_rejects_cancelling_differences_and_unmeasured_receivers(self):
        self.install_energy_pair()
        original = self.path.read_bytes()

        def change(shot):
            taps = shot["taa"]["restir_inputs"]["receiver_contributions"]["samples"]
            for i, v in enumerate((0, 4)):
                taps[i].update(state="accepted_dark" if i == 0 else "accepted_lit",
                               upsampled_rgb=[v, 0, 0], contribution_rgb=[v, 0, 0])
            shot["taa"]["restir_inputs"]["receiver_contributions"]["classes"]["opaque"].update(
                positive=3, accepted_dark=1, sample=dict(pixel=[4, 8], linear_rgb=[4, 0, 0]))
        replace(self.path, change)
        result = check.verify(self.on, self.off)["poses"][1]["combined_energy"]
        self.assertEqual(result["state"], "different")
        self.assertEqual(result["ownership"], "single")
        self.assertEqual([t["combined_minus_clustered_rgb"][0] for t in result["samples"]], [-2, 2, 0, 0])
        for edit in (lambda t: t.update(depth=.1), lambda t: t.update(terms=0, state="no_supported_term"),
                     lambda t: t.update(terms=2), lambda t: t.update(normal_rgb10=5)):
            self.path.write_bytes(original)
            replace(self.path, lambda s: edit(s["taa"]["restir_inputs"]["clustered_receivers"]["samples"][1]))
            with self.subTest(edit=edit):
                self.assertEqual(check.verify(self.on, self.off)["poses"][1]["combined_energy"]["state"], "incomplete")

    def test_missing_or_cross_arm_retained_observation_cannot_establish_combined_energy(self):
        self.install_energy_pair()
        original = self.path.read_bytes()
        for edit in (lambda r: r.pop("role"), lambda r: r.update(role="reference"),
                     lambda r: r.update(scene_frame=71), lambda r: r.update(size=[9, 10])):
            self.path.write_bytes(original)
            replace(self.path, lambda s: edit(s["taa"]["restir_inputs"]["clustered_receivers"]))
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                check.verify(self.on, self.off)
        for key in ("clustered_receivers", "source_probes"):
            self.path.write_bytes(original)
            replace(self.path, lambda s: s["taa"]["restir_inputs"].pop(key))
            pose = check.verify(self.on, self.off)["poses"][1]
            self.assertEqual(pose["direct_energy"]["state"], "measured")
            self.assertIn(pose["combined_energy"]["state"], ("unavailable", "incomplete"))
        self.path.write_bytes(original)
        replace(self.path, lambda s: s["direct_lighting"]["sky_frame"].update(
            clustered_eligible=0, unclustered_eligible=1))
        combined = check.verify(self.on, self.off)["poses"][1]["combined_energy"]
        self.assertEqual(combined["reason"], "incomplete_cluster_membership")
        self.path.write_bytes(original)
        replace(self.path, lambda s: s["direct_lighting"]["local_atlas"].update(active=True, fallback_reason=None))
        combined = check.verify(self.on, self.off)["poses"][1]["combined_energy"]
        self.assertEqual(combined["reason"], "different_shadow_route")

    def test_direct_pairs_require_the_same_submitted_lamp_payload_and_receiver(self):
        self.install_clustered_pair()
        first = check.verify(self.on, self.off)
        self.assertEqual(first["state"], "partial")
        self.assertEqual(first["poses"][1]["direct_energy"]["reason"], "no_payload_identity")
        sha = check.digest(bytes(64))

        def attach(row):
            row["direct_lighting"]["sky_frame"]["eligible_payload_sha256"] = sha
            if "restir_inputs" in row["taa"]:
                row["taa"]["restir_inputs"]["final_list"]["eligible_payload_sha256"] = sha
        off = self.off / "shop.json"
        for path in (off, self.path):
            replace(path, attach)
        measured = check.verify(self.off, self.on)["poses"][1]["direct_energy"]
        self.assertEqual(measured["state"], "measured")
        self.assertEqual(measured["matched"], 4)
        self.assertEqual(measured["maximum_absolute_channel"], .5)
        self.assertAlmostEqual(measured["mean_absolute_channel"], .5/3)
        other = check.digest(bytes([1])*64)
        replace(off, lambda s: s["direct_lighting"]["sky_frame"].update(eligible_payload_sha256=other))
        self.assertEqual(check.verify(self.off, self.on)["poses"][1]["direct_energy"]["reason"],
                         "different_emitters")
        replace(self.path, lambda s: s["taa"]["restir_inputs"]["final_list"].update(eligible_payload_sha256=other))
        with self.assertRaisesRegex(ValueError, "DI payload"):
            check.verify(self.on, self.off)

    def test_no_energy_credit_for_missing_dark_or_unclustered_samples(self):
        roster = dict(eligible=1, eligible_payload_sha256=check.digest(bytes(64)), overflow=0)
        a, b = dict(submitted_di=roster, sky=roster, path="split_direct"), dict(sky=roster, unclustered_eligible=0)
        tap = dict(state="matched_surface", direct_rgb=[0, 0, 0], clustered_rgb=[0, 0, 0],
                   direct_minus_clustered_rgb=[0, 0, 0])
        pair = dict(samples=[tap])
        self.assertEqual(check.direct_energy(a, b, {})["reason"], "no_matched_surface")
        self.assertEqual(check.direct_energy(a, b, pair)["reason"], "only_dark_receivers")
        tap.update(clustered_rgb=[1, 0, 0], direct_minus_clustered_rgb=[-1, 0, 0])
        self.assertEqual(check.direct_energy(a, b, pair)["clustered_only"], 1)
        b["unclustered_eligible"] = 1
        self.assertEqual(check.direct_energy(a, b, pair)["reason"], "incomplete_cluster_membership")
        roster["overflow"] = 1
        self.assertEqual(check.direct_energy(a, b, pair)["reason"], "light_list_overflow")

    def test_receiver_pair_matches_only_same_class_depth_normal_and_response(self):
        self.install_clustered_pair()
        old, current = check.verify(self.off, self.on)["poses"]
        self.assertEqual(old["receiver_comparison"]["state"], "unavailable")
        result = current["receiver_comparison"]
        self.assertEqual(result["matched"], 4)
        self.assertEqual(result["samples"][0]["direct_minus_clustered_rgb"], [.5, 0, 0])

        def change(shot):
            rows = shot["light_samples"]["clustered_receivers"]["samples"]
            rows[0].update(depth=.5)
            rows[1].update(normal_rgb10=1022)
            rows[2].update(response=[1, 0, 0, .25])
            rows[3]["class"] = "props"

        replace(self.off / "shop.json", change)
        result = check.verify(self.on, self.off)["poses"][1]["receiver_comparison"]
        self.assertEqual(result["matched"], 0)
        for tap in result["samples"]:
            self.assertEqual(tap["state"], "different_receiver")
            self.assertNotIn("direct_minus_clustered_rgb", tap)

    def test_opaque_people_transfer_uses_non_gray_saved_surface_on_both_arms(self):
        self.install_clustered_pair()

        def person(shot):
            samples = shot["light_samples"]
            for patch in samples["layers"]["normal"]["patches"]:
                patch["rgba"][3] = 1/3
            response = [.75, .125, .25, .5]
            for patch in samples["layers"]["diffuse_factor"]["patches"]:
                patch["rgba"] = response
            if "clustered_receivers" in samples:
                rows = samples["clustered_receivers"]["samples"]
                for tap in rows:
                    tap.update(diffuse_rgb=[2, .5, 1], contribution_rgb=[1, .25, .5])
            else:
                record = shot["taa"]["restir_inputs"]["receiver_contributions"]
                classes = record["classes"]
                classes["people"], classes["opaque"] = classes["opaque"], classes["people"]
                classes["people"]["sample"]["linear_rgb"] = [1.5, .125, 1]
                rows = record["samples"]
                for tap in rows:
                    tap.update(response_gain=response[:3], upsampled_rgb=[2, 1, 4], contribution_rgb=[1.5, .125, 1])
            for tap in rows:
                tap["class"] = "people"
                tap["response"] = response

        pair = self.path, self.off / "shop.json"
        for path in pair:
            replace(path, person)
        report = check.verify(self.on, self.off)["poses"][1]["receiver_comparison"]
        self.assertEqual(report["matched"], 4)
        self.assertEqual(report["samples"][3]["receiver"], "people")
        self.assertEqual(report["samples"][3]["direct_minus_clustered_rgb"], [.5, -.125, .5])
        for path in pair:
            old = path.read_bytes()
            for layer, patch in (("normal", [1, 0, 0, 2/3]), ("diffuse_factor", [.75, .25, .125, .5])):
                replace(path, lambda shot: shot["light_samples"]["layers"][layer]["patches"][3].update(rgba=patch))
                with self.assertRaises(ValueError):
                    check.verify(self.on, self.off)
                path.write_bytes(old)

    def test_people_fallback_and_forward_owners_follow_actual_split(self):
        record = json.loads(self.path.read_text())
        routes = record["direct_lighting"]["routes"]
        command = record["command_line"]
        for disabled in ("--no-rt-people-receivers", "--no-physical-materials", "--pt-specular",
                         "--path-trace", "--pt-restir-di"):
            with self.assertRaises(ValueError):
                check.direct_route(routes, command + [disabled], False)
        for disabled in ("--no-rt-gi", "--no-rt-reflect"):
            self.assertFalse(check.people_supported(command + [disabled], True))
            self.assertTrue(check.people_supported(command + [disabled], False))
        routes["people"] = dict(owner="raster", reason="no_opaque_list")
        routes["eligible_diffuse_routes"].update(clustered=8, stochastic=7)
        with self.assertRaises(ValueError):
            check.direct_route(routes, command, False)  # The strand base cannot keep DI.
        routes["hair"]["opaque_people_base"] = routes["people"]
        for controls in (command, command + ["--no-rt-people-receivers"]):
            check.direct_route(routes, controls, False)
        for channel in ("translucent", "hair"):
            with self.assertRaises(ValueError):
                check.direct_route(dict(routes, **{channel: dict(routes[channel], owner="megalights")}), command, False)
        routes["people"]["reason"] = "opaque_diffuse"
        with self.assertRaises(ValueError):
            check.direct_route(routes, command, False)
        report = check.verify(self.on, self.off)["poses"][1]
        self.assertEqual(report["against"]["lights"]["receiver_ownership"]["people"]["reason"], "disabled")
        self.assertEqual(report["shot"]["lights"]["receiver_ownership"]["translucent"]["owner"], "forward")

    def test_architectural_glass_records_exclusion_only_at_the_same_winner(self):
        self.install_clustered_pair()

        def glass(shot):
            samples = shot["light_samples"]
            for patch in samples["layers"]["normal"]["patches"]:
                patch["rgba"][3] = 1
            shot["direct_lighting"]["receiver_probes"].update(opaque=0, opaque_with_response=0, glass=15)
            reference = "clustered_receivers" in samples
            if reference:
                record = samples["clustered_receivers"]
            else:
                record = shot["taa"]["restir_inputs"]["receiver_contributions"]
                record.update(glass_excluded=4)
                record["classes"]["opaque"] = record["classes"]["props"]
            for tap in record["samples"]:
                pixel = tap["full_xy"]
                tap.clear()
                tap.update(full_xy=pixel, state="glass_excluded", depth=.2, normal_rgb10=1023)
                if reference:
                    tap.update(candidates=2)

        off = self.off / "shop.json"
        for path in self.path, off:
            replace(path, glass)
        report = check.verify(self.on, self.off)["poses"][1]["receiver_comparison"]
        self.assertEqual((report["state"], report["matched"], report["matched_glass_exclusions"]), ("unavailable", 0, 4))
        self.assertTrue(all("direct_minus_clustered_rgb" not in tap for tap in report["samples"]))
        for path in self.path, off:
            old = path.read_bytes()

            def first(shot):
                record = (shot["light_samples"]["clustered_receivers"] if path == off else
                          shot["taa"]["restir_inputs"]["receiver_contributions"])
                return record["samples"][3]

            for fields in (dict(contribution_rgb=[0, 0, 0]), dict(depth=-1), dict(normal_rgb10=777)):
                replace(path, lambda shot: first(shot).update(fields))
                with self.assertRaises(ValueError):
                    check.verify(self.on, self.off)
                path.write_bytes(old)
        replace(off, lambda shot: shot["light_samples"]["clustered_receivers"]["samples"][1].update(depth=.8))
        rows = json.loads(off.read_text())
        older = rows["light_samples"]["clustered_receivers"]["samples"][0]
        del older["depth"], older["normal_rgb10"]
        save(off, rows)
        report = check.verify(self.on, self.off)["poses"][1]["receiver_comparison"]
        self.assertEqual(report["matched_glass_exclusions"], 2)
        self.assertEqual([s["state"] for s in report["samples"][:2]], ["no_pair", "different_receiver"])

    def test_clustered_rejects_stale_or_inconsistent_light(self):
        self.install_clustered_pair()
        path = self.off / "shop.json"
        data = path.read_bytes()
        for edit in (lambda r: r.update(scene_frame=143), lambda r: r.update(size=[9, 10]),
                     lambda r: r["samples"].pop(),
                     lambda r: r["samples"][0].update(full_xy=[5, 5]),
                     lambda r: r["samples"][0].update(candidates=17),
                     lambda r: r["samples"][0].update(state="candidate_overflow", candidates=17),
                     lambda r: r["samples"][0].update(terms=0),
                     lambda r: r["samples"][0].update(gain=.4),
                     lambda r: r["samples"][3].update(normal_rgb10=0),
                     lambda r: r["samples"][3].update(response=[1, 0, 0, 0])):
            path.write_bytes(data)
            replace(path, lambda r: edit(r["light_samples"]["clustered_receivers"]))
            with self.assertRaises(ValueError):
                check.verify(self.on, self.off)
        path.write_bytes(data)
        stale = json.loads(path.read_text())["light_samples"]["clustered_receivers"]
        replace(self.path, lambda s: s["light_samples"].update(clustered_receivers=stale))
        with self.assertRaisesRegex(ValueError, "stale clustered"):
            check.verify(self.on)

    def test_clustered_fallbacks_and_old_di_do_not_get_zero_energy_credit(self):
        self.install_clustered_pair()
        path = self.off / "shop.json"

        def change(shot):
            rows = shot["light_samples"]["clustered_receivers"]["samples"]
            for i, state in enumerate(("candidate_overflow", "unsupported_people", "ambiguous_fragment")):
                rows[i] = dict(full_xy=rows[i]["full_xy"], state=state, candidates=17 if not i else 2)

        def legacy(shot):
            tap = shot["taa"]["restir_inputs"]["receiver_contributions"]["samples"][3]
            for k in check.SURFACE:
                del tap[k]

        replace(path, change)
        replace(self.path, legacy)
        result = check.verify(self.on, self.off)["poses"][1]["receiver_comparison"]
        self.assertEqual(result["state"], "unavailable")
        self.assertEqual([r["state"] for r in result["samples"]], ["no_pair"]*3 + ["unrecorded_surface"])

    def test_checked_receiver_classes_distinguish_lit_dark_missing_and_legacy(self):
        empty = dict(state="no_pixels", pixels=0, no_response=0, dark_footprint=0,
                     rejected_taps=0, accepted_dark=0, positive=0, nearest_accepted=0, sample=None)
        classes = dict(opaque=dict(empty, state="positive", pixels=10, positive=2, no_response=8,
                                   sample=dict(pixel=[4, 2], linear_rgb=[0., 0.03, 0.])),
                       people=dict(empty, state="accepted_dark", pixels=5, accepted_dark=5, nearest_accepted=2),
                       props=empty, vehicles=dict(empty, state="no_vehicle_slots"))
        receipt = dict(state="measured", scene_frame=144, size=[10, 10], tagged=True, classes=classes,
                       vehicle_slots=0, eligible_lights=1, glass_excluded=4, no_primary=81)

        def attach(r):
            route = r["direct_lighting"]["routes"]
            route.update(vehicle_slots=0)
            route["vehicles"]["owner"] = "raster"
            route["eligible_diffuse_routes"].update(stochastic=11, clustered=4)
            r["taa"]["restir_inputs"].update(receiver_contributions=receipt)

        replace(self.path, attach)
        a, b = check.verify(self.on, self.off)["poses"]
        self.assertEqual(a["shot"]["lights"]["receiver_contributions"]["reason"], "not_recorded")
        self.assertEqual(b["against"]["lights"]["receiver_contributions"]["reason"], "disabled")
        self.assertEqual(b["shot"]["lights"]["receiver_contributions"], receipt)
        for mutate in (lambda v: v.update(scene_frame=143), lambda v: v.update(no_primary=82),
                       lambda v: v["classes"]["people"].update(nearest_accepted=6),
                       lambda v: v["classes"]["vehicles"].update(state="positive"),
                       lambda v: v["classes"]["opaque"]["sample"].update(linear_rgb=[0, 0, 0]),
                       lambda v: v["classes"]["opaque"]["sample"].update(pixel=[10, 0])):
            replace(self.path, attach)
            replace(self.path, lambda r: mutate(r["taa"]["restir_inputs"]["receiver_contributions"]))
            with self.assertRaises(ValueError):
                check.verify(self.on, self.off)

    def test_edge_receipts_preserve_filtered_ownership_and_allow_trailing_odd_pixels(self):
        empty = dict(state="no_pixels", pixels=0, no_response=0, dark_footprint=0, rejected_taps=0,
                     accepted_dark=0, positive=0, nearest_accepted=0, sample=None,
                     edge_recovered=0, edge_recovered_lit=0, edge_recovered_sample=None)
        edge = dict(pixel=[4, 4], linear_rgb=[1, .5, 0])
        opaque = dict(empty, state="rejected_taps", pixels=2, dark_footprint=1, rejected_taps=1,
                      edge_recovered=2, edge_recovered_lit=1, edge_recovered_sample=edge)
        classes = dict(opaque=opaque, props=empty, vehicles=empty, people=empty)
        record = dict(state="measured", scene_frame=21, size=[5, 5], tagged=True, classes=classes,
                      vehicle_slots=1, eligible_lights=1, glass_excluded=0, no_primary=23)
        routes = dict(active=True, vehicle_slots=1, eligible_diffuse_routes=dict(stochastic=15))

        def read(data):
            return check.receiver_contributions(dict(receiver_contributions=data), routes,
                                                dict(eligible=data["eligible_lights"]), 21, [5, 5])

        result = read(record)["classes"]["opaque"]
        self.assertEqual(result["positive"], 0)
        self.assertEqual(result["edge_recovered_sample"], edge)
        self.assertEqual(result["pixels"], 2)
        legacy = {k: v for k, v in empty.items() if not k.startswith("edge_")}
        unavailable = dict(state="unavailable", reason="no_class_channel")
        untagged = dict(record, tagged=False, classes=dict(unclassified_opaque=opaque, people=empty,
                                                          props=unavailable, vehicles=unavailable))
        self.assertEqual(read(untagged), untagged)
        dark = dict(opaque, state="no_eligible_lights", edge_recovered_lit=0, edge_recovered_sample=None)
        no_sources = dict(record, classes=dict(classes, opaque=dark), eligible_lights=0)
        self.assertEqual(read(no_sources), no_sources)
        for change in (dict(edge_recovered=3), dict(edge_recovered=True), dict(edge_recovered_lit=3),
                       dict(edge_recovered_lit=0), dict(edge_recovered_sample=None),
                       dict(edge_recovered_sample=dict(edge, pixel=[2, 2])),
                       dict(edge_recovered_sample=dict(edge, pixel=[1, 5])),
                       dict(edge_recovered_sample=dict(edge, linear_rgb=[0, 0, 0])),
                       dict(edge_recovered_sample=dict(edge, linear_rgb=[0, math.nan, 0]))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                read(dict(record, classes=dict(classes, opaque=dict(opaque, **change))))
        oversized = dict(opaque, pixels=22, rejected_taps=21, edge_recovered=22)
        filtered = dict(empty, state="positive", pixels=1, positive=1, sample=edge)
        for bad in (dict(record, classes=dict(classes, props=legacy)),
                    dict(record, classes=dict(classes, opaque=oversized), no_primary=3),
                    dict(record, classes=dict(classes, people=filtered), no_primary=22),
                    dict(record, classes=dict(classes, people=opaque), no_primary=21),
                    dict(record, classes=dict(classes, opaque=dict(opaque, state="positive"))),
                    dict(no_sources, classes=dict(classes, opaque=dict(opaque, state="no_eligible_lights"))),
                    dict(untagged, classes=dict(untagged["classes"], props=dict(unavailable, edge_recovered=1)))):
            with self.assertRaises(ValueError):
                read(bad)

    def test_unavailable_vsm_does_not_claim_zero_misses(self):
        def edit(row):
            fallback = dict(active=False, fallback_reason="atlas_too_small")
            row["taa"]["feedback"]["virtual_shadow_maps"] = dict(fallback, allocated=False, shot=None)
            row["direct_lighting"]["vsm"] = dict(fallback, mapped=None)
        replace(self.path, edit)
        pages = check.verify(self.on)["poses"][1]["shot"]["vsm"]
        self.assertTrue(pages["requested"])
        self.assertFalse(pages["active"])
        self.assertNotIn("returned_depth_samples", pages)
        self.assertEqual(pages["fallback"], "atlas_too_small")

    def test_reject_cross_frame_stale_masks_wrong_pixel_and_bad_counts(self):
        original = self.path.read_bytes()
        for key, edit in [
            ("frame", lambda r: r["light_samples"].update(frame=72)),
            ("scene", lambda r: r["taa"]["restir_inputs"].update(scene_frame=72)),
            ("dispatch", lambda r: r["direct_lighting"]["routes"].update(dispatch=0)),
            ("camera", lambda r: r["input"].update(name="street")),
            ("parity", lambda r: r["taa"]["restir_inputs"]["views"][5].update(parity=0)),
            ("receiver", lambda r: r["direct_lighting"]["receiver_probes"].update(opaque=31)),
            ("ownership", lambda r: r["direct_lighting"]["routes"]["eligible_diffuse_routes"].update(clustered=1)),
            ("eligible", lambda r: r["direct_lighting"]["sky_frame"].update(eligible_words=[2])),
            ("sample", lambda r: r["light_samples"]["layers"]["restir_diffuse"]["patches"][0].update(pixel=[2, 2])),
            ("page", lambda r: r["taa"]["feedback"]["virtual_shadow_maps"]["shot"].update(mapped=66)),
            ("miss", lambda r: r["taa"]["feedback"]["virtual_shadow_maps"]["shot"]["depth_samples"].update(misses=4)),
            ("active", lambda r: r["direct_lighting"]["vsm"].update(active=False)),
        ]:
            with self.subTest(key=key):
                self.path.write_bytes(original)
                replace(self.path, edit)
                with self.assertRaises(ValueError):
                    check.verify(self.on)

    def test_active_di_needs_its_output_layer_even_if_the_saved_input_is_valid(self):
        shot = json.loads(self.path.read_text())
        layer = shot["light_samples"]["layers"].pop("restir_diffuse")
        masks = shot["direct_lighting"]["receiver_probes"]
        masks["nonzero_di_texel"] = None
        save(self.path, shot)
        with self.assertRaisesRegex(ValueError, "active DI missing restir_diffuse at frame 144"):
            check.verify(self.on)
        for patch in layer["patches"]:
            patch["rgba"] = [0, 0, 0, 1]
        shot["light_samples"]["layers"]["restir_diffuse"] = layer
        save(self.path, shot)
        with self.assertRaisesRegex(ValueError, "wrong receiver mask nonzero_di_texel"):
            check.verify(self.on)
        masks["nonzero_di_texel"] = 0
        save(self.path, shot)
        result = check.verify(self.on)["poses"][1]["shot"]
        self.assertEqual(result["lights"]["receiver_masks"]["nonzero_di_texel"], 0)
        replace(self.off / "shop.json", lambda r: r["light_samples"]["layers"].update(restir_diffuse=layer))
        with self.assertRaisesRegex(ValueError, "stale restir_diffuse on inactive DI frame"):
            check.verify(self.off)

    def test_corrupt_linear_payload_and_stale_di(self):
        path = self.on / "street.scene.pfm"
        old = path.read_bytes()
        for bad in [old[:-4], old[:-4] + struct.pack("<f", float("nan")),
                    (self.off / path.name).read_bytes(), old.replace(b"-1.0", b"+1.0")]:
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                check.verify(self.on)
        path.write_bytes(old)
        (self.off / "shop.restir.bin").write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "stochastic"):
            check.verify(self.off)

    def test_merged_fresh_picks_and_rehashed_incorrect_header(self):
        defaults = ["--restir-ordered-proposals", "--restir-split-direct",
                    "--restir-final-visibility", "--lamp-pick-fresh"]

        def update():
            source.write_bytes(ranked)
            di.update(bytes=len(ranked), sha256=hashlib.sha256(ranked).hexdigest())
            save(path, shot)
            replace(self.on / "light-check.json",
                    lambda r: r[index].update(sha256=di["sha256"], schema=di["schema"]))

        for index, path in enumerate((self.on / "street.json", self.path)):
            shot = json.loads(path.read_text())
            shot["command_line"][1:1] = defaults
            di = shot["taa"]["restir_inputs"]
            source = self.on / di["file"]
            data = source.read_bytes()
            # One ranked input slot per frame and a single fresh tap per probe.
            ranked = bytearray(b"".join(data[i*276:(i+1)*276] + bytes(4) for i in range(72)))
            ranked.extend(bytes(8*4*32))
            di.update(ordered_proposals=True, merged=True, split_direct=True, schema="restir-shot-v4",
                      final_visibility=True)
            direct = shot["direct_lighting"]
            direct["source_status"] = "merged_list_requires_restir_inputs"
            direct["routes"].update(path="split_direct", source_list="merged_dynamic", fresh_pick=True,
                                    ordered=True, final_visibility=True, history_validation="fresh_only")
            # Distinct raw lists cannot be interpreted as stable lamp identities.
            di["final_list"].update(eligible=0, eligible_words=[0], eligible_by_kind={})
            update()
        lights = check.verify(self.on)["poses"][1]["shot"]["lights"]
        self.assertEqual(lights["submitted_di"]["eligible"], 0)
        self.assertEqual(lights["sky"]["eligible"], 1)
        ranked[208] = 0
        update()
        with self.assertRaisesRegex(ValueError, "DI frame header"):
            check.verify(self.on)

    def test_missing_completion_keeps_fallback_diagnostic(self):
        (self.on / "light-check.json").unlink()
        replace(self.path, lambda r: r["direct_lighting"]["routes"].update(
            active=False, fallback_reason="ray_queries_unavailable"))
        with self.assertRaisesRegex(ValueError, "ray_queries_unavailable"):
            check.verify(self.on)

    def test_reject_mismatched_pose_or_release(self):
        replace(self.off / "shop.json", lambda r: r["resolved"].update(yaw_rad=.3))
        with self.assertRaisesRegex(ValueError, "camera"):
            check.verify(self.on, self.off)
        replace(self.off / "inputs.json", lambda r: r["commits"].update(test="b"*40))
        with self.assertRaisesRegex(ValueError, "unmatched"):
            check.verify(self.on, self.off)


def editor(root, disabled=False):
    root.mkdir()
    switches = (["--no-light-shadows", "--headlight-shadows", "0"] if disabled else
                ["--light-shadow-moving", "--light-shadows", "16", "--headlight-shadows", "2"])
    save(root / "inputs.json", dict(args=["--play", "--no-smooth-time"]+switches, commits={"test":"a"*40},
                                    editor_check=True, atlas_check=True))
    trace = []
    for i, name in enumerate(["01-play", "11-restored"]):
        frame = 10*(i+1)+int(disabled)
        rev = f"rev-{frame}"
        trace.append(dict(image=name, revision=rev, frame=frame, panel=None, viewport=[1920, 1080],
                          camera=dict(eye_m=[0, 2, 0], forward=[0, 0, -1], fov_y_deg=52)))
        (root / (name+".png")).write_bytes(b"\x89PNG\r\n\x1a\n"+struct.pack(">I4sII", 13, b"IHDR", 1920, 1080))
        car = dict(upload_slot=4+i, kind="regional_traffic", key="000000000000000c", model=7,
                   position_m=[1, 0, -9+i], speed_m_s=1)
        tiles = []
        commands = {}
        for group in ("lamp", "headlight"):
            for kind in check.CASTERS:
                key = ("moving_lamp" if group == "lamp" and kind == "grove" else group)+"_"+kind
                n = int(key in ("lamp_agents", "headlight_city"))
                commands[key] = dict(records=n, demand=n, triangles=n*2, indirect_vertices=6*n,
                                     capacity=8192, overflow=0)
        for ident, cls in ((1, "lamp"), (16, "moving_lamp"), (20, "headlight")):
            beam = cls == "headlight"
            records = {} if cls == "lamp" else {"city" if beam else "agents":dict(triangles=2, records=1)}
            tiles.append(dict(tile=ident, origin_m=[1, 8, ident+i*int(beam)], selected=True,
                              redrawn=cls != "lamp", clustered_assignments=1+int(beam), linked_with_depth=True,
                              nonclear_texels=10, axial_depth_m=[2., 6.], depth_checksum=98+i,
                              headlight_owner=car if beam else None, owner_rejection=None,
                              vehicle_casters=[car] if cls == "moving_lamp" else [], redraw_casters=records))
            tiles[-1]["class"] = cls
        atlas = dict(frame=frame, status="measured", atlas_sequence=i+1, map_assignments_enabled=True,
                     map_commands=commands, headlight_candidate_overflow=0,
                     gather=dict(raw=6, stored=6, capacity=128, saturated=False, overflow=0),
                     selected_lamp_count=2, selected_vehicles=1, tiles=tiles, linked_tiles_with_depth=3,
                     identified_headlights=1, vehicle_sample_current=True, vehicle_sample_size=1, agent_draws=1,
                     identified_vehicle_draws=1)
        if disabled:
            atlas = dict(frame=frame, status="disabled")
        save(root / (name+".atlas.json"), dict(revision=rev, presented_frame=frame, atlas=atlas))
    save(root / "editor.json", trace)
    return root


class AtlasReceipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on = editor(Path(tmp.name) / "on")
        self.off = editor(Path(tmp.name) / "off", disabled=True)
        self.path = self.on / "11-restored.atlas.json"

    def test_match_motion_across_slot_changes_and_independent_presentation_clocks(self):
        result = check.verify_atlas(self.on, self.off)
        self.assertEqual(result["state"], "observed")
        self.assertEqual(result["gaps"], [])
        self.assertEqual({(r["role"], r["tile_class"]) for r in result["motion"]},
                         {("owner", "headlight"), ("caster", "moving_lamp")})
        self.assertEqual(result["off"]["01-play"]["frame"], 11)
        self.assertEqual(check.verify_atlas(self.on)["state"], "partial")
        self.assertEqual(check.verify_atlas(self.off)["state"], "disabled")

    def test_reused_slots_and_stationary_poses_do_not_prove_motion(self):
        original = self.path.read_bytes()
        for edit in (dict(upload_slot=4, key="0000000000000012"), dict(kind="corridor"),
                     dict(position_m=[1, 0, -9]), dict(model=11)):
            self.path.write_bytes(original)
            def update(record):
                a = record["atlas"]["tiles"]
                a[1]["vehicle_casters"][0].update(edit)
                a[2]["headlight_owner"].update(edit)
            replace(self.path, update)
            result = check.verify_atlas(self.on, self.off)
            self.assertEqual(result["motion"], [])
            self.assertIn("no_moving_owner", result["gaps"])

    def test_reject_stale_atlas_wrong_depth_and_draw_counts(self):
        original = self.path.read_bytes()
        for edit in (
            lambda r: r.update(revision="old"),
            lambda r: r["atlas"].update(frame=11),
            lambda r: r["atlas"].update(atlas_sequence=1),
            lambda r: r["atlas"]["tiles"][0].update(axial_depth_m=[10, 1]),
            lambda r: r["atlas"]["tiles"][1].update(redrawn=False),
            lambda r: r["atlas"]["tiles"][2].update(nonclear_texels=0),
            lambda r: r["atlas"]["tiles"][2].update(clustered_assignments=0),
            lambda r: r["atlas"].update(identified_headlights=0),
            lambda r: r["atlas"]["map_commands"]["lamp_agents"].update(indirect_vertices=0),
            lambda r: r["atlas"]["map_commands"]["lamp_props"].update(overflow=1),
            lambda r: r["atlas"]["gather"].update(raw=200),
        ):
            self.path.write_bytes(original)
            replace(self.path, edit)
            with self.assertRaises(ValueError):
                check.verify_atlas(self.on)

    def test_overflow_is_partial_even_on_linked_tiles(self):
        def edit(row):
            a = row["atlas"]
            a["gather"].update(raw=129, stored=128, overflow=1, saturated=True)
            a["map_commands"]["lamp_agents"].update(demand=2, capacity=1, overflow=1)
            a.update(headlight_candidate_overflow=3)
        replace(self.path, edit)
        result = check.verify_atlas(self.on, self.off)
        self.assertEqual(result["frames"]["11-restored"]["overflow"],
                         dict(gather=1, lamp_agents=1, headlight_candidates=3))
        self.assertEqual(result["motion"], [])
        self.assertEqual(result["state"], "partial")

    def test_unavailable_and_no_sources_remain_distinct(self):
        for status, state in [("unavailable", "unavailable"), ("read_failed", "unavailable"),
                              ("no_shadow_sources", "fallback")]:
            for path in self.on.glob("*.atlas.json"):
                replace(path, lambda r: r.update(atlas=dict(frame=r["presented_frame"], status=status)))
            result = check.verify_atlas(self.on)
            self.assertEqual(result["state"], state)
            self.assertEqual(result["motion"], [])

    def test_rejected_owner_and_incomplete_capture_stay_partial(self):
        def edit(row):
            a = row["atlas"]
            a["identified_headlights"] = 0
            a["tiles"][2].update(headlight_owner=None, owner_rejection="ambiguous_vehicle_source")
        replace(self.path, edit)
        result = check.verify_atlas(self.on, self.off)
        self.assertEqual(result["frames"]["11-restored"]["owner_rejections"][20], "ambiguous_vehicle_source")
        self.assertIn("no_moving_owner", result["gaps"])
        self.assertNotIn("no_moving_caster", result["gaps"])
        replace(self.on / "editor.json", lambda t: t.pop())
        with self.assertRaisesRegex(ValueError, "unpaired"):
            check.verify_atlas(self.on)
        self.path.unlink()
        self.assertIn("incomplete_editor_capture", check.verify_atlas(self.on)["gaps"])

    def test_mismatched_png_dimensions_and_unconfirmed_off(self):
        replace(self.off / "01-play.atlas.json", lambda r: r["atlas"].update(status="unavailable"))
        result = check.verify_atlas(self.on, self.off)
        self.assertIn("disabled_state_unconfirmed", result["gaps"])
        (self.on / "01-play.png").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "native image"):
            check.verify_atlas(self.on)

    def test_require_matching_camera_args_and_explicit_off(self):
        replace(self.off / "editor.json", lambda t: t[1]["camera"].update(fov_y_deg=65))
        with self.assertRaisesRegex(ValueError, "poses"):
            check.verify_atlas(self.on, self.off)
        replace(self.off / "editor.json", lambda t: t[1]["camera"].update(fov_y_deg=52))
        replace(self.off / "inputs.json", lambda r: r["args"].append("--light-shadows"))
        with self.assertRaisesRegex(ValueError, "both local"):
            check.verify_atlas(self.on, self.off)
        replace(self.off / "inputs.json", lambda r: r["args"].append("--no-lumen"))
        with self.assertRaisesRegex(ValueError, "unmatched"):
            check.verify_atlas(self.on, self.off)


def clip_fixture(folder, off=False):
    import zlib

    def png_chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    def counters(n):
        # Includes an earlier warmup, and page misses distinct from sample misses.
        return dict(plans=n, requested=2*n, mapped=n, unmapped=n, static_redraws=0, static_reuse=n,
                    posed_redraws=n, allocations=n, evicted=0, invalidated=n, receipts=n,
                    depth_samples=dict(stride=8, candidates=5*n, misses=2*n, mapped=3*n, overflow=0,
                                       clipmap_address_reads=7*n, clipmap_repeated_reads=0))

    spec = dict(name="road", seconds=0.2, fps=10, fov=74, time_of_day=14, hour_end=16, weather="clear",
                keys=[dict(t=0, eye=[0, 1, 0], look_at=[0, 1, -1]),
                      dict(t=0.2, eye=[2, 1, 0], look_at=[2, 1, -1])])
    (folder / "capture").mkdir(parents=True)
    (folder / "road").mkdir()
    plan = folder / "capture/clip.json"
    save(plan, [spec])
    args = ["--clip", "route", "--play-look", "--no-virtual-shadow-maps" if off else "--virtual-shadow-maps"]
    save(folder / "inputs.json", dict(args=args, commits={"tree": "a"*40},
         camera=dict(path="capture/clip.json", sha256=hashlib.sha256(plan.read_bytes()).hexdigest())))
    frames = []
    for n, tick in enumerate([0, 6, 12]):
        eye = [n, 1, 0]
        filename = f"road/{n:04}.png"
        (folder / filename).write_bytes(b"\x89PNG\r\n\x1a\n"
             + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
             + png_chunk(b"IDAT", zlib.compress(bytes([0, 0, n, int(off)]))) + png_chunk(b"IEND", b""))
        if off:
            pages = dict(active=False, allocated=False, fallback_reason="disabled", interval=None)
        else:
            pages = dict(active=True, allocated=True, fallback_reason=None, capacity=8, mapped=1,
                         layout="clipmap", requested=2, last_overflow_pages=0,
                         overflow_receipt=dict(mask=0, owner=1, serial=7+tick),
                         clipmap_table=dict(eye=eye, owner=1, serial=9+tick, cell_slots=[[2, 0]]),
                         totals=dict(counters(9+tick), held=1),
                         interval=dict(counters(6 if n else 1), held_before=1, held_after=1,
                                       first_sim_frame=tick-5 if n else 0, last_sim_frame=tick))
        frames.append(dict(frame=n, file=filename, sim_frame=tick, t_s=tick/60,
                           eye=eye, yaw_rad=0, pitch_rad=0, time_of_day=14+n, virtual_shadow_maps=pages))
    save(folder / "road.json", dict(mode="clip", name="road", width=1, height=1, weather="clear", command_line=args,
         time_of_day=14, day_of_year=120, world_time_s=0, switches=dict(play_look=True),
         build=dict(checkout_commit="a"*40, profile="release", checkout_changed_tracked_files=0),
         sequence=dict(seconds=0.2, sim_fps=60, written_fps=10, written_frames=3, fov_deg=74, keys=spec["keys"]),
         frames=frames))


class ClipReceipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = (Path(tmp.name) / name for name in ("on", "off"))
        clip_fixture(self.on)
        clip_fixture(self.off, True)

    def verify(self):
        return check.verify_clip(self.on, self.off)

    def test_playable_walk_uses_recorded_lens_and_refuses_stale_clips(self):
        from critic import nanite_play
        for folder, enabled in ((self.on, True), (self.off, False)):
            (folder / "result.log").write_text("clip complete")
            plan = folder / "capture/clip.json"
            replace(plan, lambda clips: clips[0].update(player=dict(steps=[dict(do="walk")])))
            flags = ["--clip", "route", "--play-look", "--virtual-shadow-maps"]
            flags += [("--" if enabled else "--no-") + k
                      for k in ("nanite-lod", "nanite-city", "posed-page-cull")]
            replace(folder / "inputs.json", lambda d: d.update(args=flags, camera=dict(
                path="capture/clip.json", sha256=hashlib.sha256(plan.read_bytes()).hexdigest())))
            doc = json.loads((folder / "road.json").read_bytes())
            doc.update(command_line=flags, settle_at_start=dict(settled=True))
            for i, row in enumerate(doc["frames"]):
                cull = dict(asked=enabled, active=enabled, people_pages=None, skinned_camera=None)
                if enabled:
                    pose = dict(valid=True, model=10, uploads=i+1)
                    sample = dict(age=1, live_source_commands=1, live_bounds_commands=1,
                                  live_fallback_commands=0, palette_at_cull=pose)
                    cull.update(people_pages=[dict(kept=1, left_out=0)],
                                skinned_camera=dict(frames=i+2, sample=sample, live_palette=pose))
                row.update(player=dict(mode="foot", body=True, feet=[i, 0, 0], step=0),
                           eye=[i, 1, 2], agent_velocity_available=True, posed_page_cull=cull)
            save(folder / "road.json", doc)
        compare = lambda: nanite_play.compare_walk(self.on, self.off)
        self.assertEqual(compare()["gaps"], [])
        with self.assertRaisesRegex(ValueError, "world-space"):
            check.verify_clip(self.on)
        for key, value, reason in (("eye", [9, 0, 0], "unmatched walk"),
                                   ("player", dict(mode="foot", body=False), "visible on-foot")):
            path = self.off / "road.json"
            original = path.read_bytes()
            replace(path, lambda d: d["frames"][1].update({key: value}))
            with self.assertRaisesRegex(ValueError, reason):
                compare()
            path.write_bytes(original)
        replace(self.on / "road.json", lambda d: d["frames"][1]["posed_page_cull"]
                ["skinned_camera"]["sample"].update(age=2))
        with self.assertRaisesRegex(ValueError, "stale walk"):
            compare()

    def test_clip_integrates_deltas_without_warmup_or_direct_light_record(self):
        result = self.verify()
        self.assertEqual(result["state"], "observed")
        clip = result["clips"]["road"]
        self.assertTrue(clip["moving"] and clip["sun_change"])
        self.assertEqual(clip["totals"]["plans"], 13)
        self.assertEqual(clip["totals"]["static_reuse"], 13)
        self.assertEqual(clip["totals"]["depth_samples"]["misses"], 26)
        self.assertEqual(clip["totals"]["depth_samples"]["clipmap_address_reads"], 91)
        self.assertEqual(clip["frames"][1]["vsm"]["window"]["first_sim_frame"], 1)
        self.assertEqual(clip["frames"][1]["off"]["fallback"], "disabled")
        self.assertNotIn("window", clip["frames"][1]["off"])
        self.assertIn("no_shadows_off_comparison", check.verify_clip(self.on)["gaps"])

    def test_clip_rejects_interval_reset_missing_maps_and_stale_table(self):
        path = self.on / "road.json"
        original = path.read_bytes()
        for edit in (lambda s: s.update(interval=None),
                     lambda s: s["interval"].update(first_sim_frame=0),
                     lambda s: s["interval"].update(last_sim_frame=5),
                     lambda s: s["totals"].update(invalidated=0),
                     lambda s: s["totals"]["depth_samples"].update(clipmap_address_reads=1),
                     lambda s: s["interval"].update(held_before=0),
                     lambda s: s["clipmap_table"].update(cell_slots=[]),
                     lambda s: s["clipmap_table"].update(serial=9),
                     lambda s: s["clipmap_table"].update(eye=[0, 1, 0]),
                     lambda s: s.update(mapped=0),
                     lambda s: s.update(last_overflow_pages=1)):
            with self.subTest(edit=edit):
                path.write_bytes(original)
                replace(path, lambda r: edit(r["frames"][1]["virtual_shadow_maps"]))
                with self.assertRaisesRegex(ValueError, "road image 1"):
                    self.verify()

    def test_clip_rejects_clock_camera_release_and_png_mismatch(self):
        path = self.off / "road.json"
        original = path.read_bytes()
        for edit in (lambda r: r["frames"][1].update(pitch_rad=1),
                     lambda r: r["frames"][1].update(time_of_day=16),
                     lambda r: r["frames"][1].update(sim_frame=5),
                     lambda r: r["frames"].pop(),
                     lambda r: r.update(world_time_s=1),
                     lambda r: r["build"].update(checkout_commit="b"*40),
                     lambda r: r["command_line"].append("--virtual-shadow-maps"),
                     lambda r: r["sequence"].update(fov_deg=55)):
            with self.subTest(edit=edit):
                path.write_bytes(original)
                replace(path, edit)
                with self.assertRaises(ValueError):
                    self.verify()
        path.write_bytes(original)
        (self.off / "road/0001.png").unlink()
        with self.assertRaisesRegex(ValueError, "0001.png"):
            self.verify()

    def test_sun_step_requires_an_observed_hold_and_the_exact_jump_tick(self):
        for root in (self.on, self.off):
            plan = root / "capture/clip.json"
            replace(plan, lambda clips: clips[0].update(hour_step_at_s=0.1))
            replace(root / "inputs.json", lambda r: r["camera"].update(sha256=check.digest(plan.read_bytes())))
            data = json.loads((root / "road.json").read_bytes())
            data["sun_clock"] = "keyed"
            for row in data["frames"]:
                row.update(time_of_day=14 if row["sim_frame"] < 6 else 16, sun_sim_time_s=12 + row["t_s"])
            save(root / "road.json", data)
        self.assertTrue(self.verify()["clips"]["road"]["sun_change"])
        for wrong in (14, 15):
            replace(self.off / "road.json", lambda d: d["frames"][1].update(time_of_day=wrong))
            with self.assertRaisesRegex(ValueError, "wrong sun clock"):
                self.verify()
        data = json.loads((self.on / "road.json").read_bytes())
        spec = json.loads((self.on / "capture/clip.json").read_bytes())[0]
        for at in (0, 0.21, True):
            with self.assertRaisesRegex(ValueError, "invalid daylight step"):
                check.clip_sequence(dict(spec, hour_step_at_s=at), data, "a"*40, True)

    def test_fixed_and_simulated_sun_must_match_the_rendered_hour(self):
        for root in (self.on, self.off):
            path = root / "capture/clip.json"
            spec = json.loads(path.read_bytes())[0]
            spec.pop("hour_end")
            save(path, [spec])
            replace(root / "inputs.json", lambda r: r["camera"].update(sha256=check.digest(path.read_bytes())))
            data = json.loads((root / "road.json").read_bytes())
            data["sun_clock"] = "fixed"
            for row in data["frames"]:
                row.update(time_of_day=14, sun_sim_time_s=12 + row["t_s"])
            save(root / "road.json", data)
        self.assertFalse(self.verify()["clips"]["road"]["sun_change"])
        for root in (self.on, self.off):
            data = json.loads((root / "road.json").read_bytes())
            data.update(sun_clock="simulation")
            for row in data["frames"]:
                row["time_of_day"] = (23.99999 + row["t_s"] / 3600) % 24
            save(root / "road.json", data)
        self.assertTrue(self.verify()["clips"]["road"]["sun_change"])
        for row in data["frames"]:
            row["time_of_day"] += 1e-6
        save(self.off / "road.json", data)
        with self.assertRaisesRegex(ValueError, "unmatched camera or clock"):
            self.verify()
        data["sun_clock"] = "fixed"
        save(self.off / "road.json", data)
        with self.assertRaisesRegex(ValueError, "wrong rendered sun"):
            self.verify()

    def test_clip_checks_true_keyed_motion_and_exact_pair(self):
        # Equality of two captures is insufficient if both camera tracks froze.
        for root in (self.on, self.off):
            replace(root / "road.json", lambda r: r["frames"][1].update(eye=[0, 1, 0]))
        with self.assertRaisesRegex(ValueError, "keyed path"):
            self.verify()
        replace(self.on / "road.json", lambda r: r["frames"][1].update(eye=[1, 1, 0]))
        replace(self.off / "road.json", lambda r: r["frames"][1].update(eye=[1.000000001, 1, 0]))
        with self.assertRaisesRegex(ValueError, "unmatched camera"):
            self.verify()

    def test_clip_switches_and_frozen_plan_must_match(self):
        replace(self.off / "inputs.json", lambda r: r["args"].append("--no-lumen"))
        with self.assertRaisesRegex(ValueError, "unmatched clip inputs"):
            self.verify()
        (self.on / "capture/clip.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.verify()

    def test_clip_preserves_fallback_and_overflow_instead_of_signing_off(self):
        def overflow(report):
            record = report["frames"][1]["virtual_shadow_maps"]
            record.update(last_overflow_pages=1, fallback_reason="projected_c0_overlap")
            record["overflow_receipt"]["mask"] = 4
            record["interval"]["depth_samples"]["overflow"] = 1
            for row in report["frames"][1:]:
                row["virtual_shadow_maps"]["totals"]["depth_samples"]["overflow"] = 1

        replace(self.on / "road.json", overflow)
        result = self.verify()
        self.assertEqual(result["state"], "partial")
        self.assertEqual(result["gaps"], ["fallback", "overflow"])
        self.assertEqual(result["clips"]["road"]["totals"]["depth_samples"]["overflow"], 1)
        replace(self.on / "road.json", lambda r: [row.update(virtual_shadow_maps=dict(
            allocated=False, active=False, interval=None, fallback_reason="atlas_too_small")) for row in r["frames"]])
        result = self.verify()
        self.assertIn("unavailable", result["gaps"])
        self.assertIsNone(result["clips"]["road"]["totals"])



def di_motion_fixture(folder, history):
    clip_fixture(folder)
    flags = ["--light-samples", "--scene-light-capture", "--restir-di", "--lamp-pick-fresh",
             "--lamp-shadow-history" if history else "--no-lamp-shadow-history"]
    replace(folder / "inputs.json", lambda r: r["args"].extend(flags))
    clip = json.loads((folder / "road.json").read_text())
    clip["command_line"].extend(flags)
    # Adjacent draws with true on/off support transitions. Use all
    # existing clip validators, including camera easing and actual PNGs.
    plan = folder / "capture/clip.json"
    spec = json.loads(plan.read_text())[0]
    spec.update(fps=60, seconds=0.1)
    spec.pop("hour_end")
    save(plan, [spec])
    replace(folder / "inputs.json", lambda r: r["camera"].update(sha256=check.digest(plan.read_bytes())))
    clip["sequence"].update(seconds=0.1, written_frames=7, written_fps=60)
    rows = []
    for i in range(7):
        name = "road/%04d.png" % i
        if i > 2:
            (folder / name).write_bytes((folder / "road/0000.png").read_bytes())
        camera = check.clip_camera(spec["keys"], i/60)
        lamp = [0., 4., float(i >= 5), 10., 1., 0., 0., 6., 0., -1., 0., 0.2, 0.8, 0., 0., 0.]
        words = list(struct.unpack("<16I", struct.pack("<16f", *lamp)))
        source = dict(raw=0, words=words, matches_previous=i not in (0, 5))
        route = dict(path="split_direct", active=True, fallback_reason=None, fresh_pick=True, ordered=True,
                     shadow_history=history, shadow_history_input=history and i > 0, top_shadows=False,
                     active_size=[1,1], allocation_size=[1,1], source_list="sky_frame",
                     dispatch=9+i, final_visibility=True)
        supported = i != 2
        free = [int(supported), 0, 0]
        shaded = [int(supported and i != 3), 0, 0]
        tap = dict(cell=[0,0], surface=[0,1,0,4], ranks=[0] if supported else [],
                   free=free, raw=shaded+[-2 if supported else -1], resolved=shaded+[1])
        if history:
            carry = int(i in (1, 4, 6))
            tap.update(raw=free+[shaded[0]], carried=[carry, carry, carry, int(supported)],
                       kept=[shaded[0], shaded[0], carry+int(supported), int(supported)])
        witness = dict(state="measured", frame=i+33, dispatch=i+9, size=[1]*4, parity=i%2, history=history,
                       history_input=route["shadow_history_input"], merged=False, top=False,
                       attempted=1, capacity=1024, sources={"0":source} if supported else {}, taps=[tap]*4)
        patches = [dict(rgba=tap["resolved"], pixel=[0,0]) for _ in check.UV]
        samples = dict(frame=i+33, uv=check.UV, di_clip=witness,
                       layers=dict(restir_diffuse=dict(size=[1,1], patches=patches)))
        rows.append(dict(frame=i, file=name, t_s=i/60, sim_frame=i, eye=camera[:3], yaw_rad=camera[3],
                         pitch_rad=camera[4], restir_receivers=route, light_samples=samples))
    clip["frames"] = rows
    save(folder / "road.json", clip)


class EditorLampReceipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.make_series(self.root, False)

    def make_series(self, root, history):
        from unittest.mock import patch
        from earth_perf import lamp_series, proof
        if __package__:
            from . import test_lamp_series as wire
        else:
            import test_lamp_series as wire

        grid = root / "capture/light-grid.json"
        grid.parent.mkdir(parents=True)
        save(grid, proof.CLIP_LIGHT_GRID)
        plan = wire.plan()
        plan["steps"].insert(2, dict(plan["steps"][0], action="move", lamp_position=[0, 4, 3]))
        args = ("--play --devlogs --scene-light-capture --light-samples --restir-di "
                "--restir-ordered-proposals --restir-final-visibility --restir-split-direct "
                "--lamp-pick-fresh --no-smooth-time").split()
        args.append("--lamp-shadow-history" if history else "--no-lamp-shadow-history")
        save(root / "inputs.json", dict(editor_check=True, args=args, commits={"app": "a"*40},
             lamp_series=plan, clip_light_grid=dict(path="capture/light-grid.json", sha256=check.digest(grid.read_bytes()))))
        editor = wire.Editor(history)
        with patch.object(lamp_series.game, "request", editor.request):
            lamp_series.inspect(root / "live", root)
        return root / "lamp-series.json"

    def test_matching_cell_needs_the_same_receiver_pose_and_surface(self):
        def verify():
            return check.verify_lamp_series(self.root)["frames"]
        before, on, shifted, walk, off, removed, restored = verify()
        self.assertEqual([r["sampled_ranks"] for r in [before, on, shifted, walk, off, removed, restored]],
                         [[], [0], [0], [0], [], [], []])
        self.assertEqual(on["same_surface_cells"], shifted["same_surface_cells"])
        self.assertGreater(on["same_surface_cells"][0]["raw_y"], 0)
        self.assertEqual(walk["same_surface_cells"], [])
        replace(self.path, lambda run: run["frames"][2]["light_samples"]["di_clip"]["taps"][0].update(
            surface=[0, 1, 0, 8]))
        self.assertEqual(verify()[2]["same_surface_cells"], [])

    def stage_record(self, run):
        for i, frame in enumerate(run["frames"]):
            samples = frame["light_samples"]
            person = frame["values"].get("object.receiver")
            lamp = frame["values"].get("light.light_1")
            on = lamp and lamp["candela"] > 0
            missing = "no_receiver_evaluation" if person else "no_receiver_target"
            rows = {k: dict(state=missing, visits=0, admitted=0, blocked=0, outside=0,
                            positive=0, peak_rgb=0.) for k in check.LAMP_RECEIVERS}
            if on:
                # The actor walks at step 3. Its result cannot fill a stationary sample.
                if i == 2:
                    rows["fog"].update(state="blocked", visits=3, blocked=2)
                else:
                    rows["fog"].update(state="positive", visits=3, admitted=2, positive=1, peak_rgb=.03)
                rows["people"].update(rows["fog"])
            samples["lamp_receivers"] = dict(state="recorded", frame=samples["frame"], change=frame["change"],
                feet=person["position"] if person else None, point_range=lamp["position"]+[lamp["range"]] if on else None,
                source_slot=10 if on else None, receivers=rows)
            frame["restir_receivers"]["fog"] = dict(owner="atmosphere", active=True, fallback_reason=None)
            frame["restir_receivers"]["history_validation"] = "fresh_shadow_share" if run["history"] else "fresh_only"

    def paired(self):
        history = self.make_series(self.root / "history", True)
        replace(self.path, self.stage_record)

        def carried(run):
            self.stage_record(run)
            # Two draws elapse between captures. One predecessor is legal
            # after moving the lamp, even when it comes back to the same cell.
            frame = run["frames"][2]
            frame["restir_receivers"]["shadow_history_input"] = True
            di = frame["light_samples"]["di_clip"]
            di["history_input"] = True
            di["sources"]["0"]["matches_previous"] = True
            di["taps"][0].update(carried=[.5, .5, 1, 1], kept=[.75, .75, 2, 1], resolved=[.75, 0, 0, 1])
            frame["light_samples"]["layers"]["restir_diffuse"]["patches"][0]["rgba"] = [.75, 0, 0, 1]

        replace(history, carried)
        return history, lambda: check.verify_lamp_series(history.parent, self.root)

    def test_paired_portal_measures_current_reference_carry_and_isolated_loss(self):
        _, verify = self.paired()
        result = verify()
        self.assertEqual((result["state"], result["gaps"]), ("observed", []))
        self.assertEqual(result["paired_portal"], dict(people=True, fog=True, hero_skin=False, strands=False))
        before, on, shifted, walk, off, removed, restored = result["steps"]
        self.assertIsNone(before["resolved_vs_raw"])
        self.assertEqual([r["counts"]["matched"] for r in (on, shifted, walk)], [1, 1, 1])
        self.assertEqual(shifted["elapsed_draws"], 2)
        self.assertEqual(shifted["counts"]["carried"], 1)
        self.assertEqual(shifted["current_vs_raw"]["peak_absolute"], 0)
        self.assertAlmostEqual(shifted["resolved_vs_raw"]["mean_signed"], -.25 * check.LW[0])
        self.assertEqual([r["counts"]["cleared"] for r in (off, removed, restored)], [1, 1, 1])

    def test_paired_rejects_wrong_control_release_plan_camera_and_other_edits(self):
        history, verify = self.paired()
        with self.assertRaisesRegex(ValueError, "explicit history"):
            check.verify_lamp_series(self.root, history.parent)
        inputs = self.root / "inputs.json"
        original = inputs.read_bytes()
        for edit in [lambda r: r["args"].append("--no-lamp-shadow-history"),
                     lambda r: r["args"].insert(0, "--lamp-shadow-history"),
                     lambda r: r["args"].append("--weather"),
                     lambda r: r["commits"].update(app="b"*40),
                     lambda r: r["lamp_series"].update(relative_height=False)]:
            inputs.write_bytes(original)
            replace(inputs, edit)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                verify()
        inputs.write_bytes(original)
        settings = self.root / "settings.json"
        save(settings, {"sky": 1})
        with self.assertRaisesRegex(ValueError, "settings"):
            verify()
        settings.unlink()
        old = self.path.read_bytes()
        for edit in [lambda row: row["camera"].update(fov_y_deg=49),
                     lambda row: row["values"]["light.existing"].update(range=9),
                     lambda row: row["restir_receivers"].update(history_validation="fresh_shadow_share")]:
            self.path.write_bytes(old)
            replace(self.path, lambda r: [edit(row) for row in r["frames"]])
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                verify()

    def test_paired_rejects_carry_predating_edit_and_stale_share_after_reset(self):
        history, verify = self.paired()
        original = history.read_bytes()
        for step, update, reason in [
                (2, dict(carried=[1, 1, 2, 1], kept=[1, 1, 3, 1]), "predates"),
                (1, dict(kept=[0, 0, 1, 1]), "stale shadow share"),
                (2, dict(raw=[1, 0, 0, 3], kept=[.5, .5, 1, 512]), "stale shadow share"),
                (3, dict(carried=[1, 1, 1, 1]), "changed source"),
                (4, dict(kept=[1, 1, 1, 1]), "without support"),
                (5, dict(carried=[1, 1, 1, 1]), "without support")]:
            history.write_bytes(original)
            replace(history, lambda r: r["frames"][step]["light_samples"]["di_clip"]["taps"][0].update(update))
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, reason):
                verify()

    def test_mover_hold_carries_a_predecessor_but_discards_its_shadow(self):
        history, verify = self.paired()
        replace(history, lambda r: r["frames"][2]["light_samples"]["di_clip"]["taps"][0].update(
            raw=[1, 0, 0, 3], kept=[1, 1, 1, 512]))
        result = verify()
        counts = result["steps"][2]["counts"]
        self.assertEqual((counts["mover_hits"], counts["carried"], counts["retained"]), (1, 1, 0))
        self.assertIn("no_matched_lamp_retained", result["gaps"])

    def test_missing_receiver_measurement_is_not_an_actor_proof(self):
        _, verify = self.paired()
        replace(self.path, lambda r: r["frames"][3]["light_samples"].pop("lamp_receivers"))
        result = verify()
        self.assertEqual(result["state"], "partial")
        self.assertIn("03-move_missing_receivers", result["gaps"])

    def test_changed_surface_source_or_dispatch_never_contributes_paired_error(self):
        _, verify = self.paired()
        original = self.path.read_bytes()
        for change in [lambda d: d["sources"]["0"]["words"].__setitem__(3, 0x40000000),
                       lambda d: d["taps"][0].update(surface=[0, 1, 0, 7]),
                       lambda d: d["taps"][0].update(free=[2, 0, 0])]:
            self.path.write_bytes(original)
            replace(self.path, lambda r: change(r["frames"][2]["light_samples"]["di_clip"]))
            result = verify()
            self.assertEqual(result["state"], "partial")
            self.assertIn("no_matched_lamp_retained", result["gaps"])
            self.assertIsNone(result["steps"][2]["resolved_vs_raw"])
        self.path.write_bytes(original)

        def shift(run):
            for row in run["frames"]:
                row["restir_receivers"]["dispatch"] += 1
                row["light_samples"]["di_clip"]["dispatch"] += 1

        replace(self.path, shift)
        result = verify()
        self.assertFalse(any(row["counts"]["matched"] for row in result["steps"]))
        self.assertIn("01-on_unmatched_dispatch_or_edit_interval", result["gaps"])

    def test_empty_fresh_reference_does_not_borrow_a_neighbors_light(self):
        _, verify = self.paired()

        def leak(run):
            samples = run["frames"][4]["light_samples"]
            samples["di_clip"]["taps"][0]["resolved"][0] = .25
            samples["layers"]["restir_diffuse"]["patches"][0]["rgba"][0] = .25

        replace(self.path, leak)
        with self.assertRaisesRegex(ValueError, "invalid fresh reference support"):
            verify()

    def test_other_lamp_is_not_an_isolated_clearing_and_changed_gate_is_partial(self):
        history, verify = self.paired()

        def unrelated(run):
            import copy
            src = copy.deepcopy(run["frames"][1]["light_samples"])
            off = run["frames"][4]["light_samples"]
            for key in ("sources", "attempted", "taps"):
                off["di_clip"][key] = src["di_clip"][key]
            off["di_clip"]["sources"]["0"]["words"][0] = 0x41100000
            off["layers"] = src["layers"]

        for path in (history, self.path):
            replace(path, unrelated)
        replace(self.path, lambda r: r["frames"][2]["light_samples"]["lamp_receivers"]["receivers"]["people"].update(
            state="admitted_dark", blocked=0, admitted=2))
        result = verify()
        self.assertEqual(result["steps"][4]["counts"]["other_support"], 1)
        self.assertIn("04-off_no_isolated_loss", result["gaps"])
        self.assertIn("02-move_receiver_response_changed", result["gaps"])
        self.assertIn("no_paired_actor_portal_control", result["gaps"])
        self.assertFalse(result["paired_portal"]["people"])

    def test_live_draw_and_groom_must_belong_to_the_actual_staged_person(self):
        target = dict(position=[1,2,3], asset="person/10-actor", phase=.25, live_pose=True)
        capability = dict(model=10, strand_groom=True, live_pose=True)
        draw = dict(model=10, agent_index=17, slot=0, pose_slot=1, mesh_slice=[12,48,0,17],
                    position_scale=[1,2,3,1], head_distance_m=2, scheduled_strands=77, joints=55,
                    complete_pose=True, pose_status="complete", reduced_live_mesh=False,
                    head_in_frustum=True, body_in_frustum=True, encoded=dict(morph_skin=True,
                    skin_cloth_indices=45, measured_scalp=True))
        receipt = dict(state="live", model=10, agent_index=17, reason=None, feed=77,
                       position=[1,2,3], phase=.25, strand_renderer=True, draw=draw)

        def resolve(**patch):
            return check.lamp_actor(dict(target_pose=dict(receipt, **patch)), target, capability)

        accepted = resolve()
        self.assertTrue(accepted["hero_skin"] and accepted["strands"])
        for patch in [dict(phase=.5), dict(agent_index=18), dict(position=[1,2,4]),
                      dict(model=9), dict(draw=dict(draw, mesh_slice=[12,48,0,18])),
                      dict(draw=dict(draw, position_scale=[1,2,4,1]))]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                resolve(**patch)
        with self.assertRaises(ValueError):
            check.lamp_actor(dict(target_pose=receipt), None, capability)
        for patch in [dict(reduced_live_mesh=True), dict(scheduled_strands=0),
                      dict(encoded=dict(draw["encoded"], measured_scalp=False))]:
            self.assertFalse(resolve(draw=dict(draw, **patch))["strands"])
        stages = [dict(positive=2, blocked=0, outside=0, admitted=2),
                  dict(positive=0, blocked=1, outside=0, admitted=0)]
        frames = [dict(step=i, same_pose=True, actor=accepted, lamp=dict(position=[0,4,i], candela=1),
                       stages=dict(receivers={lane: dict(sample, agent_index_min=17, agent_index_max=17)
                                              if lane in ("hero_skin", "strands") else sample
                                              for lane in check.LAMP_RECEIVERS}))
                  for i, sample in enumerate(stages)]
        result = check.lamp_comparison(frames)
        self.assertTrue(result["hero_skin"]["positive_and_blocked"])
        self.assertTrue(result["strands"]["positive_and_blocked"])
        self.assertFalse(result["people"]["positive_and_blocked"])
        frames[1]["actor"] = resolve(draw=dict(draw, head_in_frustum=False))
        self.assertFalse(check.lamp_comparison(frames)["strands"]["positive_and_blocked"])
        self.assertFalse(check.lamp_comparison(frames)["hero_skin"]["positive_and_blocked"])

    def test_lamp_hero_evaluations_require_one_current_actor_even_when_blocked(self):
        from earth_perf import lamp_series
        run = json.loads(self.path.read_bytes())
        self.stage_record(run)
        for index in (1, 2):
            row = run["frames"][index]
            lamp = row["values"]["light.light_1"]
            person = row["values"][lamp_series.RECEIVER]
            stages = row["light_samples"]["lamp_receivers"]["receivers"]
            for lane in ("hero_skin", "strands"):
                previous = stages[lane]
                actor = dict(hero_skin=True, strands=True, agent_index=0)
                for ids in ({}, dict(agent_index_min=0), dict(agent_index_min=0, agent_index_max=17),
                            dict(agent_index_min=17, agent_index_max=17),
                            dict(agent_index_min=False, agent_index_max=0)):
                    stages[lane] = dict(stages["people"], **ids)
                    with self.subTest(index=index, lane=lane, ids=ids), self.assertRaisesRegex(
                            ValueError, "actor index"):
                        check.lamp_stages(row, lamp, person, actor)
                stages[lane] = dict(stages["people"], agent_index_min=0, agent_index_max=0)
                got = check.lamp_stages(row, lamp, person, actor)
                self.assertEqual(got["receivers"][lane]["state"], "positive" if index == 1 else "blocked")
                # A separate nearby actor remains spatial evidence when this lane has fallen back.
                stages[lane]["agent_index_max"] = 17
                fallback = dict(hero_skin=False, strands=False)
                self.assertEqual(check.lamp_stages(row, lamp, person, fallback)["state"], "recorded")
                stages[lane] = previous

    def test_blocked_and_positive_are_per_receiver_with_no_promotion_of_missing_strands(self):
        replace(self.path, self.stage_record)
        rows = check.verify_lamp_series(self.root)["comparison"]
        self.assertTrue(rows["fog"]["positive_and_blocked"])
        self.assertTrue(rows["people"]["positive_and_blocked"])
        self.assertEqual([v["steps"] for v in rows["people"]["positions"]], [[1], [2]])
        self.assertFalse(rows["strands"]["positive_and_blocked"])
        self.assertFalse(rows["hero_skin"]["positive_and_blocked"])
        replace(self.path, lambda r: r["frames"][2]["light_samples"]["lamp_receivers"]["receivers"]["fog"].update(
            admitted=1, state="admitted_dark"))
        self.assertFalse(check.verify_lamp_series(self.root)["comparison"]["fog"]["positive_and_blocked"])

    def test_stale_stage_contributions_and_inactive_route_are_rejected(self):
        replace(self.path, self.stage_record)
        original = self.path.read_bytes()
        for edit in [dict(frame=1234), dict(change=8), dict(point_range=[1,4,3.00002,5]),
                     dict(feet=[1,2,4]), dict(source_slot=None), dict(state="unavailable",reason="old")]:
            self.path.write_bytes(original)
            replace(self.path, lambda r: r["frames"][1]["light_samples"]["lamp_receivers"].update(edit))
            with self.assertRaises(ValueError):
                check.verify_lamp_series(self.root)
        self.path.write_bytes(original)
        replace(self.path, lambda r: r["frames"][2]["restir_receivers"]["fog"].update(active=False))
        with self.assertRaisesRegex(ValueError, "active local fog"):
            check.verify_lamp_series(self.root)
        self.path.write_bytes(original)
        replace(self.path, lambda r: r["frames"][2]["light_samples"]["lamp_receivers"]["receivers"]["people"].update(
            positive=1, peak_rgb=.2))
        with self.assertRaisesRegex(ValueError, "Inconsistent people"):
            check.verify_lamp_series(self.root)

    def test_stale_receiver_lamp_frame_or_ledger_cannot_pass(self):
        original = self.path.read_bytes()
        for edit in [lambda r: r["frames"][2].update(sha256="a"*64),
                     lambda r: r["frames"][2].update(sampled_ranks_at_position=[]),
                     lambda r: r["frames"][1]["camera"].update(fov_y_deg=42),
                     lambda r: r["frames"][1]["values"]["object.receiver"].update(yaw=30),
                     lambda r: r["edits"][1].update(applied={}),
                     lambda r: r["events"][1].update(actor="other"),
                     lambda r: r["frames"][1].update(revision="stale-2"),
                     lambda r: r["frames"][1]["light_samples"]["di_clip"].update(frame=1)]:
            self.path.write_bytes(original)
            replace(self.path, edit)
            with self.assertRaises(ValueError):
                check.verify_lamp_series(self.root)


class MotionLighting(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = (Path(tmp.name) / name for name in ("on","off"))
        di_motion_fixture(self.on, True)
        di_motion_fixture(self.off, False)

    def verify(self):
        return check.verify_motion(self.on, self.off)

    def test_native_grid_checks_all_cells_and_does_not_replace_the_default(self):
        from earth_perf.proof import CLIP_LIGHT_GRID as grid
        row = json.loads((self.on / "road.json").read_text())["frames"][0]
        samples = row["light_samples"]
        samples["uv"] = [[struct.unpack("f", struct.pack("f", x))[0] for x in p] for p in grid]
        samples["di_clip"]["taps"] *= 8
        samples["layers"]["restir_diffuse"]["patches"] *= 8
        frame = row, [1, 1], True, None, 1, set()
        self.assertEqual(len(check.motion_frame(*frame, uv=grid)["taps"]), 32)
        with self.assertRaisesRegex(ValueError, "UV"):
            check.motion_frame(*frame)
        samples["uv"][-1] = samples["uv"][-2]
        with self.assertRaisesRegex(ValueError, "UV"):
            check.motion_frame(*frame, uv=grid)

    def test_fresh_sequence_distinguishes_occlusion_loss_replacement_and_history(self):
        out = self.verify()
        self.assertEqual(out["gaps"], [])
        clip = out["clips"]["road"]
        self.assertEqual(clip["counts"], dict(measured=28, supported=24, carried=12, mover_hits=0,
                         zero_share=4, arrivals=4, losses=4, lead_changes=4, changed_inputs=0, matched=24, positive=20))
        self.assertEqual(clip["resolved_vs_raw"]["peak_absolute"], 0)
        self.assertEqual(clip["adjacent_error_change"]["count"], 16)
        self.assertIn("no_history_off_reference",check.verify_motion(self.on)["gaps"])

    def test_motion_reference_requires_empty_and_supported_sentinels_even_for_black_taps(self):
        path = self.off / "road.json"
        original = path.read_bytes()
        # Tick 2 has no emitter. Tick 3 has a supported, blocked emitter.
        for tick, alpha, raw, output in [(2, -2, 0, 0), (2, 0, 0, 0), (3, -1, 0, 0), (3, 1, 0, 0),
                                         (2, -1, .25, 0), (2, -1, 0, .25)]:
            def change(run):
                samples = run["frames"][tick]["light_samples"]
                tap = samples["di_clip"]["taps"][0]
                tap["raw"] = [raw, 0, 0, alpha]
                tap["resolved"][0] = output
                samples["layers"]["restir_diffuse"]["patches"][0]["rgba"][0] = output

            path.write_bytes(original)
            replace(path, change)
            with self.subTest(tick=tick, alpha=alpha, raw=raw, output=output), self.assertRaisesRegex(
                    ValueError, "invalid fresh reference support"):
                self.verify()

    def test_motion_signed_mover_preserves_low_shares_and_rejects_invalid_history(self):
        path = self.on / "road.json"
        original = path.read_bytes()
        tiny = 2**-12

        def write(alpha, share, hold=512):
            path.write_bytes(original)

            def change(run):
                for row in run["frames"]:
                    row["light_samples"]["di_clip"]["mover_encoding"] = "signed"
                tap = run["frames"][1]["light_samples"]["di_clip"]["taps"][0]
                tap.update(raw=[1, 0, 0, alpha], kept=[share, share, 1, hold])
            replace(path, change)

        for alpha, share in [(-tiny, tiny), (-1, 1), (2, 0)]:
            write(alpha, share)
            row = self.verify()["clips"]["road"]
            self.assertEqual(row["counts"]["mover_hits"], 1)
            self.assertAlmostEqual(row["current_vs_raw"]["peak_absolute"], (1 - share)*check.LW[0])
        for alpha, share, hold in [(2.25, .25, 512), (1.5, 0, 512), (-2, 0, 512),
                                   (-tiny, 0, 512), (-tiny, tiny, 1), (2, 1, 512)]:
            write(alpha, share, hold)
            with self.subTest(alpha=alpha, share=share, hold=hold), self.assertRaises(ValueError):
                self.verify()

    def test_motion_rejects_unknown_and_changing_mover_encoding(self):
        path = self.on / "road.json"
        original = path.read_bytes()
        for marker in ("signed", "unknown", None):
            path.write_bytes(original)
            replace(path, lambda r: r["frames"][2]["light_samples"]["di_clip"].update(mover_encoding=marker))
            with self.subTest(marker=marker), self.assertRaisesRegex(ValueError, "mover encoding"):
                self.verify()
        replace(self.off / "road.json", lambda r: r["frames"][0]["light_samples"]["di_clip"].update(
            mover_encoding="signed"))
        path.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "mover encoding"):
            self.verify()

    def test_rejects_history_leaks_changed_sources_wrong_owner_or_stale_bank(self):
        path = self.on / "road.json"
        original = path.read_bytes()
        for frame, change in [
            (0, lambda d: d.update(frame=57)),
            (1, lambda d: d.update(parity=0)),
            (1, lambda d: d["sources"]["0"].update(raw=1)),
            (5, lambda d: d["sources"]["0"].update(matches_previous=True)),
            (1, lambda d: d["taps"][0].update(cell=[0,1])),
            (1, lambda d: d["taps"][0].update(surface=[2.1523944e-41, 0.0078125, 0, 4])),
            (2, lambda d: d["taps"][0].update(surface=[0,1,0,-3])),
            (1, lambda d: d["taps"][0].update(kept=[1,1,2,1.5])),
            (1, lambda d: d["taps"][0].update(resolved=[0,0,0,1])),
            (2, lambda d: d["taps"][0].update(kept=[0,0,1,1])),
            (5, lambda d: d["taps"][0].update(carried=[0,0,1,1])),
        ]:
            path.write_bytes(original)
            replace(path, lambda v:change(v["frames"][frame]["light_samples"]["di_clip"]))
            with self.subTest(frame=frame, edit=change), self.assertRaises(ValueError):
                self.verify()

    def test_missing_and_overflow_are_partial_and_reference_must_be_history_off(self):
        def edit(r):
            r["frames"][0]["light_samples"]["di_clip"] = dict(state="unavailable",frame=33,reason="subrect")
            r["frames"][1]["light_samples"]["di_clip"]["attempted"] = 1025
            source = r["frames"][4]["light_samples"]["di_clip"]["sources"]["0"]
            source["words"][0] = 0x3f000000
            source["matches_previous"] = False
        replace(self.off / "road.json", edit)
        out = self.verify()
        self.assertEqual(out["state"],"partial")
        self.assertEqual(set(out["gaps"]),{"source_overflow","unavailable_subrect","unmatched_inputs"})
        self.assertEqual(out["clips"]["road"]["counts"]["matched"],16)
        with self.assertRaisesRegex(ValueError,"history contrast"):
            check.verify_motion(self.on,self.on)
        replace(self.off / "inputs.json",lambda t: t["args"].append("--no-virtual-shadow-maps"))
        with self.assertRaisesRegex(ValueError,"unmatched DI clip"):
            self.verify()


if __name__ == "__main__":
    unittest.main()

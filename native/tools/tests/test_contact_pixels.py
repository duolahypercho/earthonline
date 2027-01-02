"""Integration tests for the contact contrast in the existing native Lumen reader."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest

try:
    from PIL import Image
except ImportError:
    Image = None
if __package__:
    from .test_light_receipts import clip_fixture, save
    from .test_lumen_receipts import adaptive_clip, observation, mutate
else:
    from test_light_receipts import clip_fixture, save
    from test_lumen_receipts import adaptive_clip, observation, mutate
from earth_perf import lumen_receipts as lumen
from earth_perf.light_receipts import digest


def fixture(root, enabled):
    clip_fixture(root)
    meta = lumen.read(root / "inputs.json")
    meta["args"].extend(["--devlogs", "--light-samples", "--scene-light-capture", "--light-field",
                         "--probe-spatial-filter", "--no-room-contact-shade",
                         "--gi-contact" if enabled else "--no-gi-contact"])
    save(root / "inputs.json", dict(meta, lumen_clip_evidence=True))
    doc = lumen.read(root / "road.json")
    doc["build"].update(commit="a"*40, exe_sha256="e"*64)
    args = meta["args"].copy()
    args[1] = str(root / "capture/clip.json")
    size = [12, 8]
    doc.update(width=size[0], height=size[1],
               command_line=["app", "--measured-defaults", *args, "--out", str(root)])
    for i, row in enumerate(doc["frames"]):
        tick = row["sim_frame"]
        item = adaptive_clip()
        sample = item["lumen_evidence"]
        sample.update(gi_trace=31+tick, shot_frame=tick)
        sample["draw_submissions"]["shot_frame"] = tick
        status = dict(active=enabled, compiled=enabled, requested=enabled, submitted_frames=27+tick if enabled else 0,
                      reason=None if enabled else "not requested")
        item["lumen"]["gi_contact"] = status
        item["lumen"]["probe_sampling"] = dict(gi_frame=35+tick, adaptive=dict(requested=False, active=False),
                                                  filter=dict(active=True), filter_mode=1)
        if enabled:
            c = observation()["counters"]["gi_contact"]
            location = [6, 2] if i != 2 else [0, 0]
            corner = dict(c["bent_sample"], pixel=location, blocker_normals=[[1, 0, 0], [0, 0, 1]],
                          before_luma=5., after_luma=4.)
            c["corners"] = dict(schema="eo-gi-contact-corners/1", corrected=1, bent=1, already_covered=1,
                                bent_and_darkened=1, sample=corner)
            sample["surface_cache"]["counters"]["gi_contact"] = c
        stamp = dict(gi_frame=35+tick, gi_trace=31+tick, scene_frame=81+tick, active=enabled,
                     light_field=True, room_shade_made=False, submitted_frames=status["submitted_frames"])
        route = dict(status="recorded", active=size, contact=stamp, frame=2+tick)
        # The only fixed probe lands at [2, 4]. The actual corner is elsewhere.
        layers = {}
        for key in ("raster", "normal", "environment", "gi_irradiance", "gi_depth", "display", "composite"):
            half = key.startswith("gi_")
            patch = dict(pixel=[1, 2] if half else [2, 4], rgba=[1., .5, .2, .9])
            if key == "display":
                patch["rgba"] = [((60/255+.055)/1.055)**2.4]*3 + [1.]
            layers[key] = dict(size=[6, 4] if half else size, format="Rgba8Unorm", patches=[patch])
        row.update(lumen_evidence=sample, lumen=item["lumen"], lumen_denoiser={},
                   light_samples=dict(uv=[[2/12, .5]], layers=layers, frame=81+tick, gi_route=route))
        image = Image.new("RGBA", tuple(size), (60, 60, 60, 255))
        if enabled:
            image.putpixel(tuple(location), [(10, 20, 30, 255), (60, 60, 60, 255), (80, 80, 80, 255)][i])
        image.save(root / row["file"])
    save(root / "road.json", doc)
    return doc


@unittest.skipIf(Image is None, "Contact PNG inspection requires Pillow")
class ContactPixels(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = [Path(tmp.name) / name for name in ("on", "off")]
        self.doc = fixture(self.on, True)
        self.control = fixture(self.off, False)

    def compare(self):
        return lumen.verify(self.on, self.off)["comparison"][0]["contact_pixels"]

    def test_exact_png_coordinates_in_both_cli_orders_with_dark_same_and_light_results(self):
        report = self.compare()
        self.assertEqual(report, lumen.verify(self.off, self.on)["comparison"][0]["contact_pixels"])
        self.assertEqual(report["state"], "observed")
        self.assertEqual(report["composite_ownership"], "unmeasured")
        self.assertIsNone(report["matched_composite_taps"])
        self.assertEqual([report[k] for k in ("sampled", "darker", "unchanged", "lighter")], [3, 1, 1, 1])
        first, same, edge = report["samples"]
        self.assertEqual(first["pixel"], [6, 2])
        self.assertEqual(first["enabled"]["rgb8"], (10, 20, 30))
        self.assertAlmostEqual(first["delta_luma8"], 10*.2126 + 20*.7152 + 30*.0722 - 60)
        self.assertAlmostEqual(first["delta_local_contrast8"], -first["delta_luma8"])
        self.assertEqual(same["delta_local_contrast8"], 0)
        self.assertEqual(edge["enabled"]["neighbors"], 3)
        self.assertAlmostEqual(edge["bend_deg"], 36.8698976458)

    def test_stale_clocks_misaligned_and_missing_observations_never_receive_credit(self):
        for path, value in (("light_samples.gi_route.contact.gi_trace", 30),
                            ("light_samples.gi_route.contact.gi_frame", 34),
                            ("light_samples.gi_route.contact.scene_frame", 80),
                            ("light_samples.gi_route.contact.submitted_frames", 26),
                            ("light_samples.gi_route.contact.active", False),
                            ("light_samples.gi_route.frame", 22),
                            ("lumen.gi_contact.requested", False),
                            ("lumen_evidence.surface_cache.counters.gi_contact.corners.sample.pixel", [5, 2]),
                            ("lumen_evidence.surface_cache.counters.gi_contact.corners.sample.pixel", [12, 2])):
            changed = deepcopy(self.doc)
            mutate(changed["frames"][0], path, value)
            save(self.on / "road.json", changed)
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                self.compare()

    def test_substituted_native_png_or_stalled_contact_event_is_rejected(self):
        path = self.off / self.control["frames"][0]["file"]
        data = path.read_bytes()
        with Image.open(path) as image:
            image.putpixel((2, 4), (59, 60, 60, 255))
            image.save(path)
        with self.assertRaisesRegex(ValueError, "display taps disagree"):
            self.compare()
        path.write_bytes(data)
        frame = self.doc["frames"][1]
        frame["lumen"]["gi_contact"]["submitted_frames"] = 27
        frame["light_samples"]["gi_route"]["contact"]["submitted_frames"] = 27
        save(self.on / "road.json", self.doc)
        with self.assertRaisesRegex(ValueError, "Stale contact submission clock"):
            self.compare()

    def test_hdr_display_taps_match_the_sdr_preview_while_preserving_the_observed_pixels(self):
        # A neutral 1.0 HDR tap rolls to 0.875 linear and 240 in the PNG.
        for root, doc in ((self.on, self.doc), (self.off, self.control)):
            for frame in doc["frames"]:
                target = frame["light_samples"]["layers"]["display"]
                target.update(format="Rgba16Float")
                target["patches"][0]["rgba"] = [1.]*4
                path = root / frame["file"]
                with Image.open(path) as image:
                    image.putpixel((2, 4), (240, 240, 240, 255))
                    image.save(path)
            save(root / "road.json", doc)
        report = self.compare()
        self.assertEqual(report["samples"][0]["enabled"]["rgb8"], (10, 20, 30))

    def test_disabled_control_cannot_reuse_a_positive_correction_or_different_binary(self):
        for key in ("receipt", "build", "prefix", "extra", "environment"):
            changed = deepcopy(self.control)
            if key == "receipt":
                changed["frames"][0]["lumen_evidence"] = self.doc["frames"][0]["lumen_evidence"]
            elif key == "build":
                changed["build"]["exe_sha256"] = "1"*64
            elif key == "prefix":
                changed["command_line"].insert(1, "--extra-default")
            elif key == "environment":
                changed["rail_time_s"] = 12
            else:
                changed["command_line"].insert(-2, "--smooth-time")
            save(self.off / "road.json", changed)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.compare()

    def pin_receiver(self):
        corner = self.doc["frames"][0]["lumen_evidence"]["surface_cache"]["counters"]["gi_contact"]
        prior = dict(mode="clip", observations=[dict(view=dict(size=[12, 8]), tasks={
            "P-L15": dict(state="measured", counters=corner)})])
        for root, doc in ((self.on, self.doc), (self.off, self.control)):
            source = root / "capture/contact-source.json"
            save(source, prior)
            grid = root / "capture/light-grid.json"
            uv = [[.5, .25]]
            save(grid, uv)
            meta = lumen.read(root / "inputs.json")
            meta["clip_light_grid"] = dict(path="capture/light-grid.json", sha256=digest(grid.read_bytes()),
                contact_source=dict(path="capture/contact-source.json", sha256=digest(source.read_bytes()),
                                    size=[12, 8]))
            save(root / "inputs.json", meta)
            for row in doc["frames"]:
                light = row["light_samples"]
                light["uv"] = uv
                light["contact_composite"] = dict(state="recorded", scene_frame=light["frame"], size=[12, 8],
                    taps=[dict(pixel=[6, 2], adds=1, ao=1., fade=.75, support=1.)])
                for k, layer in light["layers"].items():
                    tap = layer["patches"][0]
                    tap["pixel"] = [3, 1] if k.startswith("gi_") else [6, 2]
                    if k == "normal":
                        tap["rgba"] = [.5, 1., .5, 1.]
                    if k == "gi_depth":
                        tap["rgba"] = [7., 1., 1., 1.]
                        layer["format"] = "Rgba32Float"
                    if k == "display":
                        with Image.open(root / row["file"]) as image:
                            rgb = image.getpixel((6, 2))[:3]
                        tap["rgba"] = [((x/255+.055)/1.055)**2.4 if x > 10 else x/255/12.92 for x in rgb] + [1.]
                light["gi_route"]["patches"] = [dict(raster_pixel=[6, 2], half_pixel=[3, 1],
                    trace_pixel=[6, 2], gather="screen_probes", owns_pixel=True, ownership_mask=1,
                    donor_key=1, filtered_rgb=[1., .5, .2])]
            save(root / "road.json", doc)

    def test_pinned_contacts_compare_only_matching_gather_receivers(self):
        self.pin_receiver()
        report = self.compare()
        self.assertEqual(report["state"], "observed")
        self.assertEqual(report["matched_receiver_taps"], 2)
        self.assertEqual(report["samples"][2]["gather_receiver"]["gap"], "outside_pinned_grid")
        self.assertEqual(report["composite_ownership"], "observed")
        self.assertEqual(report["matched_composite_taps"], 2)
        self.assertEqual(report["samples"][0]["gather_receiver"]["composite"]["enabled"],
                         self.doc["frames"][0]["light_samples"]["contact_composite"]["taps"][0])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(lumen.main([str(self.off), "--against", str(self.on), "--require", "P-L15"]), 0)
        for field in ("depth", "donor", "ownership", "normal"):
            changed = deepcopy(self.control)
            for row in changed["frames"]:
                samples = row["light_samples"]
                depth = samples["layers"]["gi_depth"]["patches"][0]["rgba"]
                patch = samples["gi_route"]["patches"][0]
                if field == "depth":
                    depth[0] += 1
                elif field == "donor":
                    depth[2] = patch["donor_key"] = 2
                elif field == "ownership":
                    depth[3] = patch["ownership_mask"] = 0
                    patch["owns_pixel"] = False
                else:
                    samples["layers"]["normal"]["patches"][0]["rgba"][0] = 1.
            save(self.off / "road.json", changed)
            with self.subTest(field=field):
                result = self.compare()
                self.assertIn("no_matching_receiver_tap", result["gaps"])
                self.assertEqual(result["matched_receiver_taps"], 0)
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(lumen.main([str(self.on), "--against", str(self.off), "--require", "P-L15"]), 1)

    def test_matched_composite_needs_one_real_neutral_add_on_each_side(self):
        self.pin_receiver()
        for root, original in ((self.on, self.doc), (self.off, self.control)):
            for failure in ("missing_traced_add", "repeated_traced_add", "non_neutral_traced_ao",
                            "missing_contact_composite", "no_current_additive_composite"):
                changed = deepcopy(original)
                light = changed["frames"][0]["light_samples"]
                packet = light["contact_composite"]
                if failure == "missing_traced_add":
                    packet["taps"] = [dict(pixel=[6, 2], adds=0)]
                elif failure == "repeated_traced_add":
                    packet["taps"][0]["adds"] = 2
                elif failure == "non_neutral_traced_ao":
                    packet["taps"][0]["ao"] = .99
                elif failure == "missing_contact_composite":
                    del light["contact_composite"]
                else:
                    light["contact_composite"] = dict(state="unavailable", scene_frame=light["frame"], reason=failure)
                save(root / "road.json", changed)
                with self.subTest(side=root.name, failure=failure):
                    report = self.compare()
                    self.assertEqual(report["matched_composite_taps"], 1)
                    self.assertEqual(report["composite_ownership"], "partial")
                    self.assertIn(failure, report["gaps"])
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(lumen.main([str(self.on), "--against", str(self.off), "--require", "P-L15"]), 1)
            save(root / "road.json", original)

    def test_contact_composite_refuses_stale_or_relabelled_evidence(self):
        self.pin_receiver()
        for key, value in (("scene_frame", 5), ("size", [8, 8]), ("pixel", [2, 4]),
                           ("ao", True), ("fade", 0), ("support", 0), ("adds", 0)):
            changed = deepcopy(self.doc)
            packet = changed["frames"][0]["light_samples"]["contact_composite"]
            target = packet if key in packet else packet["taps"][0]
            target[key] = value
            save(self.on / "road.json", changed)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.compare()

    def test_pinned_grid_checks_the_source_and_actual_trace_pixel(self):
        self.pin_receiver()
        self.doc["frames"][0]["light_samples"]["gi_route"]["patches"][0]["trace_pixel"] = [2, 4]
        save(self.on / "road.json", self.doc)
        with self.assertRaisesRegex(ValueError, "trace pixel"):
            self.compare()
        (self.on / "capture/contact-source.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Changed contact source"):
            self.compare()

    def test_unsupported_composite_claims_cannot_be_promoted(self):
        row = self.doc["frames"][0]
        row["lumen_evidence"]["surface_cache"]["counters"]["gi_contact"]["corners"]["sample"]["composite_owned"] = True
        save(self.on / "road.json", self.doc)
        with self.assertRaisesRegex(ValueError, "Unsupported GI corner"):
            self.compare()

    def test_other_clip_pairs_cannot_satisfy_contact(self):
        for root, doc, switch in ((self.on, self.doc, "--probe-aim-rays"),
                                  (self.off, self.control, "--no-probe-aim-rays")):
            meta = lumen.read(root / "inputs.json")
            meta["args"][-1] = switch
            doc["command_line"][-3] = switch
            save(root / "inputs.json", meta)
            save(root / "road.json", doc)
        self.assertEqual(lumen.verify(self.on, self.off)["comparison"][0]["switch"], "probe-aim-rays")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(lumen.main([str(self.on), "--against", str(self.off), "--require", "P-L15"]), 1)

    def test_require_contact_does_not_promote_unstamped_pairs(self):
        args = [str(self.on), "--against", str(self.off), "--require", "P-L15"]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(lumen.main(args), 0)
            self.assertEqual(lumen.main([str(self.on), "--require", "P-L15"]), 1)
            del self.control["frames"][0]["light_samples"]["gi_route"]["contact"]
            save(self.off / "road.json", self.control)
            self.assertEqual(lumen.main(args), 1)

    def test_missing_archive_stamp_or_conflicting_room_factor_stays_partial(self):
        for key in ("archive", "room", "field", "size", "filter", "fallback", "corner"):
            changed = deepcopy(self.doc)
            for row in changed["frames"]:
                route = row["light_samples"]["gi_route"]
                if key == "archive":
                    del route["contact"]
                elif key == "room":
                    route["contact"]["room_shade_made"] = True
                elif key == "field":
                    route["contact"]["light_field"] = False
                elif key == "size":
                    route["active"] = [4, 4]
                elif key == "filter":
                    row["lumen"]["probe_sampling"]["filter"]["active"] = False
                elif key == "fallback":
                    row["lumen"]["gi_contact"].update(active=False, submitted_frames=0, reason="no GI")
                    route["contact"].update(active=False, submitted_frames=0)
                    del row["lumen_evidence"]["surface_cache"]["counters"]["gi_contact"]
                else:
                    row["lumen_evidence"]["surface_cache"]["counters"]["gi_contact"]["corners"].update(
                        bent_and_darkened=0, sample=None)
            save(self.on / "road.json", changed)
            with self.subTest(key=key):
                report = self.compare()
                self.assertEqual(report["state"], "partial")
                self.assertFalse(report["samples"])
                self.assertIn("no_matched_corner", report["gaps"])

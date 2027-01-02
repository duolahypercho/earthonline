"""The native filter compares exact receiver addresses and two different inputs."""
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
import tempfile
from pathlib import Path
import sys
import unittest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from earth_perf import lumen_receipts as lumen, reflection_receipts as check

SWITCH = "lumen-reflections"


def sample(enabled=True, frame=0, rough=.25, depth=4., frames=2.5, camera=True, value=1., temporal=.5):
    def layer(side, fmt, rgb, alpha=1.):
        return dict(size=[side]*2, format=fmt, patches=[dict(pixel=[side//2]*2, rgba=[rgb]*3+[alpha])])
    layers = dict(normal=layer(16, "Rgb10a2Unorm", .5, 2/3),
                  environment=layer(16, "Rgba16Float", 0., rough),
                  ray_depth=layer(8, "R32Float", depth), ray_radiance=layer(8, "Rgba16Float", .75))
    tap = dict(pixel=[4]*2, receiver_pixel=[8]*2, roughness=abs(rough), lake=rough < 0,
               frames=frames, moments=[.5, .3], input=[value]*3+[1.], temporal=[temporal]*3+[1.])
    r = dict(lumen=enabled, frame=frame+11, patches=[tap])
    samples = dict(uv=[[.5]*2], frame=r["frame"], layers=layers, reflection_filter=r)
    mode = dict(requested=enabled, pipeline_attached=enabled, after=frame+2 if enabled else 0,
                status="submitted" if enabled else "disabled")
    draw = dict(passes=dict(reflections=mode, rt_reflection_trace=dict(status="submitted", after=frame+2)))
    status = dict(active=enabled, previous_camera_available=camera and enabled,
                  fallback_reason=None if enabled else "native_reflection_resolve",
                  spatial_steps=2 if enabled else 0, max_frames=16, lumen_frames=mode["after"])
    return dict(sim_frame=frame, lumen_evidence=dict(draw_submissions=draw),
                light_samples=samples, lumen_denoiser=status)


def attach(row, requested=None):
    s = row["light_samples"]
    out = dict(scene_frame=s["frame"], frame=row["sim_frame"], uv=s["uv"], tasks={},
               view=dict(size=[16]*2, camera=[0]*5, time_of_day=12, sim_frame=row["sim_frame"]))
    check.attach(out, row, requested)
    return out


def clip(enabled, step=1):
    return [attach(sample(enabled, frame=i*step, value=v, temporal=.5 if enabled else v), enabled)
            for i, v in enumerate((0., 1., 0., 1.))]


def gameplay(folder, enabled):
    """One stationary scripted crossing, in the native clip format."""
    if __package__:
        from .test_lumen_receipts import paired_gi_clip
    else:
        from test_lumen_receipts import paired_gi_clip
    doc = paired_gi_clip(folder, SWITCH, enabled)
    path = folder / "capture/clip.json"
    spec, = json.loads(path.read_bytes())
    del spec["hour_end"]
    spec.update(seconds=.1, fps=60, dog_walk={"speed": 1., "from": [0, -1], "to": [1, -1]})
    spec["keys"][1] = dict(spec["keys"][0], t=.1)
    path.write_text(json.dumps([spec]))
    meta = json.loads((folder / "inputs.json").read_bytes())
    meta["camera"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    meta["args"].append("--rt-reflect")
    (folder / "inputs.json").write_text(json.dumps(meta))
    doc["command_line"].insert(-2, "--rt-reflect")
    doc["sequence"].update(keys=spec["keys"], seconds=.1, written_fps=60, written_frames=7)
    first = doc["frames"][0]
    doc.update(sun_clock="fixed", settle_at_start=dict(settled=True), frames=[])
    for n in range(7):
        row = deepcopy(first)
        row.update(sim_frame=n, frame=n, file=f"road/{n:04}.png", t_s=n/60, sun_sim_time_s=n/60)
        (folder / row["file"]).write_bytes((folder / first["file"]).read_bytes())
        source = sample(enabled, n, rough=.25 if n < 3 else .5, depth=2. if n < 3 else 8.,
                        frames=1. if n == 3 else 2., value=float(n % 2), temporal=1. if n == 3 else .5)
        s = source["light_samples"]
        p = s["reflection_filter"]["patches"][0]
        p.update(pixel=[0, 0], receiver_pixel=[0, 0], disoccluded=n == 3)
        for layer in s["layers"].values():
            layer["size"] = [1, 1]
            layer["patches"][0]["pixel"] = [0, 0]
        for k in ("gi_depth", "gi_irradiance"):
            s["layers"][k] = row["light_samples"]["layers"][k]
        row.update(light_samples=s, lumen_denoiser=source["lumen_denoiser"])
        evidence = row["lumen_evidence"]
        evidence.update(shot_frame=n, gi_trace=n+31)
        evidence["surface_cache"]["frames"] = n+31
        draw = evidence["draw_submissions"]
        draw["shot_frame"] = n
        for route in draw["passes"].values():
            if route["status"] == "submitted":
                route.update(before=n+30, after=n+31)
        traced = dict(draw["passes"]["screen_probes"], before=n+1, after=n+2)
        draw["passes"]["rt_reflection_trace"] = traced
        draw["passes"]["reflections"] = traced if enabled else dict(
            draw["passes"]["reflections"], before=0, after=0, delta=0)
        doc["frames"].append(row)
    (folder / "road.json").write_text(json.dumps(doc))
    return doc


class GameplayComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = (Path(tmp.name) / name for name in ("on", "off"))
        self.filtered = gameplay(self.on, True)
        self.control = gameplay(self.off, False)

    def gate(self, status, *, paired=True, reverse=False):
        a, b = (self.off, self.on) if reverse else (self.on, self.off)
        args = [str(a), "--require", "P-L19"]
        if paired:
            args.extend(["--against", str(b)])
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(lumen.main(args), status)
        return json.loads(output.getvalue()).get("reflection_pair")

    def test_requires_both_histories_and_real_reveal(self):
        self.assertIsNone(self.gate(1, paired=False))
        report = self.gate(0)
        self.assertEqual(report, self.gate(0, reverse=True))
        self.assertEqual(report["bands"]["glossy"]["stationary"], ["road"])
        self.assertEqual(report["bands"]["rough"]["stationary"], ["road"])
        self.assertEqual(report["bands"]["rough"]["crossings"], 1)
        event, = report["crossings"]
        self.assertEqual((event["frame"], event["foreground"]["frame"]), (3, 2))
        self.assertEqual((event["depth"], event["foreground"]["depth"]), (8., 2.))
        for row in self.control["frames"][:3]:
            p = row["light_samples"]["reflection_filter"]["patches"][0]
            p.update(frames=1., temporal=p["input"])
        (self.off / "road.json").write_text(json.dumps(self.control))
        self.assertEqual(self.gate(1)["bands"]["glossy"]["stationary"], [])

    def test_missing_settle_tags_or_foreground_do_not_establish_a_crossing(self):
        for field in ("unsettled", "untagged", "one_sided", "no_departure", "missing"):
            with self.subTest(field=field):
                for root, original in ((self.off, self.control), (self.on, self.filtered)):
                    doc = deepcopy(original)
                    samples = doc["frames"][3]["light_samples"]
                    tap = samples["reflection_filter"]["patches"][0]
                    if field == "unsettled":
                        doc["settle_at_start"]["settled"] = False
                    if field == "untagged":
                        del tap["disoccluded"]
                    if field == "one_sided" and root == self.off:
                        tap["disoccluded"] = False
                    if field == "no_departure":
                        samples["layers"]["ray_depth"]["patches"][0]["rgba"][0] = 2.
                    if field == "missing":
                        del samples["reflection_filter"]
                    (root / "road.json").write_text(json.dumps(doc))
                self.assertTrue(self.gate(1)["gaps"])

    def test_release_switch_or_dispatch_drift_invalidates_the_pair(self):
        for field in ("release", "switch", "dispatch", "scene", "duplicate"):
            doc = deepcopy(self.control)
            if field == "release":
                doc["build"]["exe_sha256"] = "c"*64
            if field == "switch":
                doc["command_line"].insert(-2, "--rt-refine")
            if field == "duplicate":
                doc["command_line"].insert(-2, "--no-" + SWITCH)
                path = self.off / "inputs.json"
                meta = json.loads(path.read_bytes())
                meta["args"].append("--no-" + SWITCH)
                path.write_text(json.dumps(meta))
            for row in doc["frames"]:
                if field == "dispatch":
                    trace = row["lumen_evidence"]["draw_submissions"]["passes"]["rt_reflection_trace"]
                    trace.update(before=trace["before"]+1, after=trace["after"]+1)
                if field == "scene":
                    row["light_samples"]["frame"] += 1
                    row["light_samples"]["reflection_filter"]["frame"] += 1
            (self.off / "road.json").write_text(json.dumps(doc))
            with self.subTest(field=field), self.assertRaises(ValueError):
                lumen.verify(self.on, self.off)


class ReflectionReceipts(unittest.TestCase):
    def test_native_declaration_and_legacy_missing(self):
        items = json.loads((TOOLS / "registry/migrations.json").read_bytes())["items"]
        self.assertEqual(next(i["control"] for i in items if i["id"] == "L19"), SWITCH)
        row = sample()
        del row["light_samples"]["reflection_filter"]
        a = attach(row)
        self.assertNotIn("reflection_filter", a)
        self.assertFalse(a["tasks"])
        pair = [a, attach(sample(frame=1))]
        report = check.compare(pair, pair, SWITCH)
        self.assertEqual(report["state"], "unmeasured")
        self.assertEqual(report["rejected"], dict(no_diagnostics=1, no_opposite_mode=1))

    def test_reject_bad_clock_route_layout_and_history(self):
        for mutate in [
            lambda r, f, p: f.update(frame=1),
            lambda r, f, p: f.update(lumen=False),
            lambda r, f, p: f.update(patches=[]),
            lambda r, f, p: r["lumen_denoiser"].update(lumen_frames=4),
            lambda r, f, p: r["lumen_denoiser"].update(previous_camera_available=False),
            lambda r, f, p: r["lumen_evidence"]["draw_submissions"]["passes"]["rt_reflection_trace"].update(status="disabled"),
            lambda r, f, p: r["light_samples"]["layers"]["normal"].update(size=[8]*2),
            lambda r, f, p: r["light_samples"]["layers"]["ray_depth"]["patches"][0].update(pixel=[3, 4]),
            lambda r, f, p: p.update(receiver_pixel=[7, 8]),
            lambda r, f, p: p.update(roughness=.125),
            lambda r, f, p: p.update(lake=True),
            lambda r, f, p: p.update(input=[float("nan")]*4),
            lambda r, f, p: p.update(frames=True),
            lambda r, f, p: p.update(frames=65.),
            lambda r, f, p: p.update(moments=[1., .5]),
        ]:
            row = sample()
            f = row["light_samples"]["reflection_filter"]
            mutate(row, f, f["patches"][0])
            with self.subTest(mutate=mutate.__code__.co_firstlineno), self.assertRaises(ValueError):
                attach(row, True)
        with self.assertRaisesRegex(ValueError, "dispatch"):
            attach(sample(), False)
        for row in (sample(rough=.03), sample(depth=-1.)):
            with self.assertRaisesRegex(ValueError, "Stale"):
                attach(row)

    def test_odd_pixel_requires_exact_normal_or_donor(self):
        row = sample()
        s = row["light_samples"]
        s["uv"] = [[7/16]*2]
        for k in ("normal", "environment"):
            s["layers"][k]["patches"][0]["pixel"] = [7]*2
        normal = s["layers"]["normal"]["patches"][0]
        self.assertEqual(attach(row)["tasks"]["P-L19"]["state"], "unmeasured")
        normal["wall_grid"] = dict(rows=[dict(pixel=[8]*2, rgba=normal["rgba"])])
        self.assertEqual(attach(row)["tasks"]["P-L19"]["state"], "measured")
        self.assertEqual(attach(sample(False))["tasks"]["P-L19"]["state"], "fallback")

    def test_exact_normal_without_wall_grid_and_reject_mismatch(self):
        row = sample()
        samples = row["light_samples"]
        samples["uv"] = [[7/16]*2]
        for k in ("normal", "environment"):
            samples["layers"][k]["patches"][0]["pixel"] = [7]*2
        p = samples["reflection_filter"]["patches"][0]
        p["receiver_normal"] = [0., 0., 1., 2/3]
        tap, = attach(row)["reflection_filter"]["taps"]
        self.assertEqual(tap["normal"], p["receiver_normal"])
        samples["layers"]["normal"]["patches"][0]["wall_grid"] = dict(
            rows=[dict(pixel=[8]*2, rgba=[1., 0., 0., 2/3])])
        with self.assertRaisesRegex(ValueError, "normal"):
            attach(row)

    def test_confirmed_reveal_needs_both_donor_tests_and_breaks_lag(self):
        a, b = clip(True), clip(False)
        for enabled, side in [(True, a), (False, b)]:
            row = sample(enabled, 2, frames=1., temporal=1.)
            row["light_samples"]["reflection_filter"]["patches"][0]["disoccluded"] = True
            side[2] = attach(row)
        report = check.compare(a, b, SWITCH)
        event, = report["disocclusions"]
        self.assertEqual((event["frame"], event["tap"], event["band"]), (2, 0, "glossy"))
        self.assertEqual(event["native"]["temporal_minus_input"], 0.)
        band = report["bands"]["glossy"]
        self.assertEqual(band["reprojection"], dict(tagged=1, both_disoccluded=1, disagreement=0))
        self.assertEqual(band["stationary_runs"], 0)
        self.assertIsNone(band["lumen"]["lag_mae"])
        b[2]["reflection_filter"]["taps"][0]["disoccluded"] = False
        report = check.compare(a, b, SWITCH)
        self.assertEqual(report["disocclusions"], [])
        self.assertEqual(report["bands"]["glossy"]["reprojection"]["disagreement"], 1)

    def test_crossing_needs_stationary_camera_and_prior_matched_receiver(self):
        a, b = clip(True), clip(False)
        for enabled, series in ((True, a), (False, b)):
            row = sample(enabled, 2, depth=10., frames=1., temporal=1.)
            row["light_samples"]["reflection_filter"]["patches"][0]["disoccluded"] = True
            series[2] = attach(row)

        def foreground():
            event, = check.compare(a, b, SWITCH)["disocclusions"]
            return event.get("foreground")

        self.assertEqual(foreground()["depth"], 4.)
        for side in (a, b):
            side[1]["view"]["camera"][0] = 1.
        self.assertIsNone(foreground())
        for side in (a, b):
            side[1]["view"]["camera"][0] = 0.
        b[1]["reflection_filter"]["taps"][0]["depth"] = 2.
        self.assertIsNone(foreground())

    def test_invalid_disocclusion_cannot_count_as_a_reveal(self):
        for opts in [dict(camera=False), dict(frames=2.), dict(temporal=.25),
                     dict(rough=.03), dict(depth=-1.)]:
            row = sample(**{"frames": 1., "temporal": 1., **opts})
            row["light_samples"]["reflection_filter"]["patches"][0]["disoccluded"] = True
            with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, "disocclusion"):
                attach(row)
        row = sample()
        row["light_samples"]["reflection_filter"]["patches"][0]["disoccluded"] = 1
        with self.assertRaisesRegex(ValueError, "disocclusion"):
            attach(row)

    def test_paired_noise_and_lag_reverse_control(self):
        a, b = clip(True), clip(False)
        report = check.compare(a, b, SWITCH)
        self.assertEqual(report, check.compare(b, a, SWITCH))
        self.assertEqual(report["paired"], 4)
        glossy = report["bands"]["glossy"]
        self.assertEqual(glossy["stationary_runs"], 1)
        self.assertEqual(glossy["lumen"]["reused"], 4)
        self.assertEqual(glossy["native"]["mean_frames"], 2.5)
        self.assertAlmostEqual(glossy["lumen"]["variance"]["input"], .25)
        self.assertEqual(glossy["lumen"]["variance"]["temporal"], 0.)
        self.assertAlmostEqual(glossy["native"]["variance"]["temporal"], .25)
        self.assertEqual(glossy["lumen"]["lag_pairs"], 3)
        self.assertEqual(glossy["lumen"]["history_lag_mae"], glossy["lumen"]["lag_mae"])
        self.assertAlmostEqual(glossy["native"]["lag_mae"]["temporal"]["previous"], 1.)
        self.assertEqual(glossy["native"]["lag_mae"]["temporal"]["current"], 0.)
        self.assertIsNone(check.compare(clip(True, 6), clip(False, 6), SWITCH)
                          ["bands"]["glossy"]["native"]["lag_mae"])
        self.assertEqual(check.compare(a, b, "gi-contact")["state"], "unmeasured")
        b[0] = attach(sample(False, 0, value=1.))
        matched = check.compare(a, b, SWITCH)["bands"]["glossy"]
        self.assertEqual(matched["native"]["lag_pairs"], 2)
        self.assertEqual(matched["lumen"]["lag_pairs"], 2)
        b[0]["view"]["camera"][0] += 1
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            check.compare(a, b, SWITCH)

    def test_separate_stationary_receivers_exclude_mean_shift(self):
        a, b = [], []
        for i in range(6):
            for enabled, series in [(True, a), (False, b)]:
                series.append(attach(sample(enabled, i, value=100. if i >= 3 else 1.,
                                            depth=4. if i >= 3 else 2.)))
        band = check.compare(a, b, SWITCH)["bands"]["glossy"]
        self.assertEqual(band["stationary_runs"], 2)
        self.assertEqual(band["lumen"]["variance"]["input"], 0.)
        self.assertIsNone(band["lumen"]["lag_mae"])

    def test_motion_and_stale_dispatch_break_continuity(self):
        a, b = clip(True), clip(False)
        for side in a, b:
            side[1]["view"]["camera"][0] = 1.
        self.assertEqual(check.compare(a, b, SWITCH)["bands"]["glossy"]["stationary_runs"], 0)
        a[2]["reflection_filter"]["dispatch"] -= 1
        with self.assertRaisesRegex(ValueError, "dispatch"):
            check.compare(a, b, SWITCH)
        a, b = clip(True, 6), clip(False, 6)
        for row in a[2:]:
            row["reflection_filter"]["dispatch"] -= 1
        result = check.compare(a, b, SWITCH)
        self.assertEqual(result["dispatch_gaps"], [12])
        self.assertEqual(result["bands"]["glossy"]["stationary_runs"], 0)

    def test_cuts_reveals_invalid_samples_and_roughness(self):
        a, b = clip(True), clip(False)
        a[1] = attach(sample(True, 1, frames=1, temporal=1., camera=False))
        a[2] = attach(sample(True, 2, rough=.5, depth=12., frames=1.))
        b[2] = attach(sample(False, 2, rough=.5, depth=12.))
        a[3] = attach(sample(True, 3, rough=-.5))
        report = check.compare(a, b, SWITCH)
        self.assertEqual(report["camera_resets"], [1])
        self.assertEqual(report["rejected"], {"lake": 1})
        self.assertEqual(report["bands"]["glossy"]["stationary_runs"], 0)
        self.assertEqual(report["bands"]["rough"]["lumen"]["single"], 1)
        self.assertEqual(report["disocclusions"], [])
        self.assertEqual(report["bands"]["rough"]["reprojection"]["tagged"], 0)
        change, = report["transitions"]
        self.assertTrue(change["farther"] and change["same_pose"])
        self.assertEqual((change["before"], change["after"]), ("glossy", "rough"))
        self.assertAlmostEqual(change["lumen"]["temporal_minus_input"], -.5)
        b[2] = attach(sample(False, 2, rough=.5, depth=4.))
        report = check.compare(a, b, SWITCH)
        self.assertFalse(report["transitions"])
        self.assertEqual(report["rejected"]["receiver_mismatch"], 1)

    def test_untraced_sky_and_single_mirror_are_not_history(self):
        row = sample(depth=-1., frames=0.)
        s = row["light_samples"]
        s["reflection_filter"]["patches"][0].update(temporal=[0.]*4, moments=[0.]*2)
        s["layers"]["ray_radiance"]["patches"][0]["rgba"] = [0.]*4
        self.assertEqual(attach(row)["tasks"]["P-L19"]["counters"]["rejected"], dict(untraced=1))
        mirror = attach(sample(rough=.03, temporal=1., frames=1))
        self.assertEqual(mirror["tasks"]["P-L19"]["state"], "unmeasured")
        self.assertEqual(mirror["reflection_filter"]["taps"][0]["band"], "mirror")


if __name__ == "__main__":
    unittest.main()

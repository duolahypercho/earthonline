"""Matched fixed PT stills without launching the renderer or requesting a GPU."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from earth_perf import lumen_receipts as check


def save(path, data):
    path.write_text(json.dumps(data))


def fixture(root, ref, unsupported=False):
    (root / "capture").mkdir(parents=True, exist_ok=True)
    spec = dict(name="court", time_of_day=13, weather="clear")
    camera = root / "capture/shots.json"
    save(camera, [spec, dict(name="street")])
    args = ["--shots", "cards.json", "--shots-only", "court", "--play-look", "--scene-light-capture",
            "--path-trace", "--pt-restir-di", "--pt-specular", "--rt-refine", "--rt-shadows",
            "--rt-local-lights", "--no-sharc", "--no-restir-gi", "--pt-reference" if ref else "--no-pt-reference",
            "--msaa", "1", "--sync-capture"]
    save(root / "inputs.json", dict(args=args, commits={"checkout": "a"*40},
         camera=dict(path="capture/shots.json", sha256=hashlib.sha256(camera.read_bytes()).hexdigest()),
         path_trace=dict(requested_frames=1024, reference=ref)))
    (root / "result.log").write_text("fixture\n")
    value = 5.0 if ref else 3.0
    (root / "court.scene.pfm").write_bytes(b"PF\n4 4\n-1.0\n" + struct.pack("<f", value)*48)
    (root / "court.png").write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", 4, 4))
    frames = 320 if unsupported else 1024
    scene = dict(source="4x4 Rgba16Float mips 1", frames_noted=frames+3, png="court.png", cd_per_unit=1,
                 luminance_cd_m2=dict(n=16, **{key: value for key in ("p01", "p10", "p50", "p90", "p99")}))
    save(root / "court.scene.json", scene)
    limit = 1024 if ref else 256
    run = frames if ref else None
    cfg = dict(max_bounces=4 if ref else 2, pt_reference=ref, pt_specular=True,
               max_frames_stationary=limit, sharc=False, restir_gi=False)
    delta = dict(frames=frames, traced_frames=frames)
    stats = dict(frames=1040, stationary_frames=1023, traced_frames=1030, spec_frames=1030,
                 reference_frames=run or 0, reference_reset=None)
    status = dict(requested=ref, compiled=ref, active=ref, reason=None if ref else "not requested",
                  submitted_frames=1030 if ref else None, reset=None, stationary_run=run, restir_gi=False,
                  max_frames=limit if ref else None, max_bounces=4 if ref else None, specular=ref)
    lane = dict(receivers=2, reused=1, at_limit=1, min=1, max=limit, mean=(1+limit)/2)
    hist = dict(schema="eo-path-history/1", trace=1030, size=[2, 2], reset=None, reference=ref,
                reference_run=run, limit=limit, diffuse=lane, specular=lane.copy())
    if unsupported:
        status.update(active=False, compiled=False, submitted_frames=None, reason="requires ray queries")
        cfg = stats = hist = None
        delta = dict(frames=0, traced_frames=0)
    pt = dict(shot_frame=frames, scene_frame=frames+3, requested_frames=1024, reference_requested=ref,
              state="unavailable" if unsupported else "recorded", sequence_reset=not unsupported,
              reason="requires ray queries" if unsupported else None, history=hist, reference=status)
    rt = dict(path_trace=dict(asked=True, live=not unsupported, config=cfg, stats=stats),
              shot=dict(path_trace=delta))
    shot = dict(input=spec, name="court", file="court.png", time_of_day=13, weather="clear",
                cloud_clock_s=720, water_clock_s=120, settle=dict(settled=True, stale_left=0),
                resolved=dict(eye=[1, 2, 3], yaw_rad=1, pitch_rad=0, fov_y_deg=60),
                taa=dict(frames=frames, fixed_frames=frames, scene_light=scene, path_trace=pt),
                rt=rt, rt_path_trace=stats)
    save(root / "court.json", shot)
    return shot


class PathReferenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref = Path(tmp.name) / "reference"
        self.off = Path(tmp.name) / "control"
        fixture(self.ref, True)
        fixture(self.off, False)

    def cli(self, *args):
        with redirect_stdout(io.StringIO()) as out:
            code = check.main([str(self.ref), "--require", "P-L21", *args])
        return code, json.loads(out.getvalue())["observations"][0]

    def earlier(self, frames, value):
        path = self.ref.parent / str(frames)
        shot = fixture(path, True)
        inputs = json.loads((path / "inputs.json").read_text())
        inputs["path_trace"]["requested_frames"] = frames
        save(path / "inputs.json", inputs)
        taa = shot["taa"]
        receipt = taa["path_trace"]
        taa.update(frames=frames, fixed_frames=frames)
        receipt.update(shot_frame=frames, requested_frames=frames, scene_frame=frames+3)
        receipt["reference"]["stationary_run"] = receipt["history"]["reference_run"] = frames
        for key in ("diffuse", "specular"):
            receipt["history"][key].update(at_limit=0, mean=(frames+1)/2, max=frames)
        shot["rt"]["shot"]["path_trace"].update(frames=frames, traced_frames=frames)
        shot["rt_path_trace"]["reference_frames"] = frames
        scene = taa["scene_light"]
        scene["frames_noted"] = frames+3
        for q in ("p01", "p10", "p50", "p90", "p99"):
            scene["luminance_cd_m2"][q] = value
        save(path / "court.scene.json", scene)
        save(path / "court.json", shot)
        (path / "court.scene.pfm").write_bytes(b"PF\n4 4\n-1.0\n" + struct.pack("<f", value)*48)
        return path

    def locked(self, low=9, mid=4, low_frames=256):
        fixture(self.ref, True)
        fixture(self.off, False)
        a, b = self.earlier(low_frames, low), self.earlier(512, mid)
        for root in (self.ref, self.off, a, b):
            plan = json.loads((root / "inputs.json").read_text())
            plan["args"].extend(["--capture-lock", "--quality", "high"])
            save(root / "inputs.json", plan)
            args = plan["args"].copy()
            args[args.index("--shots") + 1] = str(root / "capture/shots.json")
            shot = json.loads((root / "court.json").read_text())
            ref = str(plan["path_trace"]["reference"]).lower()
            shot.update(mode="shots", width=4, height=4, command_line=["eo-app", "--priority", *args, "--out", str(root)],
                        build=dict(profile="release", commit="a"*40, checkout_commit="a"*40,
                                   exe_sha256="e"*64, checkout_changed_tracked_files=0,
                                   tables=[dict(path="materials.json", sha256="c"*64)]),
                        switches=dict(play_look=True, agents=True, args="Args { quality: High, quality: 1 }",
                                      look="Lighting { pt_reference: " + ref + " }",
                                      environment=dict(EO_SHOT_FRAMES=str(shot["taa"]["frames"]))),
                        agents=dict(on=True, ready=True, sync_capture=True, feed_late_steps=0, pose_digest="d"*16),
                        daylight=dict(day_of_year=128, sun_altitude_deg=50, sun_azimuth_deg=155, world_clock_s=0))
            shot["rt"].update(pt_restir_di=dict(asked=True, live=True),
                              scene_stats=dict(instances=56, instance_triangles=35000))
            shot["settle"].update(uploads_pending=0, lock=dict(locked=True, flushed=True, pack_digest="b"*16))
            shot["resolved"].update(near=0.5, far=20000, aspect=1)
            save(root / "court.json", shot)
        return ["--against", str(self.off), "--earlier", str(a), str(b), "--require-convergence"]

    def test_smaller_primary_change_is_evidence_only_for_pinned_series(self):
        args = self.locked()
        code, row = self.cli(*args)
        self.assertEqual(code, 0)
        self.assertEqual(row["convergence"]["state"], "decreasing")
        self.assertAlmostEqual(row["convergence"]["ratio"], 0.2)
        self.assertEqual(row["shot"]["measured_inputs"]["quality"], "high")
        self.assertNotIn("converged", row)
        self.assertEqual(self.cli("--against", str(self.off), "--require-convergence")[0], 1)
        self.assertEqual(self.cli(*self.locked(low_frames=128))[0], 1)
        a, b = self.earlier(256, 9), self.earlier(512, 4)
        fixture(self.ref, True)
        fixture(self.off, False)
        code, row = self.cli("--against", str(self.off), "--earlier", str(a), str(b), "--require-convergence")
        self.assertEqual(code, 1)
        self.assertEqual(row["accumulation"]["state"], "measured")
        self.assertIn("provenance", row["convergence"]["reason"])

    def test_growing_flat_or_zero_changes_do_not_qualify(self):
        for low, mid, trend in ((7, 7, "growing"), (9, 8, "growing"), (5, 5, "unchanged")):
            with self.subTest(low=low, mid=mid):
                code, row = self.cli(*self.locked(low, mid))
                self.assertEqual(code, 1)
                self.assertEqual(row["state"], "measured")
                self.assertEqual(row["convergence"]["state"], trend)
                self.assertNotIn("P-L21", row["measured"])

    def test_growth_survives_signed_cancellation(self):
        args = self.locked(low=7, mid=6)
        # The last window has zero signed change but four times the absolute residual.
        p = self.ref / "court.scene.pfm"
        p.write_bytes(b"PF\n4 4\n-1.0\n" + struct.pack("<f", 2)*24 + struct.pack("<f", 10)*24)
        shot = json.loads((self.ref / "court.json").read_text())
        scene = shot["taa"]["scene_light"]
        scene["luminance_cd_m2"].update(p01=2, p10=2, p50=10, p90=10, p99=10)
        save(self.ref / "court.scene.json", scene)
        save(self.ref / "court.json", shot)
        code, row = self.cli(*args)
        self.assertEqual(code, 1)
        self.assertAlmostEqual(row["accumulation"]["differences_cd_m2"][-1]["mean_signed"], 0)
        self.assertAlmostEqual(row["convergence"]["ratio"], 4)

    def test_provenance_must_match_on_every_arm(self):
        args = self.locked()
        for root, mutate in (
                (self.ref, lambda d: d["build"].update(checkout_changed_tracked_files=1)),
                (self.off, lambda d: d["build"].update(exe_sha256="b"*64)),
                (self.off, lambda d: d["rt"]["pt_restir_di"].update(live=False)),
                (self.ref, lambda d: d["switches"].update(look="Other { pt_reference: true }")),
                (Path(args[3]), lambda d: d["switches"].update(args="Args { quality: Low }")),
                (Path(args[3]), lambda d: d["switches"]["environment"].update(EO_SHOT_FRAMES="512")),
                (Path(args[3]), lambda d: d["build"]["tables"][0].update(sha256="9"*64)),
                (Path(args[4]), lambda d: d["settle"]["lock"].update(pack_digest="0"*16)),
                (Path(args[4]), lambda d: d["agents"].update(pose_digest="1"*16)),
                (Path(args[4]), lambda d: d["agents"].update(feed_late_steps=1)),
                (Path(args[4]), lambda d: d["resolved"].update(near=0.75)),
                (Path(args[4]), lambda d: d["rt"]["scene_stats"].update(instance_triangles=321)),
                (Path(args[4]), lambda d: d["daylight"].update(world_clock_s=2)),
                (Path(args[4]), lambda d: d["command_line"].insert(1, "--new-default"))):
            with self.subTest(root=root, mutate=mutate):
                file = root / "court.json"
                old = file.read_bytes()
                shot = json.loads(old)
                mutate(shot)
                save(file, shot)
                code, row = self.cli(*args)
                self.assertEqual(code, 1)
                self.assertEqual(row["convergence"]["state"], "unavailable")
                self.assertEqual(row["state"], "measured")
                file.write_bytes(old)

    def test_three_fixed_windows_compare_linear_images_without_a_convergence_claim(self):
        a, b = self.earlier(256, 9), self.earlier(512, 4)
        code, row = self.cli("--against", str(self.off), "--earlier", str(a), str(b))
        self.assertEqual(code, 0)
        first, second = row["accumulation"]["differences_cd_m2"]
        self.assertEqual((first["start"], first["end"], second["end"]), (256, 512, 1024))
        self.assertAlmostEqual(first["mean_signed"], -5)
        self.assertAlmostEqual(second["mean_absolute"], 1)
        self.assertAlmostEqual(row["linear_difference_cd_m2"]["mean_absolute"], 2)
        self.assertNotIn("converged", row["accumulation"])

    def test_earlier_windows_require_matching_release_camera_and_settled_history(self):
        a, b = self.earlier(256, 9), self.earlier(512, 4)
        for pair in ([b, a], [a, a], [a, self.off]):
            with self.assertRaisesRegex(ValueError, "increasing"):
                check.verify(self.ref, self.off, pair)
        with self.assertRaisesRegex(ValueError, "real-time control"):
            check.verify(self.ref, None, [a, b])
        path = b / "court.json"
        shot = json.loads(path.read_text())
        shot["settle"]["settled"] = False
        save(path, shot)
        code, row = self.cli("--against", str(self.off), "--earlier", str(a), str(b))
        self.assertEqual(code, 1)
        self.assertIn("512 frames", row["reason"])
        self.assertNotIn("differences_cd_m2", row["accumulation"])
        shot["resolved"]["fov_y_deg"] += 1
        save(path, shot)
        with self.assertRaisesRegex(ValueError, "Different path cameras"):
            check.verify(self.ref, self.off, [a, b])

    def test_native_reference_and_matched_control_linear_result(self):
        code, result = self.cli("--against", str(self.off))
        self.assertEqual(code, 0)
        self.assertEqual(result["measured"], ["P-L21"])
        self.assertAlmostEqual(result["linear_difference_cd_m2"]["mean_signed"], 2)
        self.assertAlmostEqual(result["linear_difference_cd_m2"]["mean_absolute"], 2)
        self.assertEqual(result["shot"]["history"]["specular"]["at_limit"], 1)
        self.assertEqual(result["against"]["history"]["limit"], 256)
        self.assertNotIn("converged", result)
        self.assertEqual(self.cli()[0], 1)
        self.assertEqual(check.verify(self.ref / "court.json", self.off)["mode"], "path_trace")

    def test_preparation_is_outside_the_fixed_window_and_matches(self):
        def prepare(root, ref):
            shot = fixture(root, ref)
            taa = shot["taa"]
            taa["path_trace"]["preparation_frames"] = 8
            taa["path_trace"]["scene_frame"] += 8
            taa["scene_light"]["frames_noted"] += 8
            save(root / "court.scene.json", taa["scene_light"])
            save(root / "court.json", shot)
        prepare(self.ref, True)
        with self.assertRaisesRegex(ValueError, "Different path"):
            check.verify(self.ref, self.off)
        prepare(self.off, False)
        self.assertEqual(self.cli("--against", str(self.off))[0], 0)

    def test_unsupported_and_reset_windows_are_not_approved(self):
        fixture(self.ref, True, unsupported=True)
        code, row = self.cli("--against", str(self.off))
        self.assertEqual((code, row["state"]), (1, "fallback"))
        self.assertNotIn("linear_difference_cd_m2", row)
        shot = fixture(self.ref, True)
        pt = shot["taa"]["path_trace"]
        pt["reference"]["stationary_run"] = pt["history"]["reference_run"] = 128
        shot["rt_path_trace"]["reference_frames"] = 128
        for channel in ("specular", "diffuse"):
            pt["history"][channel].update(at_limit=0, max=128, mean=64.5)
        save(self.ref / "court.json", shot)
        code, row = self.cli("--against", str(self.off))
        self.assertEqual(code, 1)
        self.assertIn("reset", row["reason"])

    def test_real_time_fractional_weights_and_unsupported_mirror_fallback(self):
        shot = fixture(self.off, False)
        history = shot["taa"]["path_trace"]["history"]
        history["specular"].update(at_limit=0, max=7.5, mean=4.25)
        save(self.off / "court.json", shot)
        self.assertEqual(self.cli("--against", str(self.off))[0], 0)
        shot = fixture(self.ref, True)
        shot["taa"]["path_trace"]["history"]["specular"].update(
            at_limit=0, receivers=0, reused=0, min=None, max=None, mean=None)
        save(self.ref / "court.json", shot)
        self.assertEqual(self.cli("--against", str(self.off))[0], 1)

    def test_stale_modes_frames_and_receivers(self):
        for path, value in [
            ("taa.path_trace.scene_frame", 1024), ("taa.path_trace.shot_frame", 1000),
            ("taa.path_trace.reference.active", False), ("taa.path_trace.history.trace", 1029),
            ("taa.path_trace.history.schema", "eo-path-history/0"), ("taa.path_trace.history.size", [2, 3]),
            ("taa.path_trace.history.diffuse.max", 1024.5), ("taa.path_trace.history.diffuse.reused", True),
            ("taa.path_trace.history.specular.at_limit", 0), ("taa.path_trace.history.specular.mean", 4.41),
            ("taa.path_trace.history.reference_run", 1023), ("taa.path_trace.sequence_reset", False),
            ("rt.shot.path_trace.traced_frames", 1025), ("rt.path_trace.live", False),
            ("rt.path_trace.config.pt_specular", False), ("rt.path_trace.config.sharc", True),
            ("taa.path_trace.history.diffuse.mean", 5), ("resolved.yaw_rad", 2),
        ]:
            with self.subTest(path=path):
                shot = fixture(self.ref, True)
                parent = shot
                *keys, key = path.split(".")
                for k in keys:
                    parent = parent[k]
                parent[key] = value
                save(self.ref / "court.json", shot)
                with self.assertRaises(ValueError):
                    check.verify(self.ref, self.off)

    def test_same_mode_wrong_plan_settings_or_images_rejected(self):
        with self.assertRaises(ValueError):
            check.verify(self.ref, self.ref)
        for filename, data in [
            ("capture/shots.json", b"[]"), ("court.scene.pfm", b"PF\n4 4\n-1.0\n" + bytes(192)),
            ("court.png", b"bad"), ("court.scene.json", b"{}"), ("result.log", b"gpu: device lost\n"),
            ("settings.json", b"{}"),
        ]:
            with self.subTest(file=filename):
                path = self.off / filename
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    check.verify(self.ref, self.off)
                path.unlink()
                fixture(self.off, False)
        inputs = json.loads((self.off / "inputs.json").read_bytes())
        inputs["args"].append("--no-rt-refine")
        save(self.off / "inputs.json", inputs)
        with self.assertRaises(ValueError):
            check.verify(self.ref, self.off)

"""Functional tests for the native release-clip verifier."""
from collections import Counter
import json
import math
from pathlib import Path
import tempfile
import unittest

from tools.tests.test_light_receipts import clip_fixture, replace, save
from . import sun_reuse as check


def render(folder, mode, names):
    enabled, pyramid, keep = check.MODES[mode]
    clip_fixture(folder, off=not enabled)
    sample = json.loads((folder / "road.json").read_bytes())
    camera_path = folder / "capture/clip.json"
    args = sample["command_line"] + ["--no-smooth-time",
            "--sun-clipmap" if pyramid else "--no-sun-clipmap",
            "--keep-sun-pages" if keep else "--no-keep-sun-pages"]
    sample["build"].update(commit="a"*40, exe_sha256="b"*64)
    sample["command_line"] = ["app", "--sealed-rooms", "--measured-defaults",
                              "--clip", str(camera_path), *args[2:], "--out", str(folder)]
    specs = []
    layout = "clipmap" if pyramid else "two_level"
    spans = check.SPANS[layout]
    for name in names:
        (folder / name).mkdir()
        jump, motion, crossing = name == "cut", name == "sun", name == "cross"
        seconds, step = (0.1, 1) if jump else (0.2, 6)
        keys = []
        for i in range(7 if jump else 3):
            x = 10 if jump and i >= 2 else 1.5*i if crossing else 0
            keys.append(dict(t=i*step/60, eye=[x, 1, 0], look_at=[x, 1, -1]))
        spec = dict(name=name, keys=keys, seconds=seconds, fps=60/step, time_of_day=14, fov=74)
        if motion:
            spec["hour_end"] = 16
        specs.append(spec)
        rows, cumulative, reads = [], Counter(), Counter()
        held = 8
        for i, key in enumerate(keys):
            tick, serial = i*step, i*step + 9
            data = (folder / "road/0000.png").read_bytes()
            path = f"{name}/{i:04}.png"
            (folder / path).write_bytes(data)
            row = dict(frame=i, file=path, eye=key["eye"], yaw_rad=0, pitch_rad=0,
                       sim_frame=tick, t_s=tick/60, time_of_day=14+i if motion else 14,
                       sun_sim_time_s=tick/60)
            rows.append(row)
            if not enabled:
                row["virtual_shadow_maps"] = sample["frames"][0]["virtual_shadow_maps"]
                continue
            ticks = step if i else 1
            cut = jump and i == 2
            redraw = motion or (crossing and not keep) or held == 0
            mapped = 0 if cut else 8*ticks
            drawn = mapped if redraw else 0
            invalid = drawn if held else 0
            counters = dict(plans=ticks, requested=mapped+ticks, mapped=mapped, unmapped=ticks,
                            static_redraws=drawn, static_reuse=mapped-drawn, posed_redraws=mapped,
                            allocations=drawn, evicted=0, invalidated=held if cut else invalid, receipts=ticks)
            depth = dict(candidates=5*ticks, mapped=3*ticks, misses=2*ticks, overflow=0,
                         clipmap_address_reads=7*ticks if pyramid else 0, clipmap_repeated_reads=0)
            cumulative.update(counters)
            reads.update(depth)
            after = 0 if cut else 8
            interval = dict(counters, held_before=held, held_after=after, depth_samples=dict(depth, stride=8),
                            first_sim_frame=tick-ticks+1, last_sim_frame=tick)
            held = after
            vsm = dict(active=not cut, allocated=True, layout=layout, capacity=8, caster_capacity_per_page=512,
                       mapped=after, requested=after+1, static_redraws=after if redraw else 0,
                       static_reuse=0 if redraw else after, posed_redraws=after, interval=interval,
                       totals=dict(cumulative, held=after, depth_samples=dict(reads, stride=8)),
                       last_overflow_pages=0, fallback_reason="awaiting_feedback" if cut else None)
            row["virtual_shadow_maps"] = vsm
            if cut:
                continue
            origin = [[math.floor(key["eye"][0]/s)-4, -4] for s in spans]
            angle = i*0.1 if motion else 0
            table = dict(eye=key["eye"], owner=1, serial=serial, span_m=spans, origin=origin, source_epoch=1,
                         axes=[[math.cos(angle), 0, math.sin(angle)], [0, 1, 0]],
                         view_proj_columns=[[1, 0, 0, 0]]*4, static_redraw_mask=255 if redraw else 0,
                         cell_slots=[[8*k+(4 if jump else -origin[0][0]), k] for k in range(8)])
            vsm["clipmap_table" if pyramid else "c0_table"] = table
            vsm.update(feedback_age=1, overflow_receipt=dict(owner=1, serial=serial-1, mask=0),
                       caster_feedback=dict(owner=1, serial=serial-1, cascade_fallback=0, redraw_commands=[1]*8))
        sequence = dict(sample["sequence"], seconds=seconds, keys=keys, written_fps=60/step,
                        written_frames=len(rows))
        save(folder / (name + ".json"), dict(sample, name=name, sun_clock="keyed" if motion else "fixed",
                                             sequence=sequence, frames=rows))
    save(camera_path, specs)
    replace(folder / "inputs.json", lambda data: data.update(args=args,
            camera=dict(path="capture/clip.json", sha256=check.clip.digest(camera_path.read_bytes()))))


class Reuse(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.paths = {k: Path(work.name) / k for k in [*check.MODES, "motion", "motion_ordinary"]}
        for key, root in self.paths.items():
            extra = key.startswith("motion")
            render(root, {"motion": "kept", "motion_ordinary": "ordinary"}.get(key, key),
                   ["sun", "cut"] if extra else ["fixed", "cross"])

    def edit(self, mode, name, n, fn):
        replace(self.paths[mode] / (name + ".json"), lambda d: fn(d["frames"][n]["virtual_shadow_maps"]))

    def test_comparison_distinguishes_fixed_motion_cuts_and_disabled_reference(self):
        data = check.verify(**self.paths)
        self.assertEqual(data["gaps"], [] if data["clips"]["fixed"]["comparisons"]["cold"]
                         ["mean_abs_rgb8"] is not None else ["pixel_comparison_needs_pillow"])
        run = data["clips"]["cross"]["runs"]
        self.assertEqual(run["kept"]["events"]["moving_view_reused_slots"], 16)
        self.assertEqual(run["kept"]["pages"]["static_reuse"], 104)
        self.assertEqual(run["kept"]["depth_samples"]["misses"], 26)
        self.assertEqual(run["cold"]["pages"]["static_reuse"], 0)
        self.assertEqual(run["ordinary"]["fallback_frames"], {"disabled": 3})
        self.assertEqual(data["clips"]["fixed"]["comparisons"]["ordinary"]["changed_pngs"], 3)
        self.assertEqual(data["clips"]["sun"]["runs"]["kept"]["events"]["sun_changes"], 2)
        self.assertEqual(data["clips"]["cut"]["runs"]["kept"]["events"]["recovered_cuts"], 1)

    def test_new_world_cells_in_old_slots_do_not_prove_reuse(self):
        for i in range(1, 3):
            self.edit("kept", "cross", i, lambda d: d["clipmap_table"].update(
                cell_slots=[[8*k+4, k] for k in range(8)]))
        result = check.verify(**self.paths)
        self.assertIn("no_retained_while_moving", result["gaps"])

    def test_missing_sun_or_cut_stays_partial(self):
        data = check.verify(**{k: self.paths[k] for k in check.MODES})
        self.assertIn("no_sun_changes", data["gaps"])
        self.assertIn("no_recovered_cuts", data["gaps"])

    def test_rejects_stale_and_wrong_owner_feedback(self):
        self.edit("kept", "fixed", 1, lambda v: v["caster_feedback"].update(owner=2))
        with self.assertRaisesRegex(ValueError, "stale"):
            check.verify(**self.paths)
        self.edit("kept", "fixed", 1, lambda v: v["caster_feedback"].update(owner=1, serial=7))
        with self.assertRaisesRegex(ValueError, "stale"):
            check.verify(**self.paths)

    def test_cut_cannot_keep_old_results(self):
        self.edit("motion", "cut", 2, lambda v: v.update(caster_feedback={"serial": 2}))
        with self.assertRaisesRegex(ValueError, "camera cut"):
            check.verify(**self.paths)

    def test_rejects_bad_clock_even_with_matching_plan(self):
        replace(self.paths["cold"] / "fixed.json", lambda d: d["frames"][2].update(time_of_day=14.0001))
        with self.assertRaisesRegex(ValueError, "wrong rendered sun"):
            check.verify(**self.paths)

    def test_rejects_different_build_or_other_control(self):
        replace(self.paths["cold"] / "inputs.json", lambda d: d["args"].append("--no-shadows"))
        with self.assertRaisesRegex(ValueError, "unmatched cold"):
            check.verify(**self.paths)

    def test_frozen_camera_path_and_expanded_request_must_match(self):
        for arm, name, index, bad in (("kept", "fixed", 4, "not-frozen.json"),
                                      ("kept", "cross", 1, "--silent-extra"),
                                      ("cold", "fixed", 1, "--no-shadows"),
                                      ("motion", "sun", 2, "--other-marker"),
                                      ("motion_ordinary", "sun", 1, "--wrong-prefix")):
            path = self.paths[arm] / (name + ".json")
            before = path.read_bytes()
            with self.subTest(arm=arm, bad=bad):
                replace(path, lambda doc: doc["command_line"].__setitem__(index, bad))
                with self.assertRaises(ValueError):
                    check.verify(**self.paths)
                path.write_bytes(before)

    def test_measured_boundary_and_explicit_opt_out(self):
        root = self.paths["kept"]
        _, _, (commit, _, _) = check.clip_plan(root)
        doc = json.loads((root / "fixed.json").read_bytes())
        original = doc["command_line"]
        for prefix in ([], ["--sealed-rooms"], ["--measured-defaults"]*2,
                       ["--sun-clipmap", "--measured-defaults"], ["--measured-defaults", "--extra"]):
            doc["command_line"] = [original[0], *prefix, *original[3:]]
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                check.clip_command(root, doc, commit, {})
        replace(root / "inputs.json", lambda m: m["args"].append("--no-measured-defaults"))
        doc["command_line"] = [original[0], *original[3:-2], "--no-measured-defaults", *original[-2:]]
        check.clip_command(root, doc, commit, {})
        doc["command_line"].insert(1, "--measured-defaults")
        with self.assertRaisesRegex(ValueError, "opt-out"):
            check.clip_command(root, doc, commit, {})

    def test_different_native_releases_cannot_share_one_clip_set(self):
        for key, bad in (("exe_sha256", "e"*64), ("commit", "d"*40),
                         ("checkout_changed_tracked_files", 1)):
            path = self.paths["motion"] / "cut.json"
            before = path.read_bytes()
            with self.subTest(key=key):
                replace(path, lambda doc: doc["build"].update({key: bad}))
                with self.assertRaises(ValueError):
                    check.verify(**self.paths)
                path.write_bytes(before)

    def test_check_copied_layer_and_require_matching_digest_across_jobs(self):
        def layer(folder, value):
            path = folder / "capture/settings-layer.json"
            save(path, value)
            replace(folder / "inputs.json", lambda meta: meta.update(
                layer=dict(path="capture/settings-layer.json", sha256=check.clip.digest(path.read_bytes()))))

        for arm, folder in self.paths.items():
            layer(folder, {})
            replace(folder / "inputs.json", lambda meta: meta["args"].extend(["--settings-layer", "source"]))
            for name in (("sun", "cut") if arm.startswith("motion") else ("fixed", "cross")):
                def stage(doc):
                    doc["command_line"][-2:-2] = ["--settings-layer", str(folder / "capture/settings-layer.json")]
                replace(folder / (name + ".json"), stage)
        self.assertEqual(check.verify(**self.paths)["exe_sha256"], "b"*64)
        off = self.paths["cold"]
        save(off / "capture/settings-layer.json", {"change": 1})
        with self.assertRaisesRegex(ValueError, "settings layer digest"):
            check.verify(**self.paths)
        layer(off, {"change": 1})
        with self.assertRaisesRegex(ValueError, "unmatched cold"):
            check.verify(**self.paths)

    def test_rendered_commands_must_match_worker(self):
        replace(self.paths["kept"] / "fixed.json", lambda r: r["command_line"].append("--no-shadows"))
        with self.assertRaisesRegex(ValueError, "wrong rendered switch"):
            check.verify(**self.paths)

    def test_invalidated_pages_must_be_accounted_for(self):
        self.edit("kept", "fixed", 0, lambda v: v["interval"].update(held_before=6))
        with self.assertRaisesRegex(ValueError, "residency"):
            check.verify(**self.paths)

    def test_delayed_receipts_are_not_new_draws(self):
        def replay(v):
            v["feedback_age"] = 2
            v["caster_feedback"]["serial"] -= 1
            v["overflow_receipt"]["serial"] -= 1
        self.edit("motion", "cut", 1, replay)
        with self.assertRaisesRegex(ValueError, "replayed"):
            check.verify(**self.paths)

    def test_rejects_wrong_overflow_mask(self):
        self.edit("kept", "fixed", 1, lambda v: v["caster_feedback"].update(redraw_commands=[513]*8))
        with self.assertRaisesRegex(ValueError, "overflow mask"):
            check.verify(**self.paths)

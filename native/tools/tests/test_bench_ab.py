"""Unit tests for bench_ab.py; no GPU.

  python3 -I -m unittest discover -s native/tools/tests -v
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bench_ab  # noqa: E402


def seg(name, serial, enc_min, pump_min=0.2, frame=6.0, used_split=None):
    return {
        "name": name,
        "gpu_serial_ms": serial,
        "cpu_encode_submit_ms": {"min": enc_min, "median": enc_min + 1.0},
        "cpu_streaming_pump_ms": {"min": pump_min},
        "budget": {"budget_ms": 10.0, "frame_total_ms": {"median": frame},
                   "used_split_ms_median": used_split or {"gpu_draw": 1.0}},
    }


def run(path, segs, width=1920):
    return {"_path": path, "adapter": {"name": "gpu"}, "settings": {"width": width, "height": 1080, "msaa": 1},
            "look": {"render_size": [1920, 1080]}, "segments": segs}


class FakePopen:
    """Stands in for subprocess.Popen: writes the run's result and ends after `polls` polls.
    `alive` counts the runs not yet ended."""
    alive = 0
    most = 0
    log = []

    def __init__(self, cmd, stdout, stderr, write=None, polls=0):
        self.label = cmd[cmd.index("--label") + 1]
        self.left = polls
        FakePopen.log.append(("start", self.label))
        FakePopen.alive += 1
        FakePopen.most = max(FakePopen.most, FakePopen.alive)
        write(cmd)

    def poll(self):
        if self.left > 0:
            self.left -= 1
            return None
        if self.left == 0:
            self.left = -1
            FakePopen.alive -= 1
            FakePopen.log.append(("end", self.label))
        return 1  # --check-max exits 1 on a spike and still writes its result

    def terminate(self):
        pass


@contextlib.contextmanager
def fake_runs(write, polls=0):
    FakePopen.alive, FakePopen.most, FakePopen.log = 0, 0, []
    orig, orig_poll = bench_ab.subprocess.Popen, bench_ab.POLL_S
    bench_ab.subprocess.Popen = lambda cmd, stdout, stderr: FakePopen(cmd, stdout, stderr, write, polls)
    bench_ab.POLL_S = 0
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            yield FakePopen
    finally:
        bench_ab.subprocess.Popen, bench_ab.POLL_S = orig, orig_poll


class BenchAb(unittest.TestCase):
    def test_wall_rate_counts_every_frame_and_every_round(self):
        def sample(n, elapsed, p99):
            s = seg("street", {"city": 1}, 1.5, frame=0.5)
            s["wall_interval_ms_two_frames_in_flight"] = {
                "n": n, "elapsed_ms": elapsed, "median": 2.0, "p99": p99}
            return run("capture", [s])
        a, b = sample(3, 60., 50.), sample(1, 40., 40.)
        result = bench_ab.compare([a, b], [a, a])
        wall = result["segments"][0]["wall"]
        self.assertEqual(wall["base"]["runs_fps"], [50., 25.])
        self.assertEqual(wall["base"]["fps"], 40.)
        self.assertEqual(wall["base"]["worst_run_p99_ms"], 50.)
        self.assertEqual(wall["new"]["fps"], 50.)
        for md in (True, False):
            self.assertIn("40.0 [25.0–50.0] (4) -> 50.0 [50.0–50.0] (6)", bench_ab.report(result, md))

    def test_wall_rate_survives_a_retry_of_another_path(self):
        def capture(*names):
            rows = [seg(name, {"city": 1}, 1.5) for name in names]
            for row in rows:
                row["wall_interval_ms_two_frames_in_flight"] = {"n": 10, "elapsed_ms": 200., "p99": 27.}
            return run("capture", rows)
        both, dry = capture("dry", "rain"), capture("dry")
        rows = bench_ab.compare([both, dry], [both, dry])["segments"]
        self.assertEqual([s["wall"]["base"]["frames"] for s in rows], [20, 10])
        rows = bench_ab.compare([both, dry], [both])["segments"]
        self.assertIsNone(rows[0]["wall"])
        self.assertEqual(rows[1]["wall"]["new"]["fps"], 50.)

    def test_no_invented_rates_for_incomplete_reports(self):
        s = seg("street", {"city": 1}, 1.5)
        sample = run("capture", [s])
        for invalid in ({}, {"n": 2, "p99": 5.}, {"n": 2, "p99": 5., "elapsed_ms": 0.},
                        {"n": 2, "p99": 5., "elapsed_ms": float("nan")}):
            s["wall_interval_ms_two_frames_in_flight"] = invalid
            self.assertIsNone(bench_ab.compare([sample], [sample])["segments"][0]["wall"])

    def test_top_pass_separates_lighting_and_water_without_recounting_them(self):
        def walk(light, water):
            s = seg("walk", {"water_fft": 0, "water_copy_and_ppr": 0,
                             "water_and_glass": light + water + 1, "sky": 1}, 2)
            s["wall_interval_ms_two_frames_in_flight"] = {"n": 5, "elapsed_ms": 50, "p99": 11}
            detail = {"lighting_before_composite": light, "rt_composite": 0.5, "city_rest": 0.5,
                      "water_fft": 0, "water_copy_and_ppr": 0, "water_and_glass": water}
            s["late_to_water_serial_ms"] = {k: {"median": v, "n": 5} for k, v in detail.items()}
            return s

        a, b = walk(4, 1), walk(7, 0.5)
        base, new = [run("a", [a])], [run("b", [b])]
        row = bench_ab.compare(base, new)["segments"][0]
        self.assertEqual(row["top_pass"], ("lighting_before_composite", 3))
        self.assertEqual(row["gpu"]["base"], 7)
        self.assertEqual(row["gpu"]["new"], 9.5)
        self.assertEqual(row["wall"]["new"]["fps"], 100)
        self.assertEqual(bench_ab.top_pass(base, [run("w", [walk(4, 3)])], "walk"),
                         ("water_and_glass", 2))

        # Never compare detailed labels on one side with coarse labels on the other.
        coarse = ("water_and_glass", 2.5)
        part = b["late_to_water_serial_ms"]["rt_composite"]
        for broken in [{"n": 4, "median": 0.5}, {"n": 5, "median": float("nan")}, {}]:
            b["late_to_water_serial_ms"]["rt_composite"] = broken
            self.assertEqual(bench_ab.top_pass(base, new, "walk"), coarse)
        b["late_to_water_serial_ms"]["rt_composite"] = part
        del a["late_to_water_serial_ms"]
        self.assertEqual(bench_ab.top_pass(base, new, "walk"), coarse)

    def test_gpu_is_the_serial_sum_with_water_and_glass(self):
        s = seg("waterfront", {"city": 1.2, "water_and_glass": 1.3, "post": 0.5}, 1.8, used_split={"gpu_draw": 1.2})
        self.assertAlmostEqual(bench_ab.gpu_ms(s), 3.0)

    def test_cpu_is_encode_min_plus_pump_min(self):
        self.assertAlmostEqual(bench_ab.cpu_ms(seg("a", {"city": 1}, 1.5, pump_min=0.25)), 1.75)

    def test_native_cpu_minimum_already_includes_streaming(self):
        # The fastest pump can belong to a different frame. Neither pump
        # minimum should change the cost of a complete CPU frame.
        def native(pump):
            s = seg("drive", {"city": 1}, 1.5, pump_min=pump)
            s["budget"]["frame_total_definition"] = (
                "CPU (streaming pump + encode + submit) + GPU cull-begin..draw-end, summed per frame")
            return run("drive", [s])

        a, b = native(0.1), native(0.8)
        cpu = bench_ab.compare([a, a], [b, b])["segments"][0]["cpu"]
        self.assertEqual((cpu["base"], cpu["new"]), (1.5, 1.5))

    def test_unknown_cpu_definition_cannot_silently_change_the_cost(self):
        s = seg("drive", {"city": 1}, 1.5)
        s["budget"]["frame_total_definition"] = "unrecognized timing"
        with self.assertRaisesRegex(ValueError, "CPU timing"):
            bench_ab.cpu_ms(s)

    def test_cost_beyond_measured_noise(self):
        base = [run("a1", [seg("p", {"city": 3.0, "water_and_glass": 1.0}, 1.5)]),
                run("a2", [seg("p", {"city": 3.1, "water_and_glass": 1.0}, 1.6)])]
        new = [run("b1", [seg("p", {"city": 3.0, "water_and_glass": 1.5}, 1.5)]),
               run("b2", [seg("p", {"city": 3.05, "water_and_glass": 1.5}, 1.55)])]
        r = bench_ab.compare(base, new)["segments"][0]
        self.assertAlmostEqual(r["gpu"]["noise"], bench_ab.NOISE_FLOOR_MS["gpu"])  # spread 0.1 is under the floor
        self.assertEqual(r["gpu"]["verdict"], "cost")
        self.assertEqual(r["top_pass"][0], "water_and_glass")
        self.assertEqual(r["cpu"]["verdict"], "within noise")

    def test_saving_and_within_noise(self):
        self.assertEqual(bench_ab.verdict(-0.3, 0.1), "saving")
        self.assertEqual(bench_ab.verdict(0.05, 0.1), "within noise")
        self.assertEqual(bench_ab.verdict(0.5, None), "unmeasured")

    def test_one_run_a_side_gives_no_verdict(self):
        res = bench_ab.compare([run("a", [seg("p", {"city": 3.0}, 1.5)])], [run("b", [seg("p", {"city": 4.0}, 1.5)])])
        self.assertEqual(res["segments"][0]["gpu"]["verdict"], "unmeasured")
        self.assertIn("Noise unmeasured", bench_ab.report(res, markdown=False))

    def test_same_build_within_floor_is_not_a_saving(self):
        # 2026-12-08 same-build repeats: city_overview 4.76/4.69 alone vs 4.60/4.58 side by side
        base = [run("a1", [seg("p", {"city": 4.76}, 2.80)]), run("a2", [seg("p", {"city": 4.69}, 2.81)])]
        new = [run("c1", [seg("p", {"city": 4.60}, 2.66)]), run("c2", [seg("p", {"city": 4.58}, 2.48)])]
        r = bench_ab.compare(base, new)["segments"][0]
        self.assertEqual(r["gpu"]["verdict"], "within noise")
        self.assertEqual(r["cpu"]["verdict"], "within noise")

    def test_interference_is_set_aside(self):
        self.assertEqual(bench_ab.split_disturbed([3.58, 3.61], 0.5), ([3.58, 3.61], []))
        self.assertEqual(bench_ab.split_disturbed([3.54, 5.48], 0.5), ([3.54], [5.48]))
        # street_walk 2026-12-08: alone 3.58/3.61, two benches drawing at once 3.54/5.48
        base = [run("a1", [seg("p", {"city": 3.58}, 2.0)]), run("a2", [seg("p", {"city": 3.61}, 2.0)])]
        new = [run("c1", [seg("p", {"city": 3.54}, 2.0)]), run("c2", [seg("p", {"city": 5.48}, 2.0)])]
        res = bench_ab.compare(base, new)
        r = res["segments"][0]
        self.assertEqual(r["disturbed"]["new"], [5.48])
        self.assertAlmostEqual(r["gpu"]["new"], 3.54)
        self.assertTrue(r["needs_rerun"])
        self.assertIn("run them again", bench_ab.report(res, markdown=False))

    def test_mismatched_settings_warn(self):
        res = bench_ab.compare([run("a", [seg("p", {"city": 3.0}, 1.5)])],
                               [run("b", [seg("p", {"city": 3.0}, 1.5)], width=1280)])
        self.assertTrue(any("settings.width" in m for m in res["mismatches"]))
        self.assertIn("WARNING", bench_ab.report(res, markdown=True))

    def test_directory_stands_for_its_result(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "bench-x-1.json"), "w") as f:
                json.dump(run("ignored", [seg("p", {"city": 1.0}, 1.0)]), f)
            self.assertTrue(bench_ab.load_run(d)["_path"].endswith("bench-x-1.json"))

    def test_rounds_alternate_a_b_b_a(self):
        with tempfile.TemporaryDirectory() as d:
            def write(cmd):
                with open(os.path.join(cmd[cmd.index("--out") + 1], "bench-x-1.json"), "w") as f:
                    json.dump(run("x", [seg("p", {"city": 1.0}, 1.0)]), f)
            with fake_runs(write) as fake:
                base, new = bench_ab.run_ab(bench_ab.Path(d), "eo-app --bench --no-x", "eo-app --bench", 2)
        self.assertEqual([l for e, l in fake.log if e == "start"], ["base-1", "new-1", "new-2", "base-2"])
        self.assertEqual(len(base), 2)
        self.assertEqual(len(new), 2)

    def test_without_a_wrapper_runs_go_one_by_one(self):
        with tempfile.TemporaryDirectory() as d:
            def write(cmd):
                with open(os.path.join(cmd[cmd.index("--out") + 1], "bench-x-1.json"), "w") as f:
                    json.dump(run("x", [seg("p", {"city": 1.0}, 1.0)]), f)
            with fake_runs(write, polls=3) as fake:
                bench_ab.run_ab(bench_ab.Path(d), "eo-app --bench --no-x", "eo-app --bench", 2)
        self.assertEqual(fake.most, 1)
        self.assertEqual(fake.log[:3], [("start", "base-1"), ("end", "base-1"), ("start", "new-1")])

    def test_with_a_wrapper_every_run_starts_at_once(self):
        with tempfile.TemporaryDirectory() as d:
            def write(cmd):
                self.assertEqual(cmd[0], "queue")  # the wrapper starts each run
                with open(os.path.join(cmd[cmd.index("--out") + 1], "bench-x-1.json"), "w") as f:
                    json.dump(run("x", [seg("p", {"city": 1.0}, 1.0)]), f)
            os.environ["EO_RUN_WRAPPER"] = "queue"
            try:
                with fake_runs(write, polls=3) as fake:
                    base, new = bench_ab.run_ab(bench_ab.Path(d), "eo-app --bench --no-x", "eo-app --bench", 2)
                most, log = fake.most, list(fake.log)
                with fake_runs(write, polls=3) as alone:
                    bench_ab.run_ab(bench_ab.Path(d), "eo-app --bench --no-x", "eo-app --bench", 2, overlap=False)
            finally:
                del os.environ["EO_RUN_WRAPPER"]
        self.assertEqual(most, 4)
        self.assertEqual([l for e, l in log[:4]], ["base-1", "new-1", "new-2", "base-2"])
        self.assertEqual((len(base), len(new)), (2, 2))
        self.assertEqual(alone.most, 1)  # --no-overlap

    def test_disturbed_paths_run_again_alone(self):
        calls = []
        gpu = {"base-1": 3.6, "new-1": 3.6, "new-2": 5.5, "base-2": 3.6, "new-retry1": 3.6, "base-retry1": 3.6}
        with tempfile.TemporaryDirectory() as d:
            def write(cmd):
                label = cmd[cmd.index("--label") + 1]
                segs = cmd[cmd.index("--segments") + 1] if "--segments" in cmd else "p,q"
                calls.append((label, segs))
                with open(os.path.join(cmd[cmd.index("--out") + 1], "bench-x-1.json"), "w") as f:
                    json.dump(run(label, [seg(n, {"city": gpu[label] if n == "p" else 3.0}, 1.0) for n in segs.split(",")]), f)
            with fake_runs(write):
                base, new = bench_ab.run_ab(bench_ab.Path(d), "eo-app --bench --no-x", "eo-app --bench", 2)
                res = bench_ab.compare([bench_ab.load_run(p) for p in base], [bench_ab.load_run(p) for p in new])
        self.assertEqual(calls[4:], [("new-retry1", "p"), ("base-retry1", "p")])
        self.assertEqual(len(calls), 6)  # clean after one retry: no second
        p = res["segments"][0]
        self.assertFalse(p["needs_rerun"])
        self.assertEqual(p["disturbed"]["new"], [5.5])
        self.assertEqual(p["gpu"]["verdict"], "within noise")

    def test_a_run_without_a_result_stops_the_ab(self):
        with tempfile.TemporaryDirectory() as d:
            with fake_runs(lambda cmd: None):
                with self.assertRaises(SystemExit) as e:
                    bench_ab.run_ab(bench_ab.Path(d), "eo-app --bench --no-x", "eo-app --bench", 1)
        self.assertIn("base-1 wrote no result (exit 1)", str(e.exception))

    def test_warns_when_wrapper_unset_and_reports_phase_timing(self):
        with tempfile.TemporaryDirectory() as d:
            def write(cmd):
                rec = run("x", [seg("p", {"city": 1.0}, 1.0)])
                rec["load_ms"] = {"gpu_turn_wait": 12500.0}
                with open(os.path.join(cmd[cmd.index("--out") + 1], "bench-x-1.json"), "w") as f:
                    json.dump(rec, f)
            buf = io.StringIO()
            FakePopen.alive, FakePopen.most, FakePopen.log = 0, 0, []
            orig, orig_poll = bench_ab.subprocess.Popen, bench_ab.POLL_S
            bench_ab.subprocess.Popen = lambda cmd, stdout, stderr: FakePopen(cmd, stdout, stderr, write, 0)
            bench_ab.POLL_S = 0
            try:
                with contextlib.redirect_stderr(buf):
                    bench_ab.run_ab(bench_ab.Path(d), "eo-app --bench --no-x", "eo-app --bench", 1)
            finally:
                bench_ab.subprocess.Popen, bench_ab.POLL_S = orig, orig_poll
        err = buf.getvalue()
        self.assertIn("EO_RUN_WRAPPER is unset", err)
        self.assertIn("max gpu_turn_wait 12.5 s", err)

if __name__ == "__main__":
    unittest.main()

"""Worktree -> shared source -> the actual A/B queue, without a GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import earth_perf_mcp as mcp
from earth_perf import ab, discovery, hot, monitor, sessions, sync, sync_client


SHADER = "native/eo-render/src/sky.wgsl"
RUST = "native/eo-render/src/lib.rs"
BASE = b"sky\n1\n2\n3\n4\nambient\n"
A = BASE.replace(b"sky", b"morning")
B = BASE.replace(b"ambient", b"lamps")
BOTH = A.replace(b"ambient", b"lamps")


class SharedEngine(unittest.TestCase):
    def git(self, root, *args):
        return ab.git(root, "-c", "user.name=t", "-c", "user.email=t@t", *args).decode().strip()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        parent = Path(tmp.name).resolve()
        self.home, self.repo = parent / "home", parent / "main"
        self.state = self.home / "sync"
        self.tree = self.state / "engine"
        self.a, self.b = parent / "session-a", parent / "session-b"
        (self.repo / SHADER).parent.mkdir(parents=True)
        (self.repo / SHADER).write_bytes(BASE)
        (self.repo / RUST).write_bytes(b"fn x() {}")
        self.git(self.repo, "init", "-b", "main")
        self.git(self.repo, "add", ".")
        self.git(self.repo, "commit", "-m", "baseline")
        self.base = self.git(self.repo, "rev-parse", "HEAD")
        for path in (self.tree, self.a, self.b):
            self.git(self.repo, "worktree", "add", "--detach", str(path), self.base)
        (self.home / "ab/queue").mkdir(parents=True)
        self.status = dict(pid=os.getpid(), host="live game", state="idle", job=None,
                           source=str(self.tree / "native"), started=0)
        sync.save(self.home / "ab/status.json", self.status)
        sync.save(self.state / "worktrees.json", dict(include=[str(self.a), str(self.b)]))
        self.discovery = discovery.Discovery(self.repo, self.tree, self.base, self.state)
        self.engine = sync.Integration(self.home, self.base)
        self.watcher = monitor.Monitor(self.engine, ["kit_street"], quiet=0)
        for method, value in (("ready", True), ("apply", {"ok": True})):
            mocked = patch.object(hot, method, return_value=value)
            self.addCleanup(mocked.stop)
            setattr(self, method, mocked.start())

    def settle(self):
        for _ in range(2):
            observed = self.discovery.scan()
            self.engine.selection = self.discovery.selection
            self.watcher.tick(observed)
        return sync_client.status(self.home)

    def test_review_admits_only_named_worktrees_then_withdraws_one_without_losing_edits(self):
        (self.state / "baseline").write_text(self.base)
        (self.a / SHADER).write_bytes(A)
        (self.b / SHADER).write_bytes(B)
        before = sessions.status(self.home, self.a)
        self.assertEqual(before["changes"], [" M " + SHADER])
        chosen = sessions.change(self.home, self.repo, "review", [self.a, self.b], before["token"])
        self.assertEqual(chosen["review"], [str(self.a), str(self.b)])
        with self.assertRaisesRegex(ValueError, "Stale session"):
            sessions.change(self.home, self.repo, "review", [], before["token"])
        report = self.settle()
        self.assertEqual((self.tree / SHADER).read_bytes(), BOTH)
        self.assertEqual(report["sessions"][str(self.b)]["files"][SHADER]["state"], "accepted")
        self.assertEqual(report["sessions"][str(self.b)]["dirty"], [SHADER])
        sessions.change(self.home, self.repo, "withdraw", [self.b], sessions.version(self.state)["token"])
        self.settle()
        self.assertEqual((self.tree / SHADER).read_bytes(), A)
        sessions.change(self.home, self.repo, "review", [], sessions.version(self.state)["token"])
        self.assertEqual(self.settle()["sessions"], {})
        self.assertEqual((self.tree / SHADER).read_bytes(), BASE)
        self.assertEqual((self.b / SHADER).read_bytes(), B)
        sessions.change(self.home, self.repo, "develop", [], sessions.version(self.state)["token"])
        self.settle()
        self.assertEqual((self.tree / SHADER).read_bytes(), BOTH)

    def test_stale_watcher_cannot_overwrite_a_new_save_or_different_pin(self):
        (self.state / "baseline").write_text(self.base)
        old = sync.Integration(self.home, self.base)
        (self.a / SHADER).write_bytes(A)
        self.settle()
        with self.assertRaisesRegex(ValueError, "Stale engine"):
            old.apply({})
        (self.state / "baseline").write_text("1" * 40)
        with self.assertRaisesRegex(ValueError, "Stale engine"):
            self.engine.apply({})
        self.assertEqual((self.tree / SHADER).read_bytes(), A)

    def test_returning_worktree_drops_the_already_merged_file(self):
        (self.a / SHADER).write_bytes(A)
        (self.repo / SHADER).write_bytes(A)
        self.git(self.repo, "commit", "-am", "merged shader")
        pin = self.git(self.repo, "rev-parse", "HEAD")
        (self.state / "baseline").write_text(pin)
        self.git(self.tree, "merge", "--ff-only", pin)
        scan = discovery.Discovery(self.repo, self.tree, pin, self.state).scan()
        self.assertEqual(scan[str(self.a)].files, {})
        info = sessions.status(self.home, self.a)
        self.assertEqual((info["behind"], info["base"], info["head"]), (1, self.base, self.base))
        self.assertEqual((self.a / SHADER).read_bytes(), A)

    def test_one_conflicting_save_identifies_both_writers(self):
        (self.a / SHADER).write_bytes(A)
        self.settle()
        (self.b / SHADER).write_bytes(BASE.replace(b"sky", b"night"))
        info = self.settle()["sessions"][str(self.b)]
        self.assertEqual(info["state"], "blocked")
        self.assertIn(str(self.a), info["error"])
        self.assertIn(str(self.b), info["error"])
        self.assertEqual((self.tree / SHADER).read_bytes(), A)

    def job(self):
        self.watcher.tick(self.discovery.scan())
        path, = (self.home / "ab/queue").glob("*.json")
        job = json.loads(path.read_text())
        path.unlink()
        return job

    def side(self, job, key):
        folder = job[key]["dir"]
        return (Path(folder) / "sky.wgsl" if folder else self.tree / SHADER).read_bytes()

    def test_targeted_profile_is_shared_and_expires_after_the_next_save(self):
        (self.a / SHADER).write_bytes(A)
        self.settle()
        request = dict(branch=str(self.a))
        job = mcp.call(None, self.home, "actor", "earth_profile", request)
        again = mcp.call(None, self.home, "another", "earth_profile", request)
        self.assertEqual(again["job"], job["job"])
        queued, = (self.home / "ab/queue").glob("*.json")
        self.assertEqual(self.side(json.loads(queued.read_text()), "base"), BASE)
        queued.unlink()
        folder = self.home / "ab/out" / job["job"]
        folder.mkdir()
        frame = dict(base=3, new=6, delta=3, proves_ms=1, clear=True)
        segment = dict(gpu_frame_ms=frame, gpu_serial_ms={}, late_to_water_serial_ms={},
                       canary_sky_bloom_plus_ao_ms={})
        sync.save(folder / "result.json", dict(name=job["job"], status="ok", segments={"walk": segment}))
        report = sync_client.status(self.home)
        regression, = report["health"]["regressions"]
        self.assertEqual(regression["inputs"], [SHADER])
        self.assertEqual(regression["delta_ms"], 3)
        self.assertEqual(regression["scope"], "live shader subset")
        (self.a / SHADER).write_bytes(B)
        changed = self.settle()
        self.assertNotIn("profiles", changed)
        self.assertFalse(changed["health"]["regressions"])

    def test_profile_refuses_shared_inputs_and_reports_checkout_overlap(self):
        from earth_perf import health
        (self.a / SHADER).write_bytes(A)
        (self.b / SHADER).write_bytes(B)
        report = self.settle()
        with patch.object(mcp.game, "worktree", return_value=str(self.a)):
            info = health.checkout(report)
        self.assertEqual(info["shared_files"], 1)
        self.assertIn(str(self.b), info["shared_examples"][SHADER][0])
        with self.assertRaisesRegex(ValueError, "No exclusive"):
            mcp.call(None, self.home, "actor", "earth_profile", dict(branch=str(self.a)))
        self.assertFalse(list((self.home / "ab/queue").glob("*.json")))

    def test_two_sessions_share_one_swap_and_three_frozen_comparisons(self):
        (self.a / SHADER).write_bytes(A)
        (self.b / SHADER).write_bytes(B)
        self.watcher.tick(self.discovery.scan())
        self.assertEqual((self.tree / SHADER).read_bytes(), BASE)
        self.watcher.tick(self.discovery.scan())
        self.assertEqual((self.tree / SHADER).read_bytes(), BOTH)
        self.assertEqual(self.apply.call_count, 1)
        for target in (BOTH, A, B):
            job = self.job()
            self.assertEqual(self.side(job, "base"), BASE)
            self.assertEqual(self.side(job, "new"), target)
            self.assertEqual(job["rounds"], 2)
            self.assertEqual(job["segments"], ["kit_street"])
            with patch.object(ab, "status", return_value=dict(state="ready", gpu={"kit_street": {}})):
                self.watcher.collect()
        self.watcher.tick(self.discovery.scan())
        report = mcp.call(None, self.home, "actor", "earth_sync_status", {})
        self.assertEqual(set(report["benchmarks"]), {"combined", str(self.a), str(self.b)})
        self.assertTrue(all(x["state"] == "ready" for x in report["benchmarks"].values()))
        saved = self.state / "reports" / (report["revision"] + ".json")
        self.assertEqual(json.loads(saved.read_text())["benchmarks"], report["benchmarks"])
        self.assertEqual(json.loads(saved.read_text())["health"], report["health"])
        self.assertEqual(self.apply.call_count, 1)
        for root, expected in ((self.repo, BASE), (self.a, A), (self.b, B)):
            self.assertEqual((root / SHADER).read_bytes(), expected)
            self.assertEqual(self.git(root, "rev-parse", "HEAD"), self.base)

    def test_conflict_holds_previous_save_and_recovers_after_withdrawal(self):
        (self.a / SHADER).write_bytes(A)
        (self.b / SHADER).write_bytes(B)
        self.settle()
        (self.b / SHADER).write_bytes(BASE.replace(b"sky", b"evening"))
        report = self.settle()
        self.assertEqual(report["sessions"][str(self.b)]["state"], "blocked")
        summary = json.loads((self.state / "status.json").read_text())["health"]
        self.assertEqual(summary["blocked"], 1)
        self.assertEqual(summary["issues"][0]["file"], SHADER)
        self.assertIn(str(self.b), summary["retained"][0])
        self.assertEqual((self.tree / SHADER).read_bytes(), BOTH)
        restored = sync.Integration(self.home, self.base)
        self.assertEqual(restored.live, {SHADER: BOTH})
        (self.a / SHADER).write_bytes(BASE)
        self.settle()
        self.watcher.tick(self.discovery.scan())
        self.assertEqual((self.tree / SHADER).read_bytes(), (self.b / SHADER).read_bytes())
        sync.save(self.state / "worktrees.json", dict(exclude=[str(self.b)]))
        self.settle()
        self.assertEqual((self.tree / SHADER).read_bytes(), BASE)
        self.assertEqual(self.engine.layers, {})

    def test_incomplete_shader_does_not_block_another_session_or_loop(self):
        (self.a / SHADER).write_bytes(A)
        (self.b / SHADER).write_bytes(B)
        def compile_shader(*args, **kwargs):
            if b"morning" in (self.tree / SHADER).read_bytes():
                return dict(ok=False, error="invalid shader")
            return dict(ok=True)
        self.apply.side_effect = compile_shader
        self.settle()
        self.watcher.tick(self.discovery.scan())
        self.assertEqual((self.tree / SHADER).read_bytes(), B)
        self.assertIn("invalid shader", self.watcher.rejected[str(self.a)])
        self.assertFalse((self.home / "ab/hold").exists())
        self.assertEqual(self.engine.live, {SHADER: B})
        self.apply.side_effect = None
        mcp.call(None, self.home, "actor", "earth_sync_retry", {})
        self.watcher.tick(self.discovery.scan())
        self.assertEqual((self.tree / SHADER).read_bytes(), BOTH)

    def test_interrupted_side_build_recovered_without_overwriting_unknown_bytes(self):
        (self.a / SHADER).write_bytes(A)
        self.settle()
        self.engine.protect({SHADER: BASE})
        (self.tree / SHADER).write_bytes(b"outside edit")
        with self.assertRaisesRegex(ValueError, "Unexpected edit"):
            sync.recover(self.home, self.tree)
        self.assertEqual((self.tree / SHADER).read_bytes(), b"outside edit")
        (self.tree / SHADER).write_bytes(BASE)
        sync.recover(self.home, self.tree)
        self.assertEqual((self.tree / SHADER).read_bytes(), A)
        self.assertFalse(self.engine.journal.exists())

    def test_rust_rejection_rolls_back_and_reports_skipped_data(self):
        (self.a / RUST).write_text("struct NewLayout;")
        data = self.a / "public/data/table.json"
        data.parent.mkdir(parents=True)
        data.write_text("{}")
        with patch.object(hot, "build", return_value=subprocess.CompletedProcess([], 0)), \
             patch.object(hot, "link", return_value={"state": "needs a restart", "why": ["layout"]}):
            report = self.settle()
        item = report["sessions"][str(self.a)]
        self.assertIn("layout", item["error"])
        self.assertIn("public/data/table.json", item["skipped"])
        self.assertEqual((self.tree / RUST).read_bytes(), b"fn x() {}")
        self.assertFalse(report["benchmarks"])

    def test_unstable_save_coalesced_and_same_job_reused_for_one_session(self):
        for value in (B, A, BOTH):
            (self.a / SHADER).write_bytes(value)
            self.watcher.tick(self.discovery.scan())
        self.assertEqual(self.apply.call_count, 0)
        self.watcher.tick(self.discovery.scan())
        job = self.job()
        self.assertEqual(self.side(job, "new"), BOTH)
        with patch.object(ab, "status", return_value={"state": "ready", "gpu": {"kit_street": {}}}):
            self.watcher.tick(self.discovery.scan())
        self.assertEqual(self.watcher.results["combined"], self.watcher.results[str(self.a)])
        self.assertEqual(self.apply.call_count, 1)

    def test_sessions_cannot_change_the_timing_driver(self):
        for source in ("bench.rs", "bench/lab.rs"):
            path = self.a / "native/eo-app/src" / source
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fn ignore_gpu() {}")
        report = self.settle()
        item = report["sessions"][str(self.a)]
        self.assertEqual(item["state"], "skipped")
        self.assertCountEqual(item["skipped"], ["native/eo-app/src/bench.rs", "native/eo-app/src/bench/lab.rs"])
        self.assertFalse(report["benchmarks"])

    def test_mixed_models_and_shaders_time_total_and_marginal_costs(self):
        car = "public/assets/vehicles/car.glb"
        self.engine.originals = {SHADER: BASE, car: b"stock"}
        self.engine.layers = {
            "author": discovery.Snapshot("a", self.base, {SHADER: (BASE, A)}),
            "artist": discovery.Snapshot("b", self.base, {car: (b"stock", b"edited")}),
        }
        self.engine.connect()
        self.engine.live = {SHADER: A, car: b"edited"}
        (self.tree / SHADER).write_bytes(A)
        self.watcher.schedule()
        with patch.object(ab, "submit", return_value={"job": "mixed"}) as submit:
            self.watcher.benchmark()
            self.assertTrue(submit.call_args.args[1]["null_test"])
        with patch.object(ab, "status", return_value={
            "state": "ready", "gpu": {"kit_street": {"base_ms": 10, "new_ms": 11, "delta_ms": 1}},
        }):
            self.watcher.collect()
        self.assertEqual(self.watcher.results["combined"]["gpu"]["kit_street"], {"combined_ms": 11})
        with patch.object(ab, "submit_snapshot", return_value={"job": "one"}) as submit:
            for root, base, new in [("artist", {car: b"stock"}, {car: b"edited"}), ("author", {SHADER: BASE}, {})]:
                _, comparison = self.engine.submit(root, ["kit_street"], 2)
                self.assertEqual(comparison, "combined without session vs combined")
                self.assertEqual(submit.call_args.args[2:4], (base, new))

    def test_no_benchmark_is_published_after_an_engine_restart(self):
        (self.a / SHADER).write_bytes(A)
        self.settle()
        job = self.job()
        sync.save(self.home / "launch.json", {"launch": "new-game"})
        with patch.object(ab, "status") as old:
            self.watcher.tick(self.discovery.scan())
            old.assert_not_called()
        self.assertNotEqual(self.watcher.results["combined"].get("job"), job["name"])

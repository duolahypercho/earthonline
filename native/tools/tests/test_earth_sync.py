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
from earth_perf import ab, discovery, hot, monitor, sync, sync_client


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
            self.watcher.tick(self.discovery.scan())
        return sync_client.status(self.home)

    def job(self):
        self.watcher.tick(self.discovery.scan())
        path, = (self.home / "ab/queue").glob("*.json")
        job = json.loads(path.read_text())
        path.unlink()
        return job

    def side(self, job, key):
        folder = job[key]["dir"]
        return (Path(folder) / "sky.wgsl" if folder else self.tree / SHADER).read_bytes()

    def test_startup_recovery_replaces_only_the_selected_input(self):
        (self.a / SHADER).write_bytes(A)
        (self.b / SHADER).write_bytes(B)
        self.settle()
        self.assertEqual((self.tree / SHADER).read_bytes(), BOTH)
        before = self.engine.accepted.read_bytes()
        proposed = A.replace(b"morning", b"afternoon")
        combined = BOTH.replace(b"morning", b"afternoon")
        (self.a / SHADER).write_bytes(proposed)
        (self.a / RUST).write_bytes(b"not part of recovery")

        def broken():
            self.assertEqual((self.tree / SHADER).read_bytes(), combined)
            self.assertTrue(self.engine.journal.exists())
            raise subprocess.CalledProcessError(1, "build")

        with self.assertRaises(subprocess.CalledProcessError):
            self.engine.build_with_recovery(self.repo, self.a / SHADER, broken)
        self.assertFalse(self.engine.journal.exists())
        self.assertEqual((self.tree / SHADER).read_bytes(), BOTH)
        self.assertEqual(self.engine.accepted.read_bytes(), before)
        self.engine.build_with_recovery(self.repo, self.a / SHADER, lambda: None)
        state = sync.Integration(self.home, self.base)
        self.assertEqual(state.live[SHADER], combined)
        self.assertEqual((self.tree / SHADER).read_bytes(), combined)
        self.assertEqual((self.tree / RUST).read_bytes(), b"fn x() {}")
        self.assertEqual((self.a / SHADER).read_bytes(), proposed)
        self.assertEqual((self.b / SHADER).read_bytes(), B)
        self.assertFalse(state.journal.exists())

    def test_startup_recovery_refuses_foreign_sources_and_conflicts(self):
        (self.a / SHADER).write_bytes(A)
        (self.b / SHADER).write_bytes(B)
        self.settle()
        (self.a / SHADER).write_bytes(A.replace(b"ambient", b"bounce"))
        for source in (self.a / RUST, self.tree / SHADER, self.a / SHADER):
            with self.assertRaises(ValueError):
                self.engine.build_with_recovery(self.repo, source, self.fail)
        self.assertEqual((self.tree / SHADER).read_bytes(), BOTH)
        self.assertFalse(self.engine.journal.exists())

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

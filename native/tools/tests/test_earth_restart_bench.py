"""Benchmark coverage when the pinned executable cannot run in the loaded world."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import ab, discovery, hot, monitor, sync  # noqa: E402


WORLD = "native/eo-app/src/world.rs"
DRAW = "native/eo-render/src/draw.rs"
SKY = "native/eo-render/src/sky.wgsl"


class RestartBench(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        for sub in ("sync/engine", "ab/queue", "hot/base"):
            (self.home / sub).mkdir(parents=True)
        tree = self.home / "sync/engine"
        ab.git(tree, "init", "-qb", "main")
        ab.git(tree, "-c", "user.name=test", "-c", "user.email=test@test", "-c", "commit.gpgsign=false",
               "commit", "--allow-empty", "-qm", "base")
        self.pin = ab.git(tree, "rev-parse", "HEAD").decode().strip()
        (self.home / "sync/baseline").write_text(self.pin)
        self.engine = sync.Integration(self.home, self.pin)
        self.engine.connect = lambda: False
        self.engine.restart_reason = "struct World changed"
        sync.save(self.home / "ab/status.json", dict(host="live game", pid=os.getpid(),
                                                    source=str(self.engine.tree / "native")))
        sync.save(self.home / "hot/room.json", dict(pid=os.getpid()))
        sync.save(self.home / "hot/base/objects.json", {})
        self.watcher = monitor.Monitor(self.engine, ["kit_street"], quiet=0)
        self.add("a", WORLD)

    def add(self, session, path):
        old, new = b"original", session.encode()
        file = self.engine.tree / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(new)
        self.engine.originals[path] = old
        self.engine.layers[session] = discovery.Snapshot(session, self.pin, {path: (old, new)})
        self.engine.live[path] = new
        self.watcher.schedule()

    def job(self):
        self.watcher.benchmark()
        path, = (self.home / "ab/queue").glob("*.json")
        job = json.loads(path.read_text())
        path.unlink()
        return job

    def finish(self):
        report = dict(state="ready", warnings=["vehicle traffic frozen"],
                      gpu={"kit_street": dict(base_ms=3, new_ms=4, delta_ms=1)},
                      cpu_main_thread={"kit_street": dict(base_ms=5, new_ms=6, delta_ms=1)})
        with patch.object(ab, "status", return_value=report):
            self.watcher.collect()

    def test_pre_module_pin_still_replays_the_preceding_gameplay_generation(self):
        path = "native/eo-app/src/play/resident/gameplay.rs"
        self.engine.previous_module = {path: b"prior"}
        with patch.object(self.engine, "_queue_sides", return_value={"job": "cpu"}) as queue:
            job, comparison = self.engine.submit(None, ["kit_street"], 2)
        queue.assert_called_once_with(None, {path: b"prior"}, {}, ["kit_street"], 2)
        self.assertTrue(comparison.startswith("combined timing only"))
        self.assertIn("preceding gameplay generation", job["coverage_warning"])

    def test_added_shader_cannot_prevent_isolating_another_session(self):
        self.engine.restart_reason = ""
        added = "native/eo-render/src/added.wgsl"
        self.add("shader", added)
        self.engine.originals[added] = None
        self.engine.layers["shader"].files[added] = (None, b"shader")
        self.add("sky", SKY)
        _, mode = self.engine.submit("sky", ["kit_street"], 2)
        self.assertEqual(mode, "combined without session vs combined")
        queued, = (self.home / "ab/queue").glob("*.json")
        job = json.loads(queued.read_text())
        self.assertEqual(Path(job["base"]["dir"], "sky.wgsl").read_bytes(), b"original")
        self.assertFalse(Path(job["base"]["dir"], "added.wgsl").exists())
        self.assertEqual((self.engine.tree / added).read_bytes(), b"shader")
        with self.assertRaisesRegex(ValueError, "Cannot reverse added shader"):
            self.engine.submit("shader", ["kit_street"], 2)

    def test_added_shader_can_measure_only_its_own_new_toggle(self):
        from earth_perf import profile
        path = "native/eo-render/src/added.wgsl"
        self.add("b", path)
        self.engine.originals[path] = None
        code = b'let on = crate::lab::toggle_bool("extra_pass", on);'
        self.engine.layers["b"].files.update({path: (None, b"b"), DRAW: (None, code)})
        self.engine.live[DRAW] = code
        self.engine.originals[DRAW] = None
        (self.engine.tree / DRAW).write_bytes(code)
        result, mode = self.engine.submit("b", ["kit_street"], 2)
        self.assertEqual(mode, profile.TOGGLE)
        self.assertEqual(result["inputs"], ["extra_pass"])
        queued, = (self.home / "ab/queue").glob("*.json")
        job = json.loads(queued.read_text())
        self.assertEqual(job["base"]["toggles"], {"extra_pass": "false"})
        self.assertEqual(job["new"]["toggles"], {})
        self.assertFalse(job["captures"])

    def test_layout_owner_only_reverts_its_existing_shaders(self):
        from earth_perf import profile
        self.add("other", "native/eo-render/src/other.wgsl")
        self.engine.layers["a"].files[SKY] = (b"original", b"sky")
        self.engine.originals[SKY] = b"original"
        self.engine.live[SKY] = b"sky"
        (self.engine.tree / SKY).write_bytes(b"sky")
        result, mode = self.engine.submit("a", ["kit_street"], 2)
        self.assertEqual(mode, profile.SHADERS)
        self.assertEqual(result["inputs"], [SKY])
        self.assertEqual((self.engine.tree / WORLD).read_bytes(), b"a")
        self.assertEqual((self.engine.tree / SKY).read_bytes(), b"sky")

    def test_known_layout_runs_only_once_for_one_session_with_no_fake_delta(self):
        self.engine.checkpoint(self.engine.layers)
        with patch.object(discovery, "originals", return_value=self.engine.originals):
            self.engine = sync.Integration(self.home, self.pin)
        self.engine.connect = lambda: False
        self.watcher = monitor.Monitor(self.engine, ["kit_street"], quiet=0)
        self.watcher.schedule()
        with patch.object(hot, "build") as build:
            job = self.job()
            self.assertEqual(job["base"], job["new"])
            self.finish()
            self.watcher.benchmark()
        build.assert_not_called()
        total, session = (self.watcher.results[key] for key in ("combined", "a"))
        self.assertEqual(total["job"], session["job"])
        self.assertEqual(total["gpu"]["kit_street"], {"combined_ms": 4})
        self.assertEqual(total["cpu_main_thread"]["kit_street"], {"combined_ms": 6})
        self.assertEqual(session["gpu"]["kit_street"], {"session_ms": 4})
        self.assertEqual(session["cpu_main_thread"]["kit_street"], {"session_ms": 6})
        self.assertIn("session timing only", session["comparison"])
        self.assertIn("struct World changed", session["warnings"][0])
        self.assertIn("vehicle traffic frozen", session["warnings"])

    def test_unknown_layout_refusal_is_discovered_once_then_only_sky_is_reversed(self):
        self.engine.restart_reason = ""
        self.add("b", SKY)
        with patch.object(hot, "build", return_value=subprocess.CompletedProcess(["cargo"], 0)) as build, \
                patch.object(hot, "link", return_value=dict(state="needs a restart", why=["layout mismatch"])):
            job = self.job()
            self.assertEqual(job["base"], job["new"])
            self.assertEqual((self.engine.tree / WORLD).read_bytes(), b"a")
            self.assertFalse(self.engine.journal.exists())
            self.finish()
            self.watcher.benchmark()
            self.assertEqual(self.watcher.results["a"]["state"], "not measured")
            self.assertIn("layout mismatch", self.watcher.results["a"]["error"])
            sky = self.job()
            self.assertEqual(Path(sky["base"]["dir"], "sky.wgsl").read_bytes(), b"original")
            self.assertIsNone(sky["new"]["dir"])
            self.finish()
        build.assert_called_once()
        sample = self.watcher.results["b"]
        self.assertEqual(sample["comparison"], "combined without session vs combined")
        self.assertIn("interactions", sample["warnings"][0])
        self.assertEqual(sample["gpu"]["kit_street"]["delta_ms"], 1)
        owner = self.watcher.results["a"]
        self.assertEqual(owner["state"], "ready")
        self.assertEqual(owner["job"], sample["job"])
        self.assertEqual(owner["gpu"]["kit_street"], {"session_ms": 3})
        self.assertEqual(owner["cpu_main_thread"]["kit_street"], {"session_ms": 5})
        self.assertIn("vehicle traffic frozen", owner["warnings"])

    def test_layout_owner_can_be_scheduled_last(self):
        self.add("0", SKY)
        self.job()
        self.finish()
        sky = self.job()
        self.finish()
        self.watcher.benchmark()
        owner = self.watcher.results["a"]
        self.assertEqual(owner["job"], self.watcher.results["0"]["job"])
        self.assertEqual(owner["gpu"]["kit_street"], {"session_ms": 3})
        self.assertTrue(sky["base"]["dir"])

    def test_layout_owner_is_measured_with_both_other_shaders_removed(self):
        self.add("b", SKY)
        self.add("c", "native/eo-render/src/other.wgsl")
        self.job()
        self.finish()
        owner = self.job()
        for shader in ("sky.wgsl", "other.wgsl"):
            self.assertEqual(Path(owner["base"]["dir"], shader).read_bytes(), b"original")
        self.assertIsNone(owner["new"]["dir"])
        self.finish()
        self.assertEqual(self.watcher.results["a"]["gpu"]["kit_street"], {"session_ms": 3})

    def test_compatible_rust_session_keeps_the_loaded_layout_on_both_sides(self):
        self.add("b", DRAW)
        with patch.object(ab, "submit_snapshot", return_value={"job": "draw"}) as submit:
            job, comparison = self.engine.submit("b", ["kit_street"], 2)
        self.assertEqual(submit.call_args.args[2:4], ({DRAW: b"original"}, {}))
        self.assertEqual(comparison, "combined without session vs combined")
        self.assertIn("World", job["coverage_warning"])
        with patch.object(ab, "submit_snapshot", side_effect=ab.RestartRequired("World")):
            with self.assertRaisesRegex(ValueError, "Removing this session requires a restart"):
                self.engine.submit("a", ["kit_street"], 2)

    def test_regular_build_errors_do_not_become_a_successful_timing(self):
        self.engine.restart_reason = ""
        with patch.object(ab, "submit_snapshot", side_effect=ValueError("did not build")):
            self.watcher.benchmark()
        self.assertEqual(self.watcher.results["combined"], dict(state="not measured", error="did not build"))
        self.assertFalse(self.engine.journal.exists())
        self.assertEqual(self.engine.restart_reason, "")
        self.assertFalse(list((self.home / "ab/queue").iterdir()))


if __name__ == "__main__":
    unittest.main()

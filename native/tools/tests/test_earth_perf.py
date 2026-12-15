"""Exercise Earth performance via the real stdio entry point, without running the game."""

import contextlib
import fcntl
import io
import json
import os
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import earth_perf_mcp as mcp  # noqa: E402
from earth_perf import reports, store, telemetry, worker  # noqa: E402

CONFIG = "+   0.013s [PERF:CONFIG] mode=play res=1920x1080 timestamps=true quality=high log_out=/private/hidden\n"
CPU = ("+   1.001s [PERF:CPU] n=110 fps=110.2 wall_ms(min/med/max)=8.00/9.07/22.00 "
       "present_wait(med/max)=1.00/1.50 cpu_work(med/max)=2.00/3.00 off_cpu(med/max)=0.01/1.00 "
       "hitches=1 writes=30KB/s avg_phases=[world=1.20 ui=0.15] marks=[] wall_p95_ms=13.00\n")
GPU = ("+   1.002s [PERF:GPU] n=109 skip=2 gpu_tot(min/med/max)=4.50/5.20/6.40 "
       "serial_sum(min/med)=4.00/4.80 gap_med=0.40 early(min/med)=1.00/1.20 "
       "top_serial=[water_and_glass=1.00 ao=0.30 | lx: fog=0.13]\n")

# A tiny stand-in compiled into neither the game nor the server. It exercises
# cwd, environment, run order, command arguments and the real JSON loader.
FAKE = '''#!/usr/bin/env python3
import sys, os, json
from pathlib import Path
def arg(key):
    return sys.argv[sys.argv.index(key)+1]
dest = Path(arg("--out"))
assert Path.cwd().parent == Path(os.environ["EO_REPO_ROOT"])
assert "EO_PERF_LOG" not in os.environ
assert "--bench" in sys.argv and "--play-look" in sys.argv
ms = 5.0 if "--no-shadows" in sys.argv else 5.4
with (dest.parent / "order").open("a") as log:
    print(arg("--label"), file=log)
report = {
    "settings": {"width": int(arg("--width")), "height": int(arg("--height")), "msaa": 1},
    "adapter": {"name": "test"}, "look": {},
    "segments": [{"name": name, "gpu_serial_ms": {"draw": ms}, "cpu_encode_submit_ms":{"min":1.5},
                  "budget":{"budget_ms":10, "frame_total_ms":{"median":ms+2,"p95":8.0,"max":9.1}}}
                 for name in arg("--segments").split(",")],
    "vram_bytes":{"total_allocated_by_renderer": 12345}}
(dest / "bench-out.json").write_text(json.dumps(report))
'''


class Performance(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.db = store.connect(self.home)
        self.addCleanup(self.db.close)
        self.log = self.home / "play.log"
        self.cli = [sys.executable, "-I", str(TOOLS / "earth_perf_mcp.py"), "--home", str(self.home)]

    def call(self, tool_name, **args):
        return mcp.call(self.db, self.home, "alice", tool_name, args)

    def register(self, name="test"):
        return store.register(self.db, name, {"roots": {"base": "/private/hidden"}, "builds": {"new": "abc"}})

    def test_interval_parsing_cursors_and_rotation(self):
        self.assertEqual(self.call("performance.live")["state"], "unavailable")
        self.log.write_text(CONFIG + CPU + GPU.rstrip())
        first = self.call("performance.live")
        self.assertEqual(first["cpu"]["fps"], 110.2)
        self.assertEqual(first["cpu"]["wall_ms"]["p95"], 13.0)
        self.assertEqual(first["cpu"]["avg_phases_ms"]["ui"], 0.15)
        self.assertIsNone(first["gpu"])
        self.assertEqual(first["fresh_intervals"], ["cpu"])
        self.assertIn("CPU frame pacing only", first["warning"])
        self.assertNotIn("private", str(first))
        with self.log.open("a") as f:
            f.write("\n" + CPU.replace("1.001", "2.001").replace("110.2", "114.2"))
        latest = self.call("performance.live")
        self.assertEqual(latest["gpu"]["top_serial_ms"]["water_and_glass"], 1.0)
        self.assertNotIn("warning", latest)
        self.assertEqual(latest["gpu"]["lighting_ms"]["fog"], 0.13)
        page = self.call("performance.history", after=first["cpu"]["id"], limit=1)
        self.assertEqual(page["samples"][0]["tag"], "gpu")
        self.assertEqual(len(self.call("performance.history", after=page["next"])["samples"]), 1)
        delta = self.call("performance.compare", before=first["cpu"]["id"], after=latest["cpu"]["id"])
        self.assertEqual(delta["delta"]["fps"], 4.0)
        self.log.write_text(CONFIG + CPU)
        fresh = self.call("performance.live")
        self.assertNotEqual(first["session"], fresh["session"])
        self.assertIsNone(fresh["gpu"])
        self.assertTrue(self.call("performance.history", after=page["next"])["gap"])
        with self.assertRaises(ValueError):
            self.call("performance.compare", before=first["cpu"]["id"], after=fresh["cpu"]["id"])

    def test_stale_and_bounded_history(self):
        self.log.write_text("malformed\n" + CPU)
        old = time.time() - 30
        os.utime(self.log, (old, old))
        self.assertEqual(self.call("performance.live")["state"], "stale")
        with self.log.open("a") as f:
            f.write("+   2.000s [PERF:SHADER] build pipeline=test\n")
        self.assertEqual(self.call("performance.live")["state"], "stale")
        with self.log.open("a") as f:
            f.write("+   2.000s [PERF:HITCH] frame=35 wall=41.00ms\n" * (telemetry.HISTORY + 10))
        result = self.call("performance.history", after=1)
        self.assertTrue(result["gap"])
        self.assertEqual(len(result["samples"]), 20)
        self.assertEqual(result["samples"][0]["frame"], 35)
        self.assertEqual(self.db.execute("SELECT count(*) FROM samples").fetchone()[0], telemetry.HISTORY)

    def test_checkpoint_across_launches_uses_one_validated_patch(self):
        initial = {"hour": 12, "panel": "Lighting", "object.one": {"asset": "vehicle/sedan", "position": [0, 1, 2]}}
        with patch.object(mcp.game, "request", return_value={"revision": "a-1", "values": initial}):
            self.call("earth_save", name="noon", revision="a-1")
            with self.assertRaisesRegex(ValueError, "already exists"):
                self.call("earth_save", name="noon", revision="a-1")
        self.assertEqual(self.call("earth_checkpoints")["checkpoints"][0]["name"], "noon")
        state = {"revision": "b-3", "values": {"hour": 14, "panel": None, "light.new": {}}}
        with patch.object(mcp.game, "request", side_effect=[state, {"revision": "b-4"}]) as game:
            result = self.call("earth_restore", name="noon", revision="b-3", request="restore")
            self.assertEqual(result["revision"], "b-4")
            self.assertEqual(game.call_args.args[2], "earth_apply")
            self.assertEqual(game.call_args.args[3]["changes"],
                             {"hour": 12, "object.one": initial["object.one"], "light.new": None})
        with self.assertRaisesRegex(ValueError, "64 changed fields"):
            store.restore_patch(self.db, "noon", {"light." + str(i): {} for i in range(65)})

    def test_game_lease_defers_dispatch_even_before_first_telemetry(self):
        signature = self.register()
        with (self.home / "game.lock").open("a") as lease, socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as wake:
            wake.settimeout(2)
            wake.bind(str(self.home / "dispatch.sock"))
            fcntl.flock(lease, fcntl.LOCK_EX)
            job = self.call("benchmark_submit", name="test", signature=signature)
            self.assertEqual(wake.recv(1), b"+")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(worker.drain(self.db, self.home), 2)
            self.assertEqual(self.call("benchmark_status", job=job["id"])["state"], "queued")

    def test_protocol_returns_native_image_content_and_separates_sessions(self):
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(self.home / "game.sock"))
            server.listen(3)
            server.settimeout(3)
            def handle():
                commands = []
                for index in range(3):
                    with server.accept()[0] as conn, conn.makefile("rb") as stream:
                        commands.append(json.loads(stream.readline()))
                        image = b"\x89PNG\r\n\x1a\n" if index == 2 else b""
                        header = dict(result={"revision": "test-3"}, png_bytes=len(image))
                        conn.sendall(json.dumps(header).encode() + b"\n" + image)
                return commands
            with ThreadPoolExecutor(max_workers=1) as pool:
                work = pool.submit(handle)
                self.call("earth_apply", revision="test-1", request="edit", changes={"hour": 7})
                mcp.call(self.db, self.home, "bob", "earth_play",
                         dict(request="move", revision="test-2", input={"duration_ms": 10}))
                reply = mcp.dispatch(self.db, self.home, "bob", dict(method="tools/call", params={"name": "earth_frame"}))
                commands = work.result(timeout=5)
        self.assertEqual([c.get("actor") for c in commands[:2]], ["alice", "bob"])
        self.assertEqual(commands[1]["changes"]["duration_ms"], 10)
        self.assertEqual(commands[0]["changes"], {"hour": 7})
        content = reply["result"]["content"]
        self.assertEqual(content[1]["mimeType"], "image/png")
        self.assertEqual(json.loads(content[0]["text"])["revision"], "test-3")
        with self.assertRaisesRegex(ValueError, "arguments"):
            self.call("earth_apply", actor="spoof", request="r", changes={"hour": 8}, revision="s")

    def test_thirty_independent_mcp_sessions(self):
        signature = self.register()
        self.log.write_text(CONFIG + CPU + GPU)
        barrier = threading.Barrier(30, timeout=15)

        def client(i):
            requests = [
                ("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": str(i), "version": "0"}}),
                ("notifications/initialized", {}), ("tools/list", {}),
                ("tools/call", {"name": "performance.live"}),
                ("tools/call", {"name": "benchmark.submit", "arguments": {"name": "test", "signature": signature}}),
            ]
            lines = []
            for n, (method, params) in enumerate(requests):
                req = dict(jsonrpc="2.0", method=method, params=params)
                if not method.startswith("notifications/"):
                    req["id"] = n
                lines.append(json.dumps(req))
            barrier.wait()
            proc = subprocess.run(self.cli, input="\n".join(lines) + "\n", text=True, capture_output=True, timeout=20)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            replies = [json.loads(line) for line in proc.stdout.splitlines()]
            self.assertEqual([r["id"] for r in replies], [0, 2, 3, 4])
            self.assertEqual(replies[0]["result"]["protocolVersion"], "2025-06-18")
            self.assertEqual(len(replies[1]["result"]["tools"]), len(mcp.TOOLS))
            self.assertNotIn("private", proc.stdout)
            return [json.loads(r["result"]["content"][0]["text"]) for r in replies[2:]]

        with ThreadPoolExecutor(max_workers=30) as pool:
            outputs = list(pool.map(client, range(30)))
        self.assertEqual(len({live["cpu"]["id"] for live, sub in outputs}), 1)
        self.assertEqual(len({live["session"] for live, sub in outputs}), 1)
        self.assertEqual(len({sub["id"] for live, sub in outputs}), 1)
        self.assertEqual(len({sub["ticket"] for live, sub in outputs}), 30)
        self.assertEqual(len(self.call("performance.history")["samples"]), 3)
        job = outputs[0][1]["id"]
        self.assertEqual(self.call("benchmark.status", job=job)["subscribers"], 30)
        with self.assertRaises(ValueError):
            self.call("benchmark.cancel", job=job, ticket="invalid")
        for i, (_, sub) in enumerate(outputs):
            status = self.call("benchmark.cancel", job=job, ticket=sub["ticket"])
            self.assertEqual(status["state"], "queued" if i < 29 else "cancelled")

    def test_no_remote_paths_or_worker_control(self):
        for name, args in (("benchmark.submit", {"name": "bogus", "signature": "x", "cmd": "bad"}),
                           ("benchmark.drain", {}), ("performance.live", {"path": "/tmp"}),
                           ("performance.history", {"limit": True}), ("performance.history", {"limit": 65})):
            with self.assertRaises(ValueError):
                self.call(name, **args)
        signature = self.register()
        self.assertNotIn("hidden", str(self.call("benchmark.list")))
        with self.assertRaises(ValueError):
            self.call("benchmark.submit", name="test", signature="wrong")
        a = self.call("benchmark.submit", name="test", signature=signature)
        b = self.call("benchmark.submit", name="test", signature=signature)
        self.assertEqual(a["ticket"], b["ticket"])
        self.assertEqual(b["subscribers"], 1)

    def test_active_play_and_exclusive_worker(self):
        ticket = self.call("benchmark.submit", name="test", signature=self.register())
        self.log.write_text(CPU)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(worker.drain(self.db, self.home), 2)
        self.assertEqual(self.call("benchmark.status", job=ticket["id"])["state"], "queued")
        with (self.home / "worker.lock").open("a") as busy:
            worker.fcntl.flock(busy, worker.fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                worker.drain(self.db, self.home)

    def test_corrupt_and_oversize_input_do_not_stop_the_server(self):
        packet = '{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
        data = "malformed\n" + "x" * 65537 + "\n" + packet
        result = subprocess.run(self.cli, text=True, input=data, capture_output=True, timeout=10, check=True)
        replies = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([r["error"]["code"] for r in replies[:2]], [-32700, -32600])
        self.assertEqual(replies[-1]["result"], {})

    def test_replacement_and_worker_recovery(self):
        job = self.call("benchmark.submit", name="test", signature=self.register())["id"]
        other = self.call("benchmark.submit", name="second", signature=store.register(self.db, "second", {"v": 1}))
        self.assertEqual(other["ahead"], 1)
        with self.db:
            self.db.execute("UPDATE jobs SET state='running' WHERE id=?", (job,))
        store.register(self.db, "second", {"v": 2})
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(worker.drain(self.db, self.home), 1)
        self.assertEqual(self.call("benchmark.status", job=job)["progress"], "worker interrupted")
        self.assertEqual(self.call("benchmark.status", job=other["id"])["state"], "failed")

    def test_mismatched_and_noisy_runs(self):
        def fixture(side, i):
            path = self.home / f"{side}-{i}"
            path.mkdir()
            raw = {"settings": {"width": 1920}, "adapter": {"name": "test"}, "look": {},
                   "segments": [{"name": "street_walk", "camera_path": "street", "gpu_serial_ms": {"post": 1.0},
                                 "cpu_encode_submit_ms": {"min": 2},
                                 "budget": {"frame_total_ms": {"median": 4.2, "p95": 5, "max": 6}}}]}
            (path / "bench-sample.json").write_text(json.dumps(raw))
            return reports.load(path)
        runs = {side: [fixture(side, i) for i in (1, 2)] for side in reports.SIDES}
        new = runs["new"][0]
        new["settings"]["width"] = 3840
        with self.assertRaisesRegex(ValueError, "width"):
            reports.compare(runs)
        new["settings"]["width"] = 1920
        seg = new["segments"][0]
        seg["route"]["camera_path"] = "sky"
        with self.assertRaisesRegex(ValueError, "camera"):
            reports.compare(runs)
        seg["route"]["camera_path"] = "street"
        seg["gpu_serial_ms"]["post"] = 5.0
        self.assertEqual(reports.compare(runs)["comparison"], "inconclusive")
        del seg["gpu_serial_ms"]["post"]
        self.assertEqual(reports.compare(runs)["comparison"], "inconclusive")

    def test_worker_discards_a_report_after_gpu_rejection(self):
        root = self.home / "game"
        exe = root / "native/target/release/eo-app"
        exe.parent.mkdir(parents=True)
        exe.write_text(FAKE + '\nassert "--no-car-rt" in sys.argv\nprint("gpu: uncaptured error: Validation Error")\n')
        exe.chmod(0o700)
        with patch.object(worker, "identity", return_value={"executable_sha256": worker.sha256(exe)}), \
                patch.dict(os.environ, {"EO_RUN_WRAPPER": ""}), contextlib.redirect_stderr(io.StringIO()):
            sig = worker.register(self.db, "compact", root, root, "no-shadows", ["street_walk"], [1920, 1080], compact=True)
            job = self.call("benchmark_submit", name="compact", signature=sig)["id"]
            self.assertEqual(worker.drain(self.db, self.home), 1)
            result = self.call("benchmark_results", job=job)
            self.assertEqual(result["state"], "failed")
            self.assertIn("GPU rejected", result["progress"])
            self.assertIsNone(result["result"])

    def test_reject_silent_renderer_fallback_even_during_import(self):
        (self.home / "base-1.log").write_text(
            "gpu: Metal interrupted agent pipeline compilation, retrying with compact agent lighting\n")
        with self.assertRaisesRegex(reports.ComparisonError, "compact agent lighting"):
            reports.import_runs(self.home)

    def test_worker_and_saved_runs(self):
        # Mock only git metadata. The executable, subprocess, environment,
        # JSON reports, comparison and result storage go through the worker.
        root = self.home / "game"
        exe = root / "native/target/release/eo-app"
        exe.parent.mkdir(parents=True)
        exe.write_text(FAKE)
        exe.chmod(0o700)
        with patch.object(worker, "identity", side_effect=lambda r: {"executable_sha256": worker.sha256(exe)}), \
                patch.dict(os.environ, {"EO_RUN_WRAPPER": "", "EO_PERF_LOG": "bad"}):
            signature = worker.register(self.db, "shadows", root, root, "no-shadows", ["street_walk"], [1920, 1080])
            job = self.call("benchmark.submit", name="shadows", signature=signature)["id"]
            self.assertEqual(worker.drain(self.db, self.home), 0)
            data = self.call("benchmark.results", job=job)
            self.assertEqual(data["state"], "done")
            self.assertEqual(data["result"]["segments"][0]["gpu"]["verdict"], "cost")
            self.assertEqual(self.call("performance.memory", job=job)["vram_bytes"]["base-1"]["total_allocated_by_renderer"], 12345)
            cached = self.call("benchmark.submit", name="shadows", signature=signature, reuse_seconds=60)
            self.assertTrue(cached["reused"])
            self.assertEqual(cached["id"], job)
            self.assertNotIn(str(root), str(data))
            path = self.home / "runs" / job
            self.assertEqual((path / "order").read_text().splitlines(), ["base-1", "new-1", "new-2", "base-2"])
            (path / "base-retry1.log").write_text("log")
            self.assertEqual(reports.import_runs(path)["comparison"], "measured")
            (path / "base-retry1").mkdir()
            with self.assertRaises(ValueError):
                reports.import_runs(path)
            next_id = self.call("benchmark.submit", name="shadows", signature=signature)["id"]
            self.assertNotEqual(next_id, job)
            exe.write_text("replacement")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(worker.drain(self.db, self.home), 1)
            failed = self.call("benchmark.status", job=next_id)
            self.assertEqual(failed["state"], "failed")
            self.assertIn("changed since registration", failed["progress"])
            self.assertNotIn(str(root), str(failed))

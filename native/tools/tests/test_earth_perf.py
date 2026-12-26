"""Exercise Earth performance via the real stdio entry point, without running the game."""

import contextlib
import fcntl
import io
import json
import os
import socket
import shutil
import base64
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

    def test_restart_needs_supervised_host_and_flags_new_launch(self):
        with self.assertRaisesRegex(ValueError, "--live-restart"):
            self.call("earth_restart")
        (self.home / "launch.json").write_text(json.dumps(dict(launch="a1", supervised=True, binary="/x/eo-app")))
        self.assertEqual(self.call("earth_restart")["state"], "queued")
        self.assertTrue((self.home / "restart.request").is_file())
        with patch.object(mcp.game, "request", return_value={"revision": "a1-0"}):
            self.assertNotIn("launch_changed", self.call("earth_memory"))
            (self.home / "launch.json").write_text(json.dumps(dict(launch="b2", supervised=True, binary="/x/eo-app")))
            changed = self.call("earth_memory")["launch_changed"]
        self.assertEqual((changed["previous"], changed["current"]), ("a1", "b2"))

    def register(self, name="test"):
        return store.register(self.db, name, {"roots": {"base": "/private/hidden"}, "builds": {"new": "abc"}})

    def test_slow_places_read_like_other_records(self):
        self.log.write_text(CONFIG + CPU + '+   3.000s [PERF:SLOW] {"over_ms": 4.5, "eye": [1.0, 2.0, 3.0]}\n'
                            + "+   4.000s [PERF:SLOW] {cut off\n")
        self.assertEqual(self.call("performance.live")["slow"]["over_ms"], 4.5)
        tags = [s["tag"] for s in self.call("performance.history")["samples"]]
        self.assertEqual(tags.count("slow"), 1)

    def test_gpu_direct_durations_and_serial_shares_are_independent(self):
        self.log.write_text(CONFIG + GPU.replace(
            "top_serial=", "pyr=0.04 late=0.51 water=0.28 ao=0.17 post=0.13 top_serial="))
        latest = self.call("performance.live")["gpu"]
        self.assertEqual(latest["direct_median_ms"], {
            "city": 1.2, "pyramid_late_cull": 0.04, "late_city": 0.51,
            "water_and_glass": 0.28, "ao": 0.17, "post": 0.13,
        })
        self.assertEqual(latest["top_serial_ms"]["water_and_glass"], 1.0)
        self.assertEqual(latest["lighting_ms"]["fog"], 0.13)
        self.assertEqual(latest["total_ms"]["median"], 5.2)
        old = GPU.replace("early(min/med)=1.00/1.20 ", "")
        self.assertNotIn("direct_median_ms", telemetry.parse(old)[2])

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
        with self.assertRaisesRegex(ValueError, "128 changed fields"):
            store.restore_patch(self.db, "noon", {"light." + str(i): {} for i in range(129)})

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

    def test_only_native_game_frames_have_a_larger_payload_limit(self):
        mib = 1024 * 1024
        native = dict(native_frame=True, viewport=[1920, 1080])
        def receive(op, result, n, payload=b"", **args):
            with patch.object(socket, "socket") as factory:
                sock = factory.return_value.__enter__.return_value
                header = json.dumps(dict(result=result, png_bytes=n)).encode() + b"\n"
                sock.makefile.return_value = io.BytesIO(header + payload)
                return self.call(op, **args)

        with self.assertRaisesRegex(ValueError, "arguments"):
            self.call("earth_preview_frame", native_frame=True)
        with self.assertRaisesRegex(ValueError, "Invalid native_frame"):
            self.call("earth_frame", native_frame=1)
        for op, result, size in [
                ("earth_frame", dict(viewport=[1920, 1080]), 4),
                ("earth_frame", dict(native_frame=True, viewport=[960, 540]), 4),
                ("earth_preview_frame", native, 4),
                ("earth_frame", native, 4)]:
            with self.assertRaisesRegex(ValueError, "Unexpected frame payload"):
                receive(op, result, size * mib)
        with self.assertRaisesRegex(ValueError, "Unexpected frame payload"):
            receive("earth_frame", native, 8 * mib, native_frame=True)
        for result, size in [(native, 0), (dict(viewport=[1920, 1080]), 10),
                             (dict(native_frame=True, viewport=[960, 540]), 10)]:
            with self.assertRaisesRegex(ValueError, "1920x1080"):
                receive("earth_frame", result, size, native_frame=True)
        signature = b"\x89PNG\r\n\x1a\n"
        with self.assertRaisesRegex(ValueError, "1920x1080"):
            receive("earth_frame", native, len(signature), signature, native_frame=True)
        header = signature + b"\x00\x00\x00\x0dIHDR" + (1920).to_bytes(4, "big") + (1080).to_bytes(4, "big")
        payload = header.ljust(4 * mib, b"\0")
        for request in ({}, {"native_frame": True}, {"native_frame": False}, {"native_frame": True}, {}):
            full = request.get("native_frame", False)
            image = payload if full else signature
            reply = receive("earth_frame", native if full else {}, len(image), image, **request)
            self.assertEqual(base64.b64decode(reply["image"]["data"]), image)
        with self.assertRaisesRegex(ValueError, "Unexpected frame payload"):
            receive("earth_frame", native, len(payload), payload)

    def test_planet_controls_use_the_existing_play_request(self):
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(self.home / "game.sock"))
            server.listen(1)
            server.settimeout(3)
            def receive():
                with server.accept()[0] as conn, conn.makefile("rb") as stream:
                    command = json.loads(stream.readline())
                    conn.sendall(b'{"result":{"revision":"mode-7"},"png_bytes":0}\n')
                    return command
            with ThreadPoolExecutor(max_workers=1) as pool:
                for index, motion in enumerate([
                    {"planet": "city", "duration_ms": 0},
                    {"planet": "player", "duration_ms": 0},
                    {"planet": "walk", "duration_ms": 800},
                    {"planet": "look", "turn": -60, "pitch": 30, "duration_ms": 800},
                    {"look_frame": 42, "turn": 60, "duration_ms": 500},
                    {"vehicle": True, "handbrake": True, "duration_ms": 100},
                ]):
                    work = pool.submit(receive)
                    request = f"step-{index}"
                    self.call("earth_play", revision="mode-7", request=request, input=motion)
                    self.assertEqual(work.result(timeout=5), dict(op="edit", action="play", actor="alice",
                                     request=request, revision="mode-7", changes=motion))

    def test_watch_preview_and_disconnect_share_one_session(self):
        with self.assertRaisesRegex(ValueError, "arguments"):
            self.call("earth_watch", actor="spoof", sources={"shaders": ["look_sky.wgsl"]})
        with self.assertRaisesRegex(ValueError, "generation"):
            self.call("earth_preview_frame", generation=-1)
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(self.home / "game.sock"))
            server.listen(3)
            server.settimeout(4)

            def host():
                commands = []
                for _ in range(3):
                    with server.accept()[0] as conn, conn.makefile("rb") as stream:
                        cmd = json.loads(stream.readline())
                        commands.append(cmd)
                        image = b"\x89PNG\r\n\x1a\n" if cmd["action"] == "preview_frame" else b""
                        header = dict(result={"generation": 3}, png_bytes=len(image))
                        conn.sendall(json.dumps(header).encode() + b"\n" + image)
                return commands

            sources = dict(shaders=["look_sky.wgsl"], models=[dict(albedo="tmp/a.png")])
            commands = [("earth_watch", dict(sources=sources)), ("earth_preview_frame", dict(generation=3))]
            lines = [json.dumps(dict(jsonrpc="2.0", method="tools/call", id=i,
                                     params=dict(name=name, arguments=args))) for i, (name, args) in enumerate(commands)]
            with ThreadPoolExecutor(max_workers=1) as pool:
                work = pool.submit(host)
                proc = subprocess.run(self.cli, input="\n".join(lines)+"\n", cwd=TOOLS.parent, text=True,
                                      stdout=subprocess.PIPE, check=True, timeout=10)
                watch, frame, stop = work.result(timeout=5)
        replies = [json.loads(line)["result"] for line in proc.stdout.splitlines()]
        self.assertEqual(replies[1]["content"][1]["mimeType"], "image/png")
        self.assertEqual(watch["sources"], sources)
        self.assertEqual(Path(watch["worktree"]), TOOLS.parent.parent)
        self.assertEqual(frame["generation"], 3)
        self.assertEqual([c["action"] for c in (watch, frame, stop)], ["watch", "preview_frame", "unwatch"])
        self.assertEqual({c["op"] for c in (watch, frame, stop)}, {"reload"})
        self.assertEqual({c["actor"] for c in (watch, frame, stop)}, {watch["actor"]})

    def test_glb_inventory_needs_no_game_and_cannot_escape_checkout(self):
        import verify_earth_reload
        (self.home / "tmp").mkdir()
        path = self.home / "tmp/model.glb"
        path.write_bytes(verify_earth_reload.glb(1.0))
        (path.parent / "link.glb").symlink_to(path)
        with patch.object(mcp.game, "worktree", return_value=str(self.home)):
            r = self.call("earth_benchmark_inventory", file="tmp/model.glb")
            self.assertEqual((r["vertices"], r["triangles"], r["primitive_draws"]), (4, 2, 1))
            self.assertEqual(r["preview_geometry_bytes"], 4*48+2*12)
            self.assertFalse(r["gpu_measured"])
            path.write_bytes(b"broken")
            for name in ("tmp/model.glb", "tmp/../tmp/model.glb", "tmp/link.glb", str(path), "tmp/a.blend"):
                with self.assertRaises(ValueError):
                    self.call("earth_benchmark_inventory", file=name)

    def test_preview_benchmark_rejects_ambiguous_or_unbounded_inputs(self):
        for tool, args in (("stress", {"copies":True}), ("stress", {"copies":1001}),
                           ("asset", {"pairs":7}), ("asset", {"model":32}),
                           ("selection", {"models":[1,1]}), ("selection", {"models":[]}),
                           ("selection", {"models":[True]}), ("selection", {"models":[-1]}),
                           ("shader", {"actor":"foreign"}), ("status", {"wait_ms":99999})):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.call("earth_benchmark_" + tool, **args)

    def test_preview_benchmark_transport_and_ownership(self):
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(self.home / "game.sock"))
            server.listen(3)
            server.settimeout(5)

            def host():
                commands = []
                for state in ("running", "ready"):
                    with server.accept()[0] as conn, conn.makefile("rb") as stream:
                        commands.append(json.loads(stream.readline()))
                        result = dict(job=13, generation=2, state=state)
                        conn.sendall(json.dumps(dict(result=result, png_bytes=0)).encode()+b"\n")
                return commands

            with ThreadPoolExecutor(max_workers=1) as pool:
                work = pool.submit(host)
                result = self.call("earth_benchmark_selection", generation=2, models=[1,2], pairs=6, wait_ms=500)
                commands = work.result(timeout=5)
        self.assertEqual(result["state"], "ready")
        self.assertEqual(commands, [dict(op="benchmark", actor="alice", action="selection",
                                         options=dict(generation=2, models=[1,2], pairs=6)),
                                    dict(op="benchmark", actor="alice", action="status", options={})])

    def test_preview_benchmark_wait_never_returns_a_replacement(self):
        with patch.object(mcp.game, "request", side_effect=[
                dict(state="running", job=3, generation=9), dict(state="ready", job=4, generation=10)]):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.call("earth_benchmark_asset", wait_ms=300)

    def test_recorder_controls_are_bound_to_the_adapter(self):
        for args in (dict(actor="bob"), dict(path="out.mp4"), dict(source="desktop"), dict(mode="bad"),
                     dict(seconds=0), dict(seconds=True), dict(seconds=31), dict(generation=-1)):
            with self.assertRaises(ValueError):
                self.call("earth_record_start", **args)
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(self.home / "game.sock"))
            server.listen(3)
            server.settimeout(5)
            def host():
                commands = []
                for state in ("queued", "recording", "cancelled"):
                    with server.accept()[0] as conn, conn.makefile("rb") as stream:
                        commands.append(json.loads(stream.readline()))
                        conn.sendall(json.dumps(dict(result=dict(state=state), png_bytes=0)).encode()+b"\n")
                return commands
            lines = [json.dumps(dict(jsonrpc="2.0", method="tools/call", id=i,
                                    params=dict(name=tool, arguments=args)))
                     for i, (tool, args) in enumerate([("earth_record_start", dict(mode="step", seconds=2, generation=3)),
                                                       ("earth_record_status", {})])]
            with ThreadPoolExecutor(max_workers=1) as pool:
                work = pool.submit(host)
                subprocess.run(self.cli, input="\n".join(lines)+"\n", text=True, capture_output=True, check=True, timeout=8)
                commands = work.result(timeout=6)
            self.assertEqual([c["action"] for c in commands], ["start","status","cancel"])
            self.assertEqual({c["op"] for c in commands}, {"record"})
            self.assertEqual(len({c["actor"] for c in commands}), 1)
            self.assertEqual(commands[0]["generation"], 3)

    def test_observe_recording_is_opt_in_and_window_only(self):
        for args in (
            dict(source="window", seconds=31),
            dict(source="window", mode="step", seconds=31),
            dict(mode="observe", seconds=120),
            dict(source="preview", mode="observe", seconds=120),
            dict(source="window", mode="observe", seconds=120, generation=1),
            dict(source="window", mode="observe", seconds=601),
        ):
            with self.assertRaises(ValueError):
                self.call("earth_record_start", **args)
        payload = dict(source="window", mode="observe", seconds=600)
        with patch.object(mcp.game, "request", return_value={"state": "queued"}) as request:
            self.assertEqual(self.call("earth_record_start", **payload)["state"], "queued")
            self.assertEqual(request.call_args.args[-1], payload)

    def test_long_observation_belongs_to_a_followed_resident(self):
        window = dict(source="window", mode="observe")
        with patch.object(mcp.game, "request", return_value={"state": "queued"}) as request:
            for args in (dict(**window, seconds=601), dict(**window, resident=0, seconds=3601),
                         dict(**window, resident=-1), dict(**window, resident=True),
                         dict(source="window", mode="step", resident=7),
                         dict(source="preview", mode="observe", resident=7)):
                with self.assertRaises(ValueError):
                    self.call("earth_record_start", **args)
            request.assert_not_called()
            payload = dict(**window, resident=0, seconds=3600, speech=True)
            self.assertEqual(self.call("earth_record_start", **payload)["state"], "queued")
            self.assertEqual(request.call_args.args[-1], payload)

    def test_speech_is_only_available_on_explicit_window_observations(self):
        window = dict(source="window", mode="observe", seconds=120)
        with patch.object(mcp.game, "request", return_value={"state": "queued"}) as request:
            for args in (
                dict(speech=True),
                dict(source="window", speech=True),
                dict(source="window", mode="live", speech=True),
                dict(source="window", mode="step", speech=True),
                dict(mode="observe", speech=True),
                dict(mode="observe", source="preview", speech=True),
                dict(window, generation=1, speech=True),
                dict(window, speech=1),
                dict(window, speech="true"),
            ):
                with self.assertRaises(ValueError):
                    self.call("earth_record_start", **args)
            request.assert_not_called()
            for payload in (window, dict(window, speech=True), dict(source="window", speech=False)):
                self.assertEqual(self.call("earth_record_start", **payload)["state"], "queued")
                self.assertEqual(request.call_args.args[-1], payload)
            with self.assertRaises(ValueError):
                self.call("earth_record_status", speech=True)

    def test_record_frame_rejects_missing_clips_indices_and_foreign_paths(self):
        for status in (dict(state="encoding"), dict(state="ready",frames=1),
                       dict(state="ready",frames=3,path=str(self.home/"outside.mp4"),id="outside")):
            with patch.object(mcp.game, "request", return_value=status), self.assertRaises(ValueError):
                self.call("earth_record_frame",index=1)

    @unittest.skipUnless(shutil.which(mcp.game.ffmpeg()), "local FFmpeg required for MP4 decoding")
    def test_record_frame_returns_the_requested_mp4_frame(self):
        dest = self.home / "recordings" / "test.mp4"
        dest.parent.mkdir()
        subprocess.run([mcp.game.ffmpeg(), "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-video_size", "64x32", "-framerate", "60", "-i", "pipe:0", "-c:v", "mpeg4", str(dest)],
                       input=b"\xff\x00\x00"*2048+b"\x00\x00\xff"*2048, check=True, timeout=10)
        clip = dict(state="ready", path=str(dest), frames=2, id="test")
        from verify_earth_reload import first_pixel
        with patch.object(mcp.game, "request", side_effect=lambda *args:clip.copy()):
            for i, channel in [(0,0),(1,2)]:
                reply = mcp.dispatch(self.db, self.home, "alice", dict(method="tools/call",
                    params={"name":"earth_record_frame","arguments":{"index":i}}))["result"]
                self.assertFalse(reply["isError"], reply["content"][0])
                image = reply["content"][1]
                self.assertEqual(image["mimeType"],"image/png")
                frame = self.home / "frame.png"
                frame.write_bytes(base64.b64decode(image["data"],validate=True))
                self.assertGreater(first_pixel(frame)[channel],220)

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

    def test_saved_native_report_counts_the_pump_once(self):
        path = self.home / "measured"
        path.mkdir()
        seg = {"name": "drive", "cpu_encode_submit_ms": {"min": 2.0}, "cpu_streaming_pump_ms": {"min": 0.5},
               "budget": {"frame_total_ms": {"median": 5.0, "p95": 6.0, "max": 7.0},
                          "frame_total_definition": "wall interval (no timestamps)"}}
        raw = {"settings": {}, "adapter": {}, "look": {}, "segments": [seg]}
        (path / "bench-sample.json").write_text(json.dumps(raw))
        sample = reports.load(path)
        self.assertEqual(reports.bench_ab.cpu_ms(sample["segments"][0]), seg["cpu_encode_submit_ms"]["min"])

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

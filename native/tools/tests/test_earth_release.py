"""Exercise the engine's release workflow with local Git and a stand-in GPU."""

import hashlib
import json
import os
from pathlib import Path
import plistlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from earth_perf import proof, release, worker  # noqa: E402


class Release(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.repo = self.root / "repo"
        self.home = self.root / "custom home"
        self.home.mkdir()
        self.repo.mkdir()
        self.cfg = release.default_config(self.home, self.repo)
        release.save_json(self.home / "config.json", self.cfg)
        self.env = dict(BENCH_BOT_HOME=str(self.home), EO_PERF_HOME=str(self.root / "live"))
        env = patch.dict(os.environ, self.env)
        env.start()
        self.addCleanup(env.stop)

    def cli(self, *args):
        if sys.platform == "darwin":
            cmd = [TOOLS / "one_engine.sh", *args]
        elif args[0] == "bench":
            cmd = [sys.executable, "-I", TOOLS / "bench_bot.py", *args[1:]]
        else:
            cmd = [sys.executable, "-I", TOOLS / "earth_perf_mcp.py", "--status", "--home", self.env["EO_PERF_HOME"]]
        return subprocess.check_output(cmd, text=True)

    def test_controls_leave_live_session_alone_and_share_installed_state(self):
        with patch.object(Path, "home", return_value=self.root), patch.object(release, "sh") as launch:
            release.install(self.home / "config.json", self.cfg)
            self.assertEqual(launch.call_count, 2)
        plist = self.root / f"Library/LaunchAgents/{release.LABEL}.plist"
        installed = plistlib.loads(plist.read_bytes())
        cmd = installed["ProgramArguments"]
        self.assertEqual(cmd[2:], ["tick", "--home", str(self.home)])
        self.assertEqual(installed["StartInterval"], 300)
        self.assertEqual(Path(cmd[1]).read_bytes(), Path(release.__file__).read_bytes())
        Path(cmd[1]).write_text("# old worker")
        self.cli("bench", "update")
        self.assertEqual(Path(cmd[1]).read_bytes(), Path(release.__file__).read_bytes())
        self.assertEqual(plistlib.loads(plist.read_bytes()), installed)
        self.assertFalse((self.home / "bot.lock").exists())
        self.cli("bench", "pause")
        self.assertTrue((self.home / "PAUSE").exists())
        self.assertIn("PAUSED", subprocess.check_output([*cmd[:2], "status", *cmd[3:]], text=True))
        self.cli("bench", "resume")
        self.assertFalse((self.home / "PAUSE").exists())
        self.assertFalse((self.root / "live").exists())

    def test_offline_live_status_includes_only_local_release_summary(self):
        state = dict(prs={"9": {"shas": {"a": dict(ended=3, status="done", main="base")},
                                "last": {"table": "private"}},
                          "13": {"shas": {"b": dict(started=1, status="error")}}},
                     nightly={"1080p": dict(day="2026-12-18", budget_failures=["kit_street"], runs=["private"])})
        release.save_json(self.home / "state.json", state)
        lock, _ = release.take_lock(self.home)
        with lock:
            info = json.loads(self.cli("status"))
            self.assertEqual(info["state"], "offline")
            self.assertEqual(info["release"]["state"], "running")
            self.assertEqual(info["release"]["latest_pr"]["number"], 9)
            self.assertEqual(info["release"]["nightly"]["1080p"]["budget_failures"], ["kit_street"])
            self.assertNotIn("private", json.dumps(info))
        before = (self.home / "bot.lock").read_bytes()
        self.assertEqual(release.summary()["state"], "idle")
        self.assertEqual((self.home / "bot.lock").read_bytes(), before)
        (self.home / "state.json").write_text("{")
        self.assertEqual(worker.status(self.root)["release"]["state"], "unavailable")
        (self.home / "config.json").unlink()
        self.assertEqual(release.summary()["state"], "unconfigured")

    def test_live_status_without_watcher_and_cli_matches_mcp(self):
        import earth_perf_mcp

        home = Path(self.env["EO_PERF_HOME"])
        (home / "ab").mkdir(mode=0o700, parents=True)
        release.save_json(home / "ab/status.json", dict(pid=os.getpid(), host="live game", source=str(self.repo)))
        info = json.loads(self.cli("status"))
        self.assertEqual(info["state"], "live")
        self.assertEqual(info["game_pid"], os.getpid())
        self.assertEqual(info["source"], str(self.repo))
        self.assertEqual(info["release"]["state"], "idle")
        self.assertEqual(info, earth_perf_mcp.call(None, home, None, "earth_sync_status", {}))
        self.assertEqual([p.name for p in home.iterdir()], ["ab"])

    def git(self, *args):
        return subprocess.check_output(["git", "-C", self.repo, *args], text=True).strip()

    def make_repo(self):
        self.git("init", "-q", "-b", "main")
        for key, value in [("user.name", "test"), ("user.email", "test@localhost"),
                           ("commit.gpgSign", "false"), ("core.hooksPath", os.devnull)]:
            self.git("config", key, value)
        (self.repo / "native").mkdir()
        (self.repo / ".gitignore").write_text("/external\n")
        (self.repo / "native/input").write_text("main")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        base = self.git("rev-parse", "HEAD")
        (self.repo / "native/input").write_text("pr")
        self.git("commit", "-qam", "change")
        (self.repo / "native/input").write_text("local edits")
        ext = self.repo / "external"
        ext.mkdir()
        (ext / "asset").write_text("asset")
        self.cfg.update(external=str(ext), run_eo=sys.executable)
        return release.Bot(self.cfg), base

    def test_waiting_manual_proof_rechecks_commit_after_worker_handoff(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        waiting = Event()
        take = release.take_lock

        def handoff(home, *, wait):
            self.assertTrue(wait)
            waiting.set()
            return take(home, wait=wait)

        with ThreadPoolExecutor(max_workers=1) as executor, patch.object(proof, "build"), \
                patch.object(release, "take_lock", handoff), patch.object(Path, "home", return_value=self.root), \
                patch.object(proof.subprocess, "call") as launch:
            with take(self.home)[0]:
                pending = executor.submit(proof.execute, self.home, wrapper, self.repo,
                                          self.root / "queued", ["--play"], wait_for_worker=True)
                self.assertTrue(waiting.wait(5))
                self.assertFalse(pending.done())
                (self.repo / "native/input").write_text("changed during wait")
            with self.assertRaisesRegex(ValueError, "clean worktree|inputs changed"):
                pending.result(timeout=5)
            launch.assert_not_called()
        self.assertFalse(release.active_tick(self.home))

    def test_manual_proof_holds_both_leases_and_keeps_the_scheduled_queue_paused(self):
        self.make_repo()
        self.git("restore", "native/input")
        marker = self.home / "PAUSE"
        marker.write_text("paused")
        profile = self.root / "settings.json"
        profile.write_text("{}")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        report = self.root / "proof"
        lease = self.root / ".cache/earth-online/performance/release-window.lock"

        def game(cmd, env, cwd, stdout, stderr):
            self.assertEqual(cmd[0], wrapper)
            self.assertEqual(cwd, self.repo / "native")
            self.assertTrue(release.active_tick(self.home))
            self.assertEqual(lease.read_text(), str(os.getpid()))
            self.assertEqual(env["EO_CENTRAL_RELEASE"], str(os.getpid()))
            self.assertEqual(env["EO_RELEASE_BOT_HOME"], str(self.home))
            self.assertEqual(env["EO_LIVE_OFFSCREEN"], "1")
            saved = Path(env["EO_UI_SETTINGS"])
            self.assertEqual(saved.read_text(), "{}")
            saved.write_text('{"changed":1}')
            stdout.write("Earth live READY")
            return 0

        with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build"), \
                patch.object(subprocess, "call", side_effect=game):
            self.assertEqual(proof.execute(self.home, wrapper, self.repo, report, ["--play"], profile), 0)
        self.assertFalse(release.active_tick(self.home))
        self.assertEqual(lease.read_text(), "")
        self.assertEqual(profile.read_text(), "{}")
        self.assertEqual(marker.read_text(), "paused")
        self.assertEqual(json.loads((report / "inputs.json").read_text())["commits"][str(self.repo)],
                         self.git("rev-parse", "HEAD"))

    def test_raw_clip_and_play_require_a_clean_renderer_only_after_success(self):
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        plan = self.root / "camera.json"
        plan.write_text('[{"name":"door"}]')
        bad = ("car-sharp-reflections: the windows keep their maps: "
               "pipeline initialization failed: Validation Error\n")
        fallback = 'query device {"reason":"hardware ray queries disabled by --software-rays-only"}\n'
        for mode in ("--clip", "--shots", "--play"):
            args = [mode] if mode == "--play" else [mode, str(plan), "--play-look"]
            prefix = "Earth live READY\n" if mode == "--play" else ""
            for case, message, status in (("validation", bad, 0), ("failed", bad, 7), ("fallback", fallback, 0)):
                report = self.root / (mode[2:] + case)

                def game(cmd, *, stdout, **kwargs):
                    stdout.write(prefix + message)
                    return status

                with self.subTest(mode=mode, case=case), patch.object(Path, "home", return_value=self.root), \
                        patch.object(proof, "build"), patch.object(subprocess, "call", side_effect=game):
                    if case == "validation":
                        with self.assertRaisesRegex(ValueError, "renderer failed"):
                            proof.execute(self.home, wrapper, self.repo, report, args)
                    else:
                        self.assertEqual(proof.execute(self.home, wrapper, self.repo, report, args), status)
                    self.assertEqual((report / "result.log").read_text(), prefix + message)

    def test_captures_use_the_recorded_plan_even_when_the_original_changes(self):
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        original = self.root / "camera route.json"
        for task in ("--shots", "--clip"):
            old = b'[{"name":"door"}]'
            original.write_bytes(old)
            report = self.root / task[2:]
            args = [task, str(original), "--play-look"]

            def game(cmd, **kwargs):
                original.write_bytes(b'[]')
                self.assertEqual(cmd[-2:], ["--out", report])
                plan = Path(cmd[cmd.index(task) + 1])
                self.assertEqual(plan.read_bytes(), old)
                inputs = json.loads((report / "inputs.json").read_text())
                self.assertEqual(inputs["args"], args)
                self.assertEqual(inputs["camera"]["sha256"], hashlib.sha256(old).hexdigest())
                self.assertEqual(report / inputs["camera"]["path"], plan)
                return 0

            with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build"), \
                    patch.object(subprocess, "call", side_effect=game):
                self.assertEqual(proof.execute(self.home, wrapper, self.repo, report, args), 0)
                self.assertEqual(args[1], str(original))
        for invalid in (["--clip", "a", "--bench"], ["--shots", "a", "--clip", "b"],
                        ["--clip", "a", "--clip", "b"]):
            with self.assertRaisesRegex(ValueError, "single release check"):
                proof.mode(invalid)

    def test_player_bench_is_one_offscreen_route_with_its_own_verdict(self):
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        args = ["--play", "--bench", "--segments", "car_access,boat_board", "--capture"]
        report = self.root / "player"
        with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build"), \
                patch.object(subprocess, "call", return_value=7) as launch:
            self.assertEqual(proof.execute(self.home, wrapper, self.repo, report, args), 7)
        self.assertEqual(launch.call_args.args[0][2:], [*args, "--out", report])
        self.assertNotIn("EO_LIVE", launch.call_args.kwargs["env"])
        inputs = json.loads((report / "inputs.json").read_text())
        self.assertEqual(inputs["args"], args)
        self.assertEqual(inputs["commits"][str(self.repo)], self.git("rev-parse", "HEAD"))
        for extra in (["--play"], ["--bench"], ["--shots", "a"], ["--switch-report"],
                      ["--clip", "a"], ["--out", "other"], ["--out=other"]):
            with self.assertRaises(ValueError):
                proof.mode(args + extra)
        for kw in ({"settings": self.repo / "settings.json"}, {"against": ["--bench"]}):
            with self.assertRaises(ValueError):
                proof.execute(self.home, wrapper, self.repo, self.root / "unused", args, **kw)
        self.assertFalse((self.root / "unused").exists())

    def test_network_run_uses_only_the_local_offscreen_mode(self):
        args = ["--connect", "local", "--net-bench", "--bots", "4"]
        self.assertEqual(proof.mode(args), proof.NET_BENCH)
        for extra in (["--play"], ["--bench"], ["--net-capture"], ["--net-shots", "a"],
                      ["--out", "elsewhere"], ["--switch-report"], ["--connect", "elsewhere"],
                      ["--connect=elsewhere"], ["--net-bench"], ["--pair-before", "elsewhere"]):
            with self.assertRaises(ValueError):
                proof.mode(args + extra)
        for other in (["--connect", "elsewhere", "--net-bench"], ["--net-bench"], ["--connect", "local"]):
            with self.assertRaises(ValueError):
                proof.mode(other)
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build"), \
                patch.object(subprocess, "call", side_effect=[7, 0]) as launch:
            report = self.root / "client"
            self.assertEqual(proof.execute(self.home, wrapper, self.repo, report, args), 7)
            self.assertEqual(launch.call_args.args[0][2:], [*args, "--out", report])
            self.assertNotIn("EO_LIVE", launch.call_args.kwargs["env"])
            with self.assertRaisesRegex(ValueError, "snapshots"):
                proof.execute(self.home, wrapper, self.repo, self.root / "empty", args)

    def test_network_proof_checks_both_legs_and_both_engine_verdicts(self):
        row = dict(median=0.2, p95=0.3, max=0.5, n=76)
        result = dict(frames=100, frames_walking=33, frames_driving=67, snapshots=83,
                      net_main_thread_ms=row, frame_total_ms=row, net_verdict="PASS", frame_verdict="PASS")
        def check(**changes):
            release.save_json(self.root / "net-client-bench.json", dict(result, **changes))
            proof.check_network(self.root)
        check()
        for missing in result:
            with self.assertRaises(ValueError):
                check(**{missing: None})
        for bad in [dict(frames=120), dict(snapshots=False), dict(frames_driving=0), dict(frames_walking=0),
                    dict(frame_total_ms=dict(row, n=50)), dict(net_main_thread_ms=dict(row, n=0)),
                    dict(net_main_thread_ms=dict(row, p95=-1)), dict(frame_total_ms=dict(row, max=0.1))]:
            with self.assertRaises(ValueError):
                check(**bad)
        for key in ("net_verdict", "frame_verdict"):
            with self.assertRaisesRegex(ValueError, "Budget exceeded"):
                check(**{key: "FAIL"})

    def test_player_routes_must_cover_exactly_the_recorded_selection(self):
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        args = ["--play", "--bench", "--segments", "car_access, boat_board"]
        car = {"name": "car_access", "frames": 40, "frames_feet_under_ground": 0}
        boat = dict(car, name="boat_board")
        for num, rows in enumerate([None, [], [car], [boat, boat], [boat, car, dict(car, name="swim_cove")],
                                    [boat, dict(car, frames=0)], [boat, dict(car, frames=True)],
                                    [boat, dict(car, frames_feet_under_ground=1)], [boat, car]]):
            folder = self.root / str(num)

            def run(*_args, **_kwargs):
                if rows is not None:
                    (folder / "play.json").write_text(json.dumps({"segments": rows}))
                return 0

            with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build"), \
                    patch.object(subprocess, "call", side_effect=run):
                if rows == [boat, car]:
                    self.assertEqual(proof.execute(self.home, wrapper, self.repo, folder, args), 0)
                else:
                    with self.assertRaisesRegex(ValueError, "player route"):
                        proof.execute(self.home, wrapper, self.repo, folder, args)

    def test_tap_route_proves_input_rates_in_place_of_frames(self):
        args = ["--play", "--bench", "--segments", "jump_taps"]
        row = {"name": "jump_taps", "frames_feet_under_ground": 0}
        for verdicts in [[], ["PASS", "FAIL"], ["PASS", "PASS"]]:
            row["rates"] = [{"verdict": v} for v in verdicts]
            (self.root / "play.json").write_text(json.dumps({"segments": [row]}))
            if verdicts == ["PASS", "PASS"]:
                proof.check_player_routes(args, self.root)
                with self.assertRaisesRegex(ValueError, "player route"):
                    proof.check_player_routes(args + ["--segments", "jump_taps"], self.root)
            else:
                with self.assertRaisesRegex(ValueError, "player route"):
                    proof.check_player_routes(args, self.root)

    def test_scene_cards_use_the_built_in_route_and_one_output_directory(self):
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        report = self.root / "cards"
        args = ["--scene-cards", "--play-look", "--width", "2560", "--height", "1440"]
        with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build"), \
                patch.object(subprocess, "call", return_value=0) as launch:
            self.assertEqual(proof.execute(self.home, wrapper, self.repo, report, args), 0)
        self.assertEqual(launch.call_args.args[0][2:], [*args, "--out", report])
        inputs = json.loads((report / "inputs.json").read_text())
        self.assertEqual(inputs["args"], args)
        self.assertNotIn("camera", inputs)
        self.assertEqual(proof.mode(["--scale-card", "--play-look"]), "--scale-card")
        for extra in (["--shots", "route.json"], ["--clip", "route.json"], ["--scale-card"],
                      ["--scene-cards"], ["--bench"], ["--out", "elsewhere"]):
            with self.assertRaisesRegex(ValueError, "single release check"):
                proof.mode(args + extra)

    def test_regional_play_waits_for_the_requested_renderer_before_first_sample(self):
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        for crossing in (False, True):
            args = ["--play", "--planet", "--switch-report", "--devlogs", "--no-smooth-time",
                    "--no-metalfx", "--planet-clusters" if crossing else "--no-planet-clusters"]
            def capture(cmd, cwd, env, out, report):
                self.assertEqual(env["EO_LIVE_WAIT_FOR_AGENTS"], "1")
                self.assertEqual(env["EO_PLANET_CLUSTER_EVIDENCE"], "1")
                self.assertEqual(env["EO_LIVE"], "edit" if crossing else "read")
                out.write("Earth live READY\n")
                return 0
            with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build"), \
                    patch.object(proof, "play_report", side_effect=capture) as launch:
                self.assertEqual(proof.execute(self.home, wrapper, self.repo, self.root / f"region-{crossing}",
                                               args, region_crossing=crossing), 0)
                launch.assert_called_once()

    def test_region_crossing_uses_presented_stops_and_rejects_old_surfaces(self):
        def state(n, cell, x):
            return dict(revision="game-1", presented_frame=n, offscreen=True, editable=True,
                        planet=dict(view="flight", input_active=False, eye_llh=[0, x, 100], cell=cell))
        def travel(stops, frames):
            views = iter(stops)
            calls = []
            def request(live, actor, op, args, **kwargs):
                if op == "earth_status":
                    return next(views)
                self.assertEqual(op, "earth_play")
                calls.append(args["input"]["planet"])
            with patch.object(proof.game, "request", request), patch.object(proof.time, "sleep"):
                proof.regional_trip(self.root, self.root, "review", Mock(side_effect=frames))
            return calls
        a, b, c = state(2, "home", 0), state(3, "east", 1), state(4, "home", 0.1)
        frames = [dict(cell=s["planet"]["cell"], planet=s["planet"]) for s in (b, c)]
        self.assertEqual(travel([a, b, c], frames), ["right", "left"])
        with self.assertRaisesRegex(ValueError, "missed the flight stop"):
            travel([a, b], frames[::-1])
        with self.assertRaisesRegex(ValueError, "did not move"):
            travel([a, a], [])
        with self.assertRaisesRegex(ValueError, "private editable host"):
            travel([dict(a, offscreen=False)], [])

    def test_regional_lens_requires_matching_pose_and_an_actual_projection_change(self):
        import math
        def frame(n, angle):
            camera = dict(eye_m=[0, 2, 0], forward=[0, 0, -1], fov_y_deg=angle)
            matrix = [0.] * 16
            matrix[5] = 1 / math.tan(math.radians(angle) / 2)
            matrix[9], matrix[11] = -.02, -1
            sample = dict(jitter=[0, .02], view_proj=matrix)
            gpu = dict(presented_revision=f"game-{n}", presented_frame=n, sampled_camera=sample,
                       viewport=[100, 100], camera=dict(camera))
            return dict(camera=camera, revision=f"game-{n}", presented_revision=f"game-{n}", presented_frame=n,
                        planet=dict(eye_llh=[0, 0, 2], cell="a", package_revision="pkg"), viewport=gpu["viewport"],
                        rendering=dict(regional_clusters_gpu=gpu))
        frames = [frame(1, 52), frame(2, 62), frame(3, 52)]
        a, b, c = proof.check_flight_lens(frames, 62)
        self.assertEqual(a, c)
        self.assertLess(b, a)
        for key in ("sampled_camera", "presented_revision", "camera"):
            current = frames[1]["rendering"]["regional_clusters_gpu"]
            with patch.dict(current, {key: frames[0]["rendering"]["regional_clusters_gpu"][key]}):
                with self.assertRaises(ValueError):
                    proof.check_flight_lens(frames, 62)
        frames[2]["planet"]["eye_llh"][1] = .001
        with self.assertRaisesRegex(ValueError, "pose"):
            proof.check_flight_lens(frames, 62)

    def test_regional_lens_undo_survives_failed_image(self):
        state = dict(revision="game-1", presented_revision="game-1", presented_frame=1,
                     camera=dict(fov_y_deg=52))
        edit = dict(state, actor="actor", change=12, revision="game-2", presented_revision="game-2",
                    presented_frame=2, applied={"fov": 62})
        release.save_json(self.root / "region-return.json", state)
        with patch.object(proof, "flight_stop", return_value=state), \
                patch.object(proof.game, "request", side_effect=[edit, {}]) as request:
            with self.assertRaisesRegex(ValueError, "missing image"):
                proof.flight_lens(self.root, self.root, "actor", Mock(side_effect=ValueError("missing image")))
        self.assertEqual(request.call_args.args[2], "earth_undo")
        self.assertEqual(request.call_args.args[3]["id"], 12)
        self.assertEqual(request.call_args.args[3]["revision"], "game-2")

    def test_region_draw_checks_submitted_geometry_and_disabled_fallback(self):
        import struct
        header = [0] * 28
        header[15] = header[18] = header[27] = 2
        leaves = struct.pack("<10I", 3, 1, 12, 0, 0, 3, 1, 15, 0, 0)
        runs = struct.pack("<10I", 6, 1, 12, 0, 0, 0, 0, 0, 0, 0)
        cut = dict(active=True, leaves=2)
        planet = dict(cell="a", package_revision="current")
        r = dict(status="recorded", same_encoder=True, copy_attempted=True, submitted=True, cluster_status=cut,
                 schema="regional-selector-readback-v2", presented_frame=10, presented_revision="host-1",
                 copied=True, header=header, selected_leaves=2, submitted_draws=1, selected_triangles=2,
                 command_words_le_hex=leaves.hex(), submitted_words_le_hex=runs.hex(), command_slots=2,
                 buffer_bytes=192, planet=planet, **planet)
        reply = dict(presented_frame=10, revision="host-1", presented_revision="host-1",
                     rendering=dict(planet=dict(clusters=cut), regional_clusters_gpu=r))
        r["readback_sha256"] = hashlib.sha256(struct.pack("<28I", *header) + leaves + runs).hexdigest()
        self.assertEqual(proof.regional_draw(reply)["selected_triangles"], 2)
        extra = r.copy()
        cut.update(evidence_owner="kit", kit=dict(active=True),
                   terrain=dict(attached=True, active=True, leaves=2))
        with self.assertRaisesRegex(ValueError, "terrain draw"):
            proof.regional_draw(reply)
        r["terrain_submission"] = extra
        self.assertEqual(proof.regional_draw(reply)["terrain_submission"]["selected_triangles"], 2)
        extra.update(selected_triangles=3)
        with self.assertRaisesRegex(ValueError, "regional header"):
            proof.regional_draw(reply)
        del r["terrain_submission"]
        for key in ("evidence_owner", "kit", "terrain"):
            cut.pop(key)
        r["presented_frame"] = 9
        with self.assertRaisesRegex(ValueError, "different camera"):
            proof.regional_draw(reply)
        r.update(presented_frame=10, submitted_words_le_hex=leaves.hex())
        with self.assertRaisesRegex(ValueError, "triangles disagree"):
            proof.regional_draw(reply)
        r.update(copied=False)
        with self.assertRaisesRegex(ValueError, "retained a draw"):
            proof.regional_draw(reply)
        cut.update(active=False, leaves=0)
        r.update(header=[], selected_leaves=0, selected_triangles=0, submitted_draws=0,
                 command_slots=0, submitted_words_le_hex="", command_words_le_hex="", buffer_bytes=112,
                 readback_sha256=hashlib.sha256(bytes(112)).hexdigest())
        self.assertFalse(proof.regional_draw(reply)["copied"])

    def test_terrain_requires_an_explicit_package_free_flight_and_one_stitched_owner(self):
        import struct
        header = [0] * 28
        header[15] = header[18] = header[27] = 1
        commands = struct.pack("<5I", 3, 1, 0, 0, 0)
        planet = dict(view="flight", cell="72aaaaa2b0000000", objects=0, kit_groups=0,
                      package_requested=False, package_revision=None)
        terrain = dict(stitched_indices=6, preview_pieces=0, active=True, attached=True, indices=6,
                       leaves=1, submissions=9, direct_indices=0)
        cut = dict(requested=True, active=True, attached=True, leaves=1, submissions=9, routed_objects=0, evidence_owner="terrain",
                   kit=dict(active=False, attached=False), terrain=terrain)
        gpu = dict(status="recorded", same_encoder=True, copy_attempted=True, submitted=True, cluster_status=cut,
                   schema="regional-selector-readback-v2", presented_frame=13, presented_revision="host-3",
                   copied=True, header=header, selected_leaves=1, submitted_draws=1, selected_triangles=1,
                   command_words_le_hex=commands.hex(), submitted_words_le_hex=commands.hex(), command_slots=1,
                   buffer_bytes=152, planet=planet.copy(), **planet)
        reply = dict(presented_frame=13, revision="host-3", presented_revision="host-3", planet=planet,
                     rendering=dict(planet=dict(clusters=cut), regional_clusters_gpu=gpu))
        gpu["readback_sha256"] = hashlib.sha256(struct.pack("<28I", *header) + commands * 2).hexdigest()
        args = ["--play", "--planet", "--planet-clusters"]
        self.assertEqual(proof.regional_draw(reply, args)["submitted_draws"], 1)
        with self.assertRaisesRegex(ValueError, "package"):
            proof.regional_draw(reply, args + ["--planet-package", "missing.region"])
        for obj, field, bad in ((gpu, "package_requested", None), (planet, "cell", "stale"),
                                (planet, "objects", 1), (cut["kit"], "attached", True),
                                (terrain, "stitched_indices", 0), (terrain, "submissions", 8),
                                (terrain, "direct_indices", 6), (gpu, "selected_triangles", 0)):
            ok = obj[field]
            obj[field] = bad
            with self.assertRaises(ValueError, msg=field):
                proof.regional_draw(reply, args)
            obj[field] = ok
        for obj in (planet, gpu, gpu["planet"]):
            obj["package_requested"] = True
        with self.assertRaisesRegex(ValueError, "Missing requested"):
            proof.regional_draw(reply, args + ["--planet-package", "missing.region"])
        for obj in (planet, gpu, gpu["planet"]):
            obj.update(package_revision="b" * 64, objects=1)
        self.assertTrue(proof.regional_draw(reply, args + ["--planet-package", "known.region"])["copied"])
        for obj in (planet, gpu, gpu["planet"]):
            obj.update(package_requested=False, package_revision=None, objects=0)
        cut.update(requested=False, active=False, attached=False, leaves=0, submissions=0, evidence_owner=None)
        terrain.update(active=False, attached=False, indices=0, direct_indices=6, leaves=0, submissions=0)
        gpu.update(copied=False, header=[], selected_leaves=0, selected_triangles=0, submitted_draws=0,
                   command_slots=0, submitted_words_le_hex="", command_words_le_hex="", buffer_bytes=112,
                   readback_sha256=hashlib.sha256(bytes(112)).hexdigest())
        self.assertFalse(proof.regional_draw(reply, ["--play", "--planet", "--no-planet-clusters"])["copied"])
        terrain["direct_indices"] = 0
        with self.assertRaisesRegex(ValueError, "owner"):
            proof.regional_draw(reply)

    def test_lights_out_applies_only_to_the_explicit_still_control(self):
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        route = self.root / "street.json"
        route.write_text("[]")
        args = ["--shots", str(route), "--true-sources", "--scene-light-capture"]
        for i, enabled in enumerate((False, True, False)):
            folder = self.root / str(i)
            with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build"), \
                    patch.object(subprocess, "call", return_value=0) as launch:
                self.assertEqual(proof.execute(self.home, wrapper, self.repo, folder, args, lights_out=enabled), 0)
            inputs = json.loads((folder / "inputs.json").read_text())
            self.assertIs(inputs.get("lights_out", False), enabled)
            self.assertEqual(launch.call_args.kwargs["env"].get("EO_LAB_LIGHTS_OUT"), "1" if enabled else None)
        for wrong in (["--play"], ["--clip", *args[1:]], args[:-1], args + ["--no-true-sources"],
                      args + ["--no-scene-light-capture"], args[:2] + args[3:]):
            with self.assertRaisesRegex(ValueError, "lights-out"):
                proof.execute(self.home, wrapper, self.repo, self.root / "invalid", wrong, lights_out=True)

    def test_lumen_clip_diagnostics_require_explicit_scene_capture(self):
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        route = self.root / "route.json"
        route.write_text("[]")
        opt_in = ["--play-look", "--devlogs", "--scene-light-capture"]
        for i, switches in enumerate([opt_in, opt_in[:-1], opt_in[1:], opt_in + ["--no-devlogs"],
                                      opt_in + ["--no-scene-light-capture"], ["--play-look"]]):
            folder = self.root / str(i)
            args = ["--clip", str(route), *switches]
            with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build"), \
                    patch.object(subprocess, "call", return_value=0) as launch:
                self.assertEqual(proof.execute(self.home, wrapper, self.repo, folder, args), 0)
            inputs = json.loads((folder / "inputs.json").read_text())
            self.assertEqual(bool(inputs.get("lumen_clip_evidence")), i == 0)
            self.assertEqual(launch.call_args.kwargs["env"].get("EO_LUMEN_EVIDENCE"), "1" if i == 0 else None)

    def test_skin_clip_witness_is_scoped_to_diagnostic_walks(self):
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        route = self.root / "walk.json"
        required = ["--play-look", "--devlogs", "--scene-light-capture", "--cluster-view",
                    "--rt-scene-match", "--hero-locomotion"]
        walks = [{"player": {"steps": []}}]
        cases = [("--clip", required, walks, True),
                 ("--clip", required + ["--no-nanite-lod", "--no-posed-page-cull"], walks, True),
                 ("--shots", required, walks, False),
                 ("--clip", required, [], False),
                 ("--clip", required, walks + [{"name": "other"}], False)]
        for flag in required:
            cases.append(("--clip", [x for x in required if x != flag], walks, False))
            cases.append(("--clip", required + ["--no-" + flag[2:]], walks, False))
        for i, (mode, switches, plan, expected) in enumerate(cases):
            folder = self.root / str(i)
            route.write_text(json.dumps(plan))
            args = [mode, str(route), *switches]
            with self.subTest(args=args, plan=plan), patch.dict(os.environ, EO_RT_PLAYER_WITNESS="1"), \
                    patch.object(Path, "home", return_value=self.root), patch.object(proof, "build"), \
                    patch.object(subprocess, "call", return_value=0) as launch:
                self.assertEqual(proof.execute(self.home, wrapper, self.repo, folder, args), 0)
                inputs = json.loads((folder / "inputs.json").read_text())
                self.assertEqual(bool(inputs.get("skin_clip_evidence")), expected)
                self.assertEqual(launch.call_args.kwargs["env"].get("EO_RT_PLAYER_WITNESS"),
                                 "1" if expected else None)

    def test_sun_receivers_arm_only_explicit_raster_grid_controls(self):
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        route = self.root / "route.json"
        route.write_text("[]")
        args = ["--clip", str(route), "--play-look", "--devlogs", "--scene-light-capture", "--light-samples",
                "--rt-gi", "--no-restir-di", "--no-rt-shadows", "--no-dynamic-res",
                "--no-sun-clipmap", "--no-vsm-compact-receivers"]
        with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build"), \
                patch.object(subprocess, "call", return_value=0) as launch:
            for role in ("--virtual-shadow-maps", "--no-virtual-shadow-maps"):
                folder = self.root / role
                proof.execute(self.home, wrapper, self.repo, folder, args+[role], sun_receivers=True)
                meta = json.loads((folder / "inputs.json").read_text())
                env = launch.call_args.kwargs["env"]
                self.assertTrue(meta["sun_receivers"])
                self.assertEqual(env["EO_VSM_RECEIVER_EVIDENCE"], "1")
                path = folder / meta["clip_light_grid"]["path"]
                self.assertEqual(Path(env["EO_LIGHT_SAMPLES"]), path.resolve())
                self.assertEqual(len(json.loads(path.read_bytes())), 32)
            for i, extra in enumerate(([], ["--gi-contact"], ["--restir-di"], ["--sun-clipmap"],
                                       ["--vsm-compact-receivers"], ["--no-virtual-shadow-maps"])):
                bad = args + (["--virtual-shadow-maps"] + extra if extra else [])
                with self.assertRaisesRegex(ValueError, "sun-receivers"):
                    proof.execute(self.home, wrapper, self.repo, self.root / f"bad-sun-{i}", bad, sun_receivers=True)
            self.assertEqual(launch.call_count, 2)

    def test_clip_light_grid_is_pinned_and_exclusive_to_diagnostic_clips(self):
        from earth_perf import lumen_receipts, light_receipts
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        route = self.root / "route.json"
        route.write_text("[]")
        args = ["--clip", str(route), "--play-look", "--devlogs", "--scene-light-capture", "--light-samples"]
        folder = self.root / "grid"
        with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build"), \
                patch.object(subprocess, "call", return_value=0) as launch:
            self.assertEqual(proof.execute(self.home, wrapper, self.repo, folder, args, clip_light_grid=True), 0)
        self.assertNotIn("EO_VSM_RECEIVER_EVIDENCE", launch.call_args.kwargs["env"])
        path = Path(launch.call_args.kwargs["env"]["EO_LIGHT_SAMPLES"])
        meta = json.loads((folder / "inputs.json").read_text())
        self.assertEqual(path, (folder / meta["clip_light_grid"]["path"]).resolve())
        points = lumen_receipts.clip_grid(folder, meta)
        pixels = {tuple(light_receipts.address(q, (1920, 1080))) for q in points}
        self.assertEqual(len(pixels), 32)
        self.assertTrue(all(not (x % 2 or y % 2) for x, y in pixels))
        self.assertEqual(points[:4], [[.5, .5], [.5, .75], [.25, .75], [.75, .75]])
        lumen_receipts.check_grid(points, points)
        for wrong in (points[:4], points[::-1]):
            with self.assertRaisesRegex(ValueError, "coordinates"):
                lumen_receipts.check_grid(wrong, points)
        path.write_text("[]")
        with self.assertRaisesRegex(ValueError, "Changed clip light grid"):
            lumen_receipts.clip_grid(folder, meta)
        for i, invalid in enumerate((args[:-1], args + ["--no-devlogs"], ["--shots", *args[1:]])):
            with self.assertRaisesRegex(ValueError, "clip-light-grid"):
                proof.execute(self.home, wrapper, self.repo, self.root / f"bad-grid-{i}", invalid,
                              clip_light_grid=True)

    def test_clip_light_grid_freezes_prior_contact_pixels_and_keeps_the_most_frequent(self):
        from earth_perf import lumen_receipts
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        route = self.root / "route.json"
        route.write_text("[]")
        args = ["--clip", str(route), "--play-look", "--devlogs", "--scene-light-capture", "--light-samples"]
        prior = self.root / "prior.json"
        def frame(x):
            sample = dict(pixel=[x, 2], normal=[0, 1, 0], bent_normal=[.6, .8, 0], residual=.4,
                          relative_luma_loss=.2, blocker_normals=[[1, 0, 0], [0, 0, 1]],
                          before_luma=5., after_luma=4.)
            corners = dict(schema="eo-gi-contact-corners/1", corrected=1, bent=1, already_covered=0,
                           bent_and_darkened=1, sample=sample)
            c = dict(corrected=1, bent=1, already_covered=0, darkened=1, corners=corners)
            return dict(view=dict(size=[100, 10]), tasks={"P-L15": dict(state="measured", counters=c)})
        prior.write_text(json.dumps(dict(mode="clip", observations=[frame(i*2) for i in range(33)] + [frame(64)])))
        for switch in ("--gi-contact", "--no-gi-contact"):
            folder = self.root / switch
            with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build"), \
                    patch.object(subprocess, "call", return_value=0) as launch:
                self.assertEqual(proof.execute(self.home, wrapper, self.repo, folder, args+[switch],
                                               clip_light_grid=prior), 0)
            meta = json.loads((folder / "inputs.json").read_text())
            points = lumen_receipts.clip_grid(folder, meta)
            self.assertEqual(json.loads(Path(launch.call_args.kwargs["env"]["EO_LIGHT_SAMPLES"]).read_bytes()), points)
            self.assertEqual(points, [[.64, .2]] + [[i*2/100, .2] for i in range(31)])
            saved = folder / meta["clip_light_grid"]["contact_source"]["path"]
            self.assertEqual(saved.read_bytes(), prior.read_bytes())
        with self.assertRaisesRegex(ValueError, "explicit GI contact"):
            proof.execute(self.home, wrapper, self.repo, self.root / "no-switch", args, clip_light_grid=prior)
        prior.write_text(json.dumps(dict(mode="clip", observations=[frame(7)])))
        with self.assertRaisesRegex(ValueError, "source pixel"):
            proof.execute(self.home, wrapper, self.repo, self.root / "odd", args + ["--gi-contact"],
                          clip_light_grid=prior)

    def test_native_lamp_series_requires_a_private_fresh_history_choice_and_a_pinned_grid(self):
        from contextlib import nullcontext
        from earth_perf import lumen_receipts, task_feed
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        folder = self.root / "series"
        route = self.root / "lamps.json"
        lamp = dict(position=[2, 2, 1], candela=500, kelvin=3200, range=6)
        person = dict(position=[1, 0, 1], yaw=45, phase=0)
        moved = dict(position=[1.5, 0, 1], yaw=45, phase=.25)
        plan = dict(id="interior_lamp", lamp=lamp, steps=[
            dict(action="before", **person), dict(action="on", **person),
            dict(action="move", lamp_position=[3, 2, 1], **moved),
            dict(action="off", **moved), dict(action="remove", **moved), dict(action="restore")])
        route.write_text(json.dumps(plan))
        args = ["--play", "--no-smooth-time", "--devlogs", "--scene-light-capture", "--light-samples",
                "--restir-di", "--restir-ordered-proposals", "--restir-final-visibility",
                "--restir-split-direct", "--lamp-pick-fresh", "--lamp-shadow-history"]
        def run(args, **kwargs):
            return proof.execute(self.home, wrapper, self.repo, folder, args, lamp_series=route, **kwargs)
        for flags, settings in ((args, {}), (args[:-1], dict(editor_check=True)),
                                (args + ["--no-light-samples"], dict(editor_check=True)),
                                (args, dict(editor_check=True, atlas_check=True))):
            with self.assertRaisesRegex(ValueError, "lamp-series"):
                run(flags, **settings)
        def capture(cmd, cwd, env, out, report):
            self.assertEqual(env["EO_EDITOR_CHECK"], "1")
            self.assertEqual(env["EO_LAMP_SERIES"], "1")
            self.assertEqual(Path(env["EO_LIGHT_SAMPLES"]), (report / "capture/light-grid.json").resolve())
            meta = json.loads((report / "inputs.json").read_bytes())
            self.assertEqual(meta["lamp_series"], plan)
            self.assertEqual(lumen_receipts.clip_grid(report, meta), proof.CLIP_LIGHT_GRID)
            out.write("Earth live READY\n")
            return 0
        with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build"), \
                patch.object(proof, "editor_launch"), patch.object(proof, "editor_home", return_value=self.home), \
                patch.object(task_feed, "active", return_value=nullcontext()), \
                patch.object(proof, "play_report", side_effect=capture) as launch:
            self.assertEqual(run(args, editor_check=True), 0)
            launch.assert_called_once()

    def test_editor_mask_pair_pins_native_source_and_verifier_through_capture(self):
        from contextlib import nullcontext
        from earth_perf import editor_proof, task_feed

        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        seed = self.root / "clustered"
        args = ["--play", "--no-smooth-time", "--no-nanite-city"]
        commit = proof.revision(self.repo)
        for invalid in (dict(), dict(editor_check=True, atlas_check=True),
                        dict(editor_check=True, settings=self.root / "settings.json")):
            with self.assertRaisesRegex(ValueError, "mask-pair"):
                proof.execute(self.home, wrapper, self.repo, self.root / "bad", args, mask_pair=seed, **invalid)

        for case in ("valid", "changed_source", "missing_receipt"):
            report = self.root / case
            source = dict(mode="ordinary", source_commit=commit, receipt_sha256="a" * 64)

            def planner(folder, switches, revision):
                self.assertEqual((folder, switches, revision), (seed, args, commit))
                return source.copy()

            def capture(cmd, cwd, env, out, current):
                self.assertEqual((current, cwd), (report, self.repo / "native"))
                self.assertEqual(env["EO_EDITOR_CHECK"], "1")
                self.assertNotIn("--mask-pair", cmd)
                inputs = json.loads((report / "inputs.json").read_bytes())
                pair = inputs["mask_pair"]
                self.assertEqual(pair["source_commit"], commit)
                self.assertEqual(set(pair["verifier_sha256"]), {"editor_proof.py", "proof.py"})
                if case == "changed_source":
                    source["receipt_sha256"] = "b" * 64
                if case != "missing_receipt":
                    release.save_json(report / "editor-mask.json", dict(state="verified", mask_pair=pair))
                out.write("Earth live READY\n")
                return 0

            with self.subTest(case=case), patch.object(Path, "home", return_value=self.root), \
                    patch.object(proof, "build"), patch.object(proof, "editor_launch"), \
                    patch.object(proof, "editor_home", return_value=self.home), \
                    patch.object(editor_proof, "mask_pair_plan", side_effect=planner), \
                    patch.object(task_feed, "active", return_value=nullcontext()), \
                    patch.object(proof, "play_report", side_effect=capture):
                expected = (nullcontext() if case == "valid" else
                            self.assertRaisesRegex(ValueError, "changed" if case == "changed_source" else "receipt"))
                with expected:
                    self.assertEqual(proof.execute(self.home, wrapper, self.repo, report, args,
                                                  editor_check=True, mask_pair=seed), 0)

    def test_private_editor_keeps_the_preflight_binary_through_relink(self):
        import contextlib
        import errno

        binary = self.repo / "native/target/release/eo-app"
        binary.parent.mkdir(parents=True)
        for copies in (False, True):
            with self.subTest(copy_fallback=copies):
                binary.write_bytes(b"first build")
                binary.chmod(0o755)
                with contextlib.ExitStack() as first:
                    with patch.object(proof.subprocess, "run"), contextlib.ExitStack() as build:
                        if copies:
                            build.enter_context(patch.object(os, "link", side_effect=OSError(errno.ENOTSUP, "test")))
                        parser = proof.build(self.repo, first)
                    self.assertEqual(parser.name, "eo-app")
                    self.assertEqual(parser.samefile(binary), not copies)
                    binary.unlink()
                    self.assertEqual(parser.read_bytes(), b"first build")
                    binary.write_bytes(b"second build")
                    with self.assertRaisesRegex(RuntimeError, "refused"):
                        with contextlib.ExitStack() as second, patch.object(proof.subprocess, "run"):
                            other = proof.build(self.repo, second)
                            self.assertEqual(other.read_bytes(), b"second build")
                            self.assertEqual(parser.read_bytes(), b"first build")
                            self.assertTrue(os.access(parser, os.X_OK))
                            raise RuntimeError("refused")
                    self.assertFalse(other.exists())
                    self.assertTrue(parser.exists())
                self.assertFalse(parser.parent.exists())
                self.assertEqual(binary.read_bytes(), b"second build")

    def test_capture_pins_one_scoped_layer_and_detects_tampering(self):
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        layer = self.root / "edit.json"
        args = ["--clip", "input", "--settings-layer", str(layer)]
        for changed in [False, True]:
            layer.write_text("{}")
            report = self.root / str(changed)
            copy = report / "capture/settings-layer.json"
            def edit(root, lifetime):
                (copy if changed else layer).write_text("other")
            with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build", side_effect=edit), \
                    patch.object(subprocess, "call", return_value=0) as game:
                if changed:
                    with self.assertRaisesRegex(ValueError, "settings layer changed"):
                        proof.execute(self.home, wrapper, self.repo, report, args)
                    game.assert_not_called()
                else:
                    self.assertEqual(proof.execute(self.home, wrapper, self.repo, report, args), 0)
                    self.assertEqual(copy.read_text(), "{}")
                    self.assertIn(str(copy.resolve()), game.call_args.args[0])
                    self.assertNotIn(str(layer), game.call_args.args[0])

    def test_regional_play_uses_the_recorded_layer_and_rejects_edits(self):
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        layer = self.root / "paths.json"
        args = ["--play", "--planet", "--planet-clusters", "--devlogs", "--switch-report",
                "--settings-layer", str(layer)]
        original = b'{"schema":"eo-scoped-settings/1","at":{"world":{"geometry/footways.splines":0}}}'
        for changed in (False, True):
            layer.write_bytes(original)
            report = self.root / str(changed)
            copy = report / "capture/settings-layer.json"

            def edit(root, lifetime):
                (copy if changed else layer).write_bytes(b"{}")

            def ready(cmd, cwd, env, out, folder):
                print("Earth live READY", file=out)
                return 0

            with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build", side_effect=edit), \
                    patch.object(proof, "play_report", side_effect=ready) as game:
                if changed:
                    with self.assertRaisesRegex(ValueError, "settings layer changed"):
                        proof.execute(self.home, wrapper, self.repo, report, args)
                    game.assert_not_called()
                else:
                    self.assertEqual(proof.execute(self.home, wrapper, self.repo, report, args), 0)
                    inputs = json.loads((report / "inputs.json").read_bytes())
                    self.assertTrue(inputs["regional_camera"])
                    self.assertEqual(copy.read_bytes(), original)
                    self.assertEqual(inputs["layer"]["sha256"], hashlib.sha256(original).hexdigest())
                    self.assertIn(str(copy.resolve()), game.call_args.args[0])
                    self.assertNotIn(str(layer), game.call_args.args[0])
        with self.assertRaisesRegex(ValueError, "single settings layer"):
            proof.execute(self.home, wrapper, self.repo, self.root / "duplicate", args + args[-2:])

    def test_capture_detects_edits_to_its_recorded_copy_before_launch(self):
        self.make_repo()
        self.git("restore", "native/input")
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        report = self.root / "proof"
        def edit(root, lifetime):
            (report / "capture/clip.json").write_text("other")
        with patch.object(proof, "build", side_effect=edit), patch.object(subprocess, "call") as game:
            with self.assertRaisesRegex(ValueError, "camera plan changed"):
                proof.execute(self.home, wrapper, self.repo, report, ["--clip", "input"])
            game.assert_not_called()

    def test_play_report_reads_only_the_private_renderer_and_requires_a_frame(self):
        live = self.root / "private"
        env = dict(os.environ, EO_LIVE_DIR=str(live))
        renderer = {"activation": {"tested": {"resolved": True}}}
        def run(text):
            cmd = [sys.executable, "-I", "-c", f"print({text!r})"]
            with (self.root / "result.log").open("w") as out:
                return proof.play_report(cmd, self.root, env, out, self.root)

        with patch.object(proof.game, "request", return_value={
                "revision": "test", "rendering": renderer, "unrelated": "private"}) as ask:
            with self.assertRaisesRegex(ValueError, "No playable frame"):
                run("waiting for Earth live READY")
            ask.assert_not_called()
            self.assertEqual(run("Earth live READY\nEarth live READY"), 0)
            self.assertEqual(ask.call_count, 2)
            actor = ask.call_args_list[0].args[1]
            # The game's Live::touch accepts precisely 32 ASCII hex digits.
            self.assertRegex(actor, r"^[a-f0-9]{32}\Z")
            for call, name in zip(ask.call_args_list, ("earth_features", "earth_status")):
                self.assertEqual(call.args, (live, actor, name, {}))
                self.assertEqual(json.loads((self.root / f"{name}.json").read_text()),
                                 {"revision": "test", "rendering": renderer})
            self.assertEqual(run("Earth live READY"), 0)
            self.assertNotEqual(actor, ask.call_args.args[1])
            ask.return_value = {"rendering": {}}
            with self.assertRaisesRegex(ValueError, "did not report a renderer"):
                run("Earth live READY")
            for failed in ("agents: renderer failed:", "props: renderer failed:", "Earth live proof failed:"):
                ask.return_value = {"revision": "test", "rendering": renderer}
                with self.assertRaisesRegex(ValueError, "renderer startup failed"):
                    run(f"Earth live READY\n{failed} Validation Error")

    def test_play_keeps_streaming_and_resident_readings_separate(self):
        def reply(frame, props):
            stream = {"props": {"enabled": True, "settled": props}}
            return {"revision": "scene", "presented_revision": "scene", "presented_frame": frame,
                    "rendering": {"city_stream": stream}, "camera": "private"}

        stopped = Mock()
        stopped.wait.return_value = False
        incoming = [reply(1, False), reply(3, False), reply(150, True), reply(153, True)]
        with patch.object(proof.game, "request", side_effect=incoming) as ask:
            proof.inspect_play(self.root / "private", self.root, stopped, 16)
            self.assertEqual(ask.call_count, 4)
            self.assertEqual(len({c.args[1] for c in ask.call_args_list}), 1)
            stopped.wait.assert_called_once()
        for file, frame in [("startup/earth_features", 1), ("startup/earth_status", 3),
                            ("earth_features", 150), ("earth_status", 153)]:
            row = json.loads((self.root / f"{file}.json").read_text())
            self.assertEqual(row["presented_frame"], frame)
            self.assertNotIn("camera", row)
        with patch.object(proof.game, "request", return_value=reply(160, True)) as ask:
            proof.inspect_play(self.root / "private", self.root, stopped, 16)
            self.assertEqual(ask.call_count, 2)
            stopped.wait.assert_called_once()

    def test_play_pairs_survey_and_status_on_one_presented_frame(self):
        hello = {"paired_renderer_status": True, "revision": "previous", "rendering": {"unrelated": True}}
        def reply(frame, settled):
            return dict(revision="a-3", presented_revision="a-3", presented_frame=frame,
                        rendering={"city_stream": dict(presented_frame=frame, props=dict(enabled=True, settled=settled))},
                        feature_rendering={"activation": {"revision": "a-3"}}, camera="private")
        stopped = Mock()
        stopped.wait.return_value = False
        with patch.object(proof.game, "request", side_effect=[hello, reply(8, False), reply(222, True)]) as ask:
            proof.inspect_play(self.root / "private", self.root, stopped, 16)
            self.assertEqual([c.args[2:] for c in ask.call_args_list], [
                ("earth_features", {}), ("earth_status", {"include_features": True}),
                ("earth_status", {"include_features": True})])
        for path, frame in [(self.root / "startup", 8), (self.root, 222)]:
            for name, key in [("earth_features", "feature_rendering"), ("earth_status", "rendering")]:
                row = json.loads((path / f"{name}.json").read_text())
                self.assertEqual(row["presented_frame"], frame)
                self.assertEqual(row["presented_revision"], "a-3")
                self.assertEqual(row["rendering"], reply(frame, frame == 222)[key])
                self.assertNotIn("camera", row)

    @staticmethod
    def clock_replies():
        def sample(rev, frame, settled):
            stream = dict(presented_frame=frame, props=dict(enabled=True, settled=settled))
            return dict(revision=rev, presented_revision=rev, presented_frame=frame,
                        rendering=dict(city_stream=stream), feature_rendering={"activation": {"revision": rev}})
        events = [dict(id=i, actor="game", kind="external", fields=["hour"]) for i in (1, 2, 3)]
        return [dict(paired_renderer_status=True), sample("abc-1", 12, False), sample("abc-2", 125, True),
                dict(revision="abc-3", gap=False, events=events, next=3)]

    def test_play_allows_verified_hour_progress_only_between_paired_samples(self):
        stopped = Mock()
        stopped.wait.return_value = False
        with patch.object(proof.game, "request", side_effect=self.clock_replies()) as ask:
            proof.inspect_play(self.root, self.root, stopped, 16, allow_clock=True)
        self.assertEqual(ask.call_args.args[2:], ("earth_events", {"after": 0}))
        self.assertEqual(len({c.args[1] for c in ask.call_args_list}), 1)
        self.assertEqual(json.loads((self.root / "clock.json").read_text()),
                         dict(first="abc-1", last="abc-2", verified_through=3, automatic_hour_updates=1))
        for folder, rev, frame in [(self.root / "startup", "abc-1", 12), (self.root, "abc-2", 125)]:
            for name in ("earth_features", "earth_status"):
                row = json.loads((folder / f"{name}.json").read_text())
                self.assertEqual((row["revision"], row["presented_revision"], row["presented_frame"]),
                                 (rev, rev, frame))

    def test_play_report_keeps_the_fixed_clock_strict(self):
        env = dict(os.environ, EO_LIVE_DIR=str(self.root / "private"), EO_LIVE_TEST_SECONDS="16")
        cmd = [sys.executable, "-I", "-c", "print('Earth live READY')"]
        for flags, allowed in [([], True), (["--no-smooth-time"], False)]:
            with patch.object(proof, "inspect_play") as inspect, (self.root / "result.log").open("w") as out:
                self.assertEqual(proof.play_report(cmd + flags, self.root, env, out, self.root), 0)
                inspect.assert_called_once()
                self.assertIs(inspect.call_args.kwargs["allow_clock"], allowed)

    def test_play_fixed_clock_rejects_even_verified_hour_progress(self):
        stopped = Mock()
        stopped.wait.return_value = False
        with patch.object(proof.game, "request", side_effect=self.clock_replies()):
            with self.assertRaisesRegex(ValueError, "changed scene revision"):
                proof.inspect_play(self.root, self.root, stopped, 16, allow_clock=False)
        self.assertFalse((self.root / "clock.json").exists())
        self.assertFalse((self.root / "earth_status.json").exists())

    def test_clock_proof_rejects_edits_relaunches_gaps_and_unpaired_samples(self):
        _, first, last, log = self.clock_replies()
        first["same_frame"] = last["same_frame"] = True
        def reject(a=first, b=last, history=log):
            with patch.object(proof.game, "request", return_value=history):
                with self.assertRaisesRegex(ValueError, "changed scene revision"):
                    proof.clock_history(self.root, "test", a, b)
        reject(a=dict(first, same_frame=False))
        reject(b=dict(last, same_frame=False))
        reject(b=dict(last, presented_frame=12))
        for rev in ("def-2", "abc-1", "abc-0", "abc-02", "abc", "other"):
            reject(b=dict(last, revision=rev))
        for change in [dict(revision="def-3"), dict(gap=True), dict(gap=0), dict(next=4),
                       dict(next=True), dict(events=None), dict(events=log["events"][1:]),
                       dict(next=1, revision="abc-1", events=log["events"][:1])]:
            reject(history=dict(log, **change))
        for index in range(3):
            for change in [dict(actor="editor"), dict(kind="apply"), dict(id=True),
                           dict(id=0), dict(id=4), dict(fields=["hour", "fog"]), dict(fields=[])]:
                events = log["events"].copy()
                events[index] = dict(events[index], **change)
                reject(history=dict(log, events=events))

    def test_paired_sample_checks_the_requested_agent_pipeline(self):
        activation = dict(revision="a-3", features={"agents": {"resolved": True}})
        reply = dict(revision="a-3", presented_revision="a-3", presented_frame=4,
                     rendering={"agents": {"pipeline": "full"}},
                     feature_rendering={"agents": {"pipeline": "full"}, "activation": activation})
        with patch.object(proof.game, "request", return_value=reply):
            self.assertEqual(proof.paired_sample(self.root, "test")["earth_status"]["presented_frame"], 4)
            for view in ("rendering", "feature_rendering"):
                for bad in (None, {"pipeline": "compact"}):
                    reply[view]["agents"] = bad
                    with self.assertRaisesRegex(ValueError, "full agent renderer"):
                        proof.paired_sample(self.root, "test")
                reply[view]["agents"] = {"pipeline": "full"}
            activation["features"]["agents"]["resolved"] = False
            reply["rendering"]["agents"] = reply["feature_rendering"]["agents"] = None
            self.assertIsNone(proof.paired_sample(self.root, "test")["earth_status"]["rendering"]["agents"])

    def test_paired_sample_never_falls_back_on_missing_or_stale_data(self):
        hello = {"paired_renderer_status": True, "rendering": {"gpu": True}, "revision": "a-1"}
        good = dict(revision="a-1", presented_revision="a-1", presented_frame=2,
                    rendering={"city_stream": {"presented_frame": 2}},
                    feature_rendering={"activation": {"revision": "a-1"}})
        for change in [dict(presented_revision="a-2"), dict(presented_frame=True), dict(presented_frame=0),
                       dict(rendering={"city_stream": {"presented_frame": 1}}), dict(feature_rendering=None),
                       dict(feature_rendering={"activation": {"revision": "a-2"}}), dict(rendering={})]:
            with patch.object(proof.game, "request", side_effect=[hello, dict(good, **change)]):
                with self.assertRaises(ValueError):
                    proof.inspect_play(self.root, self.root, Mock(), 16)
                self.assertFalse((self.root / "earth_status.json").exists())

    def test_play_rejects_a_stale_frame_or_two_different_revisions(self):
        a = {"revision": "a", "presented_revision": "a", "rendering": {"gpu": True}}
        for b in [dict(a, presented_revision="b"), dict(a, revision="b", presented_revision="b")]:
            with patch.object(proof.game, "request", side_effect=[a, b]):
                with self.assertRaisesRegex(ValueError, "presented revision"):
                    proof.inspect_play(self.root, self.root, Mock(), 16)
                self.assertFalse((self.root / "earth_features.json").exists())

    def test_play_cannot_relabel_another_scene_as_finished_streaming(self):
        first = {"revision": "first", "rendering": {"city_stream": {"props": {"enabled": True}}}}
        later = dict(first, revision="later")
        stopped = Mock()
        stopped.wait.return_value = False
        with patch.object(proof.game, "request", side_effect=[first, first, later, later]):
            with self.assertRaisesRegex(ValueError, "changed scene revision"):
                proof.inspect_play(self.root, self.root, stopped, 16)
            self.assertTrue((self.root / "startup/earth_status.json").exists())
            self.assertFalse((self.root / "earth_status.json").exists())

    def test_manual_proof_rejects_local_edits_drift_and_missing_frames(self):
        self.make_repo()
        wrapper = self.root / "run-eo.sh"
        wrapper.touch()
        with patch.object(Path, "home", return_value=self.root), patch.object(proof, "build") as build, \
                patch.object(subprocess, "call", return_value=0) as game:
            with self.assertRaisesRegex(ValueError, "clean worktree"):
                proof.execute(self.home, wrapper, self.repo, self.root / "dirty", ["--bench"])
            self.git("restore", "native/input")
            build.side_effect = lambda r, lifetime: (r / "native/input").write_text("changed during build")
            with self.assertRaisesRegex(ValueError, "clean worktree"):
                proof.execute(self.home, wrapper, self.repo, self.root / "changed", ["--bench"])
            game.assert_not_called()
            self.git("restore", "native/input")
            build.side_effect = None
            with self.assertRaisesRegex(ValueError, "No playable frame"):
                proof.execute(self.home, wrapper, self.repo, self.root / "failed", ["--play"])
            self.assertFalse(release.active_tick(self.home))

    def test_one_checkout_for_both_sides_then_none_and_cache_survives(self):
        bot, base = self.make_repo()
        owner = release.REPO.split("/")[0]
        pr = dict(number=1, headRefOid=self.git("rev-parse", "HEAD"), isCrossRepository=False,
                  baseRefName="main", author=dict(login=owner), headRepositoryOwner=dict(login=owner),
                  headRepository=dict(nameWithOwner=release.REPO))
        bot.gh = Mock()
        bot.gh.open_prs.return_value = [pr]
        bot.gh.pr.return_value = dict(pr, state="OPEN")
        bot.gh.upsert_comment.return_value = 42
        bot._machine = "test"
        self.git("update-ref", "refs/bench-bot/main", base)
        bot.fetch = Mock(side_effect=[base, pr["headRefOid"]])
        bot.nightly = Mock()
        bot.compare = Mock(return_value=("table", "tool"))
        script = self.home / "fake_gpu.py"
        script.write_text("""
import json, os, sys
from pathlib import Path
def arg(flag):
    return sys.argv[sys.argv.index(flag) + 1]
assert os.environ["EO_RUN_FINAL"] == "1" and os.environ["EO_RUN_PRIORITY"] == "low"
assert Path(os.environ["EO_REPO_ROOT"]) == Path.cwd().parent
assert Path("../external/asset").read_text() == "asset"
assert Path("input").read_text() == ("main" if arg("--label").startswith("main") else "pr")
budget = dict.fromkeys(("median_verdict", "p95_verdict", "max_verdict"), "PASS")
result = dict(settings=dict(width=1920, height=1080),
              segments=[dict(name=name, budget=budget) for name in arg("--segments").split(",")])
Path(arg("--out"), "bench-test.json").write_text(json.dumps(result))
""")
        bot.build = Mock(return_value=script)
        self.assertEqual(bot.tick(), 0)
        self.assertEqual(bot.pr_state(1)["shas"][pr["headRefOid"]]["status"], "done")
        self.assertEqual([c.args[1] for c in bot.build.call_args_list], ["main", "pr"])
        self.assertEqual(len({c.args[0] for c in bot.build.call_args_list}), 1)
        self.assertEqual(self.git("worktree", "list", "--porcelain").count("worktree "), 1)
        self.assertEqual((self.repo / "native/input").read_text(), "local edits")
        self.assertEqual((self.repo / "external/asset").read_text(), "asset")
        self.assertEqual(len(bot.compare.call_args.args[0]), 2)
        self.assertEqual(len(bot.compare.call_args.args[1]), 2)
        with bot.profile("1080p", release.STANDARD_PATHS):
            self.assertIsNotNone(bot.cached_baseline(base)[1])
        self.assertNotIn("EO_RUN_FINAL", release.run_env({"EO_RUN_FINAL": "1"}, self.repo))

    def test_failed_tick_releases_clean_checkout_but_preserves_unexpected_edits(self):
        bot, base = self.make_repo()

        def interrupted():
            bot.worktree(base)
            raise release.Paused()

        bot.plan = interrupted
        with self.assertRaises(release.Paused):
            bot.tick()
        self.assertEqual(self.git("worktree", "list", "--porcelain").count("worktree "), 1)
        wt = bot.worktree(base)
        (wt / "notes").write_text("keep")
        with self.assertRaises(release.BotError):
            bot.worktree(base)
        with self.assertRaises(release.BotError):
            bot.cleanup()
        self.assertEqual((wt / "notes").read_text(), "keep")

"""Live rebuild handoff, including failure recovery, without a second game."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import earth_perf_mcp as mcp
from earth_perf import ab, discovery, game, hot, monitor, restart, sync

RUST = "native/eo-render/src/lib.rs"
SKY = "native/eo-render/src/sky.wgsl"
OK = subprocess.CompletedProcess([], 0)
PLAYER = dict(feet=[1, 2, 3], yaw=1.2, pitch=.1, mode="OnFoot")


class Restarts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.state = self.home / "sync"
        self.tree = self.state / "engine"
        self.source = self.tree / "native"
        self.program = hot.program(self.source)
        self.program.parent.mkdir(parents=True)
        (self.tree / RUST).parent.mkdir(parents=True)
        (self.tree / RUST).write_bytes(b"old")
        (self.tree / SKY).write_bytes(b"sky")
        self.host = game.Supervisor(self.home, self.program, [], {}, False)
        self.host.proc = Mock(pid=os.getpid())
        self.host.proc.poll.return_value = None
        (self.home / "ab").mkdir()
        self.launch("one")
        self.scene = dict(player=PLAYER, camera={"forward": [0, 0, -1]}, values={
            "paused": True, "hour": 18.5, "weather": "rain", "fov": 68,
            "object.demo": {"asset": "vehicle/sedan", "position": [7, 8, 9]},
            "light.lamp": {"position": [1, 3, 2], "candela": 120, "kelvin": 3000, "range": 12},
        }, revision="before")

    def test_restore_waits_for_the_props_before_placing_plants(self):
        plant = {"asset": "plant/street-oak", "position": [1, 0, 2]}
        snap = dict(self.scene, values={"object.oak": plant})
        loading = dict(revision="r0", values={}, plants=0, player=PLAYER)
        ready = dict(loading, plants=12)
        restored = dict(ready, values={"object.oak": plant})
        replies = iter([loading, loading, ready, {"revision": "r1"}, {}, restored])
        asked = []
        self.host.ask = lambda name, args, timeout: (asked.append(name), next(replies))[1]
        with patch.object(game.time, "sleep"), patch.object(hot, "ready", return_value=True):
            self.host.restore(snap)
        self.assertEqual(asked, ["earth_status"] * 3 + ["earth_apply", "earth_frame", "earth_status"])

    def launch(self, value):
        self.host.launch = value
        sync.save(self.home / "launch.json", dict(launch=value, supervised=True, sync_restart=True,
                                                  supervisor_pid=os.getpid(), pid=os.getpid()))
        sync.save(self.home / "ab/status.json", dict(host="live game", state="idle", job=None,
                                                     source=str(self.source), pid=os.getpid()))

    def test_render_restart_resolves_only_advertised_controls(self):
        features = {"rendering": {"options": {
            "lighting.rt_reflect": {"control": "launch", "switches": ["--rt-reflect", "--no-rt-reflect"]},
            "rail_lighting": {"control": "live"},
            "internal": {"control": "derived"},
            "lighting.probe_grid": {"control":"launch", "switches":["--probe-grid", "--no-probe-grid"], "level": 2},
        }, "launch_switches": {"rail-cabin": {"control":"launch", "switches":["--rail-cabin", "--no-rail-cabin"]}}}}
        switches, live = game.render_plan(features, {"lighting.rt_reflect": True, "rail_lighting": False, "lighting.probe_grid": True})
        self.assertEqual(switches, {("--rt-reflect", "--no-rt-reflect"): "--rt-reflect"})
        self.assertEqual(live, {"rail_lighting": False})
        self.assertEqual(game.render_plan(features, {"rail-cabin": True})[0], {("--rail-cabin", "--no-rail-cabin"): "--rail-cabin"})
        for flags in ({"unknown": True}, {"internal": True}, {"rail_lighting": "on"}):
            with self.assertRaises(ValueError):
                game.render_plan(features, flags)

    def test_render_restart_preserves_scene_and_checks_actual_options(self):
        options = {
            "lighting.rt_reflect": {"control": "launch", "switches": ["--rt-reflect", "--no-rt-reflect"], "configured": True},
            "rail_lighting": {"control": "live", "configured": True},
        }
        features = {"rendering": {"options": options, "agents": {"pipeline": "full"}}}
        self.host.command = [str(self.program), "--play", "--play-look", "--probe-grid", "2", "--no-rt-reflect"]
        self.host.env = {"EO_COMPACT_AGENT_PIPELINES": "1"}
        snap = game.save_scene(self.home, self.scene)
        with patch.object(self.host, "ask", return_value=features), patch.object(self.host, "save", return_value=snap), patch.object(self.host, "swap") as swap:
            result = self.host.configure_rendering({"launch": "one", "actor": "player", "request_id": "ui1",
                                                    "render_flags": {"lighting.rt_reflect": True, "rail_lighting": True}, "require_full": True})
        receipt = json.loads((self.home / "rendering-result.json").read_text())
        self.assertEqual((receipt["request_id"], receipt["actor"]), ("ui1", "player"))
        self.assertEqual(result["state"], "applied")
        self.assertIn("--rt-reflect", self.host.command)
        self.assertEqual(self.host.command[-1], "--rt-reflect")
        self.assertEqual(self.host.command[3:5], ["--probe-grid", "2"])
        self.assertEqual(self.host.env["EO_REQUIRE_FULL_AGENT_PIPELINES"], "1")
        self.assertNotIn("EO_COMPACT_AGENT_PIPELINES", self.host.env)
        self.assertEqual(swap.call_args.args[1]["values"], {**snap["values"], "rail_lighting": True})

    def test_render_restart_waits_for_pending_full_pipeline(self):
        self.host.command = [str(self.program), "--play"]
        self.host.env = {"EO_REQUIRE_FULL_AGENT_PIPELINES": "1"}
        options = {"rail_lighting": {"control": "live", "configured": True}}
        pending = {"rendering": {"options": options, "agents": None}}
        ready = {"rendering": {"options": options, "agents": {"pipeline": "full"}}}
        snap = game.save_scene(self.home, self.scene)
        clock = [0.0]

        def sleep(seconds):
            self.assertTrue((self.home / "ab/hold").exists())
            self.assertEqual(self.host.env["EO_REQUIRE_FULL_AGENT_PIPELINES"], "1")
            clock[0] += seconds

        with patch.object(self.host, "ask", side_effect=[ready, pending, pending, ready]) as ask, \
             patch.object(self.host, "save", return_value=snap), patch.object(self.host, "swap") as swap, \
             patch.object(game.time, "monotonic", side_effect=lambda: clock[0]), \
             patch.object(game.time, "sleep", side_effect=sleep) as pause:
            result = self.host.configure_rendering({"launch": "one", "render_flags": {"rail_lighting": True}, "require_full": True})
        self.assertEqual(result["state"], "applied")
        self.assertEqual(swap.call_count, 1)
        self.assertEqual(swap.call_args.args[1]["values"], {**snap["values"], "rail_lighting": True})
        self.assertEqual([c.args[2] for c in ask.call_args_list[1:]], [330.0, 329.0, 328.0])
        self.assertEqual([c.args[0] for c in pause.call_args_list], [1.0, 1.0])
        self.assertFalse((self.home / "ab/hold").exists())

    def test_render_restart_rolls_back_attachment_timeout(self):
        self.host.command = [str(self.program), "--play"]
        self.host.env = {"EO_REQUIRE_FULL_AGENT_PIPELINES": "1"}
        old = list(self.host.command)
        old_env = dict(self.host.env)
        pending = {"rendering": {"options": {}, "agents": None}}
        snap = game.save_scene(self.home, self.scene)
        clock = [0.0]

        def sleep(seconds):
            self.assertTrue((self.home / "ab/hold").exists())
            clock[0] += seconds

        with patch.object(self.host, "ask", return_value=pending) as ask, \
             patch.object(self.host, "save", return_value=snap), patch.object(self.host, "swap"), \
             patch.object(self.host, "stop") as stop, patch.object(self.host, "start") as start, \
             patch.object(self.host, "restore") as restore, patch.object(game, "FULL_AGENT_ATTACH_WAIT_S", 2.0), \
             patch.object(game.time, "monotonic", side_effect=lambda: clock[0]), \
             patch.object(game.time, "sleep", side_effect=sleep) as pause:
            result = self.host.configure_rendering({"launch": "one", "render_flags": {}, "require_full": True})
        self.assertEqual(result["state"], "rejected")
        self.assertIn("did not attach before the deadline", result["error"])
        self.assertEqual([c.args[2] for c in ask.call_args_list[1:]], [2.0, 1.0])
        self.assertEqual([c.args[0] for c in pause.call_args_list], [1.0, 1.0])
        self.assertEqual(self.host.command, old)
        self.assertEqual(self.host.env, old_env)
        stop.assert_called_once_with()
        start.assert_called_once_with(resume=True)
        restore.assert_called_once_with(snap)
        self.assertFalse((self.home / "ab/hold").exists())

    def test_required_full_wait_rejects_late_reply(self):
        clock = [0.0]
        ready = {"rendering": {"options": {}, "agents": {"pipeline": "full"}}}

        def ask(*_):
            clock[0] = 2.0
            return ready

        with patch.object(self.host, "ask", side_effect=ask), \
             patch.object(game, "FULL_AGENT_ATTACH_WAIT_S", 2.0), \
             patch.object(game.time, "monotonic", side_effect=lambda: clock[0]), \
             patch.object(game.time, "sleep") as pause:
            with self.assertRaisesRegex(ValueError, "did not attach before the deadline"):
                self.host.restarted_rendering(True)
        pause.assert_not_called()

    def test_required_full_wait_stops_on_restarted_game_exit(self):
        pending = {"rendering": {"options": {}, "agents": None}}
        self.host.proc.poll.side_effect = [None, None, 0]
        with patch.object(self.host, "ask", return_value=pending) as ask, \
             patch.object(game.time, "sleep") as pause:
            with self.assertRaisesRegex(ValueError, "the restarted game exited"):
                self.host.restarted_rendering(True)
        ask.assert_called_once()
        pause.assert_called_once_with(1.0)

    def test_render_restart_does_not_wait_for_optional_agents(self):
        self.host.command = [str(self.program), "--play"]
        self.host.env = {"EO_REQUIRE_FULL_AGENT_PIPELINES": "1"}
        pending = {"rendering": {"options": {}, "agents": None}}
        snap = game.save_scene(self.home, self.scene)
        with patch.object(self.host, "ask", return_value=pending) as ask, \
             patch.object(self.host, "save", return_value=snap), patch.object(self.host, "swap") as swap, \
             patch.object(game.time, "sleep") as pause:
            result = self.host.configure_rendering({"launch": "one", "render_flags": {}, "require_full": False})
        self.assertEqual(result["state"], "applied")
        self.assertNotIn("EO_REQUIRE_FULL_AGENT_PIPELINES", self.host.env)
        self.assertEqual([c.args[2] for c in ask.call_args_list], [330, 10])
        swap.assert_called_once()
        pause.assert_not_called()

    def check_attachment_rollback(self, reply, *, exited=False):
        pair = ("--rt-reflect", "--no-rt-reflect")
        self.host.launch = "one"
        self.host.command = [str(self.program), "--play", pair[1]]
        self.host.render_overrides = {pair: pair[1]}
        self.host.env = {"EO_COMPACT_AGENT_PIPELINES": "1"}
        original = list(self.host.command), dict(self.host.env), dict(self.host.render_overrides)
        snap = game.save_scene(self.home, self.scene)
        before = {"rendering": {"options": {
            "lighting.rt_reflect": {"control": "launch", "switches": list(pair)}
        }}}

        def swapped(*_):
            self.host.launch = "candidate"
            self.assertEqual(self.host.command[-1], pair[0])
            self.assertEqual(self.host.env.get("EO_REQUIRE_FULL_AGENT_PIPELINES"), "1")

        def recovered(*, resume):
            self.assertTrue(resume)
            self.assertEqual((self.host.command, self.host.env, self.host.render_overrides), original)
            self.host.launch = "recovered"

        if exited:
            # Alive before ask, exited by the time the full reply arrives.
            self.host.proc.poll.side_effect = [None, 0, 0]
        with patch.object(self.host, "ask", side_effect=[before, reply]) as ask, \
             patch.object(self.host, "save", return_value=snap), \
             patch.object(self.host, "swap", side_effect=swapped) as swap, \
             patch.object(self.host, "stop") as stop, \
             patch.object(self.host, "start", side_effect=recovered) as start, \
             patch.object(self.host, "restore") as restore, \
             patch.object(game.time, "sleep", side_effect=AssertionError("only explicit null may wait")):
            result = self.host.configure_rendering({"launch": "one", "require_full": True,
                                                    "render_flags": {"lighting.rt_reflect": True}})
        self.assertEqual(result["state"], "rejected")
        self.assertIn("The full agent pipeline did not attach", result["error"])
        self.assertEqual(result["launch"], "recovered")
        self.assertEqual(ask.call_count, 2)
        swap.assert_called_once()
        if exited:
            stop.assert_not_called()
        else:
            stop.assert_called_once_with()
        start.assert_called_once_with(resume=True)
        restore.assert_called_once_with(snap)
        self.assertFalse((self.home / "ab/hold").exists())

    def test_required_full_rolls_back_malformed_or_contradictory_reply(self):
        full = {"pipeline": "full"}
        options = {"lighting.rt_reflect": {"configured": True}}
        for bad in (None, [], {}, TypeError("bad transport record"),
                    {"rendering": None}, {"rendering": []}, {"rendering": {"options": options}},
                    {"rendering": {"agents": full, "options": None}},
                    {"rendering": {"agents": full, "options": {"lighting.rt_reflect": False}}},
                    {"rendering": {"agents": full, "options": options, "launch_switches": []}},
                    {"rendering": {"agents": [], "options": options}},
                    {"rendering": {"agents": {}, "options": options}},
                    {"rendering": {"agents": {**full, "fallback_reason": "reduced"}, "options": options}}):
            with self.subTest(reply=bad):
                self.check_attachment_rollback(bad)

    def test_required_full_rolls_back_exit_during_ready_reply(self):
        self.check_attachment_rollback({"rendering": {
            "agents": {"pipeline": "full", "fallback_reason": None},
            "options": {"lighting.rt_reflect": {"configured": True}},
        }}, exited=True)

    def test_render_restart_rolls_back_reduced_pipeline(self):
        self.host.command = [str(self.program), "--play"]
        old = list(self.host.command)
        features = {"rendering": {"options": {}, "agents": {"pipeline": "compact"}}}
        snap = game.save_scene(self.home, self.scene)
        with patch.object(self.host, "ask", return_value=features), patch.object(self.host, "save", return_value=snap), patch.object(self.host, "swap"), patch.object(self.host, "stop"), patch.object(self.host, "start") as start, patch.object(self.host, "restore") as restore, patch.object(game.time, "sleep") as pause:
            result = self.host.configure_rendering({"launch": "one", "render_flags": {}, "require_full": True})
        self.assertEqual(result["state"], "rejected")
        pause.assert_not_called()
        self.assertEqual(self.host.command, old)
        start.assert_called_once_with(resume=True)
        restore.assert_called_once_with(snap)

    def test_recreate_missing_objects_lights_and_more_than_one_batch(self):
        snap = game.save_scene(self.home, self.scene, True)
        self.scene["values"].update({f"object.test{i}": {"x": i} for i in range(90)})
        values, revisions, frames = {"hour": 8}, [], []

        def ask(name, args, _):
            if name == "earth_assets":
                return {"assets": ["vehicle/sedan"]}
            if name == "earth_apply":
                self.assertEqual(args["revision"], f"r{len(revisions)}")
                self.assertLessEqual(len(args["changes"]), 64)
                revisions.append(args["revision"])
                values.update(args["changes"])
            elif name == "earth_frame":
                frames.append(len(values))
            return dict(values=values, revision=f"r{len(revisions)}", player=PLAYER)

        with patch.object(self.host, "ask", ask), patch.object(hot, "ready", return_value=True):
            restored, changed = self.host.restore(snap)
        self.assertEqual(restored["values"], self.scene["values"])
        self.assertEqual(len(revisions), 2)
        self.assertEqual(frames, [changed])
        self.assertEqual(snap["player"], PLAYER)

    def test_a_planter_is_restored_before_the_plant_on_it(self):
        flower = {"asset": "plant/sword-fern", "position": [0, 0, 0], "on": "pot"}
        values = {"object.a-flower": flower, "object.pot": {"asset": "planter/glazed-pot", "position": [1, 0, 2]}}
        values.update({f"object.m{i:02}": {"x": i} for i in range(70)})
        live = {}

        def ask(name, args, _):
            if name == "earth_apply":
                after = dict(live, **args["changes"])
                for v in args["changes"].values():
                    self.assertTrue(not v.get("on") or f"object.{v['on']}" in after, "planter not there yet")
                live.update(args["changes"])
            return dict(values=dict(live), revision="r", plants=12, player=PLAYER)

        with patch.object(self.host, "ask", ask), patch.object(hot, "ready", return_value=True):
            self.host.restore(dict(self.scene, values=values))
        self.assertEqual(live, values)

    def test_restore_waits_for_saved_object_assets(self):
        snap = game.save_scene(self.home, self.scene, True)
        values, requests = {}, []
        responses = iter([[], ["vehicle/sedan"]])

        def ask(name, args, _):
            requests.append(name)
            if name == "earth_assets":
                self.assertEqual(args, {"prefix": "vehicle/sedan"})
                return {"assets": next(responses)}
            if name == "earth_apply":
                self.assertEqual(requests.count("earth_assets"), 2)
                values.update(args["changes"])
            return dict(values=values, revision="r", player=PLAYER)

        with patch.object(self.host, "ask", ask), patch.object(game.time, "sleep"), patch.object(hot, "ready", return_value=True):
            restored, _ = self.host.restore(snap)
        self.assertEqual(restored["values"], snap["values"])

    def test_restored_frame_must_match_the_scene_and_pose(self):
        snap = game.save_scene(self.home, self.scene, True)
        game.verify_scene(snap, dict(self.scene, values=dict(self.scene["values"], hour=18.5001)))
        game.verify_scene(dict(snap, values={"hour": 23.999}), dict(self.scene, values={"hour": 0.001}))
        for change in (dict(values=dict(self.scene["values"], weather="clear")),
                       dict(values=dict(self.scene["values"], hour=12)),
                       dict(player=dict(PLAYER, feet=[0, 0, 0])),
                       dict(player=dict(PLAYER, pitch=0.3)),
                       dict(player=dict(PLAYER, first_person=True))):
            with self.assertRaisesRegex(ValueError, "not restored"):
                game.verify_scene(snap, {**self.scene, **change})

    def test_no_shutdown_if_player_state_cannot_be_recreated(self):
        for extra in ({"recording": True}, {"frozen": True}, {"restart_blocked": "lift ride"},
                      {"player": dict(PLAYER, mode="Driving")}, {"player": dict(PLAYER, activated=1)}):
            with self.assertRaises(restart.Deferred):
                game.save_scene(self.home, {**self.scene, **extra}, automatic=True)
        self.assertFalse(self.host.snapshot.exists())

    def test_reject_stale_request_and_incomplete_snapshot_before_stopping(self):
        with self.assertRaises(ValueError):
            game.save_scene(self.home, dict(self.scene, player={"mode": "OnFoot"}), automatic=True)
        sync.save(self.state / "restart.request", dict(token="obsolete", launch="never", reason="test"))
        restart.serve(self.host)
        self.host.proc.terminate.assert_not_called()
        self.assertEqual(json.loads((self.state / "restart.result").read_text())["state"], "failed")

    def test_live_edits_cannot_be_acknowledged_during_scene_transfer(self):
        (self.state / "restart.active").touch()
        with patch.object(game, "request") as send, self.assertRaisesRegex(ValueError, "Restoring"):
            mcp.call(None, self.home, "a" * 32, "earth_apply",
                     dict(revision="old", request="set-hour", changes={"hour": 13}))
        send.assert_not_called()

    def run_sync(self, fail=False, busy=False):
        engine = sync.Integration(self.home, "pinned")
        engine.originals = {RUST: b"old", SKY: b"sky"}
        engine.layers = {"sky": discovery.Snapshot("sky", "pinned", {SKY: (b"sky", b"stars")})}
        engine.live = {SKY: b"stars"}
        (self.tree / SKY).write_bytes(b"stars")
        engine.checkpoint(engine.layers)
        layers = dict(engine.layers, city=discovery.Snapshot("city", "pinned", {RUST: (b"old", b"new")}))
        self.watcher = monitor.Monitor(engine, ["kit_street"])
        self.watcher.observed = layers
        responses = []
        if busy:
            self.scene["recording"] = True

        def restore(snap):
            self.assertTrue((self.home / "ab/hold").exists())
            self.assertEqual(snap["values"], self.scene["values"])
            self.assertEqual((self.tree / SKY).read_bytes(), b"stars")
            responses.append((self.tree / RUST).read_bytes())
            if fail and len(responses) == 1:
                raise ValueError("new build did not present a frame")
            return self.scene, 2

        def start(resume):
            self.assertTrue(resume)
            self.launch(f"restored-{len(responses)}")

        # Use the real atomic request/receipt exchange. The server consumes
        # the request as soon as the writer finishes its rename.
        save = sync.save
        def send(path, value):
            save(path, value)
            if path.name == "restart.request":
                restart.serve(self.host)

        with patch.object(sync, "save", send), patch.object(ab, "git", return_value=b"pinned"), \
             patch.object(hot, "ready", return_value=True), patch.object(hot, "build", return_value=OK) as build, \
             patch.object(hot, "link", return_value=dict(state="needs a restart", why=["layout"])), \
             patch.object(self.host, "ask", return_value=self.scene), patch.object(self.host, "start", start), \
             patch.object(self.host, "restore", restore), patch.object(self.host, "stop") as stop:
            self.watcher.integrate({"city": layers["city"]})
        self.assertFalse((self.home / "ab/hold").exists())
        self.assertFalse(engine.journal.exists())
        self.assertEqual((self.tree / SKY).read_bytes(), b"stars")
        return engine, responses, build.call_count, stop.call_count

    def test_restart_retains_another_worktree_and_reuses_completed_build(self):
        engine, responses, builds, stops = self.run_sync()
        self.assertEqual((responses, builds, stops), ([b"new"], 1, 1))
        self.assertEqual(set(engine.layers), {"city", "sky"})
        self.assertEqual(engine.restart_reason, "layout")
        self.assertEqual(engine.last_restart["feet_error_m"], 0)
        self.assertEqual(engine.host[1], "restored-0")
        self.assertEqual(json.loads(engine.accepted.read_text())["restart_reason"], "layout")

    def test_failed_restore_runs_prior_code_with_first_scene_and_other_work(self):
        engine, responses, builds, _ = self.run_sync(fail=True)
        self.assertEqual((responses, builds), ([b"new", b"old"], 2))
        self.assertEqual((self.tree / RUST).read_bytes(), b"old")
        self.assertEqual(set(engine.layers), {"sky"})
        self.assertIn("Restored previous game", self.watcher.rejected["city"])

    def test_recording_does_not_end_and_new_edits_wait(self):
        engine, responses, _, stops = self.run_sync(busy=True)
        self.assertEqual((responses, stops), ([], 0))
        self.assertIn("city", self.watcher.deferred)
        self.assertEqual(set(engine.layers), {"sky"})

    def test_end_of_recording_retries_with_a_valid_live_actor(self):
        self.run_sync(busy=True)
        watcher = self.watcher
        watcher.next_check = 0
        def status(home, actor, name, args):
            self.assertRegex(actor, r"^[0-9a-f]{32}$")
            self.assertEqual(name, "earth_status")
            return dict(self.scene, recording=False)
        with patch.object(game, "request", status), patch.object(watcher.engine, "connect", return_value=False), \
             patch.object(watcher, "integrate") as integrate:
            watcher.tick(watcher.observed)
        self.assertFalse(watcher.deferred)
        self.assertEqual(list(integrate.call_args.args[0]), ["city"])

    def test_watch_replays_once_per_launch_for_that_actor_only(self):
        actor = "watch-a"
        self.addCleanup(mcp.WATCHES.pop, actor, None)
        self.addCleanup(mcp.LAUNCHES.pop, actor, None)
        args = dict(worktree=str(self.tree), sources={"shaders": ["sky.wgsl"]})
        with patch.object(game, "request", side_effect=lambda *a: {}) as req:
            mcp.call(None, self.home, actor, "earth_watch", args)
            self.launch("two")
            for _ in range(2):
                mcp.call(None, self.home, actor, "earth_preview_status", {})
            mcp.call(None, self.home, actor, "earth_unwatch", {})
            self.launch("three")
            mcp.call(None, self.home, actor, "earth_status", {})
        watches = [call.args for call in req.call_args_list if call.args[2] == "earth_watch"]
        self.assertEqual(watches, [(self.home, actor, "earth_watch", args)] * 2)

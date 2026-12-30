"""Health findings must distinguish actual measurements from attribution gaps."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import earth_perf_mcp as mcp  # noqa: E402
from earth_perf import ab, compute, health, store, sync_client  # noqa: E402

SHADER = "native/eo-render/src/glass.wgsl"
GPU = ("+   1.000s [PERF:GPU] n=40 skip=0 gpu_tot(min/med/max)=17/19/20 "
       "serial_sum(min/med)=17/18 gap_med=1 top_serial=[sky=2 city=11 | lx: lumen=3]\n")
CPU = ("+   1.000s [PERF:CPU] n=40 fps=40 wall_ms(min/med/max)=20/25/30 "
       "present_wait(med/max)=20/25 cpu_work(med/max)=5/6 avg_phases=[ui=2]\n")


def watch(*branches):
    sessions = {"/work/" + name: dict(state="live", branch=name, live_files=[SHADER]) for name in branches}
    return dict(watcher=os.getpid(), state="watching", revision="r1", sessions=sessions, benchmarks={})


def paired(mode="pinned vs session"):
    # Use the same conversion of the engine's verdict that the watcher consumes.
    def timing(delta, clear):
        return dict(base=5, new=5 + delta, delta=delta, proves_ms=1, clear=clear)
    segment = dict(gpu_frame_ms=timing(4, True), cpu_frame_ms=timing(.8, False),
                   gpu_serial_ms={"glass": timing(3, True), "sky": timing(-2, True)},
                   late_to_water_serial_ms={}, canary_sky_bloom_plus_ao_ms={})
    raw = dict(name="test", status="ok", segments={"walk": segment})
    return dict(ab.summary(Path("."), raw), comparison=mode)


class Attribution(unittest.TestCase):
    def test_distinguishes_isolated_combined_and_interacting_changes(self):
        report = watch("a", "b", "c")
        marginal = paired("combined without session vs combined")
        marginal["warnings"] = ["Pinned comparison unavailable. Layout. The delta includes interactions with other live sessions."]
        mixed = paired("pinned vs combined")
        mixed["cpu_main_thread"]["walk"].update(delta_ms=2, new_ms=7, verdict="slower")
        report["benchmarks"] = {"/work/a": paired(), "/work/b": marginal, "combined": mixed,
                                "/work/c": dict(state="ready", comparison="session timing only (Rust layout changed)")}
        result = health.worktrees(report)
        rows = result["regressions"]
        self.assertEqual([(r["session"], r["scope"], r["metric"]) for r in rows],
                         [("a", "isolated", "gpu"), ("b", "with other sessions", "gpu"),
                          ("Combined", "combined", "gpu"), ("Combined", "combined", "cpu_main_thread")])
        self.assertEqual([p["part"] for p in rows[0]["parts"]], ["glass"])
        self.assertEqual(result["issues"][0]["kind"], "timing only")

    def test_shared_gpu_partial_application_and_unproven_cost_are_not_attributed(self):
        report = watch("a")
        for warning in ("walk: the GPU was shared with other work while timing", "only partly applied: metal",
                        "NOT measured: none of the new side's changed Rust functions ran"):
            report["benchmarks"]["/work/a"] = dict(paired(), warnings=[warning])
            result = health.worktrees(report)
            self.assertFalse(result["regressions"])
            self.assertEqual(result["issues"][0]["kind"], "inconclusive")
        job = paired()
        job["gpu"]["walk"].update(smallest_provable_ms=None, verdict="not proven")
        report["benchmarks"]["/work/a"] = job
        self.assertFalse(health.worktrees(report)["regressions"])

    def test_single_session_reused_job_and_rejected_save(self):
        report = watch("a")
        report["benchmarks"] = dict.fromkeys(["combined", "/work/a"], paired("pinned vs combined"))
        result = health.worktrees(report)
        self.assertEqual([r["session"] for r in result["regressions"]], ["a"])
        report["sessions"]["/work/a"].update(state="blocked", error="It does not build\nerror: missing file\nprivate")
        result = health.worktrees(report)
        self.assertFalse(result["regressions"])
        self.assertEqual(result["retained"], ["a"])
        self.assertEqual(result["issues"][0]["reason"], "error: missing file")
        self.assertNotIn("private", json.dumps(result))

    def test_groups_broken_overlay_and_identifies_live_editor(self):
        report = watch("one", "two", "glass")
        for branch in ("one", "two"):
            root = "/work/" + branch
            report["sessions"][root]["live_files"] = ["native/src/lib.rs"]
            report["benchmarks"][root] = dict(state="not measured", error="base: an overlay cannot remove a shader: " + SHADER)
        report["benchmarks"]["/work/glass"] = dict(state="not measured", error="Both sides are the same: nothing to compare.")
        result = health.worktrees(report)
        group, = result["issues"]
        self.assertEqual(group["sessions"], ["one", "two"])
        self.assertEqual(group["live_editors"], ["glass"])
        self.assertFalse(result["regressions"])

    def test_idle_or_absent_renderer_features_and_explicit_fallback(self):
        for reason in ("no_current_requests", "awaiting_feedback", "regional_view"):
            rendering = dict(nanite_pages=None, rt_scene=None, virtual_shadow_maps=dict(fallback_reason=reason))
            self.assertEqual(health.renderer(rendering), [])
        rendering.update(nanite_pages=dict(requested=True, applied=False, fallback="unsupported layout"),
                         rt_scene=dict(dropped_models=4, models_asked=18, room={"parts": [8, 8], "vertices": [5, 8]}))
        fallback, omitted = health.renderer(rendering)
        self.assertEqual(fallback["reason"], "unsupported layout")
        self.assertEqual(omitted["full_pools"], ["parts"])

    def test_cpu_snapshot_uses_deepest_known_checkout_and_separates_host(self):
        report = watch("one", "one/sub", "two")
        report["game_pid"] = 12
        listing = ("10 1 40.1 /bin/rustc\n11 1 70 /bin/rustc\n12 1 34 eo-app\n"
                   "13 1 24 cargo\n14 1 75 /bin/rustc\n15 1 100 unrelated\n")
        dirs = {10: Path("/work/one/sub/native"), 11: Path("/work/one/sub"),
                13: Path("/work/two"), 14: Path("/work/one-other")}
        with patch.object(subprocess, "check_output", return_value=listing), patch.object(compute, "directories", return_value=dirs):
            rows = compute.snapshot(report)["usage"]
        self.assertEqual([(r["session"], r["cpu_pct"]) for r in rows],
                         [("one/sub", 110.1), ("Shared engine", 34), ("two", 24)])
        self.assertEqual(rows[0]["processes"], {"rustc": 2})
        with patch.object(subprocess, "check_output", side_effect=OSError):
            self.assertEqual(compute.snapshot(report)["state"], "unavailable")


class LiveHealth(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.db = store.connect(self.home)
        self.addCleanup(self.db.close)
        self.log = self.home / "play.log"
        self.status = self.home / "sync/status.json"
        self.status.parent.mkdir()

    def call(self, name):
        return mcp.call(self.db, self.home, "actor", name, {})

    def test_pacing_is_separate_from_work_and_stale_clocks_are_excluded(self):
        self.log.write_text(CPU + GPU + GPU.replace("1.000s", "2.000s"))
        info = self.call("performance_live")["health"]
        self.assertEqual(info["over_target_intervals"], dict(cpu=0, gpu=2))
        self.assertEqual(info["above_reference"], ["wall_ms", "gpu_serial_ms", "gpu_total_ms"])
        self.assertEqual(info["gpu_passes_ms"], {"city": 11, "sky": 2})
        self.assertEqual(info["lighting_ms"], {"lumen": 3})
        with self.log.open("a") as f:
            f.write(CPU.replace("1.000s", "9.000s"))
        info = self.call("performance_live")["health"]
        self.assertNotIn("gpu_passes_ms", info)
        self.assertEqual(info["above_reference"], ["wall_ms"])
        os.utime(self.log, (time.time() - 20,) * 2)
        with patch.object(mcp.game, "request", side_effect=AssertionError("woke idle game")):
            timing = self.call("earth_health")["timing"]
        self.assertEqual(timing["state"], "stale")
        self.assertFalse(timing["above_reference"])

    def test_automatic_status_matches_explicit_health_and_old_watcher(self):
        report = watch("a")
        report["benchmarks"]["/work/a"] = paired()
        self.status.write_text(json.dumps(report))
        self.log.write_text(GPU)
        rendering = dict(lumen=dict(screen_trace=dict(requested=True, active=False, reason="no history"),
                                    reflections=dict(requested=False, active=False)),
                         nanite_pages=dict(requested=True, applied=True, runtime=dict(overflow=7)),
                         virtual_shadow_maps=dict(last_overflow_pages=3),
                         rt_scene=dict(dropped_models=2, models_asked=15))
        frame = dict(gpu=dict(frame=98, serial_ms=19, passes_ms={"city": 12, "water": 4}, lumen_ms={"trace": 1}))
        with patch.object(mcp.game, "request", return_value=dict(rendering=rendering, performance=frame)), \
                patch.object(compute, "snapshot", return_value=dict(state="sampled", usage=[])):
            direct = self.call("earth_status")["health"]
            result = self.call("earth_health")
        self.assertEqual(direct["last_gpu_frame"]["passes_ms"]["city"], 12)
        self.assertEqual(direct["features"], result["features"])
        self.assertEqual([row["feature"] for row in direct["features"]],
                         ["lumen.screen_trace", "nanite_pages.runtime", "virtual_shadow_maps", "rt_scene"])
        self.assertEqual(result["worktrees"]["regressions"], direct["regressions"])
        self.assertIn("+4 ms   a", "\n".join(health.lines(result)))
        report["health"] = result["worktrees"]
        self.status.write_text(json.dumps(report))
        with patch.object(os, "kill", side_effect=ProcessLookupError):
            self.assertNotIn("health", sync_client.live_status(self.home))

    def test_busy_game_and_restart_do_not_hide_diagnostics(self):
        self.log.write_text(GPU)
        report = watch("maps")
        report["benchmarks"]["/work/maps"] = dict(state="queued", job="sync-walk")
        self.status.write_text(json.dumps(report))
        (self.home / "sync/restart.active").touch()
        with patch.object(mcp.game, "request", side_effect=AssertionError("queried unavailable game")):
            self.assertEqual(self.call("earth_health")["renderer"], "restarting")
            (self.home / "sync/restart.active").unlink()
            with patch.object(mcp.game, "busy", return_value="sync-walk"):
                info = self.call("earth_health")
                self.assertEqual(info["active_job"], "sync-walk")
                self.assertEqual(info["active_comparison"], "maps")
                self.assertEqual(info["timing"]["gpu_serial_ms"], 18)

    def test_manual_job_names_the_requester_separately_from_the_change(self):
        report = watch("one", "two")
        self.status.write_text(json.dumps(report))
        host = self.home / "ab/status.json"
        (self.home / "ab/queue").mkdir(parents=True)
        data = dict(host="live game", pid=os.getpid(), source=str(self.home / "native"), state="idle")
        host.write_text(json.dumps(data))
        actor = "private-connection-token"
        with patch.object(mcp.game, "worktree", return_value="/work/one"):
            job = mcp.call(self.db, self.home, actor, "earth_ab",
                           dict(wait_s=0, new=dict(toggles={"test": True})))
        data.update(state="running", job=job["job"] + " timing")
        host.write_text(json.dumps(data))
        result = self.call("earth_health")
        self.assertEqual(result["requester"]["branch"], "one")
        self.assertEqual(result["requester"]["client"], ab.client_id(actor))
        self.assertNotIn("active_comparison", result)
        self.assertNotIn(actor, json.dumps(result))
        queued, = (self.home / "ab/queue").glob("*.json")
        self.assertNotIn("client", queued.read_text())

    def test_stdio_and_cli_need_no_running_game(self):
        base = [sys.executable, "-I", TOOLS / "earth_perf_mcp.py", "--home", self.home]
        request = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name="earth_health"))
        raw = subprocess.check_output(base, input=json.dumps(request) + "\n", text=True)
        result = json.loads(json.loads(raw)["result"]["content"][0]["text"])
        self.assertEqual(result["watcher"], "offline")
        self.assertEqual(result["timing"]["state"], "unavailable")
        self.assertIn("No current worktree comparisons", subprocess.check_output([*base, "--health"], text=True))
        self.assertFalse((self.home / "game.sock").exists())

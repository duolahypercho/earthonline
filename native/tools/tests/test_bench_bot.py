"""Unit tests for bench_bot.py: pull request selection, SHA dedupe, disturbance and the
comment. No network, no git, no GPU; well under a second.

  python3 -I -m unittest discover -s native/tools/tests -p 'test_bench_bot.py' -v
"""

import datetime as dt
import json
from unittest.mock import Mock
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bench_bot as bb  # noqa: E402

REPO = "owner/game"
SHA_A = "a" * 40
SHA_B = "b" * 40


def pr(number=7, sha=SHA_A, cross=False, head_repo=REPO, head_owner="owner", author="owner", base="main", labels=()):
    return {"number": number, "title": f"pr {number}", "headRefOid": sha, "baseRefName": base,
            "isCrossRepository": cross, "headRepository": {"nameWithOwner": head_repo},
            "headRepositoryOwner": {"login": head_owner}, "author": {"login": author},
            "labels": [{"name": n} for n in labels]}


def state(**prs):
    return {"prs": {k.lstrip("n"): {"shas": v} for k, v in prs.items()}, "main_cache": {}}


class Coverage(unittest.TestCase):
    def test_no_scene_work(self):
        files = ["native/eo-" + crate + "/src/lib.rs" for crate in ("net", "server", "sim", "player", "audio", "ui")]
        files += ["native/README.md", "native/tools/run.py", "native/eo-render/tests/check.rs",
                  "native/assets/blender-buildings/b112072207.js"]
        self.assertEqual(bb.benchmark_plan(files), {})
        self.assertEqual(bb.benchmark_plan(files + ["native/assets/blender-buildings/b118229926.js"]),
                         {"1080p": ["authored_street"]})

    def test_mixed_targets_and_fallback(self):
        files = ["native/eo-kit/src/lib.rs", "native/eo-props/src/signs.rs", "native/eo-sim/src/lib.rs"]
        self.assertEqual(bb.benchmark_plan(files), {"1080p": ["street_walk", "elevated_sweep", "kit_street", "sidewalk_walk"]})
        for path in ("native/eo-render/src/cull.wgsl", "native/eo-render/src/lighting.rs",
                     "native/eo-new/src/lib.rs", "native/Cargo.lock", "public/data/sf/city.gz"):
            self.assertEqual(bb.benchmark_plan([path]), {"1080p": bb.STANDARD_PATHS})
        for path in ("native/eo-props/src/trees.rs", "public/assets/ground/clump-sward/lush/a.png"):
            plan = bb.benchmark_plan([path])
            self.assertIn("lawn_walk", plan["1080p"])
            self.assertNotIn("4K", plan)

    def test_scope_can_expand_but_cannot_downgrade(self):
        both = {"1080p": bb.STANDARD_PATHS, "4K": bb.STANDARD_PATHS}
        self.assertEqual(bb.benchmark_plan(["native/eo-render/src/draw.wgsl"], "bench-scope: full"), both)
        self.assertEqual(bb.benchmark_plan(["native/eo-sim/src/lib.rs"], "bench-scope: major"), both)
        for status in ("done", "skipped", "carried"):
            st = state(n7={SHA_A: {"status": status}})
            request = dict(pr(), body="bench-scope: major")
            self.assertEqual(bb.select([request], st, REPO, ["owner"]), [request])
        self.assertFalse(bb.pr_switches("bench-args: --width --height --budget-ms")[0])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bot = bb.Bot(bb.default_config(Path(tmp.name), Path(tmp.name)))
        self.bot._machine = "test"

    def test_plan_skips_cpu_and_preserves_new_scope_until_run(self):
        bot = self.bot
        bot.cfg.update(repo=REPO, authors=["owner"])
        bot.gh.open_prs = Mock(return_value=[pr()])
        bot.fetch = Mock(side_effect=lambda src, dst: SHA_B if src == "refs/heads/main" else SHA_A)
        bot.git = Mock(side_effect=lambda cmd, *args: "native/eo-net/src/wire.rs\0" if cmd == "diff" else "")
        self.assertEqual(bot.plan(), (SHA_B, []))
        bot.gh.open_prs.return_value = [dict(pr(), body="bench-scope: major")]
        for _ in range(2):
            _, todo = bot.plan()
            self.assertEqual(set(todo[0]["profiles"]), {"1080p", "4K"})

    def test_profile_isolation_and_cache(self):
        bot = self.bot
        cfg = bot.cfg
        keys = set()
        for name, paths, width in [("1080p", ["street_walk"], "1920"), ("1080p", bb.STANDARD_PATHS, "1920"),
                                   ("4K", bb.STANDARD_PATHS, "3840")]:
            with bot.profile(name, paths):
                args = bb.run_args(bot.cfg)
                self.assertEqual(args[args.index("--width") + 1], width)
                self.assertEqual(args[-1], ",".join(paths))
                keys.add(bot.cached_baseline(SHA_A)[0])
            self.assertIs(bot.cfg, cfg)
        self.assertEqual(len(keys), 3)

    def test_nightly_once_in_window_and_compare_next_day(self):
        bot = self.bot
        bot.baseline = Mock(return_value=dict(runs=[str(bot.home)], main=SHA_A))
        bot.compare = Mock(return_value=("table", "tool"))
        budget = dict(median_verdict="PASS", p95_verdict="PASS", max_verdict="FAIL")
        bb.save_json(bot.home / "bench-test.json", {"segments": [{"name": "street_walk", "budget": budget}]})
        bot.nightly(SHA_A, dt.datetime(2026, 1, 1, 1))
        self.assertFalse(bot.baseline.called)
        for hour in (2, 3):
            bot.nightly(SHA_A, dt.datetime(2026, 1, 1, hour))
        self.assertEqual(bot.baseline.call_count, 2)
        self.assertFalse(bot.compare.called)
        self.assertEqual(bot.state["nightly"]["1080p"]["budget_failures"], ["street_walk"])
        self.assertNotIn("budget_failures", bot.state["nightly"]["4K"])
        bot.nightly(SHA_B, dt.datetime(2026, 1, 2, 2))
        self.assertEqual(bot.compare.call_count, 2)

    def test_dual_resolution_pr_has_one_combined_result(self):
        bot = self.bot
        request = dict(pr(), profiles=bb.benchmark_plan(["native/eo-render/src/scene.rs"]))
        bot.gh.pr = Mock(return_value=dict(request, state="OPEN"))
        bot.post = Mock()
        bot.worktree = bot.build = bot.git = bot.merge = Mock(return_value="mock")
        bot.baseline = Mock(side_effect=lambda sha, switches: dict(
            runs=[bot.cfg["bench_args"][-1]], disturbed={}, reruns={}, when=1))
        bot.bench_side = Mock(side_effect=lambda *args: ([str(bot.home)], {}, {}))
        bb.save_json(bot.home / "bench-test.json", {"segments": []})
        bot.compare = Mock(return_value=("table", "tool"))
        bot.bench_pr(request, SHA_B)
        self.assertEqual([c.args[0] for c in bot.compare.call_args_list], [["1080"], ["2160"]])
        result = bot.pr_state(7)["last"]
        self.assertIn("4K (diagnostic only)", result["table"])
        self.assertEqual(result["table"].count("table"), 2)
        self.assertEqual(result["table"].count("over budget"), 1)


class Eligible(unittest.TestCase):
    def test_same_repo_branch_by_a_listed_author(self):
        self.assertEqual(bb.eligible(pr(), REPO, ["owner"]), (True, ""))

    def test_never_a_fork(self):
        self.assertFalse(bb.eligible(pr(cross=True), REPO, ["owner"])[0])
        # A fork that claims to be same-repo but names another head repository or owner.
        self.assertFalse(bb.eligible(pr(head_repo="mallory/game"), REPO, ["owner"])[0])
        self.assertFalse(bb.eligible(pr(head_owner="mallory"), REPO, ["owner"])[0])

    def test_fails_closed_on_missing_fields(self):
        p = pr()
        del p["isCrossRepository"]
        self.assertFalse(bb.eligible(p, REPO, ["owner"])[0])
        p = pr()
        p["headRepository"] = None
        self.assertFalse(bb.eligible(p, REPO, ["owner"])[0])
        self.assertFalse(bb.eligible(pr(sha="not-a-sha"), REPO, ["owner"])[0])

    def test_author_list_and_skip_label_and_base(self):
        self.assertFalse(bb.eligible(pr(author="someone"), REPO, ["owner"])[0])
        self.assertTrue(bb.eligible(pr(author="someone"), REPO, [])[0])
        self.assertTrue(bb.eligible(pr(author="Owner"), REPO, ["owner"])[0])
        self.assertFalse(bb.eligible(pr(labels=["no-bench"]), REPO, ["owner"])[0])
        self.assertFalse(bb.eligible(pr(base="tools/other"), REPO, ["owner"])[0])


class TouchesBuild(unittest.TestCase):
    def test_rust_and_data_count(self):
        self.assertTrue(bb.touches_build(["native/eo-render/src/lib.rs"]))
        self.assertTrue(bb.touches_build(["README.md", "native/Cargo.lock"]))
        self.assertTrue(bb.touches_build(["native/eo-props/data/sf-ground-plants-v1.NOTICE.txt"]))  # include_str!'d

    def test_docs_tools_tests_and_outside_native_do_not(self):
        self.assertFalse(bb.touches_build([]))
        self.assertFalse(bb.touches_build(["native/README.md", "native/eo-app/NOTES.MD", "Docs/PLAN.md"]))
        self.assertFalse(bb.touches_build(["native/tools/bench_bot.py", "native/tools/tests/test_bench_bot.py"]))
        self.assertFalse(bb.touches_build(["native/eo-app/tests/walk.rs", "native/eo-data/docs/x.rs"]))
        self.assertFalse(bb.touches_build(["public/data/sf/sf-city.json.gz", "scripts/x.py"]))


class Dedupe(unittest.TestCase):
    def test_new_sha_is_benched_once(self):
        self.assertEqual([p["number"] for p in bb.select([pr()], state(), REPO, ["owner"])], [7])
        done = state(n7={SHA_A: {"status": "done"}})
        self.assertEqual(bb.select([pr()], done, REPO, ["owner"]), [])

    def test_a_push_is_a_new_sha(self):
        done = state(n7={SHA_A: {"status": "done"}})
        self.assertEqual([p["headRefOid"] for p in bb.select([pr(sha=SHA_B)], done, REPO, ["owner"])], [SHA_B])

    def test_terminal_states_are_never_retried(self):
        for status in ("done", "skipped", "conflict", "build_failed"):
            self.assertFalse(bb.sha_needs_work({"shas": {SHA_A: {"status": status, "attempts": 1}}}, SHA_A), status)

    def test_failures_retry_up_to_the_cap(self):
        for status in ("error", "interrupted", "paused", "superseded"):
            self.assertTrue(bb.sha_needs_work({"shas": {SHA_A: {"status": status, "attempts": 1}}}, SHA_A), status)
            self.assertFalse(bb.sha_needs_work({"shas": {SHA_A: {"status": status, "attempts": bb.MAX_ATTEMPTS}}}, SHA_A), status)

    def test_forks_are_dropped_and_order_is_first_seen(self):
        st = state(n9={SHA_B: {"first_seen": 100.0}}, n3={SHA_A: {"first_seen": 200.0}})
        got = bb.select([pr(3, SHA_A), pr(9, SHA_B), pr(5, SHA_A, cross=True), pr(4, SHA_B)], st, REPO, ["owner"])
        self.assertEqual([p["number"] for p in got], [9, 3, 4])

    def test_recover_marks_a_dead_bots_run(self):
        st = state(n7={SHA_A: {"status": "running", "attempts": 1}, SHA_B: {"status": "done"}})
        self.assertEqual(bb.recover(st), [f"#7 {SHA_A[:10]}"])
        self.assertEqual(st["prs"]["7"]["shas"][SHA_A]["status"], "interrupted")
        self.assertEqual(st["prs"]["7"]["shas"][SHA_B]["status"], "done")

    def test_main_key_changes_with_each_input(self):
        k = bb.main_key(SHA_A, ["--bench", "--play-look"], "m1", True)
        self.assertEqual(k, bb.main_key(SHA_A, ["--bench", "--play-look"], "m1", True))
        for other in (bb.main_key(SHA_B, ["--bench", "--play-look"], "m1", True),
                      bb.main_key(SHA_A, ["--bench"], "m1", True),
                      bb.main_key(SHA_A, ["--bench", "--play-look"], "m2", True),
                      bb.main_key(SHA_A, ["--bench", "--play-look"], "m1", False)):
            self.assertNotEqual(k, other)


class Switches(unittest.TestCase):
    def test_a_bench_args_line_names_bare_switches(self):
        body = "Fixes the steps.\n\nbench-args: `--subway` --subway-art --subway\n\nmore"
        self.assertEqual(bb.pr_switches(body), (["--subway", "--subway-art"], []))
        self.assertEqual(bb.pr_switches("- Bench-Args: --subway"), (["--subway"], []))
        self.assertEqual(bb.pr_switches("no line here"), ([], []))
        self.assertEqual(bb.pr_switches(None), ([], []))

    def test_run_control_values_and_the_cap_are_not_taken(self):
        taken, ignored = bb.pr_switches("bench-args: --subway --out /tmp/x --segments all --Subway -x --frames=9")
        self.assertEqual(taken, ["--subway"])
        self.assertEqual(ignored, ["--out", "/tmp/x", "--segments", "all", "--Subway", "-x", "--frames=9"])
        many = " ".join(f"--s{i}" for i in range(bb.MAX_PR_SWITCHES + 2))
        self.assertEqual(len(bb.pr_switches("bench-args: " + many)[0]), bb.MAX_PR_SWITCHES)

    def test_switches_reach_both_sides_args_and_main_cache_key(self):
        cfg = {"bench_args": ["--bench", "--play-look"]}
        self.assertEqual(bb.run_args(cfg, ["--subway"]),
                         ["--bench", "--play-look", "--subway", "--segments", ",".join(bb.STANDARD_PATHS)])
        self.assertNotEqual(bb.main_key(SHA_A, bb.run_args(cfg), "m", True),
                            bb.main_key(SHA_A, bb.run_args(cfg, ["--subway"]), "m", True))

    def test_a_done_head_is_benched_again_only_when_its_switches_change(self):
        st = state(n7={SHA_A: {"status": "done", "switches": []}, SHA_B: {"status": "carried", "switches": ["--subway"]}})
        ps = st["prs"]["7"]
        self.assertFalse(bb.sha_needs_work(ps, SHA_A))
        self.assertTrue(bb.sha_needs_work(ps, SHA_A, ["--subway"]))
        self.assertFalse(bb.sha_needs_work(ps, SHA_B, ["--subway"]))
        self.assertTrue(bb.sha_needs_work(ps, SHA_B))
        # a done head from before switches existed has none
        self.assertFalse(bb.sha_needs_work(state(n7={SHA_A: {"status": "done"}})["prs"]["7"], SHA_A))
        # other terminal states never come back
        self.assertFalse(bb.sha_needs_work(state(n7={SHA_A: {"status": "skipped"}})["prs"]["7"], SHA_A, ["--subway"]))

    def test_select_reads_the_body(self):
        st = state(n7={SHA_A: {"status": "done", "switches": []}})
        self.assertEqual(bb.select([pr()], st, REPO, ["owner"]), [])
        p = dict(pr(), body="bench-args: --subway")
        self.assertEqual([x["number"] for x in bb.select([p], st, REPO, ["owner"])], [7])

    def test_a_skipped_quiet_wait_is_the_default(self):
        self.assertEqual(bb.default_config(Path("/h"), None)["quiet_wait_s"], 0)


class Disturbance(unittest.TestCase):
    PS = """\
  100     1   0.0 /usr/bin/python3 bench_bot.py tick
  101   100   0.0 /bin/zsh run-eo.sh /bot/bins/eo-app-pr --bench --play-look
  102   101  90.0 /bot/bins/eo-app-pr --bench --play-look --out x
  200     1  80.0 /Users/x/Code/earth/wt/native/target/release/eo-app --shots s.json --play-look --out /tmp/a
  300     1  95.0 /Apps/Blender.app/Contents/MacOS/Blender -b scene.blend -f 1
  301     1   1.0 /Apps/Blender.app/Contents/MacOS/Blender
  400     1  50.0 /x/target/release/deps/eo_app-0123456789abcdef --exact gpu_test
  500     1  99.0 /usr/bin/cargo build --release
  600     1   0.4 /Users/x/Code/earth/wt/native/target/release/eo-app --play --embarcadero
  601     1   1.2 /x/eo-app-fix --bench --play-look --subway
"""

    def test_other_gpu_programs_but_not_ours(self):
        rows = bb.ps_rows(self.PS)
        own = bb.descendants(rows, 100)
        self.assertEqual(own, {100, 101, 102})
        self.assertEqual(bb.gpu_users(rows, own),
                         ["Blender", "eo-app --shots --play-look --out", "eo_app-0123456789abcdef --exact"])

    def test_a_waiting_or_idle_eo_app_is_not_drawing(self):
        rows = bb.ps_rows(self.PS)
        users = bb.gpu_users(rows, bb.descendants(rows, 100))
        self.assertFalse(any("--embarcadero" in u or "--subway" in u for u in users), users)

    def test_paths_and_windows(self):
        lines = [(10.0, "startup: segments 1801 ms"), (20.0, "[street_walk] BUDGET 10 ms"),
                 (20.5, "[street_walk] 720 frames after 60 warm-up"), (30.0, "[agents] not a path"),
                 (40.0, "[drive] BUDGET 10 ms"), (41.0, "[drive] 720 frames")]
        w = bb.path_windows(lines, ["street_walk", "drive", "bay"], 0.0)
        self.assertEqual(w, [("street_walk", 10.0, 20.0), ("drive", 20.5, 40.0)])
        samples = [(5.0, ["eo-app --shots"]), (25.0, ["Blender"])]
        got = bb.disturbed_paths(w, samples, ["street_walk", "drive", "bay"], pad=2.0)
        # street_walk ran 10-20 s (the 5 s sample is during start-up); drive saw Blender;
        # bay printed no line, so anything seen during the run counts against it.
        self.assertEqual(got, {"drive": ["Blender"], "bay": ["Blender", "eo-app --shots"]})
        self.assertEqual(bb.disturbed_paths(w, [], ["street_walk", "drive", "bay"], pad=2.0), {})

    def test_splice_takes_only_the_clean_reruns(self):
        run = {"segments": [{"name": "a", "v": 1}, {"name": "b", "v": 2}, {"name": "c", "v": 3}]}
        rerun = {"segments": [{"name": "b", "v": 20}, {"name": "c", "v": 30}]}
        got = bb.splice(run, rerun, ["b"])
        self.assertEqual([s["v"] for s in got["segments"]], [1, 20, 3])
        self.assertTrue(got["segments"][1]["bench_bot_rerun"])
        self.assertEqual(got["bench_bot"]["rerun_paths"], ["b"])
        self.assertEqual(run["segments"][1]["v"], 2)  # the original is untouched


class Comment(unittest.TestCase):
    def result(self, **kw):
        r = {"status": "done", "head": SHA_A, "main": SHA_B, "number": 7, "machine": "Mac, 256 GB",
             "table": "| Path | GPU |\n|---|---|\n| street_walk | 1 |\n\nPaths with a cost beyond noise: none",
             "verdict": "**Paths with a cost beyond noise: none**",
             "disturbed": {"new-1": {"bay": ["eo-app --shots"]}}, "reruns": {"new-2": ["drive"]},
             "commands": ["/home/me/Code/earth/eo-critic/tools/run-eo.sh eo-app --bench"]}
        r.update(kw)
        return r

    def test_marker_table_disturbed_and_no_home_path(self):
        body = bb.comment_body(self.result(), [{"head": SHA_B, "main": SHA_B, "when": "t", "summary": "s"}], "/home/me")
        self.assertTrue(body.startswith(bb.MARKER))
        self.assertIn("| street_walk | 1 |", body)
        self.assertIn("new-1: `bay`: `eo-app --shots`", body)
        self.assertIn("new-2: drive", body)
        self.assertIn("Earlier heads", body)
        self.assertIn("~/Code/earth/eo-critic/tools/run-eo.sh", body)
        self.assertNotIn("/home/me", body)

    def test_a_carried_result_and_the_switches_are_named(self):
        body = bb.comment_body(self.result(carried_to=SHA_B, switches=["--subway"], ignored_switches=["--out"]), [], "/home/me")
        self.assertIn(f"Head `{SHA_B[:10]}` changes no file eo-app is built from since `{SHA_A[:10]}`", body)
        self.assertIn("Extra switches: `--subway`", body)
        self.assertIn("not taken: `--out`", body)
        self.assertIn("bench-args:", bb.comment_body(self.result(), [], "/h"))
        self.assertNotIn("Extra switches", bb.comment_body(self.result(), [], "/h"))

    def test_failure_and_queue_states(self):
        body = bb.comment_body(self.result(status="build_failed", reason="r", log_tail="error[E0425]"), [], "/home/me")
        self.assertIn("Not benched: build failed", body)
        self.assertIn("error[E0425]", body)
        self.assertIn("position 2", bb.comment_body({"status": "queued", "head": SHA_A, "main": SHA_B, "position": 2}, [], "/h"))

    def test_verdict_line(self):
        self.assertEqual(bb.verdict_line("x\n\nPaths with a cost beyond noise: drive"), "Paths with a cost beyond noise: drive")
        self.assertEqual(bb.verdict_line("no table"), "")


class RunArgs(unittest.TestCase):
    def test_standard_paths_are_eo_apps(self):
        src = Path(__file__).resolve().parents[2] / "eo-app" / "src" / "bench.rs"
        line = next(l for l in src.read_text().splitlines() if l.startswith("const STANDARD_SEGMENTS"))
        self.assertEqual(bb.STANDARD_PATHS, re.findall(r'"([^"]+)"', line))

    def test_each_run_draws_the_standard_paths_unless_all(self):
        cfg = {"bench_args": ["--bench", "--play-look"]}
        self.assertEqual(bb.run_args(cfg), ["--bench", "--play-look", "--segments", ",".join(bb.STANDARD_PATHS)])
        self.assertEqual(bb.run_args(dict(cfg, segments="all")), ["--bench", "--play-look"])
        self.assertNotEqual(bb.main_key(SHA_A, bb.run_args(cfg), "m", True),
                            bb.main_key(SHA_A, bb.run_args(dict(cfg, segments="all")), "m", True))

    def test_runs_take_a_low_ticket_and_no_stray_eo_variables(self):
        env = bb.run_env({"PATH": "/bin", "EO_GPU_LOCK": "x", "EO_RUN_PRIORITY": "high", "EO_PLAY_LOOK": "1"}, Path("wt"))
        self.assertEqual(env, {"PATH": "/bin", "EO_GPU_LOCK": "x", "EO_RUN_PRIORITY": "low", "EO_REPO_ROOT": "wt"})


class LockAndState(unittest.TestCase):
    def test_one_lock_holder(self):
        with tempfile.TemporaryDirectory() as d:
            first, _ = bb.take_lock(Path(d))
            self.assertIsNotNone(first)
            second, holder = bb.take_lock(Path(d))
            self.assertIsNone(second)
            self.assertIn(str(os.getpid()), holder)
            first.close()
            third, _ = bb.take_lock(Path(d))
            self.assertIsNotNone(third)
            third.close()

    def test_state_round_trips_atomically(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "state.json"
            bb.save_json(p, {"prs": {"7": {"shas": {SHA_A: {"status": "done"}}}}})
            self.assertEqual(json.loads(p.read_text())["prs"]["7"]["shas"][SHA_A]["status"], "done")
            self.assertFalse(Path(str(p) + ".tmp").exists())
            self.assertEqual(bb.load_json(Path(d) / "missing.json", {"x": 1}), {"x": 1})

    def test_plist_is_filled_and_escaped(self):
        tpl = (Path(bb.__file__).parent / "bench-bot.plist.template").read_text()
        text = bb.plist_text(tpl, {"home": "/a&b/bot", "interval_s": 300}, Path("/a&b/bot/bench_bot.py"))
        self.assertNotIn("{{", text)
        self.assertIn("/a&amp;b/bot/bench_bot.py", text)
        self.assertIn("<integer>300</integer>", text)


if __name__ == "__main__":
    unittest.main()

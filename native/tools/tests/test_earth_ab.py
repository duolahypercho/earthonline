"""The A/B client of the shared engine (earth_perf/ab.py), without running the game."""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from earth_perf import ab, hot  # noqa: E402

LINES = [f"line {i}\n" for i in range(20)]


def text(**edits):
    out = list(LINES)
    for key, value in edits.items():
        out[int(key[1:])] = value + "\n"
    return "".join(out)


class EarthAb(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.home, self.wt, self.engine = root / "home", root / "wt", root / "engine/native"
        self.shaders = self.wt / "native/eo-render/src"
        (self.shaders / "groundcover").mkdir(parents=True)
        (self.shaders / "car.wgsl").write_text(text())
        (self.shaders / "groundcover/rock.wgsl").write_text(text())
        (self.wt / "native/eo-render/src/lib.rs").write_text("// rust\n")
        self.git("init", "-q", "-b", "main")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "base")
        self.git("checkout", "-q", "-b", "work")
        source = self.engine / "eo-render/src"
        (source / "groundcover").mkdir(parents=True)
        # the engine carries another session's work, far from this one's lines
        (source / "car.wgsl").write_text(text(l2="engine's own"))
        (source / "groundcover/rock.wgsl").write_text(text())
        for folder in ("queue", "running", "out", "notes"):
            (self.home / "ab" / folder).mkdir(parents=True)
        self.status(host="live game")

    def git(self, *args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(self.wt), *args], check=True, capture_output=True)

    def status(self, **extra):
        (self.home / "ab/status.json").write_text(json.dumps(dict(pid=os.getpid(), state="idle", source=str(self.engine), started=time.time() + 60, **extra)))

    def job(self):
        (path,) = (self.home / "ab/queue").glob("*.json")
        return json.loads(path.read_text())

    def join(self, builds=(0,), up=True, **kw):
        """`ab.join` with a cargo that answers `builds` and an engine that comes up, or does not."""
        real, codes = subprocess.run, list(builds)

        def run(cmd, *a, **k):
            if cmd[0] != "cargo":
                return real(cmd, *a, **k)
            return subprocess.CompletedProcess(cmd, codes.pop(0) if codes else 0, "", "error[E0308]: mismatched types")
        with mock.patch.object(ab.subprocess, "run", run), mock.patch.object(ab, "wait_serving", lambda *_: dict(pid=7) if up else None), \
                mock.patch("earth_perf.game.request_restart") as restart:
            return ab.join(self.home, self.wt, say=lambda _: None, **kw), restart

    def swap(self, link, applied=(), builds=(0,), then=None, **kw):
        """What `ab.join` or a submit does with an engine that takes code: `link` answers, then `applied` in turn."""
        real, calls, links, takes, codes = subprocess.run, [], list(link), list(applied), list(builds)
        (self.home / "hot/base").mkdir(parents=True, exist_ok=True)
        if not (self.home / "hot/base/objects.json").is_file():
            (self.home / "hot/base/objects.json").write_text("{}")

        def run(cmd, *a, **k):
            if cmd[0] != "cargo":
                return real(cmd, *a, **k)
            calls.append("build side" if "CARGO_TARGET_DIR" in k["env"] else "build")
            calls.append((self.engine / "eo-render/src/lib.rs").read_text())
            return subprocess.CompletedProcess(cmd, codes.pop(0) if codes else 0, "", "error[E0308]: mismatched types")

        def took(*_, refresh=False, **__):
            calls.append("refresh" if refresh else "swap")
            return takes.pop(0) if takes else dict(ok=True)
        with mock.patch.object(ab.subprocess, "run", run), mock.patch("earth_perf.hot.ready", lambda *_: True), \
                mock.patch("earth_perf.hot.link", lambda *_, **__: links.pop(0)), mock.patch("earth_perf.hot.apply", took), \
                mock.patch("earth_perf.game.request_restart") as restart:
            answer = then() if then else ab.join(self.home, self.wt, say=lambda _: None, **kw)
        restart.assert_not_called()
        return answer, calls

    READY = dict(state="ready", id=101, functions=2, what="a::b", starts_up=[], notes=[])

    def rust_edit(self):
        (self.engine / "eo-render/src/lib.rs").write_text("// rust\n")
        (self.shaders / "lib.rs").write_text("// rust, new\n")

    def test_a_join_goes_into_the_running_engine(self):
        self.rust_edit()
        answer, calls = self.swap([self.READY])
        self.assertEqual((answer["state"], answer["restarted"], answer["functions"]), ("joined", False, 2))
        self.assertEqual(calls, ["build", "// rust, new\n", "swap"])
        # shaders alone: no build, only the pipelines again
        (self.shaders / "car.wgsl").write_text(text(l15="mine"))
        answer, calls = self.swap([])
        self.assertEqual((answer["files"], calls), (["native/eo-render/src/car.wgsl"], ["refresh"]))
        self.assertFalse((self.home / "ab/hold").exists())

    def test_immediate_swap_answer_survives_link_and_waits_for_matching_calls(self):
        self.rust_edit()
        folder = self.home / "hot"
        folder.mkdir()
        applied, called = folder / "applied.json", folder / "called.json"
        applied.write_text(json.dumps(dict(id=100, ok=False)))
        called.write_text(json.dumps(dict(id=100, not_called=["old"])))

        def ask(_, command, *args):
            if command == "link":
                self.assertFalse(applied.exists() or called.exists())
                for name in ("room", "names"):
                    (folder / f"{name}.next.json").write_text("{}")
                # The host has consumed swap.json before the linker returns.
                applied.write_text(json.dumps(dict(id=101, ok=True)))
                called.write_text(json.dumps(dict(id=100, not_called=["old"])))
                return self.READY
            self.assertEqual(command, "snapshot")

        def calls_ready(_):
            called.write_text(json.dumps(dict(id=101, not_called=["fresh"])))

        with mock.patch.object(hot, "ready", return_value=True), mock.patch.object(hot, "ask", ask), \
                mock.patch.object(hot, "build", return_value=subprocess.CompletedProcess([], 0)), \
                mock.patch.object(hot.time, "sleep", calls_ready):
            answer = ab.join(self.home, self.wt, say=lambda _: None)
        self.assertIn("fresh", answer["notes"][0])

    def test_stale_swap_cannot_commit_a_snapshot_or_remove_a_newer_request(self):
        folder = self.home / "hot"
        folder.mkdir()
        (folder / "applied.json").write_text(json.dumps(dict(id=100, ok=True)))
        newer = folder / "swap.json"
        newer.write_text(json.dumps(dict(id=102)))
        with self.assertRaisesRegex(ValueError, "in time"):
            hot.apply(self.home, self.engine, swap_id=101, wait_s=0)
        self.assertTrue(newer.is_file())

    def test_shader_refresh_ignores_the_previous_answer(self):
        folder = self.home / "hot"
        folder.mkdir()
        (folder / "room.json").write_text(json.dumps(dict(pid=7)))
        applied = folder / "applied.json"
        applied.write_text(json.dumps(dict(id=100, ok=True)))
        replies = iter([100, 101])

        def reply(_):
            applied.write_text(json.dumps(dict(id=next(replies), ok=False)))

        with mock.patch.object(hot, "ready", return_value=True), mock.patch.object(hot.time, "time", return_value=0.101), \
                mock.patch.object(hot.time, "sleep", reply):
            self.assertEqual(hot.apply(self.home, self.engine, refresh=True)["id"], 101)

    def test_what_the_engine_cannot_take_is_refused_and_put_back(self):
        self.rust_edit()
        (self.shaders / "car.wgsl").write_text(text(l15="mine"))
        with self.assertRaisesRegex(ValueError, "struct World changed.*--restart"):
            self.swap([dict(state="needs a restart", why=["struct World changed"])])
        # the code went in, but a pipeline does not build with it: the old code goes back the same way
        with self.assertRaisesRegex(ValueError, "took it back out.*no pipeline"):
            self.swap([self.READY, self.READY], applied=[dict(ok=False, loaded=True, error="no pipeline")])
        self.assertEqual((self.engine / "eo-render/src/lib.rs").read_text(), "// rust\n")
        self.assertEqual((self.engine / "eo-render/src/car.wgsl").read_text(), text(l2="engine's own"))
        self.assertFalse((self.home / "ab/hold").exists())

    def test_a_sides_rust_runs_on_that_side_only(self):
        self.rust_edit()
        submit = lambda **kw: lambda: ab.submit(self.home, dict(new=dict(worktree=str(self.wt), **kw)))  # noqa: E731
        answer, calls = self.swap([self.READY], then=submit())
        self.assertEqual(calls, ["build side", "// rust, new\n"])
        self.assertIn("Rust: 2 functions changed", " ".join(answer["notes"]))
        job = self.job()
        self.assertIn("/ab/code/", job["new"]["code"])
        self.assertNotIn("code", job["base"])
        # the engine's tree is as it was, and the same change is not built twice
        self.assertEqual((self.engine / "eo-render/src/lib.rs").read_text(), "// rust\n")
        self.assertEqual(self.swap([], then=submit())[1], [])
        # what cannot go in is said, the shaders are measured all the same
        (self.shaders / "lib.rs").write_text("// rust, other\n")
        (self.shaders / "car.wgsl").write_text(text(l15="mine"))
        for how in (dict(link=[dict(state="needs a restart", why=["struct World changed"])]), dict(link=[], builds=[1])):
            (self.shaders / "lib.rs").write_text(f"// rust {len(how)}\n")
            answer, _ = self.swap(**how, then=submit())
            self.assertIn("NOT measured: the Rust changes", " ".join(answer["notes"]))
        self.assertEqual(self.swap([], then=submit(rust=False))[1], [])

    def test_changed_code_that_did_not_run_is_said(self):
        out = ab.summary(Path("."), dict(name="x", status="ok", code=dict(new=dict(called=[], not_called=["a::load"]))))
        self.assertIn("NOT measured: none of the new side's changed Rust functions ran", out["warnings"][0])

    def test_code_that_only_built_the_pipelines_is_not_called_missing(self):
        code = dict(called=[], built_pipelines=["a::pipeline"], not_called=[])
        say = lambda: ab.summary(Path("."), dict(name="x", status="ok", code=dict(new=code))).get("warnings") or []
        self.assertEqual(say(), [])
        code["not_called"].append("a::load")
        self.assertEqual(len(say()), 1)
        self.assertIn("did not run in this job: a::load", say()[0])

    def test_join_merges_builds_and_restarts(self):
        (self.shaders / "lib.rs").write_text("// rust, new\n")
        (self.engine / "eo-render/src/lib.rs").write_text("// rust\n")
        (self.shaders / "car.wgsl").write_text(text(l15="mine"))
        (self.shaders / "fresh.rs").write_text("// a new file\n")
        with self.assertRaisesRegex(ValueError, "--restart"):
            self.join()
        answer, restart = self.join(restart=True)
        self.assertEqual((answer["state"], answer["restarted"]), ("joined", True))
        restart.assert_called_once()
        self.assertEqual((self.engine / "eo-render/src/car.wgsl").read_text(), text(l2="engine's own", l15="mine"))
        self.assertEqual((self.engine / "eo-render/src/lib.rs").read_text(), "// rust, new\n")
        self.assertTrue((self.engine / "eo-render/src/fresh.rs").is_file())
        # again with nothing new, then a second edit of the same line: it starts from what was joined.
        self.assertEqual(self.join()[0]["state"], "nothing to join")
        (self.shaders / "car.wgsl").write_text(text(l15="mine, better"))
        self.assertEqual(self.join(restart=True)[0]["files"], ["native/eo-render/src/car.wgsl"])
        self.assertEqual((self.engine / "eo-render/src/car.wgsl").read_text(), text(l2="engine's own", l15="mine, better"))

    def test_a_join_that_fails_leaves_the_engine_as_it_was(self):
        (self.engine / "eo-render/src/lib.rs").write_text("// rust\n")
        (self.shaders / "lib.rs").write_text("// broken\n")
        (self.shaders / "fresh.rs").write_text("// a new file\n")
        (self.shaders / "car.wgsl").write_text(text(l15="mine"))
        for how in (dict(builds=(1, 0)), dict(up=False, restart=True)):
            with self.assertRaises(ValueError):
                self.join(**how)
            self.assertEqual((self.engine / "eo-render/src/lib.rs").read_text(), "// rust\n")
            self.assertEqual((self.engine / "eo-render/src/car.wgsl").read_text(), text(l2="engine's own"))
            self.assertFalse((self.engine / "eo-render/src/fresh.rs").exists())
            self.assertFalse((self.home / "ab/hold").exists())
        # a conflict is refused before anything is written
        (self.shaders / "car.wgsl").write_text(text(l2="mine too"))
        with self.assertRaises(ValueError):
            self.join()
        self.assertEqual((self.engine / "eo-render/src/lib.rs").read_text(), "// rust\n")

    def test_waiting_jobs_on_the_old_text_are_answered(self):
        (self.shaders / "car.wgsl").write_text(text(l15="mine"))
        ab.submit(self.home, dict(new=dict(worktree=str(self.wt))))
        name = self.job()["name"]
        self.join(restart=True)
        self.assertFalse(list((self.home / "ab/queue").glob("*.json")))
        self.assertEqual(json.loads((self.home / "ab/out" / name / "result.json").read_text())["status"], "failed")

    def test_a_worktrees_edit_is_merged_onto_the_engine(self):
        (self.shaders / "car.wgsl").write_text(text(l15="mine"))
        answer = ab.submit(self.home, dict(name="car", new=dict(worktree=str(self.wt))))
        job = self.job()
        self.assertIsNone(job["base"]["dir"])
        self.assertEqual((Path(job["new"]["dir"]) / "car.wgsl").read_text(), text(l2="engine's own", l15="mine"))
        self.assertEqual(answer["new_files"], ["car.wgsl"])
        self.assertEqual(answer["state"], "queued")

    def test_a_folder_below_src_keeps_its_place_and_committed_work_counts(self):
        (self.shaders / "groundcover/rock.wgsl").write_text(text(l3="moss"))
        self.git("commit", "-qam", "moss")
        ab.submit(self.home, dict(new=dict(worktree=str(self.wt))))
        self.assertEqual((Path(self.job()["new"]["dir"]) / "groundcover/rock.wgsl").read_text(), text(l3="moss"))

    def test_the_same_lines_changed_twice_is_refused(self):
        (self.shaders / "car.wgsl").write_text(text(l2="mine"))
        with self.assertRaisesRegex(ValueError, "same lines"):
            ab.submit(self.home, dict(new=dict(worktree=str(self.wt))))
        self.assertEqual(list((self.home / "ab/queue").glob("*.json")), [])

    def test_rust_is_named_as_not_measured_and_alone_is_refused(self):
        (self.shaders / "lib.rs").write_text("// changed\n")
        with self.assertRaisesRegex(ValueError, "nothing to compare.*NOT measured: 1 changed Rust files.*engine_build.sh"):
            ab.submit(self.home, dict(new=dict(worktree=str(self.wt))))
        (self.shaders / "car.wgsl").write_text(text(l15="mine"))
        self.assertIn("NOT measured", " ".join(ab.submit(self.home, dict(new=dict(worktree=str(self.wt))))["notes"]))

    def test_only_the_named_files_count(self):
        (self.shaders / "car.wgsl").write_text(text(l15="mine"))
        (self.shaders / "groundcover/rock.wgsl").write_text(text(l3="moss"))
        answer = ab.submit(self.home, dict(new=dict(worktree=str(self.wt), files=["rock.wgsl"])))
        self.assertEqual(answer["new_files"], ["groundcover/rock.wgsl"])
        with self.assertRaisesRegex(ValueError, "no change since"):
            ab.submit(self.home, dict(new=dict(worktree=str(self.wt), files=["sky.wgsl"])))

    def test_an_asset_goes_with_its_side_as_a_frozen_copy(self):
        own = self.engine.parent / "external/cc0/polyhaven/rock/rock_diff_4k.jpg"
        own.parent.mkdir(parents=True)
        own.write_bytes(b"the engine's scan")
        edited = self.wt / "tmp/rock.jpg"
        edited.parent.mkdir(parents=True)
        edited.write_bytes(b"an edited scan")
        path = "external/cc0/polyhaven/rock/rock_diff_4k.jpg"
        answer = ab.submit(self.home, dict(new=dict(assets={path: str(edited)})))
        job = self.job()
        self.assertEqual(job["base"]["assets"], {})
        copy = Path(job["new"]["assets"][path])
        self.assertTrue(copy.is_relative_to(self.home / "ab/assets"))
        self.assertEqual(copy.read_bytes(), b"an edited scan")
        self.assertIn(path, answer["new_files"])
        # the copy is what the engine reads: a later edit of the file does not reach this job
        edited.write_bytes(b"edited again")
        self.assertEqual(copy.read_bytes(), b"an edited scan")
        # the engine's own bytes are no change, and alone nothing to compare
        edited.write_bytes(b"the engine's scan")
        for path_queued in (self.home / "ab/queue").glob("*.json"):
            path_queued.unlink()
        with self.assertRaisesRegex(ValueError, "nothing to compare.*same as the engine's"):
            ab.submit(self.home, dict(new=dict(assets={path: str(edited)})))
        for bad, says in (("external/cc0/none.jpg", "not a file of the engine's tree"), ("../x.jpg", "path in the tree"), ("/abs.jpg", "path in the tree")):
            with self.assertRaisesRegex(ValueError, says):
                ab.submit(self.home, dict(new=dict(assets={bad: str(edited)})))
        with self.assertRaisesRegex(ValueError, "assets is an object"):
            ab.submit(self.home, dict(new=dict(assets=[path])))

    def test_a_worktrees_changed_textures_and_models_come_along(self):
        for tree in (self.wt, self.engine.parent):
            (tree / "public/assets").mkdir(parents=True, exist_ok=True)
            (tree / "public/assets/sign.png").write_bytes(b"sign")
            (tree / "public/assets/data.json").write_text("{}")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "assets")
        self.git("checkout", "-q", "main")
        self.git("merge", "-q", "work")
        self.git("checkout", "-q", "work")
        (self.wt / "public/assets/sign.png").write_bytes(b"sign, cleaner")
        (self.wt / "public/assets/data.json").write_text('{"a": 1}')
        answer = ab.submit(self.home, dict(new=dict(worktree=str(self.wt))))
        self.assertEqual(list(self.job()["new"]["assets"]), ["public/assets/sign.png"])
        self.assertIn("NOT measured: 1 data files differ (data.json)", " ".join(answer["notes"]))

    def test_assets_the_engine_could_not_swap_are_warned_first(self):
        answer = ab.submit(self.home, dict(name="t", new=dict(toggles={"a": 1})))
        out = self.home / "ab/out" / answer["job"]
        out.mkdir()
        (out / "result.json").write_text(json.dumps(dict(
            name=answer["job"], status="ok", wall_s=1, still_loading=["here"], assets_swapped=[dict(kind="Material", layer=17, versions=1)],
            asset_warnings=["NOT measured: public/assets/street-props/palm.glb (new side): the props and trees library is cooked whole"])))
        got = ab.status(self.home, answer["job"])
        self.assertTrue(got["warnings"][0].startswith("NOT measured: public/assets/street-props/palm.glb"))
        self.assertIn("still loading", got["warnings"][1])
        self.assertEqual(got["assets_swapped"][0]["layer"], 17)

    def test_a_car_kept_after_its_job_is_asked_for_and_reported(self):
        own = self.engine.parent / "public/assets/vehicles/fleet-v3/sedan-lod0.glb"
        own.parent.mkdir(parents=True)
        own.write_bytes(b"the engine's sedan")
        edited = self.wt / "tmp/sedan.glb"
        edited.parent.mkdir(parents=True)
        edited.write_bytes(b"a red sedan")
        path = "public/assets/vehicles/fleet-v3/sedan-lod0.glb"
        answer = ab.submit(self.home, dict(name="car", new=dict(assets={path: str(edited)}), keep_new=True))
        job = self.job()
        self.assertTrue(job["keep_new"])
        self.assertEqual(Path(job["new"]["assets"][path]).read_bytes(), b"a red sedan")
        out = self.home / "ab/out" / answer["job"]
        out.mkdir()
        (out / "result.json").write_text(json.dumps(dict(name=answer["job"], status="ok", wall_s=1, keep_new=True,
                                                         agent_sets=[dict(files={path: "x"}, cook_s=9.5, gpu_gib=0.4, cpu_gib=0.5)])))
        got = ab.status(self.home, answer["job"])
        self.assertEqual(got["agent_sets"][0]["cook_s"], 9.5)
        self.assertIn("from now on", got["kept"])

    def test_no_engine_says_how_to_start_one(self):
        self.status(host="bench")
        with self.assertRaisesRegex(ValueError, "not the shared live game"):
            ab.submit(self.home, dict(new=dict(toggles={"a": 1})))
        (self.home / "ab/status.json").unlink()
        with self.assertRaisesRegex(ValueError, "one_engine.sh"):
            ab.submit(self.home, dict(new=dict(toggles={"a": 1})))

    def test_an_answer_is_judged_against_the_engines_own_noise(self):
        answer = ab.submit(self.home, dict(name="t", new=dict(toggles={"split": True})))
        self.assertEqual(self.job()["new"]["toggles"], {"split": "true"})
        self.assertEqual(ab.status(self.home, answer["job"])["state"], "queued")
        out = self.home / "ab/out" / answer["job"]
        out.mkdir()
        part = lambda b, n, e, clear=True: dict(base=b, new=n, delta=n - b, proves_ms=e, clear=clear)
        seen = dict(identical=False, max_abs=30, mean_abs=0.2)
        (out / "result.json").write_text(json.dumps(dict(
            name=answer["job"], status="ok", wall_s=12.34, quality="high", size=[1920, 1080],
            segments={"here": dict(gpu_frame_ms=part(14.0, 12.0, 0.3), gpu_serial_ms=dict(city_rest=part(5.0, 3.1, 0.2), sky=part(1.0, 1.1, 0.4, clear=False)),
                                   late_to_water_serial_ms={}, canary_sky_bloom_plus_ao_ms=dict(clean_ms=1.2, runs=dict(base=1.2, new=1.3)))},
            captures=[dict(segment="here", stem="here-f0", null_base_vs_base=dict(display_8bit=seen), new_vs_base2=dict(display_8bit=dict(seen, mean_abs=5.0)),
                           new_vs_base=dict(display_8bit=dict(seen, mean_abs=4.0, max_abs=200), diff_png="here-f0-diff-new.png"))])))
        got = ab.status(self.home, answer["job"])
        self.assertEqual(got["gpu"]["here"]["verdict"], "faster")
        self.assertEqual([p["part"] for p in got["gpu"]["here"]["parts"]], ["city_rest"])
        self.assertEqual(got["pictures"][0]["verdict"], "different all over by a little")
        self.assertNotIn("warnings", got)
        result = json.loads((out / "result.json").read_text())
        result["segments"]["here"]["gpu_frame_ms"].update(clear=False, proves_ms=None)
        result["segments"]["lost"] = dict(gpu_frame_ms=None)
        # a picture whose mean is the repeat's, with the change in a few places
        result["captures"][0].update(new_vs_base=dict(display_8bit=seen, diff_png="d.png"), local_change=dict(areas=66, box=[800, 640, 1180, 760], at=[900, 700], strongest=11.6))
        (out / "result.json").write_text(json.dumps(result))
        got = ab.status(self.home, answer["job"])
        self.assertIn("not proven", got["gpu"]["here"]["verdict"])
        self.assertIn("no GPU times", got["warnings"][0])
        self.assertIn("66 small areas changed, all inside the box [800, 640, 1180, 760]", got["pictures"][0]["verdict"])
        result["captures"][0]["local_change"].update(areas=3)
        (out / "result.json").write_text(json.dumps(result))
        self.assertIn("except 3 small areas (strongest at [900, 700]", ab.status(self.home, answer["job"])["pictures"][0]["verdict"])

    def test_running_marker_left_by_an_idle_engine_is_not_waited_for_forever(self):
        name = ab.submit(self.home, dict(new=dict(toggles={"a": 1})))["job"]
        marker, = (self.home / "ab/queue").glob("*.json")
        marker.rename(self.home / "ab/running" / marker.name)
        self.status(host="live game", job=f"{name} here round 1 base")
        self.assertEqual(ab.status(self.home, name)["state"], "running")
        for current in [None, name + "-other here"]:
            self.status(host="live game", job=current)
            with mock.patch.object(ab, "LOST_S", 0), mock.patch.object(ab.time, "sleep"), \
                    self.assertRaisesRegex(ValueError, "Submit it again"):
                ab.status(self.home, name)

    def test_engine_can_finish_while_its_running_marker_is_being_checked(self):
        name = ab.submit(self.home, dict(new=dict(toggles={"a": 1})))["job"]
        marker, = (self.home / "ab/queue").glob("*.json")
        marker.rename(self.home / "ab/running" / marker.name)

        def finish(_):
            out = self.home / "ab/out" / name
            out.mkdir()
            (out / "result.json").write_text(json.dumps(dict(name=name, status="failed", error="disk full")))

        with mock.patch.object(ab.time, "sleep", finish):
            self.assertEqual(ab.status(self.home, name)["error"], "disk full")

    def test_a_job_lost_with_the_engine_is_not_waited_for(self):
        answer = ab.submit(self.home, dict(new=dict(toggles={"a": 1})))
        for path in (self.home / "ab/queue").glob("*.json"):
            path.unlink()
        with self.assertRaisesRegex(ValueError, "Submit it again"):
            ab.status(self.home, answer["job"], 5)
        with self.assertRaisesRegex(ValueError, "Unknown job"):
            ab.status(self.home, "never-submitted", 5)


if __name__ == "__main__":
    unittest.main()

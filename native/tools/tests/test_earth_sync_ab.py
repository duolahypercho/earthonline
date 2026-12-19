"""Exercise the shared engine's real queue and files without starting another game."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import ab, hot, resident  # noqa: E402

RUST = "native/eo-render/src/lib.rs"
ADDED = "native/eo-render/src/new.rs"
SHADER = "native/eo-render/src/sky/day.wgsl"
CAR = "public/assets/vehicles/fleet-v3/sedan-lod0.glb"
READY = dict(state="ready", id=101, functions=1, what="sky")
OK = subprocess.CompletedProcess(["cargo"], 0)


class SyncAB(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.tree = self.home / "sync/engine"
        self.source = self.tree / "native"
        for folder in ("ab/queue", "ab/running", "hot/base"):
            (self.home / folder).mkdir(parents=True)
        (self.home / "ab/status.json").write_text(json.dumps(dict(
            host="live game", state="idle", pid=os.getpid(), source=str(self.source))))
        (self.home / "hot/base/objects.json").write_text("{}")
        (self.home / "hot/room.json").write_text(json.dumps(dict(pid=os.getpid())))
        for name in (RUST, SHADER, CAR):
            (self.tree / name).parent.mkdir(parents=True, exist_ok=True)
            (self.tree / name).write_bytes(b"combined")

    def queue(self, base, new, **options):
        with ab.Lock(self.home):
            queued = ab.submit_snapshot(self.home, "sync-round", base, new, ["kit_street"], **options)
        file, = (self.home / "ab/queue").glob(f"*-{queued['job']}.json")
        return json.loads(file.read_text())

    def apply(self, plan):
        with ab.Lock(self.home):
            return ab.apply_plan(self.home, self.source, plan, say=lambda _: None)

    def module(self):
        status = self.home / "ab/status.json"
        status.write_text(json.dumps(dict(json.loads(status.read_text()), resident={"abi": 1})))
        name = "native/eo-app/src/play/resident/gameplay.rs"
        path = self.tree / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b"old")
        return name

    def test_interrupted_source_publication_keeps_the_complete_original(self):
        path = self.tree / RUST
        path.chmod(0o640)
        plan = {RUST: (b"combined", b"new")}
        before = set(path.parent.iterdir())
        with mock.patch.object(os, "replace", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                ab.put(self.tree, plan, 1)
        self.assertEqual(set(path.parent.iterdir()), before)
        self.assertEqual(path.read_bytes(), b"combined")
        with path.open("rb") as reader:
            ab.put(self.tree, plan, 1)
            self.assertEqual(reader.read(), b"combined")
        self.assertEqual(path.read_bytes(), b"new")
        self.assertEqual(path.stat().st_mode & 0o777, 0o640)

    def test_source_publication_rejects_redirected_targets(self):
        path = self.tree / RUST
        outside = self.home / "outside.rs"
        outside.write_bytes(b"untouched")
        path.unlink()
        path.symlink_to(outside)
        for new in (b"new", None):
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                ab.put(self.tree, {RUST: (b"combined", new)}, 1)
        self.assertEqual(outside.read_bytes(), b"untouched")
        self.assertTrue(path.is_symlink())

    def test_module_replay_and_branch_coverage_are_independent(self):
        code = dict(called=[], not_called=[])
        report = dict(status="ok", code={"base": code},
                      resident_replay=dict(base="old", new="new", hooks=["view", "motion", "world"]))
        answer = ab.summary(self.home, report)
        self.assertEqual(answer["resident_replay"], report["resident_replay"])
        self.assertFalse(answer.get("warnings"))
        code["not_called"].append("render::load")
        self.assertIn("render::load", ab.summary(self.home, report)["warnings"][0])

    def test_live_module_and_isolated_side_skip_cargo_and_branch_installs(self):
        name = self.module()
        library = self.home / ("a" * 64 + ".dylib")
        with mock.patch.object(hot, "build") as cargo, mock.patch.object(hot, "link") as link, \
                mock.patch.object(resident, "build", return_value=library), \
                mock.patch.object(resident, "publish", return_value={"frames": 77}) as publish:
            answer = self.apply({name: (b"old", b"changed layout")})
            self.assertEqual(answer["resident"]["frames"], 77)
            self.assertFalse(answer["restarted"])
            publish.assert_called_once_with(self.home, os.getpid(), library)
            job = self.queue({name: b"old"}, {})
            swap = json.loads((Path(job["base"]["code"]) / "swap.json").read_text())
            self.assertTrue(swap["resident_only"] and swap["reuse_pipelines"])
            self.assertEqual(swap["resident"], library.stem)
            self.assertEqual((self.tree / name).read_bytes(), b"changed layout")
            cargo.assert_not_called()
            link.assert_not_called()
            publish.assert_called_once()

    def test_failed_migration_restores_accepted_module_and_releases_queue(self):
        name = self.module()
        with mock.patch.object(hot, "build") as cargo, \
                mock.patch.object(resident, "build", return_value=Path("next.dylib")), \
                mock.patch.object(resident, "publish", side_effect=ValueError("lost state")):
            with self.assertRaisesRegex(ValueError, "lost state"):
                self.apply({name: (b"old", b"rejected")})
            self.assertEqual((self.tree / name).read_bytes(), b"old")
            self.assertFalse((self.home / "ab/hold").exists())
            cargo.assert_not_called()

    def test_host_and_abi_stay_behind_layout_guard(self):
        app = "native/eo-app/src/play/resident/"
        edits = {app + f: (b"a", b"b") for f in ("gameplay.rs", "abi.rs", "mod.rs", "host.rs", "loader.rs")}
        self.assertEqual(ab.split_rust({}, edits), (edits, {}))
        host, module = ab.split_rust({"resident": {"abi": 1}}, edits)
        self.assertEqual(set(module), {app + "gameplay.rs"})
        self.assertEqual(set(host), set(edits) - set(module))

    def test_rejected_module_also_reverts_successful_host_swap(self):
        name = self.module()
        plan = {name: (b"old", b"new"), RUST: (b"combined", b"changed")}
        with mock.patch.object(hot, "build", return_value=OK), \
                mock.patch.object(hot, "link", side_effect=[dict(READY, id=1), dict(READY, id=2)]), \
                mock.patch.object(hot, "apply", return_value={"ok": True}) as apply, \
                mock.patch.object(resident, "build", return_value=Path("next.dylib")), \
                mock.patch.object(resident, "publish", side_effect=ValueError("lost state")):
            with self.assertRaisesRegex(ValueError, "lost state"):
                self.apply(plan)
            self.assertEqual([c.kwargs for c in apply.call_args_list],
                             [dict(refresh=False, swap_id=1), dict(refresh=False, swap_id=2)])
            for path, (old, _) in plan.items():
                self.assertEqual((self.tree / path).read_bytes(), old)

    def test_comparison_before_first_module_requires_host_fallback(self):
        name = self.module()
        with self.assertRaisesRegex(ab.RestartRequired, "predates"):
            self.queue({name: None}, {})
        self.assertEqual((self.tree / name).read_bytes(), b"old")

    def test_report_pipeline_reuse_only_after_host_confirmation(self):
        cpu = "native/eo-app/src/play/live.rs"
        path = self.tree / cpu
        path.parent.mkdir(parents=True)
        path.write_bytes(b"before")
        with mock.patch.object(hot, "ask", return_value=READY), \
             mock.patch.object(hot, "build", return_value=OK), \
             mock.patch.object(hot, "apply", return_value=dict(ok=True, reused_pipelines=True)) as took:
            result = self.apply({cpu: (b"before", b"after")})
            self.assertTrue(result["reused_pipelines"])
            took.return_value = dict(ok=True)
            result = self.apply({cpu: (b"after", b"newer"), SHADER: (b"combined", b"edit")})
            self.assertNotIn("reused_pipelines", result)

    def test_combine_and_isolate_against_one_immutable_base(self):
        before = {SHADER: b"original"}
        both = self.queue(before, {})
        only = self.queue(before, {SHADER: b"worktree A"})
        (self.tree / SHADER).write_bytes(b"other")
        self.assertEqual(both["base"], only["base"])
        self.assertEqual(Path(only["base"]["dir"], "sky/day.wgsl").read_bytes(), b"original")
        self.assertEqual(Path(only["new"]["dir"], "sky/day.wgsl").read_bytes(), b"worktree A")
        self.assertIsNone(both["new"]["dir"])
        self.assertEqual(both["segments"], ["kit_street"])
        self.assertEqual(both["rounds"], 2)
        self.assertEqual(both["captures"], [])
        # Even an edit elsewhere moves the running side. Never attribute this stale job to a new version.
        ab.stale(self.home, {"another.wgsl"})
        self.assertIn("shared generation", ab.status(self.home, both["name"])["error"])
        self.assertIn("shared generation", ab.status(self.home, only["name"])["error"])

    def test_rust_removed_for_base_and_reused_without_rebuilding(self):
        extra = self.tree / ADDED
        extra.write_bytes(b"added")
        builds = []

        def build(source, side=False):
            self.assertTrue(side)
            builds.append(((self.tree / RUST).read_bytes(), extra.read_bytes() if extra.exists() else None))
            return OK

        with mock.patch.object(hot, "build", build), mock.patch.object(hot, "link", return_value=READY):
            first = self.queue({RUST: b"old", ADDED: None}, {RUST: b"only A", ADDED: b""})
            second = self.queue({RUST: b"old", ADDED: None}, {})
            blank = self.queue({RUST: b"old", ADDED: b""}, {})
        self.assertEqual(builds, [(b"old", None), (b"only A", b""), (b"old", b"")])
        self.assertEqual(first["base"]["code"], second["base"]["code"])
        self.assertNotEqual(blank["base"]["code"], first["base"]["code"])
        self.assertEqual(extra.read_bytes(), b"added")
        self.assertEqual((self.tree / RUST).read_bytes(), b"combined")

    def test_vehicle_promotion_and_reversion_both_freeze_the_bytes(self):
        new = self.queue({}, {CAR: b"edited"}, keep_new=True, timing=False)
        reset = self.queue({CAR: b"edited"}, {CAR: b"combined"}, keep_new=True)
        self.assertTrue(new["keep_new"])
        self.assertFalse(new["timing"])
        self.assertEqual(new["new"]["assets"], reset["base"]["assets"])
        self.assertEqual(Path(reset["new"]["assets"][CAR]).read_bytes(), b"combined")
        self.assertEqual(Path(new["new"]["assets"][CAR]).read_bytes(), b"edited")

    def test_unmeasurable_changes_are_not_silently_dropped(self):
        for base, new in [({}, {}), ({SHADER: b"combined"}, {}), ({SHADER: None}, {}),
                          ({CAR: b"car"}, {RUST: b"other"}), ({CAR: None}, {}),
                          ({"native/eo-app/src/../../../outside.rs": b"other"}, {}),
                          ({"native/eo-app/build.rs": b"do not run"}, {})]:
            with self.subTest(files=list(base)), self.assertRaises(ValueError):
                self.queue(base, new)
        with mock.patch.object(hot, "build", return_value=OK), \
                mock.patch.object(hot, "link", return_value=dict(state="needs a restart", why=["layout"])):
            with self.assertRaisesRegex(ValueError, "layout"):
                self.queue({SHADER: b"old", RUST: b"other"}, {})
        self.assertEqual((self.tree / RUST).read_bytes(), b"combined")
        self.assertFalse(list((self.home / "ab/queue").glob("*.json")))

    def test_immediate_ack_sees_new_shaders_and_survives_link_return(self):
        answer = self.home / "hot/applied.json"
        answer.write_text('{"ok": false, "error": "from a previous job"}')

        def ask(source, command, *args):
            if command == "link":
                self.assertFalse(answer.exists())
                self.assertEqual((self.tree / SHADER).read_bytes(), b"new shader")
                self.assertEqual((self.tree / RUST).read_bytes(), b"new code")
                for key in ("names", "room"):
                    (self.home / f"hot/{key}.next.json").write_text(json.dumps(dict(pid=os.getpid())))
                answer.write_text('{"id": 101, "ok": true}')
                (self.home / "hot/called.json").write_text('{"id": 100, "not_called":["previous"]}')
                return READY
            self.assertEqual(command, "snapshot")

        immediate = hot.apply

        def calls_ready(_):
            (self.home / "hot/called.json").write_text('{"id": 101, "not_called":["new_function"]}')

        with mock.patch.object(hot, "build", return_value=OK), mock.patch.object(hot, "ask", ask), \
                mock.patch.object(hot.time, "sleep", calls_ready), \
                mock.patch.object(hot, "apply", lambda *a, **kw: immediate(*a, wait_s=0, **kw)):
            result = self.apply({SHADER: (b"combined", b"new shader"), RUST: (b"combined", b"new code")})
        self.assertEqual(result["state"], "joined")
        self.assertIn("new_function", result["notes"][0])
        self.assertFalse((self.home / "ab/hold").exists())

    def test_broken_shader_refresh_restores_previous_text_without_relinking_code(self):
        seen = []

        def refresh(*_, **kwargs):
            self.assertTrue(kwargs["refresh"])
            seen.append((self.tree / SHADER).read_bytes())
            return dict(ok=len(seen) == 2, loaded=True, error="invalid WGSL")

        with mock.patch.object(hot, "apply", refresh), mock.patch.object(hot, "link") as link:
            with self.assertRaisesRegex(ValueError, "invalid WGSL"):
                self.apply({SHADER: (b"combined", b"broken")})
        self.assertEqual(seen, [b"broken", b"combined"])
        link.assert_not_called()
        self.assertFalse((self.home / "ab/hold").exists())

    def test_bad_build_or_link_restores_additions_deletions_and_shared_job_queue(self):
        plan = {SHADER: (b"combined", b"new"), RUST: (b"combined", None), ADDED: (None, b"added")}
        for failure in (OSError("link failed"), dict(state="needs a restart", why=["layout"])):
            with mock.patch.object(hot, "build", return_value=OK), mock.patch.object(hot, "link", side_effect=[failure]):
                with self.assertRaises((OSError, ValueError)):
                    self.apply(plan)
            self.assertFalse((self.home / "ab/hold").exists())
            self.assertEqual((self.tree / SHADER).read_bytes(), b"combined")
            self.assertEqual((self.tree / RUST).read_bytes(), b"combined")
            self.assertFalse((self.tree / ADDED).exists())
        with mock.patch.object(hot, "build", side_effect=[OSError("build failed"), OK]):
            with self.assertRaisesRegex(OSError, "build failed"):
                self.apply(plan)
        self.assertEqual((self.tree / RUST).read_bytes(), b"combined")
        self.assertFalse((self.tree / ADDED).exists())

    def test_stale_plan_and_manual_changes_cannot_overwrite_the_managed_generation(self):
        with self.assertRaisesRegex(ValueError, "since planning"):
            self.apply({SHADER: (b"obsolete", b"new")})
        self.assertEqual((self.tree / SHADER).read_bytes(), b"combined")
        with mock.patch.object(ab, "git", return_value=str(self.home).encode()):
            with self.assertRaisesRegex(ValueError, "managed"):
                ab.join(self.home, self.home)
        with self.assertRaisesRegex(ValueError, "managed"):
            ab.submit(self.home, dict(keep_new=True))


if __name__ == "__main__":
    unittest.main()

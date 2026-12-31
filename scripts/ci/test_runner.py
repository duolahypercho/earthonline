"""Run a real child with the test protocol and a simulated memory counter."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("ci_runner", Path(__file__).with_name("run-tests.py"))
ci = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ci
spec.loader.exec_module(ci)


class GpuExpectation(unittest.TestCase):
    def test_adapter_is_the_only_accepted_failure(self):
        binary = ci.Binary("eo-test", "lib", "unused", Path.cwd(), "0.0.1")
        entry = ci.Expect("needs-gpu", binary.package, binary.target, "mirror", 1)
        for status, output, accepted in [
            ("failed", "no GPU adapter", True),
            ("failed", "a mirror leaked outside its frame", False),
            ("ok", "", False),
            ("ignored", "", False),
        ]:
            with self.subTest(status=status, output=output):
                result = ci.Result(binary, entry.test, status, output=output)
                run = ci.Run(binary, 0.0, int(status == "failed"), [result], suite_seen=True)
                problems, _, counts = ci.check([run], [entry], {entry.key}, [])
                self.assertEqual(not problems, accepted)
                if status == "ignored":
                    self.assertEqual(counts["unexpected"], 1)


class CityProcess(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "report-test"
        self.binary = ci.Binary("eo-test", "lib", str(self.path), self.path.parent, "0.0.1")

    def case(self, status="failed", delta=0, name="city", exit_code=None):
        if exit_code is None:
            exit_code = int(status == "failed")
        self.path.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "assert sys.argv[-2:] == ['--exact', 'city']\n"
            f"print(json.dumps(dict(type='test', event={status!r}, name={name!r}, stdout='lane height')))\n"
            f"print(json.dumps(dict(type='suite', event={status!r})))\n"
            f"sys.exit({exit_code})\n"
        )
        self.path.chmod(0o700)
        run = ci.Run(self.binary, 0.0, 0, suite_seen=True)
        with patch.object(ci, "oom_kills", side_effect=[7, 7 + delta]):
            ci.run_city_test(run, "city", 5)
        return run

    def test_nested_memory_failure_survives_the_parent_panic(self):
        run = self.case(delta=1)
        problems, _, _ = ci.check([run], [], set(), [])
        self.assertTrue(any("memory" in p and "city" in p for p in problems))
        self.assertIn("lane height", run.tests[0].output)
        self.assertEqual(ci.run_record(run)["tests"][0]["oom_kills"], 1)

    def test_a_memory_kill_cannot_hide_behind_a_known_failure_or_a_passing_parent(self):
        known = ci.Expect("fails", "eo-test", "lib", "city", 1)
        for status, expected in [("failed", [known]), ("ok", [])]:
            run = self.case(status, delta=1)
            self.assertTrue(ci.check([run], expected, set(), [])[0])

    def test_an_unrelated_failure_keeps_its_original_reason(self):
        run = self.case()
        problems, _, _ = ci.check([run], [], set(), [])
        self.assertEqual(len(problems), 1)
        self.assertIn("lane height", problems[0])
        self.assertNotIn("memory", problems[0])

    def test_exact_test_must_complete(self):
        self.assertFalse(ci.check([self.case("ok")], [], set(), [])[0])
        self.assertTrue(ci.check([self.case("ok", name="other")], [], set(), [])[0])
        self.assertTrue(ci.check([self.case("ok", exit_code=1)], [], set(), [])[0])

    def test_a_killed_binary_still_yields_one_failure_for_its_own_name(self):
        self.path.write_text("#!/usr/bin/env python3\nimport os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n")
        self.path.chmod(0o700)
        run = ci.Run(self.binary, 0.0, 0, suite_seen=True)
        with patch.object(ci, "oom_kills", side_effect=[2, 3]):
            ci.run_city_test(run, "city", 5)
        self.assertEqual([(t.name, t.status, t.oom_kills) for t in run.tests], [("city", "failed", 1)])
        problems, _, counts = ci.check([run], [], set(), [])
        self.assertEqual(counts["unexpected"], 1)
        self.assertIn("signal 9", problems[0])

    def test_only_an_isolated_linux_ci_test_gets_the_smaller_heap_arenas(self):
        env = {"GITHUB_ACTIONS": "true", "MALLOC_ARENA_MAX": "4", "MALLOC_MMAP_THRESHOLD_": "1048576"}
        with patch.dict(os.environ, env), patch.object(sys, "platform", "linux"):
            ordinary = ci.test_env(self.binary)
            city = ci.test_env(self.binary, city_scale=True)
            self.assertEqual(ordinary["MALLOC_ARENA_MAX"], "4")
            self.assertEqual(city["MALLOC_ARENA_MAX"], "2")
            self.assertLess(int(city["MALLOC_MMAP_THRESHOLD_"]), int(ordinary["MALLOC_MMAP_THRESHOLD_"]))
            self.assertEqual(os.environ["MALLOC_ARENA_MAX"], "4")
            with patch.dict(os.environ, {"GITHUB_ACTIONS": "false"}):
                self.assertEqual(ci.test_env(self.binary, city_scale=True), ci.test_env(self.binary))
            with patch.object(sys, "platform", "darwin"):
                self.assertEqual(ci.test_env(self.binary, city_scale=True), ci.test_env(self.binary))


if __name__ == "__main__":
    unittest.main()

"""Local worktree reservations, scoped proposals and offline diagnostics."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_work as cli  # noqa: E402
import engine_inspector as inspector  # noqa: E402
from earth_perf import store, work  # noqa: E402


LAMP = "interior/item.lamp_intensity"
COLOUR = "interior/item.lamp_colour"


def layer(target, key=LAMP, value=300):
    return {"schema": work.LAYER, "at": {target: {key: value}}}


class Claims(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.settings = inspector.unique(inspector.settings(), "name")

    def call(self, *args):
        return cli.run(cli.parser().parse_args(["--home", str(self.home), *args]))

    def reserve(self, target, key=LAMP, value=300, actor="A"):
        path = self.home / "input.json"
        path.write_text(json.dumps(layer(target, key, value)))
        return self.call("claim", "lamp", "--actor", actor, "--layer", str(path))

    def test_distinct_properties_compose_without_broadening(self):
        a = self.reserve("building/one")
        retry = self.reserve("building/one")
        self.assertTrue(retry["reused"])
        self.assertEqual(a["id"], retry["id"])
        with self.assertRaisesRegex(ValueError, "reserved by A"):
            self.reserve("building/one", value=999, actor="B")
        b = self.reserve("building/one", COLOUR, 3300, "B")
        c = self.reserve("object/one/lamp", value=40, actor="C")
        self.assertEqual(c["related"], [a["id"]])
        out = self.call("compose", *(str(x["id"]) for x in (a, b, c)))
        self.assertEqual(out["at"], {"building/one": {LAMP: 300, COLOUR: 3300},
                                    "object/one/lamp": {LAMP: 40}})
        summary = work.summary(self.home, inspector.ROOT)
        self.assertEqual(len(summary), 3)
        self.assertTrue(all("layer" not in row and "root" not in row for row in summary))

    def test_template_never_widens_a_target_or_creates_global_overrides(self):
        local = layer("building/one")
        copies = work.template(local, ["building/two", "building/three"], self.settings)
        self.assertEqual(set(copies["at"]), {"building/two", "building/three"})
        with self.assertRaises(ValueError):
            work.template(layer("object/one/lamp"), ["building/one"], self.settings)
        for target in ("world", "city/sf", "asset/items/bulb", "object/", "building/x@building/y"):
            with self.assertRaises(ValueError):
                self.reserve(target)
        work.fields(layer("asset/items/bulb@building/one"), self.settings)
        for key, value in ((LAMP, True), (LAMP, 9000), (LAMP, float("nan")), ("fake", 3),
                           ("grass/canopy.lai_per_m", 2), ("interior/item.x", 2)):
            with self.assertRaises(ValueError):
                self.reserve("building/one", key, value)
        with self.assertRaisesRegex(ValueError, "Duplicate key"):
            json.loads('{"at": {}, "at": {}}', object_pairs_hook=work.distinct)

    def test_lease_expiry_and_release_do_not_enable_stale_edits(self):
        with patch.object(work.time, "time", return_value=10):
            first = self.reserve("building/one")
            self.call("renew", str(first["id"]), "--minutes", "1")
        with patch.object(work.time, "time", return_value=72):
            second = self.reserve("building/one", actor="B")
            self.assertNotEqual(first["id"], second["id"])
            for cmd in ("renew", "compose", "release"):
                with self.assertRaises(ValueError):
                    self.call(cmd, str(first["id"]))
            with closing(store.connect(self.home)) as db, self.assertRaises(ValueError):
                work.update(db, work.repository(inspector.ROOT), "foreign", second["id"])
            self.call("release", str(second["id"]))
            self.assertEqual(self.call("list"), [])
            self.assertEqual([r["state"] for r in self.call("list", "--history")], ["released", "expired"])

    def test_two_worktrees_racing_for_a_file_have_one_winner(self):
        gate = threading.Barrier(2)
        def request(root):
            with closing(store.connect(self.home)) as db:
                gate.wait(timeout=5)
                proposal = dict(uses=["source:mesh"], writes=[("file", "mesh")])
                try:
                    return work.reserve(db, "repo", root, root, "head", "test", root, proposal, 60)
                except ValueError as e:
                    self.assertIn("reserved by", str(e))
                    return None
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(1, sum(bool(x) for x in pool.map(request, ["A", "B"])))

    def test_existing_capability_is_required_for_source_changes(self):
        self.assertIn("control:room-local-exposure", self.call("find", "room local exposure"))
        file = "native/eo-render/src/cine_post.rs"
        args = ["claim", "exposure", "--actor", "A", "--file", file, "--reason", "readback"]
        with self.assertRaises(ValueError):
            self.call(*args, "--route", "engine", "--use", "control:missing-entry")
        with self.assertRaises(ValueError):
            self.call(*args, "--route", "project", "--use", "control:room-local-exposure")
        self.call(*args, "--route", "engine", "--use", "control:room-local-exposure")
        self.assertEqual(self.call("list")[0]["writes"], [["file", file]])

    def test_only_cross_file_matches_are_reported(self):
        from collections import defaultdict
        groups = defaultdict(list)
        text = "fn helper() {\n" + "    do_work();\n" * 12 + "}"
        for path in ["one.rs", "two.rs", "other.wgsl"]:
            inspector.repeated_code(path, text, groups)
        inspector.repeated_code("short.rs", "fn helper() {\n    short();\n}", groups)
        self.assertEqual(sorted(len(rows) for rows in groups.values()), [1, 2])

    def test_all_delivery_tasks_are_accounted_for(self):
        text = (inspector.ROOT / "Docs/ENGINE-INFRASTRUCTURE-BLUEPRINT.md").read_text()
        tasks = inspector.unique(inspector.board(text), "id")
        self.assertTrue({f"B{i:02}" for i in range(1, 57)} <= tasks.keys())
        pending, reached = ["B56"], set()
        while pending:
            key = pending.pop()
            if key not in reached:
                reached.add(key)
                pending.extend(tasks[key]["needs"])
        self.assertTrue({f"B{i:02}" for i in range(1, 57)} <= reached)

    def test_observed_overlap_is_not_an_active_conflict_or_timing(self):
        rows = inspector.work_snapshot(dict(state="offline", sessions={
            branch: dict(branch=branch, observed_files=["a.rs"], state="live") for branch in ("a", "b")}), [])
        self.assertEqual(rows[0]["kind"], "Past · live")
        self.assertEqual(rows[0]["overlaps"], {"a.rs": ["b"]})
        self.assertFalse(rows[0]["issue"])
        samples = [dict(id=i, elapsed_s=i, tag="cpu", fps=f, frames=3)
                   for i, f in enumerate((30, 1, 40))]
        _, totals = inspector.timing_snapshot(samples)
        self.assertEqual(totals, {"cpu": dict(count=3, median=30, frames=9)})


if __name__ == "__main__":
    unittest.main()

"""The three controlled shots must describe the same submitted geometry."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import glass_control as verify
if __package__:
    from .test_lumen_receipts import frozen_surfaces
else:
    from test_lumen_receipts import frozen_surfaces


def save(path, value):
    path.write_text(json.dumps(value))


def arm(path, ranked, reproject):
    frozen_surfaces(path, True, glass=reproject)
    args = ["--devlogs", "--sync-capture", "--msaa", "1", "--optics-pbr", "--pbr-transmission", "--nanite-city",
            "--virtual-geometry", "--shared-geometry", "--cluster-view", "--nanite-pages",
            "--nanite-lod", "--no-lamp-kinds", "--glass-by-material" if ranked else "--no-glass-by-material"]
    meta = verify.lumen.read(path / "inputs.json")
    meta["args"] += args
    save(path / "inputs.json", meta)
    for i, name in enumerate(("grove", "crowd")):
        shot = path / (name + ".json")
        data = verify.lumen.read(shot)
        data["command_line"][-2:-2] = args
        serial = (i + 1) * 72
        data["cluster_geometry"] = dict(submitted_serial=serial, consumed_serial=serial, visible=5, triangles=21,
                                        shared_geometry=True, nanite_pages=dict(applied=True, requested=True,
                                        nanite_lod=True, fallback=None))
        commands = dict(listed=5, issued=5, triangles=20, set_sha256=str(i + 1)*64,
                        issued_sha256=("a" if ranked else "b")*64)
        record = dict(shot_frame=72, submitted_serial=serial, requested=ranked, clustered=True,
                      state="measured", after_water=True, owner="ordered_material" if ranked else "cull_list",
                      fallback_reason=None if ranked else "glass_by_material_disabled", draws=1, scatters=int(ranked),
                      bound=None if ranked else 12, listed=5, commands=commands)
        if ranked:
            commands["ordered"] = dict(placed=5, unplaced=0, duplicate_places=0, calls=3,
                                       general=2, plain=1, sealed=2, matches_ranked_order=True)
            record["order_limits"] = dict(split=0, crossed=0, left=0, pairs=3)
        data["taa"]["lumen_evidence"]["receivers"]["glass_submission"] = record
        save(shot, data)


class GlassControl(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.paths = [Path(work.name) / label for label, _, _ in verify.ARMS]
        for path, (_, ranked, reproject) in zip(self.paths, verify.ARMS):
            arm(path, ranked, reproject)

    def invoke(self, *paths):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            status = verify.main([str(p) for p in paths or self.paths])
        return status, json.loads(out.getvalue()) if out.getvalue() else {}, err.getvalue()

    def test_matched_submissions_and_projected_evidence_are_distinct(self):
        status, report, err = self.invoke()
        self.assertEqual(status, 0, err)
        self.assertEqual(report["state"], "measured")
        self.assertEqual(len(report["observations"]), 2)
        for pose in report["observations"]:
            self.assertEqual(pose["pixels"]["on"]["state"], "measured")
            self.assertEqual(pose["pixels"]["off"]["state"], "fallback")
            self.assertEqual(pose["pixels"]["general"]["state"], "measured")
            submissions = pose["submissions"]
            self.assertNotEqual(submissions["general"]["commands"]["issued_sha256"],
                                submissions["on"]["commands"]["issued_sha256"])

    def check_bad(self, n, part, bad, status=2):
        path = self.paths[n] / "crowd.json"
        original = path.read_bytes()
        data = json.loads(original)
        target = data
        *prefix, key = part.split(".")
        for k in prefix:
            target = target[k]
        if bad is ...:
            target.pop(key)
        else:
            target[key] = bad
        save(path, data)
        code, report, err = self.invoke()
        path.write_bytes(original)
        self.assertEqual(code, status, (part, err))
        self.assertNotEqual(report.get("state"), "measured", part)

    def test_command_gaps_cannot_pass(self):
        base = "taa.lumen_evidence.receivers.glass_submission."
        for n, part, bad in (
                (0, "state", "incomplete"), (0, "commands", ...), (1, "owner", "ordered_general"),
                (0, "clustered", False), (1, "requested", False), (1, "submitted_serial", 72),
                (2, "shot_frame", 144), (2, "after_water", False), (0, "age", 2),
                (1, "draws", True), (1, "scatters", 0), (1, "draws", 2), (2, "scatters", 1),
                (2, "commands.ordered", {}), (2, "fallback_reason", "glass_runs_bypassed"),
                (0, "bound", 9), (2, "bound", 4), (0, "listed", 0), (1, "commands.issued", 4),
                (2, "commands.set_sha256", "c"*64), (2, "commands.triangles", 19),
                (1, "commands.issued_sha256", "d"*64), (2, "commands.issued_sha256", "bad"),
                (0, "commands.ordered.matches_ranked_order", False), (1, "commands.ordered.placed", 4),
                (1, "commands.ordered.unplaced", 1), (1, "commands.ordered.duplicate_places", 1),
                (0, "commands.ordered.plain", 0), (0, "commands.ordered.calls", 2)):
            with self.subTest(n=n, part=part):
                self.check_bad(n, base + part, bad)

    def test_camera_build_clock_controls_and_saved_pixels(self):
        for n, part, bad in (
                (2, "resolved.eye", [1, 2, 3]), (2, "build.exe_sha256", "a"*64),
                (1, "cluster_geometry.consumed_serial", 72), (0, "cluster_geometry.nanite_pages.applied", False),
                (2, "taa.lumen_evidence.receivers.trace_submissions.ray_glass", "disabled"),
                (1, "taa.lumen_evidence.receivers.glass_layers.reason", "texture_atomics_unavailable"),
                (0, "taa.lumen_evidence.receivers.glass_layers.double_changed_sample.selected_mirror_m", 3)):
            self.check_bad(n, part, bad)
        for paths in (self.paths[::-1], [self.paths[0], self.paths[1], self.paths[0]]):
            self.assertEqual(self.invoke(*paths)[0], 2)
        for path in self.paths[2].glob("*.json"):
            if path.stem in ("crowd", "grove"):
                data = verify.lumen.read(path)
                data["command_line"].insert(1, "--lamp-kinds")
                save(path, data)
        self.assertEqual(self.invoke()[0], 2)

    def test_explicit_control_and_frozen_plan_are_required(self):
        target = self.paths[2] / "inputs.json"
        original = target.read_bytes()
        for bad in ("--glass-by-material", "--no-glass-by-material", "--unrelated"):
            data = json.loads(original)
            data["args"].append(bad)
            save(target, data)
            self.assertEqual(self.invoke()[0], 2)
        target.write_bytes(original)
        (self.paths[0] / "capture/shots.json").write_text("[]")
        self.assertEqual(self.invoke()[0], 2)

    def test_ordered_general_only_warmup_cannot_establish_material_coverage(self):
        for path in self.paths[:2]:
            file = path / "crowd.json"
            data = verify.lumen.read(file)
            row = data["taa"]["lumen_evidence"]["receivers"]["glass_submission"]
            row["commands"]["ordered"].update(general=5, plain=0, sealed=0)
            save(file, data)
        code, report, _ = self.invoke()
        self.assertEqual(code, 1)
        self.assertIn("Missing general or specialized panes", report["observations"][1]["gaps"])

    def test_partial_pixels_do_not_receive_the_command_result(self):
        for n in (0, 2):
            self.check_bad(n, "taa.lumen_evidence.receivers.glass_layers.double_changed_sample.selected_mirror_m", 0, 1)
        for path in self.paths[:2]:
            file = path / "crowd.json"
            data = verify.lumen.read(file)
            data["taa"]["lumen_evidence"]["receivers"]["glass_submission"]["order_limits"]["crossed"] = 1
            save(file, data)
        self.assertEqual(self.invoke()[0], 1)


if __name__ == "__main__":
    unittest.main()

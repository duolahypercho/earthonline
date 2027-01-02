"""Isolated posed clip dispatch. There is no native launch or device use here."""
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import posed_import as posed, proof, release


PLACEMENT = "sf-building-261137070"
KEY = "261137070"
SPEC = dict(name="posed-check", track_models=[KEY], keys=[
    dict(t=0, eye=[161, 76.2, -1525.9], look_at=[137.8, 76.2, -1525.9]),
    dict(t=0.1, eye=[160, 76.2, -1525.9], look_at=[137.8, 76.2, -1525.9]),
])
ARGS = ["--play-look", "--cluster-view", "--virtual-shadow-maps"]


class PosedImportTests(unittest.TestCase):
    def test_generator_has_raised_panel_and_distinct_rigid_strip(self):
        files, info = posed.generate(PLACEMENT)
        self.assertEqual((files, info), posed.generate(PLACEMENT))
        self.assertEqual(KEY, info["track_id"])
        self.assertNotEqual(PLACEMENT, info["track_id"])
        asset = info["asset"]
        data = files[Path("public" + asset["url"])]
        self.assertEqual((posed.digest(data), len(data)), (asset["sha256"], asset["bytes"]))
        header = struct.unpack_from("<4sIIII", data)
        self.assertEqual(header[:3], (b"glTF", 2, len(data)))
        size = header[3]
        doc = json.loads(data[20:20+size])
        self.assertEqual(doc["meshes"][0]["weights"], [0.5])
        self.assertNotIn("weights", doc["meshes"][1])
        self.assertNotIn("targets", doc["meshes"][1]["primitives"][0])
        first = doc["meshes"][0]["primitives"][0]
        delta = doc["accessors"][first["targets"][0]["POSITION"]]
        start = size + 28 + doc["bufferViews"][delta["bufferView"]]["byteOffset"]
        offsets = [struct.unpack_from("<3f", data, start + 12*i)[2] for i in range(delta["count"])]
        self.assertEqual(offsets[0], 0)
        self.assertGreater(offsets[len(offsets)//2], 0)
        for i, mesh in enumerate(doc["meshes"]):
            p = mesh["primitives"][0]
            self.assertEqual(p["material"], i)
            self.assertEqual(doc["accessors"][p["indices"]]["count"], (6144, 384)[i])

    def test_arbitrary_input_and_stock_alias_are_rejected(self):
        for key in (None, "", KEY, PLACEMENT + "/x", "/tmp/test", "sf-building-0"):
            with self.assertRaises(ValueError):
                posed.generate(key)
        args = [*ARGS, "--clip", "camera.json"]
        for root, mode, extras in [(Path("/"), "--clip", []), (posed.ROOT, "--bench", []),
                                   (posed.ROOT, "--clip", ["--cache", "/tmp"]),
                                   (posed.ROOT, "--clip", ["--no-models"])]:
            with self.assertRaises(ValueError):
                posed.controls(root, mode, [*args, *extras], PLACEMENT)
        with tempfile.TemporaryDirectory() as folder:
            camera = Path(folder) / "plan.json"
            for spec in [dict(SPEC, track_models=[PLACEMENT]), dict(SPEC, name="stock"), [SPEC, SPEC]]:
                release.save_json(camera, spec)
                with self.assertRaises(ValueError):
                    posed.clip(camera, KEY)

    def test_temp_tree_rejects_tampered_data_or_links(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as lifetime:
            report = Path(folder)
            camera = report / "clip.json"
            release.save_json(camera, SPEC)
            trial = posed.Fixture(lifetime, PLACEMENT, camera, report)
            trial.verify()
            path, data = next(iter(trial.files.items()))
            (trial.root / path).write_bytes(data + b" ")
            with self.assertRaisesRegex(ValueError, "Changed posed fixture"):
                trial.verify()
            (trial.root / path).write_bytes(data)
            (trial.root / "public/data").unlink()
            with self.assertRaisesRegex(ValueError, "Changed fixture data link"):
                trial.verify()

    def test_dispatch_keeps_release_owner_and_checks_the_real_registration(self):
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            camera = home / "clip.json"
            release.save_json(camera, [SPEC])
            report = home / "result"
            wrapper, binary = home / "run-eo.sh", home / "eo-app"
            wrapper.touch()
            binary.write_bytes(b"test executable")
            roots = []

            def observe(command, *, cwd, env, **kwargs):
                self.assertEqual(command[:2], [wrapper, binary])
                self.assertEqual(cwd, posed.ROOT / "native")
                self.assertEqual(env["EO_RUN_FINAL"], "1")
                root = Path(env["EO_REPO_ROOT"])
                roots.append(root)
                self.assertIn(posed.ROOT, root.parents)
                self.assertEqual(Path(env["EO_NATIVE_CACHE"]), root / "native/cache")
                self.assertTrue((root / "public/data/sf/sf-city.json.gz").is_file())
                module = root / posed.BUILDINGS / "b261137070.js"
                self.assertFalse(module.is_symlink())
                entry = json.loads(module.read_bytes().split(b"Object.freeze(", 1)[1].rsplit(b");", 1)[0])
                asset = entry["assets"]["exterior"]
                glb = root / ("public" + asset["url"])
                sha = posed.digest(glb.read_bytes())
                self.assertEqual(sha, asset["sha256"])
                parts = [dict(part=i, index_count=n, resolved_material=i+8, upload_sha256="e"*64,
                              registered_original_material=i, baked_pose=None)
                         for i, n in enumerate((6144, 384))]
                parts[0]["baked_pose"] = int.from_bytes(bytes.fromhex(sha)[:8], "little")
                row = dict(id=entry["id"], record=KEY, source=asset["url"], revision=sha,
                           upload=dict(parts=parts), ready=True, state="Resident")
                build = dict(commit="a"*40, profile="release", checkout_commit="a"*40,
                             checkout_changed_tracked_files=0, exe_sha256=posed.digest(binary.read_bytes()))
                doc = dict(name=SPEC["name"], mode="clip", switches={"play_look": True},
                           command_line=list(map(str, command[1:])),
                           width=320, height=180, time_of_day=13, weather="clear", world_time_s=0, build=build,
                           sequence=dict(keys=SPEC["keys"], written_frames=2, written_fps=10,
                                         sim_fps=60, seconds=0.1, fov_deg=52),
                           frames=[dict(tracked_models=dict(models=[row]))]*2)
                release.save_json(report / "posed-check.json", doc)
                return 0

            with patch.object(proof, "revision", return_value="a"*40) as revision, \
                 patch.object(proof, "build", return_value=binary), \
                 patch.object(proof.subprocess, "call", side_effect=observe) as launch, \
                 patch.object(release, "take_lock", return_value=(nullcontext(), None)) as lock, \
                 patch.object(release, "release_window", return_value=nullcontext()) as window, \
                 patch.object(Path, "home", return_value=home), \
                 patch.dict(os.environ, EO_REPO_ROOT="/tmp/untrusted", EO_NATIVE_CACHE="/tmp/untrusted"):
                proof.execute(home, wrapper, posed.ROOT, report, ["--clip", str(camera), *ARGS],
                              posed_import=PLACEMENT, wait_for_worker=True)
                self.assertGreaterEqual(revision.call_count, 3)
                launch.assert_called_once()
                lock.assert_called_once_with(home, wait=True)
                window.assert_called_once_with(home, wrapper)
                launch.side_effect = None
                launch.return_value = 0
                stock = home / "stock"
                proof.execute(home, wrapper, posed.ROOT, stock, ["--clip", str(camera), *ARGS])
                env = launch.call_args.kwargs["env"]
                self.assertEqual(env["EO_REPO_ROOT"], str(posed.ROOT))
                self.assertNotIn("EO_NATIVE_CACHE", env)
                self.assertNotIn("posed_import", release.load_json(stock / "inputs.json", {}))
            self.assertFalse(roots[0].exists())
            self.assertEqual(posed.check(report)["pose_bound_frames"], 2)
            path = report / "posed-check.json"
            doc = release.load_json(path, {})
            model = doc["frames"][1]["tracked_models"]["models"][0]
            upload = model.pop("upload")
            release.save_json(path, doc)
            with self.assertRaisesRegex(ValueError, "Missing resident test upload"):
                posed.check(report)
            model["upload"] = upload
            parts = upload["parts"]
            for i, wrong in [(1, 0), (0, None)]:
                parts[i]["registered_original_material"] = wrong
                release.save_json(path, doc)
                with self.assertRaisesRegex(ValueError, "Wrong test model upload"):
                    posed.check(report)
                parts[i]["registered_original_material"] = i
            parts[0]["baked_pose"] = None
            release.save_json(path, doc)
            with self.assertRaisesRegex(ValueError, "Missing exact authored pose"):
                posed.check(report)
            for p in parts:
                p["registered_original_material"] = None
            release.save_json(path, doc)
            self.assertEqual(posed.check(report)["pose_bound_frames"], 1)
            doc["frames"][1]["tracked_models"]["models"][0]["id"] = PLACEMENT
            release.save_json(path, doc)
            with self.assertRaisesRegex(ValueError, "generated test registration"):
                posed.check(report)


if __name__ == "__main__":
    unittest.main()

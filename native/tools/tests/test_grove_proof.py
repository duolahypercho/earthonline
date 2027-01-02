"""Exercise grove identity, fallback and motion across fixed-light camera pairs."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import grove_proof as proof

if __package__:
    from .test_light_receipts import clip_fixture
else:
    from test_light_receipts import clip_fixture


ARGS = "--shots cam --nanite-pages --nanite-lod --nanite-foliage --grove-trees --nanite-groves --sync-capture".split()


def frame(enabled=True, source=4, gen=5):
    pair = dict(source=source, slot=1, generation=gen, camera=True, c0=True, history=True)
    lanes = {k+"_sources": [source] for k in proof.PASSES}
    base = dict(requested=2, original_fallback=1, pairs=[pair], **lanes)
    packed = dict(pairs=[dict(pair, samples=31, pages=2)] if enabled else [],
                  original_fallback_sources=[10], triangle_fallback_sources=[] if enabled else [source],
                  stale_rejections=[], reasons={} if enabled else {"grove voxels unavailable": 1},
                  **(lanes if enabled else {k: [] for k in lanes}))
    voxel = dict(requested=enabled, prepared=int(enabled), samples=31 if enabled else 0,
                 species={"tea": packed}, triangle_fallback=int(not enabled), original_fallback=1,
                 stale_rejections=0, fallback="original grove ranges still active" if enabled else "grove voxels disabled", **{k+"_draws": int(enabled) for k in proof.PASSES})
    return dict(species={"tea": base}, sources=12, serial=12, slots=2, active_pairs=1,
                worker_lost=False, parked=False, requested=2, original_fallback=1, voxels=voxel,
                **{k+"_draws": 1 for k in proof.PASSES})


def check(data, enabled=True, generations=None):
    return proof.register(data, enabled, {} if generations is None else generations, {})


class GroveTests(unittest.TestCase):
    def test_disabled_retains_original_and_paired_triangles(self):
        row = check(frame(False), False)
        self.assertEqual(row["species"]["tea"]["control_camera"], [4])
        self.assertEqual(row["counts"]["original_fallback"], 1)
        self.assertRaises(ValueError, check, frame(), False)

    def test_generation_cannot_change_owner_until_retired(self):
        slots = {}
        check(frame(), generations=slots)
        self.assertRaises(ValueError, check, frame(source=3), True, slots)
        older = frame(source=3, gen=11)
        older["serial"] = 13
        self.assertRaisesRegex(ValueError, "stale slot", check, older, True, slots)
        fresh = frame(source=3, gen=13)
        fresh["serial"] = 14
        row = check(fresh, generations=slots)
        self.assertEqual(row["species"]["tea"]["voxel_replacements"][0]["previous_source"], 4)
        self.assertEqual(row["species"]["tea"]["slots_changed"], 1)
        self.assertRaises(ValueError, check, frame(), True, slots)

    def test_no_partial_stale_duplicate_or_overlapping_ownership(self):
        for name, data in (("camera_sources", [4, 4]), ("c0_sources", [1]),
                           ("virtual_page_sources", []), ("velocity_sources", []),
                           ("original_fallback_sources", [4]), ("triangle_fallback_sources", [4]),
                           ("stale_rejections", [4]), ("pairs", [])):
            with self.subTest(name=name):
                f = frame()
                f["voxels"]["species"]["tea"][name] = data
                self.assertRaises(ValueError, check, f)
        f = frame()
        f["voxels"]["species"]["tea"]["pairs"][0]["generation"] = 6
        self.assertRaises(ValueError, check, f)

    def test_issue_counts_check_triangle_and_voxel_owners(self):
        for enabled in (False, True):
            for lane in proof.PASSES:
                key = lane + "_draws"
                for invalid in (0, True, None, 2):
                    if lane == "virtual_page" and invalid == 2:
                        continue
                    with self.subTest(enabled=enabled, lane=lane, draws=invalid):
                        f = frame(enabled)
                        f[key] = invalid
                        self.assertRaisesRegex(ValueError, "submission count", check, f, enabled)
            f = frame(enabled)
            f["virtual_page_draws"] = 3
            self.assertEqual(check(f, enabled)["issued"]["virtual_page"], 3)
            f["species"]["tea"]["virtual_page_sources"] = []
            f["voxels"]["species"]["tea"]["virtual_page_sources"] = []
            f["voxels"]["virtual_page_draws"] = 0
            self.assertRaisesRegex(ValueError, "submission count", check, f, enabled)

    def test_mixed_species_draw_each_resident_once(self):
        data = frame()
        fallback = frame(False, source=5, gen=6)
        base, packed = fallback["species"]["tea"], fallback["voxels"]["species"]["tea"]
        base["pairs"][0]["slot"] = 0
        packed["original_fallback_sources"] = [11]
        packed["reasons"] = {"pending": 1}
        data["species"]["oak"] = base
        data["voxels"]["species"]["oak"] = packed
        data.update(requested=4, original_fallback=2, active_pairs=2)
        data["voxels"].update(original_fallback=2, triangle_fallback=1)
        for lane in proof.PASSES:
            data[lane + "_draws"] = 2
        result = check(data)
        self.assertEqual(result["issued"]["camera"], 2)
        self.assertEqual(result["counts"]["camera_draws"], 1)
        data["camera_draws"] = 3
        self.assertRaisesRegex(ValueError, "submission count", check, data)

    def test_shadow_only_requires_matching_control_in_the_same_pose(self):
        def side(enabled, source):
            data = frame(enabled, source)
            for record in (data, data["voxels"]):
                tea = record["species"]["tea"]
                for pair in tea["pairs"]:
                    pair["camera"] = False
                for lane in ("camera", "velocity"):
                    tea[lane + "_sources"] = []
                    record[lane + "_draws"] = 0
            return check(data, enabled)

        wind = dict(active=True, amplitude=0.1, speed_norm=0.3, clock_s=0)
        rows = [dict(wind=wind, on=side(True, i), off=side(False, j)) for i, j in [(4, 5), (5, 4)]]
        report = proof.coverage(rows)
        self.assertEqual(report["shadow_only"], 0)
        self.assertIn("shadow-only draws", report["gaps"])
        rows[0]["off"] = side(False, 4)
        report = proof.coverage(rows)
        self.assertEqual(report["shadow_only"], 1)
        self.assertNotIn("shadow-only draws", report["gaps"])

    def test_stale_grove_serial_is_rejected_independently_on_either_capture(self):
        def pose(_run, i):
            return dict(frame=(i + 1) * proof.lights.FRAMES, camera=[0, 1, 0, 0, 0, 45], weather={}, size=[1, 1],
                        time_of_day=12), [0.1]

        def run(folder):
            args = ARGS + [proof.SWITCHES[folder.name == "on"]]
            return dict(common=args, settings={}, poses=[dict(name=n) for n in ("a", "b")],
                        commit="c", requested={}, reference={}, folder=folder)

        def save(folder, name, serial):
            data = frame(folder.name == "on")
            data["serial"] = serial
            build = dict(commit="c", checkout_commit="c", profile="release",
                         checkout_changed_tracked_files=0, exe_sha256="0" * 64)
            props = dict(groves=data, wind=dict(active=True, amplitude=0.1, speed_norm=0.3, clock_s=1, eye=[0, 1, 0], direction=[1, 0]))
            shot = dict(build=build, command_line=["app", *run(folder)["common"], "--out", str(folder)],
                        nanite_foliage=dict(props=props))
            (folder / (name + ".json")).write_text(json.dumps(shot))

        with TemporaryDirectory() as tmp, patch.object(proof.lights, "plan", run), patch.object(proof.lights, "pose", pose):
            on, off = Path(tmp) / "on", Path(tmp) / "off"
            for folder, first in ((on, 21), (off, 12)):
                folder.mkdir()
                save(folder, "a", first)
                save(folder, "b", first + 1)
            self.assertEqual(proof.pair(on, off)["poses"][1]["off"]["serial"], 13)
            save(off, "b", 12)
            self.assertRaisesRegex(ValueError, "stale grove serial", proof.pair, on, off)
            save(off, "b", 13)
            save(on, "b", 19)
            self.assertRaisesRegex(ValueError, "stale grove serial", proof.pair, on, off)

    def test_velocity_requires_camera_history(self):
        f = frame()
        f["voxels"]["species"]["tea"]["pairs"][0]["history"] = False
        f["species"]["tea"]["pairs"][0]["history"] = False
        self.assertRaises(ValueError, check, f)

    def test_only_same_camera_owner_at_two_wind_clocks_counts(self):
        def pose(clock):
            return dict(wind=dict(active=True, amplitude=0.1, speed_norm=0.3, clock_s=clock),
                        on=check(frame()), off=check(frame(False), False))
        rows = [pose(0), pose(0)]
        self.assertEqual(proof.coverage(rows)["moving_species"], [])
        rows[1]["wind"]["clock_s"] = 1.25
        self.assertEqual(proof.coverage(rows)["moving_species"], ["tea"])
        self.assertEqual(proof.coverage(rows)["state"], "partial")
        rows[1]["off"]["species"]["tea"]["control_camera"] = [8]
        self.assertEqual(proof.coverage(rows)["moving_species"], [])

    def test_prepared_totals_and_fallback_reasons_match_physical_owners(self):
        for field, value in (("prepared", 2), ("samples", 1), ("samples", 32),
                             ("fallback", None)):
            with self.subTest(field=field, value=value):
                f = frame()
                f["voxels"][field] = value
                self.assertRaises(ValueError, check, f)
        f = frame(False)
        f["voxels"]["species"]["tea"]["stale_rejections"] = [4]
        f["voxels"]["stale_rejections"] = 1
        self.assertRaisesRegex(ValueError, "stale rejections", check, f, False)
        f = frame(False)
        f["voxels"]["fallback"] = None
        self.assertRaisesRegex(ValueError, "disabled fallback", check, f, False)
        f = frame(False)
        f["voxels"]["species"]["tea"]["reasons"][""] = 0
        self.assertRaises(ValueError, check, f, False)

    def test_missing_whole_camera_or_sun_draw_is_detected(self):
        for lane in ("camera", "c0"):
            f = frame()
            for section in (f, f["voxels"]):
                section["species"]["tea"][lane + "_sources"] = []
                section[lane + "_draws"] = 0
            self.assertRaisesRegex(ValueError, "owner", check, f)

    def test_fallback_churn_is_not_a_voxel_slot_replacement(self):
        slots = {}
        check(frame(), generations=slots)
        pending = frame(False, source=3, gen=14)
        pending["serial"] = 16
        pending["voxels"].update(requested=True, fallback="grove voxel upload pending")
        pending["voxels"]["species"]["tea"]["reasons"] = {"grove voxel upload pending": 1}
        side = check(pending, generations=slots)
        self.assertEqual(side["counts"]["slot_changes"], 1)
        tea = side["species"]["tea"]
        self.assertEqual(tea["triangle_sources"], [3])
        self.assertEqual(tea["original_sources"], [10])
        self.assertEqual(tea["reasons"], {"grove voxel upload pending": 1})
        self.assertEqual(tea["stale_sources"], [])
        self.assertFalse(side["species"]["tea"]["voxel_replacements"])
        control = frame(False, source=3, gen=14)
        control["serial"] = 16
        row = dict(wind={"active":False}, on=side, off=check(control, False))
        self.assertIn("voxel slot replacement", proof.coverage([row])["gaps"])
        complete = frame(True, source=3, gen=14)
        complete["serial"] = 17
        row["on"] = check(complete, generations=slots)
        self.assertEqual(proof.coverage([row])["voxel_slot_changes"], 1)

    def test_packet_shape_is_stable_for_the_same_source(self):
        slots, owners = {}, {}
        proof.register(frame(), True, slots, owners)
        changed = frame()
        changed["serial"] += 1
        changed["voxels"]["species"]["tea"]["pairs"][0]["pages"] += 1
        self.assertRaisesRegex(ValueError, "packet", proof.register, changed, True, slots, owners)

    def test_wind_requires_the_actual_camera_and_a_finite_direction(self):
        wind = dict(eye=[0, 1, 2], direction=[0, 1], active=True,
                    amplitude=0.05, speed_norm=0.3, clock_s=2)
        for k, v in (("direction",[1, float("nan")]), ("direction",[0,0]), ("eye",[3,4,5]),
                     ("clock_s", -1), ("speed_norm", 1.1), ("active", 1)):
            with self.subTest(k=k):
                self.assertRaises(ValueError, proof.wind_snapshot,
                                  {"wind":dict(wind, **{k:v})}, [0, 1, 2, 0, 0, 72])

    def test_isolated_switch_and_prerequisites(self):
        args = ARGS
        self.assertEqual(proof.common(args+["--grove-voxels"], True),
                         proof.common(args+["--no-grove-voxels"], False))
        for flags in (args, args+["--grove-voxels", "--no-grove-voxels"],
                      args[:-1]+["--grove-voxels"]):
            self.assertRaises(ValueError, proof.common, flags, True)


class MotionControls(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = (Path(tmp.name) / s for s in ("on", "off"))
        for enabled, folder in ((True, self.on), (False, self.off)):
            clip_fixture(folder)
            plan = folder / "inputs.json"
            info = json.loads(plan.read_text())
            info["args"].extend(ARGS[2:] + ["--cluster-view", "--weather-fx", "--foliage-velocity",
                                           "--stable-car-shadows", proof.SWITCHES[enabled]])
            plan.write_text(json.dumps(info))
            path = folder / "road.json"
            doc = json.loads(path.read_text())
            doc["command_line"] = ["app", "--sealed-rooms", "--measured-defaults", "--clip",
                                   str(folder / "capture/clip.json"), *info["args"][2:], "--out", str(folder)]
            doc["build"].update(commit="a"*40, exe_sha256="1"*64)
            for n, row in enumerate(doc["frames"]):
                wind = dict(eye=row["eye"], direction=[0, 1], active=True,
                            amplitude=0.1, speed_norm=0.3, clock_s=n / 10)
                row["nanite_foliage"] = dict(props=dict(wind=wind, groves=self.grove(enabled, n)))
            path.write_text(json.dumps(doc))

    @staticmethod
    def grove(enabled, n):
        grove = frame(enabled, source=6 if n == 2 else 4, gen=20 if n == 2 else 5)
        shrub = frame(enabled, source=5, gen=6)
        grove.update(serial=12 + n*6, slots=4, requested=4, active_pairs=2, original_fallback=2)
        grove["voxels"].update(prepared=2*int(enabled), samples=62*int(enabled),
                               triangle_fallback=2*int(not enabled), original_fallback=2)
        shrub["voxels"]["species"]["tea"]["original_fallback_sources"] = [11]
        for record, extra in ((grove, shrub), (grove["voxels"], shrub["voxels"])):
            tea = record["species"]["tea"]
            if n == 2:
                for pair in tea["pairs"]:
                    pair.update(camera=False, history=False)
                for lane in ("camera", "velocity"):
                    tea[lane + "_sources"] = []
                    record[lane + "_draws"] = 0
            other = extra["species"]["tea"]
            for pair in other["pairs"]:
                pair["slot"] = 0
            record["species"]["shrub"] = other
            for lane in proof.PASSES:
                record[lane + "_draws"] += extra[lane + "_draws"]
        return grove

    def test_clip_rejects_a_different_native_prefix_or_camera_path(self):
        path = self.off / "road.json"
        original = path.read_text()
        for index, value in ((1, "--another-default"), (4, "different-camera.json")):
            doc = json.loads(original)
            doc["command_line"][index] = value
            path.write_text(json.dumps(doc))
            with self.subTest(value=value), self.assertRaises(ValueError):
                proof.clip_pair(self.on, self.off)

    def test_clip_checks_camera_pages_motion_and_slot_reuse(self):
        report = proof.clip_pair(self.on, self.off)
        self.assertEqual(report["state"], "observed")
        self.assertEqual(report["moving_species"], ["shrub", "tea"])
        self.assertEqual(report["voxel_slot_changes"], 1)
        self.assertEqual(report["shadow_only"], 1)
        self.assertEqual(report["poses"][2]["sim_frame"], 12)

    def test_control_missing_velocity_never_earns_motion_credit(self):
        path = self.off / "road.json"
        doc = json.loads(path.read_text())
        for row in doc["frames"]:
            grove = row["nanite_foliage"]["props"]["groves"]
            grove["velocity_draws"] = 0
            for species in grove["species"].values():
                species["velocity_sources"] = []
        path.write_text(json.dumps(doc))
        report = proof.clip_pair(self.on, self.off)
        self.assertEqual(report["state"], "partial")
        self.assertFalse(report["moving_species"])

    def test_clip_rejects_stale_camera_clock_slots_and_launch_inputs(self):
        path = self.off / "road.json"
        data = path.read_bytes()
        for field in ("camera", "wind", "slot", "serial", "weather", "binary", "command", "sun"):
            with self.subTest(field=field):
                doc = json.loads(data)
                row = doc["frames"][1]
                props = row["nanite_foliage"]["props"]
                if field == "camera":
                    row["eye"][0] += 1
                elif field == "wind":
                    props["wind"]["clock_s"] += 0.1
                elif field == "slot":
                    props["groves"]["species"]["shrub"]["pairs"][0]["generation"] = 5
                elif field == "serial":
                    props["groves"]["serial"] -= 1
                elif field == "weather":
                    doc["weather"] = "rain"
                elif field == "binary":
                    doc["build"]["exe_sha256"] = "2" * 64
                elif field == "command":
                    doc["command_line"].insert(-2, "--no-grove-trees")
                else:
                    row["virtual_shadow_maps"]["interval"]["first_sim_frame"] += 1
                path.write_text(json.dumps(doc))
                self.assertRaises(ValueError, proof.clip_pair, self.on, self.off)

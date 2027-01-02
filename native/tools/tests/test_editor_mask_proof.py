"""Exercise public editor requests and failures without starting the game."""
import base64
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import editor_proof as proof


class EditorMaskProofTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.report = Path(root.name)
        self.flags = ["--play", "--park-aaa-assets", "--park-conservatory"]
        self.asset = "plant/imported/cluster/specimen"
        self.owner = "asset/" + self.asset
        self.target = "object/" + self.asset + "/near"
        self.sibling = "object/" + self.asset + "/far"
        self.trace = []
        self.requests = []
        self.version = 0
        self.frame = 0
        self.writes = 0
        self.modes = set()
        self.commit = "a" * 40

    def check(self, plan=None):
        inputs = dict(args=self.flags, editor_check=True, commits={"root": self.commit})
        if plan:
            inputs["mask_pair"] = plan
        proof.release.save_json(self.report / "inputs.json", inputs)
        proof.release.save_json(self.report / "editor-arguments.json", dict(launch=self.flags))
        resolved = {k: "--" + k in self.flags for k in proof.MASK_SWITCHES | {"nanite-city", "smooth-time"}}
        proof.release.save_json(self.report / "editor-launch.json", dict(parser="play", resolved=resolved))
        proof.inspect_mask(self.report, self.request, self.status, self.change, self.trace)

    def result(self):
        return json.loads((self.report / "editor-mask.json").read_text())

    def stamp(self, **reply):
        self.frame += 1
        rev = f"game-{self.version}"
        return dict(reply, presented_frame=self.frame, presented_revision=rev, revision=rev)

    def status(self, survey=False):
        state = self.stamp(offscreen=True, editable=True, values={}, viewport=[1920, 1080],
                           camera=dict(eye_m=[0, 1, 0], forward=[0, 0, 1], fov_y_deg=55))
        if not survey:
            return state
        active = self.version == 1
        frame = state["presented_frame"]
        serial = frame + 100
        fb = dict(submitted_frame=frame, submitted_revision=state["revision"], submitted_serial=serial,
                  submitted_copy_skipped=False, consumed_serial=serial - 2, retired_through=0)
        count = 0 if active and "zero" in self.modes else 5 + self.version
        pairs = [[37, count], [41, 2], [90, 3]]
        if active and "duplicate" in self.modes:
            pairs[2][0] = 41
        obs = dict(observed_frame=frame, observed_revision=state["revision"],
                   observed_serial=serial - int(active and "serial" in self.modes),
                   consumed_serial=serial - 2, retired_through=0, source_shading_active=True, overflow=0,
                   cutout_visible_samples=count + 5 + int(active and "wrong_total" in self.modes),
                   cutout_samples_by_scene_row=None if active and "missing" in self.modes else pairs)
        if active and "retired" in self.modes:
            fb["retired_through"] = obs["retired_through"] = serial
        state["rendering"] = dict(nanite_pages=dict(applied=True, runtime=dict(feedback=fb)),
                                  nanite_observation=None if active and "no_copy" in self.modes else obs)
        return state

    def request(self, op, **options):
        self.requests.append((op, options))
        active = self.version == 1
        if op == "events":
            return dict(gap=False, events=[
                dict(id=e["change"], actor=e["actor"], presented_frame=e["presented_frame"],
                     fields=list(e["applied"])) for e in self.trace])
        if op == "frame":
            self.assertEqual(options, dict(revision=f"game-{self.version}", native_frame=True))
            if active and "failure" in self.modes:
                raise ValueError("Camera failed")
            image = self.status()
            image["image"] = dict(data=base64.b64encode(bytes.fromhex("89504e470d0a1a0a")).decode())
            image["rendering"] = dict(nanite_pages=dict(applied="bypass" not in self.modes), nanite_observation=dict(
                observed_revision=image["revision"], cutout_visible_samples=18,
                source_shading_active=True, overflow=int("overflow" in self.modes),
                observed_frame=image["presented_frame"] - int(active and "stale" in self.modes)))
            ordinary = "ordinary" in self.modes
            if ordinary:
                image["rendering"]["nanite_observation"] = None
            image["rendering"]["nanite_pages"]["coverage"] = dict(
                parked=False, camera=not ordinary or active and "wrong_camera" in self.modes)
            if active and "moved" in self.modes:
                image["camera"]["fov_y_deg"] += 1
            return image
        self.assertEqual(op, "assets")
        prefix = options["prefix"]
        if prefix == proof.MASK_PREFIX:
            if "empty" in self.modes:
                return self.stamp(assets=[], total=0, next=None)
            if active and ("frozen" not in self.modes or not self.writes):
                self.writes += 1
            first = 81 if active and "shift" in self.modes else 37
            motion = "wind pose uploaded" if active else "sheltered"
            rows = [
                dict(scope=self.sibling, scene_rows=[41, 42], position_m=[0, 0.5, 7],
                     motion="sheltered", vertex_uploads=int(active and "spill" in self.modes),
                     startup_exact_cutout_rows=0 if "ordinary" in self.modes else 1),
                dict(scope=self.target, scene_rows=[first, first + 1], position_m=[0, 0.5, 3],
                     motion=motion, vertex_uploads=self.writes,
                     startup_exact_cutout_rows=0 if "ordinary" in self.modes else 1),
            ]
            if "single" in self.modes:
                rows = rows[-1:]
            entry = dict(scope=self.owner, setting=proof.MASK_SETTING, placements=rows)
            return self.stamp(assets=[self.asset], total=1, next=None, details={self.asset: entry})
        self.assertTrue(prefix.startswith("setting.plant/placed.moves@"))
        scope = prefix.split("@", 1)[1]
        self.assertIn(scope, (self.target, self.sibling, self.owner))
        enabled = active and (scope == self.target or "leak" in self.modes)
        return self.stamp(setting=proof.MASK_SETTING, at=scope, value=enabled,
                          **{"from": scope if enabled else "sheltered"})

    def change(self, patch=None, undo=None):
        key = "at." + self.target
        if patch is not None:
            self.assertEqual(patch, {key: {"plant/placed.moves": True}})
        else:
            self.assertEqual(undo, 1)
            patch = {key: None}
            if "no_restore" not in self.modes:
                self.writes += 1
        self.version += 1
        self.trace.append(self.stamp(actor="operator", applied=patch, change=self.version))
        return self.version

    def test_live_object_wind_and_restoration_have_separate_framed_receipts(self):
        self.check()
        result = self.result()
        self.assertEqual(result["state"], "verified")
        self.assertEqual(result["viewport_cutout_samples"], 18)
        self.assertEqual(result["target"], self.target)
        self.assertEqual([e["id"] for e in result["events"]], [1, 2])
        for index, phase in enumerate(("before", "on", "after")):
            row = result[phase]
            self.assertEqual(row["revision"], f"game-{index}")
            self.assertTrue((self.report / row["image"]).is_file())
            self.assertLess(row["before_image"][0]["frame"], row["frame"])
            self.assertLess(row["frame"], row["after_image"][0]["frame"])
            self.assertEqual(row["after_image"][0]["scene_rows"], [37, 38])
            self.assertEqual(row["after_image"][1]["vertex_uploads"], 0)
            self.assertEqual(row["readings"][0]["value"], phase == "on")
        self.assertEqual(result["after"]["after_image"][0]["vertex_uploads"], 3)

    def test_prefers_an_in_view_exact_root_over_a_closer_plant_behind_camera(self):
        rows = proof.mask_placements(self.request, "game-0")
        rows[self.target]["position_m"] = [0, 1, -1]
        selected = proof.mask_targets(rows, self.status())
        self.assertEqual(selected[0]["scope"], self.sibling)
        rows[self.sibling]["scene_rows"] = rows[self.target]["scene_rows"]
        with self.assertRaisesRegex(ValueError, "share scene rows"):
            proof.mask_targets(rows, self.status())

    def test_camera_survey_attributes_target_and_sibling_separately_from_image(self):
        self.flags.append("--cluster-view")
        self.check()
        result = self.result()
        self.assertEqual(result["target_winners"], "observed")
        for i, phase in enumerate(("before", "on", "after")):
            row = result[phase]
            survey = row["winner_survey"]
            self.assertLess(row["before_image"][0]["frame"], survey["frame"])
            self.assertLess(survey["frame"], row["frame"])
            self.assertEqual(survey["observation"]["cutout_visible_samples"], 10 + i)
            self.assertEqual(survey["placements"], [
                dict(scope=self.target, scene_rows=[37, 38], samples=5 + i),
                dict(scope=self.sibling, scene_rows=[41, 42], samples=2)])
        self.assertEqual(result["viewport_cutout_samples"], 18)

    def test_zero_samples_and_missing_survey_never_credit_the_sibling(self):
        self.flags.append("--cluster-view")
        root = self.report
        for mode in ("zero", "missing", "no_copy"):
            with self.subTest(mode=mode):
                self.report = root / mode
                self.report.mkdir()
                self.version = self.writes = 0
                self.trace = []
                self.modes = {mode}
                self.check()
                result = self.result()
                survey = result["on"]["winner_survey"]
                self.assertEqual(survey["placements"][0]["samples"], 0 if mode == "zero" else None)
                self.assertEqual(result["target_winners"],
                                 "zero in one or more surveys" if mode == "zero" else "unavailable")

    def test_stale_or_inconsistent_survey_rejects_evidence_and_restores_motion(self):
        self.flags.append("--cluster-view")
        root = self.report
        for mode, reason in (("serial", "serial"), ("retired", "serial"),
                             ("duplicate", "viewport"), ("wrong_total", "viewport")):
            with self.subTest(mode=mode):
                self.report = root / mode
                self.report.mkdir()
                self.version = self.writes = 0
                self.trace = []
                self.modes = {mode}
                with self.assertRaisesRegex(ValueError, reason):
                    self.check()
                self.assertEqual(self.version, 2)
                self.assertEqual(self.result()["state"], "incomplete")

    def test_visibility_requires_all_rows_and_guides_selection_before_distance(self):
        rows = proof.mask_placements(self.request, "game-0")
        state = self.status(survey=True)
        obs = state["rendering"]["nanite_observation"]
        obs.update(cutout_samples_by_scene_row=[[37, 0], [41, 29]], cutout_visible_samples=29)
        targets = proof.mask_targets(rows, state, survey=True)
        self.assertEqual(targets[0]["scope"], self.sibling)
        broad = dict(scene_rows=[37, 39])
        self.assertIsNone(proof.placement_samples(broad, {37: 5, 41: 6}))
        self.assertEqual(proof.placement_samples(broad, {37: 5, 38: 4, 39: 2}), 9)

    def reference(self):
        self.flags.extend(["--cluster-view", "--nanite-lod", "--nanite-pages", "--nanite-city",
                           "--shared-geometry", "--virtual-geometry", "--devlogs", "--no-smooth-time"])
        self.check()
        folder = self.report
        self.flags[self.flags.index("--nanite-city")] = "--no-nanite-city"
        self.modes = {"ordinary"}
        return folder

    def reset_control(self, folder):
        self.report = folder
        self.report.mkdir()
        self.trace = []
        self.version = self.writes = 0

    def test_pinned_ordinary_camera_keeps_scopes_and_undo_without_claiming_cluster_winners(self):
        ref = self.reference()
        pair = proof.mask_pair_plan(ref, self.flags, self.commit)
        self.assertEqual(pair["mode"], "ordinary")
        self.assertEqual(pair["samples"]["on"], [6, 2])
        self.reset_control(ref / "ordinary")
        self.check(pair)
        result = self.result()
        self.assertEqual(result["state"], "verified")
        self.assertEqual(result["mask_pair"], pair)
        self.assertNotIn("target_winners", result)
        self.assertIsNone(result["viewport_cutout_samples"])
        self.assertEqual([e["applied"] for e in result["edits"]],
                         [{"at." + self.target: {proof.MASK_SETTING: True}}, {"at." + self.target: None}])
        for name in proof.MASK_PHASES:
            record = result[name]
            self.assertIs(record["cluster_camera"], False)
            self.assertNotIn("winner_survey", record)
            self.assertEqual([r["scope"] for r in record["before_image"]], [self.target, self.sibling])
            self.assertEqual([r["startup_exact_cutout_rows"] for r in record["after_image"]], [0, 0])
        self.assertEqual(result["after"]["after_image"][0]["vertex_uploads"], 3)

    def test_matching_clustered_replay_requires_fresh_target_and_neighbor_counts(self):
        ref = self.reference()
        self.flags[self.flags.index("--no-nanite-city")] = "--nanite-city"
        self.commit = "b" * 40
        pair = proof.mask_pair_plan(ref, self.flags, self.commit)
        self.assertEqual(pair["mode"], "clustered")
        self.reset_control(ref / "positive")
        self.modes = set()
        self.check(pair)
        self.assertEqual(self.result()["state"], "verified")
        self.reset_control(ref / "negative")
        self.modes = {"zero"}
        with self.assertRaisesRegex(ValueError, "observed"):
            self.check(pair)
        self.assertEqual(self.result()["state"], "incomplete")
        self.assertEqual(self.version, 2)

    def test_pinned_control_never_falls_back_to_another_placement_or_camera(self):
        ref = self.reference()
        pair = proof.mask_pair_plan(ref, self.flags, self.commit)
        for mode, error, edited in (("empty", "missing", False), ("single", "missing", False),
                                    ("cluster", "wrong camera path", False),
                                    ("shift", "identity", True), ("spill", "sibling", True),
                                    ("wrong_camera", "ownership", True), ("moved", "viewport", True),
                                    ("frozen", "successive", True), ("no_restore", "bind pose", True)):
            with self.subTest(mode=mode):
                self.reset_control(ref / mode)
                self.modes = {"ordinary", mode} if mode != "cluster" else set()
                with self.assertRaisesRegex(ValueError, error):
                    self.check(pair)
                self.assertEqual(self.version, 2 if edited else 0)

    def test_reference_refuses_drifted_commits_flags_scopes_counts_and_corrupt_frames(self):
        ref = self.reference()
        for args, rev in ((self.flags, "b" * 40), (self.flags + ["--no-taa"], self.commit),
                          (self.flags + ["--nanite-city"], self.commit),
                          (self.flags + ["--no-park-aaa-assets"], self.commit)):
            with self.subTest(args=args, rev=rev), self.assertRaises(ValueError):
                proof.mask_pair_plan(ref, args, rev)
        path = ref / "editor-mask.json"
        source = path.read_bytes()
        for mode in ("missing", "duplicate", "neighbor", "camera", "edited", "moved", "serial", "stale"):
            r = json.loads(source)
            focused = r["on"]
            if mode == "missing":
                del r["after"]
            elif mode == "duplicate":
                r["before"]["before_image"][1]["scope"] = self.target
            elif mode == "neighbor":
                focused["winner_survey"]["placements"][1]["samples"] = 0
            elif mode == "camera":
                focused["camera"]["fov_y_deg"] += 1
            elif mode == "edited":
                r["edits"][0]["applied"] = {"at." + self.sibling: {proof.MASK_SETTING: True}}
            elif mode == "moved":
                focused["before_image"][1]["position_m"][0] += 1
            elif mode == "serial":
                focused["winner_survey"]["observation"]["observed_serial"] -= 1
            else:
                focused["winner_survey"]["revision"] = r["before"]["revision"]
            proof.release.save_json(path, r)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                proof.mask_pair_plan(ref, self.flags, self.commit)
        path.write_bytes(source)
        launch_path = ref / "editor-launch.json"
        good = launch_path.read_bytes()
        wrong = json.loads(good)
        wrong["resolved"]["nanite-city"] = False
        proof.release.save_json(launch_path, wrong)
        with self.assertRaisesRegex(ValueError, "native play parser"):
            proof.mask_pair_plan(ref, self.flags, self.commit)
        launch_path.write_bytes(good)
        (ref / "mask-motion/on.png").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "image"):
            proof.mask_pair_plan(ref, self.flags, self.commit)

    def test_non_private_host_is_never_edited(self):
        original = self.status
        self.status = lambda: dict(original(), offscreen=False)
        with self.assertRaisesRegex(ValueError, "private"):
            self.check()
        self.assertFalse(self.trace)
        self.assertFalse(self.requests)

    def test_single_plant_requires_independent_asset_scope(self):
        self.modes.add("single")
        self.check()
        self.assertEqual(self.result()["on"]["readings"][1]["at"], self.owner)

    def test_missing_disabled_and_ordinary_presets_never_edit(self):
        for self.flags in (["--play"], ["--play", "--park-conservatory"], self.flags + ["--no-park-aaa-assets"]):
            self.check()
        self.assertFalse(self.requests)
        self.flags += ["--park-aaa-assets"]
        for mode in ("empty", "ordinary"):
            self.modes = {mode}
            self.check()
        self.assertTrue(self.requests)
        self.assertFalse(self.trace)
        self.assertFalse((self.report / "editor-mask.json").exists())

    def test_missing_or_contaminated_evidence_fails_and_always_undoes(self):
        root = self.report
        for mode, reason in (("failure", "Camera failed"), ("shift", "identity"),
                             ("spill", "sibling"), ("leak", "leaked"), ("stale", "presentation"),
                             ("bypass", "inactive"), ("overflow", "overflowed"),
                             ("frozen", "successive"), ("no_restore", "bind pose")):
            with self.subTest(mode=mode):
                self.report = root / mode
                self.report.mkdir()
                self.version = self.writes = 0
                self.trace = []
                self.modes = {mode}
                with self.assertRaisesRegex(ValueError, reason):
                    self.check()
                self.assertEqual(self.version, 2)
                self.assertEqual(self.result()["state"], "incomplete")


if __name__ == "__main__":
    unittest.main()

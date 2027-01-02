"""Exercise the private lamp series against the editor wire contract."""
import base64
import copy
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import lamp_series as series, light_receipts, proof


def plan():
    before = dict(position=[1, 2, 3], yaw=0, phase=0)
    after = dict(position=[2, 2, 3], yaw=5, phase=.25)
    return dict(id="light_1", lamp=dict(position=[1, 4, 3], candela=500, kelvin=3000, range=5),
                steps=[dict(action="before", **before), dict(action="on", **before),
                       dict(action="move", lamp_position=[2, 4, 3], **after),
                       dict(action="off", **after), dict(action="remove", **after), dict(action="restore")])


class Plans(unittest.TestCase):
    def test_exact_actions_ids_and_ranges(self):
        self.assertIsNone(series.validate(plan()))
        for key in ("", "a" * 49, "light.dot", "ß", True, 1):
            with self.subTest(key=key), self.assertRaises(ValueError):
                series.validate(dict(plan(), id=key))
        for asset in ("vehicle/bus", "person/", "person/../x", False, None):
            with self.subTest(asset=asset), self.assertRaises(ValueError):
                series.validate(dict(plan(), asset=asset))
        for field, value in (("candela", 0), ("candela", True), ("kelvin", 12001), ("range", .49),
                             ("range", float("nan")), ("position", [0, 0, 100001]), ("color", "abc")):
            p = plan()
            p["lamp"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                series.validate(p)

    def test_live_pose_is_boolean_and_scoped_to_the_receiver(self):
        for value in [1, None, "yes"]:
            with self.assertRaises(ValueError):
                series.validate(dict(plan(), live_pose=value))
        p = dict(plan(), live_pose=True)
        series.validate(p)
        edits = list(series.patches(p, "person/b", "light.street"))
        self.assertTrue(all(edit[series.RECEIVER]["live_pose"] for _, edit in edits[:-1]))
        self.assertEqual(edits[-1][1], {series.RECEIVER: None})

    def test_live_pose_search_uses_registered_grooms_across_catalog_pages(self):
        def request(op, prefix, offset):
            self.assertEqual((op, prefix), ("assets", "person/"))
            key = f"person/{offset}-head"
            return dict(presented_frame=offset+1, revision="a", presented_revision="a", total=2,
                        assets=[key], next=None if offset else 1,
                        details={key: dict(model=offset, live_pose=True, strand_groom=offset == 1)})
        self.assertEqual(series.select_person(request, plan(), "a")[0], "person/0-head")
        key, info, presented = series.select_person(request, dict(plan(), live_pose=True), "a")
        self.assertEqual((key, info["model"], presented), ("person/1-head", 1, 2))

    def test_floor_and_resolved_heights_are_checked(self):
        with self.assertRaises(ValueError):
            series.validate(dict(plan(), relative_height=1))
        p = dict(plan(), relative_height=True)
        p["steps"][2]["lamp_position"][1] = 100000
        with self.assertRaises(ValueError):
            series.resolve_height(p, 1)
        self.assertEqual(p["steps"][2]["lamp_position"][1], 100000)

    def test_reject_missing_stale_or_partial_walk(self):
        for index, change in ((0, {"action": "remove"}), (1, {"phase": .5}), (2, {"phase": 1}),
                              (2, {"lamp_position": [1, 4, 3]}), (2, {"position": [1, 2, 3]}),
                              (2, {"yaw": float("inf")}), (3, {"phase": True}), (3, {"asset": "person/b"}),
                              (4, {"position": [0, 0]}), (5, {"yaw": 0})):
            p = plan()
            p["steps"][index].update(change)
            with self.subTest(step=index, change=change), self.assertRaises(ValueError):
                series.validate(p)
        for bad in (None, [], {}, dict(plan(), steps=[{}] * 6), dict(plan(), steps=plan()["steps"][:-1])):
            with self.assertRaises(ValueError):
                series.validate(bad)


def lighting(serial, history, lamp):
    """Return real-size addressed probes, with an independent GPU serial."""
    half = [960, 540]
    route = dict(active=True, ordered=True, fresh_pick=True, path="split_direct", fallback_reason=None,
                 shadow_history=history, shadow_history_input=False, final_visibility=True, top_shadows=False,
                 source_list="sky_frame", dispatch=serial+20, allocation_size=series.SIZE, active_size=series.SIZE)
    sources, taps, patches = {}, [], []
    if lamp and lamp["candela"]:
        payload = [*lamp["position"], 10, 1, 1, 1, lamp["range"], 0, -1, 0, 0, 0, 0, 0, 0]
        words = list(struct.unpack("<16I", struct.pack("<16f", *payload)))
        words[13] = 2
        sources["0"] = dict(raw=0, matches_previous=False, words=words)
    for uv in proof.CLIP_LIGHT_GRID:
        pixel = light_receipts.address(uv, half)
        lit = int(bool(sources) and not taps)
        rgb = [lit, 0, 0]
        tap = dict(cell=pixel, surface=[0, 1, 0, 1], ranks=[0] if lit else [], free=rgb,
                   raw=rgb+[lit if history else (-2 if lit else -1)], resolved=rgb+[1])
        if history:
            tap.update(carried=[0, 0, 0, lit], kept=[lit]*4)
        taps.append(tap)
        patches.append(dict(pixel=pixel, rgba=tap["resolved"]))
    clip = dict(state="measured", frame=serial, history=history, history_input=False, top=False,
                dispatch=route["dispatch"], parity=serial % 2, size=half+series.SIZE, merged=False,
                attempted=len(sources), capacity=1024, taps=taps, sources=sources)
    samples = dict(frame=serial, uv=copy.deepcopy(proof.CLIP_LIGHT_GRID), di_clip=clip,
                   layers=dict(restir_diffuse=dict(size=half, patches=patches)))
    return dict(gpu_passes=dict(restir_receivers=route)), samples


class PortalReceivers(unittest.TestCase):
    def arm(self, live, *args, fog=True, groom=True):
        frames, rows = [], []
        for i, blocked in enumerate((False, True, False)):
            actor = dict(state="live" if live else "ordinary", hero_skin=live,
                         strands=live and groom, scheduled_strands=int(groom))
            sample = dict(state="blocked" if blocked else "positive",
                          positive=int(not blocked), blocked=int(blocked), outside=0, admitted=int(not blocked))
            missing = dict(state="no_receiver_evaluation", positive=0, blocked=0, admitted=0, outside=0)
            stages = dict(state="recorded", receivers={k: dict(sample if on else missing)
                          for k, on in (("people", not live), ("hero_skin", live),
                                        ("strands", live and groom), ("fog", fog))})
            if live:
                actor["agent_index"] = i + 17
                for lane in ("hero_skin", "strands"):
                    if actor[lane]:
                        stages["receivers"][lane].update(agent_index_min=i + 17, agent_index_max=i + 17)
            frames.append(dict(step=i, actor=actor, same_pose=True, stages=stages,
                               lamp=dict(position=[int(blocked), 2, 3], candela=200)))
            rows.append(dict(restir_receivers=dict(fog=dict(active=fog,
                        fallback_reason=None if fog else "lit_fog_disabled")),
                        target_pose=dict(strand_renderer=groom, draw=dict(reduced_live_mesh=False)) if live else None))
        return light_receipts.LampRun(dict(frames=frames), dict(args=args, lamp_series=dict(live_pose=live)),
                                     dict(frames=rows, asset_details=dict(strand_groom=groom)), [])

    def check(self, left, right=None):
        right = right or copy.deepcopy(left)
        for arm in (left, right):
            arm.report["comparison"] = light_receipts.lamp_comparison(arm.report["frames"])
        paired = {lane: response == right.report["comparison"][lane] and response["positive_and_blocked"]
                  for lane, response in left.report["comparison"].items()}
        return series.portal_receivers(left, right, paired)

    def test_portal_requires_only_the_staged_actor_even_with_global_strand_switch(self):
        for live in (False, True):
            result = self.check(self.arm(live, "--people-live-pose", "--strand-hair", "--lit-fog"))
            self.assertEqual(result["state"], "observed")
            lanes = result["lanes"]
            wanted = {"hero_skin", "strands", "fog"} if live else {"people", "fog"}
            self.assertEqual({k for k, v in lanes.items() if v["state"] == "observed"}, wanted)
            self.assertEqual(result["gaps"], [])

    def test_inherited_fog_and_groom_cannot_pass_with_matching_empty_receivers(self):
        for lane in ("fog", "strands", "hero_skin", "people"):
            with self.subTest(lane=lane):
                arm = self.arm(lane != "people")
                for frame in arm.report["frames"]:
                    frame["stages"]["receivers"][lane].update(
                        state="no_receiver_evaluation", admitted=0, blocked=0, positive=0)
                result = self.check(arm)
                self.assertEqual(result["lanes"][lane], dict(
                    requested=True, state="unavailable", reasons=["no_receiver_evaluation"]))
                self.assertEqual(result["gaps"], ["no_paired_" + lane + "_portal_control"])

    def test_requested_unavailable_lanes_keep_native_reasons(self):
        arm = self.arm(True, "--lit-fog", "--strand-hair", fog=False, groom=False)
        for row in arm.run["frames"]:
            row["restir_receivers"]["fog"]["fallback_reason"] = "no_local_lights"
        result = self.check(arm)
        self.assertEqual(result["state"], "partial")
        self.assertEqual(result["lanes"]["fog"]["reasons"], ["no_local_lights"])
        self.assertEqual(result["lanes"]["strands"]["reasons"], ["no_strand_groom"])
        self.assertEqual(result["lanes"]["hero_skin"]["state"], "observed")
        arm.run["asset_details"]["strand_groom"] = True
        self.assertEqual(self.check(arm)["lanes"]["strands"]["reasons"], ["strand_renderer_unavailable"])

    def test_strand_draw_and_live_actor_fallback_are_distinct(self):
        for reason in ("reduced_live_mesh", "no_scheduled_strands", "no_encoded_scalp", "waiting_for_pose"):
            with self.subTest(reason=reason):
                arm = self.arm(True)
                f = arm.report["frames"][0]
                f["actor"]["strands"] = False
                if reason == "reduced_live_mesh":
                    arm.run["frames"][0]["target_pose"]["draw"]["reduced_live_mesh"] = True
                if reason == "no_scheduled_strands":
                    f["actor"]["scheduled_strands"] = 0
                if reason == "waiting_for_pose":
                    f["actor"].update(state="ordinary", reason=reason, hero_skin=False)
                result = self.check(arm)
                self.assertEqual(result["lanes"]["strands"]["reasons"], [reason])
                if reason == "waiting_for_pose":
                    self.assertEqual(result["lanes"]["hero_skin"]["reasons"], [reason])
                    self.assertEqual(result["lanes"]["people"]["state"], "not_requested")

    def test_disabled_routes_are_not_required_or_credited(self):
        result = self.check(self.arm(True, "--no-strand-hair", "--no-lit-fog", groom=False, fog=False))
        self.assertEqual(result["state"], "observed")
        for lane in ("strands", "fog"):
            self.assertEqual(result["lanes"][lane]["state"], "not_requested")
        for switch in ("--no-lit-fog", "--no-strand-hair"):
            with self.assertRaises(ValueError):
                self.check(self.arm(True, switch))

    def test_fog_level_zero_and_last_override_follow_native_levels(self):
        for words, expected in [(("--lit-fog", "0"), "not_requested"),
                                (("--lit-fog", "1", "--no-lit-fog"), "not_requested"),
                                (("--lit-fog", "0", "--lit-fog", "1"), "unavailable")]:
            lane = self.check(self.arm(False, *words, fog=False))["lanes"]["fog"]
            self.assertEqual(lane["state"], expected)
            self.assertEqual(lane["reasons"], ["lit_fog_disabled"])

    def test_moving_history_study_is_not_a_portal_observation(self):
        arm = self.arm(False, "--lit-fog", fog=False)
        arm.report["frames"][1]["same_pose"] = False
        report = self.check(arm)
        self.assertEqual(report["state"], "not_exercised")
        self.assertEqual(report["gaps"], [])
        self.assertTrue(all(r["state"] == "not_exercised" for r in report["lanes"].values()))

    def test_mixed_fog_gate_or_one_missing_arm_cannot_establish_control(self):
        arm = self.arm(False)
        other = copy.deepcopy(arm)
        other.report["frames"][2]["stages"]["receivers"]["fog"].update(blocked=1)
        self.assertEqual(self.check(arm, other)["lanes"]["fog"]["state"], "inconclusive")
        other.report["frames"][2]["stages"] = dict(state="unavailable", reason="lamp_receiver_binding_limits")
        self.assertEqual(self.check(arm, other)["lanes"]["fog"]["reasons"], ["lamp_receiver_binding_limits"])


class Editor:
    def __init__(self, history=True):
        self.history = history
        self.values = {"paused": False, "panel": None, "light.existing": {"range": 5}}
        self.frame = 20
        self.events = []
        self.first_person = False
        self.rewrite = lambda reply: None
        self.first_counters = False

    def request(self, live, actor, op, args, timeout):
        self.frame += 1
        rev = "session-" + str(len(self.events))
        data = {}
        if "revision" in args and args["revision"] != rev:
            raise AssertionError("Wrong command revision")
        camera = dict(eye_m=[2, 3.5, 4], forward=[0, 0, -1], fov_y_deg=65)
        player = dict(feet=[2, 2, 4], first_person=self.first_person)
        if op == "earth_status":
            data = dict(offscreen=True, editable=True, player=player, camera=camera, placement_m=[2, 2, 4],
                        values=copy.deepcopy(self.values), editor_panel=None, viewport=series.SIZE)
        elif op == "earth_play":
            if self.first_person:
                raise AssertionError("Switched away from first person")
            self.first_person = args["input"]["first_person"]
        elif op == "earth_assets":
            data["assets"] = [k for k in ("person/b", "person/a") if k.startswith(args["prefix"])]
        elif op in ("earth_apply", "earth_frame"):
            if op == "earth_frame" and "lamp_edit" not in args:
                changes = None
            else:
                edit = args.get("lamp_edit", args)
                if edit.get("actor", actor) != actor:
                    raise AssertionError("Wrong lamp actor")
                changes = edit["changes"]
        elif op == "earth_events":
            data = dict(gap=False, events=[event for event in self.events if event["id"] > args["after"]])
        else:
            raise AssertionError(op)
        if op in ("earth_frame", "earth_apply") and changes is not None:
            for key, value in changes.items():
                if value is None:
                    del self.values[key]
                else:
                    self.values[key] = copy.deepcopy(value)
            change = len(self.events) + 1
            rev = f"session-{change}"
            self.events.append(dict(id=change, fields=list(changes), actor=actor, presented_frame=self.frame))
            data = dict(actor=actor, applied=copy.deepcopy(changes), change=change, presentation="presented")
        if op == "earth_frame":
            first = data
            rendering, samples = lighting(self.frame+100, self.history, self.values.get("light.light_1"))
            rendering["lamp_series"] = dict(frame=self.frame, revision=rev, samples=samples, player=player,
                                            values=copy.deepcopy(series.scope(dict(values=self.values))))
            png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", *series.SIZE)
            data = dict(native_frame=args["native_frame"], camera=camera, editor_panel=None, viewport=series.SIZE,
                        rendering=rendering, image=dict(data=base64.b64encode(png).decode()))
            if first:
                data["first_edit"] = dict(first, presented_frame=self.frame, revision=rev, presented_revision=rev)
                if self.first_counters:
                    self.stage(data, samples, first["change"])
        data.update(presented_frame=self.frame, revision=rev, presented_revision=rev)
        if len(self.events) == 2 and op == "earth_frame":
            self.rewrite(data)
        return data


    def stage(self, data, samples, change):
        person, light = self.values.get(series.RECEIVER), self.values.get("light.light_1")
        active = light and light["candela"]
        rows = {k: dict(state="no_receiver_evaluation" if person else "no_receiver_target",
                        visits=0, outside=0, blocked=0, admitted=0, positive=0, peak_rgb=0)
                for k in light_receipts.LAMP_RECEIVERS}
        if person:
            rows["people"].update(state="no_staged_lamp", visits=1)
            if active:
                rows["people"].update(state="positive", admitted=1, positive=1, peak_rgb=1)
        samples["lamp_receivers"] = dict(frame=samples["frame"], change=change, state="recorded",
            feet=person["position"] if person else None, source_slot=4 if active else None,
            point_range=light["position"] + [light["range"]] if active else None, receivers=rows)
        route = data["rendering"]["gpu_passes"]["restir_receivers"]
        route["history_validation"] = "fresh_shadow_share" if self.history else "fresh_only"


def clocked(request):
    """A clocked native editor, with many eligible points and one selected rank."""
    def submit(editor, live, actor, op, args, timeout):
        reply = request(editor, live, actor, op, args, timeout)
        if op != "earth_frame":
            return reply
        samples = reply["rendering"]["lamp_series"]["samples"]
        di = samples["di_clip"]
        samples["lamp_clock"] = dict(frame=samples["frame"], feed_current=True,
                                     sim_time_s=editor.frame/60, world_time_s=editor.frame/60)
        rows = []
        for name, lamp in editor.values.items():
            if not name.startswith("light.light_1") or not lamp["candela"]:
                continue
            payload = [*lamp["position"], 10, 1, 1, 1, lamp["range"], 0, -1, 0, -2, -1, 0, 0, 0]
            words = list(struct.unpack("<16I", struct.pack("<16f", *payload)))
            words[13] = 2
            rows.append(dict(raw=len(rows), words=words, matches_previous=False))
        rows.sort(key=lambda row: row["words"])
        points = {str(i): row for i, row in enumerate(rows)}
        if rows:
            i = next(i for i, row in enumerate(rows) if row["raw"] == 0)
            di["sources"] = {str(i): copy.deepcopy(rows[i])}
            tap = di["taps"][0]
            tap["ranks"] = [i]
            if di["history"]:
                for key in ("carried", "kept"):
                    tap[key][3] = 1 + i/1024
        n = di["attempted"] = len(rows)
        census = dict(attempted=n, kept=n, capacity=1024, overflow=0, eligible=n, eligible_by_kind={"2": n},
                      eligible_words=[(1 << min(n-i, 32))-1 for i in range(0, n, 32)])
        di["point_table"] = dict(census=census, points=points)
        return reply
    return submit


class Series(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        grid = self.root / "capture/light-grid.json"
        grid.parent.mkdir()
        grid.write_text(json.dumps(proof.CLIP_LIGHT_GRID))
        self.inputs = dict(editor_check=True, lamp_series=plan(), args=["--lamp-shadow-history"],
                           clip_light_grid=dict(path="capture/light-grid.json",
                                                sha256=light_receipts.digest(grid.read_bytes())))

    def run_script(self, editor):
        (self.root / "inputs.json").write_text(json.dumps(self.inputs))
        with patch.object(series.game, "request", editor.request):
            series.inspect(self.root / "live", self.root)
        return json.loads((self.root / "lamp-series.json").read_text())

    def verified_script(self, history=True, counters=True):
        self.inputs.update(commits={"app": "1"*40}, args=(
            "--play --devlogs --scene-light-capture --light-samples --restir-di --restir-ordered-proposals "
            "--restir-final-visibility --restir-split-direct --lamp-pick-fresh --no-smooth-time"
        ).split() + ["--lamp-shadow-history" if history else "--no-lamp-shadow-history"])
        editor = Editor(history)
        editor.first_counters = counters
        return self.run_script(editor)

    def test_clocked_first_frames_wait_fixed_draws_and_fail_closed_on_stale_sources(self):
        with patch.object(Editor, "request", clocked(Editor.request)):
            run = self.verified_script()
        self.assertEqual(series.verify_first(self.root)["gaps"], [])
        for first, later in zip(run["first_frames"], run["frames"]):
            self.assertEqual(later["presented_frame"] - first["presented_frame"], 4)
        self.assertEqual(run["frames"][1]["eligible_ranks_at_position"], [0])
        for mutate in (
            lambda s: s["lamp_clock"].update(feed_current=False),
            lambda s: s["lamp_clock"].update(frame=42),
            lambda s: s["di_clip"]["point_table"]["points"].clear(),
            lambda s: s["di_clip"]["point_table"]["points"]["0"]["words"].__setitem__(0, 1),
            lambda s: s["di_clip"]["point_table"]["census"].update(eligible_words=[0]),
            lambda s: s["di_clip"].pop("point_table"),
        ):
            broken = copy.deepcopy(run)
            mutate(broken["first_frames"][1]["light_samples"])
            (self.root / "lamp-series.json").write_text(json.dumps(broken))
            with self.assertRaises(ValueError):
                series.verify_first(self.root)

    def test_clocked_pose_uses_same_wait_for_early_and_delayed_delivery(self):
        for arrival in (1, 8):
            ids = []
            def status():
                ids.append(len(ids)+1)
                state = {"reason": "waiting_for_pose"} if len(ids) < arrival else {"state": "live"}
                return dict(presented_frame=ids[-1], revision="s-1", presented_revision="s-1",
                            rendering=dict(placed_poses={series.RECEIVER: state}))
            stage = series.Staging(None, status, "x", dict(revision="s-1", values={}), ())
            stage.expected = {series.RECEIVER: {"live_pose": True}}
            stage.clocked = True
            stage.wait_for_pose()
            self.assertEqual(len(ids), 12)

    def test_first_frames_match_the_journal_and_independent_fresh_control(self):
        root = self.root
        run = self.verified_script()
        for edit, first, later in zip(run["edits"], run["first_frames"], run["frames"]):
            self.assertEqual((edit["presented_frame"], edit["revision"], run["actor"]),
                             (first["presented_frame"], first["revision"], first["actor"]))
            self.assertLess(first["presented_frame"], later["presented_frame"])
            self.assertLess(first["light_samples"]["frame"], later["light_samples"]["frame"])
            self.assertNotEqual(first["file"], later["file"])
        self.root = root / "reference"
        grid = self.root / "capture/light-grid.json"
        grid.parent.mkdir(parents=True)
        grid.write_bytes((root / "capture/light-grid.json").read_bytes())
        self.verified_script(history=False)
        result = series.verify_first(root, self.root)
        self.assertEqual(result["gaps"], [])
        for step in result["steps"][3:5]:
            self.assertEqual(step["counts"]["cleared"], 1)
        self.assertEqual(series.verify_first(self.root)["frames"][-1]["stages"]["state"], "recorded")

    def test_first_unavailable_counters_are_a_gap_and_older_runs_are_settled_only(self):
        run = self.verified_script(counters=False)
        self.assertIn("01-on_receivers_not_recorded", series.verify_first(self.root)["gaps"])
        del run["first_frames"]
        (self.root / "lamp-series.json").write_text(json.dumps(run))
        self.assertEqual(len(light_receipts.verify_lamp_series(self.root)["frames"]), 6)
        with self.assertRaisesRegex(ValueError, "Missing first"):
            series.verify_first(self.root)

    def test_first_rejects_changed_image_receiver_stale_source_and_afterglow(self):
        run = self.verified_script()
        for change in (
            lambda rows: rows[0].update(actor="other"),
            lambda rows: rows[0].update(presented_frame=run["frames"][0]["presented_frame"]),
            lambda rows: rows[1].update(sha256="0"*64),
            lambda rows: rows[1]["light_samples"]["lamp_receivers"].update(change=1),
            lambda rows: rows[2]["light_samples"]["di_clip"]["sources"]["0"].update(matches_previous=True),
            lambda rows: rows[3]["light_samples"]["di_clip"]["taps"][0].update(kept=[1]*4),
            lambda rows: rows[4]["light_samples"]["di_clip"]["taps"][0].update(carried=[1]*4),
            lambda rows: rows[-1]["light_samples"].update(frame=run["frames"][-1]["light_samples"]["frame"]),
        ):
            data = copy.deepcopy(run)
            change(data["first_frames"])
            (self.root / "lamp-series.json").write_text(json.dumps(data))
            with self.subTest(line=change.__code__.co_firstlineno):
                with self.assertRaises(ValueError):
                    series.verify_first(self.root)

    def test_clean_followup_cannot_replace_delayed_or_replayed_first_frame(self):
        for tweak in (dict(replayed=True), dict(presented_frame=1)):
            editor = Editor()
            editor.rewrite = lambda r: r["first_edit"].update(tweak) if "first_edit" in r else None
            with self.assertRaises(ValueError):
                self.run_script(editor)
            self.assertFalse((self.root / "lamp-series.json").exists())

    def test_lost_first_image_cleans_only_an_attributed_change_without_a_retry(self):
        for ours in (True, False):
            editor = Editor()
            baseline = copy.deepcopy(editor.values)
            attempts = []

            def lose_image(reply):
                if "first_edit" in reply:
                    attempts.append(reply["presented_frame"])
                    if not ours:
                        editor.events[-1]["actor"] = "another_writer"
                    raise ValueError("image transfer failed")

            editor.rewrite = lose_image
            with self.assertRaisesRegex(ValueError, "image transfer failed"):
                self.run_script(editor)
            self.assertEqual(len(attempts), 1)
            self.assertEqual(editor.values == baseline, ours)

    def test_walk_move_blackout_delete_and_restore(self):
        editor = Editor()
        baseline = copy.deepcopy(editor.values)
        result = self.run_script(editor)
        self.assertEqual(editor.values, baseline)
        self.assertTrue(editor.first_person)
        self.assertEqual(result["asset"], "person/a")
        self.assertEqual(result["gaps"], [])
        self.assertEqual([r["sampled_ranks_at_position"] for r in result["frames"]], [[], [0], [0], [], [], []])
        self.assertEqual([r["action"] for r in result["frames"]], ["before", "on", "move", "off", "remove", "restore"])
        before, on, moved, off, removed, restored = [r["values"] for r in result["frames"]]
        self.assertNotIn(result["lamp"], before)
        self.assertEqual(on[result["lamp"]]["position"], [1, 4, 3])
        self.assertEqual(moved[result["lamp"]]["position"], [2, 4, 3])
        self.assertEqual(moved["object.receiver"],
                         dict(position=[2, 2, 3], yaw=5, clip="walk", phase=.25, asset="person/a"))
        self.assertEqual(off[result["lamp"]], dict(moved[result["lamp"]], candela=0))
        self.assertNotIn(result["lamp"], removed)
        self.assertIn(result["receiver"], removed)
        self.assertNotIn(result["receiver"], restored)
        for i, row in enumerate(result["frames"]):
            self.assertEqual(row["eye_offset_m"], [0, 1.5, 0])
            self.assertEqual(row["sha256"], light_receipts.digest((self.root / row["file"]).read_bytes()))
            self.assertEqual(row["change"], result["events"][i]["id"])
            self.assertEqual(row["light_samples"]["frame"], row["presented_frame"]+100)

    def test_live_pose_records_ordinary_fallback_on_the_capture_frame(self):
        editor = Editor()
        original = editor.request
        self.inputs["lamp_series"]["live_pose"] = True

        def request(live, actor, op, args, timeout):
            row = original(live, actor, op, args, timeout)
            if op == "earth_assets":
                row.update(assets=["person/7-a"], details={"person/7-a": dict(
                    model=7, live_pose=True, strand_groom=True)})
            if series.RECEIVER in editor.values:
                if op == "earth_status":
                    row["rendering"] = dict(placed_poses={series.RECEIVER: {"state": "live"}})
                if op == "earth_frame":
                    row["rendering"]["lamp_series"]["placed_poses"] = {
                        series.RECEIVER: dict(state="ordinary", reason="not_selected_or_filtered")}
            return row

        editor.request = request
        result = self.run_script(editor)
        self.assertEqual(result["asset_details"]["model"], 7)
        self.assertEqual(result["frames"][1]["target_pose"]["reason"], "not_selected_or_filtered")
        self.assertNotIn("target_pose", result["frames"][-1])

    def test_explicit_person_history_off_and_second_move(self):
        editor = Editor(False)
        editor.first_person = True
        self.inputs["args"] = ["--no-lamp-shadow-history"]
        p = self.inputs["lamp_series"]
        p["asset"] = "person/b"
        p["steps"].insert(3, dict(p["steps"][2], lamp_position=[4, 4, 3]))
        result = self.run_script(editor)
        self.assertEqual(result["asset"], "person/b")
        self.assertEqual(result["frames"][4]["values"][result["lamp"]]["position"], [4, 4, 3])

    def test_source_missing_at_new_position_and_present_at_old_position(self):
        p = plan()
        stale = lighting(11, False, p["lamp"])[1]
        row = dict(action="move", light_samples=stale)
        gaps = set()
        series.lamp_support(row, p, 2, gaps)
        self.assertEqual(row["sampled_ranks_at_position"], [])
        self.assertEqual(row["sampled_ranks_at_prior_positions"], [0])
        self.assertEqual(gaps, {"02-move_source_not_sampled", "02-move_unexpected_source"})
        row.update(action="off", light_samples=lighting(13, False, dict(p["lamp"], position=[2, 4, 3]))[1])
        series.lamp_support(row, p, 3, gaps)
        self.assertIn("03-off_unexpected_source", gaps)

    def test_relative_heights_use_feet_and_record_absolute_positions(self):
        self.inputs["lamp_series"]["relative_height"] = True
        result = self.run_script(Editor())
        self.assertEqual(result["floor_y_m"], 2)
        self.assertFalse(result["resolved_plan"]["relative_height"])
        self.assertEqual(result["resolved_plan"]["lamp"]["position"][1], 6)
        self.assertEqual(result["resolved_plan"]["steps"][2]["lamp_position"][1], 6)
        for row in result["frames"]:
            for field, height in (("object.receiver", 4), ("light.light_1", 6)):
                if field in row["values"]:
                    self.assertEqual(row["values"][field]["position"][1], height)

    def test_stale_serial_and_overwritten_edits(self):
        def stale(r):
            samples = r["rendering"]["lamp_series"]["samples"]
            samples["frame"] -= 2
            samples["di_clip"]["frame"] = samples["frame"]

        editor = Editor()
        editor.rewrite = stale
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.run_script(editor)

        editor = Editor()
        editor.rewrite = lambda r: editor.events[1].update(actor="another_writer")
        with self.assertRaisesRegex(ValueError, "History"):
            self.run_script(editor)

        editor = Editor()

        def another_writer(r):
            editor.values["object.receiver"] = {"asset": "person/other"}
            editor.events.append({"id": 3})
            r["rendering"]["lamp_series"]["revision"] = "session-3"

        editor.rewrite = another_writer
        with self.assertRaisesRegex(ValueError, "presented frame"):
            self.run_script(editor)
        self.assertEqual(editor.values["object.receiver"]["asset"], "person/other")

    def test_mismatched_images_are_rejected_and_cleaned_up(self):
        def shot(r):
            return r["rendering"]["lamp_series"]

        for change in (
            lambda r: r.update(native_frame=False), lambda r: r.update(editor_panel={"title": "History"}),
            lambda r: r.update(presented_revision="wrong"), lambda r: r["image"].update(data="AAAA"),
            lambda r: shot(r).update(frame=1), lambda r: shot(r).update(revision="session-1"),
            lambda r: shot(r)["values"]["object.receiver"].update(phase=.7),
            lambda r: shot(r)["values"]["object.receiver"].update(phase=False),
            lambda r: shot(r)["values"].pop("light.existing"), lambda r: shot(r)["values"].pop("light.light_1"),
            lambda r: shot(r)["player"].update(first_person=False), lambda r: r["camera"].update(eye_m=[1, 2, 3]),
            lambda r: shot(r)["samples"].update(di_clip=None),
            lambda r: shot(r)["samples"]["di_clip"].update(frame=5),
            lambda r: shot(r)["samples"]["di_clip"]["taps"][-1].update(cell=[1, 2]),
            lambda r: shot(r)["samples"]["uv"][-1].reverse(),
            lambda r: r["rendering"]["gpu_passes"]["restir_receivers"].update(active=False),
        ):
            editor = Editor()
            baseline = copy.deepcopy(editor.values)
            editor.rewrite = change
            with self.subTest(line=change.__code__.co_firstlineno):
                with self.assertRaises(ValueError):
                    self.run_script(editor)
                self.assertEqual(editor.values, baseline)
                self.assertFalse((self.root / "lamp-series.json").exists())

    def test_staging_must_be_unused_and_asset_must_exist(self):
        editor = Editor()
        editor.values["object.receiver"] = {"asset": "person/b"}
        with self.assertRaises(ValueError):
            self.run_script(editor)
        self.assertFalse(editor.first_person)
        del editor.values["object.receiver"]
        self.inputs["lamp_series"]["asset"] = "person/missing"
        with self.assertRaises(ValueError):
            self.run_script(editor)
        self.assertFalse(editor.events)


if __name__ == "__main__":
    unittest.main()

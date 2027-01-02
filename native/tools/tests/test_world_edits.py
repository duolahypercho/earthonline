"""Functional checks for the paired world-cache editor receipts."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import world_edits as proof

if __package__:
    from .test_light_receipts import replace, save
else:
    from test_light_receipts import replace, save


def fixture(folder, enabled):
    folder.mkdir()
    actor = "artist" if enabled else "other"
    flags = dict.fromkeys("lumen rt-gi ray-waves radiance-cache light-field devlogs lumen-screen-probes".split(), True)
    flags.update(dict.fromkeys("sharc lumen-lite smooth-time lumen-haze bounce-by-ray one-light-cache".split(), False))
    flags[proof.CACHE] = enabled
    args = ["--play"] + [("--" if v else "--no-") + k for k, v in flags.items()]
    save(folder / "inputs.json", dict(editor_check=True, commits={"checkout": "a"*40}, args=args))
    save(folder / "editor-arguments.json", dict(launch=args))
    save(folder / "editor-launch.json", dict(parser="play", quality="high", parameters={}, resolved=flags))
    trace, events = [], []
    camera = dict(eye_m=[1, 2, 3], forward=[0, 0, -1], fov_y_deg=65)
    lamp = dict(candela=20000, kelvin=3200, range=12, position=[1, 3, 4])
    asset = dict(asset="person/example", position=[1, 1, 4])
    stamps = []
    epoch = 1

    def cache(frame, first=False):
        if not enabled:
            return dict(active=False, requested=False, compiled=False, reason="not requested",
                        observation_epoch=None, observation_frame=None, cell_answers=None, reset=None,
                        editor_light_resets=None, last_editor_light_reset=None, cold_frames=None, warm_frames=None)
        answer = dict(frame=frame-1, hits=5, misses=1, writers=4, retained=8, shared=2)
        return dict(active=True, requested=True, compiled=True, reason=None, observation_epoch=epoch,
                    observation_frame=frame, cold_frames=epoch, warm_frames=frame-epoch,
                    editor_light_resets=len(stamps), last_editor_light_reset=stamps[-1] if stamps else None,
                    reset="editor lights changed" if first else None,
                    cell_answers=dict(listed=None, probes=None if first else answer))

    def change(applied):
        nonlocal epoch
        n = len(events) + 1
        frame = 10*n
        row = dict(actor=actor, revision=f"{actor}-{n}", presented_frame=frame, change=n, applied=applied)
        kind = "undo" if any(applied.get(k, False) is None for k in (proof.OBJECT, proof.LIGHT)) else "edit"
        events.append(dict(id=n, actor=actor, presented_frame=frame, fields=list(applied), kind=kind))
        if proof.LIGHT in applied:
            epoch += 1
            stamps.append(dict(epoch=epoch, gi_frame=frame))
            row.update(presented_revision=row["revision"], world_cache=cache(frame, True))
        if applied == {proof.OBJECT: None}:
            epoch += 2  # independent static generation changes
        trace.append(row.copy())
        return row

    def pair(row):
        frame, revision = row["presented_frame"]+3, row["revision"]
        lumen = dict(world_cache=cache(frame), probe_sampling=dict(gi_frame=frame))
        gpu = dict(sharc=False, rt_gi=True, radiance_cache=True, lumen_screen_probes=True)
        activation = dict(revision=revision, quality="high",
                          features={proof.CACHE: dict(requested=enabled, resolved=enabled)})
        status = dict(presented_frame=frame, revision=revision, presented_revision=revision, same_frame=True)
        return dict(earth_status=dict(status, rendering=dict(gpu_passes=gpu, lumen=lumen)),
                    earth_features=dict(status, rendering=dict(lumen=lumen, activation=activation)))

    def image(name, row, panel=None):
        trace.append(dict(image=name, camera=camera, revision=row["revision"], panel=panel, viewport=[1920, 1080],
                          frame=row["presented_frame"]+5))
        if name in ("04-light", "05-object", "11-restored"):
            save(folder / (name+".renderer.json"), pair(row))
        if panel == "Point lights":
            fields = {"Light": "—"} if len(stamps) != 1 else {
                "Light": "inspection", "Candela": "20000 cd", "Kelvin": "3200 K", "Range": "12.0 m"}
            save(folder / (name+".panel.json"), dict(title=panel,
                 rows=[dict(label=k, value=v) for k, v in fields.items()]))

    image("01-play", dict(revision=f"{actor}-0", presented_frame=0))
    patches = [None, {proof.LIGHT: lamp}, {proof.OBJECT: asset}, {proof.OBJECT: None}, {proof.LIGHT: None}]
    for name, patch in zip(proof.STAGES, patches):
        if patch:
            if proof.LIGHT in patch:
                image("04a-before-light" if not stamps else "04b-still-lit",
                      change({"panel": "Point lights"}), "Point lights")
            image(name, change(patch), "Point lights" if proof.LIGHT in patch else "Objects")
        row = change({"panel": "Lumen coverage"})
        sample = dict(state="recorded", revision=row["change"], frame=row["presented_frame"], regional=False)
        save(folder / (name+".lumen.json"), dict(camera=camera, revision=row["revision"],
             presented_frame=row["presented_frame"]+3, sample=sample, renderer=pair(row)))
    image("11-restored", change({"panel": None}))
    save(folder / "editor.json", trace)
    save(folder / "editor-events.json", events)


def cache_in(doc):
    pair = doc.get("renderer", doc)
    return [role["rendering"]["lumen"]["world_cache"] for role in pair.values()]


def first(trace, n=0):
    return [r for r in trace if proof.LIGHT in r.get("applied", {})][n]


class WorldEditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.on, self.off = (Path(temp.name) / k for k in ("on", "off"))
        fixture(self.on, True)
        fixture(self.off, False)

    def pair(self):
        return proof.verify(self.on, self.off)

    def test_only_lamp_revisions_move_the_editor_clock(self):
        result = self.pair()
        self.assertEqual(result["state"], "observed")
        self.assertEqual(result["disabled"]["state"], "disabled")
        active = result["enabled"]
        self.assertEqual(active["other_resets"], 2)
        self.assertEqual(active["object_edits"], {"placed": "retained", "removed": "other_reset"})
        self.assertEqual(active["actor"], "artist")
        self.assertIn("04-light", active["retained_since_edit"])
        self.assertNotIn("05b-removed", active["retained_since_edit"])
        self.assertIn("04c-light-off", active["retained_since_edit"])
        self.assertEqual([s["editor_light_resets"] for s in active["samples"] if s["name"].endswith("-first")],
                         [1, 2])

    def test_cold_submission_without_answers_is_not_a_measured_zero(self):
        active = self.pair()["enabled"]
        self.assertEqual(active["state"], "observed")
        first = [s for s in active["samples"] if s["name"].endswith("-first")]
        self.assertEqual(len(first), 2)
        for s in first:
            self.assertEqual(s["reset"], "editor lights changed")
            self.assertEqual(s["answer_state"], "unmeasured")
            self.assertEqual(s["unmeasured_sets"], ["probes", "listed"])
            self.assertIsNone(s["retained"])
            self.assertIsNone(s["shared"])

    def test_actual_zero_requires_a_read_and_preserves_the_missing_set(self):
        def stamp(trace):
            cache = first(trace)["world_cache"]
            cache["cell_answers"]["listed"] = dict(frame=cache["observation_frame"],
                                                   hits=4, misses=1, writers=4, shared=0, retained=0)
        replace(self.on / "editor.json", stamp)
        cold = self.pair()["enabled"]["samples"][1]
        self.assertEqual(cold["answer_state"], "measured")
        self.assertEqual(cold["unmeasured_sets"], ["probes"])
        self.assertEqual((cold["retained"], cold["shared"]), (0, 0))
        self.assertEqual(cold["answers"]["listed"]["writers"], 4)

    def test_warm_baseline_cannot_cover_missing_post_edit_answers(self):
        for name in ("04-light.renderer.json", "04-light.lumen.json", "04c-light-off.lumen.json"):
            replace(self.on / name, lambda d: [c["cell_answers"].update(probes=None) for c in cache_in(d)])
        result = self.pair()
        self.assertEqual(result["state"], "incomplete")
        active = result["enabled"]
        self.assertEqual(active["state"], "no_retained_after_edit")
        self.assertEqual(active["missing_retained_after_edit"], ["04-light", "04c-light-off"])
        self.assertIn("11-restored", active["retained_since_edit"])

    def test_same_frame_sharing_is_not_retained_light_after_undo(self):
        replace(self.on / "04c-light-off.lumen.json",
                lambda d: [c["cell_answers"]["probes"].update(retained=0, shared=9) for c in cache_in(d)])
        result = self.pair()
        self.assertEqual(result["state"], "incomplete")
        self.assertEqual(result["enabled"]["missing_retained_after_edit"], ["04c-light-off"])

    def test_old_report_cannot_establish_a_clear(self):
        replace(self.on / "03-baseline.lumen.json", lambda d: [c.pop("editor_light_resets") for c in cache_in(d)])
        with self.assertRaisesRegex(ValueError, "release"):
            self.pair()

    def test_delayed_stamp_cannot_replace_the_first_presentation(self):
        replace(self.on / "editor.json", lambda t: first(t).pop("world_cache"))
        with self.assertRaisesRegex(ValueError, "first presentation"):
            self.pair()

    def test_undo_requires_the_presented_change(self):
        replace(self.on / "editor.json", lambda t: first(t, 1).update(presented_revision=first(t)["revision"]))
        with self.assertRaisesRegex(ValueError, "presented revision"):
            self.pair()

    def test_history_undo_is_not_a_second_edit(self):
        def wrong_kind(events):
            [e for e in events if proof.LIGHT in e["fields"]][-1]["kind"] = "edit"
        replace(self.on / "editor-events.json", wrong_kind)
        with self.assertRaisesRegex(ValueError, "undo"):
            self.pair()

    def test_different_actor_cannot_undo_the_lamp(self):
        replace(self.on / "editor.json", lambda t: first(t, 1).update(actor="someone"))
        with self.assertRaisesRegex(ValueError, "History"):
            self.pair()

    def test_late_answers_cannot_reuse_pre_edit_light(self):
        def stale(doc):
            for cache in cache_in(doc):
                cache["cell_answers"]["probes"]["frame"] = cache["last_editor_light_reset"]["gi_frame"]-1
        replace(self.on / "04-light.renderer.json", stale)
        with self.assertRaisesRegex(ValueError, "survived"):
            self.pair()

    def test_retained_on_reset_frame_is_not_warm_evidence(self):
        def stale(trace):
            cache = first(trace)["world_cache"]
            cache["cell_answers"]["listed"] = dict(frame=cache["observation_frame"],
                                                   hits=1, misses=0, writers=1, shared=0, retained=1)
        replace(self.on / "editor.json", stale)
        with self.assertRaisesRegex(ValueError, "crossed reset"):
            self.pair()

    def test_streaming_reset_cannot_impersonate_an_edit(self):
        replace(self.on / "editor.json", lambda t: first(t)["world_cache"].update(reset="static scene changed"))
        with self.assertRaisesRegex(ValueError, "first presented"):
            self.pair()

    def test_unrelated_object_must_not_change_the_lamp_counter(self):
        replace(self.on / "05-object.lumen.json",
                lambda d: [c.update(editor_light_resets=2) for c in cache_in(d)])
        with self.assertRaisesRegex(ValueError, "extra"):
            self.pair()

    def test_warm_dispatch_without_retained_light_is_not_proof(self):
        replace(self.on / "03-baseline.lumen.json",
                lambda d: [c["cell_answers"]["probes"].update(retained=0) for c in cache_in(d)])
        self.assertEqual(self.pair()["enabled"]["state"], "no_retained_baseline")

    def test_inactive_requested_fallback_is_incomplete(self):
        def unavailable(trace):
            first(trace)["world_cache"].update(active=False, reason="probe hit lighting skipped",
                                               observation_epoch=None, observation_frame=None, cell_answers=None)
        replace(self.on / "editor.json", unavailable)
        self.assertEqual(self.pair()["state"], "incomplete")

    def test_off_control_cannot_retain_cache_history(self):
        replace(self.off / "editor.json", lambda t: first(t)["world_cache"].update(editor_light_resets=1))
        with self.assertRaisesRegex(ValueError, "Disabled cache"):
            self.pair()

    def test_wrong_camera_or_release_is_not_a_pair(self):
        replace(self.off / "inputs.json", lambda d: d.update(commits={"checkout": "b"*40}))
        with self.assertRaisesRegex(ValueError, "Different releases"):
            self.pair()
        replace(self.off / "05-object.lumen.json", lambda d: d["camera"].update(fov_y_deg=50))
        with self.assertRaisesRegex(ValueError, "Camera moved"):
            self.pair()

    def test_sharc_and_stale_renderer_data_are_rejected(self):
        replace(self.on / "04-light.renderer.json",
                lambda d: d["earth_status"]["rendering"]["gpu_passes"].update(sharc=True))
        with self.assertRaisesRegex(ValueError, "SHARC"):
            self.pair()
        replace(self.on / "04-light.renderer.json", lambda d: d["earth_features"].update(presented_frame=2))
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            self.pair()

    def test_later_warm_stamp_must_still_identify_the_original_reset(self):
        replace(self.on / "05b-removed.lumen.json",
                lambda d: [c["last_editor_light_reset"].update(gi_frame=22) for c in cache_in(d)])
        with self.assertRaisesRegex(ValueError, "stamp changed"):
            self.pair()

    def test_parser_cannot_silently_enable_another_light_cache(self):
        replace(self.off / "editor-launch.json",
                lambda d: d["resolved"].update({"one-light-cache": True}))
        with self.assertRaisesRegex(ValueError, "prerequisite"):
            self.pair()

    def test_different_placement_cannot_serve_as_control(self):
        replace(self.off / "editor.json", lambda t: first(t)["applied"][proof.LIGHT].update(position=[1, 4, 4]))
        with self.assertRaisesRegex(ValueError, "staged values"):
            self.pair()

    def test_mixed_session_revisions_break_coverage(self):
        def rename(trace):
            for row in trace:
                row["revision"] = row["revision"].replace("other-", "artist-")
                if "presented_revision" in row:
                    row["presented_revision"] = row["revision"]
        replace(self.off / "editor.json", rename)
        with self.assertRaisesRegex(ValueError, "coverage revision"):
            self.pair()

    def test_same_session_cannot_claim_a_second_launch(self):
        for file in self.off.glob("*.json"):
            file.write_text(file.read_text().replace("other-", "artist-"))
        with self.assertRaisesRegex(ValueError, "same editor session"):
            self.pair()

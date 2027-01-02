"""Exercise page attribution using native editor, clip and flight receipt shapes."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import card_receipts as check
if __package__:
    from .test_lumen_receipts import observation, still, editor
    from .test_light_receipts import clip_fixture, save, replace
else:
    from test_lumen_receipts import observation, still, editor
    from test_light_receipts import clip_fixture, save, replace


def sample(frame, clock):
    s = observation()
    s.update(frame=frame)
    s["submissions"]["shot_frame"] = frame
    s["submissions"]["passes"]["surface_cache"].update(before=clock-1, after=clock)
    cache = s["cards"]
    cache.update(generation=clock, frames=clock)
    life = cache["lifecycle"]
    life.update(atlas=7, invalidations=0, reuse_across_builds=True)
    life["visibility"].update(supported=True, fallback=None, reused_pages=1, static_pages=1,
                              recaptured_pages=1, reused_after_sync=clock-1,
                              total_reused_pages=clock-1, total_recaptured_pages=clock+1)
    return s


def private(root, enabled, session):
    root.mkdir()
    args = ["--play", "--no-smooth-time", "--rt-gi", "--devlogs", "--lumen"]
    if not enabled:
        args.append("--no-lumen-surface-cache")
    save(root / "inputs.json", dict(commits={"game":"a"*40}, args=args, editor_check=True))
    edits, events = [], []

    def change(patch):
        i = len(edits) + 1
        frame = 4*i
        edits.append(dict(change=i, actor=session, revision=f"{session}-{i}", presented_frame=frame, applied=patch))
        events.append(dict(id=i, actor=session, presented_frame=frame, fields=list(patch)))
        return i

    changes = [None, {"light.inspection":dict(position=[1,3,4], range=3, candela=100)},
               {"object.inspection":dict(position=[1,1,4], asset="person/test")},
               {"object.inspection":None}, {"light.inspection":None}]
    for n, (name, patch) in enumerate(zip(check.EDITS, changes)):
        if patch:
            change(patch)
        version = change({"panel":"Lumen coverage"})
        frame = 4*version
        rev = f"{session}-{version}"
        s = sample(frame, 31+n) if enabled else dict(state="unavailable", reason="no surface cache or gi")
        s["revision"] = version
        doc = editor(s)
        doc.update(revision=rev, presented_frame=frame+1, camera=dict(eye_m=[1,2,3], forward=[0,0,1], fov_y_deg=65))
        for reply in doc["renderer"].values():
            reply.update(revision=rev, presented_revision=rev, presented_frame=frame+1)
        doc["renderer"]["earth_features"]["rendering"]["activation"]["revision"] = rev
        render = doc["renderer"]["earth_status"]["rendering"]
        render["gpu_passes"]["lumen_surface_cache"] = enabled
        render["lumen"] = dict(surface_cache=dict(active=enabled, supported=True, requested=enabled,
                               reason=None if enabled else "not requested", submitted_frames=frame if enabled else None))
        save(root / (name+".lumen.json"), doc)
    save(root / "editor.json", edits)
    save(root / "editor-events.json", events)


def motion(root, enabled):
    clip_fixture(root)
    info = check.read(root / "inputs.json")
    info["lumen_clip_evidence"] = True
    info["args"].extend(["--devlogs", "--rt-gi", "--scene-light-capture", "--light-samples", check.SWITCHES[enabled]])
    save(root / "inputs.json", info)
    doc = check.read(root / "road.json")
    doc["command_line"] = info["args"]
    for row in doc["frames"]:
        tick = row["sim_frame"]
        receipt = still(sample(tick, 31+tick))
        receipt["shot_frame"] = tick
        if not enabled:
            draw = receipt["draw_submissions"]
            for key in ("surface_cache", "radiosity"):
                draw["passes"][key] = dict(draw["passes"]["probe_visibility"])
            receipt = dict(status="no_surface_cache_or_gi", regional=False, shot_frame=tick, draw_submissions=draw)
        row.update(lumen_evidence=receipt, light_samples=dict(uv=check.light.UV, frame=119+tick))
    save(root / "road.json", doc)


def crossing(root, enabled):
    root.mkdir()
    args = ["--play", "--planet-package", "--planet-lumen", "--rt-gi", "--devlogs", check.SWITCHES[enabled]]
    save(root / "inputs.json", dict(commits={"game":"a"*40}, args=args, region_crossing=True))
    for i, name in enumerate(check.REGIONS):
        frame, rev = i+5, f"flight-{i}"
        cut = dict(active=False, leaves=0)
        planet = dict(cell="aba"[i]*16, package_requested=True, package_revision="c"*64)
        gpu = dict(status="recorded", same_encoder=True, copy_attempted=True, submitted=True,
                   cluster_status=cut, schema="regional-selector-readback-v2", presented_frame=frame,
                   presented_revision=rev, copied=False, header=[], selected_leaves=0, selected_triangles=0,
                   submitted_draws=0, command_slots=0, buffer_bytes=112, command_words_le_hex="",
                   submitted_words_le_hex="", planet=planet, **planet, readback_sha256=hashlib.sha256(bytes(112)).hexdigest())
        history = dict(ready=True, fallback=None, atlas=i+1, previous_atlas=i or None, invalidations=0,
                       cut="tangent frame changed" if i else "entered region",
                       first_capture=dict(frame=1, reused_pages=0, recaptured_pages=10),
                       last_capture=dict(frame=3, reused_pages=10, recaptured_pages=0))
        if not enabled:
            history = dict(ready=False, previous_atlas=None, fallback="surface cache disabled")
        lighting = dict(attached=True, live=True, card_history=history)
        reply = dict(planet=dict(planet, objects=22), revision=rev, presented_revision=rev, presented_frame=frame,
                     rendering=dict(regional_clusters_gpu=gpu, planet=dict(clusters=cut, lighting=lighting)))
        save(root / (name+".json"), reply)


class CardReceipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off, self.repeat = [Path(tmp.name) / name for name in ("on","off","repeat")]

    def test_five_real_edit_revisions_and_two_independent_controls(self):
        for root, enabled, actor in [(self.on, True, "one"), (self.off, False, "two"), (self.repeat, True, "three")]:
            private(root, enabled, actor)
        result = check.verify(self.on, self.off, self.repeat)
        self.assertTrue(result["paired"])
        self.assertEqual(result["repeat"]["state"], "demonstrated")
        self.assertEqual(result["disabled"]["state"], "disabled")
        rows = result["observations"]
        self.assertEqual([r["revision"] for r in rows], [f"one-{i}" for i in (1,3,5,7,9)])
        self.assertEqual(rows[1]["interval"]["reused_after_sync"], 1)
        self.assertEqual(rows[1]["reused_texels"], 200)
        self.assertEqual(rows[1]["recaptured_pages"], 1)
        self.assertEqual(result["saved_draws"]["reused_texels"], 1000)
        self.assertEqual(rows[1]["direct_words"]["state"], "checked")

    def test_wrong_mode_camera_ledger_or_revision_cannot_be_a_control(self):
        private(self.on, True, "first")
        private(self.off, False, "second")
        with self.assertRaisesRegex(ValueError, "Wrong cache"):
            check.verify(self.on, self.off, self.off)
        for name, edit in [("04-light.lumen.json", lambda v: v["sample"].update(revision=5)),
                           ("05-object.lumen.json", lambda v: v["camera"].update(fov_y_deg=60)),
                           ("editor-events.json", lambda v: v[1].update(actor="wrong")),
                           ("editor.json", lambda v: v[3]["applied"]["object.inspection"].update(asset="person/b")),
                           ("inputs.json", lambda v: v["args"].append("--no-lumen")),
                           ("inputs.json", lambda v: v["commits"].update(game="b"*40))]:
            path = self.off / name
            original = path.read_bytes()
            replace(path, edit)
            with self.subTest(name=name), self.assertRaises(ValueError):
                check.verify(self.on, self.off)
            path.write_bytes(original)

    def test_unknown_readback_and_disabled_with_no_gi_are_not_controls(self):
        private(self.on, True, "first")
        private(self.off, False, "second")
        def no_trace(doc):
            doc["renderer"]["earth_status"]["rendering"]["gpu_passes"]["rt_gi"] = False
        replace(self.off/"04-light.lumen.json", no_trace)
        result = check.verify(self.on, self.off)
        self.assertFalse(result["paired"])
        self.assertEqual(result["disabled"]["state"], "unknown")
        with self.assertRaisesRegex(ValueError, "Duplicated"):
            check.verify(self.on, repeat=self.on)

    def test_motion_uses_the_actual_camera_clock_and_light_support(self):
        motion(self.on, True)
        motion(self.off, False)
        out = check.verify(self.on, self.off)
        self.assertTrue(out["paired"])
        self.assertEqual([r["moved"] for r in out["observations"]], [False, True, True])
        self.assertEqual(out["observations"][1]["interval"]["total_reused"], 6)
        path = self.off / "road.json"
        original = path.read_bytes()
        for edit in [lambda r: r["frames"][1]["light_samples"].update(frame=119),
                     lambda r: r["frames"][1].update(eye=[0,0,1]),
                     lambda r: r["frames"][0]["lumen_evidence"]["draw_submissions"]["passes"]["surface_cache"].update(
                         pipeline_attached=True),
                     lambda r: r["command_line"].append("--lumen-surface-cache"),
                     lambda r: r.update(world_time_s=42)]:
            path.write_bytes(original)
            replace(path, edit)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                check.verify(self.on, self.off)

    def test_regional_release_requires_three_cold_then_warm_atlases_and_actual_flight(self):
        crossing(self.on, True)
        crossing(self.off, False)
        out = check.verify(self.on, self.off)
        self.assertTrue(out["paired"])
        self.assertEqual([r["atlas"] for r in out["observations"]], [1,2,3])
        path = self.on/"region-across.json"
        def card(v):
            return v["rendering"]["planet"]["lighting"]["card_history"]
        replace(path, lambda v: card(v).update(previous_atlas=9))
        self.assertEqual(check.verify(self.on)["state"], "fallback")
        replace(path, lambda v: card(v)["first_capture"].update(reused_pages=1))
        with self.assertRaisesRegex(ValueError, "stale cards"):
            check.verify(self.on)
        replace(path, lambda v: v["rendering"].update(regional_clusters_gpu=dict(status="unavailable", reason="callback")))
        self.assertEqual(check.verify(self.on)["state"], "unknown")

    def test_real_atlas_can_be_unable_to_reuse_pages(self):
        crossing(self.on, True)
        crossing(self.off, False)
        def unsupported(reply):
            card = reply["rendering"]["planet"]["lighting"]["card_history"]
            card.update(fallback="shader requires a fresh visibility query")
            card["last_capture"].update(reused_pages=0, recaptured_pages=10)
        replace(self.on / "region.json", unsupported)
        self.assertEqual(check.verify(self.on, self.off)["state"], "unsupported")
        replace(self.off / "region-across.json", lambda x: x["rendering"].update(regional_clusters_gpu=None))
        out = check.verify(self.on, self.off)
        self.assertFalse(out["paired"])
        self.assertEqual(out["disabled"]["state"], "unknown")

    def test_repeated_edit_session_and_stale_lighting_fail(self):
        private(self.on, True, "one")
        private(self.repeat, True, "one")
        with self.assertRaisesRegex(ValueError, "Repeated editor"):
            check.verify(self.on, repeat=self.repeat)
        s = sample(36,31)
        s["counters"]["direct_lighting"].update(shared_word_reads=0, point_word_reads=0)
        self.assertEqual(check.page_sample(s["cards"], s["counters"])["direct_words"]["state"], "unknown")
        s["counters"]["direct_lighting"].update(stale_words=1)
        with self.assertRaisesRegex(ValueError, "Stale direct"):
            check.page_sample(s["cards"], s["counters"])

    def test_divergent_card_clocks_and_phantom_gpu_hits_are_invalid(self):
        s = sample(36,31)
        cache, counters = s["cards"], s["counters"]
        first = check.page_sample(cache, counters)
        with self.assertRaisesRegex(ValueError, "Stale"):
            check.link_pages(first, deepcopy(first))
        with self.assertRaisesRegex(ValueError, "Stale"):
            check.link_pages(first, dict(first, capture=32, total_reused=2))
        visibility = cache["lifecycle"]["visibility"]
        visibility.update(reused_pages=0, recaptured_pages=2)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            check.page_sample(cache, counters)
        counters["visibility"].update(reused_texels=0, retraced_texels=508)
        self.assertEqual(check.page_sample(cache, counters)["state"], "fallback")
        visibility.update(supported=False, active=False, fallback="unsupported")
        self.assertEqual(check.page_sample(cache, counters)["state"], "unsupported")
        visibility.pop("total_reused_pages")
        self.assertEqual(check.page_sample(cache, counters)["state"], "unknown")


if __name__ == "__main__":
    unittest.main()

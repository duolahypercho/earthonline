"""Synthetic native camera clips. No renderer or shader compiler needed."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import secondary_pair as pair

if __package__:
    from .test_light_receipts import clip_fixture, save
else:
    from test_light_receipts import clip_fixture, save


def model(row, serial, changed):
    # The old slot has been retired by the time the source counters arrive.
    obj = 31 if changed else 22
    key = hashlib.sha256(b"next" if changed else b"house").digest()[:8][::-1].hex()
    identity = dict(object=key, original_material=2, resolved_material=9, part=2)
    asset = dict(identity, scene_id=obj, revision="c"*64, source="front.glb",
                 upload_sha256="d"*64, first_index=12, index_count=6, material_matches=True)
    common = dict(bank=0, object=obj, first_serial=serial,
                  secondary_view_leaves=2, source="Model")
    owner = dict(common, tile=obj-2, pages=0, clusters=2, model_cook=dict(asset=asset))
    covered = dict(common, owner=obj-2, asset=identity, registered=True)
    raw = b"".join(pair.cluster_feedback.CLUSTER.pack(
        x-1, 0, -1, 0, x+1, 1, 1, 0, i, 3, 0, 0, 0xffffffff, 0, 0, 0)
        for i, x in enumerate((-5, 5)))
    src = dict(common, tile=obj-2, pinned_bytes=8, page_bytes=[], clusters_le=raw.hex(),
               sha256=hashlib.sha256(raw + struct.pack("<I", 8)).hexdigest())
    c = row["cluster_geometry"]
    c["roster"].update(active=[owner], static_clusters=0, bank_clusters=128, cluster_capacity=2048)
    c["nanite_pages"]["coverage"]["active"] = [covered]
    c.update(bank_sources=[src], visible=1, kit_visible=0, kit_fine=0, fine=0, fallback=0,
             visible_samples=[dict(id=1, object=obj, level="pinned", error_px=0)])


def source(enabled, serial, sun):
    planes = [[1, 0, 0, 0 if sun else 10], [-1, 0, 0, 10 if sun else 0],
              [0, 1, 0, 10], [0, -1, 0, 10], [0, 0, 1, 10], [0, 0, -1, 10]]
    item = dict(slot=0, object=22, kind=4, group=2, role=1, material=9, base_vertex=7,
                source_first=12, source_count=6, first=15 if enabled and sun else 12,
                count=3 if enabled else 6, leaves=2 if enabled else 0,
                bank=0 if enabled else None, min=[-6, 0, -1], max=[6, 1, 1])
    return dict(serial=serial, view=1 if sun else 3, commands=1, bound=2, valid=True,
                planes=planes, spans=[item], omitted=dict.fromkeys(pair.BINS, 0))


def fixture(folder, enabled):
    clip_fixture(folder)
    (folder / "result.log").write_text("capture complete")
    info = json.loads((folder / "inputs.json").read_bytes())
    info["args"].extend(["--virtual-geometry", "--shared-geometry", "--nanite-pages", "--nanite-lod",
                         "--cluster-view", "--bounded-draws", "--no-indirect-count", "--no-model-lods",
                         "--no-probe-grid", pair.CITY[enabled]])
    plan = folder / "capture/clip.json"
    spec, = json.loads(plan.read_bytes())
    spec["keys"][-1]["t"] = 0.1
    spec.pop("hour_end")
    spec.update(seconds=0.1, fps=60, track_models=["model"])
    save(plan, [spec])
    info["camera"]["sha256"] = hashlib.sha256(plan.read_bytes()).hexdigest()
    save(folder / "inputs.json", info)
    doc = json.loads((folder / "road.json").read_bytes())
    doc["command_line"] = ["app", "--sealed-rooms", "--measured-defaults", "--clip",
                           str(plan), *info["args"][2:], "--out", str(folder)]
    doc["build"].update(commit="a"*40, exe_sha256="b"*64)
    doc["sequence"].update(seconds=0.1, written_frames=7, written_fps=60, keys=spec["keys"])
    first, serial = (120, 80) if enabled else (700, 480)
    frames = doc["frames"]
    for num in range(3, 7):
        template = deepcopy(frames[-1])
        path = f"road/{num:04}.png"
        (folder / path).write_bytes((folder / template["file"]).read_bytes())
        template.update(file=path, frame=num)
        frames.append(template)
    for tick, row in enumerate(frames):
        i = tick - 4
        row.pop("time_of_day")
        row.update(eye=pair.clips.clip_camera(spec["keys"], tick/60)[:3])
        views = dict(frame=first+i, sun=None, probe=None)
        if i >= (1 if enabled else 2):
            views["sun"] = dict(frame=first, cascade_mask=2, trimmed=[0, int(enabled), 0],
                                rejected=0, within_bounds=True, sources=[source(enabled, serial, True)])
        if i == 2:
            views["probe"] = dict(frame=first, face=3, trimmed=int(enabled),
                                  rejected=0, within_bounds=True, sources=source(enabled, serial, False))
        route = dict(camera=enabled, secondary_view_banks=enabled, model_pages_enabled=enabled, active=[])
        covered = dict(route, parked=False, frame=dict(submitted_serial=serial+i, consumed_serial=serial+i, diagnostics=True))
        row.update(sim_frame=tick, t_s=tick/60, tracked_models=dict(models=[
            dict(id="model", source="front.glb", record="house", group=2, revision="c"*64,
                 ready=True, detailed=True, state="Resident", near_fade=False, near_selected=True)]))
        row["cluster_geometry"] = dict(shared_geometry=True, submitted_serial=serial+i,
            consumed_serial=serial+i, secondary_views=views, roster=route,
            nanite_pages=dict(applied=True, nanite_lod=True, coverage=covered))
        if enabled:
            model(row, serial+i, i != 0)
    save(folder / "road.json", doc)
    return doc


def last(doc):
    return doc["frames"][-1]["cluster_geometry"]["secondary_views"]


class SecondarySource(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = [Path(tmp.name) / d for d in ("on", "off")]
        self.enabled, self.control = fixture(self.on, True), fixture(self.off, False)

    def test_same_source_tick_with_different_clocks_delays_and_recycled_bank(self):
        report = pair.verify(self.on, self.off)
        self.assertEqual(report["state"], "observed")
        self.assertIsNone(report["silhouette_match"])
        road = report["clips"]["road"]
        self.assertEqual(road["camera_sun_probe_examples"], [dict(source_tick=4, object=22)])
        for kind in ("sun", "probe"):
            self.assertEqual(road["registered_tracked_trims"][kind], {"model": 1})
            self.assertEqual(road["counts"][kind]["paired_trimmed"], 1)
            e, = road["examples"][kind]
            self.assertEqual((e["source_tick"], e["serial"], e["control_serial"]), (4, 80, 480))
            self.assertEqual((e["frame"], e["control_frame"]), (120, 700))
            self.assertEqual((e["delay"], e["control_delay"]), (1 if kind == "sun" else 2, 2))
            self.assertEqual(e["span"]["tracked"], "model")
            self.assertTrue(e["span"]["camera_sample"])

    def test_missing_tracking_or_delayed_camera_does_not_imply_a_match(self):
        row = self.enabled["frames"][4]
        row.pop("tracked_models")
        c = row["cluster_geometry"]
        c["consumed_serial"] = c["nanite_pages"]["coverage"]["frame"]["consumed_serial"] = 79
        save(self.on / "road.json", self.enabled)
        report = pair.verify(self.on, self.off)
        road = report["clips"]["road"]
        self.assertEqual(road["camera_sun_probe_trim_count"], 0)
        self.assertEqual(road["enabled"]["tracked_models_missing"], 1)
        for kind in ("sun", "probe"):
            self.assertEqual(road["registered_tracked_trims"][kind], {})
            self.assertEqual(road["counts"][kind]["paired_trimmed"], 1)
            self.assertEqual(road["counts"][kind]["trimmed_camera_sampled"], 0)

    def test_missing_face_or_ordinary_span_is_incomplete(self):
        for reason in ("missing", "different_plane", "different_face", "unsampled", "old", "unavailable"):
            doc = deepcopy(self.control)
            record = last(doc)["probe"]
            if reason == "missing":
                last(doc)["probe"] = None
            elif reason == "different_plane":
                record["sources"]["planes"][1][3] = 1
            elif reason == "different_face":
                record["face"] = record["sources"]["view"] = 4
            elif reason == "unavailable":
                doc["frames"][4]["cluster_geometry"].pop("roster")
            elif reason == "unsampled":
                record["sources"]["spans"] = []
            else:
                record.pop("sources")
            save(self.off / "road.json", doc)
            with self.subTest(reason=reason):
                out = pair.verify(self.on, self.off)
                self.assertEqual(out["state"], "incomplete")
                self.assertTrue(any("probe" in gap for gap in out["gaps"]))

    def test_stale_feedback_and_pre_clip_sources_are_invalid(self):
        for change in ("serial", "clock", "future", "preclip", "expired", "repeat", "assignment"):
            doc = deepcopy(self.enabled)
            v = last(doc)
            if change == "serial":
                v["probe"]["sources"]["serial"] += 1
            elif change == "clock":
                v["frame"] += 4
            elif change == "repeat":
                v["sun"]["sources"][0]["bound"] += 1
            elif change == "assignment":
                doc["frames"][4]["cluster_geometry"]["roster"]["active"][0]["first_serial"] = 81
            else:
                v["probe"]["frame"] = v["frame"] + 1 if change == "future" else v["frame"] - (5 if change == "expired" else 7)
            save(self.on / "road.json", doc)
            with self.subTest(change=change), self.assertRaises(ValueError):
                pair.verify(self.on, self.off)

    def test_invalid_native_lists_and_omission_counts(self):
        for edit in (dict(bound=0), dict(view=2), dict(serial=None), dict(valid=False),
                     dict(planes=None), dict(omitted=dict.fromkeys(pair.BINS, 1))):
            doc = deepcopy(self.enabled)
            last(doc)["probe"]["sources"].update(edit)
            save(self.on / "road.json", doc)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                pair.verify(self.on, self.off)

    def test_contradictory_geometry_and_visibility(self):
        for edit in (dict(slot=2), dict(first=11), dict(count=5), dict(first=18),
                     dict(bank=1), dict(object=31), dict(material=4), dict(group=7),
                     dict(min=[8, 1, 1]), dict(leaves=3), dict(source_count=9)):
            doc = deepcopy(self.enabled)
            last(doc)["probe"]["sources"]["spans"][0].update(edit)
            save(self.on / "road.json", doc)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                pair.verify(self.on, self.off)
        last(self.enabled)["probe"]["sources"]["planes"][1][3] = 12
        save(self.on / "road.json", self.enabled)
        with self.assertRaisesRegex(ValueError, "visible leaf"):
            pair.verify(self.on, self.off)

    def relocate(self):
        for folder, doc, serial, frame, base, first in (
                (self.on, self.enabled, 80, 120, 7, 12),
                (self.off, self.control, 480, 700, 47, 30)):
            item = last(doc)["probe"]["sources"]["spans"][0]
            item.update(first=first, source_first=first, base_vertex=base)
            item["upload"] = dict(
                object=hashlib.sha256(b"house").digest()[:8][::-1].hex(), part=2,
                source="front.glb", revision="c"*64, upload_sha256="d"*64,
                scene_id=22, group=2, resolved_material=9, base_object=20,
                base_vertex=base, base_index=first-6, index_offset=6,
                first_index=first, index_count=6, serial=serial, frame=frame)
            save(folder / "road.json", doc)

    def test_relocation_needs_both_local_bindings_and_identical_uploaded_bytes(self):
        self.relocate()
        report = pair.verify(self.on, self.off)
        self.assertEqual(report["state"], "observed")
        counts = report["clips"]["road"]["counts"]["probe"]
        self.assertEqual((counts["paired_uploads"], counts["verified_relocations"]), (1, 1))
        for edit in (None, dict(part=1, base_object=21), dict(base_index=21, index_offset=9),
                     dict(group=1), dict(resolved_material=0), dict(frame=701), dict(serial=481),
                     dict(base_vertex=46), dict(first_index=3), dict(index_count=3),
                     dict(object="0"*16), dict(source="other.glb"), dict(revision="a"*64),
                     dict(upload_sha256="e"*64), dict(upload_sha256="bad")):
            doc = deepcopy(self.control)
            span = last(doc)["probe"]["sources"]["spans"][0]
            if edit is None:
                span.pop("upload")
            else:
                span["upload"].update(edit)
            save(self.off / "road.json", doc)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                pair.verify(self.on, self.off)

    def test_missing_registration_is_explicit_even_when_addresses_match(self):
        for folder, doc in ((self.on, self.enabled), (self.off, self.control)):
            last(doc)["probe"]["sources"]["spans"][0]["upload"] = None
            save(folder / "road.json", doc)
            with self.assertRaisesRegex(ValueError, "paired upload identity"):
                pair.verify(self.on, self.off)

    def test_identical_digests_cannot_contradict_camera_registration(self):
        self.relocate()
        for folder, doc in ((self.on, self.enabled), (self.off, self.control)):
            last(doc)["probe"]["sources"]["spans"][0]["upload"]["upload_sha256"] = "b"*64
            save(folder / "road.json", doc)
        with self.assertRaisesRegex(ValueError, "camera registration"):
            pair.verify(self.on, self.off)

    def test_control_must_preserve_geometry_and_draw_the_full_range(self):
        for edit in (dict(source_first=21, first=21), dict(count=3), dict(bank=0),
                     dict(base_vertex=0), dict(max=[8, 1, 1]), dict(material=8)):
            doc = deepcopy(self.control)
            last(doc)["probe"]["sources"]["spans"][0].update(edit)
            save(self.off / "road.json", doc)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                pair.verify(self.on, self.off)

    def test_unmatched_inserted_controls_and_unfrozen_paths(self):
        path = self.off / "road.json"
        for index, value in ((1, "--other-default"), (2, "--not-the-marker"), (4, "unfrozen.json")):
            doc = deepcopy(self.control)
            doc["command_line"][index] = value
            save(path, doc)
            with self.subTest(value=value), self.assertRaises(ValueError):
                pair.verify(self.on, self.off)

    def test_bad_release_or_plan(self):
        for reason in ("revision", "camera", "control", "log"):
            doc = deepcopy(self.control)
            if reason == "revision":
                doc["build"]["exe_sha256"] = "a"*64
            elif reason == "camera":
                doc["frames"][1]["eye"][2] += 1
            elif reason == "control":
                doc["command_line"].append("--nanite-city")
            else:
                (self.off / "result.log").write_text("uncaptured error")
            save(self.off / "road.json", doc)
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                pair.verify(self.on, self.off)


if __name__ == "__main__":
    unittest.main()

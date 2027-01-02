"""Synthetic saved layers on the bounded secondary clip fixture, no native launch."""
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __package__:
    from . import test_secondary_pair as clips
else:
    import test_secondary_pair as clips
from earth_perf import layer_pair as layers


SUN = dict(kind="sun", view=1, start=3, end=5)
PROBE = dict(kind="probe", view=3, start=4, end=6)
VP = [[int(i == j) for j in range(4)] for i in range(4)]


def plan(folder, requests):
    plan = folder / "capture/clip.json"
    spec, = json.loads(plan.read_bytes())
    if requests is None:
        spec.pop("secondary_layers", None)
    else:
        spec["secondary_layers"] = requests
    clips.save(plan, [spec])
    path = folder / "inputs.json"
    meta = json.loads(path.read_bytes())
    meta["camera"]["sha256"] = hashlib.sha256(plan.read_bytes()).hexdigest()
    clips.save(path, meta)


def payload(folder, record, key, packed):
    name = f"layer-{record['sim_frame']:04}-{record['kind']}-{record['view']}-{key}.bin"
    (folder / "road" / name).write_bytes(packed)
    record[key] = dict(file=name, bytes=len(packed), sha256=hashlib.sha256(packed).hexdigest())


def fixture(folder, enabled):
    doc = clips.fixture(folder, enabled)
    plan(folder, [SUN, PROBE])
    row = doc["frames"][4]
    c = row["cluster_geometry"]
    common = dict(frame=c["secondary_views"]["frame"], serial=c["submitted_serial"], sim_frame=4,
                  width=3, height=2, view_projection_columns=VP)
    sun = dict(common, kind="sun", view=1, request=SUN, depth_format="Depth16Unorm",
               color_format=None, clear_depth=1, reversed_z=False)
    probe = dict(common, kind="probe", view=3, request=PROBE, depth_format="Depth32Float",
                 color_format="Rgba16Float", clear_depth=0, reversed_z=True)
    a = [0, 65535, 65535, 175, 300, 1024] if enabled else [0, 65535, 100, 65535, 400, 1023]
    b = [0, 1, .5, .25, .125, .625] if enabled else [0, 1, .25, .5, .125, .625]
    payload(folder, sun, "depth", struct.pack("<6H", *a))
    payload(folder, probe, "depth", struct.pack("<6f", *b))
    payload(folder, probe, "raw", struct.pack("<4e", 1, -2, 3, 0 if enabled else .5)
            + struct.pack("<4e", 1, 2, 4, .5)*5)
    row["secondary_layers"] = [sun, probe]
    clips.save(folder / "road.json", doc)
    return json.loads((folder / "road.json").read_bytes())


def pair(doc):
    return doc["frames"][4]["secondary_layers"]


class LayerPair(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = [Path(tmp.name) / d for d in ("on", "off")]
        self.enabled = fixture(self.on, True)
        self.control = fixture(self.off, False)

    def verify(self):
        return layers.verify(self.on, self.off)

    def test_later_schedules_cannot_change_defaults_even_if_controls_agree(self):
        for folder in (self.on, self.off):
            plan_file = folder / "capture/clip.json"
            spec, = json.loads(plan_file.read_bytes())
            clips.save(plan_file, [spec, dict(spec, name="return")])
            inputs = folder / "inputs.json"
            meta = json.loads(inputs.read_bytes())
            meta["camera"]["sha256"] = hashlib.sha256(plan_file.read_bytes()).hexdigest()
            clips.save(inputs, meta)
            shutil.copytree(folder / "road", folder / "return")
            doc = json.loads((folder / "road.json").read_bytes())
            doc["name"] = "return"
            for frame in doc["frames"]:
                frame["file"] = frame["file"].replace("road/", "return/")
            clips.save(folder / "return.json", doc)
        self.assertEqual(set(self.verify()["clips"]), {"road", "return"})
        for folder in (self.on, self.off):
            path = folder / "return.json"
            doc = json.loads(path.read_bytes())
            doc["command_line"][1] = "--different-default"
            clips.save(path, doc)
        with self.assertRaisesRegex(ValueError, "defaults"):
            self.verify()

    def test_join_current_layers_to_independent_delayed_sources(self):
        report = self.verify()
        self.assertEqual(report["state"], "observed")
        sun, probe = report["clips"]["road"]
        self.assertEqual([sun[k]["delay"] for k in ("trimmed", "ordinary")], [1, 2])
        self.assertEqual([sun[k]["serial"] for k in ("trimmed", "ordinary")], [80, 480])
        self.assertEqual([sun[k]["frame"] for k in ("trimmed", "ordinary")], [120, 700])
        for sample in (sun, probe):
            self.assertEqual(sample["paired_trimmed_objects"], [22])
            self.assertEqual(sample["trimmed"]["sim_frame"], 4)
        s, p = sun["depth"], probe["depth"]
        self.assertEqual([s[k] for k in ("gained", "lost", "both_clear", "both_covered")], [1, 1, 1, 3])
        self.assertEqual(s["examples"]["lost"]["xy"], [2, 0])
        self.assertEqual(s["examples"]["gained"]["xy"], [0, 1])
        self.assertEqual(s["max_abs_depth_delta"], 100/65535)
        self.assertEqual(p["silhouette_changes"], 0)
        self.assertEqual(p["max_abs_depth_delta"], .25)
        for d in (s, p):
            self.assertEqual([d[k] for k in ("nearer", "farther", "depth_changes")], [1, 1, 2])
        self.assertEqual(probe["raw"], dict(changed_pixels=1, changed_rgba=[0, 0, 0, 1],
                                            max_abs_rgba=[0, 0, 0, .5],
                                            before_sky=dict(trimmed_covered=5, ordinary_covered=6,
                                                            gained=0, lost=1, both_covered=5)))

    def test_invisible_or_unmatched_layers_stay_partial(self):
        for key in (SUN, PROBE):
            doc = deepcopy(self.control)
            pair(doc).pop(int(key == PROBE))
            doc["missing_secondary_layers"] = [key]
            clips.save(self.off / "road.json", doc)
            report = self.verify()
            self.assertEqual(report["state"], "partial")
            row = report["clips"]["road"][int(key == PROBE)]
            self.assertEqual(row["gap"], "missing_layer")
            self.assertNotIn("depth", row)
        for root, doc in ((self.on, self.enabled), (self.off, self.control)):
            payload(root, pair(doc)[0], "depth", struct.pack("<6H", *([65535]*6)))
            clips.save(root / "road.json", doc)
        sun = self.verify()["clips"]["road"][0]
        self.assertEqual(sun["gap"], "no_covered_pixel")
        self.assertIsNone(sun["depth"]["max_abs_depth_delta"])

    def test_projection_or_source_mismatch_cannot_borrow_other_views(self):
        for reason in ("different_view_projection", "different_cull_planes", "missing_delayed_source",
                       "no_paired_trimmed_model"):
            doc = deepcopy(self.control)
            source = clips.last(doc)["probe"]["sources"]
            if reason == "different_view_projection":
                pair(doc)[1]["view_projection_columns"][3][0] = .001
            elif reason == "different_cull_planes":
                source["planes"][0][3] += 1
            elif reason == "missing_delayed_source":
                del clips.last(doc)["probe"]["sources"]
            else:
                source["spans"][0]["object"] += 1
            clips.save(self.off / "road.json", doc)
            with self.subTest(reason=reason):
                report = self.verify()
                self.assertEqual(report["state"], "partial")
                self.assertEqual(report["clips"]["road"][1]["gap"], reason)

    def test_reject_cross_frame_or_wrong_identity(self):
        for edit in (
            lambda r: r.update(frame=121),
            lambda r: r.update(serial=79),
            lambda r: r.update(kind="probe"),
            lambda r: r.update(view=True),
            lambda r: r.update(sim_frame=5),
            lambda r: r["request"].update(end=4),
            lambda r: r.update(clear_depth=0),
            lambda r: r.update(reversed_z=True),
            lambda r: r.update(reversed_z=True, clear_depth=0),
            lambda r: r.update(depth_format="Depth32Float", width=1, height=3),
            lambda r: r.update(width=4),
            lambda r: r.update(color_format="Rgba16Float"),
            lambda r: r.update(view_projection_columns=[[1]*4]*4),
            lambda r: r["depth"].update(file="../road/" + r["depth"]["file"]),
            lambda r: r["depth"].update(bytes=6),
            lambda r: r["depth"].update(sha256="0"*64),
        ):
            with self.subTest(line=edit.__code__.co_firstlineno), self.assertRaises(ValueError):
                doc = deepcopy(self.enabled)
                edit(pair(doc)[0])
                clips.save(self.on / "road.json", doc)
                self.verify()

    def test_invalid_schedule_duplicate_saves_and_expired_views(self):
        for requests in ([], [SUN, SUN], [SUN, dict(SUN, start=5, end=6)],
                         [dict(PROBE, end=7)], [dict(PROBE, view=6)], [dict(SUN, extra=3)]):
            with self.subTest(requests=requests), self.assertRaises(ValueError):
                layers.schedule(dict(secondary_layers=requests), self.enabled)
        for edit in (lambda d: pair(d).append(pair(d)[0]),
                     lambda d: pair(d).pop(),
                     lambda d: d.update(missing_secondary_layers=[SUN]),
                     lambda d: clips.last(d)["probe"].update(frame=115),
                     lambda d: clips.last(d)["probe"]["sources"].update(serial=81)):
            with self.subTest(line=edit.__code__.co_firstlineno), self.assertRaises(ValueError):
                doc = deepcopy(self.enabled)
                edit(doc)
                clips.save(self.on / "road.json", doc)
                self.verify()

    def test_stale_truncated_nonfinite_or_missing_payload_on_either_arm(self):
        probe = pair(self.enabled)[1]
        old_depth = (self.on / "road" / probe["depth"]["file"]).read_bytes()
        old_color = (self.on / "road" / probe["raw"]["file"]).read_bytes()
        for key, bad in (("depth", old_depth[:-1]), ("raw", old_color[2:]),
                         ("depth", struct.pack("<f", float("nan")) + old_depth[4:]),
                         ("depth", struct.pack("<f", -1.) + old_depth[4:]),
                         ("raw", struct.pack("<e", float("inf")) + old_color[2:])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                payload(self.on, probe, "depth", old_depth)
                payload(self.on, probe, "raw", old_color)
                payload(self.on, probe, key, bad)
                clips.save(self.on / "road.json", self.enabled)
                self.verify()
        # Removing a requested layer on the opposite side never waives validation.
        pair(self.control).pop()
        self.control["missing_secondary_layers"] = [PROBE]
        clips.save(self.off / "road.json", self.control)
        with self.assertRaises(ValueError):
            self.verify()

    def test_reject_face_not_submitted_for_saved_tick(self):
        record = clips.last(self.control)["probe"]
        record.update(face=2)
        record["sources"].update(view=2)
        clips.save(self.off / "road.json", self.control)
        with self.assertRaisesRegex(ValueError, "absent from submitted list"):
            self.verify()

    def test_different_rendered_ticks_are_partial_and_a_skipped_earlier_view_is_invalid(self):
        doc = self.control
        sun = pair(doc).pop(0)
        data = (self.off / "road" / sun["depth"]["file"]).read_bytes()
        next_row = doc["frames"][5]
        sun.update(sim_frame=5, frame=701, serial=481)
        payload(self.off, sun, "depth", data)
        next_row["secondary_layers"] = [sun]
        clips.save(self.off / "road.json", doc)
        # The delayed list still proves this cascade was rendered at tick 4.
        with self.assertRaisesRegex(ValueError, "earlier rendered tick"):
            self.verify()
        delayed = clips.last(doc)["sun"]
        delayed.update(frame=701)
        delayed["sources"][0].update(serial=481)
        clips.save(self.off / "road.json", doc)
        result = self.verify()
        self.assertEqual(result["state"], "partial")
        self.assertEqual(result["clips"]["road"][0]["gap"], "different_saved_ticks")
        self.assertNotIn("depth", result["clips"]["road"][0])

    def test_cli_distinguishes_measured_changes_missing_layer_and_corrupt_sidecar(self):
        def invoke():
            out = io.StringIO()
            args = ["layer_pair", str(self.on), str(self.off)]
            with patch.object(sys, "argv", args), redirect_stdout(out):
                code = layers.main()
            return code, json.loads(out.getvalue())["state"]

        self.assertEqual(invoke(), (0, "observed"))
        pair(self.enabled).pop()
        self.enabled.update(missing_secondary_layers=[PROBE])
        clips.save(self.on / "road.json", self.enabled)
        self.assertEqual(invoke(), (1, "partial"))
        path = self.off / "road" / pair(self.control)[1]["raw"]["file"]
        path.write_bytes(bytes(path.stat().st_size))
        self.assertEqual(invoke(), (2, "invalid"))

    def test_report_missing_schedule_on_archived_clips(self):
        for root, doc in ((self.on, self.enabled), (self.off, self.control)):
            plan(root, None)
            del doc["frames"][4]["secondary_layers"]
            clips.save(root / "road.json", doc)
        self.assertEqual(self.verify()["gaps"], ["road no layer requests"])


if __name__ == "__main__":
    unittest.main()

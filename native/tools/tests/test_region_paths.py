"""Paired native flight artifacts, without a renderer or a regional package install."""
import math
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import region_paths as paths
if __package__:
    from . import test_region_compare as flight
else:
    import test_region_compare as flight


def png(pixel):
    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))

    header = struct.pack(">IIBBBBB", 16, 8, 8, 0, 0, 0, 0)
    raw = (b"\0" + bytes([pixel]) * 16) * 8
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def surface(enabled):
    layer = dict(ready=True, source="full", resolution=4096)
    scan = dict(name="road", layer=2, backing=layer, last_bound=True, linear=True)
    grid = dict(ways=[42], segments=3, scans=[scan]) if enabled else None
    return dict(requested=True, active=True, ground_ready=True, early_ground=False, submissions=3,
                last_bound_scans=True, scan_backing=[layer, layer], survey_enabled=True,
                paths_bound=enabled, path_candidates=int(enabled), surveyed_paths=grid)


def pair(root):
    flight.fixture(root)
    on, off = root / "region-fence", root / "control"
    source = root / "sample.region"
    old = paths.digest(source.read_bytes())
    flight.save(source, dict(osm=dict(lat=flight.HOME[0], lon=flight.HOME[1])))
    package = paths.digest(source.read_bytes())
    for file in on.glob("*.json"):
        file.write_text(file.read_text().replace(old, package))
    shutil.copytree(on, off)
    for file in off.glob("*.json"):
        file.write_text(file.read_text().replace("host1-", "host2-"))
    for folder, enabled, session in ((on, True, "host1"), (off, False, "host2")):
        info = paths.read(folder / "inputs.json")
        features = paths.read(folder / "earth_features.json")
        controls = features["rendering"]["activation"]["features"]
        controls["planet-clusters"]["active"] = True
        info["args"].extend(["--planet-surface-detail", "--play-prefetch-materials", paths.SWITCHES[enabled]])
        for key in ("planet-footways", "planet-surface-detail", "play-prefetch-materials"):
            v = enabled if key == "planet-footways" else True
            controls[key] = dict(active=v, resolved=v, launch_request=v)
        for key in ("planet-footways", "planet-surface-detail", "planet-clusters"):
            controls[key]["observed_revision"] = features["revision"]
        flight.save(folder / "inputs.json", info)
        flight.save(folder / "earth_features.json", features)
        actions = []
        scales = []
        for i, name in enumerate(paths.region.REGIONS + paths.LENS):
            if name in paths.LENS:
                flight.receipt(folder, name, flight.HOME, True, package, session, i)
                revision = f"{session}-{i}"
                actions.append(dict(revision=revision, presented_revision=revision,
                                    presented_frame=10*(i+1)-1, actor="editor"))
            file = folder / (name + ".json")
            frame = paths.read(file)
            rendering = frame["rendering"]
            rendering["planet"]["surface"] = surface(enabled)
            gpu = rendering["regional_clusters_gpu"]
            fov = 62 if name == "lens-edited" else 52
            frame["camera"]["fov_y_deg"] = fov
            gpu["camera"] = frame["camera"]
            matrix = [0.]*16
            matrix[0], matrix[15] = .0001, 1.
            matrix[5] = 1 / math.tan(math.radians(fov)/2)
            gpu["sampled_camera"]["view_proj"] = matrix
            scales.append(matrix[5])
            if not enabled:
                frame["planet"]["footway_ids"] = []
                gpu["planet"]["footway_ids"] = []
                terrain = gpu["cluster_status"]["terrain"]
                terrain.update(projected_ways=0, paths=dict(encoded=False, leaves=0, bend_leaves=0))
                rendering["planet"]["clusters"] = gpu["cluster_status"]
                gpu["terrain_paths"].update(selected_leaves=0, selected_bend_leaves=0, selected_triangles=0,
                                            sample=None)
            flight.save(file, frame)
            (folder / (name + ".png")).write_bytes(png(i+10*enabled))
        actions[0]["applied"] = {"fov": 62}
        flight.save(folder / "lens.json", dict(edit=actions[0], undo=actions[1], frames=[30, 40, 50],
                                               vertical_scale=scales[-3:]))
    return on, off


class Footways(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.on, self.off = pair(Path(directory.name))

    def report(self, state):
        result = paths.verify(self.on, self.off)
        self.assertEqual(result["state"], state, str(result["errors"] + result["gaps"]))
        return result

    def rejected(self, file, edit, message):
        original = file.read_bytes()
        try:
            flight.replace(file, edit)
            self.assertIn(message, str(self.report("invalid")["errors"]))
        finally:
            file.write_bytes(original)

    def test_arm_scopes_and_default_packaged_gate(self):
        seen = self.report("observed")
        self.assertIsNone(seen["visible_path_pixels"])
        self.assertEqual(len(seen["pairs"]), 5)
        on = seen["arms"]["paths-enabled"]["frames"]
        self.assertEqual(on[3]["paths"]["sample"]["way"], 42)
        self.assertEqual([x["fov"] for x in on], [52, 52, 52, 62, 52])
        self.assertEqual(on[1]["scans"][0]["backing"]["resolution"], 4096)
        off = seen["arms"]["paths-disabled"]["frames"]
        self.assertTrue(all(x["paths"]["sample"] is None for x in off))
        info = paths.read(self.off / "inputs.json")
        with self.assertRaisesRegex(ValueError, "Mixed terrain ownership"):
            paths.region.report(self.off, True, info, off[0]["package"])

    def test_no_unrequested_or_ambiguous_controls(self):
        inputs = self.off / "inputs.json"
        self.rejected(inputs, lambda f: f["args"].remove("--no-planet-footways"), "explicit paired")
        self.rejected(inputs, lambda f: f["args"].append("--planet-footways"), "explicit paired")
        self.rejected(inputs, lambda f: f["args"].append("--no-planet-clusters"), "explicit paired")
        self.rejected(inputs, lambda f: f["args"].remove("--play-prefetch-materials"), "explicit paired")
        self.rejected(inputs, lambda f: f["args"].append("--rt-shadows"), "Inputs differ")
        self.rejected(inputs, lambda f: f.update(commits={"/different": "1"*40}), "Inputs differ")

    def test_no_stale_activation_or_lens_source_shift(self):
        self.rejected(self.on / "earth_features.json", lambda f: f["rendering"]["activation"]["features"]
                      ["planet-footways"].update(observed_revision="host1-9"), "Stale runtime survey")
        self.rejected(self.on / "lens-restored.json", lambda f: f["planet"].update(footway_ids=[48]),
                      "Lens edit changed")

    def test_inactive_arm_cannot_keep_grid_or_claim_runtime_activation(self):
        self.rejected(self.off / "earth_features.json", lambda f: f["rendering"]["activation"]["features"]
                      ["planet-footways"].update(active=True), "Unconfirmed disabled")
        self.rejected(self.off / "region.json", lambda f: f["rendering"]["planet"].update(surface=surface(True)),
                      "retained path inputs")
        self.rejected(self.off / "region-across.json", lambda f: f["rendering"]["regional_clusters_gpu"]
                      ["terrain_paths"].update(sample={}), "Stale path sample")

    def test_unavailable_and_early_ground_keep_usable_receipts(self):
        def fallback(f):
            s = f["rendering"]["planet"]["surface"]
            s.update(early_ground=True, last_bound_scans=False, survey_enabled=False)
            s["surveyed_paths"]["scans"][0].update(last_bound=False, backing=dict(
                source="unavailable", ready=False, resolution=None))

        flight.replace(self.on / "region.json", fallback)
        report = self.report("incomplete")
        self.assertIn("road", str(report["gaps"]))
        self.assertIn("Ground", str(report["gaps"]))
        self.assertEqual(len(report["pairs"]), 5)

    def test_survey_identity_and_gpu_draw_integrity(self):
        self.rejected(self.on / "region.json", lambda f: f["rendering"]["planet"]["surface"]
                      ["surveyed_paths"].update(ways=[48]), "admitted path sources")
        self.rejected(self.on / "lens-edited.json", lambda f: f["rendering"]["regional_clusters_gpu"]
                      ["terrain_submission"].update(readback_sha256="0"*64), "draw data changed")
        self.rejected(self.on / "region.json", lambda f: f["rendering"]["planet"]["surface"]
                      ["surveyed_paths"]["scans"][0]["backing"].update(source="neutral"), "backing readiness")

    def test_lens_edits_must_own_projection_and_revert(self):
        self.rejected(self.on / "lens.json", lambda f: f["edit"].update(actor="other"), "Unexpected lens")
        self.rejected(self.on / "lens.json", lambda f: f["undo"].update(presented_frame=10), "Stale lens action")
        self.rejected(self.on / "lens-edited.json", lambda f: f["rendering"]["regional_clusters_gpu"]
                      ["sampled_camera"].update(view_proj=[1.]*16), "projection missed")
        (self.on / "lens-restored.png").unlink()
        summary = self.report("incomplete")
        self.assertEqual(len(summary["arms"]["paths-enabled"]["frames"]), 3)
        self.assertEqual(len(summary["arms"]["paths-disabled"]["frames"]), 5)

    def test_out_of_frame_bend_is_a_gap_despite_selected_terrain(self):
        def move(f):
            f["rendering"]["regional_clusters_gpu"]["sampled_camera"]["view_proj"][12] = 3.

        flight.replace(self.on / "region.json", move)
        result = self.report("incomplete")
        self.assertIn("outside frame", str(result["gaps"]))
        self.assertFalse(result["arms"]["paths-enabled"]["frames"][0]["estimated_bend"]["in_frame"])

    def test_no_image_contrast(self):
        shutil.copyfile(self.on / "region.png", self.off / "region.png")
        self.assertIn("identical images", str(self.report("incomplete")["gaps"]))


def spline_captures(root):
    on, _ = pair(root)
    straight, ordinary = root / "straight", root / "ordinary"
    for folder, session in ((straight, "host2"), (ordinary, "host3")):
        shutil.copytree(on, folder)
        for f in folder.glob("*.json"):
            f.write_text(f.read_text().replace("host1-", session+"-"))
    for folder in (on, straight, ordinary):
        curved = folder != straight
        pin = folder / "capture/settings-layer.json"
        pin.parent.mkdir()
        flight.save(pin, dict(schema="eo-scoped-settings/1", at={"world": {"geometry/footways.splines": int(curved)}}))
        info = paths.read(folder / "inputs.json")
        info["layer"] = dict(path="capture/settings-layer.json", sha256=paths.digest(pin.read_bytes()))
        info["args"].extend(["--settings-layer", str(root / (folder.name+".json"))])
        if folder == ordinary:
            info["args"][info["args"].index("--planet-clusters")] = "--no-planet-clusters"
            flight.replace(folder / "earth_features.json", lambda f: f["rendering"]["activation"]["features"]
                           ["planet-clusters"].update(resolved=False, launch_request=False, active=False))
        flight.save(folder / "inputs.json", info)
        for i, name in enumerate(paths.region.REGIONS + paths.LENS):
            source = folder / (name+".json")
            frame = paths.read(source)
            render = frame["rendering"]
            gpu = render["regional_clusters_gpu"]
            grid = render["planet"]["surface"]["surveyed_paths"]
            grid.update(segments=3+curved, splines=dict(requested=curved, active=curved,
                        bound_spans=int(curved), spans=int(curved), chords=2*curved,
                        fallback_reason=None if curved else "straight chords selected"))
            if folder == ordinary:
                planet = frame["planet"]
                flight.receipt(folder, name, planet["eye_llh"], False, planet["package_revision"], "host3", i)
                raw = paths.read(source)["rendering"]
                render["planet"]["clusters"] = raw["planet"]["clusters"]
                direct = raw["regional_clusters_gpu"]
                direct.update(sampled_camera=gpu["sampled_camera"], camera=frame["camera"])
                render["regional_clusters_gpu"] = direct
            else:
                p = gpu["terrain_paths"]
                sample = p["sample"]
                sample["spline"] = None
                if curved:
                    sample.update(to_xz_m=[3., .0625], next_xz_m=[7., 1.],
                                  spline=dict(chord=0, chords=2, scan="road",
                                              control_xz_m=[[0., 0.], [2., 0.], [4., .125], [6., .125]]))
                p.update(selected_spline_leaves=int(curved), spline_sample=sample if curved else None)
            flight.save(source, frame)
            (folder / (name+".png")).write_bytes(png(i+20*curved))
    return on, straight, ordinary


class ScopedSplines(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.on, self.line, self.ordinary = spline_captures(Path(temp.name))

    def report(self, expected):
        report = paths.verify(self.on, self.line, self.ordinary)
        self.assertEqual(report["state"], expected, str(report["errors"] + report["gaps"]))
        return report

    def reject(self, file, edit, message):
        old = file.read_bytes()
        try:
            flight.replace(file, edit)
            self.assertIn(message, str(self.report("invalid")["errors"]))
        finally:
            file.write_bytes(old)

    def test_curved_straight_and_direct_terrain(self):
        result = self.report("observed")
        self.assertEqual(len(result["pairs"]), 5)
        self.assertIsNone(result["visible_path_pixels"])
        active, line, ordinary = (result["arms"][k]["frames"][0] for k in paths.SPLINE_LABELS)
        self.assertEqual(active["paths"]["selected_spline_leaves"], 1)
        self.assertEqual(line["source_segments"], active["source_segments"])
        self.assertEqual(line["paths"]["selected_bend_leaves"], 1)
        self.assertIsNone(line["paths"]["spline_sample"])
        self.assertGreater(ordinary["direct_indices"], 0)
        self.assertNotIn("paths", ordinary)

    def test_tampered_pins_and_control_mismatches(self):
        info = self.line / "inputs.json"
        self.reject(info, lambda f: f["args"].extend(["--settings-layer", "more"]), "ambiguous")
        self.reject(info, lambda f: f["args"].append("--no-rt-gi"), "Inputs differ")
        self.reject(self.ordinary / "inputs.json", lambda f: f["args"].append("--planet-clusters"),
                    "explicit paired")
        layer = self.line / "capture/settings-layer.json"
        self.reject(layer, lambda f: f.update(about="changed"), "Changed startup layer")
        flight.replace(layer, lambda f: f["at"]["world"].update({"geometry/footways.splines": 1}))
        flight.replace(info, lambda f: f["layer"].update(sha256=paths.digest(layer.read_bytes())))
        self.assertIn("world spline endpoint", str(self.report("invalid")["errors"]))

    def test_real_selected_chord_and_material_required(self):
        def mutate(file, message, change):
            self.reject(self.on / file, lambda f: change(f["rendering"]["regional_clusters_gpu"]
                        ["terrain_paths"]["spline_sample"]), message)

        mutate("region.json", "selected terrain", lambda s: s.update(slot=0))
        mutate("region-across.json", "sampled cubic", lambda s: s.update(to_xz_m=[3., .07]))
        mutate("region-return.json", "cubic controls", lambda s: s["spline"].update(chord=2))
        mutate("lens-edited.json", "linear path", lambda s: s["spline"].update(scan="absent"))
        self.reject(self.line / "region.json", lambda f: f["rendering"]["regional_clusters_gpu"]
                    ["terrain_paths"].update(selected_spline_leaves=1), "Stale selected")
        self.reject(self.ordinary / "region.json", lambda f: f["rendering"]["planet"]["surface"]
                    ["surveyed_paths"].update(segments=5), "surveys differ")
        self.reject(self.ordinary / "region.json", lambda f: f["rendering"]["planet"]["surface"]
                    ["surveyed_paths"]["splines"].update(requested=False), "Unmatched spline")

    def test_exact_initial_pose_and_projection_and_no_ordinary_selector(self):
        def stale_eye(f):
            for camera in (f["camera"], f["rendering"]["regional_clusters_gpu"]["camera"]):
                camera["eye_m"][0] += 1.

        self.reject(self.ordinary / "region.json", stale_eye, "Differing initial camera")
        self.reject(self.line / "region-across.json", lambda f: f["rendering"]["regional_clusters_gpu"]
                    ["sampled_camera"].update(view_proj=[2.]*16), "Wrong regional lens")
        self.reject(self.ordinary / "region.json", lambda f: f["rendering"]["regional_clusters_gpu"]
                    .update(terrain_paths={"selected_spline_leaves": 1}), "retained paths")
        for file in self.ordinary.glob("*.json"):
            file.write_text(file.read_text().replace("host3-", "host1-"))
        self.assertIn("Reused spline session", str(self.report("invalid")["errors"]))

    def test_no_selection_or_missing_finish_cannot_demonstrate_curves(self):
        def clear(frame):
            p = frame["rendering"]["regional_clusters_gpu"]["terrain_paths"]
            p["sample"]["spline"] = None
            p.update(selected_spline_leaves=0, spline_sample=None)

        flight.replace(self.on / "region-across.json", clear)
        flight.replace(self.ordinary / "region-return.json", lambda f: f["rendering"]["planet"]["surface"]
                       ["surveyed_paths"]["splines"].update(bound_spans=0, active=False,
                                                            fallback_reason="finish layer unavailable"))
        result = self.report("incomplete")
        self.assertIn("No selected curved span", str(result["gaps"]))
        self.assertIn("finish layer unavailable", str(result["gaps"]))


if __name__ == "__main__":
    unittest.main()

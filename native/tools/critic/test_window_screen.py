"""Run the offline window-screen proof against a temporary three-way capture."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

if __package__:
    from . import window_screen as check
else:
    import window_screen as check


OBJECT = "screen/perforated-metal/95/14-26-2"
COMMIT = "a"*40
CAMERA = [dict(name="pane-"+str(i), geo_eye=dict(lat=38., lon=-122., height_m=1.6,
          heading=0., pitch=0., fov=50.+i)) for i in range(2)]
LAYER = {"schema": "eo-scoped-settings/1", "at": {"object/"+OBJECT: {"window/screen.install": True}}}
OPENING = dict(object=OBJECT, glass=15, unavailable=None, center=[0., 0., -2.], size=[2., 2.],
               normal=[0., 0., 1.])
FLAGS = ("--play-look --supermarket --sync-capture --uv0-maps --physical-materials "
         "--scene-light-capture --devlogs --cluster-view --no-taa --no-motion-blur --no-metalfx "
         "--no-smooth-time --no-model-lods --no-virtual-texturing --quality high --msaa 1").split()


def cluster(serial, row):
    fb = dict(state="measured", submitted_serial=serial, consumed_serial=serial, source_serial=serial,
              submitted_copy_skipped=False, retired_through=0, source_shading_active=True)
    runtime = dict(feedback=fb, overflow=0, hardware_triangles=27, fallback=None, raster_path="hybrid",
                   cutout_visible_samples=22, cutout_samples_by_scene_row=[[row, 5], [65, 17]])
    return dict(submitted_serial=serial, consumed_serial=serial, shared_geometry=True,
                roster=dict(camera=True, sample_stride=2, cluster_capacity=8192, static_clusters=15),
                visible=2, visible_samples=[dict(id=4, object=row, level="pinned", error_px=0.)],
                nanite_pages=dict(applied=True, requested=True, fallback=None, nanite_lod=True, runtime=runtime))


def capture(root, role):
    folder = root / role
    (folder / "capture").mkdir(parents=True)
    info = dict(commits={"root": COMMIT}, args=[])
    def freeze(key, filename, value):
        data = json.dumps(value).encode()
        file = folder / "capture" / (filename + ".json")
        file.write_bytes(data)
        info[key] = dict(path="capture/"+file.name, sha256=check.digest(data))
        info["args"].extend(["--"+filename, str(file)])
    freeze("camera", "shots", CAMERA)
    selected = role != "glass"
    if selected:
        freeze("layer", "settings-layer", LAYER)
    args = info["args"]
    args.extend(FLAGS)
    if role == "ordinary":
        args.extend("--no-"+k for k in check.ORDINARY)
    else:
        args.extend("--"+k for k in check.CLUSTER)
    (folder / "inputs.json").write_text(json.dumps(info))
    pane = dict(OPENING, row=45 if selected else None, selected=selected)
    log = [check.PANE_LOG + json.dumps(pane)]
    if role == "cluster":
        log.append(check.ADMISSION + OBJECT + " row=45 camera_candidate=true")
    for serial, pose in enumerate(CAMERA, 1):
        name = pose["name"]
        value = {"cluster": 4, "ordinary": 5, "glass": 1}[role]
        stats = dict(n=256, **{k:value for k in ("p01", "p10", "p50", "p90", "p99")})
        scene = dict(source="16x16 Rgba16Float", frames_noted=serial, luminance_cd_m2=stats, cd_per_unit=1.)
        (folder / (name+".scene.json")).write_text(json.dumps(scene))
        (folder / (name+".scene.pfm")).write_bytes(b"PF\n16 16\n-1.0\n" + struct.pack("<f", value)*768)
        (folder / (name+".png")).write_bytes(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + struct.pack(">II", 16, 16))
        camera = dict(eye=[0.,0.,0.], forward=[0.,0.,-1.], near=0.5, far=100., fov_y_deg=pose["geo_eye"]["fov"])
        record = dict(mode="shots", input=pose, file=name+".png", name=name, shots_file=args[1],
            command_line=["eo-app", *args, "--out", str(folder)], geo_eye=pose["geo_eye"],
            width=16, height=16, day_of_year=120, time_of_day=12, weather="clear", water_clock_s=20.,
            build=dict(commit=COMMIT, checkout_commit=COMMIT, checkout_changed_tracked_files=0,
                       profile="release", exe_sha256="7"*64), resolved=camera,
            taa=dict(scene_light=scene), settle=dict(settled=True, uploads_pending=0))
        if role != "ordinary":
            record["cluster_geometry"] = cluster(serial, 45)
        (folder / (name+".json")).write_text(json.dumps(record))
        log.append(f"wrote {folder}/{name}.png and {folder}/{name}.json (done)")
    (folder / "result.log").write_text("\n".join(log))
    return folder


class WindowScreen(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folders = [capture(Path(directory.name), role) for role in check.ROLES]

    def change(self, role, edit, name="pane-0.json"):
        path = self.folders[role] / name
        s = json.loads(path.read_bytes())
        edit(s)
        path.write_text(json.dumps(s))

    def test_matches_owner_not_scene_total_or_glass_row_number(self):
        result = check.verify(self.folders)
        self.assertEqual(result["state"], "measured")
        self.assertEqual(len(result["shots"]), 2)
        for shot in result["shots"]:
            self.assertEqual(shot["cluster"]["selection"], "pinned")
            self.assertEqual(shot["cluster"]["pane_samples"], 5)
            self.assertIsNone(shot["glass"]["pane_samples"])
            self.assertAlmostEqual(shot["mean_absolute_difference_cd_m2"]["cluster_vs_glass"], 3.)

    def test_aggregate_unknown_absent_and_measured_zero_do_not_pass(self):
        for owners, expected in [(None, None), ([[13, 22]], None), ([[45, 0], [65, 22]], 0)]:
            self.change(0, lambda s: s["cluster_geometry"]["nanite_pages"]["runtime"].update(
                cutout_samples_by_scene_row=owners))
            result = check.verify(self.folders)
            self.assertEqual(result["state"], "partial")
            self.assertEqual(result["shots"][0]["cluster"]["pane_samples"], expected)

    def test_invalid_counts_and_stale_receipts(self):
        bad = [dict(cutout_samples_by_scene_row=x) for x in
               ([], [[45,22],[45,0]], [[45,23]], [[True,22]], [[45,True]])]
        bad.extend([dict(overflow=1), dict(hardware_triangles=0)])
        run = dict(role="cluster", admitted=True, row=45)
        for fields in bad:
            c = cluster(6, 45)
            c["nanite_pages"]["runtime"].update(fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                check.camera_coverage(c, run, 6)
        for fields in (dict(source_serial=5), dict(retired_through=6), dict(submitted_copy_skipped=True),
                       dict(source_shading_active=False), dict(source_revision="previous")):
            c = cluster(6,45)
            c["nanite_pages"]["runtime"]["feedback"].update(fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                check.camera_coverage(c, run, 6)
        with self.assertRaises(ValueError):
            check.camera_coverage(cluster(5,45), run, 6)

    def test_wrong_ordinary_route(self):
        self.change(1, lambda s: s.update(cluster_geometry=cluster(1,45)))
        with self.assertRaisesRegex(ValueError, "ordinary camera"):
            check.verify(self.folders)

    def test_stale_layer_and_swapped_controls(self):
        with self.assertRaises(ValueError):
            check.verify(self.folders[::-1])
        (self.folders[1]/"capture/settings-layer.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "pin"):
            check.verify(self.folders)

    def test_camera_must_see_measured_pane_front_or_back(self):
        camera = dict(eye=[0.,0.,0.], forward=[0.,0.,-1.], fov_y_deg=50., near=.25, far=100.)
        reverse = dict(OPENING, normal=[0.,0.,-1.])
        self.assertEqual(check.region(reverse, camera, [16,16])["face"], "back")
        for center in ([0., 0., 1.], [15., 0., -3.]):
            with self.assertRaises(ValueError):
                check.region(dict(OPENING, center=center), camera, [16,16])

    def test_wrong_glass_install_and_scene_reassignment(self):
        path = self.folders[2] / "result.log"
        original = path.read_text()
        _, rest = original.split("\n", 1)
        for fields in [dict(selected=True), dict(glass=21), dict(row=45), dict(unavailable="no material")]:
            pane = dict(OPENING, selected=False, row=None)
            pane.update(fields)
            path.write_text(check.PANE_LOG + json.dumps(pane) + "\n" + rest)
            with self.assertRaises(ValueError):
                check.verify(self.folders)

    def test_wrong_frame_and_executable(self):
        self.change(0, lambda s: s["build"].update(exe_sha256="9"*64))
        with self.assertRaisesRegex(ValueError, "mismatched release"):
            check.verify(self.folders)
        self.change(0, lambda s: s.update(name="other"))
        with self.assertRaisesRegex(ValueError, "camera"):
            check.verify(self.folders)

    def test_input_view_must_match_requested_pose(self):
        self.change(2, lambda s: s["input"]["geo_eye"].update(heading=2))
        with self.assertRaisesRegex(ValueError, "camera"):
            check.verify(self.folders)

    def test_plan_pins_and_control_switches(self):
        jobs = {}
        for role, folder in zip(check.ROLES, self.folders):
            args = json.loads((folder/"inputs.json").read_text())["args"]
            jobs["screen-"+role] = dict(args=["proof", "--", *args], cwd=str(folder), commit=COMMIT)
        path = self.folders[0] / "jobs.json"
        path.write_text(json.dumps(jobs))
        self.assertEqual(check.verify(self.folders, check.plan(path))["state"], "measured")
        jobs["screen-glass"]["args"].append("--no-cluster-models")
        path.write_text(json.dumps(jobs))
        with self.assertRaisesRegex(ValueError, "geometry"):
            check.plan(path)

    def test_duplicate_owner_or_rejected_placement(self):
        c = cluster(1, 45)
        c["rejected_samples"] = [dict(id=4, object=45, reason="outside frustum")]
        run = dict(role="cluster", row=45, admitted=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check.camera_coverage(c, run, 1)
        c["visible_samples"][0]["object"] = 33
        with self.assertRaisesRegex(ValueError, "rejected screen"):
            check.camera_coverage(c, run, 1)

    def test_truncated_linear_capture(self):
        path = self.folders[2] / "pane-0.scene.pfm"
        path.write_bytes(path.read_bytes()[:-4])
        with self.assertRaisesRegex(ValueError, "payload"):
            check.verify(self.folders)

    def test_wrong_runtime_layer(self):
        def replace(s):
            args = s["command_line"]
            args[args.index("--settings-layer")+1] = "unrelated.json"
        self.change(0, replace)
        with self.assertRaisesRegex(ValueError, "launch"):
            check.verify(self.folders)

    def test_partial_when_both_glass_images_are_unchanged(self):
        for folder in self.folders[:2]:
            glass = self.folders[2]
            for suffix in ("scene.pfm", "scene.json"):
                (folder / ("pane-0."+suffix)).write_bytes((glass / ("pane-0."+suffix)).read_bytes())
        other = json.loads((self.folders[2]/"pane-0.scene.json").read_text())
        for i in (0, 1):
            self.change(i, lambda s: s["taa"].update(scene_light=other))
        self.assertEqual(check.verify(self.folders)["state"], "partial")

    def test_crosswired_admission(self):
        path = self.folders[0] / "result.log"
        path.write_text(path.read_text().replace("row=45", "row=44"))
        with self.assertRaisesRegex(ValueError, "candidate"):
            check.verify(self.folders)


if __name__ == "__main__":
    unittest.main()

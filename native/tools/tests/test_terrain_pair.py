"""End-to-end offline terrain receipts with two real v9 tile payloads."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from tools.earth_perf import terrain_pair as pair
from tools.earth_perf import software_wall as wall
from tools.earth_perf.light_receipts import digest


def save(path, data):
    path.write_text(json.dumps(data))


def camera(name, z, hour=14, x=6):
    return dict(name=name, eye=[x, 6, z], look_at=[6, 1, 10], fov=53,
                time_of_day=hour, weather="clear")


def shadows():
    window = dict.fromkeys(pair.light.PAGE_COUNTS, 0)
    window.update(plans=1, requested=1, mapped=1, static_redraws=1, posed_redraws=1,
                  depth_samples=dict(stride=1, candidates=2, mapped=2, misses=0, overflow=0))
    return dict(allocated=True, active=True, fallback_reason=None, layout="clipmap", mapped=1,
                requested=1, totals=dict(window, held=0), shot=dict(window, held_before=0, held_after=0))


class TerrainPair(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.on, self.off = root / "on", root / "off"
        self.plan = root / "plan.json"
        self.directory = root / "cache" / "ambient" / ("d"*16)
        self.directory.mkdir(parents=True)
        self.poses = [camera("outside", 1), camera("opening", -3), camera("a", -.25), camera("b", .25),
                      camera("early", 1, 9, 14), camera("late", 1, 17, 14)]
        save(self.plan, self.poses)
        for folder, enabled in ((self.on, True), (self.off, False)):
            (folder / "capture").mkdir(parents=True)
            args = ["--shots", str(self.plan), "--play-look", "--sync-capture", "--scene-light-capture",
                    "--software-rays-only", "--structures", "--tunnels", "--no-rt-shadows", "--no-rt-gi",
                    "--virtual-shadow-maps", "--sun-clipmap", *pair.SWITCHES[enabled]]
            path = "capture/shots.json"
            (folder / path).write_bytes(self.plan.read_bytes())
            save(folder / "inputs.json", dict(commits={"release": "1"*40}, args=args,
                                             camera=dict(path=path, sha256=digest(self.plan.read_bytes()))))
            (folder / "result.log").write_text(
                "ambient: 1 level(s) (4 m); volume 256 x 256 x 56 (14.7 MB)\n"
                f"ambient: setup 1 ms; keys {'d'*16} (plane {'c'*16}); cache {self.directory.parent}\n"
                if enabled else "ambient disabled\n")
            args[1] = str(folder / path)
            for i, spec in enumerate(self.poses):
                name = spec["name"]
                value = 2. if enabled else 3.
                stats = dict.fromkeys(("p01", "p10", "p50", "p90", "p99"), value)
                scene = dict(png=name+".png", source="2x2 RGB", switch="--scene-light-capture",
                             cd_per_unit=1., frames_noted=3+2*i, luminance_cd_m2=dict(stats, n=4))
                terrain = (dict(active=True, fallback_reason=None, terrain_cuts=1, plane_blocks_ready=1,
                                plane_blocks=1, tiles=64, capacity=64, tiles_from_cache=64, tiles_baked=0,
                                elevation_cell_m=8., published_levels=[True, False], ground_bounce_available=True)
                           if enabled else dict(active=False, fallback_reason="ambient_volume_disabled"))
                shot = dict(name=name, file=name+".png", input=spec, terrain_visibility=terrain,
                            command_line=["eo-app", *args, "--out", str(folder)],
                            build=dict(commit="1"*40, checkout_commit="1"*40, profile="release",
                                       checkout_changed_tracked_files=0, exe_sha256="e"*64),
                            taa=dict(scene_light=scene, frames=2, feedback=dict(virtual_shadow_maps=shadows())),
                            resolved=dict(eye=spec["eye"], look_at=spec["look_at"], fov_y_deg=spec["fov"]),
                            daylight=dict(sun_altitude_deg=22, sun_azimuth_deg=spec["time_of_day"]*15),
                            width=2, height=2, time_of_day=spec["time_of_day"], weather=spec["weather"],
                            blocked_view=None, eye_inside_building=None)
                save(folder / (name+".json"), shot)
                save(folder / (name+".scene.json"), scene)
                (folder / (name+".scene.pfm")).write_bytes(b"PF\n2 2\n-1.0\n"+struct.pack("<12f", *([value]*12)))
                (folder / (name+".png")).write_bytes(
                    b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"+struct.pack(">II", 2, 2)+b"\0\0\0\0IEND\xaeB\x60\x82")
        self.tile(-1, 64)
        self.tile(0, 2)

    def tile(self, z, link, version=9):
        data = bytearray(8*32*32*56)
        offset = ((48*32+(31 if z == -1 else 0))*32+1)*8
        struct.pack_into("<4e", data, offset, link/127, 0., 0., 0.)
        body = wall.HEADER.pack(b"EOAV", version, 0, z, 32, 56, len(data))+data
        (self.directory / f"0_{z}.eoav").write_bytes(body+bytes.fromhex(digest(body)))

    def check(self, state):
        report = pair.verify(self.on, self.off, self.plan)
        self.assertEqual(report["state"], state, (report.get("error"), report["gaps"]))
        return report

    def change(self, file, key, value):
        row = pair.read(file)
        target = row
        for part in key[:-1]:
            target = target[part]
        target[key[-1]] = value
        save(file, row)

    def test_seam_across_negative_tile_and_upper_layer(self):
        report = self.check("observed")
        self.assertEqual([s["blocked"] for s in report["cache"]["seam"]], [True, False])
        self.assertEqual(report["cache"]["poses"]["seam_a"]["cleared_above"], 2)
        self.assertEqual(report["poses"][0]["enabled"]["state"], "active")
        self.assertEqual(report["poses"][0]["disabled"]["state"], "disabled")
        self.assertAlmostEqual(report["poses"][0]["difference_cd_m2"]["mean_signed"], -1.)
        self.assertEqual(report["direct_terrain_shadow"], "unobserved")
        self.assertEqual(report["terrain_receiver_pixels"], "unobserved")

    def test_incomplete_and_absent_have_no_positive_cache_claim(self):
        self.change(self.on/"a.json", ["terrain_visibility", "tiles"], 10)
        report = self.check("incomplete")
        self.assertIsNone(report["cache"])
        self.assertEqual(report["poses"][2]["enabled"]["state"], "partial")
        self.change(self.on/"a.json", ["terrain_visibility"], dict(active=False, fallback_reason="flat_ground"))
        report = self.check("incomplete")
        self.assertEqual(report["poses"][2]["enabled"]["state"], "absent")
        self.assertTrue(any("flat_ground" in gap for gap in report["gaps"]))
        self.change(self.off/"b.json", ["terrain_visibility", "active"], True)
        self.check("invalid")

    def test_v9_rejects_old_asymmetric_and_missing_tiles(self):
        self.tile(-1, 64, version=8)
        self.assertIn("v9", self.check("invalid")["error"])
        self.tile(-1, 0)
        self.assertIn("Asymmetric", self.check("invalid")["error"])
        self.tile(0, 0)
        self.assertTrue(any("blocked low" in gap for gap in self.check("incomplete")["gaps"]))
        (self.directory/"0_0.eoav").unlink()
        self.assertTrue(any("0_0.eoav" in gap for gap in self.check("incomplete")["gaps"]))

    def test_rejects_wrong_binary_stale_frame_moved_view_or_extra_settings(self):
        source = self.off/"early.json"
        original = source.read_bytes()
        for key, value in ((["build", "exe_sha256"], "a"*64), (["resolved", "eye"], [9, 8, 7]),
                           (["time_of_day"], 17), (["command_line", 4], "--extra"),
                           (["taa", "frames"], 30)):
            with self.subTest(key=key):
                self.change(source, key, value)
                self.check("invalid")
                source.write_bytes(original)
        (self.off/"settings.json").write_text("{}")
        self.check("invalid")

    def test_missing_frame_or_occluded_slope_is_incomplete(self):
        self.change(self.on/"late.json", ["blocked_view"], "a wall 1.2 m ahead")
        self.assertTrue(any("obstructed" in gap for gap in self.check("incomplete")["gaps"]))
        (self.off/"early.scene.pfm").unlink()
        self.assertTrue(any("early.scene.pfm" in gap for gap in self.check("incomplete")["gaps"]))

    def test_rejects_tampered_linear_light_and_duplicated_camera(self):
        path = self.off/"opening.scene.pfm"
        path.write_bytes(path.read_bytes()[:-12]+bytes(12))
        self.assertIn("PFM", self.check("invalid")["error"])
        self.poses[2]["eye"] = self.poses[3]["eye"]
        save(self.plan, self.poses)
        self.check("invalid")

    def test_control_must_use_same_shadow_route_and_declared_contrast(self):
        path = self.off/"inputs.json"
        args = pair.read(path)["args"]
        self.change(path, ["args", args.index("--no-ground-bounce")], "--ground-bounce")
        self.assertIn("ground-bounce", self.check("invalid")["error"])
        self.change(path, ["args"], args + ["--virtual-shadow-maps"])
        self.assertIn("ambiguous", self.check("invalid")["error"])

    def test_unmeasured_sun_or_unregistered_holes_are_gaps(self):
        for pose in self.poses:
            self.change(self.on/(pose["name"]+".json"), ["terrain_visibility", "terrain_cuts"], 0)
        shadow = dict(allocated=False, active=False, fallback_reason="unsupported", shot=None)
        self.change(self.off/"b.json", ["taa", "feedback", "virtual_shadow_maps"], shadow)
        gaps = self.check("incomplete")["gaps"]
        self.assertTrue(any("registered terrain cut" in gap for gap in gaps))
        self.assertTrue(any("clipmap depth" in gap for gap in gaps))

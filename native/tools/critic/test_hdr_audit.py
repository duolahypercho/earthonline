"""Small synthetic controls for the paired HDR capture audit."""
import copy
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from hdr_audit import CARDS, POINTS, Image, float_still, inspect, sweep_motion


class HdrAudit(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dirs = [Path(tmp.name) / mode for mode in ("sdr", "hdr")]

    def test_float_still_distinguishes_bright_color_from_super_white_luminance(self):
        path = self.dirs[1].with_suffix(".pfm")
        header = b"PF\n2 1\n-1.0\n"
        path.write_bytes(header + struct.pack("<6f", 4, 0, 0, 2, 2, 2))
        sample = float_still(path, (2, 1))
        self.assertEqual(sample["peak_channel"], 4)
        self.assertEqual(sample["peak_luminance"], 2)
        self.assertEqual(sample["fraction_above_white"], 0.5)
        for invalid in (b"", b"x" * 25, struct.pack("<6f", 0, 0, 0, 0, float("nan"), 0),
                        struct.pack("<6f", 0, 0, 0, 0, 5, 0)):
            path.write_bytes(header + invalid)
            with self.assertRaises(ValueError):
                float_still(path, (2, 1))

    def test_still_rejects_clipped_sunlight_and_mismatched_views(self):
        card = json.loads((CARDS / "hdr.shots.json").read_text())[0]
        for hdr, root in enumerate(self.dirs):
            root.mkdir()
            Image.new("L", (1, 1), 255).save(root / (card["name"] + ".png"))
            record = dict(name=card["name"], mode="shots", width=1, height=1, input=card, notes=[],
                          build={"exe_sha256": "a" * 64}, switches={"play_look": True},
                          settle=dict(settled=True, uploads_pending=0), taa=dict(converged=True, rms_8bit=0),
                          command_line=["--play-look", "--hdr" if hdr else "--no-hdr"])
            path = root / (card["name"] + ".json")
            path.write_text(json.dumps(record))
        pfm = path.with_suffix(".pfm")
        for value in (1, 2):
            pfm.write_bytes(b"PF\n1 1\n-1.0\n" + struct.pack("<fff", value, value, value))
            if value == 1:
                with self.assertRaisesRegex(ValueError, "clipped"):
                    inspect(card, self.dirs, "shots")
            else:
                self.assertEqual(inspect(card, self.dirs, "shots")["peak_luminance"], 2)
        record["input"]["time_of_day"] += 1
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "mismatched input"):
            inspect(card, self.dirs, "shots")

    def render_pair(self, card):
        # One dark vertical bar steps aside, exposing white. On arrival
        # the HDR frame retains the entire bar for exactly one extra frame.
        fps = card["fps"]
        count = round(card["seconds"] * fps) + 1
        stop = round(card["keys"][-1]["t"] * fps)
        for hdr, root in enumerate(self.dirs):
            (root / card["name"]).mkdir(parents=True)
            start, end = (card["keys"][i]["eye"] for i in (0, -1))
            frames = []
            for i in range(count):
                y = 0.5 if i < stop else (1 + hdr)
                samples = dict(uv=POINTS, meter=dict(init=1, gain=1), layers={"display": {
                    "format": "Rgba16Float" if hdr else "Rgba8UnormSrgb", "patches": [{"y": y}] * len(POINTS)}})
                inside = card["name"] == "stockton-exit" and i < stop
                state = dict(history_valid=True, history_frames=i + 1,
                             drawn_exposure=1 if i < stop else 2, bore_depth_m=1 if inside else None)
                path = f"{card['name']}/{i:04}.png"
                image = Image.new("L", (8, 8), 255)
                image.paste(0, (2, 0, 3, 8) if i < stop + hdr else (3, 0, 4, 8))
                image.save(root / path)
                eye = [a + (b - a) * min(i / stop, 1) for a, b in zip(start, end)]
                frames.append(dict(frame=i, sim_frame=i * (60 // fps), t_s=i / fps, file=path,
                                   eye=eye, yaw_rad=0, pitch_rad=0, lighting_state=state,
                                   light_samples=samples, streaming_settled=True, uploads_pending=0))
            record = dict(name=card["name"], mode="clip", width=8, height=8, time_of_day=card["time_of_day"],
                          frames=frames, switches={"play_look": True}, build={"exe_sha256": "a" * 64},
                          day_of_year=card["day_of_year"], weather=card["weather"], world_time_s=0,
                          command_line=["--play-look", "--hdr" if hdr else "--no-hdr", "--out", str(root)],
                          sequence=dict(keys=card["keys"], written_frames=count, written_fps=fps,
                                        sim_fps=60, fov_deg=card["fov"]))
            (root / (card["name"] + ".json")).write_text(json.dumps(record))

    def test_held_pose_detects_a_one_frame_ghost_on_both_sides_of_a_moving_edge(self):
        card = json.loads((CARDS / "hdr.clips.json").read_text())[1]
        self.render_pair(card)
        report = inspect(card, self.dirs, "clip")
        for edge in ("reveal_residual", "cover_residual"):
            self.assertEqual(report["sdr"]["held_preview"][edge][0], 0)
            self.assertEqual(report["hdr"]["held_preview"][edge], {0: 1, 1: 0, 8: 0})
        self.assertGreater(report["hdr"]["held_preview"]["max_spatial_rms_8bit"], 0)
        self.assertEqual(report["hdr"]["held_preview"]["max_flicker_8bit"], 0)
        self.assertEqual(report["hdr"]["peak_patch_luminance"], 2)

    def test_pan_compensates_camera_rotation_before_measuring_shimmer(self):
        # A fixed vertical edge at azimuth zero moves left as yaw increases.
        root = self.dirs[0]
        root.mkdir()
        frames = []
        for i, yaw in enumerate((-0.04, 0, 0.04)):
            path = root / f"{i}.png"
            edge = round(64 - 32 * math.tan(yaw) / math.tan(math.radians(15)))
            image = Image.new("L", (128, 64))
            image.paste(255, (edge, 0, 128, 64))
            image.save(path)
            frames.append(dict(file=path.name, yaw_rad=yaw, pitch_rad=0))
        tracked = sweep_motion(root, frames, (128, 64), 30)
        fixed = sweep_motion(root, [dict(f, yaw_rad=0) for f in frames], (128, 64), 30)
        self.assertLess(tracked["peak_shimmer_rms_8bit"], fixed["peak_shimmer_rms_8bit"])

    def test_tunnel_history_requires_a_real_exit_and_matched_frames(self):
        card = json.loads((CARDS / "hdr.clips.json").read_text())[0]
        self.render_pair(card)
        report = inspect(card, self.dirs, "clip")
        self.assertEqual(report["hdr"]["max_step_ev"], 1)
        self.assertEqual(report["hdr"]["worst_step_frame"], report["hdr_first_exterior_frame"])
        path = self.dirs[1] / (card["name"] + ".json")
        original = json.loads(path.read_text())
        for bad, message in (({"t_s": 0}, "gap"), ({"pitch_rad": 1}, "different views"),
                             ({"lighting_state": dict(bore_depth_m=None)}, "did not exit")):
            data = copy.deepcopy(original)
            data["frames"][0 if "lighting_state" in bad else 1].update(bad)
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, message):
                inspect(card, self.dirs, "clip")


if __name__ == "__main__":
    unittest.main()

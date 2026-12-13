"""Synthetic controls for camera projection and held-pose matching."""

import math
import unittest
from shadow_motion import held_reference, project_corner


def frame(energy, mask):
    normal = {"mean": [0.5, 0.5, 1.0, 0.0]}
    return {
        "eye": [1083.52, 28.944, -1332.88], "yaw_rad": 0, "pitch_rad": 0,
        "light_sources": {"shadow_refresh_mask": mask},
        "light_samples": {"layers": {
            "normal": {"patches": [normal]},
            "raster": {"patches": [{"y": energy}]},
        }}
    }


class ShadowMotion(unittest.TestCase):
    def test_projection_uses_screen_coordinate_at_distant_origin(self):
        f = frame(1, 1)
        x, y, _ = f["eye"]
        # Orthographic map centered 20 m to the left, half-width 100 m.
        vp = [[0.01, 0, 0, 0], [0, 0.01, 0, 0], [0, 0, 0, 0],
              [-(x - 20) / 100, -y / 100, 0, 1]]
        f["light_sources"]["shadow_cascade_vps"] = [None, vp, None]
        for u in (-1, 0, 1):
            expected = abs(20 + u * 55 * 16 / 9) / 100
            self.assertAlmostEqual(project_corner(f, 90, u, 0), expected)
        f["yaw_rad"] = math.pi / 2
        self.assertAlmostEqual(project_corner(f, 90, 0, 0), 0.75)

    def test_reference_requires_same_pose_and_receiver(self):
        frames = [frame(2, 1), frame(0.1, 5), frame(1, 3)]
        self.assertEqual(held_reference(frames, 0, [0]), (2, [1.0]))
        with self.assertRaises(ValueError):
            held_reference(frames[:2], 0, [0])
        frames[2]["yaw_rad"] = 0.1
        with self.assertRaises(ValueError):
            held_reference(frames, 0, [0])
        frames[2]["yaw_rad"] = 0
        frames[2]["light_samples"]["layers"]["normal"]["patches"][0]["mean"][0] = 0.75
        with self.assertRaises(ValueError):
            held_reference(frames, 0, [0])


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
"""Offline controls for the aligned expression cut. No people or assets needed."""
from copy import deepcopy
import unittest

from studio_key import face_boundary


def sample(start=7, offset=11, n=64):
    frames, shots = [], []
    fade = min(12, max(1, n//3))
    for i in range(n+1):
        tick = start+i
        shot = dict(tick=tick, take=dict(cycle_start=start, cycle_ticks=n))
        shots.append(shot)
        clock = dict(start_tick=offset, sample_tick=offset+60+tick)
        motion = dict(performance=clock)
        source = "live"
        if i > n-fade:
            u = 1-(n-i)/fade
            motion["face_tail"] = dict(earlier_tick=clock["sample_tick"]-n,
                                       weight=u**3*(10+u*(6*u-15)))
            source = "aligned live"
        left, right = (0.81, 0.35) if i == n-3 else (0.19, 0.24)
        morphs = dict(AK_09_EyeBlinkLeft=left, AK_10_EyeBlinkRight=right)
        controls = dict(input=source, active_morphs=morphs,
                        eye_target=[0., 1.51, 3., max(left, right)],
                        physiology=[0., 0.215, 0., 0.])
        upload = dict(morph_sha256="a"*64, blink_lr=[left, right])
        frames.append(dict(tick=tick, motion=motion, facial_controls=controls,
                           replayed_palette=False, draws=[dict(pose_upload=upload)]))
    return frames, shots, n


class FaceCheck(unittest.TestCase):
    def test_live_lids_can_cross(self):
        for n in (6, 39, 64, 119):
            self.assertTrue(face_boundary(*sample(n=n))["pass"])

    def test_wrong_timing_or_missing_pose(self):
        original = sample()
        for action in (
            lambda f, s: s[0]["take"].pop("cycle_start"),
            lambda f, s: s[2]["take"].update(cycle_ticks=63),
            lambda f, s: f[1].update(replayed_palette=True),
            lambda f, s: f[8]["motion"]["performance"].update(sample_tick=0),
            lambda f, s: f[53]["motion"]["face_tail"].update(weight=.9),
            lambda f, s: f[54]["motion"]["face_tail"].update(earlier_tick=0),
            lambda f, s: f[-1]["facial_controls"].update(input="live"),
            lambda f, s: f[-1]["draws"].clear(),
            lambda f, s: f[32]["facial_controls"].update(eye_target=[0., 1., float("nan"), .24]),
            lambda f, s: f.pop(),
        ):
            frames, shots, n = deepcopy(original)
            action(frames, shots)
            self.assertFalse(face_boundary(frames, shots, n)["complete"])

    def test_mismatched_controls_fail_the_cut(self):
        for action in (
            lambda f: f[-1]["draws"][0]["pose_upload"].update(morph_sha256="b"*64),
            lambda f: f[-1]["facial_controls"]["active_morphs"].update(nose=.01),
            lambda f: f[-1]["facial_controls"].update(physiology=[0., 0.204, 0., 0.]),
            lambda f: f[-1]["facial_controls"].update(eye_target=[.2, 1.51, 3., .24]),
            lambda f: f[-4]["facial_controls"].update(eye_target=[0., 1.51, 3., .35]),
            lambda f: f[2]["draws"][0]["pose_upload"].update(blink_lr=[0., .24]),
        ):
            frames, shots, n = sample()
            action(frames)
            report = face_boundary(frames, shots, n)
            self.assertFalse(report["pass"])
            self.assertTrue(report["issues"])


if __name__ == "__main__":
    unittest.main()

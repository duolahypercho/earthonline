"""stutter.py over made-up frames: walking apart from a job's aftermath."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stutter  # noqa: E402


def line(i, t, x, wall, **steps):
    phases = dict(encode=1.0, frame_inputs_and_streaming=1.0, offscreen_gpu_wait=28.0)
    phases.update(steps)
    v = dict(frame=i, eye=[x, 2.0, 0.0], wall_ms=wall, gpu=dict(union_ms=29.0),
             phase_detail=dict(phases=[dict(phase=k, wall_ms=v, active_ms=v / 2) for k, v in phases.items()]))
    return f"+ {t:8.3f}s [PERF:DRAWS] metal_frame {json.dumps(v)}\n"


class Stutter(unittest.TestCase):
    def test_walking_is_apart_from_jobs(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            t, text = 10.0, ""
            for i in range(200):
                wall, more = 33.0, {}
                if i == 150:  # a tile arrives while walking
                    wall, more = 75.0, dict(frame_inputs_and_streaming=43.0)
                t += wall / 1000
                text += line(i, t, i * 0.05, wall, **more)
            # a job holds the loop for 20 s, then the first frames are long
            t += 20.0
            text += line(200, t, 10.0, 20000.0) + line(201, t + 0.6, 10.0, 600.0, offscreen_gpu_wait=595.0)
            log.write_text(text + "+ 99.000s [PERF:CPU] n=1\n+ 99.000s [PERF:DRAWS] metal_frame {cut\n")
            frames = stutter.classify(stutter.read(log))
            self.assertEqual(len(frames), 202)
            self.assertEqual((frames[150]["ctx"], frames[150]["cause"]), ("moving", "frame_inputs_and_streaming"))
            self.assertEqual((frames[201]["ctx"], frames[201]["cause"]), ("job", "offscreen_gpu_wait"))
            self.assertEqual((frames[10]["ctx"], frames[10]["cause"]), ("moving", None))
            text = stutter.report(frames)
            self.assertIn("moving: 199 frames", text)
            self.assertNotIn("No frame with the eye moving", text)

    def test_says_when_nobody_moved(self):
        self.assertIn("No frame with the eye moving", stutter.report([]))


if __name__ == "__main__":
    unittest.main()

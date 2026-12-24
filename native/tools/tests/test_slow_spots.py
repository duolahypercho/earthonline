"""slow_spots.py over made-up records: merging, order, the line back, shares."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import slow_spots  # noqa: E402


def record(x, over, yaw=(0.0, 0.0, -20.0), **more):
    eye = [x, 4.0, -360.0]
    return dict(over_ms=over, limit_ms=10.0, cpu_ms=5.0, gpu_ms=10.0 + over, eye=eye,
                target=[e + d for e, d in zip(eye, yaw)], fov_deg=60.0, hour=14.5, weather="clear",
                commit="0123456789ab", changed={}, coords="city_plan", loading=False,
                gpu={"passes_ms": {"city": 8.0, "water_and_glass": 2.0}}, **more)


TABLE = """## Features
| feature | sun pages | per | fixed ms | ns per unit | median ms | worst ms | worst frame | limit ms | frames | worst error | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| city materials | any | pixel | 1 | 1 | 1 | 9 | a | 3.00 | 8 | 10 % | usable |
| glass and water | any | pixel | 1 | 1 | 1 | 9 | a | 1.00 | 8 | 60 % | NOT usable |

## Leave one frame out
"""


class SlowSpots(unittest.TestCase):
    def test_places_order_line_and_shares(self):
        with tempfile.TemporaryDirectory() as d:
            log, table = Path(d) / "play.log", Path(d) / "tables.md"
            found = [record(100.0, 3.0), record(-120.0, 9.0), record(-100.0, 12.0),
                     record(-100.0, 5.0, yaw=(0.0, 0.0, 20.0))]
            log.write_text("+ 1.000s [PERF:CPU] n=1\n"
                           + "".join(f"+ 2.000s [PERF:SLOW] {json.dumps(r)}\n" for r in found)
                           + "+ 3.000s [PERF:SLOW] {\"cut\n")
            table.write_text(TABLE)
            got = slow_spots.records([log])
            self.assertEqual(len(got), 4)
            places = slow_spots.places(got)
            self.assertEqual([(p[0]["over_ms"], p[1]) for p in places], [(12.0, 2), (5.0, 1), (3.0, 1)])
            line = slow_spots.replay_line(places[0][0])
            self.assertIn("--eye=-100,4,-360 --target=-100,4,-380 --fov 60 --hour 14.5 --weather clear", line)
            share = slow_spots.limits(table)
            self.assertEqual(share, {"city materials": 3.0})
            text = slow_spots.report(got, share, 1)
            self.assertIn("city materials 8.0 ms (share 3.0)", text)
            self.assertNotIn("glass and water 2.0 ms (share", text)

    def test_nothing_recorded(self):
        self.assertIn("--slow-spots", slow_spots.report([], {}, 5))


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
"""Prove the motion gates reject corrupted samples without changing a recording."""
import argparse
from pathlib import Path
from unittest.mock import patch

import studio_group_check as checks


def verify(folder):
    spec = checks.load(folder / "session.json")
    data = checks.load(folder / "ensemble.json")
    route = spec["studio_group"]["routes"][0]
    key = route["id"]
    frames = data["frames"]
    checks.require(route.get("loop_ticks") == [63, 63] and len(frames) == 151,
                   "use the short --take cycle rehearsal")

    def person(t):
        return frames[t]["people"][0]

    def expect_failure(container, index, value, test, label):
        prior = container[index]
        try:
            container[index] = value
            result = checks.measure(folder)[key]
            checks.require(not result["motion_pass"] and test(result), f"missed {label}")
        finally:
            container[index] = prior
        print("Rejected", label)

    def held_point():
        for t in range(1, len(frames)):
            a, b = (person(i)["soles"]["lod1"]["touching"] for i in (t-1, t))
            for side, points in enumerate(b):
                old = dict(a[side])
                for vertex, point in points:
                    if vertex in old:
                        return point
        raise ValueError("no persistent LOD1 support")

    # All mutations live in memory. Run the real combined gate after each.
    with patch.object(checks, "load", lambda p: spec if p.name == "session.json" else data):
        checks.require_motion(checks.measure(folder))
        point = held_point()
        expect_failure(point, 0, point[0]+.004, lambda r: not r["contact_pass"], "4 mm slide")
        expect_failure(person(30)["local_xyzw"], 54, [0., 0., 1., 0.],
                       lambda r: not r["angles"]["pass"], "toe snap")
        expect_failure(route["loop_ticks"], 1, 64,
                       lambda r: not r["cycles"]["replay"]["pass"], "one-tick loop mismatch")
        ankle = person(35)["xyz"][53]
        expect_failure(ankle, 0, ankle[0]+.543, lambda r: not r["contact_pass"],
                       "ankle jump with unchanged support IDs")
        knuckle = person(114)["xyz"][19]
        expect_failure(knuckle, 1, knuckle[1]+.15, lambda r: not r["limits"]["pass"],
                       "wrist deviation")
        checks.require_motion(checks.measure(folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cycle", type=Path)
    verify(parser.parse_args().cycle)

"""Measure light transfer in the 44 Montgomery court at the centre pavement patch.

Run with the two output directories from sf-court.shots.json and
EO_LIGHT_SAMPLES=tools/critic/cards/sf-light-points.json. The covered floor
is an outdoor positive control. Open shade and a sealed enclosure are
separate controls, evaluated with the daylight and chamber tests.
"""

import argparse
import math
from pathlib import Path

from daylight_samples import LAYERS, pair, read, require


def compare(base, candidate):
    a, b = (read(folder / "market-court.json") for folder in (base, candidate))
    pair(a, b, "enclosed-light")
    require(a["agents"]["sim_time_s"] == b["agents"]["sim_time_s"], "different simulation times")
    for expected, shot in enumerate((a, b)):
        f = shot["optics"]["shader_features"]
        require(f["enclosed_light"] is bool(expected), "effective enclosure switch did not change")
        require(not f["dynamic_lighting"] and not f["radiance_cache"], "experimental indirect light active")
        require(shot["lighting_state"]["history_valid"], "invalid history")
        require(shot["settle"]["stale_left"] == 0, "stale model uploads")
    require(a["light_samples"]["meter"]["gain"] == b["light_samples"]["meter"]["gain"],
            "camera gain changed between controls")
    off, on = (shot["light_samples"]["layers"] for shot in (a, b))
    center = 13
    for k in ("normal", "ray_depth", "specular_factor"):
        require(off[k]["patches"][center]["mean"] == on[k]["patches"][center]["mean"],
                f"receiver changed at {k}")
    print("Centre pavement   baseline Y   candidate Y    delta EV")
    for k in (*LAYERS, "environment"):
        x, y = (side[k]["patches"][center]["y"] for side in (off, on))
        require(min(x, y) > 0 and math.isfinite(x + y), f"invalid {k} light")
        print(f"{k:17} {x:10.7f}   {y:11.7f}   {math.log2(y/x):+.5f}")
        if k == "scene":
            require(y < x, "no reduction of excess street fill in the covered court")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("base", type=Path)
    args.add_argument("candidate", type=Path)
    opts = args.parse_args()
    compare(opts.base, opts.candidate)

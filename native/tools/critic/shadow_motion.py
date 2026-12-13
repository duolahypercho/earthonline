"""Validate the 60 Hz shadow-turn clip and compare near/far filter changes.

From native/ run twice with tools/critic/cards/sf-shadow-motion.clips.json
and EO_LIGHT_SAMPLES=tools/critic/cards/sf-shadow-points.json. Use
--clip, --play-look, --sync-capture, --light-samples and --kit-threads 1.
Change only --no-stable-shadows to --stable-shadows. Use --no-soft-shadows
on both sides to measure refresh separately from filter changes.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from daylight_samples import pair, require

POINTS = json.loads((Path(__file__).parent / "cards/sf-shadow-points.json").read_text())


def project_corner(frame, fov, x=1., y=1.):
    # Column-major world-to-light matrix. For this turn the top right
    # frustum corner reaches the edge of the previous middle sun map.
    yaw, pitch = frame["yaw_rad"], frame["pitch_rad"]
    sy, cy = math.sin(yaw), math.cos(yaw)
    sp, cp = math.sin(pitch), math.cos(pitch)
    forward, right, up = (sy * cp, sp, -cy * cp), (cy, 0, sy), (-sy * sp, cp, cy * sp)
    h = math.tan(math.radians(fov / 2))
    point = [origin + 55 * (f + h * (u * y + x * 16 / 9 * r))
             for origin, f, r, u in zip(frame["eye"], forward, right, up)] + [1]
    columns = frame["light_sources"]["shadow_cascade_vps"][1]
    return max(abs(sum(p * c[i] for p, c in zip(point, columns))) for i in (0, 1))


def held_reference(frames, i, pixels):
    # Each turn holds the new pose for several frames. A later redraw of
    # the same middle cascade is a closer control than an unrelated clip.
    f = frames[i]
    for j in range(i + 1, len(frames)):
        ref = frames[j]
        if any(f[k] != ref[k] for k in ("eye", "yaw_rad", "pitch_rad")):
            break
        if ref["light_sources"]["shadow_refresh_mask"] & 2:
            def values(frame, channel):
                return [frame["light_samples"]["layers"][channel]["patches"][p] for p in pixels]
            for a, b in zip(values(f, "normal"), values(ref, "normal")):
                require(math.dist(a["mean"][:3], b["mean"][:3]) < 0.05,
                        f"changing surface on frames {i} and {j}")
            diffs = []
            for a, b in zip(values(f, "raster"), values(ref, "raster")):
                require(min(a["y"], b["y"]) > 0, "cannot evaluate unlit receiver")
                diffs.append(math.log2(a["y"] / b["y"]))
            return j, diffs
    raise ValueError(f"no redraw at the same pose after frame {i}")


def compare(before, after):
    pair(before, after, "stable-shadows")
    for k in ["name", "world_time_s", "sky_state_input"]:
        require(before[k] == after[k], f"different {k}")
    for k in ["sim_time_s", "focus", "steps", "instances", "people", "vehicles"]:
        require(before["agents"][k] == after["agents"][k], f"different agents {k}")
    for k in ["keys", "sim_fps", "written_fps", "written_frames", "fov_deg"]:
        require(before["sequence"][k] == after["sequence"][k], f"different {k}")
    flags = []
    for j, data in enumerate((before, after)):
        f = data["optics"]["shader_features"].copy()
        require(f.pop("stable_shadows") is bool(j), "inactive comparison")
        require(not f["dynamic_lighting"] and not f["radiance_cache"], "experimental light transport")
        require(len(data["frames"]) == data["sequence"]["written_frames"] > 1, "missing frames")
        require(data["switches"]["play_look"], "wrong camera preset")
        require((data["width"], data["height"]) == (1920, 1080), "resolution changed")
        require(data["agents"]["sync_capture"], "simulation not synchronized")
        flags.append(f)
    require(flags[0] == flags[1], "other shaders differ")
    facade = before["name"] == "stockton-facade-turn"
    turn = facade or before["name"] == "stockton-shadow-turn"
    # The second turn uses the surveyed wall behind the left-hand probe.
    ndc = (2 * 50 / 1920 - 1, 1 - 2 * 200 / 1080) if facade else (1, 1)
    if turn:
        require(before["sequence"]["written_fps"] == 60, "missing turn frames")
    masks, gains, probes = [Counter(), Counter()], [[], []], [[], []]
    missed, uncovered, unready = [], [], []
    first_repair = []
    for i, (a, b) in enumerate(zip(before["frames"], after["frames"])):
        for k in ["eye", "yaw_rad", "pitch_rad", "t_s", "sim_frame", "frame"]:
            require(a[k] == b[k], f"frame {i} mismatch in {k}")
        for k in ["key_direction", "key_rgb", "soft_shadows", "shadows_requested"]:
            require(a["light_sources"][k] == b["light_sources"][k], f"different {k}")
        require(a["light_samples"]["uv"] == b["light_samples"]["uv"], "different probes")
        uv = a["light_samples"]["uv"]
        require(len(uv) == len(POINTS) and all(math.dist(u, p) < 1e-6 for u, p in zip(uv, POINTS)),
                "wrong shadow probe card")
        require(a["light_sources"]["shadows_requested"], "sun shadows disabled")
        require(a["light_sources"]["shadow_strength"] == b["light_sources"]["shadow_strength"] > 0,
                "different or inactive sun shadows")
        for j, f in enumerate((a, b)):
            state, samples = f["lighting_state"], f["light_samples"]
            if (not f["streaming_settled"] or f["uploads_pending"] or not state["history_valid"]
                    or samples["meter"]["init"] <= 0.5):
                unready.append((j, i))
            mask = f["light_sources"]["shadow_refresh_mask"]
            require(mask & 1 and 0 < mask <= 7, f"missing near map at frame {i}")
            require(samples["layers"]["raster"]["side"] == 31, "wrong footprint")
            masks[j][mask] += 1
            gains[j].append(math.log2(state["drawn_exposure"] * samples["meter"]["gain"]))
            probes[j].append([p["y"] for p in samples["layers"]["raster"]["patches"]])
        if turn:
            x, y = (project_corner(f, before["sequence"]["fov_deg"], *ndc) for f in (a, b))
            if x > 1:
                missed.append((i, round(x, 5), round(y, 5)))
                if i and abs(a["yaw_rad"] - before["frames"][i - 1]["yaw_rad"]) > 0.1:
                    require(b["light_sources"]["shadow_refresh_mask"] & 2, "stale middle slice not refreshed")
                    first_repair.append(i)
            if y > 1:
                uncovered.append((i, y))
    print(before["name"], "refresh masks", masks, "outside old map", missed, "outside candidate", uncovered)
    for j, seq in enumerate(gains):
        print("on" if j else "off", "peak absolute exposure step in stops",
              max(abs(a - b) for a, b in zip(seq, seq[1:])))
    for i in ((10, 11, 12) if facade else (0, 1)):
        print("probe", i, "peak absolute raster difference",
              max(abs(a[i] - b[i]) for a, b in zip(*probes)))
    require(not unready, f"unready frames {unready}")
    if not turn:
        require(before["sequence"]["written_fps"] == 10, "wrong pan cadence")
    require(not uncovered, "turn still loses corner coverage")
    if turn:
        require(missed and first_repair, "control did not exercise stale middle slice at the turn")
        print("projected corner coverage restored at", first_repair, "for depth 55 m")
        # These probes straddle a surveyed edge and are a diagnostic only.
        # The 55 m geometric control cannot establish rendered surface depth.
        if facade:
            for i in first_repair:
                for side, frames in (("before", before["frames"]), ("after", after["frames"])):
                    j, stops = held_reference(frames, i, (10, 11, 12))
                    print(side, "turn", i, "next same-pose redraw", j, "raster delta in stops", stops)
    else:
        require(math.dist(before["frames"][0]["eye"], before["frames"][-1]["eye"]) > 4,
                "pan did not cross the intended splits")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    args = p.parse_args()
    for name in ("stockton-cascade-pan", "stockton-shadow-turn", "stockton-facade-turn"):
        compare(*(json.loads((folder / (name + ".json")).read_text()) for folder in (args.before, args.after)))

"""Read native --light-samples shots and compare a single switch at fixed poses.

From native/ set EO_LIGHT_SAMPLES=tools/critic/cards/sf-light-points.json.
Use --shots tools/critic/cards/sf-daylight.shots.json --play-look --light-samples
--width 1920 --height 1080. Pass two fresh output folders to this program.
Use --motion with the two JSON sidecars from a pair of --clip runs.
For --threshold use EO_LIGHT_SAMPLES=tools/critic/cards/sf-threshold-points.json.
Compare --no-tunnel-mouth-lighting and --tunnel-mouth-lighting with
--threshold --feature tunnel-mouth-lighting. Keep all camera settings fixed.
"""

import argparse
import json
import math
from pathlib import Path

POINTS = json.loads((Path(__file__).parent / "cards/sf-light-points.json").read_text())
LAYERS = ("raster", "composite", "scene", "resolved", "display")
# The Geary center samples hit traffic in the saved views.
VIEWS = {
    "01-kerouac-alley": [(8, "brick_sun"), (9, "brick_shade")],
    "02-stockton-approach": [(4, "road_sun"), (5, "road_shade"), (6, "face_sun"), (7, "face_shade")],
    "03-stockton-interior": [(0, "road_sun"), (1, "road_shade"), (2, "bore"), (3, "deeper_bore")],
}
# The linear picture handed to the camera. A switch that acts after it (grain,
# tone) leaves every one of these layers unchanged.
SCENE_LAYERS = ("composite", "scene", "resolved")
# Linear terms before composition. Part of them is replaced there (a traced
# reflection replaces the environment term), so they are reported, not decisive.
UPSTREAM_LAYERS = ("raster", "environment", "ray_radiance")
# Not from a photograph: both are limits on run-to-run noise, read off the B37
# and B38 same-build captures (56 grain and tone pairs). A street tile drawn
# without its decals moves a road patch 0.142 stop and the camera 0.0135 stop.
# Without that fault the patches agree within 0.0092 stop and the camera within
# 0.0028 stop, except three pairs: something drawn over a patch (0.0236 stop)
# and the resolved layer alone at one high-contrast patch (0.0108 and 0.0156
# stop). The tolerance fails those three: a re-run decides, not a wider limit.
SCENE_TOL_ST = 0.01
GAIN_TOL_ST = 0.005
# A patch darker than this share of the layer's brightest patch counts as that share.
Y_FLOOR_SHARE = 2.0 ** -12
PACK_KEYS = ("kit_packs", "street_packs")


def require(test, detail):
    if not test:
        raise ValueError(detail)


def read(path, expected=POINTS):
    data = json.loads(path.read_text())
    samples = data["light_samples"]
    require(data["switches"]["play_look"] and data["settle"]["settled"], f"unsettled or wrong look in {path}")
    require((data["width"], data["height"]) == (1920, 1080), f"resolution mismatch in {path}")
    require(data["settle"]["uploads_pending"] == 0, f"uploads pending in {path}")
    require(samples["meter"]["init"] > 0.5, f"camera has no history in {path}")
    uv = samples["uv"]
    require(len(uv) == len(expected) and all(
        len(a) == 2 and max(abs(x - y) for x, y in zip(a, b)) < 1e-6
        for a, b in zip(uv, expected)
    ), f"different UV samples in {path}")
    for name in LAYERS:
        layer = samples["layers"][name]
        require(layer["size"] == [1920, 1080] and layer["side"] == 31, f"unexpected {name} footprint in {path}")
    return data


def build_notes(a, b):
    """Raise unless one binary drew both shots from the same data tables. The
    picture follows the binary (its shaders are embedded unless it was built
    with eo-render's disk-shaders feature, which the sidecar does not record)
    and the tables it read, hashed one by one. The rest of the build record
    describes the checkout at run time: other work in a shared checkout moves
    the count of changed tracked files during a round. Such differences come
    back as notes."""
    left, right = (shot.get("build") for shot in (a, b))
    if left == right:
        return []
    require(isinstance(left, dict) and isinstance(right, dict), "mismatched build")
    require(left.get("exe_sha256") and left.get("exe_sha256") == right.get("exe_sha256"), "mismatched build exe_sha256")
    for key in ("profile", "tables"):
        require(left.get(key) == right.get(key), f"mismatched build {key}")
    return [f"build {key} {left.get(key)!r} against {right.get(key)!r}"
            for key in sorted(set(left) | set(right)) if left.get(key) != right.get(key)]


def pair(a, b, feature, packs=True):
    """Raise unless the two shots differ by the one switch. packs=False leaves
    the resident pack lists to the caller (see verdict). Returns notes:
    differences that are reported and cannot change the picture."""
    notes = build_notes(a, b)
    for key in ("input", "resolved", "weather", "time_of_day", "day_of_year"):
        require(a.get(key) == b.get(key), f"mismatched {key}")
    # "Settled" includes packs deferred under arena pressure. Matching
    # counts alone can hide a different storefront, railing or paint layer.
    if "frames" not in a:
        for key in PACK_KEYS + ("kit_workers",):
            left, right = (shot.get("settle", {}).get(key) for shot in (a, b))
            require(left == right or (not packs and key in PACK_KEYS), f"mismatched {key}")
        # (--capture-lock) A shot that asked for the lock and did not get it is not evidence.
        for shot in (a, b):
            lock = shot.get("settle", {}).get("lock")
            require(lock is None or lock.get("locked") is True, "capture lock did not hold")
        if any(shot.get("agents", {}).get("sync_capture") for shot in (a, b)):
            for key in ("sync_capture", "sim_time_s", "instances", "vehicles", "people", "pose_digest"):
                require(a["agents"].get(key) == b["agents"].get(key), f"mismatched {key}")
    # Preserve argument order. Strip only the output path and the one requested toggle.
    def normalized(shot, flag):
        args = shot["command_line"].copy()
        require(args.count(flag) == 1, f"expected {flag}")
        args.remove(flag)
        if "--out" in args:
            i = args.index("--out")
            del args[i:i + 2]
        return args

    off, on = "--no-" + feature, "--" + feature
    left, right = normalized(a, off), normalized(b, on)
    require(left == right and on not in left and off not in right, "more than one switch changed")
    if "frames" in a:
        return notes
    if feature == "tunnel-portal-exposure":
        require(not a["lighting_state"]["portal_exposure"] and b["lighting_state"]["portal_exposure"],
                "requested camera option was inactive")
    if feature == "tunnel-mouth-lighting":
        require(a["lighting_state"]["mouth_light"] is False and b["lighting_state"]["mouth_light"] is True,
                "mouth blend was not active only on the candidate")
    if feature == "physical-portal-sky":
        require(not a["lighting_state"]["physical_portal_sky"] and b["lighting_state"]["physical_portal_sky"],
                "physical portal daylight was not enabled on the candidate")
    return notes


def camera_gain(shot):
    gain = shot["sky"]["drawn_exposure"] * shot["light_samples"]["meter"]["gain"]
    require(math.isfinite(gain) and gain > 0, "invalid exposure")
    return gain


def scene_difference(a, b, layers=SCENE_LAYERS):
    """The largest |stops| between the two shots over every patch of the layers:
    (stops, layer, patch index). Layers missing on either side are skipped."""
    worst = (0.0, None, None)
    for name in layers:
        sides = [shot["light_samples"]["layers"].get(name) for shot in (a, b)]
        if not all(isinstance(side, dict) and side.get("patches") for side in sides):
            continue
        left, right = ([patch["y"] for patch in side["patches"]] for side in sides)
        require(len(left) == len(right), f"different patch counts in {name}")
        require(all(math.isfinite(y) and y >= 0 for y in left + right), f"invalid Y in {name}")
        floor = Y_FLOOR_SHARE * max(left + right)
        if floor <= 0:
            continue
        for i, (x, y) in enumerate(zip(left, right)):
            stops = abs(math.log2(max(x, floor) / max(y, floor)))
            if stops > worst[0]:
                worst = (stops, name, i)
    return worst


def pack_difference(a, b):
    """Per pack list, the entries only one side holds."""
    out = {}
    for key in PACK_KEYS:
        left, right = ({tuple(p) for p in shot.get("settle", {}).get(key) or []} for shot in (a, b))
        if left != right:
            out[key] = {"only_base": sorted(left - right), "only_candidate": sorted(right - left)}
    return out


def verdict(a, b, feature, post_only=False, scene_tol_st=SCENE_TOL_ST, gain_tol_st=GAIN_TOL_ST):
    """"matched": same build, pose, clocks, agents and resident packs, one switch apart.
    "scene-equal": the pack lists differ, the switch acts after the scene (the
    caller says so with post_only), and every patch of every scene layer and the
    camera gain agree within the tolerances. It covers the patches only, and it
    is never reported as matched. Anything else raises ValueError. A post-only
    pair must pass the scene check with equal packs too: something other than a
    pack can differ (a walker, a car)."""
    notes = pair(a, b, feature, packs=False)
    packs = pack_difference(a, b)
    stops, layer, point = scene_difference(a, b)
    upstream = scene_difference(a, b, UPSTREAM_LAYERS)
    gain_st = math.log2(camera_gain(b) / camera_gain(a))
    patches = len(a["light_samples"]["uv"])
    out = {
        "verdict": "matched",
        "scope": f"{patches} patches",
        "worst_st": stops, "worst_layer": layer, "worst_point": point,
        "upstream_worst_st": upstream[0], "upstream_worst_layer": upstream[1], "upstream_worst_point": upstream[2],
        "gain_st": gain_st,
        "scene_tol_st": scene_tol_st, "gain_tol_st": gain_tol_st,
        "packs": packs,
        "notes": notes,
    }
    cause = f"mismatched {next(iter(packs))}" if packs else "equal packs"
    require(post_only or not packs, cause)
    if post_only:
        require(stops <= scene_tol_st,
                f"{cause}; scene differs {stops:.4f} st at patch {point} in {layer} (tolerance {scene_tol_st})")
        require(abs(gain_st) <= gain_tol_st,
                f"{cause}; camera gain differs {gain_st:+.4f} st (tolerance {gain_tol_st})")
    if packs:
        out["verdict"] = "scene-equal"
    return out


def describe(result):
    """One line for a table. The word matched appears only for a matched pair."""
    text = result["verdict"]
    if result["verdict"] == "scene-equal":
        lists = ", ".join(f"{key} -{len(v['only_base'])} +{len(v['only_candidate'])}" for key, v in result["packs"].items())
        text += (f" at {result['scope']} (packs differ: {lists}; worst {result['worst_st']:.4f} st at patch "
                 f"{result['worst_point']} in {result['worst_layer']}, tolerance {result['scene_tol_st']}; "
                 f"before composition {result['upstream_worst_st']:.4f} st in {result['upstream_worst_layer']}; "
                 f"camera {result['gain_st']:+.4f} st)")
    if result["notes"]:
        text += " [note: " + "; ".join(result["notes"]) + "]"
    return text


def measure(shot, points, contrast='sun/shade'):
    samples = shot["light_samples"]
    meter = samples["meter"]
    gain = shot["sky"]["drawn_exposure"] * meter["gain"]
    require(math.isfinite(gain) and gain > 0, "invalid exposure")
    print(f'  camera {gain:.6f}x    held {meter["held"]:.3f} EV    frame {samples["frame"]}')
    rows = []
    for i, label in points:
        values = [samples["layers"][k]["patches"][i]["y"] for k in LAYERS]
        require(all(math.isfinite(x) and x >= 0 for x in values), f"invalid Y at {label}")
        print(f"  {label:15s}", *(f"{x:10.6f}" for x in values))
        rows.append(values)
    stops = [math.log2(x / y) if x > 0 and y > 0 else None for x, y in zip(rows[0], rows[1])]
    print(f"  {contrast} stops ", *(f"{x:10.3f}" if x is not None else "      dark" for x in stops))


def motion(a_path, b_path, feature):
    a, b = [json.loads(p.read_text()) for p in (a_path, b_path)]
    require(a["sequence"]["keys"] == b["sequence"]["keys"], "different camera paths")
    for key in ("fov_deg", "written_fps", "sim_fps"):
        require(a["sequence"][key] == b["sequence"][key], f"different {key}")
    for side in (a, b):
        require(side["switches"]["play_look"], "wrong look")
        require((side["width"], side["height"]) == (1920, 1080), "wrong resolution")
    require(len(a["frames"]) == len(b["frames"]) > 1, "different or empty sequences")
    pair(a, b, feature)
    last = [None, None]
    worst = [0.0, 0.0]
    unsettled, history_cuts = [], []
    print("frame,time_s,depth_m,settled,base_gain,candidate_gain,base_step_ev,candidate_step_ev")
    for i, frames in enumerate(zip(a["frames"], b["frames"])):
        left, right = frames
        for key in ("eye", "sim_frame", "t_s", "yaw_rad", "pitch_rad", "frame"):
            require(left[key] == right[key], f"frame {i} mismatch in {key}")
        settled = all(f["streaming_settled"] and f["uploads_pending"] == 0 for f in frames)
        if not settled:
            unsettled.append(i)
        gains, steps = [], []
        depth = left["lighting_state"]["bore_depth_m"]
        for j, f in enumerate(frames):
            state, meter = f["lighting_state"], f["light_samples"]["meter"]
            require(state["bore_depth_m"] == depth, "different tunnel classification")
            if feature == "tunnel-portal-exposure":
                require(state["portal_exposure"] == bool(j), "portal mode drift")
            if not state["history_valid"] or meter["init"] <= 0.5:
                history_cuts.append((i, j))
            gain = state["drawn_exposure"] * meter["gain"]
            require(math.isfinite(gain) and gain > 0, f"invalid gain at frame {i}")
            step = 0.0 if last[j] is None else math.log2(gain / last[j])
            last[j] = gain
            worst[j] = max(worst[j], abs(step))
            gains.append(gain)
            steps.append(step)
        print(i, left["t_s"], depth, settled, *gains, *steps, sep=",")
    print(f"largest |delta EV| {worst}, unsettled {unsettled}, history cuts {history_cuts}")


def underpass(base, candidate, feature):
    # No stable road sample here. The saved patch coordinates hit live
    # traffic, but the complete camera is an independent exterior control.
    name = "04-geary-underpass.json"
    if not (base / name).exists() and not (candidate / name).exists():
        return
    a, b = read(base / name), read(candidate / name)
    pair(a, b, feature)
    gains = []
    for shot in (a, b):
        state = shot["lighting_state"]
        require(state["bore_depth_m"] is None, "underpass classified as tunnel")
        require(state["history_valid"] and state["history_frames"] > 0, "underpass has no camera history")
        gain = state["drawn_exposure"] * shot["light_samples"]["meter"]["gain"]
        require(math.isfinite(gain) and gain > 0, "invalid underpass exposure")
        gains.append(gain)
    print(f'04-geary-underpass  camera {gains[0]:.6f}x vs {gains[1]:.6f}x  '
          f'change {math.log2(gains[1] / gains[0]):+.5f} EV')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--feature", default="tunnel-portal-exposure")
    parser.add_argument("--post-only", action="store_true",
                        help="the switch acts after the scene layers (grain, tone): a pair whose resident "
                             "packs differ is reported scene-equal when every patch agrees, never matched")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--motion", action="store_true")
    mode.add_argument("--threshold", action="store_true")
    args = parser.parse_args()
    if args.threshold:
        # The two 31-pixel patches on each side stop short of the y=825
        # seam. The right-hand column is in shade on both sides.
        require(args.candidate is not None, "threshold requires a matched pair")
        expected = json.loads((Path(__file__).parent / "cards/sf-threshold-points.json").read_text())
        shots = [read(p / "03-stockton-interior.json", expected) for p in (args.base, args.candidate)]
        pair(*shots, args.feature)
        print(" " * 17, *(f"{k:>10s}" for k in LAYERS))
        for side, shot in zip(("off", "on"), shots):
            print(args.feature, side)
            for i, column in ((0, "sun"), (2, "shade")):
                measure(shot, [(i, column + "_outside"), (i + 1, column + "_bore")], "outside/bore")
        return
    if args.motion:
        require(args.candidate is not None, "motion requires both sidecars")
        motion(args.base, args.candidate, args.feature)
        return
    for view, points in VIEWS.items():
        print(view)
        first = read(args.base / (view + ".json"))
        print(" " * 17, *(f"{k:>10s}" for k in LAYERS))
        measure(first, points)
        if args.candidate:
            second = read(args.candidate / (view + ".json"))
            print(" ", describe(verdict(first, second, args.feature, post_only=args.post_only)))
            measure(second, points)
    if args.candidate and args.feature == "tunnel-portal-exposure":
        underpass(args.base, args.candidate, args.feature)


if __name__ == "__main__":
    main()

"""Measure direct, diffuse and displayed daylight at fixed SF camera poses.

Use sf-shade.shots.json with --play-look --sync-capture --kit-threads 1
--light-samples and EO_LIGHT_SAMPLES=tools/critic/cards/sf-shade-points.json.
Run with and without a single feature in fresh processes. For concrete wall
qualification, repeat the baseline with EO_LOOK_DEBUG=18 and 20 separately.
A successful metadata check never certifies an image.
"""

import argparse
import json
import math
from pathlib import Path

from daylight_samples import pair, read, require

CARDS = Path(__file__).parent / "cards"
POINTS = json.loads((CARDS / "sf-shade-points.json").read_text())
VIEWS = {
    "market-court": (13, 23, 24),
    "01-kerouac-alley": (8, 9, 31),
    "02-stockton-approach": (1, 4, 5, 6, 7),
    "03-stockton-interior": (0, 1, 2, 3),
    "04-geary-underpass": (25, 26, 27, 28, 29, 30),
    "mission-sidewalk": (8, 9, 13),
    "kerouac-night": (8, 9, 31),
}


def patch(data, name, i):
    return data["light_samples"]["layers"][name]["patches"][i]


def stops(x, y):
    return f"{math.log2(y/x):+.4f}" if min(x, y) > 0 else "n/a"


def validate(a, b, feature):
    pair(a, b, feature)
    key = feature.replace("-", "_")
    for view, state in [(a, False), (b, True)]:
        flags = view["optics"]["shader_features"]
        if feature == "tunnel-lamps":
            units = view["lighting_state"]["bore_lamp_units"]
            require(math.isfinite(units) and (units > 0 if state else units == 0), "wrong tunnel lamp power")
        elif feature == "tunnel-portal-sky":
            require(view["lighting_state"]["portal_sky"] is state, "wrong portal sky switch")
        else:
            require(flags.get(key) is state, f"{key} shader state is not {state}")
        require(view.get("look_debug") in (None, "0"), "debug pass in beauty comparison")
        require(view["agents"]["sync_capture"], "asynchronous simulation")
        require(view["lighting_state"]["history_valid"], "no lighting history")
        require(view["lighting_state"]["camera"], "camera not active")
        require(not flags["radiance_cache"] and not flags["dynamic_lighting"], "experimental GI active")
        require("rt_gi: false" in view["switches"]["look"]
                and "path_trace: false" in view["switches"]["look"], "tracing override")
    for key in ["history_frames", "drawn_exposure", "camera", "mouth_light", "portal_exposure"]:
        require(a["lighting_state"][key] == b["lighting_state"][key], "changed " + key)
    for key in ["kit_deferred", "street_deferred"]:
        require(a["settle"][key] == b["settle"][key], "different deferred " + key)
    require(a["optics"]["rt_reflect"] == b["optics"]["rt_reflect"], "changed RT reflection path")
    flags = [view["optics"]["shader_features"].copy() for view in (a, b)]
    if feature in ("tunnel-lamps", "tunnel-portal-sky"):
        other = "portal_sky" if feature == "tunnel-lamps" else "bore_lamp_units"
        for field in (other, "physical_portal_sky", "bore_depth_m", "threshold_prior"):
            require(a["lighting_state"][field] == b["lighting_state"][field], "different " + field)
    else:
        for f in flags:
            del f[feature.replace("-", "_")]
    require(flags[0] == flags[1], "other shader features changed")


def report(name, a, b, feature):
    print(name, feature, "RT", a["optics"]["rt_reflect"], "history", a["lighting_state"]["history_frames"])
    for view in (a, b):
        meter = view["light_samples"]["meter"]
        print("  exposure", view["sky"]["drawn_exposure"], "meter",
              *(f"{k}={meter[k]:.5f}" for k in ["gain", "held", "mean", "k_high", "k_shadow"]))
    print("  xy    raster off/on    scene off/on     resolved off/on     display off/on     scene/display stops")
    for i in VIEWS[name]:
        uv = [round(v * size) for v, size in zip(POINTS[i], (1920, 1080))]
        pairs = [[patch(view, layer, i)["y"] for view in (a, b)]
                 for layer in ["raster", "scene", "resolved", "display"]]
        print(" ", uv, *(f"{p:.6f}/{q:.6f}" for p, q in pairs),
              stops(*pairs[1]), stops(*pairs[-1]))
        for p, q in pairs:
            require(all(math.isfinite(value) and value >= 0 for value in (p, q)), "invalid luminance")
        if feature == "daylight-highlights":
            for p, q in pairs[:2]:
                require(math.isclose(p, q, rel_tol=0.01, abs_tol=1e-5),
                        f"camera pair changed lighting at {uv}")
    validate(a, b, feature)


def check_debug(base, view, mode):
    require(view["look_debug"] == mode, f"expected debug channel {mode}")
    for key in ("input", "resolved", "build", "weather", "time_of_day"):
        require(view[key] == base[key], "debug run changed " + key)
    # Shots without a requested date omit the top-level field. In that
    # case verify the actual lighting, including older fixed-date captures.
    require(("day_of_year" in view) == ("day_of_year" in base), "debug run changed day_of_year")
    if "day_of_year" in base:
        require(1 <= base["day_of_year"] <= 365 and view["day_of_year"] == base["day_of_year"],
                "debug run changed day_of_year")
    sun, probe = base["light_sources"], view["light_sources"]
    if "day_of_year" not in base or "day_of_year" in sun or "day_of_year" in probe:
        require(sun.get("day_of_year") == probe.get("day_of_year"), "different effective day")
        for key, width in (("sun_altitude_deg", 1), ("key_direction", 3), ("key_rgb", 3)):
            v = sun.get(key)
            values = [v] if width == 1 else v
            require(isinstance(values, list) and len(values) == width and
                    all(isinstance(x, (float, int)) and math.isfinite(x) for x in values) and
                    v == probe.get(key), "missing or different active sun " + key)
    for key in ("kit_packs", "kit_workers", "street_packs"):
        require(view["settle"][key] == base["settle"][key], "debug run changed " + key)
    for key in ("sim_time_s", "instances", "vehicles", "people"):
        require(view["agents"][key] == base["agents"][key], "debug run changed " + key)
    def args(x):
        cmd = x["command_line"].copy()
        i = cmd.index("--out")
        del cmd[i:i + 2]
        return cmd
    require(args(view) == args(base), "debug run changed switches")
    require(view["lighting_state"]["history_valid"], "debug history empty")
    require(view["optics"]["shader_features"] == base["optics"]["shader_features"], "wrong shader permutation")
    require(view["agents"]["sync_capture"], "unsynchronized debug simulation")
    for k in ("kit_deferred", "street_deferred"):
        require(view["settle"][k] == base["settle"][k], "debug run changed " + k)


def report_sources(name, base, sources):
    check_debug(base, sources, "22")
    if name == "03-stockton-interior":
        require(sources["light_sources"].get("bore_probe") is True,
                "the bore shader did not instrument this capture")
    lists = sources["light_lists"]
    print("  light lists", lists)
    if sources["optics"]["shader_features"]["source_lighting"]:
        require(lists["inactive_gathered_sources"] == 0, "inactive emitter gathered")
        require(all(x == 0 for x in sources["light_sources"]["rim_rgb"]), "unshadowed rim still active")
    print("  probe   key irradiance   local radiance   material emission input")
    for i in VIEWS[name]:
        values = patch(sources, "raster", i)["mean"][:3]
        require(len(values) == 3 and all(math.isfinite(v) and v >= 0 for v in values),
                f"invalid source readback {i}")
        print(" ", i, *(f"{v:.7g}" for v in values))


def bore_balance(base, split, lamps):
    """Report per-path luminance where the regular surface meets the tunnel."""
    for capture, mode in ((split, "24"), (lamps, "25")):
        check_debug(base, capture, mode)
        require(capture["light_sources"].get("bore_probe") is True, "missing bore probe")
        require(capture["lighting_state"]["mouth_light"] == base["lighting_state"]["mouth_light"],
                "mouth lighting changed")
    print("  patch   outdoor  interior lamps/fog  portal sky  |  clustered  threshold  interreflection (pre-fog)")
    for i in VIEWS["03-stockton-interior"]:
        rgb = patch(split, "raster", i)["mean"][:3]
        local = patch(lamps, "raster", i)["mean"][:3]
        y = patch(base, "raster", i)["y"]
        require(len(rgb) == len(local) == 3 and all(math.isfinite(x) and x >= 0 for x in [*rgb, *local, y]),
                f"invalid bore readback at {i}")
        print(" ", i, *(f"{v:.7g}" for v in rgb), "|", *(f"{v:.7g}" for v in local))
        # RGBA16F writes and temporal subpixel jitter may differ between captures.
        # A mismatch disqualifies this diagnostic, even with equal pose metadata.
        require(abs(sum(rgb) - y) <= 2e-5 + 0.01 * y, f"unexplained bore light at {i}: {sum(rgb)} vs {y}")


def qualify(base, albedo, terms, name="04-geary-underpass"):
    # Never interpret debug display RGB as scene radiance. Only the first
    # raster target contains the requested components, before RT and post.
    check_debug(base, albedo, "18")
    check_debug(base, terms, "20")
    result = []
    # Keep point 4 for appearance diagnostics. Its bright paving has
    # different roughness from the shaded asphalt, even in the same row.
    asphalt = name == "02-stockton-approach"
    indices = (1, 5) if asphalt else VIEWS[name]
    for i in indices:
        color = patch(albedo, "raster", i)["mean"][:3]
        direct, diffuse, env = patch(terms, "raster", i)["mean"][:3]
        rough = patch(base, "environment", i)["mean"][3]
        n = [2 * v - 1 for v in patch(base, "normal", i)["mean"][:3]]
        result.append((color, rough, n, direct, diffuse))
        print(" ", name, i, "albedo", color, "rough", rough, "normal", n,
              "sun", direct, "indirect", diffuse, "environment", env)
    if asphalt:
        for i in indices:
            require(patch(base, "normal", i)["mean"][3] > 0, "missing pavement geometry")
        spec = [patch(base, "specular_factor", i)["mean"][:3] for i in indices]
        require(math.dist(*spec) <= 0.1 * math.hypot(*spec[0]), "mismatched pavement specular response")
    c0, r0, n0, d0, _ = result[0]
    require(d0 > 0, "sun patch lacks direct light")
    for c, r, n, d, indirect in result[1:3]:
        require(math.dist(n, n0) < 0.1 and abs(r - r0) < 0.05, "surface boundary")
        require(math.dist(c, c0) <= 0.1 * math.hypot(*c0), "mismatched diffuse color")
        require(d <= 0.01 * d0 and indirect > 0, "not indirect-only shade")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--feature", required=True)
    p.add_argument("--view", choices=VIEWS, action="append")
    p.add_argument("--albedo", type=Path)
    p.add_argument("--terms", type=Path)
    p.add_argument("--sources", type=Path, nargs=2, metavar=("OFF", "ON"),
                   help="matching EO_LOOK_DEBUG=22 captures, in the same order")
    p.add_argument("--bore-split", type=Path, nargs=4, metavar=("OFF24", "OFF25", "ON24", "ON25"),
                   help="EO_LOOK_DEBUG=24 and 25 for each Stockton tunnel interior capture")
    options = p.parse_args()
    if options.bore_split and options.view and "03-stockton-interior" not in options.view:
        p.error("--bore-split requires the Stockton tunnel interior view")
    errors = []
    for name in options.view or VIEWS:
        filename = name + ".json"
        try:
            a, b = [read(path / filename, POINTS) for path in (options.before, options.after)]
            report(name, a, b, options.feature)
            if name == "03-stockton-interior" and options.bore_split:
                for base, index in ((a, 0), (b, 2)):
                    split, lamps = options.bore_split[index:index + 2]
                    bore_balance(base, read(split / filename, POINTS), read(lamps / filename, POINTS))
            if options.sources:
                for base, path in zip((a, b), options.sources):
                    report_sources(name, base, read(path / filename, POINTS))
            if name in ("04-geary-underpass", "02-stockton-approach"):
                if options.albedo and options.terms:
                    qualify(a, read(options.albedo / filename, POINTS), read(options.terms / filename, POINTS), name)
                    if name == "02-stockton-approach":
                        for label, view in (("before", a), ("after", b)):
                            print("  sun over shade in stops", label, *(
                                (layer, stops(patch(view, layer, 5)["y"], patch(view, layer, 1)["y"]))
                                for layer in ("scene", "resolved", "display")))
                else:
                    errors.append(f"{name} material and component qualification absent")
        except (ValueError, OSError, KeyError, IndexError) as error:
            errors.append(f"{name} rejected: {error}")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()

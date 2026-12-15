#!/usr/bin/env python3
r"""Inspect a fresh SDR/HDR pair from native/. Run for --no-hdr and --hdr in separate directories.

  EO_SHOT_FRAMES=72 ./target/release/eo-app --play-look --sync-capture --kit-threads 1 \
      --width 1920 --height 1080 --shots tools/critic/cards/hdr.shots.json --hdr --out DIR
  EO_LIGHT_SAMPLES=tools/critic/cards/sf-threshold-points.json ./target/release/eo-app \
      --play-look --sync-capture --kit-threads 1 --light-samples --width 1280 --height 720 \
      --clip tools/critic/cards/hdr.clips.json --hdr --out DIR
  python3 tools/critic/hdr_audit.py SDR_DIR HDR_DIR

The Stockton exit from sf-daylight and the faster bay-light pan from sf-cinematic
both hold their final key. Motion diagnostics locate frames for inspection. Water,
traffic, grain and camera adaptation can also change a pixel after the camera stops.
Only the float stills and the GPU display samples measure brightness above SDR white.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from daylight_samples import pair, require
from imaging import Image, luminance
from pose_fit import basis, dir_to_pixel, pixel_to_dir
from PIL import ImageChops, ImageFilter, ImageStat

CARDS = Path(__file__).parent / "cards"
POINTS = json.loads((CARDS / "sf-threshold-points.json").read_text())
PEAK = 4.0  # display::CAPTURE_HEADROOM in units of SDR white


def float_still(path, size):
    """Read linear Rec.709 RGB written by display::Frame, bottom row first."""
    width, height = size
    with path.open("rb") as stream:
        require(stream.readline() == b"PF\n" and stream.readline() == f"{width} {height}\n".encode()
                and stream.readline() == b"-1.0\n", f"wrong PFM header in {path}")
        bright = 0
        peak_y = peak_rgb = 0.0
        for _ in range(height):
            row = stream.read(width * 12)
            require(len(row) == width * 12, f"short PFM row in {path}")
            for r, g, b in struct.iter_unpack("<fff", row):
                if not (0 <= r <= PEAK and 0 <= g <= PEAK and 0 <= b <= PEAK):
                    raise ValueError(f"invalid RGB {r, g, b} in {path}")
                y = luminance(r, g, b)
                peak_rgb = max(peak_rgb, r, g, b)
                peak_y = max(peak_y, y)
                bright += y > 1.0
        require(not stream.read(1), f"trailing bytes in {path}")
    return dict(peak_channel=peak_rgb, peak_luminance=peak_y, fraction_above_white=bright / (width * height))


def png(path, size):
    with Image.open(path) as image:
        require(image.size == size and image.format == "PNG", f"wrong image format or size in {path}")
        image.verify()


def still(card, dirs, records, size):
    for root, data in zip(dirs, records):
        require(data["input"] == card, "stale camera card")
        require(data["settle"]["settled"] and data["settle"]["uploads_pending"] == 0, "unsettled still")
        require(data["taa"]["converged"], "TAA did not converge")
        png(root / (card["name"] + ".png"), size)
    result = float_still(dirs[1] / (card["name"] + ".pfm"), size)
    if card["name"] in ("07-union", "13-waterfront"):
        require(result["peak_luminance"] > 1, "sunlit frame clipped to SDR white")
    result["taa_rms_8bit"] = [r["taa"]["rms_8bit"] for r in records]
    result["notes"] = [r["notes"] for r in records]
    return result


def edge_history(old, held):
    """How much of the previous edge remains after arriving at the last pose?

    Compare with the mean of the final jitter cycle. Count only changes within
    the previous 3x3 neighbourhood's range, weighted by their contrast. A dark
    foreground uncovering a lighter surface contributes to the reveal estimate.
    These are screen-space candidates, without per-pixel object IDs or depth.
    """
    ref = held[-8]
    for n, image in enumerate(held[-7:], 2):
        ref = Image.blend(ref, image, 1 / n)

    def mass(image):
        return ImageStat.Stat(image).sum[0]

    def remaining(previous, final, invert):
        bright_edge = ImageChops.subtract(previous.filter(ImageFilter.MaxFilter(3)), previous)
        change = ImageChops.darker(bright_edge, ImageChops.subtract(final, previous))
        total = mass(change)
        if not total:
            return None
        result = {}
        for i in (0, 1, 8):
            image = ImageChops.invert(held[i]) if invert else held[i]
            residual = ImageChops.subtract(final, image)
            result[i] = mass(ImageChops.darker(change, residual)) / total
        return result

    return dict(reveal_residual=remaining(old, ref, False),
                cover_residual=remaining(ImageChops.invert(old), ImageChops.invert(ref), True))


def sweep_motion(directory, frames, size, fov):
    """Follow distant rays through the waterfront pan in the upper half of the frame.

    A frame's difference from the mean of its two neighbours removes linear
    changes in light. Rotation is compensated. Parallax and real motion remain.
    """
    w, h = size
    views = [basis(math.degrees(f["yaw_rad"]), math.degrees(f["pitch_rad"])) for f in frames]
    # One probe per 16 pixels at 720p, scaled with resolution.
    stride = max(1, round(h / 45))
    rays = [pixel_to_dir(x, y, w, h, fov, views[len(views) // 2])
            for y in range(stride // 2, h // 2, stride) for x in range(stride // 2, w, stride)]

    def sample(pixels, xy):
        if xy is None or not (0 <= xy[0] < w - 1 and 0 <= xy[1] < h - 1):
            return None
        x, y = map(int, xy)
        u, v = xy[0] - x, xy[1] - y
        return ((1 - v) * ((1 - u) * pixels[x, y] + u * pixels[x + 1, y])
                + v * ((1 - u) * pixels[x, y + 1] + u * pixels[x + 1, y + 1]))

    a, b, errors = None, None, []
    for f, view in zip(frames, views):
        with Image.open(directory / f["file"]) as image:
            gray = image.convert("L")
            pixels = gray.load()
            c = [sample(pixels, dir_to_pixel(d, w, h, fov, view)) for d in rays]
        if a is not None:
            residuals = [(y - (x + z) / 2) ** 2 for x, y, z in zip(a, b, c) if None not in (x, y, z)]
            require(residuals, "no overlapping directions in pan")
            errors.append(math.sqrt(statistics.mean(residuals)))
        a, b = b, c
    return dict(mean_shimmer_rms_8bit=statistics.mean(errors), peak_shimmer_rms_8bit=max(errors),
                worst_shimmer_frame=errors.index(max(errors)) + 1)


def held_motion(directory, frames, stop):
    """Measure 8-bit preview luma variation at one pose, separately from camera travel."""
    def gray(f):
        with Image.open(directory / f["file"]) as image:
            return image.convert("L")

    held = [gray(f) for f in frames[stop:]]
    require(len(held) >= 17, "need arrival, one jitter cycle and a separate reference cycle")
    metrics = edge_history(gray(frames[stop - 1]), held)
    # Keep whole-frame brightness changes separate from spatial variation.
    steps, variation = [], []
    for before, after in zip(held, held[1:]):
        step = ImageStat.Stat(after).mean[0] - ImageStat.Stat(before).mean[0]
        rms = ImageStat.Stat(ImageChops.difference(after, before)).rms[0]
        steps.append(abs(step))
        variation.append(math.sqrt(max(0, rms * rms - step * step)))
    metrics.update(max_flicker_8bit=max(steps), max_spatial_rms_8bit=max(variation),
                   worst_spatial_frame=stop + 1 + variation.index(max(variation)),
                   last_cycle_spatial_rms_8bit=statistics.mean(variation[-8:]))
    return metrics


def lighting(frames, hdr, stop):
    """Return log2 camera gain and local linear display measurements for each sample time."""
    ev, levels, cuts = [], [], []
    for i, f in enumerate(frames):
        state = f["lighting_state"]
        samples = f["light_samples"]
        meter = samples["meter"]
        if not state["history_valid"] or not state["history_frames"] or meter["init"] <= 0.5:
            cuts.append(i)
        gain = state["drawn_exposure"] * meter["gain"]
        require(math.isfinite(gain) and gain > 0, f"invalid exposure at frame {i}")
        ev.append(math.log2(gain))
        require(len(samples["uv"]) == len(POINTS) and all(
            math.dist(p, q) < 1e-6 for p, q in zip(POINTS, samples["uv"])), f"wrong sample points at {i}")
        layer = samples["layers"]["display"]
        expected = "Rgba16Float" if hdr else "Rgba8UnormSrgb"
        require(layer["format"] == expected, f"expected {expected} at {i}")
        values = [p["y"] for p in layer["patches"]]
        require(len(values) == len(POINTS) and all(0 <= v <= (PEAK if hdr else 1.0) for v in values),
                f"invalid linear display samples at {i}")
        levels.append(values)
    steps = [abs(y - x) for x, y in zip(ev, ev[1:])]
    # Linear-light changes at the fixed UVs after camera motion stops
    # detect excursions that the PNG's compressed highlights may hide.
    changes = [(abs(b - a), i, p) for i in range(stop + 1, len(levels))
               for p, (a, b) in enumerate(zip(levels[i - 1], levels[i]))]
    jump, frame, patch = max(changes)
    return ev, dict(held_patch_jump=jump, worst_patch_frame=frame, worst_patch_uv=POINTS[patch],
                    history_cuts=cuts, max_step_ev=max(steps), worst_step_frame=1 + steps.index(max(steps)),
                    peak_patch_luminance=max(map(max, levels)),
                    unsettled_frames=[i for i, f in enumerate(frames)
                                      if not f["streaming_settled"] or f["uploads_pending"]])


def same_path(actual, expected):
    # JSON float round-trips can differ by a last bit between Python and Rust.
    return len(actual) == len(expected) and all(
        math.isclose(a["t"], b["t"]) and
        all(math.dist(a[key], b[key]) < 1e-8 for key in ("eye", "look_at"))
        for a, b in zip(actual, expected))


def motion(card, dirs, records, size):
    fps = card["fps"]
    count = round(card["seconds"] * fps) + 1  # clip.rs also draws the endpoint
    stop = round(card["keys"][-1]["t"] * fps)
    result, gains = {}, []
    for j, (label, directory, data) in enumerate(zip(("sdr", "hdr"), dirs, records)):
        frames, seq = data["frames"], data["sequence"]
        require(seq["written_frames"] == len(frames) == count, "incomplete sequence")
        require(seq["sim_fps"] == 60 and seq["written_fps"] == fps and same_path(seq["keys"], card["keys"])
                and seq["fov_deg"] == card["fov"] and data["time_of_day"] == card["time_of_day"]
                and data["world_time_s"] == card["world_time_s"] and data["weather"] == card["weather"]
                and data["day_of_year"] == card["day_of_year"],
                "wrong clip settings")
        for i, f in enumerate(frames):
            require(f["frame"] == i and f["sim_frame"] == i * (60 // fps)
                    and math.isclose(f["t_s"], i / fps), f"gap at frame {i}")
            require(f["file"] == f"{card['name']}/{i:04}.png", f"wrong filename at frame {i}")
            png(directory / f["file"], size)
        for i, key in ((0, card["keys"][0]), (stop, card["keys"][-1])):
            # Rendered eyes have gone through a float32 conversion.
            require(math.dist(frames[i]["eye"], key["eye"]) < 0.001, f"wrong camera at {i}")
        require(all(f[k] == frames[stop][k] for k in ("eye", "yaw_rad", "pitch_rad")
                    for f in frames[stop:]), "camera moved during the hold")
        if card["name"] == "stockton-exit":
            depths = [f["lighting_state"]["bore_depth_m"] for f in frames]
            require(depths[0] is not None and depths[-1] is None, "camera did not exit a tunnel")
            result[label + "_first_exterior_frame"] = depths.index(None)
        gain, metrics = lighting(frames, hdr=bool(j), stop=stop)
        gains.append(gain)
        if fps == 60:
            metrics["pan_preview"] = sweep_motion(directory, frames[:stop + 1], size, card["fov"])
            metrics["held_preview"] = held_motion(directory, frames, stop)
        result[label] = metrics
    for i, (a, b) in enumerate(zip(*(r["frames"] for r in records))):
        require(all(a[k] == b[k] for k in ("eye", "yaw_rad", "pitch_rad"))
                and a["lighting_state"]["bore_depth_m"] == b["lighting_state"]["bore_depth_m"],
                f"different views at frame {i}")
    result["max_gain_difference_ev"] = max(abs(a - b) for a, b in zip(*gains))
    result["written_fps"] = fps
    return result


def inspect(card, dirs, mode):
    records = [json.loads((d / (card["name"] + ".json")).read_text()) for d in dirs]
    notes = pair(*records, "hdr")
    size = (records[0]["width"], records[0]["height"])
    for r in records:
        require(r["build"]["exe_sha256"], "missing binary hash")
        require(r["mode"] == mode and r["name"] == card["name"] and r["switches"]["play_look"],
                "wrong mode, name or look")
        require((r["width"], r["height"]) == size, "mismatched resolution")
    for key in ("camera_colour", "camera_curve", "optics", "sky_state_input"):
        require(records[0].get(key) == records[1].get(key), f"different {key}")
    result = (still if mode == "shots" else motion)(card, dirs, records, size)
    if notes:
        result["build_notes"] = notes
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sdr", type=Path)
    parser.add_argument("hdr", type=Path)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--stills", action="store_true")
    scope.add_argument("--motion", action="store_true")
    args = parser.parse_args()
    results, errors = {}, {}
    for mode, path in (("shots", "hdr.shots.json"), ("clip", "hdr.clips.json")):
        if (args.motion and mode == "shots") or (args.stills and mode == "clip"):
            continue
        for card in json.loads((CARDS / path).read_text()):
            try:
                results[card["name"]] = inspect(card, (args.sdr, args.hdr), mode)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors[card["name"]] = str(exc)
    print(json.dumps(dict(measurements=results, invalid_captures=errors), indent=2, allow_nan=False))
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())

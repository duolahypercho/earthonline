"""Measure the cinematic camera's grain in a same-build --shadow-grain pair.

From native/ capture both sides with tools/critic/cards/sf-shade.shots.json,
EO_LIGHT_SAMPLES=tools/critic/cards/sf-shade-points.json and --play-look
--sync-capture --light-samples --kit-threads 1, in fresh processes. Change
only --shadow-grain. Then pass the two output folders:

    python3 -B tools/critic/shadow_grain.py BASE CANDIDATE --view market-court

Each folder holds <view>.png and <view>.json. The grain is a known pattern
per frame phase (look_photo.wgsl ph_grain, look_cine_camera.wgsl cam_grain_4k),
so the fit against it separates the grain from the surface under it. The
program refuses a pair whose build, pose, frame phase, meter gain or light
before the camera differs. Exit status 0 only when every view passes.

With the switch the grain is the larger of the stock's (at most one 8-bit
code, by day all there is) and the sensor's: the noise a full-frame camera's
own picture carries at the ISO the frame's exposure needs (`sensor`). A night
view is held to that level, a day view to the one code.

Image statistics are a regression signal. A pass never certifies an image:
show the written crops at 100 % to a reviewer.
"""

import argparse
import functools
import json
import math
from pathlib import Path
import struct
import zlib

from daylight_samples import require

CARDS = Path(__file__).parent / "cards"
SIDE = 31
PRE_CAMERA = ("raster", "composite", "resolved")

# The camera's constants. Keep them equal to the engine's.
STOCK = (0.0055, 0.0035)  # cine_post.rs CAM_TONE_GRAIN: night, day (display sigma)
CINEMATIC_GAIN = 2.35  # look_cine_camera.wgsl g_gain under the cinematic shaders
DYE = (0.18, -0.06, -0.18)  # the red/blue pattern's share in R, G, B
LUMA = (0.2126, 0.7152, 0.0722)
DYE_LUMA = sum(w * d for w, d in zip(LUMA, DYE))
CHROMA = 1.0 + sum(d * d for d in DYE) / 3.0
DITHER = 1.0 / 6.0 + 1.0 / 12.0  # triangular +-1 code, then rounding (codes^2)
# The sensor's gain (look_cine_camera.wgsl, the SHADOW_GRAIN block).
LENS = (5.6, 8.0)  # cine_post.rs CAM_F_NUMBER: night, day
ISO_PER_EXPOSURE = 520.0  # ISO per N^2 and unit of exposure at night: 1/48 s, the night meter's EV100 2.52 at 1.608
ISO_RANGE = (100.0, 25600.0)
# A full-frame camera's picture at ISO 12800, 1920 pixels across, flat tiles from
# code 5 to 70: sigma^2 = 0.0490 code + 0.710 codes^2. Here per unit of display value.
REFERENCE_ISO = 12800.0
SENSOR_SHOT = 1.922e-4
SENSOR_READ = 1.092e-5

QUALIFY_R2 = 0.5  # a flat patch: the default grain explains half its variance
REFERENCE_TOL = 0.15  # measured over predicted amplitude
SIGMAS = 4.0  # standard errors of a patch's fit allowed on top (about 30 flat patches a view)
CAP = 1.0  # 8-bit codes
MEAN_TOL = 0.25  # codes, per channel, with the grain taken out
RESIDUAL_TOL = 0.10  # codes
FRAME_MARGIN = 0.35  # codes of two-frame RMS over grain and dither alone
GAIN_TOL = 1e-3
LAYER_TOL = 2e-3
LAYER_SIGMA_TOL = 0.05

M32 = 0xFFFFFFFF


class Image:
    def __init__(self, width, height, channels, rows):
        self.width, self.height, self.channels, self.rows = width, height, channels, rows

    def rgb(self, x, y):
        o = x * self.channels
        return self.rows[y][o:o + 3]


def _unfilter(kind, line, prev, bpp):
    if kind == 0:
        return line
    out = bytearray(line)
    if kind == 1:
        for i in range(bpp, len(out)):
            out[i] = (out[i] + out[i - bpp]) & 255
    elif kind == 2:
        for i, up in enumerate(prev):
            out[i] = (out[i] + up) & 255
    elif kind == 3:
        for i, up in enumerate(prev):
            left = out[i - bpp] if i >= bpp else 0
            out[i] = (out[i] + ((left + up) >> 1)) & 255
    elif kind == 4:
        for i, b in enumerate(prev):
            a, c = (out[i - bpp], prev[i - bpp]) if i >= bpp else (0, 0)
            pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
            out[i] = (out[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
    else:
        raise ValueError(f"unknown PNG filter {kind}")
    return out


def read_png(path):
    """An 8-bit RGB or RGBA PNG as rows of bytes. Standard library only."""
    data = Path(path).read_bytes()
    require(data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG")
    pos, header, packed = 8, None, []
    while pos < len(data):
        size, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + size]
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            packed.append(body)
        elif kind == b"IEND":
            break
        pos += 12 + size
    require(header is not None, f"{path} has no header")
    width, height, depth, colour, _, _, interlace = header
    require(depth == 8 and colour in (2, 6) and interlace == 0, f"{path}: only 8-bit RGB or RGBA, not interlaced")
    bpp = 3 if colour == 2 else 4
    stride = width * bpp
    raw = zlib.decompress(b"".join(packed))
    require(len(raw) == height * (stride + 1), f"{path}: truncated image data")
    rows, prev = [], bytes(stride)
    for y in range(height):
        start = y * (stride + 1)
        prev = _unfilter(raw[start], raw[start + 1:start + 1 + stride], prev, bpp)
        rows.append(prev)
    return Image(width, height, bpp, rows)


def write_png(path, width, height, rows):
    """Rows of RGB bytes as an 8-bit PNG."""
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    require(len(rows) == height and all(len(r) == 3 * width for r in rows), "rows do not match the size")
    raw = b"".join(b"\x00" + bytes(r) for r in rows)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def pcg(v):
    q = (v * 747796405 + 2891336453) & M32
    w = (((q >> ((q >> 28) + 4)) ^ q) * 277803737) & M32
    return (w >> 22) ^ w


class Field:
    """look_photo.wgsl ph_rand for one frame seed and stream: uniform in [-1, 1)."""

    def __init__(self, seed, stream):
        self.base = pcg((seed * 4 + stream) & M32)
        self.rows, self.cells = {}, {}

    def at(self, x, y):
        v = self.cells.get((x, y))
        if v is None:
            row = self.rows.get(y)
            if row is None:
                row = self.rows[y] = pcg((y & M32) ^ self.base)
            v = self.cells[(x, y)] = (pcg((x & M32) ^ row) >> 8) / 8388608.0 - 1.0
        return v

    def octave(self, px, py):
        ix, iy = math.floor(px), math.floor(py)
        fx, fy = px - ix, py - iy
        wx, wy = fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy)
        a = self.at(ix, iy) + (self.at(ix + 1, iy) - self.at(ix, iy)) * wx
        b = self.at(ix, iy + 1) + (self.at(ix + 1, iy + 1) - self.at(ix, iy + 1)) * wx
        return a + (b - a) * wy, ((1.0 - wx) ** 2 + wx * wx) * ((1.0 - wy) ** 2 + wy * wy)


class Grain:
    """The camera's unit-variance grain pattern for one frame seed (cam_grain_4k)."""

    def __init__(self, seed):
        self.fine, self.second = Field(seed, 5), Field(seed, 6)

    def at(self, px, py, frame_height):
        """At fragment position (px, py); a pixel's centre is its index + 0.5."""
        if frame_height <= 1440:
            x, y, f = int(px), int(py), self.fine.at
            return (2.0 * f(x, y) + f(x + 1, y) + f(x, y + 1) + f(x + 1, y + 1)) * math.sqrt(3.0 / 7.0)
        k = 1440.0 / frame_height
        g0, s0 = self.fine.octave(px * k, py * k)
        g1, s1 = self.second.octave(px * k + 0.5, py * k + 0.5)
        return (g0 + g1) / math.sqrt(max((s0 + s1) / 3.0, 1e-4))


@functools.lru_cache(maxsize=128)
def _patterns(seed, x0, y0, frame_height, dye):
    luma, colour = Grain(seed), Grain(seed ^ 137) if dye else None
    cells = [(x + 0.5, y + 0.5) for y in range(y0, y0 + SIDE) for x in range(x0, x0 + SIDE)]
    return ([luma.at(px, py, frame_height) for px, py in cells],
            [colour.at(px + 17.3, py + 9.1, frame_height) for px, py in cells] if dye else None)


def patterns(seed, origin, frame_height, dye=True):
    """The luminance pattern and the red/blue pattern over a patch, row by row."""
    return _patterns(seed, origin[0], origin[1], frame_height, dye)


def smooth(q, a, b):
    t = min(max((q - a) / (b - a), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def stock(sun_altitude_deg):
    """cine_post.rs tone_params: the grain's display sigma by the hour."""
    day = smooth(sun_altitude_deg, -9.0, 2.0)
    return STOCK[0] + (STOCK[1] - STOCK[0]) * day


def speed(sun_altitude_deg, exposure):
    """The sensor's ISO over the reference's, for the exposure in use (the hour's times the meter's)."""
    day = smooth(sun_altitude_deg, -9.0, 2.0)
    lens = LENS[0] + (LENS[1] - LENS[0]) * day
    night = ISO_PER_EXPOSURE * lens * lens * max(exposure, 0.0)
    iso = ISO_RANGE[0] * (max(night, ISO_RANGE[0]) / ISO_RANGE[0]) ** (1.0 - day)
    return min(max(iso, ISO_RANGE[0]), ISO_RANGE[1]) / REFERENCE_ISO


BASE_SPEED = ISO_RANGE[0] / REFERENCE_ISO


def sensor(code, sensor_speed):
    """The sensor's part of the grain in 8-bit codes: the camera's noise at that ISO less the dither's."""
    y = code / 255.0
    variance = (SENSOR_SHOT * y + SENSOR_READ * sensor_speed) * sensor_speed * 65025.0 - DITHER
    return math.sqrt(max(variance, 0.0)) * smooth(y, 0.0, 0.015) * (1.0 - smooth(y, 0.38, 0.74))


def envelope(code, gain, stock_sigma, sensor_speed=BASE_SPEED):
    """The grain's sigma in 8-bit codes at display luminance `code`: (default, limited)."""
    y = code / 255.0
    fade = 1.0 - smooth(y, 0.38, 0.74)
    iso = math.sqrt(min(max(gain, 0.5), 3.0))
    default = 255.0 * stock_sigma * CINEMATIC_GAIN * iso * smooth(y, 0.015, 0.10) * fade
    limited = min(255.0 * stock_sigma * min(iso, 1.0), 1.0) * smooth(y, 0.015, 0.18) * fade
    return default, max(limited, sensor(code, sensor_speed))


def exposure(shot):
    """The exposure in use: the hour's times the meter's."""
    meter = shot["light_samples"]["meter"]
    drawn = shot["lighting_state"].get("drawn_exposure")
    return drawn * meter["gain"] if drawn else 2.0 ** meter["ev"]


def fit(values, pattern):
    """values = intercept + slope * pattern: slope, intercept, R2, residual sigma, slope's standard error."""
    n = len(values)
    mv, mp = sum(values) / n, sum(pattern) / n
    vv = sum((v - mv) ** 2 for v in values) / n
    pp = sum((p - mp) ** 2 for p in pattern) / n
    vp = sum((v - mv) * (p - mp) for v, p in zip(values, pattern)) / n
    slope = vp / pp
    residual = math.sqrt(max(vv - slope * vp, 0.0))
    return slope, mv - slope * mp, (vp * vp / (vv * pp) if vv > 0 else 0.0), residual, residual / math.sqrt(n * pp)


def channels(image, origin):
    x0, y0 = origin
    pixels = [image.rgb(x, y) for y in range(y0, y0 + SIDE) for x in range(x0, x0 + SIDE)]
    return [[p[c] for p in pixels] for c in range(3)]


def luminance(rgb):
    return [sum(w * v for w, v in zip(LUMA, p)) for p in zip(*rgb)]


def measure(image, origin, seed, wrong_seeds=()):
    """The grain's amplitude in one patch, and the patch with the grain taken out."""
    gl, grb = patterns(seed, origin, image.height)
    rgb = channels(image, origin)
    y = luminance(rgb)
    slope, _, r2, residual, error = fit(y, [a + DYE_LUMA * b for a, b in zip(gl, grb)])
    clean = [fit(values, [a + d * b for a, b in zip(gl, grb)])[1] for values, d in zip(rgb, DYE)]
    wrong = max((fit(y, patterns(s, origin, image.height, dye=False)[0])[2] for s in wrong_seeds), default=0.0)
    return {"slope": slope, "r2": r2, "wrong_r2": wrong, "residual": residual, "error": error,
            "clean_rgb": clean, "code": sum(y) / len(y), "luma": y}


def frame_noise(image, gain, stock_sigma, sensor_speed=BASE_SPEED):
    """Two frames' RMS difference from grain, dither and rounding alone: (default, limited)."""
    counts = [0] * 256
    for row in image.rows[::2]:
        for o in range(0, len(row), 2 * image.channels):
            counts[int(LUMA[0] * row[o] + LUMA[1] * row[o + 1] + LUMA[2] * row[o + 2])] += 1
    total = sum(counts)
    power = [0.0, 0.0]
    for code, n in enumerate(counts):
        for i, a in enumerate(envelope(code + 0.5, gain, stock_sigma, sensor_speed)):
            power[i] += n * a * a
    return [math.sqrt(2.0 * (p / total * CHROMA + DITHER)) for p in power]


def _switch_free(shot):
    args = [a for a in shot["command_line"] if a not in ("--shadow-grain", "--no-shadow-grain")]
    if "--out" in args:
        i = args.index("--out")
        del args[i:i + 2]
    return args


def _close(a, b, rel, floor):
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), floor)


def validate(off, on, points):
    """Refuse a pair that differs in anything but the grain."""
    for label, shot in (("base", off), ("candidate", on)):
        samples = shot["light_samples"]
        require(shot["switches"]["play_look"], f"{label}: not the play look")
        require(shot["settle"]["settled"] and shot["settle"]["uploads_pending"] == 0, f"{label}: unsettled")
        require(shot["taa"]["converged"], f"{label}: the temporal resolve did not converge")
        require(samples["meter"]["init"] > 0.5, f"{label}: the camera has no history")
        uv = samples["uv"]
        require(len(uv) == len(points) and all(
            max(abs(p - q) for p, q in zip(a, b)) < 1e-6 for a, b in zip(uv, points)
        ), f"{label}: different sample points")
        for name in PRE_CAMERA + ("display",):
            layer = samples["layers"].get(name)
            require(layer is not None and layer["side"] == SIDE and len(layer["patches"]) == len(points),
                    f"{label}: no {SIDE}-pixel {name} samples")
    for key in ("build", "input", "resolved", "weather", "time_of_day", "day_of_year", "width", "height"):
        require(off.get(key) == on.get(key), f"mismatched {key}")
    for key in ("kit_packs", "street_packs", "kit_workers"):
        require(off["settle"].get(key) == on["settle"].get(key), f"mismatched {key}")
    if any(shot.get("agents", {}).get("sync_capture") for shot in (off, on)):
        for key in ("sync_capture", "sim_time_s", "instances", "vehicles", "people"):
            require(off["agents"].get(key) == on["agents"].get(key), f"mismatched agents {key}")
    require(_switch_free(off) == _switch_free(on), "more than one switch changed")
    active = [shot["optics"]["shader_features"].get("shadow_grain") is True for shot in (off, on)]
    require(active == [False, True], f"the limiter must be live on the candidate only, not {active}")
    phases = [shot["lighting_state"]["frame"] % 64 for shot in (off, on)]
    require(phases[0] == phases[1], f"different frame phase {phases[0]} and {phases[1]}: the grain patterns differ")
    gains = [shot["light_samples"]["meter"]["gain"] for shot in (off, on)]
    require(all(math.isfinite(g) and g > 0 for g in gains) and _close(*gains, GAIN_TOL, 0.0),
            f"different meter gain {gains[0]:.6f} and {gains[1]:.6f}")
    for name in PRE_CAMERA:
        a, b = (shot["light_samples"]["layers"][name]["patches"] for shot in (off, on))
        for i, (p, q) in enumerate(zip(a, b)):
            require(_close(p["y"], q["y"], LAYER_TOL, 1e-7) and _close(p["sigma"], q["sigma"], LAYER_SIGMA_TOL, 1e-6),
                    f"{name} light differs at point {i}: Y {p['y']:.6g} and {q['y']:.6g}, "
                    f"sigma {p['sigma']:.6g} and {q['sigma']:.6g}; not a grain-only pair")
    a, b = (shot["light_samples"]["layers"]["display"]["patches"] for shot in (off, on))
    require(all(p["origin"] == q["origin"] for p, q in zip(a, b)), "different patch origins")


def compare(off_image, off, on_image, on, points):
    """Validate the pair, then measure every patch and the frame. Raises ValueError on an invalid pair."""
    validate(off, on, points)
    for image, shot in ((off_image, off), (on_image, on)):
        require((image.width, image.height) == (shot["width"], shot["height"]), "the PNG is not the described frame")
    seed = off["lighting_state"]["frame"] % 64
    gain = off["light_samples"]["meter"]["gain"]
    sigma = stock(off["light_sources"]["sun_altitude_deg"])
    sensor_speed = speed(off["light_sources"]["sun_altitude_deg"], exposure(on))
    wrong_seeds = [s for s in range(64) if s != seed]
    rows, failures = [], []
    for i, patch in enumerate(off["light_samples"]["layers"]["display"]["patches"]):
        origin = patch["origin"]
        base = measure(off_image, origin, seed, wrong_seeds)
        new = measure(on_image, origin, seed)
        # The candidate's pixels give the cleaner estimate of the tone under the grain.
        expected = [sum(a) / len(a) for a in zip(*(envelope(c, gain, sigma, sensor_speed) for c in new["luma"]))]
        flat = base["r2"] >= QUALIFY_R2 and expected[0] >= 1.0
        row = {"point": i, "pixel": [origin[0] + SIDE // 2, origin[1] + SIDE // 2], "code": new["code"], "flat": flat,
               "default": base["slope"], "default_expected": expected[0], "default_r2": base["r2"],
               "wrong_seed_r2": base["wrong_r2"], "limited": new["slope"], "limited_expected": expected[1],
               "limited_error": new["error"], "residual": [base["residual"], new["residual"]],
               "mean_shift": [b - a for a, b in zip(base["clean_rgb"], new["clean_rgb"])]}
        rows.append(row)
        where = f"point {i} at {row['pixel']}"
        if max(abs(d) for d in row["mean_shift"]) > MEAN_TOL:
            failures.append(f"{where}: the mean moved by {row['mean_shift']} codes (lift, crush or a colour cast)")
        if not flat:
            continue
        require(abs(base["slope"] - expected[0]) <= max(REFERENCE_TOL * expected[0], SIGMAS * base["error"]),
                f"{where}: the default grain is {base['slope']:.3f} codes, not the engine's {expected[0]:.3f}; "
                "this program's constants are stale")
        # One code is the ceiling wherever the sensor's gain adds nothing (all of a day frame).
        if expected[1] <= CAP and new["slope"] > CAP + SIGMAS * new["error"]:
            failures.append(f"{where}: {new['slope']:.3f} codes is above one 8-bit code")
        if abs(new["slope"] - expected[1]) > max(REFERENCE_TOL * expected[1], SIGMAS * new["error"], 0.05):
            failures.append(f"{where}: {new['slope']:.3f} codes, expected {expected[1]:.3f}")
        if new["residual"] > base["residual"] + RESIDUAL_TOL:
            failures.append(f"{where}: the noise under the grain rose from {base['residual']:.3f} to {new['residual']:.3f} codes")
    require(any(r["flat"] for r in rows),
            f"no flat patch carries the default grain at phase {seed}: wrong phase, another grain, or no shade at the points")
    predicted = frame_noise(on_image, gain, sigma, sensor_speed)
    measured = [shot["taa"]["rms_8bit"] for shot in (off, on)]
    if measured[1] > predicted[1] + FRAME_MARGIN:
        failures.append(f"frame: two-frame RMS {measured[1]:.3f} codes, grain and dither alone give {predicted[1]:.3f}")
    # A frame near black at night carries the sensor's noise where the default grain has faded out.
    if measured[1] > measured[0] and predicted[1] <= predicted[0]:
        failures.append(f"frame: two-frame RMS rose from {measured[0]:.3f} to {measured[1]:.3f} codes")
    return {"phase": seed, "gain": gain, "stock": sigma, "iso": sensor_speed * REFERENCE_ISO, "patches": rows,
            "failures": failures, "frame": {"measured": measured, "grain_and_dither": predicted}}


def report(name, result):
    frame = result["frame"]
    print(f"{name}: phase {result['phase']}, meter gain {result['gain']:.4f}, stock {255 * result['stock']:.3f} codes, "
          f"sensor at ISO {result['iso']:.0f}")
    print(f"  two-frame RMS, codes: default {frame['measured'][0]:.3f} (grain and dither alone {frame['grain_and_dither'][0]:.3f}), "
          f"limited {frame['measured'][1]:.3f} ({frame['grain_and_dither'][1]:.3f})")
    print("  point  pixel         code  flat  default  engine     R2  wrong  limited  engine  residual off/on  mean shift RGB")
    for r in result["patches"]:
        print(f"  {r['point']:5d}  ({r['pixel'][0]:4d},{r['pixel'][1]:4d})  {r['code']:5.1f}  {'yes' if r['flat'] else ' no'}"
              f"  {r['default']:7.3f} {r['default_expected']:7.3f} {r['default_r2']:6.3f} {r['wrong_seed_r2']:6.3f}"
              f"  {r['limited']:7.3f} {r['limited_expected']:7.3f}  {r['residual'][0]:7.3f} {r['residual'][1]:7.3f}  "
              + " ".join(f"{d:+.2f}" for d in r["mean_shift"]))
    for failure in result["failures"]:
        print(f"  FAILED {failure}")
    flat = sum(r["flat"] for r in result["patches"])
    print(f"RESULT {name}: {'FAIL' if result['failures'] else 'PASS'} on {flat} flat patches"
          " (a regression signal; a reviewer judges the crops)")


def write_crops(folder, name, off_image, on_image, pixels, width=200, height=120, gap=8):
    """Base beside candidate around each pixel, one image pixel per pixel."""
    folder.mkdir(parents=True, exist_ok=True)
    for cx, cy in pixels:
        x0 = min(max(cx - width // 2, 0), off_image.width - width)
        y0 = min(max(cy - height // 2, 0), off_image.height - height)
        rows = []
        for y in range(y0, y0 + height):
            row = bytearray()
            for n, image in enumerate((off_image, on_image)):
                row += b"\x28\x28\x28" * (gap if n else 0)
                for x in range(x0, x0 + width):
                    row += image.rgb(x, y)
            rows.append(row)
        path = folder / f"{name}-{cx}-{cy}-base-candidate.png"
        write_png(path, 2 * width + gap, height, rows)
        print(f"  crop {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base", type=Path, help="folder captured without --shadow-grain")
    p.add_argument("candidate", type=Path, help="folder captured with --shadow-grain")
    p.add_argument("--view", action="append", help="shot name; default every shot in both folders")
    p.add_argument("--points", type=Path, default=CARDS / "sf-shade-points.json")
    p.add_argument("--crops", type=Path, help="write base and candidate crops at 100 %% into this folder")
    p.add_argument("--at", action="append", default=[], metavar="X,Y", help="crop here; default the four strongest flat patches")
    p.add_argument("--json", type=Path, help="write every number here")
    options = p.parse_args()
    points = json.loads(options.points.read_text())
    views = options.view or sorted(f.stem for f in options.base.glob("*.json") if (options.candidate / f.name).exists())
    if not views:
        raise SystemExit("INVALID: no shot is in both folders")
    results, bad = {}, []
    for name in views:
        try:
            off, on = (json.loads((folder / f"{name}.json").read_text()) for folder in (options.base, options.candidate))
            validate(off, on, points)
            images = [read_png(folder / f"{name}.png") for folder in (options.base, options.candidate)]
            result = compare(images[0], off, images[1], on, points)
        except (ValueError, OSError, KeyError, IndexError, TypeError, zlib.error, struct.error) as error:
            print(f"RESULT {name}: INVALID {type(error).__name__}: {error}")
            bad.append(name)
            continue
        report(name, result)
        results[name] = result
        if result["failures"]:
            bad.append(name)
        if options.crops:
            pixels = [tuple(int(v) for v in at.split(",")) for at in options.at]
            if not pixels:
                flat = sorted((r for r in result["patches"] if r["flat"]), key=lambda r: -r["default"])
                pixels = [tuple(r["pixel"]) for r in flat[:4]]
            write_crops(options.crops, name, images[0], images[1], pixels)
    if options.json:
        options.json.write_text(json.dumps(results, indent=1))
    if bad:
        raise SystemExit(f"not passed: {', '.join(bad)}")


if __name__ == "__main__":
    main()

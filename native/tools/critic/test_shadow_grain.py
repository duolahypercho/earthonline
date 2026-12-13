"""Synthetic controls for the grain fit, the pair checks and the PNG reader."""

import copy
import math
from pathlib import Path
import random
import re
import struct
import tempfile
import unittest
import zlib

import shadow_grain as sg

SIZE = 64  # one 31-pixel patch with a margin
ORIGIN = [17, 17]
PHASE = 8
POINTS = [[0.5, 0.5]]
WRONG = [s for s in range(64) if s != PHASE]
# The engine's calibrated chart (eo-render shadow_grain_test.rs CHIPS): display
# code, meter gain, then the default and the limited sigma in codes by day.
# Last, a two-frame RMS a capture of the limited frame could report.
WALL = (84, 2.39148, 3.2434, 0.8925, 1.5)
FLOOR = (17, 5.65685, 2.3949, 0.2077, 0.8)
# The hour: the sun's altitude and the hour's exposure, as two captures carry them
# (13:00 and 22:00). A night wall at the alley's meter gain: the default sigma is
# 255 x 0.0055 x 2.35 x sqrt(0.5) on its plateau, the limited one the sensor's.
DAY = (50.0, 0.35275)
NIGHT = (-33.35, 1.60830)
ALLEY_GAIN = 0.46035
ALLEY = (40, ALLEY_GAIN, 2.3306, 1.4935, 2.2)
# A full-frame camera's own picture at ISO 12800, 1920 pixels across: sigma^2 = SHOT code + READ.
SHOT, READ = 0.0490, 0.710


def camera_noise(code, iso):
    """That camera's noise in codes at another ISO: the shot part by the gain, the read part by its square."""
    s = iso / 12800.0
    return math.sqrt(SHOT * code * s + READ * s * s)


def frame(code, amplitude, seed=PHASE, lift=0):
    """A flat grey frame with the camera's grain at `amplitude` codes, then the display dither."""
    rng = random.Random(1)
    luma, colour = sg.Grain(seed), sg.Grain(seed ^ 137)
    rows = []
    for y in range(SIZE):
        row = bytearray()
        for x in range(SIZE):
            g, c = luma.at(x + 0.5, y + 0.5, SIZE), colour.at(x + 17.8, y + 9.6, SIZE)
            dither = rng.random() + rng.random() - 1.0
            row += bytes(min(max(round(code + lift + amplitude * (g + d * c) + dither), 0), 255) for d in sg.DYE)
        rows.append(row)
    return sg.Image(SIZE, SIZE, 3, rows)


def shot(live, gain, rms, hour=DAY):
    patch = {"origin": ORIGIN, "y": 0.0131, "sigma": 0.00044}
    layers = {name: {"side": 31, "patches": [dict(patch)]} for name in sg.PRE_CAMERA + ("display",)}
    return {
        "width": SIZE, "height": SIZE, "build": {"commit": "0123abcd"}, "input": {"name": "wall"},
        "resolved": {"eye": [0.0, 1.7, 0.0]}, "weather": "clear", "time_of_day": 14,
        "command_line": ["eo-app", "--play-look", "--shadow-grain" if live else "--no-shadow-grain",
                         "--out", "candidate" if live else "base"],
        "switches": {"play_look": True}, "settle": {"settled": True, "uploads_pending": 0},
        "taa": {"converged": True, "frames": 72, "rms_8bit": rms},
        "lighting_state": {"frame": (1 << 14) + 64 + PHASE, "drawn_exposure": hour[1]},
        "light_sources": {"sun_altitude_deg": hour[0]},
        "optics": {"shader_features": {"shadow_grain": live}},
        "light_samples": {"uv": POINTS, "meter": {"gain": gain, "init": 1.0, "ev": math.log2(hour[1] * gain)}, "layers": layers},
    }


def pair(chip, candidate=None, hour=DAY, **changes):
    code, gain, default, limited, rms = chip
    off, on = shot(False, gain, 3.4, hour), shot(True, gain, rms, hour)
    return frame(code, default), off, frame(code, limited if candidate is None else candidate, **changes), on


def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def filtered(kind, row, prev, bpp):
    """A scanline as a PNG writer stores it under filter `kind`."""
    out = bytearray()
    for i, v in enumerate(row):
        a, c = (row[i - bpp], prev[i - bpp]) if i >= bpp else (0, 0)
        b = prev[i]
        guess = (0, a, b, (a + b) // 2, min((a, b, c), key=lambda q: abs(a + b - c - q)))[kind]
        out.append((v - guess) & 255)
    return bytes(out)


class Png(unittest.TestCase):
    def test_reader_undoes_every_filter_across_split_data(self):
        rng = random.Random(3)
        width, height, bpp = 7, 10, 4
        rows = [bytes(rng.randrange(256) for _ in range(width * bpp)) for _ in range(height)]
        raw, prev = b"", bytes(width * bpp)
        for y, row in enumerate(rows):
            raw += bytes([y % 5]) + filtered(y % 5, row, prev, bpp)
            prev = row
        packed = zlib.compress(raw)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rgba.png"
            path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
                             + chunk(b"IDAT", packed[:9]) + chunk(b"IDAT", packed[9:]) + chunk(b"IEND", b""))
            image = sg.read_png(path)
            self.assertEqual((image.width, image.height, image.channels), (width, height, bpp))
            self.assertEqual([bytes(r) for r in image.rows], rows)
            self.assertEqual(bytes(image.rgb(3, 4)), rows[4][12:15])
            deep = Path(folder) / "deep.png"
            deep.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 16, 2, 0, 0, 0))
                             + chunk(b"IDAT", zlib.compress(bytes(7))) + chunk(b"IEND", b""))
            with self.assertRaises(ValueError):
                sg.read_png(deep)

    def test_written_frame_reads_back(self):
        image = frame(60, 2.4)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frame.png"
            sg.write_png(path, SIZE, SIZE, image.rows)
            back = sg.read_png(path)
        self.assertEqual([bytes(r) for r in back.rows], [bytes(r) for r in image.rows])


class Pattern(unittest.TestCase):
    def test_values_of_the_pattern_found_in_a_default_capture(self):
        # This pattern at phase 8 explains 90 % of the shade noise in an archived default
        # capture (Market Court floor: 2.463 codes, R2 .9045, other seeds under .0125).
        grain, colour = sg.Grain(8), sg.Grain(8 ^ 137)
        for (x, y), value in (((980, 880), -0.5013486863213142), ((965, 865), 0.6452835460960159),
                              ((401, 524), 1.2877881373809068)):
            self.assertAlmostEqual(grain.at(x + 0.5, y + 0.5, 1080), value, places=12)
        self.assertAlmostEqual(colour.at(980.5 + 17.3, 880.5 + 9.1, 1080), -0.2717420421531656, places=12)

    def test_unit_energy_and_separate_seeds_at_1080p_and_4k(self):
        for height in (1080, 2160):
            energy = cross = count = 0
            for seed in range(8):
                a, _ = sg.patterns(seed, [386, 509], height, dye=False)
                b, _ = sg.patterns(seed + 1, [386, 509], height, dye=False)
                energy += sum(v * v for v in a)
                cross += sum(v * w for v, w in zip(a, b))
                count += len(a)
            self.assertAlmostEqual(energy / count, 1.0, delta=0.1, msg=f"{height}p")
            self.assertLess(abs(cross / energy), 0.05, f"{height}p")


class Fit(unittest.TestCase):
    def test_recovers_a_known_amplitude_and_rejects_other_seeds(self):
        for amplitude in (2.4, 0.9, 0.21):
            m = sg.measure(frame(60, amplitude), ORIGIN, PHASE, WRONG)
            self.assertAlmostEqual(m["slope"], amplitude, delta=max(0.05 * amplitude, 0.06), msg=str(amplitude))
            self.assertLess(m["wrong_r2"], 0.05)
            # flat grey under the grain: only dither and rounding are left
            self.assertAlmostEqual(m["residual"], 0.5, delta=0.1)
            for clean in m["clean_rgb"]:
                self.assertAlmostEqual(clean, 60, delta=0.1)
        self.assertGreater(sg.measure(frame(60, 2.4), ORIGIN, PHASE)["r2"], 0.9)

    def test_grain_of_another_phase_is_not_measured(self):
        other = frame(60, 2.4, seed=PHASE + 1)
        m = sg.measure(other, ORIGIN, PHASE)
        self.assertLess(abs(m["slope"]), 0.3)
        self.assertLess(m["r2"], 0.05)
        self.assertAlmostEqual(sg.measure(other, ORIGIN, PHASE + 1)["slope"], 2.4, delta=0.12)

    def test_envelope_matches_the_engine_chart(self):
        for code, gain, default, limited, _ in (WALL, FLOOR):
            got = sg.envelope(code, gain, sg.stock(50.0))
            self.assertAlmostEqual(got[0], default, delta=2e-3)
            self.assertAlmostEqual(got[1], limited, delta=2e-3)
        # night stock: the cap of one code binds; a clean sky and true black carry none
        self.assertAlmostEqual(sg.envelope(70, 7.26, sg.stock(-30.0))[1], 1.0, delta=1e-9)
        for code in (0, 3, 200, 255):
            self.assertEqual(sg.envelope(code, 3.0, sg.stock(50.0))[1], 0.0)

    def test_stock_is_the_engine_constant(self):
        source = Path(__file__).resolve().parents[2] / "eo-render/src/cine_post.rs"
        found = re.search(r"CAM_TONE_GRAIN: \[f64; 2\] = \[([0-9.]+), ([0-9.]+)\]", source.read_text()) if source.exists() else None
        if not found:
            self.skipTest("no engine source beside the tools")
        self.assertEqual(tuple(float(v) for v in found.groups()), sg.STOCK)


class Sensor(unittest.TestCase):
    def test_day_stays_at_base_iso_and_adds_nothing(self):
        for exposure in (0.1, DAY[1] * FLOOR[1], 8.0):
            for altitude in (2.0, 50.0):
                self.assertEqual(sg.speed(altitude, exposure), sg.BASE_SPEED)
        for code in range(256):
            self.assertEqual(sg.sensor(code, sg.BASE_SPEED), 0.0)
        for code, gain, _, limited, _ in (WALL, FLOOR):
            got = sg.envelope(code, gain, sg.stock(DAY[0]), sg.speed(DAY[0], DAY[1] * gain))
            self.assertAlmostEqual(got[1], limited, delta=2e-3)
            self.assertLessEqual(got[1], 1.0)

    def test_night_iso_is_the_exposure_triangles(self):
        # ISO = 100 N^2 / (t 2^EV100) at f/5.6 and 1/48 s. The night meter shows 9 lux at
        # 0.6268 of middle grey (eo-sky night_photometry), EV100 2.52 on the incident
        # scale (C = 250 lx s), at the hour's exposure; the meter's gain scales it.
        ev100 = math.log2(9.0 / 0.6268 * 100.0 / 250.0)
        self.assertAlmostEqual(ev100, 2.52, delta=0.005)
        for gain, iso in ((ALLEY_GAIN, 12070), (0.25567, 6700), (0.74076, 19410)):
            want = 100.0 * 5.6 ** 2 * 48.0 / 2.0 ** ev100 * gain
            self.assertAlmostEqual(sg.speed(NIGHT[0], NIGHT[1] * gain) * sg.REFERENCE_ISO, want, delta=0.002 * want)
            self.assertAlmostEqual(want, iso, delta=0.005 * iso)
        self.assertEqual(sg.speed(NIGHT[0], NIGHT[1] * 4.0) * sg.REFERENCE_ISO, 25600.0)
        self.assertEqual(sg.speed(NIGHT[0], 0.0), sg.BASE_SPEED)

    def test_twilight_runs_from_base_to_the_night_iso(self):
        steps = [sg.speed(a, NIGHT[1] * ALLEY_GAIN) for a in (2.0, 0.0, -3.0, -6.0, -9.0, -30.0)]
        self.assertEqual(steps[0], sg.BASE_SPEED)
        self.assertEqual(steps, sorted(steps))
        self.assertEqual(steps[-2], steps[-1])

    def test_night_noise_is_the_real_frames_at_its_iso(self):
        self.assertAlmostEqual(sg.SENSOR_SHOT * 255.0, SHOT, delta=1e-3 * SHOT)
        self.assertAlmostEqual(sg.SENSOR_READ * 65025.0, READ, delta=1e-3 * READ)
        # the measured frame: 1.10, 1.39, 1.63 and 1.97 codes at codes 10, 25, 40 and 65
        for code, measured in ((10, 1.095), (25, 1.391), (40, 1.634), (65, 1.973)):
            self.assertAlmostEqual(camera_noise(code, 12800.0), measured, delta=2e-3)
        # the grain and the display dither together make the camera's noise at the ISO in use
        for iso in (6400.0, 12800.0, 25600.0):
            for code in (5, 10, 25, 40, 65, 90):
                total = math.sqrt(sg.sensor(code, iso / sg.REFERENCE_ISO) ** 2 + sg.DITHER)
                self.assertAlmostEqual(total, camera_noise(code, iso), delta=2e-3, msg=f"code {code} at ISO {iso:.0f}")

    def test_black_and_highlights_stay_clean(self):
        for s in (1.0, 2.0):
            self.assertEqual(sg.sensor(0, s), 0.0)
            self.assertLess(sg.sensor(1, s), 0.3)
            for code in (189, 220, 255):
                self.assertEqual(sg.sensor(code, s), 0.0)

    def test_night_envelope_takes_the_larger_of_stock_and_sensor(self):
        code, gain, default, limited, _ = ALLEY
        got = sg.envelope(code, gain, sg.stock(NIGHT[0]), sg.speed(NIGHT[0], NIGHT[1] * gain))
        self.assertAlmostEqual(got[0], default, delta=2e-3)
        self.assertAlmostEqual(got[1], limited, delta=2e-3)
        # a brightly lit street cuts the exposure, the ISO falls and the stock's part is the larger again
        lit = sg.envelope(60, 0.1, sg.stock(NIGHT[0]), sg.speed(NIGHT[0], NIGHT[1] * 0.1))[1]
        self.assertAlmostEqual(lit, 255.0 * sg.STOCK[0] * math.sqrt(0.5), delta=1e-9)

    def test_sensor_constants_are_the_shaders(self):
        source = Path(__file__).resolve().parents[2] / "eo-render/src/look_cine_camera.wgsl"
        text = source.read_text() if source.exists() else ""
        if "sensor_speed" not in text:
            self.skipTest("no engine source beside the tools")
        self.assertEqual((sg.SENSOR_SHOT, sg.SENSOR_READ, sg.ISO_RANGE, sg.REFERENCE_ISO), (1.922e-4, 1.092e-5, (100.0, 25600.0), 12800.0))
        for needle in ("smoothstep(-9.0, 2.0, asin(clamp(look.sun.y, -1.0, 1.0)) * 57.29578)", f"mix({sg.LENS[0]}, {sg.LENS[1]}, sensor_day)",
                       f"{sg.ISO_PER_EXPOSURE} * sensor_lens * sensor_lens", "100.0, 25600.0) / 12800.0",
                       "(1.922e-4 * y + 1.092e-5 * sensor_speed) * sensor_speed - 0.25 * look.post2.y * look.post2.y",
                       "smoothstep(0.0, 0.015, y) * (1.0 - smoothstep(0.38, 0.74, y))", "max(stock * density, sensor)"):
            self.assertIn(needle, text)


class Pair(unittest.TestCase):
    def test_matched_pair_passes_on_a_shade_wall_and_a_dark_floor(self):
        for chip in (WALL, FLOOR):
            result = sg.compare(*pair(chip), POINTS)
            self.assertEqual(result["failures"], [], chip)
            row = result["patches"][0]
            self.assertTrue(row["flat"])
            self.assertEqual(row["pixel"], [32, 32])
            self.assertAlmostEqual(row["default"], chip[2], delta=0.12)
            self.assertAlmostEqual(row["limited"], chip[3], delta=0.06)
            self.assertLess(row["wrong_seed_r2"], 0.05)

    def test_refuses_a_pair_that_differs_in_more_than_the_grain(self):
        def phase(on):
            on["lighting_state"]["frame"] += 1

        def gain(on):
            on["light_samples"]["meter"]["gain"] *= 1.01

        def light(name):
            def change(on):
                on["light_samples"]["layers"][name]["patches"][0]["y"] *= 1.01
            return change

        def inactive(on):
            on["optics"]["shader_features"]["shadow_grain"] = False

        def second_switch(on):
            on["command_line"].insert(2, "--sky-transport")

        def build(on):
            on["build"] = {"commit": "89abcdef"}

        cases = [(phase, "frame phase"), (gain, "meter gain"), (inactive, "live on the candidate"),
                 (second_switch, "more than one switch"), (build, "mismatched build")]
        cases += [(light(name), f"{name} light differs") for name in sg.PRE_CAMERA]
        base, off, candidate, on = pair(WALL)
        for change, message in cases:
            broken = copy.deepcopy(on)
            change(broken)
            with self.assertRaisesRegex(ValueError, message):
                sg.compare(base, off, candidate, broken, POINTS)
        # the same folder twice is not a pair either
        with self.assertRaisesRegex(ValueError, "live on the candidate"):
            sg.compare(base, off, base, copy.deepcopy(off), POINTS)

    def test_candidate_that_keeps_the_default_grain_fails(self):
        result = sg.compare(*pair(WALL, candidate=WALL[2]), POINTS)
        self.assertTrue(any("above one 8-bit code" in f for f in result["failures"]), result["failures"])

    def test_night_pair_passes_at_the_sensors_level(self):
        result = sg.compare(*pair(ALLEY, hour=NIGHT), POINTS)
        self.assertEqual(result["failures"], [])
        self.assertAlmostEqual(result["iso"], 12070, delta=60)
        row = result["patches"][0]
        self.assertTrue(row["flat"])
        self.assertAlmostEqual(row["limited"], ALLEY[3], delta=0.08)
        self.assertGreater(row["limited_expected"], 1.0)

    def test_night_candidate_at_the_day_level_or_the_default_fails(self):
        for candidate in (0.99, ALLEY[2]):
            result = sg.compare(*pair(ALLEY, candidate=candidate, hour=NIGHT), POINTS)
            self.assertTrue(any("expected" in f for f in result["failures"]), result["failures"])

    def test_night_frame_near_black_may_carry_more_than_the_default(self):
        # on a wall the limited frame must still be the quieter one
        base, off, candidate, on = pair(ALLEY, hour=NIGHT)
        off["taa"]["rms_8bit"] = 2.0
        result = sg.compare(base, off, candidate, on, POINTS)
        self.assertTrue(any("rose" in f for f in result["failures"]), result["failures"])
        # at code 8 the default grain has all but faded out and the sensor's noise has not
        dark = sg.Image(SIZE, SIZE, 3, [bytearray([8]) * (3 * SIZE) for _ in range(SIZE)])
        default, limited = sg.frame_noise(dark, ALLEY_GAIN, sg.stock(NIGHT[0]), sg.speed(NIGHT[0], NIGHT[1] * ALLEY_GAIN))
        self.assertGreater(limited, default)

    def test_candidate_that_lifts_the_shade_fails(self):
        result = sg.compare(*pair(WALL, lift=1), POINTS)
        self.assertTrue(any("mean moved" in f for f in result["failures"]), result["failures"])

    def test_candidate_frame_noisier_than_its_grain_fails(self):
        base, off, candidate, on = pair(WALL)
        on["taa"]["rms_8bit"] = 2.4
        result = sg.compare(base, off, candidate, on, POINTS)
        self.assertTrue(any(f.startswith("frame") for f in result["failures"]), result["failures"])

    def test_base_without_the_grain_of_its_phase_is_refused(self):
        base, off, candidate, on = pair(WALL)
        with self.assertRaisesRegex(ValueError, "no flat patch"):
            sg.compare(frame(WALL[0], WALL[2], seed=PHASE + 1), off, candidate, on, POINTS)


if __name__ == "__main__":
    unittest.main()

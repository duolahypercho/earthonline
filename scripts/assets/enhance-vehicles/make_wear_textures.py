"""Make the cars' two tileable 4096 x 4096 imperfection textures (Docs/CAR-MATERIALS-PLAN.md, CM3).

Run with a Python that has numpy and OpenImageIO, such as the pinned Blender 4.5.3's own:
  <Blender.app>/Contents/Resources/4.5/python/bin/python3.11 -I make_wear_textures.py \
      --scans <folder with the four ambientCG *_Opacity.png> --out <folder> [--report <json>]

  wear-scan.png   RGBA, 8 bits, linear. Three CC0 scans from ambientCG (by Lennart Demes),
                  each the asset's `_Opacity` map, rank-equalised (below):
                  R dust (SurfaceImperfections015), G road-spray specks (SurfaceImperfections019),
                  B run-off streaks (SurfaceImperfections003);
                  A dried rain spots, generated here: 0 none, else 1 - 0.99 x the spot's rank
                  (discs the size of a rain drop's footprint on clear coat; the scanned spots of
                  SurfaceImperfections001 merge into centimetre blotches when thresholded)
  wear-marks.png  RGBA, 8 bits, linear.
                  R fingerprints and smudges (ambientCG Fingerprints002, rank-equalised),
                  G stone chips, generated here: 0 none, else 1 - 0.99 x the chip's rank,
                  B, A swirl scratches, generated here: 0.5 + 0.5 x (cos 2t, sin 2t) x m, where t is
                  the scratch's direction in the tile and m = 1 - 0.9 x its rank (no scratch: 0.5, 0.5)

Rank equalisation: each scanned value v > 0 becomes the share of the map's texels below it (ties
counted half), and 0 stays 0. A shader that shows the texels at or above 1 - c then covers a
share c of the surface, up to the share that is not 0 (the report's `cover_max`), so a coverage
worked out from data (eo-agents automotive/wear.rs) is the threshold itself. The ranks of the
generated chips and scratches work the same way: a level c shows the chips and scratches whose
rank is below c.

Both textures tile: the scans tile as published (the report gives each channel's seam score:
the mean step across the wrap over the mean step inside, about 1 for a seamless tile), and the
generated marks wrap round the edges by construction. Deterministic: a fixed seed, numpy's PCG64.
Nothing here derives a normal or a roughness from a colour image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import OpenImageIO as oiio

SIZE = 4096
SEED = 20261216
# The scans this recipe was made from: ambientCG asset, file, SHA-256 of the 4K PNG Opacity map.
SCANS = {
    "dust": ("SurfaceImperfections015", "SurfaceImperfections015_4K-PNG_Opacity.png"),
    "specks": ("SurfaceImperfections019", "SurfaceImperfections019_4K-PNG_Opacity.png"),
    "streaks": ("SurfaceImperfections003", "SurfaceImperfections003_4K-PNG_Opacity.png"),
    "prints": ("Fingerprints002", "Fingerprints002_4K-PNG_Opacity.png"),
}
# Dried rain spots in a 0.25 m tile (16.4 texels a millimetre).
SPOT_TILE_M = 0.25
SPOT_D_MM = (1.37, 2.74)  # footprints of 1-2 mm drops at the clear coat's 80 degree contact angle (car-age.json, water spots)
SPOT_COVER = 0.25  # the share of the tile the spots cover at rank 1 (car-age.json, water spots max_cover)
# Stone chips in a 1 m tile (4096 texels a metre, 0.244 mm a texel).
CHIP_TILE_M = 1.0
CHIP_COUNT = 4000  # chips at rank 1: 40 per dm2. Estimate, measured in CM3.
CHIP_D_MM = (0.25, 3.0)  # diameters, log-uniform. Karbasi 2018 (chips up to 1.5 mm), SAE J400 (rates 1-3 mm chips).
CHIP_ROUGH = 0.35  # the outline's radial wobble
# Swirl scratches in a 1 m tile: arcs round random centres (wash brushes, mitts and polishing pads).
SWIRL_TILE_M = 1.0
SWIRL_COUNT = 9000  # scratches at rank 1. Estimate, measured in CM3.
SWIRL_RADIUS_M = (0.04, 0.6)  # arc radius, log-uniform. Estimate, measured in CM3.
SWIRL_STRAIGHT = 0.3  # share drawn nearly straight (radius 5-20 m): brush strokes
SWIRL_LENGTH_M = (0.015, 0.12)  # arc length, uniform. Estimate, measured in CM3.


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_grey8(path: Path) -> np.ndarray:
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise SystemExit(f"{path}: {oiio.geterror()}")
    spec = inp.spec()
    if (spec.width, spec.height, spec.nchannels) != (SIZE, SIZE, 1) or spec.format != oiio.UINT8:
        raise SystemExit(f"{path}: {spec.width}x{spec.height}x{spec.nchannels} {spec.format}, not {SIZE}x{SIZE} grey 8-bit")
    px = inp.read_image(0, 0, 0, 1, oiio.UINT8)
    inp.close()
    return np.asarray(px, dtype=np.uint8).reshape(SIZE, SIZE)


def equalise(a: np.ndarray) -> tuple[np.ndarray, float]:
    """Rank-equalised 8-bit map and the share of texels that are not 0."""
    counts = np.bincount(a.ravel(), minlength=256).astype(np.float64)
    n = counts.sum()
    below = np.concatenate([[0.0], np.cumsum(counts)[:-1]])
    lut = (below + 0.5 * counts) / n
    lut[0] = 0.0
    out = np.clip(np.rint(lut[a] * 255.0), 0, 255).astype(np.uint8)
    out[(a > 0) & (out == 0)] = 1
    return out, float(1.0 - counts[0] / n)


def seam(a: np.ndarray) -> dict:
    f = a.astype(np.float32)
    inside_r = float(np.abs(np.diff(f, axis=0)).mean())
    inside_c = float(np.abs(np.diff(f, axis=1)).mean())
    wrap_r = float(np.abs(f[0, :] - f[-1, :]).mean())
    wrap_c = float(np.abs(f[:, 0] - f[:, -1]).mean())
    return dict(rows=round(wrap_r / max(inside_r, 1e-9), 3), cols=round(wrap_c / max(inside_c, 1e-9), 3))


def blob_diameter_px(a: np.ndarray) -> float:
    """The typical blob diameter: from the radial autocorrelation of the map above its median,
    where it falls to half (a disc of diameter D falls to half at a lag of 0.404 D)."""
    m = (a > np.median(a)).astype(np.float32)
    m -= m.mean()
    f = np.fft.rfft2(m)
    ac = np.fft.irfft2(f * np.conj(f), s=m.shape)
    ac /= ac[0, 0]
    lag = np.arange(1, 400)
    prof = np.array([0.5 * (ac[0, k] + ac[k, 0]) for k in lag])
    k = int(np.argmax(prof < 0.5))
    return float(lag[k]) / 0.404


def ridge_period_px(a: np.ndarray) -> float:
    """The strongest period between 3 and 40 texels (fingerprint ridges), from the radial power spectrum."""
    m = a.astype(np.float32) - a.mean()
    p = np.abs(np.fft.rfft2(m)) ** 2
    fy = np.fft.fftfreq(SIZE)[:, None]
    fx = np.fft.rfftfreq(SIZE)[None, :]
    r = np.sqrt(fx * fx + fy * fy)
    bins = np.linspace(1 / 40, 1 / 3, 200)
    idx = np.digitize(r.ravel(), bins)
    power = np.bincount(idx, weights=p.ravel(), minlength=len(bins) + 1)
    count = np.bincount(idx, minlength=len(bins) + 1)
    mean = power[1:len(bins)] / np.maximum(count[1:len(bins)], 1)
    centre = 0.5 * (bins[:-1] + bins[1:])
    # The spectrum falls with frequency: take the peak above its trend (a straight line in log-log).
    lx, ly = np.log(centre), np.log(np.maximum(mean, 1e-12))
    trend = np.polyval(np.polyfit(lx, ly, 1), lx)
    return float(1.0 / centre[int(np.argmax(ly - trend))])


def chips(rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((SIZE, SIZE), np.float32)
    mm_per_px = CHIP_TILE_M * 1000.0 / SIZE
    ranks = rng.permutation(CHIP_COUNT) / CHIP_COUNT
    lo, hi = math.log(CHIP_D_MM[0]), math.log(CHIP_D_MM[1])
    for i in range(CHIP_COUNT):
        cx, cy = rng.uniform(0, SIZE, 2)
        r0 = 0.5 * math.exp(rng.uniform(lo, hi)) / mm_per_px
        harm = rng.uniform(0, 2 * math.pi, 3)
        amp = rng.uniform(0, CHIP_ROUGH, 3) / np.array([1.0, 2.0, 3.0])
        reach = int(math.ceil(r0 * (1 + CHIP_ROUGH) + 1))
        xs = np.arange(int(cx) - reach, int(cx) + reach + 1)
        ys = np.arange(int(cy) - reach, int(cy) + reach + 1)
        dx = xs[None, :] + 0.5 - cx
        dy = ys[:, None] + 0.5 - cy
        phi = np.arctan2(dy, dx)
        edge = r0 * (1 + sum(amp[k] * np.cos((k + 2) * phi + harm[k]) for k in range(3)))
        inside = np.hypot(dx, dy) <= np.maximum(edge, 0.5)
        value = 1.0 - 0.99 * ranks[i]
        yy, xx = np.meshgrid(ys % SIZE, xs % SIZE, indexing="ij")
        cur = out[yy, xx]
        out[yy, xx] = np.where(inside, np.maximum(cur, value), cur)
    return out


def rain_spots(rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Discs of uniform footprint diameter, ranked, until they cover SPOT_COVER of the tile."""
    out = np.zeros((SIZE, SIZE), np.float32)
    px_per_mm = SIZE / (SPOT_TILE_M * 1000.0)
    mean_area = math.pi / 4 * (SPOT_D_MM[0] ** 2 + SPOT_D_MM[0] * SPOT_D_MM[1] + SPOT_D_MM[1] ** 2) / 3 * px_per_mm**2
    # Overlaps lose area: n discs of mean area a cover 1 - exp(-n a / A).
    count = int(round(-math.log(1.0 - SPOT_COVER) * SIZE * SIZE / mean_area))
    ranks = rng.permutation(count) / count
    for i in range(count):
        cx, cy = rng.uniform(0, SIZE, 2)
        r0 = 0.5 * rng.uniform(*SPOT_D_MM) * px_per_mm
        reach = int(math.ceil(r0 + 1))
        xs = np.arange(int(cx) - reach, int(cx) + reach + 1)
        ys = np.arange(int(cy) - reach, int(cy) + reach + 1)
        inside = np.hypot(xs[None, :] + 0.5 - cx, ys[:, None] + 0.5 - cy) <= r0
        value = 1.0 - 0.99 * ranks[i]
        yy, xx = np.meshgrid(ys % SIZE, xs % SIZE, indexing="ij")
        cur = out[yy, xx]
        out[yy, xx] = np.where(inside, np.maximum(cur, value), cur)
    return out, count


def swirls(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    vx = np.zeros((SIZE, SIZE), np.float32)
    vy = np.zeros((SIZE, SIZE), np.float32)
    mag = np.zeros((SIZE, SIZE), np.float32)
    px_per_m = SIZE / SWIRL_TILE_M
    ranks = rng.permutation(SWIRL_COUNT) / SWIRL_COUNT
    for i in range(SWIRL_COUNT):
        if rng.uniform() < SWIRL_STRAIGHT:
            radius = rng.uniform(5.0, 20.0)
        else:
            radius = math.exp(rng.uniform(math.log(SWIRL_RADIUS_M[0]), math.log(SWIRL_RADIUS_M[1])))
        length = rng.uniform(*SWIRL_LENGTH_M)
        cx, cy = rng.uniform(0, SIZE, 2)
        a0 = rng.uniform(0, 2 * math.pi)
        sweep = length / radius
        n = max(2, int(length * px_per_m * 2))
        a = a0 + np.linspace(0.0, sweep, n)
        # Arc through (cx, cy) at a0: centre one radius inside.
        ox = cx - radius * px_per_m * math.cos(a0)
        oy = cy - radius * px_per_m * math.sin(a0)
        x = ox + radius * px_per_m * np.cos(a)
        y = oy + radius * px_per_m * np.sin(a)
        t = a + 0.5 * math.pi  # the tangent's direction
        m = 1.0 - 0.9 * ranks[i]
        xi = np.floor(x).astype(np.int64) % SIZE
        yi = np.floor(y).astype(np.int64) % SIZE
        keep = mag[yi, xi] < m
        xi, yi, t = xi[keep], yi[keep], t[keep]
        vx[yi, xi] = np.cos(2 * t) * m
        vy[yi, xi] = np.sin(2 * t) * m
        mag[yi, xi] = m
    return vx, vy


def write(path: Path, rgba: np.ndarray) -> None:
    spec = oiio.ImageSpec(SIZE, SIZE, 4, oiio.UINT8)
    spec.attribute("oiio:ColorSpace", "Linear")
    spec.attribute("png:compressionLevel", 9)
    # The four channels are independent masks, not colour and coverage: write them as they are
    # (without this OpenImageIO divides R, G and B by A on the way to PNG).
    spec.attribute("oiio:UnassociatedAlpha", 1)
    out = oiio.ImageOutput.create(str(path))
    if out is None or not out.open(str(path), spec):
        raise SystemExit(f"{path}: {oiio.geterror()}")
    if not out.write_image(np.ascontiguousarray(rgba)):
        raise SystemExit(f"{path}: {out.geterror()}")
    out.close()


def to8(a: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scans", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    report: dict = dict(size=SIZE, seed=SEED, numpy=np.__version__, oiio=oiio.VERSION_STRING, scans={}, channels={})
    maps = {}
    for key, (asset, name) in SCANS.items():
        found = sorted(a.scans.rglob(name))
        if len(found) != 1:
            raise SystemExit(f"{name}: found {len(found)} under {a.scans}")
        raw = load_grey8(found[0])
        eq, cover = equalise(raw)
        maps[key] = eq
        report["scans"][key] = dict(asset=asset, url=f"https://ambientcg.com/view?id={asset}", file=name, sha256=sha(found[0]),
                                    licence="CC0 1.0", author="Lennart Demes (ambientCG)", cover_max=round(cover, 4),
                                    seam=seam(raw))
    report["scans"]["prints"]["ridge_period_px"] = round(ridge_period_px(maps["prints"]), 2)
    rng = np.random.Generator(np.random.PCG64(SEED))
    chip = chips(rng)
    vx, vy = swirls(rng)
    spot, spot_count = rain_spots(rng)
    report["channels"]["chips"] = dict(tile_m=CHIP_TILE_M, count=CHIP_COUNT, diameter_mm=list(CHIP_D_MM), cover_at_rank_1=round(float((chip > 0).mean()), 5))
    report["channels"]["swirls"] = dict(tile_m=SWIRL_TILE_M, count=SWIRL_COUNT, radius_m=list(SWIRL_RADIUS_M), straight_share=SWIRL_STRAIGHT,
                                        length_m=list(SWIRL_LENGTH_M), cover_at_rank_1=round(float(((vx != 0) | (vy != 0)).mean()), 5))
    report["channels"]["spots"] = dict(tile_m=SPOT_TILE_M, count=spot_count, diameter_mm=list(SPOT_D_MM), cover_at_rank_1=round(float((spot > 0).mean()), 5))
    scan = np.stack([maps["dust"], maps["specks"], maps["streaks"], to8(spot)], axis=-1)
    marks = np.stack([maps["prints"], to8(chip), to8(0.5 + 0.5 * vx), to8(0.5 + 0.5 * vy)], axis=-1)
    for name, img in (("wear-scan.png", scan), ("wear-marks.png", marks)):
        write(a.out / name, img)
        report["channels"][name] = dict(sha256=sha(a.out / name), bytes=(a.out / name).stat().st_size,
                                        seam={c: seam(img[..., i]) for i, c in enumerate("RGBA")})
    text = json.dumps(report, indent=1)
    if a.report:
        a.report.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

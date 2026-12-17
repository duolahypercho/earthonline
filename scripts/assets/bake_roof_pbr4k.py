#!/usr/bin/env python3
"""Deterministic 4K (4096x4096) roof PBR baker and provenance generator.

Bakes four 4096x4096 baseline JPEG triplets from image-generated orthographic roof
plates (opencode/muse-image-2.0, kept outside Git in `external/roof-plates/`):

  - composition-shingle  dark architectural asphalt shingles (matte, neutral)
  - standing-seam-metal  charcoal standing-seam metal panels (metallic)
  - membrane-roof        light warm-grey weathered TPO/EPDM flat membrane
  - clay-tile            weathered terracotta interlocking clay roof tiles

Each set writes albedo (sRGB), OpenGL +Y tangent normal, and ORM [R=AO, G=roughness,
B=metalness] maps plus `public/assets/roofs/roof-pbr4k.provenance.json`.

Usage:
  uv run --with pillow --with numpy python3 scripts/assets/bake_roof_pbr4k.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

ImageFile.MAXBLOCK = 64 * 1024 * 1024

TARGET_RES = 4096
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "public/assets/roofs"
DEFAULT_SRC_SUBDIR = REPO_ROOT / "external/roof-plates"

SOURCE_PLATES = {
    "composition-shingle": {
        "file": "composition-shingle.webp",
        "material_key": "roof-pbr/composition-shingle",
        "tile_m": 1.2,
        "tile_x": True,
        "tile_y": True,
        "fallback_rough_u8": 214,
        "fallback_metal_u8": 0,
    },
    "standing-seam-metal": {
        "file": "standing-seam-metal.webp",
        "material_key": "roof-pbr/standing-seam-metal",
        "tile_m": 1.8,
        "tile_x": True,
        "tile_y": True,
        "fallback_rough_u8": 96,
        "fallback_metal_u8": 230,
    },
    "membrane-roof": {
        "file": "membrane-roof.webp",
        "material_key": "roof-pbr/membrane-roof",
        "tile_m": 4.0,
        "tile_x": True,
        "tile_y": True,
        "fallback_rough_u8": 190,
        "fallback_metal_u8": 0,
    },
    "clay-tile": {
        "file": "clay-tile.webp",
        "material_key": "roof-pbr/clay-tile",
        "tile_m": 2.2,
        "tile_x": True,
        "tile_y": True,
        "fallback_rough_u8": 198,
        "fallback_metal_u8": 0,
    },
}


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def luma_rgb(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def box_blur_2d(img: np.ndarray, radius: int, wrap_x: bool = True, wrap_y: bool = True) -> np.ndarray:
    if radius <= 0:
        return img.copy()
    k = 2 * radius + 1
    pad_y = "wrap" if wrap_y else "edge"
    pad_x = "wrap" if wrap_x else "edge"
    if img.ndim == 2:
        p = np.pad(img, ((0, 0), (radius, radius)), mode=pad_x)
        cs = np.cumsum(np.pad(p, ((0, 0), (1, 0)), mode="constant"), axis=1, dtype=np.float64)
        tmp = ((cs[:, k:] - cs[:, :-k]) / k).astype(np.float32)
        p = np.pad(tmp, ((radius, radius), (0, 0)), mode=pad_y)
        cs = np.cumsum(np.pad(p, ((1, 0), (0, 0)), mode="constant"), axis=0, dtype=np.float64)
        return ((cs[k:, :] - cs[:-k, :]) / k).astype(np.float32)
    p = np.pad(img, ((0, 0), (radius, radius), (0, 0)), mode=pad_x)
    cs = np.cumsum(np.pad(p, ((0, 0), (1, 0), (0, 0)), mode="constant"), axis=1, dtype=np.float64)
    tmp = ((cs[:, k:, :] - cs[:, :-k, :]) / k).astype(np.float32)
    p = np.pad(tmp, ((radius, radius), (0, 0), (0, 0)), mode=pad_y)
    cs = np.cumsum(np.pad(p, ((1, 0), (0, 0), (0, 0)), mode="constant"), axis=0, dtype=np.float64)
    return ((cs[k:, :, :] - cs[:-k, :, :]) / k).astype(np.float32)


def gaussian_approx(img: np.ndarray, radius: int, wrap_x: bool = True, wrap_y: bool = True) -> np.ndarray:
    return box_blur_2d(box_blur_2d(img, radius, wrap_x, wrap_y), max(1, radius // 2), wrap_x, wrap_y)


def tileable_noise(res: int, freq: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.random((freq, freq), dtype=np.float32)
    coords = np.linspace(0.0, float(freq), res, endpoint=False, dtype=np.float32)
    i0 = np.floor(coords).astype(np.int32) % freq
    i1 = (i0 + 1) % freq
    f = coords - np.floor(coords)
    u = f * f * (3.0 - 2.0 * f)
    v = u[:, None]
    u = u[None, :]
    c00 = grid[i0[:, None], i0[None, :]]
    c10 = grid[i0[:, None], i1[None, :]]
    c01 = grid[i1[:, None], i0[None, :]]
    c11 = grid[i1[:, None], i1[None, :]]
    top = c00 * (1.0 - u) + c10 * u
    bot = c01 * (1.0 - u) + c11 * u
    return (top * (1.0 - v) + bot * v).astype(np.float32)


def make_seamless_axis(arr: np.ndarray, axis: int, band_frac: float = 0.075, wrap_other: bool = True) -> np.ndarray:
    n = arr.shape[axis]
    band = max(12, int(round(n * band_frac)))
    strip = max(8, band // 2)
    if axis == 1:
        left_m = arr[:, :strip, :].mean(axis=1, keepdims=True)
        right_m = arr[:, -strip:, :].mean(axis=1, keepdims=True)
        diff = right_m - left_m
        if wrap_other:
            diff_s = box_blur_2d(np.repeat(diff, 3, axis=1), 16, wrap_x=False, wrap_y=True)[:, 1:2, :]
        else:
            diff_s = diff
        t = np.linspace(-0.5, 0.5, n, dtype=np.float32)[None, :, None]
        leveled = arr - diff_s * t
    else:
        top_m = arr[:strip, :, :].mean(axis=0, keepdims=True)
        bot_m = arr[-strip:, :, :].mean(axis=0, keepdims=True)
        diff = bot_m - top_m
        if wrap_other:
            diff_s = box_blur_2d(np.repeat(diff, 3, axis=0), 16, wrap_x=True, wrap_y=False)[1:2, :, :]
        else:
            diff_s = diff
        t = np.linspace(-0.5, 0.5, n, dtype=np.float32)[:, None, None]
        leveled = arr - diff_s * t

    half = n // 2
    rolled = np.roll(leveled, half, axis=axis)
    if axis == 1:
        a = rolled[:, half - band : half + band, :]
        donor = 0.5 * (leveled[:, : 2 * band, :] + leveled[:, -2 * band :, :])
        w = 0.5 * (1.0 - np.cos(np.linspace(0.0, 2.0 * np.pi, 2 * band, dtype=np.float32)))
        w = (w ** 1.25)[None, :, None]
        mean_a = a.mean(axis=(0, 1), keepdims=True)
        mean_d = donor.mean(axis=(0, 1), keepdims=True)
        norm = np.sqrt(w * w + (1.0 - w) * (1.0 - w))
        rolled[:, half - band : half + band, :] = (
            (1.0 - w) * mean_a + w * mean_d + ((1.0 - w) * (a - mean_a) + w * (donor - mean_d)) / np.maximum(norm, 0.5)
        )
    else:
        a = rolled[half - band : half + band, :, :]
        donor = 0.5 * (leveled[: 2 * band, :, :] + leveled[-2 * band :, :, :])
        w = 0.5 * (1.0 - np.cos(np.linspace(0.0, 2.0 * np.pi, 2 * band, dtype=np.float32)))
        w = (w ** 1.25)[:, None, None]
        mean_a = a.mean(axis=(0, 1), keepdims=True)
        mean_d = donor.mean(axis=(0, 1), keepdims=True)
        norm = np.sqrt(w * w + (1.0 - w) * (1.0 - w))
        rolled[half - band : half + band, :, :] = (
            (1.0 - w) * mean_a + w * mean_d + ((1.0 - w) * (a - mean_a) + w * (donor - mean_d)) / np.maximum(norm, 0.5)
        )
    return np.clip(np.roll(rolled, -half, axis=axis), 0.0, 1.0)


def upscale_plate_4k(srgb_f32: np.ndarray, wrap_x: bool = True, wrap_y: bool = True) -> np.ndarray:
    u8 = np.clip(np.round(srgb_f32 * 255.0), 0, 255).astype(np.uint8)
    im = Image.fromarray(u8, mode="RGB")
    up = im.resize((TARGET_RES, TARGET_RES), resample=Image.Resampling.LANCZOS)
    arr = np.asarray(up, dtype=np.float32) / 255.0
    # Exact periodic borders after Lanczos resampling.
    if wrap_x:
        arr = make_seamless_axis(arr, axis=1, band_frac=0.035, wrap_other=wrap_y)
    if wrap_y:
        arr = make_seamless_axis(arr, axis=0, band_frac=0.035, wrap_other=wrap_x)
    return arr


def calibrate_linear_albedo(srgb_f32: np.ndarray, lo: float = 0.04, hi: float = 0.82) -> tuple[np.ndarray, np.ndarray]:
    lin = srgb_to_linear(srgb_f32)
    knee_lo = lo + 0.025
    below = lin < knee_lo
    lin = np.where(below, lo + (knee_lo - lo) * np.tanh(np.maximum(lin, 0.0) / max(knee_lo, 1e-6)) / np.tanh(1.0), lin)
    knee_hi = hi - 0.06
    above = lin > knee_hi
    excess = np.maximum(lin - knee_hi, 0.0)
    lin = np.where(above, knee_hi + (hi - knee_hi) * np.tanh(excess / max(1.0 - knee_hi, 1e-6)), lin)
    lin = np.clip(lin, lo, hi).astype(np.float32)
    return lin, linear_to_srgb(lin).astype(np.float32)


def scharr_grad(h: np.ndarray, wrap_x: bool = True, wrap_y: bool = True) -> tuple[np.ndarray, np.ndarray]:
    px = np.pad(h, ((1, 1), (1, 1)), mode="wrap" if (wrap_x and wrap_y) else "edge")
    gx = (3.0 * (px[:-2, 2:] - px[:-2, :-2]) + 10.0 * (px[1:-1, 2:] - px[1:-1, :-2]) + 3.0 * (px[2:, 2:] - px[2:, :-2])) / 32.0
    gy = (3.0 * (px[2:, :-2] - px[:-2, :-2]) + 10.0 * (px[2:, 1:-1] - px[:-2, 1:-1]) + 3.0 * (px[2:, 2:] - px[:-2, 2:])) / 32.0
    return gx.astype(np.float32), gy.astype(np.float32)


def height_to_normal_gl(h_macro, h_mid, h_micro, w_macro, w_mid, w_micro, wrap_x=True, wrap_y=True, max_s=1.65):
    gx0, gy0 = scharr_grad(h_macro, wrap_x, wrap_y)
    gx1, gy1 = scharr_grad(h_mid, wrap_x, wrap_y)
    gx2, gy2 = scharr_grad(h_micro, wrap_x, wrap_y)
    nx = -(w_macro * gx0 + w_mid * gx1 + w_micro * gx2)
    ny = +(w_macro * gy0 + w_mid * gy1 + w_micro * gy2)
    slope2 = nx * nx + ny * ny
    scale = np.where(slope2 > max_s * max_s, max_s / np.sqrt(np.maximum(slope2, 1e-8)), 1.0)
    nx *= scale
    ny *= scale
    nz = np.ones_like(nx, dtype=np.float32)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv
    ny *= inv
    nz *= inv
    return np.clip(np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1), 0.0, 1.0).astype(np.float32)


def bake_composition_shingle(src: np.ndarray):
    srgb4 = upscale_plate_4k(src)
    lin0 = srgb_to_linear(srgb4)
    lum0 = luma_rgb(lin0)
    lum_macro = gaussian_approx(lum0, 20)
    lum_mid = gaussian_approx(lum0, 4)
    # dark shingle gaps and tab edges from the generated rows/tabs
    gap = smoothstep(0.16, 0.55, np.clip((lum_macro - lum0) / np.maximum(lum_macro, 0.05), 0.0, 1.0))
    edge = smoothstep(0.08, 0.40, np.clip((lum0 - lum_mid) / np.maximum(lum_mid, 0.05), 0.0, 1.0))
    # Raised lower lip of each overlapping course (sits directly above the dark gap line).
    gap_s = gaussian_approx(gap, 2)
    lip = np.clip(np.roll(gap_s, 4, axis=0) - gap_s, 0.0, 1.0)
    # 4K mineral granules (fine and mid scale, periodic) + macro weathering
    n_g1 = tileable_noise(TARGET_RES, 1024, seed=501)
    n_g2 = tileable_noise(TARGET_RES, 512, seed=502)
    n_macro = tileable_noise(TARGET_RES, 24, seed=503)
    granules = smoothstep(0.60, 0.94, n_g1) * (0.6 + 0.4 * n_g2)
    srgb4 = np.clip(
        srgb4
        * (1.0 + (n_g1 - 0.5) * 0.14 + (n_g2 - 0.5) * 0.08 + (n_macro - 0.5) * 0.09
           - gap * 0.18 - edge * 0.06 + lip * 0.05)[..., None],
        0.0,
        1.0,
    )
    lin, alb_srgb = calibrate_linear_albedo(srgb4, lo=0.035, hi=0.60)
    lum = luma_rgb(lin)
    # Strong visible course steps: dark gap trough, raised lip above it, cut tab edges, granular tooth.
    h_macro = gaussian_approx(lum - gap * 0.36 + lip * 0.10, 11)
    h_mid = gaussian_approx(lum - gap * 0.34 - edge * 0.05 + lip * 0.16, 2)
    h_micro = lum + (n_g1 - 0.5) * 0.11 + (n_g2 - 0.5) * 0.05 + granules * 0.08 - gap * 0.22 + lip * 0.10
    normal = height_to_normal_gl(h_macro, h_mid, h_micro, 18.0, 16.0, 5.4, max_s=1.95)
    ao = np.clip(1.0 - 0.62 * gap - 0.16 * edge - 0.05 * granules, 0.34, 1.0)
    rough = np.clip(0.84 + 0.07 * (n_g2 - 0.5) + 0.06 * gap + 0.04 * (n_macro - 0.5) - 0.03 * granules, 0.74, 0.96)
    metal = np.zeros_like(ao, dtype=np.float32)
    return alb_srgb, normal, np.stack([ao, rough, metal], axis=-1)


def bake_standing_seam_metal(src: np.ndarray):
    srgb4 = upscale_plate_4k(src)
    lin0 = srgb_to_linear(srgb4)
    lum0 = luma_rgb(lin0)
    lum_macro = gaussian_approx(lum0, 24)
    lum_mid = gaussian_approx(lum0, 4)
    # raised seams and weathering streaks
    seam = smoothstep(0.18, 0.52, np.clip(np.abs(lum0 - lum_macro) / np.maximum(lum_macro, 0.05), 0.0, 1.0))
    gaps = smoothstep(0.12, 0.42, np.clip((lum_macro - lum0) / np.maximum(lum_macro, 0.05), 0.0, 1.0))
    n_fine = tileable_noise(TARGET_RES, 1024, seed=511)
    n_streak = tileable_noise(TARGET_RES, 64, seed=512)
    n_macro = tileable_noise(TARGET_RES, 12, seed=513)
    # fine brushed directionality (stretch horizontally a little via long-period vertical noise)
    streak = box_blur_2d(n_streak, 32, True, False)
    srgb4 = np.clip(srgb4 * (1.0 + (n_fine - 0.5) * 0.055 + (streak - 0.5) * 0.07 + (n_macro - 0.5) * 0.08 - gaps * 0.06)[..., None], 0.0, 1.0)
    lin, alb_srgb = calibrate_linear_albedo(srgb4, lo=0.045, hi=0.62)
    lum = luma_rgb(lin)
    # Seams have crisp raised ridges: add geometric seam relief from dark-to-light transition
    seam_relief = np.clip((lum0 - lum_macro) / np.maximum(lum_macro, 0.05), -0.35, 0.35)
    h_macro = gaussian_approx(lum + seam_relief * 0.14, 14)
    h_mid = gaussian_approx(lum + seam_relief * 0.22, 3)
    h_micro = lum + (n_fine - 0.5) * 0.028 + (streak - 0.5) * 0.024 + seam_relief * 0.12
    normal = height_to_normal_gl(h_macro, h_mid, h_micro, 15.0, 12.0, 5.6)
    # oxidized/dusty zones rougher; seam ribs slightly rougher, sheet metal mostly smooth
    dust = smoothstep(0.45, 0.82, n_macro * 0.6 + streak * 0.4)
    ao = np.clip(1.0 - 0.38 * gaps - 0.16 * dust, 0.55, 1.0)
    rough = np.clip(0.36 + 0.16 * dust + 0.10 * seam + 0.07 * (n_fine - 0.5), 0.24, 0.66)
    metal = np.clip(0.95 - 0.25 * dust - 0.20 * seam, 0.55, 0.98)
    return alb_srgb, normal, np.stack([ao, rough, metal], axis=-1)


def bake_membrane_roof(src: np.ndarray):
    """Seamless fine TPO/EPDM embossed membrane: no baked sheet seams, no tile-scale clouds."""
    srgb4 = upscale_plate_4k(src)
    lin0 = srgb_to_linear(srgb4)
    lum0 = luma_rgb(lin0)
    # Remove any residual broad tone drift so the tile repeats invisibly; keep fine mottling.
    lum_low = gaussian_approx(lum0, 180)
    mean_low = max(float(lum_low.mean()), 1e-4)
    srgb4 = np.clip(srgb4 * (mean_low / np.maximum(lum_low, 0.02))[..., None] ** 0.72, 0.0, 1.0)
    # 4K embossed orange-peel grain (fine + mid) + sparse light scuffs / dust / aging mottle
    n_e1 = tileable_noise(TARGET_RES, 1024, seed=522)
    n_e2 = tileable_noise(TARGET_RES, 512, seed=523)
    n_e3 = tileable_noise(TARGET_RES, 128, seed=524)
    n_macro = tileable_noise(TARGET_RES, 28, seed=525)
    peb = (n_e1 - 0.5) * 0.55 + (n_e2 - 0.5) * 0.45
    scuff = smoothstep(0.70, 0.94, n_e3) * (0.55 + 0.45 * n_macro)
    dust = smoothstep(0.58, 0.88, n_e2) * smoothstep(0.35, 0.75, n_macro)
    srgb4 = np.clip(
        srgb4
        * (1.0 + peb * 0.05 + (n_e3 - 0.5) * 0.022 + (n_macro - 0.5) * 0.028
           - scuff * 0.018 - dust * 0.028)[..., None],
        0.0,
        1.0,
    )
    lin, alb_srgb = calibrate_linear_albedo(srgb4, lo=0.10, hi=0.86)
    lum = luma_rgb(lin)
    h_macro = gaussian_approx(lum + (n_macro - 0.5) * 0.02, 18)
    h_mid = gaussian_approx(lum + peb * 0.035 + (n_macro - 0.5) * 0.02, 3)
    h_micro = lum + peb * 0.065 + (n_e3 - 0.5) * 0.02
    normal = height_to_normal_gl(h_macro, h_mid, h_micro, 2.6, 5.4, 5.2, max_s=1.1)
    ao = np.clip(1.0 - 0.06 * smoothstep(0.64, 0.92, n_e1) - 0.05 * scuff - 0.04 * dust, 0.82, 1.0)
    rough = np.clip(0.84 + 0.06 * (n_e3 - 0.5) + 0.05 * (n_e2 - 0.5) + 0.04 * dust - 0.025 * scuff, 0.74, 0.94)
    metal = np.zeros_like(ao, dtype=np.float32)
    return alb_srgb, normal, np.stack([ao, rough, metal], axis=-1)


def bake_clay_tile(src: np.ndarray):
    srgb4 = upscale_plate_4k(src)
    lin0 = srgb_to_linear(srgb4)
    lum0 = luma_rgb(lin0)
    lum_macro = gaussian_approx(lum0, 18)
    lum_mid = gaussian_approx(lum0, 4)
    gap = smoothstep(0.14, 0.50, np.clip((lum_macro - lum0) / np.maximum(lum_macro, 0.06), 0.0, 1.0))
    edge = smoothstep(0.10, 0.42, np.clip((lum0 - lum_mid) / np.maximum(lum_mid, 0.06), 0.0, 1.0))
    n_fine = tileable_noise(TARGET_RES, 1024, seed=531)
    n_mid = tileable_noise(TARGET_RES, 192, seed=532)
    n_macro = tileable_noise(TARGET_RES, 24, seed=533)
    lichen = smoothstep(0.72, 0.96, n_mid) * smoothstep(0.3, 0.7, n_macro)
    srgb4 = np.clip(srgb4 * (1.0 + (n_fine - 0.5) * 0.06 + (n_macro - 0.5) * 0.08 - gap * 0.14)[..., None] + lichen[..., None] * np.array([0.06, 0.075, 0.055], dtype=np.float32), 0.0, 1.0)
    lin, alb_srgb = calibrate_linear_albedo(srgb4, lo=0.04, hi=0.66)
    lum = luma_rgb(lin)
    h_macro = gaussian_approx(lum - gap * 0.22, 12)
    h_mid = gaussian_approx(lum - gap * 0.28 - edge * 0.04, 3)
    h_micro = lum + (n_fine - 0.5) * 0.06 + (n_mid - 0.5) * 0.04 - gap * 0.14
    normal = height_to_normal_gl(h_macro, h_mid, h_micro, 15.0, 12.0, 6.2)
    ao = np.clip(1.0 - 0.58 * gap - 0.14 * edge - 0.10 * lichen, 0.38, 1.0)
    rough = np.clip(0.78 + 0.08 * (n_mid - 0.5) + 0.08 * gap + 0.06 * lichen + 0.03 * (n_fine - 0.5), 0.64, 0.94)
    metal = np.zeros_like(ao, dtype=np.float32)
    return alb_srgb, normal, np.stack([ao, rough, metal], axis=-1)


BAKERS = {
    "composition-shingle": bake_composition_shingle,
    "standing-seam-metal": bake_standing_seam_metal,
    "membrane-roof": bake_membrane_roof,
    "clay-tile": bake_clay_tile,
}


def save_baseline_jpg(arr_f32: np.ndarray, path: Path, quality: int = 91) -> tuple[str, int]:
    u8 = np.clip(np.round(arr_f32 * 255.0), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8, mode="RGB").save(path, format="JPEG", quality=quality, subsampling=0, progressive=False, optimize=True)
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), len(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bake 4K PBR texture sets for roofs.")
    parser.add_argument("--src-dir", type=Path, default=DEFAULT_SRC_SUBDIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    tex_dir = args.out_dir / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    source_desc = (
        "AI-generated orthographic roof plates (opencode/muse-image-2.0, 1600x1600) "
        "+ deterministic 4K PBR baker (up-scaled, tileable, multi-scale normal/ORM synthesis)"
    )
    licence = "Owner-held AI-generated asset (not a scanned CC0 set); see THIRD_PARTY_NOTICES.md"
    generated_by = "scripts/assets/bake_roof_pbr4k.py"
    provenance_sets = []

    for name, cfg in SOURCE_PLATES.items():
        src_path = args.src_dir / cfg["file"]
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing input plate: {src_path}")
        plate_img = Image.open(src_path).convert("RGB")
        plate_w, plate_h = plate_img.size
        plate_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
        src_srgb = np.asarray(plate_img, dtype=np.float32) / 255.0
        alb_srgb, normal, orm = BAKERS[name](src_srgb)
        lin_chk = srgb_to_linear(alb_srgb)
        seam_x = float(np.abs(alb_srgb[:, 0] - alb_srgb[:, -1]).mean())
        seam_y = float(np.abs(alb_srgb[0, :] - alb_srgb[-1, :]).mean())
        adj_x = float(np.abs(alb_srgb[:, 100] - alb_srgb[:, 101]).mean())
        adj_y = float(np.abs(alb_srgb[100, :] - alb_srgb[101, :]).mean())
        print(
            f"[{name}] lin=[{lin_chk.min():.3f}, {lin_chk.mean():.3f}, {lin_chk.max():.3f}] "
            f"AO=[{orm[...,0].min():.2f},{orm[...,0].max():.2f}] "
            f"R=[{orm[...,1].min():.2f},{orm[...,1].max():.2f}] "
            f"M=[{orm[...,2].min():.2f},{orm[...,2].max():.2f}] "
            f"seam=({seam_x:.4f}/{adj_x:.4f}, {seam_y:.4f}/{adj_y:.4f})"
        )
        entry_maps = {}
        for role, arr, qual in [("albedo", alb_srgb, 90), ("normal", normal, 88), ("orm", orm, 87)]:
            out_path = tex_dir / f"{name}_{role}.jpg"
            sha, nbytes = save_baseline_jpg(arr, out_path, quality=qual)
            rel_path = out_path.relative_to(REPO_ROOT).as_posix()
            entry_maps[role] = {
                "url": "/" + rel_path.removeprefix("public/"),
                "path": rel_path,
                "sha256": sha,
                "bytes": nbytes,
                "width": TARGET_RES,
                "height": TARGET_RES,
                "source": source_desc,
                "licence": licence,
                "generatedBy": generated_by,
            }
        provenance_sets.append(
            {
                "name": name,
                "material_key": cfg["material_key"],
                "ai_generated": True,
                "generator_tool": "opencode/muse-image-2.0",
                "plate_file": f"external/roof-plates/{cfg['file']}",
                "plate_sha256": plate_sha,
                "plate_width": plate_w,
                "plate_height": plate_h,
                "tile_m": cfg["tile_m"],
                "tile_x": cfg["tile_x"],
                "tile_y": cfg["tile_y"],
                "fallback_rough_u8": cfg["fallback_rough_u8"],
                "fallback_metal_u8": cfg["fallback_metal_u8"],
                "albedo": entry_maps["albedo"],
                "normal": entry_maps["normal"],
                "orm": entry_maps["orm"],
            }
        )

    prov = {
        "schema": "eo-roof-pbr4k-provenance-v1",
        "ai_generated": True,
        "generator_tool": "opencode/muse-image-2.0",
        "source": source_desc,
        "source_plates": "external/roof-plates/ (AI-generated, git-ignored; not committed)",
        "licence": licence,
        "generatedBy": generated_by,
        "width": TARGET_RES,
        "height": TARGET_RES,
        "sets": provenance_sets,
    }
    prov_path = args.out_dir / "roof-pbr4k.provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {prov_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

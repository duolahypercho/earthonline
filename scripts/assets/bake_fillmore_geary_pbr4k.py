#!/usr/bin/env python3
"""Deterministic 4K (4096x4096) PBR texture baker and provenance generator for
Fillmore Street / Geary Expressway landmark materials.

Bakes seamless/calibrated 4096x4096 baseline JPEG triplets:
  - <name>_albedo.jpg  (sRGB, linear reflectance calibrated inside [0.04, 0.82])
  - <name>_normal.jpg  (OpenGL +Y tangent-space normal [R=dX, G=+dY, B=Z])
  - <name>_orm.jpg     ([R=AO, G=roughness, B=metalness], calibrated per substrate)

Sets produced under public/assets/landmarks/fillmore-geary/textures/:
  1. geary-concrete      (cast-in-place retaining wall concrete, XY-seamless)
  2. geary-asphalt       (expressway asphalt with rubberized tar cracks, XY-seamless)
  3. fillmore-blue-glass (Fillmore St laminated blue glass + steel mullions, X-seamless)
  4. geary-aged-sign     (coastal weathered micro-prismatic sign sheeting wear)

Also emits:
  public/assets/landmarks/fillmore-geary/fillmore-geary-pbr4k.provenance.json

Usage:
  uv run --with pillow --with numpy python3 scripts/assets/bake_fillmore_geary_pbr4k.py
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
DEFAULT_SRC_DIR = Path(
    "/Users/ziwenxu/.gemini/antigravity/brain/fd616a32-7051-43c5-9146-4dc709beff2b"
)
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "public/assets/landmarks/fillmore-geary"

SOURCE_PLATES = {
    "geary-concrete": {
        "file": "geary_retaining_concrete_albedo_1797207046201.jpg",
        "material_key": "fillmore-geary-uv/geary-concrete",
        "tile_x": True,
        "tile_y": True,
        "fallback_rough_u8": 209,
        "fallback_metal_u8": 0,
    },
    "geary-asphalt": {
        "file": "geary_expressway_asphalt_albedo_1797207052311.jpg",
        "material_key": "fillmore-geary-uv/geary-asphalt",
        "tile_x": True,
        "tile_y": True,
        "fallback_rough_u8": 198,
        "fallback_metal_u8": 0,
    },
    "fillmore-blue-glass": {
        "file": "fillmore_blue_glass_albedo_1797207095363.jpg",
        "material_key": "fillmore-geary-uv/fillmore-blue-glass",
        "tile_x": True,
        "tile_y": False,
        "fallback_rough_u8": 28,
        "fallback_metal_u8": 0,
    },
    "geary-aged-sign": {
        "file": "geary_aged_sign_weather_albedo_1797207063009.jpg",
        "material_key": "fillmore-geary-uv/geary-aged-sign",
        "tile_x": False,
        "tile_y": False,
        "fallback_rough_u8": 102,
        "fallback_metal_u8": 0,
    },
    "fillmore-bridge-deck": {
        "file": "nb_bridge_deck_concrete_1797362038467.jpg",
        "material_key": "fillmore-geary-uv/fillmore-bridge-deck",
        "tile_x": True,
        "tile_y": True,
        "fallback_rough_u8": 204,
        "fallback_metal_u8": 0,
    },
    "sf-sidewalk-concrete": {
        "file": "nb_sf_sidewalk_concrete_1797362039337.jpg",
        "material_key": "fillmore-geary-uv/sf-sidewalk-concrete",
        "tile_x": True,
        "tile_y": True,
        "fallback_rough_u8": 212,
        "fallback_metal_u8": 0,
    },
    "ada-tactile-dome": {
        "file": "nb_ada_tactile_dome_1797362039795.jpg",
        "material_key": "fillmore-geary-uv/ada-tactile-dome",
        "tile_x": True,
        "tile_y": True,
        "fallback_rough_u8": 138,
        "fallback_metal_u8": 0,
    },
    "sf-parking-asphalt": {
        "file": "nb_parking_asphalt_v2_1797362053204.jpg",
        "material_key": "fillmore-geary-uv/sf-parking-asphalt",
        "tile_x": True,
        "tile_y": True,
        "fallback_rough_u8": 200,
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


def box_blur_2d(
    img: np.ndarray, radius: int, wrap_x: bool = True, wrap_y: bool = True
) -> np.ndarray:
    """Fast separable box blur using cumulative sums (exact wrap or edge pad)."""
    if radius <= 0:
        return img.copy()
    k = 2 * radius + 1
    pad_y = "wrap" if wrap_y else "edge"
    pad_x = "wrap" if wrap_x else "edge"
    # Horizontal pass
    if img.ndim == 2:
        p = np.pad(img, ((0, 0), (radius, radius)), mode=pad_x)
        cs = np.cumsum(np.pad(p, ((0, 0), (1, 0)), mode="constant"), axis=1, dtype=np.float64)
        tmp = ((cs[:, k:] - cs[:, :-k]) / k).astype(np.float32)
        p = np.pad(tmp, ((radius, radius), (0, 0)), mode=pad_y)
        cs = np.cumsum(np.pad(p, ((1, 0), (0, 0)), mode="constant"), axis=0, dtype=np.float64)
        return ((cs[k:, :] - cs[:-k, :]) / k).astype(np.float32)
    else:
        p = np.pad(img, ((0, 0), (radius, radius), (0, 0)), mode=pad_x)
        cs = np.cumsum(np.pad(p, ((0, 0), (1, 0), (0, 0)), mode="constant"), axis=1, dtype=np.float64)
        tmp = ((cs[:, k:, :] - cs[:, :-k, :]) / k).astype(np.float32)
        p = np.pad(tmp, ((radius, radius), (0, 0), (0, 0)), mode=pad_y)
        cs = np.cumsum(np.pad(p, ((1, 0), (0, 0), (0, 0)), mode="constant"), axis=0, dtype=np.float64)
        return ((cs[k:, :, :] - cs[:-k, :, :]) / k).astype(np.float32)


def gaussian_approx(
    img: np.ndarray, radius: int, wrap_x: bool = True, wrap_y: bool = True
) -> np.ndarray:
    """Two-pass separable box blur approximating a clean Gaussian kernel."""
    return box_blur_2d(box_blur_2d(img, radius, wrap_x, wrap_y), max(1, radius // 2), wrap_x, wrap_y)


def tileable_noise(res: int, freq: int, seed: int) -> np.ndarray:
    """Deterministic seamlessly tileable value noise at grid frequency `freq`."""
    rng = np.random.default_rng(seed)
    grid = rng.random((freq, freq), dtype=np.float32)
    # Bilinear smoothstep interpolation via periodic coordinates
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


def make_seamless_axis(
    arr: np.ndarray, axis: int, band_frac: float = 0.075, wrap_other: bool = True
) -> np.ndarray:
    """Eliminate edge discontinuity along `axis` without ghosting interior landmarks.

    1) Removes low-frequency opposite-border illumination drift so border means agree.
    2) Rolls half-way, performs narrow variance-preserving cosine seam blend right at
       the original boundary (keeping sharp micro-detail across the seam), and rolls back.
    """
    n = arr.shape[axis]
    band = max(12, int(round(n * band_frac)))
    # 1. Border DC illumination leveling along `axis`
    strip = max(8, band // 2)
    if axis == 1:
        left_m = arr[:, :strip, :].mean(axis=1, keepdims=True)
        right_m = arr[:, -strip:, :].mean(axis=1, keepdims=True)
        # Smooth the per-row mean difference vertically so horizontal bands stay intact
        diff = right_m - left_m
        if wrap_other:
            diff_2d = np.repeat(diff, 3, axis=1)
            diff_s = box_blur_2d(diff_2d, 16, wrap_x=False, wrap_y=True)[:, 1:2, :]
        else:
            diff_s = diff
        t = np.linspace(-0.5, 0.5, n, dtype=np.float32)[None, :, None]
        leveled = arr - diff_s * t
    else:
        top_m = arr[:strip, :, :].mean(axis=0, keepdims=True)
        bot_m = arr[-strip:, :, :].mean(axis=0, keepdims=True)
        diff = bot_m - top_m
        if wrap_other:
            diff_2d = np.repeat(diff, 3, axis=0)
            diff_s = box_blur_2d(diff_2d, 16, wrap_x=True, wrap_y=False)[1:2, :, :]
        else:
            diff_s = diff
        t = np.linspace(-0.5, 0.5, n, dtype=np.float32)[:, None, None]
        leveled = arr - diff_s * t

    # 2. Variance-preserving narrow cosine blend across the rolled border
    half = n // 2
    rolled = np.roll(leveled, half, axis=axis)
    # Build a mirrored donor across the center seam `half` so opposite sides meet continuously
    if axis == 1:
        a = rolled[:, half - band : half + band, :]
        # Smoothly blend original seam with a shifted periodic donor from the interior
        donor_l = leveled[:, : 2 * band, :]
        donor_r = leveled[:, -2 * band :, :]
        donor = 0.5 * (donor_l + donor_r)
        # Local low-frequency vs high-frequency split for variance preservation
        w = 0.5 * (1.0 - np.cos(np.linspace(0.0, 2.0 * np.pi, 2 * band, dtype=np.float32)))
        w = (w ** 1.25)[None, :, None]
        mean_a = a.mean(axis=(0, 1), keepdims=True)
        mean_d = donor.mean(axis=(0, 1), keepdims=True)
        # Preserve variance of detail across the blend weight
        norm = np.sqrt(w * w + (1.0 - w) * (1.0 - w))
        blended = (
            (1.0 - w) * mean_a
            + w * mean_d
            + ((1.0 - w) * (a - mean_a) + w * (donor - mean_d)) / np.maximum(norm, 0.5)
        )
        # Enforce exact periodic match at the exact seam center
        rolled[:, half - band : half + band, :] = blended
    else:
        a = rolled[half - band : half + band, :, :]
        donor_t = leveled[: 2 * band, :, :]
        donor_b = leveled[-2 * band :, :, :]
        donor = 0.5 * (donor_t + donor_b)
        w = 0.5 * (1.0 - np.cos(np.linspace(0.0, 2.0 * np.pi, 2 * band, dtype=np.float32)))
        w = (w ** 1.25)[:, None, None]
        mean_a = a.mean(axis=(0, 1), keepdims=True)
        mean_d = donor.mean(axis=(0, 1), keepdims=True)
        norm = np.sqrt(w * w + (1.0 - w) * (1.0 - w))
        blended = (
            (1.0 - w) * mean_a
            + w * mean_d
            + ((1.0 - w) * (a - mean_a) + w * (donor - mean_d)) / np.maximum(norm, 0.5)
        )
        rolled[half - band : half + band, :, :] = blended

    out = np.roll(rolled, -half, axis=axis)
    return np.clip(out, 0.0, 1.0)


def upscale_plate_4k(
    srgb_f32: np.ndarray, wrap_x: bool = True, wrap_y: bool = True
) -> np.ndarray:
    """Upscale 1024->4096 with wrap-aware Lanczos and subtle ring-free edge-aware clarity."""
    pad = 16
    u8 = np.clip(np.round(srgb_f32 * 255.0), 0, 255).astype(np.uint8)
    pad_y = "wrap" if wrap_y else "edge"
    pad_x = "wrap" if wrap_x else "edge"
    p = np.pad(u8, ((pad, pad), (0, 0), (0, 0)), mode=pad_y)
    p = np.pad(p, ((0, 0), (pad, pad), (0, 0)), mode=pad_x)
    scale = TARGET_RES // srgb_f32.shape[0]
    im = Image.fromarray(p, mode="RGB")
    up = im.resize(
        (p.shape[1] * scale, p.shape[0] * scale), resample=Image.Resampling.LANCZOS
    )
    crop = pad * scale
    arr = np.asarray(up, dtype=np.float32)[crop : crop + TARGET_RES, crop : crop + TARGET_RES] / 255.0
    # Gentle ring-free local micro-contrast recovery (clamped to avoid halos)
    blur = box_blur_2d(arr, 3, wrap_x=wrap_x, wrap_y=wrap_y)
    hp = np.clip(arr - blur, -0.06, 0.06)
    return np.clip(arr + hp * 0.28, 0.0, 1.0)


def calibrate_linear_albedo(
    srgb_f32: np.ndarray, lo: float = 0.04, hi: float = 0.82
) -> tuple[np.ndarray, np.ndarray]:
    """Soft-knee calibrate linear reflectance strictly inside [lo, hi]."""
    lin = srgb_to_linear(srgb_f32)
    # Soft-lift deep shadows so dark crevices keep measurable reflectance >= lo
    # without crushing local contrast inside shadows.
    knee_lo = lo + 0.025
    below = lin < knee_lo
    lin = np.where(
        below,
        lo + (knee_lo - lo) * np.tanh(np.maximum(lin, 0.0) / max(knee_lo, 1e-6)) / np.tanh(1.0),
        lin,
    )
    # Soft-rolloff bright highlights strictly <= hi
    knee_hi = hi - 0.06
    above = lin > knee_hi
    excess = np.maximum(lin - knee_hi, 0.0)
    lin = np.where(
        above,
        knee_hi + (hi - knee_hi) * np.tanh(excess / max(1.0 - knee_hi, 1e-6)),
        lin,
    )
    lin = np.clip(lin, lo, hi).astype(np.float32)
    return lin, linear_to_srgb(lin).astype(np.float32)


def scharr_grad(
    h: np.ndarray, wrap_x: bool = True, wrap_y: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Scharr partial derivatives (dh/dx, dh/dy_img) with clean borders."""
    px = np.pad(h, ((1, 1), (1, 1)), mode="wrap" if (wrap_x and wrap_y) else "edge")
    if wrap_x and not wrap_y:
        px = np.pad(h, ((1, 1), (0, 0)), mode="edge")
        px = np.pad(px, ((0, 0), (1, 1)), mode="wrap")
    elif wrap_y and not wrap_x:
        px = np.pad(h, ((0, 0), (1, 1)), mode="edge")
        px = np.pad(px, ((1, 1), (0, 0)), mode="wrap")

    # Standard 3x3 Scharr kernel (normalized by 32)
    gx = (
        3.0 * (px[:-2, 2:] - px[:-2, :-2])
        + 10.0 * (px[1:-1, 2:] - px[1:-1, :-2])
        + 3.0 * (px[2:, 2:] - px[2:, :-2])
    ) / 32.0
    gy = (
        3.0 * (px[2:, :-2] - px[:-2, :-2])
        + 10.0 * (px[2:, 1:-1] - px[:-2, 1:-1])
        + 3.0 * (px[2:, 2:] - px[:-2, 2:])
    ) / 32.0
    return gx.astype(np.float32), gy.astype(np.float32)


def height_to_normal_gl(
    h_macro: np.ndarray,
    h_mid: np.ndarray,
    h_micro: np.ndarray,
    w_macro: float,
    w_mid: float,
    w_micro: float,
    wrap_x: bool,
    wrap_y: bool,
) -> np.ndarray:
    """Multi-scale OpenGL +Y tangent-space normal map [R=dX, G=+dY, B=Z].

    OpenGL +Y convention:
      - X runs left -> right: rising height to the right tilts normal -X (nx = -dH/dx)
      - Y_img runs top -> bottom (OpenGL +Y is UP): rising height downward tilts normal +Y (ny = +dH/dy_img)
    """
    gx0, gy0 = scharr_grad(h_macro, wrap_x, wrap_y)
    gx1, gy1 = scharr_grad(h_mid, wrap_x, wrap_y)
    gx2, gy2 = scharr_grad(h_micro, wrap_x, wrap_y)
    nx = -(w_macro * gx0 + w_mid * gx1 + w_micro * gx2)
    ny = +(w_macro * gy0 + w_mid * gy1 + w_micro * gy2)
    # Clamp slope magnitude for numerical stability and realistic grazing response
    slope2 = nx * nx + ny * ny
    max_s = 1.65
    scale = np.where(slope2 > max_s * max_s, max_s / np.sqrt(np.maximum(slope2, 1e-8)), 1.0)
    nx = nx * scale
    ny = ny * scale
    nz = np.ones_like(nx, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len
    out = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def bake_geary_concrete(src_srgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cast-in-place retaining wall concrete (XY seamless, 4K)."""
    srgb = make_seamless_axis(src_srgb, axis=0, band_frac=0.075, wrap_other=True)
    srgb = make_seamless_axis(srgb, axis=1, band_frac=0.055, wrap_other=True)
    srgb4 = upscale_plate_4k(srgb)

    # 4K fine sand-cement micro-porosity & tiny air-void pinholes (tileable)
    n_micro = tileable_noise(TARGET_RES, 512, seed=101)
    n_pore = tileable_noise(TARGET_RES, 1024, seed=102)
    n_broad = tileable_noise(TARGET_RES, 64, seed=103)
    pinholes = smoothstep(0.92, 0.995, n_pore) * (0.4 + 0.6 * n_broad)
    micro_mod = 1.0 + (n_micro - 0.5) * 0.045 - pinholes * 0.10
    srgb4 = np.clip(srgb4 * micro_mod[..., None], 0.0, 1.0)

    lin, alb_srgb = calibrate_linear_albedo(srgb4, lo=0.04, hi=0.82)
    lum = luma_rgb(lin)

    # Multi-scale crevice / tie-cone / crack / pour-joint detection
    lum_macro = gaussian_approx(lum, 24, True, True)
    lum_mid = gaussian_approx(lum, 6, True, True)
    lum_fine = gaussian_approx(lum, 2, True, True)
    # Valleys (tie cones, formwork lift joints, shrinkage cracks) are darker than neighborhood
    valley_macro = np.clip((lum_macro - lum_mid) / np.maximum(lum_macro, 0.05), 0.0, 1.0)
    valley_mid = np.clip((lum_mid - lum_fine) / np.maximum(lum_mid, 0.05), 0.0, 1.0)
    dark_cav = smoothstep(0.145, 0.055, lum)
    crevice = np.clip(
        valley_macro * 2.2 + valley_mid * 2.4 + dark_cav * 0.55 + pinholes * 0.45, 0.0, 1.0
    )

    # Height channels for OpenGL +Y normal map (deep tie-cones, pour ledges, crisp cracks, pores)
    h_macro = gaussian_approx(lum - crevice * 0.16, 12, True, True)
    h_mid = gaussian_approx(lum - valley_mid * 0.22 - valley_macro * 0.14, 3, True, True)
    h_micro = lum + (n_micro - 0.5) * 0.042 - pinholes * 0.12
    normal = height_to_normal_gl(h_macro, h_mid, h_micro, 16.0, 11.5, 6.2, True, True)

    # ORM: AO [0.45..1.0], Roughness [0.66..0.94], Metalness 0.0
    ao = np.clip(1.0 - 0.55 * (crevice ** 0.85), 0.45, 1.0)
    # Smoother on weathered slick mineral runoff streaks (slightly darker smooth vertical zones)
    # vs rougher inside aggregate pores, cracks, and dusty high-frequency zones
    rough_base = 0.78 - 0.08 * smoothstep(0.35, 0.75, n_broad) + 0.09 * (n_micro - 0.5)
    rough = np.clip(
        rough_base + 0.14 * crevice + 0.08 * pinholes - 0.06 * smoothstep(0.16, 0.28, lum_macro),
        0.66,
        0.94,
    )
    metal = np.zeros_like(ao, dtype=np.float32)
    orm = np.stack([ao, rough, metal], axis=-1)
    return alb_srgb, normal, orm


def bake_geary_asphalt(src_srgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expressway asphalt with rubberized tar cracks & stone aggregate (XY seamless, 4K)."""
    srgb = make_seamless_axis(src_srgb, axis=0, band_frac=0.075, wrap_other=True)
    srgb = make_seamless_axis(srgb, axis=1, band_frac=0.075, wrap_other=True)
    srgb4 = upscale_plate_4k(srgb)

    lin0 = srgb_to_linear(srgb4)
    lum0 = luma_rgb(lin0)
    lum_macro = gaussian_approx(lum0, 22, True, True)
    lum_mid = gaussian_approx(lum0, 5, True, True)

    # Detect rubberized sealed tar cracks (dark continuous troughs below local asphalt mean)
    crack_val = np.clip((lum_macro - lum0) / np.maximum(lum_macro, 0.04), 0.0, 1.0)
    tar_crack = smoothstep(0.24, 0.62, crack_val + smoothstep(0.085, 0.042, lum0) * 0.48)

    # 4K fine crushed basalt/quartz mineral aggregate flecks (masked out inside tar cracks!)
    n_agg1 = tileable_noise(TARGET_RES, 1024, seed=201)
    n_agg2 = tileable_noise(TARGET_RES, 512, seed=202)
    n_wear = tileable_noise(TARGET_RES, 48, seed=203)
    agg_spark = smoothstep(0.68, 0.96, n_agg1) * (1.0 - tar_crack)
    agg_pore = smoothstep(0.84, 0.98, 1.0 - n_agg1) * (1.0 - tar_crack)
    micro_mod = 1.0 + (n_agg2 - 0.5) * 0.065 + agg_spark * 0.11 - agg_pore * 0.12
    srgb4 = np.clip(srgb4 * micro_mod[..., None], 0.0, 1.0)

    lin, alb_srgb = calibrate_linear_albedo(srgb4, lo=0.04, hi=0.82)
    lum = luma_rgb(lin)

    # Aggregate pebble tops (bright micro peaks above local neighborhood)
    pebble_top = np.clip((lum - lum_mid) / np.maximum(lum_mid, 0.04), 0.0, 1.0)
    pebble_top = smoothstep(0.10, 0.45, pebble_top + agg_spark * 0.45) * (1.0 - tar_crack)

    # Multi-scale height: deep crack trenches + crisp raised aggregate stone tops + binder pores
    h_macro = gaussian_approx(lum - tar_crack * 0.28, 12, True, True)
    h_mid = gaussian_approx(lum - tar_crack * 0.30 + pebble_top * 0.09, 3, True, True)
    h_micro = lum + (n_agg1 - 0.5) * 0.068 + agg_spark * 0.060 - agg_pore * 0.072 - tar_crack * 0.16
    normal = height_to_normal_gl(h_macro, h_mid, h_micro, 15.0, 11.5, 6.8, True, True)

    # ORM: AO [0.40..1.0], Roughness [0.46..0.92], Metalness 0.0
    ao = np.clip(1.0 - 0.58 * tar_crack - 0.16 * agg_pore - 0.10 * smoothstep(0.11, 0.05, lum), 0.40, 1.0)
    # Rubberized tar crack sealant ribbons (~0.46..0.54) and traffic-worn stone tops (~0.56..0.68)
    # contrast sharply against matte porous asphalt binder (~0.80..0.92)!
    rough_matrix = 0.82 + 0.08 * (n_wear - 0.5) + 0.08 * agg_pore
    rough = rough_matrix * (1.0 - 0.28 * pebble_top)
    rough = rough * (1.0 - tar_crack * 0.94) + (0.46 + 0.06 * n_agg2) * (tar_crack * 0.94)
    rough = np.clip(rough, 0.46, 0.92)
    metal = np.zeros_like(ao, dtype=np.float32)
    orm = np.stack([ao, rough, metal], axis=-1)
    return alb_srgb, normal, orm


def bake_fillmore_blue_glass(src_srgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fillmore St laminated blue glass + etched lettering + dark steel mullions (X-seamless, 4K)."""
    # Horizontal-only subtle border leveling (NEVER blend vertically across the 3 distinct tiers!)
    srgb = make_seamless_axis(src_srgb, axis=1, band_frac=0.012, wrap_other=False)
    srgb4 = upscale_plate_4k(srgb, wrap_x=True, wrap_y=False)
    lin, alb_srgb = calibrate_linear_albedo(srgb4, lo=0.04, hi=0.82)

    lum = luma_rgb(lin)
    sat = lin.max(axis=-1) - lin.min(axis=-1)
    # Detect narrow dark steel seam mullions accurately (6 vertical seams + 3 horizontal seams + borders)
    y_idx = np.arange(TARGET_RES, dtype=np.float32)
    x_idx = np.arange(TARGET_RES, dtype=np.float32)
    v_centers = [0.0, 682.5, 1365.0, 2047.5, 2730.0, 3412.5, 4095.0]
    h_centers = [0.0, 1365.0, 2730.0, 4095.0]
    v_band = np.zeros(TARGET_RES, dtype=np.float32)
    for cx in v_centers:
        d = np.minimum(np.abs(x_idx - cx), TARGET_RES - np.abs(x_idx - cx))
        v_band = np.maximum(v_band, 1.0 - smoothstep(10.0, 22.0, d))
    h_band = np.zeros(TARGET_RES, dtype=np.float32)
    for cy in h_centers:
        d = np.abs(y_idx - cy)
        h_band = np.maximum(h_band, 1.0 - smoothstep(10.0, 22.0, d))
    grid_prior = np.maximum(v_band[None, :], h_band[:, None])

    # Confirm actual dark neutral mullion pixels inside the structural grid bands across all 3 tiers
    # (using sRGB luminance + perceptual blue-channel drop so bottom cobalt-blue mullions read cleanly!)
    srgb_lum = luma_rgb(srgb4)
    srgb_blue = srgb4[..., 2]
    srgb_lum_loc = gaussian_approx(srgb_lum, 20, wrap_x=True, wrap_y=False)
    srgb_blue_loc = gaussian_approx(srgb_blue, 20, wrap_x=True, wrap_y=False)
    dark_neutral = smoothstep(0.36, 0.22, srgb_lum) * (1.0 - smoothstep(0.10, 0.28, srgb4.max(axis=-1) - srgb4.min(axis=-1)))
    local_dip = np.maximum(
        smoothstep(0.035, 0.12, srgb_lum_loc - srgb_lum),
        smoothstep(0.045, 0.16, srgb_blue_loc - srgb_blue),
    )
    # Tight structural mullion center line (~14 px wide at 4K) confirmed by local drop or dark neutral tone
    v_tight = np.zeros(TARGET_RES, dtype=np.float32)
    for cx in v_centers:
        d = np.minimum(np.abs(x_idx - cx), TARGET_RES - np.abs(x_idx - cx))
        v_tight = np.maximum(v_tight, 1.0 - smoothstep(5.5, 11.5, d))
    h_tight = np.zeros(TARGET_RES, dtype=np.float32)
    for cy in h_centers:
        d = np.abs(y_idx - cy)
        h_tight = np.maximum(h_tight, 1.0 - smoothstep(5.5, 11.5, d))
    grid_tight = np.maximum(v_tight[None, :], h_tight[:, None])
    mullion_core = np.clip(
        np.maximum(grid_prior * np.maximum(dark_neutral, local_dip), grid_tight * 0.88),
        0.0,
        1.0,
    )
    mullion = smoothstep(0.28, 0.66, mullion_core)

    # Detect frosted etched text ("FILLMORE / SAN FRANCISCO / RHYTHM") and horizontal etched stripes:
    # brighter and lower-chroma than the local glass pane surround (outside mullions).
    lum_pane = gaussian_approx(lum, 24, wrap_x=True, wrap_y=False)
    sat_pane = gaussian_approx(sat, 24, wrap_x=True, wrap_y=False)
    bright_etch = smoothstep(0.012, 0.065, lum - lum_pane) * (1.0 - mullion)
    pale_etch = smoothstep(0.008, 0.050, sat_pane - sat) * (1.0 - mullion)
    etched = np.clip(bright_etch * 0.85 + pale_etch * 0.65, 0.0, 1.0)
    # Subtle micro-frosted sandblast noise on etched lines ONLY
    n_frost = tileable_noise(TARGET_RES, 1024, seed=301)
    n_wave = tileable_noise(TARGET_RES, 32, seed=302)

    # Height: recessed steel mullions + gasket channels, ultra-smooth glass with subtle laminated waviness,
    # and very subtle tactile sandblasted etched lines.
    h_macro = (1.0 - mullion * 0.85) * 0.5 + (n_wave - 0.5) * 0.018
    h_mid = gaussian_approx(1.0 - mullion * 0.90 + etched * 0.04, 3, wrap_x=True, wrap_y=False)
    h_micro = -mullion * 0.18 + etched * (n_frost - 0.5) * 0.045
    normal = height_to_normal_gl(h_macro, h_mid, h_micro, 6.2, 5.2, 2.0, wrap_x=True, wrap_y=False)

    # ORM: AO [0.78..1.0], Roughness [0.06..0.28], Metalness 0.0 glass / 0.85 steel mullions
    mullion_halo = gaussian_approx(mullion, 12, wrap_x=True, wrap_y=False)
    ao = np.clip(1.0 - 0.20 * mullion - 0.09 * mullion_halo, 0.78, 1.0)
    rough = (
        0.075
        + 0.018 * (n_wave - 0.5)
        + 0.175 * etched * (0.85 + 0.30 * n_frost)
        + 0.185 * mullion
    )
    rough = np.clip(rough, 0.06, 0.28)
    metal = np.clip(mullion * 0.85, 0.0, 0.85)
    orm = np.stack([ao, rough, metal], axis=-1)
    return alb_srgb, normal, orm


def bake_geary_aged_sign(src_srgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coastal weathered micro-prismatic sign sheeting wear map (4K)."""
    srgb4 = upscale_plate_4k(src_srgb, wrap_x=False, wrap_y=False)

    # Synthesize crisp 4K micro-prismatic retroreflective diamond honeycomb grid (~16px pitch)
    yy, xx = np.mgrid[0:TARGET_RES, 0:TARGET_RES].astype(np.float32)
    pitch = 16.0
    u_d = (xx + yy) / pitch
    v_d = (xx - yy) / pitch
    prism_cell = np.abs(np.sin(u_d * np.pi)) * np.abs(np.sin(v_d * np.pi))
    prism_edge = smoothstep(0.18, 0.0, np.minimum(np.abs(u_d - np.round(u_d)), np.abs(v_d - np.round(v_d))))

    # Deterministic razor-sharp scratched bare aluminum gouges (sparse, varied angles)
    rng = np.random.default_rng(404)
    scratches = np.zeros((TARGET_RES, TARGET_RES), dtype=np.float32)
    for _ in range(18):
        x0 = rng.uniform(0.08, 0.92) * TARGET_RES
        y0 = rng.uniform(0.08, 0.92) * TARGET_RES
        ang = rng.uniform(-0.85, 0.85) + (0.0 if rng.random() > 0.5 else np.pi * 0.5)
        length = rng.uniform(140.0, 520.0)
        half_w = rng.uniform(1.4, 3.4)
        ca, sa = np.cos(ang), np.sin(ang)
        # Bounding box update for speed
        pad = int(length * 0.6 + 16)
        ix0, ix1 = max(0, int(x0) - pad), min(TARGET_RES, int(x0) + pad)
        iy0, iy1 = max(0, int(y0) - pad), min(TARGET_RES, int(y0) + pad)
        dx = xx[iy0:iy1, ix0:ix1] - x0
        dy = yy[iy0:iy1, ix0:ix1] - y0
        along = dx * ca + dy * sa
        perp = np.abs(-dx * sa + dy * ca)
        seg = (1.0 - smoothstep(length * 0.35, length * 0.5, np.abs(along))) * (
            1.0 - smoothstep(half_w * 0.4, half_w * 1.4, perp)
        )
        scratches[iy0:iy1, ix0:ix1] = np.maximum(scratches[iy0:iy1, ix0:ix1], seg)

    n_chalk_macro = tileable_noise(TARGET_RES, 10, seed=401)
    n_chalk_mid = tileable_noise(TARGET_RES, 28, seed=403)
    n_micro = tileable_noise(TARGET_RES, 512, seed=402)
    # Apply subtle micro-prismatic sheen modulation & metallic scratch glints to albedo
    srgb4 = np.clip(
        srgb4 * (1.0 + (prism_cell - 0.40) * 0.032 - prism_edge * 0.018)[..., None]
        + scratches[..., None] * np.array([0.14, 0.145, 0.155], dtype=np.float32),
        0.0,
        1.0,
    )
    lin, alb_srgb = calibrate_linear_albedo(srgb4, lo=0.04, hi=0.82)
    lum = luma_rgb(lin)

    # Detect bolt washers (top ~ (2056, 390), bottom ~ (2000, 3745)), rust spots, and crazing/scuffs
    lum_macro = gaussian_approx(lum, 24, False, False)
    crevice = np.clip((lum_macro - lum) / np.maximum(lum_macro, 0.08), 0.0, 1.0)
    dark_mark = smoothstep(0.08, 0.36, crevice)
    rust_warm = smoothstep(0.015, 0.080, lin[..., 0] - lin[..., 2]) * smoothstep(0.40, 0.12, lum)

    # Bolt washer zones (matching exact plate features)
    r_top = np.hypot(xx - 2056.0, yy - 390.0)
    r_bot = np.hypot(xx - 2000.0, yy - 3745.0)
    bolt_ring = np.maximum(
        smoothstep(65.0, 95.0, r_top) * (1.0 - smoothstep(105.0, 138.0, r_top)),
        smoothstep(65.0, 95.0, r_bot) * (1.0 - smoothstep(105.0, 138.0, r_bot)),
    )
    bolt_edge = np.maximum(
        smoothstep(85.0, 118.0, r_top) * (1.0 - smoothstep(118.0, 145.0, r_top)),
        smoothstep(85.0, 118.0, r_bot) * (1.0 - smoothstep(118.0, 145.0, r_bot)),
    )

    # Organic broad coastal UV chalking patches & vertical drip trails (never blotchy uniform noise!)
    chalk_field = n_chalk_macro * 0.65 + n_chalk_mid * 0.35
    top_exposure = 1.0 - smoothstep(0.0, 0.85, yy / float(TARGET_RES)) * 0.45
    chalk_var = smoothstep(0.36, 0.78, chalk_field * top_exposure + 0.14)
    wear_scuff = np.clip(dark_mark * 0.75 + rust_warm * 1.2 + chalk_var * 0.50, 0.0, 1.0)

    # Height for OpenGL +Y normal map: embossed washer bevel, crazing seams, micro-prism facets, gouges
    h_macro = gaussian_approx(lum + bolt_ring * 0.18 - dark_mark * 0.14, 12, False, False)
    h_mid = gaussian_approx(lum + bolt_ring * 0.14 - dark_mark * 0.22 - scratches * 0.14, 3, False, False)
    h_micro = (
        lum * 0.75
        + prism_cell * 0.042 * (1.0 - wear_scuff * 0.65)
        - scratches * 0.18
        + (n_micro - 0.5) * 0.032 * wear_scuff
    )
    normal = height_to_normal_gl(h_macro, h_mid, h_micro, 10.5, 9.0, 5.2, False, False)

    # ORM: AO [0.55..1.0], Roughness [0.20..0.90], Metalness 0.0 sheeting / 0.75 scratched bare aluminum
    ao = np.clip(
        1.0 - 0.38 * dark_mark - 0.34 * bolt_edge - 0.28 * rust_warm - 0.18 * scratches,
        0.55,
        1.0,
    )
    # Glossy micro-prismatic sheeting (~0.20..0.30) vs chalky oxidized patches/crazing/rust (~0.62..0.90)
    # vs fresh metallic aluminum scratches (~0.24..0.32)
    rough = 0.20 + 0.08 * (1.0 - prism_cell) + 0.46 * chalk_var + 0.40 * dark_mark + 0.48 * rust_warm
    rough = rough * (1.0 - scratches * 0.88) + 0.25 * (scratches * 0.88)
    rough = np.clip(rough, 0.20, 0.90)
    metal = np.clip(np.maximum(scratches * 0.75, bolt_ring * 0.58 * (1.0 - rust_warm)), 0.0, 0.75)
    orm = np.stack([ao, rough, metal], axis=-1)
    return alb_srgb, normal, orm


def bake_fillmore_bridge_deck(src_srgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weathered medium-cool grey transversely tined SF concrete bridge roadway deck (XY seamless, 4K)."""
    srgb = make_seamless_axis(src_srgb, axis=0, band_frac=0.065, wrap_other=True)
    srgb = make_seamless_axis(srgb, axis=1, band_frac=0.065, wrap_other=True)
    srgb4 = upscale_plate_4k(srgb, wrap_x=True, wrap_y=True)

    # Fine concrete aggregate speckle + transverse tining micro-grooves (~22mm spacing across 4m tile)
    n_micro = tileable_noise(TARGET_RES, 1024, seed=501)
    n_mid = tileable_noise(TARGET_RES, 256, seed=502)
    n_broad = tileable_noise(TARGET_RES, 32, seed=503)
    yy = np.arange(TARGET_RES, dtype=np.float32)[:, None]
    tine = np.sin(yy * (2.0 * np.pi * 160.0 / float(TARGET_RES))) * 0.5 + 0.5
    micro_mod = 1.0 + (n_micro - 0.5) * 0.055 + (tine - 0.5) * 0.025 + (n_mid - 0.5) * 0.035
    srgb4 = np.clip(srgb4 * micro_mod[..., None], 0.0, 1.0)

    lin, alb_srgb = calibrate_linear_albedo(srgb4, lo=0.05, hi=0.68)
    lum = luma_rgb(lin)
    lum_macro = gaussian_approx(lum, 20, True, True)
    lum_mid = gaussian_approx(lum, 5, True, True)
    crevice = np.clip((lum_macro - lum_mid) / np.maximum(lum_macro, 0.05) * 2.2, 0.0, 1.0)
    tire_dark = smoothstep(0.24, 0.14, lum_macro)

    h_macro = gaussian_approx(lum - crevice * 0.16, 10, True, True)
    h_mid = gaussian_approx(lum - crevice * 0.20, 3, True, True)
    h_micro = lum + (n_micro - 0.5) * 0.050 + (tine - 0.5) * 0.045
    normal = height_to_normal_gl(h_macro, h_mid, h_micro, 13.0, 10.5, 6.0, True, True)

    ao = np.clip(1.0 - 0.42 * crevice - 0.06 * (1.0 - tine), 0.52, 1.0)
    # Tire-polished bands slightly smoother (0.62..0.72), raw tined concrete rougher (0.78..0.92)
    rough = np.clip(
        0.82 - 0.14 * tire_dark + 0.10 * crevice + 0.06 * (n_broad - 0.5) + 0.04 * (1.0 - tine),
        0.60,
        0.94,
    )
    metal = np.zeros_like(ao, dtype=np.float32)
    orm = np.stack([ao, rough, metal], axis=-1)
    return alb_srgb, normal, orm


def bake_sf_sidewalk_concrete(src_srgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """San Francisco broom-finished 4x4 scored concrete sidewalk & coping (XY seamless, 4K)."""
    srgb = make_seamless_axis(src_srgb, axis=0, band_frac=0.035, wrap_other=True)
    srgb = make_seamless_axis(srgb, axis=1, band_frac=0.035, wrap_other=True)
    srgb4 = upscale_plate_4k(srgb, wrap_x=True, wrap_y=True)

    n_quartz = tileable_noise(TARGET_RES, 1024, seed=601)
    n_broom = tileable_noise(TARGET_RES, 512, seed=602)
    n_patina = tileable_noise(TARGET_RES, 48, seed=603)
    # Fine horizontal broom-finish micro-striations
    broom_line = box_blur_2d(n_broom, 2, True, True)
    micro_mod = 1.0 + (n_quartz - 0.5) * 0.048 + (broom_line - 0.5) * 0.032 + (n_patina - 0.5) * 0.025
    srgb4 = np.clip(srgb4 * micro_mod[..., None], 0.0, 1.0)

    lin, alb_srgb = calibrate_linear_albedo(srgb4, lo=0.05, hi=0.76)
    lum = luma_rgb(lin)
    lum_macro = gaussian_approx(lum, 24, True, True)
    lum_mid = gaussian_approx(lum, 5, True, True)
    joint = np.clip((lum_macro - lum_mid) / np.maximum(lum_macro, 0.05) * 2.6, 0.0, 1.0)

    h_macro = gaussian_approx(lum - joint * 0.24, 10, True, True)
    h_mid = gaussian_approx(lum - joint * 0.30, 3, True, True)
    h_micro = lum + (n_quartz - 0.5) * 0.042 + (broom_line - 0.5) * 0.036
    normal = height_to_normal_gl(h_macro, h_mid, h_micro, 13.5, 11.5, 5.8, True, True)

    ao = np.clip(1.0 - 0.52 * joint, 0.45, 1.0)
    rough = np.clip(0.82 + 0.10 * joint + 0.08 * (n_patina - 0.5) + 0.05 * (n_quartz - 0.5), 0.70, 0.96)
    metal = np.zeros_like(ao, dtype=np.float32)
    orm = np.stack([ao, rough, metal], axis=-1)
    return alb_srgb, normal, orm


def bake_ada_tactile_dome(src_srgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """California Federal Safety Yellow ADA cast-in-place 12x12 truncated-dome warning pad (XY seamless, 4K)."""
    srgb = make_seamless_axis(src_srgb, axis=0, band_frac=0.020, wrap_other=True)
    srgb = make_seamless_axis(srgb, axis=1, band_frac=0.020, wrap_other=True)
    srgb4 = upscale_plate_4k(srgb, wrap_x=True, wrap_y=True)

    # Analytic 12x12 truncated-dome relief height aligned cleanly with Nano Banana's 12x12 dome grid!
    yy, xx = np.mgrid[0:TARGET_RES, 0:TARGET_RES].astype(np.float32)
    pitch = float(TARGET_RES) / 12.0
    u = ((xx % pitch) / pitch) - 0.5
    v = ((yy % pitch) / pitch) - 0.5
    r = np.hypot(u, v)
    # Truncated cone dome: flat circular top (r <= 0.145), steep beveled wall (0.145..0.245), flat field (> 0.245)
    dome_h = 1.0 - smoothstep(0.145, 0.245, r)
    dome_ring = smoothstep(0.20, 0.255, r) * (1.0 - smoothstep(0.255, 0.33, r))

    n_stipple = tileable_noise(TARGET_RES, 1024, seed=701)
    n_scuff = tileable_noise(TARGET_RES, 64, seed=702)
    # Reinforce subtle grit around dome bases + stippled anti-slip top micro-detail
    mod = 1.0 - 0.08 * dome_ring + 0.04 * dome_h + (n_stipple - 0.5) * 0.032 - 0.04 * (1.0 - dome_h) * n_scuff
    srgb4 = np.clip(srgb4 * mod[..., None], 0.0, 1.0)
    lin, alb_srgb = calibrate_linear_albedo(srgb4, lo=0.04, hi=0.78)
    lum = luma_rgb(lin)

    h_macro = gaussian_approx(dome_h * 0.72 + lum * 0.28, 8, True, True)
    h_mid = gaussian_approx(dome_h * 0.85 + lum * 0.15, 2, True, True)
    h_micro = dome_h * 0.65 + (n_stipple - 0.5) * 0.040
    normal = height_to_normal_gl(h_macro, h_mid, h_micro, 18.0, 14.0, 5.5, True, True)

    ao = np.clip(1.0 - 0.42 * dome_ring - 0.12 * (1.0 - dome_h) * n_scuff, 0.48, 1.0)
    # Slightly smoother satin worn dome tops (0.36..0.44), rougher stippled/dusty base mat (0.58..0.76)
    rough = np.clip(0.66 - 0.26 * dome_h + 0.10 * dome_ring + 0.08 * (n_scuff - 0.5), 0.34, 0.82)
    metal = np.zeros_like(ao, dtype=np.float32)
    orm = np.stack([ao, rough, metal], axis=-1)
    return alb_srgb, normal, orm


def bake_sf_parking_asphalt(src_srgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weathered San Francisco commercial surface parking-lot asphalt (XY seamless, 4K)."""
    return bake_geary_asphalt(src_srgb)


BAKERS = {
    "geary-concrete": bake_geary_concrete,
    "geary-asphalt": bake_geary_asphalt,
    "fillmore-blue-glass": bake_fillmore_blue_glass,
    "geary-aged-sign": bake_geary_aged_sign,
    "fillmore-bridge-deck": bake_fillmore_bridge_deck,
    "sf-sidewalk-concrete": bake_sf_sidewalk_concrete,
    "ada-tactile-dome": bake_ada_tactile_dome,
    "sf-parking-asphalt": bake_sf_parking_asphalt,
}


def save_baseline_jpg(arr_f32: np.ndarray, path: Path, quality: int = 93) -> tuple[str, int]:
    """Save RGB float32 [0..1] as baseline SOF0 4:4:4 JPEG (eo_assets::jpeg compatible)."""
    u8 = np.clip(np.round(arr_f32 * 255.0), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(u8, mode="RGB")
    im.save(
        path,
        format="JPEG",
        quality=quality,
        subsampling=0,
        progressive=False,
        optimize=True,
    )
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), len(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bake 4K PBR texture sets for Fillmore/Geary.")
    parser.add_argument("--src-dir", type=Path, default=DEFAULT_SRC_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    tex_dir = args.out_dir / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    provenance_sets = []
    source_desc = "Nano Banana orthographic plate + deterministic Sobel/multi-scale PBR baker"
    licence = "CC0-1.0 / project-original"
    generated_by = "scripts/assets/bake_fillmore_geary_pbr4k.py"

    for name, cfg in SOURCE_PLATES.items():
        src_path = args.src_dir / cfg["file"]
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing input plate: {src_path}")
        src_im = Image.open(src_path).convert("RGB")
        src_srgb = np.asarray(src_im, dtype=np.float32) / 255.0

        alb_srgb, normal, orm = BAKERS[name](src_srgb)

        # Sanity verification (compare border delta against typical interior 1-px neighbor delta)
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
            f"Nmean=({normal[...,0].mean():.3f},{normal[...,1].mean():.3f},{normal[...,2].mean():.3f}) "
            f"seam=({seam_x:.4f}/{adj_x:.4f}, {seam_y:.4f}/{adj_y:.4f})"
        )

        entry_maps = {}
        for role, arr, qual in [
            ("albedo", alb_srgb, 91),
            ("normal", normal, 90),
            ("orm", orm, 89),
        ]:
            fname = f"{name}_{role}.jpg"
            out_path = tex_dir / fname
            sha, nbytes = save_baseline_jpg(arr, out_path, quality=qual)
            rel_path = out_path.relative_to(REPO_ROOT).as_posix()
            url = "/" + rel_path.removeprefix("public/")
            entry_maps[role] = {
                "url": url,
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
        "schema": "eo-fillmore-geary-pbr4k-provenance-v1",
        "source": source_desc,
        "licence": licence,
        "generatedBy": generated_by,
        "width": TARGET_RES,
        "height": TARGET_RES,
        "sets": provenance_sets,
    }
    prov_path = args.out_dir / "fillmore-geary-pbr4k.provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {prov_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

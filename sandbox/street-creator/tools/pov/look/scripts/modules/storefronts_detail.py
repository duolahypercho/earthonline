"""Stage 2 San Francisco Commercial Storefronts, Awnings, Entryways, Stoops & Garage Doors.

Drop-in Blender 5.3 Cycles module owned by @storefronts for @arch (`buildings_stage2.py`).

Design & Photorealism Contracts:
- 100% closed, watertight 2-manifold architectural geometry on EVERY emitted sub-component
  (zero open non-manifold holes, zero backface-culled single-sided awnings/slabs, finite UV0,
  verified outward CCW normals, smooth normals on curved awnings/cylindrical hardware/handrails).
- Recessed commercial storefronts with genuine warm interior depth (2.5-3.5 m):
  * Stepped aluminum/wood mullions, transom bars, tiled/paneled bulkheads, projecting sills
  * Clearcoat Fresnel architectural glass (`roughness 0.055-0.068`, backfacing transparent exit)
  * Restrained dim-warm interior room enclosures (textured back-wall, counters, mid-depth
    parallax dividers, stocked rear shelves, localized 2900K hanging pendant globes — NEVER
    pitch-black voids and NEVER glowing neon boxes!)
  * Splayed/rectangular recessed commercial entry alcoves with vintage SF mosaic tile thresholds,
    coir doormats, vestibule downlights, full-glass doors & 3D stainless steel push-bars
- Weathered matte SF awnings & non-logo fascia signboards (`>= edge_hi_z + 2.55 m`):
  * Sloped shed canvas, 8-segment curved bullnose canvas, and cantilevered steel marquees
  * Muted SF palette (burgundy, forest green, navy, charcoal, faded ochre + classic muted stripes)
  * Matte woven canvas PBR (`roughness 0.85-0.92`, sheen, weave bump, top sun-fade & hem grime)
  * Visible underside tubular steel support frames & blank weathered fascia boards + gooseneck lamps
  * ZERO real business logos, ZERO legible brand names, ZERO Google imagery!
- Residential stoops, recessed entryways & paneled SF garage doors:
  * Molded entry portals, recessed vestibules (auto-deepening when flush with sidewalk),
    6-panel/glazed wood front doors, antique-brass handles, mail slots/mailbox clusters,
    intercom/buzzer plates, and subtle non-identifying house-number plaques
  * Concrete & painted-wood SF entry steps strictly grounded to `street_bvh` across left/center/right
    corners with deep buried skirts (`>= 0.85 m` below lowest terrain), overhanging tread nosings,
    stepped cheek walls, and complete welded tubular-steel/wrought-iron handrails
  * Strict hillside garage site validator (`<= 10.5%` apron grade, `<= 0.14 m` cross-slope & drop,
    `>= 3.2 m` edge / `>= 4.2 m` 3D separation from stoops), recessed 4x3 paneled carriage garage
    doors with upper glass lites, EPDM rubber bottom seal, carriage hardware, and flush
    terrain-conforming concrete driveway aprons with buried curb skirts
- Strict texture budget & provenance:
  * CC0 external textures ONLY via `pbr_materials`/`asset_catalog` at `<= 2K` (`allow_4k=False`),
    strictly reusing packs already logged in `look/PROVENANCE.md`
  * Generated procedural non-brand textures cached in `look/work/storefront_tex/` at `<= 1K`.
"""

from __future__ import annotations

import math
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Vector

_MODULES_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _MODULES_DIR.parent
_LOOK_ROOT = _SCRIPTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import asset_catalog as cat
import pbr_materials as pbr

DEFAULT_TEX_DIR = _LOOK_ROOT / "work" / "storefront_tex"
_TEX_VERSION = "v1"


# ---------------------------------------------------------------------------
# Pure-NumPy PNG Generation Helpers (strictly <= 1K, zero PIL dependency, zero logos/text!)
# ---------------------------------------------------------------------------
def _write_png_rgba(path: Path, rgba_u8: np.ndarray) -> None:
    """Minimal dependency-free PNG writer for a numpy (H, W, 4) uint8 array."""
    h, w, _ = rgba_u8.shape
    raw_rows = b"".join(b"\x00" + rgba_u8[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw_rows, 6))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _box_blur_2d(arr: np.ndarray, radius: int, passes: int = 2) -> np.ndarray:
    """Fast separable numpy box blur for organic weathering and soft non-legible interior details."""
    if radius <= 0:
        return arr.astype(np.float32, copy=True)
    out = arr.astype(np.float32, copy=True)
    is_2d = out.ndim == 2
    if is_2d:
        out = out[:, :, None]
    k = 2 * radius + 1
    for _ in range(passes):
        pad_h = np.pad(out, ((0, 0), (radius, radius), (0, 0)), mode="edge")
        c0 = np.concatenate(
            [np.zeros((pad_h.shape[0], 1, pad_h.shape[2]), dtype=np.float32), np.cumsum(pad_h, axis=1)],
            axis=1,
        )
        out = (c0[:, k:, :] - c0[:, :-k, :]) / float(k)
        pad_v = np.pad(out, ((radius, radius), (0, 0), (0, 0)), mode="edge")
        c1 = np.concatenate(
            [np.zeros((1, pad_v.shape[1], pad_v.shape[2]), dtype=np.float32), np.cumsum(pad_v, axis=0)],
            axis=0,
        )
        out = (c1[k:, :, :] - c1[:-k, :, :]) / float(k)
    return out[:, :, 0] if is_2d else out


def _fbm_grid(h: int, w: int, seed: int, octaves: Sequence[Tuple[int, float]]) -> np.ndarray:
    """Smooth multi-scale procedural value noise on (h, w) in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    w_sum = 0.0
    yy = np.linspace(0.0, 1.0, h, endpoint=False, dtype=np.float32)
    xx = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)
    for freq, amp in octaves:
        gy = max(2, int(round(freq * h / max(h, w))))
        gx = max(2, int(round(freq * w / max(h, w))))
        grid = rng.random((gy, gx), dtype=np.float32)
        yi = yy * gy
        xi = xx * gx
        y0 = np.floor(yi).astype(np.int32) % gy
        x0 = np.floor(xi).astype(np.int32) % gx
        y1 = (y0 + 1) % gy
        x1 = (x0 + 1) % gx
        fy = (yi - np.floor(yi))[:, None]
        fx = (xi - np.floor(xi))[None, :]
        sy = fy * fy * (3.0 - 2.0 * fy)
        sx = fx * fx * (3.0 - 2.0 * fx)
        v00 = grid[y0[:, None], x0[None, :]]
        v10 = grid[y0[:, None], x1[None, :]]
        v01 = grid[y1[:, None], x0[None, :]]
        v11 = grid[y1[:, None], x1[None, :]]
        interp = (v00 * (1.0 - sx) + v10 * sx) * (1.0 - sy) + (v01 * (1.0 - sx) + v11 * sx) * sy
        acc += interp * amp
        w_sum += amp
    return np.clip(acc / max(w_sum, 1e-6), 0.0, 1.0)


def _save_rgb_float(path: Path, rgb: np.ndarray) -> None:
    rgb_u8 = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
    alpha = np.full((rgb_u8.shape[0], rgb_u8.shape[1], 1), 255, dtype=np.uint8)
    _write_png_rgba(path, np.concatenate([rgb_u8, alpha], axis=2))


def _gen_awning_textures(tex_dir: Path) -> Dict[str, Path]:
    """Generate muted weathered matte SF awning canvas textures + weave bump (all 512x512)."""
    W, H = 512, 512
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / float(W)
    v = 1.0 - (yy / float(H))  # v=1 top edge near building, v=0 bottom valance edge

    # Shared realistic canvas cross-weave & stitched vertical panel seam height map
    warp = 0.5 + 0.5 * np.sin(xx * (2.0 * math.pi / 3.0))
    weft = 0.5 + 0.5 * np.sin(yy * (2.0 * math.pi / 3.0))
    weave = 0.55 * warp + 0.45 * weft
    pucker = _fbm_grid(H, W, 101, [(6, 0.55), (18, 0.30), (48, 0.15)])
    # Vertical stitched seams every 128 px (4 panels across width)
    seam_dist = np.abs(((u * 4.0 + 0.5) % 1.0) - 0.5)
    seam_ridge = np.exp(-((seam_dist / 0.014) ** 2))
    bump = np.clip(0.38 + 0.24 * weave + 0.20 * pucker - 0.16 * seam_ridge, 0.0, 1.0)

    out: Dict[str, Path] = {}
    bump_path = tex_dir / f"awning_weave_bump_{_TEX_VERSION}.png"
    if not (bump_path.is_file() and bump_path.stat().st_size > 2048):
        _save_rgb_float(bump_path, np.repeat(bump[:, :, None], 3, axis=2))
    out["awning_weave_bump"] = bump_path

    # Subtle coastal dust/sun-bleach on upper slope + damp rain grime near bottom hem
    dust_noise = _fbm_grid(H, W, 202, [(5, 0.5), (14, 0.3), (36, 0.2)])
    sun_fade = np.clip((v - 0.35) * 0.28, 0.0, 0.22) * (0.65 + 0.70 * dust_noise)
    hem_grime = np.clip((0.20 - v) * 1.45, 0.0, 0.24) * (0.55 + 0.85 * dust_noise)
    # Vertical rainwater streaks running down canvas slope
    rain_n = _fbm_grid(H, W, 303, [(32, 0.6), (8, 0.4)])
    rain_streaks = np.clip((rain_n - 0.55) * 0.38, 0.0, 0.16) * (1.0 - 0.4 * v)

    # Calibrated sRGB colors (muted SF street canvas — NEVER neon/candy primaries!)
    solid_specs = {
        "awning_solid_burgundy": (0.37, 0.145, 0.148),
        "awning_solid_forest": (0.145, 0.255, 0.185),
        "awning_solid_navy": (0.145, 0.195, 0.295),
        "awning_solid_charcoal": (0.215, 0.222, 0.232),
        "awning_solid_ochre": (0.43, 0.265, 0.175),
    }
    stripe_specs = {
        "awning_stripe_burgundy": ((0.36, 0.145, 0.148), (0.62, 0.59, 0.53)),
        "awning_stripe_forest": ((0.145, 0.25, 0.18), (0.61, 0.59, 0.53)),
        "awning_stripe_navy": ((0.15, 0.20, 0.29), (0.60, 0.60, 0.57)),
    }

    dust_col = np.array([0.48, 0.46, 0.42], dtype=np.float32)
    grime_col = np.array([0.11, 0.105, 0.095], dtype=np.float32)
    seam_dark = (1.0 - 0.18 * seam_ridge)[:, :, None]
    weave_mod = (0.93 + 0.14 * weave)[:, :, None]

    for key, rgb_t in solid_specs.items():
        p = tex_dir / f"{key}_{_TEX_VERSION}.png"
        out[key] = p
        if p.is_file() and p.stat().st_size > 2048:
            continue
        base = np.zeros((H, W, 3), dtype=np.float32)
        base[:, :, 0], base[:, :, 1], base[:, :, 2] = rgb_t
        img = base * weave_mod * seam_dark
        img = img * (1.0 - sun_fade[:, :, None]) + dust_col * sun_fade[:, :, None]
        img = img * (1.0 - hem_grime[:, :, None]) + grime_col * hem_grime[:, :, None]
        img = img * (1.0 - rain_streaks[:, :, None])
        _save_rgb_float(p, img)

    stripe_mask = (np.sin(u * 12.0 * 2.0 * math.pi) > 0.0).astype(np.float32)
    stripe_soft = _box_blur_2d(stripe_mask, radius=2, passes=1)[:, :, None]
    for key, (col_a, col_b) in stripe_specs.items():
        p = tex_dir / f"{key}_{_TEX_VERSION}.png"
        out[key] = p
        if p.is_file() and p.stat().st_size > 2048:
            continue
        ca = np.array(col_a, dtype=np.float32)[None, None, :]
        cb = np.array(col_b, dtype=np.float32)[None, None, :]
        base = ca * stripe_soft + cb * (1.0 - stripe_soft)
        img = base * weave_mod * seam_dark
        img = img * (1.0 - sun_fade[:, :, None] * 0.85) + dust_col * (sun_fade[:, :, None] * 0.85)
        img = img * (1.0 - hem_grime[:, :, None] * 1.15) + grime_col * (hem_grime[:, :, None] * 1.15)
        img = img * (1.0 - rain_streaks[:, :, None])
        _save_rgb_float(p, img)

    return out


def _gen_interior_textures(tex_dir: Path) -> Dict[str, Path]:
    """Generate warm dim non-brand storefront interior back-wall textures (1024x512, zero logos/text!)."""
    W, H = 1024, 512
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / float(W)
    v = 1.0 - (yy / float(H))  # v=1 ceiling, v=0 floor

    out: Dict[str, Path] = {}
    plaster_n = _fbm_grid(H, W, 404, [(6, 0.45), (20, 0.35), (64, 0.20)])

    # Natural indoor ceiling/floor shadow vignette + 3 soft warm pendant light-cone pools
    light_cones = np.zeros((H, W), dtype=np.float32)
    for cx in (0.20, 0.50, 0.80):
        dx = (u - cx) * 2.1
        dy = (v - 0.68) * 1.45
        cone = np.exp(-(dx * dx * 3.8 + dy * dy * 2.2))
        light_cones += cone
    light_cones = np.clip(light_cones, 0.0, 1.15)
    vert_falloff = 0.56 + 0.44 * np.sin(np.clip(v, 0.0, 1.0) * math.pi * 0.92)
    horiz_vig = 0.72 + 0.28 * np.sin(np.clip(u, 0.0, 1.0) * math.pi)
    warm_pool = (0.48 + 0.52 * light_cones) * vert_falloff * horiz_vig

    # 1. Warm SF Neighborhood Cafe Interior Back Wall
    p_cafe = tex_dir / f"shop_interior_cafe_{_TEX_VERSION}.png"
    out["shop_interior_cafe"] = p_cafe
    if not (p_cafe.is_file() and p_cafe.stat().st_size > 4096):
        img = np.zeros((H, W, 3), dtype=np.float32)
        # Upper muted warm plaster
        img[:, :] = np.array([0.52, 0.44, 0.35], dtype=np.float32) * (0.90 + 0.18 * plaster_n[:, :, None])
        # Subtle warm cream subway-tile mid-band (v in 0.32..0.62)
        tile_band = (v >= 0.32) & (v <= 0.62)
        grout_y = ((v * 28.0) % 1.0) < 0.08
        grout_x = (((u * 26.0 + 0.5 * np.floor(v * 28.0)) % 1.0) < 0.05)
        tile_col = np.array([0.56, 0.51, 0.44], dtype=np.float32)
        img[tile_band] = tile_col * (0.94 + 0.10 * plaster_n[tile_band, None])
        img[tile_band & (grout_y | grout_x)] *= 0.72
        # Lower dark walnut wood wainscoting (v < 0.32)
        wood_band = v < 0.32
        slats = ((u * 24.0) % 1.0) < 0.07
        img[wood_band] = np.array([0.22, 0.14, 0.095], dtype=np.float32) * (0.90 + 0.16 * plaster_n[wood_band, None])
        img[wood_band & slats] *= 0.65
        # Wood chair-rail molding at v=0.32
        img[(v >= 0.31) & (v <= 0.335)] = np.array([0.18, 0.12, 0.08], dtype=np.float32)
        # Centered dark wooden-framed menu chalkboard (abstract blurred chalk bars ONLY — zero words!)
        cb_frame = (u >= 0.31) & (u <= 0.69) & (v >= 0.52) & (v <= 0.85)
        cb_inner = (u >= 0.325) & (u <= 0.675) & (v >= 0.54) & (v <= 0.83)
        img[cb_frame] = np.array([0.20, 0.13, 0.085], dtype=np.float32)
        img[cb_inner] = np.array([0.11, 0.115, 0.12], dtype=np.float32)
        # Soft blurred chalk-line bars inside chalkboard
        chalk = np.zeros((H, W), dtype=np.float32)
        for row_v in (0.77, 0.72, 0.67, 0.62, 0.58):
            m = (np.abs(v - row_v) < 0.009) & (u >= 0.35) & (u <= 0.58)
            chalk[m] = 0.45
            m2 = (np.abs(v - row_v) < 0.008) & (u >= 0.61) & (u <= 0.65)
            chalk[m2] = 0.42
        chalk = _box_blur_2d(chalk, radius=5, passes=2)
        img += chalk[:, :, None] * np.array([0.65, 0.62, 0.55], dtype=np.float32)
        # Flanking wooden shelves with blurred ceramic mugs / bottle silhouettes
        rng = np.random.default_rng(415)
        for sh_v in (0.56, 0.72):
            for u_a, u_b in ((0.06, 0.27), (0.73, 0.94)):
                sh_m = (u >= u_a) & (u <= u_b) & (np.abs(v - sh_v) < 0.014)
                img[sh_m] = np.array([0.24, 0.16, 0.10], dtype=np.float32)
                n_obj = 6
                for k in range(n_obj):
                    if rng.random() < 0.22:
                        continue
                    ou = u_a + (k + 0.15) * (u_b - u_a) / n_obj
                    ow = rng.uniform(0.016, 0.028)
                    oh = rng.uniform(0.05, 0.10)
                    col = rng.choice(
                        [
                            (0.55, 0.50, 0.44),
                            (0.28, 0.34, 0.29),
                            (0.46, 0.26, 0.20),
                            (0.22, 0.25, 0.30),
                            (0.48, 0.38, 0.24),
                        ]
                    )
                    om = (u >= ou) & (u <= ou + ow) & (v >= sh_v + 0.014) & (v <= sh_v + 0.014 + oh)
                    img[om] = col
        # Soft depth-of-field optical softness & warm light pool modulation
        img = _box_blur_2d(img, radius=3, passes=1)
        warm_tint = np.array([1.06, 0.94, 0.78], dtype=np.float32)
        img = np.clip(img * warm_pool[:, :, None] * warm_tint * 0.76, 0.02, 0.85)
        _save_rgb_float(p_cafe, img)

    # 2. SF Neighborhood Market / Bookstore Stocked Shelving Interior
    p_mkt = tex_dir / f"shop_interior_market_{_TEX_VERSION}.png"
    out["shop_interior_market"] = p_mkt
    if not (p_mkt.is_file() and p_mkt.stat().st_size > 4096):
        img = np.zeros((H, W, 3), dtype=np.float32)
        img[:, :] = np.array([0.44, 0.39, 0.33], dtype=np.float32) * (0.90 + 0.18 * plaster_n[:, :, None])
        # Vertical bookcase/shelving dividers
        for div_u in (0.04, 0.27, 0.50, 0.73, 0.96):
            img[(np.abs(u - div_u) < 0.012) & (v >= 0.08) & (v <= 0.86)] = np.array([0.23, 0.16, 0.10], dtype=np.float32)
        rng = np.random.default_rng(519)
        palette = [
            (0.48, 0.26, 0.20),
            (0.24, 0.33, 0.27),
            (0.22, 0.28, 0.38),
            (0.54, 0.44, 0.28),
            (0.56, 0.52, 0.45),
            (0.35, 0.25, 0.22),
            (0.32, 0.34, 0.36),
            (0.45, 0.36, 0.26),
        ]
        for sh_v in (0.14, 0.30, 0.46, 0.62, 0.78):
            img[(u >= 0.04) & (u <= 0.96) & (np.abs(v - sh_v) < 0.012)] = np.array([0.26, 0.18, 0.11], dtype=np.float32)
            # Fill stocked book spines / jars / boxes across shelf bays
            cur = 0.058
            while cur < 0.935:
                if any(abs(cur - d) < 0.018 for d in (0.27, 0.50, 0.73)):
                    cur += 0.022
                    continue
                if rng.random() < 0.14:
                    cur += rng.uniform(0.015, 0.035)
                    continue
                bw = rng.uniform(0.010, 0.030)
                bh = rng.uniform(0.065, 0.125)
                col = palette[int(rng.integers(0, len(palette)))]
                shade = rng.uniform(0.75, 1.08)
                m = (u >= cur) & (u <= min(0.945, cur + bw)) & (v >= sh_v + 0.012) & (v <= sh_v + 0.012 + bh)
                img[m] = np.array(col, dtype=np.float32) * shade
                cur += bw + 0.003
        img = _box_blur_2d(img, radius=3, passes=1)
        warm_tint = np.array([1.05, 0.95, 0.80], dtype=np.float32)
        img = np.clip(img * warm_pool[:, :, None] * warm_tint * 0.74, 0.02, 0.85)
        _save_rgb_float(p_mkt, img)

    # 3. Warm Boutique / Gallery / Studio Interior Wall
    p_stu = tex_dir / f"shop_interior_studio_{_TEX_VERSION}.png"
    out["shop_interior_studio"] = p_stu
    if not (p_stu.is_file() and p_stu.stat().st_size > 4096):
        img = np.zeros((H, W, 3), dtype=np.float32)
        img[:, :] = np.array([0.55, 0.50, 0.44], dtype=np.float32) * (0.92 + 0.15 * plaster_n[:, :, None])
        # Baseboard & subtle recessed niche shadow
        img[v < 0.09] = np.array([0.28, 0.24, 0.20], dtype=np.float32)
        # 3 framed abstract minimalist prints (warm terracotta, muted bay-blue, coastal sage)
        art_specs = [
            (0.11, 0.30, (0.50, 0.32, 0.24), (0.64, 0.58, 0.50)),
            (0.40, 0.60, (0.24, 0.34, 0.42), (0.60, 0.57, 0.52)),
            (0.70, 0.89, (0.30, 0.38, 0.31), (0.63, 0.58, 0.49)),
        ]
        for ua, ub, ac1, ac2 in art_specs:
            fr = (u >= ua) & (u <= ub) & (v >= 0.38) & (v <= 0.76)
            mat_b = (u >= ua + 0.012) & (u <= ub - 0.012) & (v >= 0.40) & (v <= 0.74)
            art_in = (u >= ua + 0.032) & (u <= ub - 0.032) & (v >= 0.44) & (v <= 0.70)
            img[fr] = np.array([0.16, 0.14, 0.12], dtype=np.float32)
            img[mat_b] = np.array([0.68, 0.65, 0.60], dtype=np.float32)
            img[art_in] = np.array(ac2, dtype=np.float32)
            # Soft abstract horizon wave inside framed artwork
            hw = art_in & (v < 0.56 + 0.035 * np.sin((u - ua) * 28.0))
            img[hw] = np.array(ac1, dtype=np.float32)
        img = _box_blur_2d(img, radius=3, passes=1)
        warm_tint = np.array([1.04, 0.96, 0.84], dtype=np.float32)
        img = np.clip(img * warm_pool[:, :, None] * warm_tint * 0.76, 0.02, 0.85)
        _save_rgb_float(p_stu, img)

    return out


def _gen_menu_and_plaque_textures(tex_dir: Path) -> Dict[str, Path]:
    """Generate non-brand interior menu boards & subtle non-identifying house plaques (<= 512 px)."""
    out: Dict[str, Path] = {}

    # Menu boards (512x512, ZERO legible text/logos!)
    W, H = 512, 512
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / float(W)
    v = 1.0 - (yy / float(H))
    chalk_n = _fbm_grid(H, W, 606, [(8, 0.5), (24, 0.35), (64, 0.15)])

    p_m0 = tex_dir / f"shop_menu_board_0_{_TEX_VERSION}.png"
    out["shop_menu_board_0"] = p_m0
    if not (p_m0.is_file() and p_m0.stat().st_size > 2048):
        img = np.full((H, W, 3), (0.12, 0.125, 0.13), dtype=np.float32) * (0.85 + 0.30 * chalk_n[:, :, None])
        # Soft blurred horizontal chalk menu lines & abstract cup/bowl motif (100% illegible!)
        stroke = np.zeros((H, W), dtype=np.float32)
        # Top header bar + subtle divider
        stroke[(np.abs(v - 0.82) < 0.024) & (u >= 0.24) & (u <= 0.76)] = 0.85
        stroke[(np.abs(v - 0.75) < 0.008) & (u >= 0.15) & (u <= 0.85)] = 0.55
        # Soft blurred menu rows
        for idx_r, rv in enumerate((0.66, 0.57, 0.48, 0.39, 0.30, 0.21)):
            end_u = 0.54 + 0.14 * ((idx_r * 37) % 5) / 4.0
            stroke[(np.abs(v - rv) < 0.015) & (u >= 0.15) & (u <= end_u)] = 0.65
            stroke[(np.abs(v - rv) < 0.014) & (u >= 0.75) & (u <= 0.85)] = 0.58
        stroke = _box_blur_2d(stroke, radius=7, passes=2)
        img = np.clip(img + stroke[:, :, None] * np.array([0.56, 0.53, 0.46], dtype=np.float32), 0.0, 0.85)
        # Warm dark wood outer frame
        border = (u < 0.055) | (u > 0.945) | (v < 0.055) | (v > 0.945)
        img[border] = np.array([0.24, 0.15, 0.095], dtype=np.float32)
        _save_rgb_float(p_m0, img)

    p_m1 = tex_dir / f"shop_menu_board_1_{_TEX_VERSION}.png"
    out["shop_menu_board_1"] = p_m1
    if not (p_m1.is_file() and p_m1.stat().st_size > 2048):
        img = np.full((H, W, 3), (0.64, 0.60, 0.53), dtype=np.float32) * (0.94 + 0.12 * chalk_n[:, :, None])
        # Abstract minimalist poster blocks (terracotta arch + sage sun + blurred footer bar)
        arch = ((u - 0.50) ** 2 / 0.075 + (v - 0.52) ** 2 / 0.085 < 1.0) & (v >= 0.32)
        rect_b = (u >= 0.225) & (u <= 0.775) & (v >= 0.32) & (v <= 0.52)
        img[arch | rect_b] = np.array([0.46, 0.27, 0.20], dtype=np.float32)
        circle = ((u - 0.50) ** 2 + (v - 0.62) ** 2) < 0.018
        img[circle] = np.array([0.68, 0.57, 0.36], dtype=np.float32)
        # Blurred bottom horizontal caption strokes (illegible)
        cap = np.zeros((H, W), dtype=np.float32)
        cap[(np.abs(v - 0.21) < 0.014) & (u >= 0.26) & (u <= 0.74)] = 0.70
        cap[(np.abs(v - 0.15) < 0.010) & (u >= 0.34) & (u <= 0.66)] = 0.50
        cap = _box_blur_2d(cap, radius=6, passes=2)
        img = img * (1.0 - 0.65 * cap[:, :, None]) + np.array([0.16, 0.15, 0.14], dtype=np.float32) * (0.65 * cap[:, :, None])
        border = (u < 0.045) | (u > 0.955) | (v < 0.045) | (v > 0.955)
        img[border] = np.array([0.14, 0.13, 0.12], dtype=np.float32)
        _save_rgb_float(p_m1, img)

    # Subtle non-identifying residential house-number plaques (256x128)
    PW, PH = 256, 128
    py, px = np.mgrid[0:PH, 0:PW].astype(np.float32)
    pu = px / float(PW)
    pv = 1.0 - (py / float(PH))
    plaque_specs = [
        ("house_plaque_0", (0.11, 0.12, 0.13), (0.62, 0.56, 0.42), 3),
        ("house_plaque_1", (0.18, 0.14, 0.10), (0.68, 0.58, 0.36), 4),
        ("house_plaque_2", (0.58, 0.56, 0.51), (0.12, 0.12, 0.13), 3),
    ]
    for idx_p, (key, bg, fg, n_slots) in enumerate(plaque_specs):
        p_pl = tex_dir / f"{key}_{_TEX_VERSION}.png"
        out[key] = p_pl
        if p_pl.is_file() and p_pl.stat().st_size > 1024:
            continue
        pimg = np.full((PH, PW, 3), bg, dtype=np.float32)
        # Subtle metallic/stone border bevel
        rim = ((pu > 0.04) & (pu < 0.96) & (pv > 0.08) & (pv < 0.92)) & ~(
            (pu > 0.07) & (pu < 0.93) & (pv > 0.14) & (pv < 0.86)
        )
        pimg[rim] = np.array(fg, dtype=np.float32) * 0.72
        # Heavily blurred non-identifying vertical glyph blocks (zero readable digits!)
        gl = np.zeros((PH, PW), dtype=np.float32)
        span = 0.60
        start_u = 0.20
        slot_w = span / n_slots
        for k in range(n_slots):
            ua = start_u + k * slot_w + slot_w * 0.18
            ub = start_u + (k + 1) * slot_w - slot_w * 0.18
            gl[(pu >= ua) & (pu <= ub) & (pv >= 0.28) & (pv <= 0.72)] = 1.0
            # Small abstract notch variation
            if (idx_p + k) % 2 == 0:
                gl[(pu >= ua + slot_w * 0.18) & (pu <= ub - slot_w * 0.18) & (pv >= 0.42) & (pv <= 0.58)] = 0.25
        gl = _box_blur_2d(gl, radius=7, passes=2)
        pimg = pimg * (1.0 - gl[:, :, None] * 0.85) + np.array(fg, dtype=np.float32) * (gl[:, :, None] * 0.85)
        # Tiny corner mounting screws
        for su, sv in ((0.11, 0.50), (0.89, 0.50)):
            d2 = ((pu - su) * 2.0) ** 2 + (pv - sv) ** 2
            pimg[d2 < 0.0020] = np.array(fg, dtype=np.float32) * 0.65
        _save_rgb_float(p_pl, pimg)

    return out


def _gen_alcove_tile_textures(tex_dir: Path) -> Dict[str, Path]:
    """Generate classic weathered SF entry alcove mosaic tile thresholds (512x512)."""
    W, H = 512, 512
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / float(W)
    v = 1.0 - (yy / float(H))
    grime_n = _fbm_grid(H, W, 707, [(4, 0.45), (14, 0.35), (42, 0.20)])

    # Foot-traffic wear darkening down the center walk strip
    traffic = np.exp(-(((u - 0.5) / 0.32) ** 2)) * 0.14 * (0.65 + 0.70 * grime_n)
    out: Dict[str, Path] = {}

    # Shared tile grout bump (12x12 grid)
    gx = (u * 12.0) % 1.0
    gy = (v * 12.0) % 1.0
    grout = (gx < 0.075) | (gx > 0.925) | (gy < 0.075) | (gy > 0.925)
    ix = np.floor(u * 12.0).astype(np.int32)
    iy = np.floor(v * 12.0).astype(np.int32)
    tile_var = ((ix * 73 + iy * 131) % 19) / 19.0
    bump_arr = np.where(grout, 0.15, 0.74 + 0.14 * tile_var + 0.08 * grime_n)
    bump_arr = _box_blur_2d(bump_arr, radius=1, passes=1)
    p_tb = tex_dir / f"alcove_tile_bump_{_TEX_VERSION}.png"
    out["alcove_tile_bump"] = p_tb
    if not (p_tb.is_file() and p_tb.stat().st_size > 2048):
        _save_rgb_float(p_tb, np.repeat(bump_arr[:, :, None], 3, axis=2))

    # 1. Classic SF Hex/Square Mosaic (off-white field + dark charcoal border & subtle dot accents)
    p_hex = tex_dir / f"alcove_tile_hex_{_TEX_VERSION}.png"
    out["alcove_tile_hex"] = p_hex
    if not (p_hex.is_file() and p_hex.stat().st_size > 2048):
        border_tile = (ix == 0) | (ix == 11) | (iy == 0) | (iy == 11)
        accent_tile = ((ix % 3 == 1) & (iy % 3 == 1)) & ~border_tile
        img = np.full((H, W, 3), (0.62, 0.60, 0.55), dtype=np.float32)
        img[border_tile] = (0.17, 0.18, 0.19)
        img[accent_tile] = (0.24, 0.26, 0.27)
        img *= (0.91 + 0.14 * tile_var[:, :, None])
        img[grout] = (0.20, 0.19, 0.18)
        img *= (1.0 - traffic[:, :, None]) * (0.92 + 0.14 * grime_n[:, :, None])
        _save_rgb_float(p_hex, img)

    # 2. Classic SF Charcoal & Warm-Ivory Checkerboard Threshold Tile
    p_chk = tex_dir / f"alcove_tile_checker_{_TEX_VERSION}.png"
    out["alcove_tile_checker"] = p_chk
    if not (p_chk.is_file() and p_chk.stat().st_size > 2048):
        dark_sq = ((ix + iy) % 2) == 0
        img = np.where(
            dark_sq[:, :, None],
            np.array([0.19, 0.195, 0.205], dtype=np.float32),
            np.array([0.60, 0.57, 0.51], dtype=np.float32),
        )
        img *= (0.92 + 0.14 * tile_var[:, :, None])
        img[grout] = (0.16, 0.155, 0.15)
        img *= (1.0 - traffic[:, :, None]) * (0.92 + 0.14 * grime_n[:, :, None])
        _save_rgb_float(p_chk, img)

    # 3. Warm Mission Quarry Terracotta Threshold Tile
    p_ter = tex_dir / f"alcove_tile_terracotta_{_TEX_VERSION}.png"
    out["alcove_tile_terracotta"] = p_ter
    if not (p_ter.is_file() and p_ter.stat().st_size > 2048):
        img = np.full((H, W, 3), (0.42, 0.24, 0.175), dtype=np.float32)
        img *= (0.88 + 0.22 * tile_var[:, :, None])
        img[grout] = (0.18, 0.16, 0.14)
        img *= (1.0 - traffic[:, :, None]) * (0.90 + 0.16 * grime_n[:, :, None])
        _save_rgb_float(p_ter, img)

    return out


def _gen_fascia_sign_textures(tex_dir: Path) -> Dict[str, Path]:
    """Generate 3 crisp weathered heritage SF commercial signboard fascia textures (1024x256, ZERO logos/text!)."""
    W, H = 1024, 256
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / float(W)
    v = 1.0 - (yy / float(H))
    grain_n = _fbm_grid(H, W, 808, [(6, 0.45), (20, 0.35), (60, 0.20)])
    # Subtle overhead gooseneck lamp illumination pools along signboard width
    lamp_wash = np.zeros((H, W), dtype=np.float32)
    for lx in (0.28, 0.72):
        dx = (u - lx) * 3.0
        dy = (v - 0.78) * 1.6
        lamp_wash += np.exp(-(dx * dx * 2.8 + dy * dy * 1.9))
    lamp_wash = 0.80 + 0.28 * np.clip(lamp_wash, 0.0, 1.0)
    # Subtle upper overhang shadow + weathered dust near lower edge
    top_edge_sh = 1.0 - 0.14 * np.clip((v - 0.86) / 0.14, 0.0, 1.0)

    specs = [
        # (key, panel_srgb, border_srgb, bar_srgb, seed_id)
        ("fascia_sign_cream", (0.68, 0.64, 0.56), (0.14, 0.14, 0.15), (0.17, 0.15, 0.14), 0),
        ("fascia_sign_forest", (0.13, 0.235, 0.175), (0.64, 0.56, 0.36), (0.72, 0.68, 0.58), 1),
        ("fascia_sign_burgundy", (0.34, 0.13, 0.135), (0.66, 0.60, 0.44), (0.74, 0.70, 0.62), 2),
    ]
    out: Dict[str, Path] = {}
    for key, panel_c, border_c, bar_c, sid in specs:
        p = tex_dir / f"{key}_{_TEX_VERSION}.png"
        out[key] = p
        if p.is_file() and p.stat().st_size > 2048:
            continue
        img = np.zeros((H, W, 3), dtype=np.float32)
        img[:, :] = np.array(panel_c, dtype=np.float32) * (0.91 + 0.16 * grain_n[:, :, None])
        # Subtle vertical painted-board panel join lines
        for jx in (0.25, 0.50, 0.75):
            img[np.abs(u - jx) < 0.0022] *= 0.82
        # Crisp architectural heritage coffered signboard fascia (molded outer rail, mitered inner
        # bead frame, subtle corner diamond medallions & vertical board seams — ZERO fake-word blobs!)
        outer_m = (u < 0.016) | (u > 0.984) | (v < 0.068) | (v > 0.932)
        bevel_m = (
            ((u >= 0.016) & (u <= 0.984) & (v >= 0.068) & (v <= 0.932))
            & ~((u >= 0.025) & (u <= 0.975) & (v >= 0.110) & (v <= 0.890))
        )
        inner_p = (
            ((u >= 0.036) & (u <= 0.964) & (v >= 0.155) & (v <= 0.845))
            & ~((u >= 0.044) & (u <= 0.956) & (v >= 0.188) & (v <= 0.812))
        )
        # Subtle recessed inner architectural coffer panel (slightly deeper shade)
        coffer = (u >= 0.065) & (u <= 0.935) & (v >= 0.255) & (v <= 0.745)
        coffer_rim = (
            ((u >= 0.060) & (u <= 0.940) & (v >= 0.235) & (v <= 0.765))
            & ~coffer
        )
        img[coffer] *= 0.91
        img[coffer_rim] = img[coffer_rim] * 0.55 + np.array(border_c, dtype=np.float32) * 0.45
        img[outer_m] = np.array(border_c, dtype=np.float32) * 0.62
        img[bevel_m] = np.array(border_c, dtype=np.float32) * 0.85
        img[inner_p] = np.array(border_c, dtype=np.float32)
        # Subtle architectural diamond corner medallions + centered horizontal hairline brass/enamel rule
        for cx, cy in ((0.088, 0.50), (0.912, 0.50)):
            dm = (np.abs(u - cx) * 3.8 + np.abs(v - cy)) < 0.095
            dm_in = (np.abs(u - cx) * 3.8 + np.abs(v - cy)) < 0.055
            img[dm] = np.array(border_c, dtype=np.float32)
            img[dm_in] = np.array(panel_c, dtype=np.float32) * 0.88
        # Subtle weathered bottom water-stain & crisp top gooseneck illumination wash
        bottom_dust = np.clip((0.18 - v) * 0.85, 0.0, 0.14) * (0.55 + 0.80 * grain_n)
        img = img * (1.0 - bottom_dust[:, :, None]) + np.array([0.10, 0.095, 0.09], dtype=np.float32) * bottom_dust[:, :, None]
        img = np.clip(img * lamp_wash[:, :, None] * top_edge_sh[:, :, None], 0.03, 0.82)
        _save_rgb_float(p, img)
    return out


def ensure_storefront_textures(tex_dir: Optional[Path] = None) -> Dict[str, Path]:
    """Generate (if missing) and return paths to all <= 1K non-brand storefront textures."""
    tdir = Path(tex_dir) if tex_dir is not None else DEFAULT_TEX_DIR
    tdir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    paths.update(_gen_awning_textures(tdir))
    paths.update(_gen_interior_textures(tdir))
    paths.update(_gen_menu_and_plaque_textures(tdir))
    paths.update(_gen_alcove_tile_textures(tdir))
    paths.update(_gen_fascia_sign_textures(tdir))
    return paths


# ---------------------------------------------------------------------------
# Physically Calibrated PBR Materials (all <= 2K CC0 or <= 1K generated!)
# ---------------------------------------------------------------------------
def _new_mat(name: str):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1100, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (760, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf, out


def _build_storefront_fresnel_glass(name: str = "sf_glass_storefront:clear-glass") -> bpy.types.Material:
    """Clearcoat Fresnel storefront glazing (`roughness 0.022-0.044`, crisp street reflection + clear interior view).

    Calibrated so shadowed commercial storefronts show warm interior depth clearly through
    crisp specular glass reflections (NEVER a milky/frosted white sky-mirror sheet!).
    Supports watertight 14 mm solid glass panes via `Backfacing` transparent pass-through.
    """
    mat, nt, bsdf, out = _new_mat(name)
    nt.nodes.remove(bsdf)

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-920, -240)

    # Subtle real plate-glass waviness (softly bends reflected SF sky/trees/opposite houses!)
    n_warp = nt.nodes.new("ShaderNodeTexNoise")
    n_warp.inputs["Scale"].default_value = 0.72
    n_warp.inputs["Detail"].default_value = 1.8
    n_warp.location = (-660, -180)
    nt.links.new(geo.outputs["Position"], n_warp.inputs["Vector"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.012
    bmp.inputs["Distance"].default_value = 0.003
    bmp.location = (-400, -180)
    nt.links.new(n_warp.outputs["Fac"], bmp.inputs["Height"])

    # Crisp clean plate-glass micro-roughness (0.022 .. 0.044 -> crisp reflections, ZERO milky sky haze!)
    n_dust = nt.nodes.new("ShaderNodeTexNoise")
    n_dust.inputs["Scale"].default_value = 3.8
    n_dust.inputs["Detail"].default_value = 4.5
    n_dust.inputs["Roughness"].default_value = 0.65
    n_dust.location = (-660, -420)
    nt.links.new(geo.outputs["Position"], n_dust.inputs["Vector"])

    r_map = nt.nodes.new("ShaderNodeMapRange")
    r_map.clamp = True
    r_map.inputs["From Min"].default_value = 0.25
    r_map.inputs["From Max"].default_value = 0.78
    r_map.inputs["To Min"].default_value = 0.022
    r_map.inputs["To Max"].default_value = 0.044
    r_map.location = (-400, -420)
    nt.links.new(n_dust.outputs["Fac"], r_map.inputs["Value"])

    fres = nt.nodes.new("ShaderNodeFresnel")
    fres.inputs["IOR"].default_value = 1.48
    fres.location = (-140, 260)
    nt.links.new(bmp.outputs["Normal"], fres.inputs["Normal"])

    # Balanced Fresnel: 4.5% head-on (shows warm interior clearly!) up to 42% at oblique grazing angles
    f_clamp = nt.nodes.new("ShaderNodeMapRange")
    f_clamp.clamp = True
    f_clamp.inputs["From Min"].default_value = 0.04
    f_clamp.inputs["From Max"].default_value = 0.94
    f_clamp.inputs["To Min"].default_value = 0.045
    f_clamp.inputs["To Max"].default_value = 0.42
    f_clamp.location = (100, 260)
    nt.links.new(fres.outputs["Fac"], f_clamp.inputs["Value"])

    bsdf_trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    bsdf_trans.inputs["Color"].default_value = (0.86, 0.90, 0.91, 1.0)
    bsdf_trans.location = (100, 20)

    bsdf_gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    bsdf_gloss.distribution = "MULTI_GGX"
    bsdf_gloss.inputs["Color"].default_value = (0.78, 0.82, 0.86, 1.0)
    bsdf_gloss.location = (100, -180)
    nt.links.new(r_map.outputs["Result"], bsdf_gloss.inputs["Roughness"])
    nt.links.new(bmp.outputs["Normal"], bsdf_gloss.inputs["Normal"])

    mix_front = nt.nodes.new("ShaderNodeMixShader")
    mix_front.location = (380, 40)
    nt.links.new(f_clamp.outputs["Result"], mix_front.inputs["Fac"])
    nt.links.new(bsdf_trans.outputs["BSDF"], mix_front.inputs[1])
    nt.links.new(bsdf_gloss.outputs["BSDF"], mix_front.inputs[2])

    # Clean pass-through on backfacing exit of closed 14 mm glass box (zero TIR / double bounce!)
    exit_trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    exit_trans.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    exit_trans.location = (380, -180)

    mix_bf = nt.nodes.new("ShaderNodeMixShader")
    mix_bf.location = (620, 40)
    nt.links.new(geo.outputs["Backfacing"], mix_bf.inputs["Fac"])
    nt.links.new(mix_front.outputs["Shader"], mix_bf.inputs[1])
    nt.links.new(exit_trans.outputs["BSDF"], mix_bf.inputs[2])

    # Admit sunlight in shadow rays so interior counters/walls receive authentic daylight!
    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (620, 280)
    shadow_trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    shadow_trans.inputs["Color"].default_value = (0.92, 0.94, 0.95, 1.0)
    shadow_trans.location = (620, -180)

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (880, 40)
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
    nt.links.new(mix_bf.outputs["Shader"], mix_sh.inputs[1])
    nt.links.new(shadow_trans.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def _build_awning_fabric_mat(name: str, color_path: Path, bump_path: Path) -> bpy.types.Material:
    """Weathered matte SF canvas awning PBR (`roughness 0.85-0.92`, zero plastic gloss)."""
    mat, nt, bsdf, _ = _new_mat(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.14
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.45
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.88

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-960, 120)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-960, -240)

    img_c = pbr.load_image(color_path, "sRGB", tag_tier="1k")
    tex_c = nt.nodes.new("ShaderNodeTexImage")
    tex_c.image = img_c
    tex_c.location = (-620, 220)
    nt.links.new(tc.outputs["UV"], tex_c.inputs["Vector"])

    # World-space soft weathering variation so neighboring awnings don't look cloned
    n_w = nt.nodes.new("ShaderNodeTexNoise")
    n_w.inputs["Scale"].default_value = 0.85
    n_w.inputs["Detail"].default_value = 5.0
    n_w.location = (-620, -140)
    nt.links.new(geo.outputs["Position"], n_w.inputs["Vector"])

    w_rng = nt.nodes.new("ShaderNodeMapRange")
    w_rng.clamp = True
    w_rng.inputs["From Min"].default_value = 0.25
    w_rng.inputs["From Max"].default_value = 0.78
    w_rng.inputs["To Min"].default_value = 0.84
    w_rng.inputs["To Max"].default_value = 1.08
    w_rng.location = (-360, -100)
    nt.links.new(n_w.outputs["Fac"], w_rng.inputs["Value"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 0.55
    ao.location = (-360, 380)
    ao_rng = nt.nodes.new("ShaderNodeMapRange")
    ao_rng.clamp = True
    ao_rng.inputs["From Min"].default_value = 0.15
    ao_rng.inputs["From Max"].default_value = 0.92
    ao_rng.inputs["To Min"].default_value = 0.46
    ao_rng.inputs["To Max"].default_value = 1.0
    ao_rng.location = (-120, 380)
    nt.links.new(ao.outputs["AO"], ao_rng.inputs["Value"])

    mul1 = nt.nodes.new("ShaderNodeMix")
    mul1.data_type = "RGBA"
    mul1.blend_type = "MULTIPLY"
    mul1.inputs["Factor"].default_value = 1.0
    mul1.location = (80, 180)
    nt.links.new(tex_c.outputs["Color"], mul1.inputs["A"])
    nt.links.new(w_rng.outputs["Result"], mul1.inputs["B"])

    mul2 = nt.nodes.new("ShaderNodeMix")
    mul2.data_type = "RGBA"
    mul2.blend_type = "MULTIPLY"
    mul2.inputs["Factor"].default_value = 1.0
    mul2.location = (360, 220)
    nt.links.new(mul1.outputs["Result"], mul2.inputs["A"])
    nt.links.new(ao_rng.outputs["Result"], mul2.inputs["B"])
    nt.links.new(mul2.outputs["Result"], bsdf.inputs["Base Color"])

    # Matte fabric roughness strictly in [0.85, 0.92]
    r_rng = nt.nodes.new("ShaderNodeMapRange")
    r_rng.clamp = True
    r_rng.inputs["From Min"].default_value = 0.25
    r_rng.inputs["From Max"].default_value = 0.78
    r_rng.inputs["To Min"].default_value = 0.85
    r_rng.inputs["To Max"].default_value = 0.92
    r_rng.location = (360, -40)
    nt.links.new(n_w.outputs["Fac"], r_rng.inputs["Value"])
    nt.links.new(r_rng.outputs["Result"], bsdf.inputs["Roughness"])

    # Canvas weave + stitched seam micro-bump
    img_b = pbr.load_image(bump_path, "Non-Color", tag_tier="1k")
    tex_b = nt.nodes.new("ShaderNodeTexImage")
    tex_b.image = img_b
    tex_b.location = (-360, -340)
    nt.links.new(tc.outputs["UV"], tex_b.inputs["Vector"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.28
    bmp.inputs["Distance"].default_value = 0.005
    bmp.location = (360, -280)
    nt.links.new(tex_b.outputs["Color"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_interior_backdrop_mat(
    name: str,
    tex_path: Path,
    emission_strength: float = 3.2,
    roughness: float = 0.88,
    warm_emit_tint: Tuple[float, float, float] = (1.0, 0.85, 0.62),
) -> bpy.types.Material:
    """Warm dim commercial interior wall texture calibrated for AgX daylight exposure `-2.45`.

    Texture linear values (~0.015 dark wainscot .. ~0.22 pendant pools) x strength ~3.2 x 0.183
    yield cozy dim-warm `sRGB 0.10..0.39` indoor tones visible through glass on shadowed facades —
    NEVER pitch-black holes and NEVER glowing neon boxes!
    """
    mat, nt, bsdf, _ = _new_mat(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = 0.16

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-740, 100)
    img = pbr.load_image(tex_path, "sRGB", tag_tier="1k")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.location = (-440, 100)
    nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])

    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if "Emission Color" in bsdf.inputs and emission_strength > 0.0:
        warm_mul = nt.nodes.new("ShaderNodeMix")
        warm_mul.data_type = "RGBA"
        warm_mul.blend_type = "MULTIPLY"
        warm_mul.inputs["Factor"].default_value = 1.0
        warm_mul.inputs["B"].default_value = (*warm_emit_tint, 1.0)
        warm_mul.location = (-80, -80)
        nt.links.new(tex.outputs["Color"], warm_mul.inputs["A"])
        nt.links.new(warm_mul.outputs["Result"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def _add_subtle_warm_interior_fill(mat: bpy.types.Material, strength: float, warm_rgb: Tuple[float, float, float] = (1.0, 0.82, 0.56)) -> bpy.types.Material:
    """Attach restrained warm indoor bounce fill to interior walls/ceilings/counters so shadowed shops keep 3D depth."""
    if mat is None or not mat.use_nodes or strength <= 0.0:
        return mat
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None or "Emission Color" not in bsdf.inputs:
        return mat
    bc = bsdf.inputs["Base Color"]
    if bc.is_linked:
        src = bc.links[0].from_socket
        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        mul.inputs["B"].default_value = (*warm_rgb, 1.0)
        mul.location = (540, -180)
        nt.links.new(src, mul.inputs["A"])
        nt.links.new(mul.outputs["Result"], bsdf.inputs["Emission Color"])
    else:
        c = bc.default_value
        bsdf.inputs["Emission Color"].default_value = (c[0] * warm_rgb[0], c[1] * warm_rgb[1], c[2] * warm_rgb[2], 1.0)
    bsdf.inputs["Emission Strength"].default_value = strength
    return mat


def _build_fascia_sign_mat(name: str, tex_path: Path) -> bpy.types.Material:
    """Weathered matte heritage SF commercial signboard fascia (crisp contrast even on shadowed facades!)."""
    mat, nt, bsdf, _ = _new_mat(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.72
    bsdf.inputs["Specular IOR Level"].default_value = 0.28
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.70

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-740, 100)
    img = pbr.load_image(tex_path, "sRGB", tag_tier="1k")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.location = (-440, 140)
    nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 0.35
    ao.location = (-440, 360)
    ao_r = nt.nodes.new("ShaderNodeMapRange")
    ao_r.clamp = True
    ao_r.inputs["From Min"].default_value = 0.15
    ao_r.inputs["From Max"].default_value = 0.92
    ao_r.inputs["To Min"].default_value = 0.58
    ao_r.inputs["To Max"].default_value = 1.0
    ao_r.location = (-160, 360)
    nt.links.new(ao.outputs["AO"], ao_r.inputs["Value"])

    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    mul.location = (180, 180)
    nt.links.new(tex.outputs["Color"], mul.inputs["A"])
    nt.links.new(ao_r.outputs["Result"], mul.inputs["B"])
    nt.links.new(mul.outputs["Result"], bsdf.inputs["Base Color"])

    # Very subtle gooseneck-lit warm fill so shadowed dark-wall signboards stay readable without ever glowing!
    if "Emission Color" in bsdf.inputs:
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 0.26

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-740, -240)
    n_micro = nt.nodes.new("ShaderNodeTexNoise")
    n_micro.inputs["Scale"].default_value = 28.0
    n_micro.inputs["Detail"].default_value = 5.0
    n_micro.location = (-440, -240)
    nt.links.new(geo.outputs["Position"], n_micro.inputs["Vector"])
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.08
    bmp.inputs["Distance"].default_value = 0.004
    bmp.location = (180, -240)
    nt.links.new(n_micro.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_alcove_tile_mat(name: str, color_path: Path, bump_path: Path) -> bpy.types.Material:
    """Weathered vintage SF entry alcove mosaic tile threshold PBR (`roughness 0.54-0.78`)."""
    mat, nt, bsdf, _ = _new_mat(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.42

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-900, 100)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.15, 1.15, 1.15)
    mp.location = (-660, 100)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    img_c = pbr.load_image(color_path, "sRGB", tag_tier="1k")
    tex_c = nt.nodes.new("ShaderNodeTexImage")
    tex_c.image = img_c
    tex_c.location = (-360, 200)
    nt.links.new(mp.outputs["Vector"], tex_c.inputs["Vector"])

    img_b = pbr.load_image(bump_path, "Non-Color", tag_tier="1k")
    tex_b = nt.nodes.new("ShaderNodeTexImage")
    tex_b.image = img_b
    tex_b.location = (-360, -140)
    nt.links.new(mp.outputs["Vector"], tex_b.inputs["Vector"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 0.45
    ao.location = (-120, 380)
    ao_r = nt.nodes.new("ShaderNodeMapRange")
    ao_r.clamp = True
    ao_r.inputs["From Min"].default_value = 0.15
    ao_r.inputs["From Max"].default_value = 0.92
    ao_r.inputs["To Min"].default_value = 0.48
    ao_r.inputs["To Max"].default_value = 1.0
    ao_r.location = (120, 380)
    nt.links.new(ao.outputs["AO"], ao_r.inputs["Value"])

    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    mul.location = (400, 220)
    nt.links.new(tex_c.outputs["Color"], mul.inputs["A"])
    nt.links.new(ao_r.outputs["Result"], mul.inputs["B"])
    nt.links.new(mul.outputs["Result"], bsdf.inputs["Base Color"])

    # Grout is rougher (0.88) than glazed tile face (0.54)
    r_map = nt.nodes.new("ShaderNodeMapRange")
    r_map.clamp = True
    r_map.inputs["From Min"].default_value = 0.15
    r_map.inputs["From Max"].default_value = 0.85
    r_map.inputs["To Min"].default_value = 0.88
    r_map.inputs["To Max"].default_value = 0.54
    r_map.location = (320, -40)
    nt.links.new(tex_b.outputs["Color"], r_map.inputs["Value"])
    nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.30
    bmp.inputs["Distance"].default_value = 0.004
    bmp.location = (360, -240)
    nt.links.new(tex_b.outputs["Color"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_warm_emitter_mat(
    name: str,
    base_rgb: Tuple[float, float, float],
    emit_rgb: Tuple[float, float, float],
    strength: float,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = _new_mat(name)
    bsdf.inputs["Base Color"].default_value = (*base_rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.32
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*emit_rgb, 1.0)
        bsdf.inputs["Emission Strength"].default_value = strength
    return mat


def _build_painted_wood_mat(name: str, rgb: Tuple[float, float, float], roughness: float = 0.50) -> bpy.types.Material:
    """Weathered painted SF door/trim/fascia shader with micro-grain and crevice AO."""
    mat, nt, bsdf, _ = _new_mat(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.65

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-780, -80)
    n_var = nt.nodes.new("ShaderNodeTexNoise")
    n_var.inputs["Scale"].default_value = 0.95
    n_var.inputs["Detail"].default_value = 6.0
    n_var.inputs["Roughness"].default_value = 0.68
    n_var.location = (-520, 100)
    nt.links.new(geo.outputs["Position"], n_var.inputs["Vector"])

    v_rng = nt.nodes.new("ShaderNodeMapRange")
    v_rng.clamp = True
    v_rng.inputs["From Min"].default_value = 0.25
    v_rng.inputs["From Max"].default_value = 0.78
    v_rng.inputs["To Min"].default_value = 0.84
    v_rng.inputs["To Max"].default_value = 1.06
    v_rng.location = (-260, 120)
    nt.links.new(n_var.outputs["Fac"], v_rng.inputs["Value"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 0.40
    ao.location = (-520, 320)
    ao_rng = nt.nodes.new("ShaderNodeMapRange")
    ao_rng.clamp = True
    ao_rng.inputs["From Min"].default_value = 0.15
    ao_rng.inputs["From Max"].default_value = 0.92
    ao_rng.inputs["To Min"].default_value = 0.52
    ao_rng.inputs["To Max"].default_value = 1.0
    ao_rng.location = (-260, 320)
    nt.links.new(ao.outputs["AO"], ao_rng.inputs["Value"])

    c_rgb = nt.nodes.new("ShaderNodeRGB")
    c_rgb.outputs[0].default_value = (*rgb, 1.0)
    c_rgb.location = (-260, -60)

    mul1 = nt.nodes.new("ShaderNodeMix")
    mul1.data_type = "RGBA"
    mul1.blend_type = "MULTIPLY"
    mul1.inputs["Factor"].default_value = 1.0
    mul1.location = (40, 80)
    nt.links.new(c_rgb.outputs[0], mul1.inputs["A"])
    nt.links.new(v_rng.outputs["Result"], mul1.inputs["B"])

    mul2 = nt.nodes.new("ShaderNodeMix")
    mul2.data_type = "RGBA"
    mul2.blend_type = "MULTIPLY"
    mul2.inputs["Factor"].default_value = 1.0
    mul2.location = (320, 140)
    nt.links.new(mul1.outputs["Result"], mul2.inputs["A"])
    nt.links.new(ao_rng.outputs["Result"], mul2.inputs["B"])
    nt.links.new(mul2.outputs["Result"], bsdf.inputs["Base Color"])

    r_rng = nt.nodes.new("ShaderNodeMapRange")
    r_rng.clamp = True
    r_rng.inputs["From Min"].default_value = 0.25
    r_rng.inputs["From Max"].default_value = 0.78
    r_rng.inputs["To Min"].default_value = max(0.36, roughness - 0.08)
    r_rng.inputs["To Max"].default_value = min(0.92, roughness + 0.10)
    r_rng.location = (320, -80)
    nt.links.new(n_var.outputs["Fac"], r_rng.inputs["Value"])
    nt.links.new(r_rng.outputs["Result"], bsdf.inputs["Roughness"])

    n_micro = nt.nodes.new("ShaderNodeTexNoise")
    n_micro.inputs["Scale"].default_value = 26.0
    n_micro.inputs["Detail"].default_value = 6.0
    n_micro.location = (-520, -260)
    nt.links.new(geo.outputs["Position"], n_micro.inputs["Vector"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.09
    bmp.inputs["Distance"].default_value = 0.004
    bmp.location = (320, -280)
    nt.links.new(n_micro.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_plaque_mat(name: str, tex_path: Path) -> bpy.types.Material:
    mat, nt, bsdf, _ = _new_mat(name)
    bsdf.inputs["Metallic"].default_value = 0.25
    bsdf.inputs["Roughness"].default_value = 0.48
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-540, 80)
    img = pbr.load_image(tex_path, "sRGB", tag_tier="1k")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.location = (-260, 80)
    nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def _build_cc0_rubber_mat(name: str = "sf_garage_rubber") -> bpy.types.Material:
    """Garage bottom EPDM rubber weatherstrip (<= 2K CC0 Rubber004)."""
    maps = cat.resolve_ambientcg("Rubber004", allow_4k=False)
    mat, nt, bsdf, _ = _new_mat(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.22
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-780, 100)
    if maps.get("diff") is not None:
        tex_d = nt.nodes.new("ShaderNodeTexImage")
        tex_d.image = pbr.load_image(maps["diff"], "sRGB", tag_tier="2k")
        tex_d.location = (-440, 200)
        nt.links.new(tc.outputs["UV"], tex_d.inputs["Vector"])
        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        mul.inputs["B"].default_value = (0.08, 0.08, 0.085, 1.0)
        mul.location = (-120, 200)
        nt.links.new(tex_d.outputs["Color"], mul.inputs["A"])
        nt.links.new(mul.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.045, 0.045, 0.050, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.84
    return mat


def build_storefront_material_palette(tex_dir: Optional[Path] = None) -> Dict[str, bpy.types.Material]:
    """Build and return all calibrated Stage 2 storefront, awning, stoop & garage PBR materials.

    Strictly <= 2K CC0 textures (already logged in `look/PROVENANCE.md`) + <= 1K generated textures.
    """
    # Defensive cache hygiene when a caller reloads/resets .blend via read_factory_settings in-process
    if hasattr(pbr, "_IMAGE_CACHE"):
        for _k in list(pbr._IMAGE_CACHE.keys()):
            try:
                _ = pbr._IMAGE_CACHE[_k].name
            except ReferenceError:
                pbr._IMAGE_CACHE.pop(_k, None)

    tex = ensure_storefront_textures(tex_dir)
    mats: Dict[str, bpy.types.Material] = {}

    # 1. Clearcoat Fresnel glazing (explicitly tagged `:clear-glass`)
    mats["glass_storefront"] = _build_storefront_fresnel_glass("sf_glass_storefront:clear-glass")

    # 2. Storefront mullions, frames & hardware (explicitly tagged `:metal` / `:painted-metal`)
    mats["mullion_dark"] = pbr.build_metal_material(
        "sf_mullion_aluminum:painted-metal", base_rgb=(0.078, 0.082, 0.088), metallic=0.34, rough_range=(0.36, 0.50)
    )
    mats["mullion_bronze"] = pbr.build_metal_material(
        "sf_mullion_bronze:painted-metal", base_rgb=(0.145, 0.115, 0.088), metallic=0.40, rough_range=(0.38, 0.52)
    )
    mats["mullion_wood"] = _build_painted_wood_mat("sf_mullion_wood", (0.28, 0.26, 0.23), roughness=0.58)
    mats["stainless"] = pbr.build_metal_material(
        "sf_stainless_hardware:metal", base_rgb=(0.56, 0.58, 0.60), metallic=0.90, rough_range=(0.24, 0.38)
    )
    mats["brass"] = pbr.build_metal_material(
        "sf_brass_hardware:metal", base_rgb=(0.56, 0.42, 0.21), metallic=0.88, rough_range=(0.30, 0.46)
    )
    mats["wrought_iron"] = pbr.build_metal_material(
        "sf_wrought_iron:painted-metal", base_rgb=(0.055, 0.058, 0.064), metallic=0.28, rough_range=(0.46, 0.64)
    )

    # 3. Storefront bulkheads & alcove tile thresholds (<= 2K CC0 + <= 1K mosaic tile)
    mats["bulkhead_tile"] = pbr.build_facade_wall_material(
        "sf_bulkhead_tile", "polyhaven", "rectangular_facade_tiles", (0.24, 0.29, 0.27), (0.58, 0.78), allow_4k=False
    )
    mats["bulkhead_wood"] = pbr.build_facade_wall_material(
        "sf_bulkhead_wood", "ambientcg", "WoodSiding009", (0.20, 0.18, 0.16), (0.66, 0.84), allow_4k=False
    )
    mats["bulkhead_stone"] = pbr.build_facade_wall_material(
        "sf_bulkhead_stone", "polyhaven", "granite_wall", (0.28, 0.27, 0.26), (0.72, 0.88), allow_4k=False
    )
    mats["alcove_tile_hex"] = _build_alcove_tile_mat(
        "sf_alcove_tile_hex", tex["alcove_tile_hex"], tex["alcove_tile_bump"]
    )
    mats["alcove_tile_checker"] = _build_alcove_tile_mat(
        "sf_alcove_tile_checker", tex["alcove_tile_checker"], tex["alcove_tile_bump"]
    )
    mats["alcove_tile_terracotta"] = _build_alcove_tile_mat(
        "sf_alcove_tile_terracotta", tex["alcove_tile_terracotta"], tex["alcove_tile_bump"]
    )
    mats["doormat"] = _build_painted_wood_mat("sf_doormat_coir", (0.085, 0.072, 0.058), roughness=0.92)

    # 4. Dim-warm commercial interior rooms & fixtures (calibrated for AgX exposure `-2.45` — NEVER black, NEVER neon!)
    mats["interior_cafe"] = _build_interior_backdrop_mat(
        "sf_interior_wall_cafe", tex["shop_interior_cafe"], emission_strength=3.4
    )
    mats["interior_market"] = _build_interior_backdrop_mat(
        "sf_interior_wall_market", tex["shop_interior_market"], emission_strength=3.1
    )
    mats["interior_studio"] = _build_interior_backdrop_mat(
        "sf_interior_wall_studio", tex["shop_interior_studio"], emission_strength=3.0
    )
    mats["interior_plaster"] = _add_subtle_warm_interior_fill(
        pbr.build_facade_wall_material(
            "sf_interior_plaster", "polyhaven", "plastered_wall_02", (0.24, 0.20, 0.155), (0.84, 0.95), allow_4k=False
        ),
        strength=0.65,
    )
    mats["interior_brick"] = _add_subtle_warm_interior_fill(
        pbr.build_facade_wall_material(
            "sf_interior_brick", "polyhaven", "red_bricks_04", (0.25, 0.17, 0.13), (0.82, 0.94), allow_4k=False
        ),
        strength=0.58,
    )
    mats["interior_wood"] = _add_subtle_warm_interior_fill(
        pbr.build_facade_wall_material(
            "sf_interior_wood", "ambientcg", "WoodSiding009", (0.24, 0.145, 0.088), (0.58, 0.78), allow_4k=False
        ),
        strength=0.40,
    )
    mats["interior_floor"] = _add_subtle_warm_interior_fill(
        pbr.build_facade_wall_material(
            "sf_interior_floor", "polyhaven", "concrete_floor_worn_001", (0.25, 0.215, 0.18), (0.76, 0.90), allow_4k=False
        ),
        strength=0.35,
    )
    mats["interior_ceiling"] = _add_subtle_warm_interior_fill(
        _build_painted_wood_mat("sf_interior_ceiling", (0.30, 0.27, 0.23), roughness=0.90),
        strength=0.85,
    )
    mats["interior_dark"] = _build_painted_wood_mat("sf_interior_dark", (0.065, 0.068, 0.072), roughness=0.90)
    mats["pendant_glow"] = _build_warm_emitter_mat(
        "sf_pendant_glow", (0.94, 0.85, 0.68), (1.0, 0.78, 0.44), strength=14.0
    )
    mats["alcove_downlight"] = _build_warm_emitter_mat(
        "sf_alcove_downlight", (0.92, 0.85, 0.72), (1.0, 0.82, 0.52), strength=12.0
    )
    mats["interior_troffer"] = _build_warm_emitter_mat(
        "sf_interior_troffer", (0.94, 0.88, 0.76), (1.0, 0.84, 0.56), strength=9.0
    )
    mats["menu_board_0"] = _build_interior_backdrop_mat(
        "sf_menu_board_0", tex["shop_menu_board_0"], emission_strength=2.4, roughness=0.86
    )
    mats["menu_board_1"] = _build_interior_backdrop_mat(
        "sf_menu_board_1", tex["shop_menu_board_1"], emission_strength=1.8, roughness=0.84
    )
    mats["merch_accent_a"] = _add_subtle_warm_interior_fill(
        _build_painted_wood_mat("sf_merch_accent_a", (0.38, 0.23, 0.17), roughness=0.78), strength=0.32
    )
    mats["merch_accent_b"] = _add_subtle_warm_interior_fill(
        _build_painted_wood_mat("sf_merch_accent_b", (0.21, 0.30, 0.24), roughness=0.78), strength=0.32
    )
    mats["merch_accent_c"] = _add_subtle_warm_interior_fill(
        _build_painted_wood_mat("sf_merch_accent_c", (0.50, 0.46, 0.38), roughness=0.80), strength=0.32
    )

    # 5. Weathered matte SF awnings & heritage non-logo fascia signboards
    for key in (
        "awning_solid_burgundy",
        "awning_solid_forest",
        "awning_solid_navy",
        "awning_solid_charcoal",
        "awning_solid_ochre",
        "awning_stripe_burgundy",
        "awning_stripe_forest",
        "awning_stripe_navy",
    ):
        mats[key] = _build_awning_fabric_mat(f"sf_{key}", tex[key], tex["awning_weave_bump"])

    mats["fascia_sign_cream"] = _build_fascia_sign_mat("sf_fascia_sign_cream", tex["fascia_sign_cream"])
    mats["fascia_sign_forest"] = _build_fascia_sign_mat("sf_fascia_sign_forest", tex["fascia_sign_forest"])
    mats["fascia_sign_burgundy"] = _build_fascia_sign_mat("sf_fascia_sign_burgundy", tex["fascia_sign_burgundy"])
    mats["fascia_dark"] = _build_painted_wood_mat("sf_fascia_dark", (0.11, 0.12, 0.13), roughness=0.74)
    mats["fascia_warm"] = _build_painted_wood_mat("sf_fascia_warm", (0.38, 0.35, 0.30), roughness=0.78)
    mats["fascia_slate"] = _build_painted_wood_mat("sf_fascia_slate", (0.19, 0.24, 0.29), roughness=0.76)

    # 6. Residential stoops, front doors, plaques & paneled garage doors
    mats["stoop_concrete"] = pbr.build_facade_wall_material(
        "sf_stoop_concrete", "polyhaven", "dirty_concrete", (0.46, 0.45, 0.42), (0.80, 0.94), allow_4k=False
    )
    mats["stoop_cheek"] = pbr.build_facade_wall_material(
        "sf_stoop_cheek", "polyhaven", "concrete_wall_008", (0.42, 0.41, 0.38), (0.80, 0.94), allow_4k=False
    )
    mats["stoop_wood"] = pbr.build_facade_wall_material(
        "sf_stoop_wood", "ambientcg", "WoodSiding011", (0.30, 0.31, 0.32), (0.72, 0.88), allow_4k=False
    )
    mats["apron_concrete"] = pbr.build_facade_wall_material(
        "sf_apron_concrete", "polyhaven", "concrete_floor_worn_001", (0.48, 0.47, 0.44), (0.80, 0.94), allow_4k=False
    )

    mats["door_espresso"] = _build_painted_wood_mat("sf_door_espresso", (0.13, 0.080, 0.052), roughness=0.46)
    mats["door_burgundy"] = _build_painted_wood_mat("sf_door_burgundy", (0.23, 0.065, 0.060), roughness=0.48)
    mats["door_forest"] = _build_painted_wood_mat("sf_door_forest", (0.075, 0.155, 0.105), roughness=0.48)
    mats["door_navy"] = _build_painted_wood_mat("sf_door_navy", (0.078, 0.115, 0.185), roughness=0.48)
    mats["door_ochre"] = _build_painted_wood_mat("sf_door_ochre", (0.42, 0.22, 0.068), roughness=0.50)

    mats["garage_putty"] = pbr.build_facade_wall_material(
        "sf_garage_putty", "ambientcg", "WoodSiding011", (0.44, 0.42, 0.39), (0.64, 0.84), allow_4k=False
    )
    mats["garage_wood"] = pbr.build_facade_wall_material(
        "sf_garage_wood", "ambientcg", "WoodSiding009", (0.24, 0.15, 0.095), (0.62, 0.82), allow_4k=False
    )
    mats["garage_charcoal"] = pbr.build_facade_wall_material(
        "sf_garage_charcoal", "polyhaven", "painted_metal_shutter", (0.18, 0.19, 0.20), (0.52, 0.74), allow_4k=False
    )
    mats["garage_sage"] = pbr.build_facade_wall_material(
        "sf_garage_sage", "ambientcg", "WoodSiding011", (0.31, 0.36, 0.32), (0.66, 0.84), allow_4k=False
    )
    mats["garage_rubber"] = _build_cc0_rubber_mat("sf_garage_rubber")

    for k in ("house_plaque_0", "house_plaque_1", "house_plaque_2"):
        mats[k] = _build_plaque_mat(f"sf_{k}", tex[k])

    return mats


class MaterialSlotResolver:
    """Appends storefront materials cleanly to a building's `mat_list` on demand without slot clashes."""

    def __init__(
        self,
        mat_list: List[bpy.types.Material],
        palette: Optional[Dict[str, bpy.types.Material]] = None,
    ):
        self.mat_list = mat_list
        self.palette = palette if palette is not None else build_storefront_material_palette()
        self._cache: Dict[str, int] = {}
        for idx, mat in enumerate(mat_list):
            if mat is not None:
                self._cache[mat.name] = idx

    def idx(self, key: str) -> int:
        mat = self.palette[key]
        cached = self._cache.get(mat.name)
        if cached is not None:
            return cached
        slot_i = len(self.mat_list)
        self.mat_list.append(mat)
        self._cache[mat.name] = slot_i
        return slot_i


def make_slot_resolver(
    mat_list: List[bpy.types.Material],
    palette: Optional[Dict[str, bpy.types.Material]] = None,
) -> MaterialSlotResolver:
    """Create a `MaterialSlotResolver` bound to a building's `mat_list`."""
    return MaterialSlotResolver(mat_list, palette)


# ---------------------------------------------------------------------------
# Duck-Typed Ground / Street BVH Sampler (supports both BVHTree and _StreetSurfaceQuery)
# ---------------------------------------------------------------------------
def _sample_ground_z(street_bvh: Any, x: float, y: float, z_top: float, default_z: Optional[float] = None) -> Optional[float]:
    if street_bvh is None:
        return default_z
    if hasattr(street_bvh, "sample_height"):
        hz = street_bvh.sample_height(x, y, z_top)
        return float(hz) if hz is not None else default_z
    if hasattr(street_bvh, "ray_cast"):
        loc, _, _, _ = street_bvh.ray_cast(Vector((x, y, z_top + 22.0)), Vector((0.0, 0.0, -1.0)), 95.0)
        return float(loc.z) if loc is not None else default_z
    return default_z


def _sample_surface(street_bvh: Any, x: float, y: float, z_top: float) -> Tuple[Optional[float], Optional[str]]:
    if street_bvh is None:
        return None, None
    if hasattr(street_bvh, "sample_surface"):
        return street_bvh.sample_surface(x, y, z_top)
    hz = _sample_ground_z(street_bvh, x, y, z_top, default_z=None)
    return hz, ("other" if hz is not None else None)


def _find_sidewalk_ahead(
    street_bvh: Any,
    p_xy: Vector,
    out_n: Vector,
    z_top: float,
    max_dist: float = 5.5,
) -> Tuple[Optional[float], Optional[float]]:
    if street_bvh is not None and hasattr(street_bvh, "find_sidewalk_ahead"):
        return street_bvh.find_sidewalk_ahead(p_xy, out_n, z_top, max_dist=max_dist)
    return None, None


# ---------------------------------------------------------------------------
# Watertight Closed 2-Manifold BMesh Primitives (ZERO open holes, finite UV0!)
# ---------------------------------------------------------------------------
def _add_closed_box(
    bm: bmesh.types.BMesh,
    uv_layer,
    mat_idx: int,
    origin: Vector,
    u_axis: Vector,
    v_axis: Vector,
    w_axis: Vector,
    su: float,
    sv: float,
    sw: float,
    unit_uv_front: bool = False,
    unit_uv_top: bool = False,
    smooth: bool = False,
) -> None:
    """Emit a 100% closed 6-faced manifold box with shared vertices and strictly outward CCW normals."""
    if su <= 1e-4 or sv <= 1e-4 or sw <= 1e-4:
        return
    corners = [
        bm.verts.new(origin + u_axis * du + v_axis * dv + w_axis * dw)
        for dw in (0.0, sw)
        for dv in (0.0, sv)
        for du in (0.0, su)
    ]
    fu, fv = (1.0, 1.0) if unit_uv_front else (su, sv)
    tu, tw = (1.0, 1.0) if unit_uv_top else (su, sw)
    quads = [
        # Right-handed outward CCW quads when (u x v) . w > 0:
        ((0, 2, 3, 1), [(0.0, 0.0), (0.0, fv), (fu, fv), (fu, 0.0)]),   # -w (back)
        ((4, 5, 7, 6), [(0.0, 0.0), (fu, 0.0), (fu, fv), (0.0, fv)]),   # +w (front)
        ((0, 1, 5, 4), [(0.0, 0.0), (tu, 0.0), (tu, tw), (0.0, tw)]),   # -v (bottom)
        ((2, 6, 7, 3), [(0.0, 0.0), (0.0, tw), (tu, tw), (tu, 0.0)]),   # +v (top)
        ((0, 4, 6, 2), [(0.0, 0.0), (sw, 0.0), (sw, sv), (0.0, sv)]),   # -u (left)
        ((1, 3, 7, 5), [(0.0, 0.0), (0.0, sv), (sw, sv), (sw, 0.0)]),   # +u (right)
    ]
    is_lh = u_axis.cross(v_axis).dot(w_axis) < 0.0
    for idxs, uvs in quads:
        if is_lh:
            idxs = idxs[::-1]
            uvs = uvs[::-1]
        try:
            f = bm.faces.new([corners[i] for i in idxs])
            f.material_index = mat_idx
            f.smooth = smooth
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv
        except ValueError:
            pass


def _add_closed_hexahedron(
    bm: bmesh.types.BMesh,
    uv_layer,
    mat_idx: int,
    pts_bot: Tuple[Vector, Vector, Vector, Vector],
    pts_top: Tuple[Vector, Vector, Vector, Vector],
    uv_top: Optional[List[Tuple[float, float]]] = None,
    smooth: bool = False,
) -> None:
    """Emit a watertight 8-vertex closed hexahedron (e.g. sloped apron station or splayed cheek)."""
    verts = [bm.verts.new(p) for p in (*pts_bot, *pts_top)]
    center = sum((v.co for v in verts), Vector((0.0, 0.0, 0.0))) * 0.125

    def _emit_quad(idxs: Tuple[int, int, int, int], uvs: List[Tuple[float, float]]):
        vs = [verts[i] for i in idxs]
        n = (vs[1].co - vs[0].co).cross(vs[2].co - vs[0].co)
        fc = (vs[0].co + vs[1].co + vs[2].co + vs[3].co) * 0.25
        if n.dot(fc - center) < 0.0:
            vs = vs[::-1]
            uvs = uvs[::-1]
        try:
            f = bm.faces.new(vs)
            f.material_index = mat_idx
            f.smooth = smooth
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv
        except ValueError:
            pass

    w_len = (pts_top[1] - pts_top[0]).length
    d_len = (pts_top[3] - pts_top[0]).length
    h_len = max(0.05, (pts_top[0] - pts_bot[0]).length)
    top_uv = uv_top if uv_top is not None else [(0.0, 0.0), (w_len, 0.0), (w_len, d_len), (0.0, d_len)]

    _emit_quad((0, 3, 2, 1), [(0.0, 0.0), (0.0, d_len), (w_len, d_len), (w_len, 0.0)])  # bottom
    _emit_quad((4, 5, 6, 7), top_uv)                                                     # top
    _emit_quad((0, 1, 5, 4), [(0.0, 0.0), (w_len, 0.0), (w_len, h_len), (0.0, h_len)])  # side 0-1
    _emit_quad((1, 2, 6, 5), [(0.0, 0.0), (d_len, 0.0), (d_len, h_len), (0.0, h_len)])  # side 1-2
    _emit_quad((2, 3, 7, 6), [(0.0, 0.0), (w_len, 0.0), (w_len, h_len), (0.0, h_len)])  # side 2-3
    _emit_quad((3, 0, 4, 7), [(0.0, 0.0), (d_len, 0.0), (d_len, h_len), (0.0, h_len)])  # side 3-0


def _add_closed_cylinder(
    bm: bmesh.types.BMesh,
    uv_layer,
    mat_idx: int,
    p0: Vector,
    p1: Vector,
    radius: float,
    segments: int = 8,
    smooth: bool = True,
) -> None:
    """Emit a watertight closed cylinder between `p0` and `p1` with smooth sides & flat end caps."""
    axis = p1 - p0
    length = axis.length
    if length <= 1e-4 or radius <= 1e-4:
        return
    z_ax = axis / length
    ref = Vector((0.0, 0.0, 1.0)) if abs(z_ax.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    x_ax = z_ax.cross(ref).normalized()
    y_ax = z_ax.cross(x_ax).normalized()

    ring0 = []
    ring1 = []
    for k in range(segments):
        ang = 2.0 * math.pi * k / segments
        off = (x_ax * math.cos(ang) + y_ax * math.sin(ang)) * radius
        ring0.append(bm.verts.new(p0 + off))
        ring1.append(bm.verts.new(p1 + off))

    circ = 2.0 * math.pi * radius
    for k in range(segments):
        kn = (k + 1) % segments
        u0 = circ * (k / segments)
        u1 = circ * ((k + 1) / segments)
        try:
            f = bm.faces.new([ring0[k], ring0[kn], ring1[kn], ring1[k]])
            f.material_index = mat_idx
            f.smooth = smooth
            for loop, uv in zip(f.loops, [(u0, 0.0), (u1, 0.0), (u1, length), (u0, length)]):
                loop[uv_layer].uv = uv
        except ValueError:
            pass

    # Closed end caps (strictly outward!)
    try:
        fb = bm.faces.new(list(reversed(ring0)))
        fb.material_index = mat_idx
        fb.smooth = False
        for k, loop in enumerate(fb.loops):
            ang = 2.0 * math.pi * k / segments
            loop[uv_layer].uv = (0.5 + 0.5 * math.cos(ang), 0.5 + 0.5 * math.sin(ang))
    except ValueError:
        pass
    try:
        ft = bm.faces.new(ring1)
        ft.material_index = mat_idx
        ft.smooth = False
        for k, loop in enumerate(ft.loops):
            ang = 2.0 * math.pi * k / segments
            loop[uv_layer].uv = (0.5 + 0.5 * math.cos(ang), 0.5 + 0.5 * math.sin(ang))
    except ValueError:
        pass


def _add_closed_extruded_strip(
    bm: bmesh.types.BMesh,
    uv_layer,
    mat_idx: int,
    profile_pts: List[Tuple[float, float]],
    p_origin: Vector,
    t_dir: Vector,
    up_z: Vector,
    out_n: Vector,
    width_u: float,
    thickness: float = 0.018,
    smooth_top: bool = True,
) -> None:
    """Emit a watertight thick fabric sheet extruded along `t_dir` (0..width_u) over a 2D `(out, z)` curve.

    `profile_pts` runs from top-wall (`v=1.0`) to front-valance-bottom (`v=0.0`) as `(d_out, z)`.
    """
    m = len(profile_pts)
    if m < 2 or width_u <= 1e-3:
        return

    # Compute smooth inward normal offset at each profile vertex to build a watertight 2-sided sheet
    outer_2d = [Vector((d, z)) for d, z in profile_pts]
    arc_s = [0.0]
    for i in range(1, m):
        arc_s.append(arc_s[-1] + (outer_2d[i] - outer_2d[i - 1]).length)
    total_s = max(arc_s[-1], 1e-4)

    inner_2d: List[Vector] = []
    for i in range(m):
        if i == 0:
            tang = (outer_2d[1] - outer_2d[0]).normalized()
        elif i == m - 1:
            tang = (outer_2d[m - 1] - outer_2d[m - 2]).normalized()
        else:
            tang = ((outer_2d[i] - outer_2d[i - 1]).normalized() + (outer_2d[i + 1] - outer_2d[i]).normalized())
            if tang.length < 1e-5:
                tang = (outer_2d[i + 1] - outer_2d[i]).normalized()
            else:
                tang.normalize()
        # As profile runs from wall (d=0, z=hi) outward & downward (d>0, z=lo),
        # outward normal points (+out, +z) => inward offset is (-tang.y, +tang.x) if pointing inside
        in_2d = Vector((tang.y, -tang.x))
        # Ensure inward points toward (d=0, z=low) i.e. dot with (-1, -1) > 0
        if in_2d.x + in_2d.y > 0.0:
            in_2d = -in_2d
        inner_2d.append(outer_2d[i] + in_2d * thickness)

    # Closed 2D polygon ring: outer[0..m-1] then inner[m-1..0]
    ring_2d = outer_2d + list(reversed(inner_2d))
    ring_v = [1.0 - (s / total_s) for s in arc_s] + [1.0 - (s / total_s) for s in reversed(arc_s)]
    n_ring = len(ring_2d)

    # Ensure 2D ring is CCW in (out, z) so extrusion along +t_dir has deterministic outward normals
    area2 = 0.0
    for i in range(n_ring):
        a, b = ring_2d[i], ring_2d[(i + 1) % n_ring]
        area2 += a.x * b.y - b.x * a.y
    if area2 < 0.0:
        ring_2d.reverse()
        ring_v.reverse()

    left_vs = [bm.verts.new(p_origin + out_n * p.x + up_z * p.y) for p in ring_2d]
    right_vs = [bm.verts.new(p_origin + t_dir * width_u + out_n * p.x + up_z * p.y) for p in ring_2d]
    center = sum((v.co for v in left_vs + right_vs), Vector((0.0, 0.0, 0.0))) / float(2 * n_ring)

    # Side strip quads spanning width_u (mapped UV [0..1] x [0..1] for awning texture!)
    for i in range(n_ring):
        inxt = (i + 1) % n_ring
        vs = [left_vs[i], right_vs[i], right_vs[inxt], left_vs[inxt]]
        uvs = [(0.0, ring_v[i]), (1.0, ring_v[i]), (1.0, ring_v[inxt]), (0.0, ring_v[inxt])]
        nrm = (vs[1].co - vs[0].co).cross(vs[2].co - vs[0].co)
        # Check outward using local edge direction relative to sheet thickness
        edge_2d = ring_2d[inxt] - ring_2d[i]
        # In CCW (out, z), outward normal of edge is (edge_2d.y, -edge_2d.x) in (out, z)
        exp_n = out_n * edge_2d.y - up_z * edge_2d.x
        if nrm.dot(exp_n) < 0.0:
            vs = vs[::-1]
            uvs = uvs[::-1]
        try:
            f = bm.faces.new(vs)
            f.material_index = mat_idx
            f.smooth = smooth_top and (edge_2d.length > thickness * 1.5)
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv
        except ValueError:
            pass

    # Closed left (-t_dir) and right (+t_dir) end caps via clean quad strip across thickness!
    # Since ring_2d is ordered outer[0..m-1] + inner[m-1..0] (or reversed), pair i with (n_ring - 1 - i)
    for is_right, verts_cap, exp_dir in ((False, left_vs, -t_dir), (True, right_vs, t_dir)):
        for i in range(m - 1):
            a = i
            b = i + 1
            c = n_ring - 2 - i
            d = n_ring - 1 - i
            vs = [verts_cap[a], verts_cap[b], verts_cap[c], verts_cap[d]]
            nrm = (vs[1].co - vs[0].co).cross(vs[2].co - vs[0].co)
            if nrm.dot(exp_dir) < 0.0:
                vs = vs[::-1]
            try:
                f = bm.faces.new(vs)
                f.material_index = mat_idx
                f.smooth = False
                for loop, uv in zip(f.loops, [(0.0, ring_v[a]), (0.0, ring_v[b]), (0.05, ring_v[c]), (0.05, ring_v[d])]):
                    loop[uv_layer].uv = uv
            except ValueError:
                pass


def _add_closed_awning_gusset(
    bm: bmesh.types.BMesh,
    uv_layer,
    mat_idx: int,
    curve_pts: List[Tuple[float, float]],
    z_bot_corner: float,
    p_origin: Vector,
    t_dir: Vector,
    up_z: Vector,
    out_n: Vector,
    u_pos: float,
    thick: float = 0.016,
) -> None:
    """Emit a watertight closed side cheek gusset panel for a sloped or curved awning."""
    if len(curve_pts) < 2:
        return
    # Build closed convex 2D cheek polygon: (0, z_bot_corner) -> wall top -> curve -> front bottom
    poly_2d: List[Tuple[float, float]] = [(0.0, z_bot_corner)]
    for d, z in curve_pts:
        if math.hypot(d - poly_2d[-1][0], z - poly_2d[-1][1]) > 1e-3:
            poly_2d.append((d, z))
    if len(poly_2d) < 3:
        return

    # Deduplicate & ensure CCW in (out, z)
    area2 = sum(
        poly_2d[i][0] * poly_2d[(i + 1) % len(poly_2d)][1] - poly_2d[(i + 1) % len(poly_2d)][0] * poly_2d[i][1]
        for i in range(len(poly_2d))
    )
    if area2 < 0.0:
        poly_2d.reverse()

    u0 = u_pos - thick * 0.5
    u1 = u_pos + thick * 0.5
    v_l = [bm.verts.new(p_origin + t_dir * u0 + out_n * d + up_z * z) for d, z in poly_2d]
    v_r = [bm.verts.new(p_origin + t_dir * u1 + out_n * d + up_z * z) for d, z in poly_2d]

    d_max = max(max(p[0] for p in poly_2d), 0.1)
    z_min = min(p[1] for p in poly_2d)
    z_span = max(max(p[1] for p in poly_2d) - z_min, 0.1)
    uv_poly = [(d / d_max, (z - z_min) / z_span) for d, z in poly_2d]

    # Left face (-t_dir) & Right face (+t_dir)
    for vs, uvs, exp_n in ((v_l, uv_poly, -t_dir), (v_r, uv_poly, t_dir)):
        nrm = (vs[1].co - vs[0].co).cross(vs[2].co - vs[0].co)
        if nrm.dot(exp_n) < 0.0:
            vs = list(reversed(vs))
            uvs = list(reversed(uvs))
        try:
            f = bm.faces.new(vs)
            f.material_index = mat_idx
            f.smooth = False
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv
        except ValueError:
            pass

    # Rim quads connecting v_l -> v_r
    m = len(poly_2d)
    for i in range(m):
        inxt = (i + 1) % m
        vs = [v_l[i], v_r[i], v_r[inxt], v_l[inxt]]
        edge_2d = (poly_2d[inxt][0] - poly_2d[i][0], poly_2d[inxt][1] - poly_2d[i][1])
        exp_n = out_n * edge_2d[1] - up_z * edge_2d[0]
        nrm = (vs[1].co - vs[0].co).cross(vs[2].co - vs[0].co)
        if nrm.dot(exp_n) < 0.0:
            vs = list(reversed(vs))
        try:
            f = bm.faces.new(vs)
            f.material_index = mat_idx
            f.smooth = False
            for loop, uv in zip(f.loops, [(0.0, 0.0), (0.04, 0.0), (0.04, 0.5), (0.0, 0.5)]):
                loop[uv_layer].uv = uv
        except ValueError:
            pass


# ---------------------------------------------------------------------------
# 1. WEATHERED MATTE SF AWNINGS & NON-LOGO FASCIA BOARDS
# ---------------------------------------------------------------------------
_AWNING_KEYS = (
    "awning_solid_burgundy",
    "awning_solid_forest",
    "awning_solid_navy",
    "awning_solid_charcoal",
    "awning_solid_ochre",
    "awning_stripe_burgundy",
    "awning_stripe_forest",
    "awning_stripe_navy",
)


def emit_storefront_awning_and_fascia(
    bm: bmesh.types.BMesh,
    uv_layer,
    slots: MaterialSlotResolver,
    p_a: Vector,
    t_dir: Vector,
    up_z: Vector,
    out_n: Vector,
    u0: float,
    u1: float,
    oz1: float,
    fz1: float,
    edge_hi_z: float,
    seed_hash: int,
    *,
    simple_lod: bool = False,
    style: Optional[str] = None,
    emit_fascia: bool = True,
    stats: Optional[dict] = None,
) -> dict:
    """Emit weathered matte SF canvas awning (sloped / curved / marquee) + blank fascia signboard.

    Strictly guarantees bottom clearance `>= edge_hi_z + 2.55 m` and ZERO brand logos/text.
    """
    ow = u1 - u0
    res = {"awning_emitted": False, "awning_style": None, "fascia_emitted": False}
    if ow < 0.90:
        return res

    iron_m = slots.idx("wrought_iron")
    mull_m = slots.idx("mullion_dark")
    brass_m = slots.idx("brass")
    dl_m = slots.idx("alcove_downlight")
    # Crisp heritage non-brand commercial fascia signboards (high contrast even on shadowed charcoal walls!)
    fascia_keys = ("fascia_sign_cream", "fascia_sign_forest", "fascia_sign_burgundy")
    fascia_m = slots.idx(fascia_keys[seed_hash % len(fascia_keys)])

    # 1. Compute non-overlapping vertical layout so fascia signboard sits cleanly VISIBLE ABOVE the awning!
    min_safe_z = edge_hi_z + 2.55
    headroom = fz1 - oz1
    can_emit_awning = oz1 >= (min_safe_z - 0.10)

    if style is None:
        r = seed_hash % 10
        if r < 4:
            style = "sloped"
        elif r < 8:
            style = "curved"
        else:
            style = "marquee"

    # Reserve upper frieze [fas_z .. fz1 - 0.02] for framed signboard fascia, keeping awning mount cleanly below!
    fas_z = oz1 + 0.04
    fas_h = 0.0
    if emit_fascia and (not simple_lod) and headroom >= 0.28:
        if can_emit_awning and headroom >= 0.42:
            # Stack cleanly: awning below [.. oz1 + 0.08..0.14], framed signboard cleanly visible ABOVE awning!
            fas_h = min(0.40, max(0.28, headroom - 0.16))
            fas_z = (fz1 - 0.025) - fas_h
        else:
            fas_h = min(0.42, headroom - 0.06)
            fas_z = oz1 + 0.04

    if fas_h >= 0.24:
        fas_w = ow + 0.10
        fas_u0 = u0 - 0.05
        # Main framed heritage signboard panel (`unit_uv_front=True` -> crisp non-brand border & emblem!)
        _add_closed_box(
            bm, uv_layer, fascia_m,
            p_a + t_dir * fas_u0 + up_z * fas_z - out_n * 0.01,
            t_dir, up_z, out_n,
            fas_w, fas_h, 0.048,
            unit_uv_front=True,
        )
        # Projecting upper & lower architectural trim moldings
        trim_f = brass_m if (seed_hash % 3 == 0) else mull_m
        _add_closed_box(bm, uv_layer, trim_f, p_a + t_dir * (fas_u0 - 0.02) + up_z * (fas_z + fas_h - 0.020) - out_n * 0.01, t_dir, up_z, out_n, fas_w + 0.04, 0.040, 0.072)
        _add_closed_box(bm, uv_layer, trim_f, p_a + t_dir * (fas_u0 - 0.02) + up_z * (fas_z - 0.016) - out_n * 0.01, t_dir, up_z, out_n, fas_w + 0.04, 0.036, 0.065)
        # SF exterior gooseneck signboard lamps with warm under-shade bulbs illuminating shadowed fascia!
        if ow >= 1.50 and (seed_hash % 4 != 3):
            n_g = 2 if ow >= 2.4 else 1
            for gk in range(n_g):
                gu = u0 + ow * ((gk + 0.5) / n_g)
                g_base = p_a + t_dir * gu + up_z * (fas_z + fas_h - 0.015)
                p_out = g_base + out_n * 0.24 + up_z * 0.055
                p_drop = g_base + out_n * 0.28 - up_z * 0.020
                _add_closed_cylinder(bm, uv_layer, iron_m, g_base - out_n * 0.01, p_out, 0.010, segments=6)
                _add_closed_cylinder(bm, uv_layer, iron_m, p_out, p_drop, 0.010, segments=6)
                _add_closed_cylinder(bm, uv_layer, iron_m, p_drop - up_z * 0.055, p_drop, 0.062, segments=8)
                _add_closed_cylinder(bm, uv_layer, dl_m, p_drop - up_z * 0.078, p_drop - up_z * 0.048, 0.036, segments=6)
        res["fascia_emitted"] = True

    # 2. Strict pedestrian headroom clearance gate (`>= edge_hi_z + 2.55 m`)
    if not can_emit_awning:
        return res

    aw_key = _AWNING_KEYS[(seed_hash // 3) % len(_AWNING_KEYS)]
    aw_m = slots.idx(aw_key)
    aw_u0 = u0 - 0.06
    aw_w = ow + 0.12
    aw_origin = p_a + t_dir * aw_u0
    # Keep awning top cleanly below fascia signboard when fascia is emitted!
    aw_top_lim = (fas_z - 0.025) if res["fascia_emitted"] else (fz1 - 0.04)

    if style == "sloped":
        val_h = 0.15
        aw_bot = max(min_safe_z + val_h, oz1 - 0.22)
        aw_top = min(aw_top_lim, max(oz1 + 0.12, aw_bot + 0.34))
        if aw_top <= aw_bot + 0.16:
            aw_top = min(fz1 - 0.03, aw_bot + 0.26)
        if aw_top <= aw_bot + 0.10:
            return res
        proj = 0.70 + (seed_hash % 3) * 0.06
        profile = [(0.0, aw_top), (proj, aw_bot), (proj, aw_bot - val_h)]
        _add_closed_extruded_strip(bm, uv_layer, aw_m, profile, aw_origin, t_dir, up_z, out_n, aw_w, thickness=0.018, smooth_top=False)
        # Watertight closed fabric side gussets
        _add_closed_awning_gusset(bm, uv_layer, aw_m, [(0.0, aw_top), (proj, aw_bot)], aw_bot, aw_origin, t_dir, up_z, out_n, 0.010, thick=0.016)
        _add_closed_awning_gusset(bm, uv_layer, aw_m, [(0.0, aw_top), (proj, aw_bot)], aw_bot, aw_origin, t_dir, up_z, out_n, aw_w - 0.010, thick=0.016)
        # Visible dark-steel tubular underside support frame (pedestrian sees authentic hardware looking up!)
        if not simple_lod:
            bar_z = aw_bot - 0.018
            _add_closed_cylinder(bm, uv_layer, iron_m, aw_origin + out_n * 0.025 + up_z * bar_z, aw_origin + t_dir * aw_w + out_n * 0.025 + up_z * bar_z, 0.012, segments=6)
            _add_closed_cylinder(bm, uv_layer, iron_m, aw_origin + out_n * (proj - 0.025) + up_z * bar_z, aw_origin + t_dir * aw_w + out_n * (proj - 0.025) + up_z * bar_z, 0.013, segments=6)
            n_arms = 3 if aw_w >= 2.8 else 2
            for ak in range(n_arms):
                au = 0.04 + (aw_w - 0.08) * (ak / max(1, n_arms - 1))
                p_w = aw_origin + t_dir * au + out_n * 0.02 + up_z * bar_z
                p_f = aw_origin + t_dir * au + out_n * (proj - 0.025) + up_z * bar_z
                p_t = aw_origin + t_dir * au + out_n * 0.02 + up_z * (aw_top - 0.03)
                _add_closed_cylinder(bm, uv_layer, iron_m, p_w, p_f, 0.012, segments=6)
                _add_closed_cylinder(bm, uv_layer, iron_m, p_t, p_f, 0.011, segments=6)
        res["awning_emitted"] = True
        res["awning_style"] = "sloped"

    elif style == "curved":
        # Classic SF bullnose / quarter-ellipse curved canvas awning (8 smooth segments!)
        val_h = 0.14
        aw_bot = max(min_safe_z + val_h, oz1 - 0.22)
        aw_top = min(aw_top_lim, max(oz1 + 0.14, aw_bot + 0.36))
        rise = aw_top - aw_bot
        if rise < 0.20:
            aw_top = min(fz1 - 0.03, aw_bot + 0.28)
            rise = aw_top - aw_bot
        if rise < 0.16:
            return res
        proj = 0.66 + (seed_hash % 3) * 0.05
        n_arc = 8
        curve_pts: List[Tuple[float, float]] = []
        for k in range(n_arc + 1):
            theta = (math.pi * 0.5) * (k / n_arc)
            d = proj * math.sin(theta)
            z = aw_bot + rise * math.cos(theta)
            curve_pts.append((d, z))
        profile = curve_pts + [(proj, aw_bot - val_h)]
        _add_closed_extruded_strip(bm, uv_layer, aw_m, profile, aw_origin, t_dir, up_z, out_n, aw_w, thickness=0.018, smooth_top=True)
        _add_closed_awning_gusset(bm, uv_layer, aw_m, curve_pts, aw_bot, aw_origin, t_dir, up_z, out_n, 0.010, thick=0.016)
        _add_closed_awning_gusset(bm, uv_layer, aw_m, curve_pts, aw_bot, aw_origin, t_dir, up_z, out_n, aw_w - 0.010, thick=0.016)
        if not simple_lod:
            bar_z = aw_bot - 0.015
            _add_closed_cylinder(bm, uv_layer, iron_m, aw_origin + out_n * 0.02 + up_z * bar_z, aw_origin + t_dir * aw_w + out_n * 0.02 + up_z * bar_z, 0.012, segments=6)
            _add_closed_cylinder(bm, uv_layer, iron_m, aw_origin + out_n * (proj - 0.025) + up_z * bar_z, aw_origin + t_dir * aw_w + out_n * (proj - 0.025) + up_z * bar_z, 0.012, segments=6)
            for au in (0.04, aw_w - 0.04):
                _add_closed_cylinder(bm, uv_layer, iron_m, aw_origin + t_dir * au + out_n * 0.02 + up_z * bar_z, aw_origin + t_dir * au + out_n * (proj - 0.025) + up_z * bar_z, 0.012, segments=6)
        res["awning_emitted"] = True
        res["awning_style"] = "curved"

    else:
        # Sleek cantilevered dark-steel SF commercial marquee canopy with diagonal tension tie-rods
        mq_z = max(min_safe_z + 0.04, min(oz1 - 0.02, aw_top_lim - 0.11))
        if mq_z + 0.12 > fz1:
            return res
        proj = 0.68
        _add_closed_box(bm, uv_layer, iron_m, aw_origin + up_z * mq_z - out_n * 0.02, t_dir, up_z, out_n, aw_w, 0.105, proj + 0.02)
        # Subtle recessed soffit downlight strip underneath marquee
        if not simple_lod:
            _add_closed_box(bm, uv_layer, dl_m, aw_origin + t_dir * (aw_w * 0.30) + up_z * (mq_z - 0.012) + out_n * (proj * 0.45), t_dir, up_z, out_n, aw_w * 0.40, 0.016, 0.12)
            # Two diagonal steel tension rods anchored into upper facade wall
            anc_z = min(fz1 - 0.04, mq_z + 0.46)
            if anc_z > mq_z + 0.22:
                for tu in (u0 + 0.22, u1 - 0.22):
                    p_tip = p_a + t_dir * tu + up_z * (mq_z + 0.09) + out_n * (proj - 0.09)
                    p_anc = p_a + t_dir * tu + up_z * anc_z
                    _add_closed_cylinder(bm, uv_layer, iron_m, p_tip, p_anc, 0.011, segments=6)
                    _add_closed_box(bm, uv_layer, iron_m, p_anc - t_dir * 0.04 - up_z * 0.04 - out_n * 0.01, t_dir, up_z, out_n, 0.08, 0.08, 0.03)
        res["awning_emitted"] = True
        res["awning_style"] = "marquee"

    if stats is not None and res["awning_emitted"]:
        stats["awnings_built"] = stats.get("awnings_built", 0) + 1
    return res


# ---------------------------------------------------------------------------
# 2. RECESSED COMMERCIAL STOREFRONT BAY WITH REAL WARM INTERIOR DEPTH (2.5-3.5 m)
# ---------------------------------------------------------------------------
def _emit_warm_store_interior_room(
    bm: bmesh.types.BMesh,
    uv_layer,
    slots: MaterialSlotResolver,
    q_bl: Vector,
    t_dir: Vector,
    up_z: Vector,
    out_n: Vector,
    ow: float,
    oh: float,
    recess_d: float,
    room_d: float,
    seed_hash: int,
    *,
    simple_lod: bool = False,
    is_lobby: bool = False,
) -> None:
    """Emit a watertight 2.5-3.5 m deep dim-warm commercial interior room with 3D parallax depth."""
    in_n = -out_n
    back_keys = ("interior_cafe", "interior_market", "interior_studio")
    back_m = slots.idx(back_keys[seed_hash % len(back_keys)])
    side_m = slots.idx("interior_brick" if (seed_hash % 3 == 0) else "interior_plaster")
    floor_m = slots.idx("interior_floor")
    ceil_m = slots.idx("interior_ceiling")
    wood_m = slots.idx("interior_wood")
    iron_m = slots.idx("wrought_iron")
    glow_m = slots.idx("pendant_glow")
    menu_m = slots.idx("menu_board_0" if (seed_hash % 2 == 0) else "menu_board_1")
    accent_ms = (slots.idx("merch_accent_a"), slots.idx("merch_accent_b"), slots.idx("merch_accent_c"))

    wall_t = 0.08
    room_start_d = recess_d + 0.055
    back_d = recess_d + room_d

    # Watertight room enclosure slabs: back wall, left/right side walls, floor, ceiling (zero light leaks!)
    # Back wall mapped [0..1]x[0..1] on its outward (+out_n) face facing the storefront glass!
    _add_closed_box(
        bm, uv_layer, back_m,
        q_bl + in_n * (back_d + wall_t),
        t_dir, up_z, out_n,
        ow, oh, wall_t,
        unit_uv_front=True,
    )
    if not simple_lod:
        d_span = max(0.4, back_d - room_start_d)
        _add_closed_box(bm, uv_layer, side_m, q_bl - t_dir * wall_t + in_n * back_d, t_dir, up_z, out_n, wall_t, oh, d_span)
        _add_closed_box(bm, uv_layer, side_m, q_bl + t_dir * ow + in_n * back_d, t_dir, up_z, out_n, wall_t, oh, d_span)
        _add_closed_box(bm, uv_layer, floor_m, q_bl - up_z * wall_t + in_n * back_d, t_dir, up_z, out_n, ow, wall_t, d_span)
        _add_closed_box(bm, uv_layer, ceil_m, q_bl + up_z * oh + in_n * back_d, t_dir, up_z, out_n, ow, wall_t, d_span)

        # Localized warm 2900K hanging pendant lamps (glowing frosted globes under matte dome shades)
        trof_m = slots.idx("interior_troffer")
        n_lamps = max(1, min(3, int(round(ow / 1.25))))
        lamp_d = recess_d + min(0.95, room_d * 0.32)
        shade_z = max(oh * 0.65, oh - 0.66)
        for lk in range(n_lamps):
            lu = ow * ((lk + 0.5) / n_lamps)
            p_ceil = q_bl + t_dir * lu + up_z * oh + in_n * lamp_d
            p_sh_top = q_bl + t_dir * lu + up_z * (shade_z + 0.12) + in_n * lamp_d
            p_sh_bot = q_bl + t_dir * lu + up_z * (shade_z + 0.01) + in_n * lamp_d
            p_bulb_bot = q_bl + t_dir * lu + up_z * (shade_z - 0.10) + in_n * lamp_d
            _add_closed_cylinder(bm, uv_layer, iron_m, p_sh_top, p_ceil, 0.009, segments=6)
            _add_closed_cylinder(bm, uv_layer, iron_m, p_sh_bot, p_sh_top, 0.145, segments=10)
            _add_closed_cylinder(bm, uv_layer, glow_m, p_bulb_bot, p_sh_bot + up_z * 0.02, 0.082, segments=8)

        # Recessed warm linear ceiling cove/troffer illuminating interior counter, shelves & walls naturally via Cycles GI!
        if ow >= 1.10 and room_d >= 1.50:
            tr_w = max(0.60, ow - 0.45)
            tr_d = min(0.28, room_d * 0.14)
            _add_closed_box(
                bm, uv_layer, trof_m,
                q_bl + t_dir * ((ow - tr_w) * 0.5) + up_z * (oh - 0.022) + in_n * (recess_d + room_d * 0.52 + tr_d),
                t_dir, up_z, out_n,
                tr_w, 0.020, tr_d,
            )

        # Second deeper interior pendant row on wide deep shops (`room_d >= 2.6 m`) for layered depth glow!
        if room_d >= 2.6 and (not is_lobby):
            back_lamp_d = recess_d + room_d * 0.72
            bl_u = ow * 0.5
            p_bc = q_bl + t_dir * bl_u + up_z * oh + in_n * back_lamp_d
            p_bs = q_bl + t_dir * bl_u + up_z * (shade_z + 0.14) + in_n * back_lamp_d
            _add_closed_cylinder(bm, uv_layer, iron_m, p_bs, p_bc, 0.009, segments=6)
            _add_closed_cylinder(bm, uv_layer, glow_m, p_bs - up_z * 0.12, p_bs, 0.085, segments=8)

        if is_lobby:
            # Side counter / reception desk silhouette inside commercial lobby
            if ow >= 1.1:
                cw = min(0.85, ow * 0.42)
                _add_closed_box(
                    bm, uv_layer, wood_m,
                    q_bl + t_dir * (ow - cw - 0.08) + in_n * (recess_d + room_d * 0.68),
                    t_dir, up_z, out_n,
                    cw, min(0.92, oh * 0.38), 0.52,
                )
            return

        # Foreground window display sill counter (0.36 m behind glass) + small tabletop props!
        cnt_h = min(0.74, oh * 0.29)
        cnt_d = 0.46
        cnt_u0 = 0.08
        cnt_w = max(0.30, ow - 0.16)
        _add_closed_box(
            bm, uv_layer, wood_m,
            q_bl + t_dir * cnt_u0 + in_n * (recess_d + 0.34 + cnt_d),
            t_dir, up_z, out_n,
            cnt_w, cnt_h, cnt_d,
        )
        # Subtle counter top overhang slab
        _add_closed_box(
            bm, uv_layer, accent_ms[2],
            q_bl + t_dir * (cnt_u0 - 0.02) + up_z * cnt_h + in_n * (recess_d + 0.32 + cnt_d),
            t_dir, up_z, out_n,
            cnt_w + 0.04, 0.036, cnt_d + 0.04,
        )
        # Muted display vessels / cafe cups / small prop silhouettes on foreground display counter
        n_props = max(1, min(4, int(cnt_w // 0.65)))
        for pk in range(n_props):
            ph = seed_hash + pk * 23
            if (ph % 4) == 0:
                continue
            pu = cnt_u0 + (pk + 0.35) * (cnt_w / n_props)
            pr = 0.065 + (ph % 3) * 0.022
            pht = 0.16 + ((ph // 3) % 3) * 0.075
            p_base = q_bl + t_dir * pu + up_z * (cnt_h + 0.036) + in_n * (recess_d + 0.55)
            _add_closed_cylinder(bm, uv_layer, accent_ms[ph % 3], p_base, p_base + up_z * pht, pr, segments=8)

        # Mid-depth interior counter / partition column (`~1.55 m` back) for authentic walking-POV parallax!
        if ow >= 2.1 and room_d >= 2.5:
            part_u = ow * (0.34 if (seed_hash % 2 == 0) else 0.62)
            _add_closed_box(
                bm, uv_layer, side_m,
                q_bl + t_dir * part_u + in_n * (recess_d + room_d * 0.62),
                t_dir, up_z, out_n,
                0.24, oh - 0.04, 0.62,
            )
            # Mid-depth interior service bar / table silhouette
            bar_u0 = 0.18 if (seed_hash % 2 != 0) else (part_u + 0.32)
            bar_w = min(1.35, max(0.0, ow - bar_u0 - 0.20))
            if bar_w >= 0.55:
                _add_closed_box(
                    bm, uv_layer, wood_m,
                    q_bl + t_dir * bar_u0 + in_n * (recess_d + room_d * 0.66),
                    t_dir, up_z, out_n,
                    bar_w, min(0.95, oh * 0.38), 0.56,
                )

        # Rear stocked wooden shelving tiers against back wall (subtle silhouette texture!)
        if oh >= 1.65 and ow >= 1.1:
            sh_w = max(0.40, ow - 0.30)
            for si_idx, sh_frac in enumerate((0.44, 0.62, 0.78)):
                sz = oh * sh_frac
                _add_closed_box(
                    bm, uv_layer, wood_m,
                    q_bl + t_dir * 0.15 + up_z * sz + in_n * (back_d - 0.02),
                    t_dir, up_z, out_n,
                    sh_w, 0.038, 0.28,
                )
                n_items = max(2, min(5, int(sh_w // 0.42)))
                for ik in range(n_items):
                    ih = seed_hash + si_idx * 19 + ik * 31
                    if (ih % 3) == 0:
                        continue
                    iw = 0.13 + (ih % 3) * 0.055
                    iht = min(oh * 0.13, 0.15 + ((ih // 3) % 3) * 0.05)
                    iu = 0.18 + (ik + 0.20) * (sh_w / n_items)
                    if iu + iw < ow - 0.18:
                        _add_closed_box(
                            bm, uv_layer, accent_ms[ih % 3],
                            q_bl + t_dir * iu + up_z * (sz + 0.038) + in_n * (back_d - 0.03),
                            t_dir, up_z, out_n,
                            iw, iht, 0.16,
                        )

        # Framed non-brand interior menu chalkboard / poster card (`unit_uv_front=True`, ZERO text!)
        if (seed_hash % 10) < 7 and ow >= 1.15 and oh >= 1.45:
            card_w = min(0.56, ow * 0.26)
            card_h = min(0.68, oh * 0.30)
            card_u0 = ow * (0.12 if (seed_hash % 2 == 0) else (0.88 - card_w / ow))
            card_z0 = oh * 0.38
            _add_closed_box(
                bm, uv_layer, menu_m,
                q_bl + t_dir * card_u0 + up_z * card_z0 + in_n * (recess_d + 0.28),
                t_dir, up_z, out_n,
                card_w, card_h, 0.028,
                unit_uv_front=True,
            )


def estimate_safe_interior_depth(
    p_mid: Vector,
    in_n: Vector,
    footprint_xy: Sequence[Tuple[float, float]],
    min_depth_m: float = 1.20,
    max_depth_m: float = 3.45,
    wall_margin_m: float = 0.35,
) -> float:
    """Ray-cast inward from `p_mid` along `in_n` against a building's 2D footprint so interior rooms
    never poke out the opposite wall of a narrow wing (protects Gate N1 zero-overlap!).
    """
    n = len(footprint_xy)
    if n < 3:
        return max_depth_m
    ox, oy = float(p_mid.x), float(p_mid.y)
    dx, dy = float(in_n.x), float(in_n.y)
    d_len = math.hypot(dx, dy)
    if d_len < 1e-6:
        return max_depth_m
    dx /= d_len
    dy /= d_len
    best_t = max_depth_m + wall_margin_m + 1.0
    for i in range(n):
        x1, y1 = float(footprint_xy[i][0]), float(footprint_xy[i][1])
        x2, y2 = float(footprint_xy[(i + 1) % n][0]), float(footprint_xy[(i + 1) % n][1])
        ex, ey = x2 - x1, y2 - y1
        denom = dx * ey - dy * ex
        if abs(denom) < 1e-9:
            continue
        rx, ry = x1 - ox, y1 - oy
        t = (rx * ey - ry * ex) / denom
        u = (rx * dy - ry * dx) / denom
        if t > 0.25 and -1e-4 <= u <= 1.0 + 1e-4:
            if t < best_t:
                best_t = t
    safe = best_t - wall_margin_m
    return max(min_depth_m, min(max_depth_m, safe))


def emit_commercial_storefront_bay(
    bm: bmesh.types.BMesh,
    uv_layer,
    slots: MaterialSlotResolver,
    p_a: Vector,
    t_dir: Vector,
    up_z: Vector,
    out_n: Vector,
    u0: float,
    u1: float,
    band_z0: float,
    oz0: float,
    oz1: float,
    fz1: float,
    base_z: float,
    edge_hi_z: float,
    street_bvh: Any,
    seed_hash: int,
    *,
    wall_mat_idx: int = 0,
    plinth_mat_idx: int = 1,
    trim_mat_idx: int = 2,
    is_street_facing: bool = True,
    simple_lod: bool = False,
    emit_awning: bool = True,
    emit_fascia: bool = True,
    max_room_depth_m: float = 3.50,
    stats: Optional[dict] = None,
) -> dict:
    """Emit a complete Stage 2 commercial storefront bay (bulkhead, recessed mullions, clearcoat
    Fresnel glass, 2.5-3.5 m deep dim-warm interior room, plus optional weathered matte awning & fascia).
    """
    ow = u1 - u0
    oh = oz1 - oz0
    res = {"storefront_emitted": False, "room_depth_m": 0.0, "awning_style": None}
    if ow < 0.70 or oh < 0.85:
        return res

    in_n = -out_n
    recess_d = 0.24 if not simple_lod else 0.16
    # Authentic 2.5 - 3.5 m warm commercial interior room depth (clamped safely if thin wing)!
    target_d = 2.60 + ((seed_hash % 9) / 8.0) * 0.85
    room_d = max(0.85, min(max_room_depth_m, target_d))

    mull_keys = ("mullion_dark", "mullion_bronze", "mullion_wood")
    mull_m = slots.idx(mull_keys[seed_hash % len(mull_keys)])
    glass_m = slots.idx("glass_storefront")
    bulk_keys = ("bulkhead_tile", "bulkhead_wood", "bulkhead_stone")
    bulk_m = slots.idx(bulk_keys[(seed_hash // 5) % len(bulk_keys)])

    # 1. Ground-grounded Storefront Bulkhead Kneewall (buried -0.40 m below lowest sampled ground!)
    g_samples = []
    for gf in (0.10, 0.50, 0.90):
        pt = p_a + t_dir * (u0 + ow * gf) + out_n * 0.30
        gz = _sample_ground_z(street_bvh, pt.x, pt.y, fz1 + 4.0)
        if gz is not None:
            g_samples.append(gz)
    bulk_bot = min(band_z0 - 0.15, (min(g_samples) - 0.45) if g_samples else (band_z0 - 0.45))
    bulk_h = oz0 - bulk_bot
    if bulk_h > 0.05:
        # Recessed watertight bulkhead wall slab
        _add_closed_box(bm, uv_layer, bulk_m, p_a + t_dir * u0 + up_z * bulk_bot + in_n * 0.18, t_dir, up_z, out_n, ow, bulk_h, 0.14)
        # Protective dark mop-kick base trim near sidewalk level
        kick_z = max(bulk_bot, (min(g_samples) - 0.10) if g_samples else (band_z0 - 0.08))
        kick_h = min(0.14, max(0.05, oz0 - kick_z - 0.12))
        if not simple_lod and kick_h > 0.04:
            _add_closed_box(bm, uv_layer, mull_m, p_a + t_dir * u0 + up_z * kick_z + in_n * 0.06, t_dir, up_z, out_n, ow, kick_h, 0.05)
        # Recessed wood/metal decorative bulkhead panels across wide shopfronts
        vis_bulk_h = oz0 - max(band_z0, kick_z + kick_h)
        if (not simple_lod) and vis_bulk_h >= 0.24 and ow >= 1.0:
            n_pan = max(1, min(4, int(round(ow / 1.15))))
            pw_slot = (ow - 0.14) / n_pan
            p_z0 = max(band_z0, kick_z + kick_h) + 0.05
            p_ht = max(0.10, oz0 - p_z0 - 0.09)
            for pk in range(n_pan):
                pu = u0 + 0.07 + pk * pw_slot + 0.05
                pw = max(0.18, pw_slot - 0.10)
                _add_closed_box(bm, uv_layer, mull_m, p_a + t_dir * pu + up_z * p_z0 + in_n * 0.065, t_dir, up_z, out_n, pw, p_ht, 0.032)

    # Projecting beveled storefront sill ledge right at oz0
    _add_closed_box(
        bm, uv_layer, trim_mat_idx,
        p_a + t_dir * (u0 - 0.04) + up_z * (oz0 - 0.075) + in_n * (recess_d + 0.04),
        t_dir, up_z, out_n,
        ow + 0.08, 0.078, recess_d + 0.088,
    )

    # 2. Watertight Recessed Jambs & Head Reveal Slabs (0.08 m thick -> zero gaps or non-manifold edges!)
    q_bl = p_a + t_dir * u0 + up_z * oz0
    j_t = 0.08
    _add_closed_box(bm, uv_layer, wall_mat_idx, q_bl - t_dir * j_t + in_n * (recess_d + 0.04), t_dir, up_z, out_n, j_t, oh, recess_d + 0.04)
    _add_closed_box(bm, uv_layer, wall_mat_idx, q_bl + t_dir * ow + in_n * (recess_d + 0.04), t_dir, up_z, out_n, j_t, oh, recess_d + 0.04)
    _add_closed_box(bm, uv_layer, trim_mat_idx, q_bl - t_dir * 0.04 + up_z * oz1 - up_z * oz0 + in_n * (recess_d + 0.04), t_dir, up_z, out_n, ow + 0.08, 0.10, recess_d + 0.082)

    # 3. Extruded Aluminum/Wood Storefront Perimeter Frame, Vertical Mullions & Transom Bar
    ft = 0.066
    fd = 0.082
    f_back = in_n * (recess_d + 0.035)
    _add_closed_box(bm, uv_layer, mull_m, q_bl + f_back, t_dir, up_z, out_n, ow, ft, fd)                           # bottom sill track
    _add_closed_box(bm, uv_layer, mull_m, q_bl + up_z * (oh - ft) + f_back, t_dir, up_z, out_n, ow, ft, fd)        # top head track
    _add_closed_box(bm, uv_layer, mull_m, q_bl + up_z * ft + f_back, t_dir, up_z, out_n, ft, max(0.05, oh - 2 * ft), fd)
    _add_closed_box(bm, uv_layer, mull_m, q_bl + t_dir * (ow - ft) + up_z * ft + f_back, t_dir, up_z, out_n, ft, max(0.05, oh - 2 * ft), fd)

    if not simple_lod:
        n_panes = max(1, min(4, int(round(ow / 1.20))))
        for pk in range(1, n_panes):
            mu = ow * (pk / n_panes)
            # Stepped T-mullion (main structural post + slim front pressure cap)
            _add_closed_box(bm, uv_layer, mull_m, q_bl + t_dir * (mu - 0.026) + up_z * ft + f_back, t_dir, up_z, out_n, 0.052, max(0.05, oh - 2 * ft), fd)
            _add_closed_box(bm, uv_layer, mull_m, q_bl + t_dir * (mu - 0.016) + up_z * ft + f_back + out_n * fd, t_dir, up_z, out_n, 0.032, max(0.05, oh - 2 * ft), 0.018)
        if oh >= 1.75:
            tr_z = oh - 0.48
            _add_closed_box(bm, uv_layer, mull_m, q_bl + up_z * tr_z + f_back, t_dir, up_z, out_n, ow, 0.064, fd + 0.016)

    # 4. Watertight 14 mm Clearcoat Fresnel Glass Pane (`roughness ~0.06`, backfacing transparent exit!)
    g_thick = 0.014
    _add_closed_box(
        bm, uv_layer, glass_m,
        q_bl + t_dir * (ft * 0.6) + up_z * (ft * 0.6) + in_n * (recess_d + 0.022 + g_thick),
        t_dir, up_z, out_n,
        max(0.10, ow - 1.2 * ft), max(0.10, oh - 1.2 * ft), g_thick,
    )

    # 5. Deep Warm Dim Commercial Interior Room (2.6-3.45 m deep!)
    _emit_warm_store_interior_room(
        bm, uv_layer, slots, q_bl, t_dir, up_z, out_n, ow, oh, recess_d, room_d, seed_hash,
        simple_lod=simple_lod, is_lobby=False,
    )

    # 6. Optional Weathered Matte SF Awning & Blank Architectural Fascia
    if emit_awning and is_street_facing:
        aw_res = emit_storefront_awning_and_fascia(
            bm, uv_layer, slots, p_a, t_dir, up_z, out_n, u0, u1, oz1, fz1, edge_hi_z, seed_hash,
            simple_lod=simple_lod, emit_fascia=emit_fascia, stats=stats,
        )
        res["awning_style"] = aw_res["awning_style"]

    res["storefront_emitted"] = True
    res["room_depth_m"] = round(room_d, 2)
    if stats is not None:
        stats["storefronts_built"] = stats.get("storefronts_built", 0) + 1
    return res


# ---------------------------------------------------------------------------
# 3. RECESSED COMMERCIAL ENTRY ALCOVE WITH TILE THRESHOLD & PUSH-BAR GLASS DOOR
# ---------------------------------------------------------------------------
def emit_commercial_entry_alcove(
    bm: bmesh.types.BMesh,
    uv_layer,
    slots: MaterialSlotResolver,
    p_a: Vector,
    t_dir: Vector,
    up_z: Vector,
    out_n: Vector,
    u0: float,
    u1: float,
    oz0: float,
    oz1: float,
    skirt_z: float,
    seed_hash: int,
    *,
    wall_mat_idx: int = 0,
    plinth_mat_idx: int = 1,
    trim_mat_idx: int = 2,
    simple_lod: bool = False,
    max_lobby_depth_m: float = 3.20,
    stats: Optional[dict] = None,
) -> dict:
    """Emit a recessed SF commercial entry alcove with mosaic tile threshold, vestibule downlight,
    full-glass single/double door(s), 3D stainless push-bar, and deep warm dim interior lobby.
    """
    ow = u1 - u0
    oh = oz1 - oz0
    res = {"alcove_emitted": False, "double_door": False}
    if ow < 0.85 or oh < 1.85:
        return res

    in_n = -out_n
    d_depth = 1.02 + (seed_hash % 3) * 0.11  # 1.02 - 1.24 m deep SF entry alcove!
    q_bl = p_a + t_dir * u0 + up_z * oz0

    mull_m = slots.idx("mullion_dark" if (seed_hash % 2 == 0) else "mullion_bronze")
    glass_m = slots.idx("glass_storefront")
    steel_m = slots.idx("stainless")
    iron_m = slots.idx("wrought_iron")
    dl_m = slots.idx("alcove_downlight")
    mat_m = slots.idx("doormat")
    tile_keys = ("alcove_tile_hex", "alcove_tile_checker", "alcove_tile_terracotta")
    tile_m = slots.idx(tile_keys[seed_hash % len(tile_keys)])
    ceil_m = slots.idx("interior_ceiling")

    # 1. Grounded Mosaic Tile Threshold Floor (solid slab buried down to `skirt_z`!)
    fl_bot = min(skirt_z, oz0 - 0.85)
    fl_h = max(0.15, oz0 - fl_bot)
    _add_closed_box(bm, uv_layer, plinth_mat_idx, p_a + t_dir * u0 + up_z * fl_bot + in_n * (d_depth + 0.12), t_dir, up_z, out_n, ow, max(0.05, fl_h - 0.04), d_depth + 0.12)
    _add_closed_box(bm, uv_layer, tile_m, p_a + t_dir * u0 + up_z * (oz0 - 0.04) + in_n * (d_depth + 0.08), t_dir, up_z, out_n, ow, 0.04, d_depth + 0.08)

    # Recessed dark coir entrance doormat + brushed aluminum threshold strip right at door line
    if not simple_lod:
        dm_w = min(ow - 0.16, 0.96)
        dm_d = min(d_depth - 0.24, 0.62)
        if dm_w > 0.35 and dm_d > 0.28:
            _add_closed_box(
                bm, uv_layer, mat_m,
                q_bl + t_dir * ((ow - dm_w) * 0.5) + in_n * (d_depth - 0.08),
                t_dir, up_z, out_n,
                dm_w, 0.014, dm_d,
            )
        _add_closed_box(bm, uv_layer, steel_m, q_bl + in_n * (d_depth + 0.04), t_dir, up_z, out_n, ow, 0.016, 0.09)

    # 2. Recessed Alcove Cheek Walls (framed flanking glass sidelights over low bulkhead) & Lit Ceiling Soffit
    cheek_t = 0.09
    _add_closed_box(bm, uv_layer, ceil_m, q_bl + up_z * oh + in_n * (d_depth + 0.10), t_dir, up_z, out_n, ow, 0.10, d_depth + 0.10)
    # Recessed warm canister downlight in alcove ceiling
    if not simple_lod:
        p_dl = q_bl + t_dir * (ow * 0.5) + up_z * oh + in_n * (d_depth * 0.52)
        _add_closed_cylinder(bm, uv_layer, iron_m, p_dl - up_z * 0.014, p_dl + up_z * 0.01, 0.095, segments=10)
        _add_closed_cylinder(bm, uv_layer, dl_m, p_dl - up_z * 0.018, p_dl - up_z * 0.005, 0.072, segments=10)

    # Left & right alcove side walls (bulkhead + framed glass display vitrine with warm interior backing!)
    bulk_ch = min(0.54, oh * 0.22)
    int_cheek_m = slots.idx("interior_plaster")
    for is_left, side_x in ((True, -cheek_t), (False, ow)):
        _add_closed_box(bm, uv_layer, wall_mat_idx, q_bl + t_dir * side_x + in_n * (d_depth + 0.06), t_dir, up_z, out_n, cheek_t, bulk_ch, d_depth + 0.06)
        _add_closed_box(bm, uv_layer, mull_m, q_bl + t_dir * side_x + up_z * bulk_ch + in_n * (d_depth + 0.06), t_dir, up_z, out_n, cheek_t, 0.055, d_depth + 0.06)
        _add_closed_box(bm, uv_layer, mull_m, q_bl + t_dir * side_x + up_z * (oh - 0.06) + in_n * (d_depth + 0.06), t_dir, up_z, out_n, cheek_t, 0.06, d_depth + 0.06)
        _add_closed_box(bm, uv_layer, mull_m, q_bl + t_dir * side_x + up_z * bulk_ch + in_n * 0.06, t_dir, up_z, out_n, cheek_t, oh - bulk_ch, 0.06)
        _add_closed_box(bm, uv_layer, mull_m, q_bl + t_dir * side_x + up_z * bulk_ch + in_n * (d_depth + 0.06), t_dir, up_z, out_n, cheek_t, oh - bulk_ch, 0.06)
        # Side display glazing panel + warm plaster display backing slab behind it (zero hollow wall piers!)
        gl_x = side_x + (cheek_t - 0.022 if is_left else 0.008)
        bk_x = side_x + (0.0 if is_left else cheek_t - 0.040)
        _add_closed_box(bm, uv_layer, glass_m, q_bl + t_dir * gl_x + up_z * (bulk_ch + 0.05) + in_n * d_depth, t_dir, up_z, out_n, 0.014, max(0.2, oh - bulk_ch - 0.11), max(0.15, d_depth - 0.06))
        _add_closed_box(bm, uv_layer, int_cheek_m, q_bl + t_dir * bk_x + up_z * (bulk_ch + 0.05) + in_n * d_depth, t_dir, up_z, out_n, 0.040, max(0.2, oh - bulk_ch - 0.11), max(0.15, d_depth - 0.06))

    # Molded outer entry surround header trim
    _add_closed_box(bm, uv_layer, trim_mat_idx, q_bl - t_dir * 0.06 + up_z * oh + in_n * 0.02, t_dir, up_z, out_n, ow + 0.12, 0.11, 0.075)

    # 3. Full-Glass Commercial Aluminum/Wood Door Leaf(s) + Transom + 3D Stainless Push-Bar!
    d_off = in_n * d_depth
    transom_z = min(oz1 - 0.28, oz0 + 2.12)
    door_h = transom_z - oz0
    # Outer door frame jambs & transom bar
    _add_closed_box(bm, uv_layer, mull_m, q_bl + d_off - out_n * 0.03, t_dir, up_z, out_n, 0.065, oh, 0.075)
    _add_closed_box(bm, uv_layer, mull_m, q_bl + t_dir * (ow - 0.065) + d_off - out_n * 0.03, t_dir, up_z, out_n, 0.065, oh, 0.075)
    _add_closed_box(bm, uv_layer, mull_m, q_bl + up_z * (oh - 0.065) + d_off - out_n * 0.03, t_dir, up_z, out_n, ow, 0.065, 0.075)
    _add_closed_box(bm, uv_layer, mull_m, q_bl + up_z * (door_h - 0.03) + d_off - out_n * 0.03, t_dir, up_z, out_n, ow, 0.068, 0.075)

    # Transom glazing above door
    if oz1 > transom_z + 0.12:
        _add_closed_box(
            bm, uv_layer, glass_m,
            q_bl + t_dir * 0.065 + up_z * (door_h + 0.038) + d_off - out_n * 0.01,
            t_dir, up_z, out_n,
            max(0.10, ow - 0.13), max(0.08, oh - door_h - 0.103), 0.014,
        )

    # Single or double full-glass commercial door leaf(s)
    is_double = ow >= 1.52
    res["double_door"] = is_double
    inner_u0 = 0.065
    inner_w = ow - 0.13
    n_leaves = 2 if is_double else 1
    leaf_w = (inner_w - (0.012 if is_double else 0.0)) / n_leaves

    for li in range(n_leaves):
        lu = inner_u0 + li * (leaf_w + 0.012)
        lb = q_bl + t_dir * lu + d_off
        stile = 0.082
        kick = 0.24
        # Bottom kickplate, left/right stiles, top rail
        _add_closed_box(bm, uv_layer, mull_m, lb - out_n * 0.025, t_dir, up_z, out_n, leaf_w, kick, 0.052)
        _add_closed_box(bm, uv_layer, mull_m, lb + up_z * (door_h - 0.11) - out_n * 0.025, t_dir, up_z, out_n, leaf_w, 0.085, 0.052)
        _add_closed_box(bm, uv_layer, mull_m, lb + up_z * kick - out_n * 0.025, t_dir, up_z, out_n, stile, max(0.2, door_h - kick - 0.11), 0.052)
        _add_closed_box(bm, uv_layer, mull_m, lb + t_dir * (leaf_w - stile) + up_z * kick - out_n * 0.025, t_dir, up_z, out_n, stile, max(0.2, door_h - kick - 0.11), 0.052)
        # Door glazing lite (14 mm Fresnel clearcoat glass)
        _add_closed_box(
            bm, uv_layer, glass_m,
            lb + t_dir * stile + up_z * kick - out_n * 0.008,
            t_dir, up_z, out_n,
            max(0.10, leaf_w - 2 * stile), max(0.20, door_h - kick - 0.11), 0.014,
        )
        if not simple_lod:
            # 3D Stainless Steel Horizontal Push-Bar (waist height ~0.98 m) + mounting brackets
            bar_z = 0.98
            pb0 = lb + t_dir * (stile + 0.03) + up_z * bar_z + out_n * 0.065
            pb1 = lb + t_dir * (leaf_w - stile - 0.03) + up_z * bar_z + out_n * 0.065
            _add_closed_cylinder(bm, uv_layer, steel_m, pb0, pb1, 0.017, segments=8)
            _add_closed_cylinder(bm, uv_layer, steel_m, pb0 - out_n * 0.048, pb0, 0.013, segments=6)
            _add_closed_cylinder(bm, uv_layer, steel_m, pb1 - out_n * 0.048, pb1, 0.013, segments=6)
            # Vertical exterior stainless D-pull handle on lock stile
            pull_u = (leaf_w - stile * 0.5) if (not is_double or li == 0) else (stile * 0.5)
            pp0 = lb + t_dir * pull_u + up_z * (bar_z - 0.12) + out_n * 0.072
            pp1 = lb + t_dir * pull_u + up_z * (bar_z + 0.22) + out_n * 0.072
            _add_closed_cylinder(bm, uv_layer, steel_m, pp0, pp1, 0.014, segments=8)
            _add_closed_cylinder(bm, uv_layer, steel_m, pp0 - out_n * 0.052, pp0, 0.011, segments=6)
            _add_closed_cylinder(bm, uv_layer, steel_m, pp1 - out_n * 0.052, pp1, 0.011, segments=6)
            # Overhead hydraulic door closer box on top rail
            _add_closed_box(bm, uv_layer, mull_m, lb + t_dir * (leaf_w * 0.20) + up_z * (door_h - 0.095) + out_n * 0.025, t_dir, up_z, out_n, min(0.24, leaf_w * 0.35), 0.052, 0.045)

    # 4. Warm Dim Interior Lobby Behind Commercial Door (2.6-3.1 m deep — ZERO pitch-black hole!)
    lobby_d = max(0.90, min(max_lobby_depth_m, 2.65 + (seed_hash % 4) * 0.15))
    _emit_warm_store_interior_room(
        bm, uv_layer, slots, q_bl, t_dir, up_z, out_n, ow, oh, d_depth + 0.03, lobby_d, seed_hash + 7,
        simple_lod=simple_lod, is_lobby=True,
    )

    res["alcove_emitted"] = True
    if stats is not None:
        stats["commercial_alcoves_built"] = stats.get("commercial_alcoves_built", 0) + 1
    return res


# ---------------------------------------------------------------------------
# 4. RESIDENTIAL ENTRYWAYS, HARDWARE & HILL-GROUNDED SF STOOPS
# ---------------------------------------------------------------------------
def emit_residential_entry_and_stoop(
    bm: bmesh.types.BMesh,
    uv_layer,
    slots: MaterialSlotResolver,
    p_a: Vector,
    t_dir: Vector,
    up_z: Vector,
    out_n: Vector,
    u0: float,
    u1: float,
    oz0: float,
    oz1: float,
    ground_z: float,
    skirt_z: float,
    street_bvh: Any,
    seed_hash: int,
    *,
    wall_mat_idx: int = 0,
    plinth_mat_idx: int = 1,
    trim_mat_idx: int = 2,
    is_clapboard: bool = False,
    flush_with_sidewalk: bool = False,
    max_stoop_proj_m: float = 1.15,
    clear_of_garages: bool = True,
    simple_lod: bool = False,
    stats: Optional[dict] = None,
) -> dict:
    """Emit a recessed SF residential entryway (door, transom, brass hardware, mail slot/buzzer,
    non-identifying house plaque) + strictly `street_bvh`-grounded SF concrete/wood stoop & handrails.
    """
    ow = u1 - u0
    oh = oz1 - oz0
    res = {"entry_emitted": False, "stoop_emitted": False, "stoop_steps": 0, "min_stoop_bot_z": oz0}
    if ow < 0.78 or oh < 1.80:
        return res

    in_n = -out_n
    q_bl = p_a + t_dir * u0 + up_z * oz0
    d_depth = (0.92 if flush_with_sidewalk else 0.62) + (seed_hash % 3) * 0.06
    d_off = in_n * d_depth

    door_keys = ("door_espresso", "door_burgundy", "door_forest", "door_navy", "door_ochre")
    door_m = slots.idx(door_keys[seed_hash % len(door_keys)])
    glass_m = slots.idx("glass_storefront")
    mull_m = slots.idx("mullion_wood" if is_clapboard else "mullion_dark")
    brass_m = slots.idx("brass")
    iron_m = slots.idx("wrought_iron")
    tile_m = slots.idx("alcove_tile_hex" if (seed_hash % 2 == 0) else "alcove_tile_checker")
    plaque_m = slots.idx(("house_plaque_0", "house_plaque_1", "house_plaque_2")[seed_hash % 3])
    int_warm_m = slots.idx("interior_plaster")
    ceil_m = slots.idx("interior_ceiling")
    sconce_glow_m = slots.idx("alcove_downlight")

    # 1. Watertight Recessed Entry Vestibule Shell & Buried Landing Floor
    v_t = 0.08
    fl_bot = min(skirt_z, ground_z - 0.85)
    _add_closed_box(bm, uv_layer, plinth_mat_idx, p_a + t_dir * u0 + up_z * fl_bot + in_n * (d_depth + 0.08), t_dir, up_z, out_n, ow, max(0.05, oz0 - fl_bot - 0.04), d_depth + 0.08)
    _add_closed_box(bm, uv_layer, tile_m, p_a + t_dir * u0 + up_z * (oz0 - 0.04) + in_n * (d_depth + 0.08), t_dir, up_z, out_n, ow, 0.04, d_depth + 0.08)
    _add_closed_box(bm, uv_layer, wall_mat_idx, q_bl - t_dir * v_t + in_n * (d_depth + 0.08), t_dir, up_z, out_n, v_t, oh, d_depth + 0.08)
    _add_closed_box(bm, uv_layer, wall_mat_idx, q_bl + t_dir * ow + in_n * (d_depth + 0.08), t_dir, up_z, out_n, v_t, oh, d_depth + 0.08)
    _add_closed_box(bm, uv_layer, ceil_m, q_bl + up_z * oh + in_n * (d_depth + 0.08), t_dir, up_z, out_n, ow, 0.09, d_depth + 0.08)

    # Molded classical SF outer entry portal pilasters & projecting pediment cornice
    if not simple_lod:
        _add_closed_box(bm, uv_layer, trim_mat_idx, q_bl - t_dir * 0.095 + in_n * 0.02, t_dir, up_z, out_n, 0.095, oh + 0.02, 0.062)
        _add_closed_box(bm, uv_layer, trim_mat_idx, q_bl + t_dir * ow + in_n * 0.02, t_dir, up_z, out_n, 0.095, oh + 0.02, 0.062)
        _add_closed_box(bm, uv_layer, trim_mat_idx, q_bl - t_dir * 0.12 + up_z * oh + in_n * 0.02, t_dir, up_z, out_n, ow + 0.24, 0.145, 0.095)
        _add_closed_box(bm, uv_layer, trim_mat_idx, q_bl - t_dir * 0.15 + up_z * (oh + 0.13) + in_n * 0.02, t_dir, up_z, out_n, ow + 0.30, 0.055, 0.135)
        # Small porch ceiling globe inside vestibule
        p_gl = q_bl + t_dir * (ow * 0.5) + up_z * oh + in_n * (d_depth * 0.50)
        _add_closed_cylinder(bm, uv_layer, brass_m, p_gl - up_z * 0.025, p_gl + up_z * 0.005, 0.068, segments=8)
        _add_closed_cylinder(bm, uv_layer, sconce_glow_m, p_gl - up_z * 0.095, p_gl - up_z * 0.020, 0.056, segments=8)

    # 2. SF 6-Panel / Glazed-Upper Painted Wood Front Door + Transom + Warm Interior Hallway
    transom_z = min(oz1 - 0.26, oz0 + 2.06)
    door_h = transom_z - oz0
    # Outer door frame
    _add_closed_box(bm, uv_layer, mull_m, q_bl + d_off - out_n * 0.03, t_dir, up_z, out_n, 0.058, oh, 0.072)
    _add_closed_box(bm, uv_layer, mull_m, q_bl + t_dir * (ow - 0.058) + d_off - out_n * 0.03, t_dir, up_z, out_n, 0.058, oh, 0.072)
    _add_closed_box(bm, uv_layer, mull_m, q_bl + up_z * (door_h - 0.025) + d_off - out_n * 0.03, t_dir, up_z, out_n, ow, 0.062, 0.075)
    _add_closed_box(bm, uv_layer, mull_m, q_bl + up_z * (oh - 0.058) + d_off - out_n * 0.03, t_dir, up_z, out_n, ow, 0.058, 0.072)

    # Door leaf slab
    leaf_u0 = 0.058
    leaf_w = max(0.45, ow - 0.116)
    lb = q_bl + t_dir * leaf_u0 + d_off
    _add_closed_box(bm, uv_layer, door_m, lb - out_n * 0.022, t_dir, up_z, out_n, leaf_w, door_h - 0.025, 0.048)

    if not simple_lod:
        # Classic stepped raised wood panels (bottom twin panels + upper twin panels OR upper glazed window!)
        p_w = max(0.14, (leaf_w - 0.24) * 0.5)
        for pi in range(2):
            pu = 0.09 + pi * (p_w + 0.06)
            # Lower raised door panel
            _add_closed_box(bm, uv_layer, door_m, lb + t_dir * pu + up_z * 0.22 + out_n * 0.022, t_dir, up_z, out_n, p_w, max(0.28, door_h * 0.30), 0.018)
            # Upper panel (half-glazed SF door on ~50% of homes, solid raised panel on rest)
            up_z0 = 0.22 + max(0.28, door_h * 0.30) + 0.14
            up_h = max(0.32, door_h - up_z0 - 0.18)
            if (seed_hash % 2 == 0):
                _add_closed_box(bm, uv_layer, glass_m, lb + t_dir * pu + up_z * up_z0 + out_n * 0.022, t_dir, up_z, out_n, p_w, up_h, 0.014)
                _add_closed_box(bm, uv_layer, mull_m, lb + t_dir * (pu - 0.012) + up_z * (up_z0 - 0.012) + out_n * 0.024, t_dir, up_z, out_n, p_w + 0.024, 0.018, 0.018)
                _add_closed_box(bm, uv_layer, mull_m, lb + t_dir * (pu - 0.012) + up_z * (up_z0 + up_h) + out_n * 0.024, t_dir, up_z, out_n, p_w + 0.024, 0.018, 0.018)
            else:
                _add_closed_box(bm, uv_layer, door_m, lb + t_dir * pu + up_z * up_z0 + out_n * 0.022, t_dir, up_z, out_n, p_w, up_h, 0.018)

        # Antique brass door kickplate, lever/knob, deadbolt & mail slot on door
        _add_closed_box(bm, uv_layer, brass_m, lb + t_dir * 0.03 + up_z * 0.015 + out_n * 0.026, t_dir, up_z, out_n, max(0.2, leaf_w - 0.06), 0.16, 0.008)
        knob_u = leaf_w - 0.095
        p_kn = lb + t_dir * knob_u + up_z * 0.94 + out_n * 0.026
        _add_closed_box(bm, uv_layer, brass_m, p_kn - t_dir * 0.024 - up_z * 0.06, t_dir, up_z, out_n, 0.048, 0.17, 0.012)
        _add_closed_cylinder(bm, uv_layer, brass_m, p_kn, p_kn + out_n * 0.055, 0.022, segments=8)
        _add_closed_cylinder(bm, uv_layer, brass_m, p_kn + up_z * 0.09, p_kn + up_z * 0.09 + out_n * 0.028, 0.016, segments=8)

        # Wall-mounted antique-brass mail slot OR multi-unit mailbox bank on left vestibule cheek wall
        mb_center = q_bl + t_dir * 0.005 + up_z * 1.18 + in_n * (d_depth * 0.45)
        _add_closed_box(bm, uv_layer, brass_m, mb_center - in_n * 0.14, t_dir, up_z, out_n, 0.024, 0.24, 0.28)
        _add_closed_box(bm, uv_layer, iron_m, mb_center + t_dir * 0.020 + up_z * 0.17 - in_n * 0.10, t_dir, up_z, out_n, 0.010, 0.036, 0.20)

        # Apartment intercom / buzzer plate on right vestibule cheek wall (subtle metal panel + dots)
        bz_orig = q_bl + t_dir * (ow - 0.020) + up_z * 1.24 + in_n * (d_depth * 0.36)
        _add_closed_box(bm, uv_layer, brass_m, bz_orig - in_n * 0.06, t_dir, up_z, out_n, 0.020, 0.18, 0.11)
        for bi in range(3):
            _add_closed_box(bm, uv_layer, iron_m, bz_orig - t_dir * 0.008 + up_z * (0.035 + bi * 0.032) - in_n * 0.018, t_dir, up_z, out_n, 0.010, 0.014, 0.014)

        # Subtle non-identifying architectural house-number plaque centered above door header!
        plq_w = 0.22
        plq_h = 0.105
        _add_closed_box(
            bm, uv_layer, plaque_m,
            q_bl + t_dir * ((ow - plq_w) * 0.5) + up_z * (oh + 0.018) + out_n * 0.072,
            t_dir, up_z, out_n,
            plq_w, plq_h, 0.016,
            unit_uv_front=True,
        )

    # Glazed transom window above front door + warm interior residential hallway enclosure (1.4 m deep!)
    if oz1 > transom_z + 0.10:
        tr_h = max(0.08, oh - door_h - 0.095)
        _add_closed_box(bm, uv_layer, glass_m, q_bl + t_dir * 0.058 + up_z * (door_h + 0.036) + d_off - out_n * 0.008, t_dir, up_z, out_n, leaf_w, tr_h, 0.014)
        # Watertight dim warm hallway back box behind transom
        hw_d = 1.25
        _add_closed_box(bm, uv_layer, int_warm_m, q_bl + up_z * door_h + in_n * (d_depth + hw_d + 0.08), t_dir, up_z, out_n, ow, oh - door_h, 0.08)
        _add_closed_box(bm, uv_layer, int_warm_m, q_bl - t_dir * 0.06 + up_z * door_h + in_n * (d_depth + hw_d), t_dir, up_z, out_n, 0.06, oh - door_h, hw_d)
        _add_closed_box(bm, uv_layer, int_warm_m, q_bl + t_dir * ow + up_z * door_h + in_n * (d_depth + hw_d), t_dir, up_z, out_n, 0.06, oh - door_h, hw_d)
        _add_closed_box(bm, uv_layer, ceil_m, q_bl + up_z * oh + in_n * (d_depth + hw_d), t_dir, up_z, out_n, ow, 0.08, hw_d)
        _add_closed_box(bm, uv_layer, int_warm_m, q_bl + up_z * (door_h - 0.06) + in_n * (d_depth + hw_d), t_dir, up_z, out_n, ow, 0.06, hw_d)

    res["entry_emitted"] = True

    # 3. Strictly `street_bvh`-Grounded SF Entry Stoop Steps + Cheek Walls + Complete Handrails!
    dz = oz0 - ground_z
    if flush_with_sidewalk and dz > 0.14:
        # Flush building: tuck 1-2 clean recessed concrete/tile steps INSIDE the vestibule (zero sidewalk protrusion!)
        n_in = max(1, min(2, int(round(dz / 0.18))))
        in_riser = dz / n_in
        in_tread = min(0.28, (d_depth - 0.30) / max(1, n_in))
        if in_tread >= 0.18:
            for si in range(n_in):
                st_top = oz0 - (si + 1) * in_riser
                st_d0 = (n_in - 1 - si) * in_tread
                _add_closed_box(
                    bm, uv_layer, tile_m,
                    p_a + t_dir * u0 + up_z * fl_bot + in_n * (st_d0 + in_tread),
                    t_dir, up_z, out_n,
                    ow, max(0.05, st_top - fl_bot), in_tread,
                )
        return res

    if (not clear_of_garages) or dz <= 0.14 or max_stoop_proj_m < 0.45:
        return res

    n_steps = max(2, min(5, int(round(dz / 0.172))))
    riser = dz / n_steps
    tread = min(0.29, (max_stoop_proj_m - 0.14) / n_steps)
    if tread < 0.18:
        return res

    sw = ow + 0.24
    su0 = u0 - 0.12
    total_run = n_steps * tread

    # Sample `street_bvh` across BOTH left and right corners of the stoop & cheek walls so hills NEVER float!
    z_probe_top = oz1 + 4.0
    sampled_ground = [ground_z]
    for cu in (su0 - 0.14, su0 + sw * 0.5, su0 + sw + 0.14):
        for cd in (0.05, total_run * 0.5, total_run + 0.10):
            gp = p_a + t_dir * cu + out_n * cd
            hz = _sample_ground_z(street_bvh, gp.x, gp.y, z_probe_top)
            if hz is not None:
                sampled_ground.append(hz)
    lowest_g = min(sampled_ground)
    # Bury every step & cheek wall >= 0.85 m below the lowest sampled terrain around the stoop!
    step_bot = min(skirt_z, lowest_g - 0.85)
    res["min_stoop_bot_z"] = round(step_bot, 3)

    step_mat = slots.idx("stoop_wood" if is_clapboard else "stoop_concrete")
    cheek_mat = slots.idx("stoop_wood" if is_clapboard else "stoop_cheek")

    # Emit grounded steps with overhanging nosing lips (+2.2 cm overhang shadow crispness!)
    for s in range(n_steps):
        step_top = oz0 - s * riser
        step_d = (s + 1) * tread
        body_h = max(0.06, (step_top - 0.040) - step_bot)
        _add_closed_box(
            bm, uv_layer, step_mat,
            p_a + t_dir * su0 + up_z * step_bot,
            t_dir, up_z, out_n,
            sw, body_h, step_d,
        )
        # Overhanging tread nosing slab (+0.022 m proud!)
        _add_closed_box(
            bm, uv_layer, step_mat,
            p_a + t_dir * (su0 - 0.008) + up_z * (step_top - 0.040),
            t_dir, up_z, out_n,
            sw + 0.016, 0.040, step_d + 0.022,
        )

    # Solid stepped concrete/wood cheek walls with beveled coping caps & bottom square newel piers!
    cheek_w = 0.13
    for side_u in (su0 - cheek_w, su0 + sw):
        for s in range(n_steps):
            c_top = oz0 - s * riser + 0.12
            c_d0 = s * tread
            c_len = tread + (0.08 if s == n_steps - 1 else 0.0)
            _add_closed_box(
                bm, uv_layer, cheek_mat,
                p_a + t_dir * side_u + out_n * c_d0 + up_z * step_bot,
                t_dir, up_z, out_n,
                cheek_w, max(0.08, c_top - step_bot), c_len,
            )
            # Projecting coping cap on each stepped cheek tier
            _add_closed_box(
                bm, uv_layer, trim_mat_idx,
                p_a + t_dir * (side_u - 0.015) + out_n * max(0.0, c_d0 - 0.01) + up_z * c_top,
                t_dir, up_z, out_n,
                cheek_w + 0.03, 0.042, c_len + 0.02,
            )

        # Complete welded tubular-steel / wrought-iron handrails (ZERO orphan stubs!)
        if (not simple_lod) and dz >= 0.32 and total_run >= 0.42:
            rail_h = 0.88
            post_u = side_u + cheek_w * 0.5
            bot_d = total_run - 0.04
            top_d = 0.06
            # Anchor post bases 4 cm INTO the cheek cap so posts NEVER float!
            z_bot_base = (oz0 - (n_steps - 1) * riser) + 0.11
            z_top_base = oz0 + 0.11
            z_bot_top = z_bot_base + rail_h
            z_top_top = z_top_base + rail_h

            # Bottom & top square steel newel posts with base flanges
            _add_closed_box(bm, uv_layer, iron_m, p_a + t_dir * (post_u - 0.020) + out_n * (bot_d - 0.020) + up_z * z_bot_base, t_dir, up_z, out_n, 0.040, rail_h, 0.040)
            _add_closed_box(bm, uv_layer, iron_m, p_a + t_dir * (post_u - 0.020) + out_n * (top_d - 0.020) + up_z * z_top_base, t_dir, up_z, out_n, 0.040, rail_h, 0.040)
            _add_closed_box(bm, uv_layer, iron_m, p_a + t_dir * (post_u - 0.036) + out_n * (bot_d - 0.036) + up_z * (z_bot_base + 0.04), t_dir, up_z, out_n, 0.072, 0.016, 0.072)

            # Vertical wrought-iron balusters evenly spaced between posts
            n_bal = max(2, min(7, int(round((bot_d - top_d) / 0.16))))
            for bk in range(1, n_bal):
                frac = bk / float(n_bal)
                bd = top_d + (bot_d - top_d) * frac
                s_idx = min(n_steps - 1, int(bd / max(tread, 1e-4)))
                b_base_z = (oz0 - s_idx * riser) + 0.11
                b_top_z = z_top_top + (z_bot_top - z_top_top) * frac
                _add_closed_box(bm, uv_layer, iron_m, p_a + t_dir * (post_u - 0.010) + out_n * (bd - 0.010) + up_z * b_base_z, t_dir, up_z, out_n, 0.020, max(0.15, b_top_z - b_base_z), 0.020)

            # Smooth cylindrical top grip handrail + lower guard bar + wall-anchored horizontal return!
            p_bot_r = p_a + t_dir * post_u + out_n * (bot_d + 0.03) + up_z * z_bot_top
            p_top_r = p_a + t_dir * post_u + out_n * top_d + up_z * z_top_top
            _add_closed_cylinder(bm, uv_layer, iron_m, p_bot_r, p_top_r, 0.022, segments=8)
            _add_closed_cylinder(bm, uv_layer, iron_m, p_bot_r - up_z * 0.42, p_top_r - up_z * 0.42, 0.014, segments=6)
            # Horizontal top wall-return anchored into building wall jamb
            _add_closed_cylinder(bm, uv_layer, iron_m, p_top_r, p_a + t_dir * post_u - out_n * 0.02 + up_z * z_top_top, 0.022, segments=8)
            _add_closed_cylinder(bm, uv_layer, iron_m, p_top_r - up_z * 0.42, p_a + t_dir * post_u - out_n * 0.02 + up_z * (z_top_top - 0.42), 0.014, segments=6)

    res["stoop_emitted"] = True
    res["stoop_steps"] = n_steps
    if stats is not None:
        stats["stoops_built"] = stats.get("stoops_built", 0) + 1
    return res


# ---------------------------------------------------------------------------
# 5. HILL-SAFE GARAGE VALIDATOR + RECESSED PANELED SF GARAGE DOOR & FLUSH APRON
# ---------------------------------------------------------------------------
def check_stoop_garage_clearance(
    cand_u0: float,
    cand_u1: float,
    cand_world_mid: Vector,
    existing_stoop_pts: Optional[Sequence[Vector]] = None,
    edge_stoop_spans: Optional[Sequence[Tuple[float, float]]] = None,
    min_edge_gap_m: float = 3.20,
    min_world_gap_m: float = 4.20,
) -> bool:
    """Return True iff candidate garage/stoop is cleanly separated from existing stoops/garages."""
    if edge_stoop_spans:
        for su0, su1 in edge_stoop_spans:
            gap = max(cand_u0 - su1, su0 - cand_u1)
            if gap < min_edge_gap_m:
                return False
    if existing_stoop_pts:
        for sp in existing_stoop_pts:
            if (cand_world_mid - sp).length < min_world_gap_m:
                return False
    return True


def validate_garage_site(
    p_a: Vector,
    t_dir: Vector,
    out_n: Vector,
    u0: float,
    u1: float,
    fz1_lim: float,
    edge_lo_z: float,
    edge_hi_z: float,
    top_z: float,
    street_bvh: Any,
    existing_stoop_pts: Optional[Sequence[Vector]] = None,
    edge_stoop_spans: Optional[Sequence[Tuple[float, float]]] = None,
) -> Optional[dict]:
    """Strict hillside & clearance gate for SF residential garage doors (ZERO skate-ramp aprons!).

    Rejects steep hills (`cross-slope > 0.14 m`), steep/undercut aprons (`grade > 10.5%` or
    `drop > 0.14 m`), or stoops within `3.2 m` along edge / `4.2 m` 3D.
    """
    if abs(edge_hi_z - edge_lo_z) > 0.24 or (u1 - u0) < 2.15:
        return None
    g_mid = p_a + t_dir * (0.5 * (u0 + u1))
    if not check_stoop_garage_clearance(u0, u1, g_mid, existing_stoop_pts, edge_stoop_spans):
        return None

    g_zs: List[float] = []
    for gf in (0.06, 0.50, 0.94):
        gp = p_a + t_dir * (u0 + (u1 - u0) * gf) + out_n * 0.35
        gz = _sample_ground_z(street_bvh, gp.x, gp.y, top_z)
        if gz is not None:
            g_zs.append(gz)
    if not g_zs:
        return None
    g_lo, g_hi = min(g_zs), max(g_zs)
    if (g_hi - g_lo) > 0.14:
        return None

    gz0 = max(edge_hi_z + 0.015, g_hi + 0.015)
    if abs(gz0 - g_hi) > 0.12:
        return None

    z08, cls08 = _sample_surface(street_bvh, g_mid.x + out_n.x * 0.8, g_mid.y + out_n.y * 0.8, top_z)
    z18, cls18 = _sample_surface(street_bvh, g_mid.x + out_n.x * 1.8, g_mid.y + out_n.y * 1.8, top_z)
    apron_dist: Optional[float] = None

    if cls08 == "sidewalk" and cls18 in ("sidewalk", "road", "other"):
        if z08 is not None and abs(z08 - gz0) > 0.14:
            return None
        apron_dist = None
    elif cls08 == "lot":
        d_sw, z_sw_hit = _find_sidewalk_ahead(street_bvh, g_mid, out_n, top_z, max_dist=5.2)
        if d_sw is None or z_sw_hit is None:
            return None
        dz_drop = abs(z_sw_hit - gz0)
        grade = dz_drop / max(d_sw, 0.5)
        if dz_drop > 0.14 or grade > 0.105:
            return None
        # Verify left/center/right midpoints across apron conform smoothly to terrain (zero cliff undercuts!)
        for sf in (0.05, 0.50, 0.95):
            pt_m = p_a + t_dir * (u0 + (u1 - u0) * sf) + out_n * (d_sw * 0.5)
            zm = _sample_ground_z(street_bvh, pt_m.x, pt_m.y, top_z)
            if zm is None or abs(zm - 0.5 * (gz0 + z_sw_hit)) > 0.12:
                return None
        apron_dist = d_sw
    elif cls08 == "other" and z08 is not None:
        # Generic BVHTree without surface classification: verify gentle grade out to 1.8 m!
        if abs(z08 - gz0) > 0.12 or (z18 is not None and abs(z18 - gz0) > 0.16):
            return None
        apron_dist = 1.20 if (z18 is not None) else None
    else:
        return None

    gz1 = min(fz1_lim - 0.30, gz0 + 2.24)
    if gz1 - gz0 < 1.92:
        return None

    return {
        "u0": u0,
        "u1": u1,
        "gz0": gz0,
        "gz1": gz1,
        "apron_dist": apron_dist,
        "ground_lo_z": g_lo,
        "ground_hi_z": g_hi,
    }


def _emit_flush_concrete_apron(
    bm: bmesh.types.BMesh,
    uv_layer,
    apron_mat_idx: int,
    skirt_mat_idx: int,
    p_a: Vector,
    t_dir: Vector,
    up_z: Vector,
    out_n: Vector,
    u0: float,
    u1: float,
    z_start: float,
    d_end: float,
    street_bvh: Any,
    top_z: float,
    skirt_z: float,
) -> float:
    """Emit a 100% watertight terrain-conforming flush concrete driveway apron with buried skirts."""
    au0 = u0 - 0.14
    au1 = u1 + 0.14
    aw = au1 - au0
    n_steps = max(2, min(6, int(math.ceil(d_end / 0.80))))
    ds = [d_end * (k / n_steps) for k in range(n_steps + 1)]

    zs_l: List[float] = []
    zs_r: List[float] = []
    for idx, d in enumerate(ds):
        if idx == 0:
            zs_l.append(z_start)
            zs_r.append(z_start)
            continue
        pl = p_a + t_dir * au0 + out_n * d
        pr = p_a + t_dir * au1 + out_n * d
        zl = _sample_ground_z(street_bvh, pl.x, pl.y, top_z)
        zr = _sample_ground_z(street_bvh, pr.x, pr.y, top_z)
        # Taper smoothly from +1.6 cm proud near wall down to +0.5 cm flush at sidewalk edge!
        lift = 0.005 if idx == n_steps else 0.016
        zs_l.append((zl + lift) if zl is not None else zs_l[-1])
        zs_r.append((zr + lift) if zr is not None else zs_r[-1])

    bot_z = min(skirt_z, min(zs_l + zs_r) - 1.20)
    for k in range(n_steps):
        d0, d1 = ds[k], ds[k + 1]
        p00 = p_a + t_dir * au0 + out_n * d0 + up_z * zs_l[k]
        p10 = p_a + t_dir * au1 + out_n * d0 + up_z * zs_r[k]
        p11 = p_a + t_dir * au1 + out_n * d1 + up_z * zs_r[k + 1]
        p01 = p_a + t_dir * au0 + out_n * d1 + up_z * zs_l[k + 1]
        b00 = p_a + t_dir * au0 + out_n * d0 + up_z * bot_z
        b10 = p_a + t_dir * au1 + out_n * d0 + up_z * bot_z
        b11 = p_a + t_dir * au1 + out_n * d1 + up_z * bot_z
        b01 = p_a + t_dir * au0 + out_n * d1 + up_z * bot_z
        _add_closed_hexahedron(
            bm, uv_layer, apron_mat_idx,
            (b00, b10, b11, b01),
            (p00, p10, p11, p01),
            uv_top=[(0.0, d0), (aw, d0), (aw, d1), (0.0, d1)],
        )
    return bot_z


def emit_residential_garage_bay(
    bm: bmesh.types.BMesh,
    uv_layer,
    slots: MaterialSlotResolver,
    p_a: Vector,
    t_dir: Vector,
    up_z: Vector,
    out_n: Vector,
    u0: float,
    u1: float,
    oz0: float,
    oz1: float,
    skirt_z: float,
    top_z: float,
    street_bvh: Any,
    seed_hash: int,
    *,
    wall_mat_idx: int = 0,
    plinth_mat_idx: int = 1,
    trim_mat_idx: int = 2,
    apron_dist_m: Optional[float] = None,
    simple_lod: bool = False,
    stats: Optional[dict] = None,
) -> dict:
    """Emit a recessed paneled SF carriage garage door grounded flush onto a concrete apron."""
    ow = u1 - u0
    oh = oz1 - oz0
    res = {"garage_emitted": False, "apron_emitted": False, "min_garage_bot_z": oz0}
    if ow < 1.90 or oh < 1.85:
        return res

    in_n = -out_n
    g_depth = 0.28
    g_off = in_n * g_depth
    q_bl = p_a + t_dir * u0 + up_z * oz0

    garage_keys = ("garage_putty", "garage_wood", "garage_charcoal", "garage_sage")
    gar_m = slots.idx(garage_keys[seed_hash % len(garage_keys)])
    rubber_m = slots.idx("garage_rubber")
    mull_m = slots.idx("mullion_dark")
    iron_m = slots.idx("wrought_iron")
    glass_m = slots.idx("glass_storefront")
    dark_m = slots.idx("interior_dark")
    apron_m = slots.idx("apron_concrete")
    sconce_m = slots.idx("alcove_downlight")

    # 1. Ground-grounded Concrete Threshold Slab (buried >= 1.2 m below lowest sampled ground!)
    g_zs = [oz0]
    for gf in (0.05, 0.50, 0.95):
        gp = p_a + t_dir * (u0 + ow * gf) + out_n * 0.20
        hz = _sample_ground_z(street_bvh, gp.x, gp.y, top_z)
        if hz is not None:
            g_zs.append(hz)
    thr_bot = min(skirt_z, min(g_zs) - 1.20)
    res["min_garage_bot_z"] = round(thr_bot, 3)

    _add_closed_box(
        bm, uv_layer, apron_m,
        p_a + t_dir * (u0 - 0.12) + up_z * thr_bot + in_n * (g_depth + 0.12),
        t_dir, up_z, out_n,
        ow + 0.24, max(0.10, oz0 - thr_bot), g_depth + 0.20,
    )

    # 2. Recessed Wall Reveals, Side Casing Jambs & Molded Header Lintel
    j_t = 0.08
    _add_closed_box(bm, uv_layer, wall_mat_idx, q_bl - t_dir * j_t + in_n * (g_depth + 0.06), t_dir, up_z, out_n, j_t, oh, g_depth + 0.06)
    _add_closed_box(bm, uv_layer, wall_mat_idx, q_bl + t_dir * ow + in_n * (g_depth + 0.06), t_dir, up_z, out_n, j_t, oh, g_depth + 0.06)
    _add_closed_box(bm, uv_layer, trim_mat_idx, q_bl - t_dir * 0.08 + up_z * oh + in_n * (g_depth + 0.06), t_dir, up_z, out_n, ow + 0.16, 0.11, g_depth + 0.105)
    if not simple_lod:
        _add_closed_box(bm, uv_layer, trim_mat_idx, q_bl - t_dir * 0.08 + in_n * 0.01, t_dir, up_z, out_n, 0.08, oh, 0.042)
        _add_closed_box(bm, uv_layer, trim_mat_idx, q_bl + t_dir * ow + in_n * 0.01, t_dir, up_z, out_n, 0.08, oh, 0.042)
        # Small centered coach light sconce mounted cleanly above garage header
        sc_pt = q_bl + t_dir * (ow * 0.5) + up_z * (oh + 0.15)
        _add_closed_box(bm, uv_layer, iron_m, sc_pt - t_dir * 0.055 - up_z * 0.01, t_dir, up_z, out_n, 0.11, 0.16, 0.025)
        _add_closed_box(bm, uv_layer, iron_m, sc_pt - t_dir * 0.045 + up_z * 0.09 + out_n * 0.02, t_dir, up_z, out_n, 0.09, 0.04, 0.11)
        _add_closed_box(bm, uv_layer, sconce_m, sc_pt - t_dir * 0.036 + up_z * 0.015 + out_n * 0.03, t_dir, up_z, out_n, 0.072, 0.075, 0.082)

    # 3. Recessed 4-Section Paneled Carriage Garage Door + EPDM Weatherstrip + Upper Glass Lites
    pane_z0 = oz0 + oh * 0.78
    pane_z1 = oz1 - 0.10
    lower_h = max(0.50, pane_z0 - oz0)

    # Main solid garage door leaf backing (lower section + upper header rail)
    _add_closed_box(bm, uv_layer, gar_m, q_bl + g_off + in_n * 0.055, t_dir, up_z, out_n, ow, lower_h, 0.055)
    _add_closed_box(bm, uv_layer, gar_m, p_a + t_dir * u0 + up_z * pane_z1 + g_off + in_n * 0.055, t_dir, up_z, out_n, ow, max(0.05, oz1 - pane_z1), 0.055)

    # Bottom black EPDM rubber weatherstrip seal seated flush onto concrete apron!
    _add_closed_box(bm, uv_layer, rubber_m, q_bl + g_off + in_n * 0.015, t_dir, up_z, out_n, ow, 0.048, 0.045)

    # 3 lower rows x 4 columns of stepped carriage panels + horizontal section shadow grooves!
    n_rows = 3
    n_cols = 4 if ow >= 2.30 else 3
    row_h = (lower_h - 0.08) / n_rows
    col_w = (ow - 0.16) / n_cols
    for r_i in range(n_rows):
        rz = oz0 + 0.052 + r_i * row_h
        # Horizontal section joint rail
        _add_closed_box(bm, uv_layer, mull_m, p_a + t_dir * u0 + up_z * rz + g_off, t_dir, up_z, out_n, ow, 0.026, 0.022)
        if not simple_lod:
            for c_i in range(n_cols):
                pu = u0 + 0.08 + c_i * col_w + 0.045
                pw = max(0.14, col_w - 0.09)
                ph = max(0.12, row_h - 0.105)
                # Outer raised panel frame + stepped inner carriage relief
                _add_closed_box(bm, uv_layer, gar_m, p_a + t_dir * pu + up_z * (rz + 0.052) + g_off, t_dir, up_z, out_n, pw, ph, 0.024)
                if pw > 0.24 and ph > 0.20:
                    _add_closed_box(bm, uv_layer, gar_m, p_a + t_dir * (pu + 0.04) + up_z * (rz + 0.092) + g_off + out_n * 0.022, t_dir, up_z, out_n, pw - 0.08, ph - 0.08, 0.012)
    _add_closed_box(bm, uv_layer, mull_m, p_a + t_dir * u0 + up_z * pane_z0 + g_off, t_dir, up_z, out_n, ow, 0.036, 0.028)

    if not simple_lod:
        # Wrought-iron carriage strap hinges on left & right stiles + center T-handle!
        for hz in (oz0 + 0.30, oz0 + lower_h * 0.62):
            _add_closed_box(bm, uv_layer, iron_m, p_a + t_dir * (u0 + 0.04) + up_z * hz + g_off + out_n * 0.020, t_dir, up_z, out_n, 0.22, 0.036, 0.014)
            _add_closed_box(bm, uv_layer, iron_m, p_a + t_dir * (u1 - 0.26) + up_z * hz + g_off + out_n * 0.020, t_dir, up_z, out_n, 0.22, 0.036, 0.014)
        # Center garage handle bar + lock escutcheon
        h_u = u0 + ow * 0.5
        h_z = oz0 + oh * 0.36
        _add_closed_cylinder(bm, uv_layer, iron_m, p_a + t_dir * (h_u - 0.085) + up_z * h_z + g_off + out_n * 0.048, p_a + t_dir * (h_u + 0.085) + up_z * h_z + g_off + out_n * 0.048, 0.011, segments=6)
        _add_closed_box(bm, uv_layer, iron_m, p_a + t_dir * (h_u - 0.075) + up_z * (h_z - 0.012) + g_off + out_n * 0.022, t_dir, up_z, out_n, 0.022, 0.024, 0.028)
        _add_closed_box(bm, uv_layer, iron_m, p_a + t_dir * (h_u + 0.053) + up_z * (h_z - 0.012) + g_off + out_n * 0.022, t_dir, up_z, out_n, 0.022, 0.024, 0.028)

    # Upper clerestory garage glass window lites + mullions + closed dim interior garage box!
    gl_h = max(0.14, pane_z1 - pane_z0)
    _add_closed_box(
        bm, uv_layer, glass_m,
        p_a + t_dir * u0 + up_z * pane_z0 + g_off + in_n * 0.032,
        t_dir, up_z, out_n,
        ow, gl_h, 0.014,
    )
    n_lites = 4 if ow >= 2.30 else 3
    for k in range(n_lites + 1):
        mu = u0 + ow * (k / float(n_lites))
        mw = 0.064 if k in (0, n_lites) else 0.054
        _add_closed_box(bm, uv_layer, gar_m, p_a + t_dir * (mu - mw * 0.5) + up_z * pane_z0 + g_off, t_dir, up_z, out_n, mw, gl_h, 0.032)

    # Watertight dim cool garage interior backing behind upper glass lites (0.75 m deep)
    gd_in = 0.75
    _add_closed_box(bm, uv_layer, dark_m, p_a + t_dir * u0 + up_z * pane_z0 + g_off + in_n * (gd_in + 0.08), t_dir, up_z, out_n, ow, gl_h, 0.08)
    _add_closed_box(bm, uv_layer, dark_m, p_a + t_dir * (u0 - 0.06) + up_z * pane_z0 + g_off + in_n * gd_in, t_dir, up_z, out_n, 0.06, gl_h, gd_in)
    _add_closed_box(bm, uv_layer, dark_m, p_a + t_dir * u1 + up_z * pane_z0 + g_off + in_n * gd_in, t_dir, up_z, out_n, 0.06, gl_h, gd_in)
    _add_closed_box(bm, uv_layer, dark_m, p_a + t_dir * u0 + up_z * (pane_z0 - 0.06) + g_off + in_n * gd_in, t_dir, up_z, out_n, ow, 0.06, gd_in)
    _add_closed_box(bm, uv_layer, dark_m, p_a + t_dir * u0 + up_z * pane_z1 + g_off + in_n * gd_in, t_dir, up_z, out_n, ow, 0.06, gd_in)

    res["garage_emitted"] = True
    if stats is not None:
        stats["garages_built"] = stats.get("garages_built", 0) + 1

    # 4. Flush Terrain-Conforming Concrete Driveway Apron (when set back from sidewalk)
    if apron_dist_m is not None and apron_dist_m > 0.25:
        ap_bot = _emit_flush_concrete_apron(
            bm, uv_layer, apron_m, plinth_mat_idx, p_a, t_dir, up_z, out_n,
            u0, u1, oz0 - 0.012, apron_dist_m, street_bvh, top_z, skirt_z,
        )
        res["apron_emitted"] = True
        res["min_garage_bot_z"] = round(min(res["min_garage_bot_z"], ap_bot), 3)
        if stats is not None:
            stats["garages_with_apron"] = stats.get("garages_with_apron", 0) + 1

    return res


# ---------------------------------------------------------------------------
# 6. STANDALONE 0%-GPU MESH / UV / NORMAL / MANIFOLD / TEXTURE AUDIT HELPER
# ---------------------------------------------------------------------------
def audit_bmesh_quality(bm: bmesh.types.BMesh, uv_layer, name: str = "storefronts_audit") -> dict:
    """Audit a BMesh for manifoldness, boundary holes, degenerate faces, normals, and finite UV0."""
    bm.normal_update()
    non_manifold_edges = 0
    boundary_edges = 0
    for e in bm.edges:
        nf = len(e.link_faces)
        if nf == 1:
            boundary_edges += 1
        elif nf != 2:
            non_manifold_edges += 1

    nan_verts = 0
    for v in bm.verts:
        if not (math.isfinite(v.co.x) and math.isfinite(v.co.y) and math.isfinite(v.co.z)):
            nan_verts += 1

    degen_faces = 0
    bad_normals = 0
    bad_uvs = 0
    tri_count = 0
    for f in bm.faces:
        tri_count += max(0, len(f.verts) - 2)
        if f.calc_area() < 1e-8:
            degen_faces += 1
        if not (math.isfinite(f.normal.length) and abs(f.normal.length - 1.0) < 1e-3):
            bad_normals += 1
        for loop in f.loops:
            uv = loop[uv_layer].uv
            if not (math.isfinite(uv.x) and math.isfinite(uv.y)):
                bad_uvs += 1

    xs = [v.co.x for v in bm.verts] if bm.verts else [0.0]
    ys = [v.co.y for v in bm.verts] if bm.verts else [0.0]
    zs = [v.co.z for v in bm.verts] if bm.verts else [0.0]

    return {
        "name": name,
        "verts": len(bm.verts),
        "faces": len(bm.faces),
        "triangles": tri_count,
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "nan_verts": nan_verts,
        "degenerate_faces": degen_faces,
        "bad_normals": bad_normals,
        "bad_uvs": bad_uvs,
        "bounds_xyz": {
            "min": [round(min(xs), 3), round(min(ys), 3), round(min(zs), 3)],
            "max": [round(max(xs), 3), round(max(ys), 3), round(max(zs), 3)],
        },
        "pass": (
            boundary_edges == 0
            and non_manifold_edges == 0
            and nan_verts == 0
            and degen_faces == 0
            and bad_normals == 0
            and bad_uvs == 0
        ),
    }


__all__ = [
    "DEFAULT_TEX_DIR",
    "MaterialSlotResolver",
    "audit_bmesh_quality",
    "build_storefront_material_palette",
    "check_stoop_garage_clearance",
    "emit_commercial_entry_alcove",
    "emit_commercial_storefront_bay",
    "emit_residential_entry_and_stoop",
    "emit_residential_garage_bay",
    "emit_storefront_awning_and_fascia",
    "ensure_storefront_textures",
    "estimate_safe_interior_depth",
    "make_slot_resolver",
    "validate_garage_site",
]

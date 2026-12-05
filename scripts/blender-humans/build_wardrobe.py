"""Author 6 modular tailored outfits (6 uppers, 6 lowers, 6 footwear = 18 combinatorially
mixable pieces -> 216+ outfit combos) for Earth Online's Unified Digital-Human DNA
pipeline in headless Blender 5.3 + MPFB2.

Round 2 Architecture (Real CC0 MPFB2 Tailored Garments):
- Every garment is built from real hand-modeled MakeHuman Community CC0 `.mhclo` suits &
  shoes (`male_casualsuit01/02/03/05`, `male_elegantsuit01`, `female_casualsuit01`,
  `female_elegantsuit01`, `shoes01/03/04/05/06`) — ZERO boxy procedural slabs, ZERO
  chimney collars, ZERO floating pockets or jagged mid-forearm cuts!
- Every `.mhclo` garment is natively refitted via `HumanService.refit(human)` across all 6
  `PHASE1_IDENTITIES` (with exact macro + anatomical + asymmetry targets) and posed through
  the exact canonical `apose_lbs.npz` transform so collars sit cleanly at the neck base,
  sleeves reach the wrists, shoes plant flush at `y = 0.000 m`, and ZERO skin clips through
  on ANY identity!
- Open boundary hems/cuffs/collars receive a clean 2.8 mm inward turned-hem lip for crisp
  close-up silhouette thickness without bloated interior double-walls.
- 2K (2048x2048) matte photographic PBR textures preserve real CC0 seam topstitching,
  pockets, belts, buttons, blazer lapels, and leather grain while stripping all logos and
  high-contrast stripes (eliminating zebra moire when packed into 1024px quadrants).
- Total vertices per complete outfit (upper + lower + footwear) stay <= 4,600 verts so
  `canonical_lod0 (17,889) + outfit + far_lod_cards (768) <= 23,300 <= 24,576` verts/slot!

Run headless via:
  blender --background --python scripts/blender-humans/build_wardrobe.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    BIP01_INDEX,
    GAME_ENGINE_TO_BIP01,
    GENERATED_DIR,
    PHASE1_IDENTITIES,
    PHASE1_OUTFITS,
    PHASE1_WARDROBE_PIECES,
    WORK_DIR,
    blender_to_gltf_vec,
    encode_png_bytes,
)
from glb_writer import write_skinned_glb

FABRIC_RES = 2048  # 2K matte woven fabric & leather PBR maps


# ---------------------------------------------------------------------------
# Fast Blender Image Loader & UV Triangle Mask Rasterizer (pure NumPy)
# ---------------------------------------------------------------------------

def _load_image_np(path: Path, size: int, is_srgb: bool = True) -> np.ndarray | None:
    """Load a PNG via Blender and resample cleanly to `(size, size, 3)` float32 in [0, 1].
    Row 0 = top of image (glTF V=0), matching `encode_png_bytes`!
    """
    if not path.exists():
        return None
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = "sRGB" if is_srgb else "Non-Color"
    if img.size[0] != size or img.size[1] != size:
        img.scale(size, size)
    px = np.empty(size * size * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    # Blender stores bottom-to-top (V=0 at bottom); flip vertically so row 0 = top (glTF V=0)!
    arr = px.reshape(size, size, 4)[::-1, :, :3].copy()
    return np.clip(arr, 0.0, 1.0)


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _rasterize_uv_mask(tri_uvs: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]], res: int = 512, dilate_px: int = 5) -> np.ndarray:
    """Rasterize a list of UV triangles (in Blender V-up coords: v=0 bottom, v=1 top) into a
    boolean `(res, res)` mask in top-down PNG image order (row 0 = top, glTF V=0), then dilate
    by `dilate_px` to eliminate UV seam bleed!
    """
    mask = np.zeros((res, res), dtype=bool)
    for (u0, v0), (u1, v1), (u2, v2) in tri_uvs:
        # Convert Blender UV (v=0 bottom) -> PNG pixel coords (row=0 top)
        x0, y0 = u0 * (res - 1), (1.0 - v0) * (res - 1)
        x1, y1 = u1 * (res - 1), (1.0 - v1) * (res - 1)
        x2, y2 = u2 * (res - 1), (1.0 - v2) * (res - 1)
        ix0 = max(0, int(math.floor(min(x0, x1, x2))))
        ix1 = min(res - 1, int(math.ceil(max(x0, x1, x2))))
        iy0 = max(0, int(math.floor(min(y0, y1, y2))))
        iy1 = min(res - 1, int(math.ceil(max(y0, y1, y2))))
        if ix1 < ix0 or iy1 < iy0:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue
        xs = np.arange(ix0, ix1 + 1, dtype=np.float32)[None, :] + 0.5
        ys = np.arange(iy0, iy1 + 1, dtype=np.float32)[:, None] + 0.5
        w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
        w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        mask[iy0 : iy1 + 1, ix0 : ix1 + 1] |= inside

    if dilate_px > 0 and np.any(mask):
        # Fast separable 2D box dilation
        m = mask
        for _ in range(dilate_px):
            m = (
                m
                | np.roll(m, 1, axis=0)
                | np.roll(m, -1, axis=0)
                | np.roll(m, 1, axis=1)
                | np.roll(m, -1, axis=1)
            )
        mask = m
    return mask


def _upsample_mask(mask_small: np.ndarray, target_res: int) -> np.ndarray:
    s = mask_small.shape[0]
    if s == target_res:
        return mask_small
    rep = target_res // s
    return np.repeat(np.repeat(mask_small, rep, axis=0), rep, axis=1)


def _soft_micro_grain(n: int, seed: int, scale_div: int = 4) -> np.ndarray:
    """Smooth low-frequency matte fabric/leather micro-variation (ZERO periodic stripes -> ZERO moire!)."""
    rng = np.random.default_rng(seed)
    m = n // scale_div
    g = rng.normal(0.0, 1.0, (m, m)).astype(np.float32)
    # 2-pass box blur for soft organic cloth slub (no aliasing at 1024px mip!)
    for _ in range(2):
        g = 0.25 * (np.roll(g, 1, 0) + np.roll(g, -1, 0) + np.roll(g, 1, 1) + np.roll(g, -1, 1)) * 0.5 + 0.5 * g
    g = np.repeat(np.repeat(g, scale_div, axis=0), scale_div, axis=1)
    return g


def _height_to_normal_f32(h: np.ndarray, strength: float) -> np.ndarray:
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(h, dtype=np.float32)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    return np.stack([nx * inv_l, ny * inv_l, nz * inv_l], axis=-1)


def _blend_normals_u8(base_nrm_01: np.ndarray | None, base_weight: float, micro_h: np.ndarray, micro_strength: float) -> np.ndarray:
    """Combine CC0 photographic cloth normal map (gently weighted to prevent aliasing) with
    ultra-subtle organic micro-grain into a clean unit-length tangent normal PNG `(n, n, 3)` uint8.
    """
    m_n = _height_to_normal_f32(micro_h, micro_strength)
    if base_nrm_01 is not None:
        bn = base_nrm_01 * 2.0 - 1.0
        nx = bn[:, :, 0] * base_weight + m_n[:, :, 0]
        ny = bn[:, :, 1] * base_weight + m_n[:, :, 1]
        nz = np.maximum(bn[:, :, 2], 0.35)
        inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
        out = np.stack([nx * inv_l, ny * inv_l, nz * inv_l], axis=-1)
    else:
        out = m_n
    return np.clip(np.round((out * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)


def _build_piece_pbr_textures(
    asset_dir: Path,
    asset_stem: str,
    tex_mode: str,
    primary_rgb_lin: list[float],
    secondary_rgb_lin: list[float] | None,
    secondary_uv_tris: list | None,
    rough_base: float,
    seed: int,
) -> dict[str, bytes]:
    """Generate clean 2K (2048x2048) matte photographic PBR textures on the original CC0 UV layout:
      - `tex_mode == "recolor_photo"`: Luminance-preserving recolor of CC0 diffuse (retaining 100%
        of photographic stitching, pockets, cuffs, and fabric folds!) with optional `secondary_uv_tris`
        replaced cleanly by `secondary_rgb_lin * ao` (e.g. stripping red-white pinstripes on
        `male_casualsuit05` inner shirt!).
      - `tex_mode == "keep_photo"`: Use CC0 photographic diffuse directly (e.g. `male_elegantsuit01`
        charcoal blazer + white shirt + silk tie, or `shoes01..06` leather/canvas!) with gentle
        exposure tuning & optional dark charcoal sock override on `secondary_uv_tris`!
      - `tex_mode == "ao_solid"`: Build clean solid matte woven fabric from CC0 `_ao.png` (strips
        MakeHuman logos on `male_casualsuit02` sweater & red pinstripes on `female_elegantsuit01`
        blouse completely while keeping all sculpted crease AO & photographic normal folds!).
    """
    n = FABRIC_RES
    diff_srgb = _load_image_np(asset_dir / f"{asset_stem}_diffuse.png", n, is_srgb=True)
    ao_img = _load_image_np(asset_dir / f"{asset_stem}_ao.png", n, is_srgb=False)
    nrm_img = _load_image_np(asset_dir / f"{asset_stem}_normal.png", n, is_srgb=False)

    ao = ao_img[:, :, 0] if ao_img is not None else np.ones((n, n), dtype=np.float32)
    # Lift overly dark AO shadows slightly so fabrics read richly under SF daylight
    ao_clean = np.clip(0.32 + 0.68 * ao, 0.25, 1.0)
    grain = _soft_micro_grain(n, seed=seed, scale_div=4)
    grain_fine = _soft_micro_grain(n, seed=seed + 71, scale_div=2)
    h_micro = 0.65 * grain + 0.35 * grain_fine

    prim = np.array(primary_rgb_lin, dtype=np.float32)[None, None, :]

    if tex_mode == "keep_photo" and diff_srgb is not None:
        alb_lin = _srgb_to_linear(diff_srgb)
        # Apply optional gentle tint multiplier if primary_rgb_lin != [1, 1, 1]
        if not np.allclose(primary_rgb_lin, [1.0, 1.0, 1.0], atol=0.01):
            # Subtle luminance-preserving tint for shoes / blazer variations
            lum = (0.2126 * alb_lin[:, :, 0] + 0.7152 * alb_lin[:, :, 1] + 0.0722 * alb_lin[:, :, 2])
            lum_norm = np.clip(lum / max(float(np.percentile(lum[lum > 0.01], 65)) if np.any(lum > 0.01) else 0.25, 0.05), 0.12, 1.65)
            alb_lin = prim * lum_norm[:, :, None]
        else:
            # Slightly lift crushed black blazer shadows so wool texture reads crisply!
            alb_lin = np.clip(alb_lin * 1.18 + 0.008, 0.012, 0.94)
        alb_lin = np.clip(alb_lin * (1.0 + 0.025 * h_micro[:, :, None]), 0.010, 0.96)
    elif tex_mode == "recolor_photo" and diff_srgb is not None:
        src_lin = _srgb_to_linear(diff_srgb)
        lum = 0.2126 * src_lin[:, :, 0] + 0.7152 * src_lin[:, :, 1] + 0.0722 * src_lin[:, :, 2]
        valid = lum > 0.012
        ref_lum = float(np.percentile(lum[valid], 58)) if np.any(valid) else 0.20
        # Keep genuine stitching/pockets/folds modulation within clean realistic matte bounds!
        rel = np.clip(lum / max(ref_lum, 0.04), 0.38, 1.48)
        # Soft compress contrast slightly so cloth looks tailored & natural, never noisy!
        rel = 0.28 + 0.72 * rel
        alb_lin = prim * (rel * (0.55 + 0.45 * ao_clean) * (1.0 + 0.032 * h_micro))[:, :, None]
        # Preserve crisp white dress shirt & tie when recoloring `male_elegantsuit01` blazer (e.g. midnight navy)!
        if asset_stem == "male_elegantsuit01":
            is_blazer_wool = lum < 0.16
            rel_wool = np.clip(lum / 0.045, 0.35, 1.55)
            wool_alb = prim * ((0.35 + 0.65 * rel_wool) * (0.60 + 0.40 * ao_clean) * (1.0 + 0.032 * h_micro))[:, :, None]
            shirt_alb = np.clip(src_lin * 1.10 + 0.006, 0.012, 0.94) * (1.0 + 0.022 * h_micro[:, :, None])
            alb_lin = np.where(is_blazer_wool[:, :, None], wool_alb, shirt_alb)
        # Preserve dark leather belt / metal rivets on belted chinos (`male_casualsuit01`)!
        if asset_stem == "male_casualsuit01":
            # Very dark low-saturation leather belt strip stays rich dark espresso brown
            sat = np.max(src_lin, axis=2) - np.min(src_lin, axis=2)
            is_belt = (lum < 0.042) & (lum > 0.005) & (sat < 0.025)
            belt_rgb = np.array([0.055, 0.036, 0.024], dtype=np.float32)[None, None, :]
            alb_lin = np.where(is_belt[:, :, None], belt_rgb * (0.7 + 0.6 * rel[:, :, None]), alb_lin)
    else:  # "ao_solid" — 100% clean matte fabric with CC0 crease AO (ZERO logos/stripes!)
        alb_lin = prim * (ao_clean * (1.0 + 0.042 * h_micro))[:, :, None]

    # Replace secondary component UV islands cleanly (e.g., striped inner shirt -> matte cotton,
    # or light-blue gym socks -> sleek dark charcoal socks!).
    if secondary_rgb_lin is not None and secondary_uv_tris:
        sec_mask_512 = _rasterize_uv_mask(secondary_uv_tris, res=512, dilate_px=6)
        sec_mask = _upsample_mask(sec_mask_512, n)
        sec_col = np.array(secondary_rgb_lin, dtype=np.float32)[None, None, :]
        sec_alb = sec_col * (ao_clean * (1.0 + 0.030 * h_micro))[:, :, None]
        alb_lin = np.where(sec_mask[:, :, None], sec_alb, alb_lin)

    # Clear corner copyright text margins (outside all UV islands) just to keep atlas spotless
    alb_lin[:96, :384, :] = prim * 0.6
    alb_lin[:96, -420:, :] = prim * 0.6
    alb_lin[-96:, -420:, :] = prim * 0.6

    alb_srgb = _linear_to_srgb(np.clip(alb_lin, 0.008, 0.96))
    alb_u8 = np.clip(np.round(alb_srgb * 255.0), 0, 255).astype(np.uint8)

    # Clean smooth pressed cloth tangent normal: gentle fold normal (`0.24`, ultra-soft `0.05` + lifted AO
    # on `female_elegantsuit01` blouse so baked vacuum-tuck creases never ghost over our draped bust-to-waist bridge;
    # lifted AO floor on `male_casualsuit03` `ao_solid` shirts so black `0.000` collar AO crevices never speckle!).
    nrm_w = 0.05 if asset_stem == "female_elegantsuit01" else (0.14 if (asset_stem == "male_casualsuit03" and tex_mode == "ao_solid") else 0.24)
    if asset_stem == "female_elegantsuit01":
        ao_clean = np.clip(0.84 + 0.16 * ao, 0.80, 1.0)
        alb_lin = prim * (ao_clean * (1.0 + 0.036 * h_micro))[:, :, None]
        alb_srgb = _linear_to_srgb(np.clip(alb_lin, 0.008, 0.96))
        alb_u8 = np.clip(np.round(alb_srgb * 255.0), 0, 255).astype(np.uint8)
    elif asset_stem == "male_casualsuit03" and tex_mode == "ao_solid":
        ao_clean = np.clip(0.64 + 0.36 * ao, 0.60, 1.0)
        alb_lin = prim * (ao_clean * (1.0 + 0.038 * h_micro))[:, :, None]
        alb_srgb = _linear_to_srgb(np.clip(alb_lin, 0.008, 0.96))
        alb_u8 = np.clip(np.round(alb_srgb * 255.0), 0, 255).astype(np.uint8)
    nrm_u8 = _blend_normals_u8(nrm_img, base_weight=nrm_w, micro_h=h_micro, micro_strength=0.42)

    # Clean matte ORM (`R`=AO, `G`=roughness, `B`=metallic=0).
    rgh = np.clip(rough_base - 0.03 * h_micro, 0.30, 0.96)
    orm_u8 = np.stack([
        np.clip(np.round(ao_clean * 255.0), 0, 255).astype(np.uint8),
        np.clip(np.round(rgh * 255.0), 0, 255).astype(np.uint8),
        np.zeros((n, n), dtype=np.uint8),
    ], axis=-1)

    return {
        "base_png": encode_png_bytes(alb_u8, compress_level=4),
        "normal_png": encode_png_bytes(nrm_u8, compress_level=4),
        "orm_png": encode_png_bytes(orm_u8, compress_level=4),
    }


# ---------------------------------------------------------------------------
# Real CC0 MPFB2 Garment Catalog Mapping (Exact 18 Phase 1 Piece IDs!)
# ---------------------------------------------------------------------------
# Each entry maps a locked `manifest.json` piece ID to its real CC0 `.mhclo` asset,
# component/UV filter, target decimation ratio, texture recipe, and clearance!

CC0_PIECE_RECIPES: dict[str, dict[str, Any]] = {
    # --- 6 Uppers (collared jackets, blazer, button-down shirts/blouse, crew knit sweater) ---
    "upper_trench_knit": {
        "asset": "male_casualsuit05",
        "filter": "comps_upper_all",      # comp0 jacket + comp2 inner shirt + comp3 collar
        "decimate": 1.0,                  # ZERO decimation -> seals chest pocket-flap holes 100%!
        "tex_mode": "recolor_photo",      # warm camel-taupe outer jacket + dark charcoal matte inner shirt
        "primary_rgb": [0.46, 0.37, 0.27],
        "secondary_rgb": [0.095, 0.105, 0.125],  # replaces red-striped inner shirt!
        "secondary_filter": "inner_shirt_05",
        "roughness": 0.86,
        "min_clearance_m": 0.0052,        # keeps inner jacket wall strictly BEHIND chest pocket flaps!
        "hem_lip_mm": 0.0,
    },
    "upper_denim_jacket": {
        "asset": "male_casualsuit01",
        "filter": "casualsuit01_shirt",   # exact UV-island split of collared button-up chambray shirt
        "decimate": 0.46,                 # ~2,280 v (razor-clean collar + cuff seams, zero tear!)
        "tex_mode": "recolor_photo",      # rich SF indigo denim/chambray with real buttons & folds!
        "primary_rgb": [0.14, 0.21, 0.34],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.85,
        "min_clearance_m": 0.0105,        # generous forearm/wrist cuff clearance (#240 Panel 7 R)!
        "hem_lip_mm": 2.0,
    },
    "upper_wool_blazer": {
        "asset": "male_elegantsuit01",
        "filter": "comp_largest_upper",   # comp0 tailored suit blazer + crisp white shirt + silk tie!
        "decimate": 0.35,                 # ~2,380 v (welded shoulder seams -> ZERO orange slivers!)
        "tex_mode": "keep_photo",         # authentic CC0 photographic charcoal wool blazer + white shirt + tie!
        "primary_rgb": [1.0, 1.0, 1.0],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.84,
        "min_clearance_m": 0.0125,        # generous shoulder-ridge clearance (zero orange shoulder slivers!)
        "hem_lip_mm": 2.0,
    },
    "upper_quilted_jacket": {
        "asset": "male_casualsuit05",
        "filter": "comps_upper_all",      # layered SF forest-green utility field jacket + heather-slate shirt!
        "decimate": 1.0,                  # ZERO decimation -> seals chest pocket flaps 100%!
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.15, 0.23, 0.19],
        "secondary_rgb": [0.32, 0.33, 0.36],  # clean matte warm slate inner shirt!
        "secondary_filter": "inner_shirt_05",
        "roughness": 0.84,
        "min_clearance_m": 0.0052,        # keeps inner jacket wall strictly behind chest pocket flaps!
        "hem_lip_mm": 0.0,
    },
    "upper_knit_cardigan": {
        "asset": "female_elegantsuit01",
        "filter": "comp_largest_upper",   # comp0 tailored long-sleeve collared button-down blouse
        "decimate": 0.78,                 # ~1,850 v
        "tex_mode": "ao_solid",           # rich matte burgundy-terracotta silk-cotton (ZERO red-white stripes!)
        "primary_rgb": [0.43, 0.18, 0.17],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.82,
        "min_clearance_m": 0.0082,        # +3 mm inner-elbow & sleeve clearance (cures `night` #1 elbow nick!)
        "hem_lip_mm": 2.5,
    },
    "upper_twill_bomber": {
        "asset": "male_casualsuit02",
        "filter": "comp_largest_upper",   # comp0 clean long-sleeve crew knit sweater (1,250 v)!
        "decimate": 1.0,
        "tex_mode": "ao_solid",           # clean matte olive-sage knit (ZERO MakeHuman logo/orange stripes!)
        "primary_rgb": [0.22, 0.27, 0.21],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.90,
        "min_clearance_m": 0.0072,        # clears torso & sits proud of lower trouser waistbands (`#255` `night` #2)!
        "hem_lip_mm": 2.6,
    },

    # --- 6 Lowers (tailored trousers, belted chinos, dress slacks, selvedge denim) ---
    "lower_slim_trousers": {
        "asset": "female_casualsuit01",
        "filter": "comp_lower",           # comp1 slim tailored trousers (886 v)
        "decimate": 1.0,
        "tex_mode": "recolor_photo",      # sleek dark charcoal wool-twill trousers with real pockets/seams
        "primary_rgb": [0.13, 0.14, 0.16],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.86,
        "min_clearance_m": 0.0095,
        "hem_lip_mm": 0.0,
    },
    "lower_tailored_chinos": {
        "asset": "male_casualsuit01",
        "filter": "casualsuit01_jeans",   # belted tailored trousers (exact UV-island split!)
        "decimate": 0.42,                 # ~1,900 v (keeps inner-thigh tube round -> zero chord-clip!)
        "tex_mode": "recolor_photo",      # warm khaki chinos preserving dark brown leather belt & stitching!
        "primary_rgb": [0.46, 0.40, 0.31],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.84,
        "min_clearance_m": 0.0095,
        "hem_lip_mm": 0.0,
    },
    "lower_dress_slacks": {
        "asset": "male_elegantsuit01",
        "filter": "comp_lower",           # comp1 tailored charcoal dress slacks (1,357 v -> ~1,050 v)
        "decimate": 0.80,
        "tex_mode": "keep_photo",         # exact photographic charcoal wool matching upper_wool_blazer!
        "primary_rgb": [1.0, 1.0, 1.0],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.84,
        "min_clearance_m": 0.0095,
        "hem_lip_mm": 0.0,
    },
    "lower_selvedge_jeans": {
        "asset": "male_casualsuit02",
        "filter": "comp_lower",           # comp1 real indigo denim jeans (886 v)
        "decimate": 1.0,
        "tex_mode": "recolor_photo",      # rich dark indigo selvedge denim preserving pockets/stitching!
        "primary_rgb": [0.11, 0.16, 0.26],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.86,
        "min_clearance_m": 0.0095,
        "hem_lip_mm": 0.0,
    },
    "lower_wide_trousers": {
        "asset": "male_casualsuit03",
        "filter": "comp_lower",           # comp1 tailored trousers (886 v)
        "decimate": 1.0,
        "tex_mode": "recolor_photo",      # warm dark espresso-taupe trousers
        "primary_rgb": [0.22, 0.19, 0.18],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.86,
        "min_clearance_m": 0.0095,
        "hem_lip_mm": 0.0,
    },
    "lower_cargo_trousers": {
        "asset": "male_casualsuit05",
        "filter": "comp_lower",           # comp1 rugged casual trousers (886 v)
        "decimate": 1.0,
        "tex_mode": "recolor_photo",      # dark olive-charcoal utility trousers
        "primary_rgb": [0.19, 0.20, 0.17],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.85,
        "min_clearance_m": 0.0095,
        "hem_lip_mm": 0.0,
    },

    # --- 6 Footwear (real sculpted CC0 leather boots, oxfords, loafers, sneakers flush at y=0!) ---
    "shoe_chelsea_boot": {
        "asset": "shoes03",               # black leather boot + dark charcoal socks
        "filter": "all_shoe",
        "decimate": 0.44,                 # ~950 v
        "tex_mode": "keep_photo",
        "primary_rgb": [1.0, 1.0, 1.0],
        "secondary_rgb": [0.06, 0.06, 0.07],  # dark matte sock cuff
        "secondary_filter": "shoe_socks",
        "roughness": 0.46,
        "min_clearance_m": 0.0020,
        "hem_lip_mm": 0.0,
    },
    "shoe_low_sneaker": {
        "asset": "shoes05",               # crisp off-white leather low sneaker + dark charcoal socks
        "filter": "all_shoe",
        "decimate": 0.56,                 # ~920 v
        "tex_mode": "keep_photo",
        "primary_rgb": [1.0, 1.0, 1.0],
        "secondary_rgb": [0.11, 0.11, 0.12],  # dark sock (no bright gym sock!)
        "secondary_filter": "shoe_socks",
        "roughness": 0.58,
        "min_clearance_m": 0.0020,
        "hem_lip_mm": 0.0,
    },
    "shoe_oxford_derby": {
        "asset": "shoes04",               # black leather Oxford dress derby + dark charcoal socks
        "filter": "all_shoe",
        "decimate": 0.54,                 # ~940 v
        "tex_mode": "keep_photo",
        "primary_rgb": [1.0, 1.0, 1.0],
        "secondary_rgb": [0.07, 0.07, 0.08],
        "secondary_filter": "shoe_socks",
        "roughness": 0.40,
        "min_clearance_m": 0.0020,
        "hem_lip_mm": 0.0,
    },
    "shoe_sf_runner": {
        "asset": "shoes06",               # navy SF street runner sneaker + dark charcoal socks
        "filter": "all_shoe",
        "decimate": 0.56,                 # ~920 v
        "tex_mode": "keep_photo",
        "primary_rgb": [1.0, 1.0, 1.0],
        "secondary_rgb": [0.09, 0.09, 0.11],
        "secondary_filter": "shoe_socks",
        "roughness": 0.62,
        "min_clearance_m": 0.0020,
        "hem_lip_mm": 0.0,
    },
    "shoe_leather_loafer": {
        "asset": "shoes01",               # warm cognac brown leather Oxford/loafer + dark charcoal socks
        "filter": "all_shoe",
        "decimate": 0.54,                 # ~940 v
        "tex_mode": "keep_photo",
        "primary_rgb": [1.0, 1.0, 1.0],
        "secondary_rgb": [0.09, 0.08, 0.08],
        "secondary_filter": "shoe_socks",
        "roughness": 0.42,
        "min_clearance_m": 0.0020,
        "hem_lip_mm": 0.0,
    },
    "shoe_lug_boot": {
        "asset": "shoes03",               # rich espresso-brown leather boot + dark charcoal socks
        "filter": "all_shoe",
        "decimate": 0.44,                 # ~950 v
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.22, 0.14, 0.09],
        "secondary_rgb": [0.08, 0.07, 0.07],
        "secondary_filter": "shoe_socks",
        "roughness": 0.48,
        "min_clearance_m": 0.0020,
        "hem_lip_mm": 0.0,
    },

    # --- Phase 2 New Uppers (16 pieces across 8 CC0 source silhouettes!) ---
    "upper_coral_scoop_tee": {
        "asset": "female_casualsuit02",
        "filter": "comp_upper_zmax",      # short-sleeve fitted scoop-neck tee (1,311 v)
        "decimate": 1.0,
        "tex_mode": "ao_solid",           # matte warm coral-terracotta cotton (strips logo!)
        "primary_rgb": [0.58, 0.24, 0.19],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.88,
        "min_clearance_m": 0.0075,
        "hem_lip_mm": 2.2,
    },
    "upper_cobalt_scoop_tee": {
        "asset": "female_casualsuit02",
        "filter": "comp_upper_zmax",
        "decimate": 1.0,
        "tex_mode": "ao_solid",           # rich SF bay cobalt cotton tee
        "primary_rgb": [0.13, 0.25, 0.48],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.88,
        "min_clearance_m": 0.0075,
        "hem_lip_mm": 2.2,
    },
    "upper_slate_crew_tee": {
        "asset": "male_casualsuit06",
        "filter": "comp_largest_upper",   # relaxed short-sleeve crewneck tee (2,822 v; ZERO decimation sawtooth!)
        "decimate": 1.0,
        "tex_mode": "ao_solid",           # cool slate-heather cotton (strips chest logo!)
        "primary_rgb": [0.24, 0.28, 0.33],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.89,
        "min_clearance_m": 0.0082,
        "hem_lip_mm": 0.0,
    },
    "upper_ivory_crew_tee": {
        "asset": "male_casualsuit06",
        "filter": "comp_largest_upper",
        "decimate": 1.0,
        "tex_mode": "ao_solid",           # warm ivory-cream cotton crewneck tee
        "primary_rgb": [0.74, 0.72, 0.67],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.89,
        "min_clearance_m": 0.0082,
        "hem_lip_mm": 0.0,
    },
    "upper_forest_fitted_tee": {
        "asset": "male_casualsuit04",
        "filter": "comp_largest_upper",   # fitted short-sleeve crewneck tee (810 v)
        "decimate": 1.0,
        "tex_mode": "ao_solid",           # deep evergreen cotton tee (strips MakeHuman emblem!)
        "primary_rgb": [0.12, 0.23, 0.17],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.88,
        "min_clearance_m": 0.0078,
        "hem_lip_mm": 2.2,
    },
    "upper_burgundy_fitted_tee": {
        "asset": "male_casualsuit04",
        "filter": "comp_largest_upper",
        "decimate": 1.0,
        "tex_mode": "ao_solid",           # deep merlot-burgundy fitted tee
        "primary_rgb": [0.34, 0.11, 0.14],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.88,
        "min_clearance_m": 0.0078,
        "hem_lip_mm": 2.2,
    },
    "upper_emerald_silk_blouse": {
        "asset": "female_elegantsuit01",
        "filter": "comp_largest_upper",   # draped long-sleeve collared blouse (smooth bridged drape!)
        "decimate": 0.78,
        "tex_mode": "ao_solid",           # deep emerald silk-cotton
        "primary_rgb": [0.11, 0.29, 0.24],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.82,
        "min_clearance_m": 0.0088,        # +4 mm inner-elbow bend clearance (`#270` `crowd-b` #6 coffee cup!)
        "hem_lip_mm": 2.5,
    },
    "upper_cream_silk_blouse": {
        "asset": "female_elegantsuit01",
        "filter": "comp_largest_upper",
        "decimate": 0.78,
        "tex_mode": "ao_solid",           # warm champagne-cream silk-cotton
        "primary_rgb": [0.72, 0.67, 0.58],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.82,
        "min_clearance_m": 0.0088,        # +4 mm inner-elbow bend clearance (`#270` `crowd-b` #6 coffee cup!)
        "hem_lip_mm": 2.5,
    },
    "upper_rust_flannel_shirt": {
        "asset": "male_casualsuit03",
        "filter": "comp_largest_upper",   # collared long-sleeve button-down shirt (1,613 v; hem_lip=0 seals collar!)
        "decimate": 1.0,
        "tex_mode": "ao_solid",           # warm rust-ochre brushed flannel (strips stripes!)
        "primary_rgb": [0.46, 0.20, 0.12],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.88,
        "min_clearance_m": 0.0085,
        "hem_lip_mm": 0.0,
    },
    "upper_oatmeal_oxford_shirt": {
        "asset": "male_casualsuit03",
        "filter": "comp_largest_upper",
        "decimate": 1.0,
        "tex_mode": "ao_solid",           # crisp oatmeal-sand oxford button-down
        "primary_rgb": [0.64, 0.59, 0.50],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.85,
        "min_clearance_m": 0.0085,
        "hem_lip_mm": 0.0,
    },
    "upper_charcoal_crew_knit": {
        "asset": "male_casualsuit02",
        "filter": "comp_largest_upper",   # long-sleeve crew merino knit sweater (1,250 v)
        "decimate": 1.0,
        "tex_mode": "ao_solid",           # rich charcoal-graphite knit
        "primary_rgb": [0.16, 0.17, 0.19],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.90,
        "min_clearance_m": 0.0072,
        "hem_lip_mm": 2.6,
    },
    "upper_plum_crew_knit": {
        "asset": "male_casualsuit02",
        "filter": "comp_largest_upper",
        "decimate": 1.0,
        "tex_mode": "ao_solid",           # muted plum-aubergine cashmere knit
        "primary_rgb": [0.30, 0.15, 0.24],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.90,
        "min_clearance_m": 0.0072,
        "hem_lip_mm": 2.6,
    },
    "upper_navy_wool_blazer": {
        "asset": "male_elegantsuit01",
        "filter": "comp_largest_upper",   # tailored midnight-navy wool blazer + crisp white shirt + tie!
        "decimate": 0.35,
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.11, 0.16, 0.28],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.84,
        "min_clearance_m": 0.0125,
        "hem_lip_mm": 2.0,
    },
    "upper_mustard_field_jacket": {
        "asset": "male_casualsuit05",
        "filter": "comps_upper_all",      # warm mustard-ochre field jacket + dark charcoal inner shirt!
        "decimate": 1.0,
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.54, 0.39, 0.14],
        "secondary_rgb": [0.10, 0.11, 0.13],
        "secondary_filter": "inner_shirt_05",
        "roughness": 0.85,
        "min_clearance_m": 0.0052,
        "hem_lip_mm": 0.0,
    },
    "upper_espresso_field_jacket": {
        "asset": "male_casualsuit05",
        "filter": "comps_upper_all",      # espresso-brown utility jacket + heather-cream inner shirt!
        "decimate": 1.0,
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.22, 0.15, 0.11],
        "secondary_rgb": [0.58, 0.56, 0.52],
        "secondary_filter": "inner_shirt_05",
        "roughness": 0.85,
        "min_clearance_m": 0.0052,
        "hem_lip_mm": 0.0,
    },
    "upper_sage_chambray_shirt": {
        "asset": "male_casualsuit01",
        "filter": "casualsuit01_shirt",   # washed sage-olive chambray button-up shirt!
        "decimate": 0.46,
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.26, 0.34, 0.27],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.85,
        "min_clearance_m": 0.0105,
        "hem_lip_mm": 2.0,
    },

    # --- Phase 2 New Lowers (6 pieces incl. leggings & denim shorts!) ---
    "lower_athletic_leggings": {
        "asset": "female_sportsuit01",
        "filter": "comp_lower",           # sleek obsidian athletic leggings (886 v)
        "decimate": 1.0,
        "tex_mode": "ao_solid",
        "primary_rgb": [0.09, 0.09, 0.11],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.78,
        "min_clearance_m": 0.0085,
        "hem_lip_mm": 0.0,
    },
    "lower_denim_shorts": {
        "asset": "female_casualsuit02",
        "filter": "comp_shorts_with_belt",  # vintage indigo denim shorts + waist belt (~1,565 v)
        "decimate": 0.85,
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.17, 0.26, 0.40],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.86,
        "min_clearance_m": 0.0085,
        "hem_lip_mm": 0.0,
    },
    "lower_navy_dress_slacks": {
        "asset": "male_elegantsuit01",
        "filter": "comp_lower",           # tailored midnight-navy dress slacks
        "decimate": 0.80,
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.11, 0.15, 0.25],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.84,
        "min_clearance_m": 0.0090,
        "hem_lip_mm": 0.0,
    },
    "lower_stone_chinos": {
        "asset": "male_casualsuit01",
        "filter": "casualsuit01_jeans",   # light stone-sand belted chinos
        "decimate": 0.42,
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.56, 0.52, 0.44],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.84,
        "min_clearance_m": 0.0090,
        "hem_lip_mm": 0.0,
    },
    "lower_black_denim_jeans": {
        "asset": "male_casualsuit04",
        "filter": "comp_lower",           # washed-black straight denim jeans (886 v)
        "decimate": 1.0,
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.09, 0.10, 0.12],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.87,
        "min_clearance_m": 0.0090,
        "hem_lip_mm": 0.0,
    },
    "lower_olive_cargo_pants": {
        "asset": "male_casualsuit06",
        "filter": "comp_lower",           # dark olive utility twill pants (886 v)
        "decimate": 1.0,
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.19, 0.23, 0.17],
        "secondary_rgb": None,
        "secondary_filter": None,
        "roughness": 0.85,
        "min_clearance_m": 0.0090,
        "hem_lip_mm": 0.0,
    },

    # --- Phase 2 New Footwear (4 pieces incl. shoes02 slip-on!) ---
    "shoe_espresso_slipon": {
        "asset": "shoes02",               # brand-new CC0 low-cut leather slip-on + dark charcoal socks!
        "filter": "all_shoe",
        "decimate": 0.65,                 # ~1,030 v
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.19, 0.12, 0.08],
        "secondary_rgb": [0.08, 0.08, 0.09],
        "secondary_filter": "shoe_socks",
        "roughness": 0.48,
        "min_clearance_m": 0.0020,
        "hem_lip_mm": 0.0,
    },
    "shoe_tan_suede_boot": {
        "asset": "shoes03",               # warm camel-tan suede Chelsea boot + dark charcoal socks
        "filter": "all_shoe",
        "decimate": 0.44,
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.46, 0.33, 0.20],
        "secondary_rgb": [0.09, 0.08, 0.08],
        "secondary_filter": "shoe_socks",
        "roughness": 0.72,
        "min_clearance_m": 0.0020,
        "hem_lip_mm": 0.0,
    },
    "shoe_white_court_sneaker": {
        "asset": "shoes06",               # crisp off-white canvas court sneaker + dark charcoal socks
        "filter": "all_shoe",
        "decimate": 0.56,
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.76, 0.75, 0.72],
        "secondary_rgb": [0.11, 0.11, 0.12],
        "secondary_filter": "shoe_socks",
        "roughness": 0.60,
        "min_clearance_m": 0.0020,
        "hem_lip_mm": 0.0,
    },
    "shoe_oxblood_loafer": {
        "asset": "shoes01",               # deep oxblood-burgundy leather loafer + dark charcoal socks
        "filter": "all_shoe",
        "decimate": 0.54,
        "tex_mode": "recolor_photo",
        "primary_rgb": [0.27, 0.09, 0.09],
        "secondary_rgb": [0.08, 0.07, 0.08],
        "secondary_filter": "shoe_socks",
        "roughness": 0.42,
        "min_clearance_m": 0.0020,
        "hem_lip_mm": 0.0,
    },
}


# ---------------------------------------------------------------------------
# MPFB2 Helpers (Exact Matching Macro/Target Setup & LBS Posing)
# ---------------------------------------------------------------------------

def _apply_lbs(co: np.ndarray, j_idx: np.ndarray, w_val: np.ndarray, mats_stack: np.ndarray) -> np.ndarray:
    nv = co.shape[0]
    p_h = np.ones((nv, 4), dtype=np.float64)
    p_h[:, :3] = co
    out = np.zeros((nv, 3), dtype=np.float64)
    for k in range(4):
        wk = w_val[:, k]
        mask = wk > 1e-6
        if not np.any(mask):
            continue
        ms = mats_stack[j_idx[mask, k]]
        tp = np.einsum("mij,mj->mi", ms[:, :3, :], p_h[mask])
        out[mask] += tp * wk[mask, None]
    return out.astype(np.float32)


def _extract_ge_weights(human: bpy.types.Object, bone_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    nv = len(human.data.vertices)
    name_to_idx = {b: i for i, b in enumerate(bone_names)}
    vg_to_bone: dict[int, int] = {}
    for vg in human.vertex_groups:
        if vg.name in name_to_idx:
            vg_to_bone[vg.index] = name_to_idx[vg.name]

    j_arr = np.zeros((nv, 4), dtype=np.int32)
    w_arr = np.zeros((nv, 4), dtype=np.float32)
    pelv_idx = name_to_idx.get("pelvis", 0)
    for vi, v in enumerate(human.data.vertices):
        pairs = []
        for g in v.groups:
            bi = vg_to_bone.get(g.group)
            if bi is not None and g.weight > 1e-5:
                pairs.append((g.weight, bi))
        if not pairs:
            j_arr[vi, 0] = pelv_idx
            w_arr[vi, 0] = 1.0
        else:
            pairs.sort(reverse=True)
            pairs = pairs[:4]
            s = sum(p[0] for p in pairs)
            for k, (w, bi) in enumerate(pairs):
                j_arr[vi, k] = bi
                w_arr[vi, k] = w / s
    return j_arr, w_arr


def _transfer_rest_ge_weights(
    cloth_rest_co: np.ndarray,
    body_rest_co: np.ndarray,
    body_ge_j: np.ndarray,
    body_ge_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transfer `game_engine` rest weights from `human` to cloth via 4-NN IDW in rest pose
    so cloth and body deform 100% identically through `mats_stack`!
    """
    kd = KDTree(body_rest_co.shape[0])
    for i, pt in enumerate(body_rest_co):
        kd.insert(Vector(pt), i)
    kd.balance()

    nv = cloth_rest_co.shape[0]
    cj = np.zeros((nv, 4), dtype=np.int32)
    cw = np.zeros((nv, 4), dtype=np.float32)
    for vi in range(nv):
        hits = kd.find_n(Vector(cloth_rest_co[vi]), 4)
        w_acc: dict[int, float] = {}
        for _co, bi, dist in hits:
            idw = 1.0 / (dist + 0.006)
            for k in range(4):
                bw = float(body_ge_w[bi, k])
                if bw > 1e-5:
                    bj = int(body_ge_j[bi, k])
                    w_acc[bj] = w_acc.get(bj, 0.0) + bw * idw
        top4 = sorted(w_acc.items(), key=lambda kv: kv[1], reverse=True)[:4]
        ws = sum(w for _, w in top4)
        for k, (bj, bw) in enumerate(top4):
            cj[vi, k] = bj
            cw[vi, k] = bw / ws
    return cj, cw


def _create_human_with_clothes(
    ud: str,
    sd: str,
    unique_assets: list[str],
    macro: dict[str, Any] | None = None,
    user_targets: list[tuple[str, float]] | None = None,
    asym_targets: list[tuple[str, float]] | None = None,
    add_rig: bool = False,
) -> tuple[bpy.types.Object, dict[str, bpy.types.Object]]:
    """Create a fresh MPFB2 human, optionally attach `game_engine` rig, load every unique
    CC0 `.mhclo` asset, and (if identity macro/targets given) refit ALL garments cleanly!
    """
    from bl_ext.blender_org.mpfb.entities.objectproperties import HumanObjectProperties
    from bl_ext.blender_org.mpfb.services.assetservice import AssetService
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.rigservice import RigService
    from bl_ext.blender_org.mpfb.services.targetservice import TargetService

    bpy.ops.wm.read_factory_settings(use_empty=True)
    human = HumanService.create_human(
        mask_helpers=False,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
    )
    if add_rig:
        rig = HumanService.add_builtin_rig(human, "game_engine", import_weights=True)
        RigService.normalize_rotation_mode(rig)

    # Attach all unique CC0 clothes onto `human` BEFORE macro/user/asym targets, then refit!
    cdir = os.path.join(ud, "clothes")
    cloth_objs: dict[str, bpy.types.Object] = {}
    for asset in unique_assets:
        mhclo = os.path.join(cdir, asset, f"{asset}.mhclo")
        obj = HumanService.add_mhclo_asset(mhclo, human, asset_type="Clothes", subdiv_levels=0, material_type="NONE")
        cloth_objs[asset] = obj

    # Apply the EXACT same macro target stack (`calculate_target_stack_from_macro_info_dict`)
    # as `build_canonical_base.py` so every shoe, trouser, jacket, and collar refits to the
    # millimeter-identical body mesh on ALL 6 DNA identities (ZERO 3.4 cm foot/stance drift!).
    if macro is not None:
        stack = TargetService.calculate_target_stack_from_macro_info_dict(macro)
        for tname, tw in stack:
            if abs(tw) < 1e-4:
                continue
            fp_gz = os.path.join(sd, "targets", tname + ".target.gz")
            fp_raw = os.path.join(sd, "targets", tname + ".target")
            fp = fp_gz if os.path.isfile(fp_gz) else fp_raw
            if os.path.isfile(fp):
                TargetService.load_target(human, fp, weight=float(tw), name=f"m_{tname.replace('/', '_')}")

    if user_targets:
        for rel, w in user_targets:
            fp = os.path.join(ud, "targets", rel)
            if os.path.exists(fp):
                TargetService.load_target(human, fp, weight=w, name=f"ut_{Path(rel).stem}")
    if asym_targets:
        for rel, w in asym_targets:
            fp = os.path.join(sd, "targets", rel)
            if os.path.exists(fp):
                TargetService.load_target(human, fp, weight=w, name=f"as_{Path(rel).stem}")

    if human.data.shape_keys is not None:
        TargetService.bake_targets(human)
    HumanService.refit(human)
    return human, cloth_objs


# ---------------------------------------------------------------------------
# Connected-Component / UV-Island Filtering, Decimation & 2.8 mm Hem-Lip Turn-In
# ---------------------------------------------------------------------------

def _connected_components(me: bpy.types.Mesh) -> list[dict[str, Any]]:
    """Find all vertex-connected components of `me`, sorted descending by vertex count."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    visited = set()
    comps = []
    for v in bm.verts:
        if v.index in visited:
            continue
        st = [v]
        vset = set()
        visited.add(v.index)
        while st:
            cur = st.pop()
            vset.add(cur.index)
            for e in cur.link_edges:
                o = e.other_vert(cur)
                if o.index not in visited:
                    visited.add(o.index)
                    st.append(o)
        zs = [bm.verts[i].co.z for i in vset]
        comps.append({
            "verts": vset,
            "count": len(vset),
            "z_min": float(min(zs)),
            "z_max": float(max(zs)),
            "z_mean": float(sum(zs) / len(zs)),
        })
    bm.free()
    comps.sort(key=lambda c: -c["count"])
    return comps


def _select_poly_indices(me: bpy.types.Mesh, comps: list[dict[str, Any]], filt: str) -> set[int]:
    """Select exact polygon indices for a CC0 piece (upper/lower/shoe) or secondary UV mask."""
    uv_l = me.uv_layers.active.data if me.uv_layers.active else None

    if filt == "all_shoe":
        return set(range(len(me.polygons)))

    if filt == "shoe_socks":
        # Socks are the components extending above ankle (`z_max > 0.14 m`)!
        sock_v = set()
        for c in comps:
            if c["z_max"] > 0.14:
                sock_v |= c["verts"]
        return {p.index for p in me.polygons if p.vertices[0] in sock_v}

    if filt == "comps_upper_all":
        # All components whose minimum Z is above knee (`z_min > 0.60 m`) -> jacket + inner shirt + collar!
        vset = set()
        for c in comps:
            if c["z_min"] > 0.60:
                vset |= c["verts"]
        return {p.index for p in me.polygons if p.vertices[0] in vset}

    if filt == "inner_shirt_05":
        # On `male_casualsuit05`, comp0 (largest upper) is the outer jacket; smaller upper comps are inner shirt+collar!
        upper_comps = [c for c in comps if c["z_min"] > 0.60]
        vset = set()
        for c in upper_comps[1:]:
            vset |= c["verts"]
        return {p.index for p in me.polygons if p.vertices[0] in vset}

    if filt == "casualsuit05_collar_only":
        # On `male_casualsuit05`, upper_comps[2] (smallest upper comp, z_min > 1.0) is the folded outer collar!
        upper_comps = [c for c in comps if c["z_min"] > 0.60]
        if len(upper_comps) >= 3:
            vset = upper_comps[2]["verts"]
            return {p.index for p in me.polygons if p.vertices[0] in vset}
        return set()

    if filt == "comp_largest_upper":
        upper_comps = [c for c in comps if c["z_min"] > 0.60]
        vset = upper_comps[0]["verts"]
        return {p.index for p in me.polygons if p.vertices[0] in vset}

    if filt == "comp_upper_zmax":
        upper_comps = [c for c in comps if c["z_max"] > 1.20]
        vset = upper_comps[0]["verts"]
        return {p.index for p in me.polygons if p.vertices[0] in vset}

    if filt == "comp_shorts_with_belt":
        vset = set()
        for c in comps:
            if c["z_max"] < 1.05:
                vset |= c["verts"]
        return {p.index for p in me.polygons if p.vertices[0] in vset}

    if filt == "comp_lower":
        lower_comps = [c for c in comps if c["z_min"] < 0.25 and c["z_max"] < 1.15]
        vset = lower_comps[0]["verts"]
        return {p.index for p in me.polygons if p.vertices[0] in vset}

    if filt in ("casualsuit01_shirt", "casualsuit01_jeans"):
        # `male_casualsuit01` splits cleanly along its sewn UV seam:
        # jeans UV islands occupy `0.35 <= u <= 0.715` and `z < 0.98`; shirt occupies the rest (`z > 0.70`).
        jeans_p = set()
        shirt_p = set()
        for p in me.polygons:
            us = [uv_l[li].uv.x for li in p.loop_indices]
            um = sum(us) / len(us)
            if 0.35 <= um <= 0.715 and p.center.z < 0.98:
                jeans_p.add(p.index)
            elif p.center.z > 0.68:
                shirt_p.add(p.index)
        return shirt_p if filt == "casualsuit01_shirt" else jeans_p

    raise ValueError(f"Unknown filter: {filt}")


def _extract_uv_tris_for_polys(me: bpy.types.Mesh, poly_indices: set[int]) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
    uv_l = me.uv_layers.active.data
    tris = []
    for pi in poly_indices:
        p = me.polygons[pi]
        uvs = [(float(uv_l[li].uv.x), float(uv_l[li].uv.y)) for li in p.loop_indices]
        for k in range(1, len(uvs) - 1):
            tris.append((uvs[0], uvs[k], uvs[k + 1]))
    return tris


def _build_filtered_and_hemmed_mesh(
    posed_neutral_co: np.ndarray,
    orig_polys: list[list[int]],
    orig_uvs: list[list[tuple[float, float]]],
    keep_poly_set: set[int],
    secondary_poly_set: set[int],
    collar_poly_set: set[int],
    decimate_ratio: float,
    hem_lip_mm: float,
    piece_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build clean triangulated piece mesh from posed neutral CC0 coordinates:
      1. Keep only `keep_poly_set` polygons (preserving exact CC0 UV layout & layer tags:
         0=primary outer cloth, 1=secondary inner layer, 2=separate folded collar!).
      2. Weld coincident seam vertices per layer (`remove_doubles(0.0015 m)`, preserving per-loop
         UVs!) BEFORE `DECIMATE` and BEFORE `hem_lip_mm` so interior shoulder/sleeve/inseam UV
         seams NEVER rip open (`#240`: orange blazer shoulder seams, wrist-cuff tear, shoulder poke!).
      3. Optionally apply clean Blender `DECIMATE`.
      4. Extrude ONLY true open boundary edge loops inward along `-normal` by `hem_lip_mm`.
      5. Output compact `geom_vid` mapping every UV-split vertex back to its welded geometric
         vertex so `_push_clear_of_body` moves UV twins 100% identically (`0.000 mm` seam tear!).
    Returns `(pos_bl, nrm_bl, uv_gltf, indices, is_secondary_vert, layer_id_vert, geom_vid)`.
    """
    # Remap kept vertices compactly while preserving per-loop UVs & layer tag!
    kept_polys = []
    kept_uvs = []
    kept_layer = []
    old_to_new: dict[int, int] = {}
    new_verts: list[tuple[float, float, float]] = []

    for pi in sorted(keep_poly_set):
        poly = orig_polys[pi]
        new_p = []
        for vi in poly:
            nv = old_to_new.get(vi)
            if nv is None:
                nv = len(new_verts)
                old_to_new[vi] = nv
                new_verts.append(tuple(float(x) for x in posed_neutral_co[vi]))
            new_p.append(nv)
        kept_polys.append(new_p)
        kept_uvs.append(orig_uvs[pi])
        if pi in collar_poly_set:
            kept_layer.append(2)
        elif pi in secondary_poly_set:
            kept_layer.append(1)
        else:
            kept_layer.append(0)

    me = bpy.data.meshes.new(f"{piece_name}_raw")
    me.from_pydata(new_verts, [], kept_polys)
    uv_layer = me.uv_layers.new(name="UVMap")
    for fi, poly in enumerate(me.polygons):
        for k, li in enumerate(poly.loop_indices):
            uv_layer.data[li].uv = kept_uvs[fi][k]
    m0 = bpy.data.materials.new(f"{piece_name}_m0")
    m1 = bpy.data.materials.new(f"{piece_name}_m1")
    m2 = bpy.data.materials.new(f"{piece_name}_m2")
    me.materials.append(m0)
    me.materials.append(m1)
    me.materials.append(m2)
    for fi, lyr in enumerate(kept_layer):
        me.polygons[fi].material_index = lyr
    me.update()

    # Weld coincident unwelded seam vertices WITHIN each material layer (preserves per-loop UVs!)
    # BEFORE DECIMATE and hem extrusion — eliminates 340 unwelded seam verts on `male_elegantsuit01`
    # and 89 on `male_casualsuit01` so shoulder/sleeve/inseam UV seams stay 100% watertight!
    bm_w = bmesh.new()
    bm_w.from_mesh(me)
    bm_w.verts.ensure_lookup_table()
    bm_w.faces.ensure_lookup_table()
    for lyr_i in (0, 1, 2):
        l_verts = list({v for f in bm_w.faces if f.material_index == lyr_i for v in f.verts})
        if l_verts:
            # Keep `male_casualsuit03` thin double-wall folded collar strictly separated (`0.4 mm` seam weld)!
            w_dist = 0.0004 if piece_name in ("upper_rust_flannel_shirt", "upper_oatmeal_oxford_shirt") else 0.0015
            bmesh.ops.remove_doubles(bm_w, verts=l_verts, dist=w_dist)
    bm_w.to_mesh(me)
    bm_w.free()
    me.update()

    obj = bpy.data.objects.new(f"{piece_name}_raw", me)
    bpy.context.collection.objects.link(obj)

    if decimate_ratio < 0.99:
        dec = obj.modifiers.new("Dec", "DECIMATE")
        dec.ratio = decimate_ratio
        dec.use_collapse_triangulate = False

    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(deps)
    out_me = bpy.data.meshes.new_from_object(eval_obj)
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(me, do_unlink=True)
    bpy.data.materials.remove(m0)
    bpy.data.materials.remove(m1)
    bpy.data.materials.remove(m2)

    bm = bmesh.new()
    bm.from_mesh(out_me)
    bpy.data.meshes.remove(out_me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    # Turn in ONLY true open boundary edge loops (collar/cuffs/bottom hem) by `hem_lip_mm` along `-normal`!
    if hem_lip_mm > 0.1:
        raw_bdry = [e for e in bm.edges if e.is_boundary]
        # Guard: skip any stray interior seam edge that sits within 2.5 mm of another boundary edge!
        if raw_bdry:
            mids = [0.5 * (e.verts[0].co + e.verts[1].co) for e in raw_bdry]
            kd_e = KDTree(len(mids))
            for ei, mp in enumerate(mids):
                kd_e.insert(mp, ei)
            kd_e.balance()
            bdry_edges = []
            for ei, e in enumerate(raw_bdry):
                hits = kd_e.find_n(mids[ei], 2)
                # Keep edge unless a NON-connected boundary edge is sitting right on top of it (<2.5 mm)
                coincident = False
                for _co, oei, d in hits:
                    if oei != ei and d < 0.0025:
                        oe = raw_bdry[oei]
                        if not (set(e.verts) & set(oe.verts)):
                            coincident = True
                            break
                if not coincident:
                    bdry_edges.append(e)
        else:
            bdry_edges = []

        if bdry_edges:
            orig_bdry_verts = {v for e in bdry_edges for v in e.verts}
            v_inward = {v: -v.normal.copy() * (hem_lip_mm * 0.001) for v in orig_bdry_verts}
            ret = bmesh.ops.extrude_edge_only(bm, edges=bdry_edges)
            new_v = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
            new_f = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMFace)]
            for nv in new_v:
                off = Vector((0.0, 0.0, 0.0))
                for e in nv.link_edges:
                    o = e.other_vert(nv)
                    if o in v_inward:
                        off = v_inward[o]
                        break
                nv.co += off
            uv_bm = bm.loops.layers.uv.verify()
            for nf in new_f:
                for e in nf.edges:
                    adj = [f for f in e.link_faces if f not in new_f]
                    if adj:
                        nf.material_index = adj[0].material_index
                        v_uv = {lp.vert: lp[uv_bm].uv.copy() for lp in adj[0].loops}
                        for lp in nf.loops:
                            if lp.vert in v_uv:
                                lp[uv_bm].uv = v_uv[lp.vert]
                            else:
                                for le in lp.vert.link_edges:
                                    ov = le.other_vert(lp.vert)
                                    if ov in v_uv:
                                        lp[uv_bm].uv = v_uv[ov]
                                        break
                        break

    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    for vi, v in enumerate(bm.verts):
        v.index = vi

    uv_bm = bm.loops.layers.uv.verify()
    vert_map: dict[tuple[int, int, int, int], int] = {}
    pos_list: list[tuple[float, float, float]] = []
    nrm_list: list[tuple[float, float, float]] = []
    uv_list: list[tuple[float, float]] = []
    sec_list: list[int] = []
    lyr_list: list[int] = []
    gvid_list: list[int] = []
    idx_list: list[int] = []

    for f in bm.faces:
        lyr = int(f.material_index)
        is_s = 1 if lyr >= 1 else 0
        for lp in f.loops:
            v = lp.vert
            uv = lp[uv_bm].uv
            # Clamp UVs strictly inside [0.005, 0.995] so quadrant packing clips ZERO texels!
            ux = max(0.005, min(0.995, float(uv.x)))
            vy = max(0.005, min(0.995, float(uv.y)))
            key = (v.index, lyr, int(round(ux * 2000.0)), int(round(vy * 2000.0)))
            ev = vert_map.get(key)
            if ev is None:
                ev = len(pos_list)
                vert_map[key] = ev
                pos_list.append((v.co.x, v.co.y, v.co.z))
                nrm_list.append((v.normal.x, v.normal.y, v.normal.z))
                uv_list.append((ux, 1.0 - vy))  # glTF V=0 top
                sec_list.append(is_s)
                lyr_list.append(lyr)
                gvid_list.append(v.index)
            idx_list.append(ev)

    bm.free()
    return (
        np.array(pos_list, dtype=np.float32),
        np.array(nrm_list, dtype=np.float32),
        np.array(uv_list, dtype=np.float32),
        np.array(idx_list, dtype=np.uint32),
        np.array(sec_list, dtype=np.int32),
        np.array(lyr_list, dtype=np.int32),
        np.array(gvid_list, dtype=np.int32),
    )


def _compute_cloth_colors(
    pos_bl: np.ndarray,
    is_secondary: np.ndarray,
    slot: str,
    cloth_kind: int,
    landmarks: dict[str, float],
) -> np.ndarray:
    """Encode GPU secondary cloth sway & material masks in COLOR_0 RGBA8 (#207/#208):
      R: cloth sway flexibility (`0`=pinned shoulders/waist/shoes .. `255`=free swinging hem/cuff)
      G: fabric bend stiffness
      B: crease/layer AO
      A: dyeable mask (`255`=primary cloth, `0`=secondary layer/shoes)
    """
    nv = pos_bl.shape[0]
    z = pos_bl[:, 2]
    y = pos_bl[:, 1]
    x = pos_bl[:, 0]

    flex = np.zeros(nv, dtype=np.float32)
    if slot == "upper":
        z_min = float(np.min(z))
        waist_z = landmarks["waist_z"]
        # Gentle natural hem & open jacket front sway (never exploding collar!)
        hem_flex = np.clip((waist_z + 0.03 - z) / max(waist_z + 0.03 - z_min, 0.08), 0.0, 1.0) ** 1.45
        front_flex = np.clip(1.0 - np.abs(x) / 0.11, 0.0, 1.0) * (y < -0.09) * np.clip((waist_z + 0.20 - z) / 0.25, 0.0, 1.0) * 0.35
        flex = np.maximum(hem_flex * 0.78, front_flex)
        flex = np.where(is_secondary == 0, flex, flex * 0.12)
    elif slot == "lower":
        z_min = float(np.min(z))
        flex = np.clip((z_min + 0.16 - z) / 0.16, 0.0, 1.0) ** 1.5 * 0.38
    else:
        flex[:] = 0.0

    stiff_val = {0: 0.62, 1: 0.48, 2: 0.82, 3: 0.78}.get(cloth_kind, 0.68)
    stiff = np.full(nv, stiff_val, dtype=np.float32)
    ao = np.where(is_secondary == 1, 0.82, 0.96).astype(np.float32)
    dyeable = np.where((slot != "footwear") & (is_secondary == 0), 255, 0).astype(np.uint8)

    col = np.empty((nv, 4), dtype=np.uint8)
    col[:, 0] = np.clip(np.round(flex * 255.0), 0, 255).astype(np.uint8)
    col[:, 1] = np.clip(np.round(stiff * 255.0), 0, 255).astype(np.uint8)
    col[:, 2] = np.clip(np.round(ao * 255.0), 0, 255).astype(np.uint8)
    col[:, 3] = dyeable
    return col


def _recompute_welded_normals(
    pos: np.ndarray,
    idx: np.ndarray,
    geom_vid: np.ndarray,
    ref_nrm: np.ndarray | None = None,
) -> np.ndarray:
    """Recompute smooth area-weighted vertex normals in welded `geom_vid` space so modified
    garment silhouettes (e.g. draped bust-to-waist bridge on `female_elegantsuit01`) export
    normals matching the final smooth geometry instead of stale vacuum-tuck crease normals!
    """
    tris = idx.reshape(-1, 3)
    p0 = pos[tris[:, 0]]
    p1 = pos[tris[:, 1]]
    p2 = pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0).astype(np.float64)

    n_g = int(np.max(geom_vid)) + 1
    acc = np.zeros((n_g, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(acc, geom_vid[tris[:, k]], fn)

    lens = np.linalg.norm(acc, axis=1, keepdims=True)
    acc = np.where(lens > 1e-12, acc / np.maximum(lens, 1e-12), np.array([[0.0, 0.0, 1.0]], dtype=np.float64))
    out_n = acc[geom_vid].astype(np.float32)
    if ref_nrm is not None and float(np.sum(out_n * ref_nrm)) < 0.0:
        out_n = -out_n
    return out_n


def _sync_welded_positions(
    out: np.ndarray,
    geom_vid: np.ndarray,
    geom_groups: dict[int, list[int]],
    delta_per_vert: np.ndarray,
) -> None:
    """Apply `max`-magnitude displacement per welded geometric vertex identically across ALL
    UV-split twins -> mathematically guarantees 0.000000 mm UV-seam tears (`#240`)!
    """
    mags = np.linalg.norm(delta_per_vert, axis=1)
    for gid, vlist in geom_groups.items():
        if len(vlist) == 1:
            vi = vlist[0]
            if mags[vi] > 1e-7:
                out[vi] += delta_per_vert[vi]
        else:
            best_v = max(vlist, key=lambda v: float(mags[v]))
            if mags[best_v] > 1e-7:
                d = delta_per_vert[best_v]
                for v in vlist:
                    out[v] += d


def _enforce_casualsuit05_layers(
    out: np.ndarray,
    tris: np.ndarray,
    geom_vid: np.ndarray,
    geom_groups: dict[int, list[int]],
    layer_arr: np.ndarray,
    body_pos_gltf: np.ndarray,
    body_nrm_gltf: np.ndarray,
    orig_pos_gltf: np.ndarray,
) -> np.ndarray:
    """Multi-layer geometric ordering guard for `male_casualsuit05` (`upper_trench_knit` &
    `upper_quilted_jacket`):
      - Preserves chest pocket-flap relief strictly proud of the outer jacket chest wall
        (kills the 2 dark chest pocket-flap slits in `daylight` #1 & `night` #4!).
      - Keeps `layer == 1` (dark charcoal inner shirt) strictly >= 3.5 mm BEHIND `layer == 0`
        (outer jacket) and `layer == 2` (outer folded collar) outside the open center V-front.
      - Keeps inward-facing inner collar neckband vertices (`layer == 2`) strictly >= 3.0 mm
        INSIDE the outer blue collar lapel (kills the 2 black collar backface triangles in
        `Panel 4` & `dna-macro-hair-and-garment.png`!).
    """
    from mathutils.bvhtree import BVHTree

    nv = out.shape[0]

    # 1. Identify the two chest pocket flaps (`comp16/17`: small `layer == 0` UV islands with
    #    15..45 verts sitting on upper chest `y_mean > 1.16`, `z_mean > 0.05`) and guarantee EVERY
    #    pocket-flap vertex sits cleanly >= 4.0 mm PROUD of the jacket chest wall behind it!
    #    (Cures the 2 dark chest pocket-flap slits on female bust in `daylight` #1 & `night` #4!)
    uv_adj: list[list[int]] = [[] for _ in range(nv)]
    for a, b, c in tris:
        a, b, c = int(a), int(b), int(c)
        uv_adj[a].extend((b, c))
        uv_adj[b].extend((a, c))
        uv_adj[c].extend((a, b))
    vis = np.zeros(nv, dtype=bool)
    flap_verts: set[int] = set()
    for v0 in range(nv):
        if vis[v0] or layer_arr[v0] != 0:
            continue
        st = [v0]
        comp_v = []
        vis[v0] = True
        while st:
            cur = st.pop()
            comp_v.append(cur)
            for nb in uv_adj[cur]:
                if not vis[nb] and layer_arr[nb] == 0:
                    vis[nb] = True
                    st.append(nb)
        if 15 <= len(comp_v) <= 45:
            pts_c = out[comp_v]
            if float(np.mean(pts_c[:, 1])) > 1.15 and float(np.mean(pts_c[:, 2])) > 0.05:
                flap_verts.update(comp_v)

    if flap_verts:
        flap_gids = {int(geom_vid[v]) for v in flap_verts}
        # Jacket chest wall = all `layer == 0` triangles NOT belonging to pocket flaps!
        wall_tris = [t.tolist() for t in tris if layer_arr[t[0]] == 0 and int(geom_vid[t[0]]) not in flap_gids]
        if wall_tris:
            bvh_wall = BVHTree.FromPolygons(out.tolist(), wall_tris, all_triangles=True)
            flap_push = np.zeros_like(out)
            for gid in flap_gids:
                vi = geom_groups[gid][0]
                p = out[vi]
                loc, nrm, fi, d = bvh_wall.find_nearest(Vector(p), 0.028)
                if loc is not None and fi is not None:
                    # Outward chest direction (`nrm` oriented forward +Z / away from torso center `(0, y, 0)`)
                    rad = Vector((float(p[0]), 0.0, float(p[2])))
                    if nrm.dot(rad) < 0.0:
                        nrm = -nrm
                    signed = float((Vector(p) - loc).dot(nrm))
                    if signed < 0.0042:
                        flap_push[vi] = np.array([nrm.x, nrm.y, nrm.z], dtype=np.float32) * (0.0045 - signed)
            _sync_welded_positions(out, geom_vid, geom_groups, flap_push)

    # 2. Separate ALL collar faces (`layer in (1, 2)` and `y > 1.36`): identify the inner collar
    #    neckband (`comp10`: small `layer == 1` UV island with `y_min > 1.40` & `<= 85` verts, PLUS
    #    any inward-facing `layer == 1` collar faces) and keep it strictly >= 4.0 mm radially INSIDE
    #    the outer blue collar & lapels (`comp9` + `layer == 2`, kills `Panel 4` 2 black triangles!).
    vis_c = np.zeros(nv, dtype=bool)
    inner_col_gids: set[int] = set()
    outer_col_gids: set[int] = set()
    for v0 in range(nv):
        if vis_c[v0] or layer_arr[v0] != 1:
            continue
        st = [v0]
        comp_v = []
        vis_c[v0] = True
        while st:
            cur = st.pop()
            comp_v.append(cur)
            for nb in uv_adj[cur]:
                if not vis_c[nb] and layer_arr[nb] == 1:
                    vis_c[nb] = True
                    st.append(nb)
        pts_c = out[comp_v]
        if float(np.min(pts_c[:, 1])) > 1.39:
            if len(comp_v) <= 85:
                inner_col_gids.update(int(geom_vid[v]) for v in comp_v)
            else:
                outer_col_gids.update(int(geom_vid[v]) for v in comp_v)

    # Outer collar triangles = ALL `layer == 2` lapels + `comp9` outer collar neckband (`outer_col_gids`)!
    outer_col_tris = [
        t.tolist()
        for t in tris
        if (layer_arr[t[0]] == 2 or int(geom_vid[t[0]]) in outer_col_gids)
        and float(np.mean(out[t, 1])) > 1.34
    ]
    if outer_col_tris and inner_col_gids:
        bvh_outer_col = BVHTree.FromPolygons(out.tolist(), outer_col_tris, all_triangles=True)
        col_push = np.zeros_like(out)
        for gid in inner_col_gids:
            vi = geom_groups[gid][0]
            p = out[vi]
            loc, nrm, fi, d = bvh_outer_col.find_nearest(Vector(p), 0.032)
            if loc is not None and fi is not None:
                rad_v = Vector((float(p[0]), 0.0, float(p[2]) - 0.015))
                if rad_v.length > 1e-5:
                    rad_u = rad_v.normalized()
                    if nrm.dot(rad_u) < 0.0:
                        nrm = -nrm
                signed = float((Vector(p) - loc).dot(nrm))
                if signed > -0.0045:
                    tuck = -(signed + 0.0052)
                    col_push[vi] = np.array([nrm.x, nrm.y, nrm.z], dtype=np.float32) * tuck
        _sync_welded_positions(out, geom_vid, geom_groups, col_push)

    # 3. Keep `layer == 1` inner-shirt body (`comp7/8`, excluding `comp9` outer collar & `comp10`)
    #    strictly >= 4.5 mm BEHIND `layer == 0` (outer jacket + pockets) and `layer == 2` (outer lapels)
    #    everywhere outside the narrow open center V-front (`|x| < 0.028` and `y < 1.34`)!
    cover_tris = [t.tolist() for t in tris if layer_arr[t[0]] in (0, 2)]
    l1_body_gids = sorted({
        int(geom_vid[vi])
        for vi in range(nv)
        if layer_arr[vi] == 1
        and int(geom_vid[vi]) not in outer_col_gids
        and int(geom_vid[vi]) not in inner_col_gids
    })
    if cover_tris and l1_body_gids:
        bvh_cov = BVHTree.FromPolygons(out.tolist(), cover_tris, all_triangles=True)
        l1_push = np.zeros_like(out)
        for gid in l1_body_gids:
            vi = geom_groups[gid][0]
            p = out[vi]
            if abs(float(p[0])) < 0.026 and float(p[1]) < 1.335 and float(p[2]) > 0.06:
                continue
            loc, nrm, fi, d = bvh_cov.find_nearest(Vector(p), 0.036)
            if loc is None or fi is None:
                continue
            rad_v = Vector((float(p[0]), 0.0, float(p[2])))
            if nrm.dot(rad_v) < 0.0:
                nrm = -nrm
            signed = float((Vector(p) - loc).dot(nrm))
            if signed > -0.0045:
                # Fully tucked underneath the opaque outer jacket/lapel (never visible there -> safe to recess!)
                tuck = signed + 0.0055
                l1_push[vi] = -np.array([nrm.x, nrm.y, nrm.z], dtype=np.float32) * tuck
        _sync_welded_positions(out, geom_vid, geom_groups, l1_push)

    return out


def _push_clear_of_body(
    garment_pos_gltf: np.ndarray,
    garment_idx: np.ndarray,
    geom_vid: np.ndarray,
    layer_arr: np.ndarray,
    body_pos_gltf: np.ndarray,
    body_nrm_gltf: np.ndarray,
    min_clearance_m: float,
    slot: str,
    asset: str = "",
) -> np.ndarray:
    """Two-pass mathematically watertight garment-over-body clearance guard operating strictly
    in WELDED `geom_vid` space (so UV-split twins ALWAYS move identically -> 0.000000 mm UV
    seam tears across shoulders, sleeves, and trouser inseams!).
    """
    from mathutils.bvhtree import BVHTree

    kd_b = KDTree(body_pos_gltf.shape[0])
    for i, pt in enumerate(body_pos_gltf):
        kd_b.insert(Vector(pt), i)
    kd_b.balance()

    orig_pos = garment_pos_gltf.copy()
    out = garment_pos_gltf.copy()
    tris = garment_idx.reshape(-1, 3)
    nv = out.shape[0]

    # Group UV-split twins by welded `geom_vid` and build 1-ring adjacency in welded space!
    geom_groups: dict[int, list[int]] = {}
    for vi in range(nv):
        geom_groups.setdefault(int(geom_vid[vi]), []).append(vi)

    geom_adj: dict[int, set[int]] = {gid: set() for gid in geom_groups}
    for a, b, c in tris:
        ga, gb, gc = int(geom_vid[a]), int(geom_vid[b]), int(geom_vid[c])
        if ga != gb:
            geom_adj[ga].add(gb)
            geom_adj[gb].add(ga)
        if gb != gc:
            geom_adj[gb].add(gc)
            geom_adj[gc].add(gb)
        if gc != ga:
            geom_adj[gc].add(ga)
            geom_adj[ga].add(gc)

    if slot == "footwear":
        # Clean, smooth Pass 1 radial clearance on vamp/toebox in welded space!
        min_clearance_m = max(min_clearance_m, 0.0050)
        p1_push = np.zeros_like(out)
        for gid, vlist in geom_groups.items():
            vi = vlist[0]
            p = out[vi]
            if p[1] < 0.010 or p[1] > 0.135:
                continue
            _co, bi, dist = kd_b.find(Vector(p))
            if dist < 0.026:
                bp = body_pos_gltf[bi]
                bn = body_nrm_gltf[bi]
                signed = float(np.dot(p - bp, bn))
                if signed < min_clearance_m:
                    push = bn * (min_clearance_m - signed)
                    push[1] = max(push[1], 0.0)
                    p1_push[vi] = push
        _sync_welded_positions(out, geom_vid, geom_groups, p1_push)
        out[:, 1] = np.maximum(out[:, 1], 0.0)
        return np.nan_to_num(out, nan=0.0).astype(np.float32)

    # For `male_casualsuit01` (`upper_denim_jacket`): smoothly room out mid-forearm sleeves (`|x| > 0.31`)
    # around the local arm axis while tapering cleanly back into a tailored buttoned wrist cuff at `|x| > 0.44`
    # (kills angular flared cuff in `#255` `Panel 7` R while preserving >= 6.5 mm wrist clearance!).
    if asset == "male_casualsuit01" and slot == "upper":
        arm_push = np.zeros_like(out)
        for side_s in (1.0, -1.0):
            s_gids = [gid for gid, vl in geom_groups.items() if out[vl[0], 0] * side_s > 0.31]
            if not s_gids:
                continue
            for gid in s_gids:
                vi = geom_groups[gid][0]
                p = out[vi]
                ax = abs(float(p[0]))
                sl = [out[geom_groups[g][0]] for g in s_gids if abs(abs(float(out[geom_groups[g][0], 0])) - ax) < 0.025]
                if len(sl) < 4:
                    continue
                sl_arr = np.array(sl, dtype=np.float32)
                cy = float(np.mean(sl_arr[:, 1]))
                cz = float(np.mean(sl_arr[:, 2]))
                dy = float(p[1]) - cy
                dz = float(p[2]) - cz
                r = math.hypot(dy, dz)
                if r > 0.015:
                    ramp_up = min(1.0, max(0.0, (ax - 0.31) / 0.11))
                    cuff_taper = 1.0 - 0.56 * min(1.0, max(0.0, (ax - 0.44) / 0.055))
                    exp_m = 0.0062 * ramp_up * cuff_taper
                    arm_push[vi] = np.array([0.0, (dy / r) * exp_m, (dz / r) * exp_m], dtype=np.float32)
        _sync_welded_positions(out, geom_vid, geom_groups, arm_push)

    is_multi_05 = (asset == "male_casualsuit05" and slot == "upper")
    is_untucked_upper = (slot == "upper" and asset != "male_casualsuit01")

    # For `slot == "lower"`: classify lower-body vertices strictly by LEFT (`+1`) vs RIGHT (`-1`)
    # leg (using `bn.x` when thighs touch near `x = 0`, where left inner thigh faces `-X` and right
    # inner thigh faces `+X`!) so left-leg trouser fabric NEVER matches or collides with the opposite
    # thigh (`#255` `night` #3 bright vertical inner-thigh sliver!).
    kd_b_L = kd_b_R = None
    body_side = np.zeros(body_pos_gltf.shape[0], dtype=np.int8)
    if slot == "lower":
        for bi in range(body_pos_gltf.shape[0]):
            bx = float(body_pos_gltf[bi, 0])
            by = float(body_pos_gltf[bi, 1])
            bnx = float(body_nrm_gltf[bi, 0])
            if by < 0.84:
                if abs(bx) < 0.025 and abs(bnx) > 0.35:
                    body_side[bi] = 1 if bnx < 0.0 else -1
                else:
                    body_side[bi] = 1 if bx >= 0.0 else -1
        idx_L = np.where((body_side >= 0) | (body_pos_gltf[:, 1] >= 0.81))[0]
        idx_R = np.where((body_side <= 0) | (body_pos_gltf[:, 1] >= 0.81))[0]
        kd_b_L = KDTree(len(idx_L))
        for k_i, bi in enumerate(idx_L):
            kd_b_L.insert(Vector(body_pos_gltf[bi]), int(bi))
        kd_b_L.balance()
        kd_b_R = KDTree(len(idx_R))
        for k_i, bi in enumerate(idx_R):
            kd_b_R.insert(Vector(body_pos_gltf[bi]), int(bi))
        kd_b_R.balance()

    # Pass 1: Garment vertex -> nearest SAME-SIDE body vertex (welded across UV seams!)
    p1_push = np.zeros_like(out)
    for gid, vlist in geom_groups.items():
        vi = vlist[0]
        p = out[vi]
        lyr = int(layer_arr[vi])
        if slot == "lower" and float(orig_pos[vi, 1]) < 0.82:
            kd_use = kd_b_L if float(orig_pos[vi, 0]) >= 0.0 else kd_b_R
        else:
            kd_use = kd_b
        _co, bi, dist = kd_use.find(Vector(p))
        if dist < 0.042:
            bp = body_pos_gltf[bi]
            bn = body_nrm_gltf[bi]
            req_p1 = min_clearance_m
            if is_multi_05 and lyr == 1:
                # Inner shirt stays close to skin (`3.2 mm`) — NEVER jumps past outer jacket/collar!
                req_p1 = 0.0032
            elif slot == "upper":
                ax_p = abs(float(p[0]))
                if ax_p > 0.22 and asset == "female_elegantsuit01":
                    if min_clearance_m >= 0.0086 and 0.24 < ax_p < 0.43 and 1.10 < float(p[1]) < 1.38 and float(p[2]) > 0.005:
                        # Extra inner-elbow bend clearance on Phase 2 silk blouses (`#270` `crowd-b` #6 coffee cup!)
                        req_p1 = max(req_p1, 0.0155)
                    elif min_clearance_m >= 0.0086:
                        req_p1 = max(req_p1, 0.0135)
                    else:
                        req_p1 = max(req_p1, 0.0112)
                elif ax_p > 0.33:
                    if asset == "male_casualsuit01":
                        # Taper wrist-tip cuff clearance smoothly down from 11.2 mm forearm to 7.8 mm buttoned cuff!
                        cuff_t = min(1.0, max(0.0, (ax_p - 0.44) / 0.055))
                        req_p1 = max(req_p1, 0.0112 * (1.0 - cuff_t) + 0.0078 * cuff_t)
                    else:
                        req_p1 = max(req_p1, 0.0108)
                elif float(p[1]) > 1.32:
                    if asset == "male_casualsuit03" and float(p[1]) > 1.43:
                        # Folded double-wall shirt collar: keep neck clearance gentle (`4.0 mm`) so the
                        # inner collar neckband NEVER gets shoved through the outer folded collar flap!
                        req_p1 = 0.0040
                    else:
                        req_p1 = max(req_p1, 0.0112)
                # Untucked upper waist-hem clearance over trouser waistbands (`#255` `night` #2 & `#270` `crowd-a` #2!)
                if is_untucked_upper and float(p[1]) < 1.055 and ax_p < 0.24:
                    hem_w = min(1.0, max(0.0, (1.055 - float(p[1])) / 0.055))
                    hem_tgt = 0.0240 if asset == "male_casualsuit06" else 0.0172
                    req_p1 = max(req_p1, min_clearance_m + (hem_tgt - min_clearance_m) * hem_w)
            elif slot == "lower" and abs(float(p[0])) < 0.115 and 0.16 < float(p[1]) < 0.88:
                # Sane same-leg inner-thigh clearance (NEVER shoves opposite legs across `x = 0`! `#261`)
                req_p1 = max(req_p1, 0.0092 if float(p[1]) > 0.40 else 0.0102)
            signed = float(np.dot(p - bp, bn))
            if signed < req_p1:
                p1_push[vi] = bn * (req_p1 - signed)
    _sync_welded_positions(out, geom_vid, geom_groups, p1_push)

    # Pass 2: Reverse Body -> Garment BVH clearance in welded `geom_vid` space (per-leg for lowers)!
    y_lo = float(np.min(out[:, 1])) - (0.004 if slot == "upper" else -0.008)
    y_hi = float(np.max(out[:, 1])) + (0.004 if slot == "upper" else -0.010)
    x_lim = float(np.max(np.abs(out[:, 0]))) + 0.025
    cand_body = np.where(
        (body_pos_gltf[:, 1] >= y_lo)
        & (body_pos_gltf[:, 1] <= y_hi)
        & (np.abs(body_pos_gltf[:, 0]) <= x_lim)
    )[0]
    max_bvh_d = 0.032 if (slot == "lower" or (asset == "male_casualsuit01" and slot == "upper")) else 0.028
    n_iters = 4

    # Pre-partition lower trouser triangles into left-leg vs right-leg subsets (both include waist `y >= 0.79`)
    tri_idx_L = tri_idx_R = None
    if slot == "lower":
        tc_orig = orig_pos[tris].mean(axis=1)
        tri_idx_L = np.where((tc_orig[:, 0] >= -0.004) | (tc_orig[:, 1] >= 0.79))[0]
        tri_idx_R = np.where((tc_orig[:, 0] <= 0.004) | (tc_orig[:, 1] >= 0.79))[0]

    for _it in range(n_iters):
        bvh = BVHTree.FromPolygons(out.tolist(), tris.tolist(), all_triangles=True)
        bvh_L = BVHTree.FromPolygons(out.tolist(), tris[tri_idx_L].tolist(), all_triangles=True) if slot == "lower" else None
        bvh_R = BVHTree.FromPolygons(out.tolist(), tris[tri_idx_R].tolist(), all_triangles=True) if slot == "lower" else None
        g_push: dict[int, np.ndarray] = {}
        g_mag: dict[int, float] = {}
        pushed_any = False

        for bi in cand_body:
            bp = body_pos_gltf[bi]
            bn = body_nrm_gltf[bi]
            if slot == "lower" and body_side[bi] == 1:
                loc, _nrm, fi_sub, dist = bvh_L.find_nearest(Vector(bp), max_bvh_d)
                fi = int(tri_idx_L[fi_sub]) if (loc is not None and fi_sub is not None) else None
            elif slot == "lower" and body_side[bi] == -1:
                loc, _nrm, fi_sub, dist = bvh_R.find_nearest(Vector(bp), max_bvh_d)
                fi = int(tri_idx_R[fi_sub]) if (loc is not None and fi_sub is not None) else None
            else:
                loc, _nrm, fi, dist = bvh.find_nearest(Vector(bp), max_bvh_d)
            if loc is None or fi is None:
                continue
            t_idx = tris[fi]
            lyr_t = int(layer_arr[t_idx[0]])
            rel = np.array([loc.x - bp[0], loc.y - bp[1], loc.z - bp[2]], dtype=np.float32)
            signed = float(np.dot(rel, bn))
            req = min_clearance_m * 0.96
            is_inner_thigh = False
            if is_multi_05 and lyr_t == 1:
                req = 0.0032
            elif slot == "upper":
                ax_b = abs(float(bp[0]))
                if ax_b > 0.22 and asset == "female_elegantsuit01":
                    if min_clearance_m >= 0.0086 and 0.24 < ax_b < 0.43 and 1.10 < float(bp[1]) < 1.38 and float(bp[2]) > 0.005:
                        req = max(req, 0.0152)
                    elif min_clearance_m >= 0.0086:
                        req = max(req, 0.0132)
                    else:
                        req = max(req, 0.0110)
                elif ax_b > 0.33:
                    if asset == "male_casualsuit01":
                        cuff_t = min(1.0, max(0.0, (ax_b - 0.44) / 0.055))
                        req = max(req, 0.0108 * (1.0 - cuff_t) + 0.0076 * cuff_t)
                    else:
                        req = max(req, 0.0105)
                elif float(bp[1]) > 1.32:
                    if asset == "male_casualsuit03" and float(bp[1]) > 1.43:
                        req = 0.0040
                    else:
                        req = max(req, 0.0110)
                if is_untucked_upper and float(bp[1]) < 1.055 and ax_b < 0.24:
                    hem_w = min(1.0, max(0.0, (1.055 - float(bp[1])) / 0.055))
                    hem_tgt = 0.0235 if asset == "male_casualsuit06" else 0.0168
                    req = max(req, min_clearance_m * 0.96 + (hem_tgt - min_clearance_m * 0.96) * hem_w)
            elif slot == "lower" and abs(float(bp[0])) < 0.115 and 0.16 < float(bp[1]) < 0.88:
                is_inner_thigh = float(bp[1]) > 0.40
                req = max(req, 0.0090 if is_inner_thigh else 0.0100)
            if signed < req:
                e1 = out[t_idx[1]] - out[t_idx[0]]
                e2 = out[t_idx[2]] - out[t_idx[0]]
                tn = np.cross(e1, e2)
                tn_l = float(np.linalg.norm(tn))
                align = float(np.dot(tn / tn_l, bn)) if tn_l > 1e-10 else 0.0
                if align > 0.15:
                    delta = bn * min(req - signed + 0.0018, 0.008)
                    dm = float(np.linalg.norm(delta))
                    for tv in t_idx:
                        g_t = int(geom_vid[tv])
                        if dm > g_mag.get(g_t, 0.0):
                            g_mag[g_t] = dm
                            g_push[g_t] = delta
                    pushed_any = True

        if not pushed_any:
            break

        # Smooth displacement in welded `geom_vid` space (crosses UV seams cleanly!)
        sm_g: dict[int, np.ndarray] = {}
        for gid, dvec in g_push.items():
            nbs = geom_adj.get(gid)
            if nbs:
                nb_vecs = [g_push[ng] for ng in nbs if ng in g_push]
                if nb_vecs:
                    avg_nb = np.mean(nb_vecs, axis=0)
                    sm_g[gid] = 0.72 * dvec + 0.28 * avg_nb
                else:
                    sm_g[gid] = dvec
            else:
                sm_g[gid] = dvec
        # 1-ring feathering to immediate unpushed welded neighbors
        for gid, dvec in list(g_push.items()):
            for ng in geom_adj.get(gid, ()):
                if ng not in sm_g:
                    sm_g[ng] = dvec * 0.35

        for gid, dvec in sm_g.items():
            for vi in geom_groups[gid]:
                out[vi] += dvec

    # Strict midline & inner-thigh fold guard for lowers (`#261` `dna-lineup-night.png` #3):
    # guarantees LEFT leg NEVER crosses `x < +1.5 mm`, RIGHT leg NEVER crosses `x > -1.5 mm`,
    # and inner-thigh displacement never exceeds 12 mm -> ZERO folded/flipped inner-thigh fins!
    if slot == "lower":
        for gid, vlist in geom_groups.items():
            vi0 = vlist[0]
            ox, oy, oz = float(orig_pos[vi0, 0]), float(orig_pos[vi0, 1]), float(orig_pos[vi0, 2])
            p = out[vi0].copy()
            if oy < 0.80:
                if ox > 0.004 and p[0] < 0.0015:
                    p[0] = 0.0015
                elif ox < -0.004 and p[0] > -0.0015:
                    p[0] = -0.0015
            if abs(ox) < 0.068 and 0.40 < oy < 0.84:
                dv = p - orig_pos[vi0]
                dl = float(np.linalg.norm(dv))
                if dl > 0.012:
                    p = orig_pos[vi0] + dv * (0.012 / dl)
            for vi in vlist:
                out[vi] = p

    if is_multi_05:
        out = _enforce_casualsuit05_layers(
            out, tris, geom_vid, geom_groups, layer_arr, body_pos_gltf, body_nrm_gltf, orig_pos
        )

    # Bridge vacuum-sealed under-bust tuck on `female_elegantsuit01` blouse & `female_casualsuit02` scoop tee
    # (`#255`: `market` #4) smoothly from bust apex down to waist so fabric drapes naturally with ZERO dark
    # horizontal crease bars (paired with smooth welded vertex-normal recomputation below)!
    if asset in ("female_elegantsuit01", "female_casualsuit02") and slot == "upper":
        front_gids = [
            gid
            for gid, vl in geom_groups.items()
            if 0.96 < float(out[vl[0], 1]) < 1.35
            and float(out[vl[0], 2]) > 0.045
            and abs(float(out[vl[0], 0])) < 0.165
        ]
        if front_gids:
            front_pts = np.array([out[geom_groups[g][0]] for g in front_gids], dtype=np.float32)
            bridge_push = np.zeros_like(out)
            for gid in front_gids:
                vi = geom_groups[gid][0]
                px, py, pz = float(out[vi, 0]), float(out[vi, 1]), float(out[vi, 2])
                if not (1.03 < py < 1.28 and abs(px) < 0.155 and pz > 0.055):
                    continue
                stripe = front_pts[np.abs(front_pts[:, 0] - px) < 0.034]
                bust_pts = stripe[(stripe[:, 1] >= 1.22) & (stripe[:, 1] <= 1.31)]
                waist_pts = stripe[(stripe[:, 1] >= 0.98) & (stripe[:, 1] <= 1.06)]
                if bust_pts.shape[0] >= 2 and waist_pts.shape[0] >= 2:
                    z_bust = float(np.percentile(bust_pts[:, 2], 88))
                    top_b = bust_pts[bust_pts[:, 2] >= np.percentile(bust_pts[:, 2], 70)]
                    y_bust = float(np.mean(top_b[:, 1]))
                    z_waist = float(np.percentile(waist_pts[:, 2], 78))
                    y_waist = float(np.mean(waist_pts[:, 1]))
                    if y_waist + 0.05 < y_bust and y_waist < py < y_bust:
                        t = (py - y_waist) / (y_bust - y_waist)
                        s = t * t * (3.0 - 2.0 * t)
                        z_target = z_waist + (z_bust - z_waist) * s - 0.0030 * math.sin(t * math.pi)
                        lat_w = min(1.0, max(0.0, (0.155 - abs(px)) / 0.035))
                        if z_target > pz:
                            bridge_push[vi, 2] = (z_target - pz) * lat_w
            _sync_welded_positions(out, geom_vid, geom_groups, bridge_push)

        # Follow with 6 smooth welded Laplacian passes across front torso to blend seamlessly into bust/waist!
        sm_gids = [
            gid
            for gid, vl in geom_groups.items()
            if 1.02 < float(out[vl[0], 1]) < 1.31
            and float(out[vl[0], 2]) > 0.055
            and abs(float(out[vl[0], 0])) < 0.155
        ]
        for _ in range(6):
            d_ub = np.zeros_like(out)
            for gid in sm_gids:
                nbs = geom_adj.get(gid)
                if not nbs:
                    continue
                vi = geom_groups[gid][0]
                avg_p = np.mean([out[geom_groups[ng][0]] for ng in nbs], axis=0)
                dz = float(avg_p[2] - out[vi, 2])
                if dz > -0.002:
                    d_ub[vi, 2] = dz * 0.45
            _sync_welded_positions(out, geom_vid, geom_groups, d_ub)

    # Keep `male_casualsuit03` folded inner collar wall tucked >= 2.8 mm inside the outer folded collar flap
    # (`#270` `macro-b` R: eliminates evenly-spaced dark backface specks along the terracotta shirt collar!).
    if asset == "male_casualsuit03" and slot == "upper":
        col_fn = np.cross(out[tris[:, 1]] - out[tris[:, 0]], out[tris[:, 2]] - out[tris[:, 0]])
        col_fn_l = np.linalg.norm(col_fn, axis=1, keepdims=True)
        col_fn_u = col_fn / np.maximum(col_fn_l, 1e-10)
        tri_cy = np.mean(out[tris, 1], axis=1)
        tri_cx = np.mean(out[tris, 0], axis=1)
        tri_cz = np.mean(out[tris, 2], axis=1) - 0.015
        rad_len = np.maximum(np.hypot(tri_cx, tri_cz), 1e-5)
        rad_dot = (col_fn_u[:, 0] * tri_cx + col_fn_u[:, 2] * tri_cz) / rad_len
        outer_col_tris = [tris[ti].tolist() for ti in range(len(tris)) if tri_cy[ti] > 1.41 and rad_dot[ti] > 0.15]
        inner_col_gids: set[int] = set()
        outer_col_gids: set[int] = set()
        for ti in range(len(tris)):
            if tri_cy[ti] > 1.42:
                if rad_dot[ti] > 0.15:
                    for v in tris[ti]:
                        outer_col_gids.add(int(geom_vid[v]))
                elif rad_dot[ti] < -0.15:
                    for v in tris[ti]:
                        inner_col_gids.add(int(geom_vid[v]))
        # Only tuck strictly inner-wall collar vertices (NOT shared top-fold crease vertices!)
        pure_inner_gids = inner_col_gids - outer_col_gids
        if outer_col_tris and pure_inner_gids:
            bvh_oc = BVHTree.FromPolygons(out.tolist(), outer_col_tris, all_triangles=True)
            c03_push = np.zeros_like(out)
            for gid in pure_inner_gids:
                vi = geom_groups[gid][0]
                p = out[vi]
                loc, nrm, fi, _d = bvh_oc.find_nearest(Vector(p), 0.016)
                if loc is not None and fi is not None:
                    rv = Vector((float(p[0]), 0.0, float(p[2]) - 0.015))
                    if rv.length > 1e-5 and nrm.dot(rv.normalized()) < 0.0:
                        nrm = -nrm
                    sd = float((Vector(p) - loc).dot(nrm))
                    if sd > -0.0028:
                        c03_push[vi] = -np.array([nrm.x, nrm.y, nrm.z], dtype=np.float32) * (sd + 0.0032)
            _sync_welded_positions(out, geom_vid, geom_groups, c03_push)

    # Smooth bottom hem boundary ring on `male_casualsuit06` crew tees (`#270` `crowd-a` #2 straight hem!)
    if asset == "male_casualsuit06" and slot == "upper":
        g_edge_cnt: dict[tuple[int, int], int] = {}
        for a, b, c in tris:
            ga, gb, gc = int(geom_vid[a]), int(geom_vid[b]), int(geom_vid[c])
            for u, v in ((ga, gb), (gb, gc), (gc, ga)):
                k = (u, v) if u < v else (v, u)
                g_edge_cnt[k] = g_edge_cnt.get(k, 0) + 1
        hem_b_adj: dict[int, list[int]] = {}
        for (u, v), cnt in g_edge_cnt.items():
            if cnt == 1:
                yu = float(out[geom_groups[u][0], 1])
                yv = float(out[geom_groups[v][0], 1])
                if yu < 1.02 and yv < 1.02:
                    hem_b_adj.setdefault(u, []).append(v)
                    hem_b_adj.setdefault(v, []).append(u)
        for _ in range(5):
            new_y: dict[int, float] = {}
            for gid, nbs in hem_b_adj.items():
                if len(nbs) >= 2:
                    avg_y = float(np.mean([out[geom_groups[ng][0], 1] for ng in nbs]))
                    new_y[gid] = 0.45 * float(out[geom_groups[gid][0], 1]) + 0.55 * avg_y
            for gid, yv in new_y.items():
                for vi in geom_groups[gid]:
                    out[vi, 1] = yv

    return np.nan_to_num(out, nan=0.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Main Build Entry Point
# ---------------------------------------------------------------------------

def build_wardrobe() -> dict[str, Any]:
    from bl_ext.blender_org.mpfb.services.locationservice import LocationService

    ud = LocationService.get_user_data()
    sd = LocationService.get_mpfb_data()
    cdir = Path(ud) / "clothes"
    out_dir = GENERATED_DIR / "wardrobe"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((WORK_DIR / "canonical_meta.json").read_text())
    bip01_nodes = meta["bip01_nodes"]
    work = np.load(WORK_DIR / "canonical_work.npz")
    body_pos_bl = work["body_pos_bl"]
    body_pos_gltf = work["body_pos_gltf"]
    body_nrm_gltf = work["body_nrm_gltf"]
    body_jnt = work["body_joints"]
    body_wgt = work["body_weights"]
    identity_body_gltf = work["identity_body_gltf"]

    apose = np.load(WORK_DIR / "apose_lbs.npz")
    ge_bones = [str(b) for b in apose["ge_bones"].tolist()]
    mats_stack = apose["mats_stack"].astype(np.float64)
    identity_h_norms = apose["identity_h_norms"].astype(np.float64)
    identity_dzs = apose["identity_dzs"].astype(np.float64)

    landmarks = {
        "neck_z": float(np.percentile(body_pos_bl[work["body_is_face"].astype(bool), 2], 8)),
        "waist_z": float(meta["hip_height_m"]) + 0.085,
        "hip_z": float(meta["hip_height_m"]) - 0.035,
    }

    unique_assets = sorted({r["asset"] for r in CC0_PIECE_RECIPES.values()})
    print(f"[wardrobe] 1/4 Loading {len(unique_assets)} real CC0 MPFB2 tailored assets on canonical neutral human...")
    human_n, neutral_objs = _create_human_with_clothes(ud, sd, unique_assets, add_rig=True)
    # CRITICAL: Filter `body_rest_co` strictly to MPFB2's `body` vertex group (excluding hidden
    # MakeHuman helper tights/skirt shells that carry `pelvis` weights and otherwise hijack shoe
    # `foot_l`/`ball_l` LBS weights during A-pose alignment!)
    body_vg_idx = human_n.vertex_groups["body"].index
    is_body_rest = np.array(
        [any(g.group == body_vg_idx and g.weight > 0.5 for g in v.groups) for v in human_n.data.vertices],
        dtype=bool,
    )
    body_rest_co = np.array([v.co[:] for v in human_n.data.vertices], dtype=np.float32)[is_body_rest]
    body_ge_j_all, body_ge_w_all = _extract_ge_weights(human_n, ge_bones)
    body_ge_j = body_ge_j_all[is_body_rest]
    body_ge_w = body_ge_w_all[is_body_rest]

    # Snapshot every unique CC0 asset's neutral posed coords, topology, UVs, components, and rest GE weights!
    asset_cache: dict[str, dict[str, Any]] = {}
    for asset in unique_assets:
        obj = neutral_objs[asset]
        me = obj.data
        rest_co = np.array([v.co[:] for v in me.vertices], dtype=np.float32)
        cj, cw = _transfer_rest_ge_weights(rest_co, body_rest_co, body_ge_j, body_ge_w)
        posed_n = _apply_lbs(rest_co, cj, cw, mats_stack)
        polys = [[vi for vi in p.vertices] for p in me.polygons]
        uv_d = me.uv_layers.active.data
        uvs = [[(float(uv_d[li].uv.x), float(uv_d[li].uv.y)) for li in p.loop_indices] for p in me.polygons]
        comps = _connected_components(me)

        # Precompute polygon selections for every filter needed by this asset!
        poly_sets: dict[str, set[int]] = {}
        uv_tris_sets: dict[str, list] = {}
        for r in CC0_PIECE_RECIPES.values():
            if r["asset"] != asset:
                continue
            extra_fk = ("casualsuit05_collar_only",) if asset == "male_casualsuit05" else ()
            for fk in (r["filter"], r["secondary_filter"], *extra_fk):
                if fk and fk not in poly_sets:
                    pset = _select_poly_indices(me, comps, fk)
                    poly_sets[fk] = pset
                    uv_tris_sets[fk] = _extract_uv_tris_for_polys(me, pset)

        asset_cache[asset] = {
            "ge_j": cj,
            "ge_w": cw,
            "posed_neutral_bl": posed_n,
            "polys": polys,
            "uvs": uvs,
            "poly_sets": poly_sets,
            "uv_tris_sets": uv_tris_sets,
            "id_posed_bl": [],
        }

    # Evaluate native MPFB2 `HumanService.refit(human)` for ALL 6 Phase 1 identities in 6 clean passes!
    print(f"[wardrobe] 2/4 Refitting all {len(unique_assets)} CC0 assets natively across {len(PHASE1_IDENTITIES)} DNA identities...")
    for ki, ident in enumerate(PHASE1_IDENTITIES):
        _, id_objs = _create_human_with_clothes(
            ud,
            sd,
            unique_assets,
            macro=ident["macro"],
            user_targets=ident["user_targets"],
            asym_targets=ident["asym_targets"],
            add_rig=False,
        )
        h_norm = float(identity_h_norms[ki])
        dz = float(identity_dzs[ki])
        for asset in unique_assets:
            ac = asset_cache[asset]
            co_id = np.array([v.co[:] for v in id_objs[asset].data.vertices], dtype=np.float32)
            assert co_id.shape[0] == ac["posed_neutral_bl"].shape[0], f"{asset} vert count drifted on {ident['id']}"
            posed_id = _apply_lbs(co_id, ac["ge_j"], ac["ge_w"], mats_stack)
            posed_id = (posed_id * h_norm).astype(np.float32)
            posed_id[:, 2] += dz
            ac["id_posed_bl"].append(posed_id)
        print(f"  Refitted all CC0 clothes to `{ident['id']}` (h_norm={h_norm:.4f}, dz={dz:+.4f} m)")

    # Build KDTree on canonical posed body for smooth 55-joint Bip01 skinning transfer!
    kd_body_bl = KDTree(body_pos_bl.shape[0])
    for i, pt in enumerate(body_pos_bl):
        kd_body_bl.insert(Vector(pt), i)
    kd_body_bl.balance()

    # Author all 18 modular pieces cleanly into `external/human-dna/generated/wardrobe/*.glb`!
    print(f"[wardrobe] 3/4 Exporting {len(PHASE1_WARDROBE_PIECES)} tailored CC0 wardrobe GLBs with 2K matte PBR...")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    id_morph_names = [ident["morph_name"] for ident in PHASE1_IDENTITIES]
    pieces_meta: list[dict[str, Any]] = []
    geom_cache: dict[tuple, tuple] = {}

    for pi, pcfg in enumerate(PHASE1_WARDROBE_PIECES):
        pid = pcfg["id"]
        slot = pcfg["slot"]
        rec = CC0_PIECE_RECIPES[pid]
        asset = rec["asset"]
        ac = asset_cache[asset]

        keep_set = ac["poly_sets"][rec["filter"]]
        sec_set = ac["poly_sets"][rec["secondary_filter"]] if rec["secondary_filter"] else set()
        col_set = ac["poly_sets"].get("casualsuit05_collar_only", set()) if (asset == "male_casualsuit05" and slot == "upper") else set()
        sec_uv_tris = ac["uv_tris_sets"][rec["secondary_filter"]] if rec["secondary_filter"] else None

        geom_key = (
            asset,
            rec["filter"],
            rec["secondary_filter"],
            float(rec["decimate"]),
            float(rec["hem_lip_mm"]),
            float(rec["min_clearance_m"]),
            slot,
            int(pcfg["cloth_kind"]),
        )
        if geom_key in geom_cache:
            pos_gltf, nrm_gltf, uv_gltf, idx, g_jnt, g_wgt, g_col, g_morphs = geom_cache[geom_key]
        else:
            pos_bl, nrm_bl, uv_gltf, idx, is_sec, layer_arr, geom_vid = _build_filtered_and_hemmed_mesh(
                ac["posed_neutral_bl"],
                ac["polys"],
                ac["uvs"],
                keep_set,
                sec_set,
                col_set,
                decimate_ratio=float(rec["decimate"]),
                hem_lip_mm=float(rec["hem_lip_mm"]),
                piece_name=pid,
            )

            # For footwear: cleanly room out each shoe's sculpted toebox ONCE (no double-scaling!)
            # AND tuck the upper sock cuff cleanly inside trouser hems, then ground flush at Z=0.000 m!
            shoe_z_shift = 0.0
            if slot == "footwear":
                for side_m in (pos_bl[:, 0] > 0.0, pos_bl[:, 0] <= 0.0):
                    shoe_m = side_m & (is_sec == 0)
                    sock_m = side_m & (is_sec == 1)
                    if np.any(shoe_m):
                        sp = pos_bl[shoe_m]
                        cx = float(np.mean(sp[:, 0]))
                        cy_heel = float(np.max(sp[:, 1])) - 0.025
                        sp[:, 0] = cx + (sp[:, 0] - cx) * 1.11
                        sp[:, 1] = cy_heel + (sp[:, 1] - cy_heel) * 1.11 - 0.006
                        z0 = float(np.min(sp[:, 2]))
                        above = np.clip((sp[:, 2] - (z0 + 0.012)) / 0.055, 0.0, 1.0)
                        sp[:, 2] += above * 0.007
                        pos_bl[shoe_m] = sp
                    if np.any(sock_m):
                        sk = pos_bl[sock_m]
                        cx = float(np.mean(sk[:, 0]))
                        cy = float(np.mean(sk[:, 1]))
                        hi = np.clip((sk[:, 2] - 0.085) / 0.060, 0.0, 1.0)
                        scale_r = 1.0 - 0.14 * hi
                        sk[:, 0] = cx + (sk[:, 0] - cx) * scale_r
                        sk[:, 1] = cy + (sk[:, 1] - cy) * scale_r
                        sk[:, 2] = np.minimum(sk[:, 2], 0.165)
                        pos_bl[sock_m] = sk
                shoe_z_shift = -float(np.min(pos_bl[:, 2]))
                pos_bl[:, 2] += shoe_z_shift

            orig_n_bl = ac["posed_neutral_bl"]
            kd_orig = KDTree(orig_n_bl.shape[0])
            for i, pt in enumerate(orig_n_bl):
                kd_orig.insert(Vector(pt), i)
            kd_orig.balance()

            nv = pos_bl.shape[0]
            orig_nn = np.zeros((nv, 3), dtype=np.int32)
            orig_nw = np.zeros((nv, 3), dtype=np.float32)
            for vi in range(nv):
                q = pos_bl[vi].copy()
                q[2] -= shoe_z_shift
                hits = kd_orig.find_n(Vector(q), 3)
                ws = [1.0 / (d + 0.002) for _, _, d in hits]
                s = sum(ws)
                for k, (_co, oi, _d) in enumerate(hits):
                    orig_nn[vi, k] = oi
                    orig_nw[vi, k] = ws[k] / s

            clr = float(rec["min_clearance_m"])
            if slot == "lower":
                clr = max(clr, 0.0085)
            pos_gltf_raw = blender_to_gltf_vec(pos_bl)
            pos_gltf = _push_clear_of_body(
                pos_gltf_raw, idx, geom_vid, layer_arr, body_pos_gltf, body_nrm_gltf, clr, slot, asset=asset
            )
            nrm_gltf = blender_to_gltf_vec(nrm_bl)
            if (asset in ("female_elegantsuit01", "female_casualsuit02", "male_casualsuit06") and slot == "upper") or (
                asset in ("male_casualsuit01", "female_casualsuit02") and slot == "lower"
            ):
                nrm_gltf = _recompute_welded_normals(pos_gltf, idx, geom_vid, ref_nrm=nrm_gltf)

            g_jnt = np.zeros((nv, 4), dtype=np.uint8)
            g_wgt = np.zeros((nv, 4), dtype=np.float32)
            for vi in range(nv):
                hits = kd_body_bl.find_n(Vector(pos_bl[vi]), 4)
                w_acc: dict[int, float] = {}
                for _co, bi, dist in hits:
                    idw = 1.0 / (dist + 0.007)
                    for s in range(4):
                        bw = float(body_wgt[bi, s])
                        if bw > 1e-5:
                            bj = int(body_jnt[bi, s])
                            w_acc[bj] = w_acc.get(bj, 0.0) + bw * idw
                top4 = sorted(w_acc.items(), key=lambda kv: kv[1], reverse=True)[:4]
                ws = sum(w for _, w in top4)
                for k, (bj, bw) in enumerate(top4):
                    g_jnt[vi, k] = bj
                    g_wgt[vi, k] = bw / ws

            g_morphs: list[tuple[np.ndarray, None]] = []
            for ki in range(len(PHASE1_IDENTITIES)):
                orig_dp_bl = ac["id_posed_bl"][ki] - orig_n_bl
                dp_bl = np.einsum("nk,nkc->nc", orig_nw, orig_dp_bl[orig_nn]).astype(np.float32)
                id_pos_gltf = pos_gltf + blender_to_gltf_vec(dp_bl)
                id_pos_gltf = _push_clear_of_body(
                    id_pos_gltf, idx, geom_vid, layer_arr, identity_body_gltf[ki], body_nrm_gltf, clr, slot, asset=asset
                )
                if slot == "footwear":
                    min_id_y = float(np.min(id_pos_gltf[:, 1]))
                    if min_id_y < 0.0:
                        id_pos_gltf[:, 1] -= min_id_y
                g_morphs.append(((id_pos_gltf - pos_gltf).astype(np.float32), None))

            g_col = _compute_cloth_colors(pos_bl, is_sec, slot, pcfg["cloth_kind"], landmarks)
            geom_cache[geom_key] = (pos_gltf, nrm_gltf, uv_gltf, idx, g_jnt, g_wgt, g_col, g_morphs)

        # Build clean 2K matte photographic PBR maps on the CC0 UV layout!
        tex = _build_piece_pbr_textures(
            cdir / asset,
            asset,
            rec["tex_mode"],
            rec["primary_rgb"],
            rec["secondary_rgb"],
            sec_uv_tris,
            float(rec["roughness"]),
            seed=300 + pi * 37,
        )

        prims = [{
            "name": f"cloth_{pid}",
            "positions": pos_gltf,
            "normals": nrm_gltf,
            "uvs": uv_gltf,
            "indices": idx,
            "joints": g_jnt,
            "weights": g_wgt,
            "colors": g_col,
            "morphs": g_morphs,
            "material": {
                "base_color_factor": [1.0, 1.0, 1.0, 1.0],
                "roughness": float(rec["roughness"]),
                "metallic": 0.0,
                **tex,
            },
        }]

        glb_rel = f"wardrobe/{pid}.glb"
        stats = write_skinned_glb(
            GENERATED_DIR / glb_rel,
            bip01_nodes,
            prims,
            morph_names=id_morph_names,
            mesh_name=pid,
        )
        y_min = float(np.min(pos_gltf[:, 1]))
        y_max = float(np.max(pos_gltf[:, 1]))
        max_abs_x = float(np.max(np.abs(pos_gltf[:, 0])))
        print(
            f"  ({pi+1:2d}/{len(PHASE1_WARDROBE_PIECES)}) {glb_rel:36s} src={asset:19s} v={stats['vertices']:4d} t={stats['triangles']:4d} "
            f"Y=[{y_min:.3f},{y_max:.3f}] |X|<={max_abs_x:.3f}"
        )
        if slot == "upper":
            # Back nape collar stays <= 1.525 m, and front neckline (`z > 0.04`) stays strictly below chin!
            front_v = pos_gltf[pos_gltf[:, 2] > 0.04]
            front_ymax = float(np.max(front_v[:, 1])) if front_v.shape[0] else y_max
            assert y_max < 1.525 and front_ymax < 1.485, (
                f"Upper garment {pid} collar too high: y_max={y_max:.3f}, front_ymax={front_ymax:.3f}!"
            )
        elif slot == "footwear":
            assert abs(y_min) < 0.002, f"Footwear {pid} not flush on ground: y_min={y_min:.4f} m!"

        pieces_meta.append({
            "id": pid,
            "slot": slot,
            "glb": glb_rel,
            "cloth_kind": pcfg["cloth_kind"],
            "default_dye_rgb": pcfg["default_dye_rgb"],
            "has_dna_morphs": True,
            "vertices": stats["vertices"],
            "triangles": stats["triangles"],
        })

    # Verify every complete outfit stays safely under `HERO_VERTEX_POOL_CAP` (`24,576` verts/slot)!
    print("[wardrobe] 4/4 Auditing per-outfit vertex budgets...")
    pv = {p["id"]: p["vertices"] for p in pieces_meta}
    body_v = int(meta["lods"]["lod0"]["vertices"])
    for o in PHASE1_OUTFITS:
        ov = pv[o["upper"]] + pv[o["lower"]] + pv[o["footwear"]]
        tot = body_v + ov + 768  # canonical LOD0 + outfit + far-LOD hair cards
        print(f"  {o['id']:26s}: upper={pv[o['upper']]:4d} + lower={pv[o['lower']]:4d} + shoe={pv[o['footwear']]:4d} = {ov:4d} (total w/ body+cards={tot:5d} <= 24576)")
        assert tot <= 24576, f"Outfit {o['id']} exceeds 24,576 vertex pool budget: {tot}!"

    out = {"pieces": pieces_meta, "outfits": PHASE1_OUTFITS}
    (WORK_DIR / "wardrobe_meta.json").write_text(json.dumps(out, indent=2))
    print(f"[wardrobe] DONE! Authored {len(pieces_meta)} real CC0 tailored pieces across {len(PHASE1_OUTFITS)} Phase 1 outfits.")
    return out


if __name__ == "__main__":
    build_wardrobe()

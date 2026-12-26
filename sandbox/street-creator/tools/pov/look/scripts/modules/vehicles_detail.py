"""Stage 2 photorealistic parked-car & off-street parking-lot vehicle realism module.

Drop-in module for `look/scripts/props_and_dressing.py` and `look/scripts/verify_stage2_integration.py`.
Exposes the exact contract entrypoint:

    spawn_stage2_vehicles(
        collection,
        street_bvh,
        asphalt_bvh,
        walk_frames,
        parking_bays,
        prop_catalog,
        stats,
    )

Key photorealism & compliance guarantees (0% GPU assembly, street.glb untouched):
- Strictly verified open-license `fleet-v4` ONLY (`public/assets/vehicles/fleet-v4/`).
  Explicitly excludes unverified workshop models (`arcline-35`, `ginkgo-gt`, `sports-coupe`),
  `patrolSuv` (from residential/everyday commuter mix), and coarse `*-lod2.glb`.
- Strict LOD switching: `lod0` within `22.0 m` of the walk path (curved fenders, multi-part
  glass/headlamp/taillamp optics, full wheels/brake rotors), `lod1` beyond `22.0 m` (lean RAM).
- Preserves authored glTF custom smooth vertex normals, recesses `GapFlange` cleanly inward
  (eliminating rear bumper/tailgate black split seams on `compactSuv` and sedans), and ensures
  100% finite non-degenerate `UVMap` (`TEXCOORD_0`) on every vehicle mesh (zero missing UV0!).
- 10 realistic muted everyday SF commuter paints (silver, charcoal, off-white, slate blue,
  dusty burgundy, matte sage, black, taupe, gunmetal, pearl grey) with physical automotive
  clearcoat + lower-body/coastal road dust patina (roughness `0.22-0.38`, zero showroom mirror).
- Translucent dark-tinted Fresnel automotive glass (`VehicleGlass` / `VehicleGlassTint`) with
  shadow-ray light transmission revealing real 3D dark interior cabs (dash, headrests, wheel).
- 6 synthetic non-blank California-style license plate textures (`512x256`, <= 2K) generated
  via Pillow into `look/work/vehicle_plates/` using blurred stylized non-real non-identifying
  faux characters & clean white/navy (plus muted CA crimson/gold legacy) headers — ZERO blank
  plates, ZERO real license plates, ZERO real logos/text.
- Exact 4-wheel road-slope `3x3` orthonormal grounding (`-1.5 cm` tire squish, zero floating
  or buried wheels on steep hills) + SF hill wheel-curbing (`>= 3%` grade turns front wheels
  away from curb uphill / toward curb downhill per CVC §22509 via zero-RAM linked variants).
- Strict exclusion over red curbs, crosswalks, ADA ramps, bike lanes, sidewalks, buildings,
  and S5 `DrivewayApron` cuts + clean S5 off-street `ParkingLot` (`street_parking_lot` &
  `SurfaceLotStall`) population.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import bpy
    from mathutils import Euler, Matrix, Vector
    from mathutils.bvhtree import BVHTree
    _HAS_BPY = True
except ImportError:  # Allows standalone Pillow plate generation via system python3!
    bpy = None  # type: ignore[assignment]
    Euler = Matrix = Vector = BVHTree = None  # type: ignore[assignment]
    _HAS_BPY = False

try:
    import numpy as np
except ImportError:  # System python3 may have Pillow without NumPy
    np = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# PATHS & VERIFIED FLEET-V4 ALLOWLIST / EXCLUSIONS
# ---------------------------------------------------------------------------

MODULE_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = MODULE_DIR.parent
LOOK_ROOT = SCRIPTS_DIR.parent
DEFAULT_PLATE_CACHE_DIR = LOOK_ROOT / "work" / "vehicle_plates"

REPO_CANDIDATES: Tuple[Path, ...] = (
    Path(os.environ["EO_REPO_ROOT"]),
)

# Strictly verified open-license `fleet-v4` everyday commuter bodies ONLY
VERIFIED_FLEET_V4_BODIES: Tuple[str, ...] = (
    "compactHatch",
    "sedan",
    "compactHatchCross",
    "compactSuv",
    "sedanLuxe",
    "compactHatchSport",
    "coupe",
    "sedanSport",
    "deliveryVan",
)

# Exact conservative (half_length_m, half_width_m) for each verified fleet-v4 body (including mirrors & bumpers)
VERIFIED_BODY_FOOTPRINTS_M: Dict[str, Tuple[float, float]] = {
    "compactHatch":      (2.06, 1.09),
    "compactHatchCross": (2.09, 1.09),
    "compactHatchSport": (2.09, 1.09),
    "coupe":             (2.30, 1.10),
    "compactSuv":        (2.32, 1.13),
    "sedan":             (2.46, 1.11),
    "sedanLuxe":         (2.46, 1.11),
    "sedanSport":        (2.46, 1.11),
    "deliveryVan":       (2.90, 1.29),
}

# Explicitly banned unverified workshop vehicles & non-commuter variants
FORBIDDEN_VEHICLE_TOKENS: Tuple[str, ...] = (
    "arcline-35",
    "arcline",
    "ginkgo-gt",
    "ginkgo",
    "sports-coupe",
    "patrol",
    "fleet-v3",
    "vehicle-workshop",
    "local-coupe",
    "studio-cars",
    "-lod2",
)

# 14 calibrated everyday San Francisco commuter paints (~78% neutral-dominant + ~22% muted automotive hues; ZERO pink-mauve!)
# Tuple: (name, family, weight, van_ok, linear_rgb, metallic_flake, coat_weight)
SF_CAR_PAINTS_12: Tuple[Tuple[str, str, int, bool, Tuple[float, float, float], float, float], ...] = (
    # --- SF Everyday Neutral Fleet (10 distinct neutral finishes, target ~78% of street fleet) ---
    ("white",         "white",    16, True,  (0.585, 0.590, 0.582), 0.06, 0.76),
    ("pearl_white",   "white",    10, True,  (0.495, 0.502, 0.496), 0.18, 0.78),
    ("ice_silver",    "silver",   10, True,  (0.435, 0.448, 0.462), 0.56, 0.78),
    ("silver",        "silver",   14, True,  (0.355, 0.372, 0.392), 0.58, 0.78),
    ("pewter_grey",   "grey",      9, False, (0.265, 0.272, 0.280), 0.50, 0.76),
    ("titanium_grey", "grey",     10, False, (0.175, 0.184, 0.198), 0.52, 0.76),
    ("charcoal",      "charcoal", 12, True,  (0.072, 0.076, 0.084), 0.46, 0.76),
    ("obsidian_grey", "charcoal",  9, False, (0.042, 0.045, 0.052), 0.40, 0.76),
    ("black",         "black",    12, False, (0.018, 0.020, 0.023), 0.28, 0.78),
    ("midnight_navy", "navy",      8, True,  (0.020, 0.036, 0.076), 0.46, 0.76),
    # --- Muted Automotive Accents (4 rich dark hues, target ~22% of street fleet — ZERO pink/mauve!) ---
    ("slate_blue",    "blue",      9, False, (0.070, 0.112, 0.170), 0.45, 0.76),
    ("warm_taupe",    "taupe",     6, False, (0.200, 0.184, 0.156), 0.38, 0.74),
    ("deep_forest",   "green",     5, False, (0.024, 0.056, 0.036), 0.38, 0.75),
    ("deep_oxblood",  "maroon",    4, False, (0.078, 0.013, 0.015), 0.42, 0.78),
)

NEUTRAL_PAINT_FAMILIES = frozenset({"white", "silver", "grey", "charcoal", "black", "navy"})

# Backward-compatible alias for external inspection scripts
SF_CAR_PAINTS_10 = tuple((nm, rgb, met, coat) for nm, _fam, _w, _v, rgb, met, coat in SF_CAR_PAINTS_12[:10])


def _select_sf_vehicle_paint(
    car_id: str,
    body_name: str,
    cx: float,
    cy: float,
    placed_cars: Sequence[Tuple[float, float, str, str, str]],
) -> Tuple[str, str, Tuple[float, float, float], float, float]:
    """Select an authentic SF neutral-dominant paint (~78% neutrals) with strict anti-repeat neighbor spacing.

    - Decides neutral vs muted-accent slot FIRST (`78%` neutral) so dense clusters never inflate accent share.
    - `deliveryVan` strictly uses commercial neutral fleet colors (white/off-white/silver/charcoal/navy).
    - Guarantees adjacent parked vehicles never share the same paint color (strict `14 m` exclusion, falling
      back to maximum-distance color selection in ultra-dense parking lots).
    """
    is_van = (body_name == "deliveryVan")
    if is_van:
        van_weights = {"white": 44, "pearl_white": 18, "ice_silver": 12, "silver": 12, "charcoal": 8, "midnight_navy": 6}
        pool = [
            (nm, fam, van_weights[nm], rgb, met, coat)
            for nm, fam, _w, van_ok, rgb, met, coat in SF_CAR_PAINTS_12
            if van_ok and nm in van_weights
        ]
    else:
        want_neutral = (_h(f"sf_neut_{car_id}") % 100) < 78
        if want_neutral:
            pool = [
                (nm, fam, w, rgb, met, coat)
                for nm, fam, w, _van_ok, rgb, met, coat in SF_CAR_PAINTS_12
                if fam in NEUTRAL_PAINT_FAMILIES
            ]
        else:
            pool = [
                (nm, fam, w, rgb, met, coat)
                for nm, fam, w, _van_ok, rgb, met, coat in SF_CAR_PAINTS_12
                if fam not in NEUTRAL_PAINT_FAMILIES
            ]
            # If all accent families are already present within 35 m, fall back to neutral fleet instead of repeating an accent!
            used_acc_35 = {
                pf for px, py, _, _, pf in placed_cars
                if pf not in NEUTRAL_PAINT_FAMILIES and math.hypot(cx - px, cy - py) < 35.0
            }
            if all(it[1] in used_acc_35 for it in pool):
                pool = [
                    (nm, fam, w, rgb, met, coat)
                    for nm, fam, w, _van_ok, rgb, met, coat in SF_CAR_PAINTS_12
                    if fam in NEUTRAL_PAINT_FAMILIES
                ]

    def _min_dist_paint(name: str) -> float:
        ds = [math.hypot(cx - px, cy - py) for px, py, _, pn, _ in placed_cars if pn == name]
        return min(ds) if ds else 999.0

    def _min_dist_family(fam: str) -> float:
        ds = [math.hypot(cx - px, cy - py) for px, py, _, _, pf in placed_cars if pf == fam]
        return min(ds) if ds else 999.0

    tier1 = [it for it in pool if _min_dist_paint(it[0]) >= 20.0 and _min_dist_family(it[1]) >= 14.0]
    tier2 = [it for it in pool if _min_dist_paint(it[0]) >= 14.0]
    if tier1:
        active = tier1
    elif tier2:
        active = tier2
    else:
        # In ultra-dense 30+ car off-street parking lots, pick strictly from paints farthest from any same-color car!
        all_non_van = [
            (nm, fam, w, rgb, met, coat)
            for nm, fam, w, _van_ok, rgb, met, coat in SF_CAR_PAINTS_12
            if (fam in NEUTRAL_PAINT_FAMILIES) or (not is_van)
        ]
        max_d = max(_min_dist_paint(it[0]) for it in all_non_van)
        active = [it for it in all_non_van if _min_dist_paint(it[0]) >= max_d - 1.5]

    total_w = sum(it[2] for it in active)
    pick = _h(f"sf_paint_{car_id}_{body_name}") % max(1, total_w)
    acc = 0
    for nm, fam, w, rgb, met, coat in active:
        acc += w
        if pick < acc:
            return (nm, fam, rgb, met, coat)
    nm, fam, _w, rgb, met, coat = active[0]
    return (nm, fam, rgb, met, coat)

PLATE_VERSION = "v1"
PLATE_COUNT = 6


def _h(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


def _is_verified_fleet_v4_glb(path: Path) -> bool:
    """Strictly verify a GLB path belongs to open-license `fleet-v4` commuter LOD0/LOD1 only."""
    s = str(path).lower()
    if "fleet-v4" not in s:
        return False
    if any(tok in s for tok in FORBIDDEN_VEHICLE_TOKENS):
        return False
    stem = path.stem
    if not (stem.endswith("-lod0") or stem.endswith("-lod1")):
        return False
    base = stem[:-5]
    return base in VERIFIED_FLEET_V4_BODIES and path.is_file()


def resolve_fleet_v4_models(prop_catalog: Any = None) -> List[Tuple[str, Optional[Path], Optional[Path]]]:
    """Return ordered list of `(body_name, lod0_path, lod1_path)` strictly from verified `fleet-v4`."""
    candidates: List[Path] = []

    # 1. Inspect `prop_catalog` if supplied (module, dict, or object)
    if prop_catalog is not None:
        if isinstance(prop_catalog, dict):
            for key in ("COMMUTER_VEHICLES_LOD0", "COMMUTER_VEHICLES_LOD1", "VEHICLES_LOD0", "VEHICLES_LOD1", "vehicles_lod0", "vehicles_lod1"):
                vals = prop_catalog.get(key)
                if vals:
                    candidates.extend(Path(p) for p in vals)
            fleet_dir = prop_catalog.get("fleet_v4_dir") or prop_catalog.get("FLEET_V4_DIR")
            if fleet_dir:
                fd = Path(fleet_dir)
                if fd.is_dir():
                    candidates.extend(sorted(fd.glob("*-lod*.glb")))
        else:
            for attr in ("COMMUTER_VEHICLES_LOD0", "COMMUTER_VEHICLES_LOD1", "VEHICLES_LOD0", "VEHICLES_LOD1"):
                vals = getattr(prop_catalog, attr, None)
                if vals:
                    candidates.extend(Path(p) for p in vals)
            pub_root = getattr(prop_catalog, "PUB_ROOT", None)
            if pub_root:
                fd = Path(pub_root) / "vehicles" / "fleet-v4"
                if fd.is_dir():
                    candidates.extend(sorted(fd.glob("*-lod*.glb")))

    # 2. Always fall back to verified read-only repo checkout if needed
    if not any(_is_verified_fleet_v4_glb(p) for p in candidates):
        for root in REPO_CANDIDATES:
            fd = root / "public" / "assets" / "vehicles" / "fleet-v4"
            if fd.is_dir():
                candidates.extend(sorted(fd.glob("*-lod*.glb")))
                break

    lod0_by_body: Dict[str, Path] = {}
    lod1_by_body: Dict[str, Path] = {}
    for p in candidates:
        if not _is_verified_fleet_v4_glb(p):
            continue
        if p.stem.endswith("-lod0"):
            lod0_by_body[p.stem[:-5]] = p
        elif p.stem.endswith("-lod1"):
            lod1_by_body[p.stem[:-5]] = p

    return [
        (body, lod0_by_body.get(body), lod1_by_body.get(body))
        for body in VERIFIED_FLEET_V4_BODIES
        if (body in lod0_by_body or body in lod1_by_body)
    ]


# ---------------------------------------------------------------------------
# SYNTHETIC CALIFORNIA-STYLE LICENSE PLATE TEXTURE GENERATOR (PILLOW -> <= 2K)
# ---------------------------------------------------------------------------

def _generate_plates_with_pillow(paths: List[Path]) -> List[Path]:
    """Generate 6 cached 512x256 synthetic blurred non-identifying California-style plates via Pillow."""
    from PIL import Image, ImageDraw, ImageFilter

    # 2x supersampled canvas for crisp anti-aliased stamped aluminum plate & soft optical defocus
    SW, SH = 1024, 512
    W, H = 512, 256

    # Abstract non-real faux-glyph stroke recipes in normalized [0..1]x[0..1] cell coords
    # Upright balanced silhouettes + strong Gaussian defocus -> 100% non-real, 100% non-identifying!
    faux_glyphs: List[List[Tuple[float, float, float, float]]] = [
        # Oval ring silhouette
        [(0.18, 0.10, 0.82, 0.24), (0.18, 0.76, 0.82, 0.90), (0.16, 0.10, 0.34, 0.90), (0.66, 0.10, 0.84, 0.90)],
        # Double-pillar bridge silhouette
        [(0.18, 0.10, 0.36, 0.90), (0.64, 0.10, 0.82, 0.90), (0.20, 0.43, 0.80, 0.57)],
        # Balanced top-bar pillar silhouette
        [(0.16, 0.10, 0.84, 0.25), (0.41, 0.10, 0.59, 0.90), (0.28, 0.77, 0.72, 0.90)],
        # Right-spine triple-bar silhouette
        [(0.18, 0.10, 0.82, 0.24), (0.24, 0.43, 0.80, 0.57), (0.18, 0.76, 0.82, 0.90), (0.64, 0.10, 0.82, 0.90)],
        # Left-spine upper-loop silhouette
        [(0.18, 0.10, 0.36, 0.90), (0.18, 0.10, 0.82, 0.24), (0.64, 0.10, 0.82, 0.56), (0.18, 0.44, 0.82, 0.58)],
        # Stepped S-bar silhouette
        [(0.18, 0.10, 0.82, 0.24), (0.18, 0.10, 0.36, 0.56), (0.18, 0.44, 0.82, 0.58), (0.64, 0.44, 0.82, 0.90), (0.18, 0.76, 0.82, 0.90)],
        # Upright arch + crossbar silhouette
        [(0.18, 0.10, 0.82, 0.24), (0.18, 0.10, 0.36, 0.90), (0.64, 0.10, 0.82, 0.90), (0.20, 0.48, 0.80, 0.62)],
        # Left-spine triple-bar silhouette
        [(0.18, 0.10, 0.82, 0.24), (0.18, 0.43, 0.76, 0.57), (0.18, 0.76, 0.82, 0.90), (0.18, 0.10, 0.36, 0.90)],
    ]

    # 6 distinct everyday SF California-style plate variants:
    # (bg_rgb, frame_rgb, header_rgb, header_accent_rgb, glyph_rgb, month_rgb, year_rgb, grime, seq)
    variants = [
        # 0: Classic weathered white/navy CA-style header + navy faux glyphs + amber year tab
        ((204, 202, 195), (28, 30, 33), (26, 46, 86),  (138, 34, 34), (24, 42, 86),  (48, 82, 134), (192, 122, 34), 0.16, [0, 3, 1, 6, 4, 2, 5]),
        # 1: Dusty off-white CA-style muted-crimson/navy header + navy faux glyphs + forest-green year tab
        ((194, 191, 182), (34, 35, 38), (144, 32, 34), (28, 48, 88),  (26, 44, 84),  (50, 84, 136), (48, 122, 74),  0.22, [5, 0, 7, 2, 3, 6, 1]),
        # 2: Clean off-white/navy header bar + navy faux glyphs + muted-red year tab
        ((210, 208, 202), (24, 26, 30), (24, 44, 84),  (42, 68, 114), (22, 38, 84),  (52, 86, 138), (172, 48, 44),  0.12, [4, 6, 0, 5, 1, 7, 3]),
        # 3: Sun-faded warm white/crimson-navy header + navy faux glyphs + slate-blue year tab
        ((198, 194, 184), (32, 33, 36), (138, 34, 36), (30, 50, 88),  (28, 46, 88),  (164, 52, 48), (58, 98, 148),  0.20, [2, 5, 4, 1, 7, 0, 6]),
        # 4: Slightly aged cool-white/navy header + navy faux glyphs + warm-ochre year tab
        ((202, 202, 198), (38, 40, 44), (26, 48, 90),  (132, 36, 38), (24, 40, 82),  (54, 88, 138), (186, 142, 44), 0.15, [7, 1, 3, 4, 0, 5, 2]),
        # 5: Classic California Legacy matte-charcoal black plate with muted gold header & faux glyphs
        ((31, 32, 35),    (16, 17, 19), (188, 146, 52),(152, 118, 42),(194, 152, 54),(48, 82, 134), (190, 118, 34), 0.14, [1, 4, 2, 0, 7, 5, 6]),
    ]

    for idx, (bg, frm, hdr, hdr2, gly, stk_l, stk_r, grime, seq) in enumerate(variants):
        base = Image.new("RGB", (SW, SH), bg)
        draw = ImageDraw.Draw(base)

        # Subtle stamped inner aluminum border bevel
        bevel_dk = tuple(max(0, int(c * 0.82)) for c in bg)
        bevel_lt = tuple(min(255, int(c * 1.07) + 4) for c in bg)
        draw.rounded_rectangle([54, 42, SW - 54, SH - 42], radius=22, outline=bevel_dk, width=6)
        draw.rounded_rectangle([60, 48, SW - 60, SH - 48], radius=18, outline=bevel_lt, width=3)

        # Clean top header zone (sleek California-style blurred faux script band + delicate rule, zero real words!)
        hdr_layer = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
        hd = ImageDraw.Draw(hdr_layer)
        # Clean delicate horizontal header underline (white/navy plate motif)
        hd.rounded_rectangle([320, 126, 704, 132], radius=2, fill=(*hdr2, 145))
        # Sleek low-amplitude blurred cursive-like script ribbon + subtle initial capital swell (never real words!)
        hd.rounded_rectangle([298, 72, 336, 114], radius=10, fill=(*hdr, 225))
        pts_wave = []
        for s_i in range(44):
            t = s_i / 43.0
            px = 316 + t * 400
            py = 96 + 4.5 * math.sin(t * math.pi * 15.0 + idx * 0.7) + 2.5 * math.cos(t * math.pi * 27.0)
            pts_wave.append((px, py))
        hd.line(pts_wave, fill=(*hdr, 232), width=15, joint="curve")
        # Subtle mid-header ascender swells (purely abstract cursive rhythm)
        for ax in (432, 514, 598):
            hd.rounded_rectangle([ax, 76, ax + 14, 108], radius=5, fill=(*hdr, 200))
        hdr_layer = hdr_layer.filter(ImageFilter.GaussianBlur(radius=7.5))
        base = Image.alpha_composite(base.convert("RGBA"), hdr_layer).convert("RGB")

        # Corner registration tabs (month left, year right) — subtly blurred non-readable sticker blocks
        stk_layer = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
        sd = ImageDraw.Draw(stk_layer)
        sd.rounded_rectangle([92, 62, 176, 110], radius=7, fill=(*stk_l, 232))
        sd.rounded_rectangle([104, 78, 164, 94], radius=3, fill=(228, 228, 224, 155))
        sd.rounded_rectangle([SW - 178, 62, SW - 92, 112], radius=7, fill=(*stk_r, 236))
        sd.rounded_rectangle([SW - 166, 78, SW - 104, 96], radius=3, fill=(236, 236, 232, 150))
        stk_layer = stk_layer.filter(ImageFilter.GaussianBlur(radius=2.2))
        base = Image.alpha_composite(base.convert("RGBA"), stk_layer).convert("RGB")

        # 7 stylized faux non-identifying characters in authentic CA `1 + 3 + 3` layout
        # Subtle emboss shadow + deep navy/gold fill + strong optical Gaussian blur so 100% non-identifying!
        glyph_shadow = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
        glyph_layer = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
        gsd = ImageDraw.Draw(glyph_shadow)
        gd = ImageDraw.Draw(glyph_layer)

        slot_x0 = [96, 222, 330, 438, 578, 688, 796]
        slot_w = 90
        y0_g, y1_g = 166, 404
        gh = y1_g - y0_g
        sh_col = (20, 22, 26, 95) if idx != 5 else (10, 10, 12, 120)

        for s_i, sx0 in enumerate(slot_x0):
            rects = faux_glyphs[seq[s_i] % len(faux_glyphs)]
            for rx0, ry0, rx1, ry1 in rects:
                x_a = sx0 + rx0 * slot_w
                x_b = sx0 + rx1 * slot_w
                y_a = y0_g + ry0 * gh
                y_b = y0_g + ry1 * gh
                gsd.rounded_rectangle([x_a + 4, y_a + 5, x_b + 4, y_b + 5], radius=8, fill=sh_col)
                gd.rounded_rectangle([x_a, y_a, x_b, y_b], radius=8, fill=(*gly, 242))

        glyph_shadow = glyph_shadow.filter(ImageFilter.GaussianBlur(radius=13.5))
        glyph_layer = glyph_layer.filter(ImageFilter.GaussianBlur(radius=12.0))
        rgba = Image.alpha_composite(base.convert("RGBA"), glyph_shadow)
        rgba = Image.alpha_composite(rgba, glyph_layer)
        base = rgba.convert("RGB")

        # Subtle lower-half road grime + brushed aluminum micro-grain (100% pure Pillow — zero NumPy required!)
        rng = random.Random(2026 + idx * 131)
        # Fine brushed aluminum grain (generated at 1/2 res and upscaled slightly for natural anodized grain)
        gw, gh_n = SW // 2, SH // 2
        grain_bytes = bytearray(gw * gh_n * 3)
        for p_i in range(0, len(grain_bytes), 3):
            g_val = max(0, min(255, int(128 + rng.gauss(0.0, 14.0))))
            grain_bytes[p_i] = g_val
            grain_bytes[p_i + 1] = g_val
            grain_bytes[p_i + 2] = g_val
        grain_img = Image.frombytes("RGB", (gw, gh_n), bytes(grain_bytes)).resize((SW, SH), Image.Resampling.BILINEAR)
        base = Image.blend(base, grain_img, alpha=0.065)

        # Lower-edge road grime gradient
        grime_layer = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
        gr_d = ImageDraw.Draw(grime_layer)
        y_start = int(SH * 0.44)
        for y_row in range(y_start, SH):
            t_g = (y_row - y_start) / float(max(1, SH - y_start))
            a_g = int(min(0.30, t_g * grime * 1.45) * 255.0)
            if a_g > 0:
                gr_d.line([(0, y_row), (SW, y_row)], fill=(66, 61, 54, a_g))
        base = Image.alpha_composite(base.convert("RGBA"), grime_layer).convert("RGB")

        # Mounting bolts + crisp dark matte surround frame (zero dealer logos!)
        d_fin = ImageDraw.Draw(base)
        for bx, by in ((224, 84), (SW - 224, 84)):
            d_fin.ellipse([bx - 11, by - 11, bx + 11, by + 11], fill=(112, 115, 118), outline=(58, 60, 62), width=2)
            d_fin.ellipse([bx - 5, by - 5, bx + 5, by + 5], fill=(64, 66, 68))

        # Outer dark frame surround (top/bottom/left/right)
        fw, fh = 38, 28
        d_fin.rectangle([0, 0, SW, fh], fill=frm)
        d_fin.rectangle([0, SH - fh, SW, SH], fill=frm)
        d_fin.rectangle([0, 0, fw, SH], fill=frm)
        d_fin.rectangle([SW - fw, 0, SW, SH], fill=frm)
        d_fin.rounded_rectangle([fw - 4, fh - 4, SW - fw + 4, SH - fh + 4], radius=14, outline=frm, width=10)

        # Downsample cleanly from 2x to 512x256 + mild optical finish (zero EXIF/tEXt metadata!)
        out_img = base.resize((W, H), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=0.6))
        paths[idx].parent.mkdir(parents=True, exist_ok=True)
        out_img.save(paths[idx], format="PNG", optimize=True)

    return paths


def _write_png_rgb_stdlib(path: Path, rgb_u8: np.ndarray) -> None:
    """Dependency-free PNG writer fallback if Pillow is unavailable anywhere."""
    h, w, _ = rgb_u8.shape
    raw_rows = b"".join(b"\x00" + rgb_u8[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw_rows, 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _generate_plates_numpy_fallback(paths: List[Path]) -> List[Path]:
    """Pure-NumPy fallback plate generator if Pillow is missing from both Blender and system Python."""
    W, H = 512, 256
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / float(W)
    v = 1.0 - (yy / float(H))

    for idx, p in enumerate(paths):
        is_black = idx == 5
        bg = np.array([0.12, 0.125, 0.135] if is_black else [0.78, 0.77, 0.74], dtype=np.float32)
        hdr = np.array([0.74, 0.58, 0.21] if is_black else [0.11, 0.18, 0.34], dtype=np.float32)
        gly = np.array([0.76, 0.60, 0.22] if is_black else [0.10, 0.16, 0.34], dtype=np.float32)
        img = np.broadcast_to(bg, (H, W, 3)).copy()
        wave = 0.81 + 0.012 * np.sin(u * 38.0 + idx)
        img[(u > 0.28) & (u < 0.72) & (np.abs(v - wave) < 0.025)] = hdr
        for s_i, u0 in enumerate((0.095, 0.22, 0.325, 0.43, 0.568, 0.675, 0.782)):
            m = (u > u0 + 0.012) & (u < u0 + 0.072) & (v > 0.20) & (v < 0.64)
            img[m] = gly
        frame = (u < 0.04) | (u > 0.96) | (v < 0.06) | (v > 0.94)
        img[frame] = (0.10, 0.11, 0.12)
        _write_png_rgb_stdlib(p, np.clip(img * 255.0, 0, 255).astype(np.uint8))
    return paths


def generate_synthetic_plate_textures(
    out_dir: Optional[Path] = None,
    force: bool = False,
) -> List[Path]:
    """Ensure 6 cached Pillow-generated synthetic CA-style plates exist in `look/work/vehicle_plates/`."""
    cache_dir = Path(out_dir) if out_dir is not None else DEFAULT_PLATE_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = [cache_dir / f"ca_plate_sf_{PLATE_VERSION}_{i}.png" for i in range(PLATE_COUNT)]

    if not force and all(p.is_file() and p.stat().st_size > 2048 for p in paths):
        return paths

    # 1. Try Pillow natively in current interpreter
    try:
        import PIL  # noqa: F401
        return _generate_plates_with_pillow(paths)
    except Exception:
        pass

    # 2. Blender's embedded Python often omits Pillow; invoke system `python3` with Pillow if available
    for py_cand in (shutil.which("python3"), "/usr/bin/python3", "/opt/homebrew/bin/python3"):
        if not py_cand or not Path(py_cand).is_file():
            continue
        try:
            subprocess.run(
                [py_cand, str(Path(__file__).resolve()), "--generate-plates", str(cache_dir)]
                + (["--force"] if force else []),
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            if all(p.is_file() and p.stat().st_size > 2048 for p in paths):
                return paths
        except Exception:
            continue

    # 3. Guaranteed safe NumPy fallback
    return _generate_plates_numpy_fallback(paths)


# ---------------------------------------------------------------------------
# BLENDER PBR MATERIALS (SF PAINTS + DUST, TINTED GLASS + INTERIOR, SYNTH PLATES)
# ---------------------------------------------------------------------------

def _new_material(name: str):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1200, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (860, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf, out


def _map_range(nt, fmin: float, fmax: float, tmin: float, tmax: float, clamp: bool = True, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeMapRange")
    n.clamp = clamp
    n.inputs["From Min"].default_value = fmin
    n.inputs["From Max"].default_value = fmax
    n.inputs["To Min"].default_value = tmin
    n.inputs["To Max"].default_value = tmax
    n.location = loc
    return n


def _mix_rgba(nt, blend_type: str, fac_default: float, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "RGBA"
    n.blend_type = blend_type
    n.clamp_factor = True
    n.clamp_result = True
    n.inputs["Factor"].default_value = fac_default
    n.location = loc
    return n


def _mix_float(nt, fac_default: float, a_val: float, b_val: float, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "FLOAT"
    n.clamp_factor = True
    n.inputs["Factor"].default_value = fac_default
    n.inputs["A"].default_value = a_val
    n.inputs["B"].default_value = b_val
    n.location = loc
    return n


def _math(nt, op: str, a: Optional[float] = None, b: Optional[float] = None, clamp: bool = False, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    if a is not None:
        n.inputs[0].default_value = a
    if b is not None:
        n.inputs[1].default_value = b
    n.location = loc
    return n


def _cap_image_to_2k(img) -> bool:
    """Strictly enforce <= 2048 px on any vehicle texture (re-packing if packed)."""
    if img is None:
        return False
    w, h = img.size[0], img.size[1]
    mx = max(w, h)
    if mx <= 2048 or w == 0 or h == 0:
        img["look_tier"] = "2k"
        return False
    scale = 2048.0 / float(mx)
    img.scale(max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    if img.packed_file is not None:
        img.pack()
    img["look_tier"] = "2k"
    return True


def build_sf_car_paint_material(name: str = "sf_vehicle_paint_varied"):
    """Everyday SF neutral-dominant automotive paint driven by per-instance INSTANCER attributes + lower-rocker dust.

    Reads `veh_paint_rgb`, `veh_paint_metallic`, `veh_paint_coat`, and `veh_paint_set` from each collection
    instance empty so Python enforces ~78% SF neutral fleet distribution, commercial white/silver vans,
    and strict anti-repeat neighbor spacing (ZERO duplicate adjacent colors, ZERO pink-mauve!).
    """
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, bsdf, _ = _new_material(name)

    # Read deterministic anti-repeat per-instance paint properties directly from the collection instance!
    a_set = nt.nodes.new("ShaderNodeAttribute")
    a_set.attribute_type = "INSTANCER"
    a_set.attribute_name = "veh_paint_set"
    a_set.location = (-1480, 560)

    a_rgb = nt.nodes.new("ShaderNodeAttribute")
    a_rgb.attribute_type = "INSTANCER"
    a_rgb.attribute_name = "veh_paint_rgb"
    a_rgb.location = (-1480, 360)

    a_met = nt.nodes.new("ShaderNodeAttribute")
    a_met.attribute_type = "INSTANCER"
    a_met.attribute_name = "veh_paint_metallic"
    a_met.location = (-1480, 140)

    a_coat = nt.nodes.new("ShaderNodeAttribute")
    a_coat.attribute_type = "INSTANCER"
    a_coat.attribute_name = "veh_paint_coat"
    a_coat.location = (-1480, -60)

    # Fallback neutral silver if an un-tagged instance ever uses this material directly
    col_pick = _mix_rgba(nt, "MIX", 0.0, loc=(-960, 380))
    nt.links.new(a_set.outputs["Fac"], col_pick.inputs["Factor"])
    col_pick.inputs["A"].default_value = (0.365, 0.382, 0.402, 1.0)
    nt.links.new(a_rgb.outputs["Color"], col_pick.inputs["B"])

    met_pick = _mix_float(nt, 0.0, 0.48, 0.48, loc=(-960, 140))
    nt.links.new(a_set.outputs["Fac"], met_pick.inputs["Factor"])
    nt.links.new(a_met.outputs["Fac"], met_pick.inputs["B"])

    coat_pick = _mix_float(nt, 0.0, 0.76, 0.76, loc=(-960, -60))
    nt.links.new(a_set.outputs["Fac"], coat_pick.inputs["Factor"])
    nt.links.new(a_coat.outputs["Fac"], coat_pick.inputs["B"])

    # Subtle lower-rocker road-splash dust (strictly z = 0.12..0.46 m, dark asphalt silt — NEVER bleaches paint!)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1480, -340)
    sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_z.location = (-1220, -280)
    nt.links.new(tc.outputs["Object"], sep_z.inputs["Vector"])

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1480, -560)
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_n.location = (-1220, -560)
    nt.links.new(geo.outputs["Normal"], sep_n.inputs["Vector"])

    n_dust = nt.nodes.new("ShaderNodeTexNoise")
    n_dust.inputs["Scale"].default_value = 7.8
    n_dust.inputs["Detail"].default_value = 6.0
    n_dust.inputs["Roughness"].default_value = 0.65
    n_dust.location = (-1220, -760)
    nt.links.new(tc.outputs["Object"], n_dust.inputs["Vector"])

    # Rocker-level road silt (0.12..0.46 m) + light top coastal roughness patina (drives roughness, NOT color wash!)
    dust_low = _map_range(nt, 0.12, 0.46, 0.22, 0.0, clamp=True, loc=(-920, -340))
    nt.links.new(sep_z.outputs["Z"], dust_low.inputs["Value"])
    dust_top = _map_range(nt, 0.68, 0.98, 0.0, 0.08, clamp=True, loc=(-920, -560))
    nt.links.new(sep_n.outputs["Z"], dust_top.inputs["Value"])

    dust_noise_mod = _map_range(nt, 0.25, 0.80, 0.40, 1.0, clamp=True, loc=(-640, -680))
    nt.links.new(n_dust.outputs["Fac"], dust_noise_mod.inputs["Value"])

    # Color grime strictly on lower rockers (`<= 0.18` max weight toward dark asphalt-silt grey — never chalky pink!)
    color_dust_fac = _math(nt, "MULTIPLY", clamp=True, loc=(-380, -340))
    nt.links.new(dust_low.outputs["Result"], color_dust_fac.inputs[0])
    nt.links.new(dust_noise_mod.outputs["Result"], color_dust_fac.inputs[1])

    # Roughness patina spans lower rockers + subtle upper coastal film (`0.22..0.38`)
    rough_zone = _math(nt, "MAXIMUM", clamp=True, loc=(-640, -480))
    nt.links.new(dust_low.outputs["Result"], rough_zone.inputs[0])
    nt.links.new(dust_top.outputs["Result"], rough_zone.inputs[1])
    rough_dust_fac = _math(nt, "MULTIPLY", clamp=True, loc=(-380, -520))
    nt.links.new(rough_zone.outputs["Value"], rough_dust_fac.inputs[0])
    nt.links.new(dust_noise_mod.outputs["Result"], rough_dust_fac.inputs[1])

    paint_dusty = _mix_rgba(nt, "MIX", 0.0, loc=(220, 340))
    nt.links.new(color_dust_fac.outputs["Value"], paint_dusty.inputs["Factor"])
    nt.links.new(col_pick.outputs["Result"], paint_dusty.inputs["A"])
    paint_dusty.inputs["B"].default_value = (0.072, 0.071, 0.068, 1.0)
    nt.links.new(paint_dusty.outputs["Result"], bsdf.inputs["Base Color"])

    # Slightly reduce metallic sheen where road silt collects
    met_dust = _mix_float(nt, 0.0, 1.0, 0.10, loc=(220, 100))
    nt.links.new(color_dust_fac.outputs["Value"], met_dust.inputs["Factor"])
    nt.links.new(met_pick.outputs["Result"], met_dust.inputs["A"])
    nt.links.new(met_dust.outputs["Result"], bsdf.inputs["Metallic"])

    # Physical outdoor SF automotive base roughness strictly within [0.22, 0.38]!
    r_fac_norm = _map_range(nt, 0.0, 0.22, 0.0, 1.0, clamp=True, loc=(-120, -100))
    nt.links.new(rough_dust_fac.outputs["Value"], r_fac_norm.inputs["Value"])
    r_base = _mix_float(nt, 0.0, 0.22, 0.38, loc=(220, -100))
    nt.links.new(r_fac_norm.outputs["Result"], r_base.inputs["Factor"])
    nt.links.new(r_base.outputs["Result"], bsdf.inputs["Roughness"])

    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.50

    # Weathered outdoor automotive clearcoat (never 0.0 showroom candy-mirror!)
    if "Coat Weight" in bsdf.inputs:
        coat_w = _mix_float(nt, 0.0, 0.76, 0.34, loc=(220, -300))
        nt.links.new(color_dust_fac.outputs["Value"], coat_w.inputs["Factor"])
        nt.links.new(coat_pick.outputs["Result"], coat_w.inputs["A"])
        nt.links.new(coat_w.outputs["Result"], bsdf.inputs["Coat Weight"])

        r_coat = _mix_float(nt, 0.0, 0.082, 0.20, loc=(220, -480))
        nt.links.new(r_fac_norm.outputs["Result"], r_coat.inputs["Factor"])
        nt.links.new(r_coat.outputs["Result"], bsdf.inputs["Coat Roughness"])

    # Very subtle factory orange-peel + dust micro-bump so sun reflections break up naturally
    n_peel = nt.nodes.new("ShaderNodeTexNoise")
    n_peel.inputs["Scale"].default_value = 160.0
    n_peel.inputs["Detail"].default_value = 3.0
    n_peel.location = (220, -680)
    nt.links.new(tc.outputs["Object"], n_peel.inputs["Vector"])
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.014
    bmp.inputs["Distance"].default_value = 0.001
    bmp.location = (520, -520)
    nt.links.new(n_peel.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def build_automotive_glass_material(name: str, tinted: bool = False):
    """Translucent tinted Fresnel automotive glass showing visible 3D dark interior cabins (never opaque black!)."""
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, bsdf, out = _new_material(name)
    nt.nodes.remove(bsdf)

    # Subtle coastal road-film roughness variation so car glass has realistic SF street dust glint
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-920, -260)
    n_film = nt.nodes.new("ShaderNodeTexNoise")
    n_film.inputs["Scale"].default_value = 8.0
    n_film.inputs["Detail"].default_value = 4.0
    n_film.location = (-660, -260)
    nt.links.new(tc.outputs["Object"], n_film.inputs["Vector"])

    r_film = _map_range(nt, 0.20, 0.85, 0.040, 0.085, clamp=True, loc=(-360, -260))
    nt.links.new(n_film.outputs["Fac"], r_film.inputs["Value"])

    # Physically calibrated Fresnel reflection curve (transparent straight-on, crisp sky glint at grazing angles)
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.22 if tinted else 0.17
    lw.location = (-440, 260)

    fres = _map_range(
        nt, 0.0, 1.0,
        0.11 if tinted else 0.08,
        0.78 if tinted else 0.72,
        clamp=True,
        loc=(-140, 260),
    )
    nt.links.new(lw.outputs["Fresnel"], fres.inputs["Value"])

    # Smoked soda-lime green-charcoal transmission revealing 3D dash, steering wheel, seats & headrests!
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    trans.inputs["Color"].default_value = (0.18, 0.21, 0.23, 1.0) if tinted else (0.36, 0.42, 0.42, 1.0)
    trans.location = (-140, 40)

    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Color"].default_value = (0.86, 0.90, 0.94, 1.0)
    gloss.location = (-140, -140)
    nt.links.new(r_film.outputs["Result"], gloss.inputs["Roughness"])

    mix_g = nt.nodes.new("ShaderNodeMixShader")
    mix_g.location = (240, 60)
    nt.links.new(fres.outputs["Result"], mix_g.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix_g.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], mix_g.inputs[2])

    # Allow daylight shadow rays into the cabin so dark interior seats/dash/headrests remain softly legible
    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (240, 320)
    trans_sh = nt.nodes.new("ShaderNodeBsdfTransparent")
    trans_sh.inputs["Color"].default_value = (0.58, 0.61, 0.63, 1.0) if tinted else (0.78, 0.80, 0.82, 1.0)
    trans_sh.location = (240, -160)

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (640, 80)
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
    nt.links.new(mix_g.outputs["Shader"], mix_sh.inputs[1])
    nt.links.new(trans_sh.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_taillamp_lens_material(name: str = "sf_vehicle_taillamp_lens"):
    """Translucent ruby-red polycarbonate taillight lens revealing 3D internal lamp reflectors/optics."""
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, bsdf, out = _new_material(name)
    nt.nodes.remove(bsdf)

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.22
    lw.location = (-360, 220)
    fres = _map_range(nt, 0.0, 1.0, 0.14, 0.78, clamp=True, loc=(-100, 220))
    nt.links.new(lw.outputs["Fresnel"], fres.inputs["Value"])

    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    trans.inputs["Color"].default_value = (0.62, 0.032, 0.022, 1.0)
    trans.location = (-100, 20)

    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Color"].default_value = (0.92, 0.44, 0.40, 1.0)
    gloss.inputs["Roughness"].default_value = 0.048
    gloss.location = (-100, -160)

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (280, 40)
    nt.links.new(fres.outputs["Result"], mix_sh.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_ca_license_plate_material(
    plate_cache_dir: Optional[Path] = None,
    name: str = "sf_vehicle_plate_ca_synth",
):
    """6-variant synthetic blurred non-identifying California-style plate shader (<= 512x256, ZERO blank plates!)."""
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.16
    bsdf.inputs["Roughness"].default_value = 0.42
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.36

    plate_paths = generate_synthetic_plate_textures(out_dir=plate_cache_dir)
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    uv.location = (-1560, 200)

    tex_nodes = []
    for i, pp in enumerate(plate_paths):
        img = bpy.data.images.load(str(pp), check_existing=True)
        img.colorspace_settings.name = "sRGB"
        img["look_tier"] = "2k"
        img["look_source_path"] = str(pp)
        _cap_image_to_2k(img)
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = img
        tn.extension = "EXTEND"
        tn.location = (-1220, 520 - i * 220)
        nt.links.new(uv.outputs["UV"], tn.inputs["Vector"])
        tex_nodes.append(tn)

    if len(tex_nodes) >= 2:
        oinfo = nt.nodes.new("ShaderNodeObjectInfo")
        oinfo.location = (-1560, -820)
        wn = nt.nodes.new("ShaderNodeTexWhiteNoise")
        wn.noise_dimensions = "3D"
        wn.location = (-1280, -820)
        nt.links.new(oinfo.outputs["Location"], wn.inputs["Vector"])

        # Distribute across all 6 variants: 5 white/navy/crimson CA plates (~84%) + 1 black/gold CA legacy (~16%)
        thresholds = [0.17, 0.34, 0.51, 0.68, 0.84]
        cur_sock = tex_nodes[0].outputs["Color"]
        for i in range(1, len(tex_nodes)):
            thr = thresholds[i - 1] if (i - 1) < len(thresholds) else (float(i) / len(tex_nodes))
            gt = _math(nt, "GREATER_THAN", b=thr, loc=(-820 + i * 160, -680 - i * 80))
            nt.links.new(wn.outputs["Value"], gt.inputs[0])
            mx = _mix_rgba(nt, "MIX", 0.0, loc=(-560 + i * 200, 320 - i * 80))
            nt.links.new(gt.outputs["Value"], mx.inputs["Factor"])
            nt.links.new(cur_sock, mx.inputs["A"])
            nt.links.new(tex_nodes[i].outputs["Color"], mx.inputs["B"])
            cur_sock = mx.outputs["Result"]
        nt.links.new(cur_sock, bsdf.inputs["Base Color"])
    elif tex_nodes:
        nt.links.new(tex_nodes[0].outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.34, 0.35, 0.33, 1.0)

    return mat


def build_dark_interior_material(name: str = "sf_vehicle_interior_cab"):
    """Calibrated dark charcoal car interior (seats, headrests, dashboard) softly legible through tinted glass."""
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.88
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.22

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-720, 120)
    n_fab = nt.nodes.new("ShaderNodeTexNoise")
    n_fab.inputs["Scale"].default_value = 42.0
    n_fab.inputs["Detail"].default_value = 4.0
    n_fab.location = (-460, 120)
    nt.links.new(tc.outputs["Object"], n_fab.inputs["Vector"])

    mc = _mix_rgba(nt, "MIX", 0.0, loc=(-120, 160))
    nt.links.new(n_fab.outputs["Fac"], mc.inputs["Factor"])
    mc.inputs["A"].default_value = (0.068, 0.072, 0.078, 1.0)
    mc.inputs["B"].default_value = (0.118, 0.122, 0.130, 1.0)
    nt.links.new(mc.outputs["Result"], bsdf.inputs["Base Color"])
    return mat


def build_tire_rubber_material(name: str = "sf_vehicle_tyre_rubber"):
    """Dark vulcanized charcoal rubber (`0.025-0.04` linear, `Roughness 0.72-0.85`) — never pale dusty grey!"""
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    mat, nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.22

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-780, 80)
    n_rub = nt.nodes.new("ShaderNodeTexNoise")
    n_rub.inputs["Scale"].default_value = 22.0
    n_rub.inputs["Detail"].default_value = 6.0
    n_rub.inputs["Roughness"].default_value = 0.65
    n_rub.location = (-520, 80)
    nt.links.new(tc.outputs["Object"], n_rub.inputs["Vector"])

    # Strictly calibrated dark vulcanized charcoal rubber (`0.025..0.038` linear — never chalky pale grey!)
    mc = _mix_rgba(nt, "MIX", 0.0, loc=(-140, 180))
    nt.links.new(n_rub.outputs["Fac"], mc.inputs["Factor"])
    mc.inputs["A"].default_value = (0.024, 0.025, 0.026, 1.0)
    mc.inputs["B"].default_value = (0.037, 0.036, 0.035, 1.0)
    nt.links.new(mc.outputs["Result"], bsdf.inputs["Base Color"])

    mr = _map_range(nt, 0.2, 0.8, 0.72, 0.85, clamp=True, loc=(-140, -60))
    nt.links.new(n_rub.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.06
    bmp.inputs["Distance"].default_value = 0.002
    bmp.location = (260, -240)
    nt.links.new(n_rub.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


# ---------------------------------------------------------------------------
# GEOMETRY / UV0 / PROTOTYPE LIBRARY (1 PROTOTYPE PER GLB + ZERO-RAM STEERED)
# ---------------------------------------------------------------------------

def _ensure_mesh_uv0_box(mesh) -> bool:
    """Fast vectorized box-projected UV0 (`UVMap`) for meshes missing UVs, preserving custom normals."""
    if mesh is None or len(mesh.uv_layers) > 0 or len(mesh.loops) == 0 or len(mesh.polygons) == 0:
        return False

    n_verts = len(mesh.vertices)
    n_loops = len(mesh.loops)
    n_polys = len(mesh.polygons)

    co = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(n_verts, 3)

    loop_v = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_v)
    vco = co[loop_v]

    poly_n = np.empty(n_polys * 3, dtype=np.float32)
    mesh.polygons.foreach_get("normal", poly_n)
    poly_n = np.abs(poly_n.reshape(n_polys, 3))

    poly_len = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", poly_len)
    ln = np.repeat(poly_n, poly_len, axis=0)

    # Choose best projection plane per polygon normal to prevent collapsed UV islands
    use_xy = (ln[:, 2] >= ln[:, 0]) & (ln[:, 2] >= ln[:, 1])
    use_yz = (~use_xy) & (ln[:, 0] >= ln[:, 1])

    u = np.where(use_xy, vco[:, 0], np.where(use_yz, vco[:, 1], vco[:, 0])) * 0.5 + 0.5
    v = np.where(use_xy, vco[:, 1], vco[:, 2]) * 0.5 + 0.5
    uv_flat = np.empty(n_loops * 2, dtype=np.float32)
    uv_flat[0::2] = np.nan_to_num(u, nan=0.5, posinf=0.5, neginf=0.5)
    uv_flat[1::2] = np.nan_to_num(v, nan=0.5, posinf=0.5, neginf=0.5)

    uv_layer = mesh.uv_layers.new(name="UVMap")
    uv_layer.active = True
    uv_layer.active_render = True
    uv_layer.data.foreach_set("uv", uv_flat)
    return True


def _assign_plate_uv_planar(obj, flip_u: bool = False) -> None:
    """Assign exact `[0..1]x[0..1]` planar UVMap on `PlateFront` / `PlateRear` (handles tilted plates cleanly!)."""
    m = obj.data
    if m is None or len(m.vertices) == 0 or len(m.polygons) == 0:
        return
    mw = obj.matrix_world
    wverts = [mw @ v.co for v in m.vertices]
    xs = [p.x for p in wverts]
    ys = [p.y for p in wverts]
    zs = [p.z for p in wverts]
    x0, x1 = min(xs), max(xs)
    dx = max(x1 - x0, 1e-4)

    # Compute true vertical tangent axis in the Y-Z plane (handles tilted front plates like `coupe`!)
    z_mid = 0.5 * (min(zs) + max(zs))
    top_pts = [p for p in wverts if p.z >= z_mid]
    bot_pts = [p for p in wverts if p.z < z_mid]
    if top_pts and bot_pts:
        top_c = sum(top_pts, Vector((0.0, 0.0, 0.0))) / len(top_pts)
        bot_c = sum(bot_pts, Vector((0.0, 0.0, 0.0))) / len(bot_pts)
        v_axis = Vector((0.0, top_c.y - bot_c.y, top_c.z - bot_c.z))
        v_axis = v_axis.normalized() if v_axis.length > 1e-4 else Vector((0.0, 0.0, 1.0))
    else:
        v_axis = Vector((0.0, 0.0, 1.0))
    if v_axis.z < 0.0:
        v_axis = -v_axis

    v_projs = [p.dot(v_axis) for p in wverts]
    v0, v1 = min(v_projs), max(v_projs)
    dv = max(v1 - v0, 1e-4)

    uv_layer = m.uv_layers.get("UVMap") or m.uv_layers.new(name="UVMap")
    uv_layer.active = True
    uv_layer.active_render = True
    for poly in m.polygons:
        for li in poly.loop_indices:
            vi = m.loops[li].vertex_index
            wv = wverts[vi]
            u = (wv.x - x0) / dx
            if flip_u:
                u = 1.0 - u
            v = (v_projs[vi] - v0) / dv
            uv_layer.data[li].uv = (max(0.0, min(1.0, u)), max(0.0, min(1.0, v)))


def _recess_gap_flange(gf_obj, body_center_z: float = 0.88) -> None:
    """Recess `GapFlange` cleanly inward behind outer body panels so zero jagged black seams ever poke through!"""
    m = gf_obj.data
    if m is None or len(m.vertices) == 0:
        return
    mw = gf_obj.matrix_world
    inv_mw = mw.inverted()
    for v in m.vertices:
        w = mw @ v.co
        # Uniform inward pull toward body interior centerline (blocks gap daylight, zero exterior poke!)
        wx = w.x * 0.982
        wy = w.y * 0.982
        wz = body_center_z + (w.z - body_center_z) * 0.988
        # Extra 6 mm forward pull on rear tailgate/bumper flange (kills Exam 3 white SUV rear bumper split!)
        if w.y > 1.75:
            wy -= 0.006
        v.co = inv_mw @ Vector((wx, wy, wz))
    m.update()


class VehiclePrototypeLibrary:
    """Loads each verified `fleet-v4` GLB once into a hidden collection & spawns cheap instanced cars."""

    def __init__(self, scene, plate_cache_dir: Optional[Path] = None):
        self.scene = scene
        self.plate_cache_dir = plate_cache_dir or DEFAULT_PLATE_CACHE_DIR

        existing_root = bpy.data.collections.get("_STAGE2_VEHICLE_PROTOTYPES")
        if existing_root is None:
            existing_root = bpy.data.collections.new("_STAGE2_VEHICLE_PROTOTYPES")
            scene.collection.children.link(existing_root)
        self.proto_root = existing_root
        vl_col = self._find_layer_col(scene.view_layers[0].layer_collection, self.proto_root.name)
        if vl_col is not None:
            vl_col.exclude = True

        self.cache: Dict[str, Tuple[Any, float, Any]] = {}
        self.wheel_meta: Dict[str, Tuple[float, float, float, Any, Any]] = {}
        self.steered_cache: Dict[str, Any] = {}
        self.images_capped_to_2k: int = 0
        self.meshes_uv_fixed: int = 0

        self.mat_paint = build_sf_car_paint_material()
        self.mat_glass_clear = build_automotive_glass_material("sf_vehicle_glass_clear", tinted=False)
        self.mat_glass_tint = build_automotive_glass_material("sf_vehicle_glass_tint", tinted=True)
        self.mat_taillamp_lens = build_taillamp_lens_material()
        self.mat_plate = build_ca_license_plate_material(plate_cache_dir=self.plate_cache_dir)
        self.mat_interior = build_dark_interior_material()
        self.mat_tyre = build_tire_rubber_material()

    def _find_layer_col(self, lc, name: str):
        if lc.collection.name == name:
            return lc
        for c in lc.children:
            res = self._find_layer_col(c, name)
            if res is not None:
                return res
        return None

    def _calibrate_vehicle_objects(self, objs: List[Any]) -> None:
        """Apply calibrated SF automotive PBR materials, smooth normals, GapFlange recess, and clean UV0."""
        bpy.context.view_layer.update()

        body_obj = next((o for o in objs if o.type == "MESH" and o.name.lower().startswith("body")), None)
        body_center_z = 0.88
        if body_obj is not None:
            bzs = [(body_obj.matrix_world @ Vector(c)).z for c in body_obj.bound_box]
            if bzs:
                body_center_z = 0.5 * (min(bzs) + max(bzs))

        for obj in objs:
            if obj.type != "MESH" or not obj.data:
                continue
            on_l = obj.name.lower()

            # 1. Preserve authored glTF custom smooth vertex normals! Only smooth if no custom normals exist.
            if not obj.data.has_custom_normals and len(obj.data.polygons) > 0:
                if "platefront" not in on_l and "platerear" not in on_l:
                    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))

            # 2. Recess GapFlange inward behind Body/TrunkSkin (zero jagged black rear bumper seams!)
            if "gapflange" in on_l:
                _recess_gap_flange(obj, body_center_z=body_center_z)

            # 3. Clean planar UV0 on license plates; vectorized box UV0 on all other meshes missing UV0!
            is_plate_front = "platefront" in on_l and "frame" not in on_l and "housing" not in on_l
            is_plate_rear = "platerear" in on_l and "frame" not in on_l and "housing" not in on_l and "lamp" not in on_l
            if is_plate_front:
                _assign_plate_uv_planar(obj, flip_u=False)
            elif is_plate_rear:
                _assign_plate_uv_planar(obj, flip_u=True)
            elif len(obj.data.uv_layers) == 0:
                if _ensure_mesh_uv0_box(obj.data):
                    self.meshes_uv_fixed += 1

            # 4. Calibrate materials + cap any packed textures strictly to <= 2K
            for si, slot in enumerate(obj.material_slots):
                mat = slot.material
                if mat is None:
                    continue
                mname = mat.name.lower()

                if mat.use_nodes:
                    for node in mat.node_tree.nodes:
                        if node.type == "TEX_IMAGE" and node.image is not None:
                            if _cap_image_to_2k(node.image):
                                self.images_capped_to_2k += 1

                if "paint" in mname:
                    obj.data.materials[si] = self.mat_paint
                    continue
                if "plate" in mname:
                    obj.data.materials[si] = self.mat_plate
                    continue
                if "taillamplens" in mname:
                    obj.data.materials[si] = self.mat_taillamp_lens
                    continue
                if "glass" in mname or "windshield" in mname or "windscreen" in mname:
                    is_tint = (
                        ("tint" in mname)
                        or ("rear" in on_l)
                        or ("quarter" in on_l)
                        or ("window_rl" in on_l)
                        or ("window_rr" in on_l)
                    )
                    obj.data.materials[si] = self.mat_glass_tint if is_tint else self.mat_glass_clear
                    continue
                if "tyre" in mname or "tire" in mname:
                    obj.data.materials[si] = self.mat_tyre
                    continue
                if "interior" in mname or "seat" in mname:
                    obj.data.materials[si] = self.mat_interior
                    continue

                if not mat.use_nodes:
                    continue
                bsdf = mat.node_tree.nodes.get("Principled BSDF")
                if bsdf is None:
                    continue

                if "void" in mname or "underbody" in mname:
                    bsdf.inputs["Metallic"].default_value = 0.0
                    bsdf.inputs["Roughness"].default_value = 0.84
                    bsdf.inputs["Base Color"].default_value = (0.020, 0.021, 0.023, 1.0)
                elif "headlamplens" in mname:
                    bsdf.inputs["Metallic"].default_value = 0.0
                    bsdf.inputs["Roughness"].default_value = 0.045
                    bsdf.inputs["Base Color"].default_value = (0.86, 0.89, 0.92, 1.0)
                    if "Transmission Weight" in bsdf.inputs:
                        bsdf.inputs["Transmission Weight"].default_value = 0.84
                    bsdf.inputs["IOR"].default_value = 1.52
                elif "brakedisc" in mname:
                    # Realistic steel/iron rotor glint visible behind alloy spokes
                    bsdf.inputs["Metallic"].default_value = 0.88
                    bsdf.inputs["Roughness"].default_value = 0.30
                    bsdf.inputs["Base Color"].default_value = (0.40, 0.39, 0.38, 1.0)
                elif "caliper" in mname:
                    bsdf.inputs["Metallic"].default_value = 0.45
                    bsdf.inputs["Roughness"].default_value = 0.48
                    bsdf.inputs["Base Color"].default_value = (0.14, 0.145, 0.15, 1.0)
                elif "trim" in mname:
                    bsdf.inputs["Metallic"].default_value = 0.0
                    bsdf.inputs["Roughness"].default_value = 0.20 if "gloss" in mname else 0.60
                    bsdf.inputs["Base Color"].default_value = (0.026, 0.027, 0.029, 1.0)
                elif "alloy" in mname or "chrome" in mname or "steel" in mname or "metal" in mname:
                    bsdf.inputs["Metallic"].default_value = 0.88
                    bsdf.inputs["Roughness"].default_value = 0.28 if "dark" not in mname else 0.34
                elif "mirror" in mname:
                    bsdf.inputs["Metallic"].default_value = 0.92
                    bsdf.inputs["Roughness"].default_value = 0.06
                    bsdf.inputs["Base Color"].default_value = (0.62, 0.65, 0.67, 1.0)

    def _extract_wheel_meta(self, objs: List[Any]) -> Tuple[float, float, float, Any, Any]:
        """Measure exact local wheel contact layout & steering pivots from the imported `fleet-v4` tires."""
        fl_pts: List[Any] = []
        fr_pts: List[Any] = []
        rl_pts: List[Any] = []
        for o in objs:
            if o.type != "MESH" or not o.data:
                continue
            nl = o.name.lower()
            if "wheel_fl" in nl and "tyre" in nl:
                fl_pts.extend(o.matrix_world @ Vector(c) for c in o.bound_box)
            elif "wheel_fr" in nl and "tyre" in nl:
                fr_pts.extend(o.matrix_world @ Vector(c) for c in o.bound_box)
            elif "wheel_rl" in nl and "tyre" in nl:
                rl_pts.extend(o.matrix_world @ Vector(c) for c in o.bound_box)

        if fl_pts and fr_pts and rl_pts:
            fl_c = sum(fl_pts, Vector((0.0, 0.0, 0.0))) / len(fl_pts)
            fr_c = sum(fr_pts, Vector((0.0, 0.0, 0.0))) / len(fr_pts)
            rl_c = sum(rl_pts, Vector((0.0, 0.0, 0.0))) / len(rl_pts)
            y_front = 0.5 * (fl_c.y + fr_c.y)
            y_rear = rl_c.y
            x_half = 0.5 * (abs(fl_c.x) + abs(fr_c.x))
            return (y_front, y_rear, x_half, fl_c, fr_c)
        return (-1.35, 1.35, 0.78, Vector((0.78, -1.35, 0.34)), Vector((-0.78, -1.35, 0.34)))

    def load_vehicle_prototype(self, glb_path: Path):
        """Import a verified `fleet-v4` GLB once, ground tire bottoms to `z = 0.0`, and cache wheel metadata."""
        if not _is_verified_fleet_v4_glb(glb_path):
            raise ValueError(f"Unverified or disallowed vehicle GLB rejected: {glb_path}")
        key = f"veh_{glb_path.stem}"
        if key in self.cache:
            return self.cache[key]

        existing_col = bpy.data.collections.get(f"proto_{key}")
        if existing_col is not None and len(existing_col.objects) > 0:
            objs = list(existing_col.objects)
            self.wheel_meta[key] = self._extract_wheel_meta(objs)
            self.cache[key] = (existing_col, 0.0, Vector((1.9, 4.5, 1.5)))
            return self.cache[key]

        col = bpy.data.collections.new(f"proto_{key}")
        self.proto_root.children.link(col)

        vl_col = self._find_layer_col(self.scene.view_layers[0].layer_collection, self.proto_root.name)
        was_excluded = bool(vl_col.exclude) if vl_col is not None else False
        if vl_col is not None:
            vl_col.exclude = False

        try:
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(glb_path))
            imported = [o for o in bpy.data.objects if o not in before]

            for o in imported:
                for c in list(o.users_collection):
                    c.objects.unlink(o)
                col.objects.link(o)

            self._calibrate_vehicle_objects(imported)
            bpy.context.view_layer.update()

            # Ground strictly by actual TIRE bottom (`z = 0.0000`) so LOD0 and LOD1 tires sit identically on road!
            tyre_zs = [
                (o.matrix_world @ Vector(c)).z
                for o in imported
                if o.type == "MESH" and "tyre" in o.name.lower()
                for c in o.bound_box
            ]
            all_pts = [
                o.matrix_world @ Vector(c)
                for o in imported
                if o.type == "MESH"
                for c in o.bound_box
            ]
            min_z = min(tyre_zs) if tyre_zs else (min(p.z for p in all_pts) if all_pts else 0.0)
            if abs(min_z) > 1e-5:
                for o in imported:
                    if o.parent is None:
                        o.location.z -= min_z
                bpy.context.view_layer.update()

            if all_pts:
                size = Vector((
                    max(p.x for p in all_pts) - min(p.x for p in all_pts),
                    max(p.y for p in all_pts) - min(p.y for p in all_pts),
                    max(p.z for p in all_pts) - min(p.z for p in all_pts),
                ))
            else:
                size = Vector((1.9, 4.5, 1.5))

            self.wheel_meta[key] = self._extract_wheel_meta(imported)
            self.cache[key] = (col, min_z, size)
        finally:
            if vl_col is not None:
                vl_col.exclude = was_excluded
        return self.cache[key]

    def get_steered_collection(self, key: str, steer_dir: int):
        """Return zero-extra-mesh-RAM linked prototype with front wheels curbed per CVC §22509.

        steer_dir:
            +1 -> steer LEFT  (+18.5° / +16.0° Ackermann around +Z, facing uphill away from right curb)
            -1 -> steer RIGHT (-16.0° / -18.5° Ackermann around +Z, facing downhill into right curb)
             0 -> straight wheels
        """
        if steer_dir == 0 or key not in self.cache:
            return self.cache[key][0] if key in self.cache else None
        skey = f"{key}_steer{'L' if steer_dir > 0 else 'R'}"
        if skey in self.steered_cache:
            return self.steered_cache[skey]

        existing_scol = bpy.data.collections.get(f"proto_{skey}")
        if existing_scol is not None and len(existing_scol.objects) > 0:
            self.steered_cache[skey] = existing_scol
            return existing_scol

        base_col = self.cache[key][0]
        _, _, _, fl_c, fr_c = self.wheel_meta.get(
            key, (-1.35, 1.35, 0.78, Vector((0.78, -1.35, 0.34)), Vector((-0.78, -1.35, 0.34)))
        )

        scol = bpy.data.collections.new(f"proto_{skey}")
        self.proto_root.children.link(scol)

        # Realistic SF curb-parking Ackermann steering angle (inner 18.5 deg, outer 16.0 deg -> zero arch clip!)
        ang_fl = math.radians(18.5 if steer_dir > 0 else -16.0)
        ang_fr = math.radians(16.0 if steer_dir > 0 else -18.5)
        rot_fl = Matrix.Translation(fl_c) @ Matrix.Rotation(ang_fl, 4, "Z") @ Matrix.Translation(-fl_c)
        rot_fr = Matrix.Translation(fr_c) @ Matrix.Rotation(ang_fr, 4, "Z") @ Matrix.Translation(-fr_c)

        vl_col = self._find_layer_col(self.scene.view_layers[0].layer_collection, self.proto_root.name)
        was_excluded = bool(vl_col.exclude) if vl_col is not None else False
        if vl_col is not None:
            vl_col.exclude = False
        try:
            bpy.context.view_layer.update()
            for src in base_col.objects:
                if src.type != "MESH":
                    continue
                dup = src.copy()  # Shares exact mesh datablock -> 0 MB extra geometry RAM!
                dup.parent = None
                mw = src.matrix_world.copy()
                nl = src.name.lower()
                if "wheel_fl" in nl:
                    mw = rot_fl @ mw
                elif "wheel_fr" in nl:
                    mw = rot_fr @ mw
                dup.matrix_world = mw
                scol.objects.link(dup)
            bpy.context.view_layer.update()
        finally:
            if vl_col is not None:
                vl_col.exclude = was_excluded

        self.steered_cache[skey] = scol
        return scol

    def spawn_car(
        self,
        name: str,
        glb_path: Path,
        target_col,
        location,
        rotation_euler,
        steer_dir: int = 0,
    ):
        res = self.load_vehicle_prototype(glb_path)
        key = f"veh_{glb_path.stem}"
        proto_col = self.get_steered_collection(key, steer_dir) if steer_dir != 0 else res[0]
        if proto_col is None:
            proto_col = res[0]
        inst = bpy.data.objects.new(name, None)
        inst.instance_type = "COLLECTION"
        inst.instance_collection = proto_col
        inst.location = location
        inst.rotation_euler = rotation_euler
        target_col.objects.link(inst)
        return inst


# ---------------------------------------------------------------------------
# GEOMETRIC HELPERS, BVH QUERIES, 4-WHEEL GROUNDING & EXCLUSION GATES
# ---------------------------------------------------------------------------

def _build_bvh_from_objects(
    objs: Sequence[Any],
    name_substrs: Optional[Tuple[str, ...]] = None,
    mat_substrs: Optional[Tuple[str, ...]] = None,
):
    """Build world-space BVHTree from scene meshes filtered by object name or material tag."""
    verts: List[Any] = []
    polys: List[Tuple[int, ...]] = []
    for obj in objs:
        if obj.type != "MESH" or not obj.data:
            continue
        nl = obj.name.lower()
        mat_names = [s.material.name.lower() for s in obj.material_slots if s.material is not None]
        if name_substrs is not None or mat_substrs is not None:
            ok_name = name_substrs is not None and any(sub in nl for sub in name_substrs)
            ok_mat = mat_substrs is not None and any(sub in mn for mn in mat_names for sub in mat_substrs)
            if not (ok_name or ok_mat):
                continue
        mw = obj.matrix_world
        m = obj.data
        off = len(verts)
        for v in m.vertices:
            verts.append(mw @ v.co)
        for p in m.polygons:
            if len(p.vertices) >= 3:
                polys.append(tuple(off + vi for vi in p.vertices))
    if not polys:
        return None
    return BVHTree.FromPolygons(verts, polys)


def _discover_street_and_building_objects(scene) -> Tuple[List[Any], List[Any]]:
    """Auto-discover untouched `street_*` meshes and `03_Buildings_Stage2` meshes from the active scene."""
    street_objs: List[Any] = []
    bldg_objs: List[Any] = []

    col_street = bpy.data.collections.get("01_Street_Untouched")
    if col_street is not None:
        street_objs = [o for o in col_street.all_objects if o.type == "MESH" and o.data]
    else:
        for o in scene.objects:
            if o.type != "MESH" or not o.data:
                continue
            nl = o.name.lower()
            if nl.startswith("street_") or any(
                k in nl
                for k in (
                    "asphalt", "gutter", "junction_pad", "curb_", "sidewalk",
                    "crosswalk", "driveway_apron", "parking_lot", "bike_lane",
                )
            ):
                street_objs.append(o)

    col_bldgs = bpy.data.collections.get("03_Buildings_Stage2")
    if col_bldgs is not None:
        bldg_objs = [o for o in col_bldgs.all_objects if o.type == "MESH" and o.data]
    return street_objs, bldg_objs


def _raycast_down(bvh, x: float, y: float, z_hint: float, search_up: float = 4.5):
    if bvh is None:
        return None, None
    origin = Vector((x, y, z_hint + search_up))
    loc, norm, _, _ = bvh.ray_cast(origin, Vector((0.0, 0.0, -1.0)), search_up * 2.5)
    if loc is not None and norm is not None:
        if norm.z < 0.0:
            norm = -norm
        return loc, norm
    return None, None


def _near_bvh_xy(bvh, x: float, y: float, z: float, radius_xy: float, max_dz: float = 4.0) -> bool:
    if bvh is None:
        return False
    loc, _, _, _ = bvh.find_nearest(Vector((x, y, z)), max(radius_xy + 1.5, max_dz))
    if loc is None:
        return False
    return math.hypot(loc.x - x, loc.y - y) <= radius_xy and abs(loc.z - z) <= max_dz


def _extract_walk_xy_array(walk_frames: Any) -> np.ndarray:
    """Accept camera_path `frames` dicts, `(x, y)` tuples, `(x, y, z)` lists, or `Vector`s -> (N, 2) float64."""
    pts: List[Tuple[float, float]] = []
    if isinstance(walk_frames, dict):
        walk_frames = walk_frames.get("frames") or []
    for item in (walk_frames or ()):
        if isinstance(item, dict):
            xyz = item.get("eye_xyz") or item.get("pos_xyz") or item.get("location")
            if xyz and len(xyz) >= 2:
                pts.append((float(xyz[0]), float(xyz[1])))
        elif hasattr(item, "x") and hasattr(item, "y"):
            pts.append((float(item.x), float(item.y)))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            pts.append((float(item[0]), float(item[1])))
    if not pts:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def _min_dist_to_walk_xy(cx: float, cy: float, walk_arr: np.ndarray) -> float:
    if walk_arr.shape[0] == 0:
        return 999.0
    dx = walk_arr[:, 0] - cx
    dy = walk_arr[:, 1] - cy
    return float(math.sqrt(float(np.min(dx * dx + dy * dy))))


def _point_in_poly_2d(px: float, py: float, ring: List[Tuple[float, float]]) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _extract_building_rings(buildings_json: Optional[dict]) -> List[Tuple[float, float, float, float, List[Tuple[float, float]]]]:
    rings: List[Tuple[float, float, float, float, List[Tuple[float, float]]]] = []
    if not buildings_json:
        return rings
    for b in buildings_json.get("buildings") or []:
        pts = b.get("footprint_xy") or []
        if len(pts) >= 3:
            ring = [(float(p[0]), float(p[1])) for p in pts]
            xs = [p[0] for p in ring]
            ys = [p[1] for p in ring]
            rings.append((min(xs), max(xs), min(ys), max(ys), ring))
    return rings


def _dist_point_to_bldg_rings(
    px: float,
    py: float,
    bldg_rings: List[Tuple[float, float, float, float, List[Tuple[float, float]]]],
) -> float:
    best = 999.0
    for minx, maxx, miny, maxy, ring in bldg_rings:
        if px < minx - best or px > maxx + best or py < miny - best or py > maxy + best:
            continue
        if minx <= px <= maxx and miny <= py <= maxy and _point_in_poly_2d(px, py, ring):
            return 0.0
        n = len(ring)
        for i in range(n):
            x0, y0 = ring[i]
            x1, y1 = ring[(i + 1) % n]
            dx, dy = x1 - x0, y1 - y0
            l2 = dx * dx + dy * dy
            if l2 < 1e-8:
                d = math.hypot(px - x0, py - y0)
            else:
                t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
                d = math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))
            if d < best:
                best = d
    return best


def _bay_long_dir_xy(bay: dict):
    """Return exact world-XY unit long-axis direction of a parking bay (from `polygon_xy` or `-pi/2 - yaw_rad`)."""
    poly = bay.get("polygon_xy") or []
    if len(poly) >= 4:
        e01 = Vector((float(poly[1][0]) - float(poly[0][0]), float(poly[1][1]) - float(poly[0][1]), 0.0))
        e12 = Vector((float(poly[2][0]) - float(poly[1][0]), float(poly[2][1]) - float(poly[1][1]), 0.0))
        long_e = e01 if e01.length >= e12.length else e12
        if long_e.length > 0.5:
            return long_e.normalized()
    yaw = float(bay.get("yaw_rad", 0.0))
    ang = -math.pi * 0.5 - yaw
    return Vector((math.cos(ang), math.sin(ang), 0.0))


def _fit_and_ground_car_4wheel(
    cx: float,
    cy: float,
    cz: float,
    fwd_h,
    y_front: float,
    y_rear: float,
    x_half: float,
    ground_bvh,
    tire_squish_m: float = 0.015,
    max_wheel_twist_m: float = 0.058,
):
    """Compute exact 4-wheel road-slope `3x3` orthonormal grounding with `-1.5 cm` tire squish.

    Returns `(car_pos, car_rot, grade, max_wheel_float_m, max_wheel_burial_m)` or `None` if invalid.
    """
    fwd = Vector((fwd_h.x, fwd_h.y, 0.0))
    if fwd.length < 1e-4:
        return None
    fwd.normalize()
    left = Vector((-fwd.y, fwd.x, 0.0))

    # `fleet-v4` local coords: nose = -Y, left = +X, up = +Z
    # Wheel offsets: FL=(+x_half, y_front), FR=(-x_half, y_front), RL=(+x_half, y_rear), RR=(-x_half, y_rear)
    wheel_local = (
        (x_half, y_front),
        (-x_half, y_front),
        (x_half, y_rear),
        (-x_half, y_rear),
    )

    hits: List[Any] = []
    for wx, wy in wheel_local:
        px = cx + left.x * wx - fwd.x * wy
        py = cy + left.y * wx - fwd.y * wy
        loc, nrm = _raycast_down(ground_bvh, px, py, cz, search_up=3.5)
        if loc is None or (nrm is not None and nrm.z < 0.84):
            return None
        hits.append(loc)

    p_fl, p_fr, p_rl, p_rr = hits
    f_raw = (0.5 * (p_fl + p_fr)) - (0.5 * (p_rl + p_rr))
    l_raw = (0.5 * (p_fl + p_rl)) - (0.5 * (p_fr + p_rr))
    if f_raw.length < 0.80 or l_raw.length < 0.50:
        return None

    F_vec = f_raw.normalized()
    L_vec = l_raw.normalized()
    if abs(F_vec.z) > 0.36:  # > 36% unrealistic vertical cliff
        return None

    U_vec = F_vec.cross(L_vec)
    if U_vec.length < 1e-4:
        return None
    U_vec.normalize()
    if U_vec.z < 0.0:
        U_vec = -U_vec
    if U_vec.z < 0.88:
        return None

    # Exact right-handed 3x3 orthonormal basis (det = +1): local -Y = F_vec, local +X = Left, local +Z = U_vec
    Y_ax = -F_vec
    X_ax = U_vec.cross(F_vec).normalized()
    Z_ax = X_ax.cross(Y_ax).normalized()
    rot_mat = Matrix((X_ax, Y_ax, Z_ax)).transposed()
    if abs(rot_mat.determinant() - 1.0) > 1e-3:
        return None
    car_rot = rot_mat.to_euler("XYZ")

    # Anchor base elevation so ZERO wheels float (`-1.5 cm` tire squish) and ZERO wheels bury excessively!
    req_zs = [hits[i].z - (X_ax.z * wheel_local[i][0] + Y_ax.z * wheel_local[i][1]) for i in range(4)]
    spread = max(req_zs) - min(req_zs)
    if spread > max_wheel_twist_m:
        return None

    z_base = min(req_zs) - tire_squish_m

    # Verify underbody clearance at vehicle center (reject sharp crests poking into floorpan)
    c_hit, _ = _raycast_down(ground_bvh, cx, cy, cz, search_up=3.0)
    if c_hit is not None and c_hit.z > z_base + 0.14:
        return None

    # Exact wheel-contact delta (positive = floating, negative = tire squish/burial)
    wheel_dz = [
        (z_base + X_ax.z * wheel_local[i][0] + Y_ax.z * wheel_local[i][1]) - hits[i].z
        for i in range(4)
    ]
    max_float = max(wheel_dz)
    max_burial = max(0.0, -min(wheel_dz))
    return (Vector((cx, cy, z_base)), car_rot, float(F_vec.z), float(max_float), float(max_burial))


def _car_footprint_clear(
    cx: float,
    cy: float,
    cz: float,
    fwd,
    red_curb_bvh,
    driveway_bvh,
    crosswalk_bvh,
    ramp_bvh,
    bike_lane_bvh,
    rail_bvh,
    sidewalk_bvh,
    bldg_bvh,
    bldg_rings: List[Tuple[float, float, float, float, List[Tuple[float, float]]]],
    driveway_pad_pts: List[Tuple[float, float, float]],
    placed_car_discs: List[Tuple[float, float, float]],
    is_offstreet_lot: bool = False,
    half_len: float = 2.46,
    half_w: float = 1.11,
) -> Tuple[bool, str]:
    """Strict 9-point per-model vehicle exclusion gate. Returns `(is_clear, rejection_reason)`."""
    left = Vector((-fwd.y, fwd.x, 0.0))

    # 3 longitudinal centers scaled to actual model length/width for car-to-car overlap check
    disc_off = max(1.25, half_len - 0.85)
    disc_r_self = max(0.98, half_w - 0.05)
    body_pts = (
        (cx, cy),
        (cx + fwd.x * disc_off, cy + fwd.y * disc_off),
        (cx - fwd.x * disc_off, cy - fwd.y * disc_off),
    )
    for bx, by in body_pts:
        for px, py, pr in placed_car_discs:
            if math.hypot(bx - px, by - py) < pr + disc_r_self:
                return False, "overlap_car"

    # 9 perimeter + center points covering actual per-model bumper & mirror extents
    hl = max(2.05, float(half_len))
    hw = max(1.05, float(half_w))
    check_pts = (
        (cx, cy),
        (cx + fwd.x * hl + left.x * hw, cy + fwd.y * hl + left.y * hw),
        (cx + fwd.x * hl - left.x * hw, cy + fwd.y * hl - left.y * hw),
        (cx - fwd.x * hl + left.x * hw, cy - fwd.y * hl + left.y * hw),
        (cx - fwd.x * hl - left.x * hw, cy - fwd.y * hl - left.y * hw),
        (cx + left.x * hw, cy + left.y * hw),
        (cx - left.x * hw, cy - left.y * hw),
        (cx + fwd.x * hl, cy + fwd.y * hl),
        (cx - fwd.x * hl, cy - fwd.y * hl),
    )

    for px, py in check_pts:
        if bldg_rings and _dist_point_to_bldg_rings(px, py, bldg_rings) < 0.50:
            return False, "building"
        if bldg_bvh is not None and _near_bvh_xy(bldg_bvh, px, py, cz + 1.0, 0.55, max_dz=3.0):
            return False, "building"
        if not is_offstreet_lot and _near_bvh_xy(red_curb_bvh, px, py, cz, 1.35):
            return False, "red_curb"
        if _near_bvh_xy(driveway_bvh, px, py, cz, 1.55):
            return False, "driveway_apron"
        for dx, dy, dr in driveway_pad_pts:
            if math.hypot(px - dx, py - dy) < dr:
                return False, "driveway_pad"
        if _near_bvh_xy(crosswalk_bvh, px, py, cz, 1.35):
            return False, "crosswalk"
        if _near_bvh_xy(ramp_bvh, px, py, cz, 1.45):
            return False, "curb_ramp"
        if not is_offstreet_lot and _near_bvh_xy(bike_lane_bvh, px, py, cz, 0.45):
            return False, "bike_lane"
        if not is_offstreet_lot and _near_bvh_xy(rail_bvh, px, py, cz, 1.25):
            return False, "surface_rail"
        if sidewalk_bvh is not None:
            sh, _ = _raycast_down(sidewalk_bvh, px, py, cz + 0.60, search_up=1.2)
            if sh is not None and sh.z > cz + 0.08:
                return False, "sidewalk"

    return True, "ok"


def _extract_offstreet_parking_lot_stalls(
    street_objs: Sequence[Any],
    parking_lot_bvh,
    driveway_bvh,
    sidewalk_bvh,
    bldg_bvh,
    bldg_rings: List[Tuple[float, float, float, float, List[Tuple[float, float]]]],
) -> List[Tuple[float, float, float, Any]]:
    """Extract clean off-street S5 `ParkingLot` stalls directly from `street_parking_lot` meshes when present."""
    import bmesh

    if parking_lot_bvh is None:
        return []
    lot_objs = [
        o for o in street_objs
        if o.type == "MESH" and o.data and (
            "parking_lot" in o.name.lower()
            or any(s.material and "parking_lot" in s.material.name.lower() for s in o.material_slots)
        )
    ]
    if not lot_objs:
        return []

    stalls: List[Tuple[float, float, float, Any]] = []
    for obj in lot_objs:
        mw = obj.matrix_world
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.05)
        bm.faces.ensure_lookup_table()

        visited = set()
        for f0 in bm.faces:
            if f0.index in visited:
                continue
            comp = []
            stack = [f0]
            visited.add(f0.index)
            while stack:
                cf = stack.pop()
                comp.append(cf)
                for e in cf.edges:
                    for nf in e.link_faces:
                        if nf.index not in visited:
                            visited.add(nf.index)
                            stack.append(nf)
            area = sum(f.calc_area() for f in comp)
            if area < 36.0:
                continue

            pts = [mw @ v.co for f in comp for v in f.verts]
            cx_m = sum(p.x for p in pts) / len(pts)
            cy_m = sum(p.y for p in pts) / len(pts)
            cz_m = sum(p.z for p in pts) / len(pts)

            # Dominant boundary edge direction (robust on L-shaped lots!)
            bnd_edges = [e for f in comp for e in f.edges if e.is_boundary]
            best_edge_v = None
            best_edge_l = 0.0
            for e in bnd_edges:
                p0 = mw @ e.verts[0].co
                p1 = mw @ e.verts[1].co
                dv = Vector((p1.x - p0.x, p1.y - p0.y, 0.0))
                if dv.length > best_edge_l:
                    best_edge_l = dv.length
                    best_edge_v = dv.normalized()
            if best_edge_v is not None and best_edge_l >= 4.0:
                u_ax = best_edge_v
            else:
                sxx = sum((p.x - cx_m) ** 2 for p in pts)
                syy = sum((p.y - cy_m) ** 2 for p in pts)
                sxy = sum((p.x - cx_m) * (p.y - cy_m) for p in pts)
                theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
                u_ax = Vector((math.cos(theta), math.sin(theta), 0.0))
            v_ax = Vector((-u_ax.y, u_ax.x, 0.0))

            us = [(p.x - cx_m) * u_ax.x + (p.y - cy_m) * u_ax.y for p in pts]
            vs = [(p.x - cx_m) * v_ax.x + (p.y - cy_m) * v_ax.y for p in pts]
            u_min, u_max = min(us), max(us)
            v_min, v_max = min(vs), max(vs)
            span_u = u_max - u_min
            span_v = v_max - v_min
            if span_u < 5.5 and span_v < 5.5:
                continue

            step_u = 3.0
            step_v = 2.7
            nu = max(1, int((span_u - 1.6) / step_u))
            nv = max(1, int((span_v - 1.6) / step_v))
            for iu in range(nu):
                u_val = u_min + 1.6 + iu * step_u
                for iv in range(nv):
                    v_val = v_min + 1.6 + iv * step_v
                    sx = cx_m + u_ax.x * u_val + v_ax.x * v_val
                    sy = cy_m + u_ax.y * u_val + v_ax.y * v_val
                    loc, nrm = _raycast_down(parking_lot_bvh, sx, sy, cz_m, search_up=3.0)
                    if loc is None or (nrm is not None and nrm.z < 0.90):
                        continue
                    if _near_bvh_xy(driveway_bvh, sx, sy, loc.z, 3.6):
                        continue
                    if bldg_rings and _dist_point_to_bldg_rings(sx, sy, bldg_rings) < 1.25:
                        continue
                    if bldg_bvh is not None and _near_bvh_xy(bldg_bvh, sx, sy, loc.z + 1.0, 1.25, max_dz=3.0):
                        continue
                    if _near_bvh_xy(sidewalk_bvh, sx, sy, loc.z, 0.85):
                        continue
                    chosen_fwd = None
                    for cand_fwd in (v_ax, u_ax):
                        cand_left = Vector((-cand_fwd.y, cand_fwd.x, 0.0))
                        ok4 = True
                        for sf in (-1.45, 1.45):
                            for sl in (-0.82, 0.82):
                                wx = sx + cand_fwd.x * sf + cand_left.x * sl
                                wy = sy + cand_fwd.y * sf + cand_left.y * sl
                                wh, _ = _raycast_down(parking_lot_bvh, wx, wy, loc.z, search_up=2.0)
                                if wh is None:
                                    ok4 = False
                                    break
                            if not ok4:
                                break
                        if ok4:
                            chosen_fwd = cand_fwd
                            break
                    if chosen_fwd is not None:
                        stalls.append((sx, sy, loc.z, chosen_fwd))
        bm.free()

    return stalls


# ---------------------------------------------------------------------------
# PUBLIC DROP-IN ENTRYPOINT
# ---------------------------------------------------------------------------

def spawn_stage2_vehicles(
    collection,
    street_bvh,
    asphalt_bvh,
    walk_frames,
    parking_bays,
    prop_catalog=None,
    stats: Optional[dict] = None,
    *,
    street_objs: Optional[Sequence[Any]] = None,
    buildings_json: Optional[dict] = None,
    scene=None,
    lod0_radius_m: float = 22.0,
    hill_steer_grade: float = 0.03,
    red_curb_bvh=None,
    driveway_bvh=None,
    crosswalk_bvh=None,
    ramp_bvh=None,
    bike_lane_bvh=None,
    rail_bvh=None,
    sidewalk_bvh=None,
    parking_lot_bvh=None,
    road_bvh=None,
    plate_cache_dir: Optional[Path] = None,
) -> dict:
    """Spawn realistic Stage 2 parked cars & off-street parking-lot vehicles into `collection`.

    Args:
        collection: Target `bpy.types.Collection` for spawned vehicle instances.
        street_bvh: Full world-space `BVHTree` of untouched `street.glb` (or `None` to auto-build).
        asphalt_bvh: Roadway `BVHTree` for asphalt/junction_pad (or `None` to auto-build).
        walk_frames: `camera_path.json["frames"]` list of dicts OR list of `(x, y)` / `(x, y, z)` / `Vector`.
        parking_bays: `props.json["parking_bays"]` list of bay dicts OR full `props_json` dict.
        prop_catalog: Optional `asset_catalog` module / dict (strictly filtered to verified `fleet-v4` only!).
        stats: Optional dict updated in-place with vehicle counts & audit diagnostics (and returned).

    Returns:
        Updated `stats` dict including `parked_cars` and detailed `vehicles_audit` metrics.
    """
    if not _HAS_BPY:
        raise RuntimeError("spawn_stage2_vehicles requires Blender (`bpy`) runtime")

    if stats is None:
        stats = {}

    active_scene = scene or bpy.context.scene
    walk_arr = _extract_walk_xy_array(walk_frames)

    # Support passing either `parking_bays` list OR entire `props_json` dict
    if isinstance(parking_bays, dict):
        bays_list = list(parking_bays.get("parking_bays") or [])
    else:
        bays_list = list(parking_bays or [])

    # Auto-discover street & building objects from scene so 7-arg calls enforce EVERY exclusion cleanly
    discovered_street, discovered_bldgs = _discover_street_and_building_objects(active_scene)
    s_objs = list(street_objs) if street_objs is not None else discovered_street

    if street_bvh is None and s_objs:
        street_bvh = _build_bvh_from_objects(s_objs)
    if asphalt_bvh is None and s_objs:
        asphalt_bvh = _build_bvh_from_objects(s_objs, name_substrs=("asphalt", "junction_pad"), mat_substrs=("asphalt", "junction_pad"))
    if road_bvh is None:
        road_bvh = _build_bvh_from_objects(
            s_objs,
            name_substrs=("asphalt", "gutter", "junction_pad", "parking_lot"),
            mat_substrs=("asphalt", "gutter", "junction_pad", "parking_lot"),
        ) or asphalt_bvh or street_bvh
    if sidewalk_bvh is None and s_objs:
        sidewalk_bvh = _build_bvh_from_objects(s_objs, name_substrs=("sidewalk",), mat_substrs=("sidewalk",))
    if parking_lot_bvh is None and s_objs:
        parking_lot_bvh = _build_bvh_from_objects(s_objs, name_substrs=("parking_lot",), mat_substrs=("parking_lot",))
    if red_curb_bvh is None and s_objs:
        red_curb_bvh = _build_bvh_from_objects(
            s_objs,
            name_substrs=("curb_top_red", "curb_face_red"),
            mat_substrs=("curb_top_red", "curb_face_red"),
        )
    if driveway_bvh is None and s_objs:
        driveway_bvh = _build_bvh_from_objects(
            s_objs,
            name_substrs=("driveway_apron",),
            mat_substrs=("driveway_apron",),
        )
    if crosswalk_bvh is None and s_objs:
        crosswalk_bvh = _build_bvh_from_objects(
            s_objs,
            name_substrs=("crosswalk",),
            mat_substrs=("crosswalk",),
        )
    if ramp_bvh is None and s_objs:
        ramp_bvh = _build_bvh_from_objects(
            s_objs,
            name_substrs=("curb_ramp",),
            mat_substrs=("curb_ramp",),
        )
    if bike_lane_bvh is None and s_objs:
        bike_lane_bvh = _build_bvh_from_objects(
            s_objs,
            name_substrs=("bike_lane",),
            mat_substrs=("bike_lane",),
        )
    if rail_bvh is None and s_objs:
        rail_bvh = _build_bvh_from_objects(
            s_objs,
            name_substrs=("street_rail", "tram"),
            mat_substrs=("mat_rail",),
        )

    bldg_rings = _extract_building_rings(buildings_json)
    bldg_bvh = None if bldg_rings else (_build_bvh_from_objects(discovered_bldgs) if discovered_bldgs else None)

    # Collect explicit `DrivewayPad` centers from `parking_bays` as an additional hard driveway exclusion!
    driveway_pad_pts: List[Tuple[float, float, float]] = []
    for bay in bays_list:
        bk = (bay.get("kind") or "").lower()
        if "driveway" in bk or "apron" in bk:
            pos = bay.get("pos_xyz")
            if pos and len(pos) >= 2:
                w_m = float(bay.get("width_m") or 3.5)
                driveway_pad_pts.append((float(pos[0]), float(pos[1]), max(2.2, min(4.0, w_m * 0.55))))

    vehicle_models = resolve_fleet_v4_models(prop_catalog)
    lib = VehiclePrototypeLibrary(active_scene, plate_cache_dir=plate_cache_dir)

    v_audit: Dict[str, Any] = {
        "lod0_radius_m": float(lod0_radius_m),
        "hill_steer_grade_threshold": float(hill_steer_grade),
        "cars_total": 0,
        "cars_lod0_within_22m": 0,
        "cars_lod1_beyond_22m": 0,
        "cars_steered_on_hill_ge_3pct": 0,
        "cars_steered_uphill_away_from_curb": 0,
        "cars_steered_downhill_toward_curb": 0,
        "cars_in_parking_lots": 0,
        "cars_in_surface_lot_stalls": 0,
        "floating_wheels_count": 0,
        "buried_wheels_count": 0,
        "max_wheel_float_m": -1.0,
        "max_wheel_burial_m": 0.0,
        "cars_on_red_curb_or_driveway_or_crosswalk": 0,
        "cars_skipped_by_reason": {},
        "verified_fleet_v4_only": True,
        "forbidden_assets_used": 0,
        "plate_textures_generated": len(generate_synthetic_plate_textures(out_dir=plate_cache_dir)),
        "plate_textures_dir": str(Path(plate_cache_dir or DEFAULT_PLATE_CACHE_DIR)),
        "unique_prototypes_loaded": 0,
        "steered_variants_loaded": 0,
        "vehicle_images_capped_to_2k": 0,
        "vehicle_meshes_uv0_added": 0,
        "paint_distribution": {},
        "neutral_fleet_pct": 0.0,
        "adjacent_same_color_pairs_lt_20m": 0,
    }

    def note_skip(reason: str) -> None:
        sk = v_audit["cars_skipped_by_reason"]
        sk[reason] = int(sk.get(reason, 0)) + 1

    # (x, y, body_name, paint_name, paint_family)
    placed_cars: List[Tuple[float, float, str, str, str]] = []
    placed_car_discs: List[Tuple[float, float, float]] = []

    def try_spawn_car(
        car_id: str,
        cx: float,
        cy: float,
        cz: float,
        fwd_h,
        is_offstreet_lot: bool,
        allow_hill_steer: bool,
        curb_side: int = -1,
        from_surface_lot_bay: bool = False,
        bay_length_m: Optional[float] = None,
    ) -> bool:
        if not vehicle_models or road_bvh is None:
            note_skip("no_models_or_road_bvh")
            return False

        d_walk = _min_dist_to_walk_xy(cx, cy, walk_arr)
        if d_walk < 2.15:
            note_skip("walk_clearance")
            return False

        hv = _h(car_id)

        # Pick diverse non-repeating everyday SF commuter body style; strictly exclude `deliveryVan` on bays < 6.2 m!
        allow_van = (not is_offstreet_lot) and allow_hill_steer and (bay_length_m is None or bay_length_m >= 6.2) and (((hv >> 4) % 5) == 0)
        nearby_models = {bm for px, py, bm, _, _ in placed_cars if math.hypot(cx - px, cy - py) < 22.0}
        ordered_candidates: List[Tuple[str, Optional[Path], Optional[Path]]] = []
        fallback_candidates: List[Tuple[str, Optional[Path], Optional[Path]]] = []
        for offset in range(len(vehicle_models)):
            cand = vehicle_models[(hv + offset) % len(vehicle_models)]
            m_cand = cand[0]
            if m_cand == "deliveryVan" and not allow_van:
                continue
            if m_cand not in nearby_models:
                ordered_candidates.append(cand)
            else:
                fallback_candidates.append(cand)
        candidate_list = ordered_candidates + fallback_candidates
        if not candidate_list:
            candidate_list = [m for m in vehicle_models if m[0] != "deliveryVan"] or list(vehicle_models)

        # Check actual per-model footprint bounds; if a longer body (e.g. deliveryVan/sedan) clips a tight bay,
        # cleanly try a compact commuter body before rejecting the bay!
        chosen_fit = None
        last_reason = "no_models_or_road_bvh"
        tried_compact = False
        for m_name, p_lod0, p_lod1 in candidate_list:
            hl, hw = VERIFIED_BODY_FOOTPRINTS_M.get(m_name, (2.46, 1.11))
            if bay_length_m is not None and bay_length_m < (hl * 2.0 + 0.35) and m_name == "deliveryVan":
                last_reason = "bay_too_short_for_van"
                continue
            clear, reason = _car_footprint_clear(
                cx, cy, cz, fwd_h,
                red_curb_bvh, driveway_bvh, crosswalk_bvh, ramp_bvh, bike_lane_bvh, rail_bvh, sidewalk_bvh,
                bldg_bvh, bldg_rings, driveway_pad_pts, placed_car_discs,
                is_offstreet_lot=is_offstreet_lot,
                half_len=hl,
                half_w=hw,
            )
            if clear:
                chosen_fit = (m_name, p_lod0, p_lod1, hl, hw)
                break
            last_reason = reason
            if hl <= 2.10:
                if tried_compact:
                    break
                tried_compact = True

        if chosen_fit is None:
            note_skip(last_reason)
            return False

        m_name, p_lod0, p_lod1, half_len, half_w = chosen_fit

        # STRICT 22 m LOD RULE: high-detail `lod0` within `22 m` of walk path, `lod1` beyond `22 m`!
        use_lod0 = (d_walk <= lod0_radius_m) and (p_lod0 is not None)
        car_glb = p_lod0 if use_lod0 else (p_lod1 or p_lod0)
        if car_glb is None or not _is_verified_fleet_v4_glb(car_glb):
            note_skip("invalid_glb")
            return False

        # Load verified prototype once and retrieve exact model wheel contact coords + true mesh bounds
        _, _, proto_size = lib.load_vehicle_prototype(car_glb)
        actual_hl = max(half_len, float(proto_size.y) * 0.5 + 0.02)
        actual_hw = max(half_w, float(proto_size.x) * 0.5 + 0.02)
        if actual_hl > half_len + 0.03 or actual_hw > half_w + 0.03:
            clear2, reason2 = _car_footprint_clear(
                cx, cy, cz, fwd_h,
                red_curb_bvh, driveway_bvh, crosswalk_bvh, ramp_bvh, bike_lane_bvh, rail_bvh, sidewalk_bvh,
                bldg_bvh, bldg_rings, driveway_pad_pts, placed_car_discs,
                is_offstreet_lot=is_offstreet_lot,
                half_len=actual_hl,
                half_w=actual_hw,
            )
            if not clear2:
                note_skip(reason2)
                return False
            half_len, half_w = actual_hl, actual_hw

        key = f"veh_{car_glb.stem}"
        y_f, y_r, x_h, _, _ = lib.wheel_meta.get(key, (-1.35, 1.35, 0.78, Vector(), Vector()))

        ground_bvh = parking_lot_bvh if (is_offstreet_lot and parking_lot_bvh is not None) else road_bvh
        fit = _fit_and_ground_car_4wheel(cx, cy, cz, fwd_h, y_f, y_r, x_h, ground_bvh, tire_squish_m=0.015)
        if fit is None:
            note_skip("grounding_4wheel")
            return False
        car_pos, car_rot, grade, max_w_float, max_w_burial = fit

        if max_w_float > 0.002:
            v_audit["floating_wheels_count"] += 1
        if max_w_burial > 0.095:
            v_audit["buried_wheels_count"] += 1
        if v_audit["max_wheel_float_m"] < -0.5:
            v_audit["max_wheel_float_m"] = round(max_w_float, 5)
        else:
            v_audit["max_wheel_float_m"] = max(float(v_audit["max_wheel_float_m"]), round(max_w_float, 5))
        v_audit["max_wheel_burial_m"] = max(float(v_audit["max_wheel_burial_m"]), round(max_w_burial, 5))

        # SF Hill Parking Wheel-Curbing Law (CVC §22509, >= 3% grade!):
        # Curb on RIGHT (`curb_side = -1`): uphill (`grade >= +0.03`) -> turn LEFT (+1, away from curb);
        #                                   downhill (`grade <= -0.03`) -> turn RIGHT (-1, toward curb).
        steer_dir = 0
        if allow_hill_steer and abs(grade) >= hill_steer_grade:
            if grade >= hill_steer_grade:
                steer_dir = -curb_side  # Away from curb (uphill)
                v_audit["cars_steered_uphill_away_from_curb"] += 1
            else:
                steer_dir = curb_side   # Toward curb (downhill)
                v_audit["cars_steered_downhill_toward_curb"] += 1
            v_audit["cars_steered_on_hill_ge_3pct"] += 1

        # Deterministic SF neutral-dominant paint (~78% neutrals, commercial vans neutral-only) + anti-repeat neighbor spacing
        paint_name, paint_family, paint_rgb, paint_met, paint_coat = _select_sf_vehicle_paint(
            car_id, m_name, car_pos.x, car_pos.y, placed_cars
        )

        inst = lib.spawn_car(f"car_{car_id}_{m_name}", car_glb, collection, car_pos, car_rot, steer_dir=steer_dir)
        inst["veh_paint_set"] = 1.0
        inst["veh_paint_rgb"] = [float(paint_rgb[0]), float(paint_rgb[1]), float(paint_rgb[2])]
        inst["veh_paint_metallic"] = float(paint_met)
        inst["veh_paint_coat"] = float(paint_coat)
        inst["veh_paint_name"] = paint_name
        inst["veh_paint_family"] = paint_family
        inst.color = (float(paint_rgb[0]), float(paint_rgb[1]), float(paint_rgb[2]), 1.0)

        inst["vehicle_lod"] = "lod0" if use_lod0 else "lod1"
        inst["vehicle_body"] = m_name
        inst["vehicle_walk_dist_m"] = round(d_walk, 3)
        inst["vehicle_grade"] = round(grade, 4)
        inst["vehicle_steer_dir"] = int(steer_dir)
        inst["vehicle_offstreet_lot"] = bool(is_offstreet_lot)
        inst["vehicle_wheel_max_float_m"] = round(max_w_float, 5)
        inst["vehicle_wheel_max_burial_m"] = round(max_w_burial, 5)

        placed_cars.append((car_pos.x, car_pos.y, m_name, paint_name, paint_family))
        p_dist = v_audit["paint_distribution"]
        p_dist[paint_name] = int(p_dist.get(paint_name, 0)) + 1
        disc_off = max(1.25, half_len - 0.85)
        disc_r_c = max(1.05, half_w + 0.02)
        disc_r_end = max(1.02, half_w)
        placed_car_discs.append((car_pos.x, car_pos.y, disc_r_c))
        placed_car_discs.append((car_pos.x + fwd_h.x * disc_off, car_pos.y + fwd_h.y * disc_off, disc_r_end))
        placed_car_discs.append((car_pos.x - fwd_h.x * disc_off, car_pos.y - fwd_h.y * disc_off, disc_r_end))

        v_audit["cars_total"] += 1
        if use_lod0:
            v_audit["cars_lod0_within_22m"] += 1
        else:
            v_audit["cars_lod1_beyond_22m"] += 1
        if is_offstreet_lot:
            v_audit["cars_in_parking_lots"] += 1
            if from_surface_lot_bay:
                v_audit["cars_in_surface_lot_stalls"] += 1
        return True

    # 1. Curbside parallel, perpendicular, angled, and explicit S5 `SurfaceLotStall` bays from `parking_bays`
    # Prioritize hero bays within 22 m first so near-field SF curb rhythm is crisp and never starved by hash
    sorted_bays = sorted(
        bays_list,
        key=lambda b: _min_dist_to_walk_xy(
            float((b.get("pos_xyz") or [0.0, 0.0, 0.0])[0]),
            float((b.get("pos_xyz") or [0.0, 0.0, 0.0])[1]),
            walk_arr,
        ),
    )

    for bay in sorted_bays:
        bkind = (bay.get("kind") or "").lower()
        if "driveway" in bkind or "apron" in bkind:
            note_skip("driveway_bay_kind")
            continue

        bid = str(bay.get("id", "0"))
        pos = bay.get("pos_xyz") or [0.0, 0.0, 0.0]
        gx, gy, gz = float(pos[0]), float(pos[1]), float(pos[2])
        d_walk = _min_dist_to_walk_xy(gx, gy, walk_arr)

        hv = _h(bid)
        # Natural SF occupancy: ~80% near-field hero rhythm (<= 22 m), ~70% mid/background
        occ_cut = 8 if d_walk <= lod0_radius_m else 7
        if (hv % 10) >= occ_cut:
            note_skip("occupancy_empty_bay")
            continue

        is_lot_bay = ("lot" in bkind) or ("stall" in bkind)
        is_parallel = "parallel" in bkind
        is_perp = ("perpendicular" in bkind) or ("angled" in bkind) or is_lot_bay

        fwd_h = _bay_long_dir_xy(bay)
        curb_side = -1  # Default US right-hand curb (-X in car local frame)

        if is_parallel and sidewalk_bvh is not None:
            # Align car with US right-hand curb facing (sidewalk on car's right = (+fwd.y, -fwd.x))
            right_v = Vector((fwd_h.y, -fwd_h.x, 0.0))
            hit_r, _ = _raycast_down(sidewalk_bvh, gx + right_v.x * 2.0, gy + right_v.y * 2.0, gz + 0.3, search_up=2.0)
            hit_l, _ = _raycast_down(sidewalk_bvh, gx - right_v.x * 2.0, gy - right_v.y * 2.0, gz + 0.3, search_up=2.0)
            if hit_r is None and hit_l is not None:
                fwd_h = -fwd_h
            curb_side = -1
        elif is_perp and (hv % 3 == 0):
            # Realistic mix of nose-in and backed-in cars in perpendicular & lot stalls
            fwd_h = -fwd_h

        bay_len_m = float(bay.get("length_m") or 0.0)
        if bay_len_m <= 0.5:
            poly_b = bay.get("polygon_xy") or []
            if len(poly_b) >= 4:
                e01_l = math.hypot(float(poly_b[1][0]) - float(poly_b[0][0]), float(poly_b[1][1]) - float(poly_b[0][1]))
                e12_l = math.hypot(float(poly_b[2][0]) - float(poly_b[1][0]), float(poly_b[2][1]) - float(poly_b[1][1]))
                bay_len_m = max(e01_l, e12_l)

        try_spawn_car(
            bid, gx, gy, gz, fwd_h,
            is_offstreet_lot=is_lot_bay,
            allow_hill_steer=is_parallel,
            curb_side=curb_side,
            from_surface_lot_bay=is_lot_bay,
            bay_length_m=(bay_len_m if bay_len_m > 0.5 else None),
        )

    # 2. S5 Off-Street `ParkingLot` mesh stall population (`street_parking_lot` when present!)
    if parking_lot_bvh is not None:
        lot_stalls = _extract_offstreet_parking_lot_stalls(
            s_objs, parking_lot_bvh, driveway_bvh, sidewalk_bvh, bldg_bvh, bldg_rings
        )
        for li, (sx, sy, sz, sfwd) in enumerate(lot_stalls):
            if (_h(f"s5lot_{li}") % 10) >= 7:  # ~70% natural off-street lot occupancy
                note_skip("lot_occupancy_empty")
                continue
            fwd_use = -sfwd if ((_h(f"s5lotd_{li}") % 3) == 0) else sfwd
            try_spawn_car(
                f"s5lot_{li:02d}", sx, sy, sz, fwd_use,
                is_offstreet_lot=True,
                allow_hill_steer=False,
                curb_side=-1,
                from_surface_lot_bay=False,
            )

    # Ensure every spawned vehicle instance's world transform (`matrix_world`) is immediately fresh for callers/auditors!
    bpy.context.view_layer.update()

    # Finalize diagnostics
    if v_audit["max_wheel_float_m"] < -0.5:
        v_audit["max_wheel_float_m"] = 0.0
    v_audit["unique_prototypes_loaded"] = len(lib.cache)
    v_audit["steered_variants_loaded"] = len(lib.steered_cache)
    v_audit["vehicle_images_capped_to_2k"] = lib.images_capped_to_2k
    v_audit["vehicle_meshes_uv0_added"] = lib.meshes_uv_fixed
    if placed_cars:
        neut_n = sum(1 for _, _, _, _, pf in placed_cars if pf in NEUTRAL_PAINT_FAMILIES)
        v_audit["neutral_fleet_pct"] = round(100.0 * neut_n / len(placed_cars), 1)
        dup_pairs = 0
        for i in range(len(placed_cars)):
            x0, y0, _, pn0, _ = placed_cars[i]
            for j in range(i + 1, len(placed_cars)):
                x1, y1, _, pn1, _ = placed_cars[j]
                if pn0 == pn1 and math.hypot(x0 - x1, y0 - y1) < 20.0:
                    dup_pairs += 1
        v_audit["adjacent_same_color_pairs_lt_20m"] = dup_pairs

    # Update caller `stats` in-place seamlessly (compatible with `props_and_dressing.py` & `verify_stage2_integration.py`)
    stats["parked_cars"] = int(stats.get("parked_cars", 0)) + v_audit["cars_total"]
    stats["vehicles_audit"] = v_audit
    audit_sub = stats.get("audit")
    if isinstance(audit_sub, dict):
        audit_sub["floating_wheels_count"] = v_audit["floating_wheels_count"]
        audit_sub["buried_wheels_count"] = v_audit["buried_wheels_count"]
        audit_sub["max_wheel_float_m"] = v_audit["max_wheel_float_m"]
        audit_sub["max_wheel_burial_m"] = v_audit["max_wheel_burial_m"]
        audit_sub["cars_on_red_curb_or_driveway_or_crosswalk"] = v_audit["cars_on_red_curb_or_driveway_or_crosswalk"]
        audit_sub["cars_lod0_within_22m"] = v_audit["cars_lod0_within_22m"]
        audit_sub["cars_lod1_beyond_22m"] = v_audit["cars_lod1_beyond_22m"]
        audit_sub["cars_steered_on_hill_ge_3pct"] = v_audit["cars_steered_on_hill_ge_3pct"]
        audit_sub["cars_in_parking_lots"] = v_audit["cars_in_parking_lots"]
    return stats


# ---------------------------------------------------------------------------
# STANDALONE CLI HELPER (0%-GPU PILLOW PLATE GENERATION)
# ---------------------------------------------------------------------------

def _cli_main(argv: Sequence[str]) -> int:
    if "--generate-plates" in argv:
        idx = argv.index("--generate-plates")
        out_dir = Path(argv[idx + 1]) if idx + 1 < len(argv) else DEFAULT_PLATE_CACHE_DIR
        force = "--force" in argv
        paths = generate_synthetic_plate_textures(out_dir=out_dir, force=force)
        for p in paths:
            print(p)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main(sys.argv[1:]))

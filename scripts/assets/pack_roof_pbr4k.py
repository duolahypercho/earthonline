#!/usr/bin/env python3
"""Pack 4K Comfy Tatami PBR roof maps into the engine's uv4k JPEG triplets.

Inputs (off-repository, git-ignored under `external/`):
  - `external/roof-plates/<set>.webp`: AI-generated top-down roof plates
    (opencode/muse-image-2.0), saved by the `/z-stack:pbr 4k` workflow.
  - `external/roof-pbr4k-out/<set>/textures/{basecolor,height,normal,roughness,ao}.png`:
    Comfy Tatami (ComfyUI) PBR estimation at 2048 px, then 4x-UltraSharp
    tiled 4x super-resolution + Lanczos to 4096 px (per the pbr skill 4k tier).

Outputs (tracked):
  - `public/assets/roofs/textures/<set>_{albedo,normal,orm,height}.jpg` at 4096 x 4096
      albedo: sRGB JPEG 4:4:4
      normal: OpenGL +Y tangent-space JPEG 4:4:4
      orm:    R=AO, G=roughness, B=metalness JPEG 4:4:4
      height: grayscale-in-RGB JPEG 4:4:4 (0 = deepest, 1 = highest; POM/depth)
  - `public/assets/roofs/roof-pbr4k.provenance.json`

All PBR maps are edge-wrapped in a narrow band (3%) so they tile cleanly on the
engine's roof UVs; normals are renormalised after blending. Roughness is
calibrated from Tatami's prediction into each material's physical range so the
engine can consume absolute PBR values.

Usage:
  uv run --with pillow --with numpy python3 scripts/assets/pack_roof_pbr4k.py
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
DEFAULT_PLATES = REPO_ROOT / "external/roof-plates"
DEFAULT_PBR_DIR = REPO_ROOT / "external/roof-pbr4k-out"

SOURCE_SETS = {
    "composition-shingle": {
        "plate": "composition-shingle.webp",
        "material_key": "roof-pbr/composition-shingle",
        "tile_m": 1.2,
        "fallback_rough_u8": 160,
        "fallback_metal_u8": 0,
        "metal_u8": 0,
        "rough_range": [0.78, 0.96],
    },
    "standing-seam-metal": {
        "plate": "standing-seam-metal.webp",
        "material_key": "roof-pbr/standing-seam-metal",
        "tile_m": 1.8,
        "fallback_rough_u8": 150,
        "fallback_metal_u8": 0,
        "metal_u8": 0,
        "rough_range": [0.28, 0.58],
    },
    "membrane-roof": {
        "plate": "membrane-roof.webp",
        "material_key": "roof-pbr/membrane-roof",
        "tile_m": 4.0,
        "fallback_rough_u8": 150,
        "fallback_metal_u8": 0,
        "metal_u8": 0,
        "rough_range": [0.58, 0.88],
    },
    "clay-tile": {
        "plate": "clay-tile.webp",
        "material_key": "roof-pbr/clay-tile",
        "tile_m": 2.2,
        "fallback_rough_u8": 145,
        "fallback_metal_u8": 0,
        "metal_u8": 0,
        "rough_range": [0.68, 0.94],
    },
}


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


def make_seamless_axis(arr: np.ndarray, axis: int, band_frac: float = 0.03, wrap_other: bool = True) -> np.ndarray:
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


def wrap_edges(arr: np.ndarray) -> np.ndarray:
    arr = make_seamless_axis(arr, axis=1, band_frac=0.03, wrap_other=True)
    arr = make_seamless_axis(arr, axis=0, band_frac=0.03, wrap_other=True)
    return arr


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def calibrate_linear_albedo(srgb_f32: np.ndarray, lo: float = 0.03, hi: float = 0.85) -> np.ndarray:
    lin = srgb_to_linear(srgb_f32)
    knee_lo = lo + 0.025
    below = lin < knee_lo
    lin = np.where(below, lo + (knee_lo - lo) * np.tanh(np.maximum(lin, 0.0) / max(knee_lo, 1e-6)) / np.tanh(1.0), lin)
    knee_hi = hi - 0.06
    above = lin > knee_hi
    excess = np.maximum(lin - knee_hi, 0.0)
    lin = np.where(above, knee_hi + (hi - knee_hi) * np.tanh(excess / max(1.0 - knee_hi, 1e-6)), lin)
    return linear_to_srgb(np.clip(lin, lo, hi).astype(np.float32)).astype(np.float32)


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        if im.size != (TARGET_RES, TARGET_RES):
            raise ValueError(f"{path}: expected {TARGET_RES}x{TARGET_RES}, got {im.size}")
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def load_l(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        if im.size != (TARGET_RES, TARGET_RES):
            raise ValueError(f"{path}: expected {TARGET_RES}x{TARGET_RES}, got {im.size}")
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    return arr[..., None]


def load_height(path: Path) -> np.ndarray:
    """Load the 16-bit Tatami height map, stretch 0.5..99.5 percentiles to 0..1."""
    with Image.open(path) as im:
        if im.size != (TARGET_RES, TARGET_RES):
            raise ValueError(f"{path}: expected {TARGET_RES}x{TARGET_RES}, got {im.size}")
        if im.mode in ("I;16", "I;16B", "I"):
            raw = np.asarray(im, dtype=np.float32)
            arr = raw / 65535.0
        else:
            arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    lo, hi = np.percentile(arr, [0.5, 99.5])
    arr = np.clip((arr - float(lo)) / max(float(hi - lo), 1e-4), 0.0, 1.0)
    return arr[..., None].astype(np.float32)


def save_jpg(arr: np.ndarray, path: Path, quality: int) -> tuple[str, int]:
    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8, mode="RGB").save(
        path, format="JPEG", quality=quality, subsampling=0, progressive=False, optimize=True
    )
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), len(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack 4K Tatami PBR roof maps into uv4k JPEG triplets.")
    parser.add_argument("--plates-dir", type=Path, default=DEFAULT_PLATES)
    parser.add_argument("--pbr-dir", type=Path, default=DEFAULT_PBR_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    tex_dir = args.out_dir / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    source_desc = (
        "AI-generated top-down roof plates (opencode/muse-image-2.0) -> Comfy Tatami PBR estimation "
        "(pbr skill /z-stack:pbr 4k; 2048 px) -> 4x-UltraSharp 4096 px upscale -> seamless edge wrap "
        "+ ORM pack (scripts/assets/pack_roof_pbr4k.py)"
    )
    licence = "Owner-held AI-generated asset (not a scanned CC0 set); see THIRD_PARTY_NOTICES.md"
    generated_by = "scripts/assets/pack_roof_pbr4k.py"
    provenance_sets = []

    for name, cfg in SOURCE_SETS.items():
        plate_path = args.plates_dir / cfg["plate"]
        pbr_tex = args.pbr_dir / name / "textures"
        if not plate_path.is_file():
            raise FileNotFoundError(f"Missing source plate: {plate_path}")
        plate_bytes = plate_path.read_bytes()
        plate_sha = hashlib.sha256(plate_bytes).hexdigest()
        with Image.open(plate_path) as pim:
            plate_w, plate_h = pim.size
        for role in ("basecolor", "height", "normal", "roughness", "ao"):
            if not (pbr_tex / f"{role}.png").is_file():
                raise FileNotFoundError(f"Missing PBR map: {pbr_tex / (role + '.png')}")

        # basecolor (sRGB), calibrated into a physical dielectric linear reflectance range.
        albedo = calibrate_linear_albedo(wrap_edges(load_rgb(pbr_tex / "basecolor.png")))
        # normal (OpenGL +Y); renorm after edge wrap
        nrm = wrap_edges(load_rgb(pbr_tex / "normal.png"))
        vec = nrm * 2.0 - 1.0
        vec[..., 2] = np.maximum(vec[..., 2], 1e-3)
        vec /= np.maximum(np.linalg.norm(vec, axis=-1, keepdims=True), 1e-6)
        nrm = np.clip(vec * 0.5 + 0.5, 0.0, 1.0)
        # roughness / AO, packed into ORM [R=AO, G=roughness, B=metalness]
        rough = wrap_edges(load_l(pbr_tex / "roughness.png"))
        # Calibrate Tatami's predicted roughness into the material's physical range so the
        # engine can use absolute PBR roughness instead of a kit-relative scale.
        r_p2, r_p98 = np.percentile(rough, [2.0, 98.0])
        rough = np.clip((rough - r_p2) / max(float(r_p98 - r_p2), 1e-4), 0.0, 1.0)
        r_lo, r_hi = cfg["rough_range"]
        rough = (r_lo + (r_hi - r_lo) * rough).astype(np.float32)
        ao = wrap_edges(load_l(pbr_tex / "ao.png"))
        metal = np.full_like(rough, cfg["metal_u8"] / 255.0)
        orm = np.concatenate([ao, rough, metal], axis=-1)
        # 16-bit Tatami height -> 8-bit depth map (RHM B channel in the uv4k BC7 cook).
        height = wrap_edges(load_height(pbr_tex / "height.png"))
        height_rgb = np.repeat(height, 3, axis=-1)

        # diagnostics
        sx = float(np.abs(orm[:, 0] - orm[:, -1]).mean())
        ax = float(np.abs(orm[:, 100] - orm[:, 101]).mean())
        sy = float(np.abs(orm[0, :] - orm[-1, :]).mean())
        ay = float(np.abs(orm[100, :] - orm[101, :]).mean())
        lin_alb = np.where(
            albedo <= 0.04045, albedo / 12.92, ((albedo + 0.055) / 1.055) ** 2.4
        )
        print(
            f"[{name}] albedo lin=[{lin_alb.min():.3f}, {lin_alb.mean():.3f}, {lin_alb.max():.3f}] "
            f"AO=[{ao.min():.2f},{ao.mean():.2f},{ao.max():.2f}] "
            f"R=[{rough.min():.2f},{rough.mean():.2f},{rough.max():.2f}] "
            f"M={cfg['metal_u8']} H=[{height.min():.2f},{height.mean():.2f},{height.max():.2f}] "
            f"seam=({sx:.4f}/{ax:.4f}, {sy:.4f}/{ay:.4f})"
        )

        entry_maps = {}
        for role, arr, quality in (("albedo", albedo, 92), ("normal", nrm, 92), ("orm", orm, 91), ("height", height_rgb, 92)):
            out_path = tex_dir / f"{name}_{role}.jpg"
            sha, nbytes = save_jpg(arr, out_path, quality)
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
                "generator_tool": "opencode/muse-image-2.0 + Comfy Tatami + 4x-UltraSharp",
                "plate_file": f"external/roof-plates/{cfg['plate']}",
                "plate_sha256": plate_sha,
                "plate_width": plate_w,
                "plate_height": plate_h,
                "pbr_tier": "4k",
                "pbr_base_resolution": 2048,
                "pbr_upscaler": "4x-UltraSharp",
                "tile_m": cfg["tile_m"],
                "tile_x": True,
                "tile_y": True,
                "roughness_physical_range": cfg["rough_range"],
                "fallback_rough_u8": cfg["fallback_rough_u8"],
                "fallback_metal_u8": cfg["fallback_metal_u8"],
                "albedo": entry_maps["albedo"],
                "normal": entry_maps["normal"],
                "orm": entry_maps["orm"],
                "height": entry_maps["height"],
            }
        )

    prov = {
        "schema": "eo-roof-pbr4k-provenance-v1",
        "ai_generated": True,
        "generator_tool": "opencode/muse-image-2.0 + Comfy Tatami + 4x-UltraSharp",
        "pbr_pipeline": {
            "skill": "z-stack:pbr",
            "command_tier": "4k",
            "estimator": "Comfy Tatami LoRA set (ComfyUI, 2048 px)",
            "upscaler": "4x-UltraSharp tiled 4x + Lanczos (4096 px)",
            "postprocess": "seamless edge wrap + OpenGL normal renormalize + physical roughness calibration + ORM pack + 16-bit height to 8-bit depth",
        },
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

#!/usr/bin/env python3
"""Build seamless 4096x4096 patchy-sward PBR texture sets (albedo, OpenGL +Y normal, ORM).

Generates two complementary 4K tileable urban-park turf PBR sets for `--clump-sward`:
  1. `clump-sward-lush` (~78% dense olive-green grass clumps & broadleaf weeds, ~14% woven
     dry straw & dark root thatch, ~8% scattered bare sandy-loam pockets)
  2. `clump-sward-worn` (~56% patchy grass tufts & rosettes, ~24% dry straw/thatch,
     ~20% irregular gritty compacted sandy-loam soil openings)

Each 4096x4096 tile quilts two distinct photographic top-down plates across four uniquely
oriented 2048x2048 quadrants with domain-warped toroidal seam blending (mathematically
periodic across all four borders), gentle periodic macro luminance equalization, multi-scale
botanical/mineral heightfield extraction, OpenGL +Y tangent-space normal synthesis, and
substrate-calibrated ORM packing (R = AO, G = roughness, B = metalness = 0).

Outputs live under `public/assets/ground/clump-sward/` alongside a SHA-256 provenance manifest
verified at runtime by `eo-app`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from PIL import Image, ImageChops, ImageFile, ImageFilter, ImageMath

ImageFile.MAXBLOCK = 64 * 1024 * 1024


SIZE = 4096
HALF = SIZE // 2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def periodic_pad(im: Image.Image, pad: int) -> Image.Image:
    """Wrap-pad an image by `pad` pixels on every side for exact toroidal filtering."""
    w, h = im.size
    out = Image.new(im.mode, (w + 2 * pad, h + 2 * pad))
    # Tile 3x3 minimal strips around the center.
    out.paste(im, (pad, pad))
    # Left / right strips
    out.paste(im.crop((w - pad, 0, w, h)), (0, pad))
    out.paste(im.crop((0, 0, pad, h)), (pad + w, pad))
    # Top / bottom strips (copying from already-padded horizontal span covers corners too)
    out.paste(out.crop((0, pad + h - pad, w + 2 * pad, pad + h)), (0, 0))
    out.paste(out.crop((0, pad, w + 2 * pad, 2 * pad)), (0, pad + h))
    return out


def periodic_blur(im: Image.Image, radius: float, unit_range: bool = True) -> Image.Image:
    pad = max(4, min(im.width // 2 - 1, int(math.ceil(radius * 3.0))))
    if im.mode == "F":
        if unit_range:
            src_l = to_u8(im)
        else:
            src_l = f_eval("min(max(a + 0.5, 0.0), 255.0)", a=im).convert("L")
        padded = periodic_pad(src_l, pad)
        blurred = padded.filter(ImageFilter.GaussianBlur(radius=radius)).crop((pad, pad, pad + im.width, pad + im.height))
        if unit_range:
            return f_eval("a / 255.0", a=blurred.convert("F"))
        return blurred.convert("F")
    padded = periodic_pad(im, pad)
    blurred = padded.filter(ImageFilter.GaussianBlur(radius=radius))
    return blurred.crop((pad, pad, pad + im.width, pad + im.height))


def f_eval(expr: str, **imgs: Image.Image) -> Image.Image:
    return ImageMath.unsafe_eval(expr, **imgs).convert("F")


def clamp01(im: Image.Image) -> Image.Image:
    return f_eval("min(max(a, 0.0), 1.0)", a=im)


def to_u8(im: Image.Image) -> Image.Image:
    return f_eval("min(max(a * 255.0 + 0.5, 0.0), 255.0)", a=im).convert("L")


def make_organic_seam_mask(size: int, seed_shift: int) -> Image.Image:
    """Build a smooth, periodic 0..1 blend mask that is 0 along x/y = 0 and size/2 seams,
    and 1 in the quadrant interiors, warped organically so no straight seam line exists."""
    # Start with a periodic low-res noise mask (256x256 -> upscaled smoothly to 4096).
    n = 256
    # Deterministic periodic value-noise warp using sin/cos harmonics (100% periodic!).
    px = bytearray(n * n)
    tau = 2.0 * math.pi
    for y in range(n):
        v = y / n
        for x in range(n):
            u = x / n
            # Organic periodic displacement of the seam coordinate.
            wu = (
                0.042 * math.sin(tau * (2 * v + 1 * u) + 0.7 + seed_shift)
                + 0.026 * math.cos(tau * (3 * v - 2 * u) + 1.9 + seed_shift)
                + 0.015 * math.sin(tau * (5 * v + 3 * u) + 3.1)
                + 0.009 * math.cos(tau * (7 * v - 5 * u) + 0.4)
            )
            wv = (
                0.042 * math.cos(tau * (2 * u - 1 * v) + 1.3 + seed_shift)
                + 0.026 * math.sin(tau * (3 * u + 2 * v) + 2.6 + seed_shift)
                + 0.015 * math.cos(tau * (5 * u - 3 * v) + 4.2)
                + 0.009 * math.sin(tau * (7 * u + 5 * v) + 1.1)
            )
            # Distance to nearest seam line (u in {0, 0.5, 1}, v in {0, 0.5, 1}) in [0, 0.25].
            du = abs(((u + wu) * 2.0 + 0.5) % 1.0 - 0.5) * 0.5
            dv = abs(((v + wv) * 2.0 + 0.5) % 1.0 - 0.5) * 0.5
            # Smooth transition across seam band [0.035 .. 0.145] (~140..590 px on 4096).
            su = max(0.0, min(1.0, (du - 0.035) / 0.11))
            sv = max(0.0, min(1.0, (dv - 0.035) / 0.11))
            su = su * su * (3.0 - 2.0 * su)
            sv = sv * sv * (3.0 - 2.0 * sv)
            w = su * sv
            px[y * n + x] = int(max(0, min(255, round(w * 255.0))))
    low = Image.frombytes("L", (n, n), bytes(px))
    return low.resize((size, size), Image.BICUBIC)


def build_quilt_albedo(plate0_path: Path, plate1_path: Path, seed_shift: int) -> Image.Image:
    """Quilt two 1024+ plates into a seamless non-repeating 4096x4096 sRGB albedo."""
    p0 = Image.open(plate0_path).convert("RGB").resize((HALF, HALF), Image.LANCZOS)
    p1 = Image.open(plate1_path).convert("RGB").resize((HALF, HALF), Image.LANCZOS)
    # Crisp fine photographic blade/grit clarity without ringing.
    p0 = p0.filter(ImageFilter.UnsharpMask(radius=1.2, percent=48, threshold=2))
    p1 = p1.filter(ImageFilter.UnsharpMask(radius=1.2, percent=48, threshold=2))

    # Match plate1's mean RGB gently to plate0 so quadrants never show tonal blocks.
    def rgb_means(im: Image.Image) -> tuple[float, float, float]:
        s = im.resize((64, 64), Image.BILINEAR)
        data = list(s.getdata())
        n = len(data)
        return (
            sum(c[0] for c in data) / n,
            sum(c[1] for c in data) / n,
            sum(c[2] for c in data) / n,
        )

    m0 = rgb_means(p0)
    m1 = rgb_means(p1)
    # Pull plate1 halfway toward plate0's color mean (keeps natural variety, prevents tonal seams).
    gains = [0.5 + 0.5 * (m0[k] / max(m1[k], 1.0)) for k in range(3)]
    r1, g1, b1 = p1.split()
    p1 = Image.merge(
        "RGB",
        (
            r1.point(lambda v: int(max(0, min(255, round(v * gains[0]))))),
            g1.point(lambda v: int(max(0, min(255, round(v * gains[1]))))),
            b1.point(lambda v: int(max(0, min(255, round(v * gains[2]))))),
        ),
    )

    # Canvas A: 4 uniquely oriented 2048x2048 quadrants.
    a = Image.new("RGB", (SIZE, SIZE))
    a.paste(p0, (0, 0))
    a.paste(p1.transpose(Image.ROTATE_90), (HALF, 0))
    a.paste(p1.transpose(Image.ROTATE_270), (0, HALF))
    a.paste(p0.transpose(Image.ROTATE_180), (HALF, HALF))

    # Canvas B: offset by (HALF/2, HALF/2) with flipped/rotated alternates so every seam of A
    # falls cleanly inside the interior of B.
    b_raw = Image.new("RGB", (SIZE, SIZE))
    b_raw.paste(p1.transpose(Image.FLIP_LEFT_RIGHT), (0, 0))
    b_raw.paste(p0.transpose(Image.ROTATE_270), (HALF, 0))
    b_raw.paste(p0.transpose(Image.ROTATE_90), (0, HALF))
    b_raw.paste(p1.transpose(Image.FLIP_TOP_BOTTOM), (HALF, HALF))
    b = ImageChops.offset(b_raw, HALF // 2, HALF // 2)

    mask = make_organic_seam_mask(SIZE, seed_shift)
    quilted = Image.composite(a, b, mask)

    # Gentle periodic macro luminance equalization (radius = 240 px on 4096) removes residual
    # broad lighting drift while preserving all 0.25-1.0 m patchy grass vs bare soil islands.
    r_f, g_f, b_f = [ch.convert("F") for ch in quilted.split()]
    luma = f_eval("0.2126 * r + 0.7152 * g + 0.0722 * b", r=r_f, g=g_f, b=b_f)
    luma_small = luma.resize((256, 256), Image.BILINEAR)
    low_small = periodic_blur(luma_small, 16.0, unit_range=False)
    low = low_small.resize((SIZE, SIZE), Image.BICUBIC)
    mean_l = sum(low_small.getdata()) / (256 * 256)
    # Apply only 45% equalization so organic soil-vs-turf patches retain full real contrast!
    eq_gain = f_eval("min(max(0.55 + 0.45 * (m / max(lo, 12.0)), 0.80), 1.24)", m=float(mean_l), lo=low)
    out = Image.merge(
        "RGB",
        (
            f_eval("min(max(c * k + 0.5, 0.0), 255.0)", c=r_f, k=eq_gain).convert("L"),
            f_eval("min(max(c * k + 0.5, 0.0), 255.0)", c=g_f, k=eq_gain).convert("L"),
            f_eval("min(max(c * k + 0.5, 0.0), 255.0)", c=b_f, k=eq_gain).convert("L"),
        ),
    )
    return out


def periodic_deriv(h: Image.Image, step: int) -> tuple[Image.Image, Image.Image]:
    """Periodic central/Scharr-like derivative at pixel stride `step` (dx right, dy down)."""
    hx_p = ImageChops.offset(h, -step, 0)
    hx_m = ImageChops.offset(h, step, 0)
    hy_p = ImageChops.offset(h, 0, -step)
    hy_m = ImageChops.offset(h, 0, step)
    dx = f_eval("(p - m) * 0.5", p=hx_p, m=hx_m)
    dy = f_eval("(p - m) * 0.5", p=hy_p, m=hy_m)
    return dx, dy


def build_pbr_maps(albedo: Image.Image) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Synthesize physically calibrated 4096x4096 OpenGL +Y normal, ORM (R=AO, G=Rough, B=Metal),
    and heightfield directly from the seamless sRGB albedo."""
    r_f, g_f, b_f = [f_eval("c / 255.0", c=ch.convert("F")) for ch in albedo.split()]
    luma = f_eval("0.2126 * r + 0.7152 * g + 0.0722 * b", r=r_f, g=g_f, b=b_f)

    # Physical substrate segmentation from real chromaticity & luminance:
    # 1. Live green grass tufts & broadleaf rosettes (excess green over red/blue).
    green_mask = clamp01(f_eval("(g - 0.55 * r - 0.45 * b - 0.015) * 6.8", r=r_f, g=g_f, b=b_f))
    # 2. Deep dark humus / root crevices.
    dark_crev = clamp01(f_eval("(0.28 - l) * 4.2", l=luma))
    # 3. Dry golden-tan straw blades (warm yellow-tan fibers, bright, non-green).
    straw_mask = clamp01(
        f_eval("min(max((r - b - 0.06) * 4.2 - gm * 1.35, 0.0), 1.0) * min(max((l - 0.28) * 3.2, 0.0), 1.0)", r=r_f, b=b_f, gm=green_mask, l=luma)
    )
    # 4. Exposed dusty compacted sandy-loam soil & mineral grit.
    bare_soil = clamp01(f_eval("1.0 - gm * 1.30 - dc * 0.60 - sm * 0.55", gm=green_mask, dc=dark_crev, sm=straw_mask))

    # Multi-scale periodic high-pass luminance relief for crisp blades, stems, and pebbles.
    blur_fine = periodic_blur(luma, 1.8)
    blur_mid = periodic_blur(luma, 6.5)
    blur_macro = periodic_blur(luma.resize((512, 512), Image.BILINEAR), 3.0).resize((SIZE, SIZE), Image.BICUBIC)
    hp_fine = f_eval("l - b", l=luma, b=blur_fine)
    hp_mid = f_eval("l - b", l=luma, b=blur_mid)
    hp_macro = f_eval("l - b", l=luma, b=blur_macro)

    # Botanical + mineral heightfield H in [0..1]:
    # raised grass tufts & broadleaf weeds (0.65..0.95), mid-height straw fibers (0.45..0.70),
    # low gritty bare soil (0.18..0.38), deeply recessed root crevices (0.04..0.20).
    height = clamp01(
        f_eval(
            "0.22 + 0.44 * gm + 0.18 * sm - 0.17 * dc + 0.95 * hf + 0.55 * hm + 0.28 * hM",
            gm=green_mask,
            sm=straw_mask,
            dc=dark_crev,
            hf=hp_fine,
            hm=hp_mid,
            hM=hp_macro,
        )
    )

    # Multi-scale periodic OpenGL +Y tangent-space normal map:
    # For height rising toward top of image (smaller y), H(y+1) - H(y-1) < 0 on bottom edge,
    # > 0 on top edge -> ny_opengl = +(H(y+1) - H(y-1)) = +dy (green bright on top of bumps!).
    dx1, dy1 = periodic_deriv(height, 1)
    h_b2 = periodic_blur(height, 2.2)
    dx2, dy2 = periodic_deriv(h_b2, 3)
    h_b6 = periodic_blur(height.resize((1024, 1024), Image.BILINEAR), 2.5).resize((SIZE, SIZE), Image.BICUBIC)
    dx3, dy3 = periodic_deriv(h_b6, 8)

    # Combine fine blade/pebble edges + mid tuft ribs + macro clump mounds.
    nx_raw = f_eval("-(3.4 * a + 2.4 * b + 1.5 * c)", a=dx1, b=dx2, c=dx3)
    ny_raw = f_eval("+(3.4 * a + 2.4 * b + 1.5 * c)", a=dy1, b=dy2, c=dy3)
    inv_len = f_eval("1.0 / ((x * x + y * y + 1.0) ** 0.5)", x=nx_raw, y=ny_raw)
    n_r = to_u8(f_eval("x * k * 0.5 + 0.5", x=nx_raw, k=inv_len))
    n_g = to_u8(f_eval("y * k * 0.5 + 0.5", y=ny_raw, k=inv_len))
    n_b = to_u8(f_eval("k * 0.5 + 0.5", k=inv_len))
    normal_gl = Image.merge("RGB", (n_r, n_g, n_b))

    # Multi-scale periodic Ambient Occlusion (ORM.R):
    # Deep grounded shadows inside clump crevices and under overhanging turf rims; bright crowns/soil tops.
    h_ao_s = periodic_blur(height, 5.0)
    h_ao_m = periodic_blur(height.resize((1024, 1024), Image.BILINEAR), 5.0).resize((SIZE, SIZE), Image.BICUBIC)
    ao = f_eval(
        "min(max(0.84 + 1.35 * (h - hs) + 0.85 * (h - hm) - 0.34 * dc, 0.34), 1.0)",
        h=height,
        hs=h_ao_s,
        hm=h_ao_m,
        dc=dark_crev,
    )

    # Physically calibrated per-substrate Roughness (ORM.G):
    # Live green grass blades & waxy broadleaf rosettes: 0.56-0.72 (subtle sunlit cuticle sheen)
    # Dry golden straw fibers: 0.85-0.91
    # Compacted bare sandy-loam soil, pebbles & matte brown thatch: 0.92-0.97 (bone-dry matte grit)
    rough = f_eval(
        "min(max(0.93 - 0.31 * gm - 0.04 * sm + 0.045 * bs + 0.03 * dc - 0.14 * min(max(hf * 3.5, -0.5), 0.5), 0.54), 0.97)",
        gm=green_mask,
        sm=straw_mask,
        bs=bare_soil,
        dc=dark_crev,
        hf=hp_fine,
    )

    metal = Image.new("L", (SIZE, SIZE), 0)
    orm = Image.merge("RGB", (to_u8(ao), to_u8(rough), metal))
    return normal_gl, orm, height


def build_mulch_pbr_maps(albedo: Image.Image) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Synthesize physically calibrated 4096x4096 OpenGL +Y normal and ORM for shredded wood-chip
    and redwood bark mulch beds (crisp overlapping chip edges, deep inter-chip crevices, matte-to-dry
    fibrous wood roughness 0.78..0.95)."""
    r_f, g_f, b_f = [f_eval("c / 255.0", c=ch.convert("F")) for ch in albedo.split()]
    luma = f_eval("0.2126 * r + 0.7152 * g + 0.0722 * b", r=r_f, g=g_f, b=b_f)
    dark_crev = clamp01(f_eval("(0.26 - l) * 4.5", l=luma))
    chip_top = clamp01(f_eval("(l - 0.16) * 2.4", l=luma))

    blur_fine = periodic_blur(luma, 1.6)
    blur_mid = periodic_blur(luma, 5.5)
    blur_macro = periodic_blur(luma.resize((512, 512), Image.BILINEAR), 2.5).resize((SIZE, SIZE), Image.BICUBIC)
    hp_fine = f_eval("l - b", l=luma, b=blur_fine)
    hp_mid = f_eval("l - b", l=luma, b=blur_mid)
    hp_macro = f_eval("l - b", l=luma, b=blur_macro)

    height = clamp01(
        f_eval(
            "0.24 + 0.44 * ct - 0.22 * dc + 1.10 * hf + 0.75 * hm + 0.35 * hM",
            ct=chip_top,
            dc=dark_crev,
            hf=hp_fine,
            hm=hp_mid,
            hM=hp_macro,
        )
    )

    dx1, dy1 = periodic_deriv(height, 1)
    h_b2 = periodic_blur(height, 2.0)
    dx2, dy2 = periodic_deriv(h_b2, 3)
    h_b6 = periodic_blur(height.resize((1024, 1024), Image.BILINEAR), 2.5).resize((SIZE, SIZE), Image.BICUBIC)
    dx3, dy3 = periodic_deriv(h_b6, 8)

    nx_raw = f_eval("-(3.8 * a + 2.8 * b + 1.8 * c)", a=dx1, b=dx2, c=dx3)
    ny_raw = f_eval("+(3.8 * a + 2.8 * b + 1.8 * c)", a=dy1, b=dy2, c=dy3)
    inv_len = f_eval("1.0 / ((x * x + y * y + 1.0) ** 0.5)", x=nx_raw, y=ny_raw)
    normal_gl = Image.merge(
        "RGB",
        (
            to_u8(f_eval("x * k * 0.5 + 0.5", x=nx_raw, k=inv_len)),
            to_u8(f_eval("y * k * 0.5 + 0.5", y=ny_raw, k=inv_len)),
            to_u8(f_eval("k * 0.5 + 0.5", k=inv_len)),
        ),
    )

    h_ao_s = periodic_blur(height, 5.0)
    h_ao_m = periodic_blur(height.resize((1024, 1024), Image.BILINEAR), 5.0).resize((SIZE, SIZE), Image.BICUBIC)
    ao = f_eval(
        "min(max(0.82 + 1.45 * (h - hs) + 0.90 * (h - hm) - 0.38 * dc, 0.28), 1.0)",
        h=height,
        hs=h_ao_s,
        hm=h_ao_m,
        dc=dark_crev,
    )
    # Weathered wood chips sit slightly smoother on sun-bleached bark flats (0.76-0.84)
    # and deeply matte in fibrous dark crevices & soil pockets (0.90-0.96).
    rough = f_eval(
        "min(max(0.92 - 0.14 * ct + 0.04 * dc - 0.12 * min(max(hf * 3.0, -0.5), 0.5), 0.74), 0.96)",
        ct=chip_top,
        dc=dark_crev,
        hf=hp_fine,
    )
    metal = Image.new("L", (SIZE, SIZE), 0)
    orm = Image.merge("RGB", (to_u8(ao), to_u8(rough), metal))
    return normal_gl, orm, height


def make_qa_sheet(out_dir: Path, qa_path: Path) -> None:
    """Build a visual verification contact sheet (2x2 wrap test, 1:1 4K crop, Normal, Roughness, AO)."""
    tags = [t for t in ["lush", "worn", "mulch"] if (out_dir / f"clump-sward-{t}_albedo.jpg").exists()]
    cell = 512
    sheet = Image.new("RGB", (cell * 4, cell * len(tags)), (18, 18, 18))
    for row, tag in enumerate(tags):
        alb = Image.open(out_dir / f"clump-sward-{tag}_albedo.jpg")
        nrm = Image.open(out_dir / f"clump-sward-{tag}_normal.jpg")
        orm = Image.open(out_dir / f"clump-sward-{tag}_orm.jpg")
        ao_ch, r_ch, _ = orm.split()

        # Col 0: 2x2 tiled wrap test (shifted by HALF to put outer borders dead-center!)
        shifted = ImageChops.offset(alb, HALF, HALF).resize((cell // 2, cell // 2), Image.LANCZOS)
        tile2 = Image.new("RGB", (cell, cell))
        for ty in (0, cell // 2):
            for tx in (0, cell // 2):
                tile2.paste(shifted, (tx, ty))
        sheet.paste(tile2, (0, row * cell))

        # Col 1: true 1:1 native 4K crop (512x512 unscaled pixels at 4096px resolution!)
        sheet.paste(alb.crop((1792, 1792, 1792 + cell, 1792 + cell)), (cell, row * cell))

        # Col 2: OpenGL +Y Normal map (1:1 512x512 native 4K crop!)
        sheet.paste(nrm.crop((1792, 1792, 1792 + cell, 1792 + cell)), (cell * 2, row * cell))

        # Col 3: Roughness (top half) + AO (bottom half) split preview
        r_viz = r_ch.resize((cell, cell), Image.LANCZOS)
        a_viz = ao_ch.resize((cell, cell), Image.LANCZOS)
        split = Image.new("RGB", (cell, cell))
        split.paste(r_viz.convert("RGB").crop((0, 0, cell, cell // 2)), (0, 0))
        split.paste(a_viz.convert("RGB").crop((0, cell // 2, cell, cell)), (0, cell // 2))
        sheet.paste(split, (cell * 3, row * cell))

    qa_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(qa_path, quality=92)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lush-a", type=Path, required=True)
    ap.add_argument("--lush-b", type=Path, required=True)
    ap.add_argument("--worn-a", type=Path, required=True)
    ap.add_argument("--worn-b", type=Path, required=True)
    ap.add_argument("--mulch", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("public/assets/ground/clump-sward"))
    ap.add_argument("--qa-out", type=Path, default=None)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, Path, Path, int, bool]] = [
        ("lush", args.lush_a, args.lush_b, 0, False),
        ("worn", args.worn_a, args.worn_b, 3, False),
    ]
    if args.mulch is not None:
        jobs.append(("mulch", args.mulch, args.mulch, 7, True))

    outputs: dict[str, dict] = {}
    for tag, p0, p1, seed, is_mulch in jobs:
        print(f"[{tag}] quilting seamless 4096x4096 albedo from {p0.name} + {p1.name}...")
        albedo = build_quilt_albedo(p0, p1, seed)
        print(f"[{tag}] synthesizing 4096x4096 OpenGL +Y normal & substrate ORM...")
        normal_gl, orm, _ = build_mulch_pbr_maps(albedo) if is_mulch else build_pbr_maps(albedo)

        alb_p = out_dir / f"clump-sward-{tag}_albedo.jpg"
        nrm_p = out_dir / f"clump-sward-{tag}_normal.jpg"
        orm_p = out_dir / f"clump-sward-{tag}_orm.jpg"
        albedo.save(alb_p, quality=88, subsampling=0, optimize=True)
        normal_gl.save(nrm_p, quality=86, subsampling=0, optimize=True)
        orm.save(orm_p, quality=85, subsampling=0, optimize=True)

        for role, fp, enc in [
            ("albedo", alb_p, "4096x4096 sRGB seamless albedo (JPEG Q88, 4:4:4)"),
            ("normal", nrm_p, "4096x4096 linear OpenGL +Y tangent normal (JPEG Q86, 4:4:4)"),
            ("orm", orm_p, "4096x4096 linear ORM [R=AO, G=roughness, B=metalness=0] (JPEG Q85, 4:4:4)"),
        ]:
            key = f"{tag}_{role}"
            outputs[key] = {
                "path": fp.name,
                "bytes": fp.stat().st_size,
                "sha256": sha256_file(fp),
                "encoding": enc,
            }
            print(f"  wrote {fp} ({fp.stat().st_size / 1e6:.2f} MB, sha256={outputs[key]['sha256'][:12]}...)")

    script_path = Path(__file__).resolve()
    prov = {
        "schemaVersion": 1,
        "asset": "clump-sward-4k",
        "license": "CC0-1.0",
        "author": "Earth Online contributors",
        "physicalWidthMetres": 3.6,
        "resolution": 4096,
        "intent": "seamless 4K patchy park-turf PBR material pair (lush and worn states) for --clump-sward",
        "generator": {
            "path": "scripts/assets/build_clump_sward_pbr4k.py",
            "sha256": sha256_file(script_path),
            "algorithm": "2x2 uniquely oriented toroidal organic-seam quilt at 4096x4096 with periodic macro equalization, botanical/mineral heightfield extraction, multi-scale periodic OpenGL +Y tangent normal synthesis, and per-substrate ORM (R=AO, G=roughness 0.54..0.97, B=metalness=0)",
        },
        "outputs": outputs,
    }
    prov_path = out_dir / "clump-sward-4k.provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {prov_path}")

    if args.qa_out is not None:
        make_qa_sheet(out_dir, args.qa_out)
        print(f"wrote QA contact sheet: {args.qa_out}")


if __name__ == "__main__":
    main()

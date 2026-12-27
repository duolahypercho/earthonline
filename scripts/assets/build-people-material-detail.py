#!/usr/bin/env python3
"""Build the shared material detail maps for the native people renderer.

Requires Python 3 and Pillow. Each PNG has a SHA-256 provenance record.
The maps describe textile weave and fibre coverage. Face, eye and hair
surfaces belong to the installed, verified MetaHuman collection.
"""

import argparse
import hashlib
import json
import math
import os
from PIL import Image


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_OUT = os.path.join(ROOT, "public", "assets", "characters", "hero")


def clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else (hi if v > hi else v)


def hash2i(ix, iy, seed):
    h = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return (h ^ (h >> 16)) / 4294967296.0


def write_png_with_prov(img, out_dir, filename, meta_extra):
    path = os.path.join(out_dir, filename)
    os.makedirs(out_dir, exist_ok=True)
    img.save(path, format="PNG", optimize=False, compress_level=6)
    with open(path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    prov = {
        "source": "Original PBR material detail map by Earth Online contributors",
        "builder": "scripts/assets/build-people-material-detail.py",
        "license": "MIT",
        "attribution": "Earth Online contributors.",
        "url": f"/assets/characters/hero/{filename}",
        "sha256": sha,
        "bytes": len(raw),
        "width": img.width,
        "height": img.height,
        "format": "RGBA8",
    }
    prov.update(meta_extra)
    record = os.path.join(out_dir, filename.replace(".png", ".provenance.json"))
    with open(record, "w", encoding="utf-8", newline="\n") as f:
        json.dump(prov, f, indent=2, sort_keys=True)
        f.write("\n")
    return prov

# ==============================================================================
# 1. NATIVE 1024x1024 TILEABLE WOVEN CLOTH MICRO-WEAVE DETAIL MAP
# ==============================================================================

def generate_cloth_weave_detail(out_dir):
    """Synthesize native 1024x1024 seamlessly tileable 2/2 cotton twill woven
    fabric micro-detail map for AAA shirts, jackets, chinos, and denim.

    Channels:
      R = warp/weft yarn & spun-ply tangent normal X (128 = 0.0)
      G = warp/weft yarn & spun-ply tangent normal Y (128 = 0.0)
      B = deep inter-thread micro-cavity AO (~45 in gaps -> 255 on yarn crowns)
      A = raised microfiber fuzz height (drives Estevez-Kulla Charlie fuzz sheen)
    """
    n = 1024
    threads = 64  # 64x64 yarns across tile -> crisp 16 px pitch per yarn at native 1024px
    pitch = n / threads  # 16.0 px
    inv_pitch = 1.0 / pitch
    tau = 2.0 * math.pi
    pi = math.pi
    sqrt = math.sqrt
    sin = math.sin
    cos = math.cos

    # Subtle per-thread organic thickness, tension, & position jitter (breaks sterile CG look)
    warp_w = [0.43 + 0.04 * (hash2i(i, 1, 701) - 0.5) for i in range(threads)]
    warp_off = [0.05 * (hash2i(i, 2, 709) - 0.5) for i in range(threads)]
    weft_w = [0.43 + 0.04 * (hash2i(1, j, 719) - 0.5) for j in range(threads)]
    weft_off = [0.05 * (hash2i(2, j, 727) - 0.5) for j in range(threads)]

    height = [0.0] * (n * n)
    ao_buf = [0.0] * (n * n)
    fuzz_buf = [0.0] * (n * n)

    for y in range(n):
        fy = y * inv_pitch
        row = int(fy) & (threads - 1)
        ty = fy - int(fy)  # 0..1 within weft cell
        dy_weft = abs((ty - 0.5) + weft_off[row])
        weft_hw = weft_w[row]
        # Circular cylindrical cross-section of horizontal weft yarn
        if dy_weft < weft_hw:
            u_weft = dy_weft / weft_hw
            weft_prof = sqrt(max(0.0, 1.0 - u_weft * u_weft))
            weft_edge_fuzz = (u_weft ** 1.6) * (1.0 - u_weft) * 2.2
        else:
            weft_prof = 0.0
            weft_edge_fuzz = 0.0

        row_off = y * n
        for x in range(n):
            fx = x * inv_pitch
            col = int(fx) & (threads - 1)
            tx = fx - int(fx)  # 0..1 within warp cell
            dx_warp = abs((tx - 0.5) + warp_off[col])
            warp_hw = warp_w[col]
            if dx_warp < warp_hw:
                u_warp = dx_warp / warp_hw
                warp_prof = sqrt(max(0.0, 1.0 - u_warp * u_warp))
                warp_edge_fuzz = (u_warp ** 1.6) * (1.0 - u_warp) * 2.2
            else:
                warp_prof = 0.0
                warp_edge_fuzz = 0.0

            # Authentic 2/2 twill weave longitudinal undulation:
            # phase = (col + row) mod 4, smoothly interpolated across the cell!
            # Warp runs along Y (vertical), arching high across 2 weft rows then diving under 2.
            twill_warp_phase = (fy + col) * 0.25 * tau
            twill_weft_phase = (fx + row) * 0.25 * tau
            # Warp arches up when sin(twill_warp_phase) > 0; weft is 180 deg out of phase!
            warp_arch = 0.52 + 0.44 * sin(twill_warp_phase)
            weft_arch = 0.52 - 0.44 * sin(twill_weft_phase)

            # Helical 3-ply spun yarn twist micro-ridges along each thread
            warp_ply = 1.0 + 0.11 * sin(tau * (fy * 2.5 + tx * 2.2))
            weft_ply = 1.0 + 0.11 * sin(tau * (fx * 2.5 + ty * 2.2))

            h_warp = warp_prof * warp_arch * warp_ply
            h_weft = weft_prof * weft_arch * weft_ply

            # Exposed top thread height + soft blend at crossover shoulders
            if h_warp >= h_weft:
                h = h_warp
                edge_f = warp_edge_fuzz
                crown_prof = warp_prof
            else:
                h = h_weft
                edge_f = weft_edge_fuzz
                crown_prof = weft_prof

            # Fine organic cotton fiber micro-noise
            fib_noise = hash2i(x, y, 743)
            h_final = h + (0.025 * (fib_noise - 0.5) if h > 0.05 else 0.0)
            idx = row_off + x
            height[idx] = h_final

            # Deep inter-thread micro-cavity AO (~0.18 in dark weave gaps -> 1.0 on raised crowns)
            ao = 0.18 + 0.82 * clamp((h - 0.06) / 0.86)
            ao_buf[idx] = ao

            # Microfiber fuzz height: highest along fuzzy yarn crowns & stray edge fibers, low in gaps
            fuzz = clamp(0.10 + 0.62 * (h ** 0.85) + 0.28 * edge_f * (0.5 + 0.5 * fib_noise) + 0.12 * crown_prof * fib_noise)
            if h < 0.04:
                # Occasional stray microfiber bridging across tiny gap
                fuzz = 0.08 + 0.18 * (fib_noise ** 3)
            fuzz_buf[idx] = fuzz

    # Central-difference periodic tangent normals (native 1024x1024, crisp yarn relief!)
    buf = bytearray(n * n * 4)
    strength = 3.20
    for y in range(n):
        ym = ((y - 1) & 1023) * n
        y0 = y * n
        yp = ((y + 1) & 1023) * n
        for x in range(n):
            xm = (x - 1) & 1023
            xp = (x + 1) & 1023
            dx = (height[y0 + xp] - height[y0 + xm]) * strength
            dy = (height[yp + x] - height[ym + x]) * strength
            nz = 1.0 / sqrt(dx * dx + dy * dy + 1.0)
            nx = -dx * nz
            ny = -dy * nz
            o = (y0 + x) * 4
            buf[o] = int(clamp(nx * 0.5 + 0.5) * 255.0 + 0.5)
            buf[o + 1] = int(clamp(ny * 0.5 + 0.5) * 255.0 + 0.5)
            buf[o + 2] = int(clamp(ao_buf[y0 + x]) * 255.0 + 0.5)
            buf[o + 3] = int(clamp(fuzz_buf[y0 + x]) * 255.0 + 0.5)

    img1024 = Image.frombytes("RGBA", (n, n), bytes(buf))
    return write_png_with_prov(
        img1024,
        out_dir,
        "cloth-weave-detail.png",
        {
            "tileable": True,
            "native_resolution": 1024,
            "weave": "2/2 cotton twill with 3-ply spun yarn twist",
            "threads_per_tile": threads,
            "channels": {
                "R": "tangent_normal_x",
                "G": "tangent_normal_y",
                "B": "inter_thread_cavity_ao",
                "A": "microfiber_fuzz_height",
            },
        },
    )


# ==============================================================================
# 2. NATIVE 1024x1024 TILEABLE VOLUMETRIC FUR / PEACH-FUZZ SHELL MAP
# ==============================================================================

def generate_fur_fiber_shells(out_dir):
    """Synthesize native 1024x1024 seamlessly tileable multi-shell fur,
    wool-nap, and vellus peach-fuzz fiber atlas for `people_hero_fur.wgsl`.

    Channels:
      R = primary tapered individual fur strand height (0..255; thick root
          at shell 0 shrinking smoothly to pinpoint guard-hair tips at shell 5)
      G = directional fiber clumping & curl phase (0..255, seamless periodic)
      B = per-fiber shade & ambient-occlusion variation (0..255)
      A = ultra-fine secondary micro-fuzz density for cheek peach-fuzz & knit halo (0..255)
    """
    n = 1024
    sqrt = math.sqrt
    sin = math.sin
    cos = math.cos
    tau = 2.0 * math.pi

    # Primary fiber field: 128x128 = 16,384 organically jittered tapered fibers (~8 px pitch),
    # with smooth clump-modulated height (zero cell-border alignment / zero grid rows!)
    g1 = 128
    c1_ox = [0.0] * (g1 * g1)
    c1_oy = [0.0] * (g1 * g1)
    c1_hmax = [0.0] * (g1 * g1)
    c1_invr = [0.0] * (g1 * g1)
    c1_shade = [0.0] * (g1 * g1)

    for y in range(g1):
        row = y * g1
        v_c = (y + 0.5) / g1
        for x in range(g1):
            idx = row + x
            u_c = (x + 0.5) / g1
            # Full organic jitter across each cell (zero artificial border clamping!)
            c1_ox[idx] = 0.04 + 0.92 * hash2i(x, y, 907)
            c1_oy[idx] = 0.04 + 0.92 * hash2i(x, y, 919)
            # Smooth periodic tuft height envelope so wool/fur forms natural soft clumps
            tuft = 0.5 + 0.30 * sin(tau * (10.0 * u_c + 7.0 * v_c)) + 0.20 * cos(tau * (8.0 * u_c - 13.0 * v_c))
            r_len = hash2i(x, y, 937)
            c1_hmax[idx] = clamp((0.36 + 0.64 * (r_len ** 0.70)) * (0.82 + 0.22 * tuft), 0.25, 1.0)
            # Plush root radius (0.44..0.62 cell widths -> rich shell 0 bed tapering to fine guard tips!)
            rad = 0.44 + 0.18 * hash2i(x, y, 953)
            c1_invr[idx] = 1.0 / rad
            # Per-fiber coherent melanin/shade variation (0.50..1.00)
            c1_shade[idx] = 0.50 + 0.50 * hash2i(x, y, 971)

    # Secondary ultra-fine vellus peach-fuzz / knit-halo field: 192x192 = 36,864 micro-hairs (~5.3 px pitch)
    g2 = 192
    c2_ox = [0.04 + 0.92 * hash2i(x, y, 1013) for y in range(g2) for x in range(g2)]
    c2_oy = [0.04 + 0.92 * hash2i(x, y, 1021) for y in range(g2) for x in range(g2)]
    c2_hmax = [0.34 + 0.66 * (hash2i(x, y, 1031) ** 0.78) for y in range(g2) for x in range(g2)]
    c2_invr = [1.0 / (0.38 + 0.18 * hash2i(x, y, 1039)) for y in range(g2) for x in range(g2)]

    nb1 = [((i - 1) % g1, i, (i + 1) % g1) for i in range(g1)]
    nb2 = [((i - 1) % g2, i, (i + 1) % g2) for i in range(g2)]
    offs = (-1.0, 0.0, 1.0)

    sin_lut_n = 2048
    sin_lut = [sin(tau * i / sin_lut_n) for i in range(sin_lut_n)]
    sin_mask = sin_lut_n - 1

    buf = bytearray(n * n * 4)
    inv_n = 1.0 / n
    g1_inv_n = g1 * inv_n
    g2_inv_n = g2 * inv_n

    for y in range(n):
        v = y * inv_n
        fy1 = y * g1_inv_n
        iy1 = int(fy1)
        ry1 = nb1[iy1]
        r1_rows = (ry1[0] * g1, ry1[1] * g1, ry1[2] * g1)

        fy2 = y * g2_inv_n
        iy2 = int(fy2)
        ry2 = nb2[iy2]
        r2_rows = (ry2[0] * g2, ry2[1] * g2, ry2[2] * g2)

        row_off = y * n
        for x in range(n):
            u = x * inv_n

            # 1) Primary tapered fur/wool fibers (max height over 3x3 periodic cells)
            fx1 = x * g1_inv_n
            ix1 = int(fx1)
            cx1_0, cx1_1, cx1_2 = nb1[ix1]

            best_h = 0.0
            best_shade = 0.35
            for dy_i in range(3):
                rbase = r1_rows[dy_i]
                dy_base = iy1 + offs[dy_i] - fy1
                for dx_i, cx in ((0, cx1_0), (1, cx1_1), (2, cx1_2)):
                    ci = rbase + cx
                    ddx = (ix1 + offs[dx_i] + c1_ox[ci]) - fx1
                    ddy = dy_base + c1_oy[ci]
                    d2 = ddx * ddx + ddy * ddy
                    if d2 < 0.40:
                        rn = sqrt(d2) * c1_invr[ci]
                        if rn < 1.0:
                            # Smooth conical hair cross-section: plush root -> delicate needle tip
                            h = c1_hmax[ci] * (1.0 - rn * sqrt(rn))
                            if h > best_h:
                                best_h = h
                                best_shade = c1_shade[ci]

            # 2) Ultra-fine secondary peach-fuzz / knit-halo micro-fibers (192x192)
            fx2 = x * g2_inv_n
            ix2 = int(fx2)
            cx2_0, cx2_1, cx2_2 = nb2[ix2]
            best_f2 = 0.0
            for dy_i in range(3):
                rbase = r2_rows[dy_i]
                dy_base = iy2 + offs[dy_i] - fy2
                for dx_i, cx in ((0, cx2_0), (1, cx2_1), (2, cx2_2)):
                    ci = rbase + cx
                    ddx = (ix2 + offs[dx_i] + c2_ox[ci]) - fx2
                    ddy = dy_base + c2_oy[ci]
                    d2 = ddx * ddx + ddy * ddy
                    if d2 < 0.34:
                        rn = sqrt(d2) * c2_invr[ci]
                        if rn < 1.0:
                            h2 = c2_hmax[ci] * (1.0 - rn * sqrt(rn))
                            if h2 > best_f2:
                                best_f2 = h2

            # Smooth seamless periodic 3-octave clump curl phase (zero blocky disc edges!)
            clump_g = clamp(
                0.50
                + 0.26 * sin_lut[int((12.0 * u + 8.0 * v) * sin_lut_n) & sin_mask]
                + 0.16 * sin_lut[int((7.0 * u - 14.0 * v + 0.25) * sin_lut_n) & sin_mask]
                + 0.09 * sin_lut[int((23.0 * u + 19.0 * v + 0.60) * sin_lut_n) & sin_mask]
            )

            # Per-fiber shade smoothly blended with deep root-bed ambient occlusion
            ao_b = clamp(0.16 + (best_shade - 0.16) * (best_h ** 0.60)) if best_h > 0.0 else 0.16

            o = (row_off + x) * 4
            buf[o] = int(clamp(best_h) * 255.0 + 0.5)
            buf[o + 1] = int(clump_g * 255.0 + 0.5)
            buf[o + 2] = int(ao_b * 255.0 + 0.5)
            buf[o + 3] = int(clamp(best_f2) * 255.0 + 0.5)

    img1024 = Image.frombytes("RGBA", (n, n), bytes(buf))
    return write_png_with_prov(
        img1024,
        out_dir,
        "fur-fiber-shells.png",
        {
            "tileable": True,
            "native_resolution": 1024,
            "primary_fiber_grid": g1,
            "micro_fuzz_grid": g2,
            "clump_octaves": 3,
            "channels": {
                "R": "fiber_strand_height",
                "G": "clump_curl_phase",
                "B": "fiber_shade_ao",
                "A": "micro_fuzz_density",
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    generate_cloth_weave_detail(args.out)
    generate_fur_fiber_shells(args.out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the shared material detail maps for the native people renderer.

Requires Python 3 and Pillow. Each PNG has a SHA-256 provenance record.
The material inputs describe pores, weave, fibres, face zones, iris colour
and hair-card sampling. Identity geometry and base surface maps come from
separately installed, verified MetaHuman packs.
"""

import argparse
import array
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
from PIL import Image


def _parallel_map(fn, items, max_workers=16):
    """Deterministic parallel map via fork pool with transparent sequential fallback."""
    n_workers = min(len(items), max_workers, max(1, os.cpu_count() or 1))
    if n_workers <= 1:
        return [fn(it) for it in items]
    try:
        ctx = mp.get_context("fork")
        with ctx.Pool(n_workers) as pool:
            return pool.map(fn, items)
    except Exception:
        return [fn(it) for it in items]

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_OUT = os.path.join(ROOT, "public", "assets", "characters", "hero")


def clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else (hi if v > hi else v)


def smoothstep(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0) if abs(e1 - e0) > 1e-9 else 0.0)
    return t * t * (3.0 - 2.0 * t)


def hash2i(ix, iy, seed):
    h = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return (h ^ (h >> 16)) / 4294967296.0


def periodic_value_noise(u, v, px, py, seed):
    fx = u * px
    fy = v * py
    ix = int(math.floor(fx))
    iy = int(math.floor(fy))
    tx = fx - ix
    ty = fy - iy
    tx = tx * tx * (3.0 - 2.0 * tx)
    ty = ty * ty * (3.0 - 2.0 * ty)
    x0 = ix % px
    x1 = (x0 + 1) % px
    y0 = iy % py
    y1 = (y0 + 1) % py
    v00 = hash2i(x0, y0, seed)
    v10 = hash2i(x1, y0, seed)
    v01 = hash2i(x0, y1, seed)
    v11 = hash2i(x1, y1, seed)
    return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty


def resize_rgba_independent(img, size, resample=Image.Resampling.BICUBIC):
    """Resize each RGBA data channel independently as 'L' so Pillow NEVER
    premultiplies RGB by A (critical when A holds a mask like smile wrinkles
    or micro-roughness instead of visual opacity)."""
    channels = [ch.resize(size, resample=resample) for ch in img.split()]
    return Image.merge("RGBA", channels)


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
    with open(os.path.join(out_dir, filename.replace(".png", ".provenance.json")), "w") as f:
        json.dump(prov, f, indent=2, sort_keys=True)
        f.write("\n")
    return prov


# ==============================================================================
# 1. NATIVE 2048x2048 TILEABLE DERMAL MICRO-SULCI (LANGER LINES) + PORES + SEBUM
# ==============================================================================

_SKIN_STATE = {}


def _skin_pore_height_band(y_range):
    y0, y1 = y_range
    st = _SKIN_STATE
    n = st["n"]
    g1 = st["g1"]
    g2 = st["g2"]
    c1_ox = st["c1_ox"]
    c1_oy = st["c1_oy"]
    c1_isz = st["c1_isz"]
    c2_ox = st["c2_ox"]
    c2_oy = st["c2_oy"]
    nb1 = st["nb1"]
    nb2 = st["nb2"]
    sin_lut = st["sin_lut"]
    sin_lut_n = st["sin_lut_n"]
    sin_mask = st["sin_mask"]
    exp_lut = st["exp_lut"]
    exp_lut_max = st["exp_lut_max"]
    exp_lut_scale = st["exp_lut_scale"]

    inv_n = 1.0 / n
    g1_inv_n = g1 * inv_n
    g2_inv_n = g2 * inv_n
    sqrt = math.sqrt
    offs = (-1.0, 0.0, 1.0)
    rows = y1 - y0
    total = rows * n
    h_out = array.array("f", [0.0]) * total
    cav_out = bytearray(total)
    rough_out = bytearray(total)

    for y in range(y0, y1):
        v = y * inv_n
        fy1 = y * g1_inv_n
        iy1 = int(fy1)
        ry1_a, ry1_b, ry1_c = nb1[iy1]
        r1_rows = (ry1_a * g1, ry1_b * g1, ry1_c * g1)

        fy2 = y * g2_inv_n
        iy2 = int(fy2)
        ry2_a, ry2_b, ry2_c = nb2[iy2]
        r2_rows = (ry2_a * g2, ry2_b * g2, ry2_c * g2)

        band_row = (y - y0) * n
        # Precompute y-contributions of periodic domain warp & Langer line phases
        for x in range(n):
            u = x * inv_n
            fx1 = x * g1_inv_n
            ix1 = int(fx1)
            cx1_0, cx1_1, cx1_2 = nb1[ix1]

            # 1) Primary follicular pores (56x56, ~36.6 px pitch at 2K):
            #    deep concave funnel pit + raised toroidal annular collar rim + Voronoi sulcus
            d1_min = 9.0
            d1_sec = 9.0
            isz1_best = 4.0
            for dy_i in range(3):
                rbase = r1_rows[dy_i]
                dy_base = iy1 + offs[dy_i] - fy1

                ci = rbase + cx1_0
                ddx = (ix1 - 1.0 + c1_ox[ci]) - fx1
                ddy = dy_base + c1_oy[ci]
                d2 = ddx * ddx + ddy * ddy
                if d2 < d1_min:
                    d1_sec = d1_min
                    d1_min = d2
                    isz1_best = c1_isz[ci]
                elif d2 < d1_sec:
                    d1_sec = d2

                ci = rbase + cx1_1
                ddx = (ix1 + c1_ox[ci]) - fx1
                ddy = dy_base + c1_oy[ci]
                d2 = ddx * ddx + ddy * ddy
                if d2 < d1_min:
                    d1_sec = d1_min
                    d1_min = d2
                    isz1_best = c1_isz[ci]
                elif d2 < d1_sec:
                    d1_sec = d2

                ci = rbase + cx1_2
                ddx = (ix1 + 1.0 + c1_ox[ci]) - fx1
                ddy = dy_base + c1_oy[ci]
                d2 = ddx * ddx + ddy * ddy
                if d2 < d1_min:
                    d1_sec = d1_min
                    d1_min = d2
                    isz1_best = c1_isz[ci]
                elif d2 < d1_sec:
                    d1_sec = d2

            sd1 = sqrt(d1_min)
            r1 = sd1 * isz1_best
            k_pit = 3.8 * r1 * r1
            e_pit = exp_lut[int(k_pit * exp_lut_scale)] if k_pit < exp_lut_max else 0.0
            k_lip = 5.4 * (r1 - 1.04) * (r1 - 1.04)
            e_lip = exp_lut[int(k_lip * exp_lut_scale)] if k_lip < exp_lut_max else 0.0
            pore1 = -1.00 * e_pit + 0.26 * e_lip

            edge_gap = sqrt(d1_sec) - sd1
            k_fur = 48.0 * edge_gap * edge_gap
            e_fur = exp_lut[int(k_fur * exp_lut_scale)] if k_fur < exp_lut_max else 0.0
            furrow = -0.24 * e_fur

            # 2) Secondary fine sebaceous micro-pores (112x112, ~18.3 px pitch at 2K)
            fx2 = x * g2_inv_n
            ix2 = int(fx2)
            cx2_0, cx2_1, cx2_2 = nb2[ix2]
            d2_min = 9.0
            for dy_i in range(3):
                rbase = r2_rows[dy_i]
                dy_base = iy2 + offs[dy_i] - fy2

                ci = rbase + cx2_0
                ddx = (ix2 - 1.0 + c2_ox[ci]) - fx2
                ddy = dy_base + c2_oy[ci]
                d2 = ddx * ddx + ddy * ddy
                if d2 < d2_min:
                    d2_min = d2

                ci = rbase + cx2_1
                ddx = (ix2 + c2_ox[ci]) - fx2
                ddy = dy_base + c2_oy[ci]
                d2 = ddx * ddx + ddy * ddy
                if d2 < d2_min:
                    d2_min = d2

                ci = rbase + cx2_2
                ddx = (ix2 + 1.0 + c2_ox[ci]) - fx2
                ddy = dy_base + c2_oy[ci]
                d2 = ddx * ddx + ddy * ddy
                if d2 < d2_min:
                    d2_min = d2

            k_p2 = 46.0 * d2_min
            e_p2 = exp_lut[int(k_p2 * exp_lut_scale)] if k_p2 < exp_lut_max else 0.0
            sd2 = sqrt(d2_min)
            k_lip2 = 28.0 * (sd2 - 0.19) * (sd2 - 0.19)
            e_lip2 = exp_lut[int(k_lip2 * exp_lut_scale)] if k_lip2 < exp_lut_max else 0.0
            pore2 = -0.48 * e_p2 + 0.08 * e_lip2

            # 3) Genuine diamond epidermal micro-sulci ("lines of Langer") + convex micro-plateaus:
            #    3-octave seamless periodic domain warp (zero tile seam, zero straight CG stripes!)
            wu = (
                0.0110 * sin_lut[int((3.0 * u + 2.0 * v) * sin_lut_n) & sin_mask]
                + 0.0065 * sin_lut[int((2.0 * u - 5.0 * v + 0.25) * sin_lut_n) & sin_mask]
                + 0.0038 * sin_lut[int((7.0 * u + 4.0 * v + 0.60) * sin_lut_n) & sin_mask]
            )
            wv = (
                0.0110 * sin_lut[int((4.0 * u - 3.0 * v + 0.15) * sin_lut_n) & sin_mask]
                + 0.0065 * sin_lut[int((5.0 * u + 2.0 * v + 0.40) * sin_lut_n) & sin_mask]
                + 0.0038 * sin_lut[int((3.0 * u - 8.0 * v + 0.70) * sin_lut_n) & sin_mask]
            )
            uw = u + wu
            vw = v + wv
            uw_m = u - wu
            vw_m = v - wv

            # Two primary crossing Langer families (~75 deg diamond lattice; integer cycles -> exact tiling)
            sa = sin_lut[int((19.0 * uw + 12.0 * vw) * sin_lut_n) & sin_mask]
            sb = sin_lut[int((13.0 * uw_m - 21.0 * vw_m) * sin_lut_n) & sin_mask]
            ka = 14.0 * sa * sa
            kb = 14.0 * sb * sb
            ga = exp_lut[int(ka * exp_lut_scale)] if ka < exp_lut_max else 0.0
            gb = exp_lut[int(kb * exp_lut_scale)] if kb < exp_lut_max else 0.0
            sulcus1 = 0.28 * ga + 0.25 * gb
            # Gently domed convex epidermal cushions between Langer creases break specular into micro-glints
            cushion = sqrt(abs(sa * sb))

            # Fine tertiary subdividing epidermal tension lines
            sc = sin_lut[int((34.0 * uw + 8.0 * vw + 0.17) * sin_lut_n) & sin_mask]
            sd = sin_lut[int((9.0 * uw_m - 36.0 * vw_m + 0.43) * sin_lut_n) & sin_mask]
            kc = 16.0 * sc * sc
            kd = 16.0 * sd * sd
            gc = exp_lut[int(kc * exp_lut_scale)] if kc < exp_lut_max else 0.0
            gd = exp_lut[int(kd * exp_lut_scale)] if kd < exp_lut_max else 0.0
            sulcus2 = 0.13 * gc + 0.12 * gd

            # Organic non-periodic micro-papillae grain (zero checkerboard)
            h_fine = hash2i(x >> 1, y >> 1, 521) * 0.60 + hash2i(x, y, 613) * 0.40
            grain = 0.065 * (h_fine - 0.5)

            h = pore1 + pore2 + furrow - sulcus1 - sulcus2 + 0.16 * cushion + grain

            # Deep pore & Langer sulcus cavity AO strictly in [0.40, 1.00] (bytes 102..255)
            cav = 1.0 - 0.56 * e_pit - 0.24 * e_p2 - 0.16 * e_fur - 0.58 * sulcus1 - 0.42 * sulcus2
            if cav < 0.40:
                cav = 0.40
            elif cav > 1.0:
                cav = 1.0

            # True sebum micro-roughness breakup (calibrated to people_hero_skin.wgsl:558):
            # centered at mean ~0.50 so (p1.a - 0.5) is zero-mean!
            # lower A (~0.30..0.46) = oilier raised epidermal cushions & pore rims (crisp glints),
            # higher A (~0.64..0.88) = drier/matte concave pore pits & Langer creases!
            r_brk = 0.54 + 0.44 * (1.0 - cav) + 0.12 * (sulcus1 + sulcus2) - 0.11 * (e_lip + 0.35 * e_lip2) - 0.09 * cushion + 0.16 * (h_fine - 0.5)
            if r_brk < 0.20:
                r_brk = 0.20
            elif r_brk > 0.92:
                r_brk = 0.92

            bi = band_row + x
            h_out[bi] = h
            cav_out[bi] = int(cav * 255.0 + 0.5)
            rough_out[bi] = int(r_brk * 255.0 + 0.5)

    return h_out, bytes(cav_out), bytes(rough_out)


def _skin_pore_normal_band(y_range):
    y0, y1 = y_range
    st = _SKIN_STATE
    n = st["n"]
    mask = n - 1
    height = st["height"]
    cav = st["cav"]
    rough = st["rough"]
    strength = st["strength"]
    sqrt = math.sqrt

    buf = bytearray((y1 - y0) * n * 4)
    for y in range(y0, y1):
        ym = ((y - 1) & mask) * n
        y0_off = y * n
        yp = ((y + 1) & mask) * n
        dst_row = (y - y0) * n
        for x in range(n):
            xm = (x - 1) & mask
            xp = (x + 1) & mask
            dx = (height[y0_off + xp] - height[y0_off + xm]) * strength
            dy = (height[yp + x] - height[ym + x]) * strength
            nz = 1.0 / sqrt(dx * dx + dy * dy + 1.0)
            nx = -dx * nz
            ny = -dy * nz
            o = (dst_row + x) * 4
            buf[o] = int(clamp(nx * 0.5 + 0.5) * 255.0 + 0.5)
            buf[o + 1] = int(clamp(ny * 0.5 + 0.5) * 255.0 + 0.5)
            buf[o + 2] = cav[y0_off + x]
            buf[o + 3] = rough[y0_off + x]
    return bytes(buf)


def generate_skin_pore_detail(out_dir):
    """Synthesize native 2048x2048 seamlessly tileable human dermal pores,
    raised annular pore rims, and diamond micro-sulci ('lines of Langer').

    Channels:
      R = high-contrast unbiased tangent normal X (128 = 0.0)
      G = high-contrast unbiased tangent normal Y (128 = 0.0)
      B = deep pore & Langer micro-sulcus cavity AO (0.40..1.00 -> bytes 102..255)
      A = sebum micro-roughness breakup (lower = oilier raised plateau/rim,
          higher = matte pore pit & sulcus crease; mean ~0.50)
    """
    n = 2048

    def make_cells(grid, seed):
        oxs = [0.0] * (grid * grid)
        oys = [0.0] * (grid * grid)
        inv_sz = [1.0] * (grid * grid)
        for y in range(grid):
            row = y * grid
            for x in range(grid):
                oxs[row + x] = 0.12 + 0.76 * hash2i(x, y, seed)
                oys[row + x] = 0.12 + 0.76 * hash2i(x, y, seed + 17)
                sz = 0.58 + 0.52 * hash2i(x, y, seed + 53)
                inv_sz[row + x] = 1.0 / (0.215 * sz)
        return oxs, oys, inv_sz

    g1, g2 = 56, 112
    c1_ox, c1_oy, c1_isz = make_cells(g1, 101)
    c2_ox, c2_oy, _ = make_cells(g2, 211)

    tau = 2.0 * math.pi
    sin_lut_n = 4096
    sin_lut = [math.sin(tau * i / sin_lut_n) for i in range(sin_lut_n)]
    exp_lut_n = 4096
    exp_lut_max = 14.0
    exp_lut_scale = (exp_lut_n - 1) / exp_lut_max
    exp_lut = [math.exp(-i / exp_lut_scale) for i in range(exp_lut_n)]

    nb1 = [((i - 1) % g1, i, (i + 1) % g1) for i in range(g1)]
    nb2 = [((i - 1) % g2, i, (i + 1) % g2) for i in range(g2)]

    _SKIN_STATE.clear()
    _SKIN_STATE.update(
        {
            "n": n,
            "g1": g1,
            "g2": g2,
            "c1_ox": c1_ox,
            "c1_oy": c1_oy,
            "c1_isz": c1_isz,
            "c2_ox": c2_ox,
            "c2_oy": c2_oy,
            "nb1": nb1,
            "nb2": nb2,
            "sin_lut": sin_lut,
            "sin_lut_n": sin_lut_n,
            "sin_mask": sin_lut_n - 1,
            "exp_lut": exp_lut,
            "exp_lut_max": exp_lut_max,
            "exp_lut_scale": exp_lut_scale,
            "strength": 3.25,
        }
    )

    bands = [(y, min(y + 128, n)) for y in range(0, n, 128)]
    parts = _parallel_map(_skin_pore_height_band, bands, max_workers=16)

    height = array.array("f")
    cav = bytearray()
    rough = bytearray()
    for hb, cb, rb in parts:
        height.extend(hb)
        cav.extend(cb)
        rough.extend(rb)

    _SKIN_STATE["height"] = height
    _SKIN_STATE["cav"] = bytes(cav)
    _SKIN_STATE["rough"] = bytes(rough)

    rgba_bands = _parallel_map(_skin_pore_normal_band, bands, max_workers=16)
    _SKIN_STATE.clear()

    img2048 = Image.frombytes("RGBA", (n, n), b"".join(rgba_bands))
    return write_png_with_prov(
        img2048,
        out_dir,
        "skin-pore-detail.png",
        {
            "tileable": True,
            "native_resolution": 2048,
            "primary_pore_grid": g1,
            "secondary_pore_grid": g2,
            "langer_micro_sulci": True,
            "cavity_ao_range": [0.40, 1.00],
            "channels": {
                "R": "tangent_normal_x",
                "G": "tangent_normal_y",
                "B": "pore_sulcus_cavity_ao",
                "A": "sebum_micro_roughness",
            },
        },
    )


# ==============================================================================
# 1B. NATIVE 1024x1024 TILEABLE WOVEN CLOTH MICRO-WEAVE DETAIL MAP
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
# 1C. NATIVE 1024x1024 TILEABLE VOLUMETRIC FUR / PEACH-FUZZ / STUBBLE SHELL MAP
# ==============================================================================

def generate_fur_fiber_shells(out_dir):
    """Synthesize native 1024x1024 seamlessly tileable multi-shell fur, stubble,
    wool-nap, and vellus peach-fuzz fiber atlas for `people_hero_fur.wgsl`.

    Channels:
      R = primary tapered individual fur/stubble strand height (0..255; thick root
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

            # 1) Primary tapered fur/stubble/wool fibers (max height over 3x3 periodic cells)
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


# ==============================================================================
# 2. 1024x1024 FACIAL ZONE ROUGHNESS / THICKNESS / WRINKLE ATLAS
# ==============================================================================

def generate_face_zones(out_dir):
    """Generate 1024x1024 anatomical facial zone mask atlas.

    Channels:
      R = surface roughness / oiliness zone (lips ~0.22, nose/forehead T-zone ~0.32,
          cheeks ~0.50, brow/scalp ~0.62)
      G = local SSS thickness (0.14 thin ears/nostrils/lips -> 0.92 thick cranium/cheeks)
      B = frown / brow-furrow / glabella wrinkle intensity (0..1)
      A = smile / crow's-feet / nasolabial wrinkle intensity (0..1)
    """
    n = 512
    buf = bytearray(n * n * 4)

    def gauss(u, v, cu, cv, su, sv):
        du = (u - cu) / su
        dv = (v - cv) / sv
        return math.exp(-0.5 * (du * du + dv * dv))

    for y in range(n):
        v = y / (n - 1)
        row_off = y * n
        for x in range(n):
            u = x / (n - 1)
            # Symmetric facial coordinate around center u=0.5
            su = abs(u - 0.5)

            # R: Anatomical facial oiliness / roughness zones
            rough = 0.50  # matte cheeks baseline
            # Oily forehead T-zone & nose bridge/tip
            t_forehead = gauss(su, v, 0.0, 0.28, 0.14, 0.065)
            t_nose = gauss(su, v, 0.0, 0.48, 0.042, 0.085)
            t_chin = gauss(su, v, 0.0, 0.74, 0.065, 0.045)
            rough -= 0.17 * max(t_forehead, t_nose) + 0.08 * t_chin
            # Moist specular lips (~0.22 roughness)
            lips = gauss(su, v, 0.0, 0.635, 0.072, 0.025)
            rough = rough * (1.0 - lips) + 0.22 * lips
            # Slightly smoother wet eyelid margins
            lids = gauss(su, v, 0.115, 0.415, 0.048, 0.016)
            rough = rough * (1.0 - 0.45 * lids) + 0.28 * (0.45 * lids)
            # Matte hairline/brow/neck edges
            hairline = smoothstep(0.18, 0.08, v)
            rough += 0.14 * hairline
            rough = clamp(rough, 0.18, 0.78)

            # G: Local SSS backlit thickness (low = translucent crimson glow when backlit)
            thick = 0.78
            # Thin translucent outer ears
            ears = gauss(su, v, 0.36, 0.49, 0.055, 0.085)
            # Thin nostril alae & nose tip
            nostrils = gauss(su, v, 0.036, 0.545, 0.026, 0.022) + 0.65 * gauss(su, v, 0.0, 0.525, 0.028, 0.025)
            # Thin translucent lips & eyelids
            thick -= 0.60 * ears + 0.48 * clamp(nostrils) + 0.42 * lips + 0.24 * lids
            thick = clamp(thick, 0.12, 0.96)

            # B: Frown / angry wrinkle mask (glabella vertical "11" lines + horizontal forehead ridges)
            glab_env = gauss(su, v, 0.026, 0.365, 0.028, 0.036)
            glab_lines = 0.5 + 0.5 * math.cos(su * 165.0)
            fore_env = gauss(su, v, 0.0, 0.285, 0.16, 0.048)
            fore_lines = 0.5 + 0.5 * math.sin((v - 0.24) * 190.0 + 1.8 * math.cos(su * 14.0))
            nose_scrunch = gauss(su, v, 0.0, 0.435, 0.045, 0.024) * (0.5 + 0.5 * math.sin(v * 230.0))
            frown = clamp(0.85 * glab_env * glab_lines + 0.58 * fore_env * fore_lines + 0.50 * nose_scrunch)

            # A: Smile wrinkle mask (crow's feet beside outer eye corners + nasolabial fold arcs)
            crow_env = gauss(su, v, 0.195, 0.425, 0.045, 0.038)
            ang = math.atan2(v - 0.420, max(su - 0.165, 1e-4))
            crow_rays = 0.5 + 0.5 * math.cos(ang * 14.0)
            # Nasolabial curved fold from nostril wing down past mouth corner
            nl_u = 0.042 + 0.095 * clamp((v - 0.52) / 0.16)
            nl_dist = abs(su - nl_u)
            nl_env = smoothstep(0.51, 0.54, v) * smoothstep(0.71, 0.66, v)
            nasolabial = math.exp(-0.5 * (nl_dist / 0.014) ** 2) * nl_env
            under_eye = gauss(su, v, 0.115, 0.455, 0.055, 0.016) * (0.5 + 0.5 * math.sin(v * 240.0))
            smile = clamp(0.85 * crow_env * crow_rays + 0.90 * nasolabial + 0.45 * under_eye)

            o = (row_off + x) * 4
            buf[o] = int(rough * 255.0 + 0.5)
            buf[o + 1] = int(thick * 255.0 + 0.5)
            buf[o + 2] = int(frown * 255.0 + 0.5)
            buf[o + 3] = int(smile * 255.0 + 0.5)

    img = resize_rgba_independent(
        Image.frombytes("RGBA", (n, n), bytes(buf)),
        (1024, 1024),
        resample=Image.Resampling.BICUBIC,
    )
    return write_png_with_prov(
        img,
        out_dir,
        "face-zones.png",
        {
            "channels": {
                "R": "roughness_oiliness_zone",
                "G": "sss_local_thickness",
                "B": "frown_wrinkle_mask",
                "A": "smile_wrinkle_mask",
            }
        },
    )


# ==============================================================================
# 3. ANATOMICAL IRIS + SCLERA + LIMBUS TEXTURES (4x2 ATLAS + 5 STANDALONE)
# ==============================================================================

IRIS_PALETTES = {
    "brown": {
        "outer": (94, 56, 30),
        "mid": (132, 82, 42),
        "collarette": (186, 128, 54),
        "crypt": (46, 26, 14),
        "limbus": (32, 24, 22),
        "seed": 11,
    },
    "hazel": {
        "outer": (78, 96, 62),
        "mid": (122, 118, 66),
        "collarette": (196, 134, 48),
        "crypt": (42, 48, 30),
        "limbus": (34, 42, 34),
        "seed": 23,
    },
    "blue": {
        "outer": (66, 114, 158),
        "mid": (118, 166, 206),
        "collarette": (182, 174, 138),
        "crypt": (34, 62, 96),
        "limbus": (28, 44, 64),
        "seed": 37,
    },
    "green": {
        "outer": (58, 104, 72),
        "mid": (106, 148, 96),
        "collarette": (194, 144, 58),
        "crypt": (30, 56, 38),
        "limbus": (24, 42, 34),
        "seed": 53,
    },
    "dark-brown": {
        "outer": (54, 32, 20),
        "mid": (78, 46, 26),
        "collarette": (118, 74, 38),
        "crypt": (26, 15, 10),
        "limbus": (20, 14, 14),
        "seed": 71,
    },
    "amber": {
        "outer": (134, 86, 34),
        "mid": (188, 128, 46),
        "collarette": (222, 168, 66),
        "crypt": (68, 40, 16),
        "limbus": (44, 30, 20),
        "seed": 89,
    },
    "steel-blue": {
        "outer": (78, 96, 114),
        "mid": (126, 146, 164),
        "collarette": (166, 156, 128),
        "crypt": (40, 52, 66),
        "limbus": (30, 38, 48),
        "seed": 103,
    },
    "warm-chestnut": {
        "outer": (108, 58, 30),
        "mid": (152, 86, 44),
        "collarette": (204, 132, 56),
        "crypt": (52, 26, 14),
        "limbus": (36, 24, 20),
        "seed": 127,
    },
}


def render_iris_tile(size, pal):
    """Render one photographic anatomical iris + scalloped collarette + 2D Fuchs' crypts
    + contraction furrows + iris freckles + feathered dark limbal ring + sclera at `size x size`."""
    seed = pal["seed"]
    nbins = 1024
    fiber_macro = [0.0] * nbins
    fiber_mid = [0.0] * nbins
    fiber_fine = [0.0] * nbins
    coll_r = [0.0] * nbins
    limb_wob = [0.0] * nbins
    pup_ruff = [0.0] * nbins

    rng = random.Random(seed)
    tau = 2.0 * math.pi
    sin = math.sin
    cos = math.cos
    exp = math.exp
    sqrt = math.sqrt
    atan2 = math.atan2

    # 3 octaves of radial stromal collagen trabeculae (macro bundles -> primary -> fine fibrils)
    ph_macro = [(rng.uniform(0.0, tau), rng.randint(14, 32), rng.uniform(0.35, 1.0)) for _ in range(7)]
    ph_mid = [(rng.uniform(0.0, tau), rng.randint(36, 88), rng.uniform(0.30, 1.0)) for _ in range(8)]
    ph_fine = [(rng.uniform(0.0, tau), rng.randint(96, 192), rng.uniform(0.25, 0.9)) for _ in range(7)]

    # 28 localized 2D Fuchs' crypts (diamond/teardrop stromal depressions with bright displaced rims)
    crypts = [
        (
            rng.uniform(0.0, tau),         # angle
            rng.uniform(0.042, 0.115),     # half angular width
            rng.uniform(0.225, 0.365),     # radial center
            rng.uniform(0.032, 0.068),     # radial half-length
            rng.uniform(0.65, 1.0),        # depth weight
        )
        for _ in range(28)
    ]
    # 5 organic melanin nevi (iris pigment freckles — strongest on hazel/green/amber/blue)
    nevi = [
        (
            rng.uniform(0.0, tau),
            rng.uniform(0.24, 0.39),
            rng.uniform(0.010, 0.022),
            rng.uniform(0.35, 0.72),
        )
        for _ in range(5)
    ]

    for i in range(nbins):
        th = tau * i / nbins
        fm = sum(a * sin(th * fr + ph) for ph, fr, a in ph_macro)
        fd = sum(a * cos(th * fr + ph) for ph, fr, a in ph_mid)
        ff = sum(a * sin(th * fr + ph) for ph, fr, a in ph_fine)
        fiber_macro[i] = clamp(0.5 + 0.155 * fm)
        fiber_mid[i] = clamp(0.5 + 0.165 * fd)
        fiber_fine[i] = clamp(0.5 + 0.145 * ff)
        # Delicate fibrous scalloped collarette boundary (organic lace, never a cartoon star)
        coll_r[i] = (
            0.228
            + 0.011 * sin(th * 7.0 + seed * 0.7)
            + 0.008 * cos(th * 13.0 - seed * 0.4)
            + 0.005 * sin(th * 23.0 + seed * 1.3)
            + 0.003 * cos(th * 37.0 - seed * 0.9)
        )
        # Anatomically circular corneal-scleral limbus & velvety pupil margin (micro-organic only!)
        limb_wob[i] = 0.0012 * sin(th * 5.0 + seed) + 0.0007 * cos(th * 13.0 - seed * 0.5)
        pup_ruff[i] = 0.0006 * sin(th * 19.0 + seed * 0.3)

    # Pre-bin crypts into 64 angular sectors so pixel loop checks only ~2 nearby crypts instead of 28!
    n_sec = 64
    crypt_bins = [[] for _ in range(n_sec)]
    for cr in crypts:
        ca, cw = cr[0], cr[1]
        for s_i in range(n_sec):
            s_th = tau * (s_i + 0.5) / n_sec
            d = abs(((s_th - ca + math.pi) % tau) - math.pi)
            if d < cw + (tau / n_sec) * 0.75:
                crypt_bins[s_i].append(cr)

    outer = pal["outer"]
    mid = pal["mid"]
    coll = pal["collarette"]
    crypt_c = pal["crypt"]
    limbus = pal["limbus"]

    buf = bytearray(size * size * 4)
    half = (size - 1) * 0.5
    inv_half = 1.0 / half
    inv_tau = 1.0 / tau
    nbins_mask = nbins - 1

    for y in range(size):
        dy = (y - half) * inv_half
        row = y * size
        for x in range(size):
            dx = (x - half) * inv_half
            r = sqrt(dx * dx + dy * dy) * 0.5
            th = atan2(dy, dx)
            if th < 0.0:
                th += tau

            # Authentic straight-radiating braided collagen trabeculae (subtle organic shear, zero sine-wiggle!)
            u_th = th * inv_tau
            bi0 = int(u_th * nbins) & nbins_mask
            bi1 = int(((th + 0.016 * sin(r * 14.0 + th * 3.0 + seed * 0.2)) * inv_tau) * nbins) & nbins_mask
            bi2 = int(((th - 0.014 * cos(r * 19.0 - th * 5.0 - seed * 0.3)) * inv_tau) * nbins) & nbins_mask
            bi3 = int(((th + 0.010 * sin(r * 26.0 + th * 7.0 + seed * 0.5)) * inv_tau) * nbins) & nbins_mask

            r_limb = r + limb_wob[bi0]
            if r_limb < 0.502:
                cr_rad = coll_r[bi0]
                t_mid = smoothstep(0.15, 0.37, r)

                # Multi-octave braided radial trabeculae + micro-relief ridge highlight
                f_mac = fiber_macro[bi1]
                f_mid = fiber_mid[bi2]
                f_fin = fiber_fine[bi3]
                fib = 0.42 * f_mac + 0.36 * f_mid + 0.22 * f_fin
                # Azimuthal micro-derivative gives each trabecula crisp 3D cylindrical relief!
                f_next = 0.55 * fiber_mid[(bi2 + 2) & nbins_mask] + 0.45 * fiber_fine[(bi3 + 2) & nbins_mask]
                f_prev = 0.55 * fiber_mid[(bi2 - 2) & nbins_mask] + 0.45 * fiber_fine[(bi3 - 2) & nbins_mask]
                dfib = (f_next - f_prev) * 0.55

                # Subtle concentric contraction furrows (arcs of Fuchs) near outer ciliary ring
                fur_env = smoothstep(0.30, 0.38, r) * (1.0 - smoothstep(0.41, 0.45, r))
                fur_wave = sin(r * 128.0 + f_mac * 2.2 + seed * 0.4)
                furrow = 0.11 * (1.0 - abs(fur_wave)) ** 3 * fur_env

                # Base stromal blend from inner ciliary zone -> darker peripheral stroma
                r_c = mid[0] * (1.0 - t_mid) + outer[0] * t_mid
                g_c = mid[1] * (1.0 - t_mid) + outer[1] * t_mid
                b_c = mid[2] * (1.0 - t_mid) + outer[2] * t_mid

                # Deep stromal troughs vs bright raised collagen trabeculae
                strand_boost = 0.60 + 0.80 * (fib ** 1.15) + 0.24 * dfib - furrow
                r_c *= strand_boost
                g_c *= strand_boost
                b_c *= strand_boost

                # Localized 2D Fuchs' crypts (dark diamond depressions + bright displaced fiber rim!)
                sec = int(u_th * n_sec) & (n_sec - 1)
                crypt_d = 0.0
                crypt_rim = 0.0
                for ca, cw, cr_c, dr_c, wt in crypt_bins[sec]:
                    d_r = (r - cr_c) / dr_c
                    if -1.35 < d_r < 1.35:
                        d_a = abs(((th - ca + math.pi) % tau) - math.pi) / cw
                        if d_a < 1.35:
                            q = d_a * d_a + d_r * d_r
                            if q < 1.6:
                                p_in = exp(-3.4 * q) * wt
                                if p_in > crypt_d:
                                    crypt_d = p_in
                                rim_q = (sqrt(q) - 0.92)
                                p_rim = exp(-14.0 * rim_q * rim_q) * wt * 0.28
                                if p_rim > crypt_rim:
                                    crypt_rim = p_rim

                if crypt_rim > 0.01:
                    r_c *= (1.0 + 0.32 * crypt_rim)
                    g_c *= (1.0 + 0.32 * crypt_rim)
                    b_c *= (1.0 + 0.28 * crypt_rim)
                if crypt_d > 0.01:
                    cm = clamp(crypt_d * 0.86)
                    r_c = r_c * (1.0 - cm) + crypt_c[0] * cm
                    g_c = g_c * (1.0 - cm) + crypt_c[1] * cm
                    b_c = b_c * (1.0 - cm) + crypt_c[2] * cm

                # Delicate fibrous collarette lace ridge + radial pupillary filaments
                d_coll = (r - cr_rad) / 0.018
                coll_ridge = exp(-d_coll * d_coll) * (0.48 + 0.52 * f_mid + 0.24 * f_fin)
                inner_zone = (1.0 - smoothstep(0.145, cr_rad + 0.012, r)) * (0.38 + 0.30 * f_mid)
                cw_mix = clamp(coll_ridge * 0.72 + inner_zone * 0.45)
                r_c = r_c * (1.0 - cw_mix) + coll[0] * cw_mix
                g_c = g_c * (1.0 - cw_mix) + coll[1] * cw_mix
                b_c = b_c * (1.0 - cw_mix) + coll[2] * cw_mix

                # Subtle organic iris melanin nevi / freckles
                for na, nr, nrad, nw in nevi:
                    ddx_n = dx * 0.5 - nr * cos(na)
                    ddy_n = dy * 0.5 - nr * sin(na)
                    nq = (ddx_n * ddx_n + ddy_n * ddy_n) / (nrad * nrad)
                    if nq < 3.0:
                        nm = exp(-2.2 * nq) * nw * 0.58
                        r_c = r_c * (1.0 - nm) + 68.0 * nm
                        g_c = g_c * (1.0 - nm) + 38.0 * nm
                        b_c = b_c * (1.0 - nm) + 18.0 * nm

                # Smooth circular dark corneal-scleral limbal ring (feathered inner & outer edge!)
                limb = smoothstep(0.400, 0.452, r_limb) * (1.0 - smoothstep(0.470, 0.498, r_limb))
                limb_s = limb * (0.86 + 0.08 * f_mac)
                r_c = r_c * (1.0 - limb_s) + limbus[0] * limb_s
                g_c = g_c * (1.0 - limb_s) + limbus[1] * limb_s
                b_c = b_c * (1.0 - limb_s) + limbus[2] * limb_s

                # Soft dark pupillary margin + smooth velvety circular pupil core
                r_p = r + pup_ruff[bi0]
                ruff = exp(-((r_p - 0.146) / 0.008) ** 2) * 0.42
                r_c *= (1.0 - ruff * 0.65)
                g_c *= (1.0 - ruff * 0.68)
                b_c *= (1.0 - ruff * 0.72)
                pup = 1.0 - smoothstep(0.130, 0.148, r_p)
                r_c = r_c * (1.0 - pup) + 6.0 * pup
                g_c = g_c * (1.0 - pup) + 5.0 * pup
                b_c = b_c * (1.0 - pup) + 6.0 * pup

                # Soft translucent blend into porcelain sclera across outer limbus
                scl_blend = smoothstep(0.464, 0.498, r_limb)
                sr, sg, sb = 236.0, 228.0, 222.0
                r_c = r_c * (1.0 - scl_blend) + sr * scl_blend
                g_c = g_c * (1.0 - scl_blend) + sg * scl_blend
                b_c = b_c * (1.0 - scl_blend) + sb * scl_blend
            else:
                # Organic sclera: warm porcelain ivory reddening gently toward periphery + micro-veins
                periph = smoothstep(0.49, 0.72, r)
                v1 = exp(-((sin(th * 7.0 + r * 28.0 + seed) * 0.5 + 0.5) * 16.0))
                v2 = exp(-((cos(th * 13.0 - r * 36.0 + seed * 1.7) * 0.5 + 0.5) * 20.0))
                vein = (0.65 * v1 + 0.35 * v2) * periph * 0.48
                r_c = 238.0 - 10.0 * periph + 16.0 * vein
                g_c = 230.0 - 36.0 * periph - 38.0 * vein
                b_c = 224.0 - 40.0 * periph - 40.0 * vein

            o = (row + x) * 4
            buf[o] = int(clamp(r_c, 0.0, 255.0))
            buf[o + 1] = int(clamp(g_c, 0.0, 255.0))
            buf[o + 2] = int(clamp(b_c, 0.0, 255.0))
            buf[o + 3] = 255
    return Image.frombytes("RGBA", (size, size), bytes(buf))


def _render_iris_worker(args):
    idx, name = args
    # Render at 768x768 and Lanczos-downsample to 512x512 for silky photographic AA in the 2K atlas!
    tile768 = render_iris_tile(768, IRIS_PALETTES[name])
    tile512 = tile768.resize((512, 512), resample=Image.Resampling.LANCZOS)
    return idx, tile512.tobytes()


def generate_iris_atlas(out_dir):
    """Build the 4-by-2 iris atlas."""
    order = ["brown", "hazel", "blue", "green", "dark-brown", "amber", "steel-blue", "warm-chestnut"]
    results = _parallel_map(_render_iris_worker, list(enumerate(order)), max_workers=8)
    atlas = Image.new("RGBA", (2048, 1024), (236, 228, 222, 255))
    for idx, raw512 in results:
        tile512 = Image.frombytes("RGBA", (512, 512), raw512)
        col = idx % 4
        row = idx // 4
        atlas.paste(tile512, (col * 512, row * 512))
    return write_png_with_prov(
        atlas,
        out_dir,
        "iris-atlas.png",
        {
            "grid": [4, 2],
            "cell_px": [512, 512],
            "indices": {str(i): n for i, n in enumerate(order)},
        },
    )


# ==============================================================================
# 4. NATIVE 2048x2048 MULTI-LAYER HAIR STRAND CARD ATLAS + FLOW MAP (8 COLUMNS)
# ==============================================================================

_HAIR_COL_SPECS = [
    # (col_i, n_strands, base_half_w_px, wave_amp_px, wave_freq, tip_taper, opacity_gain, spread, n_sublocks)
    (0, 128, 1.75, 9.0, 1.2, 0.72, 0.94, 0.41, 4),   # col 0: airy 4-sublock inner volume clump (transparent channels!)
    (1, 118, 1.65, 11.5, 1.5, 0.70, 0.92, 0.40, 4),  # col 1: sculpted 4-sublock smooth lock
    (2, 108, 1.55, 16.5, 1.8, 0.66, 0.90, 0.39, 3),  # col 2: flowing 3-sublock S-wave lock
    (3, 102, 1.48, 21.0, 2.1, 0.64, 0.88, 0.39, 3),  # col 3: twin/triple parted mid-lock
    (4, 94, 1.42, 15.0, 1.4, 0.62, 0.86, 0.38, 3),   # col 4: sleek tapered feathered ribbon
    (5, 86, 1.32, 23.0, 2.2, 0.58, 0.84, 0.37, 3),   # col 5: airy broken outer silhouette lock
    (6, 76, 1.22, 26.0, 2.5, 0.54, 0.80, 0.36, 2),   # col 6: wispy outer accent lock
    (7, 68, 1.10, 28.0, 2.0, 0.50, 0.78, 0.35, 2),   # col 7: gossamer hairline baby-hairs & flyaways
]


def _render_hair_column(spec):
    col_i, n_strands, base_hw, wave_amp, wave_freq, tip_taper, op_gain, spread, n_sublocks = spec
    col_w = 256
    H = 2048
    n_px = col_w * H

    alpha_buf = [0.0] * n_px
    flowx_buf = [0.5] * n_px
    flowy_buf = [1.0] * n_px
    root_buf = [0.0] * n_px
    id_buf = [0.5] * n_px
    curv_buf = [0.5] * n_px
    depth_buf = [0.0] * n_px

    # Per-column deterministic RNG so column output is 100% identical across sequential & parallel runs
    rng = random.Random(4207 + col_i * 997)
    x_center = col_w * 0.5
    clump_phase = rng.uniform(0.0, 2.0 * math.pi)
    tau = 2.0 * math.pi
    sin = math.sin
    cos = math.cos
    hypot = math.hypot
    sqrt = math.sqrt
    floor = math.floor
    ceil = math.ceil

    # Distinct organic sub-lock centers separated by real transparent inter-lock air channels!
    sub_centers = []
    sub_phases = []
    for sb in range(n_sublocks):
        frac = (sb + 0.5) / n_sublocks - 0.5  # -0.375..+0.375
        sub_centers.append(frac * spread * 1.85 + rng.uniform(-0.03, 0.03))
        sub_phases.append(clump_phase + rng.uniform(-0.55, 0.55))

    strands = []
    for si in range(n_strands):
        # Back-to-front depth progression (0.14 deep buried fibers .. 1.00 outer sunlit strands)
        depth = 0.14 + 0.86 * ((si + 0.5) / n_strands)
        is_fly = (si % 6 == 0) and (si > n_strands // 6)
        sb = si % n_sublocks
        # Keep non-flyaway strands tightly clustered inside their sub-lock so channels stay open!
        sub_sigma = (spread / n_sublocks) * (0.68 if is_fly else 0.27)
        u_off = sub_centers[sb] + rng.gauss(0.0, sub_sigma)
        u_off = clamp(u_off, -spread * (1.06 if is_fly else 0.94), spread * (1.06 if is_fly else 0.94))
        s_id = rng.uniform(0.04, 0.98)
        # Long organic feathery root stagger across v = 0.00..0.22 & tip stagger across v = 0.64..0.995
        s_start = rng.triangular(0.0, 0.22, 0.06 if col_i < 5 else 0.10)
        s_end = rng.triangular(0.64 if (col_i >= 5 or is_fly) else 0.68, 0.995, 0.88 if col_i < 5 else 0.82)
        s_len = max(0.38, s_end - s_start)
        s_amp = wave_amp * rng.uniform(0.74, 1.24) * (1.26 if is_fly else 1.0)
        s_ph = sub_phases[sb] + rng.uniform(-0.35, 0.35) + (rng.uniform(-0.6, 0.6) if is_fly else 0.0)
        s_hw = base_hw * rng.uniform(0.68, 1.22) * (0.68 if is_fly else 1.0)
        s_converge = rng.uniform(0.24, 0.72) * (0.55 if is_fly else 1.0)
        s_subfreq = wave_freq * rng.uniform(0.90, 1.12)
        strands.append((depth, u_off, s_id, s_start, s_len, s_amp, s_ph, s_hw, s_converge, s_subfreq))

    inv_hm1 = 1.0 / (H - 1)
    for depth, u_off, s_id, s_start, s_len, s_amp, s_ph, s_hw, s_converge, s_subfreq in strands:
        y0 = int(s_start * H)
        y1 = int(min(1.0, s_start + s_len) * H)
        span = max(y1 - y0, 1)
        inv_span = 1.0 / span
        h_over_span = H * inv_span
        two_pi_wf = tau * s_subfreq

        for y in range(y0, y1):
            t = (y - y0) * inv_span
            v_global = y * inv_hm1
            # Long silky translucent root fade (v = 0..0.22) + delicate pinpoint tapered tip (v = 0.66..1.0)
            root_env = smoothstep(0.0, 0.18, v_global) * smoothstep(0.0, 0.13, t)
            tip_env = (1.0 - smoothstep(tip_taper * 0.62, 1.0, t)) * (1.0 - smoothstep(0.86, 1.0, v_global))
            taper = root_env * tip_env
            if taper <= 0.004:
                continue

            hw = max(0.50, s_hw * (0.34 + 0.72 * (tip_env ** 0.78) * (0.58 + 0.42 * root_env)))
            pinch = 1.0 - s_converge * (t ** 1.55)
            ang = two_pi_wf * v_global + s_ph
            sway_env = 0.22 + 0.78 * t
            cx = x_center + u_off * col_w * pinch + s_amp * sin(ang) * sway_env
            dx_dv = (
                -u_off * col_w * s_converge * 1.55 * (t ** 0.55) * h_over_span
                + s_amp * two_pi_wf * cos(ang) * sway_env
            )
            tx = dx_dv / H
            tl = hypot(tx, 1.0)
            tx /= tl
            ty = 1.0 / tl
            fx_enc = clamp(tx * 0.5 + 0.5)
            fy_enc = clamp(ty * 0.5 + 0.5)
            curv = clamp(0.5 + u_off * 1.1)

            ix0 = max(2, int(floor(cx - hw - 1.1)))
            ix1 = min(col_w - 3, int(ceil(cx + hw + 1.1)))
            row_off = y * col_w
            root_val = clamp(v_global * 0.85 + t * 0.15)
            inv_hw = 1.0 / max(hw, 0.55)
            for x in range(ix0, ix1 + 1):
                d = abs(x - cx)
                cov = clamp(1.0 - max(0.0, d - (hw - 0.90)) / 1.15) * taper * op_gain
                if cov <= 0.01:
                    continue
                idx = row_off + x
                old_a = alpha_buf[idx]
                alpha_buf[idx] = cov + old_a * (1.0 - cov)
                if cov > 0.18 or depth >= depth_buf[idx]:
                    w = clamp(cov * 1.18)
                    omw = 1.0 - w
                    flowx_buf[idx] = flowx_buf[idx] * omw + fx_enc * w
                    flowy_buf[idx] = flowy_buf[idx] * omw + fy_enc * w
                    root_buf[idx] = root_buf[idx] * omw + root_val * w
                    id_buf[idx] = id_buf[idx] * omw + s_id * w
                    curv_buf[idx] = curv_buf[idx] * omw + curv * w
                    # Cylindrical cross-section depth AO: dark inter-strand micro-grooves -> bright fiber crowns
                    dn = d * inv_hw
                    cyl = sqrt(max(0.0, 1.0 - dn * dn)) if dn < 1.0 else 0.0
                    d_val = depth * (0.45 + 0.55 * cyl) * (0.42 + 0.58 * cov)
                    if d_val > depth_buf[idx]:
                        depth_buf[idx] = d_val

    atlas_col = bytearray(n_px * 4)
    flow_col = bytearray(n_px * 4)
    for i in range(n_px):
        o = i * 4
        atlas_col[o] = int(clamp(alpha_buf[i]) * 255.0 + 0.5)
        atlas_col[o + 1] = int(clamp(flowx_buf[i]) * 255.0 + 0.5)
        atlas_col[o + 2] = int(clamp(root_buf[i]) * 255.0 + 0.5)
        atlas_col[o + 3] = int(clamp(id_buf[i]) * 255.0 + 0.5)

        flow_col[o] = int(clamp(flowx_buf[i]) * 255.0 + 0.5)
        flow_col[o + 1] = int(clamp(flowy_buf[i]) * 255.0 + 0.5)
        flow_col[o + 2] = int(clamp(curv_buf[i]) * 255.0 + 0.5)
        flow_col[o + 3] = int(clamp(depth_buf[i]) * 255.0 + 0.5)
    return col_i, bytes(atlas_col), bytes(flow_col)


def generate_hair_strand_atlases(out_dir):
    """Generate native 2048x2048 8-column multi-layer hair card atlases:

    `hair-strands-atlas.png`:
      R = soft anti-aliased strand alpha (0..1, feathery translucent root -> pinpoint tips)
      G = tangent flow X (0.5 = straight vertical down +V)
      B = root-to-tip gradient (0 = root at V=0 .. 1 = tapered tip at V=1)
      A = per-strand ID noise (0..1, breaks up uniform specular bands)

    `hair-strands-flow.png`:
      R = tangent flow X (0.5 = 0.0)
      G = tangent flow Y (1.0 = +1.0 down toward tip)
      B = clump cross-sectional curvature (0..1)
      A = strand depth / ambient occlusion (0.14 buried inner fibers .. 1.00 outer top strands)
    """
    W, H = 2048, 2048
    col_w = W // 8
    results = _parallel_map(_render_hair_column, _HAIR_COL_SPECS, max_workers=8)

    img_atlas = Image.new("RGBA", (W, H), (0, 128, 0, 128))
    img_flow = Image.new("RGBA", (W, H), (128, 255, 128, 0))
    for col_i, a_raw, f_raw in results:
        img_atlas.paste(Image.frombytes("RGBA", (col_w, H), a_raw), (col_i * col_w, 0))
        img_flow.paste(Image.frombytes("RGBA", (col_w, H), f_raw), (col_i * col_w, 0))

    p_atlas = write_png_with_prov(
        img_atlas,
        out_dir,
        "hair-strands-atlas.png",
        {
            "native_resolution": 2048,
            "columns": 8,
            "strands_per_column": [s[1] for s in _HAIR_COL_SPECS],
            "channels": {
                "R": "soft_alpha",
                "G": "tangent_flow_x",
                "B": "root_to_tip",
                "A": "strand_id",
            },
        },
    )
    p_flow = write_png_with_prov(
        img_flow,
        out_dir,
        "hair-strands-flow.png",
        {
            "native_resolution": 2048,
            "columns": 8,
            "strands_per_column": [s[1] for s in _HAIR_COL_SPECS],
            "channels": {
                "R": "tangent_flow_x",
                "G": "tangent_flow_y",
                "B": "clump_curvature",
                "A": "strand_depth_ao",
            },
        },
    )
    return {"hair-strands-atlas.png": p_atlas, "hair-strands-flow.png": p_flow}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    generate_skin_pore_detail(args.out)
    generate_cloth_weave_detail(args.out)
    generate_fur_fiber_shells(args.out)
    generate_face_zones(args.out)
    generate_iris_atlas(args.out)
    generate_hair_strand_atlases(args.out)


if __name__ == "__main__":
    main()

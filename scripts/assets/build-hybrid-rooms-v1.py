#!/usr/bin/env python3
"""Build Stage 2 Hybrid Interiors assets for Earth Online (`--hybrid-rooms`).

Deterministic headless Blender 5.3 generator producing:
  1. 8 Tier A low-poly PBR 3D furniture cluster GLBs (`public/assets/interiors/kits/*.glb`):
       0: cafe_dining      1: retail_boutique  2: bar_lounge       3: tower_lobby
       4: victorian_parlor 5: sf_apartment     6: fidi_office      7: market_deli
     - 600-1,400 tris each, clean outward normals, floor-grounded at y = 0.0,
       normalized glTF Y-up room coordinates x in [-1.4, 1.4], y in [0.0, 2.7],
       z in [-2.4, -0.2] (z = 0 is the interior window glass plane; -Z is into room).
     - Single PBR material (`furniture_pbr`) with 4 embedded 512x512 baseline SOF0
       JPEG textures: baseColor (sRGB), normal (linear +Y), ORM (linear R=AO, G=Rough,
       B=Metallic, shared by occlusionTexture), and emissive (sRGB).

  2. 24 Tier B multi-layer Cycles orthographic room bakes (`public/assets/interiors/atlas/*.png`):
       0..8   FiDi offices        8..16  SF Victorian/Edwardian & apartments
       16..18 Grand tower lobbies 18..24 Ground-floor retail / cafes / bars / markets
     - 4 RGBA8 512x512 PNGs per room (2x2 quadrants of 256x256, PNG row 0 = top):
         room_XX_c0.png (sRGB):   Q00 Back, Q10 Left, Q01 Right, Q11 Ceiling (RGB=albedo*AO, A=emit)
         room_XX_c1.png (sRGB):   Q00 Floor (RGB=albedo*AO, A=emit);
                                  Q10 Card0 (0.14D), Q01 Card1 (0.42D), Q11 Card2 (0.72D)
                                  (RGB=straight dilated albedo*AO, A=coverage alpha)
         room_XX_n0.png (linear): Q00 Back, Q10 Left, Q01 Right, Q11 Ceiling
                                  (RG=tangent normal xy, B=roughness, A=Cycles night_lm)
         room_XX_n1.png (linear): Q00 Floor (RG=normal xy, B=roughness, A=night_lm);
                                  Q10/Q01/Q11 Cards 0/1/2 (RG=dilated normal xy, B=rough, A=card_emit)

  3. Provenance manifest (`public/assets/interiors/hybrid-rooms-v1.provenance.json`)
     with exact byte lengths, SHA-256 digests, bounds, and scriptSha256.

Usage:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \\
      --python scripts/assets/build-hybrid-rooms-v1.py -- [options]
  or directly:
  BLENDER_BIN=/Applications/Blender.app/Contents/MacOS/Blender \\
      python3 scripts/assets/build-hybrid-rooms-v1.py [options]

Options:
  --cpu                 Force Cycles CPU (default: Metal GPU for room renders)
  --kits-only           Build only the 8 Tier A furniture kit GLBs
  --rooms-only          Build only the 24 Tier B atlas room PNGs
  --rooms 0,8,16,18     Bake only the listed room indices (implies --no-manifest)
  --samples N           Cycles samples per orthographic pass (default: 24)
  --bake-px N           Supersampled bake size for GLB atlases (default: 512 or 1024; default 1024)
  --contact-sheet DIR   Render 3D GLB + 4-room atlas inspection sheets into DIR
  --no-manifest         Do not rewrite hybrid-rooms-v1.provenance.json
"""

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
import zlib

# Allow running directly with `python3 scripts/assets/build-hybrid-rooms-v1.py`
if 'bpy' not in sys.modules:
    try:
        import bpy  # noqa: F401
    except ImportError:
        blender_bin = os.environ.get('BLENDER_BIN', '/Applications/Blender.app/Contents/MacOS/Blender')
        cmd = [blender_bin, '-b', '--factory-startup', '--python', os.path.abspath(__file__), '--'] + sys.argv[1:]
        raise SystemExit(subprocess.call(cmd))

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SCRIPT = os.path.abspath(__file__)
OUT_ROOT = os.path.join(ROOT, 'public', 'assets', 'interiors')
KITS_DIR = os.path.join(OUT_ROOT, 'kits')
ATLAS_DIR = os.path.join(OUT_ROOT, 'atlas')
PROV_PATH = os.path.join(OUT_ROOT, 'hybrid-rooms-v1.provenance.json')

ATLAS_ROOMS = 24
ATLAS_LAYER_SIZE = 512
ATLAS_QUAD_SIZE = 256
CARD_DEPTHS = [0.14, 0.42, 0.72]
KIT_ATLAS_PX = 512
JPEG_QUALITY = 92
SHARP_ANGLE = math.radians(40.0)
TAU = math.tau

KIT_SPECS = [
    (0, 'cafe_dining', [18]),
    (1, 'retail_boutique', [19, 22]),
    (2, 'bar_lounge', [20, 23]),
    (3, 'tower_lobby', [16, 17]),
    (4, 'victorian_parlor', [8, 9, 10, 11]),
    (5, 'sf_apartment', [12, 13, 14, 15]),
    (6, 'fidi_office', [0, 1, 2, 3, 4, 5, 6, 7]),
    (7, 'market_deli', [21]),
]

ROOM_THEMES = [
    # 0..8 FiDi offices
    (0, 'office_executive', 'office', 6),
    (1, 'office_open_plan', 'office', 6),
    (2, 'office_conference', 'office', 6),
    (3, 'office_glass_partition', 'office', 6),
    (4, 'office_corner_studio', 'office', 6),
    (5, 'office_law_library', 'office', 6),
    (6, 'office_modern_loft', 'office', 6),
    (7, 'office_trading_floor', 'office', 6),
    # 8..16 SF residential
    (8, 'res_victorian_parlor', 'residential', 4),
    (9, 'res_bay_living', 'residential', 4),
    (10, 'res_dining_room', 'residential', 4),
    (11, 'res_warm_library', 'residential', 4),
    (12, 'res_bright_bedroom', 'residential', 5),
    (13, 'res_sunlit_kitchen', 'residential', 5),
    (14, 'res_boho_loft', 'residential', 5),
    (15, 'res_minimalist_flat', 'residential', 5),
    # 16..18 Grand FiDi tower lobbies
    (16, 'lobby_marble_reception', 'lobby', 3),
    (17, 'lobby_wood_brass', 'lobby', 3),
    # 18..24 Ground-floor retail / cafes / bars / markets
    (18, 'shop_artisan_cafe', 'retail', 0),
    (19, 'shop_boutique', 'retail', 1),
    (20, 'shop_neighborhood_bar', 'retail', 2),
    (21, 'shop_bakery_deli', 'retail', 7),
    (22, 'shop_bookshop', 'retail', 1),
    (23, 'shop_wine_bar', 'retail', 2),
]


# ============================================================================ Math, PNG, noise & helpers

def lin_hex(h):
    h = h.lstrip('#')
    rgb = np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float64)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def lin_rgb(h):
    v = lin_hex(h)
    return (float(v[0]), float(v[1]), float(v[2]), 1.0)


def srgb_encode(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def ss(e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _hash3(ix, iy, iz, seed):
    h = (
        (ix.astype(np.uint64) * np.uint64(0x9E3779B1))
        ^ (iy.astype(np.uint64) * np.uint64(0x85EBCA77))
        ^ (iz.astype(np.uint64) * np.uint64(0xC2B2AE3D))
        ^ np.uint64(seed)
    )
    h ^= h >> np.uint64(15)
    h *= np.uint64(0x2C1B3C6D)
    h ^= h >> np.uint64(12)
    h *= np.uint64(0x297A2D39)
    h ^= h >> np.uint64(15)
    return (h & np.uint64(0xFFFFFF)).astype(np.float64) / float(0xFFFFFF)


def vnoise(P, seed):
    Pi = np.floor(P)
    f = P - Pi
    f = f * f * (3.0 - 2.0 * f)
    Pi = Pi.astype(np.int64)
    out = np.zeros(len(P), dtype=np.float64)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1.0 - f[:, 0]) * (f[:, 1] if dy else 1.0 - f[:, 1]) * (f[:, 2] if dz else 1.0 - f[:, 2])
                out += _hash3(Pi[:, 0] + dx, Pi[:, 1] + dy, Pi[:, 2] + dz, seed) * w
    return out


def fbm(P, seed, octaves=3):
    tot = np.zeros(len(P), dtype=np.float64)
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        tot += vnoise(P * (2.0 ** o), seed + o * 1013) * amp
        norm += amp
        amp *= 0.5
    return tot / norm


def write_png_rgba(path, arr_u8):
    """Deterministic pure-Python RGBA8 PNG writer (row 0 = top of image)."""
    h, w, c = arr_u8.shape
    assert c == 4 and arr_u8.dtype == np.uint8
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def chunk(ctype, data):
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack('>I', len(data)) + ctype + data + struct.pack('>I', crc)

    # Filter byte 0 (None) before each scanline -> fast & deterministic
    rows = np.concatenate([np.zeros((h, 1), dtype=np.uint8), arr_u8.reshape(h, w * 4)], axis=1)
    comp = zlib.compress(rows.tobytes(), level=6)
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', comp) + chunk(b'IEND', b'')
    with open(path, 'wb') as f:
        f.write(png)


def dilate_rgb(rgb, valid_mask, passes=18):
    """Dilate valid RGB pixels outward into invalid/transparent regions so mipmaps & BC7 never bleed dark halos."""
    out = rgb.copy()
    mask = valid_mask.copy()
    if not mask.any():
        return out
    if mask.all():
        return out
    H, W = mask.shape
    for _ in range(passes):
        if mask.all():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros((H, W), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                ys0, ys1 = max(0, -dy), min(H, H - dy)
                xs0, xs1 = max(0, -dx), min(W, W - dx)
                yd0, yd1 = max(0, dy), min(H, H + dy)
                xd0, xd1 = max(0, dx), min(W, W + dx)
                m = mask[ys0:ys1, xs0:xs1]
                w = m.astype(np.float32) * (0.7 if (dx != 0 and dy != 0) else 1.0)
                acc[yd0:yd1, xd0:xd1] += out[ys0:ys1, xs0:xs1] * w[..., None]
                cnt[yd0:yd1, xd0:xd1] += w
        fill = (~mask) & (cnt > 1e-6)
        if not fill.any():
            break
        out[fill] = acc[fill] / cnt[fill, None]
        mask[fill] = True
    if (~mask).any():
        out[~mask] = out[mask].mean(axis=0)
    return out


def box_down(a, f):
    if f <= 1:
        return a
    h, w = a.shape[:2]
    return a.reshape(h // f, f, w // f, f, *a.shape[2:]).mean(axis=(1, 3))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(65536), b''):
            h.update(blk)
    return h.hexdigest()


def save_jpeg(rgb, path, encode, quality=JPEG_QUALITY):
    """Write a baseline SOF0 JPEG using Blender's image saver."""
    a = srgb_encode(rgb) if encode else np.clip(rgb, 0.0, 1.0)
    h, w = a.shape[:2]
    img = bpy.data.images.new(os.path.basename(path), w, h, alpha=False)
    img.colorspace_settings.name = 'Non-Color'
    rgba = np.concatenate([a, np.ones((h, w, 1))], axis=2).astype(np.float32)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = path
    img.file_format = 'JPEG'
    img.save(quality=quality)
    bpy.data.images.remove(img)


def reset_scene(use_gpu=False, samples=16):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    if use_gpu:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'METAL'
        prefs.get_devices()
        gpu_found = False
        for d in prefs.devices:
            if d.type == 'METAL':
                d.use = True
                gpu_found = True
            else:
                d.use = False
        sc.cycles.device = 'GPU' if gpu_found else 'CPU'
    else:
        sc.cycles.device = 'CPU'
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.cycles.seed = 42
    sc.cycles.use_animated_seed = False
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 1
    sc.cycles.transmission_bounces = 2
    sc.cycles.transparent_max_bounces = 4
    sc.cycles.volume_bounces = 0
    return sc


def select_only(obj):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


# ============================================================================ PART A: Tier A Low-Poly Furniture GLB Builder

P = dict
KIT_PAINTS = {
    # Woods
    'walnut':          P(c='#4a2e1e', r=0.40, m=0.02, wood=1.0, grain='#2a160c', bump=0.012),
    'oak':             P(c='#a67c52', r=0.44, m=0.02, wood=1.0, grain='#785430', bump=0.012),
    'mahogany':        P(c='#582218', r=0.34, m=0.03, wood=1.0, grain='#32100a', bump=0.010),
    'ash_light':       P(c='#cbb596', r=0.48, m=0.01, wood=1.0, grain='#9e8666', bump=0.010),
    'crate_wood':      P(c='#96724b', r=0.68, m=0.00, wood=1.0, grain='#694c2c', bump=0.018),
    # Stone / Tile
    'marble_white':    P(c='#e6e3dc', r=0.18, m=0.02, marble=1.0, vein='#9fa3a6', bump=0.004),
    'travertine':      P(c='#d6c9b4', r=0.28, m=0.02, marble=1.0, vein='#ab9b84', bump=0.007),
    'granite_dark':    P(c='#2b2e32', r=0.22, m=0.05, mottle=0.18, bump=0.006),
    'brick_warm':      P(c='#8c402c', r=0.82, m=0.00, brick=1.0, bump=0.022),
    # Metals
    'brass':           P(c='#c8a04b', r=0.26, m=0.88, mottle=0.08, bump=0.004),
    'chrome':          P(c='#d0d4d8', r=0.16, m=0.92, mottle=0.05, bump=0.003),
    'black_steel':     P(c='#222428', r=0.36, m=0.72, mottle=0.10, bump=0.006),
    'stainless':       P(c='#b4bac0', r=0.28, m=0.86, mottle=0.08, bump=0.005),
    # Fabrics & Leathers
    'velvet_emerald':  P(c='#1d5846', r=0.82, m=0.00, fabric=1.0, bump=0.014),
    'velvet_burgundy': P(c='#68202c', r=0.82, m=0.00, fabric=1.0, bump=0.014),
    'linen_cream':     P(c='#ded6c6', r=0.88, m=0.00, fabric=1.0, bump=0.016),
    'linen_terracotta':P(c='#b65c3c', r=0.86, m=0.00, fabric=1.0, bump=0.016),
    'linen_navy':      P(c='#283c58', r=0.86, m=0.00, fabric=1.0, bump=0.016),
    'linen_sage':      P(c='#6a806c', r=0.86, m=0.00, fabric=1.0, bump=0.016),
    'linen_ochre':     P(c='#c49438', r=0.86, m=0.00, fabric=1.0, bump=0.016),
    'leather_cognac':  P(c='#8e4b26', r=0.40, m=0.02, leather=1.0, bump=0.010),
    'leather_espresso':P(c='#38261e', r=0.38, m=0.02, leather=1.0, bump=0.010),
    'mesh_charcoal':   P(c='#2c3036', r=0.76, m=0.05, fabric=1.0, bump=0.016),
    # Rugs & Art
    'rug_persian':     P(c='#7d2c28', r=0.92, m=0.00, rug='persian', bump=0.018),
    'rug_woven':       P(c='#c8beae', r=0.92, m=0.00, rug='woven', bump=0.018),
    'art_landscape':   P(c='#60829c', r=0.58, m=0.00, art='landscape', bump=0.008),
    'art_abstract':    P(c='#d6ccb8', r=0.58, m=0.00, art='abstract', bump=0.008),
    'chalkboard':      P(c='#1d2224', r=0.80, m=0.00, chalk=1.0, bump=0.006),
    # Plants, ceramics, glass, food, goods
    'ceramic_white':   P(c='#ebe7df', r=0.26, m=0.02, mottle=0.05, bump=0.004),
    'ceramic_terracotta': P(c='#b45c3e', r=0.72, m=0.00, mottle=0.14, bump=0.012),
    'foliage':         P(c='#2f6632', r=0.52, m=0.00, foliage=1.0, bump=0.014),
    'soil':            P(c='#33261d', r=0.94, m=0.00, mottle=0.25, bump=0.020),
    'pastry':          P(c='#c88e42', r=0.55, m=0.00, mottle=0.22, bump=0.014),
    'glass_dome':      P(c='#cad8dc', r=0.10, m=0.12, mottle=0.04, bump=0.002),
    'book_red':        P(c='#8c2c24', r=0.68, m=0.00, books=1.0, bump=0.010),
    'book_navy':       P(c='#243b5c', r=0.68, m=0.00, books=1.0, bump=0.010),
    'book_gold':       P(c='#b68c3a', r=0.62, m=0.08, books=1.0, bump=0.010),
    'book_green':      P(c='#2a543c', r=0.68, m=0.00, books=1.0, bump=0.010),
    'bottle_amber':    P(c='#b4681c', r=0.14, m=0.06, emit='#b4681c', emit_k=0.35, bump=0.003),
    'bottle_emerald':  P(c='#226c38', r=0.14, m=0.06, emit='#226c38', emit_k=0.32, bump=0.003),
    'bottle_ruby':     P(c='#8c1e28', r=0.14, m=0.06, emit='#8c1e28', emit_k=0.30, bump=0.003),
    'produce_red':     P(c='#b82e24', r=0.42, m=0.00, mottle=0.22, bump=0.016),
    'produce_green':   P(c='#3d7c30', r=0.46, m=0.00, mottle=0.24, bump=0.016),
    'produce_gold':    P(c='#daa028', r=0.44, m=0.00, mottle=0.22, bump=0.016),
    'floral_cream':    P(c='#ede4d4', r=0.64, m=0.00, mottle=0.18, bump=0.014),
    # Emissive elements
    'lamp_shade':      P(c='#f5e4c2', r=0.66, m=0.00, emit='#ffd99c', emit_k=0.92, bump=0.008),
    'lamp_warm_strip': P(c='#ffe6b8', r=0.35, m=0.00, emit='#ffda94', emit_k=1.00, bump=0.002),
    'monitor_ui':      P(c='#2a4460', r=0.18, m=0.05, screen=1.0, emit='#7ec2ff', emit_k=0.72, bump=0.002),
    'hearth_glow':     P(c='#e86820', r=0.75, m=0.00, emit='#ff7b28', emit_k=0.95, bump=0.015),
    'cooler_glow':     P(c='#dfeef6', r=0.22, m=0.04, emit='#d8eeff', emit_k=0.75, bump=0.003),
}


class Mesh:
    """Low-poly furniture mesh collector in glTF Y-up space:
       +X viewer-right [-1.4, 1.4], +Y floor-up [0.0, 2.7], -Z into room [-2.4, -0.2]."""

    def __init__(self):
        self.v = []
        self.f = []
        self.p = []

    def vert(self, pt):
        i = len(self.v)
        self.v.append(Vector(pt))
        return i

    def face(self, idx, paint):
        if len(idx) >= 3 and len(set(idx)) == len(idx):
            self.f.append(tuple(idx))
            self.p.append(paint)

    def mark(self):
        return len(self.v), len(self.f)

    def apply(self, mk, mat):
        for i in range(mk[0], len(self.v)):
            self.v[i] = mat @ self.v[i]

    def newell(self, idx):
        n = Vector((0.0, 0.0, 0.0))
        k = len(idx)
        for i in range(k):
            a, b = self.v[idx[i]], self.v[idx[(i + 1) % k]]
            n.x += (a.y - b.y) * (a.z + b.z)
            n.y += (a.z - b.z) * (a.x + b.x)
            n.z += (a.x - b.x) * (a.y + b.y)
        return n

    def centroid(self, idx):
        s = Vector((0.0, 0.0, 0.0))
        for i in idx:
            s += self.v[i]
        return s / len(idx)

    def orient_from(self, f0, centre):
        c = Vector(centre)
        for fi in range(f0, len(self.f)):
            if self.newell(self.f[fi]).dot(self.centroid(self.f[fi]) - c) < 0:
                self.f[fi] = tuple(reversed(self.f[fi]))

    def orient_cap(self, fi, outward):
        if self.newell(self.f[fi]).dot(Vector(outward)) < 0:
            self.f[fi] = tuple(reversed(self.f[fi]))

    def tri_count(self):
        return sum(max(len(f) - 2, 0) for f in self.f)


def m_box(m, mn, mx, paint, rot_y=0.0, pivot=None):
    mn, mx = Vector(mn), Vector(mx)
    c = (mn + mx) * 0.5
    mk = m.mark()
    ids = [m.vert((mx.x if k & 1 else mn.x, mx.y if k & 2 else mn.y, mx.z if k & 4 else mn.z)) for k in range(8)]
    f0 = len(m.f)
    for quad in ((1, 3, 7, 5), (4, 6, 2, 0), (2, 6, 7, 3), (0, 1, 5, 4), (4, 5, 7, 6), (0, 2, 3, 1)):
        m.face([ids[i] for i in quad], paint)
    m.orient_from(f0, c)
    if abs(rot_y) > 1e-6:
        pv = Vector(pivot) if pivot is not None else c
        q = Quaternion((0, 1, 0), rot_y)
        m.apply(mk, Matrix.Translation(pv) @ q.to_matrix().to_4x4() @ Matrix.Translation(-pv))
    return mk


def m_cyl(m, cx, y0, y1, cz, r0, r1, sides, paint, cap_bot=True, cap_top=True):
    """Vertical cylinder/frustum with clean outward normals."""
    mk = m.mark()
    b_ring, t_ring = [], []
    for s in range(sides):
        a = TAU * s / sides
        ca, sa = math.cos(a), math.sin(a)
        b_ring.append(m.vert((cx + r0 * ca, y0, cz + r0 * sa)))
        t_ring.append(m.vert((cx + r1 * ca, y1, cz + r1 * sa)))
    f0 = len(m.f)
    for s in range(sides):
        sn = (s + 1) % sides
        m.face([b_ring[s], b_ring[sn], t_ring[sn], t_ring[s]], paint)
    m.orient_from(f0, (cx, (y0 + y1) * 0.5, cz))
    if cap_bot and r0 > 1e-5:
        m.face(list(b_ring), paint)
        m.orient_cap(len(m.f) - 1, (0, -1, 0))
    if cap_top and r1 > 1e-5:
        m.face(list(t_ring), paint)
        m.orient_cap(len(m.f) - 1, (0, 1, 0))
    return mk


def m_lathe(m, cx, cz, prof, sides, paint, caps=(True, True)):
    """Vertical lathe around (cx, y, cz)."""
    rings = []
    for (r, y) in prof:
        if r <= 1e-5:
            vi = m.vert((cx, y, cz))
            rings.append([vi] * sides)
        else:
            ring = []
            for s in range(sides):
                a = TAU * s / sides
                ring.append(m.vert((cx + r * math.cos(a), y, cz + r * math.sin(a))))
            rings.append(ring)
    f0 = len(m.f)
    for k in range(len(rings) - 1):
        a, b = rings[k], rings[k + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            q = [a[s], a[sn], b[sn], b[s]]
            uniq = []
            for idx in q:
                if idx not in uniq:
                    uniq.append(idx)
            if len(uniq) >= 3:
                m.face(uniq, paint)
    ym = 0.5 * (prof[0][1] + prof[-1][1])
    m.orient_from(f0, (cx, ym, cz))
    if caps[0] and prof[0][0] > 1e-5:
        m.face(list(rings[0]), paint)
        m.orient_cap(len(m.f) - 1, (0, -1, 0))
    if caps[1] and prof[-1][0] > 1e-5:
        m.face(list(rings[-1]), paint)
        m.orient_cap(len(m.f) - 1, (0, 1, 0))


# ---- Reusable Low-Poly Furniture Pieces (glTF Y-up) ----

def add_rug(m, x0, x1, z0, z1, paint='rug_persian'):
    m_box(m, (x0, 0.0, z0), (x1, 0.016, z1), paint)


def m_leaf(m, base_pt, tip_dir, length, width, thickness, paint):
    """Tapered organic 3D botanical leaf diamond (6 verts, 8 tris) with clean outward normals."""
    b = Vector(base_pt)
    d = Vector(tip_dir).normalized()
    ref = Vector((0, 1, 0)) if abs(d.y) < 0.92 else Vector((1, 0, 0))
    side = d.cross(ref).normalized()
    up = side.cross(d).normalized()
    mid = b + d * (length * 0.48) + up * (length * 0.07)
    tip = b + d * length - up * (length * 0.05)
    l_pt = mid - side * (width * 0.5)
    r_pt = mid + side * (width * 0.5)
    t_pt = mid + up * thickness
    bt_pt = mid - up * thickness
    v_b = m.vert(b)
    v_tip = m.vert(tip)
    v_l = m.vert(l_pt)
    v_r = m.vert(r_pt)
    v_t = m.vert(t_pt)
    v_bt = m.vert(bt_pt)
    f0 = len(m.f)
    for tri in (
        (v_b, v_r, v_t), (v_b, v_t, v_l), (v_tip, v_t, v_r), (v_tip, v_l, v_t),
        (v_b, v_bt, v_r), (v_b, v_l, v_bt), (v_tip, v_r, v_bt), (v_tip, v_bt, v_l),
    ):
        m.face(tri, paint)
    m.orient_from(f0, mid)


def add_potted_plant(m, cx, cz, h_total=1.25, pot_paint='ceramic_terracotta', scale=1.0):
    pr = 0.16 * scale
    ph = 0.34 * scale
    m_cyl(m, cx, 0.0, ph, cz, pr * 0.72, pr, 8, pot_paint)
    m_cyl(m, cx, ph * 0.85, ph + 0.01, cz, pr * 0.90, pr * 0.90, 8, 'soil', cap_bot=False)
    # Central woody stem + 8 gracefully arched tapered botanical leaves
    stem_h = h_total * 0.58
    m_cyl(m, cx, ph * 0.85, stem_h, cz, 0.022 * scale, 0.015 * scale, 5, 'walnut', cap_bot=False)
    for k in range(8):
        ang = k * (TAU / 8.0) + (0.35 if k % 2 else 0.0)
        tier = k % 3
        elev = 0.25 + 0.32 * tier
        by = ph + (stem_h - ph) * (0.45 + 0.26 * tier)
        dx = math.cos(ang)
        dz = math.sin(ang)
        llen = (0.30 - 0.03 * tier) * scale
        lwid = (0.14 - 0.01 * tier) * scale
        m_leaf(m, (cx + dx * 0.02, by, cz + dz * 0.02), (dx, elev, dz), llen, lwid, 0.018 * scale, 'foliage')


def add_floor_lamp(m, cx, cz, h=1.68, metal='brass', shade='lamp_shade'):
    m_cyl(m, cx, 0.0, 0.035, cz, 0.16, 0.14, 8, metal)
    m_cyl(m, cx, 0.03, h - 0.24, cz, 0.018, 0.015, 6, metal, cap_bot=False)
    m_cyl(m, cx, h - 0.30, h, cz, 0.21, 0.14, 8, shade)


def add_table_lamp(m, cx, y_base, cz, h=0.46, metal='brass', shade='lamp_shade'):
    m_cyl(m, cx, y_base, y_base + 0.18, cz, 0.075, 0.045, 7, metal)
    m_cyl(m, cx, y_base + 0.17, y_base + h, cz, 0.14, 0.095, 8, shade)


def add_chair(m, cx, cz, rot_y=0.0, frame='walnut', seat='leather_cognac', seat_h=0.45):
    mk = m.mark()
    w, d = 0.21, 0.21
    for sx in (-w + 0.025, w - 0.025):
        for sz in (-d + 0.025, d - 0.025):
            m_box(m, (cx + sx - 0.018, 0.0, cz + sz - 0.018), (cx + sx + 0.018, seat_h, cz + sz + 0.018), frame)
    m_box(m, (cx - w, seat_h - 0.02, cz - d), (cx + w, seat_h + 0.04, cz + d), seat)
    # Backrest posts & curved-look upper rail on -Z side (chair faces +Z)
    for sx in (-w + 0.025, w - 0.025):
        m_box(m, (cx + sx - 0.018, seat_h, cz - d), (cx + sx + 0.018, seat_h + 0.42, cz - d + 0.036), frame)
    m_box(m, (cx - w, seat_h + 0.20, cz - d), (cx + w, seat_h + 0.42, cz - d + 0.045), seat)
    if abs(rot_y) > 1e-6:
        q = Quaternion((0, 1, 0), rot_y)
        pv = Vector((cx, 0.0, cz))
        m.apply(mk, Matrix.Translation(pv) @ q.to_matrix().to_4x4() @ Matrix.Translation(-pv))


def add_lounge_chair(m, cx, cz, rot_y=0.0, wood='walnut', uphol='leather_cognac'):
    mk = m.mark()
    w, d = 0.36, 0.34
    for sx in (-w + 0.04, w - 0.04):
        for sz in (-d + 0.04, d - 0.04):
            m_box(m, (cx + sx - 0.024, 0.0, cz + sz - 0.024), (cx + sx + 0.024, 0.22, cz + sz + 0.024), wood)
    m_box(m, (cx - w, 0.20, cz - d), (cx + w, 0.42, cz + d), uphol)
    m_box(m, (cx - w, 0.40, cz - d), (cx + w, 0.80, cz - d + 0.16), uphol)
    for sx in (-w, w - 0.10):
        m_box(m, (cx + sx, 0.38, cz - d + 0.04), (cx + sx + 0.10, 0.60, cz + d - 0.04), uphol)
    if abs(rot_y) > 1e-6:
        q = Quaternion((0, 1, 0), rot_y)
        pv = Vector((cx, 0.0, cz))
        m.apply(mk, Matrix.Translation(pv) @ q.to_matrix().to_4x4() @ Matrix.Translation(-pv))


def add_bar_stool(m, cx, cz, frame='black_steel', seat='leather_cognac', h=0.74):
    m_cyl(m, cx, 0.0, 0.03, cz, 0.17, 0.15, 7, frame)
    m_cyl(m, cx, 0.02, h - 0.06, cz, 0.026, 0.024, 6, frame, cap_bot=False)
    m_cyl(m, cx, 0.26, 0.285, cz, 0.16, 0.16, 7, 'brass')
    m_cyl(m, cx, h - 0.06, h, cz, 0.18, 0.175, 8, seat)
    m_box(m, (cx - 0.16, h, cz - 0.17), (cx + 0.16, h + 0.18, cz - 0.11), seat)


def add_sofa(m, cx, cz, half_w=0.92, depth=0.78, uphol='velvet_emerald', legs='walnut', pillow1='linen_cream', pillow2='linen_terracotta'):
    """3-seat sofa facing +Z (toward street window)."""
    z0, z1 = cz - depth * 0.5, cz + depth * 0.5
    # 4 legs
    for sx in (-half_w + 0.08, half_w - 0.08):
        for sz in (z0 + 0.08, z1 - 0.08):
            m_box(m, (cx + sx - 0.03, 0.0, sz - 0.03), (cx + sx + 0.03, 0.14, sz + 0.03), legs)
    # Base plinth & 3 seat cushions
    m_box(m, (cx - half_w, 0.13, z0), (cx + half_w, 0.28, z1), uphol)
    cw = (2.0 * half_w - 0.26) / 3.0
    for i in range(3):
        x0 = cx - half_w + 0.13 + i * cw + 0.012
        x1 = x0 + cw - 0.024
        m_box(m, (x0, 0.28, z0 + 0.16), (x1, 0.44, z1 + 0.02), uphol)
    # Backrest & arms
    m_box(m, (cx - half_w, 0.28, z0), (cx + half_w, 0.84, z0 + 0.18), uphol)
    m_box(m, (cx - half_w, 0.28, z0), (cx - half_w + 0.14, 0.64, z1), uphol)
    m_box(m, (cx + half_w - 0.14, 0.28, z0), (cx + half_w, 0.64, z1), uphol)
    # Accent throw pillows
    m_box(m, (cx - half_w + 0.18, 0.44, z0 + 0.19), (cx - half_w + 0.46, 0.72, z0 + 0.30), pillow1, rot_y=0.18)
    m_box(m, (cx + half_w - 0.46, 0.44, z0 + 0.19), (cx + half_w - 0.18, 0.72, z0 + 0.30), pillow2, rot_y=-0.16)


def add_bookshelf(m, cx, cz, w=0.90, h=2.10, d=0.32, wood='walnut', n_shelves=5):
    x0, x1 = cx - w * 0.5, cx + w * 0.5
    z0, z1 = cz - d * 0.5, cz + d * 0.5
    # Side uprights, back panel, top/bottom
    m_box(m, (x0, 0.0, z0), (x0 + 0.035, h, z1), wood)
    m_box(m, (x1 - 0.035, 0.0, z0), (x1, h, z1), wood)
    m_box(m, (x0 + 0.03, 0.0, z0), (x1 - 0.03, h, z0 + 0.025), wood)
    book_paints = ('book_red', 'book_navy', 'book_gold', 'book_green')
    for s in range(n_shelves + 1):
        sy = 0.06 + s * (h - 0.10) / n_shelves
        m_box(m, (x0 + 0.03, sy, z0 + 0.02), (x1 - 0.03, sy + 0.028, z1), wood)
        if s < n_shelves:
            # 3 grouped book blocks per shelf for rich color variety under tight tri budget
            inner_w = (w - 0.10)
            for b in range(3):
                bx0 = x0 + 0.06 + b * (inner_w / 3.0) + 0.015
                bx1 = bx0 + inner_w / 3.0 - 0.035
                bh = 0.21 + 0.05 * ((s * 3 + b) % 3)
                bp = book_paints[(s * 2 + b) % len(book_paints)]
                m_box(m, (bx0, sy + 0.028, z0 + 0.05), (bx1, sy + 0.028 + bh, z1 - 0.04), bp)


def add_framed_art(m, cx, y0, cz, w=0.82, h=0.62, frame='brass', art='art_landscape'):
    m_box(m, (cx - w * 0.5, y0, cz - 0.025), (cx + w * 0.5, y0 + h, cz + 0.015), frame)
    m_box(m, (cx - w * 0.45, y0 + h * 0.06, cz + 0.010), (cx + w * 0.45, y0 + h * 0.94, cz + 0.024), art)


def add_monitor(m, cx, y_desk, cz, w=0.56, h=0.33, rot_y=0.0):
    mk = m.mark()
    m_box(m, (cx - 0.08, y_desk, cz - 0.07), (cx + 0.08, y_desk + 0.018, cz + 0.05), 'black_steel')
    m_box(m, (cx - 0.022, y_desk + 0.015, cz - 0.03), (cx + 0.022, y_desk + 0.16, cz + 0.01), 'black_steel')
    m_box(m, (cx - w * 0.5, y_desk + 0.12, cz - 0.02), (cx + w * 0.5, y_desk + 0.12 + h, cz + 0.012), 'black_steel')
    m_box(m, (cx - w * 0.47, y_desk + 0.14, cz + 0.010), (cx + w * 0.47, y_desk + 0.10 + h, cz + 0.020), 'monitor_ui')
    if abs(rot_y) > 1e-6:
        q = Quaternion((0, 1, 0), rot_y)
        pv = Vector((cx, y_desk, cz))
        m.apply(mk, Matrix.Translation(pv) @ q.to_matrix().to_4x4() @ Matrix.Translation(-pv))


# ---- 8 Distinct Tier A Furniture Cluster Builders ----

def build_kit_cafe_dining(m):
    """0: cafe_dining — SF artisanal espresso bar, pastry dome, bistro tables, plant, chalkboard menu."""
    # Rear espresso counter (walnut fluted base + white marble top)
    m_box(m, (-1.22, 0.0, -2.18), (1.10, 0.92, -1.62), 'walnut')
    m_box(m, (-1.26, 0.92, -2.22), (1.14, 0.98, -1.58), 'marble_white')
    # Chrome twin-group espresso machine on left counter
    m_box(m, (-0.98, 0.98, -2.10), (-0.34, 1.40, -1.70), 'chrome')
    m_box(m, (-0.92, 1.00, -1.72), (-0.40, 1.24, -1.64), 'black_steel')
    m_cyl(m, -0.80, 1.40, 1.54, -1.90, 0.045, 0.045, 6, 'ceramic_white')
    m_cyl(m, -0.62, 1.40, 1.54, -1.90, 0.045, 0.045, 6, 'ceramic_white')
    # Open brass-framed pastry display stand with golden croissants & tarts on right counter
    m_box(m, (0.08, 0.98, -2.06), (0.86, 1.03, -1.68), 'oak')
    m_box(m, (0.12, 1.03, -2.02), (0.44, 1.15, -1.72), 'pastry')
    m_box(m, (0.50, 1.03, -2.02), (0.82, 1.16, -1.72), 'pastry')
    m_cyl(m, 0.28, 1.15, 1.24, -1.87, 0.09, 0.07, 7, 'pastry')
    m_cyl(m, 0.66, 1.16, 1.27, -1.87, 0.10, 0.08, 7, 'ceramic_white')
    # Sleek brass sneeze-guard rail framing the pastries without occluding them
    for px in (0.10, 0.84):
        m_box(m, (px - 0.012, 1.03, -2.04), (px + 0.012, 1.34, -2.01), 'brass')
    m_box(m, (0.09, 1.32, -2.04), (0.85, 1.35, -1.78), 'glass_dome')
    # Counter-mounted brass gantry stanchion with warm glowing lamp bar (floor-grounded!)
    for sx in (-1.08, 0.98):
        m_cyl(m, sx, 0.96, 2.24, -1.90, 0.022, 0.022, 6, 'brass', cap_bot=False)
    m_box(m, (-1.12, 2.20, -1.96), (1.02, 2.28, -1.84), 'brass')
    for lx in (-0.65, 0.0, 0.65):
        m_cyl(m, lx, 1.98, 2.20, -1.88, 0.11, 0.05, 8, 'lamp_shade')
    # Rear menu chalkboard mounted on floor-standing frame behind counter
    m_box(m, (-0.70, 0.0, -2.35), (-0.64, 2.38, -2.28), 'walnut')
    m_box(m, (0.64, 0.0, -2.35), (0.70, 2.38, -2.28), 'walnut')
    m_box(m, (-0.66, 1.46, -2.34), (0.66, 2.32, -2.26), 'chalkboard')
    # Two foreground bistro tables + bentwood chairs + coffee cups
    for tx, tz in ((-0.68, -0.78), (0.52, -0.82)):
        m_cyl(m, tx, 0.0, 0.04, tz, 0.22, 0.18, 8, 'black_steel')
        m_cyl(m, tx, 0.03, 0.72, tz, 0.035, 0.03, 6, 'black_steel', cap_bot=False)
        m_cyl(m, tx, 0.72, 0.76, tz, 0.34, 0.34, 10, 'marble_white')
        m_cyl(m, tx + 0.09, 0.76, 0.85, tz + 0.04, 0.04, 0.045, 6, 'ceramic_white')
        add_chair(m, tx - 0.44, tz + 0.04, rot_y=-1.45, frame='oak', seat='leather_cognac')
        add_chair(m, tx + 0.44, tz - 0.04, rot_y=1.55, frame='oak', seat='leather_cognac')
    # Tall corner potted plant near window (tucked strictly inside [-1.4, 1.4] x [-2.4, -0.2])
    add_potted_plant(m, 1.00, -0.66, h_total=1.55, pot_paint='ceramic_terracotta', scale=0.98)


def build_kit_retail_boutique(m):
    """1: retail_boutique — Oak display island, steel garment rack, illuminated wall shelving, plinths."""
    add_rug(m, -1.25, 1.25, -2.10, -0.35, 'rug_woven')
    # Central sculptural oak display table with neatly folded apparel & ceramic vases
    m_box(m, (-0.72, 0.0, -1.16), (-0.62, 0.78, -0.60), 'oak')
    m_box(m, (0.62, 0.0, -1.16), (0.72, 0.78, -0.60), 'oak')
    m_box(m, (-0.78, 0.78, -1.20), (0.78, 0.86, -0.56), 'oak')
    # Folded sweater stacks & ceramic vessels
    m_box(m, (-0.62, 0.86, -1.06), (-0.28, 1.00, -0.74), 'linen_terracotta')
    m_box(m, (-0.60, 1.00, -1.04), (-0.30, 1.10, -0.76), 'linen_cream')
    m_box(m, (-0.16, 0.86, -1.02), (0.18, 0.99, -0.72), 'linen_navy')
    m_box(m, (-0.14, 0.99, -1.00), (0.16, 1.08, -0.74), 'linen_sage')
    m_cyl(m, 0.48, 0.86, 1.18, -0.88, 0.09, 0.06, 8, 'ceramic_white')
    m_cyl(m, 0.30, 0.86, 1.06, -0.76, 0.07, 0.08, 7, 'ceramic_terracotta')
    # Left blackened-steel freestanding garment rack with hanging coats/dresses
    rx0, rx1, rz = -1.25, -0.38, -1.82
    m_box(m, (rx0, 0.0, rz - 0.22), (rx0 + 0.04, 0.04, rz + 0.22), 'black_steel')
    m_box(m, (rx1 - 0.04, 0.0, rz - 0.22), (rx1, 0.04, rz + 0.22), 'black_steel')
    m_box(m, (rx0, 0.03, rz - 0.02), (rx0 + 0.035, 1.72, rz + 0.02), 'black_steel')
    m_box(m, (rx1 - 0.035, 0.03, rz - 0.02), (rx1, 1.72, rz + 0.02), 'black_steel')
    m_box(m, (rx0, 1.68, rz - 0.02), (rx1, 1.72, rz + 0.02), 'brass')
    coat_paints = ('linen_cream', 'linen_terracotta', 'linen_navy', 'linen_ochre', 'velvet_emerald', 'leather_cognac')
    for k, cp in enumerate(coat_paints):
        cx = rx0 + 0.12 + k * 0.125
        m_box(m, (cx - 0.045, 0.72 + (k % 2) * 0.14, rz - 0.18), (cx + 0.045, 1.62, rz + 0.18), cp)
    # Rear oak & brass boutique display shelving unit with illuminated cove strip
    sx0, sx1, sz0, sz1 = -0.10, 1.24, -2.34, -1.96
    for xx in (sx0, 0.56, sx1 - 0.04):
        m_box(m, (xx, 0.0, sz0), (xx + 0.04, 2.32, sz1), 'brass')
    m_box(m, (sx0, 0.0, sz0), (sx1, 2.32, sz0 + 0.03), 'ash_light')
    for sy in (0.48, 0.98, 1.48, 1.98, 2.28):
        m_box(m, (sx0, sy, sz0 + 0.03), (sx1, sy + 0.035, sz1), 'oak')
        if sy < 2.2:
            m_box(m, (sx0 + 0.05, sy - 0.03, sz0 + 0.04), (sx1 - 0.05, sy, sz0 + 0.09), 'lamp_warm_strip')
    # Handbags / goods on shelves
    goods = [
        (0.18, 0.52, 'leather_cognac'), (0.85, 0.52, 'leather_espresso'),
        (0.22, 1.02, 'ceramic_white'), (0.88, 1.02, 'linen_ochre'),
        (0.20, 1.52, 'linen_terracotta'), (0.86, 1.52, 'ceramic_terracotta'),
    ]
    for gx, gy, gp in goods:
        m_box(m, (gx - 0.14, gy, -2.22), (gx + 0.14, gy + 0.24, -2.02), gp)
    # Right foreground display plinth + ceramic bust & floral vase + brass floor lamp + ottoman
    m_box(m, (0.94, 0.0, -0.78), (1.30, 0.92, -0.42), 'travertine')
    m_cyl(m, 1.12, 0.92, 1.24, -0.60, 0.10, 0.05, 8, 'brass')
    m_cyl(m, 1.12, 1.24, 1.46, -0.60, 0.12, 0.08, 8, 'floral_cream')
    m_cyl(m, -0.96, 0.0, 0.42, -1.10, 0.22, 0.22, 8, 'velvet_burgundy')
    add_floor_lamp(m, -1.10, -0.58, h=1.82, metal='brass', shade='lamp_shade')
    add_potted_plant(m, 1.02, -1.42, h_total=1.45, pot_paint='ceramic_white', scale=0.88)


def build_kit_bar_lounge(m):
    """2: bar_lounge — Walnut & marble bar counter, brass footrail, leather stools, backlit bottle shelves."""
    # Main walnut bar counter with marble top & brass footrail
    m_box(m, (-1.26, 0.0, -1.68), (1.12, 1.02, -1.16), 'walnut')
    m_box(m, (-1.30, 1.02, -1.72), (1.16, 1.08, -1.10), 'marble_white')
    m_box(m, (-1.24, 0.16, -1.14), (1.10, 0.21, -1.04), 'brass')
    # Cocktail shaker & glasses on bar top
    m_cyl(m, -0.45, 1.08, 1.32, -1.42, 0.042, 0.032, 6, 'chrome')
    m_cyl(m, 0.28, 1.08, 1.26, -1.36, 0.035, 0.045, 6, 'glass_dome')
    m_cyl(m, 0.42, 1.08, 1.24, -1.46, 0.035, 0.042, 6, 'bottle_amber')
    # 3 leather bar stools along front of bar
    for sx in (-0.86, -0.08, 0.68):
        add_bar_stool(m, sx, -0.84, frame='black_steel', seat='leather_cognac', h=0.76)
    # Tall backlit walnut backbar with 4 tiers of colorful bottles + glowing amber strips
    m_box(m, (-1.24, 0.0, -2.36), (1.20, 0.92, -1.96), 'mahogany')
    m_box(m, (-1.26, 0.92, -2.36), (1.22, 0.97, -1.94), 'granite_dark')
    m_box(m, (-1.22, 0.97, -2.36), (1.18, 2.48, -2.30), 'walnut')
    btl_paints = ('bottle_amber', 'bottle_emerald', 'bottle_ruby')
    for tier in range(3):
        ty = 1.22 + tier * 0.42
        m_box(m, (-1.16, ty, -2.30), (1.12, ty + 0.035, -2.08), 'walnut')
        m_box(m, (-1.12, ty + 0.035, -2.30), (1.08, ty + 0.10, -2.26), 'lamp_warm_strip')
        for b in range(7):
            bx = -0.96 + b * 0.31
            bp = btl_paints[(tier + b) % 3]
            m_cyl(m, bx, ty + 0.035, ty + 0.29 + (b % 2) * 0.05, -2.18, 0.044, 0.036, 6, bp)
    # Cozy foreground cocktail table + brass table lamp on right (tucked inside z <= -0.22)
    m_cyl(m, 0.98, 0.0, 0.035, -0.54, 0.18, 0.15, 7, 'brass')
    m_cyl(m, 0.98, 0.03, 0.68, -0.54, 0.03, 0.03, 6, 'brass', cap_bot=False)
    m_cyl(m, 0.98, 0.68, 0.72, -0.54, 0.28, 0.28, 8, 'granite_dark')
    add_table_lamp(m, 0.98, 0.72, -0.54, h=0.38, metal='brass', shade='lamp_shade')
    add_potted_plant(m, -1.00, -0.58, h_total=1.35, pot_paint='black_steel', scale=0.88)


def build_kit_tower_lobby(m):
    """3: tower_lobby — Grand travertine/walnut reception desk, fluted feature monolith, leather lounge."""
    # Rear fluted-walnut & travertine architectural backdrop monolith with vertical brass light coves
    m_box(m, (-1.30, 0.0, -2.36), (1.30, 2.58, -2.18), 'travertine')
    for sl in range(7):
        sx = -0.98 + sl * 0.32
        m_box(m, (sx - 0.06, 0.0, -2.18), (sx + 0.06, 2.54, -2.10), 'walnut')
    m_box(m, (-1.22, 0.20, -2.18), (-1.14, 2.46, -2.12), 'lamp_warm_strip')
    m_box(m, (1.14, 0.20, -2.18), (1.22, 2.46, -2.12), 'lamp_warm_strip')
    add_framed_art(m, 0.0, 1.38, -2.09, w=1.08, h=0.78, frame='brass', art='art_abstract')
    # Sculptural stone & walnut reception desk (front center-left)
    m_box(m, (-1.04, 0.0, -1.66), (0.64, 1.02, -1.10), 'travertine')
    m_box(m, (-1.06, 0.10, -1.11), (0.66, 0.16, -1.06), 'lamp_warm_strip')
    m_box(m, (-1.08, 1.02, -1.70), (0.68, 1.09, -1.06), 'walnut')
    add_monitor(m, -0.58, 1.09, -1.50, w=0.46, h=0.28, rot_y=0.12)
    add_table_lamp(m, -0.10, 1.09, -1.36, h=0.42, metal='brass', shade='lamp_shade')
    # Sculptural ceramic floral arrangement on reception desk
    m_cyl(m, 0.36, 1.09, 1.36, -1.32, 0.10, 0.07, 8, 'ceramic_white')
    m_box(m, (0.20, 1.34, -1.46), (0.52, 1.62, -1.18), 'floral_cream', rot_y=0.35)
    m_box(m, (0.24, 1.32, -1.42), (0.48, 1.56, -1.22), 'foliage', rot_y=-0.3)
    # Foreground low marble coffee table & mid-century leather lounge chairs
    m_box(m, (-0.34, 0.0, -0.82), (0.34, 0.36, -0.38), 'marble_white')
    m_box(m, (-0.26, 0.36, -0.72), (0.06, 0.42, -0.50), 'book_navy')
    m_cyl(m, 0.18, 0.36, 0.46, -0.58, 0.08, 0.07, 7, 'brass')
    add_lounge_chair(m, -0.82, -0.68, rot_y=0.52, wood='walnut', uphol='leather_cognac')
    add_lounge_chair(m, 0.82, -0.68, rot_y=-0.52, wood='walnut', uphol='leather_espresso')
    # Tall architectural brass planters with lush palms on right & left rear
    add_potted_plant(m, 0.96, -1.46, h_total=2.12, pot_paint='brass', scale=1.12)
    add_floor_lamp(m, -1.14, -1.58, h=1.88, metal='brass', shade='lamp_shade')


def build_kit_victorian_parlor(m):
    """4: victorian_parlor — Carved fireplace mantle + hearth + gilt oil painting, Chesterfield sofa, Persian rug, bookcase."""
    add_rug(m, -1.18, 1.18, -1.85, -0.32, 'rug_persian')
    # Carved oak & marble Victorian fireplace mantle on back center-right
    fx = 0.22
    m_box(m, (fx - 0.68, 0.0, -2.36), (fx + 0.68, 1.24, -2.02), 'mahogany')
    m_box(m, (fx - 0.74, 1.24, -2.36), (fx + 0.74, 1.33, -1.96), 'mahogany')
    m_box(m, (fx - 0.56, 0.0, -2.04), (fx + 0.56, 1.14, -1.99), 'marble_white')
    m_box(m, (fx - 0.36, 0.06, -2.06), (fx + 0.36, 0.80, -1.98), 'granite_dark')
    m_box(m, (fx - 0.24, 0.12, -2.02), (fx + 0.24, 0.44, -1.96), 'hearth_glow')
    # Ornate framed landscape oil painting resting on mantle + brass candlesticks
    add_framed_art(m, fx, 1.42, -2.20, w=0.92, h=0.76, frame='brass', art='art_landscape')
    m_cyl(m, fx - 0.56, 1.33, 1.62, -2.10, 0.045, 0.025, 6, 'brass')
    m_cyl(m, fx + 0.56, 1.33, 1.62, -2.10, 0.045, 0.025, 6, 'brass')
    # Built-in mahogany bookcase on back left
    add_bookshelf(m, -0.94, -2.18, w=0.78, h=2.16, d=0.34, wood='mahogany', n_shelves=5)
    # Tufted emerald velvet Chesterfield sofa facing +Z toward window
    add_sofa(m, -0.10, -1.36, half_w=0.88, depth=0.76, uphol='velvet_emerald', legs='mahogany',
             pillow1='linen_cream', pillow2='linen_ochre')
    # Carved walnut coffee table in foreground with art books & tea tray
    m_box(m, (-0.54, 0.0, -0.78), (-0.48, 0.42, -0.72), 'walnut')
    m_box(m, (0.34, 0.0, -0.78), (0.40, 0.42, -0.72), 'walnut')
    m_box(m, (-0.54, 0.0, -0.44), (-0.48, 0.42, -0.38), 'walnut')
    m_box(m, (0.34, 0.0, -0.44), (0.40, 0.42, -0.38), 'walnut')
    m_box(m, (-0.58, 0.42, -0.82), (0.44, 0.47, -0.34), 'walnut')
    m_box(m, (-0.36, 0.47, -0.68), (-0.06, 0.53, -0.48), 'book_red')
    m_cyl(m, 0.18, 0.47, 0.56, -0.58, 0.09, 0.08, 7, 'brass')
    # Brass floor lamp beside sofa & fern in ceramic pot
    add_floor_lamp(m, 1.06, -1.24, h=1.74, metal='brass', shade='lamp_shade')
    add_potted_plant(m, 1.00, -0.62, h_total=1.22, pot_paint='ceramic_white', scale=0.88)


def build_kit_sf_apartment(m):
    """5: sf_apartment — Modern SF flat: oatmeal linen sofa, walnut coffee table, oak credenza+TV, tripod lamp, monstera."""
    add_rug(m, -1.22, 1.22, -1.92, -0.34, 'rug_woven')
    # Rear mid-century oak media credenza + widescreen glowing TV + framed print
    m_box(m, (-0.98, 0.0, -2.32), (0.98, 0.16, -1.94), 'black_steel')
    m_box(m, (-1.04, 0.16, -2.34), (1.04, 0.68, -1.92), 'oak')
    add_monitor(m, -0.22, 0.68, -2.14, w=1.08, h=0.62, rot_y=0.0)
    add_table_lamp(m, 0.76, 0.68, -2.12, h=0.44, metal='ceramic_terracotta', shade='lamp_shade')
    add_framed_art(m, -0.78, 1.56, -2.30, w=0.58, h=0.68, frame='oak', art='art_abstract')
    add_framed_art(m, 0.62, 1.56, -2.30, w=0.58, h=0.68, frame='oak', art='art_landscape')
    # Cozy oatmeal linen sofa (centered mid-room)
    add_sofa(m, -0.14, -1.42, half_w=0.88, depth=0.76, uphol='linen_cream', legs='oak',
             pillow1='linen_terracotta', pillow2='linen_navy')
    # Round walnut coffee table in foreground with ceramic bowl
    m_cyl(m, -0.12, 0.0, 0.38, -0.68, 0.16, 0.22, 8, 'walnut')
    m_cyl(m, -0.12, 0.38, 0.43, -0.68, 0.38, 0.38, 10, 'walnut')
    m_cyl(m, -0.04, 0.43, 0.52, -0.66, 0.11, 0.14, 8, 'ceramic_white')
    # Brass floor lamp & tall potted monstera (strictly inside bounds)
    add_floor_lamp(m, 1.04, -1.32, h=1.70, metal='brass', shade='lamp_shade')
    add_potted_plant(m, -0.98, -0.72, h_total=1.50, pot_paint='ceramic_terracotta', scale=0.96)
    # Accent lounge armchair on right foreground
    add_lounge_chair(m, 0.82, -0.70, rot_y=-0.60, wood='oak', uphol='linen_sage')


def build_kit_fidi_office(m):
    """6: fidi_office — Dual workstation desks, 3 glowing monitors, ergonomic task chairs, walnut credenza, wood slats."""
    # Acoustic vertical wood-slat feature divider on right rear
    for sl in range(5):
        sz = -2.30 + sl * 0.22
        m_box(m, (1.16, 0.0, sz), (1.28, 2.38, sz + 0.12), 'walnut')
    m_box(m, (1.14, 0.0, -2.32), (1.30, 0.06, -1.28), 'black_steel')
    # Rear oak workstation desk + dual glowing monitors + credenza with binders
    m_box(m, (-1.18, 0.0, -2.26), (-0.42, 0.72, -1.86), 'walnut')  # credenza
    m_box(m, (-1.10, 0.72, -2.18), (-0.82, 1.02, -1.94), 'book_navy')
    m_box(m, (-0.78, 0.72, -2.18), (-0.54, 0.98, -1.94), 'book_red')
    m_box(m, (-0.32, 0.0, -2.24), (-0.26, 0.72, -1.66), 'black_steel')
    m_box(m, (0.96, 0.0, -2.24), (1.02, 0.72, -1.66), 'black_steel')
    m_box(m, (-0.36, 0.72, -2.28), (1.04, 0.77, -1.62), 'ash_light')
    add_monitor(m, 0.04, 0.77, -2.08, w=0.58, h=0.35, rot_y=0.14)
    add_monitor(m, 0.66, 0.77, -2.08, w=0.58, h=0.35, rot_y=-0.16)
    add_chair(m, 0.32, -1.42, rot_y=3.05, frame='black_steel', seat='mesh_charcoal', seat_h=0.47)
    # Foreground executive workstation desk + glowing widescreen monitor + brass desk lamp + coffee mug
    m_box(m, (-1.16, 0.0, -1.16), (-1.10, 0.72, -0.58), 'black_steel')
    m_box(m, (0.28, 0.0, -1.16), (0.34, 0.72, -0.58), 'black_steel')
    m_box(m, (-1.20, 0.72, -1.20), (0.38, 0.77, -0.54), 'oak')
    add_monitor(m, -0.44, 0.77, -0.96, w=0.68, h=0.38, rot_y=0.06)
    add_table_lamp(m, 0.14, 0.77, -0.92, h=0.44, metal='brass', shade='lamp_shade')
    m_cyl(m, -0.92, 0.77, 0.87, -0.78, 0.042, 0.044, 7, 'ceramic_white')
    add_chair(m, -0.42, -0.46, rot_y=2.95, frame='black_steel', seat='leather_espresso', seat_h=0.47)
    # Framed modern artwork on back left & office plant
    add_framed_art(m, -0.80, 1.38, -2.28, w=0.76, h=0.62, frame='black_steel', art='art_abstract')
    add_potted_plant(m, 0.92, -0.66, h_total=1.42, pot_paint='ceramic_white', scale=0.95)


def build_kit_market_deli(m):
    """7: market_deli — Open-front glowing refrigerated beverage cooler, produce crates, brick deli counter, shelving."""
    # Rear open-front stainless refrigerated deli/beverage cooler with glowing interior & colorful drinks
    m_box(m, (-0.18, 0.0, -2.36), (1.28, 0.42, -1.78), 'stainless')    # lower kickplate
    m_box(m, (-0.18, 2.08, -2.36), (1.28, 2.26, -1.78), 'stainless')   # top canopy
    m_box(m, (-0.18, 0.42, -2.36), (-0.10, 2.08, -1.78), 'stainless')  # left side
    m_box(m, (1.20, 0.42, -2.36), (1.28, 2.08, -1.78), 'stainless')    # right side
    m_box(m, (-0.10, 0.42, -2.36), (1.20, 2.08, -2.26), 'cooler_glow') # glowing back panel
    m_box(m, (-0.08, 2.02, -2.26), (1.18, 2.08, -1.86), 'cooler_glow') # top light strip
    for sy in (0.76, 1.18, 1.60):
        m_box(m, (-0.10, sy, -2.26), (1.20, sy + 0.03, -1.84), 'stainless')
        for b in range(4):
            bx = 0.08 + b * 0.30
            bp = ('produce_red', 'produce_green', 'produce_gold', 'bottle_amber')[(b + int(sy * 3)) % 4]
            m_box(m, (bx - 0.10, sy + 0.03, -2.14), (bx + 0.10, sy + 0.30, -1.88), bp)
    # Left rear stocked wooden grocery shelving
    add_bookshelf(m, -0.82, -2.14, w=0.96, h=2.14, d=0.42, wood='oak', n_shelves=4)
    # Foreground-left wooden tilted produce stand with colorful crates
    m_box(m, (-1.26, 0.0, -1.16), (-0.12, 0.72, -0.48), 'crate_wood')
    m_box(m, (-1.20, 0.72, -1.10), (-0.84, 0.92, -0.54), 'produce_red')
    m_box(m, (-0.82, 0.72, -1.10), (-0.48, 0.94, -0.54), 'produce_green')
    m_box(m, (-0.46, 0.72, -1.10), (-0.16, 0.90, -0.54), 'produce_gold')
    # Foreground-right butcher-block deli counter + open artisan pastry display + brass scale + oil bottles + lamp
    m_box(m, (0.14, 0.0, -1.32), (1.26, 0.88, -0.68), 'brick_warm')
    m_box(m, (0.10, 0.88, -1.36), (1.30, 0.96, -0.64), 'oak')
    m_box(m, (0.22, 0.96, -1.24), (0.82, 1.01, -0.76), 'marble_white')
    m_box(m, (0.26, 1.01, -1.18), (0.52, 1.16, -0.84), 'pastry')
    m_box(m, (0.56, 1.01, -1.18), (0.80, 1.14, -0.84), 'pastry')
    m_box(m, (0.22, 1.24, -1.24), (0.82, 1.27, -0.96), 'glass_dome')
    m_cyl(m, 1.08, 0.96, 1.24, -0.96, 0.11, 0.09, 7, 'brass')  # deli scale
    m_cyl(m, 0.94, 0.96, 1.26, -1.18, 0.042, 0.032, 6, 'bottle_emerald')
    m_cyl(m, 1.08, 0.96, 1.24, -1.22, 0.042, 0.032, 6, 'bottle_amber')
    add_table_lamp(m, 1.14, 0.96, -0.78, h=0.46, metal='brass', shade='lamp_shade')
    # Standing oak-framed chalkboard specials easel near window
    m_box(m, (-1.20, 0.0, -0.38), (-0.62, 1.00, -0.28), 'oak')
    m_box(m, (-1.15, 0.12, -0.36), (-0.67, 0.94, -0.26), 'chalkboard')
    # Ceramic herb planter beside deli counter
    add_potted_plant(m, -0.02, -1.48, h_total=1.22, pot_paint='ceramic_terracotta', scale=0.80)


KIT_BUILDERS = {
    'cafe_dining': build_kit_cafe_dining,
    'retail_boutique': build_kit_retail_boutique,
    'bar_lounge': build_kit_bar_lounge,
    'tower_lobby': build_kit_tower_lobby,
    'victorian_parlor': build_kit_victorian_parlor,
    'sf_apartment': build_kit_sf_apartment,
    'fidi_office': build_kit_fidi_office,
    'market_deli': build_kit_market_deli,
}


def mesh_to_blender_object(m, name):
    """Convert glTF Y-up Mesh -> Blender Z-up object: (x, y, z)_gltf -> (x, -z, y)_blender."""
    me = bpy.data.meshes.new(name)
    verts = [(p.x, -p.z, p.y) for p in m.v]
    me.from_pydata(verts, [], m.f)
    paints = sorted(set(m.p))
    pid = {n: i for i, n in enumerate(paints)}
    attr = me.attributes.new('paint', 'FLOAT', 'FACE')
    attr.data.foreach_set('value', [float(pid[n]) for n in m.p])
    me.update()
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    if hasattr(me, 'set_sharp_from_angle'):
        me.set_sharp_from_angle(angle=SHARP_ANGLE)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj, paints


def unwrap_kit_smart(obj):
    select_only(obj)
    me = obj.data
    uv_layer = me.uv_layers.new(name='atlas')
    me.uv_layers.active = uv_layer
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(56.0), island_margin=0.015, area_weight=0.25)
    bpy.ops.object.mode_set(mode='OBJECT')


def bake_kit_channels(obj, res):
    """Cycles CPU bake of coverage, paint id, glTF pos, glTF normal, room-grounded AO, and convex edge mask."""
    sc = bpy.context.scene
    sc.cycles.device = 'CPU'  # Fast on multi-core CPU; avoids Metal ShaderNodeAmbientOcclusion JIT stall
    me = obj.data
    # Virtual room floor (z_b=0) & rear wall (y_b=2.45) so furniture gets grounded contact AO
    occluders = []
    for oname, pts in (
        ('_floor', [(-3.0, -0.5, 0.0), (3.0, -0.5, 0.0), (3.0, 3.5, 0.0), (-3.0, 3.5, 0.0)]),
        ('_backwall', [(-3.0, 2.45, 0.0), (3.0, 2.45, 0.0), (3.0, 2.45, 3.2), (-3.0, 2.45, 3.2)]),
    ):
        gm = bpy.data.meshes.new(oname)
        gm.from_pydata(pts, [], [[0, 1, 2, 3]])
        go = bpy.data.objects.new(oname, gm)
        sc.collection.objects.link(go)
        occluders.append(go)

    mat = bpy.data.materials.new('_bake')
    nt = mat.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new('ShaderNodeOutputMaterial')
    em = N.new('ShaderNodeEmission')
    L.new(em.outputs[0], out.inputs[0])

    tex = N.new('ShaderNodeTexImage')
    img = bpy.data.images.new('_target', res, res, alpha=False, float_buffer=True)
    img.colorspace_settings.name = 'Non-Color'
    tex.image = img
    N.active = tex

    attr = N.new('ShaderNodeAttribute')
    attr.attribute_name = 'paint'
    div = N.new('ShaderNodeMath')
    div.operation = 'DIVIDE'
    div.inputs[1].default_value = 64.0
    L.new(attr.outputs['Fac'], div.inputs[0])

    geom = N.new('ShaderNodeNewGeometry')
    p_add = N.new('ShaderNodeVectorMath')
    p_add.operation = 'ADD'
    p_add.inputs[1].default_value = (3.0, 3.0, 3.0)
    p_mul = N.new('ShaderNodeVectorMath')
    p_mul.operation = 'SCALE'
    p_mul.inputs['Scale'].default_value = 1.0 / 8.0
    L.new(geom.outputs['Position'], p_add.inputs[0])
    L.new(p_add.outputs['Vector'], p_mul.inputs[0])

    n_mul = N.new('ShaderNodeVectorMath')
    n_mul.operation = 'SCALE'
    n_mul.inputs['Scale'].default_value = 0.5
    n_add = N.new('ShaderNodeVectorMath')
    n_add.operation = 'ADD'
    n_add.inputs[1].default_value = (0.5, 0.5, 0.5)
    L.new(geom.outputs['Normal'], n_mul.inputs[0])
    L.new(n_mul.outputs['Vector'], n_add.inputs[0])

    ao = N.new('ShaderNodeAmbientOcclusion')
    ao.samples = 16
    ao.inputs['Distance'].default_value = 0.55

    bev = N.new('ShaderNodeBevel')
    bev.samples = 6
    bev.inputs['Radius'].default_value = 0.015
    dot = N.new('ShaderNodeVectorMath')
    dot.operation = 'DOT_PRODUCT'
    L.new(geom.outputs['Normal'], dot.inputs[0])
    L.new(bev.outputs['Normal'], dot.inputs[1])
    sub = N.new('ShaderNodeMath')
    sub.operation = 'SUBTRACT'
    sub.inputs[0].default_value = 1.0
    L.new(dot.outputs['Value'], sub.inputs[1])

    cov = N.new('ShaderNodeValue')
    cov.outputs[0].default_value = 1.0

    me.materials.clear()
    me.materials.append(mat)
    select_only(obj)
    sc.render.bake.margin = 8
    sc.render.bake.use_clear = True

    def run(socket, samples):
        sc.cycles.samples = samples
        for lk in list(em.inputs[0].links):
            L.remove(lk)
        L.new(socket, em.inputs[0])
        bpy.ops.object.bake(type='EMIT')
        buf = np.empty(res * res * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        return buf.reshape(res, res, 4)[:, :, :3].copy()

    got = {
        'cov': run(cov.outputs[0], 1)[:, :, 0],
        'id': run(div.outputs[0], 1)[:, :, 0],
        'pos': run(p_mul.outputs['Vector'], 1),
        'nrm': run(n_add.outputs['Vector'], 1),
        'ao': run(ao.outputs['AO'], 16)[:, :, 0],
        'edge': run(sub.outputs[0], 6)[:, :, 0],
    }

    for go in occluders:
        bpy.data.objects.remove(go, do_unlink=True)
    bpy.data.images.remove(img)
    bpy.data.materials.remove(mat)

    Pb = got['pos'] * 8.0 - 3.0
    P = np.stack([Pb[..., 0], Pb[..., 2], -Pb[..., 1]], axis=-1)
    Nb = got['nrm'] * 2.0 - 1.0
    Nn = np.stack([Nb[..., 0], Nb[..., 2], -Nb[..., 1]], axis=-1)
    nlen = np.linalg.norm(Nn, axis=-1, keepdims=True)
    Nn = np.where(nlen > 1e-6, Nn / np.maximum(nlen, 1e-6), np.array([0.0, 1.0, 0.0]))
    pid = np.rint(got['id'] * 64.0).astype(np.int64)
    cover = got['cov'] > 0.5
    return cover, pid, P, Nn, np.clip(got['ao'], 0.0, 1.0), np.clip(got['edge'], 0.0, 1.0)


def synthesize_kit_pbr(kit_name, paints, cover, pid, P, N, ao, edge):
    """Synthesize rich procedural wood, marble, fabric, leather, art, rug, screen & emissive PBR maps."""
    H, W = pid.shape
    Pf = P.reshape(-1, 3)
    Nf = N.reshape(-1, 3)
    aof = ao.ravel()
    edgef = edge.ravel()
    pidf = pid.ravel()

    seed = zlib.crc32(f'hybrid-kit-{kit_name}-v1'.encode())
    n_lo = fbm(Pf * 3.5, seed + 1, 3)
    n_md = fbm(Pf * 14.0, seed + 2, 3)
    n_hi = vnoise(Pf * 46.0, seed + 3)

    col = np.zeros((len(pidf), 3), dtype=np.float64)
    rough = np.full(len(pidf), 0.65, dtype=np.float64)
    metal = np.zeros(len(pidf), dtype=np.float64)
    emit = np.zeros((len(pidf), 3), dtype=np.float64)
    height = np.zeros(len(pidf), dtype=np.float64)

    for i, pname in enumerate(paints):
        s = pidf == i
        if not s.any():
            continue
        p = KIT_PAINTS[pname]
        ps = Pf[s]
        c = np.tile(lin_hex(p['c']), (s.sum(), 1))
        r = np.full(s.sum(), p['r'], dtype=np.float64)
        mt = np.full(s.sum(), p['m'], dtype=np.float64)
        em = np.zeros((s.sum(), 3), dtype=np.float64)
        ht = (n_md[s] - 0.5) * p.get('bump', 0.008)

        if p.get('wood'):
            # Cathedral wood grain stretched along X/Z
            g_coord = ps[:, 0] * 18.0 + ps[:, 2] * 7.0 + n_lo[s] * 5.2 + n_md[s] * 1.1
            rings = 0.5 + 0.5 * np.sin(g_coord * math.pi)
            rings = rings ** 1.6
            gc = lin_hex(p['grain'])
            c = c * (1.0 - 0.48 * rings)[:, None] + gc * (0.48 * rings)[:, None]
            r += (rings - 0.5) * 0.10
            ht += (rings - 0.5) * 0.012

        if p.get('marble'):
            warp = n_lo[s] * 4.5 + n_md[s] * 1.4
            vein = np.abs(np.sin((ps[:, 0] * 4.2 + ps[:, 1] * 2.8 + ps[:, 2] * 3.1 + warp) * math.pi))
            v_str = (1.0 - vein) ** 4.2 * 0.72
            vc = lin_hex(p['vein'])
            c = c * (1.0 - v_str)[:, None] + vc * v_str[:, None]
            r += v_str * 0.08

        if p.get('fabric'):
            weave = 0.5 + 0.5 * np.sin(ps[:, 0] * 140.0) * np.sin((ps[:, 1] + ps[:, 2]) * 140.0)
            c *= (0.90 + 0.14 * weave + 0.12 * (n_lo[s] - 0.5))[:, None]
            ht += (weave - 0.5) * 0.014

        if p.get('leather'):
            pebble = n_hi[s]
            edge_wear = ss(0.15, 0.55, edgef[s] * 5.0)
            c *= (0.92 + 0.16 * pebble + 0.20 * edge_wear)[:, None]
            r = np.clip(r - edge_wear * 0.10 + (pebble - 0.5) * 0.08, 0.18, 0.72)
            ht += (pebble - 0.5) * 0.012

        if p.get('brick'):
            row = np.floor(ps[:, 1] * 14.0)
            rv = (ps[:, 1] * 14.0) % 1.0
            cu = (ps[:, 0] * 4.5 + ps[:, 2] * 4.5 + (row % 2) * 0.5)
            ru = cu % 1.0
            mortar = (rv < 0.14) | (ru < 0.07)
            c = np.where(mortar[:, None], lin_hex('#9e9486'), c * (0.82 + 0.34 * n_md[s])[:, None])
            ht -= mortar * 0.025

        if p.get('rug') == 'persian':
            rx = np.abs(ps[:, 0]) / 1.15
            rz = np.abs(ps[:, 2] + 1.08) / 0.76
            rad = np.maximum(rx, rz)
            border = (rad > 0.78) & (rad < 0.94)
            medallion = (np.hypot(rx * 1.4, rz * 1.4) < 0.42)
            motif = np.sin(ps[:, 0] * 34.0) * np.sin(ps[:, 2] * 34.0) > 0.15
            c = np.where(border[:, None], lin_hex('#c6a45c'), c)
            c = np.where((border & motif)[:, None], lin_hex('#22344c'), c)
            c = np.where(medallion[:, None], lin_hex('#1e324a'), c)
            c = np.where((medallion & motif)[:, None], lin_hex('#d4b46c'), c)
            c *= (0.88 + 0.24 * n_hi[s])[:, None]

        elif p.get('rug') == 'woven':
            stripe = np.sin(ps[:, 2] * 26.0) > 0.65
            c = np.where(stripe[:, None], lin_hex('#7e7568'), c)
            c *= (0.90 + 0.18 * n_hi[s])[:, None]

        if p.get('art') == 'landscape':
            # Warm SF coastal sunset & hills composition
            t_y = np.clip((ps[:, 1] - 1.45) / 0.70, 0.0, 1.0)
            sky = lin_hex('#d89c6a') * (1.0 - t_y)[:, None] + lin_hex('#42668e') * t_y[:, None]
            hill = t_y < (0.38 + 0.12 * np.sin(ps[:, 0] * 4.5 + 0.6) + 0.06 * n_lo[s])
            water = t_y < 0.24
            c = np.where(hill[:, None], lin_hex('#2c4438'), sky)
            c = np.where(water[:, None], lin_hex('#36526c'), c)
            c *= (0.90 + 0.20 * n_md[s])[:, None]

        elif p.get('art') == 'abstract':
            # Modern gallery geometric composition (works at any X placement!)
            ax = np.sin(ps[:, 0] * 4.2 + 0.4)
            ay = np.cos((ps[:, 1] - 1.75) * 4.8)
            b1 = (ax + ay * 0.45) > 0.35
            b2 = np.hypot(ax * 0.75, (ps[:, 1] - 1.78) * 2.4) < 0.56
            b3 = (ps[:, 1] < 1.66) & (ax < -0.20)
            c = np.where(b1[:, None], lin_hex('#2a4258'), c)
            c = np.where(b3[:, None], lin_hex('#c69642'), c)
            c = np.where(b2[:, None], lin_hex('#c45c38'), c)
            c *= (0.92 + 0.14 * n_md[s])[:, None]

        if p.get('chalk'):
            # Dark cafe/deli chalkboard with crisp chalk title & horizontal menu rows
            vy = (ps[:, 1] * 14.0) % 1.0
            lines = (vy > 0.36) & (vy < 0.55) & (n_hi[s] > 0.34)
            c = np.where(lines[:, None], lin_hex('#dad6ca'), c * (0.92 + 0.16 * n_md[s])[:, None])

        if p.get('books'):
            # Individual vertical book spines
            sp = np.floor(ps[:, 0] * 28.0)
            gap = ((ps[:, 0] * 28.0) % 1.0) < 0.10
            tint = 0.72 + 0.52 * ((sp * 17.0) % 5.0) / 4.0
            c = np.where(gap[:, None], c * 0.25, c * tint[:, None])
            ht -= gap * 0.015

        if p.get('foliage'):
            c *= (0.72 + 0.55 * n_md[s])[:, None]
            ht += (n_md[s] - 0.5) * 0.02

        if p.get('screen'):
            # Realistic dark-mode IDE / financial chart monitor UI
            band = ((ps[:, 1] * 28.0) % 1.0) < 0.42
            col_ui = ((ps[:, 0] * 9.0) % 1.0) > 0.15
            bright = band & col_ui & (n_hi[s] > 0.38)
            accent = ((ps[:, 0] * 5.0) % 1.0) > 0.72
            c = np.where(bright[:, None], np.where(accent[:, None], lin_hex('#e8a44a'), lin_hex('#8ac8ff')), lin_hex('#14202e'))
            em = c * 0.85

        if p.get('mottle'):
            c *= (1.0 + p['mottle'] * (n_lo[s] - 0.5) * 2.0)[:, None]

        if p.get('emit') and not p.get('screen'):
            em[:] = lin_hex(p['emit']) * p.get('emit_k', 0.8)

        col[s] = c
        rough[s] = r
        metal[s] = mt
        emit[s] = em
        height[s] = ht

    # Subtle contact AO baked into albedo (kept moderate so live sunlight remains crisp)
    ao_k = np.where(emit.max(axis=1) > 0.2, 0.15, 0.48)
    col *= ((1.0 - ao_k) + ao_k * aof)[:, None]

    col = np.clip(col, 0.008, 0.96).reshape(H, W, 3)
    rough = np.clip(rough, 0.08, 0.98).reshape(H, W)
    metal = np.clip(metal, 0.0, 0.95).reshape(H, W)
    emit = np.clip(emit, 0.0, 1.0).reshape(H, W, 3)
    height = height.reshape(H, W)

    # Dilate uncovered UV gutter texels so mipmaps never bleed black seams
    col = dilate_rgb(col.astype(np.float32), cover, passes=12).astype(np.float64)
    if cover.any():
        rough[~cover] = rough[cover].mean()
        metal[~cover] = metal[cover].mean()
        emit[~cover] = 0.0
        height[~cover] = 0.0

    dv, du = np.gradient(height)
    nrm = np.stack([-du * 2.2, -dv * 2.2, np.ones_like(height)], axis=-1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = nrm * 0.5 + 0.5
    return col, rough, metal, nrm, ao, emit


def apply_kit_material(obj, maps):
    me = obj.data
    mat = bpy.data.materials.new('furniture_pbr')
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')

    uvn = nt.nodes.new('ShaderNodeUVMap')
    uvn.uv_map = 'atlas'

    ta = nt.nodes.new('ShaderNodeTexImage')
    ta.image = bpy.data.images.load(maps['albedo'])
    to = nt.nodes.new('ShaderNodeTexImage')
    to.image = bpy.data.images.load(maps['orm'])
    to.image.colorspace_settings.name = 'Non-Color'
    tn = nt.nodes.new('ShaderNodeTexImage')
    tn.image = bpy.data.images.load(maps['normal'])
    tn.image.colorspace_settings.name = 'Non-Color'
    te = nt.nodes.new('ShaderNodeTexImage')
    te.image = bpy.data.images.load(maps['emissive'])

    for t in (ta, to, tn, te):
        nt.links.new(uvn.outputs['UV'], t.inputs['Vector'])

    nt.links.new(ta.outputs['Color'], bsdf.inputs['Base Color'])
    sep = nt.nodes.new('ShaderNodeSeparateColor')
    nt.links.new(to.outputs['Color'], sep.inputs['Color'])
    nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
    nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])

    # Link ORM Red channel to glTF occlusionTexture via custom glTF Settings node group
    ng = bpy.data.node_groups.get('glTF Material Output') or bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree')
    if not any(it.name == 'Occlusion' for it in ng.interface.items_tree):
        ng.interface.new_socket(name='Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
    gltf_out = nt.nodes.new('ShaderNodeGroup')
    gltf_out.node_tree = ng
    nt.links.new(sep.outputs['Red'], gltf_out.inputs['Occlusion'])

    nm = nt.nodes.new('ShaderNodeNormalMap')
    nm.uv_map = 'atlas'
    nt.links.new(tn.outputs['Color'], nm.inputs['Color'])
    nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])

    nt.links.new(te.outputs['Color'], bsdf.inputs['Emission Color'])
    bsdf.inputs['Emission Strength'].default_value = 1.0

    me.materials.clear()
    me.materials.append(mat)
    me.polygons.foreach_set('material_index', [0] * len(me.polygons))
    if 'paint' in me.attributes:
        me.attributes.remove(me.attributes['paint'])


def canonical_indices(path):
    with open(path, 'rb') as f:
        b = bytearray(f.read())
    jlen = struct.unpack_from('<I', b, 12)[0]
    gj = json.loads(bytes(b[20:20 + jlen]))
    boff = 20 + jlen + 8
    for mesh in gj['meshes']:
        for prim in mesh['primitives']:
            acc = gj['accessors'][prim['indices']]
            view = gj['bufferViews'][acc['bufferView']]
            fmt = {5121: 'B', 5123: 'H', 5125: 'I'}[acc['componentType']]
            start = boff + view.get('byteOffset', 0) + acc.get('byteOffset', 0)
            n = acc['count']
            idx = list(struct.unpack_from(f'<{n}{fmt}', b, start))
            tris = []
            for t in range(0, n, 3):
                a = idx[t:t + 3]
                k = a.index(min(a))
                tris.append(tuple(a[k:] + a[:k]))
            tris.sort()
            struct.pack_into(f'<{n}{fmt}', b, start, *[i for t in tris for i in t])
    with open(path, 'wb') as f:
        f.write(b)


def export_kit_glb(obj, path):
    select_only(obj)
    props = bpy.ops.export_scene.gltf.get_rna_type().properties
    kw = dict(
        filepath=path,
        export_format='GLB',
        use_selection=True,
        export_image_format='JPEG',
        export_jpeg_quality=JPEG_QUALITY,
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_materials='EXPORT',
        export_animations=False,
        export_skins=False,
        export_morph=False,
        export_extras=False,
        export_cameras=False,
        export_lights=False,
    )
    if 'export_vertex_color' in props and 'NONE' in props['export_vertex_color'].enum_items.keys():
        kw['export_vertex_color'] = 'NONE'
    if 'export_all_vertex_colors' in props:
        kw['export_all_vertex_colors'] = False
    if 'export_attributes' in props:
        kw['export_attributes'] = False
    bpy.ops.export_scene.gltf(**kw)
    canonical_indices(path)


def read_glb_info(path):
    data = open(path, 'rb').read()
    magic, ver, length = struct.unpack_from('<4sII', data, 0)
    assert magic == b'glTF' and ver == 2 and length == len(data)
    off = 12
    js, blob = None, b''
    while off < length:
        clen, ctype = struct.unpack_from('<I4s', data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == b'JSON':
            js = json.loads(chunk)
        elif ctype == b'BIN\x00':
            blob = chunk
        off += 8 + clen
    mn, mx = [1e9] * 3, [-1e9] * 3
    tris = 0
    for mesh in js['meshes']:
        for prim in mesh['primitives']:
            acc = js['accessors'][prim['attributes']['POSITION']]
            for i in range(3):
                mn[i] = min(mn[i], acc['min'][i])
                mx[i] = max(mx[i], acc['max'][i])
            tris += (js['accessors'][prim['indices']]['count'] if 'indices' in prim else acc['count']) // 3
    images = []
    for img in js.get('images', []):
        bv = js['bufferViews'][img['bufferView']]
        b = blob[bv.get('byteOffset', 0): bv.get('byteOffset', 0) + bv['byteLength']]
        baseline = b[:2] == b'\xff\xd8' and b'\xff\xc0' in b and b'\xff\xc2' not in b
        w = h = None
        i = b.find(b'\xff\xc0')
        if i >= 0:
            h, w = struct.unpack_from('>HH', b, i + 5)
        images.append({'mime': img.get('mimeType'), 'baseline': baseline, 'size': [w, h], 'bytes': len(b)})
    return {
        'min': [round(x, 4) for x in mn],
        'max': [round(x, 4) for x in mx],
        'triangles': tris,
        'materials': [mt.get('name') for mt in js.get('materials', [])],
        'images': images,
        'bytes': len(data),
        'sha256': hashlib.sha256(data).hexdigest(),
    }


def build_all_kits(bake_px=1024):
    os.makedirs(KITS_DIR, exist_ok=True)
    results = []
    for arch, name, tier_b_rooms in KIT_SPECS:
        t0 = time.time()
        reset_scene(use_gpu=False, samples=16)
        m = Mesh()
        KIT_BUILDERS[name](m)
        obj, paints = mesh_to_blender_object(m, name)
        unwrap_kit_smart(obj)
        cover, pid, P, Nn, ao, edge = bake_kit_channels(obj, bake_px)
        col, rough, metal, nrm, ao_b, emit = synthesize_kit_pbr(name, paints, cover, pid, P, Nn, ao, edge)

        f = max(1, bake_px // KIT_ATLAS_PX)
        col5 = box_down(col, f)
        rough5 = box_down(rough, f)
        metal5 = box_down(metal, f)
        ao5 = box_down(ao_b, f)
        emit5 = box_down(emit, f)
        nrm5 = box_down(nrm, f) * 2.0 - 1.0
        nrm5 /= np.linalg.norm(nrm5, axis=-1, keepdims=True)
        nrm5 = nrm5 * 0.5 + 0.5
        orm5 = np.stack([ao5, rough5, metal5], axis=-1)

        out_path = os.path.join(KITS_DIR, f'{name}.glb')
        with tempfile.TemporaryDirectory() as tdir:
            maps = {
                'albedo': os.path.join(tdir, f'{name}-albedo.jpg'),
                'orm': os.path.join(tdir, f'{name}-orm.jpg'),
                'normal': os.path.join(tdir, f'{name}-normal.jpg'),
                'emissive': os.path.join(tdir, f'{name}-emissive.jpg'),
            }
            save_jpeg(col5, maps['albedo'], encode=True, quality=92)
            save_jpeg(orm5, maps['orm'], encode=False, quality=90)
            save_jpeg(nrm5, maps['normal'], encode=False, quality=95)
            save_jpeg(emit5, maps['emissive'], encode=True, quality=90)
            apply_kit_material(obj, maps)
            export_kit_glb(obj, out_path)

        info = read_glb_info(out_path)
        mn, mx = info['min'], info['max']
        assert 600 <= info['triangles'] <= 1400, f'{name}: tris {info["triangles"]} out of [600, 1400]'
        assert mn[0] >= -1.42 and mx[0] <= 1.42, f'{name}: x bounds {mn[0]}..{mx[0]} exceed [-1.4, 1.4]'
        assert mn[1] >= -0.005 and mx[1] <= 2.72, f'{name}: y bounds {mn[1]}..{mx[1]} exceed [0, 2.7]'
        assert mn[2] >= -2.42 and mx[2] <= -0.18, f'{name}: z bounds {mn[2]}..{mx[2]} exceed [-2.4, -0.2]'
        assert len(info['images']) >= 4 and all(im['baseline'] for im in info['images']), f'{name}: bad images {info["images"]}'

        print(
            f'[kit {arch}] {name:17s} | {info["triangles"]:4d} tris | {info["bytes"] // 1024:3d} KB | '
            f'bounds ({mn[0]:+.2f}..{mx[0]:+.2f}, {mn[1]:.2f}..{mx[1]:.2f}, {mn[2]:+.2f}..{mx[2]:+.2f}) | '
            f'{len(info["images"])} imgs | {time.time() - t0:.1f}s'
        )
        results.append({
            'archetype': arch,
            'name': name,
            'path': f'public/assets/interiors/kits/{name}.glb',
            'bytes': info['bytes'],
            'sha256': info['sha256'],
            'triangles': info['triangles'],
            'bounds': {'min': mn, 'max': mx},
            'atlas_px': KIT_ATLAS_PX,
            'tier_b_rooms': tier_b_rooms,
        })
    return results


# ============================================================================ PART B: Tier B 24-Room Cycles Scenes & Multi-Layer Atlas Baker

def _mix_rgba(nt, fac, col_a, col_b):
    """Blender 4/5 version-safe ShaderNodeMix (data_type='RGBA')."""
    m = nt.nodes.new('ShaderNodeMix')
    m.data_type = 'RGBA'
    m.clamp_factor = True
    rgba_in = [s for s in m.inputs if s.type == 'RGBA']
    rgba_out = [s for s in m.outputs if s.type == 'RGBA']
    if isinstance(fac, (int, float)):
        m.inputs['Factor'].default_value = float(fac)
    else:
        nt.links.new(fac, m.inputs['Factor'])
    if isinstance(col_a, (tuple, list)):
        rgba_in[0].default_value = tuple(col_a)
    else:
        nt.links.new(col_a, rgba_in[0])
    if isinstance(col_b, (tuple, list)):
        rgba_in[1].default_value = tuple(col_b)
    else:
        nt.links.new(col_b, rgba_in[1])
    return rgba_out[0]


def make_room_mat(name, base_hex, rough=0.75, metallic=0.0, emit_strength=0.0, emit_hex=None,
                  pattern=None, second_hex=None, third_hex=None, scale=4.0, bump_strength=0.12, seed_off=0.0):
    """Build a Cycles PBR material that also writes albedo_aov (works on metals!), rough_aov, and emit_aov."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    N, L = nt.nodes, nt.links
    bsdf = next(n for n in N if n.type == 'BSDF_PRINCIPLED')

    c1 = lin_rgb(base_hex)
    c2 = lin_rgb(second_hex) if second_hex else (c1[0] * 0.72, c1[1] * 0.72, c1[2] * 0.72, 1.0)
    c3 = lin_rgb(third_hex) if third_hex else (c1[0] * 1.18, c1[1] * 1.18, c1[2] * 1.18, 1.0)

    tc = N.new('ShaderNodeTexCoord')
    mp = N.new('ShaderNodeMapping')
    mp.inputs['Location'].default_value = (seed_off * 1.37, seed_off * 2.11, seed_off * 0.79)
    L.new(tc.outputs['Object'], mp.inputs['Vector'])

    col_sock = None
    bump_sock = None
    rough_sock = None

    if pattern == 'plaster':
        n1 = N.new('ShaderNodeTexNoise')
        n1.inputs['Scale'].default_value = scale
        n1.inputs['Detail'].default_value = 5.0
        n1.inputs['Roughness'].default_value = 0.65
        L.new(mp.outputs['Vector'], n1.inputs['Vector'])
        col_sock = _mix_rgba(nt, n1.outputs['Fac'], (c1[0] * 0.90, c1[1] * 0.90, c1[2] * 0.90, 1.0),
                             (min(c1[0] * 1.08, 0.96), min(c1[1] * 1.08, 0.96), min(c1[2] * 1.08, 0.96), 1.0))
        bump_sock = n1.outputs['Fac']

    elif pattern == 'wood':
        mp.inputs['Scale'].default_value = (1.0, 5.5, 1.0)
        wv = N.new('ShaderNodeTexWave')
        wv.wave_type = 'BANDS'
        wv.bands_direction = 'X'
        wv.inputs['Scale'].default_value = scale
        wv.inputs['Distortion'].default_value = 4.5
        wv.inputs['Detail'].default_value = 4.0
        L.new(mp.outputs['Vector'], wv.inputs['Vector'])
        col_sock = _mix_rgba(nt, wv.outputs['Fac'], c2, c1)
        bump_sock = wv.outputs['Fac']

    elif pattern == 'wood_floor':
        brk = N.new('ShaderNodeTexBrick')
        brk.offset = 0.5
        brk.inputs['Color1'].default_value = c1
        brk.inputs['Color2'].default_value = c2
        brk.inputs['Mortar'].default_value = (c2[0] * 0.35, c2[1] * 0.35, c2[2] * 0.35, 1.0)
        brk.inputs['Scale'].default_value = scale
        brk.inputs['Mortar Size'].default_value = 0.012
        brk.inputs['Mortar Smooth'].default_value = 0.2
        brk.inputs['Brick Width'].default_value = 0.16
        brk.inputs['Row Height'].default_value = 1.15
        L.new(mp.outputs['Vector'], brk.inputs['Vector'])
        col_sock = brk.outputs['Color']
        bump_sock = brk.outputs['Fac']

    elif pattern == 'marble':
        wv = N.new('ShaderNodeTexWave')
        wv.wave_type = 'BANDS'
        wv.bands_direction = 'DIAGONAL'
        wv.inputs['Scale'].default_value = scale * 0.7
        wv.inputs['Distortion'].default_value = 7.5
        wv.inputs['Detail'].default_value = 6.0
        L.new(mp.outputs['Vector'], wv.inputs['Vector'])
        cr = N.new('ShaderNodeValToRGB')
        cr.color_ramp.elements[0].position = 0.72
        cr.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        cr.color_ramp.elements[1].position = 0.96
        cr.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        L.new(wv.outputs['Fac'], cr.inputs['Fac'])
        col_sock = _mix_rgba(nt, cr.outputs['Color'], c1, c2)
        bump_sock = cr.outputs['Color']

    def wall_uv():
        """Project vertical wall (X+Y, Z) into 2D (X, Y) so ShaderNodeTexBrick runs horizontally on all walls."""
        sep = N.new('ShaderNodeSeparateXYZ')
        L.new(mp.outputs['Vector'], sep.inputs['Vector'])
        add = N.new('ShaderNodeMath')
        add.operation = 'ADD'
        L.new(sep.outputs['X'], add.inputs[0])
        L.new(sep.outputs['Y'], add.inputs[1])
        comb = N.new('ShaderNodeCombineXYZ')
        L.new(add.outputs['Value'], comb.inputs['X'])
        L.new(sep.outputs['Z'], comb.inputs['Y'])
        return comb.outputs['Vector']

    if pattern == 'floor_tile':
        brk = N.new('ShaderNodeTexBrick')
        brk.offset = 0.0
        brk.inputs['Color1'].default_value = c1
        brk.inputs['Color2'].default_value = (c1[0] * 0.90, c1[1] * 0.90, c1[2] * 0.90, 1.0)
        brk.inputs['Mortar'].default_value = c2
        brk.inputs['Scale'].default_value = scale
        brk.inputs['Mortar Size'].default_value = 0.018
        brk.inputs['Brick Width'].default_value = 0.55
        brk.inputs['Row Height'].default_value = 0.55
        L.new(mp.outputs['Vector'], brk.inputs['Vector'])
        col_sock = brk.outputs['Color']
        bump_sock = brk.outputs['Fac']

    elif pattern == 'tile':
        brk = N.new('ShaderNodeTexBrick')
        brk.offset = 0.5
        brk.inputs['Color1'].default_value = c1
        brk.inputs['Color2'].default_value = (c1[0] * 0.93, c1[1] * 0.93, c1[2] * 0.93, 1.0)
        brk.inputs['Mortar'].default_value = c2
        brk.inputs['Scale'].default_value = scale
        brk.inputs['Mortar Size'].default_value = 0.024
        brk.inputs['Brick Width'].default_value = 0.55
        brk.inputs['Row Height'].default_value = 0.26
        L.new(wall_uv(), brk.inputs['Vector'])
        col_sock = brk.outputs['Color']
        bump_sock = brk.outputs['Fac']

    elif pattern == 'brick':
        brk = N.new('ShaderNodeTexBrick')
        brk.offset = 0.5
        brk.inputs['Color1'].default_value = c1
        brk.inputs['Color2'].default_value = c2
        brk.inputs['Mortar'].default_value = c3
        brk.inputs['Scale'].default_value = scale
        brk.inputs['Mortar Size'].default_value = 0.025
        brk.inputs['Brick Width'].default_value = 0.45
        brk.inputs['Row Height'].default_value = 0.18
        L.new(wall_uv(), brk.inputs['Vector'])
        col_sock = brk.outputs['Color']
        bump_sock = brk.outputs['Fac']

    elif pattern == 'carpet':
        brk = N.new('ShaderNodeTexBrick')
        brk.offset = 0.0
        brk.inputs['Color1'].default_value = c1
        brk.inputs['Color2'].default_value = c2
        brk.inputs['Mortar'].default_value = (c2[0] * 0.72, c2[1] * 0.72, c2[2] * 0.72, 1.0)
        brk.inputs['Scale'].default_value = scale
        brk.inputs['Mortar Size'].default_value = 0.015
        brk.inputs['Brick Width'].default_value = 0.65
        brk.inputs['Row Height'].default_value = 0.65
        L.new(mp.outputs['Vector'], brk.inputs['Vector'])
        n1 = N.new('ShaderNodeTexNoise')
        n1.inputs['Scale'].default_value = 45.0
        L.new(mp.outputs['Vector'], n1.inputs['Vector'])
        col_sock = _mix_rgba(nt, 0.18, brk.outputs['Color'], n1.outputs['Color'])
        bump_sock = n1.outputs['Fac']

    elif pattern == 'tbar_ceiling':
        brk = N.new('ShaderNodeTexBrick')
        brk.offset = 0.0
        brk.inputs['Color1'].default_value = c1
        brk.inputs['Color2'].default_value = (c1[0] * 0.96, c1[1] * 0.96, c1[2] * 0.96, 1.0)
        brk.inputs['Mortar'].default_value = c2
        brk.inputs['Scale'].default_value = scale
        brk.inputs['Mortar Size'].default_value = 0.022
        brk.inputs['Brick Width'].default_value = 0.65
        brk.inputs['Row Height'].default_value = 1.25
        L.new(mp.outputs['Vector'], brk.inputs['Vector'])
        col_sock = brk.outputs['Color']
        bump_sock = brk.outputs['Fac']

    elif pattern == 'fabric':
        n1 = N.new('ShaderNodeTexNoise')
        n1.inputs['Scale'].default_value = scale * 10.0
        n1.inputs['Detail'].default_value = 6.0
        L.new(mp.outputs['Vector'], n1.inputs['Vector'])
        col_sock = _mix_rgba(nt, n1.outputs['Fac'], (c1[0] * 0.84, c1[1] * 0.84, c1[2] * 0.84, 1.0),
                             (min(c1[0] * 1.12, 0.96), min(c1[1] * 1.12, 0.96), min(c1[2] * 1.12, 0.96), 1.0))
        bump_sock = n1.outputs['Fac']

    elif pattern == 'books':
        brk = N.new('ShaderNodeTexBrick')
        brk.offset = 0.0
        brk.inputs['Color1'].default_value = c1
        brk.inputs['Color2'].default_value = c2
        brk.inputs['Mortar'].default_value = (0.04, 0.03, 0.02, 1.0)
        brk.inputs['Scale'].default_value = scale
        brk.inputs['Mortar Size'].default_value = 0.028
        brk.inputs['Brick Width'].default_value = 0.14
        brk.inputs['Row Height'].default_value = 1.15
        L.new(wall_uv(), brk.inputs['Vector'])
        col_sock = brk.outputs['Color']
        bump_sock = brk.outputs['Fac']

    elif pattern == 'art':
        wv = N.new('ShaderNodeTexWave')
        wv.wave_type = 'BANDS'
        wv.bands_direction = 'DIAGONAL'
        wv.inputs['Scale'].default_value = scale * 0.45
        wv.inputs['Distortion'].default_value = 5.0
        L.new(mp.outputs['Vector'], wv.inputs['Vector'])
        cr = N.new('ShaderNodeValToRGB')
        cr.color_ramp.elements[0].position = 0.22
        cr.color_ramp.elements[0].color = c1
        cr.color_ramp.elements[1].position = 0.78
        cr.color_ramp.elements[1].color = c2
        e_mid = cr.color_ramp.elements.new(0.50)
        e_mid.color = c3
        L.new(wv.outputs['Fac'], cr.inputs['Fac'])
        col_sock = cr.outputs['Color']
        bump_sock = wv.outputs['Fac']

    elif pattern == 'rug':
        wv = N.new('ShaderNodeTexWave')
        wv.wave_type = 'RINGS'
        wv.inputs['Scale'].default_value = scale * 0.9
        wv.inputs['Distortion'].default_value = 1.6
        L.new(mp.outputs['Vector'], wv.inputs['Vector'])
        col_sock = _mix_rgba(nt, wv.outputs['Fac'], c1, c2)
        bump_sock = wv.outputs['Fac']

    elif pattern == 'screen':
        brk = N.new('ShaderNodeTexBrick')
        brk.offset = 0.0
        brk.inputs['Color1'].default_value = c1
        brk.inputs['Color2'].default_value = c2
        brk.inputs['Mortar'].default_value = (0.04, 0.07, 0.11, 1.0)
        brk.inputs['Scale'].default_value = scale * 1.4
        brk.inputs['Mortar Size'].default_value = 0.05
        brk.inputs['Brick Width'].default_value = 0.55
        brk.inputs['Row Height'].default_value = 0.16
        L.new(wall_uv(), brk.inputs['Vector'])
        col_sock = brk.outputs['Color']

    elif pattern == 'chalk':
        # Dark slate chalkboard with faint horizontal chalk menu rows
        brk = N.new('ShaderNodeTexBrick')
        brk.offset = 0.35
        brk.inputs['Color1'].default_value = c1
        brk.inputs['Color2'].default_value = (c1[0] * 1.20, c1[1] * 1.20, c1[2] * 1.18, 1.0)
        brk.inputs['Mortar'].default_value = c2
        brk.inputs['Scale'].default_value = scale * 1.6
        brk.inputs['Mortar Size'].default_value = 0.016
        brk.inputs['Mortar Smooth'].default_value = 0.40
        brk.inputs['Brick Width'].default_value = 1.60
        brk.inputs['Row Height'].default_value = 0.18
        L.new(wall_uv(), brk.inputs['Vector'])
        col_sock = brk.outputs['Color']

    elif pattern == 'curtain':
        wv = N.new('ShaderNodeTexWave')
        wv.wave_type = 'BANDS'
        wv.bands_direction = 'X'
        wv.inputs['Scale'].default_value = scale * 2.2
        wv.inputs['Distortion'].default_value = 0.6
        L.new(mp.outputs['Vector'], wv.inputs['Vector'])
        col_sock = _mix_rgba(nt, wv.outputs['Fac'], (c1[0] * 0.78, c1[1] * 0.78, c1[2] * 0.78, 1.0), c1)
        bump_sock = wv.outputs['Fac']

    if col_sock is not None:
        L.new(col_sock, bsdf.inputs['Base Color'])
    else:
        bsdf.inputs['Base Color'].default_value = c1

    bsdf.inputs['Roughness'].default_value = float(rough)
    # Keep metallic <= 0.55 on Cycles shell/furniture materials so Diffuse Direct+Indirect stays valid everywhere
    bsdf.inputs['Metallic'].default_value = float(min(metallic, 0.55))

    if bump_sock is not None and bump_strength > 1e-4:
        bmp = N.new('ShaderNodeBump')
        bmp.inputs['Strength'].default_value = float(bump_strength)
        bmp.inputs['Distance'].default_value = 0.03
        L.new(bump_sock, bmp.inputs['Height'])
        L.new(bmp.outputs['Normal'], bsdf.inputs['Normal'])

    if emit_strength > 0.0:
        ec = lin_rgb(emit_hex) if emit_hex else (1.0, 1.0, 1.0, 1.0)
        bsdf.inputs['Emission Color'].default_value = ec
        bsdf.inputs['Emission Strength'].default_value = float(emit_strength * 2.8)

    # Custom AOV outputs (exact unlit albedo even on metallic parts, exact roughness, scalar emissive mask)
    a_col = N.new('ShaderNodeOutputAOV')
    a_col.aov_name = 'albedo_aov'
    if col_sock is not None:
        L.new(col_sock, a_col.inputs['Color'])
    else:
        a_col.inputs['Color'].default_value = c1

    a_r = N.new('ShaderNodeOutputAOV')
    a_r.aov_name = 'rough_aov'
    a_r.inputs['Value'].default_value = float(rough)

    a_e = N.new('ShaderNodeOutputAOV')
    a_e.aov_name = 'emit_aov'
    a_e.inputs['Value'].default_value = float(min(emit_strength, 1.0))

    return mat


class RoomSceneBuilder:
    """3D architectural room scene builder in Blender Z-up coordinates:
       X in [-RW/2, +RW/2] (Left -> Right), Y in [0, D] (Window -> Back), Z in [0, RH] (Floor -> Ceiling).
       Objects are partitioned into 5 shell face groups ('back','left','right','ceil','floor')
       plus 3 depth card groups ('card0','card1','card2') so opposite walls never block ortho cameras."""

    SHELL_GROUPS = ('back', 'left', 'right', 'ceil', 'floor')

    def __init__(self, rw=4.2, rh=3.0, depth=4.6, seed=0):
        self.rw = rw
        self.rh = rh
        self.depth = depth
        self.seed = seed
        self.groups = {g: [] for g in ('back', 'left', 'right', 'ceil', 'floor', 'card0', 'card1', 'card2')}
        self.lights = []
        self._id = 0

    def _next_name(self, prefix):
        self._id += 1
        return f'{prefix}_{self._id:03d}'

    def _resolve_group(self, group, x0, x1, y0, y1, z0, z1):
        if group != 'shell':
            return group
        hw, d, rh = self.rw * 0.5, self.depth, self.rh
        if z1 <= 0.08:
            return 'floor'
        if z0 >= rh - 0.25:
            return 'ceil'
        if y0 >= d - 0.68:
            return 'back'
        if x1 <= -hw + 0.72:
            return 'left'
        if x0 >= hw - 0.72:
            return 'right'
        return 'back'

    def add_box(self, group, x0, x1, y0, y1, z0, z1, mat, rot_z=0.0):
        """Axis-aligned (or Z-rotated) solid box in Blender Z-up room coords."""
        grp = self._resolve_group(group, min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1), min(z0, z1), max(z0, z1))
        cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
        dx, dy, dz = max(abs(x1 - x0), 1e-4) * 0.5, max(abs(y1 - y0), 1e-4) * 0.5, max(abs(z1 - z0), 1e-4) * 0.5
        verts = [
            (-dx, -dy, -dz), (dx, -dy, -dz), (dx, dy, -dz), (-dx, dy, -dz),
            (-dx, -dy, dz), (dx, -dy, dz), (dx, dy, dz), (-dx, dy, dz),
        ]
        faces = [
            (0, 3, 2, 1), (4, 5, 6, 7),
            (0, 1, 5, 4), (2, 3, 7, 6),
            (0, 4, 7, 3), (1, 2, 6, 5),
        ]
        me = bpy.data.meshes.new(self._next_name('box'))
        me.from_pydata(verts, [], faces)
        me.materials.append(mat)
        me.update()
        obj = bpy.data.objects.new(me.name, me)
        obj.location = (cx, cy, cz)
        if abs(rot_z) > 1e-6:
            obj.rotation_euler = (0.0, 0.0, rot_z)
        bpy.context.scene.collection.objects.link(obj)
        self.groups[grp].append(obj)
        return obj

    def add_quad(self, group, pts, mat):
        """Single inward-facing architectural wall quad."""
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        zs = [p[2] for p in pts]
        grp = self._resolve_group(group, min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))
        me = bpy.data.meshes.new(self._next_name('quad'))
        me.from_pydata(pts, [], [(0, 1, 2, 3)])
        me.materials.append(mat)
        me.update()
        obj = bpy.data.objects.new(me.name, me)
        bpy.context.scene.collection.objects.link(obj)
        self.groups[grp].append(obj)
        return obj

    def add_cyl(self, group, cx, cy, z0, z1, r0, r1, sides, mat):
        rmax = max(r0, r1)
        grp = self._resolve_group(group, cx - rmax, cx + rmax, cy - rmax, cy + rmax, min(z0, z1), max(z0, z1))
        verts = []
        h = max(z1 - z0, 1e-4)
        for s in range(sides):
            a = TAU * s / sides
            verts.append((r0 * math.cos(a), r0 * math.sin(a), -h * 0.5))
        for s in range(sides):
            a = TAU * s / sides
            verts.append((r1 * math.cos(a), r1 * math.sin(a), h * 0.5))
        faces = []
        for s in range(sides):
            sn = (s + 1) % sides
            faces.append((s, sn, sides + sn, sides + s))
        faces.append(tuple(reversed(range(sides))))
        faces.append(tuple(range(sides, 2 * sides)))
        me = bpy.data.meshes.new(self._next_name('cyl'))
        me.from_pydata(verts, [], faces)
        me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
        if hasattr(me, 'set_sharp_from_angle'):
            me.set_sharp_from_angle(angle=math.radians(42.0))
        me.materials.append(mat)
        me.update()
        obj = bpy.data.objects.new(me.name, me)
        obj.location = (cx, cy, 0.5 * (z0 + z1))
        bpy.context.scene.collection.objects.link(obj)
        self.groups[grp].append(obj)
        return obj

    def add_leaf_frond(self, group, base_pt, tip_dir, length, width, thickness, mat):
        """Organic tapered 3D leaf frond in Blender Z-up coordinates."""
        b = Vector(base_pt)
        d = Vector(tip_dir).normalized()
        ref = Vector((0, 0, 1)) if abs(d.z) < 0.92 else Vector((1, 0, 0))
        side = d.cross(ref).normalized()
        up = side.cross(d).normalized()
        mid = b + d * (length * 0.48) + up * (length * 0.08)
        tip = b + d * length - up * (length * 0.06)
        verts = [
            tuple(b - mid), tuple(tip - mid),
            tuple((mid - side * width * 0.5) - mid),
            tuple((mid + side * width * 0.5) - mid),
            tuple(up * thickness),
            tuple(-up * thickness),
        ]
        faces = [
            (0, 3, 4), (0, 4, 2), (1, 4, 3), (1, 2, 4),
            (0, 5, 3), (0, 2, 5), (1, 3, 5), (1, 5, 2),
        ]
        me = bpy.data.meshes.new(self._next_name('leaf'))
        me.from_pydata(verts, [], faces)
        me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
        me.materials.append(mat)
        me.update()
        obj = bpy.data.objects.new(me.name, me)
        obj.location = tuple(mid)
        bpy.context.scene.collection.objects.link(obj)
        self.groups[group].append(obj)
        return obj

    def add_area_light(self, loc, size_x, size_y, energy, rot=(0.0, 0.0, 0.0)):
        ld = bpy.data.lights.new(self._next_name('area'), 'AREA')
        ld.shape = 'RECTANGLE'
        ld.size = size_x
        ld.size_y = size_y
        ld.energy = energy
        ld.color = (1.0, 1.0, 1.0)
        lo = bpy.data.objects.new(ld.name, ld)
        lo.location = loc
        lo.rotation_euler = rot
        bpy.context.scene.collection.objects.link(lo)
        self.lights.append(lo)

    def add_point_light(self, loc, energy, radius=0.14):
        ld = bpy.data.lights.new(self._next_name('pt'), 'POINT')
        ld.energy = energy
        ld.shadow_soft_size = radius
        ld.color = (1.0, 1.0, 1.0)
        lo = bpy.data.objects.new(ld.name, ld)
        lo.location = loc
        bpy.context.scene.collection.objects.link(lo)
        self.lights.append(lo)

    # ---- Architectural Shell Helpers ----

    def build_shell_box(self, m_back, m_left, m_right, m_ceil, m_floor, m_trim=None, crown=True, wainscot=False):
        hw, d, rh = self.rw * 0.5, self.depth, self.rh
        # Back wall (Y = d, normal -Y)
        self.add_quad('back', [(-hw, d, 0), (-hw, d, rh), (hw, d, rh), (hw, d, 0)], m_back)
        # Left wall (X = -hw, normal +X)
        self.add_quad('left', [(-hw, 0, 0), (-hw, 0, rh), (-hw, d, rh), (-hw, d, 0)], m_left)
        # Right wall (X = +hw, normal -X)
        self.add_quad('right', [(hw, d, 0), (hw, d, rh), (hw, 0, rh), (hw, 0, 0)], m_right)
        # Ceiling (Z = rh, normal -Z)
        self.add_quad('ceil', [(-hw, 0, rh), (hw, 0, rh), (hw, d, rh), (-hw, d, rh)], m_ceil)
        # Floor (Z = 0, normal +Z)
        self.add_quad('floor', [(-hw, d, 0), (hw, d, 0), (hw, 0, 0), (-hw, 0, 0)], m_floor)
        if m_trim is not None:
            bh = 0.13
            self.add_box('back', -hw, hw, d - 0.03, d, 0.0, bh, m_trim)
            self.add_box('left', -hw, -hw + 0.03, 0.0, d, 0.0, bh, m_trim)
            self.add_box('right', hw - 0.03, hw, 0.0, d, 0.0, bh, m_trim)
            if crown:
                self.add_box('back', -hw, hw, d - 0.06, d, rh - 0.11, rh, m_trim)
                self.add_box('left', -hw, -hw + 0.06, 0.0, d, rh - 0.11, rh, m_trim)
                self.add_box('right', hw - 0.06, hw, 0.0, d, rh - 0.11, rh, m_trim)
            if wainscot:
                wh = 0.96
                self.add_box('back', -hw, hw, d - 0.035, d, wh - 0.05, wh, m_trim)
                self.add_box('left', -hw, -hw + 0.035, 0.0, d, wh - 0.05, wh, m_trim)
                self.add_box('right', hw - 0.035, hw, 0.0, d, wh - 0.05, wh, m_trim)
                for x in np.linspace(-hw + 0.35, hw - 0.35, 5):
                    self.add_box('back', x - 0.03, x + 0.03, d - 0.025, d, bh, wh - 0.05, m_trim)
                for y in np.linspace(0.45, d - 0.45, 5):
                    self.add_box('left', -hw, -hw + 0.025, y - 0.03, y + 0.03, bh, wh - 0.05, m_trim)
                    self.add_box('right', hw - 0.025, hw, y - 0.03, y + 0.03, bh, wh - 0.05, m_trim)

    def add_wall_art(self, wall, u_center, z0, w, h, m_frame, m_art):
        hw, d = self.rw * 0.5, self.depth
        if wall == 'back':
            self.add_box('back', u_center - w * 0.5, u_center + w * 0.5, d - 0.045, d, z0, z0 + h, m_frame)
            self.add_box('back', u_center - w * 0.45, u_center + w * 0.45, d - 0.055, d - 0.035, z0 + h * 0.06, z0 + h * 0.94, m_art)
        elif wall == 'left':
            self.add_box('left', -hw, -hw + 0.045, u_center - w * 0.5, u_center + w * 0.5, z0, z0 + h, m_frame)
            self.add_box('left', -hw + 0.035, -hw + 0.055, u_center - w * 0.45, u_center + w * 0.45, z0 + h * 0.06, z0 + h * 0.94, m_art)
        elif wall == 'right':
            self.add_box('right', hw - 0.045, hw, u_center - w * 0.5, u_center + w * 0.5, z0, z0 + h, m_frame)
            self.add_box('right', hw - 0.055, hw - 0.035, u_center - w * 0.45, u_center + w * 0.45, z0 + h * 0.06, z0 + h * 0.94, m_art)

    def add_wall_sconce(self, wall, u_pos, z_pos, m_metal, m_glow):
        hw, d = self.rw * 0.5, self.depth
        if wall == 'back':
            self.add_box('back', u_pos - 0.05, u_pos + 0.05, d - 0.06, d, z_pos - 0.09, z_pos + 0.09, m_metal)
            self.add_cyl('back', u_pos, d - 0.11, z_pos - 0.04, z_pos + 0.16, 0.06, 0.08, 10, m_glow)
            self.add_point_light((u_pos, d - 0.25, z_pos + 0.06), 45.0, radius=0.12)
        elif wall == 'left':
            self.add_box('left', -hw, -hw + 0.06, u_pos - 0.05, u_pos + 0.05, z_pos - 0.09, z_pos + 0.09, m_metal)
            self.add_cyl('left', -hw + 0.11, u_pos, z_pos - 0.04, z_pos + 0.16, 0.06, 0.08, 10, m_glow)
            self.add_point_light((-hw + 0.25, u_pos, z_pos + 0.06), 45.0, radius=0.12)
        elif wall == 'right':
            self.add_box('right', hw - 0.06, hw, u_pos - 0.05, u_pos + 0.05, z_pos - 0.09, z_pos + 0.09, m_metal)
            self.add_cyl('right', hw - 0.11, u_pos, z_pos - 0.04, z_pos + 0.16, 0.06, 0.08, 10, m_glow)
            self.add_point_light((hw - 0.25, u_pos, z_pos + 0.06), 45.0, radius=0.12)

    def add_troffers(self, m_glow, m_frame, cols=2, rows=2, energy=90.0):
        hw, d, rh = self.rw * 0.5, self.depth, self.rh
        for ci in range(cols):
            tx = -hw + (ci + 0.5) * (self.rw / cols)
            for ri in range(rows):
                ty = (ri + 0.5) * (d / rows)
                tw = min(0.55, self.rw / cols * 0.36)
                tl = min(1.25, d / rows * 0.54)
                self.add_box('ceil', tx - tw * 0.5 - 0.03, tx + tw * 0.5 + 0.03, ty - tl * 0.5 - 0.03, ty + tl * 0.5 + 0.03, rh - 0.04, rh, m_frame)
                self.add_box('ceil', tx - tw * 0.5, tx + tw * 0.5, ty - tl * 0.5, ty + tl * 0.5, rh - 0.045, rh - 0.01, m_glow)
                self.add_area_light((tx, ty, rh - 0.09), tw, tl, energy)

    # ---- Card Furniture Helpers (group = 'card0' | 'card1' | 'card2') ----

    def add_drapes(self, group, m_curt, m_rod, width_frac=0.17, y_frac=0.10):
        hw, rh = self.rw * 0.5, self.rh
        y = self.depth * y_frac
        cw = self.rw * width_frac
        self.add_box(group, -hw, hw, y - 0.02, y + 0.02, rh - 0.14, rh - 0.10, m_rod)
        for side in (-1, 1):
            x_edge = side * hw
            x_in = x_edge - side * cw
            for k in range(3):
                t0, t1 = k / 3.0, (k + 1) / 3.0
                xa = x_edge + (x_in - x_edge) * t0
                xb = x_edge + (x_in - x_edge) * t1
                dy = 0.035 if k % 2 == 0 else -0.025
                self.add_box(group, min(xa, xb), max(xa, xb), y - 0.04 + dy, y + 0.04 + dy, 0.04, rh - 0.13, m_curt)

    def add_pendant(self, group, cx, cy, z_bottom, m_metal, m_glow, r=0.15, h=0.20, energy=55.0):
        self.add_cyl(group, cx, cy, z_bottom + h, self.rh, 0.012, 0.012, 6, m_metal)
        self.add_cyl(group, cx, cy, z_bottom, z_bottom + h, r, r * 0.65, 12, m_glow)
        self.add_cyl(group, cx, cy, z_bottom + h * 0.85, z_bottom + h * 1.15, r * 0.45, r * 0.25, 10, m_metal)
        if energy > 0:
            self.add_point_light((cx, cy, z_bottom - 0.08), energy, radius=0.18)

    def add_plant(self, group, cx, cy, h_total, m_pot, m_fol, m_wood):
        sc = max(h_total / 1.45, 0.65)
        self.add_cyl(group, cx, cy, 0.0, 0.36 * sc, 0.13 * sc, 0.19 * sc, 10, m_pot)
        stem_h = h_total * 0.62
        self.add_cyl(group, cx, cy, 0.30 * sc, stem_h, 0.025 * sc, 0.018 * sc, 6, m_wood)
        for k in range(10):
            ang = k * (TAU / 10.0) + (0.28 if k % 2 else 0.0)
            tier = k % 3
            bz = 0.34 * sc + (stem_h - 0.34 * sc) * (0.42 + 0.27 * tier)
            dx = math.cos(ang)
            dy = math.sin(ang) * 0.65
            dz = 0.32 + 0.34 * tier
            llen = (0.36 - 0.04 * tier) * sc
            lwid = (0.16 - 0.015 * tier) * sc
            self.add_leaf_frond(group, (cx + dx * 0.02, cy + dy * 0.02, bz), (dx, dy, dz), llen, lwid, 0.018 * sc, m_fol)

    def add_sofa(self, group, cx, cy, w, m_uphol, m_legs, m_p1, m_p2):
        hw = w * 0.5
        self.add_box(group, cx - hw + 0.05, cx - hw + 0.12, cy - 0.28, cy + 0.28, 0.0, 0.14, m_legs)
        self.add_box(group, cx + hw - 0.12, cx + hw - 0.05, cy - 0.28, cy + 0.28, 0.0, 0.14, m_legs)
        self.add_box(group, cx - hw, cx + hw, cy - 0.34, cy + 0.34, 0.14, 0.43, m_uphol)
        self.add_box(group, cx - hw, cx + hw, cy + 0.16, cy + 0.36, 0.42, 0.86, m_uphol)
        self.add_box(group, cx - hw, cx - hw + 0.16, cy - 0.34, cy + 0.36, 0.36, 0.66, m_uphol)
        self.add_box(group, cx + hw - 0.16, cx + hw, cy - 0.34, cy + 0.36, 0.36, 0.66, m_uphol)
        self.add_box(group, cx - hw + 0.20, cx - hw + 0.48, cy - 0.02, cy + 0.16, 0.43, 0.72, m_p1, rot_z=0.14)
        self.add_box(group, cx + hw - 0.48, cx + hw - 0.20, cy - 0.02, cy + 0.16, 0.43, 0.72, m_p2, rot_z=-0.16)

    def add_desk_station(self, group, cx, cy, w, m_top, m_leg, m_mon, m_bezel, m_chair, dual=True, m_lamp=None, m_glow=None):
        hw = w * 0.5
        self.add_box(group, cx - hw + 0.04, cx - hw + 0.10, cy - 0.28, cy + 0.28, 0.0, 0.74, m_leg)
        self.add_box(group, cx + hw - 0.10, cx + hw - 0.04, cy - 0.28, cy + 0.28, 0.0, 0.74, m_leg)
        self.add_box(group, cx - hw, cx + hw, cy - 0.34, cy + 0.34, 0.74, 0.79, m_top)
        xs = [cx - 0.33, cx + 0.33] if dual else [cx]
        for mx in xs:
            self.add_box(group, mx - 0.05, mx + 0.05, cy - 0.03, cy + 0.05, 0.79, 0.94, m_bezel)
            self.add_box(group, mx - 0.29, mx + 0.29, cy - 0.02, cy + 0.04, 0.92, 1.28, m_bezel)
            self.add_box(group, mx - 0.27, mx + 0.27, cy - 0.03, cy - 0.01, 0.94, 1.26, m_mon)
        self.add_cyl(group, cx, cy - 0.38, 0.0, 0.44, 0.24, 0.03, 6, m_leg)
        self.add_box(group, cx - 0.24, cx + 0.24, cy - 0.58, cy - 0.18, 0.44, 0.51, m_chair)
        self.add_box(group, cx - 0.23, cx + 0.23, cy - 0.62, cy - 0.52, 0.50, 0.98, m_chair)
        if m_lamp is not None and m_glow is not None:
            lx = cx + hw - 0.18
            self.add_cyl(group, lx, cy + 0.12, 0.79, 1.04, 0.06, 0.02, 8, m_lamp)
            self.add_cyl(group, lx, cy + 0.12, 1.00, 1.22, 0.13, 0.08, 10, m_glow)
            self.add_point_light((lx, cy + 0.05, 1.05), 35.0, radius=0.12)

    def add_bookshelf_3d(self, group, cx, cy, w, h, d, m_wood, m_books, n_shelves=5):
        """3D bookshelf that automatically faces inward (+X on left wall, -X on right wall, -Y on back wall)."""
        rm_hw = self.rw * 0.5
        if group == 'shell' and cx < -rm_hw + 0.50:
            # Left wall: open front faces +X, backing against X = -rm_hw, span = max(w, d) along Y
            grp = 'left'
            span_y = max(w, d)
            dep_x = min(w, d)
            x0, x1 = cx - dep_x * 0.5, cx + dep_x * 0.5
            y0, y1 = cy - span_y * 0.5, cy + span_y * 0.5
            self.add_box(grp, x0, x1, y0, y0 + 0.04, 0.0, h, m_wood)
            self.add_box(grp, x0, x1, y1 - 0.04, y1, 0.0, h, m_wood)
            self.add_box(grp, x0, x0 + 0.03, y0, y1, 0.0, h, m_wood)
            for s in range(n_shelves + 1):
                sz = 0.06 + s * (h - 0.10) / n_shelves
                self.add_box(grp, x0, x1, y0 + 0.03, y1 - 0.03, sz, sz + 0.03, m_wood)
                if s < n_shelves:
                    bh = (h - 0.14) / n_shelves * 0.74
                    self.add_box(grp, x0 + 0.04, x1 - 0.05, y0 + 0.06, y1 - 0.06, sz + 0.03, sz + 0.03 + bh, m_books)
            return
        if group == 'shell' and cx > rm_hw - 0.50:
            # Right wall: open front faces -X, backing against X = +rm_hw, span = max(w, d) along Y
            grp = 'right'
            span_y = max(w, d)
            dep_x = min(w, d)
            x0, x1 = cx - dep_x * 0.5, cx + dep_x * 0.5
            y0, y1 = cy - span_y * 0.5, cy + span_y * 0.5
            self.add_box(grp, x0, x1, y0, y0 + 0.04, 0.0, h, m_wood)
            self.add_box(grp, x0, x1, y1 - 0.04, y1, 0.0, h, m_wood)
            self.add_box(grp, x1 - 0.03, x1, y0, y1, 0.0, h, m_wood)
            for s in range(n_shelves + 1):
                sz = 0.06 + s * (h - 0.10) / n_shelves
                self.add_box(grp, x0, x1, y0 + 0.03, y1 - 0.03, sz, sz + 0.03, m_wood)
                if s < n_shelves:
                    bh = (h - 0.14) / n_shelves * 0.74
                    self.add_box(grp, x0 + 0.05, x1 - 0.04, y0 + 0.06, y1 - 0.06, sz + 0.03, sz + 0.03 + bh, m_books)
            return
        # Back wall or Card bookshelf: open front faces -Y
        grp = 'back' if group == 'shell' else group
        hw, hd = w * 0.5, d * 0.5
        self.add_box(grp, cx - hw, cx - hw + 0.04, cy - hd, cy + hd, 0.0, h, m_wood)
        self.add_box(grp, cx + hw - 0.04, cx + hw, cy - hd, cy + hd, 0.0, h, m_wood)
        self.add_box(grp, cx - hw, cx + hw, cy + hd - 0.03, cy + hd, 0.0, h, m_wood)
        for s in range(n_shelves + 1):
            sz = 0.06 + s * (h - 0.10) / n_shelves
            self.add_box(grp, cx - hw + 0.03, cx + hw - 0.03, cy - hd, cy + hd, sz, sz + 0.03, m_wood)
            if s < n_shelves:
                bh = (h - 0.14) / n_shelves * 0.74
                self.add_box(grp, cx - hw + 0.06, cx + hw - 0.06, cy - hd + 0.05, cy + hd - 0.04, sz + 0.03, sz + 0.03 + bh, m_books)

    def add_floor_lamp(self, group, cx, cy, h, m_metal, m_glow, energy=65.0):
        self.add_cyl(group, cx, cy, 0.0, 0.04, 0.18, 0.15, 10, m_metal)
        self.add_cyl(group, cx, cy, 0.03, h - 0.25, 0.02, 0.016, 8, m_metal)
        self.add_cyl(group, cx, cy, h - 0.34, h, 0.23, 0.15, 12, m_glow)
        self.add_point_light((cx, cy, h - 0.18), energy, radius=0.18)

    def add_table_and_chairs(self, group, cx, cy, tw, td, m_top, m_leg, m_chair, n_chairs=2):
        self.add_box(group, cx - tw * 0.44, cx - tw * 0.38, cy - td * 0.42, cy + td * 0.42, 0.0, 0.74, m_leg)
        self.add_box(group, cx + tw * 0.38, cx + tw * 0.44, cy - td * 0.42, cy + td * 0.42, 0.0, 0.74, m_leg)
        self.add_box(group, cx - tw * 0.5, cx + tw * 0.5, cy - td * 0.5, cy + td * 0.5, 0.74, 0.79, m_top)
        xs = np.linspace(cx - tw * 0.36, cx + tw * 0.36, n_chairs) if n_chairs > 1 else [cx]
        for x in xs:
            for side in (-1, 1):
                ych = cy + side * (td * 0.5 + 0.20)
                self.add_box(group, x - 0.18, x + 0.18, ych - 0.16, ych + 0.16, 0.0, 0.46, m_leg)
                self.add_box(group, x - 0.20, x + 0.20, ych - 0.18, ych + 0.18, 0.44, 0.50, m_chair)
                by0, by1 = (ych - 0.20, ych - 0.14) if side < 0 else (ych + 0.14, ych + 0.20)
                self.add_box(group, x - 0.20, x + 0.20, by0, by1, 0.48, 0.88, m_chair)


def make_common_palette(r):
    """Shared material bank with subtle per-room seed offset so patterns never repeat identically."""
    s = float(r) * 3.17
    return {
        'walnut':    make_room_mat(f'r{r}_walnut', '#4a2e1e', 0.36, 0.0, pattern='wood', second_hex='#2a160c', scale=3.2, bump_strength=0.14, seed_off=s),
        'oak':       make_room_mat(f'r{r}_oak', '#a87d52', 0.40, 0.0, pattern='wood', second_hex='#7a5530', scale=3.0, bump_strength=0.14, seed_off=s),
        'mahogany':  make_room_mat(f'r{r}_mahog', '#5a2218', 0.32, 0.0, pattern='wood', second_hex='#30100a', scale=3.4, bump_strength=0.12, seed_off=s),
        'ash':       make_room_mat(f'r{r}_ash', '#ceb898', 0.44, 0.0, pattern='wood', second_hex='#a68d6c', scale=2.8, bump_strength=0.12, seed_off=s),
        'brass':     make_room_mat(f'r{r}_brass', '#c8a048', 0.24, 0.52, bump_strength=0.04, seed_off=s),
        'steel':     make_room_mat(f'r{r}_steel', '#25282c', 0.34, 0.48, bump_strength=0.05, seed_off=s),
        'chrome':    make_room_mat(f'r{r}_chrome', '#ccd2d6', 0.16, 0.55, bump_strength=0.03, seed_off=s),
        'marble':    make_room_mat(f'r{r}_marble', '#e8e4dc', 0.16, 0.0, pattern='marble', second_hex='#a2a6aa', scale=2.2, bump_strength=0.04, seed_off=s),
        'travertine':make_room_mat(f'r{r}_trav', '#d8cab4', 0.26, 0.0, pattern='marble', second_hex='#ab9b84', scale=2.6, bump_strength=0.08, seed_off=s),
        'granite':   make_room_mat(f'r{r}_granite', '#2b2e33', 0.22, 0.0, pattern='plaster', scale=12.0, bump_strength=0.06, seed_off=s),
        'brick':     make_room_mat(f'r{r}_brick', '#8e402c', 0.84, 0.0, pattern='brick', second_hex='#6c2e20', third_hex='#9e9486', scale=4.2, bump_strength=0.28, seed_off=s),
        'subway':    make_room_mat(f'r{r}_subway', '#ebe8e0', 0.22, 0.0, pattern='tile', second_hex='#9c9a94', scale=4.5, bump_strength=0.16, seed_off=s),
        'foliage':   make_room_mat(f'r{r}_fol', '#2f6832', 0.52, 0.0, pattern='fabric', scale=6.0, bump_strength=0.18, seed_off=s),
        'pot_clay':  make_room_mat(f'r{r}_clay', '#b65d3e', 0.72, 0.0, pattern='plaster', scale=9.0, bump_strength=0.12, seed_off=s),
        'pot_white': make_room_mat(f'r{r}_pwhite', '#ece8df', 0.28, 0.0, pattern='plaster', scale=8.0, bump_strength=0.05, seed_off=s),
        'cognac':    make_room_mat(f'r{r}_cognac', '#924c24', 0.38, 0.0, pattern='plaster', scale=18.0, bump_strength=0.10, seed_off=s),
        'espresso':  make_room_mat(f'r{r}_espr', '#3a261d', 0.36, 0.0, pattern='plaster', scale=18.0, bump_strength=0.10, seed_off=s),
        'emerald':   make_room_mat(f'r{r}_emr', '#1e5b47', 0.84, 0.0, pattern='fabric', scale=5.0, bump_strength=0.14, seed_off=s),
        'burgundy':  make_room_mat(f'r{r}_burg', '#6d222e', 0.84, 0.0, pattern='fabric', scale=5.0, bump_strength=0.14, seed_off=s),
        'linen':     make_room_mat(f'r{r}_linen', '#ded6c5', 0.88, 0.0, pattern='fabric', scale=6.0, bump_strength=0.14, seed_off=s),
        'terracotta':make_room_mat(f'r{r}_terra', '#b85c3a', 0.86, 0.0, pattern='fabric', scale=6.0, bump_strength=0.14, seed_off=s),
        'navy':      make_room_mat(f'r{r}_navy', '#263c58', 0.86, 0.0, pattern='fabric', scale=6.0, bump_strength=0.14, seed_off=s),
        'charcoal':  make_room_mat(f'r{r}_char', '#30343a', 0.78, 0.0, pattern='fabric', scale=8.0, bump_strength=0.14, seed_off=s),
        'books':     make_room_mat(f'r{r}_books', '#8e2d24', 0.66, 0.0, pattern='books', second_hex='#274568', scale=4.2, bump_strength=0.18, seed_off=s),
        'books2':    make_room_mat(f'r{r}_books2', '#2c5b3e', 0.66, 0.0, pattern='books', second_hex='#b88c38', scale=4.4, bump_strength=0.18, seed_off=s + 2.0),
        'art1':      make_room_mat(f'r{r}_art1', '#2c4a64', 0.52, 0.0, pattern='art', second_hex='#d89c62', third_hex='#3c6854', scale=2.2, bump_strength=0.06, seed_off=s),
        'art2':      make_room_mat(f'r{r}_art2', '#e0d6c2', 0.52, 0.0, pattern='art', second_hex='#b84c32', third_hex='#28425e', scale=1.9, bump_strength=0.06, seed_off=s + 5.0),
        'screen':    make_room_mat(f'r{r}_scr', '#68b4f4', 0.16, 0.0, emit_strength=0.82, emit_hex='#b8dcff', pattern='screen', second_hex='#2a4868', scale=4.0, bump_strength=0.02, seed_off=s),
        'lamp':      make_room_mat(f'r{r}_lamp', '#f8ebd0', 0.55, 0.0, emit_strength=0.95, emit_hex='#ffffff', pattern='fabric', scale=8.0, bump_strength=0.05, seed_off=s),
        'troffer':   make_room_mat(f'r{r}_trof', '#f4f7fa', 0.25, 0.0, emit_strength=1.0, emit_hex='#ffffff', bump_strength=0.0, seed_off=s),
        'hearth':    make_room_mat(f'r{r}_hearth', '#f07824', 0.60, 0.0, emit_strength=0.95, emit_hex='#ff9238', pattern='plaster', scale=10.0, bump_strength=0.12, seed_off=s),
        'chalk':     make_room_mat(f'r{r}_chalk', '#1d2224', 0.84, 0.0, pattern='chalk', second_hex='#a8a69e', scale=2.6, bump_strength=0.05, seed_off=s),
        'rug_pers':  make_room_mat(f'r{r}_rugp', '#7c2824', 0.92, 0.0, pattern='rug', second_hex='#c8a458', scale=2.6, bump_strength=0.16, seed_off=s),
        'rug_mod':   make_room_mat(f'r{r}_rugm', '#ccc2b2', 0.92, 0.0, pattern='rug', second_hex='#6c665c', scale=3.2, bump_strength=0.16, seed_off=s),
        'curt_crm':  make_room_mat(f'r{r}_ccrm', '#e0d8c8', 0.88, 0.0, pattern='curtain', scale=4.0, bump_strength=0.22, seed_off=s),
        'curt_sage': make_room_mat(f'r{r}_csag', '#687e6c', 0.88, 0.0, pattern='curtain', scale=4.0, bump_strength=0.22, seed_off=s),
        'curt_navy': make_room_mat(f'r{r}_cnav', '#2c3e56', 0.88, 0.0, pattern='curtain', scale=4.0, bump_strength=0.22, seed_off=s),
        'btl_amb':   make_room_mat(f'r{r}_bamb', '#c47420', 0.14, 0.0, emit_strength=0.45, emit_hex='#ffe0a8', bump_strength=0.02, seed_off=s),
        'btl_grn':   make_room_mat(f'r{r}_bgrn', '#24763c', 0.14, 0.0, emit_strength=0.42, emit_hex='#b8ffd0', bump_strength=0.02, seed_off=s),
        'btl_red':   make_room_mat(f'r{r}_bred', '#94222c', 0.14, 0.0, emit_strength=0.40, emit_hex='#ffb8b8', bump_strength=0.02, seed_off=s),
        'pastry':    make_room_mat(f'r{r}_past', '#cf9342', 0.56, 0.0, pattern='plaster', scale=14.0, bump_strength=0.18, seed_off=s),
        'cooler':    make_room_mat(f'r{r}_cool', '#d8eaf4', 0.20, 0.0, emit_strength=0.78, emit_hex='#f0f8ff', bump_strength=0.02, seed_off=s),
        'glass_part':make_room_mat(f'r{r}_gprt', '#8da8b8', 0.10, 0.12, bump_strength=0.02, seed_off=s),
    }


def build_room_scene(room_idx):
    """Build one of the 24 distinct San Francisco architectural rooms in Blender."""
    p = make_common_palette(room_idx)
    s = float(room_idx) * 2.13

    # Room dimensions tuned by architectural typology
    if room_idx in (16, 17):
        b = RoomSceneBuilder(rw=4.8, rh=3.6, depth=5.6, seed=room_idx)
    elif room_idx >= 18:
        b = RoomSceneBuilder(rw=4.6, rh=3.2, depth=4.8, seed=room_idx)
    else:
        b = RoomSceneBuilder(rw=4.2, rh=3.0, depth=4.6, seed=room_idx)
    hw, d, rh = b.rw * 0.5, b.depth, b.rh

    # ========================================================================= 0..8 FiDi OFFICES
    if room_idx == 0:  # office_executive
        m_wall = make_room_mat('r0_w', '#d6cfc2', 0.80, pattern='plaster', scale=4.5, seed_off=s)
        m_ceil = make_room_mat('r0_c', '#e6e4de', 0.86, pattern='tbar_ceiling', second_hex='#a6a49e', scale=2.2, seed_off=s)
        m_flr = make_room_mat('r0_f', '#725034', 0.34, pattern='wood_floor', second_hex='#543822', scale=2.4, bump_strength=0.16, seed_off=s)
        b.build_shell_box(p['walnut'], m_wall, m_wall, m_ceil, m_flr, m_trim=p['walnut'])
        b.add_box('shell', -1.25, 1.25, 0.85, 3.35, 0.0, 0.015, p['rug_mod'])
        b.add_wall_art('back', 0.0, 1.38, 1.55, 0.98, p['brass'], p['art2'])
        b.add_wall_art('left', 2.2, 1.35, 1.20, 0.85, p['walnut'], p['art1'])
        b.add_bookshelf_3d('shell', hw - 0.18, 2.3, 0.34, 2.25, 1.55, p['walnut'], p['books'])
        b.add_troffers(p['troffer'], p['steel'], cols=2, rows=2, energy=85.0)
        b.add_wall_sconce('back', -1.25, 1.90, p['brass'], p['lamp'])
        b.add_wall_sconce('back', 1.25, 1.90, p['brass'], p['lamp'])
        # Card 0: window plant + brass pendant
        b.add_plant('card0', -1.48, d * 0.14, 1.65, p['pot_white'], p['foliage'], p['walnut'])
        b.add_pendant('card0', 0.0, d * 0.16, rh - 0.72, p['brass'], p['lamp'], r=0.18, h=0.22, energy=55.0)
        # Card 1: executive walnut desk + dual monitors + leather chair + brass desk lamp
        b.add_desk_station('card1', 0.0, d * 0.43, 2.15, p['walnut'], p['steel'], p['screen'], p['steel'], p['espresso'], dual=True, m_lamp=p['brass'], m_glow=p['lamp'])
        # Card 2: rear credenza + tall brass floor lamp + bookshelf corner
        b.add_box('card2', -1.45, 1.15, d * 0.72 - 0.24, d * 0.72 + 0.24, 0.0, 0.78, p['walnut'])
        b.add_floor_lamp('card2', 1.48, d * 0.70, 1.82, p['brass'], p['lamp'], energy=65.0)

    elif room_idx == 1:  # office_open_plan
        m_wall = make_room_mat('r1_w', '#dfe2e4', 0.82, pattern='plaster', scale=5.0, seed_off=s)
        m_acc = make_room_mat('r1_wa', '#465868', 0.82, pattern='plaster', scale=4.0, seed_off=s)
        m_ceil = make_room_mat('r1_c', '#eceee9', 0.88, pattern='tbar_ceiling', second_hex='#9ea2a6', scale=2.5, seed_off=s)
        m_flr = make_room_mat('r1_f', '#4e545c', 0.90, pattern='carpet', second_hex='#3f454d', scale=2.2, seed_off=s)
        b.build_shell_box(m_acc, m_wall, m_wall, m_ceil, m_flr, m_trim=p['steel'], crown=False)
        # Whiteboard on left wall, acoustic slats on right wall
        b.add_box('shell', -hw, -hw + 0.04, 1.1, 3.4, 1.0, 2.15, p['pot_white'])
        for y in np.linspace(0.6, d - 0.6, 8):
            b.add_box('shell', hw - 0.07, hw, y - 0.08, y + 0.08, 0.15, rh - 0.15, p['oak'])
        b.add_wall_art('back', 0.0, 1.35, 1.85, 0.92, p['steel'], p['art2'])
        b.add_troffers(p['troffer'], p['steel'], cols=2, rows=2, energy=105.0)
        # Card 0: linear suspended LED + corner plant
        b.add_box('card0', -1.15, 1.15, d * 0.14 - 0.06, d * 0.14 + 0.06, rh - 0.48, rh - 0.40, p['troffer'])
        b.add_plant('card0', 1.52, d * 0.15, 1.48, p['pot_white'], p['foliage'], p['walnut'])
        # Card 1: front twin workstation bank
        b.add_desk_station('card1', -0.92, d * 0.42, 1.50, p['ash'], p['steel'], p['screen'], p['steel'], p['charcoal'], dual=True)
        b.add_desk_station('card1', 0.92, d * 0.42, 1.50, p['ash'], p['steel'], p['screen'], p['steel'], p['charcoal'], dual=True)
        # Card 2: rear workstation bank + low filing credenza
        b.add_desk_station('card2', -0.88, d * 0.72, 1.48, p['ash'], p['steel'], p['screen'], p['steel'], p['charcoal'], dual=True)
        b.add_desk_station('card2', 0.88, d * 0.72, 1.48, p['ash'], p['steel'], p['screen'], p['steel'], p['charcoal'], dual=True)

    elif room_idx == 2:  # office_conference
        m_wall = make_room_mat('r2_w', '#dedad2', 0.80, pattern='plaster', scale=4.5, seed_off=s)
        m_ceil = make_room_mat('r2_c', '#eae8e2', 0.86, pattern='tbar_ceiling', second_hex='#a0a09a', scale=2.2, seed_off=s)
        m_flr = make_room_mat('r2_f', '#545860', 0.88, pattern='carpet', second_hex='#444850', scale=2.0, seed_off=s)
        b.build_shell_box(m_wall, p['walnut'], m_wall, m_ceil, m_flr, m_trim=p['steel'], crown=False)
        # Large glowing wall presentation monitor on back wall
        b.add_box('shell', -1.18, 1.18, d - 0.09, d, 1.05, 2.28, p['steel'])
        b.add_box('shell', -1.12, 1.12, d - 0.10, d - 0.07, 1.10, 2.23, p['screen'])
        # Glass-framed acoustic panel on right wall
        b.add_box('shell', hw - 0.05, hw, 0.8, 3.8, 0.9, 2.2, p['navy'])
        b.add_troffers(p['troffer'], p['steel'], cols=2, rows=2, energy=95.0)
        # Card 0: linear architectural pendant bar + corner plant
        b.add_box('card0', -1.05, 1.05, d * 0.16 - 0.05, d * 0.16 + 0.05, rh - 0.58, rh - 0.48, p['brass'])
        b.add_box('card0', -1.00, 1.00, d * 0.16 - 0.04, d * 0.16 + 0.04, rh - 0.60, rh - 0.57, p['troffer'])
        b.add_plant('card0', -1.55, d * 0.14, 1.68, p['steel'], p['foliage'], p['walnut'])
        # Card 1: long walnut conference table + 6 leather chairs
        b.add_table_and_chairs('card1', 0.0, d * 0.44, 2.65, 1.05, p['walnut'], p['steel'], p['cognac'], n_chairs=3)
        # Card 2: rear credenza + coffee carafe + tall plant
        b.add_box('card2', -1.15, 1.15, d * 0.74 - 0.22, d * 0.74 + 0.22, 0.0, 0.78, p['walnut'])
        b.add_plant('card2', 1.52, d * 0.74, 1.72, p['pot_white'], p['foliage'], p['walnut'])

    elif room_idx == 3:  # office_glass_partition
        m_wall = make_room_mat('r3_w', '#e4e7ea', 0.80, pattern='plaster', scale=4.5, seed_off=s)
        m_ceil = make_room_mat('r3_c', '#eef0f2', 0.88, pattern='tbar_ceiling', second_hex='#a8aeb4', scale=2.4, seed_off=s)
        m_flr = make_room_mat('r3_f', '#8e8a82', 0.46, pattern='plaster', scale=5.5, bump_strength=0.10, seed_off=s)
        b.build_shell_box(m_wall, m_wall, p['oak'], m_ceil, m_flr, m_trim=p['steel'], crown=False)
        b.add_wall_art('back', -0.95, 1.32, 1.15, 0.86, p['steel'], p['art1'])
        b.add_wall_art('back', 0.95, 1.32, 1.15, 0.86, p['steel'], p['art2'])
        b.add_wall_art('left', 2.3, 1.30, 1.65, 0.95, p['steel'], p['art2'])
        b.add_troffers(p['troffer'], p['steel'], cols=2, rows=2, energy=100.0)
        # Card 0: sleek pendant lights + tall plant
        b.add_pendant('card0', -0.85, d * 0.14, rh - 0.65, p['steel'], p['troffer'], r=0.12, h=0.18, energy=45.0)
        b.add_pendant('card0', 0.85, d * 0.14, rh - 0.65, p['steel'], p['troffer'], r=0.12, h=0.18, energy=45.0)
        b.add_plant('card0', 1.56, d * 0.15, 1.55, p['pot_white'], p['foliage'], p['oak'])
        # Card 1: bright modern desk cluster
        b.add_desk_station('card1', -0.82, d * 0.42, 1.52, p['oak'], p['steel'], p['screen'], p['steel'], p['charcoal'], dual=True)
        b.add_desk_station('card1', 0.86, d * 0.42, 1.48, p['oak'], p['steel'], p['screen'], p['steel'], p['charcoal'], dual=False, m_lamp=p['brass'], m_glow=p['lamp'])
        # Card 2: blackened-steel glass office partition mullions across midground!
        y_p = d * 0.70
        for px in (-hw + 0.05, -0.75, 0.75, hw - 0.05):
            b.add_box('card2', px - 0.04, px + 0.04, y_p - 0.04, y_p + 0.04, 0.0, rh, p['steel'])
        b.add_box('card2', -hw, hw, y_p - 0.04, y_p + 0.04, 1.05, 1.11, p['steel'])
        b.add_box('card2', -hw, hw, y_p - 0.04, y_p + 0.04, 2.15, 2.21, p['steel'])
        b.add_box('card2', -1.8, -0.82, y_p + 0.10, y_p + 0.55, 0.0, 0.78, p['oak'])

    elif room_idx == 4:  # office_corner_studio
        m_wall = make_room_mat('r4_w', '#d8d2c6', 0.82, pattern='plaster', scale=5.0, seed_off=s)
        m_ceil = make_room_mat('r4_c', '#c8c4bc', 0.84, pattern='plaster', scale=4.0, seed_off=s)
        m_flr = make_room_mat('r4_f', '#9c7852', 0.36, pattern='wood_floor', second_hex='#7c5c3c', scale=2.2, bump_strength=0.16, seed_off=s)
        b.build_shell_box(p['brick'], m_wall, m_wall, m_ceil, m_flr, m_trim=p['steel'], crown=False)
        # Exposed ceiling timber joists + track light bar
        for ty in np.linspace(0.6, d - 0.6, 4):
            b.add_box('shell', -hw, hw, ty - 0.08, ty + 0.08, rh - 0.16, rh, p['walnut'])
        b.add_troffers(p['lamp'], p['steel'], cols=2, rows=2, energy=85.0)
        b.add_wall_art('back', -0.92, 1.25, 1.10, 1.05, p['oak'], p['art2'])
        b.add_wall_art('back', 0.85, 1.30, 1.18, 0.96, p['steel'], p['art1'])
        b.add_bookshelf_3d('shell', -hw + 0.20, 2.3, 0.36, 2.15, 1.85, p['oak'], p['books2'])
        b.add_wall_art('right', 2.2, 1.25, 1.65, 1.00, p['oak'], p['art2'])
        # Card 0: industrial dome pendants + potted monstera
        b.add_pendant('card0', -0.80, d * 0.14, rh - 0.75, p['steel'], p['lamp'], r=0.19, h=0.22, energy=55.0)
        b.add_pendant('card0', 0.80, d * 0.14, rh - 0.75, p['steel'], p['lamp'], r=0.19, h=0.22, energy=55.0)
        b.add_plant('card0', -1.52, d * 0.14, 1.52, p['pot_clay'], p['foliage'], p['walnut'])
        # Card 1: studio drafting/work table + monitors + architect lamp
        b.add_desk_station('card1', -0.15, d * 0.42, 2.30, p['ash'], p['steel'], p['screen'], p['steel'], p['cognac'], dual=True, m_lamp=p['brass'], m_glow=p['lamp'])
        # Card 2: rear shelving + tall floor lamp
        b.add_bookshelf_3d('card2', -1.05, d * 0.72, 1.35, 2.10, 0.36, p['oak'], p['books'])
        b.add_floor_lamp('card2', 1.35, d * 0.70, 1.85, p['steel'], p['lamp'], energy=60.0)

    elif room_idx == 5:  # office_law_library
        m_wall = make_room_mat('r5_w', '#2c4038', 0.78, pattern='plaster', scale=4.0, seed_off=s)
        m_ceil = make_room_mat('r5_c', '#e2dcd0', 0.84, pattern='plaster', scale=4.0, seed_off=s)
        m_flr = make_room_mat('r5_f', '#5a3622', 0.30, pattern='wood_floor', second_hex='#3d2214', scale=2.5, bump_strength=0.15, seed_off=s)
        b.build_shell_box(p['mahogany'], m_wall, m_wall, m_ceil, m_flr, m_trim=p['mahogany'], wainscot=True)
        b.add_box('shell', -1.45, 1.45, 0.75, 3.65, 0.0, 0.015, p['rug_pers'])
        # Floor-to-ceiling bound law bookcases on back & left walls
        b.add_bookshelf_3d('shell', -0.95, d - 0.22, 1.75, 2.55, 0.38, p['mahogany'], p['books'], n_shelves=6)
        b.add_bookshelf_3d('shell', 0.95, d - 0.22, 1.75, 2.55, 0.38, p['mahogany'], p['books2'], n_shelves=6)
        b.add_wall_art('left', 2.2, 1.32, 1.25, 0.92, p['brass'], p['art1'])
        b.add_wall_sconce('right', 1.4, 1.88, p['brass'], p['lamp'])
        b.add_wall_sconce('right', 3.2, 1.88, p['brass'], p['lamp'])
        b.add_troffers(p['lamp'], p['mahogany'], cols=2, rows=2, energy=78.0)
        # Card 0: flanking dark-navy curtains + brass chandelier pendant
        b.add_drapes('card0', p['curt_navy'], p['brass'], width_frac=0.15, y_frac=0.11)
        b.add_pendant('card0', 0.0, d * 0.16, rh - 0.78, p['brass'], p['lamp'], r=0.22, h=0.24, energy=60.0)
        # Card 1: mahogany conference/reading table + banker lamp + leather chairs
        b.add_table_and_chairs('card1', 0.0, d * 0.44, 2.30, 1.00, p['mahogany'], p['mahogany'], p['emerald'], n_chairs=2)
        b.add_cyl('card1', 0.0, d * 0.44, 0.79, 1.15, 0.07, 0.16, 10, p['lamp'])
        b.add_point_light((0.0, d * 0.44, 1.08), 55.0, radius=0.16)
        # Card 2: tall brass reading floor lamp + cognac leather club chair
        b.add_floor_lamp('card2', -1.35, d * 0.72, 1.82, p['brass'], p['lamp'], energy=65.0)
        b.add_sofa('card2', 0.75, d * 0.74, 1.15, p['cognac'], p['mahogany'], p['linen'], p['emerald'])

    elif room_idx == 6:  # office_modern_loft
        m_wall = make_room_mat('r6_w', '#dedad2', 0.82, pattern='plaster', scale=4.5, seed_off=s)
        m_ceil = make_room_mat('r6_c', '#826448', 0.56, pattern='wood_floor', second_hex='#624830', scale=2.2, seed_off=s)
        m_flr = make_room_mat('r6_f', '#8e6642', 0.34, pattern='wood_floor', second_hex='#6c4a2c', scale=2.3, bump_strength=0.16, seed_off=s)
        b.build_shell_box(p['brick'], p['brick'], m_wall, m_ceil, m_flr, m_trim=p['steel'], crown=False)
        for ty in np.linspace(0.7, d - 0.7, 4):
            b.add_box('shell', -hw, hw, ty - 0.10, ty + 0.10, rh - 0.20, rh, p['walnut'])
        b.add_wall_art('back', 0.0, 1.35, 1.65, 0.96, p['steel'], p['art2'])
        b.add_wall_art('right', 2.2, 1.30, 1.45, 0.92, p['steel'], p['art1'])
        b.add_troffers(p['lamp'], p['steel'], cols=2, rows=2, energy=88.0)
        # Card 0: heavy timber column + warm globe pendants + plant
        b.add_box('card0', -hw + 0.12, -hw + 0.36, d * 0.14 - 0.12, d * 0.14 + 0.12, 0.0, rh, p['walnut'])
        b.add_pendant('card0', -0.60, d * 0.15, rh - 0.80, p['steel'], p['lamp'], r=0.16, h=0.22, energy=55.0)
        b.add_pendant('card0', 0.72, d * 0.15, rh - 0.80, p['steel'], p['lamp'], r=0.16, h=0.22, energy=55.0)
        b.add_plant('card0', 1.50, d * 0.14, 1.60, p['pot_clay'], p['foliage'], p['walnut'])
        # Card 1: standing oak tech desks + glowing dual monitors
        b.add_desk_station('card1', -0.82, d * 0.42, 1.50, p['oak'], p['steel'], p['screen'], p['steel'], p['charcoal'], dual=True)
        b.add_desk_station('card1', 0.86, d * 0.42, 1.50, p['oak'], p['steel'], p['screen'], p['steel'], p['cognac'], dual=True)
        # Card 2: lounge sofa + floor lamp
        b.add_sofa('card2', -0.25, d * 0.74, 1.95, p['cognac'], p['steel'], p['navy'], p['linen'])
        b.add_floor_lamp('card2', 1.35, d * 0.72, 1.80, p['steel'], p['lamp'], energy=60.0)

    elif room_idx == 7:  # office_trading_floor
        m_wall = make_room_mat('r7_w', '#ccd2d8', 0.80, pattern='plaster', scale=5.0, seed_off=s)
        m_back = make_room_mat('r7_wb', '#26303c', 0.74, pattern='plaster', scale=4.0, seed_off=s)
        m_ceil = make_room_mat('r7_c', '#e4e8ec', 0.86, pattern='tbar_ceiling', second_hex='#949aa2', scale=2.6, seed_off=s)
        m_flr = make_room_mat('r7_f', '#363b42', 0.90, pattern='carpet', second_hex='#2c3038', scale=2.4, seed_off=s)
        b.build_shell_box(m_back, m_wall, m_wall, m_ceil, m_flr, m_trim=p['steel'], crown=False)
        # Glowing wall ticker & status displays on back wall
        b.add_box('shell', -1.80, 1.80, d - 0.07, d, 2.05, 2.38, p['screen'])
        b.add_box('shell', -1.55, -0.15, d - 0.08, d, 1.10, 1.88, p['screen'])
        b.add_box('shell', 0.15, 1.55, d - 0.08, d, 1.10, 1.88, p['screen'])
        b.add_box('shell', -hw, -hw + 0.06, 0.8, 3.6, 1.05, 2.05, p['screen'])
        b.add_troffers(p['troffer'], p['steel'], cols=2, rows=2, energy=115.0)
        # Card 0: linear LED strip + structural mullion post
        b.add_box('card0', -1.45, 1.45, d * 0.14 - 0.05, d * 0.14 + 0.05, rh - 0.42, rh - 0.34, p['troffer'])
        b.add_box('card0', hw - 0.28, hw - 0.10, d * 0.14 - 0.10, d * 0.14 + 0.10, 0.0, rh, p['steel'])
        # Card 1 & Card 2: high-density multi-monitor trading rows
        b.add_desk_station('card1', -0.95, d * 0.42, 1.65, p['granite'], p['steel'], p['screen'], p['steel'], p['charcoal'], dual=True)
        b.add_desk_station('card1', 0.95, d * 0.42, 1.65, p['granite'], p['steel'], p['screen'], p['steel'], p['charcoal'], dual=True)
        b.add_desk_station('card2', -0.92, d * 0.72, 1.65, p['granite'], p['steel'], p['screen'], p['steel'], p['charcoal'], dual=True)
        b.add_desk_station('card2', 0.92, d * 0.72, 1.65, p['granite'], p['steel'], p['screen'], p['steel'], p['charcoal'], dual=True)

    # ========================================================================= 8..16 SF RESIDENTIAL
    elif room_idx == 8:  # res_victorian_parlor
        m_wall = make_room_mat('r8_w', '#c8cfc0', 0.80, pattern='plaster', scale=4.2, seed_off=s)
        m_trim = make_room_mat('r8_t', '#ebe6da', 0.46, pattern='plaster', scale=6.0, seed_off=s)
        m_ceil = make_room_mat('r8_c', '#ece8de', 0.84, pattern='plaster', scale=3.5, seed_off=s)
        m_flr = make_room_mat('r8_f', '#784c2c', 0.32, pattern='wood_floor', second_hex='#58341c', scale=2.5, bump_strength=0.16, seed_off=s)
        b.build_shell_box(m_wall, m_wall, m_wall, m_ceil, m_flr, m_trim=m_trim, crown=True, wainscot=True)
        b.add_box('shell', -1.45, 1.45, 0.75, 3.55, 0.0, 0.015, p['rug_pers'])
        # Carved fireplace hearth on back center
        b.add_box('shell', -0.78, 0.78, d - 0.30, d, 0.0, 1.30, p['mahogany'])
        b.add_box('shell', -0.86, 0.86, d - 0.36, d, 1.30, 1.39, p['mahogany'])
        b.add_box('shell', -0.62, 0.62, d - 0.31, d - 0.25, 0.0, 1.18, p['marble'])
        b.add_box('shell', -0.40, 0.40, d - 0.32, d - 0.22, 0.06, 0.82, p['granite'])
        b.add_box('shell', -0.26, 0.26, d - 0.31, d - 0.24, 0.12, 0.46, p['hearth'])
        b.add_wall_art('back', 0.0, 1.50, 1.05, 0.88, p['brass'], p['art1'])
        # Distinct Left (bookcase) vs Right (gilded art + sconce)
        b.add_bookshelf_3d('shell', -hw + 0.22, 2.35, 0.38, 2.30, 1.65, p['mahogany'], p['books'])
        b.add_wall_art('right', 2.25, 1.35, 1.25, 0.96, p['brass'], p['art2'])
        b.add_wall_sconce('back', -1.18, 1.92, p['brass'], p['lamp'])
        b.add_wall_sconce('back', 1.18, 1.92, p['brass'], p['lamp'])
        b.add_cyl('shell', 0.0, d * 0.48, rh - 0.06, rh, 0.42, 0.42, 14, m_trim)  # ceiling medallion
        b.add_area_light((0.0, d * 0.48, rh - 0.14), 0.7, 0.7, 90.0)
        # Card 0: flanking Victorian curtains + hanging brass pendant + fern
        b.add_drapes('card0', p['curt_sage'], p['brass'], width_frac=0.18, y_frac=0.10)
        b.add_pendant('card0', 0.0, d * 0.16, rh - 0.78, p['brass'], p['lamp'], r=0.22, h=0.24, energy=60.0)
        b.add_plant('card0', 1.25, d * 0.15, 1.25, p['pot_white'], p['foliage'], p['walnut'])
        # Card 1: tufted emerald velvet sofa + carved coffee table
        b.add_sofa('card1', -0.15, d * 0.44, 2.05, p['emerald'], p['mahogany'], p['linen'], p['terracotta'])
        b.add_box('card1', -0.68, 0.44, d * 0.32 - 0.22, d * 0.32 + 0.22, 0.40, 0.46, p['walnut'])
        b.add_box('card1', -0.62, -0.56, d * 0.32 - 0.18, d * 0.32 + 0.18, 0.0, 0.40, p['walnut'])
        b.add_box('card1', 0.32, 0.38, d * 0.32 - 0.18, d * 0.32 + 0.18, 0.0, 0.40, p['walnut'])
        # Card 2: tall brass floor lamp + burgundy armchair + side table
        b.add_floor_lamp('card2', 1.38, d * 0.68, 1.82, p['brass'], p['lamp'], energy=70.0)
        b.add_sofa('card2', -1.25, d * 0.72, 0.96, p['burgundy'], p['mahogany'], p['linen'], p['linen'])

    elif room_idx == 9:  # res_bay_living
        m_wall = make_room_mat('r9_w', '#e4dfd4', 0.80, pattern='plaster', scale=4.2, seed_off=s)
        m_trim = make_room_mat('r9_t', '#f0ece4', 0.45, pattern='plaster', scale=6.0, seed_off=s)
        m_ceil = make_room_mat('r9_c', '#f2efe8', 0.86, pattern='plaster', scale=3.5, seed_off=s)
        m_flr = make_room_mat('r9_f', '#a2764c', 0.34, pattern='wood_floor', second_hex='#805a36', scale=2.4, bump_strength=0.16, seed_off=s)
        b.build_shell_box(m_wall, m_wall, m_wall, m_ceil, m_flr, m_trim=m_trim, crown=True, wainscot=True)
        b.add_box('shell', -1.45, 1.45, 0.70, 3.60, 0.0, 0.015, p['rug_mod'])
        b.add_wall_art('back', -0.78, 1.38, 1.05, 0.88, p['oak'], p['art1'])
        b.add_wall_art('back', 0.78, 1.38, 1.05, 0.88, p['oak'], p['art2'])
        b.add_wall_art('left', 2.2, 1.35, 1.45, 0.92, p['brass'], p['art2'])
        b.add_bookshelf_3d('shell', hw - 0.22, 2.35, 0.36, 2.25, 1.55, p['oak'], p['books2'])
        b.add_area_light((0.0, d * 0.46, rh - 0.14), 0.9, 0.9, 100.0)
        b.add_drapes('card0', p['curt_crm'], p['brass'], width_frac=0.17, y_frac=0.10)
        b.add_plant('card0', -1.24, d * 0.15, 1.55, p['pot_clay'], p['foliage'], p['oak'])
        b.add_sofa('card1', 0.0, d * 0.44, 2.15, p['linen'], p['oak'], p['terracotta'], p['navy'])
        b.add_cyl('card1', 0.0, d * 0.30, 0.0, 0.42, 0.38, 0.42, 12, p['walnut'])
        b.add_floor_lamp('card2', 1.40, d * 0.70, 1.78, p['brass'], p['lamp'], energy=68.0)
        b.add_box('card2', -1.35, 0.65, d * 0.74 - 0.24, d * 0.74 + 0.24, 0.0, 0.76, p['oak'])
        b.add_cyl('card2', -0.95, d * 0.74, 0.76, 1.24, 0.14, 0.10, 10, p['lamp'])
        b.add_point_light((-0.95, d * 0.74, 1.12), 45.0, radius=0.15)

    elif room_idx == 10:  # res_dining_room
        m_wall = make_room_mat('r10_w', '#d6c8b6', 0.80, pattern='plaster', scale=4.2, seed_off=s)
        m_trim = make_room_mat('r10_t', '#eee8dc', 0.46, pattern='plaster', scale=6.0, seed_off=s)
        m_ceil = make_room_mat('r10_c', '#f0ece4', 0.84, pattern='plaster', scale=3.5, seed_off=s)
        m_flr = make_room_mat('r10_f', '#805434', 0.32, pattern='wood_floor', second_hex='#5c3a20', scale=2.4, bump_strength=0.16, seed_off=s)
        b.build_shell_box(m_wall, m_wall, m_wall, m_ceil, m_flr, m_trim=m_trim, crown=True, wainscot=True)
        b.add_box('shell', -1.55, 1.55, 0.85, 3.65, 0.0, 0.015, p['rug_pers'])
        b.add_wall_art('back', 0.0, 1.35, 1.38, 0.96, p['brass'], p['art1'])
        b.add_wall_sconce('back', -1.15, 1.85, p['brass'], p['lamp'])
        b.add_wall_sconce('back', 1.15, 1.85, p['brass'], p['lamp'])
        b.add_wall_art('left', 2.3, 1.35, 1.35, 0.92, p['walnut'], p['art2'])
        b.add_area_light((0.0, d * 0.45, rh - 0.15), 0.9, 0.9, 95.0)
        b.add_drapes('card0', p['curt_crm'], p['brass'], width_frac=0.16, y_frac=0.10)
        b.add_pendant('card0', -0.45, d * 0.16, rh - 0.82, p['brass'], p['lamp'], r=0.16, h=0.22, energy=50.0)
        b.add_pendant('card0', 0.45, d * 0.16, rh - 0.82, p['brass'], p['lamp'], r=0.16, h=0.22, energy=50.0)
        b.add_table_and_chairs('card1', 0.0, d * 0.44, 2.25, 1.02, p['walnut'], p['walnut'], p['linen'], n_chairs=3)
        # Sideboard buffet with twin lamps on Card 2
        b.add_box('card2', -1.25, 1.25, d * 0.74 - 0.24, d * 0.74 + 0.24, 0.0, 0.86, p['walnut'])
        for lx in (-0.92, 0.92):
            b.add_cyl('card2', lx, d * 0.74, 0.86, 1.12, 0.07, 0.04, 8, p['brass'])
            b.add_cyl('card2', lx, d * 0.74, 1.10, 1.38, 0.16, 0.11, 10, p['lamp'])
            b.add_point_light((lx, d * 0.74, 1.24), 45.0, radius=0.15)

    elif room_idx == 11:  # res_warm_library
        m_wall = make_room_mat('r11_w', '#284448', 0.78, pattern='plaster', scale=4.5, seed_off=s)
        m_ceil = make_room_mat('r11_c', '#e4ddd0', 0.84, pattern='plaster', scale=4.0, seed_off=s)
        m_flr = make_room_mat('r11_f', '#664026', 0.32, pattern='wood_floor', second_hex='#482a16', scale=2.5, bump_strength=0.16, seed_off=s)
        b.build_shell_box(m_wall, m_wall, m_wall, m_ceil, m_flr, m_trim=p['walnut'], crown=True, wainscot=True)
        b.add_box('shell', -1.40, 1.40, 0.80, 3.55, 0.0, 0.015, p['rug_pers'])
        b.add_bookshelf_3d('shell', -0.95, d - 0.22, 1.70, 2.55, 0.36, p['walnut'], p['books'], n_shelves=6)
        b.add_bookshelf_3d('shell', 0.95, d - 0.22, 1.70, 2.55, 0.36, p['walnut'], p['books2'], n_shelves=6)
        b.add_wall_art('left', 2.2, 1.32, 1.25, 0.95, p['brass'], p['art1'])
        b.add_wall_sconce('right', 2.2, 1.85, p['brass'], p['lamp'])
        b.add_area_light((0.0, d * 0.48, rh - 0.15), 0.8, 0.8, 85.0)
        b.add_drapes('card0', p['curt_navy'], p['brass'], width_frac=0.16, y_frac=0.10)
        b.add_plant('card0', -1.25, d * 0.14, 1.35, p['pot_clay'], p['foliage'], p['walnut'])
        b.add_desk_station('card1', -0.45, d * 0.42, 1.60, p['walnut'], p['walnut'], p['screen'], p['steel'], p['cognac'], dual=False, m_lamp=p['brass'], m_glow=p['lamp'])
        b.add_sofa('card1', 1.15, d * 0.46, 0.95, p['cognac'], p['walnut'], p['linen'], p['linen'])
        b.add_floor_lamp('card2', 1.38, d * 0.72, 1.82, p['brass'], p['lamp'], energy=70.0)
        b.add_bookshelf_3d('card2', -1.10, d * 0.72, 1.25, 2.15, 0.34, p['walnut'], p['books2'])

    elif room_idx == 12:  # res_bright_bedroom
        m_wall = make_room_mat('r12_w', '#ebe5da', 0.82, pattern='plaster', scale=4.2, seed_off=s)
        m_acc = make_room_mat('r12_wa', '#c8b8a8', 0.82, pattern='plaster', scale=4.0, seed_off=s)
        m_ceil = make_room_mat('r12_c', '#f2efe8', 0.86, pattern='plaster', scale=3.5, seed_off=s)
        m_flr = make_room_mat('r12_f', '#ad845a', 0.36, pattern='wood_floor', second_hex='#8a6440', scale=2.4, bump_strength=0.15, seed_off=s)
        b.build_shell_box(m_acc, m_wall, m_wall, m_ceil, m_flr, m_trim=m_ceil, crown=True)
        b.add_box('shell', -1.55, 1.55, 1.10, 3.85, 0.0, 0.015, p['rug_mod'])
        b.add_wall_art('back', 0.0, 1.62, 1.40, 0.85, p['oak'], p['art2'])
        b.add_wall_art('left', 2.2, 1.35, 1.15, 0.88, p['oak'], p['art1'])
        b.add_box('shell', hw - 0.50, hw, 1.4, 3.2, 0.0, 0.92, p['oak'])  # dresser on right wall
        b.add_area_light((0.0, d * 0.45, rh - 0.14), 0.9, 0.9, 95.0)
        b.add_drapes('card0', p['curt_crm'], p['brass'], width_frac=0.18, y_frac=0.10)
        b.add_plant('card0', 1.28, d * 0.14, 1.42, p['pot_white'], p['foliage'], p['oak'])
        # Card 1: bed + crisp white/terracotta bedding + twin nightstands with glowing lamps
        b.add_box('card1', -0.92, 0.92, d * 0.34, d * 0.56, 0.14, 0.56, p['linen'])
        b.add_box('card1', -0.94, 0.94, d * 0.33, d * 0.46, 0.26, 0.59, p['terracotta'])
        b.add_box('card1', -0.98, 0.98, d * 0.53, d * 0.58, 0.14, 1.26, p['navy'])
        b.add_box('card1', -0.82, -0.06, d * 0.46, d * 0.54, 0.56, 0.78, p['pot_white'])
        b.add_box('card1', 0.06, 0.82, d * 0.46, d * 0.54, 0.56, 0.78, p['pot_white'])
        for nx in (-1.32, 1.32):
            b.add_box('card1', nx - 0.26, nx + 0.26, d * 0.42, d * 0.56, 0.0, 0.56, p['oak'])
            b.add_cyl('card1', nx, d * 0.49, 0.56, 0.82, 0.07, 0.04, 8, p['pot_clay'])
            b.add_cyl('card1', nx, d * 0.49, 0.80, 1.06, 0.15, 0.10, 10, p['lamp'])
            b.add_point_light((nx, d * 0.45, 0.94), 48.0, radius=0.15)
        # Card 2: tall brass floor lamp + oak wardrobe/bookcase
        b.add_floor_lamp('card2', -1.42, d * 0.74, 1.75, p['brass'], p['lamp'], energy=55.0)
        b.add_bookshelf_3d('card2', 1.10, d * 0.74, 1.15, 2.05, 0.36, p['oak'], p['books2'])

    elif room_idx == 13:  # res_sunlit_kitchen
        m_wall = make_room_mat('r13_w', '#eceae2', 0.80, pattern='plaster', scale=4.5, seed_off=s)
        m_cab = make_room_mat('r13_cab', '#f0ede6', 0.44, pattern='plaster', scale=7.0, seed_off=s)
        m_ceil = make_room_mat('r13_c', '#f4f2ec', 0.86, pattern='plaster', scale=3.5, seed_off=s)
        m_flr = make_room_mat('r13_f', '#b28c62', 0.34, pattern='wood_floor', second_hex='#906e48', scale=2.3, bump_strength=0.15, seed_off=s)
        b.build_shell_box(p['subway'], m_wall, m_wall, m_ceil, m_flr, m_trim=m_cab, crown=True)
        # Back shaker cabinetry, marble countertop, upper cabinets & stainless range hood
        b.add_box('shell', -hw, hw, d - 0.58, d, 0.0, 0.90, m_cab)
        b.add_box('shell', -hw, hw, d - 0.62, d, 0.90, 0.96, p['marble'])
        b.add_box('shell', -hw, -0.55, d - 0.38, d, 1.54, 2.48, m_cab)
        b.add_box('shell', 0.55, hw, d - 0.38, d, 1.54, 2.48, m_cab)
        b.add_box('shell', -0.45, 0.45, d - 0.46, d, 1.66, 2.55, p['chrome'])
        b.add_box('shell', -hw + 0.08, -0.58, d - 0.36, d - 0.28, 1.50, 1.54, p['troffer'])  # under-cab strip
        b.add_box('shell', 0.58, hw - 0.08, d - 0.36, d - 0.28, 1.50, 1.54, p['troffer'])
        b.add_box('shell', -hw, -hw + 0.62, 1.4, 2.5, 0.0, 2.15, p['chrome'])  # refrigerator on left wall
        b.add_wall_art('right', 2.1, 1.35, 1.20, 0.88, p['oak'], p['art1'])
        b.add_area_light((0.0, d * 0.48, rh - 0.14), 1.1, 1.1, 110.0)
        # Card 0: 3 warm brass kitchen pendants + window herb pot
        for px in (-0.88, 0.0, 0.88):
            b.add_pendant('card0', px, d * 0.18, rh - 0.84, p['brass'], p['lamp'], r=0.14, h=0.20, energy=45.0)
        b.add_plant('card0', -1.48, d * 0.12, 1.12, p['pot_white'], p['foliage'], p['oak'])
        # Card 1: marble-topped kitchen island + 3 oak/cognac bar stools
        b.add_box('card1', -1.25, 1.25, d * 0.40, d * 0.54, 0.0, 0.90, p['navy'])
        b.add_box('card1', -1.32, 1.32, d * 0.36, d * 0.56, 0.90, 0.96, p['marble'])
        for sx in (-0.82, 0.0, 0.82):
            b.add_cyl('card1', sx, d * 0.32, 0.0, 0.68, 0.15, 0.03, 7, p['oak'])
            b.add_cyl('card1', sx, d * 0.32, 0.66, 0.72, 0.18, 0.18, 10, p['cognac'])
        # Card 2: open oak spice/ceramic shelf + tall plant
        b.add_bookshelf_3d('card2', 1.35, d * 0.74, 0.85, 2.05, 0.32, p['oak'], p['books2'], n_shelves=4)
        b.add_plant('card2', -1.45, d * 0.72, 1.55, p['pot_clay'], p['foliage'], p['oak'])

    elif room_idx == 14:  # res_boho_loft
        m_wall = make_room_mat('r14_w', '#eadfce', 0.82, pattern='plaster', scale=4.5, seed_off=s)
        m_acc = make_room_mat('r14_wa', '#bc6842', 0.82, pattern='plaster', scale=4.2, seed_off=s)
        m_ceil = make_room_mat('r14_c', '#efe9de', 0.86, pattern='plaster', scale=3.5, seed_off=s)
        m_flr = make_room_mat('r14_f', '#9c724a', 0.36, pattern='wood_floor', second_hex='#7a5432', scale=2.3, bump_strength=0.16, seed_off=s)
        b.build_shell_box(m_acc, m_wall, p['brick'], m_ceil, m_flr, m_trim=p['oak'], crown=False)
        b.add_box('shell', -1.45, 1.45, 0.70, 3.60, 0.0, 0.015, p['rug_pers'])
        b.add_wall_art('back', 0.0, 1.32, 1.48, 1.02, p['oak'], p['art2'])
        b.add_wall_art('left', 2.2, 1.32, 1.35, 0.96, p['oak'], p['art1'])
        b.add_area_light((0.0, d * 0.45, rh - 0.14), 0.9, 0.9, 95.0)
        b.add_drapes('card0', p['curt_crm'], p['oak'], width_frac=0.16, y_frac=0.10)
        b.add_pendant('card0', 0.0, d * 0.16, rh - 0.80, p['brass'], p['lamp'], r=0.22, h=0.24, energy=60.0)
        b.add_plant('card0', -1.35, d * 0.14, 1.65, p['pot_clay'], p['foliage'], p['oak'])
        b.add_plant('card0', 1.35, d * 0.16, 1.35, p['pot_white'], p['foliage'], p['oak'])
        b.add_sofa('card1', -0.10, d * 0.44, 2.08, p['cognac'], p['oak'], p['linen'], p['terracotta'])
        b.add_cyl('card1', -0.05, d * 0.30, 0.0, 0.40, 0.38, 0.40, 10, p['oak'])
        b.add_bookshelf_3d('card2', -1.15, d * 0.74, 1.15, 2.05, 0.34, p['oak'], p['books2'])
        b.add_floor_lamp('card2', 1.32, d * 0.72, 1.82, p['brass'], p['lamp'], energy=68.0)

    elif room_idx == 15:  # res_minimalist_flat
        m_wall = make_room_mat('r15_w', '#eceae4', 0.82, pattern='plaster', scale=4.0, seed_off=s)
        m_ceil = make_room_mat('r15_c', '#f4f2ee', 0.86, pattern='plaster', scale=3.2, seed_off=s)
        m_flr = make_room_mat('r15_f', '#bfa27e', 0.34, pattern='wood_floor', second_hex='#9e8260', scale=2.2, bump_strength=0.14, seed_off=s)
        b.build_shell_box(m_wall, m_wall, m_wall, m_ceil, m_flr, m_trim=m_ceil, crown=False)
        b.add_box('shell', -1.50, 1.50, 0.75, 3.60, 0.0, 0.015, p['rug_mod'])
        b.add_wall_art('back', 0.0, 1.25, 1.75, 1.12, p['oak'], p['art2'])
        b.add_wall_art('right', 2.2, 1.30, 1.30, 0.96, p['steel'], p['art1'])
        b.add_box('shell', -hw, -hw + 0.42, 1.2, 3.4, 0.0, 0.72, p['travertine'])
        b.add_area_light((0.0, d * 0.46, rh - 0.14), 1.0, 1.0, 98.0)
        b.add_drapes('card0', p['curt_crm'], p['steel'], width_frac=0.14, y_frac=0.10)
        b.add_plant('card0', 1.42, d * 0.15, 1.72, p['pot_white'], p['foliage'], p['walnut'])
        b.add_sofa('card1', 0.0, d * 0.44, 2.25, p['linen'], p['walnut'], p['charcoal'], p['terracotta'])
        b.add_box('card1', -0.58, 0.58, d * 0.28, d * 0.36, 0.0, 0.36, p['travertine'])
        b.add_box('card2', -1.35, 0.95, d * 0.74 - 0.22, d * 0.74 + 0.22, 0.0, 0.68, p['ash'])
        b.add_floor_lamp('card2', 1.42, d * 0.72, 1.88, p['brass'], p['lamp'], energy=68.0)

    # ========================================================================= 16..18 GRAND TOWER LOBBIES
    elif room_idx == 16:  # lobby_marble_reception
        m_ceil = make_room_mat('r16_c', '#ece8df', 0.80, pattern='plaster', scale=3.2, seed_off=s)
        m_flr = make_room_mat('r16_f', '#ddd5c6', 0.16, pattern='marble', second_hex='#9a9286', scale=2.0, bump_strength=0.05, seed_off=s)
        b.build_shell_box(p['travertine'], p['marble'], p['marble'], m_ceil, m_flr, m_trim=p['brass'], crown=True)
        # Grand recessed illuminated ceiling cove + brass baffles
        b.add_box('shell', -1.85, 1.85, 0.75, d - 0.75, rh - 0.12, rh, p['troffer'])
        b.add_box('shell', -1.55, 1.55, 1.05, d - 1.05, rh - 0.14, rh - 0.02, m_ceil)
        b.add_area_light((0.0, d * 0.34, rh - 0.18), 2.8, 1.6, 155.0)
        b.add_area_light((0.0, d * 0.68, rh - 0.18), 2.8, 1.6, 155.0)
        # Back feature wall vertical brass strips + sculptural artwork
        for bx in (-1.65, 1.65):
            b.add_box('shell', bx - 0.06, bx + 0.06, d - 0.08, d, 0.25, rh - 0.25, p['lamp'])
        b.add_wall_art('back', 0.0, 1.42, 1.95, 1.35, p['brass'], p['art2'])
        # Elevator bronze doors on left wall, brass sconces on right wall
        for ey in (1.7, 3.6):
            b.add_box('shell', -hw, -hw + 0.06, ey - 0.55, ey + 0.55, 0.0, 2.45, p['brass'])
            b.add_box('shell', -hw + 0.04, -hw + 0.08, ey - 0.48, ey + 0.48, 0.0, 2.38, p['granite'])
        b.add_wall_sconce('right', 1.6, 2.15, p['brass'], p['lamp'])
        b.add_wall_sconce('right', 3.8, 2.15, p['brass'], p['lamp'])
        # Card 0: architectural chandelier globes + brass planters
        for px in (-1.10, 0.0, 1.10):
            b.add_pendant('card0', px, d * 0.16, rh - 1.05, p['brass'], p['lamp'], r=0.22, h=0.26, energy=55.0)
        b.add_plant('card0', -1.75, d * 0.14, 2.25, p['brass'], p['foliage'], p['walnut'])
        b.add_plant('card0', 1.75, d * 0.14, 2.25, p['brass'], p['foliage'], p['walnut'])
        # Card 1: grand sculptural travertine reception desk + floral centerpiece
        b.add_box('card1', -1.55, 1.55, d * 0.40, d * 0.50, 0.0, 1.08, p['travertine'])
        b.add_box('card1', -1.58, 1.58, d * 0.39, d * 0.41, 0.12, 0.20, p['lamp'])
        b.add_box('card1', -1.60, 1.60, d * 0.39, d * 0.52, 1.08, 1.16, p['walnut'])
        b.add_cyl('card1', 0.85, d * 0.45, 1.16, 1.58, 0.14, 0.10, 10, p['pot_white'])
        for fk in range(8):
            ang = fk * (TAU / 8.0) + 0.2
            b.add_leaf_frond('card1', (0.85, d * 0.45, 1.54), (math.cos(ang), math.sin(ang) * 0.6, 0.75 + 0.25 * (fk % 2)), 0.34, 0.13, 0.02, p['foliage'] if fk % 2 == 0 else p['pot_white'])
        # Card 2: leather lounge seating + marble low table
        b.add_sofa('card2', -0.95, d * 0.74, 1.65, p['cognac'], p['walnut'], p['linen'], p['linen'])
        b.add_sofa('card2', 0.95, d * 0.74, 1.65, p['espresso'], p['walnut'], p['linen'], p['linen'])

    elif room_idx == 17:  # lobby_wood_brass
        m_ceil = make_room_mat('r17_c', '#3c261a', 0.48, pattern='wood', second_hex='#24140c', scale=2.4, seed_off=s)
        m_flr = make_room_mat('r17_f', '#34363a', 0.18, pattern='marble', second_hex='#585c62', scale=2.2, bump_strength=0.05, seed_off=s)
        b.build_shell_box(p['walnut'], p['travertine'], p['walnut'], m_ceil, m_flr, m_trim=p['brass'], crown=True)
        # Fluted vertical walnut slats & glowing brass coves on back wall
        for x in np.linspace(-2.0, 2.0, 11):
            b.add_box('shell', x - 0.07, x + 0.07, d - 0.12, d, 0.0, rh, p['walnut'])
        for x in (-1.35, 0.0, 1.35):
            b.add_box('shell', x - 0.04, x + 0.04, d - 0.10, d - 0.02, 0.2, rh - 0.2, p['lamp'])
        # Linear ceiling brass light baffles
        for ty in (1.2, 2.8, 4.4):
            b.add_box('shell', -1.8, 1.8, ty - 0.10, ty + 0.10, rh - 0.12, rh, p['lamp'])
            b.add_area_light((0.0, ty, rh - 0.18), 3.4, 0.3, 115.0)
        b.add_wall_art('left', 2.8, 1.45, 2.10, 1.35, p['brass'], p['art1'])
        b.add_wall_sconce('right', 1.6, 2.15, p['brass'], p['lamp'])
        b.add_wall_sconce('right', 3.8, 2.15, p['brass'], p['lamp'])
        # Card 0: warm sculptural brass pendant array + tall palms
        for px in (-1.20, 0.0, 1.20):
            b.add_pendant('card0', px, d * 0.15, rh - 1.15, p['brass'], p['lamp'], r=0.20, h=0.28, energy=55.0)
        b.add_plant('card0', 1.78, d * 0.16, 2.35, p['brass'], p['foliage'], p['walnut'])
        # Card 1: concierge desk + glowing monitors + leather chairs
        b.add_box('card1', -1.45, 1.15, d * 0.42, d * 0.52, 0.0, 1.06, p['walnut'])
        b.add_box('card1', -1.50, 1.20, d * 0.40, d * 0.54, 1.06, 1.14, p['marble'])
        b.add_box('card1', -0.90, -0.30, d * 0.44, d * 0.48, 1.14, 1.48, p['screen'])
        b.add_floor_lamp('card1', 1.65, d * 0.44, 2.15, p['brass'], p['lamp'], energy=65.0)
        # Card 2: grand lounge seating + marble coffee table
        b.add_sofa('card2', 0.0, d * 0.74, 2.55, p['cognac'], p['brass'], p['linen'], p['charcoal'])

    # ========================================================================= 18..24 RETAIL / CAFES / BARS / MARKETS
    elif room_idx == 18:  # shop_artisan_cafe
        m_wall = make_room_mat('r18_w', '#ebe5d8', 0.80, pattern='plaster', scale=4.5, seed_off=s)
        m_ceil = make_room_mat('r18_c', '#36322e', 0.84, pattern='plaster', scale=4.0, seed_off=s)
        m_flr = make_room_mat('r18_f', '#9c744c', 0.34, pattern='wood_floor', second_hex='#7c5836', scale=2.3, bump_strength=0.16, seed_off=s)
        b.build_shell_box(p['subway'], p['brick'], m_wall, m_ceil, m_flr, m_trim=p['walnut'], crown=False)
        # Back chalkboard menu + warm oak shelves with coffee tins & cups
        b.add_box('shell', -1.15, 1.15, d - 0.08, d, 1.55, 2.55, p['chalk'])
        for sy in (1.15, 1.60, 2.05):
            b.add_box('shell', -hw + 0.15, -1.30, d - 0.30, d, sy, sy + 0.04, p['oak'])
            b.add_box('shell', 1.30, hw - 0.15, d - 0.30, d, sy, sy + 0.04, p['oak'])
        b.add_wall_art('left', 2.4, 1.45, 1.45, 0.98, p['oak'], p['art1'])
        b.add_bookshelf_3d('shell', hw - 0.20, 2.4, 0.34, 2.25, 1.75, p['oak'], p['books2'])
        b.add_area_light((0.0, d * 0.46, rh - 0.14), 1.6, 1.6, 115.0)
        # Card 0: 3 glowing glass globe pendants + corner fiddle-leaf fig + front bistro table
        for px in (-1.15, 0.0, 1.15):
            b.add_pendant('card0', px, d * 0.15, rh - 0.92, p['brass'], p['lamp'], r=0.16, h=0.22, energy=55.0)
        b.add_plant('card0', 1.62, d * 0.14, 1.68, p['pot_clay'], p['foliage'], p['walnut'])
        # Card 1: 2 bistro tables + chairs + pastry centerpiece
        b.add_table_and_chairs('card1', -1.05, d * 0.42, 0.95, 0.85, p['marble'], p['steel'], p['cognac'], n_chairs=1)
        b.add_table_and_chairs('card1', 0.95, d * 0.42, 0.95, 0.85, p['marble'], p['steel'], p['cognac'], n_chairs=1)
        # Card 2: marble & walnut espresso counter + chrome espresso machine + pastry case
        b.add_box('card2', -1.75, 1.75, d * 0.68, d * 0.80, 0.0, 0.96, p['walnut'])
        b.add_box('card2', -1.80, 1.80, d * 0.66, d * 0.82, 0.96, 1.03, p['marble'])
        b.add_box('card2', -1.35, -0.45, d * 0.69, d * 0.79, 1.03, 1.52, p['chrome'])
        b.add_box('card2', 0.35, 1.35, d * 0.69, d * 0.79, 1.03, 1.40, p['pastry'])

    elif room_idx == 19:  # shop_boutique
        m_wall = make_room_mat('r19_w', '#ece6dc', 0.78, pattern='plaster', scale=4.2, seed_off=s)
        m_ceil = make_room_mat('r19_c', '#f2eee6', 0.84, pattern='plaster', scale=3.5, seed_off=s)
        m_flr = make_room_mat('r19_f', '#c6a984', 0.32, pattern='wood_floor', second_hex='#a68964', scale=2.2, bump_strength=0.14, seed_off=s)
        b.build_shell_box(m_wall, m_wall, m_wall, m_ceil, m_flr, m_trim=p['brass'], crown=True)
        b.add_box('shell', -1.55, 1.55, 0.80, 3.60, 0.0, 0.015, p['rug_mod'])
        # Illuminated oak & brass boutique display niches on back wall
        for sy in (0.65, 1.25, 1.85, 2.40):
            b.add_box('shell', -1.65, 1.65, d - 0.36, d, sy, sy + 0.04, p['oak'])
            if sy < 2.3:
                b.add_box('shell', -1.55, 1.55, d - 0.14, d - 0.04, sy - 0.04, sy, p['lamp'])
        b.add_wall_art('left', 2.4, 1.32, 1.45, 1.05, p['brass'], p['art2'])
        b.add_bookshelf_3d('shell', hw - 0.22, 2.4, 0.36, 2.35, 1.85, p['oak'], p['books2'])
        b.add_troffers(p['lamp'], p['brass'], cols=2, rows=2, energy=105.0)
        # Card 0: track pendants + travertine display plinth + tall plant
        b.add_pendant('card0', -0.95, d * 0.14, rh - 0.84, p['brass'], p['lamp'], r=0.14, h=0.22, energy=50.0)
        b.add_pendant('card0', 0.95, d * 0.14, rh - 0.84, p['brass'], p['lamp'], r=0.14, h=0.22, energy=50.0)
        b.add_box('card0', -1.68, -1.16, d * 0.12, d * 0.22, 0.0, 0.98, p['travertine'])
        b.add_cyl('card0', -1.42, d * 0.17, 0.98, 1.38, 0.12, 0.07, 10, p['pot_clay'])
        # Card 1: central oak apparel display table with folded sweaters
        b.add_box('card1', -1.10, 1.10, d * 0.38, d * 0.50, 0.0, 0.82, p['oak'])
        b.add_box('card1', -0.88, -0.32, d * 0.40, d * 0.48, 0.82, 1.06, p['terracotta'])
        b.add_box('card1', -0.22, 0.32, d * 0.40, d * 0.48, 0.82, 1.08, p['navy'])
        b.add_box('card1', 0.42, 0.92, d * 0.40, d * 0.48, 0.82, 1.04, p['linen'])
        # Card 2: blackened-steel garment rack with hanging coats + plant
        b.add_box('card2', -1.65, 0.65, d * 0.72 - 0.03, d * 0.72 + 0.03, 1.75, 1.80, p['brass'])
        for sx in (-1.65, 0.65):
            b.add_box('card2', sx - 0.03, sx + 0.03, d * 0.72 - 0.03, d * 0.72 + 0.03, 0.0, 1.80, p['steel'])
        coat_ms = [p['linen'], p['terracotta'], p['navy'], p['emerald'], p['cognac'], p['burgundy']]
        for k, cm in enumerate(coat_ms):
            cx = -1.42 + k * 0.36
            b.add_box('card2', cx - 0.11, cx + 0.11, d * 0.72 - 0.20, d * 0.72 + 0.20, 0.68, 1.72, cm)
        b.add_plant('card2', 1.48, d * 0.72, 1.85, p['pot_white'], p['foliage'], p['oak'])

    elif room_idx == 20:  # shop_neighborhood_bar
        m_wall = make_room_mat('r20_w', '#2c2420', 0.80, pattern='plaster', scale=4.5, seed_off=s)
        m_ceil = make_room_mat('r20_c', '#241e1b', 0.84, pattern='plaster', scale=4.0, seed_off=s)
        m_flr = make_room_mat('r20_f', '#543824', 0.34, pattern='wood_floor', second_hex='#382416', scale=2.4, bump_strength=0.16, seed_off=s)
        b.build_shell_box(p['brick'], p['brick'], p['walnut'], m_ceil, m_flr, m_trim=p['brass'], crown=False)
        # Warmly backlit multi-tier walnut bottle backbar on back wall
        b.add_box('shell', -1.90, 1.90, d - 0.48, d, 0.0, 1.00, p['mahogany'])
        btls = [p['btl_amb'], p['btl_grn'], p['btl_red']]
        for tier in range(3):
            tz = 1.25 + tier * 0.45
            b.add_box('shell', -1.80, 1.80, d - 0.34, d, tz, tz + 0.04, p['walnut'])
            b.add_box('shell', -1.75, 1.75, d - 0.12, d - 0.02, tz + 0.04, tz + 0.14, p['lamp'])
            for k in range(11):
                bx = -1.55 + k * 0.31
                b.add_cyl('shell', bx, d - 0.20, tz + 0.04, tz + 0.34, 0.05, 0.04, 8, btls[(tier + k) % 3])
        b.add_area_light((0.0, d - 0.40, 1.95), 3.4, 1.2, 110.0, rot=(math.pi * 0.5, 0.0, 0.0))
        b.add_wall_sconce('left', 1.6, 1.95, p['brass'], p['lamp'])
        b.add_wall_sconce('left', 3.4, 1.95, p['brass'], p['lamp'])
        b.add_wall_art('right', 2.4, 1.35, 1.55, 0.98, p['brass'], p['art1'])
        # Card 0: 3 warm amber bar pendants + cozy window cocktail table
        for px in (-1.20, 0.0, 1.20):
            b.add_pendant('card0', px, d * 0.16, rh - 0.96, p['brass'], p['lamp'], r=0.17, h=0.22, energy=60.0)
        b.add_cyl('card0', 1.50, d * 0.16, 0.0, 0.78, 0.26, 0.28, 10, p['walnut'])
        # Card 1: mahogany & marble bar counter + 4 cognac leather barstools
        b.add_box('card1', -1.85, 1.85, d * 0.42, d * 0.54, 0.0, 1.06, p['mahogany'])
        b.add_box('card1', -1.90, 1.90, d * 0.40, d * 0.56, 1.06, 1.13, p['marble'])
        for sx in (-1.35, -0.45, 0.45, 1.35):
            b.add_cyl('card1', sx, d * 0.34, 0.0, 0.76, 0.16, 0.03, 7, p['steel'])
            b.add_cyl('card1', sx, d * 0.34, 0.74, 0.80, 0.19, 0.19, 10, p['cognac'])
        # Card 2: backlit glassware shelf & brass stanchion
        b.add_box('card2', -1.55, 1.55, d * 0.72, d * 0.76, 1.92, 2.02, p['brass'])
        b.add_box('card2', -1.45, 1.45, d * 0.72, d * 0.76, 1.88, 1.92, p['lamp'])
        b.add_plant('card2', -1.75, d * 0.72, 1.65, p['steel'], p['foliage'], p['walnut'])

    elif room_idx == 21:  # shop_bakery_deli
        m_wall = make_room_mat('r21_w', '#efe7d6', 0.78, pattern='plaster', scale=4.5, seed_off=s)
        m_ceil = make_room_mat('r21_c', '#f2eee6', 0.84, pattern='plaster', scale=3.5, seed_off=s)
        m_flr = make_room_mat('r21_f', '#d2cbc0', 0.24, pattern='floor_tile', second_hex='#54565a', scale=2.4, bump_strength=0.08, seed_off=s)
        b.build_shell_box(p['subway'], m_wall, p['subway'], m_ceil, m_flr, m_trim=p['oak'], crown=False)
        # Back artisan bread racks + chalkboard specials board
        b.add_box('shell', -0.95, 0.95, d - 0.08, d, 1.72, 2.65, p['chalk'])
        for sx in (-1.65, 1.65):
            b.add_bookshelf_3d('shell', sx, d - 0.24, 1.15, 2.45, 0.38, p['oak'], p['pastry'], n_shelves=5)
        b.add_box('shell', -hw, -hw + 0.56, 0.9, 3.6, 0.0, 2.25, p['cooler'])  # glowing deli cooler on left wall
        b.add_wall_art('right', 2.4, 1.42, 1.45, 0.98, p['oak'], p['art2'])
        b.add_troffers(p['troffer'], p['steel'], cols=2, rows=2, energy=115.0)
        # Card 0: hanging warm deli pendants + front produce crates
        for px in (-1.10, 0.0, 1.10):
            b.add_pendant('card0', px, d * 0.14, rh - 0.85, p['steel'], p['lamp'], r=0.17, h=0.22, energy=50.0)
        b.add_box('card0', -1.68, -0.78, d * 0.12, d * 0.22, 0.0, 0.82, p['oak'])
        b.add_box('card0', -1.62, -0.84, d * 0.13, d * 0.21, 0.82, 1.04, p['terracotta'])
        # Card 1: butcher-block & brick deli counter + glowing glass pastry display
        b.add_box('card1', -1.55, 1.55, d * 0.40, d * 0.52, 0.0, 0.94, p['brick'])
        b.add_box('card1', -1.60, 1.60, d * 0.38, d * 0.54, 0.94, 1.02, p['oak'])
        b.add_box('card1', -1.25, 0.35, d * 0.40, d * 0.52, 1.02, 1.46, p['cooler'])
        b.add_box('card1', -1.18, 0.28, d * 0.42, d * 0.50, 1.04, 1.24, p['pastry'])
        # Card 2: rear refrigerated beverage case + stocked grocery rack
        b.add_box('card2', -0.15, 1.75, d * 0.74, d * 0.84, 0.0, 2.30, p['chrome'])
        b.add_box('card2', -0.05, 1.65, d * 0.72, d * 0.78, 0.45, 2.18, p['cooler'])
        b.add_bookshelf_3d('card2', -1.25, d * 0.74, 1.45, 2.20, 0.40, p['oak'], p['books2'])

    elif room_idx == 22:  # shop_bookshop
        m_wall = make_room_mat('r22_w', '#ded4c2', 0.80, pattern='plaster', scale=4.2, seed_off=s)
        m_ceil = make_room_mat('r22_c', '#ece5d6', 0.84, pattern='plaster', scale=3.5, seed_off=s)
        m_flr = make_room_mat('r22_f', '#885c38', 0.36, pattern='wood_floor', second_hex='#664224', scale=2.4, bump_strength=0.16, seed_off=s)
        b.build_shell_box(m_wall, m_wall, m_wall, m_ceil, m_flr, m_trim=p['oak'], crown=True)
        # Floor-to-ceiling independent SF bookshop timber bookcases on back, left & right walls!
        b.add_bookshelf_3d('shell', -1.15, d - 0.22, 1.95, 2.70, 0.36, p['oak'], p['books'], n_shelves=6)
        b.add_bookshelf_3d('shell', 1.15, d - 0.22, 1.95, 2.70, 0.36, p['oak'], p['books2'], n_shelves=6)
        b.add_bookshelf_3d('shell', -hw + 0.22, 2.4, 0.38, 2.60, 2.80, p['oak'], p['books2'], n_shelves=6)
        b.add_bookshelf_3d('shell', hw - 0.22, 2.4, 0.38, 2.60, 2.80, p['oak'], p['books'], n_shelves=6)
        b.add_area_light((0.0, d * 0.45, rh - 0.14), 1.4, 1.8, 105.0)
        # Card 0: 3 warm bookshop reading pendants + potted fern
        for px in (-1.10, 0.0, 1.10):
            b.add_pendant('card0', px, d * 0.15, rh - 0.90, p['brass'], p['lamp'], r=0.17, h=0.22, energy=52.0)
        b.add_plant('card0', -1.65, d * 0.15, 1.45, p['pot_clay'], p['foliage'], p['oak'])
        # Card 1: central oak book display table piled with colorful stacks
        b.add_box('card1', -1.25, 1.25, d * 0.38, d * 0.50, 0.0, 0.80, p['oak'])
        b.add_box('card1', -1.08, -0.45, d * 0.40, d * 0.48, 0.80, 1.08, p['books'])
        b.add_box('card1', -0.25, 0.38, d * 0.40, d * 0.48, 0.80, 1.14, p['books2'])
        b.add_box('card1', 0.52, 1.08, d * 0.40, d * 0.48, 0.80, 1.05, p['books'])
        # Card 2: freestanding double-sided book island + reading floor lamp
        b.add_bookshelf_3d('card2', -0.55, d * 0.72, 1.85, 1.65, 0.42, p['oak'], p['books'], n_shelves=4)
        b.add_floor_lamp('card2', 1.48, d * 0.70, 1.90, p['brass'], p['lamp'], energy=65.0)

    elif room_idx == 23:  # shop_wine_bar
        m_wall = make_room_mat('r23_w', '#3c302a', 0.80, pattern='plaster', scale=4.2, seed_off=s)
        m_ceil = make_room_mat('r23_c', '#2a221e', 0.84, pattern='plaster', scale=3.5, seed_off=s)
        m_flr = make_room_mat('r23_f', '#383a3e', 0.24, pattern='floor_tile', second_hex='#26282c', scale=2.2, bump_strength=0.10, seed_off=s)
        b.build_shell_box(p['walnut'], m_wall, p['brick'], m_ceil, m_flr, m_trim=p['brass'], crown=False)
        # Floor-to-ceiling backlit wine bottle lattice rack on back wall
        for sx in np.linspace(-1.85, 1.85, 9):
            b.add_box('shell', sx - 0.03, sx + 0.03, d - 0.34, d, 0.15, 2.75, p['oak'])
        for sz in np.linspace(0.45, 2.55, 6):
            b.add_box('shell', -1.85, 1.85, d - 0.34, d, sz - 0.025, sz + 0.025, p['oak'])
            b.add_box('shell', -1.78, 1.78, d - 0.12, d - 0.02, sz + 0.03, sz + 0.10, p['lamp'])
            for k in range(8):
                bx = -1.62 + k * 0.46
                b.add_cyl('shell', bx, d - 0.20, sz + 0.03, sz + 0.30, 0.048, 0.038, 8, p['btl_grn'] if k % 2 == 0 else p['btl_red'])
        b.add_area_light((0.0, d - 0.45, 1.85), 3.4, 1.4, 95.0, rot=(math.pi * 0.5, 0.0, 0.0))
        b.add_wall_sconce('left', 1.5, 1.92, p['brass'], p['lamp'])
        b.add_wall_sconce('left', 3.4, 1.92, p['brass'], p['lamp'])
        b.add_wall_art('right', 2.4, 1.38, 1.48, 0.96, p['brass'], p['art2'])
        # Card 0: intimate warm globe pendants + wine barrel/bistro high-top
        for px in (-1.05, 0.0, 1.05):
            b.add_pendant('card0', px, d * 0.16, rh - 0.96, p['brass'], p['lamp'], r=0.15, h=0.20, energy=52.0)
        b.add_cyl('card0', -1.50, d * 0.16, 0.0, 0.95, 0.26, 0.24, 10, p['walnut'])
        # Card 1: marble wine tasting counter + 3 velvet/brass stools
        b.add_box('card1', -1.55, 1.55, d * 0.40, d * 0.52, 0.0, 1.04, p['walnut'])
        b.add_box('card1', -1.60, 1.60, d * 0.38, d * 0.54, 1.04, 1.11, p['marble'])
        for sx in (-1.05, 0.0, 1.05):
            b.add_cyl('card1', sx, d * 0.32, 0.0, 0.74, 0.15, 0.03, 7, p['brass'])
            b.add_cyl('card1', sx, d * 0.32, 0.72, 0.79, 0.19, 0.19, 10, p['burgundy'])
        # Card 2: cozy velvet banquette + brass floor lamp
        b.add_sofa('card2', -0.45, d * 0.74, 1.85, p['burgundy'], p['walnut'], p['linen'], p['linen'])
        b.add_floor_lamp('card2', 1.48, d * 0.72, 1.86, p['brass'], p['lamp'], energy=65.0)

    return b


def setup_room_compositor(sc, out_dir):
    """Configure Blender 5.3 Cycles view-layer passes & compositor EXR outputs."""
    vl = sc.view_layers[0]
    vl.use_pass_normal = True
    vl.use_pass_ambient_occlusion = True
    vl.use_pass_diffuse_direct = True
    vl.use_pass_diffuse_indirect = True
    for name, typ in (('albedo_aov', 'COLOR'), ('rough_aov', 'VALUE'), ('emit_aov', 'VALUE')):
        if name not in [a.name for a in vl.aovs]:
            aov = vl.aovs.add()
            aov.name = name
            aov.type = typ

    sc.view_settings.view_transform = 'Raw'
    sc.render.film_transparent = True
    sc.render.resolution_x = ATLAS_QUAD_SIZE
    sc.render.resolution_y = ATLAS_QUAD_SIZE

    w = bpy.data.worlds.new('room_world')
    sc.world = w
    w.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.0
    w.light_settings.distance = 0.85

    tree = bpy.data.node_groups.new('RoomComp', 'CompositorNodeTree')
    sc.compositing_node_group = tree
    rl = tree.nodes.new('CompositorNodeRLayers')
    fo = tree.nodes.new('CompositorNodeOutputFile')
    fo.format.media_type = 'IMAGE'
    fo.format.file_format = 'OPEN_EXR'
    fo.format.color_depth = '32'
    fo.format.color_mode = 'RGBA'
    fo.directory = out_dir
    fo.file_name = ''
    fo.file_output_items.clear()

    pass_defs = [
        ('alpha', 'Alpha', 'FLOAT'),
        ('normal', 'Normal', 'VECTOR'),
        ('ao', 'Ambient Occlusion', 'RGBA'),
        ('albedo', 'albedo_aov', 'RGBA'),
        ('rough', 'rough_aov', 'FLOAT'),
        ('emit', 'emit_aov', 'FLOAT'),
        ('dd', 'Diffuse Direct', 'RGBA'),
        ('di', 'Diffuse Indirect', 'RGBA'),
    ]
    for pname, oname, stype in pass_defs:
        fo.file_output_items.new(stype, pname)
        tree.links.new(rl.outputs[oname], fo.inputs[pname])
    return fo


def load_exr_top_down(path, size=ATLAS_QUAD_SIZE):
    im = bpy.data.images.load(path)
    buf = np.empty(size * size * 4, dtype=np.float32)
    im.pixels.foreach_get(buf)
    bpy.data.images.remove(im)
    # Flip vertically so row 0 is PNG top (v = 0)
    return buf.reshape(size, size, 4)[::-1].copy()


def gaussian_blur_2d(a, sigma=1.15):
    """Fast separable 2D Gaussian blur for smooth Cycles indirect bounce & AO passes."""
    r = max(1, int(math.ceil(sigma * 2.5)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    tmp = np.pad(a.astype(np.float32), ((0, 0), (r, r)), mode='edge')
    out_x = np.zeros_like(a, dtype=np.float32)
    for i, w in enumerate(k):
        out_x += tmp[:, i:i + a.shape[1]] * w
    tmp = np.pad(out_x, ((r, r), (0, 0)), mode='edge')
    out = np.zeros_like(a, dtype=np.float32)
    for i, w in enumerate(k):
        out += tmp[i:i + a.shape[0], :] * w
    return out


def set_camera_visibility(builder, visible_groups, cards_cast_shadows=False):
    """Toggle Cycles camera visibility per face/card group.
    During shell captures, cards_cast_shadows=False keeps furniture from stamping hard ghost shadows
    onto the floor/walls that would mismatch when parallax shifts the depth cards at runtime."""
    vis = set(visible_groups)
    card_groups = {'card0', 'card1', 'card2'}
    for gname, objs in builder.groups.items():
        show = gname in vis
        is_c = gname in card_groups
        cast = True if (not is_c) else (show or cards_cast_shadows)
        for o in objs:
            o.visible_camera = show
            o.visible_shadow = cast
            o.visible_diffuse = cast
            o.visible_glossy = cast


def capture_ortho_face(sc, cam_obj, fo_dir, loc, cam_right, cam_up, cam_back, span_w, span_h,
                       t_u, b_up, n_face, flip_h=False, is_card=False):
    """Render one orthographic face/card and return (rgba_c_u8, rgba_n_u8) of shape (256, 256, 4)."""
    cd = cam_obj.data
    cd.type = 'ORTHO'
    cd.sensor_fit = 'HORIZONTAL'
    cd.ortho_scale = span_w
    cd.clip_start = 0.001
    cd.clip_end = 12.0
    # Blender takes no pixel aspect under 1: a face deeper than wide (floor, ceiling) needs tall pixels, not narrow ones
    sc.render.pixel_aspect_x = max(span_w / span_h, 1.0)
    sc.render.pixel_aspect_y = max(span_h / span_w, 1.0)

    rot = Matrix((Vector(cam_right), Vector(cam_up), Vector(cam_back))).transposed()
    cam_obj.matrix_world = Matrix.Translation(Vector(loc)) @ rot.to_4x4()
    sc.camera = cam_obj

    bpy.ops.render.render(write_still=False)

    alpha = np.clip(load_exr_top_down(os.path.join(fo_dir, 'alpha.exr'))[..., 0], 0.0, 1.0)
    albedo = load_exr_top_down(os.path.join(fo_dir, 'albedo.exr'))[..., :3]
    ao = np.clip(load_exr_top_down(os.path.join(fo_dir, 'ao.exr'))[..., 0], 0.0, 1.0)
    nrm = load_exr_top_down(os.path.join(fo_dir, 'normal.exr'))[..., :3]
    rough = load_exr_top_down(os.path.join(fo_dir, 'rough.exr'))[..., 0]
    emit = load_exr_top_down(os.path.join(fo_dir, 'emit.exr'))[..., 0]
    dd = load_exr_top_down(os.path.join(fo_dir, 'dd.exr'))[..., :3]
    di = load_exr_top_down(os.path.join(fo_dir, 'di.exr'))[..., :3]

    # Un-premultiply Cycles AOVs on transparent card edges so straight RGB has zero dark halo
    if is_card:
        safe_a = np.maximum(alpha, 0.04)
        valid = alpha > 0.12
        albedo = np.where(alpha[..., None] > 0.04, albedo / safe_a[..., None], 0.0)
        ao = np.where(alpha > 0.04, np.clip(ao / safe_a, 0.0, 1.0), 1.0)
        nrm = np.where(alpha[..., None] > 0.04, nrm / safe_a[..., None], np.array(n_face, dtype=np.float32))
        rough = np.where(alpha > 0.04, np.clip(rough / safe_a, 0.06, 0.98), 0.72)
        emit = np.where(alpha > 0.04, np.clip(emit / safe_a, 0.0, 1.0), 0.0)
    else:
        valid = np.ones_like(alpha, dtype=bool)
        rough = np.clip(rough, 0.06, 0.98)
        emit = np.clip(emit, 0.0, 1.0)
        ao = gaussian_blur_2d(ao, sigma=1.1)

    # Bake tasteful contact AO into unlit albedo (keeps crevices grounded without crushing sunlit surfaces)
    ao_term = 0.44 + 0.56 * np.clip(ao, 0.0, 1.0)
    # Emissive fixtures keep full clean brightness
    ao_term = np.where(emit > 0.25, 0.85 + 0.15 * ao_term, ao_term)
    col_lin = np.clip(albedo * ao_term[..., None], 0.0, 1.0)

    # Normalize world normal & project onto exact room-local face tangent basis (T_u, B_up, N_face)
    nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm_u = np.where(nlen > 1e-4, nrm / np.maximum(nlen, 1e-4), np.array(n_face, dtype=np.float32))
    tu = np.array(t_u, dtype=np.float32)
    bu = np.array(b_up, dtype=np.float32)
    nf = np.array(n_face, dtype=np.float32)
    tx = np.clip(np.sum(nrm_u * tu, axis=-1), -0.98, 0.98)
    ty = np.clip(np.sum(nrm_u * bu, axis=-1), -0.98, 0.98)
    tz = np.sum(nrm_u * nf, axis=-1)
    neg = tz < 0.0
    if neg.any():
        l2 = np.hypot(tx, ty)
        scale_xy = np.where(l2 > 0.96, 0.96 / np.maximum(l2, 1e-6), 1.0)
        tx = np.where(neg, tx * scale_xy, tx)
        ty = np.where(neg, ty * scale_xy, ty)

    # Neutral-white Cycles indirect + direct lamp bounce luminance for shell night_lm (smooth & noise-free)
    irr = np.maximum(dd + di, 0.0)
    lum = 0.2126 * irr[..., 0] + 0.7152 * irr[..., 1] + 0.0722 * irr[..., 2]
    if not is_card:
        lum = gaussian_blur_2d(lum, sigma=1.35)
    night_lm = np.clip(0.08 + 0.92 * (lum / (lum + 0.85)), 0.0, 1.0)

    if flip_h:
        col_lin = col_lin[:, ::-1]
        alpha = alpha[:, ::-1]
        emit = emit[:, ::-1]
        tx = tx[:, ::-1]
        ty = ty[:, ::-1]
        rough = rough[:, ::-1]
        night_lm = night_lm[:, ::-1]
        valid = valid[:, ::-1]

    # Dilate card RGB, tangent normals & roughness across empty pixels for zero-halo BC7 & mipmaps
    if is_card:
        col_lin = dilate_rgb(col_lin, valid, passes=18)
        nrd_rgb = np.stack([tx * 0.5 + 0.5, ty * 0.5 + 0.5, rough], axis=-1)
        nrd_rgb = dilate_rgb(nrd_rgb, valid, passes=18)
        c_alpha = np.clip(alpha, 0.0, 1.0)
        n_alpha = np.clip(emit * np.where(alpha > 0.05, 1.0, 0.0), 0.0, 1.0)
    else:
        nrd_rgb = np.stack([tx * 0.5 + 0.5, ty * 0.5 + 0.5, rough], axis=-1)
        c_alpha = np.clip(emit, 0.0, 1.0)
        n_alpha = night_lm

    col_srgb = srgb_encode(col_lin)
    rgba_c = np.concatenate([col_srgb, c_alpha[..., None]], axis=-1)
    rgba_n = np.concatenate([np.clip(nrd_rgb, 0.0, 1.0), n_alpha[..., None]], axis=-1)
    return np.rint(np.clip(rgba_c, 0.0, 1.0) * 255.0).astype(np.uint8), np.rint(np.clip(rgba_n, 0.0, 1.0) * 255.0).astype(np.uint8)


def pack_quadrants(q00, q10, q01, q11):
    """Pack 4 (256, 256, 4) uint8 quadrants into one (512, 512, 4) top-down PNG array."""
    Q = ATLAS_QUAD_SIZE
    out = np.empty((Q * 2, Q * 2, 4), dtype=np.uint8)
    out[0:Q, 0:Q] = q00
    out[0:Q, Q:2 * Q] = q10
    out[Q:2 * Q, 0:Q] = q01
    out[Q:2 * Q, Q:2 * Q] = q11
    return out


def bake_room(room_idx, use_gpu=True, samples=24):
    t0 = time.time()
    sc = reset_scene(use_gpu=use_gpu, samples=samples)
    b = build_room_scene(room_idx)
    hw, d, rh = b.rw * 0.5, b.depth, b.rh

    cd = bpy.data.cameras.new('ortho_cam')
    cam_obj = bpy.data.objects.new('ortho_cam', cd)
    sc.collection.objects.link(cam_obj)

    with tempfile.TemporaryDirectory() as td:
        setup_room_compositor(sc, td)

        # ---- 5 Shell Walls (show ONLY the target wall face to camera; all 5 shell walls stay in GI/AO!) ----
        # Q00 Back wall (Y = d, inward normal -Y)
        set_camera_visibility(b, ['back'], cards_cast_shadows=False)
        c_back, n_back = capture_ortho_face(
            sc, cam_obj, td,
            loc=(0.0, 0.02, rh * 0.5),
            cam_right=(1, 0, 0), cam_up=(0, 0, 1), cam_back=(0, -1, 0),
            span_w=b.rw, span_h=rh,
            t_u=(1, 0, 0), b_up=(0, 0, 1), n_face=(0, -1, 0),
            flip_h=False, is_card=False,
        )
        # Q10 Left wall (X = -hw, inward normal +X)
        set_camera_visibility(b, ['left'], cards_cast_shadows=False)
        c_left, n_left = capture_ortho_face(
            sc, cam_obj, td,
            loc=(hw - 0.02, d * 0.5, rh * 0.5),
            cam_right=(0, 1, 0), cam_up=(0, 0, 1), cam_back=(1, 0, 0),
            span_w=d, span_h=rh,
            t_u=(0, 1, 0), b_up=(0, 0, 1), n_face=(1, 0, 0),
            flip_h=False, is_card=False,
        )
        # Q01 Right wall (X = +hw, inward normal -X; flipped horizontally so u = z_r: 0..1)
        set_camera_visibility(b, ['right'], cards_cast_shadows=False)
        c_right, n_right = capture_ortho_face(
            sc, cam_obj, td,
            loc=(-hw + 0.02, d * 0.5, rh * 0.5),
            cam_right=(0, -1, 0), cam_up=(0, 0, 1), cam_back=(-1, 0, 0),
            span_w=d, span_h=rh,
            t_u=(0, 1, 0), b_up=(0, 0, 1), n_face=(-1, 0, 0),
            flip_h=True, is_card=False,
        )
        # Q11 Ceiling (Z = rh, inward normal -Z)
        set_camera_visibility(b, ['ceil'], cards_cast_shadows=False)
        c_ceil, n_ceil = capture_ortho_face(
            sc, cam_obj, td,
            loc=(0.0, d * 0.5, 0.02),
            cam_right=(1, 0, 0), cam_up=(0, -1, 0), cam_back=(0, 0, -1),
            span_w=b.rw, span_h=d,
            t_u=(1, 0, 0), b_up=(0, -1, 0), n_face=(0, 0, -1),
            flip_h=False, is_card=False,
        )
        # c1/n1 Q00 Floor (Z = 0, inward normal +Z; flipped horizontally so u = x_r: 0..1)
        set_camera_visibility(b, ['floor'], cards_cast_shadows=False)
        c_floor, n_floor = capture_ortho_face(
            sc, cam_obj, td,
            loc=(0.0, d * 0.5, rh - 0.02),
            cam_right=(-1, 0, 0), cam_up=(0, -1, 0), cam_back=(0, 0, 1),
            span_w=b.rw, span_h=d,
            t_u=(1, 0, 0), b_up=(0, -1, 0), n_face=(0, 0, 1),
            flip_h=True, is_card=False,
        )

        # ---- 3 Transparent Mid-Room Depth Cards ----
        cards_c, cards_n = [], []
        for cname in ('card0', 'card1', 'card2'):
            set_camera_visibility(b, [cname], cards_cast_shadows=False)
            cc, nn = capture_ortho_face(
                sc, cam_obj, td,
                loc=(0.0, 0.0, rh * 0.5),
                cam_right=(1, 0, 0), cam_up=(0, 0, 1), cam_back=(0, -1, 0),
                span_w=b.rw, span_h=rh,
                t_u=(1, 0, 0), b_up=(0, 0, 1), n_face=(0, -1, 0),
                flip_h=False, is_card=True,
            )
            cards_c.append(cc)
            cards_n.append(nn)

    c0 = pack_quadrants(c_back, c_left, c_right, c_ceil)
    c1 = pack_quadrants(c_floor, cards_c[0], cards_c[1], cards_c[2])
    n0 = pack_quadrants(n_back, n_left, n_right, n_ceil)
    n1 = pack_quadrants(n_floor, cards_n[0], cards_n[1], cards_n[2])

    os.makedirs(ATLAS_DIR, exist_ok=True)
    files = {}
    for slot, arr, cs in (('c0', c0, 'srgb'), ('c1', c1, 'srgb'), ('n0', n0, 'linear'), ('n1', n1, 'linear')):
        fname = f'room_{room_idx:02d}_{slot}.png'
        fpath = os.path.join(ATLAS_DIR, fname)
        write_png_rgba(fpath, arr)
        files[slot] = {
            'room': room_idx,
            'slot': slot,
            'color_space': cs,
            'path': f'public/assets/interiors/atlas/{fname}',
            'bytes': os.path.getsize(fpath),
            'sha256': sha256_file(fpath),
        }

    # Quick sanity diagnostics
    c0_cov = (cards_c[0][..., 3] > 20).mean() * 100.0
    c1_cov = (cards_c[1][..., 3] > 20).mean() * 100.0
    c2_cov = (cards_c[2][..., 3] > 20).mean() * 100.0
    lm_mean = n_back[..., 3].mean() / 255.0
    lr_diff = np.abs(c_left[..., :3].astype(np.float32) - c_right[..., :3].astype(np.float32)).mean()
    tname = ROOM_THEMES[room_idx][1]
    print(
        f'[room {room_idx:02d}] {tname:24s} | cards cov ({c0_cov:4.1f}%, {c1_cov:4.1f}%, {c2_cov:4.1f}%) | '
        f'lm={lm_mean:.2f} | L!=R delta={lr_diff:4.1f} | {time.time() - t0:.1f}s'
    )
    return [files['c0'], files['c1'], files['n0'], files['n1']]


# ============================================================================ PART C: Contact Sheets & Provenance Manifest

def render_contact_sheets(out_dir, use_gpu=True):
    """Render (1) 4x2 studio grid of all 8 exported Tier A GLBs and (2) 4-room Tier B inspection sheet."""
    os.makedirs(out_dir, exist_ok=True)

    # 1. Studio 3/4 renders of all 8 exported GLBs (imported directly from public/assets/interiors/kits/*.glb)
    tile_w, tile_h = 384, 384
    grid = np.zeros((tile_h * 2, tile_w * 4, 4), dtype=np.uint8)
    grid[..., 3] = 255
    for idx, (arch, name, _) in enumerate(KIT_SPECS):
        glb_path = os.path.join(KITS_DIR, f'{name}.glb')
        if not os.path.exists(glb_path):
            continue
        sc = reset_scene(use_gpu=use_gpu, samples=32)
        for vt in ('AgX', 'Filmic', 'Standard'):
            try:
                sc.view_settings.view_transform = vt
                break
            except TypeError:
                continue
        w = bpy.data.worlds.new('studio_w')
        sc.world = w
        w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.28, 0.31, 0.36, 1.0)
        w.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.75

        # Neutral studio room floor + back wall backdrop
        m_bg = make_room_mat('studio_bg', '#c4beb4', 0.85)
        m_fl = make_room_mat('studio_fl', '#8d7a64', 0.55)
        for nm, pts, mt in (
            ('_sf', [(-2.0, -0.5, 0.0), (2.0, -0.5, 0.0), (2.0, 2.8, 0.0), (-2.0, 2.8, 0.0)], m_fl),
            ('_sb', [(-2.0, 2.55, 0.0), (2.0, 2.55, 0.0), (2.0, 2.55, 3.0), (-2.0, 2.55, 3.0)], m_bg),
        ):
            me = bpy.data.meshes.new(nm)
            me.from_pydata(pts, [], [[0, 1, 2, 3]])
            me.materials.append(mt)
            o = bpy.data.objects.new(nm, me)
            sc.collection.objects.link(o)

        # Warm key sun + cool fill light from window (+Z_gltf -> -Y_blender)
        sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'AREA'))
        sun.data.shape = 'RECTANGLE'
        sun.data.size = 2.6
        sun.data.size_y = 2.2
        sun.data.energy = 260.0
        sun.data.color = (1.0, 0.94, 0.84)
        sun.location = (-0.9, -1.5, 2.3)
        sun.rotation_euler = (Vector((0.0, 1.3, 0.7)) - sun.location).to_track_quat('-Z', 'Y').to_euler()
        sc.collection.objects.link(sun)

        bpy.ops.import_scene.gltf(filepath=glb_path)

        cd = bpy.data.cameras.new('cam')
        cd.lens = 30.0
        cam = bpy.data.objects.new('cam', cd)
        cam.location = Vector((-0.65, -2.15, 1.48))
        cam.rotation_euler = (Vector((0.0, 1.35, 0.95)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
        sc.collection.objects.link(cam)
        sc.camera = cam
        sc.render.resolution_x = tile_w
        sc.render.resolution_y = tile_h
        sc.render.film_transparent = False
        sc.render.image_settings.file_format = 'PNG'
        sc.render.image_settings.color_mode = 'RGBA'

        with tempfile.TemporaryDirectory() as td:
            p_out = os.path.join(td, f'{name}.png')
            sc.render.filepath = p_out
            bpy.ops.render.render(write_still=True)
            im = bpy.data.images.load(p_out)
            buf = np.empty(tile_w * tile_h * 4, dtype=np.float32)
            im.pixels.foreach_get(buf)
            bpy.data.images.remove(im)
            tile = np.rint(np.clip(buf.reshape(tile_h, tile_w, 4)[::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
        r_i, c_i = idx // 4, idx % 4
        grid[r_i * tile_h:(r_i + 1) * tile_h, c_i * tile_w:(c_i + 1) * tile_w] = tile

    kits_sheet = os.path.join(out_dir, 'tier_a_kits_contact_sheet.png')
    write_png_rgba(kits_sheet, grid)
    print(f'[contact-sheet] wrote {kits_sheet}')

    # 2. 4-Room Tier B Inspection Sheet: Rooms 0 (office), 8 (Victorian), 16 (lobby), 18 (cafe)
    # Columns: 3D Perspective Preview | c0 (Back/L/R/Ceil) | c1 (Floor/Card0/1/2) | n0 (Normals/Rough/NightLM) | n1 (Floor/Card Normals)
    sample_rooms = [0, 8, 16, 18]
    cw = 384
    sheet = np.zeros((cw * len(sample_rooms), cw * 5, 4), dtype=np.uint8)
    sheet[..., 3] = 255

    def read_png_resized(path, target):
        im = bpy.data.images.load(path)
        w0, h0 = im.size[0], im.size[1]
        buf = np.empty(w0 * h0 * 4, dtype=np.float32)
        im.pixels.foreach_get(buf)
        bpy.data.images.remove(im)
        arr = buf.reshape(h0, w0, 4)[::-1]
        # Nearest/bilinear resize to target x target
        ys = np.linspace(0, h0 - 1, target).astype(np.int32)
        xs = np.linspace(0, w0 - 1, target).astype(np.int32)
        sub = arr[ys[:, None], xs[None, :]]
        return np.rint(np.clip(sub, 0.0, 1.0) * 255.0).astype(np.uint8)

    for row_i, r_idx in enumerate(sample_rooms):
        # Render 3D perspective Cycles preview of the full room looking through the window
        sc = reset_scene(use_gpu=use_gpu, samples=32)
        for vt in ('AgX', 'Filmic', 'Standard'):
            try:
                sc.view_settings.view_transform = vt
                break
            except TypeError:
                continue
        w = bpy.data.worlds.new('prev_w')
        sc.world = w
        w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.75, 0.85, 0.98, 1.0)
        w.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.85
        b = build_room_scene(r_idx)
        # Sun slant streaming in through the window opening (Y = 0)
        sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
        sun.data.energy = 3.2
        sun.data.color = (1.0, 0.94, 0.84)
        sun.rotation_euler = (math.radians(60), math.radians(15), math.radians(-28))
        sc.collection.objects.link(sun)

        cd = bpy.data.cameras.new('cam')
        cd.lens = 24.0
        cam = bpy.data.objects.new('cam', cd)
        cam.location = Vector((-0.35, -0.10, b.rh * 0.48))
        cam.rotation_euler = (Vector((0.0, b.depth * 0.72, b.rh * 0.42)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
        sc.collection.objects.link(cam)
        sc.camera = cam
        sc.render.resolution_x = cw
        sc.render.resolution_y = cw
        sc.render.film_transparent = False
        sc.render.image_settings.file_format = 'PNG'
        sc.render.image_settings.color_mode = 'RGBA'

        with tempfile.TemporaryDirectory() as td:
            p_out = os.path.join(td, f'prev_{r_idx:02d}.png')
            sc.render.filepath = p_out
            bpy.ops.render.render(write_still=True)
            prev_u8 = read_png_resized(p_out, cw)

        y0, y1 = row_i * cw, (row_i + 1) * cw
        sheet[y0:y1, 0:cw] = prev_u8

        for col_i, slot in enumerate(('c0', 'c1', 'n0', 'n1'), start=1):
            fpath = os.path.join(ATLAS_DIR, f'room_{r_idx:02d}_{slot}.png')
            if os.path.exists(fpath):
                tile = read_png_resized(fpath, cw)
                # For inspection visibility: composite transparent c1 cards over dark slate checkerboard;
                # show n0/n1 RGB directly at full alpha (with night_lm visible cleanly)
                if slot == 'c1':
                    # Top-left floor opaque, other 3 quadrants composite alpha over dark slate
                    Q2 = cw // 2
                    bg = np.array([28, 32, 38], dtype=np.float32)
                    a = tile[..., 3:4].astype(np.float32) / 255.0
                    comp = tile[..., :3].astype(np.float32) * a + bg * (1.0 - a)
                    comp[:Q2, :Q2] = tile[:Q2, :Q2, :3]  # floor quadrant has emit in A
                    tile[..., :3] = np.rint(np.clip(comp, 0, 255)).astype(np.uint8)
                tile[..., 3] = 255
                sheet[y0:y1, col_i * cw:(col_i + 1) * cw] = tile

    rooms_sheet = os.path.join(out_dir, 'tier_b_rooms_contact_sheet.png')
    write_png_rgba(rooms_sheet, sheet)
    print(f'[contact-sheet] wrote {rooms_sheet}')


def write_provenance_manifest(kits_meta, atlas_files):
    # If building only one half, merge with existing files on disk if present
    if kits_meta is None:
        kits_meta = []
        for arch, name, tier_b_rooms in KIT_SPECS:
            p = os.path.join(KITS_DIR, f'{name}.glb')
            info = read_glb_info(p)
            kits_meta.append({
                'archetype': arch,
                'name': name,
                'path': f'public/assets/interiors/kits/{name}.glb',
                'bytes': info['bytes'],
                'sha256': info['sha256'],
                'triangles': info['triangles'],
                'bounds': {'min': info['min'], 'max': info['max']},
                'atlas_px': KIT_ATLAS_PX,
                'tier_b_rooms': tier_b_rooms,
            })
    if atlas_files is None:
        atlas_files = []
        for r in range(ATLAS_ROOMS):
            for slot, cs in (('c0', 'srgb'), ('c1', 'srgb'), ('n0', 'linear'), ('n1', 'linear')):
                fname = f'room_{r:02d}_{slot}.png'
                fpath = os.path.join(ATLAS_DIR, fname)
                atlas_files.append({
                    'room': r,
                    'slot': slot,
                    'color_space': cs,
                    'path': f'public/assets/interiors/atlas/{fname}',
                    'bytes': os.path.getsize(fpath),
                    'sha256': sha256_file(fpath),
                })

    assert len(kits_meta) == 8, f'expected 8 kits, got {len(kits_meta)}'
    assert len(atlas_files) == 96, f'expected 96 atlas files, got {len(atlas_files)}'

    manifest = {
        'version': 1,
        'generator': 'scripts/assets/build-hybrid-rooms-v1.py',
        'scriptSha256': sha256_file(SCRIPT),
        'blender': bpy.app.version_string,
        'license': 'CC0-1.0 (procedurally authored for Earth Online)',
        'coordinateConvention': {
            'kits': {
                'up': '+Y',
                'right': '+X (viewer right looking into room from street)',
                'intoRoom': '-Z (z = 0 is interior window glass plane; furniture spans z in [-2.4, -0.2])',
                'nominalBoundsM': {'min': [-1.4, 0.0, -2.4], 'max': [1.4, 2.7, -0.2]},
                'worldTransform': 'world = room_origin + right * (vx * s) + up * (vy * s) + into * (-vz * s)',
            },
            'atlas': {
                'imageOrigin': 'top-left (v=0 top, v=1 bottom, u=0 left, u=1 right)',
                'quadrants': {
                    'c0_n0': {'Q00': 'back', 'Q10': 'left', 'Q01': 'right', 'Q11': 'ceiling'},
                    'c1_n1': {'Q00': 'floor', 'Q10': 'card0', 'Q01': 'card1', 'Q11': 'card2'},
                },
                'tangentNormalEncoding': 'R = dot(N, T_u)*0.5+0.5, G = dot(N, B_up)*0.5+0.5; tz = sqrt(max(1-tx*tx-ty*ty,0)) along inward N_face',
            },
        },
        'atlas': {
            'rooms': ATLAS_ROOMS,
            'layer_size': ATLAS_LAYER_SIZE,
            'quadrant_size': ATLAS_QUAD_SIZE,
            'quadrant_layout': {
                'c0': ['back', 'left', 'right', 'ceiling'],
                'c1': ['floor', 'card0', 'card1', 'card2'],
                'n0': ['back', 'left', 'right', 'ceiling'],
                'n1': ['floor', 'card0', 'card1', 'card2'],
            },
            'card_depths': CARD_DEPTHS,
            'room_themes': [
                {'room': r, 'name': name, 'category': cat, 'kit_archetype': kit}
                for (r, name, cat, kit) in ROOM_THEMES
            ],
        },
        'kits': kits_meta,
        'atlas_files': atlas_files,
    }
    os.makedirs(OUT_ROOT, exist_ok=True)
    with open(PROV_PATH, 'w') as fh:
        json.dump(manifest, fh, indent=2)
        fh.write('\n')
    print(f'[manifest] wrote {PROV_PATH} ({len(kits_meta)} kits, {len(atlas_files)} atlas files)')


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    use_gpu = '--cpu' not in argv
    kits_only = '--kits-only' in argv
    rooms_only = '--rooms-only' in argv
    no_manifest = '--no-manifest' in argv
    samples = 24
    bake_px = 1024
    room_subset = None
    contact_dir = None

    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--samples' and i + 1 < len(argv):
            samples = int(argv[i + 1])
            i += 2
        elif a == '--bake-px' and i + 1 < len(argv):
            bake_px = int(argv[i + 1])
            i += 2
        elif a == '--rooms' and i + 1 < len(argv):
            room_subset = [int(x.strip()) for x in argv[i + 1].split(',') if x.strip()]
            no_manifest = True
            i += 2
        elif a == '--contact-sheet' and i + 1 < len(argv):
            contact_dir = argv[i + 1]
            i += 2
        else:
            i += 1

    t_all = time.time()
    kits_meta = None
    atlas_files = None

    if not rooms_only:
        print(f'=== Building 8 Tier A Furniture Cluster GLBs (bake_px={bake_px} -> {KIT_ATLAS_PX}) ===')
        kits_meta = build_all_kits(bake_px=bake_px)

    if not kits_only:
        rooms = room_subset if room_subset is not None else list(range(ATLAS_ROOMS))
        dev_label = 'Metal GPU' if use_gpu else 'CPU'
        print(f'=== Baking {len(rooms)} Tier B Multi-Layer Cycles Rooms ({dev_label}, {samples} spp) ===')
        atlas_files = []
        for r in rooms:
            atlas_files.extend(bake_room(r, use_gpu=use_gpu, samples=samples))
        if room_subset is not None:
            atlas_files = None

    if not no_manifest:
        write_provenance_manifest(kits_meta, atlas_files)

    if contact_dir:
        print(f'=== Rendering visual inspection contact sheets -> {contact_dir} ===')
        render_contact_sheets(contact_dir, use_gpu=use_gpu)

    print(f'=== Done in {time.time() - t_all:.1f}s ===')


if __name__ == '__main__':
    main()

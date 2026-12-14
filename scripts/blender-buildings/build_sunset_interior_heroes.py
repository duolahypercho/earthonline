"""Build the San Francisco Outer Sunset House Interior F_UV0_MAPS Hero GLBs (Blender 5.x / Cycles).

Usage (headless):
  /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \\
      --python scripts/blender-buildings/build_sunset_interior_heroes.py -- [name ...] [--renders DIR]

Generates 12 deterministic, sculpted, smooth-shaded, Cycles-AO-baked hero GLBs for
the enterable Outer Sunset stucco-row house (`--enterable-houses` + `--house-interior-detail`):
  * sunset_fireplace_hero.glb     - 1940s SF Sunset plaster fireplace, tiled surround, hearth, logs & wavy brass mirror
  * boucle_sofa_hero.glb          - Sculpted 3-seat cream bouclé sofa with creased cushions, knit throw & accent pillows
  * boucle_accent_chair_hero.glb  - Curved barrel bouclé accent armchair with oak swivel base & lumbar pillow
  * woven_rug_hero.glb            - Hand-knotted patterned oatmeal/cream wool area rug with woven relief & fringe
  * walnut_coffee_table_hero.glb  - Rounded-edge solid walnut coffee table with lower shelf, tray, art books & candle
  * fluted_credenza_hero.glb      - Mid-century fluted-oak credenza with brass pulls, stoneware vases & linen table lamp
  * olive_tree_hero.glb           - Tall 2.15 m (7 ft) sculptural indoor olive tree in matte charcoal pot on oak stand
  * bay_curtains_hero.glb         - Full-height pleated flax linen drapery panels on slim brushed-brass rod with rings
  * walnut_dining_table_hero.glb  - True 0.75 m tall beveled walnut dining table with ceramic fruit bowl centerpiece
  * sculpted_dining_chair_hero.glb - True 0.82 m tall steam-bent walnut & bouclé upholstered dining chair
  * garage_opener_hero.glb        - Ceiling-mounted garage door opener motor, slotted hangers & galvanized T-rail
  * garage_utility_rack_hero.glb  - 4-tier steel/plywood garage storage rack with bins, boxes & red metal toolbox

Material pipeline:
  * Loads verified 4K CC0-1.0 PBR texture sets from `<repo>/external/cc0` (or `EO_CC0_ROOT`,
    falling back to git common-dir `external/cc0` in worktrees; never hard-codes an absolute path).
  * Cycles float32 bakes of paint ID, 3D object position, smooth normal, Ambient Occlusion,
    Bevel curvature edge mask, and exact UV coverage mask.
  * Triplanar-samples the 4K CC0 albedo, roughness/AO, and micro-relief per paint slot, combining
    real scanned 4K micro-detail with Cycles AO crevices, subtle edge highlight, woven rug motif,
    zellige fireplace tiles, and tangent-space normal maps into a 1024x1024 baseline-JPEG UV0 PBR
    atlas (albedo + tangent-space normal + ORM [R=AO, G=roughness, B=metalness]).
  * Audits every exported GLB and writes SHA-256 digests + 4K CC0 provenance to
    `public/assets/houses/sunset-interior/sunset-interior.provenance.json`.
"""

import bpy
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import zlib

import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SCRIPT = os.path.abspath(__file__)
OUT_DIR = os.path.join(ROOT, 'public', 'assets', 'houses', 'sunset-interior')
PROVENANCE_PATH = os.path.join(OUT_DIR, 'sunset-interior.provenance.json')

ATLAS_PX = 1024
JPEG_QUALITY = 90
BAKE_MARGIN = 8
SHARP_ANGLE = math.radians(46.0)
TAU = math.tau
PI = math.pi


# ============================================================================ 4K CC0 PBR source loader

CC0_SETS = {
    'fabric030': {
        'id': 'Fabric030',
        'source': 'ambientcg',
        'licence': 'CC0-1.0',
        'resolution': '4k',
        'albedo': 'ambientcg/Fabric030/x/Fabric030_4K-JPG_Color.jpg',
        'normal': 'ambientcg/Fabric030/x/Fabric030_4K-JPG_NormalGL.jpg',
        'roughness': 'ambientcg/Fabric030/x/Fabric030_4K-JPG_Roughness.jpg',
        'ao': 'ambientcg/Fabric030/x/Fabric030_4K-JPG_AmbientOcclusion.jpg',
    },
    'planks010': {
        'id': 'Planks010',
        'source': 'ambientcg',
        'licence': 'CC0-1.0',
        'resolution': '4k',
        'albedo': 'ambientcg/Planks010/x/Planks010_4K-JPG_Color.jpg',
        'normal': 'ambientcg/Planks010/x/Planks010_4K-JPG_NormalGL.jpg',
        'roughness': 'ambientcg/Planks010/x/Planks010_4K-JPG_Roughness.jpg',
        'ao': 'ambientcg/Planks010/x/Planks010_4K-JPG_AmbientOcclusion.jpg',
    },
    'plaster02': {
        'id': 'plastered_wall_02',
        'source': 'polyhaven',
        'licence': 'CC0-1.0',
        'resolution': '4k',
        'albedo': 'polyhaven/plastered_wall_02/plastered_wall_02_diff_4k.jpg',
        'normal': 'polyhaven/plastered_wall_02/plastered_wall_02_nor_gl_4k.jpg',
        'arm': 'polyhaven/plastered_wall_02/plastered_wall_02_arm_4k.jpg',
    },
    'marble012': {
        'id': 'Marble012',
        'source': 'ambientcg',
        'licence': 'CC0-1.0',
        'resolution': '4k',
        'albedo': 'ambientcg/Marble012/x/Marble012_4K-JPG_Color.jpg',
        'normal': 'ambientcg/Marble012/x/Marble012_4K-JPG_NormalGL.jpg',
        'roughness': 'ambientcg/Marble012/x/Marble012_4K-JPG_Roughness.jpg',
        'ao': None,
    },
    'tiles': {
        'id': 'rectangular_facade_tiles',
        'source': 'polyhaven',
        'licence': 'CC0-1.0',
        'resolution': '4k',
        'albedo': 'polyhaven/rectangular_facade_tiles/rectangular_facade_tiles_diff_4k.jpg',
        'normal': 'polyhaven/rectangular_facade_tiles/rectangular_facade_tiles_nor_gl_4k.jpg',
        'arm': 'polyhaven/rectangular_facade_tiles/rectangular_facade_tiles_arm_4k.jpg',
    },
    'metal009': {
        'id': 'Metal009',
        'source': 'ambientcg',
        'licence': 'CC0-1.0',
        'resolution': '4k',
        'albedo': 'ambientcg/Metal009/x/Metal009_4K-JPG_Color.jpg',
        'normal': 'ambientcg/Metal009/x/Metal009_4K-JPG_NormalGL.jpg',
        'roughness': 'ambientcg/Metal009/x/Metal009_4K-JPG_Roughness.jpg',
        'ao': None,
    },
    'concrete042a': {
        'id': 'Concrete042A',
        'source': 'ambientcg',
        'licence': 'CC0-1.0',
        'resolution': '4k',
        'albedo': 'ambientcg/Concrete042A/x/Concrete042A_4K-JPG_Color.jpg',
        'normal': 'ambientcg/Concrete042A/x/Concrete042A_4K-JPG_NormalGL.jpg',
        'roughness': 'ambientcg/Concrete042A/x/Concrete042A_4K-JPG_Roughness.jpg',
        'ao': 'ambientcg/Concrete042A/x/Concrete042A_4K-JPG_AmbientOcclusion.jpg',
    },
    'leafy_grass': {
        'id': 'leafy_grass',
        'source': 'polyhaven',
        'licence': 'CC0-1.0',
        'resolution': '4k',
        'albedo': 'polyhaven/leafy_grass/leafy_grass_diff_4k.jpg',
        'normal': 'polyhaven/leafy_grass/leafy_grass_nor_gl_4k.jpg',
        'arm': 'polyhaven/leafy_grass/leafy_grass_arm_4k.jpg',
    },
}


def discover_cc0_root():
    env = os.environ.get('EO_CC0_ROOT')
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    direct = os.path.join(ROOT, 'external', 'cc0')
    if os.path.isdir(direct):
        return direct
    try:
        common = subprocess.check_output(
            ['git', 'rev-parse', '--git-common-dir'],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if common:
            common_abs = os.path.abspath(os.path.join(ROOT, common))
            parent_cc0 = os.path.join(os.path.dirname(common_abs), 'external', 'cc0')
            if os.path.isdir(parent_cc0):
                return parent_cc0
    except Exception:
        pass
    raise RuntimeError('4K CC0 texture root not found; set EO_CC0_ROOT or run `python3 scripts/setup-assets.py`')


_CC0_CACHE = {}


def _load_image_np(path, downsample=4):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Missing 4K CC0 texture: {path}')
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size[0], img.size[1]
    assert w >= 4096 and h >= 4096, f'{path}: expected >= 4K texture, got {w}x{h}'
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)
    arr = buf.reshape(h, w, 4)[:, :, :3]
    if downsample > 1 and (h % downsample == 0) and (w % downsample == 0):
        nh, nw = h // downsample, w // downsample
        arr = arr.reshape(nh, downsample, nw, downsample, 3).mean(axis=(1, 3))
    return arr.astype(np.float32)


def get_cc0_set(cc0_root, key):
    if key in _CC0_CACHE:
        return _CC0_CACHE[key]
    spec = CC0_SETS[key]
    alb = _load_image_np(os.path.join(cc0_root, spec['albedo']), downsample=4)
    alb_lin = np.where(alb <= 0.04045, alb / 12.92, np.power((alb + 0.055) / 1.055, 2.4))
    mean_c = np.maximum(alb_lin.mean(axis=(0, 1), keepdims=True), 0.05)
    alb_rel = np.clip(alb_lin / mean_c, 0.42, 1.75).astype(np.float32)

    nrm = _load_image_np(os.path.join(cc0_root, spec['normal']), downsample=4)
    nx = nrm[:, :, 0] * 2.0 - 1.0
    ny = nrm[:, :, 1] * 2.0 - 1.0
    lum = alb[:, :, 0] * 0.299 + alb[:, :, 1] * 0.587 + alb[:, :, 2] * 0.114
    lum_rel = lum - float(lum.mean())
    bump = np.clip(0.5 + 0.36 * (nx - ny) + 0.64 * lum_rel, 0.0, 1.0).astype(np.float32)

    if 'arm' in spec:
        arm = _load_image_np(os.path.join(cc0_root, spec['arm']), downsample=4)
        ao_map = arm[:, :, 0]
        rough_map = arm[:, :, 1]
    else:
        rough_map = _load_image_np(os.path.join(cc0_root, spec['roughness']), downsample=4)[:, :, 0]
        if spec.get('ao'):
            ao_map = _load_image_np(os.path.join(cc0_root, spec['ao']), downsample=4)[:, :, 0]
        else:
            ao_map = np.ones_like(rough_map)
    rough_delta = (rough_map - float(rough_map.mean())).astype(np.float32)

    out = {
        'alb_rel': alb_rel,
        'bump': bump,
        'rough_delta': rough_delta,
        'ao': ao_map.astype(np.float32),
        'meta': {
            'id': spec['id'],
            'source': spec['source'],
            'licence': spec['licence'],
            'resolution': spec['resolution'],
            'albedoRel': spec['albedo'],
            'normalRel': spec['normal'],
        },
    }
    _CC0_CACHE[key] = out
    return out


def sample_triplanar(cc0, P, N, tile_m, linear_axis=None):
    alb_tex = cc0['alb_rel']
    bump_tex = cc0['bump']
    rdel_tex = cc0['rough_delta']
    ao_tex = cc0['ao']
    h, w = bump_tex.shape

    def fetch(u, v):
        ix = np.mod(np.floor(u * w).astype(np.int64), w)
        iy = np.mod(np.floor(v * h).astype(np.int64), h)
        return alb_tex[iy, ix], bump_tex[iy, ix], rdel_tex[iy, ix], ao_tex[iy, ix]

    inv = 1.0 / max(tile_m, 1e-4)
    if linear_axis == 'x':
        u = P[:, 0] * inv * 0.55
        v = (P[:, 1] * 1.15 + P[:, 2] * 1.15) * inv
        return fetch(u, v)
    if linear_axis == 'y':
        u = P[:, 1] * inv * 0.55
        v = (P[:, 0] * 1.15 + P[:, 2] * 1.15) * inv
        return fetch(u, v)

    w_abs = np.abs(N) ** 4
    w_sum = np.maximum(w_abs.sum(axis=1, keepdims=True), 1e-6)
    wt = w_abs / w_sum

    a_x, b_x, r_x, o_x = fetch(P[:, 2] * inv, P[:, 1] * inv)
    a_y, b_y, r_y, o_y = fetch(P[:, 0] * inv, P[:, 2] * inv)
    a_z, b_z, r_z, o_z = fetch(P[:, 0] * inv, P[:, 1] * inv)

    alb = a_x * wt[:, 0:1] + a_y * wt[:, 1:2] + a_z * wt[:, 2:3]
    bump = b_x * wt[:, 0] + b_y * wt[:, 1] + b_z * wt[:, 2]
    rdel = r_x * wt[:, 0] + r_y * wt[:, 1] + r_z * wt[:, 2]
    ao_s = o_x * wt[:, 0] + o_y * wt[:, 1] + o_z * wt[:, 2]
    return alb, bump, rdel, ao_s


# ============================================================================ Interior calibrated PBR paints

P = dict
PAINTS = {
    # Woods (calibrated natural albedos, satin oiled roughness 0.28..0.40)
    'walnut_wood': P(
        c='#5f3f2a', r=0.34, m=0.0, cc0='planks010', tile=0.72, cc0_str=0.46,
        linear_axis='x', bump=0.45, wear=0.18, wear_col='#845c3e',
    ),
    'warm_oak': P(
        c='#a87c4f', r=0.36, m=0.0, cc0='planks010', tile=0.70, cc0_str=0.42,
        linear_axis='x', bump=0.42, wear=0.16, wear_col='#c89e70',
    ),
    'fluted_oak': P(
        c='#a2764a', r=0.38, m=0.0, cc0='planks010', tile=0.65, cc0_str=0.36,
        linear_axis='y', bump=0.48, flute_x=0.85, wear=0.14, wear_col='#c4996b',
    ),
    'plywood_shelf': P(
        c='#c4a274', r=0.58, m=0.0, cc0='planks010', tile=0.80, cc0_str=0.35,
        linear_axis='x', bump=0.38,
    ),
    'firewood_bark': P(
        c='#4a3626', r=0.86, m=0.0, cc0='planks010', tile=0.35, cc0_str=0.52,
        linear_axis='x', bump=0.78,
    ),
    'firewood_split': P(
        c='#b38a5e', r=0.76, m=0.0, cc0='planks010', tile=0.40, cc0_str=0.45,
        linear_axis='x', bump=0.55,
    ),
    'olive_bark': P(
        c='#6a5a48', r=0.82, m=0.0, cc0='planks010', tile=0.38, cc0_str=0.42,
        linear_axis='y', bump=0.68,
    ),

    # Fabrics, upholstery, drapery, knit throw & woven rug
    'boucle_cream': P(
        c='#ded4c3', r=0.92, m=0.0, cc0='fabric030', tile=0.28, cc0_str=0.34,
        bump=0.72, fabric_soft=0.55,
    ),
    'linen_flax': P(
        c='#e4dccb', r=0.88, m=0.0, cc0='fabric030', tile=0.32, cc0_str=0.24,
        bump=0.52, fabric_soft=0.35,
    ),
    'throw_terracotta': P(
        c='#9d5338', r=0.91, m=0.0, cc0='fabric030', tile=0.22, cc0_str=0.38,
        bump=0.76, fabric_soft=0.45,
    ),
    'pillow_sage': P(
        c='#6f7e69', r=0.90, m=0.0, cc0='fabric030', tile=0.24, cc0_str=0.34,
        bump=0.62, fabric_soft=0.40,
    ),
    'pillow_ochre': P(
        c='#b68348', r=0.89, m=0.0, cc0='fabric030', tile=0.24, cc0_str=0.34,
        bump=0.62, fabric_soft=0.40,
    ),
    'pillow_cream': P(
        c='#d8cdb9', r=0.91, m=0.0, cc0='fabric030', tile=0.22, cc0_str=0.36,
        bump=0.68, fabric_soft=0.42,
    ),
    'rug_woven': P(
        c='#cfc2ac', r=0.94, m=0.0, cc0='fabric030', tile=0.26, cc0_str=0.38,
        bump=0.80, rug_motif=1.0,
    ),
    'lamp_linen_shade': P(
        c='#f3e5cc', r=0.84, m=0.0, cc0='fabric030', tile=0.25, cc0_str=0.18,
        bump=0.32, warm_shade=0.45,
    ),

    # Architectural plaster, stone, tile & ceramic
    'sunset_plaster': P(
        c='#ebe1ce', r=0.84, m=0.0, cc0='plaster02', tile=0.90, cc0_str=0.26,
        bump=0.34,
    ),
    'fireplace_trim': P(
        c='#efe7d8', r=0.36, m=0.0, cc0='plaster02', tile=0.85, cc0_str=0.14,
        bump=0.18, wear=0.10, wear_col='#f5efe4',
    ),
    'hearth_marble': P(
        c='#d8cfc0', r=0.26, m=0.0, cc0='marble012', tile=0.90, cc0_str=0.42,
        bump=0.16,
    ),
    'zellige_tile': P(
        c='#d2c1a9', r=0.24, m=0.0, cc0='tiles', tile=0.52, cc0_str=0.36,
        bump=0.52, zellige=1.0,
    ),
    'firebox_soot': P(
        c='#201e1c', r=0.92, m=0.0, cc0='concrete042a', tile=0.50, cc0_str=0.35,
        bump=0.58,
    ),
    'ceramic_cream': P(
        c='#dfd5c3', r=0.34, m=0.0, cc0='plaster02', tile=0.45, cc0_str=0.18,
        bump=0.24,
    ),
    'ceramic_terracotta': P(
        c='#a86042', r=0.48, m=0.0, cc0='plaster02', tile=0.45, cc0_str=0.24,
        bump=0.32,
    ),
    'ceramic_charcoal': P(
        c='#363432', r=0.64, m=0.0, cc0='concrete042a', tile=0.45, cc0_str=0.30,
        bump=0.44,
    ),
    'ceramic_sage': P(
        c='#6a7b6c', r=0.30, m=0.0, cc0='plaster02', tile=0.40, cc0_str=0.18,
        bump=0.20,
    ),
    'soil_dark': P(
        c='#2e241b', r=0.94, m=0.0, cc0='concrete042a', tile=0.30, cc0_str=0.45,
        bump=0.72,
    ),

    # Foliage (dusty California silvery-sage olive leaves)
    'olive_leaf': P(
        c='#5a6f52', r=0.54, m=0.0, cc0='leafy_grass', tile=0.45, cc0_str=0.44,
        bump=0.52, olive_var=1.0,
    ),

    # Metals, mirror glass & studio props
    'brushed_brass': P(
        c='#c49b52', r=0.28, m=0.90, cc0='metal009', tile=0.36, cc0_str=0.24,
        bump=0.24, wear=0.32, wear_col='#e2c278', wear_metal=0.96,
    ),
    'mirror_glass': P(
        c='#c8d0d6', r=0.06, m=0.92, cc0='metal009', tile=0.60, cc0_str=0.06,
        bump=0.04, mirror_grad=1.0,
    ),
    'dark_iron': P(
        c='#2a2c2f', r=0.42, m=0.80, cc0='metal009', tile=0.42, cc0_str=0.28,
        bump=0.38, wear=0.30, wear_col='#646a70', wear_metal=0.90,
    ),
    'galv_steel': P(
        c='#9ba1a6', r=0.36, m=0.84, cc0='metal009', tile=0.45, cc0_str=0.36,
        bump=0.36, wear=0.28, wear_col='#cfd5da', wear_metal=0.94,
    ),
    'opener_housing': P(
        c='#5c6166', r=0.46, m=0.52, cc0='metal009', tile=0.45, cc0_str=0.24,
        bump=0.28,
    ),
    'opener_lens': P(
        c='#ede7d8', r=0.24, m=0.0, cc0='plaster02', tile=0.35, cc0_str=0.08,
        bump=0.14,
    ),
    'book_navy': P(
        c='#2e4158', r=0.72, m=0.0, cc0='fabric030', tile=0.28, cc0_str=0.24, bump=0.28,
    ),
    'book_olive': P(
        c='#55624a', r=0.72, m=0.0, cc0='fabric030', tile=0.28, cc0_str=0.24, bump=0.28,
    ),
    'book_pages': P(
        c='#e2d9c6', r=0.82, m=0.0, cc0='plaster02', tile=0.25, cc0_str=0.14, bump=0.35,
    ),
    'amber_candle': P(
        c='#9e5f28', r=0.18, m=0.0, cc0='marble012', tile=0.35, cc0_str=0.16, bump=0.12,
    ),
    'bin_charcoal': P(
        c='#3d4248', r=0.48, m=0.0, cc0='concrete042a', tile=0.50, cc0_str=0.16, bump=0.18,
    ),
    'bin_cream': P(
        c='#d8d2c6', r=0.44, m=0.0, cc0='plaster02', tile=0.50, cc0_str=0.12, bump=0.14,
    ),
    'cardboard': P(
        c='#a8865c', r=0.84, m=0.0, cc0='plaster02', tile=0.55, cc0_str=0.26, bump=0.34,
    ),
    'toolbox_red': P(
        c='#942922', r=0.34, m=0.48, cc0='metal009', tile=0.42, cc0_str=0.22,
        bump=0.22, wear=0.28, wear_col='#c8665e', wear_metal=0.78,
    ),
}


def lin(hexstr):
    h = hexstr.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return np.array([x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c])


def to_srgb8(x):
    x = np.clip(x, 0.0, 1.0)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.clip(np.round(s * 255.0), 0, 255).astype(np.uint8)


# ============================================================================ Y-up sculpting primitives

class Mesh:
    """Right-handed glTF Y-up builder converted to Blender Z-up via (x, -z, y)."""

    def __init__(self):
        self.v = []
        self.f = []
        self.p = []

    def vert(self, p):
        self.v.append((float(p[0]), float(p[1]), float(p[2])))
        return len(self.v) - 1

    def face(self, idx, paint):
        assert paint in PAINTS, f'unknown paint {paint}'
        self.f.append(tuple(idx))
        self.p.append(paint)

    def mark(self):
        return (len(self.v), len(self.f))

    def apply(self, mark, mat):
        for i in range(mark[0], len(self.v)):
            self.v[i] = tuple(mat @ Vector(self.v[i]))

    def place(self, mark, at=(0, 0, 0), axis=None, q=None, scale=None):
        m = Matrix.Identity(4)
        if scale is not None:
            m = Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
        if axis is not None:
            v = Vector(axis).normalized()
            if (v - Vector((0, -1, 0))).length < 1e-5:
                rot = Quaternion((1, 0, 0), PI)
            else:
                rot = Vector((0, 1, 0)).rotation_difference(v)
            m = rot.to_matrix().to_4x4() @ m
        if q is not None:
            m = q.to_matrix().to_4x4() @ m
        m = Matrix.Translation(Vector(at)) @ m
        self.apply(mark, m)

    def newell(self, idx):
        n = Vector((0.0, 0.0, 0.0))
        for a, b in zip(idx, idx[1:] + idx[:1]):
            pa, pb = self.v[a], self.v[b]
            n.x += (pa[1] - pb[1]) * (pa[2] + pb[2])
            n.y += (pa[2] - pb[2]) * (pa[0] + pb[0])
            n.z += (pa[0] - pb[0]) * (pa[1] + pb[1])
        return n

    def centroid(self, idx):
        c = Vector((0.0, 0.0, 0.0))
        for i in idx:
            c += Vector(self.v[i])
        return c / len(idx)

    def reverse(self, fi):
        self.f[fi] = tuple(reversed(self.f[fi]))

    def orient_cap(self, fi, outward):
        if self.newell(list(self.f[fi])).dot(Vector(outward)) < 0:
            self.reverse(fi)


def _bridge(m, rings, centres, paint, closed=True):
    f0 = len(m.f)
    for k in range(len(rings) - 1):
        a, b = rings[k], rings[k + 1]
        n = len(a)
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            q = []
            for x in (a[i], b[i], b[j], a[j]):
                if x not in q:
                    q.append(x)
            if len(q) >= 3:
                m.face(q, paint)
    score = 0.0
    for fi in range(f0, len(m.f)):
        idx = m.f[fi]
        nrm = m.newell(list(idx))
        c = m.centroid(idx)
        k = min(range(len(centres)), key=lambda kk: (Vector(centres[kk]) - c).length)
        r = c - Vector(centres[k])
        if nrm.length > 1e-12 and r.length > 1e-9:
            score += nrm.normalized().dot(r.normalized()) * nrm.length
    if score < 0:
        for fi in range(f0, len(m.f)):
            m.reverse(fi)
    return f0


def box(m, center, size, paint, q=None):
    mk = m.mark()
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    pts = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
    ]
    v = [m.vert(p) for p in pts]
    quads = [
        ((0, 3, 2, 1), (0, 0, -1)),
        ((4, 5, 6, 7), (0, 0, 1)),
        ((0, 1, 5, 4), (0, -1, 0)),
        ((2, 3, 7, 6), (0, 1, 0)),
        ((0, 4, 7, 3), (-1, 0, 0)),
        ((1, 2, 6, 5), (1, 0, 0)),
    ]
    for qv, out in quads:
        fi = len(m.f)
        m.face([v[i] for i in qv], paint)
        m.orient_cap(fi, out)
    m.place(mk, at=center, q=q)


def lathe(m, prof, sides, paint, at=(0, 0, 0), axis=None, shape=None, phase=0.0, caps=(True, True), q=None):
    mk = m.mark()
    rings, centres = [], []
    for (r, y) in prof:
        if r <= 1e-7:
            i = m.vert((0.0, y, 0.0))
            rings.append([i] * sides)
        else:
            ring = []
            for s in range(sides):
                a = phase + TAU * s / sides
                f = shape(a) if shape else 1.0
                ring.append(m.vert((r * f * math.cos(a), y, r * f * math.sin(a))))
            rings.append(ring)
        centres.append((0.0, y, 0.0))
    _bridge(m, rings, centres, paint)
    if caps[0] and prof[0][0] > 1e-7:
        fi = len(m.f)
        m.face(rings[0], paint)
        m.orient_cap(fi, (0, -1, 0))
    if caps[1] and prof[-1][0] > 1e-7:
        fi = len(m.f)
        m.face(rings[-1], paint)
        m.orient_cap(fi, (0, 1, 0))
    m.place(mk, at=at, axis=axis, q=q)


def cyl(m, a, b, r0, r1, sides, paint, caps=(True, True)):
    va, vb = Vector(a), Vector(b)
    d = vb - va
    L = d.length
    if L < 1e-6:
        return
    lathe(m, [(r0, 0.0), (r1, L)], sides, paint, at=va, axis=d, caps=caps)


def rounded_rect_pts(sx, sz, rad, segs_corner=4):
    """CCW 2D (x, z) points for a rounded rectangle centered at origin."""
    hx = max(sx * 0.5 - rad, 1e-4)
    hz = max(sz * 0.5 - rad, 1e-4)
    r = min(rad, sx * 0.49, sz * 0.49)
    pts = []
    corners = [(hx, hz, 0.0), (-hx, hz, PI * 0.5), (-hx, -hz, PI), (hx, -hz, PI * 1.5)]
    for cx, cz, a0 in corners:
        for i in range(segs_corner + 1):
            a = a0 + (PI * 0.5) * i / segs_corner
            pts.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    return pts


def rounded_slab(m, center, size, rad, paint, segs_corner=3, bevel_y=0.008, q=None):
    """Smooth chamfered rounded-corner horizontal slab (tabletops, hearth, plinths, shelves)."""
    mk = m.mark()
    sx, sy, sz = size
    by = min(bevel_y, sy * 0.32)
    hy = sy * 0.5
    layers = [
        (-hy, max(0.0, sx - 2 * by), max(0.0, sz - 2 * by), max(rad - by, 0.004)),
        (-hy + by, sx, sz, rad),
        (hy - by, sx, sz, rad),
        (hy, max(0.0, sx - 2 * by), max(0.0, sz - 2 * by), max(rad - by, 0.004)),
    ]
    rings, centres = [], []
    for y, lx, lz, lr in layers:
        pts = rounded_rect_pts(lx, lz, lr, segs_corner)
        rings.append([m.vert((px, y, pz)) for (px, pz) in pts])
        centres.append((0.0, y, 0.0))
    _bridge(m, rings, centres, paint)
    fi0 = len(m.f)
    m.face(rings[0], paint)
    m.orient_cap(fi0, (0, -1, 0))
    fi1 = len(m.f)
    m.face(rings[-1], paint)
    m.orient_cap(fi1, (0, 1, 0))
    m.place(mk, at=center, q=q)


def cushion(m, center, size, paint, crown=0.032, pinch=0.14, nx=5, ny=3, nz=4, q=None, seed=0):
    """Softly sculpted upholstered sofa/chair cushion with crowned faces & gently pinched seams."""
    mk = m.mark()
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    # Create an organic superellipsoid grid mapped onto a UV sphere topology (smooth everywhere!)
    rings_n = ny * 2 + 2
    segs = (nx + nz) * 2
    rings = []
    centres = []
    for iy in range(rings_n + 1):
        v = iy / rings_n  # 0 (bottom) to 1 (top)
        phi = (v - 0.5) * PI
        sp = math.sin(phi)
        cp = math.cos(phi)
        # Superellipsoid vertical profile (p_v = 0.58 for plump cushion walls + soft rounded corners)
        sy_v = math.copysign(abs(sp) ** 0.56, sp)
        if iy == 0 or iy == rings_n:
            vid = m.vert((0.0, sy_v * (hy + crown), 0.0))
            rings.append([vid] * segs)
            centres.append((0.0, sy_v * hy, 0.0))
            continue
        ring = []
        r_lat = max(cp ** 0.56, 1e-4)
        for ix in range(segs):
            a = TAU * ix / segs
            ca, sa = math.cos(a), math.sin(a)
            # Superellipse in XZ (exponent 0.36 gives rounded rectangular pillow/cushion plan!)
            rx = math.copysign(abs(ca) ** 0.38, ca) * r_lat
            rz = math.copysign(abs(sa) ** 0.38, sa) * r_lat
            # Subtle central crown dome + slight organic crease ripple
            r_in = max(0.0, 1.0 - (rx * rx + rz * rz))
            dome = crown * r_in * math.copysign(abs(sp), sp)
            seam = 1.0 - pinch * (1.0 - abs(sp)) * (abs(ca * sa) ** 0.7) * 0.25
            wob = 0.004 * math.sin(a * 3.0 + seed * 1.7 + v * 5.0)
            px = rx * hx * seam + wob
            pz = rz * hz * seam
            py = sy_v * hy + dome
            ring.append(m.vert((px, py, pz)))
        rings.append(ring)
        centres.append((0.0, sy_v * hy, 0.0))
    _bridge(m, rings, centres, paint)
    m.place(mk, at=center, q=q)


def throw_pillow(m, center, size, paint, q=None, seed=0):
    """Plump pinched-edge decorative throw pillow."""
    mk = m.mark()
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    rings_n = 8
    segs = 16
    rings, centres = [], []
    for iy in range(rings_n + 1):
        v = iy / rings_n
        phi = (v - 0.5) * PI
        sp, cp = math.sin(phi), math.cos(phi)
        sy_v = math.copysign(abs(sp) ** 0.65, sp)
        if iy == 0 or iy == rings_n:
            vid = m.vert((0.0, sy_v * hy, 0.0))
            rings.append([vid] * segs)
            centres.append((0.0, sy_v * hy, 0.0))
            continue
        ring = []
        for ix in range(segs):
            a = TAU * ix / segs
            ca, sa = math.cos(a), math.sin(a)
            # Flat front/back Z (plump middle, pinched edge around perimeter!)
            rx = math.copysign(abs(ca) ** 0.55, ca) * (cp ** 0.55)
            # Z thickness falls off cleanly toward X/Y perimeter to make authentic pinched pillow seam
            edge_taper = max(0.06, (cp ** 1.1) * (1.0 - 0.55 * (ca * ca)))
            rz = sa * edge_taper
            px = rx * hx
            py = sy_v * hy * (1.0 + 0.06 * abs(ca))
            pz = rz * hz + 0.005 * math.sin(a * 2.0 + seed)
            ring.append(m.vert((px, py, pz)))
        rings.append(ring)
        centres.append((0.0, sy_v * hy, 0.0))
    _bridge(m, rings, centres, paint)
    m.place(mk, at=center, q=q)


def tube_path(m, pts, radii, sides, paint, caps=(True, True)):
    """Sweep a circular cross-section smoothly along a 3D polyline `pts` with per-point `radii`."""
    rings, centres = [], []
    prev_up = Vector((0, 0, 1))
    for k, p in enumerate(pts):
        vp = Vector(p)
        if k == 0:
            t = (Vector(pts[1]) - vp).normalized()
        elif k == len(pts) - 1:
            t = (vp - Vector(pts[-2])).normalized()
        else:
            t = (Vector(pts[k + 1]) - Vector(pts[k - 1])).normalized()
        if abs(t.dot(prev_up)) > 0.96:
            prev_up = Vector((1, 0, 0))
        side = t.cross(prev_up).normalized()
        up = side.cross(t).normalized()
        prev_up = up
        r = radii[k]
        ring = []
        for s in range(sides):
            a = TAU * s / sides
            off = side * (r * math.cos(a)) + up * (r * math.sin(a))
            ring.append(m.vert(vp + off))
        rings.append(ring)
        centres.append(p)
    _bridge(m, rings, centres, paint)
    if caps[0]:
        fi = len(m.f)
        m.face(rings[0], paint)
        m.orient_cap(fi, Vector(pts[0]) - Vector(pts[1]))
    if caps[1]:
        fi = len(m.f)
        m.face(rings[-1], paint)
        m.orient_cap(fi, Vector(pts[-1]) - Vector(pts[-2]))


# ============================================================================ 12 Sculpted Sunset Interior Heroes

def build_sunset_fireplace(m):
    """1940s SF Sunset living-room plaster fireplace, zellige tile surround, honed marble hearth,
    firebox with oak logs, stepped mantel & organic wavy brushed-brass mirror + ceramic vases.
    Back wall sits at z = -0.22; front hearth projects to z = +0.34; faces +Z into the room."""
    z_back = -0.22
    # 1. Beveled honed marble hearth slab (1.66 x 0.08 x 0.56 m)
    rounded_slab(m, (0.0, 0.04, 0.06), (1.66, 0.08, 0.56), 0.025, 'hearth_marble', segs_corner=2, bevel_y=0.008)
    # 2. Stepped plaster fireplace surround pillars & header around deep recessed firebox
    # Left & right plaster cheeks (back z=-0.22 to front z=+0.10, width 0.35 each)
    box(m, (-0.58, 0.66, -0.06), (0.36, 1.16, 0.32), 'sunset_plaster')
    box(m, (0.58, 0.66, -0.06), (0.36, 1.16, 0.32), 'sunset_plaster')
    # Upper plaster breast above firebox (y=0.82 to 1.24)
    box(m, (0.0, 1.03, -0.06), (0.80, 0.42, 0.32), 'sunset_plaster')
    # Decorative vertical fluted pilaster strips framing the surround
    for sx in (-0.64, -0.46, 0.46, 0.64):
        box(m, (sx, 0.64, 0.112), (0.045, 1.12, 0.024), 'fireplace_trim')
    # 3. Glazed zellige ceramic tile inner surround (left, right, header) framing firebox — non-overlapping!
    box(m, (-0.43, 0.43, 0.068), (0.14, 0.70, 0.088), 'zellige_tile')
    box(m, (0.43, 0.43, 0.068), (0.14, 0.70, 0.088), 'zellige_tile')
    box(m, (0.0, 0.85, 0.068), (1.00, 0.14, 0.088), 'zellige_tile')
    # 4. Deep recessed dark soot firebox cavity (back, side walls, top — recessed cleanly behind tile face)
    box(m, (0.0, 0.43, -0.19), (0.74, 0.70, 0.05), 'firebox_soot')
    box(m, (-0.355, 0.43, -0.075), (0.035, 0.70, 0.19), 'firebox_soot')
    box(m, (0.355, 0.43, -0.075), (0.035, 0.70, 0.19), 'firebox_soot')
    box(m, (0.0, 0.775, -0.075), (0.74, 0.035, 0.19), 'firebox_soot')
    # 5. Cast-iron grate & stacked split California oak firewood logs inside firebox
    for gx in (-0.24, -0.12, 0.0, 0.12, 0.24):
        box(m, (gx, 0.14, -0.04), (0.018, 0.02, 0.20), 'dark_iron')
    for gz in (-0.12, 0.04):
        box(m, (0.0, 0.12, gz), (0.54, 0.022, 0.02), 'dark_iron')
    for gx in (-0.24, 0.24):
        for gz in (-0.12, 0.04):
            box(m, (gx, 0.10, gz), (0.02, 0.045, 0.02), 'dark_iron')
    # 4 rustic stacked oak logs
    cyl(m, (-0.24, 0.195, -0.06), (0.24, 0.20, -0.04), 0.042, 0.038, 9, 'firewood_bark')
    cyl(m, (-0.22, 0.19, 0.02), (0.23, 0.195, 0.03), 0.038, 0.041, 9, 'firewood_split')
    cyl(m, (-0.20, 0.265, -0.02), (0.21, 0.27, 0.00), 0.036, 0.034, 9, 'firewood_bark')
    cyl(m, (-0.14, 0.24, -0.09), (0.16, 0.30, 0.02), 0.030, 0.026, 8, 'firewood_split')
    # 6. Stepped classical plaster & wood mantel shelf (y = 1.24 .. 1.35)
    rounded_slab(m, (0.0, 1.255, -0.03), (1.56, 0.05, 0.38), 0.018, 'fireplace_trim', segs_corner=2, bevel_y=0.006)
    rounded_slab(m, (0.0, 1.315, -0.01), (1.64, 0.065, 0.42), 0.022, 'fireplace_trim', segs_corner=2, bevel_y=0.008)
    # 7. Upper chimney breast rising cleanly above mantel to y = 2.48 m
    box(m, (0.0, 1.92, -0.09), (1.46, 1.14, 0.26), 'sunset_plaster')
    # 8. Sculpted organic arch-top brushed-brass mirror mounted centered above mantel (y = 1.44..2.32)
    # Build smooth arched brass frame + recessed reflective mirror glass!
    arch_pts = []
    mw, mh_rect, m_rad = 0.40, 0.48, 0.40
    # Bottom-left -> bottom-right -> up right -> semicircular arch top -> down left
    arch_pts.append((-mw, 0.0))
    arch_pts.append((mw, 0.0))
    for i in range(13):
        a = PI * i / 12.0
        arch_pts.append((m_rad * math.cos(a), mh_rect + m_rad * math.sin(a)))
    y_m0 = 1.43
    z_m0 = 0.042
    # Extrude outer brass rim & inner glass inset
    def make_arch_ring(scale_in, z_val):
        ring = []
        for x, y in arch_pts:
            cx, cy = 0.0, mh_rect * 0.55
            dx, dy = x - cx, y - cy
            d = math.hypot(dx, dy)
            f = max(0.2, (d - scale_in) / max(d, 1e-4))
            ring.append(m.vert((cx + dx * f, y_m0 + cy + dy * f, z_val)))
        return ring
    r_out_b = make_arch_ring(0.0, z_m0)
    r_out_f = make_arch_ring(0.0, z_m0 + 0.036)
    r_in_f = make_arch_ring(0.028, z_m0 + 0.036)
    r_in_b = make_arch_ring(0.028, z_m0 + 0.016)
    c_m = (0.0, y_m0 + 0.44, z_m0 + 0.02)
    _bridge(m, [r_out_b, r_out_f, r_in_f, r_in_b], [c_m] * 4, 'brushed_brass')
    fi_g = len(m.f)
    m.face(r_in_b, 'mirror_glass')
    m.orient_cap(fi_g, (0, 0, 1))
    # 9. Sculpted mantel decor: terracotta vessel + cream ceramic bud vase + brass taper holder
    lathe(m, [
        (0.055, 0.0), (0.082, 0.05), (0.092, 0.13), (0.072, 0.21), (0.040, 0.26), (0.046, 0.29), (0.036, 0.29), (0.032, 0.24),
    ], 14, 'ceramic_terracotta', at=(-0.58, 1.348, 0.06))
    lathe(m, [
        (0.042, 0.0), (0.060, 0.04), (0.054, 0.11), (0.028, 0.16), (0.034, 0.19), (0.024, 0.19),
    ], 12, 'ceramic_cream', at=(-0.44, 1.348, 0.10))
    # Small brass candle holder + white taper on right side of mantel
    lathe(m, [
        (0.042, 0.0), (0.044, 0.012), (0.014, 0.026), (0.010, 0.13), (0.022, 0.15), (0.016, 0.155),
    ], 10, 'brushed_brass', at=(0.56, 1.348, 0.07))
    cyl(m, (0.56, 1.498, 0.07), (0.56, 1.65, 0.07), 0.011, 0.010, 8, 'ceramic_cream')
    # Round olive-ceramic decorative bowl on mantel right
    lathe(m, [
        (0.050, 0.0), (0.088, 0.035), (0.095, 0.085), (0.082, 0.095), (0.072, 0.045),
    ], 14, 'ceramic_sage', at=(0.41, 1.348, 0.09))


def build_boucle_sofa(m):
    """Deep sculpted 3-seat cream bouclé sofa (2.22 x 0.84 x 0.92 m, front faces +Z),
    complete with tapered oak legs, curved arms, 3 crowned seat & back cushions, draped
    terracotta knit throw blanket, and 3 pinched organic accent pillows."""
    # 1. Warm oak plinth rail & 4 splayed tapered solid-oak legs (clearance 0.13 m)
    rounded_slab(m, (0.0, 0.17, -0.02), (2.14, 0.08, 0.84), 0.03, 'warm_oak', segs_corner=2, bevel_y=0.006)
    for sx in (-0.96, 0.96):
        for sz in (-0.34, 0.30):
            cyl(m, (sx * 1.03, 0.0, sz * 1.05), (sx, 0.145, sz), 0.020, 0.030, 8, 'warm_oak')
    # 2. Upholstered lower deck, padded curved back frame & softly rounded side arms
    rounded_slab(m, (0.0, 0.25, -0.02), (2.18, 0.10, 0.88), 0.04, 'boucle_cream', segs_corner=3, bevel_y=0.015)
    # Soft upholstered backrest chassis
    cushion(m, (0.0, 0.53, -0.35), (2.18, 0.56, 0.20), 'boucle_cream', crown=0.022, pinch=0.10, seed=1)
    # Left & right rounded padded armrests
    cushion(m, (-1.01, 0.44, -0.01), (0.20, 0.44, 0.88), 'boucle_cream', crown=0.025, pinch=0.12, seed=2)
    cushion(m, (1.01, 0.44, -0.01), (0.20, 0.44, 0.88), 'boucle_cream', crown=0.025, pinch=0.12, seed=3)
    # 3. Three individually crowned deep seat cushions (seat height = 0.44 m!)
    for idx, cx in enumerate((-0.62, 0.0, 0.62)):
        cushion(m, (cx, 0.365, 0.06), (0.615, 0.165, 0.72), 'boucle_cream', crown=0.024, pinch=0.16, seed=10 + idx)
    # 4. Three softly reclined plush back cushions
    q_back = Quaternion((1, 0, 0), math.radians(-14.0))
    for idx, cx in enumerate((-0.61, 0.0, 0.61)):
        cushion(m, (cx, 0.62, -0.18), (0.61, 0.42, 0.20), 'boucle_cream', crown=0.030, pinch=0.18, q=q_back, seed=20 + idx)
    # 5. Draped terracotta knit throw blanket folded smoothly OVER left arm & seat edge (zero arm clipping!)
    blanket_profile = [
        (-1.148, 0.24), (-1.146, 0.50), (-1.105, 0.688), (-0.995, 0.712),
        (-0.885, 0.615), (-0.865, 0.495), (-0.74, 0.482), (-0.56, 0.478),
    ]
    z_slices = [-0.14, -0.02, 0.10, 0.22, 0.34]
    thick = 0.015
    rings_b, cen_b = [], []
    for kz, zv in enumerate(z_slices):
        outer_pts = []
        inner_pts = []
        for kp, (bx, by) in enumerate(blanket_profile):
            ripple = 0.005 * math.sin(zv * 14.0 + kp * 0.9)
            outer_pts.append((bx - thick * 0.45 + ripple, by + thick * 0.65, zv))
            inner_pts.append((bx + thick * 0.45 + ripple, by - thick * 0.35, zv))
        ring = [m.vert(pt) for pt in outer_pts + list(reversed(inner_pts))]
        rings_b.append(ring)
        cen_b.append((-0.90, 0.50, zv))
    _bridge(m, rings_b, cen_b, 'throw_terracotta')
    fi0 = len(m.f)
    m.face(rings_b[0], 'throw_terracotta')
    m.orient_cap(fi0, (0, 0, -1))
    fi1 = len(m.f)
    m.face(rings_b[-1], 'throw_terracotta')
    m.orient_cap(fi1, (0, 0, 1))
    # 6. Three angled organic throw pillows tucked into the corners
    q_p1 = Euler((math.radians(-16), math.radians(26), math.radians(-8)), 'XYZ').to_quaternion()
    throw_pillow(m, (-0.76, 0.58, -0.05), (0.42, 0.40, 0.16), 'pillow_sage', q=q_p1, seed=1)
    q_p2 = Euler((math.radians(-18), math.radians(-28), math.radians(6)), 'XYZ').to_quaternion()
    throw_pillow(m, (0.76, 0.58, -0.04), (0.42, 0.40, 0.16), 'throw_terracotta', q=q_p2, seed=2)
    q_p3 = Euler((math.radians(-12), math.radians(-14), math.radians(4)), 'XYZ').to_quaternion()
    throw_pillow(m, (0.50, 0.54, 0.02), (0.36, 0.32, 0.14), 'pillow_cream', q=q_p3, seed=3)


def build_boucle_accent_chair(m):
    """Sculpted curved barrel bouclé accent armchair (0.78 x 0.78 x 0.78 m, faces +Z)
    with warm-oak tapered legs, semicircular wraparound back/arms, round seat & ochre lumbar pillow."""
    # 1. Warm oak circular base plinth & 4 splayed legs
    lathe(m, [(0.31, 0.15), (0.33, 0.16), (0.33, 0.21), (0.31, 0.22)], 20, 'warm_oak')
    for i in range(4):
        a = PI * 0.25 + i * PI * 0.5
        cyl(m, (0.30 * math.cos(a), 0.0, 0.30 * math.sin(a)), (0.25 * math.cos(a), 0.17, 0.25 * math.sin(a)), 0.018, 0.026, 8, 'warm_oak')
    # 2. Thick rounded seat cushion (top at y = 0.43 m)
    cushion(m, (0.0, 0.32, 0.02), (0.64, 0.22, 0.64), 'boucle_cream', crown=0.026, pinch=0.14, seed=5)
    # 3. Sculpted semicircular curved barrel backrest & arms (swept C-arc from -115 deg to +115 deg around back -Z)
    n_arc = 14
    r_in, r_out = 0.27, 0.39
    rings_c, cen_c = [], []
    for k in range(n_arc + 1):
        u = k / n_arc
        # Angle from front-left (-112 deg) around back (-180/+180) to front-right (+112 deg)
        # In XZ: +Z is front, -Z is back! So angle=PI is back (-Z), +-0.38*PI is front-sides
        ang = math.radians(-20) + u * math.radians(220)  # -20 deg (+X,-Z) -> 90 deg (-Z) -> 200 deg (-X,-Z)
        ca, sa = math.cos(ang), -math.sin(ang)  # sin>0 -> -Z (back)
        # Height tapers gently down toward the front armrests (like a real barrel accent chair!)
        h_top = 0.58 + 0.20 * math.sin(u * PI) ** 0.75
        y_bot = 0.22
        # Cross-section loop at this arc slice (6 points around thick rounded wall)
        sec = [
            (r_in + 0.01, y_bot),
            (r_out - 0.01, y_bot),
            (r_out, y_bot + 0.05),
            (r_out, h_top - 0.05),
            ((r_in + r_out) * 0.5, h_top),
            (r_in, h_top - 0.05),
            (r_in, y_bot + 0.05),
        ]
        ring = [m.vert((rr * ca, yy, rr * sa)) for (rr, yy) in sec]
        rings_c.append(ring)
        cen_c.append(((r_in + r_out) * 0.5 * ca, (y_bot + h_top) * 0.5, (r_in + r_out) * 0.5 * sa))
    _bridge(m, rings_c, cen_c, 'boucle_cream')
    fi0 = len(m.f)
    m.face(rings_c[0], 'boucle_cream')
    m.orient_cap(fi0, (0, 0, 1))
    fi1 = len(m.f)
    m.face(rings_c[-1], 'boucle_cream')
    m.orient_cap(fi1, (0, 0, 1))
    # 4. Warm ochre lumbar pillow nestled inside barrel back
    q_l = Euler((math.radians(-16), math.radians(6), 0.0), 'XYZ').to_quaternion()
    throw_pillow(m, (0.0, 0.52, -0.14), (0.38, 0.26, 0.13), 'pillow_ochre', q=q_l, seed=7)


def build_woven_rug(m):
    """Hand-knotted California wool/bouclé area rug (2.80 x 0.018 x 2.10 m) with subtle soft pile
    bevel, geometric baked pattern, and stitched fringe ends."""
    rounded_slab(m, (0.0, 0.009, 0.0), (2.80, 0.018, 2.10), 0.04, 'rug_woven', segs_corner=2, bevel_y=0.005)
    # Subtle woven end binding / fringe strips on left and right short ends
    for sx in (-1.425, 1.425):
        for kz in range(-9, 10):
            z = kz * 0.105
            box(m, (sx, 0.005, z), (0.055, 0.008, 0.036), 'linen_flax')


def build_walnut_coffee_table(m):
    """Mid-century solid walnut coffee table (1.24 x 0.42 x 0.68 m) with chamfered oval/pill top,
    lower slatted shelf, tapered splayed legs, oak tray, stacked hardcover art books, ceramic cup & candle."""
    # 1. Chamfered rounded-corner solid walnut tabletop (top at y = 0.42 m!)
    rounded_slab(m, (0.0, 0.402, 0.0), (1.24, 0.036, 0.68), 0.16, 'walnut_wood', segs_corner=4, bevel_y=0.009)
    # 2. Lower recessed slatted magazine shelf (y = 0.15 m)
    rounded_slab(m, (0.0, 0.145, 0.0), (0.98, 0.022, 0.46), 0.08, 'walnut_wood', segs_corner=3, bevel_y=0.005)
    # 3. Four splayed tapered walnut legs
    for sx in (-0.48, 0.48):
        for sz in (-0.23, 0.23):
            cyl(m, (sx * 1.07, 0.0, sz * 1.12), (sx * 0.96, 0.395, sz * 0.94), 0.016, 0.026, 9, 'walnut_wood')
    # 4. Styled tabletop vignette: round travertine tray + 2 stacked art books + ribbed ceramic vessel + amber candle
    lathe(m, [
        (0.14, 0.0), (0.165, 0.006), (0.170, 0.026), (0.156, 0.028), (0.150, 0.012), (0.0, 0.012),
    ], 18, 'hearth_marble', at=(-0.28, 0.420, 0.04))
    # Amber glass candle inside tray
    lathe(m, [
        (0.036, 0.0), (0.040, 0.008), (0.040, 0.095), (0.034, 0.098), (0.030, 0.082),
    ], 12, 'amber_candle', at=(-0.33, 0.432, 0.01))
    # Ribbed cream ceramic cup/vessel inside tray
    lathe(m, [
        (0.038, 0.0), (0.056, 0.035), (0.060, 0.095), (0.042, 0.135), (0.046, 0.150), (0.034, 0.150),
    ], 14, 'ceramic_cream', at=(-0.22, 0.432, 0.07))
    # Stacked linen hardcover art books on right half (slight natural rotation!)
    q_b1 = Quaternion((0, 1, 0), math.radians(-8.0))
    box(m, (0.24, 0.436, -0.02), (0.31, 0.030, 0.23), 'book_navy', q=q_b1)
    box(m, (0.242, 0.436, -0.018), (0.296, 0.024, 0.218), 'book_pages', q=q_b1)
    q_b2 = Quaternion((0, 1, 0), math.radians(5.0))
    box(m, (0.23, 0.464, -0.01), (0.25, 0.026, 0.19), 'book_olive', q=q_b2)
    # Small brass decorative sphere on top of books
    lathe(m, [
        (0.001, 0.0), (0.026, 0.012), (0.034, 0.032), (0.026, 0.052), (0.001, 0.064),
    ], 10, 'brushed_brass', at=(0.24, 0.477, 0.0))


def build_fluted_credenza(m):
    """Mid-century fluted warm-oak credenza/sideboard (1.52 x 0.86 x 0.44 m, total height 1.44 m with
    sculptural stoneware & linen table lamp; faces +Z)."""
    # 1. Slender tapered oak legs & lower stretcher (floor clearance 0.18 m)
    for sx in (-0.66, 0.66):
        for sz in (-0.16, 0.16):
            cyl(m, (sx * 1.03, 0.0, sz * 1.08), (sx, 0.19, sz), 0.016, 0.024, 8, 'warm_oak')
    box(m, (0.0, 0.195, 0.0), (1.44, 0.035, 0.38), 'warm_oak')
    # 2. Main cabinet carcass (y = 0.21 .. 0.86 m)
    rounded_slab(m, (0.0, 0.228, 0.0), (1.52, 0.036, 0.44), 0.018, 'warm_oak', segs_corner=2, bevel_y=0.006)
    rounded_slab(m, (0.0, 0.842, 0.0), (1.54, 0.036, 0.45), 0.018, 'warm_oak', segs_corner=2, bevel_y=0.006)
    box(m, (0.0, 0.535, -0.015), (1.48, 0.58, 0.40), 'warm_oak')
    # 3. Four fluted tambour cabinet doors across front (+Z) with vertical half-round oak ribs + brass pulls!
    for d_idx, dx in enumerate((-0.55, -0.185, 0.185, 0.55)):
        box(m, (dx, 0.535, 0.200), (0.345, 0.56, 0.022), 'fluted_oak')
        # Slim vertical brass bar pull
        pull_x = dx + (0.13 if d_idx % 2 == 0 else -0.13)
        cyl(m, (pull_x, 0.45, 0.226), (pull_x, 0.63, 0.226), 0.006, 0.006, 6, 'brushed_brass')
        for py in (0.47, 0.61):
            cyl(m, (pull_x, py, 0.206), (pull_x, py, 0.226), 0.005, 0.005, 6, 'brushed_brass')
    # 4. Sculptural ceramic & woven-linen table lamp on right end (x = +0.48, y_base = 0.86)
    lx, lz = 0.48, -0.02
    lathe(m, [
        (0.068, 0.0), (0.105, 0.06), (0.118, 0.16), (0.095, 0.25), (0.042, 0.30), (0.026, 0.33),
    ], 14, 'ceramic_cream', at=(lx, 0.86, lz))
    cyl(m, (lx, 1.18, lz), (lx, 1.24, lz), 0.014, 0.014, 8, 'brushed_brass')
    # Warm woven-linen tapered drum shade (y = 1.18 .. 1.44 m)
    lathe(m, [
        (0.185, 0.0), (0.188, 0.008), (0.162, 0.255), (0.155, 0.260), (0.152, 0.252), (0.178, 0.008),
    ], 18, 'lamp_linen_shade', at=(lx, 1.18, lz), caps=(False, False))
    # 5. Styled left end: stacked books + sculptural terracotta & sage stoneware vases
    q_sb = Quaternion((0, 1, 0), math.radians(6.0))
    box(m, (-0.42, 0.875, 0.02), (0.28, 0.030, 0.21), 'book_olive', q=q_sb)
    lathe(m, [
        (0.055, 0.0), (0.088, 0.07), (0.082, 0.18), (0.042, 0.26), (0.048, 0.29), (0.036, 0.29),
    ], 14, 'ceramic_terracotta', at=(-0.10, 0.86, -0.04))
    lathe(m, [
        (0.044, 0.0), (0.064, 0.05), (0.052, 0.13), (0.032, 0.17), (0.036, 0.185),
    ], 12, 'ceramic_sage', at=(0.06, 0.86, 0.06))


def build_olive_tree(m):
    """Tall 2.15 m (7 ft) sculptural indoor California olive tree in matte charcoal stoneware planter
    on warm-oak mid-century cross stand (towers gracefully above our 1.75 m standing avatar!)."""
    # 1. Warm-oak cross planter stand
    for sx in (-0.17, 0.17):
        cyl(m, (sx, 0.0, 0.0), (sx, 0.26, 0.0), 0.015, 0.016, 8, 'warm_oak')
    for sz in (-0.17, 0.17):
        cyl(m, (0.0, 0.0, sz), (0.0, 0.26, sz), 0.015, 0.016, 8, 'warm_oak')
    box(m, (0.0, 0.12, 0.0), (0.34, 0.026, 0.028), 'warm_oak')
    box(m, (0.0, 0.12, 0.0), (0.028, 0.026, 0.34), 'warm_oak')
    # 2. Matte charcoal textured stoneware planter pot (y = 0.12 .. 0.48 m)
    lathe(m, [
        (0.145, 0.0), (0.175, 0.05), (0.195, 0.22), (0.188, 0.35), (0.176, 0.36), (0.168, 0.33),
    ], 16, 'ceramic_charcoal', at=(0.0, 0.12, 0.0))
    # Dark potting soil mound
    lathe(m, [(0.165, 0.0), (0.14, 0.025), (0.0, 0.038)], 12, 'soil_dark', at=(0.0, 0.43, 0.0))
    # 3. Gnarled organically curving olive trunk rising to y = 1.65 m + 8 natural forks
    trunk_pts = [
        (0.0, 0.44, 0.0),
        (0.02, 0.72, -0.015),
        (-0.025, 1.02, 0.02),
        (0.015, 1.32, 0.01),
        (-0.01, 1.62, -0.015),
    ]
    tube_path(m, trunk_pts, [0.034, 0.028, 0.024, 0.019, 0.013], 8, 'olive_bark')
    branches = [
        [(0.02, 0.88, -0.01), (-0.18, 1.15, 0.12), (-0.30, 1.38, 0.18)],
        [(-0.02, 1.04, 0.02), (0.20, 1.28, -0.10), (0.32, 1.48, -0.18)],
        [(0.01, 1.18, 0.01), (0.14, 1.44, 0.22), (0.24, 1.64, 0.30)],
        [(-0.01, 1.24, 0.01), (-0.22, 1.50, -0.16), (-0.34, 1.72, -0.24)],
        [(0.01, 1.40, 0.0), (0.22, 1.68, 0.04), (0.34, 1.88, 0.08)],
        [(-0.01, 1.48, -0.01), (-0.12, 1.74, 0.20), (-0.20, 1.94, 0.26)],
        [(0.0, 1.56, -0.01), (0.08, 1.84, -0.16), (0.14, 2.02, -0.20)],
        [(-0.01, 1.60, -0.01), (-0.06, 1.88, -0.02), (0.02, 2.08, 0.04)],
    ]
    for br in branches:
        tube_path(m, br, [0.014, 0.009, 0.005], 6, 'olive_bark')
    # 4. Sculpted airy botanical olive-leaf foliage clusters radiating from every branch tip!
    # Crafted as layered organic diamond-petal leaf rosettes (not lumpy solid balls!) so daylight filters through!
    def add_leaf_spray(center, radius, seed_i):
        cx, cy, cz = center
        n_leaves = 9
        for k in range(n_leaves):
            ang = TAU * k / n_leaves + seed_i * 0.618 * TAU
            elev = -0.35 + 0.95 * ((k * 7 + seed_i * 3) % 10) / 9.0
            dir_v = Vector((math.cos(ang) * math.cos(elev), math.sin(elev), math.sin(ang) * math.cos(elev))).normalized()
            side_v = dir_v.cross(Vector((0, 1, 0)))
            if side_v.length < 0.05:
                side_v = Vector((1, 0, 0))
            side_v.normalize()
            up_v = side_v.cross(dir_v).normalized()
            L = radius * (0.85 + 0.35 * ((k + seed_i) % 3) / 2.0)
            W = L * 0.34
            p0 = Vector((cx, cy, cz)) + dir_v * (radius * 0.14)
            p1 = p0 + dir_v * (L * 0.42) + side_v * W + up_v * (L * 0.06)
            p2 = p0 + dir_v * L - up_v * (L * 0.04)
            p3 = p0 + dir_v * (L * 0.42) - side_v * W + up_v * (L * 0.06)
            # Separate top & bottom vertices (+-3mm thickness) so every leaf face is 100% manifold-valid!
            t_off = up_v * 0.003
            va, vb, vc, vd = m.vert(p0 + t_off), m.vert(p1 + t_off), m.vert(p2 + t_off), m.vert(p3 + t_off)
            ba, bb, bc, bd = m.vert(p0 - t_off), m.vert(p1 - t_off), m.vert(p2 - t_off), m.vert(p3 - t_off)
            m.face((va, vb, vc, vd), 'olive_leaf')
            m.face((bd, bc, bb, ba), 'olive_leaf')

    spray_sites = [
        ((-0.30, 1.38, 0.18), 0.18), ((-0.18, 1.24, 0.14), 0.16),
        ((0.32, 1.48, -0.18), 0.18), ((0.20, 1.34, -0.10), 0.15),
        ((0.24, 1.64, 0.30), 0.18), ((0.14, 1.52, 0.22), 0.16),
        ((-0.34, 1.72, -0.24), 0.18), ((-0.20, 1.60, -0.16), 0.16),
        ((0.34, 1.88, 0.08), 0.18), ((0.20, 1.76, 0.05), 0.16),
        ((-0.20, 1.94, 0.26), 0.18), ((-0.12, 1.82, 0.18), 0.16),
        ((0.14, 2.02, -0.20), 0.17), ((0.06, 1.92, -0.12), 0.16),
        ((0.02, 2.09, 0.04), 0.19), ((-0.08, 1.98, -0.02), 0.17),
        ((0.06, 1.68, 0.02), 0.17), ((-0.14, 1.56, 0.06), 0.16),
        ((-0.24, 1.82, 0.04), 0.17), ((0.26, 1.76, -0.14), 0.17),
        ((0.02, 1.86, 0.20), 0.16), ((-0.08, 1.72, -0.22), 0.17),
        ((0.18, 1.98, 0.06), 0.16), ((-0.16, 2.02, 0.10), 0.16),
    ]
    for idx, (pos, rad) in enumerate(spray_sites):
        add_leaf_spray(pos, rad, idx + 1)


def build_bay_curtains(m):
    """Full-height pleated flax linen drapery panels flanking left & right sides of the tall
    knee-to-head bay window on a slim brushed-brass rod with rings & spherical finials.
    Rod centerline at y = 0.0, z = 0.0; curtains drop from y = -0.04 to y = -2.36 m;
    leaves central 72% wide open for crystal-clear daylight & 37th Avenue view!"""
    span_half = 1.30
    # 1. Slim brushed-brass curtain rod + wall return brackets + turned finials
    cyl(m, (-span_half - 0.06, 0.0, 0.0), (span_half + 0.06, 0.0, 0.0), 0.012, 0.012, 10, 'brushed_brass')
    for sx in (-span_half - 0.08, span_half + 0.08):
        lathe(m, [(0.001, -0.024), (0.022, -0.012), (0.025, 0.0), (0.022, 0.012), (0.001, 0.024)], 10, 'brushed_brass', at=(sx, 0.0, 0.0), axis=(1, 0, 0))
    for bx in (-span_half + 0.04, 0.0, span_half - 0.04):
        cyl(m, (bx, 0.0, -0.10), (bx, 0.0, 0.0), 0.008, 0.008, 6, 'brushed_brass')
        cyl(m, (bx, 0.0, -0.105), (bx, 0.0, -0.095), 0.024, 0.024, 8, 'brushed_brass')
    # 2. Left & right organically pleated flax linen drapery panels (smooth vertical S-fold ripples!)
    def add_drape_panel(x_outer, x_inner):
        n_x = 18
        n_y = 8
        y_top, y_bot = -0.045, -2.36
        t_cloth = 0.012
        # Place brass rings along rod header
        for rk in range(6):
            rx = x_outer + (x_inner - x_outer) * (rk + 0.5) / 6.0
            lathe(m, [(0.020, -0.004), (0.020, 0.004)], 10, 'brushed_brass', at=(rx, -0.006, 0.0), axis=(1, 0, 0), caps=(False, False))
        # Loft closed thin pleated strip from top to floor hem
        rings_d, cen_d = [], []
        for iy in range(n_y + 1):
            v = iy / n_y
            yy = y_top + (y_bot - y_top) * v
            # Gentle gravity flare & wave softening toward bottom hem
            flare = 1.0 + 0.08 * (v ** 1.4)
            x_mid = 0.5 * (x_outer + x_inner)
            front_row, back_row = [], []
            for ix in range(n_x + 1):
                u = ix / n_x
                x_raw = x_outer + (x_inner - x_outer) * u
                xx = x_mid + (x_raw - x_mid) * flare
                pleat_amp = 0.036 * (0.82 + 0.34 * v)
                zz = pleat_amp * math.sin(u * 4.5 * TAU + 0.35 * v)
                front_row.append(m.vert((xx, yy, zz + t_cloth * 0.5)))
                back_row.append(m.vert((xx, yy, zz - t_cloth * 0.5)))
            rings_d.append(front_row + list(reversed(back_row)))
            cen_d.append((x_mid, yy, 0.0))
        _bridge(m, rings_d, cen_d, 'linen_flax')
        fi0 = len(m.f)
        m.face(rings_d[0], 'linen_flax')
        m.orient_cap(fi0, (0, 1, 0))
        fi1 = len(m.f)
        m.face(rings_d[-1], 'linen_flax')
        m.orient_cap(fi1, (0, -1, 0))

    add_drape_panel(-span_half + 0.02, -span_half + 0.42)
    add_drape_panel(span_half - 0.42, span_half - 0.02)


def build_walnut_dining_table(m):
    """True 0.75 m (29.5 in) tall beveled solid walnut dining table (1.68 x 0.75 x 0.94 m)
    with splayed tapered round walnut legs, recessed apron, sculptural stoneware bowl & ceramic vase."""
    # 1. Chamfered rounded-corner solid walnut slab top (top EXACTLY at y = 0.750 m!)
    rounded_slab(m, (0.0, 0.730, 0.0), (1.68, 0.040, 0.94), 0.10, 'walnut_wood', segs_corner=3, bevel_y=0.010)
    # 2. Recessed solid walnut under-apron
    rounded_slab(m, (0.0, 0.685, 0.0), (1.38, 0.055, 0.68), 0.04, 'walnut_wood', segs_corner=2, bevel_y=0.004)
    # 3. Four splayed tapered walnut legs
    for sx in (-0.64, 0.64):
        for sz in (-0.31, 0.31):
            cyl(m, (sx * 1.07, 0.0, sz * 1.12), (sx * 0.96, 0.70, sz * 0.94), 0.020, 0.032, 10, 'walnut_wood')
    # 4. Sculptural dining centerpiece: footed cream ceramic fruit bowl + terracotta bud vase
    lathe(m, [
        (0.068, 0.0), (0.060, 0.035), (0.125, 0.070), (0.145, 0.115),
        (0.132, 0.120), (0.112, 0.075), (0.0, 0.055),
    ], 16, 'ceramic_cream', at=(-0.10, 0.750, 0.02))
    # Subtle warm organic pears/oranges nestled inside fruit bowl
    for fx, fy, fz, fr, fp in [
        (-0.14, 0.835, 0.04, 0.036, 'pillow_ochre'),
        (-0.07, 0.838, 0.01, 0.038, 'ceramic_terracotta'),
        (-0.11, 0.842, -0.03, 0.034, 'olive_leaf'),
    ]:
        lathe(m, [(0.001, -fr), (fr * 0.82, -fr * 0.5), (fr, 0.0), (fr * 0.82, fr * 0.55), (0.001, fr)], 10, fp, at=(fx, fy, fz))
    lathe(m, [
        (0.040, 0.0), (0.062, 0.06), (0.054, 0.16), (0.028, 0.22), (0.034, 0.245), (0.024, 0.245),
    ], 12, 'ceramic_sage', at=(0.14, 0.750, -0.04))


def build_sculpted_dining_chair(m):
    """True 0.82 m tall mid-century walnut & cream-bouclé dining chair (seat at 0.46 m, faces +Z)."""
    # 1. Splayed tapered front & rear walnut legs (rear legs curve smoothly up to support backrest!)
    for sx in (-0.20, 0.20):
        cyl(m, (sx * 1.08, 0.0, 0.21), (sx * 0.96, 0.425, 0.18), 0.014, 0.021, 8, 'walnut_wood')
        # Continuous rear leg curving up to backrest height
        tube_path(m, [
            (sx * 1.06, 0.0, -0.22),
            (sx * 0.98, 0.42, -0.18),
            (sx * 1.02, 0.64, -0.22),
            (sx * 1.04, 0.79, -0.25),
        ], [0.014, 0.021, 0.019, 0.016], 8, 'walnut_wood')
    # Side & front seat stretchers
    box(m, (0.0, 0.405, 0.0), (0.38, 0.032, 0.36), 'walnut_wood')
    # 2. Softly crowned cream-bouclé upholstered seat cushion (top = 0.465 m!)
    cushion(m, (0.0, 0.442, 0.01), (0.45, 0.065, 0.43), 'boucle_cream', crown=0.014, pinch=0.14, seed=9)
    # 3. Curved steam-bent walnut wraparound backrest crest rail (y = 0.72 .. 0.82 m)
    n_arc = 10
    rings_r, cen_r = [], []
    for k in range(n_arc + 1):
        u = k / n_arc
        ang = math.radians(-16) + u * math.radians(212)
        ca, sa = math.cos(ang), -math.sin(ang)
        rx_in, rx_out = 0.225, 0.255
        y_mid = 0.76 - 0.05 * ((u - 0.5) * 2.0) ** 2
        hh = 0.052 - 0.018 * ((u - 0.5) * 2.0) ** 2
        sec = [
            (rx_in, y_mid - hh), (rx_out, y_mid - hh),
            (rx_out, y_mid + hh), (rx_in, y_mid + hh),
        ]
        rings_r.append([m.vert((rr * ca, yy, rr * sa - 0.01)) for (rr, yy) in sec])
        cen_r.append(((rx_in + rx_out) * 0.5 * ca, y_mid, (rx_in + rx_out) * 0.5 * sa - 0.01))
    _bridge(m, rings_r, cen_r, 'walnut_wood')
    fi0 = len(m.f)
    m.face(rings_r[0], 'walnut_wood')
    m.orient_cap(fi0, (0, 0, 1))
    fi1 = len(m.f)
    m.face(rings_r[-1], 'walnut_wood')
    m.orient_cap(fi1, (0, 0, 1))


def build_garage_opener(m):
    """Ceiling-mounted garage door opener motor unit, angle-iron hangers & central galvanized steel
    T-rail (`max_y = 0.0`, ceiling mount at origin, rail runs along +Z toward open front door)."""
    # 1. Slotted galvanized steel ceiling hanger brackets (mounting at y = 0.0 down to motor at y = -0.24)
    for sx in (-0.17, 0.17):
        box(m, (sx, -0.12, -0.10), (0.022, 0.24, 0.022), 'galv_steel')
    box(m, (0.0, -0.23, -0.10), (0.38, 0.022, 0.024), 'galv_steel')
    # 2. Motor powerhead housing + frosted LED work-light diffuser lens at front/rear
    rounded_slab(m, (0.0, -0.24, -0.08), (0.33, 0.16, 0.36), 0.024, 'opener_housing', segs_corner=2, bevel_y=0.008)
    box(m, (0.0, -0.24, 0.12), (0.28, 0.13, 0.055), 'opener_lens')
    box(m, (0.0, -0.24, -0.28), (0.28, 0.13, 0.045), 'opener_lens')
    # 3. Central galvanized steel T-rail extending forward (+Z = +0.12 .. +2.60 m) + trolley + J-arm
    box(m, (0.0, -0.175, 1.36), (0.046, 0.024, 2.52), 'galv_steel')
    box(m, (0.0, -0.155, 1.36), (0.016, 0.048, 2.52), 'galv_steel')
    # Front header bracket
    box(m, (0.0, -0.13, 2.61), (0.14, 0.14, 0.028), 'galv_steel')
    # Trolley carriage & curved J-arm near open door position
    box(m, (0.0, -0.19, 0.56), (0.075, 0.055, 0.16), 'dark_iron')
    cyl(m, (0.0, -0.21, 0.56), (0.0, -0.34, 0.74), 0.010, 0.010, 6, 'dark_iron')


def build_garage_utility_rack(m):
    """Clean 4-tier steel & plywood garage storage rack (1.46 x 1.78 x 0.46 m, faces +Z) stocked
    with matte lidded storage totes, cardboard moving boxes, and a red steel mechanics toolbox."""
    # 1. Four vertical dark-iron steel corner uprights
    for sx in (-0.71, 0.71):
        for sz in (-0.21, 0.21):
            box(m, (sx, 0.89, sz), (0.036, 1.78, 0.036), 'dark_iron')
    # 2. Four steel-framed plywood shelves (y = 0.16, 0.68, 1.20, 1.70 m)
    for sy in (0.16, 0.68, 1.20, 1.70):
        box(m, (0.0, sy, 0.0), (1.44, 0.036, 0.44), 'dark_iron')
        box(m, (0.0, sy + 0.012, 0.0), (1.40, 0.020, 0.40), 'plywood_shelf')
    # 3. Bottom shelf: 2 large matte-charcoal lidded storage totes
    for tx in (-0.36, 0.34):
        rounded_slab(m, (tx, 0.34, 0.0), (0.56, 0.32, 0.38), 0.025, 'bin_charcoal', segs_corner=2, bevel_y=0.008)
        rounded_slab(m, (tx, 0.51, 0.0), (0.59, 0.032, 0.40), 0.025, 'bin_cream', segs_corner=2, bevel_y=0.006)
    # 4. Second shelf: red steel mechanics toolbox + cream tote
    rounded_slab(m, (-0.36, 0.84, 0.01), (0.50, 0.26, 0.26), 0.018, 'toolbox_red', segs_corner=2, bevel_y=0.006)
    cyl(m, (-0.46, 0.99, 0.01), (-0.26, 0.99, 0.01), 0.009, 0.009, 6, 'galv_steel')
    for hx in (-0.46, -0.26):
        cyl(m, (hx, 0.97, 0.01), (hx, 0.99, 0.01), 0.008, 0.008, 6, 'galv_steel')
    rounded_slab(m, (0.34, 0.85, 0.0), (0.48, 0.28, 0.36), 0.022, 'bin_cream', segs_corner=2, bevel_y=0.006)
    # 5. Third shelf: neat cardboard archive boxes
    q_c1 = Quaternion((0, 1, 0), math.radians(-3.0))
    box(m, (-0.34, 1.38, 0.0), (0.44, 0.32, 0.36), 'cardboard', q=q_c1)
    q_c2 = Quaternion((0, 1, 0), math.radians(4.0))
    box(m, (0.26, 1.36, 0.01), (0.48, 0.28, 0.34), 'cardboard', q=q_c2)
    # 6. Top shelf: charcoal tote + compact stacked box
    rounded_slab(m, (-0.24, 1.86, 0.0), (0.54, 0.28, 0.36), 0.022, 'bin_charcoal', segs_corner=2, bevel_y=0.006)
    box(m, (0.36, 1.84, 0.0), (0.38, 0.24, 0.32), 'cardboard')


SPECS = {
    'sunset_fireplace_hero': dict(
        build=build_sunset_fireplace,
        slot='living_fireplace_mantel_mirror',
        pivot='hearth base center (0, 0, 0); back flush at z=-0.22, hearth & mirror face +Z',
        cc0_keys=['plaster02', 'marble012', 'tiles', 'metal009', 'planks010', 'concrete042a'],
        bevel=(0.004, 1),
        ao=0.38,
    ),
    'boucle_sofa_hero': dict(
        build=build_boucle_sofa,
        slot='living_sculpted_boucle_sofa',
        pivot='floor center (0, 0, 0); 2.22 m wide along X, seat faces +Z',
        cc0_keys=['fabric030', 'planks010'],
        bevel=None,
        ao=0.34,
    ),
    'boucle_accent_chair_hero': dict(
        build=build_boucle_accent_chair,
        slot='living_barrel_accent_chair',
        pivot='floor center (0, 0, 0); seat faces +Z',
        cc0_keys=['fabric030', 'planks010'],
        bevel=None,
        ao=0.30,
    ),
    'woven_rug_hero': dict(
        build=build_woven_rug,
        slot='living_woven_wool_rug',
        pivot='floor center (0, 0, 0); 2.80 x 2.10 m, 0.018 m thick',
        cc0_keys=['fabric030'],
        bevel=None,
        ao=0.14,
    ),
    'walnut_coffee_table_hero': dict(
        build=build_walnut_coffee_table,
        slot='living_walnut_coffee_table',
        pivot='floor center (0, 0, 0); 1.24 m long along X, 0.42 m top height',
        cc0_keys=['planks010', 'marble012', 'plaster02', 'fabric030', 'metal009'],
        bevel=None,
        ao=0.28,
    ),
    'fluted_credenza_hero': dict(
        build=build_fluted_credenza,
        slot='living_fluted_oak_credenza_and_lamp',
        pivot='floor center (0, 0, 0); 1.54 m wide along X, front fluted doors face +Z',
        cc0_keys=['planks010', 'fabric030', 'plaster02', 'metal009'],
        bevel=(0.003, 1),
        ao=0.32,
    ),
    'olive_tree_hero': dict(
        build=build_olive_tree,
        slot='living_tall_indoor_olive_tree',
        pivot='floor center (0, 0, 0); 2.15 m tall sculptural olive tree',
        cc0_keys=['planks010', 'concrete042a', 'leafy_grass'],
        bevel=None,
        ao=0.34,
    ),
    'bay_curtains_hero': dict(
        build=build_bay_curtains,
        slot='living_bay_window_linen_drapery',
        pivot='brass curtain rod center (0, 0, 0); drapes hang to y=-2.36 m, face +Z inward',
        cc0_keys=['fabric030', 'metal009'],
        bevel=None,
        overhead=True,
        ao=0.24,
    ),
    'walnut_dining_table_hero': dict(
        build=build_walnut_dining_table,
        slot='dining_walnut_table_and_centerpiece',
        pivot='floor center (0, 0, 0); 1.68 m long along X, exact 0.75 m table height',
        cc0_keys=['planks010', 'plaster02', 'fabric030', 'leafy_grass'],
        bevel=None,
        ao=0.30,
    ),
    'sculpted_dining_chair_hero': dict(
        build=build_sculpted_dining_chair,
        slot='dining_sculpted_walnut_chair',
        pivot='floor center (0, 0, 0); exact 0.46 m seat / 0.82 m back height, faces +Z',
        cc0_keys=['planks010', 'fabric030'],
        bevel=None,
        ao=0.24,
    ),
    'garage_opener_hero': dict(
        build=build_garage_opener,
        slot='garage_ceiling_door_opener',
        pivot='ceiling mount center (0, 0, 0); T-rail extends along +Z toward garage door',
        cc0_keys=['metal009', 'plaster02'],
        bevel=(0.003, 1),
        overhead=True,
        ao=0.26,
    ),
    'garage_utility_rack_hero': dict(
        build=build_garage_utility_rack,
        slot='garage_storage_rack_and_bins',
        pivot='floor center (0, 0, 0); 1.46 m wide along X, faces +Z',
        cc0_keys=['metal009', 'planks010', 'concrete042a', 'plaster02'],
        bevel=(0.003, 1),
        ao=0.34,
    ),
}


# ============================================================================ Blender mesh conversion & Cycles bake

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def select_only(obj):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def to_object(m, name):
    verts = [(x, -z, y) for (x, y, z) in m.v]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], m.f)
    me.update()
    paints = sorted(set(m.p), key=m.p.index)
    attr = me.attributes.new('paint', 'FLOAT', 'FACE')
    attr.data.foreach_set('value', [float(paints.index(p)) for p in m.p])
    me.shade_smooth()
    me.set_sharp_from_angle(angle=SHARP_ANGLE)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj, paints


def unwrap(obj):
    select_only(obj)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(60),
        margin_method='FRACTION',
        island_margin=0.006,
        area_weight=0.0,
        correct_aspect=True,
        scale_to_bounds=False,
    )
    try:
        bpy.ops.uv.pack_islands(rotate=True, margin_method='FRACTION', margin=0.006, shape_method='CONCAVE')
    except TypeError:
        bpy.ops.uv.pack_islands(rotate=True, margin=0.006)
    bpy.ops.object.mode_set(mode='OBJECT')


def ground_plane():
    me = bpy.data.meshes.new('ground')
    me.from_pydata([(-12, -12, 0), (12, -12, 0), (12, 12, 0), (-12, 12, 0)], [], [[0, 1, 2, 3]])
    obj = bpy.data.objects.new('ground', me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def bake(obj, res, overhead, ao_dist):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.use_denoising = False
    sc.cycles.seed = 0
    sc.cycles.use_animated_seed = False
    sc.render.bake.margin = BAKE_MARGIN
    sc.render.bake.margin_type = 'EXTEND'
    if not overhead:
        ground_plane()

    xs = [v.co for v in obj.data.vertices]
    mn = Vector((min(c.x for c in xs), min(c.y for c in xs), min(c.z for c in xs))) - Vector((0.01, 0.01, 0.01))
    mx = Vector((max(c.x for c in xs), max(c.y for c in xs), max(c.z for c in xs))) + Vector((0.01, 0.01, 0.01))
    size = mx - mn

    mat = bpy.data.materials.new('bake')
    mat.use_nodes = True
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    nt = mat.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new('ShaderNodeOutputMaterial')
    emit = N.new('ShaderNodeEmission')
    emit.inputs['Strength'].default_value = 1.0
    L.new(emit.outputs['Emission'], out.inputs['Surface'])
    tex = N.new('ShaderNodeTexImage')

    attr = N.new('ShaderNodeAttribute')
    attr.attribute_type = 'GEOMETRY'
    attr.attribute_name = 'paint'
    idm = N.new('ShaderNodeMath')
    idm.operation = 'MULTIPLY'
    idm.inputs[1].default_value = 1.0 / 64.0
    L.new(attr.outputs['Fac'], idm.inputs[0])

    tc = N.new('ShaderNodeTexCoord')
    sub = N.new('ShaderNodeVectorMath')
    sub.operation = 'SUBTRACT'
    sub.inputs[1].default_value = mn
    L.new(tc.outputs['Object'], sub.inputs[0])
    div = N.new('ShaderNodeVectorMath')
    div.operation = 'DIVIDE'
    div.inputs[1].default_value = size
    L.new(sub.outputs['Vector'], div.inputs[0])

    geo = N.new('ShaderNodeNewGeometry')
    nrm = N.new('ShaderNodeVectorMath')
    nrm.operation = 'MULTIPLY_ADD'
    nrm.inputs[1].default_value = (0.5, 0.5, 0.5)
    nrm.inputs[2].default_value = (0.5, 0.5, 0.5)
    L.new(geo.outputs['Normal'], nrm.inputs[0])

    ao = N.new('ShaderNodeAmbientOcclusion')
    ao.samples = 16
    ao.inputs['Distance'].default_value = ao_dist

    bev = N.new('ShaderNodeBevel')
    bev.samples = 6
    bev.inputs['Radius'].default_value = 0.008
    dot = N.new('ShaderNodeVectorMath')
    dot.operation = 'DOT_PRODUCT'
    L.new(bev.outputs['Normal'], dot.inputs[0])
    L.new(geo.outputs['Normal'], dot.inputs[1])
    edge = N.new('ShaderNodeMath')
    edge.operation = 'SUBTRACT'
    edge.inputs[0].default_value = 1.0
    L.new(dot.outputs['Value'], edge.inputs[1])

    one_val = N.new('ShaderNodeValue')
    one_val.outputs[0].default_value = 1.0

    passes = {
        'mask': (one_val.outputs[0], 1, 0),
        'id':   (idm.outputs[0], 1, BAKE_MARGIN),
        'pos':  (div.outputs['Vector'], 1, BAKE_MARGIN),
        'nrm':  (nrm.outputs['Vector'], 1, BAKE_MARGIN),
        'ao':   (ao.outputs['AO'], 16, BAKE_MARGIN),
        'edge': (edge.outputs[0], 8, BAKE_MARGIN),
    }

    select_only(obj)
    got = {}
    for pname, (sock, samples, margin) in passes.items():
        img = bpy.data.images.new(f'bake-{pname}', res, res, alpha=False, float_buffer=True)
        img.colorspace_settings.name = 'Non-Color'
        tex.image = img
        nt.nodes.active = tex
        for lnk in list(emit.inputs['Color'].links):
            L.remove(lnk)
        L.new(sock, emit.inputs['Color'])
        sc.cycles.samples = samples
        bpy.ops.object.bake(type='EMIT', margin=margin, margin_type='EXTEND', use_clear=True)
        px = np.empty(res * res * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        got[pname] = px.reshape(res * res, 4)[:, :3].astype(np.float64)
        bpy.data.images.remove(img)

    for o in list(bpy.context.scene.objects):
        if o.name.startswith('ground'):
            bpy.data.objects.remove(o, do_unlink=True)
    obj.data.materials.clear()
    bpy.data.materials.remove(mat)

    pb = np.array(mn) + got['pos'] * np.array(size)
    P_pos = np.stack([pb[:, 0], pb[:, 2], -pb[:, 1]], axis=1)
    nb = got['nrm'] * 2.0 - 1.0
    Nn = np.stack([nb[:, 0], nb[:, 2], -nb[:, 1]], axis=1)
    Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-6)
    pid = np.rint(got['id'][:, 0] * 64.0).astype(np.int64)
    mask = got['mask'][:, 0] > 0.5
    return pid, P_pos, Nn, np.clip(got['ao'][:, 0], 0.0, 1.0), np.clip(got['edge'][:, 0], 0.0, 1.0), mask


# ============================================================================ 4K CC0 PBR synthesis

def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.uint64) * np.uint64(0x9E3779B1)) ^ (iy.astype(np.uint64) * np.uint64(0x85EBCA77)) \
        ^ (iz.astype(np.uint64) * np.uint64(0xC2B2AE3D)) ^ np.uint64(seed)
    h ^= h >> np.uint64(15)
    h *= np.uint64(0x2C1B3C6D)
    h ^= h >> np.uint64(12)
    h *= np.uint64(0x297A2D39)
    h ^= h >> np.uint64(15)
    return (h & np.uint64(0xFFFFFF)).astype(np.float64) / float(0xFFFFFF)


def vnoise(P_pts, seed):
    Pi = np.floor(P_pts)
    f = P_pts - Pi
    f = f * f * (3.0 - 2.0 * f)
    Pi = Pi.astype(np.int64)
    out = np.zeros(len(P_pts))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out += _hash(Pi[:, 0] + dx, Pi[:, 1] + dy, Pi[:, 2] + dz, seed) * w
    return out


def fbm(P_pts, seed, octaves=3):
    tot, amp, norm = np.zeros(len(P_pts)), 1.0, 0.0
    for o in range(octaves):
        tot += vnoise(P_pts * (2.0 ** o), seed + o * 1013) * amp
        norm += amp
        amp *= 0.5
    return tot / norm


def ss(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def synthesize_pbr(name, cc0_root, paints, pid, P_pos, Nn, ao, edge, mask, res):
    n = len(pid)
    seed = zlib.crc32(name.encode())
    y = P_pos[:, 1]
    n1 = fbm(P_pos * 4.0, seed + 1, 3)
    n2 = fbm(P_pos * 16.0, seed + 2, 3)
    em = np.clip(edge * 5.0, 0.0, 1.0)
    convex = em * ss(0.45, 0.90, ao)

    col = np.zeros((n, 3))
    rough = np.ones(n)
    metal = np.zeros(n)
    height = np.zeros(n)
    ao_out = ao.copy()

    for i, pname in enumerate(paints):
        s = pid == i
        if not s.any():
            continue
        p = PAINTS[pname]
        cnt = int(s.sum())
        c = np.tile(lin(p['c']), (cnt, 1))
        r = np.full(cnt, p['r'])
        mt = np.full(cnt, p['m'])
        h = np.zeros(cnt)
        ao_local = ao[s].copy()

        # 1. Triplanar 4K CC0 scan micro-albedo, roughness modulation, AO & bump relief
        if p.get('cc0'):
            cc0 = get_cc0_set(cc0_root, p['cc0'])
            alb_rel, bump_s, rdel_s, ao_s = sample_triplanar(
                cc0, P_pos[s], Nn[s], p.get('tile', 0.6), linear_axis=p.get('linear_axis')
            )
            strength = p.get('cc0_str', 0.35)
            c *= (1.0 + strength * (alb_rel - 1.0))
            r += rdel_s * (0.24 * strength + 0.06)
            h += p.get('bump', 0.45) * (bump_s - 0.5) * 1.35
            ao_local = ao_local * (0.82 + 0.18 * ao_s)

        # 2. Fluted vertical tambour wood grooves on mid-century credenza doors
        if p.get('flute_x'):
            groove = np.cos(P_pos[s, 0] * (TAU / 0.024))
            shade = 0.72 + 0.28 * (0.5 + 0.5 * groove)
            c *= shade[:, None]
            h += 0.95 * groove
            ao_local *= (0.76 + 0.24 * (0.5 + 0.5 * groove))

        # 3. Hand-knotted Moroccan diamond & border wool rug motif
        if p.get('rug_motif'):
            px, pz = P_pos[s, 0], P_pos[s, 2]
            in_border = (np.abs(px) > 1.18) | (np.abs(pz) > 0.86)
            inner_line = (~in_border) & ((np.abs(px) > 1.12) | (np.abs(pz) > 0.80))
            # Subtle warm-taupe diamond lattice inside field
            d1 = np.abs(np.sin((px + pz) * 5.2))
            d2 = np.abs(np.sin((px - pz) * 5.2))
            lattice = ((d1 < 0.075) | (d2 < 0.075)) & (~in_border)
            stripe = inner_line | lattice
            taupe = lin('#7c6b58')
            cream_edge = lin('#e2d8c6')
            c = np.where(in_border[:, None], c * 0.92 + cream_edge * 0.08, c)
            c = np.where(stripe[:, None], c * 0.55 + taupe * 0.45, c)
            h += np.where(stripe, -0.22, 0.12)

        # 4. Glazed handmade zellige ceramic tiles (per-tile warm tonal variation + crisp grout lines)
        if p.get('zellige'):
            px, py = P_pos[s, 0], P_pos[s, 1]
            tx = np.floor(px / 0.095)
            ty = np.floor(py / 0.095)
            fx = (px / 0.095) - tx
            fy = (py / 0.095) - ty
            grout = (fx < 0.045) | (fx > 0.955) | (fy < 0.045) | (fy > 0.955)
            tile_h = _hash(tx, ty, np.zeros_like(tx), seed + 91)
            tone = 0.86 + 0.28 * tile_h
            c *= tone[:, None]
            grout_col = lin('#9e9282')
            c = np.where(grout[:, None], grout_col, c)
            r = np.where(grout, 0.88, r + (tile_h - 0.5) * 0.10)
            h += np.where(grout, -0.65, 0.20 * (n2[s] - 0.5))

        # 5. Soft upholstery sheen & natural linen weave variation
        if p.get('fabric_soft'):
            c *= (0.94 + 0.12 * n1[s])[:, None]
            h += 0.22 * (n2[s] - 0.5)

        # 6. Warm subtle top-to-bottom luminance gradient on linen lamp shade
        if p.get('warm_shade'):
            glow = ss(1.16, 1.38, y[s])
            c *= (0.92 + 0.16 * (1.0 - np.abs(glow - 0.45)))[:, None]

        # 7. Dusty-sage & silvery underside natural variation on olive tree leaves
        if p.get('olive_var'):
            silver = lin('#8c9b82')
            dark_l = lin('#3c4f37')
            t_v = ss(0.25, 0.78, n1[s] * 0.65 + n2[s] * 0.35)
            c = dark_l * (1.0 - t_v)[:, None] + silver * t_v[:, None]

        # 8. Soft architectural reflection gradient on brass-framed mantel mirror
        if p.get('mirror_grad'):
            grad = ss(1.42, 2.30, y[s])
            warm_low = lin('#b9ae9c')
            sky_hi = lin('#d7dfe6')
            c = warm_low * (1.0 - grad)[:, None] + sky_hi * grad[:, None]

        # 9. Gentle convex edge highlight (polished wood/brass edges)
        if p.get('wear'):
            w = p['wear'] * ss(0.14, 0.58, convex[s]) * (0.55 + 0.45 * ss(0.25, 0.75, n2[s]))
            c = c + (lin(p.get('wear_col', '#c8b8a4')) - c) * w[:, None]
            r = r + (max(0.16, p['r'] - 0.10) - r) * w
            mt = mt + (p.get('wear_metal', mt) - mt) * w

        # 10. Rich Cycles baked AO crevice shading (gives genuine Cycles depth inside every seam!)
        c *= (0.54 + 0.46 * ao_local)[:, None]
        col[s] = c
        rough[s] = r
        metal[s] = mt
        height[s] = h
        ao_out[s] = ao_local

    # Derive clean tangent-space normal map from 2D height field strictly inside UV islands
    h2 = height.reshape(res, res)
    m2 = mask.reshape(res, res)
    pid2 = pid.reshape(res, res)
    dx = np.zeros_like(h2)
    dy = np.zeros_like(h2)
    same_x = m2[:, :-1] & m2[:, 1:] & (pid2[:, :-1] == pid2[:, 1:])
    same_y = m2[:-1, :] & m2[1:, :] & (pid2[:-1, :] == pid2[1:, :])
    dx[:, :-1] = np.where(same_x, h2[:, 1:] - h2[:, :-1], 0.0)
    dy[:-1, :] = np.where(same_y, h2[1:, :] - h2[:-1, :], 0.0)
    strength = 2.6
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(h2)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm8 = np.stack([
        np.clip(np.round((nx * inv_l * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((ny * inv_l * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((nz * inv_l * 0.5 + 0.5) * 255.0), 0, 255),
    ], axis=2).astype(np.uint8).reshape(res * res, 3)

    return (
        np.clip(col, 0.0, 1.0),
        np.clip(rough, 0.05, 1.0),
        np.clip(metal, 0.0, 1.0),
        np.clip(ao_out, 0.0, 1.0),
        nrm8,
    )


def make_image(name, rgb8, res, colorspace):
    img = bpy.data.images.new(name, res, res, alpha=False)
    img.colorspace_settings.name = colorspace
    px = np.ones((res * res, 4), dtype=np.float32)
    px[:, :3] = rgb8.astype(np.float32) / 255.0
    img.pixels.foreach_set(px.ravel())
    path = os.path.join(bpy.app.tempdir, f'{name}.png')
    img.filepath_raw = path
    img.file_format = 'PNG'
    img.save()
    return img


def assign_body_material(obj, albedo_img, nrm_img, mr_img):
    me = obj.data
    me.materials.clear()
    mat = bpy.data.materials.new('body')
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')

    t0 = nt.nodes.new('ShaderNodeTexImage')
    t0.image = albedo_img
    nt.links.new(t0.outputs['Color'], bsdf.inputs['Base Color'])

    t1 = nt.nodes.new('ShaderNodeTexImage')
    t1.image = nrm_img
    nm = nt.nodes.new('ShaderNodeNormalMap')
    nm.inputs['Strength'].default_value = 0.85
    nt.links.new(t1.outputs['Color'], nm.inputs['Color'])
    nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])

    t2 = nt.nodes.new('ShaderNodeTexImage')
    t2.image = mr_img
    sep = nt.nodes.new('ShaderNodeSeparateColor')
    nt.links.new(t2.outputs['Color'], sep.inputs['Color'])
    nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
    nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])

    me.materials.append(mat)
    if 'paint' in me.attributes:
        me.attributes.remove(me.attributes['paint'])


def export_glb(obj, path):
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
        export_all_vertex_colors=False,
    )
    if 'export_vertex_color' in props:
        vc = props['export_vertex_color'].enum_items.keys()
        if 'NONE' in vc:
            kw['export_vertex_color'] = 'NONE'
    if 'export_attributes' in props:
        kw['export_attributes'] = False
    bpy.ops.export_scene.gltf(**kw)


def read_glb(path):
    data = open(path, 'rb').read()
    magic, ver, length = struct.unpack_from('<4sII', data, 0)
    assert magic == b'glTF' and ver == 2 and length == len(data), f'{path}: invalid GLB header'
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
            assert 'TEXCOORD_0' in prim['attributes'], f'{path}: missing TEXCOORD_0'
            assert 'NORMAL' in prim['attributes'], f'{path}: missing NORMAL'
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
    mats = [mt.get('name') for mt in js.get('materials', [])]
    mat0 = js['materials'][0]
    has_maps = {
        'baseColor': 'baseColorTexture' in mat0.get('pbrMetallicRoughness', {}),
        'normal': 'normalTexture' in mat0,
        'metallicRoughness': 'metallicRoughnessTexture' in mat0.get('pbrMetallicRoughness', {}),
    }
    return {
        'min': mn, 'max': mx, 'dims': [mx[i] - mn[i] for i in range(3)],
        'triangles': tris, 'materials': mats, 'images': images, 'hasMaps': has_maps,
    }


def render_studio_sheet(names, out_png):
    """Render a clean Cycles studio showcase of all built interior heroes side-by-side for inspection."""
    reset()
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 24
    sc.cycles.use_denoising = True
    sc.render.resolution_x = 1600
    sc.render.resolution_y = 900
    sc.view_settings.view_transform = 'AgX'

    # Warm studio floor & wall cyclorama
    bpy.ops.mesh.primitive_plane_add(size=24, location=(0, 0, 0))
    fl = bpy.context.active_object
    mf = bpy.data.materials.new('studio_floor')
    mf.use_nodes = True
    mf.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.48, 0.36, 0.24, 1.0)
    mf.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = 0.28
    fl.data.materials.append(mf)

    # Daylight world + warm key sun
    w = bpy.data.worlds.new('studio')
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = (0.85, 0.88, 0.94, 1.0)
    bg.inputs['Strength'].default_value = 0.65

    bpy.ops.object.light_add(type='AREA', location=(4.5, -5.5, 4.8))
    key = bpy.context.active_object
    key.data.energy = 850
    key.data.size = 3.2
    key.data.color = (1.0, 0.94, 0.86)
    key.rotation_euler = (math.radians(48), 0, math.radians(32))

    # Arrange our 12 heroes neatly in two curated studio rows!
    layout = {
        'sunset_fireplace_hero':      (-3.2,  1.6, 0.0, 0.0),
        'boucle_sofa_hero':           (-0.6,  1.2, 0.0, 0.0),
        'boucle_accent_chair_hero':   ( 1.6,  1.2, 0.0, -0.35),
        'olive_tree_hero':            ( 2.8,  1.5, 0.0, 0.0),
        'bay_curtains_hero':          ( 4.6,  1.6, 2.40, 0.0),
        'woven_rug_hero':             (-0.6, -0.4, 0.0, 0.0),
        'walnut_coffee_table_hero':   (-0.6, -0.3, 0.0, 0.0),
        'fluted_credenza_hero':       (-3.2, -0.7, 0.0, 0.25),
        'walnut_dining_table_hero':   ( 2.2, -0.7, 0.0, 0.0),
        'sculpted_dining_chair_hero': ( 2.2, -1.35, 0.0, PI),
        'garage_utility_rack_hero':   ( 4.6, -0.6, 0.0, -0.25),
        'garage_opener_hero':         ( 0.6,  2.2, 2.45, 0.0),
    }
    for name in names:
        glb = os.path.join(OUT_DIR, f'{name}.glb')
        if not os.path.isfile(glb) or name not in layout:
            continue
        before = set(bpy.context.scene.objects)
        bpy.ops.import_scene.gltf(filepath=glb)
        added = [o for o in bpy.context.scene.objects if o not in before]
        px, py, pz, yaw = layout[name]
        for o in added:
            if o.parent is None:
                o.location = (px, py, pz)
                o.rotation_euler = (0.0, 0.0, yaw)

    bpy.ops.object.camera_add(location=(0.7, -6.8, 2.35))
    cam = bpy.context.active_object
    cam.data.lens = 34.0
    direction = Vector((0.6, 0.4, 1.05)) - cam.location
    cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    sc.camera = cam
    sc.render.filepath = out_png
    bpy.ops.render.render(write_still=True)


def build_hero(name, spec, cc0_root):
    os.makedirs(OUT_DIR, exist_ok=True)
    reset()
    m = Mesh()
    spec['build'](m)
    res = spec.get('atlas', ATLAS_PX)
    obj, paints = to_object(m, name)

    if spec.get('bevel'):
        w, seg = spec['bevel']
        select_only(obj)
        mod = obj.modifiers.new('bevel', 'BEVEL')
        mod.width = w
        mod.segments = seg
        mod.limit_method = 'ANGLE'
        mod.angle_limit = math.radians(48)
        mod.use_clamp_overlap = True
        bpy.ops.object.modifier_apply(modifier='bevel')
        obj.data.set_sharp_from_angle(angle=SHARP_ANGLE)

    unwrap(obj)
    pid, P_pos, Nn, ao, edge, mask = bake(obj, res, spec.get('overhead', False), spec.get('ao', 0.30))
    col, rough, metal, ao_out, nrm8 = synthesize_pbr(name, cc0_root, paints, pid, P_pos, Nn, ao, edge, mask, res)

    albedo_img = make_image(f'{name}-albedo', to_srgb8(col), res, 'sRGB')
    nrm_img = make_image(f'{name}-normal', nrm8, res, 'Non-Color')
    mr8 = np.stack([
        np.clip(np.round(ao_out * 255.0), 0, 255),
        np.clip(np.round(rough * 255.0), 0, 255),
        np.clip(np.round(metal * 255.0), 0, 255),
    ], axis=1).astype(np.uint8)
    mr_img = make_image(f'{name}-orm', mr8, res, 'Non-Color')

    assign_body_material(obj, albedo_img, nrm_img, mr_img)
    out_path = os.path.join(OUT_DIR, f'{name}.glb')
    export_glb(obj, out_path)

    info = read_glb(out_path)
    raw = open(out_path, 'rb').read()
    assert info['materials'][0] == 'body', f'{name}: first material {info["materials"][0]}'
    assert all(im['baseline'] and im['mime'] == 'image/jpeg' for im in info['images']), f'{name}: images {info["images"]}'
    assert all(info['hasMaps'].values()), f'{name}: missing PBR maps {info["hasMaps"]}'
    assert info['triangles'] <= 4500, f'{name}: {info["triangles"]} tris exceeds interior hero budget'

    cc0_sources = [get_cc0_set(cc0_root, k)['meta'] for k in spec['cc0_keys']]
    row = {
        'path': f'public/assets/houses/sunset-interior/{name}.glb',
        'url': f'/assets/houses/sunset-interior/{name}.glb',
        'slot': spec['slot'],
        'pivotAnchor': spec['pivot'],
        'sha256': hashlib.sha256(raw).hexdigest(),
        'bytes': len(raw),
        'triangles': info['triangles'],
        'dimensionsM': [round(d, 4) for d in info['dims']],
        'boundsM': {'min': [round(x, 4) for x in info['min']], 'max': [round(x, 4) for x in info['max']]},
        'atlasPx': res,
        'materials': info['materials'],
        'maps': info['hasMaps'],
        'images': info['images'],
        'cc0Sources': cc0_sources,
        'source': {
            'generator': 'procedural Blender model + Cycles-baked 4K CC0 PBR atlas (scripts/blender-buildings/build_sunset_interior_heroes.py)',
            'script': 'scripts/blender-buildings/build_sunset_interior_heroes.py',
            'scriptSha256': hashlib.sha256(open(SCRIPT, 'rb').read()).hexdigest(),
            'blender': '.'.join(str(x) for x in bpy.app.version),
            'license': 'CC0-1.0 textures / authored geometry for this repository',
        },
    }
    print(f'BUILT {name}: {info["triangles"]} tris, {len(raw)//1024} KB, dims={[round(d,2) for d in info["dims"]]}', flush=True)
    return row


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    renders_dir = None
    want = []
    i = 0
    while i < len(argv):
        if argv[i] == '--renders' and i + 1 < len(argv):
            renders_dir = argv[i + 1]
            i += 2
        else:
            want.append(argv[i])
            i += 1
    names = want if want else list(SPECS.keys())
    cc0_root = discover_cc0_root()

    existing = {}
    if os.path.isfile(PROVENANCE_PATH):
        try:
            existing = json.load(open(PROVENANCE_PATH)).get('assets', {})
        except Exception:
            existing = {}

    for name in names:
        existing[name] = build_hero(name, SPECS[name], cc0_root)

    prov = {
        'version': 'sunset-interior-v1',
        'note': (
            'San Francisco Outer Sunset stucco-row house F_UV0_MAPS interior hero GLBs built '
            'deterministically by scripts/blender-buildings/build_sunset_interior_heroes.py from '
            'verified 4K CC0-1.0 PBR sources and Cycles AO/bevel bakes. Frame: glTF Y-up, single '
            '`body` material carrying 1024x1024 baseline-JPEG albedo, tangent-space normal, and '
            'ORM (R=AO, G=roughness, B=metalness) maps.'
        ),
        'assets': dict(sorted(existing.items())),
    }
    with open(PROVENANCE_PATH, 'w') as f:
        json.dump(prov, f, indent=2)
        f.write('\n')
    print(f'WROTE {PROVENANCE_PATH} ({len(existing)} assets)', flush=True)

    if renders_dir:
        os.makedirs(renders_dir, exist_ok=True)
        sheet_path = os.path.join(renders_dir, 'sunset_interior_heroes_studio.png')
        render_studio_sheet(list(SPECS.keys()), sheet_path)
        print(f'RENDERED {sheet_path}', flush=True)


if __name__ == '__main__':
    main()

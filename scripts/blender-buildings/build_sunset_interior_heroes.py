"""Build the San Francisco Outer Sunset House Interior F_UV0_MAPS Hero GLBs (Blender 5.x / Cycles).

Usage (headless):
  /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \\
      --python scripts/blender-buildings/build_sunset_interior_heroes.py -- [name ...] [--renders DIR]

Generates 26 deterministic, sculpted, smooth-shaded, Cycles-AO-baked hero GLBs for
the enterable Outer Sunset / 1940s Henry Doelger stucco-row house (`--enterable-houses` +
`--house-interior-detail` + `--doelger-blueprint`):
  Original 12 Sunset interior heroes:
  * sunset_fireplace_hero.glb           - 1940s SF Sunset plaster fireplace, tiled surround, hearth, logs & wavy brass mirror
  * boucle_sofa_hero.glb                - Sculpted 3-seat cream bouclé sofa with creased cushions, knit throw & accent pillows
  * boucle_accent_chair_hero.glb        - Curved barrel bouclé accent armchair with oak swivel base & lumbar pillow
  * woven_rug_hero.glb                  - Hand-knotted patterned oatmeal/cream wool area rug with woven relief & fringe
  * walnut_coffee_table_hero.glb        - Rounded-edge solid walnut coffee table with lower shelf, tray, art books & candle
  * fluted_credenza_hero.glb            - Mid-century fluted-oak credenza with brass pulls, stoneware vases & linen table lamp
  * olive_tree_hero.glb                 - Tall 2.15 m (7 ft) sculptural indoor olive tree in matte charcoal pot on oak stand
  * bay_curtains_hero.glb               - Full-height pleated flax linen drapery panels on slim brushed-brass rod with rings
  * walnut_dining_table_hero.glb        - True 0.75 m tall beveled walnut dining table with ceramic fruit bowl centerpiece
  * sculpted_dining_chair_hero.glb      - True 0.82 m tall steam-bent walnut & bouclé upholstered dining chair
  * garage_opener_hero.glb              - Ceiling-mounted garage door opener motor, slotted hangers & galvanized T-rail
  * garage_utility_rack_hero.glb        - 4-tier steel/plywood garage storage rack with bins, boxes & red metal toolbox
  14 Doelger Master Blueprint multi-material PBR heroes (`:brass`/`:chrome`/`:stainless`/`:metallic` + `:clear-glass`/`:frosted-glass`):
  * doelger_kitchen_u_counters_hero.glb - U-counters, 4" glazed cream tile backsplash, undermount `:stainless` sink & `:chrome` faucet, DW panel
  * doelger_gas_range_hood_hero.glb     - 30" 4-burner gas range `:stainless` + cast-iron grates + matching stainless canopy vent hood
  * doelger_fridge_hero.glb             - Counter-depth 1940s Streamline-Moderne cream-enamel fridge w/ `:chrome` pulls
  * pullman_banquette_nook_hero.glb     - 1941 Doelger L-shaped built-in booth + scalloped wood valance + chrome-rimmed pedestal table
  * split_bath_tub_alcove_hero.glb      - 5'0" soaking tub, 4" tile apron/wainscot w/ blush bullnose cap, `:chrome` fixtures & ceramic towel bars
  * split_bath_glass_shower_hero.glb    - 0.90 x 0.90 x 2.15 m mosaic tiled shower, `:chrome` rainfall head & frameless `shower_glass:clear-glass`
  * split_bath_vanity_mirror_hero.glb   - Art Deco pedestal vanity, `:chrome` faucet, beveled oval `mirror:chrome` & milk-glass sconces
  * split_bath_wc_hero.glb              - Separate SF Split Bath two-piece porcelain toilet + petite wall-hung handwash basin
  * doelger_speakeasy_door_hero.glb     - 4-panel mahogany door (0.91 x 2.03 m, hinge-origin) w/ cast-brass `speakeasy:brass` grille & double deadbolts
  * doelger_wrought_iron_gate_hero.glb  - Arched tunnel scrolled wrought-iron security gate (1.65 x 2.55 m, hinge-origin) `iron:metallic` + 1849 plaque
  * patio_lemon_cafe_hero.glb           - Terracotta-potted Meyer lemon tree w/ golden lemons + wrought-iron bistro table & 2 chairs
  * tandem_garage_laundry_bench_hero.glb - Side-by-side W/D w/ `porthole_glass:clear-glass`, utility sink, folding counter & Douglas fir workbench
  * rear_wet_bar_hero.glb               - Walnut/granite/emerald-zellige wet bar, `:brass` prep sink, crystal glassware & 2 cognac bar stools
  * bedroom_wardrobe_dresser_hero.glb   - Mid-century walnut 6-drawer double dresser w/ `:brass` pulls, linen lamp & framed `mirror:chrome`

Material pipeline:
  * Loads verified 4K CC0-1.0 PBR texture sets from `<repo>/external/cc0` (or `EO_CC0_ROOT`,
    falling back to git common-dir `external/cc0` in worktrees; never hard-codes an absolute path).
  * Cycles float32 bakes of paint ID, 3D object position, smooth normal, Ambient Occlusion,
    Bevel curvature edge mask, and exact UV coverage mask.
  * Triplanar-samples the 4K CC0 albedo, roughness/AO, and micro-relief per paint slot, combining
    real scanned 4K micro-detail with Cycles AO crevices, subtle edge highlight, woven rug motif,
    zellige fireplace tiles, and tangent-space normal maps into a 2048x2048 baseline-JPEG UV0 PBR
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

ATLAS_PX = 2048
JPEG_QUALITY = 88
BAKE_MARGIN = 12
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
    'metal029': {
        'id': 'Metal029',
        'source': 'ambientcg',
        'licence': 'CC0-1.0',
        'resolution': '4k',
        'albedo': 'ambientcg/Metal029/x/Metal029_4K-JPG_Color.jpg',
        'normal': 'ambientcg/Metal029/x/Metal029_4K-JPG_NormalGL.jpg',
        'roughness': 'ambientcg/Metal029/x/Metal029_4K-JPG_Roughness.jpg',
        'ao': None,
    },
    'metal049a': {
        'id': 'Metal049A',
        'source': 'ambientcg',
        'licence': 'CC0-1.0',
        'resolution': '4k',
        'albedo': 'ambientcg/Metal049A/x/Metal049A_4K-JPG_Color.jpg',
        'normal': 'ambientcg/Metal049A/x/Metal049A_4K-JPG_NormalGL.jpg',
        'roughness': 'ambientcg/Metal049A/x/Metal049A_4K-JPG_Roughness.jpg',
        'ao': None,
    },
    'granite001b': {
        'id': 'Granite001B',
        'source': 'ambientcg',
        'licence': 'CC0-1.0',
        'resolution': '4k',
        'albedo': 'ambientcg/Granite001B/x/Granite001B_4K-JPG_Color.jpg',
        'normal': 'ambientcg/Granite001B/x/Granite001B_4K-JPG_NormalGL.jpg',
        'roughness': 'ambientcg/Granite001B/x/Granite001B_4K-JPG_Roughness.jpg',
        'ao': None,
    },
    'clay_tiles': {
        'id': 'clay_roof_tiles_02',
        'source': 'polyhaven',
        'licence': 'CC0-1.0',
        'resolution': '4k',
        'albedo': 'polyhaven/clay_roof_tiles_02/clay_roof_tiles_02_diff_4k.jpg',
        'normal': 'polyhaven/clay_roof_tiles_02/clay_roof_tiles_02_nor_gl_4k.jpg',
        'arm': 'polyhaven/clay_roof_tiles_02/clay_roof_tiles_02_arm_4k.jpg',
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


def _load_image_np(path, downsample=2):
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
    alb = _load_image_np(os.path.join(cc0_root, spec['albedo']), downsample=2)
    alb_lin = np.where(alb <= 0.04045, alb / 12.92, np.power((alb + 0.055) / 1.055, 2.4))
    mean_c = np.maximum(alb_lin.mean(axis=(0, 1), keepdims=True), 0.05)
    alb_rel = np.clip(alb_lin / mean_c, 0.42, 1.75).astype(np.float32)

    nrm = _load_image_np(os.path.join(cc0_root, spec['normal']), downsample=2)
    nx = nrm[:, :, 0] * 2.0 - 1.0
    ny = nrm[:, :, 1] * 2.0 - 1.0
    lum = alb[:, :, 0] * 0.299 + alb[:, :, 1] * 0.587 + alb[:, :, 2] * 0.114
    lum_rel = lum - float(lum.mean())
    bump = np.clip(0.5 + 0.36 * (nx - ny) + 0.64 * lum_rel, 0.0, 1.0).astype(np.float32)

    if 'arm' in spec:
        arm = _load_image_np(os.path.join(cc0_root, spec['arm']), downsample=2)
        ao_map = arm[:, :, 0]
        rough_map = arm[:, :, 1]
    else:
        rough_map = _load_image_np(os.path.join(cc0_root, spec['roughness']), downsample=2)[:, :, 0]
        if spec.get('ao'):
            ao_map = _load_image_np(os.path.join(cc0_root, spec['ao']), downsample=2)[:, :, 0]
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
        c='#4e311f', r=0.28, m=0.0, cc0='planks010', tile=0.62, cc0_str=0.62,
        linear_axis='x', bump=0.58, wear=0.20, wear_col='#7c5235', walnut_grain=1.0,
    ),
    'fluted_walnut': P(
        c='#4b2f1d', r=0.30, m=0.0, cc0='planks010', tile=0.60, cc0_str=0.52,
        linear_axis='y', bump=0.56, flute_x=0.85, wear=0.16, wear_col='#744d33', walnut_grain=1.0,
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

    # Fabrics, upholstery, drapery, knit throw & woven rug (matte 0.82..0.92 + tactile weave normal)
    'boucle_cream': P(
        c='#dfd4c1', r=0.89, m=0.0, cc0='fabric030', tile=0.18, cc0_str=0.56,
        bump=1.18, fabric_soft=0.85, boucle_weave=1.0,
    ),
    'boucle_piping': P(
        c='#c4b69e', r=0.88, m=0.0, cc0='fabric030', tile=0.16, cc0_str=0.45,
        bump=0.90, fabric_soft=0.55,
    ),
    'linen_flax': P(
        c='#e4dccb', r=0.86, m=0.0, cc0='fabric030', tile=0.30, cc0_str=0.28,
        bump=0.60, fabric_soft=0.38,
    ),
    'throw_terracotta': P(
        c='#9d5338', r=0.89, m=0.0, cc0='fabric030', tile=0.20, cc0_str=0.46,
        bump=0.92, fabric_soft=0.55,
    ),
    'pillow_terracotta_geo': P(
        c='#9e4d32', r=0.88, m=0.0, cc0='fabric030', tile=0.20, cc0_str=0.42,
        bump=0.86, fabric_soft=0.48, pillow_geo='terracotta',
    ),
    'pillow_ochre_stripe': P(
        c='#b8823c', r=0.87, m=0.0, cc0='fabric030', tile=0.20, cc0_str=0.42,
        bump=0.82, fabric_soft=0.46, pillow_geo='ochre',
    ),
    'pillow_sage': P(
        c='#6f7e69', r=0.87, m=0.0, cc0='fabric030', tile=0.24, cc0_str=0.36,
        bump=0.68, fabric_soft=0.42,
    ),
    'pillow_ochre': P(
        c='#b68348', r=0.86, m=0.0, cc0='fabric030', tile=0.24, cc0_str=0.36,
        bump=0.68, fabric_soft=0.42,
    ),
    'pillow_cream': P(
        c='#d8cdb9', r=0.88, m=0.0, cc0='fabric030', tile=0.22, cc0_str=0.38,
        bump=0.74, fabric_soft=0.44,
    ),
    'rug_woven': P(
        c='#cfc2ac', r=0.91, m=0.0, cc0='fabric030', tile=0.26, cc0_str=0.42,
        bump=0.86, rug_motif=1.0,
    ),
    'lamp_linen_shade': P(
        c='#f3e5cc', r=0.84, m=0.0, cc0='fabric030', tile=0.25, cc0_str=0.20,
        bump=0.38, warm_shade=0.45,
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
    'travertine_stone': P(
        c='#d8cbb6', r=0.42, m=0.0, cc0='marble012', tile=0.75, cc0_str=0.38,
        bump=0.34, travertine=1.0,
    ),
    'travertine_fluted': P(
        c='#d4c6b0', r=0.44, m=0.0, cc0='marble012', tile=0.72, cc0_str=0.32,
        bump=0.42, travertine=1.0, flute_x=0.85,
    ),
    'zellige_tile': P(
        c='#d2c1a9', r=0.09, m=0.0, cc0='tiles', tile=0.52, cc0_str=0.32,
        bump=0.48, zellige=1.0,
    ),
    'emerald_ochre_zellige': P(
        c='#285c4e', r=0.08, m=0.0, cc0='tiles', tile=0.48, cc0_str=0.30,
        bump=0.52, zellige_hearth=1.0,
    ),
    'hearth_embers': P(
        c='#e66818', r=0.72, m=0.0, cc0='concrete042a', tile=0.28, cc0_str=0.45,
        bump=0.82, ember_glow=1.0,
        mat_slot='hearth_embers:emissive', emissive=(1.0, 0.38, 0.07), emissive_strength=7.5,
    ),
    'lamp_emissive_diffuser': P(
        c='#fff0d4', r=0.22, m=0.0, cc0='plaster02', tile=0.40, cc0_str=0.08,
        bump=0.06,
        mat_slot='lamp_diffuser:emissive', emissive=(1.0, 0.78, 0.44), emissive_strength=5.8,
    ),
    'lamp_brass': P(
        c='#c89f52', r=0.16, m=0.98, cc0='metal029', tile=0.34, cc0_str=0.20,
        bump=0.18, wear=0.26, wear_col='#e4c47a', wear_metal=0.99, mat_slot='lamp:brass',
    ),
    'book_terracotta': P(
        c='#994b34', r=0.74, m=0.0, cc0='fabric030', tile=0.26, cc0_str=0.26, bump=0.30,
    ),
    'book_ochre': P(
        c='#b8843c', r=0.74, m=0.0, cc0='fabric030', tile=0.26, cc0_str=0.24, bump=0.28,
    ),
    'book_cream': P(
        c='#dfd6c4', r=0.76, m=0.0, cc0='fabric030', tile=0.26, cc0_str=0.20, bump=0.26,
    ),
    'book_burgundy': P(
        c='#6a2c32', r=0.72, m=0.0, cc0='fabric030', tile=0.26, cc0_str=0.26, bump=0.30,
    ),
    'vinyl_sleeve_teal': P(
        c='#34606b', r=0.48, m=0.0, cc0='plaster02', tile=0.30, cc0_str=0.14, bump=0.14,
    ),
    'vinyl_sleeve_mustard': P(
        c='#c4943a', r=0.48, m=0.0, cc0='plaster02', tile=0.30, cc0_str=0.14, bump=0.14,
    ),
    'pothos_leaf': P(
        c='#3a6834', r=0.34, m=0.0, cc0='leafy_grass', tile=0.32, cc0_str=0.36,
        bump=0.38, citrus_leaf=1.0,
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
        c='#c69d50', r=0.18, m=0.96, cc0='metal009', tile=0.36, cc0_str=0.22,
        bump=0.20, wear=0.28, wear_col='#e2c278', wear_metal=0.98, mat_slot='frame:brass',
    ),
    'mirror_glass': P(
        c='#f5f7f8', r=0.025, m=0.98, cc0=None, tile=0.60, cc0_str=0.0,
        bump=0.0, mirror_silver=1.0, mat_slot='mirror:chrome',
    ),
    'dark_iron': P(
        c='#2a2c2f', r=0.36, m=0.88, cc0='metal009', tile=0.42, cc0_str=0.26,
        bump=0.34, wear=0.28, wear_col='#646a70', wear_metal=0.94, mat_slot='iron:metallic',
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

    # ---- 1940s SF Henry Doelger Master Blueprint Hero PBR Paints ----
    # Dielectrics (all linear albedos calibrated strictly inside 0.03..0.85, metallicFactor = 0.0 on `body`)
    'doelger_cabinet_oak': P(
        c='#8c5f38', r=0.38, m=0.0, cc0='planks010', tile=0.68, cc0_str=0.44,
        linear_axis='y', bump=0.46, wear=0.16, wear_col='#ad7d52',
    ),
    'doelger_door_mahogany': P(
        c='#4e2e18', r=0.36, m=0.0, cc0='planks010', tile=0.92, cc0_str=0.30,
        linear_axis='y', bump=0.40, wear=0.14, wear_col='#724829', wood_panel=1.0,
    ),
    'douglas_fir_bench': P(
        c='#b88650', r=0.52, m=0.0, cc0='planks010', tile=0.80, cc0_str=0.44,
        linear_axis='x', bump=0.48, wear=0.14, wear_col='#d4a672',
    ),
    'painted_cream_wood': P(
        c='#e2dacb', r=0.42, m=0.0, cc0='plaster02', tile=0.72, cc0_str=0.16,
        bump=0.20, wear=0.10, wear_col='#ece6da',
    ),
    'enamel_appliance_cream': P(
        c='#e3ddd0', r=0.10, m=0.0, cc0='plaster02', tile=0.70, cc0_str=0.08,
        bump=0.06,
    ),
    'enamel_white_porcelain': P(
        c='#ece8df', r=0.06, m=0.0, cc0=None, tile=0.85, cc0_str=0.0,
        bump=0.0,
    ),
    'vintage_tile_cream': P(
        c='#dfd6c4', r=0.08, m=0.0, cc0='tiles', tile=0.54, cc0_str=0.22,
        bump=0.46, bath_tile_4in=1.0,
    ),
    'vintage_tile_blush': P(
        c='#cca3a6', r=0.08, m=0.0, cc0='tiles', tile=0.42, cc0_str=0.16,
        bump=0.22,
    ),
    'mosaic_shower_floor': P(
        c='#d4cdc0', r=0.12, m=0.0, cc0='tiles', tile=0.36, cc0_str=0.26,
        bump=0.52, mosaic_hex=1.0,
    ),
    'emerald_zellige_tile': P(
        c='#2e5e50', r=0.09, m=0.0, cc0='tiles', tile=0.48, cc0_str=0.28,
        bump=0.46, zellige=1.0,
    ),
    'granite_counter_dark': P(
        c='#46484b', r=0.26, m=0.0, cc0='granite001b', tile=0.68, cc0_str=0.46,
        bump=0.22,
    ),
    'pullman_olive_vinyl': P(
        c='#8c8e54', r=0.56, m=0.0, cc0='fabric030', tile=0.30, cc0_str=0.26,
        bump=0.36, fabric_soft=0.35,
    ),
    'cognac_leather': P(
        c='#8b5130', r=0.46, m=0.0, cc0='fabric030', tile=0.34, cc0_str=0.30,
        bump=0.38, wear=0.20, wear_col='#a96b45',
    ),
    'cast_iron_grate': P(
        c='#2c2d30', r=0.68, m=0.0, cc0='concrete042a', tile=0.32, cc0_str=0.32,
        bump=0.62,
    ),
    'oven_dark_cavity': P(
        c='#25272b', r=0.34, m=0.0, cc0='metal009', tile=0.50, cc0_str=0.14,
        bump=0.14,
    ),
    'terracotta_pot': P(
        c='#a85c3d', r=0.72, m=0.0, cc0='clay_tiles', tile=0.46, cc0_str=0.38,
        bump=0.58, terracotta=1.0,
    ),
    'citrus_bark': P(
        c='#62503e', r=0.82, m=0.0, cc0='planks010', tile=0.36, cc0_str=0.44,
        linear_axis='y', bump=0.66,
    ),
    'citrus_leaf': P(
        c='#3e6432', r=0.36, m=0.0, cc0='leafy_grass', tile=0.38, cc0_str=0.38,
        bump=0.42, citrus_leaf=1.0,
    ),
    'meyer_lemon': P(
        c='#d5ae32', r=0.40, m=0.0, cc0='plaster02', tile=0.18, cc0_str=0.22,
        bump=0.54, lemon_peel=1.0,
    ),
    'plaque_enamel_mint': P(
        c='#6c9c8c', r=0.38, m=0.0, cc0='plaster02', tile=0.40, cc0_str=0.20,
        bump=0.34, plaque_1849=1.0,
    ),
    'pegboard_tan': P(
        c='#9f7d54', r=0.74, m=0.0, cc0='planks010', tile=0.45, cc0_str=0.30,
        bump=0.45, pegboard=1.0,
    ),
    'wine_bottle_green': P(
        c='#223b29', r=0.14, m=0.0, cc0='marble012', tile=0.40, cc0_str=0.10,
        bump=0.08,
    ),
    'detergent_teal': P(
        c='#3c7484', r=0.36, m=0.0, cc0='plaster02', tile=0.40, cc0_str=0.14,
        bump=0.14,
    ),
    'laundry_basket_weave': P(
        c='#c4ae8c', r=0.84, m=0.0, cc0='fabric030', tile=0.22, cc0_str=0.42,
        bump=0.74,
    ),

    # Bare Metals (tagged into dedicated `:brass`/`:chrome`/`:stainless`/`:metallic` glTF slots with metallicFactor = 1.0!)
    'cast_brass': P(
        c='#c69c4b', r=0.18, m=0.96, cc0='metal029', tile=0.34, cc0_str=0.24,
        bump=0.26, wear=0.30, wear_col='#e2c074', wear_metal=0.98, mat_slot='speakeasy:brass',
    ),
    'bar_brass': P(
        c='#c49848', r=0.16, m=0.96, cc0='metal029', tile=0.34, cc0_str=0.22,
        bump=0.22, wear=0.26, wear_col='#e0be72', wear_metal=0.98, mat_slot='bar_sink:brass',
    ),
    'pulls_brass': P(
        c='#c49a4e', r=0.18, m=0.96, cc0='metal029', tile=0.32, cc0_str=0.22,
        bump=0.22, wear=0.26, wear_col='#e0be74', wear_metal=0.98, mat_slot='pulls:brass',
    ),
    'plaque_brass': P(
        c='#be964a', r=0.20, m=0.95, cc0='metal029', tile=0.34, cc0_str=0.24,
        bump=0.24, wear=0.28, wear_col='#dcc076', wear_metal=0.98, mat_slot='plaque:brass',
    ),
    'polished_chrome': P(
        c='#d6dbdf', r=0.08, m=0.98, cc0='metal049a', tile=0.40, cc0_str=0.10,
        bump=0.08, wear=0.18, wear_col='#e8ecef', wear_metal=0.99, mat_slot='fixtures:chrome',
    ),
    'mirror_chrome': P(
        c='#f5f7f8', r=0.025, m=0.98, cc0=None, tile=0.60, cc0_str=0.0,
        bump=0.0, mirror_silver=1.0, mat_slot='mirror:chrome',
    ),
    'brushed_stainless': P(
        c='#c4cacf', r=0.22, m=0.96, cc0='metal049a', tile=0.42, cc0_str=0.22,
        bump=0.22, brushed_x=1.0, wear=0.22, wear_col='#dce1e6', wear_metal=0.98, mat_slot='sink:stainless',
    ),
    'range_stainless': P(
        c='#c3c9ce', r=0.21, m=0.96, cc0='metal049a', tile=0.44, cc0_str=0.22,
        bump=0.22, brushed_x=1.0, wear=0.22, wear_col='#dce1e6', wear_metal=0.98, mat_slot='range:stainless',
    ),
    'wrought_iron_dark': P(
        c='#34383d', r=0.34, m=0.90, cc0='metal009', tile=0.38, cc0_str=0.30,
        bump=0.42, wear=0.32, wear_col='#6a7078', wear_metal=0.95, mat_slot='iron:metallic',
    ),
    'garage_vise_metal': P(
        c='#4a525a', r=0.36, m=0.90, cc0='metal009', tile=0.38, cc0_str=0.30,
        bump=0.38, wear=0.30, wear_col='#808a94', wear_metal=0.95, mat_slot='vise:metallic',
    ),

    # Transparent / Frosted Glass (separate AlphaMode::Blend glTF materials activating `F_GLASS` Fresnel!)
    'shower_clear_glass': P(
        c='#d8eef0', r=0.06, m=0.0, mat_slot='shower_glass:clear-glass',
        glass=dict(rgba=(0.84, 0.93, 0.94, 0.22), roughness=0.06, double_sided=True),
    ),
    'sconce_milk_glass': P(
        c='#ede6d6', r=0.34, m=0.0, mat_slot='sconce_glass:frosted-glass',
        glass=dict(rgba=(0.90, 0.86, 0.78, 0.84), roughness=0.34, double_sided=False),
    ),
    'porthole_clear_glass': P(
        c='#94a8b0', r=0.06, m=0.0, mat_slot='porthole_glass:clear-glass',
        glass=dict(rgba=(0.42, 0.48, 0.52, 0.36), roughness=0.06, double_sided=False),
    ),
    'bar_crystal_glass': P(
        c='#e0eff2', r=0.05, m=0.0, mat_slot='bar_glass:clear-glass',
        glass=dict(rgba=(0.86, 0.94, 0.95, 0.26), roughness=0.05, double_sided=True),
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
    """1940s SF Sunset living-room sculpted fluted travertine limestone fireplace, handcrafted
    glazed emerald/ochre 4x4 zellige tile inset, dark forged-iron firebox grate with glowing
    orange-amber burning oak logs & live HDR embers (`hearth_embers:emissive`), brass fireplace
    tool set, stepped limestone mantel & organic arched brushed-brass mirror + ceramic vessels.
    Back wall sits at z = -0.22; front hearth projects to z = +0.34; faces +Z into the room."""
    # 1. Beveled honed travertine hearth slab (1.66 x 0.08 x 0.56 m)
    rounded_slab(m, (0.0, 0.04, 0.06), (1.66, 0.08, 0.56), 0.025, 'travertine_stone', segs_corner=2, bevel_y=0.008)
    # 2. Sculpted fluted travertine limestone surround pillars & stepped header around deep recessed firebox
    # Left & right fluted travertine cheeks (back z=-0.22 to front z=+0.10, width 0.36 each)
    box(m, (-0.58, 0.66, -0.06), (0.36, 1.16, 0.32), 'travertine_fluted')
    box(m, (0.58, 0.66, -0.06), (0.36, 1.16, 0.32), 'travertine_fluted')
    # Upper honed travertine frieze above firebox (y=0.82 to 1.24)
    box(m, (0.0, 1.03, -0.06), (0.80, 0.42, 0.32), 'travertine_stone')
    # Sculpted vertical travertine pilaster ribs framing the fluted cheeks
    for sx in (-0.72, -0.44, 0.44, 0.72):
        box(m, (sx, 0.65, 0.114), (0.052, 1.14, 0.028), 'travertine_stone')
    # Fine horizontal necking molding beneath mantel
    box(m, (0.0, 1.21, 0.116), (1.52, 0.048, 0.032), 'travertine_stone')
    # 3. Recessed handcrafted glazed emerald/ochre 4x4 zellige firebrick tile inset (non-overlapping!)
    box(m, (-0.425, 0.43, 0.068), (0.145, 0.70, 0.088), 'emerald_ochre_zellige')
    box(m, (0.425, 0.43, 0.068), (0.145, 0.70, 0.088), 'emerald_ochre_zellige')
    box(m, (0.0, 0.85, 0.068), (0.995, 0.145, 0.088), 'emerald_ochre_zellige')
    # Thin brass inner surround trim beading framing the zellige opening
    box(m, (-0.352, 0.43, 0.114), (0.014, 0.70, 0.016), 'brushed_brass')
    box(m, (0.352, 0.43, 0.114), (0.014, 0.70, 0.016), 'brushed_brass')
    box(m, (0.0, 0.780, 0.114), (0.718, 0.014, 0.016), 'brushed_brass')
    # 4. Deep recessed dark soot firebox cavity (back, side walls, top — recessed cleanly behind tile face)
    box(m, (0.0, 0.43, -0.19), (0.74, 0.70, 0.05), 'firebox_soot')
    box(m, (-0.355, 0.43, -0.075), (0.035, 0.70, 0.19), 'firebox_soot')
    box(m, (0.355, 0.43, -0.075), (0.035, 0.70, 0.19), 'firebox_soot')
    box(m, (0.0, 0.775, -0.075), (0.74, 0.035, 0.19), 'firebox_soot')
    # 5. Dark forged-iron firebox grate with upturned andiron bars + glowing oak logs & live HDR embers
    for gx in (-0.24, -0.16, -0.08, 0.0, 0.08, 0.16, 0.24):
        box(m, (gx, 0.145, -0.04), (0.016, 0.018, 0.21), 'dark_iron')
        # Upturned forged front retaining tine
        box(m, (gx, 0.175, 0.065), (0.015, 0.068, 0.016), 'dark_iron')
    for gz in (-0.12, 0.04):
        box(m, (0.0, 0.125, gz), (0.54, 0.022, 0.022), 'dark_iron')
    for gx in (-0.24, 0.24):
        for gz in (-0.12, 0.04):
            box(m, (gx, 0.10, gz), (0.022, 0.05, 0.022), 'dark_iron')
    # Bed of live glowing orange-amber HDR embers (`hearth_embers:emissive`) beneath & between logs
    rounded_slab(m, (0.0, 0.162, -0.035), (0.44, 0.042, 0.17), 0.05, 'hearth_embers', segs_corner=2, bevel_y=0.010)
    for ex, ey, ez, er in [
        (-0.15, 0.195, -0.02, 0.034), (-0.05, 0.215, -0.04, 0.040),
        (0.06, 0.210, -0.02, 0.038), (0.15, 0.190, -0.05, 0.032),
        (0.0, 0.255, -0.03, 0.032), (-0.09, 0.240, 0.01, 0.028),
    ]:
        lathe(m, [(0.001, 0.0), (er, er * 0.45), (er * 0.72, er * 0.95), (0.001, er * 1.15)], 8, 'hearth_embers', at=(ex, ey, ez))
    # 4 rustic stacked burning oak logs resting on the grate & embers
    cyl(m, (-0.24, 0.205, -0.06), (0.24, 0.210, -0.04), 0.042, 0.038, 9, 'firewood_bark')
    cyl(m, (-0.22, 0.200, 0.02), (0.23, 0.205, 0.03), 0.038, 0.041, 9, 'firewood_split')
    cyl(m, (-0.20, 0.275, -0.02), (0.21, 0.280, 0.00), 0.036, 0.034, 9, 'firewood_bark')
    cyl(m, (-0.14, 0.250, -0.09), (0.16, 0.310, 0.02), 0.030, 0.026, 8, 'firewood_split')
    # 5b. Sculpted brushed-brass fireplace tool set standing neatly on the right side of the hearth!
    tx, tz = 0.64, 0.19
    # Heavy circular stepped brass base + vertical stand shaft + top finial loop
    lathe(m, [(0.088, 0.0), (0.088, 0.014), (0.072, 0.026), (0.022, 0.036)], 14, 'brushed_brass', at=(tx, 0.080, tz))
    cyl(m, (tx, 0.112, tz), (tx, 0.735, tz), 0.0085, 0.0075, 8, 'brushed_brass')
    lathe(m, [(0.001, 0.0), (0.018, 0.014), (0.014, 0.034), (0.001, 0.046)], 8, 'brushed_brass', at=(tx, 0.735, tz))
    # Crossbar hanger + 3 hanging tools (poker, shovel, tongs)
    cyl(m, (tx - 0.058, 0.685, tz), (tx + 0.058, 0.685, tz), 0.0055, 0.0055, 6, 'brushed_brass')
    # Poker (left)
    cyl(m, (tx - 0.046, 0.12, tz + 0.015), (tx - 0.046, 0.685, tz + 0.015), 0.0045, 0.0045, 6, 'brushed_brass')
    lathe(m, [(0.009, 0.0), (0.011, 0.045), (0.008, 0.090)], 8, 'brushed_brass', at=(tx - 0.046, 0.595, tz + 0.015))
    box(m, (tx - 0.046, 0.135, tz + 0.032), (0.008, 0.008, 0.036), 'dark_iron')
    # Shovel (center-front)
    cyl(m, (tx, 0.18, tz + 0.036), (tx, 0.685, tz + 0.036), 0.0045, 0.0045, 6, 'brushed_brass')
    lathe(m, [(0.009, 0.0), (0.011, 0.045), (0.008, 0.090)], 8, 'brushed_brass', at=(tx, 0.595, tz + 0.036))
    box(m, (tx, 0.135, tz + 0.036), (0.064, 0.095, 0.008), 'dark_iron')
    # Tongs (right)
    cyl(m, (tx + 0.046, 0.12, tz + 0.015), (tx + 0.046, 0.685, tz + 0.015), 0.0045, 0.0045, 6, 'brushed_brass')
    lathe(m, [(0.009, 0.0), (0.011, 0.045), (0.008, 0.090)], 8, 'brushed_brass', at=(tx + 0.046, 0.595, tz + 0.015))
    # 6. Stepped sculpted travertine limestone mantel shelf (y = 1.24 .. 1.35)
    rounded_slab(m, (0.0, 1.255, -0.03), (1.58, 0.05, 0.38), 0.018, 'travertine_stone', segs_corner=2, bevel_y=0.006)
    rounded_slab(m, (0.0, 1.315, -0.01), (1.66, 0.068, 0.43), 0.022, 'travertine_stone', segs_corner=2, bevel_y=0.008)
    # 7. Upper chimney breast rising cleanly above mantel to y = 2.48 m (subtle warm limestone plaster)
    box(m, (0.0, 1.92, -0.09), (1.46, 1.14, 0.26), 'sunset_plaster')
    # 8. Sculpted organic arch-top brushed-brass mirror mounted centered above mantel (y = 1.44..2.32)
    arch_pts = []
    mw, mh_rect, m_rad = 0.40, 0.48, 0.40
    arch_pts.append((-mw, 0.0))
    arch_pts.append((mw, 0.0))
    for i in range(13):
        a = PI * i / 12.0
        arch_pts.append((m_rad * math.cos(a), mh_rect + m_rad * math.sin(a)))
    y_m0 = 1.43
    z_m0 = 0.042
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
    lathe(m, [
        (0.042, 0.0), (0.044, 0.012), (0.014, 0.026), (0.010, 0.13), (0.022, 0.15), (0.016, 0.155),
    ], 10, 'brushed_brass', at=(0.56, 1.348, 0.07))
    cyl(m, (0.56, 1.498, 0.07), (0.56, 1.65, 0.07), 0.011, 0.010, 8, 'ceramic_cream')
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
    # 3. Three individually crowned deep seat cushions (seat height = 0.44 m!) + crisp stitched welt piping
    for idx, cx in enumerate((-0.62, 0.0, 0.62)):
        cushion(m, (cx, 0.365, 0.06), (0.615, 0.165, 0.72), 'boucle_cream', crown=0.024, pinch=0.16, seed=10 + idx)
        # Top-front & side stitched welt piping seam outlining each seat cushion
        hx_p, hz_p, yp = 0.292, 0.342, 0.442
        tube_path(m, [
            (cx - hx_p, yp, 0.06 - hz_p), (cx - hx_p, yp, 0.06 + hz_p),
            (cx + hx_p, yp, 0.06 + hz_p), (cx + hx_p, yp, 0.06 - hz_p),
        ], [0.0065] * 4, 6, 'boucle_piping')
        tube_path(m, [
            (cx - hx_p, 0.292, 0.06 + hz_p), (cx + hx_p, 0.292, 0.06 + hz_p),
        ], [0.0065, 0.0065], 6, 'boucle_piping')
    # 4. Three softly reclined plush back cushions + stitched perimeter piping
    q_back = Quaternion((1, 0, 0), math.radians(-14.0))
    for idx, cx in enumerate((-0.61, 0.0, 0.61)):
        cushion(m, (cx, 0.62, -0.18), (0.61, 0.42, 0.20), 'boucle_cream', crown=0.030, pinch=0.18, q=q_back, seed=20 + idx)
        tube_path(m, [
            (cx - 0.290, 0.45, -0.095), (cx - 0.290, 0.805, -0.185),
            (cx + 0.290, 0.805, -0.185), (cx + 0.290, 0.45, -0.095),
        ], [0.0065] * 4, 6, 'boucle_piping')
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
    # 6. Four angled organic throw pillows (patterned terracotta geometric & ochre woven stripe!)
    q_p1 = Euler((math.radians(-16), math.radians(26), math.radians(-8)), 'XYZ').to_quaternion()
    throw_pillow(m, (-0.76, 0.58, -0.05), (0.43, 0.41, 0.16), 'pillow_terracotta_geo', q=q_p1, seed=1)
    q_p1b = Euler((math.radians(-12), math.radians(14), math.radians(-5)), 'XYZ').to_quaternion()
    throw_pillow(m, (-0.48, 0.54, 0.02), (0.35, 0.31, 0.13), 'pillow_ochre_stripe', q=q_p1b, seed=4)
    q_p2 = Euler((math.radians(-18), math.radians(-28), math.radians(6)), 'XYZ').to_quaternion()
    throw_pillow(m, (0.76, 0.58, -0.04), (0.43, 0.41, 0.16), 'pillow_ochre_stripe', q=q_p2, seed=2)
    q_p3 = Euler((math.radians(-12), math.radians(-14), math.radians(4)), 'XYZ').to_quaternion()
    throw_pillow(m, (0.50, 0.54, 0.02), (0.37, 0.33, 0.14), 'pillow_terracotta_geo', q=q_p3, seed=3)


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
    # 4. Styled tabletop vignette: honed travertine espresso tray + espresso cup & saucer + candle + 3 stacked art books
    lathe(m, [
        (0.155, 0.0), (0.180, 0.007), (0.184, 0.028), (0.168, 0.030), (0.162, 0.013), (0.0, 0.013),
    ], 18, 'travertine_stone', at=(-0.27, 0.420, 0.03))
    # Espresso saucer & ceramic demitasse cup inside travertine tray
    lathe(m, [(0.044, 0.0), (0.062, 0.010), (0.058, 0.013), (0.036, 0.005), (0.0, 0.005)], 14, 'ceramic_cream', at=(-0.20, 0.433, 0.08))
    lathe(m, [(0.024, 0.0), (0.031, 0.020), (0.034, 0.058), (0.029, 0.060), (0.026, 0.024), (0.0, 0.024)], 14, 'ceramic_charcoal', at=(-0.20, 0.438, 0.08))
    cyl(m, (-0.165, 0.443, 0.095), (-0.130, 0.445, 0.112), 0.003, 0.005, 6, 'brushed_brass')
    # Amber glass candle inside tray
    lathe(m, [
        (0.036, 0.0), (0.040, 0.008), (0.040, 0.095), (0.034, 0.098), (0.030, 0.082),
    ], 12, 'amber_candle', at=(-0.34, 0.433, -0.02))
    # Ribbed terracotta ceramic bud vase inside tray
    lathe(m, [
        (0.034, 0.0), (0.052, 0.035), (0.056, 0.095), (0.038, 0.135), (0.042, 0.148), (0.030, 0.148),
    ], 14, 'ceramic_terracotta', at=(-0.24, 0.433, -0.05))
    # Three stacked linen hardcover art books on right half (slight natural rotation!)
    q_b1 = Quaternion((0, 1, 0), math.radians(-8.0))
    box(m, (0.24, 0.436, -0.01), (0.33, 0.032, 0.25), 'book_navy', q=q_b1)
    box(m, (0.242, 0.436, -0.008), (0.316, 0.024, 0.236), 'book_pages', q=q_b1)
    q_b2 = Quaternion((0, 1, 0), math.radians(5.0))
    box(m, (0.23, 0.466, -0.01), (0.28, 0.028, 0.21), 'book_terracotta', q=q_b2)
    box(m, (0.232, 0.466, -0.008), (0.266, 0.021, 0.196), 'book_pages', q=q_b2)
    q_b3 = Quaternion((0, 1, 0), math.radians(-3.0))
    box(m, (0.24, 0.492, 0.00), (0.22, 0.024, 0.17), 'book_olive', q=q_b3)
    # Small brass decorative sphere on top of books
    lathe(m, [
        (0.001, 0.0), (0.026, 0.012), (0.034, 0.032), (0.026, 0.052), (0.001, 0.064),
    ], 10, 'brushed_brass', at=(0.24, 0.504, 0.0))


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


# ============================================================================ Architectural sculpting helpers (Doelger 14)

def beveled_panel_door(m, center, width, height, thick, paint, rail=0.055, recess=0.009, face_z=1):
    """Raised/recessed paneled wood cabinet or entry door front (outer frame rails + recessed inner panel)."""
    cx, cy, cz = center
    # Solid backing slab slightly thinner so front recess reads cleanly with Cycles AO
    core_t = max(thick - recess, 0.008)
    z_core = cz - face_z * (recess * 0.5)
    box(m, (cx, cy, z_core), (width, height, core_t), paint)
    # Four perimeter stiles & rails standing proud on `face_z`
    z_fr = cz + face_z * (thick * 0.5 - recess * 0.5)
    rw = min(rail, width * 0.28, height * 0.28)
    box(m, (cx - width * 0.5 + rw * 0.5, cy, z_fr), (rw, height, recess), paint)
    box(m, (cx + width * 0.5 - rw * 0.5, cy, z_fr), (rw, height, recess), paint)
    in_w = max(width - 2.0 * rw, 0.02)
    box(m, (cx, cy + height * 0.5 - rw * 0.5, z_fr), (in_w, rw, recess), paint)
    box(m, (cx, cy - height * 0.5 + rw * 0.5, z_fr), (in_w, rw, recess), paint)
    # Beveled inner raised panel floating subtly inside the recess
    in_h = max(height - 2.0 * rw, 0.02)
    if in_w > 0.06 and in_h > 0.06:
        z_in = cz + face_z * (thick * 0.5 - recess * 0.72)
        box(m, (cx, cy, z_in), (in_w - 0.024, in_h - 0.024, recess * 0.52), paint)


def hollow_rect_basin(m, center, sx, sz, depth, wall_t, paint, divider=False):
    """Genuinely recessed hollow rectangular sink basin with top rim flange & sloped floor."""
    cx, y_top, cz = center
    wt = wall_t
    # Outer skirt walls + interior basin walls as 4 solid surrounding strips + floor
    box(m, (cx, y_top - depth * 0.5, cz - sz * 0.5 + wt * 0.5), (sx, depth, wt), paint)
    box(m, (cx, y_top - depth * 0.5, cz + sz * 0.5 - wt * 0.5), (sx, depth, wt), paint)
    box(m, (cx - sx * 0.5 + wt * 0.5, y_top - depth * 0.5, cz), (wt, depth, sz - 2 * wt), paint)
    box(m, (cx + sx * 0.5 - wt * 0.5, y_top - depth * 0.5, cz), (wt, depth, sz - 2 * wt), paint)
    box(m, (cx, y_top - depth + wt * 0.5, cz), (sx - 2 * wt, wt, sz - 2 * wt), paint)
    if divider:
        box(m, (cx, y_top - depth * 0.52, cz), (wt * 1.4, depth * 0.88, sz - 2 * wt), paint)


def hollow_oval_basin(m, center, rx_out, rz_out, depth, rim_w, paint, segs=20, slope_left=0.0):
    """Smooth lofted concave oval/stadium porcelain sink or soaking tub basin with rolled rim."""
    cx, y_top, cz = center
    rx_in = max(rx_out - rim_w, 0.04)
    rz_in = max(rz_out - rim_w, 0.04)
    # 7 cross-section rings from outer bottom -> outer rim -> rolled lip -> inner curved bowl -> flat floor center
    prof = [
        (rx_out * 0.92, rz_out * 0.92, -depth, 0.0),
        (rx_out,        rz_out,        -0.028, 0.0),
        (rx_out * 0.99, rz_out * 0.99,  0.000, 0.0),
        (rx_in * 1.03,  rz_in * 1.03,   0.002, 0.0),
        (rx_in,         rz_in,         -0.032, 0.0),
        (rx_in * 0.84,  rz_in * 0.80,  -depth * 0.78, slope_left),
        (rx_in * 0.68,  rz_in * 0.62,  -depth + 0.022, slope_left * 1.25),
    ]
    rings, centres = [], []
    for (ax, az, dy, sl) in prof:
        ring = []
        for s in range(segs):
            a = TAU * s / segs
            ca, sa = math.cos(a), math.sin(a)
            # Superellipse (0.72) gives authentic oval-stadium basin shape!
            px = math.copysign(abs(ca) ** 0.74, ca) * ax
            pz = math.copysign(abs(sa) ** 0.74, sa) * az
            if sl > 0.0 and px < 0.0:
                px += sl * abs(px / max(ax, 1e-4))
            ring.append(m.vert((cx + px, y_top + dy, cz + pz)))
        rings.append(ring)
        centres.append((cx, y_top + dy, cz))
    _bridge(m, rings, centres, paint)
    fi_b = len(m.f)
    m.face(rings[0], paint)
    m.orient_cap(fi_b, (0, -1, 0))
    fi_in = len(m.f)
    m.face(rings[-1], paint)
    m.orient_cap(fi_in, (0, 1, 0))


def curved_faucet(m, base_pos, height, reach, paint, dir_z=1.0, radius=0.011, cross_handles=True):
    """High-arc swept gooseneck faucet with escutcheon base, aerator tip & twin cross handles."""
    bx, by, bz = base_pos
    # Deck escutcheon collar
    lathe(m, [(radius * 2.1, 0.0), (radius * 1.9, 0.012), (radius * 1.3, 0.028)], 10, paint, at=(bx, by, bz))
    pts = []
    n = 11
    for i in range(n + 1):
        t = i / n
        if t < 0.45:
            u = t / 0.45
            pts.append((bx, by + 0.015 + u * (height - reach * 0.55), bz))
        else:
            u = (t - 0.45) / 0.55
            ang = PI * u
            yy = by + (height - reach * 0.55) + reach * 0.52 * math.sin(ang)
            zz = bz + dir_z * reach * 0.5 * (1.0 - math.cos(ang))
            pts.append((bx, yy, zz))
    tube_path(m, pts, [radius] * len(pts), 8, paint)
    # Aerator collar at tip
    tip = pts[-1]
    cyl(m, tip, (tip[0], tip[1] - 0.018, tip[2]), radius * 1.25, radius * 1.15, 8, paint)
    if cross_handles:
        for sx in (-0.095, 0.095):
            hx = bx + sx
            lathe(m, [(0.022, 0.0), (0.018, 0.018), (0.011, 0.048)], 8, paint, at=(hx, by, bz))
            cyl(m, (hx - 0.032, by + 0.044, bz), (hx + 0.032, by + 0.044, bz), 0.006, 0.006, 6, paint)
            cyl(m, (hx, by + 0.044, bz - 0.028), (hx, by + 0.044, bz + 0.028), 0.006, 0.006, 6, paint)


def scroll_volute(m, cx, cy, cz, rx, ry, a0, a1, r_tube, paint, segs=12, spiral=0.0):
    """Smooth forged wrought-iron C-scroll or spiral volute in the XY plane at z = cz."""
    pts = []
    for i in range(segs + 1):
        t = i / segs
        a = a0 + (a1 - a0) * t
        s = 1.0 - spiral * t
        pts.append((cx + rx * s * math.cos(a), cy + ry * s * math.sin(a), cz))
    tube_path(m, pts, [r_tube] * len(pts), 6, paint)


def scalloped_valance_strip(m, p0, p1, y_top, h_min, h_max, thick, n_scallops, paint, normal_axis='z'):
    """1940s Doelger scalloped wooden soffit valance board along a line from p0 to p1."""
    x0, z0 = p0
    x1, z1 = p1
    segs = max(n_scallops * 6, 12)
    ht = thick * 0.5
    dx, dz = (0.0, ht) if normal_axis == 'z' else (ht, 0.0)
    rings, centres = [], []
    for i in range(segs + 1):
        t = i / segs
        xx = x0 + (x1 - x0) * t
        zz = z0 + (z1 - z0) * t
        wave = abs(math.sin(t * n_scallops * PI))
        yb = y_top - (h_min + (h_max - h_min) * (wave ** 0.72))
        ring = [
            m.vert((xx - dx, yb, zz - dz)),
            m.vert((xx + dx, yb, zz + dz)),
            m.vert((xx + dx, y_top, zz + dz)),
            m.vert((xx - dx, y_top, zz - dz)),
        ]
        rings.append(ring)
        centres.append((xx, 0.5 * (yb + y_top), zz))
    _bridge(m, rings, centres, paint)
    fi0 = len(m.f)
    m.face(rings[0], paint)
    m.orient_cap(fi0, (x0 - x1, 0, z0 - z1))
    fi1 = len(m.f)
    m.face(rings[-1], paint)
    m.orient_cap(fi1, (x1 - x0, 0, z1 - z0))


# ============================================================================ 14 New 1940s SF Doelger Blueprint Heroes

def build_doelger_kitchen_u_counters(m):
    """1940s SF Doelger Daylight U-Kitchen counter assembly (2.90 x 2.24 x 1.66 m, fits 4.00 x 1.73 m kitchen):
    4\" glazed cream tile counters & backsplash, recessed double-basin undermount `:stainless` sink & `:chrome`
    gooseneck faucet centered under Center Patio window, paneled warm-oak Doelger cabinets w/ `:brass` pulls,
    dishwasher panel, and upper wall cabinets leaving the window open to sunlight.
    Floor center (0, 0, 0); sink/patio-window wall flush at z = -0.83; faces +Z into kitchen aisle."""
    y_cnt = 0.91
    # 1. Main Back Run (z = -0.83..-0.31, x = -1.45..+1.45): toe-kick + oak carcass + paneled doors/drawers
    box(m, (0.0, 0.045, -0.59), (2.88, 0.09, 0.44), 'doelger_cabinet_oak')
    # Split base carcass cleanly around sink recess (x = -0.86..-0.04) so sink bowls never clip!
    box(m, (-1.155, 0.48, -0.57), (0.59, 0.78, 0.50), 'doelger_cabinet_oak')
    box(m, (-0.45, 0.36, -0.57), (0.82, 0.54, 0.50), 'doelger_cabinet_oak')  # lower cabinet under sink bowls
    box(m, (-0.45, 0.78, -0.335), (0.82, 0.24, 0.03), 'doelger_cabinet_oak')  # false sink-front apron
    box(m, (0.705, 0.48, -0.57), (1.49, 0.78, 0.50), 'doelger_cabinet_oak')
    # Under-sink double paneled doors (x = -0.84..-0.06)
    for sx in (-0.64, -0.26):
        beveled_panel_door(m, (sx, 0.43, -0.312), 0.36, 0.62, 0.022, 'doelger_cabinet_oak', rail=0.045)
        px = sx + (0.12 if sx < -0.45 else -0.12)
        cyl(m, (px, 0.62, -0.292), (px, 0.70, -0.292), 0.005, 0.005, 6, 'pulls_brass')
    # 4-drawer bank at left-back corner (x = -1.16)
    for dy in (0.20, 0.38, 0.56, 0.74):
        rounded_slab(m, (-1.16, dy, -0.312), (0.48, 0.155, 0.022), 0.006, 'doelger_cabinet_oak', segs_corner=1, bevel_y=0.004)
        cyl(m, (-1.21, dy, -0.292), (-1.11, dy, -0.292), 0.005, 0.005, 6, 'pulls_brass')
    # Integrated Dishwasher Front Panel right of sink (x = +0.28, matching int_07!)
    rounded_slab(m, (0.28, 0.49, -0.312), (0.58, 0.76, 0.026), 0.008, 'enamel_appliance_cream', segs_corner=2, bevel_y=0.005)
    box(m, (0.28, 0.815, -0.296), (0.54, 0.075, 0.012), 'brushed_stainless')
    cyl(m, (0.08, 0.75, -0.282), (0.48, 0.75, -0.282), 0.008, 0.008, 6, 'brushed_stainless')
    # Right-back base cabinet doors (x = +0.76)
    beveled_panel_door(m, (0.76, 0.43, -0.312), 0.34, 0.62, 0.022, 'doelger_cabinet_oak', rail=0.045)
    cyl(m, (0.64, 0.62, -0.292), (0.64, 0.70, -0.292), 0.005, 0.005, 6, 'pulls_brass')

    # 2. Glazed 4" Square Tile Countertop framing the Recessed Undermount Double-Basin Sink (zero overlap!)
    # Left of sink (x = -1.45..-0.85), Right of sink (x = -0.05..+1.45), Rear strip & Front lip of sink
    rounded_slab(m, (-1.15, y_cnt - 0.02, -0.57), (0.60, 0.042, 0.54), 0.010, 'vintage_tile_cream', segs_corner=2, bevel_y=0.007)
    rounded_slab(m, (0.70, y_cnt - 0.02, -0.57), (1.50, 0.042, 0.54), 0.010, 'vintage_tile_cream', segs_corner=2, bevel_y=0.007)
    box(m, (-0.45, y_cnt - 0.02, -0.795), (0.82, 0.042, 0.09), 'vintage_tile_cream')
    box(m, (-0.45, y_cnt - 0.02, -0.345), (0.82, 0.042, 0.09), 'vintage_tile_cream')
    # Undermount Double-Basin Brushed Stainless Sink + Drains + High-Arc Chrome Gooseneck Faucet
    hollow_rect_basin(m, (-0.45, y_cnt - 0.015, -0.57), 0.78, 0.39, 0.21, 0.014, 'brushed_stainless', divider=True)
    for dx in (-0.64, -0.26):
        lathe(m, [(0.042, 0.0), (0.042, 0.006), (0.026, 0.008)], 10, 'polished_chrome', at=(dx, y_cnt - 0.215, -0.57))
    curved_faucet(m, (-0.45, y_cnt + 0.001, -0.78), height=0.31, reach=0.21, paint='polished_chrome', dir_z=1.0, radius=0.010)
    # Chrome side sprayer & soap dispenser
    cyl(m, (-0.24, y_cnt, -0.78), (-0.24, y_cnt + 0.06, -0.78), 0.012, 0.010, 8, 'polished_chrome')
    lathe(m, [(0.014, 0.0), (0.012, 0.055), (0.008, 0.070)], 8, 'polished_chrome', at=(-0.66, y_cnt, -0.78))

    # 3. Left Continuous L-Wing (x = -1.45..-0.93, z = -0.30..+0.83)
    box(m, (-1.21, 0.045, 0.26), (0.44, 0.09, 1.12), 'doelger_cabinet_oak')
    box(m, (-1.19, 0.48, 0.265), (0.50, 0.78, 1.13), 'doelger_cabinet_oak')
    rounded_slab(m, (-1.18, y_cnt - 0.02, 0.27), (0.54, 0.042, 1.14), 0.010, 'vintage_tile_cream', segs_corner=2, bevel_y=0.007)
    for dz in (0.04, 0.54):
        mk = m.mark()
        beveled_panel_door(m, (0.0, 0.43, 0.0), 0.44, 0.62, 0.022, 'doelger_cabinet_oak', rail=0.045)
        cyl(m, (-0.16, 0.62, 0.020), (-0.16, 0.70, 0.020), 0.005, 0.005, 6, 'pulls_brass')
        m.place(mk, at=(-0.932, 0.0, dz), q=Quaternion((0, 1, 0), PI * 0.5))

    # 4. Right Short Nook-Divider Return Wing (x = +0.93..+1.45, z = -0.30..+0.26)
    box(m, (1.19, 0.045, -0.02), (0.48, 0.09, 0.54), 'doelger_cabinet_oak')
    box(m, (1.19, 0.48, -0.02), (0.50, 0.78, 0.56), 'doelger_cabinet_oak')
    rounded_slab(m, (1.18, y_cnt - 0.02, -0.01), (0.54, 0.042, 0.58), 0.010, 'vintage_tile_cream', segs_corner=2, bevel_y=0.007)
    mk_r = m.mark()
    beveled_panel_door(m, (0.0, 0.43, 0.0), 0.44, 0.62, 0.022, 'doelger_cabinet_oak', rail=0.045)
    cyl(m, (0.16, 0.62, 0.020), (0.16, 0.70, 0.020), 0.005, 0.005, 6, 'pulls_brass')
    m.place(mk_r, at=(0.932, 0.0, -0.02), q=Quaternion((0, 1, 0), -PI * 0.5))

    # 5. Glazed 4" Square Tile Backsplash (low curb under Center Patio window, full height under upper cabinets!)
    box(m, (-0.20, 1.00, -0.818), (1.55, 0.18, 0.024), 'vintage_tile_cream')  # low sill backsplash under window
    box(m, (-1.21, 1.155, -0.818), (0.48, 0.49, 0.024), 'vintage_tile_cream')
    box(m, (1.01, 1.155, -0.818), (0.88, 0.49, 0.024), 'vintage_tile_cream')
    box(m, (-1.438, 1.155, 0.0), (0.024, 0.49, 1.66), 'vintage_tile_cream')

    # 6. Paneled Warm-Oak Upper Wall Cabinets + Crown Molding (left wall + right back wall; window center OPEN!)
    # Left upper cabinet bank (x = -1.45..-1.12, z = -0.82..+0.80, y = 1.40..2.22)
    box(m, (-1.285, 1.81, -0.01), (0.32, 0.80, 1.60), 'doelger_cabinet_oak')
    rounded_slab(m, (-1.275, 2.222, -0.01), (0.35, 0.036, 1.64), 0.008, 'doelger_cabinet_oak', segs_corner=1, bevel_y=0.006)
    for uz in (-0.54, -0.14, 0.26, 0.62):
        mk_u = m.mark()
        beveled_panel_door(m, (0.0, 1.81, 0.0), 0.36, 0.74, 0.022, 'doelger_cabinet_oak', rail=0.042)
        cyl(m, (0.12, 1.54, 0.020), (0.12, 1.62, 0.020), 0.005, 0.005, 6, 'pulls_brass')
        m.place(mk_u, at=(-1.118, 0.0, uz), q=Quaternion((0, 1, 0), PI * 0.5))
    # Right back upper cabinet bank (x = +0.58..+1.45, z = -0.82..-0.49, y = 1.40..2.22)
    box(m, (1.015, 1.81, -0.66), (0.86, 0.80, 0.32), 'doelger_cabinet_oak')
    rounded_slab(m, (1.015, 2.222, -0.65), (0.88, 0.036, 0.35), 0.008, 'doelger_cabinet_oak', segs_corner=1, bevel_y=0.006)
    for ux in (0.79, 1.24):
        beveled_panel_door(m, (ux, 1.81, -0.492), 0.40, 0.74, 0.022, 'doelger_cabinet_oak', rail=0.042)
        px = ux + (0.14 if ux < 1.0 else -0.14)
        cyl(m, (px, 1.54, -0.472), (px, 1.62, -0.472), 0.005, 0.005, 6, 'pulls_brass')

    # 7. Countertop culinary accents (stoneware canisters + cutting board)
    lathe(m, [(0.055, 0.0), (0.062, 0.015), (0.062, 0.16), (0.052, 0.17), (0.056, 0.195), (0.0, 0.198)], 12, 'ceramic_cream', at=(-1.28, y_cnt, 0.42))
    lathe(m, [(0.048, 0.0), (0.052, 0.012), (0.052, 0.12), (0.044, 0.13), (0.048, 0.15), (0.0, 0.152)], 12, 'ceramic_sage', at=(-1.24, y_cnt, 0.56))
    rounded_slab(m, (-1.18, y_cnt + 0.012, 0.05), (0.28, 0.022, 0.38), 0.016, 'warm_oak', segs_corner=2, bevel_y=0.004)


def build_doelger_gas_range_hood(m):
    """30\" 4-burner brushed stainless gas range with cast-iron grates, knurled chrome knobs,
    oven window, broiler drawer, ceramic tile splash & matching wall-mounted stainless vent hood.
    Floor center (0, 0, 0); back flush at z = -0.33; front faces +Z."""
    # 1. Leveling feet & brushed stainless range chassis (0.76 x 0.91 x 0.64 m)
    for sx in (-0.33, 0.33):
        for sz in (-0.26, 0.24):
            cyl(m, (sx, 0.0, sz), (sx, 0.045, sz), 0.022, 0.022, 8, 'cast_iron_grate')
    box(m, (0.0, 0.475, -0.02), (0.76, 0.86, 0.62), 'range_stainless')
    # Lower broiler drawer + stainless tubular handle
    rounded_slab(m, (0.0, 0.155, 0.302), (0.72, 0.165, 0.028), 0.008, 'range_stainless', segs_corner=2, bevel_y=0.005)
    cyl(m, (-0.28, 0.20, 0.342), (0.28, 0.20, 0.342), 0.009, 0.009, 8, 'range_stainless')
    for sx in (-0.26, 0.26):
        cyl(m, (sx, 0.20, 0.312), (sx, 0.20, 0.342), 0.007, 0.007, 6, 'polished_chrome')
    # Oven door with recessed dark viewing window + heavy pro tubular handle
    rounded_slab(m, (0.0, 0.505, 0.302), (0.72, 0.48, 0.032), 0.010, 'range_stainless', segs_corner=2, bevel_y=0.006)
    box(m, (0.0, 0.495, 0.316), (0.50, 0.27, 0.012), 'oven_dark_cavity')
    # Oven window brushed trim bezel
    for sy in (0.355, 0.635):
        box(m, (0.0, sy, 0.320), (0.52, 0.016, 0.012), 'polished_chrome')
    cyl(m, (-0.30, 0.69, 0.356), (0.30, 0.69, 0.356), 0.012, 0.012, 10, 'range_stainless')
    for sx in (-0.27, 0.27):
        cyl(m, (sx, 0.69, 0.315), (sx, 0.69, 0.356), 0.010, 0.010, 8, 'polished_chrome')
    # Beveled front control bullnose fascia + 5 knurled chrome burner/oven knobs
    rounded_slab(m, (0.0, 0.835, 0.308), (0.756, 0.135, 0.044), 0.010, 'range_stainless', segs_corner=2, bevel_y=0.006)
    for kx in (-0.27, -0.14, 0.0, 0.14, 0.27):
        lathe(m, [(0.026, 0.0), (0.024, 0.008), (0.020, 0.012), (0.021, 0.036), (0.017, 0.040)], 10, 'polished_chrome', at=(kx, 0.835, 0.328), axis=(0, 0, 1))
        box(m, (kx, 0.835, 0.366), (0.008, 0.032, 0.008), 'cast_iron_grate')
    # 2. Recessed dark enameled cooktop deck + 4 sealed gas burners + cast-iron continuous grates
    box(m, (0.0, 0.908, -0.02), (0.72, 0.016, 0.56), 'oven_dark_cavity')
    for bx in (-0.19, 0.19):
        for bz in (-0.14, 0.13):
            # Burner base & brass/iron cap
            lathe(m, [(0.048, 0.0), (0.044, 0.016), (0.052, 0.020), (0.048, 0.026)], 12, 'cast_iron_grate', at=(bx, 0.916, bz))
        # Continuous heavy cast-iron grate frame per side (left & right pair)
        for gz in (-0.25, 0.0, 0.25):
            box(m, (bx, 0.946, gz), (0.31, 0.014, 0.014), 'cast_iron_grate')
        for gx in (bx - 0.15, bx, bx + 0.15):
            box(m, (gx, 0.946, 0.0), (0.014, 0.014, 0.51), 'cast_iron_grate')
        for bz in (-0.14, 0.13):
            for ang in (0.785, -0.785):
                q_g = Quaternion((0, 1, 0), ang)
                box(m, (bx, 0.948, bz), (0.19, 0.012, 0.010), 'cast_iron_grate', q=q_g)
    # Stainless rear riser
    box(m, (0.0, 0.985, -0.305), (0.76, 0.15, 0.05), 'range_stainless')
    # 3. Glazed ceramic tile backsplash behind range (y = 1.05..1.68)
    box(m, (0.0, 1.365, -0.318), (0.76, 0.64, 0.024), 'vintage_tile_cream')
    # 4. Matching wall-mounted tapered brushed-stainless range vent hood (y = 1.66..2.24)
    # Lower canopy skirt
    box(m, (0.0, 1.71, -0.08), (0.76, 0.10, 0.50), 'range_stainless')
    # Tapered pyramid hood loft (y = 1.76 -> 1.94)
    r_bot = [m.vert(p) for p in [(-0.38, 1.76, -0.33), (0.38, 1.76, -0.33), (0.38, 1.76, 0.17), (-0.38, 1.76, 0.17)]]
    r_top = [m.vert(p) for p in [(-0.15, 1.95, -0.33), (0.15, 1.95, -0.33), (0.15, 1.95, -0.05), (-0.15, 1.95, -0.05)]]
    _bridge(m, [r_bot, r_top], [(0.0, 1.76, -0.08), (0.0, 1.95, -0.19)], 'range_stainless')
    # Upper chimney duct rising cleanly to ceiling/cabinet line (y = 1.95..2.24)
    box(m, (0.0, 2.095, -0.19), (0.30, 0.29, 0.28), 'range_stainless')
    # Angled stainless grease baffle louvers underneath canopy
    for bx in (-0.22, 0.0, 0.22):
        box(m, (bx, 1.675, -0.10), (0.20, 0.014, 0.34), 'polished_chrome', q=Quaternion((1, 0, 0), math.radians(-12)))


def build_doelger_fridge(m):
    """Counter-depth 1940s Streamline-Moderne cream-enamel refrigerator with softly crowned shoulders,
    upper fridge door, lower freezer drawer, sculpted arched `:chrome` pulls & chrome emblem crest.
    Floor center (0, 0, 0); back flush at z = -0.34; doors face +Z."""
    # 1. Recessed matte charcoal louvered base grille (y = 0..0.085)
    box(m, (0.0, 0.042, -0.02), (0.76, 0.084, 0.60), 'cast_iron_grate')
    for gx in (-0.28, -0.14, 0.0, 0.14, 0.28):
        box(m, (gx, 0.045, 0.285), (0.10, 0.010, 0.012), 'polished_chrome')
    # 2. Main insulated cabinet shell (0.80 x 1.72 x 0.60 m, soft crowned top!)
    rounded_slab(m, (0.0, 0.945, -0.04), (0.80, 1.72, 0.60), 0.045, 'enamel_appliance_cream', segs_corner=3, bevel_y=0.028)
    # 3. Gently domed vintage-modern upper fridge door (y = 0.64..1.79) + lower freezer drawer (y = 0.09..0.62)
    rounded_slab(m, (0.0, 1.215, 0.295), (0.785, 1.14, 0.072), 0.038, 'enamel_appliance_cream', segs_corner=3, bevel_y=0.020)
    rounded_slab(m, (0.0, 0.355, 0.295), (0.785, 0.52, 0.072), 0.036, 'enamel_appliance_cream', segs_corner=3, bevel_y=0.018)
    # Subtle dark rubber door gasket reveal strip
    box(m, (0.0, 0.94, 0.258), (0.76, 1.66, 0.016), 'cast_iron_grate')
    # 4. Sculpted retro Streamline `:chrome` handles (vertical left-side fridge pull + horizontal freezer pull)
    # Upper vertical swept handle on left edge (x = -0.31, y = 0.88..1.28)
    tube_path(m, [
        (-0.31, 0.88, 0.328), (-0.31, 0.91, 0.376), (-0.31, 1.08, 0.386),
        (-0.31, 1.25, 0.376), (-0.31, 1.28, 0.328),
    ], [0.012, 0.011, 0.013, 0.011, 0.012], 8, 'polished_chrome')
    # Lower horizontal swept freezer drawer pull (y = 0.52, x = -0.22..+0.22)
    tube_path(m, [
        (-0.22, 0.52, 0.328), (-0.19, 0.52, 0.374), (0.0, 0.52, 0.384),
        (0.19, 0.52, 0.374), (0.22, 0.52, 0.328),
    ], [0.011, 0.010, 0.012, 0.010, 0.011], 8, 'polished_chrome')
    # Classic horizontal Streamline chrome badge crest on upper door (y = 1.54)
    rounded_slab(m, (0.0, 1.54, 0.334), (0.28, 0.028, 0.012), 0.012, 'polished_chrome', segs_corner=2, bevel_y=0.004)
    box(m, (0.0, 1.54, 0.339), (0.14, 0.010, 0.006), 'polished_chrome')
    # Top/bottom right chrome pivot hinge caps
    for hy in (0.635, 1.785):
        box(m, (0.37, hy, 0.28), (0.036, 0.022, 0.044), 'polished_chrome')


def build_pullman_banquette_nook(m):
    """1941 Henry Doelger L-shaped built-in Pullman Breakfast Nook (1.88 x 2.26 x 1.64 m, fits 1.96 x 1.72 m):
    satin-white paneled wood booth base, plump olive-sage tufted cushions, overhead 1940s scalloped wood valance,
    and matching chrome-rimmed oak pedestal breakfast table with coffee service.
    Floor center (0, 0, 0); back bench flush at z = -0.82, right bench at x = +0.94, walk-in open at -X/+Z."""
    # 1. L-shaped Satin-White Paneled Wood Booth Base (y = 0..0.43 m) + recessed toe-kick
    # Back bench base (x = -0.94..+0.94, z = -0.82..-0.30)
    box(m, (0.0, 0.045, -0.59), (1.86, 0.09, 0.44), 'painted_cream_wood')
    box(m, (0.0, 0.255, -0.56), (1.88, 0.33, 0.52), 'painted_cream_wood')
    # Right bench base (x = +0.42..+0.94, z = -0.30..+0.82)
    box(m, (0.71, 0.045, 0.26), (0.44, 0.09, 1.10), 'painted_cream_wood')
    box(m, (0.68, 0.255, 0.26), (0.52, 0.33, 1.12), 'painted_cream_wood')
    # End trim pilasters & molded wood wainscoting cap rail around booth ends
    box(m, (-0.925, 0.49, -0.56), (0.036, 0.98, 0.54), 'painted_cream_wood')
    box(m, (0.68, 0.49, 0.805), (0.54, 0.98, 0.036), 'painted_cream_wood')
    # Top white wood cap rail behind backrests (y = 0.95)
    box(m, (0.0, 0.955, -0.785), (1.88, 0.045, 0.075), 'painted_cream_wood')
    box(m, (0.905, 0.955, 0.26), (0.075, 0.045, 1.12), 'painted_cream_wood')

    # 2. Plump Olive-Sage Vintage Upholstered Seat & Reclined Backrest Cushions (matching int_07!)
    cushion(m, (-0.25, 0.465, -0.54), (1.32, 0.095, 0.50), 'pullman_olive_vinyl', crown=0.016, pinch=0.14, seed=31)
    cushion(m, (0.66, 0.465, -0.54), (0.50, 0.095, 0.50), 'pullman_olive_vinyl', crown=0.014, pinch=0.14, seed=32)
    cushion(m, (0.66, 0.465, 0.25), (0.50, 0.095, 1.08), 'pullman_olive_vinyl', crown=0.016, pinch=0.14, seed=33)
    # Angled backrest cushions
    q_b1 = Quaternion((1, 0, 0), math.radians(-8.0))
    cushion(m, (-0.02, 0.72, -0.73), (1.80, 0.44, 0.11), 'pullman_olive_vinyl', crown=0.018, pinch=0.14, q=q_b1, seed=34)
    q_b2 = Quaternion((0, 0, 1), math.radians(-8.0))
    cushion(m, (0.85, 0.72, 0.22), (0.11, 0.44, 1.12), 'pullman_olive_vinyl', crown=0.018, pinch=0.14, q=q_b2, seed=35)

    # 3. Classic 1940s Doelger Scalloped Overhead Wooden Valance Cornice (y = 2.08..2.26 m, ample headroom!)
    scalloped_valance_strip(m, (-0.94, 0.80), (0.94, 0.80), 2.26, 0.10, 0.18, 0.032, 7, 'painted_cream_wood', normal_axis='z')
    scalloped_valance_strip(m, (-0.92, -0.82), (-0.92, 0.80), 2.26, 0.10, 0.18, 0.032, 6, 'painted_cream_wood', normal_axis='x')
    # Top crown fillet above valance
    box(m, (0.0, 2.248, 0.80), (1.90, 0.024, 0.050), 'painted_cream_wood')
    box(m, (-0.92, 2.248, -0.01), (0.050, 0.024, 1.64), 'painted_cream_wood')

    # 4. Chrome-Rimmed Warm Oak Pedestal Breakfast Table tucked cleanly inside the L-nook
    tx, tz = -0.24, 0.20
    # Rounded oak tabletop (1.02 x 0.74 x 0.68 m) + chrome edge band!
    rounded_slab(m, (tx, 0.722, tz), (1.02, 0.036, 0.68), 0.12, 'warm_oak', segs_corner=4, bevel_y=0.008)
    # Diner-style grooved chrome edge molding band around tabletop perimeter
    rim_pts = rounded_rect_pts(1.028, 0.688, 0.124, segs_corner=4)
    r_lo = [m.vert((tx + px, 0.710, tz + pz)) for (px, pz) in rim_pts]
    r_hi = [m.vert((tx + px, 0.734, tz + pz)) for (px, pz) in rim_pts]
    _bridge(m, [r_lo, r_hi], [(tx, 0.710, tz), (tx, 0.734, tz)], 'polished_chrome')
    # Sculpted chrome & painted wood pedestal base
    lathe(m, [
        (0.24, 0.0), (0.25, 0.018), (0.21, 0.042), (0.065, 0.075),
        (0.055, 0.66), (0.14, 0.70),
    ], 18, 'polished_chrome', at=(tx, 0.0, tz))
    # Styled ceramic breakfast carafe & two stoneware mugs
    lathe(m, [(0.048, 0.0), (0.064, 0.045), (0.058, 0.12), (0.038, 0.165), (0.044, 0.185), (0.032, 0.185)], 14, 'ceramic_cream', at=(tx + 0.14, 0.740, tz - 0.08))
    for mx, mz, mp in [(tx - 0.18, tz - 0.06, 'ceramic_terracotta'), (tx + 0.04, tz + 0.14, 'ceramic_sage')]:
        lathe(m, [(0.034, 0.0), (0.038, 0.012), (0.038, 0.088), (0.034, 0.092), (0.030, 0.086)], 12, mp, at=(mx, 0.740, mz))


def build_split_bath_tub_alcove(m):
    """Iconic 1941 Henry Doelger SF Split Bath 5'0\" Soaking Tub & Tile Alcove (1.52 x 1.34 x 0.78 m):
    sculpted concave enameled cast-iron soaking tub, 4\" cream square tile apron & 3-sided wainscot walls
    capped with dusty-blush bullnose trim, built-in ceramic towel bars & soap dish, plus `:chrome` tub spout,
    cross-handle valves, overflow, drain & grab bar (matching int_08!).
    Floor center (0, 0, 0); back tile wall flush at z = -0.39; open apron faces +Z."""
    # 1. Three-sided 4" glazed cream square tile wainscot surround + dusty-blush bullnose cap (y = 0..1.34 m)
    box(m, (0.0, 0.64, -0.375), (1.52, 1.28, 0.030), 'vintage_tile_cream')       # back tile wall
    box(m, (-0.745, 0.64, 0.0), (0.030, 1.28, 0.78), 'vintage_tile_cream')       # left tile wall
    box(m, (0.745, 0.64, 0.0), (0.030, 1.28, 0.78), 'vintage_tile_cream')        # right tile wall
    # Iconic 1940s dusty-blush ceramic bullnose top rail (matching int_08!)
    rounded_slab(m, (0.0, 1.31, -0.372), (1.52, 0.062, 0.038), 0.008, 'vintage_tile_blush', segs_corner=1, bevel_y=0.008)
    rounded_slab(m, (-0.742, 1.31, 0.0), (0.038, 0.062, 0.78), 0.008, 'vintage_tile_blush', segs_corner=1, bevel_y=0.008)
    rounded_slab(m, (0.742, 1.31, 0.0), (0.038, 0.062, 0.78), 0.008, 'vintage_tile_blush', segs_corner=1, bevel_y=0.008)
    # Dual built-in blush ceramic towel bars along back wall (matching int_08!)
    for cx in (-0.34, 0.34):
        cyl(m, (cx - 0.24, 1.12, -0.32), (cx + 0.24, 1.12, -0.32), 0.011, 0.011, 8, 'vintage_tile_blush')
        for bx in (cx - 0.25, cx + 0.25):
            rounded_slab(m, (bx, 1.12, -0.342), (0.055, 0.065, 0.048), 0.010, 'vintage_tile_blush', segs_corner=2, bevel_y=0.006)
    # Recessed blush ceramic soap dish + polished chrome safety grab bar
    rounded_slab(m, (0.0, 0.78, -0.335), (0.14, 0.042, 0.072), 0.012, 'vintage_tile_blush', segs_corner=2, bevel_y=0.006)
    tube_path(m, [
        (-0.20, 0.72, -0.36), (-0.20, 0.72, -0.30), (0.20, 0.72, -0.30), (0.20, 0.72, -0.36),
    ], [0.012, 0.011, 0.011, 0.012], 8, 'polished_chrome')

    # 2. Glazed tile front tub apron skirt (z = +0.35..+0.39, y = 0..0.44 m)
    box(m, (0.0, 0.215, 0.368), (1.48, 0.43, 0.044), 'vintage_tile_cream')
    rounded_slab(m, (0.0, 0.44, 0.366), (1.48, 0.026, 0.052), 0.008, 'vintage_tile_blush', segs_corner=1, bevel_y=0.005)
    # Solid lower sub-apron casing enclosing outer tub flanks cleanly
    box(m, (0.0, 0.05, 0.0), (1.46, 0.10, 0.72), 'enamel_white_porcelain')

    # 3. Sculpted Concave Enameled Cast-Iron 5'0" Soaking Tub Basin (reclined backrest left, drain right)
    hollow_oval_basin(m, (0.0, 0.46, 0.0), rx_out=0.725, rz_out=0.355, depth=0.36, rim_w=0.065, paint='enamel_white_porcelain', segs=24, slope_left=0.08)

    # 4. Chrome Tub Spout, Hot/Cold Art Deco Cross Valves, Overflow & Floor Drain (right end wall x = +0.73)
    cyl(m, (0.73, 0.60, 0.0), (0.59, 0.59, 0.0), 0.020, 0.016, 10, 'polished_chrome')
    cyl(m, (0.60, 0.59, 0.0), (0.60, 0.555, 0.0), 0.014, 0.013, 8, 'polished_chrome')
    for vz in (-0.11, 0.11):
        lathe(m, [(0.028, 0.0), (0.022, 0.022), (0.013, 0.052)], 10, 'polished_chrome', at=(0.73, 0.74, vz), axis=(-1, 0, 0))
        cyl(m, (0.68, 0.71, vz), (0.68, 0.77, vz), 0.006, 0.006, 6, 'polished_chrome')
        cyl(m, (0.68, 0.74, vz - 0.030), (0.68, 0.74, vz + 0.030), 0.006, 0.006, 6, 'polished_chrome')
    # Overflow disc & drain ring inside tub
    lathe(m, [(0.032, 0.0), (0.030, 0.010), (0.012, 0.014)], 12, 'polished_chrome', at=(0.64, 0.34, 0.0), axis=(-1, 0, 0))
    lathe(m, [(0.034, 0.0), (0.034, 0.006), (0.022, 0.008)], 12, 'polished_chrome', at=(0.48, 0.122, 0.0))


def build_split_bath_glass_shower(m):
    """Separate SF Split Bath Walk-In Glass Shower (0.90 x 2.15 x 0.90 m):
    1\" mosaic tiled shower pan w/ central chrome drain, honed marble curb, 4\" glazed cream tile walls
    with blush bullnose band & recessed shampoo niche, `:chrome` rainfall showerhead & thermostatic valve,
    and frameless 10mm tempered `shower_glass:clear-glass` door & return panel (`AlphaMode::Blend`, r=0.06).
    Floor center (0, 0, 0); tiled back walls at z = -0.45 and x = -0.45; clear glass door faces +Z."""
    # 1. Mosaic-tiled shower pan (y = 0..0.065) + honed marble shower curbs on +Z and +X edges
    box(m, (0.0, 0.032, 0.0), (0.88, 0.064, 0.88), 'mosaic_shower_floor')
    box(m, (0.0, 0.066, 0.0), (0.10, 0.006, 0.10), 'polished_chrome')  # square chrome floor drain
    rounded_slab(m, (0.0, 0.062, 0.415), (0.90, 0.124, 0.070), 0.008, 'hearth_marble', segs_corner=1, bevel_y=0.006)
    rounded_slab(m, (0.415, 0.062, 0.0), (0.070, 0.124, 0.90), 0.008, 'hearth_marble', segs_corner=1, bevel_y=0.006)

    # 2. Glazed 4" square tile back walls (x = -0.45 and z = -0.45, y = 0..2.15 m) + blush band
    box(m, (-0.435, 1.075, 0.0), (0.030, 2.15, 0.90), 'vintage_tile_cream')
    # Back wall z = -0.45 split cleanly around recessed shampoo niche (x = -0.14..+0.18, y = 1.16..1.50)!
    box(m, (0.0, 0.58, -0.435), (0.90, 1.16, 0.030), 'vintage_tile_cream')
    box(m, (0.0, 1.825, -0.435), (0.90, 0.65, 0.030), 'vintage_tile_cream')
    box(m, (-0.295, 1.33, -0.435), (0.31, 0.34, 0.030), 'vintage_tile_cream')
    box(m, (0.315, 1.33, -0.435), (0.27, 0.34, 0.030), 'vintage_tile_cream')
    # Recessed tiled shampoo niche backing & marble sill shelf + 2 spa bottles
    box(m, (0.02, 1.33, -0.448), (0.32, 0.34, 0.010), 'vintage_tile_cream')
    rounded_slab(m, (0.02, 1.168, -0.415), (0.34, 0.018, 0.065), 0.004, 'hearth_marble', segs_corner=1, bevel_y=0.003)
    lathe(m, [(0.022, 0.0), (0.026, 0.012), (0.026, 0.13), (0.010, 0.155), (0.012, 0.175)], 10, 'amber_candle', at=(-0.05, 1.178, -0.415))
    lathe(m, [(0.020, 0.0), (0.024, 0.012), (0.024, 0.11), (0.009, 0.135), (0.011, 0.150)], 10, 'ceramic_sage', at=(0.07, 1.178, -0.415))
    # Blush ceramic horizontal accent trim band at y = 2.11 m
    box(m, (-0.430, 2.125, 0.0), (0.034, 0.050, 0.90), 'vintage_tile_blush')
    box(m, (0.0, 2.125, -0.430), (0.90, 0.050, 0.034), 'vintage_tile_blush')

    # 3. Chrome Rainfall Showerhead, Sweeping Gooseneck Arm & Thermostatic Mixer Valve (on left wall x = -0.42)
    lathe(m, [(0.068, 0.0), (0.066, 0.014), (0.024, 0.032), (0.020, 0.055)], 14, 'polished_chrome', at=(-0.42, 1.12, 0.0), axis=(1, 0, 0))
    cyl(m, (-0.365, 1.12, 0.0), (-0.365, 1.03, 0.0), 0.008, 0.006, 6, 'polished_chrome')  # mixer lever
    # Sweeping overhead shower arm + wide rainfall disc (y = 2.02 m)
    tube_path(m, [
        (-0.42, 1.98, 0.0), (-0.28, 2.04, 0.0), (-0.12, 2.04, 0.0), (-0.04, 1.97, 0.0),
    ], [0.011, 0.011, 0.011, 0.010], 8, 'polished_chrome')
    lathe(m, [(0.022, 0.032), (0.105, 0.014), (0.112, 0.006), (0.108, 0.0)], 18, 'polished_chrome', at=(-0.04, 1.945, 0.0))

    # 4. Frameless 10mm Tempered Clear Glass Enclosure (`shower_glass:clear-glass` -> F_BLEND | F_GLASS!)
    # Front swinging shower door (z = +0.415, x = -0.41..+0.40, y = 0.13..2.06)
    box(m, (-0.005, 1.095, 0.415), (0.81, 1.93, 0.010), 'shower_clear_glass')
    # Right fixed glass return panel (x = +0.415, z = -0.41..+0.41, y = 0.13..2.06)
    box(m, (0.415, 1.095, 0.0), (0.010, 1.93, 0.82), 'shower_clear_glass')

    # 5. Precision Chrome Glass Hinges, Clamps, Overhead Stabilizer Bar & Tubular C-Pull Handle
    # Two wall-to-glass pivot hinges on left door edge (x = -0.415, z = +0.415)
    for hy in (0.42, 1.78):
        box(m, (-0.415, hy, 0.415), (0.044, 0.072, 0.032), 'polished_chrome')
    # Two wall-to-glass clamps on right fixed panel back edge (x = +0.415, z = -0.415) + floor curb clamp
    for hy in (0.42, 1.78):
        box(m, (0.415, hy, -0.415), (0.032, 0.055, 0.044), 'polished_chrome')
    box(m, (0.415, 0.138, 0.0), (0.032, 0.038, 0.048), 'polished_chrome')
    # Top chrome header stabilizer bar linking back wall to corner post & left wall
    cyl(m, (-0.42, 2.065, 0.415), (0.42, 2.065, 0.415), 0.011, 0.011, 8, 'polished_chrome')
    cyl(m, (0.415, 2.065, -0.42), (0.415, 2.065, 0.42), 0.011, 0.011, 8, 'polished_chrome')
    # Tubular chrome C-pull handle on both faces of glass shower door (x = +0.30, y = 0.92..1.18)
    for sz in (0.456, 0.374):
        cyl(m, (0.30, 0.92, sz), (0.30, 1.18, sz), 0.009, 0.009, 8, 'polished_chrome')
    for py in (0.93, 1.17):
        cyl(m, (0.30, py, 0.374), (0.30, py, 0.456), 0.007, 0.007, 6, 'polished_chrome')


def build_split_bath_vanity_mirror(m):
    """1940s SF Split Bath Art Deco Pedestal Lavatory Vanity, Oval Beveled Mirror (`mirror:chrome`) &
    Twin Milk-Glass Tulip Wall Sconces (`sconce_glass:frosted-glass`, matching int_08!).
    Floor center (0, 0, 0); back flush at z = -0.25; faces +Z."""
    # 1. Sculpted Fluted Art Deco Porcelain Pedestal Column & Foot (y = 0..0.74 m)
    lathe(m, [
        (0.155, 0.0), (0.158, 0.025), (0.132, 0.065), (0.095, 0.12),
        (0.082, 0.56), (0.110, 0.68), (0.145, 0.74),
    ], 12, 'enamel_white_porcelain', at=(0.0, 0.0, -0.02))
    # Exposed chrome P-trap & wall drain tailpiece behind pedestal
    cyl(m, (0.0, 0.56, -0.11), (0.0, 0.74, -0.11), 0.015, 0.015, 8, 'polished_chrome')
    tube_path(m, [(0.0, 0.58, -0.11), (0.0, 0.52, -0.15), (0.0, 0.56, -0.24)], [0.015, 0.015, 0.015], 8, 'polished_chrome')
    # 2. Cantilevered Molded Vitreous Porcelain Sink Deck (0.68 x 0.13 x 0.48 m, top y = 0.86) + Concave Oval Basin
    # Outer beveled porcelain apron ring merged smoothly flush with the concave oval basin rim (zero boxy seams!)
    rounded_slab(m, (0.0, 0.795, -0.180), (0.68, 0.122, 0.140), 0.022, 'enamel_white_porcelain', segs_corner=2, bevel_y=0.010)
    rounded_slab(m, (-0.280, 0.795, 0.040), (0.120, 0.122, 0.360), 0.022, 'enamel_white_porcelain', segs_corner=2, bevel_y=0.010)
    rounded_slab(m, (0.280, 0.795, 0.040), (0.120, 0.122, 0.360), 0.022, 'enamel_white_porcelain', segs_corner=2, bevel_y=0.010)
    rounded_slab(m, (0.0, 0.795, 0.195), (0.66, 0.122, 0.088), 0.024, 'enamel_white_porcelain', segs_corner=2, bevel_y=0.010)
    rounded_slab(m, (0.0, 0.885, -0.232), (0.66, 0.068, 0.030), 0.012, 'enamel_white_porcelain', segs_corner=2, bevel_y=0.006)
    hollow_oval_basin(m, (0.0, 0.862, 0.02), rx_out=0.265, rz_out=0.175, depth=0.15, rim_w=0.032, paint='enamel_white_porcelain', segs=24)
    lathe(m, [(0.026, 0.0), (0.026, 0.005), (0.016, 0.007)], 10, 'polished_chrome', at=(0.0, 0.730, 0.02))
    # Chrome Art Deco bridge faucet + cross handles
    curved_faucet(m, (0.0, 0.856, -0.175), height=0.15, reach=0.13, paint='polished_chrome', dir_z=1.0, radius=0.009)
    # 3. Iconic 1941 Doelger Frameless Beveled Oval Medicine-Cabinet Mirror (`mirror:chrome`, y = 1.12..1.88!)
    n_ov = 28
    rx_m, ry_m, ym_c, zm0 = 0.275, 0.375, 1.50, -0.245
    r_back = [m.vert((rx_m * 0.96 * math.cos(TAU * i / n_ov), ym_c + ry_m * 0.96 * math.sin(TAU * i / n_ov), zm0)) for i in range(n_ov)]
    r_rim  = [m.vert((rx_m * math.cos(TAU * i / n_ov), ym_c + ry_m * math.sin(TAU * i / n_ov), zm0 + 0.042)) for i in range(n_ov)]
    r_bev  = [m.vert((rx_m * 0.93 * math.cos(TAU * i / n_ov), ym_c + ry_m * 0.93 * math.sin(TAU * i / n_ov), zm0 + 0.049)) for i in range(n_ov)]
    _bridge(m, [r_back, r_rim], [(0.0, ym_c, zm0), (0.0, ym_c, zm0 + 0.042)], 'enamel_white_porcelain')
    _bridge(m, [r_rim, r_bev], [(0.0, ym_c, zm0 + 0.042), (0.0, ym_c, zm0 + 0.049)], 'mirror_chrome')
    fi_m = len(m.f)
    m.face(r_bev, 'mirror_chrome')
    m.orient_cap(fi_m, (0, 0, 1))
    # Chrome perimeter mirror clips
    for ang in (0.35, PI - 0.35, PI + 0.35, TAU - 0.35):
        box(m, (rx_m * 0.99 * math.cos(ang), ym_c + ry_m * 0.99 * math.sin(ang), zm0 + 0.044), (0.022, 0.022, 0.018), 'polished_chrome')

    # 4. Twin 1940s Chrome & Frosted Milk-Glass Tulip Wall Sconces (`sconce_glass:frosted-glass`, x = ±0.40, y = 1.54)
    for sx in (-0.40, 0.40):
        lathe(m, [(0.056, 0.0), (0.052, 0.016), (0.022, 0.032)], 12, 'polished_chrome', at=(sx, 1.52, -0.248), axis=(0, 0, 1))
        tube_path(m, [(sx, 1.52, -0.22), (sx, 1.50, -0.15), (sx, 1.54, -0.13)], [0.008, 0.008, 0.008], 8, 'polished_chrome')
        lathe(m, [(0.022, 0.0), (0.026, 0.018), (0.020, 0.024)], 10, 'polished_chrome', at=(sx, 1.53, -0.13))
        # Flared tulip milk-glass globe (frosted-glass AlphaMode::Blend!)
        lathe(m, [
            (0.024, 0.0), (0.052, 0.035), (0.064, 0.095), (0.072, 0.145),
            (0.066, 0.148), (0.058, 0.095), (0.046, 0.035), (0.020, 0.006),
        ], 16, 'sconce_milk_glass', at=(sx, 1.55, -0.13), caps=(False, False))

    # 5. Chrome hand-towel ring on right wall flank
    lathe(m, [(0.026, 0.0), (0.022, 0.016)], 10, 'polished_chrome', at=(0.43, 0.96, -0.245), axis=(0, 0, 1))
    scroll_volute(m, 0.43, 0.87, -0.215, 0.078, 0.078, 0.0, TAU, 0.006, 'polished_chrome', segs=18)


def build_split_bath_wc(m):
    """Separate SF Split Bath W.C. Ensemble (1.28 x 1.08 x 0.70 m, for `bath_wc` 2.18 x 0.93 m):
    two-piece Art Deco vitreous porcelain toilet w/ chrome flush lever & TP holder + petite wall-hung
    handwash basin w/ chrome faucet, exposed P-trap & hand-towel bar.
    Floor center (0, 0, 0); back flush at z = -0.35; faces +Z."""
    # 1. Two-Piece Vintage Art Deco Vitreous Porcelain Toilet (at x = -0.28)
    tx = -0.28
    # Sculpted pedestal foot & smooth trapway column
    lathe(m, [
        (0.14, 0.0), (0.145, 0.022), (0.115, 0.07), (0.105, 0.18), (0.135, 0.28),
    ], 14, 'enamel_white_porcelain', at=(tx, 0.0, 0.04), shape=lambda a: 1.0 + 0.24 * math.sin(a) ** 2)
    # Contoured oval toilet bowl (y = 0.24..0.41, extending to z = +0.32)
    lathe(m, [
        (0.115, 0.0), (0.165, 0.06), (0.185, 0.14), (0.178, 0.175),
    ], 18, 'enamel_white_porcelain', at=(tx, 0.235, 0.08), shape=lambda a: 1.0 + 0.26 * math.sin(a) ** 2)
    # Hinged seat rim + closed contoured porcelain lid (y = 0.41..0.455)
    rounded_slab(m, (tx, 0.422, 0.08), (0.37, 0.024, 0.44), 0.17, 'enamel_white_porcelain', segs_corner=4, bevel_y=0.006)
    rounded_slab(m, (tx, 0.446, 0.07), (0.36, 0.022, 0.42), 0.165, 'enamel_white_porcelain', segs_corner=4, bevel_y=0.007)
    for hx in (tx - 0.075, tx + 0.075):
        cyl(m, (hx, 0.435, -0.135), (hx, 0.452, -0.135), 0.010, 0.010, 8, 'polished_chrome')
    # Rear Art Deco stepped cistern tank (z = -0.34..-0.14, y = 0.41..0.82) + beveled tank lid
    rounded_slab(m, (tx, 0.615, -0.24), (0.45, 0.39, 0.20), 0.032, 'enamel_white_porcelain', segs_corner=3, bevel_y=0.010)
    rounded_slab(m, (tx, 0.825, -0.24), (0.48, 0.036, 0.225), 0.036, 'enamel_white_porcelain', segs_corner=3, bevel_y=0.010)
    # Chrome Art Deco side flush lever + water supply valve
    cyl(m, (tx - 0.225, 0.75, -0.18), (tx - 0.265, 0.75, -0.18), 0.010, 0.008, 8, 'polished_chrome')
    box(m, (tx - 0.258, 0.75, -0.145), (0.012, 0.014, 0.075), 'polished_chrome')
    cyl(m, (tx - 0.16, 0.18, -0.345), (tx - 0.16, 0.18, -0.27), 0.014, 0.010, 8, 'polished_chrome')
    cyl(m, (tx - 0.16, 0.18, -0.28), (tx - 0.14, 0.43, -0.24), 0.006, 0.006, 6, 'polished_chrome')
    # Wall-mounted Chrome Toilet Paper Holder & Roll (at x = -0.57, y = 0.68)
    for px in (-0.62, -0.50):
        cyl(m, (px, 0.68, -0.348), (px, 0.68, -0.27), 0.010, 0.008, 6, 'polished_chrome')
    cyl(m, (-0.62, 0.68, -0.275), (-0.50, 0.68, -0.275), 0.006, 0.006, 6, 'polished_chrome')
    lathe(m, [(0.052, 0.0), (0.052, 0.105)], 14, 'painted_cream_wood', at=(-0.612, 0.68, -0.275), axis=(1, 0, 0))

    # 2. Petite Wall-Hung Molded Porcelain Handwash Basin (at x = +0.42, y = 0.74..0.88)
    bx = 0.42
    rounded_slab(m, (bx, 0.812, -0.295), (0.44, 0.106, 0.112), 0.018, 'enamel_white_porcelain', segs_corner=2, bevel_y=0.008)
    rounded_slab(m, (bx - 0.180, 0.812, -0.135), (0.080, 0.106, 0.245), 0.018, 'enamel_white_porcelain', segs_corner=2, bevel_y=0.008)
    rounded_slab(m, (bx + 0.180, 0.812, -0.135), (0.080, 0.106, 0.245), 0.018, 'enamel_white_porcelain', segs_corner=2, bevel_y=0.008)
    rounded_slab(m, (bx, 0.812, -0.042), (0.42, 0.106, 0.068), 0.020, 'enamel_white_porcelain', segs_corner=2, bevel_y=0.008)
    rounded_slab(m, (bx, 0.892, -0.335), (0.42, 0.060, 0.026), 0.010, 'enamel_white_porcelain', segs_corner=2, bevel_y=0.005)
    hollow_oval_basin(m, (bx, 0.868, -0.14), rx_out=0.175, rz_out=0.120, depth=0.125, rim_w=0.025, paint='enamel_white_porcelain', segs=20)
    curved_faucet(m, (bx, 0.865, -0.29), height=0.135, reach=0.11, paint='polished_chrome', dir_z=1.0, radius=0.008, cross_handles=False)
    # Compact side lever & exposed chrome bottle P-trap + hand towel bar
    cyl(m, (bx + 0.055, 0.865, -0.29), (bx + 0.055, 0.905, -0.29), 0.011, 0.009, 8, 'polished_chrome')
    cyl(m, (bx, 0.60, -0.16), (bx, 0.75, -0.16), 0.014, 0.014, 8, 'polished_chrome')
    lathe(m, [(0.026, 0.0), (0.028, 0.012), (0.028, 0.075), (0.018, 0.085)], 10, 'polished_chrome', at=(bx, 0.56, -0.16))
    cyl(m, (bx, 0.62, -0.16), (bx, 0.62, -0.348), 0.014, 0.014, 8, 'polished_chrome')
    # Petite chrome towel bar below basin
    cyl(m, (bx - 0.16, 0.52, -0.28), (bx + 0.16, 0.52, -0.28), 0.007, 0.007, 6, 'polished_chrome')
    for sx in (bx - 0.16, bx + 0.16):
        cyl(m, (sx, 0.52, -0.348), (sx, 0.52, -0.28), 0.009, 0.007, 6, 'polished_chrome')


def build_doelger_speakeasy_door(m):
    """1940s Henry Doelger Solid 4-Panel Mahogany Entry Door (0.91 x 2.03 m) with Signature Ornate
    Cast-Brass Speakeasy Peephole Grille (`speakeasy:brass`, matching ent_09!), Double Deadbolts,
    Thumb-Latch Entry Grip (matching ent_10!), 3 Brass Butt Hinges & Brass Kickplate.
    EXACT HINGE AT ORIGIN: hinge axis (0, y, 0), leaf extends along +X [0.00..0.91], Y [0.00..2.03],
    exterior street face +Z, interior foyer face -Z."""
    W, H, T = 0.91, 2.03, 0.048
    # 1. Solid outer stiles & horizontal rails (genuine 4-panel rail-and-stile door joinery!)
    stile = 0.115
    box(m, (stile * 0.5, H * 0.5, 0.0), (stile, H, T), 'doelger_door_mahogany')               # hinge stile
    box(m, (W - stile * 0.5, H * 0.5, 0.0), (stile, H, T), 'doelger_door_mahogany')           # latch stile
    in_w = W - 2.0 * stile
    box(m, (W * 0.5, 0.115, 0.0), (in_w, 0.23, T), 'doelger_door_mahogany')                   # bottom kick rail
    box(m, (W * 0.5, 0.94, 0.0), (in_w, 0.16, T), 'doelger_door_mahogany')                    # lock mid-rail
    box(m, (W * 0.5, H - 0.070, 0.0), (in_w, 0.14, T), 'doelger_door_mahogany')               # top rail
    # Central vertical mullion dividing lower 2 panels & upper 2 panels (around speakeasy crest)
    box(m, (W * 0.5, 0.545, 0.0), (0.095, 0.63, T), 'doelger_door_mahogany')                  # lower muntin
    box(m, (W * 0.5, 1.455, 0.0), (0.145, 0.87, T), 'doelger_door_mahogany')                  # wide center speakeasy stile
    # Four recessed beveled wood raised panels (visible on BOTH exterior +Z and interior -Z!)
    panel_specs = [
        (0.260, 0.545, 0.295, 0.63), (0.650, 0.545, 0.295, 0.63),  # lower left & right panels
        (0.248, 1.455, 0.270, 0.87), (0.662, 1.455, 0.270, 0.87),  # upper left & right panels
    ]
    for (px, py, pw, ph) in panel_specs:
        # Thin recessed panel tongue
        box(m, (px, py, 0.0), (pw, ph, 0.020), 'doelger_door_mahogany')
        # Beveled raised inner field on both faces
        rounded_slab(m, (px, py, 0.0), (pw - 0.050, ph - 0.050, 0.036), 0.008, 'doelger_door_mahogany', segs_corner=1, bevel_y=0.004)
        # Subtle mitered bolection trim moldings around panel recess
        for fz in (-1.0, 1.0):
            z_tr = fz * (T * 0.5 + 0.003)
            box(m, (px, py + ph * 0.5 - 0.010, z_tr), (pw, 0.020, 0.008), 'doelger_door_mahogany')
            box(m, (px, py - ph * 0.5 + 0.010, z_tr), (pw, 0.020, 0.008), 'doelger_door_mahogany')
            box(m, (px - pw * 0.5 + 0.010, py, z_tr), (0.020, ph, 0.008), 'doelger_door_mahogany')
            box(m, (px + pw * 0.5 - 0.010, py, z_tr), (0.020, ph, 0.008), 'doelger_door_mahogany')

    # 2. Three Cast-Brass Butt Hinges along Exact Hinge Axis (x = 0.0, z = 0.0)
    for hy in (0.24, 1.02, 1.80):
        cyl(m, (0.0, hy - 0.048, -0.026), (0.0, hy + 0.048, -0.026), 0.008, 0.008, 8, 'cast_brass')
        lathe(m, [(0.002, -0.010), (0.010, 0.0), (0.002, 0.010)], 8, 'cast_brass', at=(0.0, hy + 0.052, -0.026))
        lathe(m, [(0.002, -0.010), (0.010, 0.0), (0.002, 0.010)], 8, 'cast_brass', at=(0.0, hy - 0.052, -0.026))
        box(m, (0.018, hy, -0.024), (0.036, 0.092, 0.006), 'cast_brass')

    # 3. Signature 1941 Henry Doelger Ornate Cast-Brass Speakeasy Peephole Grille (x = 0.455, y = 1.48 m!)
    sx, sy = W * 0.5, 1.48
    for fz in (1.0, -1.0):
        zb = fz * (T * 0.5 + 0.004)
        # Ornate baroque escutcheon backplate + scrolled top finial crest + scalloped lower apron (ent_09!)
        rounded_slab(m, (sx, sy, zb), (0.118, 0.175, 0.008), 0.014, 'cast_brass', segs_corner=2, bevel_y=0.002)
        # Baroque scrolled crown crest above peephole
        lathe(m, [(0.018, 0.0), (0.022, 0.015), (0.012, 0.036), (0.003, 0.048)], 8, 'cast_brass', at=(sx, sy + 0.088, zb))
        for ear in (-1.0, 1.0):
            scroll_volute(m, sx + ear * 0.036, sy + 0.098, zb + fz * 0.003, 0.024, 0.022,
                          0.2 if ear > 0 else PI - 0.2, PI * 1.45 if ear > 0 else -PI * 0.45, 0.006, 'cast_brass', segs=10)
            # Scalloped bottom ear flourishes
            lathe(m, [(0.020, 0.0), (0.020, 0.008)], 8, 'cast_brass', at=(sx + ear * 0.034, sy - 0.092, zb), axis=(0, 0, 1))
        lathe(m, [(0.024, 0.0), (0.024, 0.008)], 8, 'cast_brass', at=(sx, sy - 0.098, zb), axis=(0, 0, 1))
        if fz > 0:
            # Exterior (+Z): recessed peephole cavity behind 3 vertical wrought-brass grille bars & crossbar!
            box(m, (sx, sy, zb + 0.004), (0.072, 0.106, 0.006), 'oven_dark_cavity')
            for bx in (-0.022, 0.0, 0.022):
                cyl(m, (sx + bx, sy - 0.055, zb + 0.011), (sx + bx, sy + 0.055, zb + 0.011), 0.0045, 0.0045, 6, 'cast_brass')
            cyl(m, (sx - 0.042, sy, zb + 0.011), (sx + 0.042, sy, zb + 0.011), 0.0045, 0.0045, 6, 'cast_brass')
            # Outer beaded brass frame molding
            for by in (sy - 0.058, sy + 0.058):
                box(m, (sx, by, zb + 0.010), (0.092, 0.014, 0.012), 'cast_brass')
            for bx in (sx - 0.041, sx + 0.041):
                box(m, (bx, sy, zb + 0.010), (0.014, 0.128, 0.012), 'cast_brass')
        else:
            # Interior (-Z): hinged miniature brass flap door w/ raised wreath medallion & thumb-turn (ent_09!)
            rounded_slab(m, (sx, sy, zb - 0.007), (0.078, 0.114, 0.010), 0.006, 'cast_brass', segs_corner=2, bevel_y=0.002)
            scroll_volute(m, sx, sy - 0.012, zb - 0.013, 0.022, 0.022, 0.0, TAU, 0.004, 'cast_brass', segs=12)
            # Twin side knuckle hinges + left thumb pull knob
            for ky in (sy - 0.032, sy + 0.032):
                cyl(m, (sx + 0.042, ky - 0.010, zb - 0.008), (sx + 0.042, ky + 0.010, zb - 0.008), 0.005, 0.005, 6, 'cast_brass')
            lathe(m, [(0.008, 0.0), (0.005, 0.008), (0.009, 0.016), (0.004, 0.020)], 8, 'cast_brass', at=(sx - 0.028, sy, zb - 0.012), axis=(0, 0, -1))

    # 4. Double Brass Deadbolt Cylinders & Sculpted Thumb-Latch Entry Grip (x = 0.835, matching ent_10!)
    lx = W - 0.075
    # Upper round deadbolt cylinder (y = 1.18) + interior thumb-turn
    lathe(m, [(0.032, 0.0), (0.030, 0.014), (0.022, 0.020)], 12, 'cast_brass', at=(lx, 1.18, T * 0.5), axis=(0, 0, 1))
    lathe(m, [(0.030, 0.0), (0.028, 0.012)], 12, 'cast_brass', at=(lx, 1.18, -T * 0.5), axis=(0, 0, -1))
    box(m, (lx, 1.18, -T * 0.5 - 0.020), (0.010, 0.036, 0.016), 'cast_brass')
    # Middle oval escutcheon deadbolt (y = 1.05, iconic 1941 Doelger twin-bolt look!)
    lathe(m, [(0.028, 0.0), (0.026, 0.012), (0.020, 0.018)], 12, 'cast_brass', at=(lx, 1.05, T * 0.5), axis=(0, 0, 1), shape=lambda a: 1.0 + 0.25 * math.sin(a) ** 2)
    lathe(m, [(0.028, 0.0), (0.026, 0.012)], 12, 'cast_brass', at=(lx, 1.05, -T * 0.5), axis=(0, 0, -1))
    # Exterior vertical arched thumb-latch entry grip handle (y = 0.78..0.98)
    rounded_slab(m, (lx, 0.90, T * 0.5 + 0.004), (0.058, 0.22, 0.008), 0.018, 'cast_brass', segs_corner=2, bevel_y=0.002)
    tube_path(m, [
        (lx, 0.81, T * 0.5 + 0.006), (lx, 0.83, T * 0.5 + 0.056), (lx, 0.90, T * 0.5 + 0.062),
        (lx, 0.96, T * 0.5 + 0.052), (lx, 0.97, T * 0.5 + 0.006),
    ], [0.009, 0.009, 0.011, 0.009, 0.009], 8, 'cast_brass')
    # Interior lever handle (-Z, y = 0.92)
    lathe(m, [(0.030, 0.0), (0.028, 0.012), (0.012, 0.038)], 10, 'cast_brass', at=(lx, 0.92, -T * 0.5), axis=(0, 0, -1))
    tube_path(m, [(lx, 0.92, -T * 0.5 - 0.038), (lx - 0.06, 0.92, -T * 0.5 - 0.044), (lx - 0.115, 0.91, -T * 0.5 - 0.038)], [0.009, 0.009, 0.007], 8, 'cast_brass')
    # Satin brass bottom kickplate on exterior street face (+Z)
    box(m, (W * 0.5, 0.095, T * 0.5 + 0.003), (W - 0.04, 0.16, 0.005), 'cast_brass')


def build_doelger_wrought_iron_gate(m):
    """1940s SF Henry Doelger Arched Tunnel Wrought-Iron Security Gate (1.65 x 2.55 m):
    forged perimeter & segmental arch crest, twin central meeting stiles, vertical pickets,
    ornate C-scroll & S-scroll volutes, spear-tip finials (`iron:metallic`, r=0.34), brass deadbolt
    & handle (`plaque:brass`), plus riveted vintage \"1849\" enameled house-number plaque (matching ent_02!).
    EXACT HINGE AT ORIGIN: hinge axis (0, y, 0), extends along +X [0.00..1.65], Y [0.00..2.55], faces +Z."""
    W = 1.65
    Y_SPRING = 2.28
    ARCH_RISE = 0.27  # peaks at exact 2.55 m at x = 0.825!

    def arch_y(x):
        u = max(0.0, min(1.0, x / W))
        return Y_SPRING + ARCH_RISE * math.sin(u * PI)

    # 1. Heavy Forged Outer Frame Stiles, Twin Center Meeting Stiles & Horizontal Cross-Rails
    box(m, (0.022, Y_SPRING * 0.5, 0.0), (0.044, Y_SPRING, 0.042), 'wrought_iron_dark')      # hinge stile
    box(m, (W - 0.022, Y_SPRING * 0.5, 0.0), (0.044, Y_SPRING, 0.042), 'wrought_iron_dark')  # latch stile
    # Twin central meeting stiles (gives authentic 1941 Doelger double-panel gate look while rotating as 1 dynamic unit!)
    box(m, (W * 0.5 - 0.020, (Y_SPRING + ARCH_RISE - 0.02) * 0.5, 0.0), (0.030, Y_SPRING + ARCH_RISE - 0.02, 0.036), 'wrought_iron_dark')
    box(m, (W * 0.5 + 0.020, (Y_SPRING + ARCH_RISE - 0.02) * 0.5, 0.0), (0.030, Y_SPRING + ARCH_RISE - 0.02, 0.036), 'wrought_iron_dark')
    # Bottom, mid-lock & upper transom horizontal forged rails
    for ry in (0.10, 0.98, 2.02):
        box(m, (W * 0.5, ry, 0.0), (W - 0.02, 0.034, 0.034), 'wrought_iron_dark')
    # Solid lower kick panel bands (y = 0.02..0.10)
    box(m, (W * 0.5, 0.05, 0.0), (W - 0.04, 0.07, 0.014), 'wrought_iron_dark')
    # Graceful Segmental Arched Top Frame Bar following `arch_y(x)` from x = 0.01 to W - 0.01
    arch_pts = [(0.02 + (W - 0.04) * i / 20.0, arch_y(0.02 + (W - 0.04) * i / 20.0), 0.0) for i in range(21)]
    tube_path(m, arch_pts, [0.018] * len(arch_pts), 8, 'wrought_iron_dark')

    # 2. Three Heavy Barrel Hinges along Exact Hinge Axis (x = 0.0, z = 0.0)
    for hy in (0.28, 1.16, 2.04):
        cyl(m, (0.0, hy - 0.055, 0.0), (0.0, hy + 0.055, 0.0), 0.014, 0.014, 8, 'wrought_iron_dark')

    # 3. Vertical Wrought-Iron Pickets & Forged Spear-Tip Finials across Both Bays
    picket_xs = [0.16, 0.30, 0.44, 0.58, 0.72, 0.93, 1.07, 1.21, 1.35, 1.49]
    for idx, px in enumerate(picket_xs):
        y_top = arch_y(px) - 0.012
        cyl(m, (px, 0.10, 0.0), (px, y_top, 0.0), 0.0085, 0.0085, 6, 'wrought_iron_dark')
        # Forged spear-tip crest ornaments rising gracefully inside the arched transom zone
        if idx % 2 == 0:
            lathe(m, [(0.007, 0.0), (0.019, 0.032), (0.004, 0.095)], 6, 'wrought_iron_dark', at=(px, 2.03, 0.0))

    # 4. Ornate 1941 Henry Doelger C-Scroll & S-Scroll Wrought-Iron Volutes (matching ent_02!)
    for bay_cx in (0.42, 1.23):
        # Upper arched lunette paired facing C-scrolls (y = 2.04..2.38)
        scroll_volute(m, bay_cx - 0.15, 2.18, 0.0, 0.125, 0.115, -0.3, PI * 1.45, 0.0075, 'wrought_iron_dark', segs=12, spiral=0.22)
        scroll_volute(m, bay_cx + 0.15, 2.18, 0.0, 0.125, 0.115, PI + 0.3, -PI * 0.45, 0.0075, 'wrought_iron_dark', segs=12, spiral=0.22)
        # Main upper panel sculpted diamond & opposing C-scroll filigree cartouche (y = 1.15..1.88)
        scroll_volute(m, bay_cx - 0.14, 1.50, 0.0, 0.12, 0.18, -PI * 0.45, PI * 0.85, 0.0075, 'wrought_iron_dark', segs=12, spiral=0.18)
        scroll_volute(m, bay_cx + 0.14, 1.50, 0.0, 0.12, 0.18, PI * 0.15, PI * 1.45, 0.0075, 'wrought_iron_dark', segs=12, spiral=0.18)
        # Central elongated wrought-iron diamond medallion in each panel
        diam = [(bay_cx, 1.24, 0.0), (bay_cx + 0.12, 1.50, 0.0), (bay_cx, 1.76, 0.0), (bay_cx - 0.12, 1.50, 0.0), (bay_cx, 1.24, 0.0)]
        tube_path(m, diam, [0.0075] * len(diam), 6, 'wrought_iron_dark')
        # Lower bay decorative opposing scrollwork (y = 0.24..0.82)
        scroll_volute(m, bay_cx - 0.14, 0.54, 0.0, 0.12, 0.16, -PI * 0.35, PI * 1.05, 0.0075, 'wrought_iron_dark', segs=11, spiral=0.20)
        scroll_volute(m, bay_cx + 0.14, 0.54, 0.0, 0.12, 0.16, PI * 0.0, PI * 1.35, 0.0075, 'wrought_iron_dark', segs=11, spiral=0.20)
        # Small decorative central ring medallions
        scroll_volute(m, bay_cx, 0.54, 0.0, 0.055, 0.055, 0.0, TAU, 0.007, 'wrought_iron_dark', segs=12)

    # 5. Solid Forged Lockbox Plate, Brass Deadbolt Cylinders & Pull Handles (at latch edge x = 1.54 & center)
    box(m, (W - 0.085, 1.02, 0.0), (0.12, 0.24, 0.044), 'wrought_iron_dark')
    box(m, (W * 0.5, 1.02, 0.0), (0.09, 0.20, 0.040), 'wrought_iron_dark')
    for fz in (1.0, -1.0):
        lathe(m, [(0.024, 0.0), (0.022, 0.012)], 10, 'plaque_brass', at=(W - 0.085, 1.08, fz * 0.022), axis=(0, 0, fz))
        tube_path(m, [
            (W - 0.085, 0.93, fz * 0.022), (W - 0.085, 0.94, fz * 0.068),
            (W - 0.085, 1.01, fz * 0.072), (W - 0.085, 1.02, fz * 0.022),
        ], [0.0075, 0.0075, 0.0085, 0.0075], 6, 'plaque_brass')

    # 6. Riveted Vintage "1849" House-Number Plaque mounted on right upper frieze (x = 1.23, y = 1.88, z = +0.022)
    px_q, py_q = 1.23, 1.88
    # Decorative cast-brass framed backing + clean non-overlapping brass crown crest + pastel-mint enameled "1849" plate
    box(m, (px_q, py_q, 0.020), (0.31, 0.145, 0.016), 'plaque_brass')
    box(m, (px_q, py_q + 0.082, 0.020), (0.115, 0.020, 0.014), 'plaque_brass')
    box(m, (px_q, py_q, 0.029), (0.268, 0.106, 0.008), 'plaque_enamel_mint')


def build_patio_lemon_cafe(m):
    """Open-Air Center Patio Ensemble (1.56 x 1.72 x 1.24 m, fits 1.92 x 1.60 m `center_patio`):
    California Meyer lemon tree w/ glossy foliage & 10 golden lemons in fired terracotta pot +
    wrought-iron & honed-marble bistro café table w/ espresso cups and 2 scrolled bistro chairs.
    Floor center (0, 0, 0); faces +Z."""
    # 1. Fired California Terracotta Pot & Saucer with Meyer Lemon Tree (at x = -0.44, z = -0.22)
    lx, lz = -0.44, -0.22
    lathe(m, [(0.165, 0.0), (0.185, 0.014), (0.190, 0.042), (0.178, 0.045), (0.168, 0.018)], 18, 'terracotta_pot', at=(lx, 0.0, lz))
    lathe(m, [
        (0.145, 0.018), (0.162, 0.09), (0.195, 0.34), (0.214, 0.365),
        (0.216, 0.430), (0.200, 0.438), (0.182, 0.425), (0.172, 0.365),
    ], 18, 'terracotta_pot', at=(lx, 0.0, lz))
    lathe(m, [(0.176, 0.0), (0.140, 0.024), (0.0, 0.036)], 12, 'soil_dark', at=(lx, 0.378, lz))

    # Gnarled curving citrus trunk & 6 ascending branches
    tube_path(m, [
        (lx, 0.39, lz), (lx + 0.02, 0.66, lz + 0.015), (lx - 0.015, 0.94, lz - 0.015),
        (lx + 0.01, 1.22, lz + 0.01), (lx - 0.005, 1.46, lz),
    ], [0.030, 0.025, 0.021, 0.016, 0.010], 8, 'citrus_bark')
    c_branches = [
        [(lx + 0.01, 0.80, lz), (lx - 0.16, 1.04, lz + 0.12), (lx - 0.24, 1.22, lz + 0.18)],
        [(lx - 0.01, 0.88, lz), (lx + 0.18, 1.12, lz - 0.10), (lx + 0.28, 1.28, lz - 0.16)],
        [(lx + 0.01, 0.98, lz), (lx + 0.16, 1.24, lz + 0.18), (lx + 0.24, 1.42, lz + 0.24)],
        [(lx - 0.01, 1.06, lz), (lx - 0.18, 1.32, lz - 0.15), (lx - 0.26, 1.50, lz - 0.20)],
        [(lx + 0.01, 1.20, lz), (lx + 0.15, 1.46, lz + 0.04), (lx + 0.22, 1.62, lz + 0.06)],
        [(lx, 1.34, lz), (lx - 0.08, 1.56, lz + 0.10), (lx + 0.04, 1.68, lz - 0.04)],
    ]
    for br in c_branches:
        tube_path(m, br, [0.012, 0.008, 0.005], 6, 'citrus_bark')

    # Airy glossy Meyer lemon leaf rosettes (double-sided 3mm manifold elliptical leaves!)
    def add_citrus_spray(center, radius, seed_i):
        cx, cy, cz = center
        n_l = 8
        for k in range(n_l):
            ang = TAU * k / n_l + seed_i * 0.618 * TAU
            elev = -0.28 + 0.90 * ((k * 5 + seed_i * 3) % 9) / 8.0
            dv = Vector((math.cos(ang) * math.cos(elev), math.sin(elev), math.sin(ang) * math.cos(elev))).normalized()
            sv = dv.cross(Vector((0, 1, 0)))
            if sv.length < 0.05:
                sv = Vector((1, 0, 0))
            sv.normalize()
            uv = sv.cross(dv).normalized()
            L = radius * (0.85 + 0.30 * ((k + seed_i) % 3) / 2.0)
            W_l = L * 0.44
            p0 = Vector((cx, cy, cz)) + dv * (radius * 0.12)
            p1 = p0 + dv * (L * 0.45) + sv * W_l + uv * (L * 0.07)
            p2 = p0 + dv * L - uv * (L * 0.05)
            p3 = p0 + dv * (L * 0.45) - sv * W_l + uv * (L * 0.07)
            toff = uv * 0.0025
            va, vb, vc, vd = m.vert(p0 + toff), m.vert(p1 + toff), m.vert(p2 + toff), m.vert(p3 + toff)
            ba, bb, bc, bd = m.vert(p0 - toff), m.vert(p1 - toff), m.vert(p2 - toff), m.vert(p3 - toff)
            m.face((va, vb, vc, vd), 'citrus_leaf')
            m.face((bd, bc, bb, ba), 'citrus_leaf')

    spray_sites = [
        ((lx - 0.24, 1.22, lz + 0.18), 0.16), ((lx + 0.28, 1.28, lz - 0.16), 0.16),
        ((lx + 0.24, 1.42, lz + 0.24), 0.16), ((lx - 0.26, 1.50, lz - 0.20), 0.16),
        ((lx + 0.22, 1.62, lz + 0.06), 0.16), ((lx + 0.04, 1.66, lz - 0.04), 0.17),
        ((lx - 0.14, 1.12, lz + 0.12), 0.15), ((lx + 0.14, 1.20, lz - 0.08), 0.15),
        ((lx + 0.10, 1.38, lz + 0.16), 0.16), ((lx - 0.16, 1.42, lz - 0.12), 0.15),
        ((lx - 0.04, 1.54, lz + 0.12), 0.16), ((lx + 0.08, 1.52, lz - 0.14), 0.15),
        ((lx - 0.22, 1.38, lz + 0.02), 0.15), ((lx + 0.24, 1.46, lz - 0.02), 0.15),
    ]
    for idx, (pos, rad) in enumerate(spray_sites):
        add_citrus_spray(pos, rad, idx + 1)

    # 10 Bright Sculpted California Meyer Lemons hanging visibly from the citrus canopy!
    lemon_sites = [
        (lx - 0.21, 1.14, lz + 0.20), (lx + 0.25, 1.20, lz - 0.15),
        (lx + 0.21, 1.35, lz + 0.25), (lx - 0.23, 1.42, lz - 0.19),
        (lx + 0.18, 1.55, lz + 0.09), (lx - 0.06, 1.58, lz + 0.16),
        (lx + 0.09, 1.45, lz - 0.18), (lx - 0.18, 1.30, lz - 0.05),
        (lx + 0.14, 1.24, lz + 0.14), (lx - 0.02, 1.34, lz + 0.22),
    ]
    for (fx, fy, fz) in lemon_sites:
        # Authentic pointed lemon ellipsoid profile (height 0.072 m, diameter 0.054 m)
        lathe(m, [
            (0.001, -0.036), (0.014, -0.028), (0.027, -0.010),
            (0.028, 0.008), (0.018, 0.026), (0.005, 0.034), (0.001, 0.038),
        ], 10, 'meyer_lemon', at=(fx, fy, fz))

    # 2. Round Honed-Marble & Scrolled Wrought-Iron Bistro Café Table (at x = +0.26, z = +0.08)
    tx, tz = 0.26, 0.08
    lathe(m, [(0.315, 0.706), (0.322, 0.712), (0.322, 0.732), (0.312, 0.738)], 22, 'hearth_marble', at=(tx, 0.0, tz))
    # Thin wrought-iron edge apron ring under marble top
    lathe(m, [(0.324, 0.702), (0.324, 0.720)], 22, 'wrought_iron_dark', at=(tx, 0.0, tz), caps=(False, False))
    # Central iron stem + 3 gracefully scrolled tripod legs
    cyl(m, (tx, 0.14, tz), (tx, 0.706, tz), 0.018, 0.015, 10, 'wrought_iron_dark')
    for k in range(3):
        a = TAU * k / 3.0 + 0.3
        ca, sa = math.cos(a), math.sin(a)
        tube_path(m, [
            (tx + 0.015 * ca, 0.28, tz + 0.015 * sa),
            (tx + 0.14 * ca, 0.18, tz + 0.14 * sa),
            (tx + 0.26 * ca, 0.05, tz + 0.26 * sa),
            (tx + 0.29 * ca, 0.008, tz + 0.29 * sa),
        ], [0.011, 0.010, 0.009, 0.009], 6, 'wrought_iron_dark')
        # Upper brace strut under tabletop
        cyl(m, (tx + 0.015 * ca, 0.56, tz + 0.015 * sa), (tx + 0.24 * ca, 0.702, tz + 0.24 * sa), 0.007, 0.007, 6, 'wrought_iron_dark')
    # Two ceramic espresso cups & saucers on table
    for (ex, ez) in [(tx - 0.12, tz + 0.10), (tx + 0.13, tz - 0.08)]:
        lathe(m, [(0.048, 0.0), (0.062, 0.008), (0.054, 0.010), (0.0, 0.006)], 12, 'ceramic_cream', at=(ex, 0.738, ez))
        lathe(m, [(0.024, 0.006), (0.032, 0.052), (0.028, 0.054), (0.022, 0.012)], 12, 'ceramic_terracotta', at=(ex, 0.738, ez))

    # 3. Two Scrolled Wrought-Iron Bistro Chairs angled naturally toward the table
    def add_bistro_chair(cx, cz, yaw_deg):
        mk = m.mark()
        # Four slender slightly splayed iron legs + circular seat ring + cross stretchers
        for sx in (-0.17, 0.17):
            cyl(m, (sx * 1.08, 0.0, 0.17), (sx, 0.43, 0.15), 0.008, 0.008, 6, 'wrought_iron_dark')
            tube_path(m, [
                (sx * 1.08, 0.0, -0.18), (sx, 0.43, -0.15), (sx * 1.02, 0.66, -0.18), (sx * 0.96, 0.84, -0.20),
            ], [0.008, 0.008, 0.008, 0.0075], 6, 'wrought_iron_dark')
        # Curved iron backrest top rail + central heart/C-scroll volutes
        tube_path(m, [
            (-0.165, 0.835, -0.20), (-0.08, 0.865, -0.21), (0.0, 0.875, -0.212),
            (0.08, 0.865, -0.21), (0.165, 0.835, -0.20),
        ], [0.0075] * 5, 6, 'wrought_iron_dark')
        cyl(m, (-0.17, 0.56, -0.165), (0.17, 0.56, -0.165), 0.006, 0.006, 6, 'wrought_iron_dark')
        scroll_volute(m, -0.065, 0.71, -0.19, 0.062, 0.095, -0.4, PI * 1.4, 0.006, 'wrought_iron_dark', segs=10, spiral=0.18)
        scroll_volute(m,  0.065, 0.71, -0.19, 0.062, 0.095, PI + 0.4, -PI * 0.4, 0.006, 'wrought_iron_dark', segs=10, spiral=0.18)
        # Round iron seat frame & plump flax-linen tie-on seat cushion
        lathe(m, [(0.195, 0.422), (0.198, 0.436)], 16, 'wrought_iron_dark', at=(0.0, 0.0, 0.0))
        cushion(m, (0.0, 0.452, 0.0), (0.37, 0.044, 0.36), 'linen_flax', crown=0.010, pinch=0.14, seed=41)
        m.place(mk, at=(cx, 0.0, cz), q=Quaternion((0, 1, 0), math.radians(yaw_deg)))

    add_bistro_chair(-0.08, 0.42, 132.0)
    add_bistro_chair(0.58, -0.16, -62.0)


def build_tandem_garage_laundry_bench(m):
    """Tandem Garage Laundry & Woodworker's Bench Station (3.00 x 1.68 x 0.74 m):
    side-by-side front-load Washer & Dryer w/ `porthole_glass:clear-glass` doors & `:chrome` rings under
    solid Douglas fir folding counter + deep porcelain utility sink w/ `:chrome` faucet + heavy Douglas fir
    workbench w/ cast-iron `vise:metallic`, tool pegboard & hanging chrome tools.
    Floor center (0, 0, 0); back flush at z = -0.37; faces +Z."""
    # 1. Side-by-Side Front-Load Washer (x = -1.14) & Dryer (x = -0.46), each 0.62 x 0.85 x 0.66 m
    for idx, wx in enumerate((-1.14, -0.46)):
        rounded_slab(m, (wx, 0.43, -0.02), (0.62, 0.85, 0.66), 0.020, 'enamel_appliance_cream', segs_corner=2, bevel_y=0.008)
        # Control panel fascia band at top front (y = 0.72..0.84)
        box(m, (wx, 0.78, 0.312), (0.58, 0.11, 0.014), 'enamel_appliance_cream')
        # Chrome central cycle dial + status knob
        lathe(m, [(0.028, 0.0), (0.026, 0.018), (0.022, 0.024)], 12, 'polished_chrome', at=(wx, 0.78, 0.318), axis=(0, 0, 1))
        if idx == 0:
            # Washer detergent pull drawer on top-left
            rounded_slab(m, (wx - 0.18, 0.78, 0.318), (0.16, 0.075, 0.012), 0.006, 'enamel_appliance_cream', segs_corner=1, bevel_y=0.003)
        # Sculpted Chrome Porthole Door Ring + Recessed Inner Drum + Transparent Curved Clear Glass (`porthole_glass:clear-glass`)
        py = 0.44
        lathe(m, [
            (0.205, 0.0), (0.212, 0.016), (0.195, 0.032), (0.155, 0.032), (0.148, 0.012),
        ], 20, 'polished_chrome', at=(wx, py, 0.310), axis=(0, 0, 1), caps=(False, False))
        # Dark recessed stainless drum interior behind glass
        lathe(m, [(0.146, 0.0), (0.146, 0.010)], 18, 'oven_dark_cavity', at=(wx, py, 0.304), axis=(0, 0, 1))
        # Clear tinted glass porthole dome (`AlphaMode::Blend`, `F_GLASS`)
        lathe(m, [(0.152, 0.0), (0.125, 0.020), (0.070, 0.032), (0.002, 0.035)], 16, 'porthole_clear_glass', at=(wx, py, 0.315), axis=(0, 0, 1), caps=(False, True))

    # Continuous Douglas Fir Butcher-Block Folding Counter over W/D (x = -1.48..-0.12, y = 0.87..0.91)
    rounded_slab(m, (-0.80, 0.892, -0.01), (1.36, 0.042, 0.70), 0.012, 'douglas_fir_bench', segs_corner=2, bevel_y=0.006)
    # Woven laundry basket + detergent bottle on folding counter
    lathe(m, [(0.14, 0.0), (0.185, 0.24), (0.192, 0.26), (0.175, 0.26), (0.132, 0.02)], 16, 'laundry_basket_weave', at=(-1.12, 0.913, 0.02))
    rounded_slab(m, (-0.42, 1.035, -0.14), (0.14, 0.24, 0.10), 0.020, 'detergent_teal', segs_corner=2, bevel_y=0.008)
    cyl(m, (-0.42, 1.155, -0.14), (-0.42, 1.195, -0.14), 0.022, 0.020, 8, 'enamel_appliance_cream')

    # 2. Deep Utility Laundry Sink on Steel Legs (x = +0.18, width = 0.56 m)
    ux = 0.18
    for sx in (ux - 0.24, ux + 0.24):
        for sz in (-0.28, 0.22):
            cyl(m, (sx, 0.0, sz), (sx, 0.56, sz), 0.015, 0.015, 8, 'garage_vise_metal')
    box(m, (ux, 0.22, -0.03), (0.50, 0.022, 0.50), 'plywood_shelf')
    # Deep hollow rectangular laundry tub (`y = 0.56..0.89`) + high-arc chrome utility faucet
    hollow_rect_basin(m, (ux, 0.89, -0.03), 0.56, 0.54, 0.33, 0.036, 'enamel_white_porcelain', divider=False)
    curved_faucet(m, (ux, 0.89, -0.275), height=0.25, reach=0.18, paint='polished_chrome', dir_z=1.0, radius=0.009)
    lathe(m, [(0.028, 0.0), (0.028, 0.005)], 10, 'polished_chrome', at=(ux, 0.598, -0.03))

    # 3. Heavy 1940s Douglas Fir Garage Woodworker's Bench (x = +0.99, width = 1.02 m) + Pegboard & Vise!
    bx = 0.99
    # Four sturdy 4x4 Douglas fir timber legs + lower stretcher frame + plywood lower shelf
    for sx in (bx - 0.45, bx + 0.45):
        for sz in (-0.30, 0.28):
            box(m, (sx, 0.43, sz), (0.075, 0.86, 0.075), 'douglas_fir_bench')
    box(m, (bx, 0.22, -0.01), (0.94, 0.030, 0.60), 'plywood_shelf')
    # Thick laminated butcher-block Douglas fir worktop (y = 0.85..0.915 m)
    rounded_slab(m, (bx, 0.885, 0.0), (1.02, 0.064, 0.68), 0.012, 'douglas_fir_bench', segs_corner=2, bevel_y=0.008)
    # Heavy Cast-Iron Bench Vise mounted at front-left corner (`vise:metallic`) + Chrome T-bar screw handle
    vx, vz = bx - 0.36, 0.34
    box(m, (vx, 0.925, vz - 0.04), (0.14, 0.095, 0.14), 'garage_vise_metal')
    box(m, (vx, 0.94, vz + 0.04), (0.14, 0.085, 0.042), 'garage_vise_metal')
    cyl(m, (vx, 0.92, vz + 0.05), (vx, 0.92, vz + 0.12), 0.014, 0.014, 8, 'polished_chrome')
    cyl(m, (vx - 0.10, 0.92, vz + 0.115), (vx + 0.10, 0.92, vz + 0.115), 0.007, 0.007, 6, 'polished_chrome')
    # Perforated Rear Tool Pegboard Backpanel (y = 0.91..1.66 m, z = -0.355) with Wooden Frame & Hanging Tools
    box(m, (bx, 1.29, -0.355), (1.00, 0.74, 0.024), 'pegboard_tan')
    for fy in (0.93, 1.655):
        box(m, (bx, fy, -0.342), (1.02, 0.036, 0.042), 'douglas_fir_bench')
    for fx in (bx - 0.49, bx + 0.49):
        box(m, (fx, 1.29, -0.342), (0.036, 0.74, 0.042), 'douglas_fir_bench')
    # Hanging Chrome Combination Wrenches (graduated set of 4)
    for k, (wx_t, wlen) in enumerate([(bx - 0.32, 0.28), (bx - 0.24, 0.24), (bx - 0.16, 0.20), (bx - 0.09, 0.16)]):
        box(m, (wx_t, 1.46 - wlen * 0.5, -0.328), (0.016, wlen, 0.007), 'polished_chrome')
        lathe(m, [(0.018, 0.0), (0.018, 0.008)], 8, 'polished_chrome', at=(wx_t, 1.46, -0.328), axis=(0, 0, 1))
    # Hanging Claw Hammer + Handsaw on right pegboard
    cyl(m, (bx + 0.08, 1.18, -0.326), (bx + 0.08, 1.48, -0.326), 0.012, 0.014, 8, 'warm_oak')
    box(m, (bx + 0.08, 1.49, -0.324), (0.11, 0.028, 0.024), 'garage_vise_metal')
    box(m, (bx + 0.28, 1.26, -0.330), (0.08, 0.38, 0.005), 'polished_chrome')
    rounded_slab(m, (bx + 0.29, 1.48, -0.326), (0.11, 0.10, 0.022), 0.016, 'warm_oak', segs_corner=2, bevel_y=0.004)
    # Red steel hardware bin on benchtop
    rounded_slab(m, (bx + 0.30, 0.985, -0.14), (0.28, 0.14, 0.18), 0.014, 'toolbox_red', segs_corner=2, bevel_y=0.004)


def build_rear_wet_bar(m):
    """Rear Garden Family Suite Mid-Century Walnut & Emerald-Zellige Wet Bar (2.20 x 2.16 x 1.18 m):
    fluted walnut base cabinets w/ `:brass` pulls, cantilevered honed dark-granite bar top, recessed
    hammered `:brass` prep bar sink & gooseneck faucet, emerald-sage zellige tile backsplash, two floating
    walnut liquor shelves w/ wine bottles, brass shaker & `bar_glass:clear-glass` glassware, plus 2 walnut &
    cognac-leather bar stools with `:brass` footrest rings.
    Floor center (0, 0, 0); back flush at z = -0.59; stools extend to z = +0.59; faces +Z."""
    # 1. Walnut Wet Bar Base Cabinet (x = -1.10..+1.10, z = -0.58..-0.02, y = 0..0.98 m)
    box(m, (0.0, 0.045, -0.32), (2.14, 0.09, 0.48), 'walnut_wood')
    # Split base cleanly under brass prep bar sink (x = -0.84..-0.36, z = -0.48..-0.14)
    box(m, (-0.97, 0.52, -0.30), (0.26, 0.88, 0.54), 'walnut_wood')
    box(m, (-0.60, 0.42, -0.30), (0.48, 0.68, 0.54), 'walnut_wood')
    box(m, (0.37, 0.52, -0.30), (1.46, 0.88, 0.54), 'walnut_wood')
    # Fluted walnut front paneling across the bar guest side (+Z = -0.02) with vertical brass accent pulls
    for bx in (-0.82, -0.28, 0.28, 0.82):
        box(m, (bx, 0.53, -0.018), (0.50, 0.84, 0.022), 'fluted_oak')
    for px in (-0.54, 0.54):
        cyl(m, (px, 0.62, 0.002), (px, 0.78, 0.002), 0.006, 0.006, 6, 'bar_brass')
    # 2. Cantilevered Honed Dark-Granite Bar Countertop (y = 0.98..1.02 m, overhangs to z = +0.10!)
    # Framed cleanly around recessed brass bar sink cutout (x = -0.80..-0.40, z = -0.46..-0.14)
    rounded_slab(m, (-0.95, 1.00, -0.24), (0.30, 0.042, 0.68), 0.012, 'granite_counter_dark', segs_corner=2, bevel_y=0.006)
    rounded_slab(m, (0.35, 1.00, -0.24), (1.50, 0.042, 0.68), 0.012, 'granite_counter_dark', segs_corner=2, bevel_y=0.006)
    box(m, (-0.60, 1.00, -0.52), (0.42, 0.042, 0.12), 'granite_counter_dark')
    box(m, (-0.60, 1.00, -0.02), (0.42, 0.042, 0.24), 'granite_counter_dark')
    # Recessed Hammered Brass Prep Bar Sink (`bar_sink:brass`) + Slim Brass Gooseneck Faucet
    hollow_rect_basin(m, (-0.60, 0.992, -0.30), 0.39, 0.31, 0.18, 0.012, 'bar_brass', divider=False)
    lathe(m, [(0.026, 0.0), (0.026, 0.005)], 10, 'bar_brass', at=(-0.60, 0.826, -0.30))
    curved_faucet(m, (-0.60, 1.020, -0.50), height=0.26, reach=0.16, paint='bar_brass', dir_z=1.0, radius=0.0085, cross_handles=False)
    cyl(m, (-0.53, 1.020, -0.50), (-0.53, 1.065, -0.50), 0.010, 0.008, 8, 'bar_brass')

    # 3. Glazed Emerald-Sage Zellige Backsplash Wall + Walnut Framing + Floating Glassware Shelves (y = 1.02..2.14)
    box(m, (0.0, 1.58, -0.572), (2.16, 1.12, 0.032), 'emerald_zellige_tile')
    for sx in (-1.09, 1.09):
        box(m, (sx, 1.58, -0.555), (0.040, 1.14, 0.062), 'walnut_wood')
    box(m, (0.0, 2.145, -0.555), (2.20, 0.036, 0.062), 'walnut_wood')
    for sy in (1.44, 1.82):
        rounded_slab(m, (0.0, sy, -0.43), (2.06, 0.034, 0.26), 0.008, 'walnut_wood', segs_corner=2, bevel_y=0.005)
        for bx in (-0.82, 0.0, 0.82):
            box(m, (bx, sy - 0.04, -0.52), (0.014, 0.055, 0.09), 'bar_brass')
    # Stocked Upper Shelves: Emerald Wine Bottles, Brass Cocktail Shaker & Clear Crystal Glassware (`bar_glass:clear-glass`)
    for (bx, by, bz) in [(-0.84, 1.457, -0.44), (-0.72, 1.457, -0.46), (-0.60, 1.457, -0.43), (0.68, 1.837, -0.45), (0.80, 1.837, -0.44)]:
        lathe(m, [(0.036, 0.0), (0.038, 0.17), (0.015, 0.22), (0.014, 0.29), (0.016, 0.30)], 12, 'wine_bottle_green', at=(bx, by, bz))
    # Brushed brass cocktail shaker on lower shelf
    lathe(m, [(0.032, 0.0), (0.044, 0.14), (0.036, 0.18), (0.022, 0.21), (0.020, 0.235)], 12, 'bar_brass', at=(0.14, 1.457, -0.41))
    # Clear crystal whiskey decanter & 4 stemmed coupe/rocks glasses (`AlphaMode::Blend`, `F_GLASS`!)
    lathe(m, [(0.052, 0.0), (0.056, 0.13), (0.022, 0.16), (0.022, 0.21), (0.030, 0.23), (0.024, 0.25)], 14, 'bar_crystal_glass', at=(-0.10, 1.457, -0.42))
    for gx in (0.36, 0.50, 0.64):
        lathe(m, [(0.032, 0.0), (0.006, 0.010), (0.006, 0.085), (0.046, 0.108), (0.048, 0.142), (0.044, 0.142), (0.040, 0.106)], 12, 'bar_crystal_glass', at=(gx, 1.457, -0.40))
    for gx in (-0.36, -0.22, -0.08):
        lathe(m, [(0.032, 0.0), (0.036, 0.095), (0.033, 0.095), (0.029, 0.010)], 12, 'bar_crystal_glass', at=(gx, 1.837, -0.40))

    # 4. Two Mid-Century Walnut & Cognac-Leather Counter Bar Stools tucked in front (`z = +0.34`)
    for sx in (-0.42, 0.42):
        mk = m.mark()
        for lx in (-0.16, 0.16):
            for lz in (-0.16, 0.16):
                cyl(m, (lx * 1.24, 0.0, lz * 1.24), (lx * 0.92, 0.68, lz * 0.92), 0.013, 0.020, 8, 'walnut_wood')
        # Circular brass footrest ring at y = 0.25 m
        n_fr = 16
        fr_pts = [(0.195 * math.cos(TAU * i / n_fr), 0.25, 0.195 * math.sin(TAU * i / n_fr)) for i in range(n_fr + 1)]
        tube_path(m, fr_pts, [0.007] * len(fr_pts), 6, 'bar_brass')
        # Plump cognac-leather bar seat + curved low lumbar backrest (facing bar `-Z`)
        cushion(m, (0.0, 0.71, 0.0), (0.40, 0.075, 0.38), 'cognac_leather', crown=0.014, pinch=0.14, seed=55)
        cushion(m, (0.0, 0.87, 0.16), (0.39, 0.16, 0.065), 'cognac_leather', crown=0.012, pinch=0.12, seed=56)
        # Rear walnut backrest uprights
        for lx in (-0.14, 0.14):
            cyl(m, (lx, 0.68, 0.15), (lx, 0.87, 0.17), 0.012, 0.010, 6, 'walnut_wood')
        m.place(mk, at=(sx, 0.0, 0.34))


def build_bedroom_wardrobe_dresser(m):
    """Mid-Century Solid Walnut 6-Drawer Double Dresser & Matching Walnut-Framed Beveled Wall Mirror
    (`1.46 x 1.86 x 0.48 m`, for rear garden bedrooms `bed_left` & `bed_right`):
    splayed tapered legs, 6 beveled drawers w/ `:brass` pulls, linen table lamp, travertine jewelry dish &
    books, plus rounded-corner walnut-framed `mirror:chrome` wall mirror centered above.
    Floor center (0, 0, 0); back flush at z = -0.24; faces +Z."""
    # 1. Splayed Tapered Walnut Legs & Base Plinth Frame (0.16 m floor clearance)
    for sx in (-0.62, 0.62):
        for sz in (-0.17, 0.17):
            cyl(m, (sx * 1.05, 0.0, sz * 1.12), (sx, 0.175, sz), 0.016, 0.025, 9, 'walnut_wood')
    rounded_slab(m, (0.0, 0.185, 0.0), (1.44, 0.036, 0.46), 0.016, 'walnut_wood', segs_corner=2, bevel_y=0.006)
    # 2. Chamfered Walnut 6-Drawer Carcass (y = 0.20..0.82 m)
    box(m, (0.0, 0.505, -0.012), (1.42, 0.61, 0.44), 'walnut_wood')
    rounded_slab(m, (0.0, 0.805, 0.0), (1.46, 0.032, 0.48), 0.018, 'walnut_wood', segs_corner=2, bevel_y=0.006)
    # Six Individually Beveled Walnut Drawer Fronts (2 columns x 3 rows) w/ Sculpted Brass Bar Pulls (`pulls:brass`)
    for col_x in (-0.345, 0.345):
        for row_y in (0.315, 0.505, 0.695):
            rounded_slab(m, (col_x, row_y, 0.220), (0.67, 0.172, 0.024), 0.008, 'walnut_wood', segs_corner=2, bevel_y=0.005)
            # Twin slim mid-century brass bar pulls
            cyl(m, (col_x - 0.10, row_y, 0.246), (col_x + 0.10, row_y, 0.246), 0.006, 0.006, 6, 'pulls_brass')
            for px in (col_x - 0.08, col_x + 0.08):
                cyl(m, (px, row_y, 0.228), (px, row_y, 0.246), 0.005, 0.005, 6, 'pulls_brass')

    # 3. Styled Dresser Top: Ceramic & Linen Lamp + Travertine Catch-All Dish + Stacked Linen Books
    lx, lz = 0.52, -0.02
    lathe(m, [(0.062, 0.0), (0.095, 0.05), (0.102, 0.14), (0.072, 0.22), (0.032, 0.26)], 14, 'ceramic_cream', at=(lx, 0.821, lz))
    cyl(m, (lx, 1.075, lz), (lx, 1.135, lz), 0.012, 0.012, 8, 'pulls_brass')
    lathe(m, [
        (0.160, 0.0), (0.162, 0.008), (0.138, 0.225), (0.132, 0.230), (0.128, 0.222), (0.152, 0.008),
    ], 18, 'lamp_linen_shade', at=(lx, 1.08, lz), caps=(False, False))
    lathe(m, [(0.085, 0.0), (0.105, 0.008), (0.108, 0.022), (0.098, 0.024), (0.092, 0.010), (0.0, 0.010)], 16, 'hearth_marble', at=(-0.10, 0.821, 0.04))
    q_bk = Quaternion((0, 1, 0), math.radians(7.0))
    box(m, (-0.48, 0.836, 0.02), (0.28, 0.028, 0.21), 'book_navy', q=q_bk)
    box(m, (-0.47, 0.862, 0.02), (0.23, 0.024, 0.17), 'book_olive', q=Quaternion((0, 1, 0), math.radians(-5.0)))

    # 4. Matching Rounded-Corner Walnut-Framed Beveled Wall Mirror (`mirror:chrome`, y = 0.98..1.86 m)
    ym_c, zm0 = 1.42, -0.235
    outer_pts = rounded_rect_pts(0.88, 0.86, 0.08, segs_corner=4)
    inner_pts = rounded_rect_pts(0.79, 0.77, 0.055, segs_corner=4)
    r_ob = [m.vert((px, ym_c + pz, zm0)) for (px, pz) in outer_pts]
    r_of = [m.vert((px, ym_c + pz, zm0 + 0.040)) for (px, pz) in outer_pts]
    r_if = [m.vert((px, ym_c + pz, zm0 + 0.040)) for (px, pz) in inner_pts]
    r_ib = [m.vert((px, ym_c + pz, zm0 + 0.018)) for (px, pz) in inner_pts]
    cm = (0.0, ym_c, zm0 + 0.02)
    _bridge(m, [r_ob, r_of, r_if, r_ib], [cm] * 4, 'walnut_wood')
    fi_gm = len(m.f)
    m.face(r_ib, 'mirror_chrome')
    m.orient_cap(fi_gm, (0, 0, 1))


def build_living_built_in_bookshelf(m):
    """Mid-century SF Sunset built-in fluted walnut bookcase (1.10 m wide x 2.55 m tall x 0.36 m deep):
    warm cream recessed back panel, fluted walnut lower cabinet doors w/ brass pulls, 6 thick walnut
    shelves on brass pins, varied colorful linen hardcover book stacks (vertical + horizontal),
    vinyl LP sleeves, matte terracotta & sage ceramic vessels, and a sculpted trailing pothos plant
    cascading from the upper shelf.
    Floor center (0, 0, 0); back flush at z = -0.18; faces +Z."""
    w, h, d = 1.10, 2.55, 0.36
    hw, hd = w * 0.5, d * 0.5
    # 1. Recessed toe-kick plinth (y = 0..0.08) + solid walnut outer carcass & fluted side pilasters
    box(m, (0.0, 0.04, -0.02), (w - 0.06, 0.08, d - 0.04), 'walnut_wood')
    # Left & right thick walnut cheeks (0.036 m thick)
    box(m, (-hw + 0.018, h * 0.5, 0.0), (0.036, h, d), 'walnut_wood')
    box(m, (hw - 0.018, h * 0.5, 0.0), (0.036, h, d), 'walnut_wood')
    # Sculpted vertical fluted walnut front pilaster trims along outer stiles
    box(m, (-hw + 0.028, h * 0.5, hd - 0.008), (0.048, h - 0.08, 0.022), 'fluted_walnut')
    box(m, (hw - 0.028, h * 0.5, hd - 0.008), (0.048, h - 0.08, 0.022), 'fluted_walnut')
    # Warm cream recessed plaster/painted back panel (z = -0.168) for high contrast behind books
    box(m, (0.0, h * 0.5, -hd + 0.012), (w - 0.072, h - 0.12, 0.018), 'painted_cream_wood')
    # Stepped walnut crown cornice at top (y = 2.48..2.55)
    rounded_slab(m, (0.0, h - 0.045, 0.005), (w + 0.016, 0.036, d + 0.018), 0.010, 'walnut_wood', segs_corner=2, bevel_y=0.005)
    rounded_slab(m, (0.0, h - 0.015, 0.012), (w + 0.044, 0.030, d + 0.036), 0.012, 'walnut_wood', segs_corner=2, bevel_y=0.005)

    # 2. Lower fluted walnut cabinet doors (y = 0.08..0.64) + brushed-brass vertical pulls
    box(m, (0.0, 0.095, 0.0), (w - 0.072, 0.028, d - 0.02), 'walnut_wood')
    for dx in (-0.255, 0.255):
        box(m, (dx, 0.365, hd - 0.016), (0.495, 0.535, 0.024), 'fluted_walnut')
    for px in (-0.032, 0.032):
        cyl(m, (px, 0.43, hd + 0.008), (px, 0.57, hd + 0.008), 0.006, 0.006, 6, 'pulls_brass')
        cyl(m, (px, 0.45, hd - 0.008), (px, 0.45, hd + 0.008), 0.004, 0.004, 6, 'pulls_brass')
        cyl(m, (px, 0.55, hd - 0.008), (px, 0.55, hd + 0.008), 0.004, 0.004, 6, 'pulls_brass')

    # 3. Six thick walnut shelves (y = 0.65, 1.03, 1.38, 1.72, 2.06, 2.38) resting on brass shelf pins
    shelf_ys = [0.655, 1.035, 1.380, 1.720, 2.060, 2.385]
    for sy in shelf_ys:
        rounded_slab(m, (0.0, sy, 0.004), (w - 0.074, 0.030, d - 0.034), 0.008, 'walnut_wood', segs_corner=2, bevel_y=0.004)
        # 4 brass shelf pins tucked underneath each shelf
        for px in (-hw + 0.044, hw - 0.044):
            for pz in (-0.10, 0.11):
                cyl(m, (px, sy - 0.019, pz), (px + (0.012 if px < 0 else -0.012), sy - 0.019, pz), 0.0055, 0.0055, 6, 'pulls_brass')

    # Helper to place a crisp hardcover book (spine faces +Z)
    def add_book(cx, y_bot, cz, bw, bh, bd, paint, tilt_deg=0.0):
        q = Quaternion((0, 0, 1), math.radians(tilt_deg)) if abs(tilt_deg) > 0.1 else None
        box(m, (cx, y_bot + bh * 0.5, cz), (bw, bh, bd), paint, q=q)
        box(m, (cx, y_bot + bh * 0.5, cz - 0.004), (bw * 0.84, bh * 0.94, bd * 0.94), 'book_pages', q=q)

    # 4. Shelf 1 (y_top = 0.670): Vinyl LP record sleeves leaning in walnut rack + matte terracotta vase
    y1 = 0.670
    box(m, (-0.02, y1 + 0.14, 0.01), (0.018, 0.28, 0.28), 'walnut_wood')
    lp_paints = ['vinyl_sleeve_teal', 'book_cream', 'book_terracotta', 'vinyl_sleeve_mustard',
                 'book_navy', 'book_olive', 'book_cream', 'book_burgundy', 'vinyl_sleeve_teal', 'book_ochre']
    for k, lp in enumerate(lp_paints):
        lx = -0.46 + k * 0.034
        q_lp = Quaternion((0, 0, 1), math.radians(-6.0 + k * 0.5))
        box(m, (lx, y1 + 0.158, 0.005), (0.010, 0.315, 0.315), lp, q=q_lp)
    # Horizontal coffee-table book stack + sage ceramic bowl on right half of Shelf 1
    box(m, (0.24, y1 + 0.018, 0.02), (0.30, 0.034, 0.22), 'book_navy')
    box(m, (0.23, y1 + 0.048, 0.02), (0.25, 0.026, 0.19), 'book_cream')
    lathe(m, [(0.048, 0.0), (0.088, 0.035), (0.092, 0.085), (0.078, 0.095), (0.068, 0.045)], 14, 'ceramic_sage', at=(0.24, y1 + 0.061, 0.02))

    # 5. Shelf 2 (y_top = 1.050): Varied vertical hardcover books + brass bookend + sculpted terracotta vessel
    y2 = 1.050
    row2 = [
        (-0.45, 0.034, 0.24, 'book_navy'), (-0.41, 0.028, 0.22, 'book_cream'),
        (-0.375, 0.036, 0.25, 'book_terracotta'), (-0.335, 0.026, 0.21, 'book_olive'),
        (-0.30, 0.038, 0.26, 'book_ochre'), (-0.255, 0.030, 0.23, 'book_burgundy'),
        (-0.22, 0.032, 0.24, 'book_cream'), (-0.175, 0.030, 0.22, 'book_navy'),
    ]
    for bx, bw, bh, bp in row2:
        add_book(bx, y2, 0.015, bw, bh, 0.185, bp)
    # Leaning book + brass arch bookend
    add_book(-0.105, y2, 0.015, 0.032, 0.23, 0.185, 'book_terracotta', tilt_deg=-16.0)
    # Sculpted terracotta amphora & cream bud vase on right side
    lathe(m, [(0.046, 0.0), (0.078, 0.055), (0.084, 0.135), (0.062, 0.21), (0.034, 0.255), (0.042, 0.28), (0.030, 0.28)], 14, 'ceramic_terracotta', at=(0.22, y2, 0.02))
    lathe(m, [(0.036, 0.0), (0.052, 0.035), (0.046, 0.10), (0.024, 0.145), (0.030, 0.165), (0.020, 0.165)], 12, 'ceramic_cream', at=(0.38, y2, 0.04))

    # 6. Shelf 3 (y_top = 1.395): Horizontal art-book stack + sage ceramic cylinder + right vertical book row
    y3 = 1.395
    box(m, (-0.32, y3 + 0.016, 0.015), (0.28, 0.032, 0.20), 'book_olive')
    box(m, (-0.31, y3 + 0.044, 0.015), (0.24, 0.024, 0.18), 'book_ochre')
    box(m, (-0.32, y3 + 0.068, 0.015), (0.21, 0.024, 0.16), 'book_cream')
    lathe(m, [(0.042, 0.0), (0.066, 0.04), (0.070, 0.12), (0.056, 0.19), (0.040, 0.22), (0.044, 0.24), (0.034, 0.24)], 14, 'ceramic_sage', at=(-0.02, y3, 0.02))
    row3 = [
        (0.15, 0.034, 0.25, 'book_burgundy'), (0.19, 0.030, 0.23, 'book_cream'),
        (0.225, 0.036, 0.24, 'book_navy'), (0.265, 0.028, 0.21, 'book_terracotta'),
        (0.30, 0.034, 0.25, 'book_ochre'), (0.34, 0.032, 0.22, 'book_olive'),
        (0.38, 0.036, 0.24, 'book_cream'), (0.425, 0.034, 0.25, 'book_navy'),
    ]
    for bx, bw, bh, bp in row3:
        add_book(bx, y3, 0.015, bw, bh, 0.185, bp)

    # 7. Shelf 4 (y_top = 1.735): Left books + brass decorative object + horizontal stack
    y4 = 1.735
    row4 = [
        (-0.44, 0.034, 0.24, 'book_terracotta'), (-0.40, 0.032, 0.22, 'book_cream'),
        (-0.36, 0.036, 0.25, 'book_navy'), (-0.32, 0.028, 0.21, 'book_ochre'),
        (-0.285, 0.034, 0.24, 'book_olive'), (-0.245, 0.030, 0.22, 'book_burgundy'),
    ]
    for bx, bw, bh, bp in row4:
        add_book(bx, y4, 0.015, bw, bh, 0.185, bp)
    # Matte charcoal stoneware vessel + horizontal book pair on right
    lathe(m, [(0.044, 0.0), (0.072, 0.045), (0.074, 0.115), (0.046, 0.175), (0.052, 0.195), (0.038, 0.195)], 14, 'ceramic_charcoal', at=(-0.03, y4, 0.02))
    box(m, (0.27, y4 + 0.017, 0.015), (0.28, 0.034, 0.20), 'book_navy')
    box(m, (0.26, y4 + 0.047, 0.015), (0.24, 0.026, 0.18), 'book_terracotta')
    lathe(m, [(0.001, 0.0), (0.030, 0.016), (0.038, 0.038), (0.030, 0.060), (0.001, 0.074)], 10, 'pulls_brass', at=(0.27, y4 + 0.060, 0.02))

    # 8. Shelf 5 (y_top = 2.075): Sculpted trailing pothos plant in matte terracotta pot + art books!
    y5 = 2.075
    px, pz = 0.28, 0.03
    lathe(m, [(0.068, 0.0), (0.088, 0.06), (0.098, 0.145), (0.104, 0.160), (0.086, 0.160), (0.080, 0.125)], 14, 'ceramic_terracotta', at=(px, y5, pz))
    lathe(m, [(0.082, 0.130), (0.0, 0.135)], 10, 'soil_dark', at=(px, y5, pz))
    # Trailing pothos vines cascading gracefully over the front & right shelf edge down to y=1.55!
    vine_paths = [
        [(px + 0.04, y5 + 0.15, pz + 0.05), (px + 0.10, y5 + 0.12, pz + 0.14), (px + 0.14, y5 - 0.06, pz + 0.17), (px + 0.16, y5 - 0.28, pz + 0.16), (px + 0.14, y5 - 0.46, pz + 0.15)],
        [(px - 0.02, y5 + 0.15, pz + 0.06), (px - 0.05, y5 + 0.10, pz + 0.15), (px - 0.08, y5 - 0.10, pz + 0.16), (px - 0.07, y5 - 0.32, pz + 0.15)],
        [(px - 0.06, y5 + 0.15, pz + 0.02), (px - 0.14, y5 + 0.19, pz + 0.06), (px - 0.20, y5 + 0.13, pz + 0.12)],
        [(px + 0.06, y5 + 0.16, pz - 0.02), (px + 0.13, y5 + 0.21, pz + 0.04), (px + 0.16, y5 + 0.15, pz + 0.12)],
    ]
    for vi, vpts in enumerate(vine_paths):
        tube_path(m, vpts, [0.0045] * len(vpts), 5, 'pothos_leaf')
        for k in range(len(vpts) - 1):
            p0, p1 = Vector(vpts[k]), Vector(vpts[k + 1])
            for t in (0.35, 0.78):
                lp = p0.lerp(p1, t)
                ang = (vi * 1.7 + k * 1.1 + t * 2.3)
                q_lf = Euler((math.radians(32 + 18 * math.sin(ang)), ang, math.radians(20 * math.cos(ang))), 'XYZ').to_quaternion()
                rounded_slab(m, tuple(lp + Vector((0.02 * math.cos(ang), -0.01, 0.02 * math.sin(ang)))), (0.068, 0.007, 0.052), 0.022, 'pothos_leaf', segs_corner=2, bevel_y=0.002, q=q_lf)
    # Crown foliage cluster atop the pot
    for k in range(8):
        a = TAU * k / 8.0
        q_lf = Euler((math.radians(-22), a, math.radians(14)), 'XYZ').to_quaternion()
        rounded_slab(m, (px + 0.065 * math.cos(a), y5 + 0.175 + 0.018 * (k % 2), pz + 0.065 * math.sin(a)), (0.072, 0.008, 0.054), 0.022, 'pothos_leaf', segs_corner=2, bevel_y=0.002, q=q_lf)
    # Books on left half of Shelf 5
    for bx, bw, bh, bp in [
        (-0.44, 0.036, 0.23, 'book_cream'), (-0.40, 0.032, 0.21, 'book_olive'),
        (-0.36, 0.034, 0.24, 'book_navy'), (-0.32, 0.030, 0.20, 'book_ochre'),
        (-0.28, 0.034, 0.23, 'book_terracotta'),
    ]:
        add_book(bx, y5, 0.015, bw, bh, 0.185, bp)


def build_arched_brass_floor_lamp(m):
    """Mid-century arched brushed-brass floor lamp (0.95 m reach along +Z x 2.15 m tall):
    heavy cylindrical honed travertine marble base, graceful sweeping brushed-brass (`lamp:brass`)
    arched stem, flared cream-linen/opal dome shade, and warm glowing emissive inner diffuser
    (`lamp_diffuser:emissive`) casting real warm GI over the reading nook.
    Floor center (0, 0, 0) at marble base center; arches forward toward +Z."""
    # 1. Heavy cylindrical honed travertine marble base (r = 0.175 m, h = 0.36 m) with beveled rims
    lathe(m, [
        (0.170, 0.0), (0.176, 0.010), (0.176, 0.348), (0.168, 0.360), (0.045, 0.362), (0.0, 0.362),
    ], 24, 'travertine_stone')
    # Turned brushed-brass base collar rising out of travertine block
    lathe(m, [(0.044, 0.360), (0.044, 0.376), (0.026, 0.392), (0.020, 0.435)], 14, 'lamp_brass')

    # 2. Graceful sweeping brushed-brass arched stem (y = 0.42 -> peak y = 2.15 at z = 0.46 -> drop y = 1.94 at z = 0.86)
    n_arc = 22
    arc_pts = []
    arc_rads = []
    for i in range(n_arc + 1):
        t = i / n_arc
        if t < 0.42:
            # Smooth vertical rise with gentle forward curve
            u = t / 0.42
            yy = 0.42 + 1.24 * u
            zz = 0.08 * (u ** 2.1)
            rr = 0.0145 - 0.002 * u
        else:
            # Graceful elliptical over-arch to peak (y=2.15, z=0.48) and down to shade stem (y=1.95, z=0.86)
            u = (t - 0.42) / 0.58
            ang = math.radians(172.0) - u * math.radians(164.0)
            cz, cy = 0.47, 1.66
            rz, ry = 0.395, 0.49
            zz = cz + rz * math.cos(ang)
            yy = cy + ry * math.sin(ang)
            rr = 0.0125 - 0.0025 * u
        arc_pts.append((0.0, yy, zz))
        arc_rads.append(rr)
    tube_path(m, arc_pts, arc_rads, 12, 'lamp_brass')

    # 3. Brass swivel knuckle, finial cap & pendant socket at end of arch
    sx, sy, sz = arc_pts[-1]
    lathe(m, [(0.018, -0.020), (0.022, 0.0), (0.018, 0.020), (0.001, 0.032)], 12, 'lamp_brass', at=(sx, sy, sz))
    cyl(m, (sx, sy - 0.065, sz), (sx, sy, sz), 0.011, 0.011, 10, 'lamp_brass')

    # 4. Warm glowing flared cream-linen & brass-rimmed dome shade (y = 1.66..1.90, r_top=0.125, r_bot=0.225)
    y_shade_bot = sy - 0.285
    # Brass top cap ring on shade
    lathe(m, [(0.024, 0.220), (0.082, 0.222), (0.128, 0.214), (0.132, 0.204)], 22, 'lamp_brass', at=(sx, y_shade_bot, sz))
    # Outer cream-linen drum/dome shade (thick walled, open bottom)
    lathe(m, [
        (0.126, 0.212), (0.172, 0.165), (0.205, 0.095), (0.224, 0.006),
        (0.220, 0.0), (0.212, 0.006), (0.194, 0.095), (0.162, 0.165), (0.118, 0.206),
    ], 24, 'lamp_linen_shade', at=(sx, y_shade_bot, sz), caps=(False, False))
    # Slim brass bottom rim trim around shade lip
    lathe(m, [(0.225, 0.000), (0.226, 0.010), (0.215, 0.010), (0.215, 0.000)], 24, 'lamp_brass', at=(sx, y_shade_bot, sz))

    # 5. Recessed warm glowing emissive opal-glass inner diffuser (`lamp_diffuser:emissive`)
    #    Visible from below and radiating warm 2700K HDR GI via `rt_emissive_bounce`!
    lathe(m, [
        (0.001, 0.028), (0.095, 0.032), (0.165, 0.050), (0.198, 0.088),
        (0.160, 0.155), (0.100, 0.195), (0.001, 0.202),
    ], 20, 'lamp_emissive_diffuser', at=(sx, y_shade_bot, sz))


SPECS = {
    'sunset_fireplace_hero': dict(
        build=build_sunset_fireplace,
        slot='living_fireplace_mantel_mirror',
        pivot='hearth base center (0, 0, 0); back flush at z=-0.22, hearth & mirror face +Z',
        cc0_keys=['plaster02', 'marble012', 'tiles', 'metal009', 'planks010', 'concrete042a'],
        bevel=(0.004, 1),
        ao=0.38,
        multi_material=True,
        max_tris=8500,
    ),
    'living_built_in_bookshelf_hero': dict(
        build=build_living_built_in_bookshelf,
        slot='living_built_in_walnut_bookshelf',
        pivot='floor center (0, 0, 0); 1.10 x 2.55 x 0.36 m, back flush at z=-0.18, faces +Z',
        cc0_keys=['planks010', 'plaster02', 'fabric030', 'metal029', 'leafy_grass', 'concrete042a'],
        bevel=None,
        ao=0.36,
        multi_material=True,
        max_tris=9500,
    ),
    'arched_brass_floor_lamp_hero': dict(
        build=build_arched_brass_floor_lamp,
        slot='living_arched_brass_floor_lamp',
        pivot='floor center (0, 0, 0) at marble base; 0.95 m reach along +Z, 2.15 m tall',
        cc0_keys=['marble012', 'metal029', 'fabric030', 'plaster02'],
        bevel=None,
        ao=0.28,
        multi_material=True,
        max_tris=6000,
    ),
    'boucle_sofa_hero': dict(
        build=build_boucle_sofa,
        slot='living_sculpted_boucle_sofa',
        pivot='floor center (0, 0, 0); 2.22 m wide along X, seat faces +Z',
        cc0_keys=['fabric030', 'planks010'],
        bevel=None,
        ao=0.34,
        max_tris=6500,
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
        max_tris=6000,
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

    # ---- 14 New 1940s SF Henry Doelger Master Blueprint Hero GLBs (Multi-Material 4K CC0 PBR) ----
    'doelger_kitchen_u_counters_hero': dict(
        build=build_doelger_kitchen_u_counters,
        slot='kitchen_u_counters_sink_and_cabinets',
        pivot='floor center (0, 0, 0); 2.90 x 2.24 x 1.66 m, patio-window sink wall flush at z=-0.83, faces +Z',
        cc0_keys=['planks010', 'tiles', 'metal049a', 'metal029', 'plaster02'],
        bevel=(0.003, 1),
        ao=0.36,
        multi_material=True,
        max_tris=9500,
    ),
    'doelger_gas_range_hood_hero': dict(
        build=build_doelger_gas_range_hood,
        slot='kitchen_30in_gas_range_and_hood',
        pivot='floor center (0, 0, 0); 0.76 x 2.24 x 0.66 m, back flush at z=-0.33, faces +Z',
        cc0_keys=['metal049a', 'metal009', 'concrete042a', 'tiles'],
        bevel=(0.003, 1),
        ao=0.34,
        multi_material=True,
        max_tris=7500,
    ),
    'doelger_fridge_hero': dict(
        build=build_doelger_fridge,
        slot='kitchen_vintage_modern_refrigerator',
        pivot='floor center (0, 0, 0); 0.80 x 1.82 x 0.68 m, back flush at z=-0.34, doors face +Z',
        cc0_keys=['plaster02', 'metal049a', 'concrete042a'],
        bevel=None,
        ao=0.32,
        multi_material=True,
        max_tris=5500,
    ),
    'pullman_banquette_nook_hero': dict(
        build=build_pullman_banquette_nook,
        slot='nook_pullman_l_banquette_and_table',
        pivot='floor center (0, 0, 0); 1.88 x 2.26 x 1.64 m (fits 1.96x1.72 m nook), back at z=-0.82, right at x=+0.94, open -X/+Z',
        cc0_keys=['plaster02', 'fabric030', 'planks010', 'metal049a'],
        bevel=None,
        ao=0.36,
        multi_material=True,
        max_tris=7500,
    ),
    'split_bath_tub_alcove_hero': dict(
        build=build_split_bath_tub_alcove,
        slot='bath_main_5ft_tub_and_tile_alcove',
        pivot='floor center (0, 0, 0); 1.52 x 1.34 x 0.78 m, back tile wall flush at z=-0.39, open tub apron faces +Z',
        cc0_keys=['tiles', 'marble012', 'metal049a'],
        bevel=(0.003, 1),
        ao=0.36,
        multi_material=True,
        max_tris=7500,
    ),
    'split_bath_glass_shower_hero': dict(
        build=build_split_bath_glass_shower,
        slot='bath_main_walkin_glass_shower',
        pivot='floor center (0, 0, 0); 0.90 x 2.15 x 0.90 m, tiled walls at z=-0.45 and x=-0.45, clear glass door faces +Z',
        cc0_keys=['tiles', 'marble012', 'metal049a', 'plaster02'],
        bevel=(0.003, 1),
        ao=0.34,
        multi_material=True,
        max_tris=6500,
    ),
    'split_bath_vanity_mirror_hero': dict(
        build=build_split_bath_vanity_mirror,
        slot='bath_main_pedestal_vanity_oval_mirror',
        pivot='floor center (0, 0, 0); 0.96 x 1.94 x 0.50 m, back flush at z=-0.25, faces +Z',
        cc0_keys=['metal049a'],
        bevel=None,
        ao=0.32,
        multi_material=True,
        max_tris=6500,
    ),
    'split_bath_wc_hero': dict(
        build=build_split_bath_wc,
        slot='bath_wc_toilet_and_petite_basin',
        pivot='floor center (0, 0, 0); 1.28 x 1.08 x 0.70 m, back flush at z=-0.35, faces +Z',
        cc0_keys=['marble012', 'metal049a', 'plaster02'],
        bevel=None,
        ao=0.32,
        multi_material=True,
        max_tris=6500,
    ),
    'doelger_speakeasy_door_hero': dict(
        build=build_doelger_speakeasy_door,
        slot='entry_doelger_4panel_speakeasy_door',
        pivot='hinge at origin (0, y, 0); leaf spans +X [0.00..0.91], Y [0.00..2.03], exterior speakeasy grille faces +Z',
        cc0_keys=['planks010', 'metal029', 'metal009'],
        bevel=(0.002, 1),
        ao=0.28,
        multi_material=True,
        max_tris=9500,
    ),
    'doelger_wrought_iron_gate_hero': dict(
        build=build_doelger_wrought_iron_gate,
        slot='tunnel_arched_wrought_iron_security_gate',
        pivot='hinge at origin (0, y, 0); arched double-panel leaf spans +X [0.00..1.65], Y [0.00..2.55], street face & 1849 plaque face +Z',
        cc0_keys=['metal009', 'metal029', 'plaster02'],
        bevel=None,
        ao=0.26,
        multi_material=True,
        max_tris=12000,
    ),
    'patio_lemon_cafe_hero': dict(
        build=build_patio_lemon_cafe,
        slot='center_patio_meyer_lemon_and_bistro_set',
        pivot='floor center (0, 0, 0); 1.56 x 1.72 x 1.24 m (fits 1.92x1.60 m center patio), faces +Z',
        cc0_keys=['clay_tiles', 'planks010', 'leafy_grass', 'plaster02', 'marble012', 'metal009', 'fabric030', 'concrete042a'],
        bevel=None,
        ao=0.34,
        multi_material=True,
        max_tris=9500,
    ),
    'tandem_garage_laundry_bench_hero': dict(
        build=build_tandem_garage_laundry_bench,
        slot='garage_laundry_wd_sink_and_workbench',
        pivot='floor center (0, 0, 0); 3.00 x 1.68 x 0.74 m, back wall flush at z=-0.37, faces +Z',
        cc0_keys=['plaster02', 'planks010', 'marble012', 'metal049a', 'metal009', 'fabric030'],
        bevel=(0.003, 1),
        ao=0.34,
        multi_material=True,
        max_tris=10000,
    ),
    'rear_wet_bar_hero': dict(
        build=build_rear_wet_bar,
        slot='garden_family_walnut_wet_bar_and_stools',
        pivot='floor center (0, 0, 0); 2.20 x 2.16 x 1.18 m, back tile wall flush at z=-0.59, stools extend to z=+0.59, faces +Z',
        cc0_keys=['planks010', 'granite001b', 'tiles', 'metal029', 'fabric030', 'marble012'],
        bevel=(0.003, 1),
        ao=0.34,
        multi_material=True,
        max_tris=10000,
    ),
    'bedroom_wardrobe_dresser_hero': dict(
        build=build_bedroom_wardrobe_dresser,
        slot='bedroom_walnut_6drawer_dresser_and_mirror',
        pivot='floor center (0, 0, 0); 1.46 x 1.86 x 0.48 m, back flush at z=-0.24, faces +Z',
        cc0_keys=['planks010', 'metal029', 'metal049a', 'marble012', 'fabric030', 'plaster02'],
        bevel=None,
        ao=0.32,
        multi_material=True,
        max_tris=6500,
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
    ao.samples = 24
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
        'ao':   (ao.outputs['AO'], 24, BAKE_MARGIN),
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
    ux = np.asarray(ix, dtype=np.int64).view(np.uint64)
    uy = np.asarray(iy, dtype=np.int64).view(np.uint64)
    uz = np.asarray(iz, dtype=np.int64).view(np.uint64)
    h = (ux * np.uint64(0x9E3779B1)) ^ (uy * np.uint64(0x85EBCA77)) \
        ^ (uz * np.uint64(0xC2B2AE3D)) ^ np.uint64(seed)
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
            r = np.where(grout, 0.72, np.clip(r + (tile_h - 0.5) * 0.05, 0.06, 0.12))
            h += np.where(grout, -0.65, 0.16 * (n2[s] - 0.5))

        # 5. Soft upholstery sheen & natural linen weave variation
        if p.get('fabric_soft'):
            c *= (0.92 + 0.16 * n1[s])[:, None]
            h += 0.28 * (n2[s] - 0.5)

        # 5b. Deep tactile looped bouclé yarn nubs & micro-shadow relief
        if p.get('boucle_weave'):
            nub = fbm(P_pos[s] * 46.0, seed + 53, 2)
            slub = fbm(P_pos[s] * 115.0, seed + 59, 2)
            c *= (0.86 + 0.26 * nub)[:, None]
            r = np.clip(r + (0.5 - nub) * 0.12, 0.80, 0.96)
            h += 0.55 * (nub - 0.5) + 0.42 * (slub - 0.5)
            ao_local *= (0.84 + 0.16 * nub)

        # 5c. Patterned woven terracotta geometric & ochre striped throw pillows
        if p.get('pillow_geo'):
            px, py, pz = P_pos[s, 0], P_pos[s, 1], P_pos[s, 2]
            u_p = (px + pz) * 9.5
            v_p = py * 11.0
            if p['pillow_geo'] == 'terracotta':
                d1 = np.abs(np.sin(u_p + v_p))
                d2 = np.abs(np.sin(u_p - v_p))
                motif = (d1 < 0.14) | (d2 < 0.14)
                accent = lin('#dfd3bd')
                c = np.where(motif[:, None], c * 0.35 + accent * 0.65, c)
                h += np.where(motif, 0.35, -0.05)
            else:
                band = np.sin(v_p * 1.45)
                stripe = band > 0.58
                thin = np.abs(band + 0.2) < 0.14
                cream_st = lin('#e2d7c2')
                rust_st = lin('#7a3e28')
                c = np.where(stripe[:, None], c * 0.40 + cream_st * 0.60, c)
                c = np.where(thin[:, None], c * 0.45 + rust_st * 0.55, c)
                h += np.where(stripe | thin, 0.28, 0.0)

        # 5d. Rich high-contrast quarter-sawn walnut ribbon grain & fine wood pores
        if p.get('walnut_grain'):
            px, py, pz = P_pos[s, 0], P_pos[s, 1], P_pos[s, 2]
            warp = 0.22 * n1[s]
            ring = 0.5 + 0.5 * np.sin((pz * 24.0 + py * 18.0 + px * 2.5 + warp * 14.0))
            pore = fbm(np.stack([px * 12.0, py * 60.0, pz * 60.0], axis=1), seed + 71, 2)
            dark_w = lin('#2c190e')
            warm_w = lin('#784c2e')
            c = c * (0.78 + 0.44 * ring)[:, None]
            c = c * 0.72 + (dark_w * (1.0 - ring)[:, None] + warm_w * ring[:, None]) * 0.28
            r = np.clip(r + (0.5 - ring) * 0.10 + (0.5 - pore) * 0.06, 0.20, 0.44)
            h += 0.34 * (ring - 0.5) - 0.24 * ss(0.62, 0.85, pore)

        # 5e. Honed natural travertine limestone horizontal mineral strata & subtle pitting
        if p.get('travertine'):
            px, py, pz = P_pos[s, 0], P_pos[s, 1], P_pos[s, 2]
            strata = 0.5 + 0.5 * np.sin(py * 28.0 + 3.2 * n1[s] + 0.8 * (px + pz))
            pit = ss(0.74, 0.90, n2[s])
            vein_lo = lin('#b9a78e')
            vein_hi = lin('#e7dcc9')
            c = c * 0.70 + (vein_lo * (1.0 - strata)[:, None] + vein_hi * strata[:, None]) * 0.30
            c *= (1.0 - 0.18 * pit)[:, None]
            r = np.clip(r + 0.20 * pit + (0.5 - strata) * 0.08, 0.30, 0.74)
            h += 0.22 * (strata - 0.5) - 0.45 * pit

        # 5f. Handcrafted glazed emerald & ochre 4x4 zellige firebrick hearth tiles (r=0.08, grout=0.72)
        if p.get('zellige_hearth'):
            px, py = P_pos[s, 0], P_pos[s, 1]
            pitch = 0.102
            tx = np.floor(px / pitch)
            ty = np.floor(py / pitch)
            fx = (px / pitch) - tx
            fy = (py / pitch) - ty
            grout = (fx < 0.042) | (fx > 0.958) | (fy < 0.042) | (fy > 0.958)
            tile_h = _hash(tx, ty, np.zeros_like(tx), seed + 97)
            # Rich emerald-teal field with handcrafted warm ochre/amber 4x4 accent tiles (~28%)
            is_ochre = tile_h > 0.72
            em_lo, em_hi = lin('#1c4a3e'), lin('#367260')
            oc_lo, oc_hi = lin('#94622c'), lin('#c48b44')
            sub_t = np.clip((tile_h / 0.72), 0.0, 1.0)
            em_col = em_lo * (1.0 - sub_t)[:, None] + em_hi * sub_t[:, None]
            oc_t = np.clip((tile_h - 0.72) / 0.28, 0.0, 1.0)
            oc_col = oc_lo * (1.0 - oc_t)[:, None] + oc_hi * oc_t[:, None]
            c = np.where(is_ochre[:, None], oc_col, em_col) * (0.90 + 0.20 * n2[s])[:, None]
            grout_col = lin('#8a8072')
            c = np.where(grout[:, None], grout_col, c)
            r = np.where(grout, 0.72, np.clip(0.08 + (tile_h - 0.5) * 0.03, 0.06, 0.11))
            h += np.where(grout, -0.68, 0.20 * (n2[s] - 0.5))

        # 5g. Live glowing orange-amber hearth embers (charred coal crust + incandescent core)
        if p.get('ember_glow'):
            hot = ss(0.28, 0.78, n1[s] * 0.55 + n2[s] * 0.45)
            char_c = lin('#26140c')
            glow_c = lin('#ff7c1a')
            c = char_c * (1.0 - hot)[:, None] + glow_c * hot[:, None]
            h += 0.48 * (n2[s] - 0.5)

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

        # 8. Crisp bare-metal silvered glass mirror (albedo ~ 0.92, metallic = 0.98, roughness = 0.025)
        if p.get('mirror_silver'):
            c = np.tile(np.array([0.92, 0.925, 0.93]), (cnt, 1))
            r = np.full(cnt, 0.025)
            mt = np.full(cnt, 0.98)
            h = np.zeros(cnt)

        # 8b. Classic 1940s SF 4-inch (0.102 m) square glazed ceramic bath/kitchen wall & counter tile
        if p.get('bath_tile_4in'):
            px, py, pz = P_pos[s, 0], P_pos[s, 1], P_pos[s, 2]
            nn_a = np.abs(Nn[s])
            # Project onto dominant planar face (XZ on countertops, XY on back wall, YZ on side walls)
            u_t = np.where(nn_a[:, 1] > 0.65, px, np.where(nn_a[:, 0] > 0.65, pz, px))
            v_t = np.where(nn_a[:, 1] > 0.65, pz, py)
            pitch = 0.102
            tx = np.floor(u_t / pitch)
            ty = np.floor(v_t / pitch)
            fx = (u_t / pitch) - tx
            fy = (v_t / pitch) - ty
            grout = (fx < 0.036) | (fx > 0.964) | (fy < 0.036) | (fy > 0.964)
            tile_h = _hash(tx, ty, np.zeros_like(tx), seed + 131)
            c *= (0.94 + 0.11 * tile_h)[:, None]
            c = np.where(grout[:, None], lin('#9a9285'), c)
            r = np.where(grout, 0.72, np.clip(r + (tile_h - 0.5) * 0.04, 0.06, 0.12))
            h += np.where(grout, -0.62, 0.12 * (n2[s] - 0.5))

        # 8c. Classic 1940s SF 1-inch mosaic shower pan floor tile
        if p.get('mosaic_hex'):
            px, pz = P_pos[s, 0], P_pos[s, 2]
            pitch = 0.032
            tx = np.floor(px / pitch)
            tz = np.floor(pz / pitch)
            fx = (px / pitch) - tx
            fz = (pz / pitch) - tz
            grout = (fx < 0.09) | (fx > 0.91) | (fz < 0.09) | (fz > 0.91)
            th = _hash(tx, tz, np.ones_like(tx), seed + 149)
            c *= (0.90 + 0.18 * th)[:, None]
            c = np.where(grout[:, None], lin('#74706a'), c)
            r = np.where(grout, 0.72, np.clip(0.10 + 0.06 * th, 0.08, 0.16))
            h += np.where(grout, -0.58, 0.10)

        # 8d. Vintage 1941 Doelger enameled "1849" street-number plaque (matches ent_02!)
        if p.get('plaque_1849'):
            px, py = P_pos[s, 0], P_pos[s, 1]
            u = (px - 1.0975) / 0.265
            v = (py - 1.8275) / 0.105
            in_inset = (u > 0.08) & (u < 0.92) & (v > 0.15) & (v < 0.85)
            # Dark border frame around white porcelain numeral field
            in_field = (u > 0.11) & (u < 0.89) & (v > 0.20) & (v < 0.80)
            c = np.where(in_inset[:, None], lin('#262b2f'), c)
            c = np.where(in_field[:, None], lin('#dcd8ce'), c)
            # Crisp 5x7 bitmap digits for "1849"
            glyphs = {
                '1': ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
                '8': ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
                '4': ["10010", "10010", "10010", "11111", "00010", "00010", "00010"],
                '9': ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
            }
            ink = np.zeros(cnt, dtype=bool)
            for idx_d, ch in enumerate("1849"):
                du = (u - (0.15 + idx_d * 0.185)) / 0.145
                dv = 1.0 - (v - 0.26) / 0.48
                inside = (du >= 0.0) & (du < 1.0) & (dv >= 0.0) & (dv < 1.0)
                if inside.any():
                    gx = np.clip((du * 5.0).astype(np.int64), 0, 4)
                    gy = np.clip((dv * 7.0).astype(np.int64), 0, 6)
                    bm = np.array([[1 if ch_b == '1' else 0 for ch_b in row] for row in glyphs[ch]], dtype=np.int64)
                    hit = np.zeros(cnt, dtype=bool)
                    hit[inside] = bm[gy[inside], gx[inside]] == 1
                    ink |= hit
            c = np.where(ink[:, None], lin('#1d2024'), c)
            r = np.where(in_field, 0.24, r)
            h += np.where(ink, 0.35, np.where(in_field, 0.12, 0.0))

        # 8e. Glossy deep-green California Meyer lemon foliage & dimpled citrus peel
        if p.get('citrus_leaf'):
            bright_l = lin('#57843d')
            deep_l = lin('#25421f')
            tv = ss(0.20, 0.80, n1[s] * 0.65 + n2[s] * 0.35)
            c = deep_l * (1.0 - tv)[:, None] + bright_l * tv[:, None]
            r = np.clip(0.32 + 0.12 * (1.0 - tv), 0.28, 0.48)

        if p.get('lemon_peel'):
            gold = lin('#ddb732')
            warm = lin('#be9124')
            tv = ss(0.20, 0.82, n1[s] * 0.55 + n2[s] * 0.45)
            c = warm * (1.0 - tv)[:, None] + gold * tv[:, None]
            h += 0.42 * (n2[s] - 0.5)

        if p.get('terracotta'):
            # Natural subtle mineral rim efflorescence near pot lip + clay warmth variation
            clay_hi = lin('#bf724e')
            clay_lo = lin('#8f492d')
            tv = ss(0.25, 0.78, n1[s])
            c = clay_lo * (1.0 - tv)[:, None] + clay_hi * tv[:, None]
            rim_salt = ss(0.35, 0.43, y[s]) * ss(0.45, 0.80, n2[s]) * 0.22
            c = c + (lin('#d4c4b2') - c) * rim_salt[:, None]

        if p.get('brushed_x'):
            streak = fbm(np.stack([P_pos[s, 0] * 6.0, P_pos[s, 1] * 85.0, P_pos[s, 2] * 6.0], axis=1), seed + 211, 2)
            c *= (0.93 + 0.14 * streak)[:, None]
            r = np.clip(r + (streak - 0.5) * 0.08, 0.18, 0.28)
            h += 0.22 * (streak - 0.5)

        if p.get('pegboard'):
            px, py = P_pos[s, 0], P_pos[s, 1]
            pitch = 0.032
            fx = ((px / pitch) - np.floor(px / pitch)) - 0.5
            fy = ((py / pitch) - np.floor(py / pitch)) - 0.5
            hole = (fx * fx + fy * fy) < 0.028
            c = np.where(hole[:, None], lin('#2b241c'), c)
            h += np.where(hole, -0.75, 0.0)

        if p.get('wood_panel'):
            # Rich warm hand-rubbed mahogany/walnut sheen variation across door panels
            c *= (0.90 + 0.20 * n1[s])[:, None]

        # 9. Gentle convex edge highlight (polished wood/brass/chrome edges)
        if p.get('wear'):
            w = p['wear'] * ss(0.14, 0.58, convex[s]) * (0.55 + 0.45 * ss(0.25, 0.75, n2[s]))
            c = c + (lin(p.get('wear_col', '#c8b8a4')) - c) * w[:, None]
            wear_r = max(0.06, p['r'] - 0.04) if p['m'] >= 0.5 else max(0.14, p['r'] - 0.08)
            r = r + (wear_r - r) * w
            mt = mt + (p.get('wear_metal', mt) - mt) * w

        # 10. Rich Cycles baked AO crevice shading (gives genuine Cycles depth inside every seam!)
        if p.get('mirror_silver'):
            ao_crevice = 0.90 + 0.10 * np.clip(ao_local, 0.0, 1.0)
            c *= ao_crevice[:, None]
            ao_local = ao_crevice
        else:
            ao_crevice = np.power(np.clip(ao_local, 0.0, 1.0), 1.15)
            c *= (0.48 + 0.52 * ao_crevice)[:, None]
            ao_local = ao_crevice
        # Keep dielectric linear albedos within natural measured physical bounds [0.03, 0.85]
        if p['m'] < 0.1 and p.get('mat_slot') is None and not p.get('emissive') and pname not in ('firebox_soot',):
            c = np.clip(c, 0.03, 0.85)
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
    strength = 3.2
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
        np.clip(rough, 0.02, 1.0),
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


def _ensure_gltf_occlusion_group():
    ng = bpy.data.node_groups.get('glTF Material Output')
    if ng is None:
        ng = bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree')
    if 'Occlusion' not in [s.name for s in ng.interface.items_tree]:
        ng.interface.new_socket(name='Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
    return ng


def _build_pbr_material(mat_name, albedo_img, nrm_img, mr_img, is_metal, emissive=None, emissive_strength=0.0):
    mat = bpy.data.materials.new(mat_name)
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
    if is_metal:
        nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])
    else:
        bsdf.inputs['Metallic'].default_value = 0.0

    if emissive is not None and emissive_strength > 0.0:
        er, eg, eb = emissive
        if 'Emission Color' in bsdf.inputs:
            bsdf.inputs['Emission Color'].default_value = (er, eg, eb, 1.0)
        elif 'Emission' in bsdf.inputs:
            bsdf.inputs['Emission'].default_value = (er, eg, eb, 1.0)
        if 'Emission Strength' in bsdf.inputs:
            bsdf.inputs['Emission Strength'].default_value = float(emissive_strength)

    # Wire ORM.Red -> glTF Material Output.Occlusion so Blender preserves Cycles AO in ORM.R!
    gn = nt.nodes.new('ShaderNodeGroup')
    gn.node_tree = _ensure_gltf_occlusion_group()
    nt.links.new(sep.outputs['Red'], gn.inputs['Occlusion'])
    return mat


def _build_glass_material(mat_name, glass_spec):
    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    r, g, b, a = glass_spec['rgba']
    bsdf.inputs['Base Color'].default_value = (r, g, b, 1.0)
    bsdf.inputs['Roughness'].default_value = glass_spec['roughness']
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['Alpha'].default_value = a
    if hasattr(mat, 'surface_render_method'):
        mat.surface_render_method = 'BLENDED'
    if hasattr(mat, 'blend_method'):
        mat.blend_method = 'BLEND'
    mat.use_backface_culling = not glass_spec.get('double_sided', False)
    return mat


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

    # Wire ORM.Red -> glTF Material Output.Occlusion so Blender preserves Cycles AO in ORM.R!
    gn = nt.nodes.new('ShaderNodeGroup')
    gn.node_tree = _ensure_gltf_occlusion_group()
    nt.links.new(sep.outputs['Red'], gn.inputs['Occlusion'])

    me.materials.append(mat)
    if 'paint' in me.attributes:
        me.attributes.remove(me.attributes['paint'])


def assign_multi_materials(obj, paints, albedo_img, nrm_img, mr_img):
    """Split opaque object faces cleanly across dielectric `body` (metallicFactor=0.0) and
    explicit bare-metal tagged glTF materials (`:brass`, `:chrome`, `:stainless`, `:metallic`,
    metallicFactor=1.0), all sharing the same Cycles-baked 4K-CC0 PBR maps."""
    me = obj.data
    me.materials.clear()
    attr = me.attributes['paint']
    p_vals = [int(round(d.value)) for d in attr.data]

    # Collect unique material slot names, keeping 'body' first whenever present
    slot_for_p = []
    for pname in paints:
        slot_for_p.append(PAINTS[pname].get('mat_slot', 'body'))
    used_slots = []
    if 'body' in slot_for_p:
        used_slots.append('body')
    for sname in slot_for_p:
        if sname not in used_slots:
            used_slots.append(sname)

    slot_emissive = {}
    for pname in paints:
        pinfo = PAINTS[pname]
        sname = pinfo.get('mat_slot', 'body')
        if pinfo.get('emissive') and sname not in slot_emissive:
            slot_emissive[sname] = (pinfo['emissive'], pinfo.get('emissive_strength', 1.0))

    slot_idx = {}
    for idx, sname in enumerate(used_slots):
        em_col, em_str = slot_emissive.get(sname, (None, 0.0))
        is_metal = sname != 'body' and not sname.endswith(':emissive')
        me.materials.append(_build_pbr_material(
            sname, albedo_img, nrm_img, mr_img, is_metal=is_metal,
            emissive=em_col, emissive_strength=em_str,
        ))
        slot_idx[sname] = idx

    for poly, pi in zip(me.polygons, p_vals):
        pi_clamped = max(0, min(len(slot_for_p) - 1, pi))
        poly.material_index = slot_idx[slot_for_p[pi_clamped]]

    if 'paint' in me.attributes:
        me.attributes.remove(me.attributes['paint'])


def split_glass_mesh(m):
    """Separate glass faces (`PAINTS[p].get('glass')`) from opaque faces so Cycles AO bakes
    zero dark shadow from transparent panes and 100% of UV0 texels serve opaque + metal surfaces."""
    m_op = Mesh()
    m_gl = Mesh()
    vmap_op, vmap_gl = {}, {}

    def copy_face(dst, vmap, fidx, paint):
        new_f = []
        for vi in fidx:
            if vi not in vmap:
                vmap[vi] = dst.vert(m.v[vi])
            new_f.append(vmap[vi])
        dst.face(new_f, paint)

    for fidx, paint in zip(m.f, m.p):
        if PAINTS[paint].get('glass'):
            copy_face(m_gl, vmap_gl, fidx, paint)
        else:
            copy_face(m_op, vmap_op, fidx, paint)
    return m_op, m_gl


def append_glass_object(obj_main, m_glass, name):
    """Build smooth-shaded, UV0-unwrapped `AlphaMode::Blend` glass mesh and join into `obj_main`."""
    if not m_glass.f:
        return
    obj_g, g_paints = to_object(m_glass, f'{name}_glass')
    unwrap(obj_g)
    me_g = obj_g.data
    me_g.materials.clear()
    g_slots = []
    for pname in g_paints:
        sname = PAINTS[pname]['mat_slot']
        if sname not in g_slots:
            g_slots.append(sname)
            me_g.materials.append(_build_glass_material(sname, PAINTS[pname]['glass']))
    for poly, paint in zip(me_g.polygons, m_glass.p):
        poly.material_index = g_slots.index(PAINTS[paint]['mat_slot'])
    if 'paint' in me_g.attributes:
        me_g.attributes.remove(me_g.attributes['paint'])

    bpy.ops.object.select_all(action='DESELECT')
    obj_main.select_set(True)
    obj_g.select_set(True)
    bpy.context.view_layer.objects.active = obj_main
    bpy.ops.object.join()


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
    mat_details = []
    for mt in js.get('materials', []):
        pbr = mt.get('pbrMetallicRoughness', {})
        mat_details.append({
            'name': mt.get('name'),
            'alphaMode': mt.get('alphaMode', 'OPAQUE'),
            'metallicFactor': round(float(pbr.get('metallicFactor', 1.0)), 4),
            'roughnessFactor': round(float(pbr.get('roughnessFactor', 1.0)), 4),
            'hasBaseColor': 'baseColorTexture' in pbr,
            'hasNormal': 'normalTexture' in mt,
            'hasMetallicRoughness': 'metallicRoughnessTexture' in pbr,
            'hasOcclusion': 'occlusionTexture' in mt,
        })
    mat0 = js['materials'][0]
    has_maps = {
        'baseColor': 'baseColorTexture' in mat0.get('pbrMetallicRoughness', {}),
        'normal': 'normalTexture' in mat0,
        'metallicRoughness': 'metallicRoughnessTexture' in mat0.get('pbrMetallicRoughness', {}),
    }
    assert all(math.isfinite(x) for x in mn + mx), f'{path}: non-finite bounds'
    return {
        'min': mn, 'max': mx, 'dims': [mx[i] - mn[i] for i in range(3)],
        'triangles': tris, 'materials': mats, 'materialDetails': mat_details,
        'images': images, 'hasMaps': has_maps,
    }


DOELGER_14_NAMES = [
    'doelger_kitchen_u_counters_hero',
    'doelger_gas_range_hood_hero',
    'doelger_fridge_hero',
    'pullman_banquette_nook_hero',
    'split_bath_tub_alcove_hero',
    'split_bath_glass_shower_hero',
    'split_bath_vanity_mirror_hero',
    'split_bath_wc_hero',
    'doelger_speakeasy_door_hero',
    'doelger_wrought_iron_gate_hero',
    'patio_lemon_cafe_hero',
    'tandem_garage_laundry_bench_hero',
    'rear_wet_bar_hero',
    'bedroom_wardrobe_dresser_hero',
]


def _render_single_tile(glb_path, out_png, tile_w=600, tile_h=450, yaw_deg=-26.0, elev_deg=18.0,
                        crop_box=None, samples=20):
    """Render one hero GLB tightly framed in a bright Cycles studio bay for contact-sheet audit."""
    reset()
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x = tile_w
    sc.render.resolution_y = tile_h
    sc.view_settings.view_transform = 'AgX'

    # Bright studio daylight environment + warm key + cool fill so glass, brass, chrome & tiles shine
    w = bpy.data.worlds.new('studio')
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = (0.86, 0.89, 0.94, 1.0)
    bg.inputs['Strength'].default_value = 0.85

    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    added = [o for o in bpy.context.scene.objects if o not in before and o.type == 'MESH']
    pts = []
    for o in added:
        for co in o.bound_box:
            pts.append(o.matrix_world @ Vector(co))
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))

    # Neutral warm studio cyclorama floor placed flush at asset's minimum Z (Blender Z-up)
    bpy.ops.mesh.primitive_plane_add(size=18, location=(0.5 * (mn.x + mx.x), 0.5 * (mn.y + mx.y), mn.z - 0.002))
    fl = bpy.context.active_object
    mf = bpy.data.materials.new('studio_floor')
    mf.use_nodes = True
    mf.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.58, 0.54, 0.48, 1.0)
    mf.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = 0.45
    fl.data.materials.append(mf)

    if crop_box is not None:
        center = Vector(crop_box[0])
        radius = float(crop_box[1])
    else:
        center = (mn + mx) * 0.5
        ext = mx - mn
        radius = max(ext.x, ext.y, ext.z) * 0.62

    # Key area light (warm sun front-right) + rim fill (cool sky front-left)
    bpy.ops.object.light_add(type='AREA', location=(center.x + radius * 2.2, center.y - radius * 2.4, center.z + radius * 2.1))
    key = bpy.context.active_object
    key.data.energy = 320.0 * max(radius, 0.6) ** 2
    key.data.size = max(radius * 1.4, 1.0)
    key.data.color = (1.0, 0.94, 0.85)
    key.rotation_euler = (center - key.location).to_track_quat('-Z', 'Y').to_euler()

    bpy.ops.object.light_add(type='AREA', location=(center.x - radius * 2.4, center.y - radius * 1.6, center.z + radius * 1.4))
    fill = bpy.context.active_object
    fill.data.energy = 140.0 * max(radius, 0.6) ** 2
    fill.data.size = max(radius * 1.6, 1.0)
    fill.data.color = (0.84, 0.92, 1.0)
    fill.rotation_euler = (center - fill.location).to_track_quat('-Z', 'Y').to_euler()

    # glTF +Z front becomes Blender -Y after glTF import; yaw_deg=0 views straight from -Y!
    dist = radius * 2.65
    az = math.radians(yaw_deg)
    el = math.radians(elev_deg)
    cam_pos = center + Vector((
        dist * math.cos(el) * math.sin(az),
        -dist * math.cos(el) * math.cos(az),
        dist * math.sin(el),
    ))
    bpy.ops.object.camera_add(location=cam_pos)
    cam = bpy.context.active_object
    cam.data.lens = 45.0
    cam.rotation_euler = (center - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = cam
    sc.render.filepath = out_png
    bpy.ops.render.render(write_still=True)


def render_doelger_studio_sheet(out_png):
    """Render a crisp 4x4 (2400x1800) Cycles studio contact sheet of all 14 new Doelger hero GLBs
    plus 2 close-up macro detail tiles (cast-brass speakeasy grille & scrolled iron 1849 plaque)."""
    tile_w, tile_h = 600, 450
    cols, rows = 4, 4
    tmp_dir = bpy.app.tempdir

    # Optimal 3/4 camera angles per hero (glTF +Z -> Blender -Y; +yaw looks from front-right, -yaw front-left)
    tile_specs = [
        ('doelger_kitchen_u_counters_hero',   26.0, 22.0, None),
        ('doelger_gas_range_hood_hero',      -22.0, 14.0, None),
        ('doelger_fridge_hero',               26.0, 14.0, None),
        ('pullman_banquette_nook_hero',      -34.0, 22.0, None),
        ('split_bath_tub_alcove_hero',       -24.0, 24.0, None),
        ('split_bath_glass_shower_hero',      32.0, 18.0, None),
        ('split_bath_vanity_mirror_hero',    -20.0, 14.0, None),
        ('split_bath_wc_hero',                20.0, 18.0, None),
        ('doelger_speakeasy_door_hero',       18.0, 10.0, None),
        ('doelger_wrought_iron_gate_hero',   -16.0, 10.0, None),
        ('patio_lemon_cafe_hero',            -28.0, 20.0, None),
        ('tandem_garage_laundry_bench_hero', -20.0, 18.0, None),
        ('rear_wet_bar_hero',                 24.0, 18.0, None),
        ('bedroom_wardrobe_dresser_hero',    -22.0, 14.0, None),
        # Macro close-ups (Blender Z-up: glTF (x,y,z) -> Blender (x, -z, y))
        ('doelger_speakeasy_door_hero',       14.0,  6.0, ((0.52, -0.02, 1.38), 0.34)),
        ('doelger_wrought_iron_gate_hero',    10.0,  4.0, ((1.15, -0.02, 1.88), 0.42)),
    ]

    canvas = np.full((rows * tile_h, cols * tile_w, 4), 1.0, dtype=np.float32)
    # Subtle studio grid separator color
    canvas[:, :, :3] = 0.14
    for idx, (name, yaw_d, el_d, crop) in enumerate(tile_specs):
        glb = os.path.join(OUT_DIR, f'{name}.glb')
        if not os.path.isfile(glb):
            continue
        t_png = os.path.join(tmp_dir, f'tile_{idx:02d}.png')
        _render_single_tile(glb, t_png, tile_w=tile_w, tile_h=tile_h, yaw_deg=yaw_d, elev_deg=el_d, crop_box=crop)
        im = bpy.data.images.load(t_png, check_existing=False)
        px = np.empty(tile_w * tile_h * 4, dtype=np.float32)
        im.pixels.foreach_get(px)
        bpy.data.images.remove(im)
        arr = px.reshape(tile_h, tile_w, 4)  # Blender image bottom-up!
        r = idx // cols
        c = idx % cols
        # Place top row at highest Y in Blender bottom-up image coordinates
        y0 = (rows - 1 - r) * tile_h
        x0 = c * tile_w
        # 2px dark frame border between tiles
        canvas[y0 + 2:y0 + tile_h - 2, x0 + 2:x0 + tile_w - 2, :] = arr[2:tile_h - 2, 2:tile_w - 2, :]

    reset()
    out_im = bpy.data.images.new('doelger_sheet', cols * tile_w, rows * tile_h, alpha=False)
    out_im.pixels.foreach_set(canvas.ravel())
    out_im.filepath_raw = out_png
    out_im.file_format = 'PNG'
    out_im.save()
    bpy.data.images.remove(out_im)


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
    multi = bool(spec.get('multi_material', False))

    if multi:
        m_op, m_gl = split_glass_mesh(m)
        obj, paints = to_object(m_op, name)
    else:
        m_gl = Mesh()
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

    if multi:
        assign_multi_materials(obj, paints, albedo_img, nrm_img, mr_img)
        append_glass_object(obj, m_gl, name)
    else:
        assign_body_material(obj, albedo_img, nrm_img, mr_img)

    out_path = os.path.join(OUT_DIR, f'{name}.glb')
    export_glb(obj, out_path)

    info = read_glb(out_path)
    raw = open(out_path, 'rb').read()
    assert all(im['baseline'] and im['mime'] == 'image/jpeg' for im in info['images']), f'{name}: images {info["images"]}'
    assert all(info['hasMaps'].values()), f'{name}: missing PBR maps {info["hasMaps"]}'
    max_tris = spec.get('max_tris', 4500)
    assert info['triangles'] <= max_tris, f'{name}: {info["triangles"]} tris exceeds budget {max_tris}'
    if multi:
        for md in info['materialDetails']:
            mn_s = md['name']
            if mn_s == 'body':
                assert md['metallicFactor'] == 0.0, f'{name}: dielectric body metallicFactor={md["metallicFactor"]}'
                assert md['hasBaseColor'] and md['hasNormal'] and md['hasMetallicRoughness'], f'{name}: body missing maps'
            elif mn_s.endswith(':clear-glass'):
                assert md['alphaMode'] == 'BLEND', f'{name}: {mn_s} must be AlphaMode::Blend'
                assert 0.04 <= md['roughnessFactor'] <= 0.14, f'{name}: {mn_s} roughness={md["roughnessFactor"]}'
                assert md['metallicFactor'] == 0.0, f'{name}: {mn_s} metallicFactor={md["metallicFactor"]}'
            elif mn_s.endswith(':frosted-glass'):
                assert md['alphaMode'] == 'BLEND', f'{name}: {mn_s} must be AlphaMode::Blend'
                assert 0.25 <= md['roughnessFactor'] <= 0.55, f'{name}: {mn_s} roughness={md["roughnessFactor"]}'
                assert md['metallicFactor'] == 0.0, f'{name}: {mn_s} metallicFactor={md["metallicFactor"]}'
            elif mn_s.endswith(':emissive'):
                assert md['metallicFactor'] == 0.0, f'{name}: emissive {mn_s} metallicFactor={md["metallicFactor"]}'
                assert md['hasBaseColor'] and md['hasNormal'] and md['hasMetallicRoughness'], f'{name}: {mn_s} missing maps'
            elif any(mn_s.endswith(sfx) for sfx in (':brass', ':chrome', ':stainless', ':metallic')):
                assert md['metallicFactor'] == 1.0, f'{name}: bare metal {mn_s} metallicFactor={md["metallicFactor"]}'
                assert md['hasBaseColor'] and md['hasNormal'] and md['hasMetallicRoughness'], f'{name}: {mn_s} missing maps'
    else:
        assert info['materials'][0] == 'body', f'{name}: first material {info["materials"][0]}'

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
    print(f'BUILT {name}: {info["triangles"]} tris, {len(raw)//1024} KB, dims={[round(d,2) for d in info["dims"]]}, mats={info["materials"]}', flush=True)
    return row


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    renders_dir = None
    doelger_sheet = False
    want = []
    i = 0
    while i < len(argv):
        if argv[i] == '--renders' and i + 1 < len(argv):
            renders_dir = argv[i + 1]
            i += 2
        elif argv[i] == '--doelger-sheet':
            doelger_sheet = True
            i += 1
        elif argv[i] == '--only' and i + 1 < len(argv):
            for tok in argv[i + 1].split(','):
                tok = tok.strip()
                if tok:
                    want.append(tok)
            i += 2
        elif argv[i].startswith('--only='):
            for tok in argv[i].split('=', 1)[1].split(','):
                tok = tok.strip()
                if tok:
                    want.append(tok)
            i += 1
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
            'verified 4K CC0-1.0 PBR sources and Cycles AO/bevel bakes. Frame: glTF Y-up, dielectric '
            '`body` + tagged bare-metal (`:brass`, `:chrome`, `:stainless`, `:metallic`) 2048x2048 '
            'baseline-JPEG PBR atlases (albedo, tangent-space normal, ORM [R=AO, G=roughness, B=metalness]) '
            'and AlphaMode::Blend glazing (`:clear-glass`, `:frosted-glass`) for global F_GLASS Fresnel.'
        ),
        'assets': dict(sorted(existing.items())),
    }
    with open(PROVENANCE_PATH, 'w') as f:
        json.dump(prov, f, indent=2)
        f.write('\n')
    print(f'WROTE {PROVENANCE_PATH} ({len(existing)} assets)', flush=True)

    if renders_dir:
        os.makedirs(renders_dir, exist_ok=True)
        if doelger_sheet or any(n in DOELGER_14_NAMES for n in names):
            sheet_path = os.path.join(renders_dir, 'doelger_14_heroes_studio.png')
            render_doelger_studio_sheet(sheet_path)
            print(f'RENDERED {sheet_path}', flush=True)
        else:
            sheet_path = os.path.join(renders_dir, 'sunset_interior_heroes_studio.png')
            render_studio_sheet(list(SPECS.keys()), sheet_path)
            print(f'RENDERED {sheet_path}', flush=True)


if __name__ == '__main__':
    main()

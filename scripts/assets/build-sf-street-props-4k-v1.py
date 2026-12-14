"""Build the San Francisco 4K PBR sidewalk hero street-prop upgrades (sf-street-props-4k-v1).

Upgrades the 10 highest-visibility recurring San Francisco street-furniture assets from legacy
512px/1024px GLBs to smooth-beveled, museum-grade Blender hero meshes with verified UV0 in [0,1],
explicit semantic shader tags (`:cast-iron`, `:steel`, `:stainless`, `:brass`, `:painted-metal`,
`:wood`, `:clear-glass`, `:lamp-glass`, `:emissive-glass`), and Cycles-baked 4K (4096x4096)
baseline JPEG PBR triples (sRGB albedo, OpenGL +Y tangent normal, linear ORM [R=AO, G=rough, B=metal]).

Usage (headless, Blender 4.5 / 5.x):
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \\
      --python scripts/assets/build-sf-street-props-4k-v1.py -- \\
      [kind ...] [--renders DIR] [--no-build]

Assets built into public/assets/street-props/:
  1. transitShelter-4k-v1.glb - SF Muni wave-roof stainless & glass transit shelter + backlit ad vitrine
  2. bench-4k-v1.glb          - SF scrolled cast-iron & contoured California redwood slat street bench
  3. lampHistoric-4k-v1.glb   - SF historic 16-flute cast-iron twin-globe boulevard lamp (`lamp_glass`)
  4. parkingMeter-4k-v1.glb   - SFMTA IPS single-space smart solar parking meter + bolted base collar
  5. payStation-4k-v1.glb     - SFMTA Parkeon/Cale upright solar multi-space Pay-by-Plate kiosk
  6. mailbox-4k-v1.glb        - USPS deep-blue cast-steel curved-hood street collection box + snorkel
  7. newsBox-4k-v1.glb        - SF enameled sidewalk newspaper dispenser + acrylic window & front page
  8. bikeRack-4k-v1.glb       - SFMTA galvanized tubular steel dual inverted-U bike rack + bolted rail
  9. cafeSet-4k-v1.glb        - SF sidewalk bistro walnut/brass round cafe table + twin angled chairs
 10. sandwichBoard-4k-v1.glb  - Weathered oiled cedar A-frame chalkboard + brass hinges & chains
"""

import gc
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
import zlib

import bpy
import numpy as np
from mathutils import Quaternion, Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SCRIPT = os.path.abspath(__file__)
OUT_DIR = os.path.join(ROOT, 'public', 'assets', 'street-props')
OUT_PROV = os.path.join(OUT_DIR, 'sf-street-props-4k-v1.provenance.json')

# Load shared deterministic geometry/Cycles-baking/glTF utilities from build-sf-vlog-props-v1.py
_VLOG_PATH = os.path.join(os.path.dirname(__file__), 'build-sf-vlog-props-v1.py')
_spec = importlib.util.spec_from_file_location('_sf_vlog_base', _VLOG_PATH)
vb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vb)

Mesh = vb.Mesh
lathe = vb.lathe
rect_loft = vb.rect_loft
sweep = vb.sweep
box = vb.box
bevel_box = vb.bevel_box
cube = vb.cube
bar = vb.bar
bez = vb.bez
catenary_pts = vb.catenary_pts
flutes = vb.flutes
hexbolt = vb.hexbolt
lin_hex = vb.lin_hex
fbm = vb.fbm
vnoise = vb.vnoise
ss = vb.ss
stamp_text = vb.stamp_text

ATLAS_PX = 4096
AO_BAKE_PX = 2048
STRIP_H = 256
JPEG_QUALITY_ALB = 88
JPEG_QUALITY_ORM = 90
JPEG_QUALITY_NRM = 92

LAMP_EMISSIVE = (0.85, 0.68, 0.42)
AD_EMISSIVE = (0.36, 0.35, 0.33)


def P(**kw):
    return kw


PAINTS = {
    # --- 1. transitShelter ---
    'sh_iron':      P(c='#272b2f', r=0.46, m=0.42, mottle=0.14, streak=0.22, grime=0.24,
                      wear=0.34, wear_col='#5c6268', wear_metal=0.72, rust=0.06, cast_grain=1.0, bump=0.011),
    'sh_roof':      P(c='#9ea5ab', r=0.28, m=0.86, mottle=0.12, streak=0.20, grime=0.18,
                      wear=0.30, wear_col='#c6ccd2', wear_metal=0.92, brushed=1.0, corrug=1.0, bump=0.008),
    'sh_stainless': P(c='#b4bac0', r=0.24, m=0.92, mottle=0.08, streak=0.10, grime=0.10,
                      wear=0.28, wear_col='#d6dce2', wear_metal=0.95, brushed=1.0, bump=0.005),
    'sh_bench':     P(c='#2d3237', r=0.42, m=0.52, mottle=0.12, streak=0.16, grime=0.18,
                      wear=0.36, wear_col='#6d747b', wear_metal=0.80, perf=1.0, bump=0.010),
    'sh_glass':     P(c='#68838e', r=0.07, m=0.00, mottle=0.03, streak=0.10, grime=0.08, glass=1.0, bump=0.002),
    'sh_ad':        P(c='#ddd7ca', r=0.10, m=0.00, mottle=0.02, streak=0.06, shelter_ad=1.0, bump=0.002),

    # --- 2. bench ---
    'bn_iron':      P(c='#202528', r=0.48, m=0.42, mottle=0.16, streak=0.24, grime=0.34,
                      wear=0.40, wear_col='#5b6368', wear_metal=0.72, rust=0.11, cast_grain=1.0, bump=0.013),
    'bn_wood':      P(c='#7d4c32', r=0.72, m=0.00, mottle=0.20, fade=0.14, streak=0.16, grime=0.18,
                      wear=0.28, wear_col='#9c7054', wood_grain=1.0, bump=0.014),
    'bn_bolts':     P(c='#adb3b8', r=0.28, m=0.88, mottle=0.10, streak=0.10, grime=0.12,
                      wear=0.32, wear_col='#d0d5da', wear_metal=0.94, bump=0.005),

    # --- 3. lampHistoric ---
    'lp_iron':      P(c='#232b28', r=0.46, m=0.38, mottle=0.16, fade=0.08, streak=0.26, grime=0.30,
                      wear=0.38, wear_col='#56645e', wear_metal=0.68, rust=0.10, cast_grain=1.0, bump=0.013),
    'lp_brass':     P(c='#a68443', r=0.30, m=0.86, mottle=0.18, streak=0.14, grime=0.12,
                      wear=0.40, wear_col='#cfb16b', wear_metal=0.92, bump=0.008),
    'lp_globe':     P(c='#ece2cf', r=0.30, m=0.00, mottle=0.04, streak=0.06, dust=0.05, lamp_globe=1.0, bump=0.005),

    # --- 4. parkingMeter ---
    'pm_post':      P(c='#7f858a', r=0.38, m=0.78, mottle=0.14, streak=0.22, grime=0.32,
                      wear=0.36, wear_col='#b1b7bc', wear_metal=0.88, rust=0.10, zinc=1.0, bump=0.009),
    'pm_vault':     P(c='#33393e', r=0.48, m=0.44, mottle=0.14, streak=0.20, grime=0.24,
                      wear=0.38, wear_col='#6d747a', wear_metal=0.76, cast_grain=1.0, bump=0.012),
    'pm_head':      P(c='#4a535c', r=0.38, m=0.28, mottle=0.10, fade=0.08, streak=0.16, grime=0.14,
                      wear=0.34, wear_col='#848e96', wear_metal=0.62, meter_body=1.0, bump=0.007),
    'pm_trim':      P(c='#b2b8be', r=0.26, m=0.90, mottle=0.08, streak=0.10, grime=0.08,
                      wear=0.30, wear_col='#d4dade', wear_metal=0.94, brushed=1.0, bump=0.005),
    'pm_glass':     P(c='#111d30', r=0.10, m=0.04, mottle=0.03, dust=0.05, solar_meter=1.0, bump=0.003),

    # --- 5. payStation ---
    'ps_base':      P(c='#22272c', r=0.56, m=0.36, mottle=0.16, streak=0.24, grime=0.46,
                      wear=0.36, wear_col='#565e64', wear_metal=0.62, rust=0.10, cast_grain=1.0, bump=0.013),
    'ps_body':      P(c='#243b57', r=0.38, m=0.22, mottle=0.10, fade=0.08, streak=0.20, grime=0.22,
                      wear=0.34, wear_col='#5c7692', wear_metal=0.56, pay_body=1.0, bump=0.008),
    'ps_face':      P(c='#adb4bb', r=0.26, m=0.88, mottle=0.10, streak=0.12, grime=0.12,
                      wear=0.32, wear_col='#d0d6dc', wear_metal=0.94, pay_face=1.0, brushed=1.0, bump=0.006),
    'ps_solar':     P(c='#0f1a2d', r=0.12, m=0.04, mottle=0.03, dust=0.06, solar=1.0, bump=0.003),

    # --- 6. mailbox ---
    'mb_blue':      P(c='#163462', r=0.38, m=0.20, mottle=0.12, fade=0.10, streak=0.24, grime=0.28,
                      wear=0.40, wear_col='#5b7496', wear_metal=0.56, rust=0.08, mb_art=1.0, bump=0.009),
    'mb_legs':      P(c='#172438', r=0.54, m=0.34, mottle=0.16, streak=0.28, grime=0.48,
                      wear=0.38, wear_col='#4f5d70', wear_metal=0.64, rust=0.16, cast_grain=1.0, bump=0.013),
    'mb_handle':    P(c='#b6bcc2', r=0.24, m=0.90, mottle=0.08, streak=0.10, grime=0.08,
                      wear=0.32, wear_col='#d8dde2', wear_metal=0.95, brushed=1.0, bump=0.005),

    # --- 7. newsBox ---
    'nb_base':      P(c='#232629', r=0.56, m=0.36, mottle=0.16, streak=0.24, grime=0.48,
                      wear=0.38, wear_col='#585c60', wear_metal=0.64, rust=0.14, cast_grain=1.0, bump=0.013),
    'nb_body':      P(c='#1d4d54', r=0.38, m=0.18, mottle=0.12, fade=0.10, streak=0.22, grime=0.26,
                      wear=0.42, wear_col='#5e8186', wear_metal=0.54, rust=0.08, nb_art=1.0, bump=0.009),
    'nb_chrome':    P(c='#b8bec4', r=0.22, m=0.92, mottle=0.08, streak=0.10, grime=0.10,
                      wear=0.30, wear_col='#dce1e6', wear_metal=0.95, brushed=1.0, bump=0.005),
    'nb_window':    P(c='#d6cfc0', r=0.08, m=0.00, mottle=0.04, streak=0.08, grime=0.06, news_page=1.0, bump=0.003),

    # --- 8. bikeRack ---
    'br_tube':      P(c='#8b9298', r=0.32, m=0.86, mottle=0.14, streak=0.18, grime=0.22,
                      wear=0.46, wear_col='#c8ced4', wear_metal=0.94, rust=0.06, zinc=1.0, rack_scuff=1.0, bump=0.008),
    'br_base':      P(c='#4c5258', r=0.48, m=0.66, mottle=0.16, streak=0.22, grime=0.48,
                      wear=0.38, wear_col='#858c92', wear_metal=0.82, rust=0.16, cast_grain=1.0, bump=0.012),

    # --- 9. cafeSet ---
    'cf_wood':      P(c='#6f472e', r=0.58, m=0.00, mottle=0.18, fade=0.10, streak=0.12, grime=0.14,
                      wear=0.26, wear_col='#926b4e', wood_grain=1.0, bump=0.012),
    'cf_brass':     P(c='#b28f48', r=0.26, m=0.88, mottle=0.14, streak=0.10, grime=0.10,
                      wear=0.36, wear_col='#d6b973', wear_metal=0.94, bump=0.006),
    'cf_iron':      P(c='#222629', r=0.44, m=0.46, mottle=0.14, streak=0.20, grime=0.28,
                      wear=0.36, wear_col='#5e656b', wear_metal=0.76, rust=0.07, cast_grain=1.0, bump=0.011),

    # --- 10. sandwichBoard ---
    'sb_wood':      P(c='#754b2f', r=0.66, m=0.00, mottle=0.18, fade=0.12, streak=0.16, grime=0.22,
                      wear=0.30, wear_col='#9c7455', wood_grain=1.0, bump=0.013),
    'sb_chalk':     P(c='#1d2023', r=0.84, m=0.00, mottle=0.10, streak=0.08, grime=0.14, chalk_board=1.0, bump=0.006),
    'sb_brass':     P(c='#ad8a44', r=0.28, m=0.88, mottle=0.14, streak=0.10, grime=0.10,
                      wear=0.36, wear_col='#d4b56c', wear_metal=0.93, bump=0.007),
}
vb.PAINTS.update(PAINTS)

SEMANTIC_MATS = {
    'transitShelter': [
        dict(name='shelter_structure:cast-iron', shaderTag='cast-iron', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('sh_iron', 'sh_bench')),
        dict(name='shelter_roof_steel:metallic', shaderTag='metallic', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('sh_roof', 'sh_stainless')),
        dict(name='shelter_glass:clear-glass', shaderTag='clear-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, paints=('sh_glass',)),
        dict(name='ad_panel:emissive-glass', shaderTag='emissive-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, paints=('sh_ad',), emissive=AD_EMISSIVE),
    ],
    'bench': [
        dict(name='bench_frame_iron:cast-iron', shaderTag='cast-iron', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('bn_iron',)),
        dict(name='bench_redwood_slats:wood', shaderTag='wood', surfaceClass='wood',
             surfaceTagId=6, paints=('bn_wood',)),
        dict(name='bench_carriage_bolts:stainless', shaderTag='stainless', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('bn_bolts',)),
    ],
    'lampHistoric': [
        dict(name='lamp_column_iron:cast-iron', shaderTag='cast-iron', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('lp_iron',)),
        dict(name='lamp_brass_finial:brass', shaderTag='brass', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('lp_brass',)),
        dict(name='lamp_glass:lamp-glass', shaderTag='lamp-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, paints=('lp_globe',), emissive=LAMP_EMISSIVE),
    ],
    'parkingMeter': [
        dict(name='meter_post_steel:steel', shaderTag='steel', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('pm_post', 'pm_vault')),
        dict(name='meter_head_enamel:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('pm_head',)),
        dict(name='meter_face_stainless:stainless', shaderTag='stainless', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('pm_trim',)),
        dict(name='meter_solar_glass:clear-glass', shaderTag='clear-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, paints=('pm_glass',)),
    ],
    'payStation': [
        dict(name='pay_base_iron:cast-iron', shaderTag='cast-iron', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('ps_base',)),
        dict(name='pay_body_enamel:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('ps_body',)),
        dict(name='pay_face_stainless:stainless', shaderTag='stainless', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('ps_face',)),
        dict(name='pay_solar_glass:clear-glass', shaderTag='clear-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, paints=('ps_solar',)),
    ],
    'mailbox': [
        dict(name='mailbox_usps_blue:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('mb_blue',)),
        dict(name='mailbox_legs_iron:cast-iron', shaderTag='cast-iron', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('mb_legs',)),
        dict(name='mailbox_handle_stainless:stainless', shaderTag='stainless', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('mb_handle',)),
    ],
    'newsBox': [
        dict(name='newsbox_base_iron:cast-iron', shaderTag='cast-iron', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('nb_base',)),
        dict(name='newsbox_enamel:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('nb_body',)),
        dict(name='newsbox_chrome:stainless', shaderTag='stainless', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('nb_chrome',)),
        dict(name='newsbox_window_glass:clear-glass', shaderTag='clear-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, paints=('nb_window',)),
    ],
    'bikeRack': [
        dict(name='bikerack_galvanized:stainless', shaderTag='stainless', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('br_tube',)),
        dict(name='bikerack_flange_iron:cast-iron', shaderTag='cast-iron', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('br_base',)),
    ],
    'cafeSet': [
        dict(name='cafeset_wood_top:wood', shaderTag='wood', surfaceClass='wood',
             surfaceTagId=6, paints=('cf_wood',)),
        dict(name='cafeset_brass_rim:brass', shaderTag='brass', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('cf_brass',)),
        dict(name='cafeset_iron_frame:cast-iron', shaderTag='cast-iron', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('cf_iron',)),
    ],
    'sandwichBoard': [
        dict(name='board_cedar_frame:wood', shaderTag='wood', surfaceClass='wood',
             surfaceTagId=6, paints=('sb_wood',)),
        dict(name='board_slate_panel:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('sb_chalk',)),
        dict(name='board_brass_hardware:brass', shaderTag='brass', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('sb_brass',)),
    ],
}

SOURCES = [
    dict(id='sf-muni-shelter', value='SFMTA / Clear Channel wave-roof Muni shelter (~3.60 x 2.60 x 1.31 m)', url='https://sfpublicworks.org/services/street-furniture'),
    dict(id='sf-bench-redwood', value='SF cast-iron scroll-arm & redwood-slat bench (1.09 x 0.844 x 0.611 m)', url='https://sfpublicworks.org/services/street-furniture'),
    dict(id='sf-historic-lamp', value='SF fluted cast-iron twin-globe boulevard lamp (3.146 x 7.62 x 0.554 m)', url='https://sfpuc.gov/programs/streetlights'),
    dict(id='sfmta-parking-meter', value='SFMTA IPS single-space smart solar parking meter (0.325 x 1.251 x 0.222 m)', url='https://www.sfmta.com/getting-around/drive-park/parking-meters'),
    dict(id='sfmta-pay-station', value='SFMTA multi-space solar Pay-by-Plate kiosk (~0.36 x 1.48 x 0.29 m)', url='https://www.sfmta.com/getting-around/drive-park/parking-meters'),
    dict(id='usps-collection-box', value='USPS 1033A deep-blue cast-steel curved-hood street mailbox (0.57 x 1.20 x 0.49 m)', url='https://www.usps.com'),
    dict(id='sf-news-box', value='SF enameled sidewalk newsrack dispenser (0.604 x 1.18 x 0.436 m)', url='https://sfpublicworks.org/services/newsracks'),
    dict(id='sfmta-bike-rack', value='SFMTA sidewalk galvanized tubular dual inverted-U bike rack (1.952 x 0.92 x 0.727 m)', url='https://www.sfmta.com/getting-around/bike/bike-parking'),
    dict(id='sf-bistro-cafe-set', value='SF sidewalk round bistro table & twin chairs (1.721 x 0.86 x 0.743 m)', url='https://sf.gov/shared-spaces'),
    dict(id='sf-aframe-board', value='SF sidewalk wooden A-frame chalkboard menu sign (0.503 x 1.00 x 0.609 m)', url='https://sfpublicworks.org'),
]


# ============================================================================ 1. transitShelter

def build_transit_shelter(m):
    """SF Muni wave-roof transit shelter: x in [-1.78, 1.82], y in [0, 2.60], z in [-0.68, 0.63]."""
    z_back = 0.46
    col_xs = (-1.64, -0.18, 1.16)
    # 3 structural columns with bolted cast-iron sidewalk flanges
    for cx in col_xs:
        lathe(m, [(0.115, -0.025), (0.115, 0.018), (0.104, 0.028), (0.068, 0.036),
                  (0.060, 0.14), (0.056, 2.26), (0.066, 2.30), (0.050, 2.34)],
              14, 'sh_iron', at=(cx, 0.0, z_back))
        for k in range(4):
            ang = math.radians(45 + 90 * k)
            hexbolt(m, (cx + 0.090 * math.cos(ang), 0.018, z_back + 0.090 * math.sin(ang)), 0.011, 0.016, 'sh_stainless')

    # Rear stainless upper & lower horizontal windbreak rails
    bevel_box(m, (-1.68, 0.18, z_back - 0.032), (1.18, 0.24, z_back + 0.032), 0.008, 'sh_iron')
    bevel_box(m, (-1.68, 2.14, z_back - 0.035), (1.18, 2.22, z_back + 0.035), 0.008, 'sh_iron')

    # 2 large laminated tempered glass back panels + brushed stainless spider clamps
    for x0, x1 in ((-1.56, -0.26), (-0.10, 1.08)):
        box(m, (x0, 0.24, z_back - 0.011), (x1, 2.14, z_back + 0.011), 'sh_glass')
        for sx in (x0 + 0.07, x1 - 0.07):
            for sy in (0.38, 1.98):
                bevel_box(m, (sx - 0.032, sy - 0.028, z_back - 0.026),
                          (sx + 0.032, sy + 0.028, z_back + 0.026), 0.005, 'sh_stainless')

    # Left-side narrow windbreak glass wing
    bevel_box(m, (-1.70, 0.18, -0.18), (-1.60, 0.24, z_back), 0.008, 'sh_iron')
    bevel_box(m, (-1.70, 2.14, -0.18), (-1.60, 2.22, z_back), 0.008, 'sh_iron')
    lathe(m, [(0.068, -0.02), (0.068, 0.016), (0.042, 0.030), (0.038, 2.24)], 12, 'sh_iron', at=(-1.65, 0.0, -0.18))
    box(m, (-1.662, 0.24, -0.15), (-1.638, 2.14, z_back - 0.06), 'sh_glass')

    # Illuminated double-sided ad vitrine on +X end (x in [1.18, 1.78], z in [-0.56, 0.56])
    bevel_box(m, (1.20, -0.02, -0.58), (1.76, 0.14, 0.58), 0.014, 'sh_iron')
    bevel_box(m, (1.24, 0.14, -0.56), (1.72, 2.26, 0.56), 0.018, 'sh_iron')
    # Recessed glowing ad panels (both faces)
    box(m, (1.225, 0.28, -0.46), (1.248, 2.12, 0.46), 'sh_ad')
    box(m, (1.712, 0.28, -0.46), (1.735, 2.12, 0.46), 'sh_ad')
    # Stainless vitrine bezel trim
    for sy in (0.26, 2.14):
        bevel_box(m, (1.22, sy - 0.018, -0.49), (1.74, sy + 0.018, 0.49), 0.006, 'sh_stainless')

    # Wave-curved corrugated stainless steel roof canopy (y peaks at 2.59 m, z in [-0.67, 0.62])
    n_z = 14
    x_l, x_r = -1.77, 1.81
    zs = [-0.66 + (1.27 * k / (n_z - 1)) for k in range(n_z)]

    def roof_y(z):
        t = (z + 0.66) / 1.27
        # Iconic SF wave profile: rises gently over front lip, crests mid-roof, curves down rear
        return 2.36 + 0.21 * math.sin(t * math.pi) - 0.05 * math.cos(t * math.pi * 1.35)

    for k in range(n_z - 1):
        z0, z1 = zs[k], zs[k + 1]
        y0, y1 = roof_y(z0), roof_y(z1)
        thick = 0.048
        # Build angled slab segment across full roof width
        dz = z1 - z0
        dy = y1 - y0
        ang = math.atan2(dy, dz)
        q = Quaternion((1, 0, 0), -ang)
        seg_len = math.hypot(dz, dy)
        mid = Vector((0.02, 0.5 * (y0 + y1), 0.5 * (z0 + z1)))
        box(m, (x_l, mid.y - thick * 0.5, mid.z - seg_len * 0.52),
            (x_r, mid.y + thick * 0.5, mid.z + seg_len * 0.52), 'sh_roof', q=q, pivot=mid)

    # Transverse structural curved steel ribs under the canopy
    for rx in (-1.64, -0.90, -0.18, 0.50, 1.16, 1.72):
        pts = [(rx, roof_y(z) - 0.055, z) for z in zs]
        sweep(m, pts, [0.026] * len(pts), 8, 'sh_iron')

    # Front curved fascia drip edge
    bevel_box(m, (x_l, roof_y(-0.66) - 0.036, -0.68), (x_r, roof_y(-0.66) + 0.030, -0.62), 0.008, 'sh_stainless')
    bevel_box(m, (x_l, roof_y(0.61) - 0.036, 0.58), (x_r, roof_y(0.61) + 0.028, 0.63), 0.008, 'sh_stainless')

    # Cantilevered curved perforated Muni passenger bench + stainless armrests
    bx0, bx1 = -1.42, 0.96
    seat_pts = [(-0.04, 0.43), (0.04, 0.455), (0.16, 0.46), (0.28, 0.45), (0.34, 0.52), (0.37, 0.66), (0.39, 0.80)]
    for k in range(len(seat_pts) - 1):
        z0, y0 = seat_pts[k]
        z1, y1 = seat_pts[k + 1]
        ang = math.atan2(y1 - y0, z1 - z0)
        q = Quaternion((1, 0, 0), -ang)
        seg = math.hypot(z1 - z0, y1 - y0)
        mid = Vector((0.5 * (bx0 + bx1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)))
        box(m, (bx0, mid.y - 0.016, mid.z - seg * 0.52),
            (bx1, mid.y + 0.016, mid.z + seg * 0.52), 'sh_bench', q=q, pivot=mid)
    # Bench support legs & armrests
    for lx in (-1.28, -0.22, 0.82):
        sweep(m, [(lx, -0.015, 0.08), (lx, 0.24, 0.14), (lx, 0.43, 0.18), (lx, 0.45, z_back - 0.03)],
              [0.026, 0.024, 0.024, 0.024], 8, 'sh_iron')
    for ax in (-1.38, -0.22, 0.92):
        arm = bez([(ax, 0.46, 0.00), (ax, 0.65, 0.00), (ax, 0.66, 0.24), (ax, 0.65, 0.36)], 10)
        sweep(m, arm, [0.016] * len(arm), 8, 'sh_stainless')


# ============================================================================ 2. bench

def lerp_r(r0, r1, n):
    return [r0 + (r1 - r0) * (i / max(1, n - 1)) for i in range(n)]


def build_bench(m):
    """SF scrolled cast-iron & redwood-slat bench: x in [-0.545, 0.545], y in [0, 0.844], z in [-0.31, 0.30]."""
    half_x = 0.540
    # 2 sculpted cast-iron end frames with scrolled arms and bolted feet
    for sx in (-0.475, 0.475):
        # Front leg curving gracefully into armrest
        front_leg = bez([(sx, 0.01, -0.26), (sx, 0.22, -0.24), (sx, 0.44, -0.23), (sx, 0.58, -0.22)], 12)
        sweep(m, front_leg, lerp_r(0.024, 0.018, len(front_leg)), 10, 'bn_iron')
        # Rear leg curving smoothly up to backrest crest
        rear_leg = bez([(sx, 0.01, 0.22), (sx, 0.24, 0.18), (sx, 0.45, 0.16), (sx, 0.82, 0.27)], 14)
        sweep(m, rear_leg, lerp_r(0.024, 0.016, len(rear_leg)), 10, 'bn_iron')
        # Seat rail & scrolled armrest
        seat_rail = bez([(sx, 0.42, -0.24), (sx, 0.45, -0.11), (sx, 0.44, 0.04), (sx, 0.42, 0.16)], 10)
        sweep(m, seat_rail, [0.018] * len(seat_rail), 8, 'bn_iron')
        arm_rail = bez([(sx, 0.57, -0.25), (sx, 0.62, -0.14), (sx, 0.60, 0.05), (sx, 0.57, 0.19)], 12)
        sweep(m, arm_rail, lerp_r(0.019, 0.016, len(arm_rail)), 8, 'bn_iron')
        # Decorative inner scroll strut
        scroll = bez([(sx, 0.22, -0.21), (sx, 0.34, -0.10), (sx, 0.33, 0.05), (sx, 0.26, 0.15)], 10)
        sweep(m, scroll, [0.013] * len(scroll), 8, 'bn_iron')
        # Bolted anchor foot pads
        for fz in (-0.26, 0.22):
            bevel_box(m, (sx - 0.042, -0.012, fz - 0.048), (sx + 0.042, 0.022, fz + 0.048), 0.006, 'bn_iron')
            hexbolt(m, (sx, 0.022, fz), 0.010, 0.014, 'bn_bolts')

    # Underside cast-iron tie bars
    bar(m, (-0.475, 0.36, -0.04), (0.475, 0.36, -0.04), 0.022, 0.020, 'bn_iron')
    bar(m, (-0.475, 0.24, 0.16), (0.475, 0.24, 0.16), 0.020, 0.018, 'bn_iron')

    # 5 ergonomically curved beveled California redwood seat slats + carriage bolts
    seat_slats = [
        (-0.265, 0.415, -24.0),
        (-0.180, 0.445, -6.0),
        (-0.085, 0.452, 2.0),
        (0.010, 0.446, 6.0),
        (0.105, 0.436, 9.0),
    ]
    for sz, sy, pitch_deg in seat_slats:
        q = Quaternion((1, 0, 0), math.radians(pitch_deg))
        piv = Vector((0.0, sy, sz))
        bevel_box(m, (-half_x, sy - 0.015, sz - 0.036), (half_x, sy + 0.015, sz + 0.036), 0.005, 'bn_wood', q=q, pivot=piv)
        for bx in (-0.475, 0.475):
            hexbolt(m, (bx, sy + 0.016, sz), 0.008, 0.006, 'bn_bolts')

    # 4 lumbar-contoured beveled redwood backrest slats + carriage bolts
    back_slats = [
        (0.188, 0.545, 74.0),
        (0.214, 0.635, 72.0),
        (0.240, 0.725, 70.0),
        (0.264, 0.812, 68.0),
    ]
    for bz, by, pitch_deg in back_slats:
        q = Quaternion((1, 0, 0), math.radians(pitch_deg))
        piv = Vector((0.0, by, bz))
        bevel_box(m, (-half_x, by - 0.014, bz - 0.034), (half_x, by + 0.014, bz + 0.034), 0.005, 'bn_wood', q=q, pivot=piv)
        for bx in (-0.475, 0.475):
            hexbolt(m, (bx, by, bz - 0.018), 0.008, 0.006, 'bn_bolts', axis=(0, 0, -1))


# ============================================================================ 3. lampHistoric

def build_lamp_historic(m):
    """SF fluted cast-iron twin-globe boulevard lamp: x in [-1.57, 1.57], y in [0, 7.62], z in [-0.28, 0.28]."""
    # Octagonal stepped Beaux-Arts plinth (y = -0.04 .. 1.24 m)
    lathe(m, [
        (0.275, -0.04), (0.275, 0.06), (0.255, 0.09), (0.245, 0.24),
        (0.220, 0.28), (0.210, 0.96), (0.232, 1.02), (0.195, 1.12), (0.162, 1.24),
    ], 8, 'lp_iron')
    for k in range(4):
        ang = math.radians(45 + 90 * k)
        hexbolt(m, (0.252 * math.cos(ang), 0.06, 0.252 * math.sin(ang)), 0.016, 0.022, 'lp_iron')

    # Fluted tapered cast-iron column (16 flutes, y = 1.24 .. 6.22 m)
    lathe(m, [
        (0.160, 1.24), (0.145, 1.38), (0.132, 2.50), (0.118, 3.80),
        (0.106, 5.20), (0.098, 6.08), (0.132, 6.18), (0.150, 6.26),
    ], 32, 'lp_iron', shape=flutes(16, 0.06))
    # Decorative mid-shaft astragal & capital collars
    for cy, cr in ((1.28, 0.175), (3.45, 0.132), (6.16, 0.155)):
        lathe(m, [(cr * 0.85, cy - 0.04), (cr, cy), (cr * 0.85, cy + 0.04)], 16, 'lp_brass')

    # Ornate center finial spire (y = 6.26 .. 7.62 m)
    lathe(m, [
        (0.145, 6.26), (0.105, 6.44), (0.078, 6.82), (0.095, 6.94),
        (0.052, 7.12), (0.064, 7.26), (0.026, 7.46), (0.006, 7.62),
    ], 16, 'lp_iron')
    lathe(m, [(0.046, 7.20), (0.058, 7.28), (0.044, 7.36)], 12, 'lp_brass')

    # Symmetrical swept twin scroll arms + volutes + frosted milk-glass acorn globes
    for sign in (-1.0, 1.0):
        arm = bez([
            (sign * 0.08, 6.18, 0.0),
            (sign * 0.56, 6.08, 0.0),
            (sign * 1.10, 6.46, 0.0),
            (sign * 1.34, 6.72, 0.0),
        ], 16)
        sweep(m, arm, lerp_r(0.056, 0.034, len(arm)), 12, 'lp_iron')
        # Decorative lower S-scroll brace
        brace = bez([
            (sign * 0.10, 5.64, 0.0),
            (sign * 0.48, 5.76, 0.0),
            (sign * 0.84, 6.08, 0.0),
            (sign * 1.06, 6.44, 0.0),
        ], 14)
        sweep(m, brace, lerp_r(0.024, 0.020, len(brace)), 8, 'lp_iron')
        # Center rosette brass accent on arm scroll
        lathe(m, [(0.055, -0.024), (0.062, 0.0), (0.055, 0.024)], 12, 'lp_brass',
              at=(sign * 0.56, 5.96, 0.0), axis=(0, 0, 1))

        gx = sign * 1.34
        # Scalloped cast-iron lantern fitter cup
        lathe(m, [
            (0.052, 6.66), (0.088, 6.72), (0.140, 6.80), (0.156, 6.86), (0.128, 6.88),
        ], 16, 'lp_iron', at=(gx, 0.0, 0.0))
        # Frosted fluted milk-glass teardrop/acorn globe (`lamp_glass` -> night glow!)
        lathe(m, [
            (0.118, 6.87), (0.185, 6.96), (0.228, 7.10), (0.222, 7.26),
            (0.178, 7.40), (0.112, 7.49),
        ], 20, 'lp_globe', at=(gx, 0.0, 0.0), shape=flutes(12, 0.035))
        # Stepped brass dome crown cap & finial ball
        lathe(m, [
            (0.128, 7.48), (0.142, 7.51), (0.095, 7.55), (0.042, 7.58),
            (0.048, 7.60), (0.008, 7.62),
        ], 16, 'lp_brass', at=(gx, 0.0, 0.0))


# ============================================================================ 4. parkingMeter

def build_parking_meter(m):
    """SFMTA IPS smart solar single-space meter: x in [-0.16, 0.16], y in [0, 1.25], z in [-0.105, 0.117]."""
    # Heavy bolted base collar + galvanized steel round pipe post
    lathe(m, [
        (0.072, -0.04), (0.072, 0.018), (0.062, 0.028), (0.044, 0.044),
        (0.031, 0.065), (0.031, 0.875), (0.038, 0.890),
    ], 16, 'pm_post')
    for k in range(3):
        ang = math.radians(30 + 120 * k)
        hexbolt(m, (0.056 * math.cos(ang), 0.018, 0.056 * math.sin(ang)), 0.008, 0.012, 'pm_trim')

    # Cast-iron lower coin vault housing (y = 0.87 .. 1.03 m)
    rect_loft(m, [
        (0.870, 0.046, 0.048, 0.0),
        (0.900, 0.058, 0.059, 0.0),
        (1.015, 0.064, 0.065, 0.0),
        (1.035, 0.061, 0.062, 0.0),
    ], 'pm_vault', corner_r=0.016, corner_segs=3)
    # Recessed circular keylock cylinder on front vault
    lathe(m, [(0.016, 0.0), (0.016, 0.012), (0.012, 0.015)], 12, 'pm_trim', at=(0.0, 0.945, -0.066), axis=(0, 0, -1))

    # Tapered domed IPS smart meter upper head (y = 1.02 .. 1.251 m)
    rect_loft(m, [
        (1.020, 0.069, 0.073, 0.0),
        (1.090, 0.084, 0.086, -0.004),
        (1.185, 0.086, 0.084, 0.0),
        (1.228, 0.074, 0.071, 0.004),
        (1.251, 0.052, 0.049, 0.006),
    ], 'pm_head', corner_r=0.022, corner_segs=4)

    # Clear angled display & top solar dome glazing (facing -Z curb + angled sky)
    q_front = Quaternion((1, 0, 0), math.radians(-14.0))
    piv_f = Vector((0.0, 1.155, -0.082))
    bevel_box(m, (-0.062, 1.105, -0.094), (0.062, 1.205, -0.074), 0.006, 'pm_glass', q=q_front, pivot=piv_f)
    # Top solar collector window
    q_top = Quaternion((1, 0, 0), math.radians(18.0))
    piv_t = Vector((0.0, 1.236, 0.005))
    bevel_box(m, (-0.056, 1.226, -0.044), (0.056, 1.248, 0.044), 0.005, 'pm_glass', q=q_top, pivot=piv_t)

    # Brushed stainless credit-card / coin slot bezel & tactile keypad strip
    bevel_box(m, (-0.058, 1.040, -0.095), (0.058, 1.102, -0.076), 0.004, 'pm_trim')
    # Side protective bumper fins
    for sx in (-0.092, 0.092):
        bevel_box(m, (sx - 0.012, 1.075, -0.042), (sx + 0.012, 1.185, 0.042), 0.006, 'pm_vault')


# ============================================================================ 5. payStation

def build_pay_station(m):
    """SFMTA Parkeon/Cale upright multi-space solar pay station: x in [-0.19, 0.19], y in [0, 1.48], z in [-0.15, 0.15]."""
    # Bolted flared cast-iron pedestal plinth
    rect_loft(m, [
        (-0.040, 0.180, 0.142, 0.0),
        (0.025, 0.180, 0.142, 0.0),
        (0.042, 0.170, 0.134, 0.0),
        (0.260, 0.160, 0.126, 0.0),
    ], 'ps_base', corner_r=0.018, corner_segs=3)
    for sx in (-0.150, 0.150):
        for sz in (-0.115, 0.115):
            hexbolt(m, (sx, 0.025, sz), 0.010, 0.014, 'ps_face')

    # Main chamfered SFMTA cobalt-slate armored tower (y = 0.25 .. 1.37 m)
    rect_loft(m, [
        (0.250, 0.166, 0.130, 0.0),
        (0.750, 0.168, 0.132, 0.0),
        (1.260, 0.166, 0.128, 0.0),
        (1.365, 0.156, 0.118, 0.008),
    ], 'ps_body', corner_r=0.024, corner_segs=4)

    # Recessed brushed-stainless user interface faceplate on -Z front
    bevel_box(m, (-0.132, 0.72, -0.140), (0.132, 1.24, -0.118), 0.006, 'ps_face')
    # Angled sun visor hood over LCD screen
    bevel_box(m, (-0.140, 1.22, -0.172), (0.140, 1.258, -0.116), 0.006, 'ps_body')
    # Recessed receipt dispenser pocket
    bevel_box(m, (-0.075, 0.62, -0.138), (0.075, 0.69, -0.118), 0.005, 'ps_base')

    # Curved cantilevered top solar bonnet + angled monocrystalline photovoltaic glass
    bevel_box(m, (-0.168, 1.355, -0.142), (0.168, 1.445, 0.138), 0.018, 'ps_body')
    q_sol = Quaternion((1, 0, 0), math.radians(-16.0))
    piv_s = Vector((0.0, 1.452, 0.0))
    bevel_box(m, (-0.148, 1.438, -0.118), (0.148, 1.472, 0.118), 0.008, 'ps_solar', q=q_sol, pivot=piv_s)


# ============================================================================ 6. mailbox

def build_mailbox(m):
    """USPS 1033A deep-blue curved-hood street collection box: x in [-0.285, 0.285], y in [0, 1.20], z in [-0.225, 0.265]."""
    # 4 flared cast-steel legs with bolted sidewalk anchor pads
    for sx in (-0.232, 0.232):
        for sz in (-0.185, 0.205):
            bevel_box(m, (sx - 0.036, -0.025, sz - 0.036), (sx + 0.036, 0.018, sz + 0.036), 0.005, 'mb_legs')
            hexbolt(m, (sx, 0.018, sz), 0.009, 0.012, 'mb_handle')
            sweep(m, [(sx, 0.015, sz), (sx * 0.94, 0.14, sz * 0.94), (sx * 0.90, 0.29, sz * 0.90)],
                  [0.024, 0.022, 0.026], 8, 'mb_legs')

    # Main rectangular beveled sheet-steel cabinet (y = 0.27 .. 0.97 m)
    rect_loft(m, [
        (0.270, 0.274, 0.228, 0.015),
        (0.300, 0.281, 0.234, 0.015),
        (0.955, 0.281, 0.234, 0.015),
        (0.980, 0.278, 0.231, 0.015),
    ], 'mb_blue', corner_r=0.024, corner_segs=4)

    # Authentic curved barrel-vault arched top hood (y = 0.96 .. 1.20 m)
    arch_sec = []
    for k in range(11):
        t = k / 10.0
        half_d = 0.233 * math.sqrt(max(0.03, 1.0 - (t * 0.96) ** 2))
        arch_sec.append((0.965 + 0.235 * t, 0.280 - 0.009 * (t ** 2), half_d, 0.015))
    rect_loft(m, arch_sec, 'mb_blue', corner_r=0.020, corner_segs=3)

    # Front lower mail-carrier collection door bezel & lock escutcheon
    bevel_box(m, (-0.235, 0.34, -0.228), (0.235, 0.78, -0.205), 0.008, 'mb_blue')
    lathe(m, [(0.018, 0.0), (0.018, 0.012), (0.012, 0.016)], 12, 'mb_handle', at=(0.175, 0.58, -0.229), axis=(0, 0, -1))

    # Front angled rain-hood mail-drop snorkel & brushed-aluminum pull handle bar
    q_chute = Quaternion((1, 0, 0), math.radians(-22.0))
    piv_c = Vector((0.0, 0.94, -0.215))
    bevel_box(m, (-0.220, 0.84, -0.255), (0.220, 1.02, -0.175), 0.012, 'mb_blue', q=q_chute, pivot=piv_c)
    # Tubular aluminum pull-down chute handle
    handle_pts = [(-0.145, 0.915, -0.245), (-0.145, 0.915, -0.278), (0.145, 0.915, -0.278), (0.145, 0.915, -0.245)]
    sweep(m, handle_pts, [0.011] * 4, 10, 'mb_handle')


# ============================================================================ 7. newsBox

def build_news_box(m):
    """SF enameled sidewalk newsrack dispenser: x in [-0.302, 0.302], y in [0, 1.18], z in [-0.216, 0.220]."""
    # Heavy cast-iron weighted base plinth & pedestal
    bevel_box(m, (-0.270, -0.025, -0.200), (0.270, 0.032, 0.200), 0.008, 'nb_base')
    bevel_box(m, (-0.200, 0.030, -0.155), (0.200, 0.230, 0.155), 0.012, 'nb_base')

    # Main enameled sheet-metal dispenser cabinet (y = 0.22 .. 1.01 m)
    rect_loft(m, [
        (0.220, 0.294, 0.210, 0.0),
        (0.250, 0.300, 0.216, 0.0),
        (0.990, 0.300, 0.216, 0.0),
        (1.015, 0.296, 0.212, 0.0),
    ], 'nb_body', corner_r=0.016, corner_segs=3)

    # Angled upper coin-box hood crown (y = 1.01 .. 1.18 m)
    rect_loft(m, [
        (1.010, 0.296, 0.212, 0.0),
        (1.060, 0.295, 0.205, 0.006),
        (1.160, 0.280, 0.170, 0.030),
        (1.180, 0.265, 0.155, 0.036),
    ], 'nb_body', corner_r=0.014, corner_segs=3)

    # Pull-down front door frame + recessed clear acrylic window showing SF front page
    bevel_box(m, (-0.270, 0.30, -0.224), (0.270, 0.96, -0.206), 0.008, 'nb_body')
    box(m, (-0.222, 0.36, -0.226), (0.222, 0.89, -0.214), 'nb_window')
    # Chrome tubular pull-down door handle
    h_pts = [(-0.155, 0.925, -0.220), (-0.155, 0.925, -0.256), (0.155, 0.925, -0.256), (0.155, 0.925, -0.220)]
    sweep(m, h_pts, [0.010] * 4, 10, 'nb_chrome')
    # Upper chrome coin-mechanism escutcheon & return button
    bevel_box(m, (0.090, 1.035, -0.216), (0.230, 1.140, -0.184), 0.005, 'nb_chrome')


# ============================================================================ 8. bikeRack

def build_bike_rack(m):
    """SFMTA galvanized dual inverted-U bike rack: x in [-0.976, 0.976], y in [0, 0.920], z in [-0.364, 0.364]."""
    # Continuous bolted heavy steel sidewalk mounting rails (y = -0.015 .. 0.022 m)
    for sz in (-0.315, 0.315):
        bevel_box(m, (-0.970, -0.015, sz - 0.044), (0.970, 0.022, sz + 0.044), 0.005, 'br_base')
        for bx in (-0.90, -0.32, 0.32, 0.90):
            hexbolt(m, (bx, 0.022, sz), 0.010, 0.014, 'br_tube')

    # 3 graceful inverted-U heavy galvanized tubular steel hoops (smooth 16-sided sweeps!)
    for hx in (-0.64, 0.0, 0.64):
        pts = [
            (hx, 0.015, -0.315),
            (hx, 0.620, -0.315),
        ]
        # Smooth semicircular top arch (radius = 0.315 m, apex y = 0.915 m)
        n_arc = 14
        for k in range(1, n_arc):
            ang = math.pi * k / n_arc
            pz = -0.315 * math.cos(ang)
            py = 0.600 + 0.315 * math.sin(ang)
            pts.append((hx, py, pz))
        pts.extend([
            (hx, 0.620, 0.315),
            (hx, 0.015, 0.315),
        ])
        sweep(m, pts, [0.024] * len(pts), 16, 'br_tube')
        # Cast steel weld collars at rail feet
        for sz in (-0.315, 0.315):
            lathe(m, [(0.042, 0.018), (0.042, 0.036), (0.030, 0.052)], 12, 'br_base', at=(hx, 0.0, sz))


# ============================================================================ 9. cafeSet

def _build_bistro_chair(m, cx, cz, yaw_deg):
    q = Quaternion((0, 1, 0), math.radians(yaw_deg))
    piv = Vector((cx, 0.0, cz))

    def rot(x, y, z):
        v = q @ Vector((x, y, z))
        return (cx + v.x, y, cz + v.z)

    # 4 gracefully splayed slender tubular steel legs tucked cleanly under circular seat rim
    for lx, lz in ((-0.14, -0.14), (0.14, -0.14), (-0.15, 0.14), (0.15, 0.14)):
        p0 = rot(lx * 1.18, -0.008, lz * 1.18)
        p1 = rot(lx * 1.04, 0.22, lz * 1.04)
        p2 = rot(lx * 0.94, 0.44, lz * 0.94)
        sweep(m, [p0, p1, p2], [0.011, 0.011, 0.012], 8, 'cf_iron')
    # Cross stretchers
    bar(m, rot(-0.155, 0.16, -0.15), rot(0.155, 0.16, 0.15), 0.011, 0.011, 'cf_iron')
    bar(m, rot(0.155, 0.16, -0.15), rot(-0.155, 0.16, 0.15), 0.011, 0.011, 'cf_iron')

    # Contoured circular wooden seat pan
    lathe(m, [(0.0, 0.435), (0.205, 0.435), (0.214, 0.448), (0.204, 0.460), (0.0, 0.456)],
          24, 'cf_wood', at=(cx, 0.0, cz))

    # Smooth bent-steel continuous rounded backrest hoop
    arch_l = bez([rot(-0.145, 0.44, 0.135), rot(-0.175, 0.66, 0.185), rot(-0.155, 0.855, 0.228), rot(0.0, 0.865, 0.236)], 10)
    arch_r = bez([rot(0.0, 0.865, 0.236), rot(0.155, 0.855, 0.228), rot(0.175, 0.66, 0.185), rot(0.145, 0.44, 0.135)], 10)
    arch = arch_l + arch_r[1:]
    sweep(m, arch, [0.012] * len(arch), 10, 'cf_iron')

    # 2 curved horizontal wooden backrest slats
    for by in (0.64, 0.77):
        slat_pts = [rot(t * 0.155, by, 0.200 - 0.024 * (t * t - 1.0)) for t in (-1.0, -0.5, 0.0, 0.5, 1.0)]
        sweep(m, slat_pts, [0.022] * len(slat_pts), 6, 'cf_wood', squash=0.38)


def build_cafe_set(m):
    """SF sidewalk bistro round cafe table + twin angled chairs: x in [-0.86, 0.86], y in [0, 0.86], z in [-0.37, 0.37]."""
    # Center round bistro table (y = 0.74 m, r = 0.33 m) — rich dark walnut top visible inside brass band
    lathe(m, [
        (0.0, 0.710), (0.330, 0.710), (0.330, 0.742), (0.0, 0.742),
    ], 32, 'cf_wood')
    # Rolled antique brass edge band ONLY around perimeter (uncapped so walnut top stays exposed!)
    lathe(m, [
        (0.328, 0.708), (0.344, 0.716), (0.346, 0.734), (0.328, 0.744),
    ], 32, 'cf_brass', caps=(False, False))
    # Fluted cast-iron center pedestal + 3 ornate tripod feet
    lathe(m, [
        (0.110, 0.06), (0.082, 0.14), (0.044, 0.20), (0.036, 0.66), (0.088, 0.712),
    ], 16, 'cf_iron', shape=flutes(8, 0.06))
    for k in range(3):
        ang = math.radians(30 + 120 * k)
        dx, dz = math.cos(ang), math.sin(ang)
        leg = bez([
            (dx * 0.06, 0.14, dz * 0.06),
            (dx * 0.18, 0.10, dz * 0.18),
            (dx * 0.27, 0.035, dz * 0.27),
            (dx * 0.295, 0.005, dz * 0.295),
        ], 10)
        sweep(m, leg, lerp_r(0.022, 0.016, len(leg)), 8, 'cf_iron')

    # Two naturally angled Parisian sidewalk bistro chairs flanking the table
    _build_bistro_chair(m, -0.58, 0.04, -76.0)
    _build_bistro_chair(m, 0.58, -0.03, 102.0)


# ============================================================================ 10. sandwichBoard

def build_sandwich_board(m):
    """Weathered oiled cedar A-frame cafe chalkboard: x in [-0.251, 0.251], y in [0, 1.00], z in [-0.305, 0.305]."""
    half_x = 0.246
    top_y = 0.992
    tilt = math.radians(16.5)

    for sign in (-1.0, 1.0):
        q = Quaternion((1, 0, 0), sign * tilt)
        piv = Vector((0.0, top_y, 0.0))
        z_off = sign * 0.018
        # Left & right vertical hardwood stiles (full height down to grounded foot y = -0.03)
        for sx in (-half_x + 0.026, half_x - 0.026):
            bevel_box(m, (sx - 0.026, -0.040, z_off - 0.017), (sx + 0.026, top_y, z_off + 0.017),
                      0.005, 'sb_wood', q=q, pivot=piv)
        # Top & bottom cross rails neatly tenoned INSIDE the stiles (zero coplanar overlap!)
        in_x = half_x - 0.052
        bevel_box(m, (-in_x, top_y - 0.056, z_off - 0.016), (in_x, top_y - 0.001, z_off + 0.016),
                  0.004, 'sb_wood', q=q, pivot=piv)
        bevel_box(m, (-in_x, 0.125, z_off - 0.016), (in_x, 0.180, z_off + 0.016),
                  0.004, 'sb_wood', q=q, pivot=piv)
        # Recessed double-sided matte slate chalkboard panel
        box(m, (-in_x + 0.002, 0.178, z_off - 0.008), (in_x - 0.002, top_y - 0.054, z_off + 0.008),
            'sb_chalk', q=q, pivot=piv)

    # Top folding antique brass barrel hinges
    for hx in (-0.16, 0.16):
        lathe(m, [(0.011, -0.028), (0.011, 0.028)], 10, 'sb_brass', at=(hx, top_y + 0.004, 0.0), axis=(1, 0, 0))

    # Sagging brass side spreader chains connecting front & rear legs at y ~ 0.34 m
    z_chain = (top_y - 0.34) * math.sin(tilt) + 0.016
    for sx in (-half_x - 0.004, half_x + 0.004):
        c_pts = catenary_pts((sx, 0.34, -z_chain), (sx, 0.34, z_chain), sag=0.055, n=12)
        sweep(m, c_pts, [0.0055] * len(c_pts), 6, 'sb_brass')


# ============================================================================ 4K PBR synthesis

def weather_4k(kind, paints, cover, pid, P_arr, N_arr, ao, edge):
    """Strip-processed native 4K PBR synthesis with realistic SF urban wear & bespoke signage."""
    H, W = pid.shape
    seed = zlib.crc32(f'sf-street-props-4k-{kind}-v1'.encode())
    dust = lin_hex('#6a6258')
    rust_col = lin_hex('#713a1c')
    cream = lin_hex('#e2ddd0')
    chalk_w = lin_hex('#d6d3c9')
    usps_red = lin_hex('#9f2023')
    usps_w = lin_hex('#e5e3dc')
    muni_red = lin_hex('#b52520')
    muni_navy = lin_hex('#182a42')
    muni_gold = lin_hex('#d69c36')
    luma_w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

    col = np.zeros((H, W, 3), dtype=np.float32)
    rough = np.full((H, W), 0.70, dtype=np.float32)
    metal = np.zeros((H, W), dtype=np.float32)
    height = np.zeros((H, W), dtype=np.float32)
    ao_out = ao.copy()

    bright_ids = {paints.index(b) for b in ('lp_globe', 'sh_ad', 'nb_window') if b in paints}
    paint_lin = {name: lin_hex(PAINTS[name]['c']) for name in paints}
    wear_lin = {name: lin_hex(PAINTS[name].get('wear_col', '#909496')) for name in paints}

    for y0 in range(0, H, STRIP_H):
        y1 = min(H, y0 + STRIP_H)
        sh = y1 - y0
        Pf = P_arr[y0:y1].reshape(-1, 3)
        Nf = N_arr[y0:y1].reshape(-1, 3)
        aof = ao[y0:y1].ravel()
        edgef = edge[y0:y1].ravel()
        pidf = pid[y0:y1].ravel()
        n_pix = len(pidf)

        y = Pf[:, 1]
        up = np.clip(Nf[:, 1], np.float32(0.0), np.float32(1.0))
        n1 = fbm(Pf * np.float32(3.4), seed + 1, 3)
        n2 = fbm(Pf * np.float32(12.0), seed + 2, 3)
        n3 = fbm(Pf * np.array([28.0, 1.8, 28.0], dtype=np.float32), seed + 3, 2)
        n4 = fbm(Pf * np.float32(26.0), seed + 4, 2)
        grain_4k = vnoise(Pf * np.float32(62.0), seed + 7)

        sc = np.zeros((n_pix, 3), dtype=np.float32)
        sr = np.full(n_pix, 0.70, dtype=np.float32)
        sm = np.zeros(n_pix, dtype=np.float32)
        sh_arr = np.zeros(n_pix, dtype=np.float32)

        for i, name in enumerate(paints):
            s = pidf == i
            cnt = int(s.sum())
            if cnt == 0:
                continue
            p = PAINTS[name]
            c = np.broadcast_to(paint_lin[name], (cnt, 3)).copy()
            r = np.full(cnt, p['r'], dtype=np.float32)
            mt = np.full(cnt, p['m'], dtype=np.float32)
            bp = np.float32(p.get('bump', 0.010))
            ht = (n2[s] - np.float32(0.5)) * bp + (grain_4k[s] - np.float32(0.5)) * (bp * np.float32(0.70))

            mot = np.float32(p.get('mottle', 0.1))
            c *= (np.float32(1.0) + mot * (n1[s] - np.float32(0.5)) * np.float32(2.0))[:, None]
            c *= (np.float32(1.0) + mot * np.float32(0.55) * (n2[s] - np.float32(0.5)) * np.float32(2.0))[:, None]

            Ps = Pf[s]
            Ns = Nf[s]

            if p.get('cast_grain'):
                cg = grain_4k[s] - np.float32(0.5)
                c *= (np.float32(1.0) + cg * np.float32(0.08))[:, None]
                r += cg * np.float32(0.06)
                ht += cg * np.float32(0.008)

            if p.get('brushed'):
                br = vnoise(Ps * np.array([6.0, 95.0, 6.0], dtype=np.float32), seed + 13) - np.float32(0.5)
                c *= (np.float32(1.0) + br * np.float32(0.09))[:, None]
                r += br * np.float32(0.08)
                ht += br * np.float32(0.004)

            if p.get('corrug'):
                rib = np.sin(Ps[:, 0] * np.float32(2.0 * math.pi / 0.095))
                c *= (np.float32(1.0) + rib * np.float32(0.05))[:, None]
                ht += rib * np.float32(0.010)

            if p.get('perf'):
                gx = np.abs(np.mod(Ps[:, 0], 0.016) - 0.008)
                gz = np.abs(np.mod(Ps[:, 2] + Ps[:, 1], 0.016) - 0.008)
                hole = ss(0.0048, 0.0032, np.sqrt(gx * gx + gz * gz))
                c *= (np.float32(1.0) - np.float32(0.62) * hole)[:, None]
                r += hole * np.float32(0.28)
                ht -= hole * np.float32(0.012)

            if p.get('wood_grain'):
                ring = np.sin((Ps[:, 0] * np.float32(7.0) + Ps[:, 1] * np.float32(38.0)
                               + Ps[:, 2] * np.float32(38.0)) + n2[s] * np.float32(6.5))
                fiber = vnoise(Ps * np.array([12.0, 85.0, 85.0], dtype=np.float32), seed + 19)
                c *= (np.float32(0.90) + np.float32(0.14) * (ring * np.float32(0.5) + np.float32(0.5))
                      + np.float32(0.08) * (fiber - np.float32(0.5)))[:, None]
                r += (np.float32(0.5) - fiber) * np.float32(0.10)
                ht += (ring * np.float32(0.005) + (fiber - np.float32(0.5)) * np.float32(0.009))

            if p.get('zinc'):
                sp = vnoise(Ps * np.float32(36.0), seed + 23)
                c *= (np.float32(0.91) + np.float32(0.18) * sp)[:, None]
                r += (np.float32(0.5) - sp) * np.float32(0.10)
                if p.get('rack_scuff'):
                    # U-lock abrasion along upper bike rack hoops (y > 0.55 m)
                    scuff = ss(0.52, 0.85, y[s]) * ss(0.45, 0.78, n4[s])
                    c = c * (1.0 - scuff * 0.35)[:, None] + wear_lin[name] * (scuff * 0.35)[:, None]
                    r = np.maximum(0.16, r - scuff * 0.14)

            if p.get('solar') or p.get('solar_meter'):
                # Crisp monocrystalline photovoltaic cell grid & silver busbars
                cell_x = np.abs(np.mod(Ps[:, 0] + 0.5, 0.036) - 0.018)
                cell_z = np.abs(np.mod(Ps[:, 2] + 0.5, 0.036) - 0.018)
                grid = np.maximum(ss(0.0018, 0.0007, cell_x), ss(0.0018, 0.0007, cell_z))
                bus = ss(0.0010, 0.0003, np.abs(np.mod(Ps[:, 0] + 0.5, 0.012) - 0.006))
                c = c * (1.0 - grid * 0.55)[:, None] + lin_hex('#060b14') * (grid * 0.55)[:, None]
                c = c * (1.0 - bus * 0.45)[:, None] + lin_hex('#9ba8b8') * (bus * 0.45)[:, None]
                if p.get('solar_meter'):
                    # Front LCD time readout screen (facing -Z, y in 1.11..1.19)
                    front_m = (Ns[:, 2] < -0.5) & (Ps[:, 1] > 1.10) & (Ps[:, 1] < 1.20)
                    if front_m.any():
                        u_m = 1.0 - (Ps[front_m, 0] + 0.058) / 0.116
                        v_m = (Ps[front_m, 1] - 1.110) / 0.090
                        lcd = (u_m > 0.12) & (u_m < 0.88) & (v_m > 0.28) & (v_m < 0.84)
                        c_f = c[front_m]
                        c_f[lcd] = lin_hex('#6f8572')
                        txt = stamp_text(u_m, v_m, 'PAID', 0.22, 0.42, 0.78, 0.72)
                        c_f[txt] = lin_hex('#141c16')
                        c[front_m] = c_f

            if p.get('shelter_ad'):
                # High-res 4K SF Muni transit shelter illuminated poster artwork (oriented left-to-right on both faces)
                u_raw = (Ps[:, 2] + 0.46) / 0.92
                u_a = np.where(Ns[:, 0] > 0.0, 1.0 - u_raw, u_raw)
                v_a = (Ps[:, 1] - 0.28) / 1.84
                c[:] = cream
                # Top Muni transit header band
                top_b = v_a > 0.82
                c[top_b] = muni_navy
                # Golden Gate / Bay stylised poster art mid-panel
                sky_b = (v_a >= 0.34) & (v_a <= 0.82)
                c[sky_b] = lin_hex('#d8c8ad')
                sun_d = np.sqrt(((u_a - 0.50) * 1.1) ** 2 + ((v_a - 0.62) * 2.1) ** 2)
                c[sky_b & (sun_d < 0.22)] = muni_gold
                # Golden Gate suspension towers & main cable graphic
                t1 = sky_b & (np.abs(u_a - 0.30) < 0.032) & (v_a < 0.74)
                t2 = sky_b & (np.abs(u_a - 0.70) < 0.032) & (v_a < 0.74)
                deck = sky_b & (np.abs(v_a - 0.46) < 0.022)
                c[t1 | t2 | deck] = muni_red
                water = (v_a >= 0.22) & (v_a < 0.34)
                c[water] = lin_hex('#284c68')
                # Crisp typography
                t_head = stamp_text(u_a, v_a, 'SF MUNI', 0.14, 0.86, 0.86, 0.96)
                t_sub = stamp_text(u_a, v_a, 'SAN FRANCISCO', 0.10, 0.10, 0.90, 0.18)
                c[t_head] = cream
                c[t_sub] = muni_navy

            if p.get('mb_art'):
                # Iconic USPS white/red/blue stripe band & white collection schedule card
                band = (Ps[:, 1] > 0.76) & (Ps[:, 1] < 0.86)
                c[band] = usps_w
                r_str = (Ps[:, 1] > 0.76) & (Ps[:, 1] < 0.785)
                c[r_str] = usps_red
                front_f = (Ns[:, 2] < -0.6) & (np.abs(Ps[:, 0]) < 0.14) & (Ps[:, 1] > 0.56) & (Ps[:, 1] < 0.72)
                c[front_f] = usps_w
                if front_f.any():
                    u_c = 1.0 - (Ps[front_f, 0] + 0.14) / 0.28
                    v_c = (Ps[front_f, 1] - 0.56) / 0.16
                    t_us = stamp_text(u_c, v_c, 'US MAIL', 0.12, 0.56, 0.88, 0.86)
                    t_hr = stamp_text(u_c, v_c, 'DAILY PICKUP', 0.08, 0.18, 0.92, 0.44)
                    cf = c[front_f]
                    cf[t_us] = lin_hex('#163462')
                    cf[t_hr] = lin_hex('#202428')
                    c[front_f] = cf

            if p.get('nb_art'):
                # Top header band on newsbox
                hdr = (Ns[:, 2] < -0.5) & (Ps[:, 1] > 0.92) & (Ps[:, 1] < 1.00) & (np.abs(Ps[:, 0]) < 0.24)
                c[hdr] = cream

            if p.get('news_page'):
                # Crisp SF folded front-page newspaper visible behind clear acrylic window (un-mirrored on -Z front)
                u_n = 1.0 - (Ps[:, 0] + 0.222) / 0.444
                v_n = (Ps[:, 1] - 0.36) / 0.53
                margin = (u_n > 0.08) & (u_n < 0.92) & (v_n > 0.06) & (v_n < 0.94)
                c[~margin] = lin_hex('#1a2024')
                c[margin] = lin_hex('#ded8c9')
                t_mast = stamp_text(u_n, v_n, 'SF CHRONICLE', 0.10, 0.76, 0.90, 0.90)
                t_head = stamp_text(u_n, v_n, 'BAY AREA NEWS', 0.12, 0.58, 0.88, 0.70)
                photo = (u_n > 0.14) & (u_n < 0.56) & (v_n > 0.18) & (v_n < 0.52)
                cols = (u_n > 0.60) & (u_n < 0.88) & (v_n > 0.16) & (v_n < 0.52) & (np.mod(v_n * 42.0, 1.0) > 0.45)
                c[photo] = lin_hex('#4d6172')
                c[t_mast | t_head | cols] = lin_hex('#1c1d1f')

            if p.get('pay_face'):
                # SFMTA Pay-by-Plate front LCD screen + blue header + keypad (un-mirrored on -Z front)
                u_p = 1.0 - (Ps[:, 0] + 0.132) / 0.264
                v_p = (Ps[:, 1] - 0.72) / 0.52
                hdr_p = (v_p > 0.84) & (u_p > 0.06) & (u_p < 0.94)
                c[hdr_p] = lin_hex('#1a4a7c')
                t_pay = stamp_text(u_p, v_p, 'PAY HERE', 0.14, 0.87, 0.86, 0.96)
                c[t_pay] = cream
                scr = (u_p > 0.16) & (u_p < 0.84) & (v_p > 0.54) & (v_p < 0.78)
                c[scr] = lin_hex('#22332a')
                mt[hdr_p | scr] = np.float32(0.06)
                r[scr] = np.float32(0.14)
                # Keypad grid
                kp = (u_p > 0.18) & (u_p < 0.62) & (v_p > 0.18) & (v_p < 0.48)
                kx = np.abs(np.mod((u_p - 0.18) * 10.0, 1.0) - 0.5) < 0.34
                ky = np.abs(np.mod((v_p - 0.18) * 14.0, 1.0) - 0.5) < 0.34
                c[kp & kx & ky] = lin_hex('#363b40')
                ht[kp & kx & ky] += np.float32(0.008)

            if p.get('chalk_board'):
                # Hand-lettered SF sidewalk cafe chalkboard menu (un-mirrored on BOTH front -Z and rear +Z faces!)
                u_raw = (Ps[:, 0] + 0.194) / 0.388
                u_b = np.where(Ns[:, 2] < 0.0, 1.0 - u_raw, u_raw)
                v_b = (Ps[:, 1] - 0.18) / 0.76
                # Subtle chalk erase smudges
                smudge = n1[s] * np.float32(0.14)
                c = c * (1.0 - smudge)[:, None] + chalk_w * (smudge * 0.22)[:, None]
                # Decorative chalk border
                brd = ((np.abs(u_b - 0.08) < 0.014) | (np.abs(u_b - 0.92) < 0.014)
                       | (np.abs(v_b - 0.08) < 0.010) | (np.abs(v_b - 0.92) < 0.010)) & (u_b > 0.07) & (u_b < 0.93) & (v_b > 0.07) & (v_b < 0.93)
                t1 = stamp_text(u_b, v_b, 'SF COFFEE', 0.14, 0.74, 0.86, 0.86)
                t2 = stamp_text(u_b, v_b, 'ESPRESSO', 0.16, 0.54, 0.84, 0.65)
                t3 = stamp_text(u_b, v_b, 'PASTRIES', 0.16, 0.36, 0.84, 0.47)
                t4 = stamp_text(u_b, v_b, 'OPEN NOW', 0.16, 0.16, 0.84, 0.26)
                chalk_mask = brd | t1 | t2 | t3 | t4
                c[chalk_mask] = c[chalk_mask] * 0.15 + chalk_w * 0.85
                r[chalk_mask] = np.float32(0.92)

            # Universal urban weathering: ground splash grime, rain streaks, edge chip wear, crevice rust
            gr = np.float32(p.get('grime', 0.0))
            if gr > 0.0:
                sp_h = ss(0.38, 0.0, y[s]) * (np.float32(0.50) + np.float32(0.50) * n2[s])
                g_m = np.clip(sp_h * gr, 0.0, 0.72)
                c = c * (1.0 - g_m)[:, None] + dust * g_m[:, None]
                r = r + (np.float32(0.92) - r) * g_m * np.float32(0.65)
                mt *= (1.0 - g_m * np.float32(0.70))

            st = np.float32(p.get('streak', 0.0))
            if st > 0.0:
                s_m = (np.float32(1.0) - up[s]) * ss(0.42, 0.86, n3[s]) * st * np.float32(0.42)
                c *= (np.float32(1.0) - s_m)[:, None]
                r += s_m * np.float32(0.18)

            wr = np.float32(p.get('wear', 0.0))
            if wr > 0.0:
                w_m = np.clip(edgef[s] * wr * (np.float32(0.55) + np.float32(0.65) * n4[s]), 0.0, 0.82)
                c = c * (1.0 - w_m)[:, None] + wear_lin[name] * w_m[:, None]
                wm = np.float32(p.get('wear_metal', p['m']))
                mt = mt + (wm - mt) * w_m
                r = r + (np.float32(0.28) - r) * w_m * np.float32(0.45)

            rs = np.float32(p.get('rust', 0.0))
            if rs > 0.0:
                r_m = np.clip((np.float32(1.0) - aof[s]) * ss(0.40, 0.82, n2[s]) * rs * np.float32(1.4), 0.0, 0.70)
                c = c * (1.0 - r_m)[:, None] + rust_col * r_m[:, None]
                r = r + (np.float32(0.88) - r) * r_m
                mt *= (1.0 - r_m * np.float32(0.85))
                ht += r_m * np.float32(0.010)

            ao_w = np.float32(0.20) if i in bright_ids else np.float32(0.46)
            c *= ((np.float32(1.0) - ao_w) + ao_w * aof[s])[:, None]

            sc[s] = c
            sr[s] = r
            sm[s] = mt
            sh_arr[s] = ht

        col[y0:y1] = sc.reshape(sh, W, 3)
        rough[y0:y1] = sr.reshape(sh, W)
        metal[y0:y1] = sm.reshape(sh, W)
        height[y0:y1] = sh_arr.reshape(sh, W)

    np.clip(col, 0.008, 0.88, out=col)
    np.clip(rough, 0.06, 0.98, out=rough)
    np.clip(metal, 0.0, 0.95, out=metal)
    np.clip(ao_out, 0.04, 1.0, out=ao_out)

    if cover.any():
        col[~cover] = col[cover].mean(axis=0)
        rough[~cover] = rough[cover].mean()
        metal[~cover] = metal[cover].mean()
        ao_out[~cover] = np.float32(1.0)
        height[~cover] = np.float32(0.0)

    dv, du = np.gradient(height)
    del height
    strength = np.float32(5.4)
    nrm = np.empty((H, W, 3), dtype=np.float32)
    nrm[:, :, 0] = -du * strength
    nrm[:, :, 1] = -dv * strength
    nrm[:, :, 2] = np.float32(1.0)
    del du, dv
    inv_len = np.float32(1.0) / np.sqrt(nrm[:, :, 0] ** 2 + nrm[:, :, 1] ** 2 + np.float32(1.0))
    nrm[:, :, 0] = nrm[:, :, 0] * inv_len * np.float32(0.5) + np.float32(0.5)
    nrm[:, :, 1] = nrm[:, :, 1] * inv_len * np.float32(0.5) + np.float32(0.5)
    nrm[:, :, 2] = inv_len * np.float32(0.5) + np.float32(0.5)
    del inv_len
    return col, rough, metal, nrm, ao_out


def apply_materials_4k(obj, kind, paints, maps):
    me = obj.data
    vals = np.empty(len(me.polygons), dtype=np.float32)
    me.attributes['paint'].data.foreach_get('value', vals)
    face_paints = [paints[int(round(v))] for v in vals]

    specs = SEMANTIC_MATS[kind]
    paint_to_slot = {}
    for idx_s, sp in enumerate(specs):
        for pn in sp['paints']:
            paint_to_slot[pn] = idx_s
    for fp in set(face_paints):
        assert fp in paint_to_slot, f'{kind}: paint {fp!r} missing from SEMANTIC_MATS'

    img_alb = bpy.data.images.load(maps['albedo'])
    img_orm = bpy.data.images.load(maps['orm'])
    img_orm.colorspace_settings.name = 'Non-Color'
    img_nrm = bpy.data.images.load(maps['normal'])
    img_nrm.colorspace_settings.name = 'Non-Color'

    me.materials.clear()
    for sp in specs:
        mat = bpy.data.materials.new(sp['name'])
        mat['shaderTag'] = sp['shaderTag']
        mat['surfaceClass'] = sp['surfaceClass']
        mat['surfaceTagId'] = int(sp['surfaceTagId'])

        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')

        uvn = nt.nodes.new('ShaderNodeUVMap')
        uvn.uv_map = 'atlas'
        ta = nt.nodes.new('ShaderNodeTexImage')
        ta.image = img_alb
        to = nt.nodes.new('ShaderNodeTexImage')
        to.image = img_orm
        tn = nt.nodes.new('ShaderNodeTexImage')
        tn.image = img_nrm
        for t in (ta, to, tn):
            nt.links.new(uvn.outputs['UV'], t.inputs['Vector'])

        nt.links.new(ta.outputs['Color'], bsdf.inputs['Base Color'])
        sep = nt.nodes.new('ShaderNodeSeparateColor')
        nt.links.new(to.outputs['Color'], sep.inputs['Color'])
        nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
        nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])

        nm = nt.nodes.new('ShaderNodeNormalMap')
        nm.uv_map = 'atlas'
        nt.links.new(tn.outputs['Color'], nm.inputs['Color'])
        nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])

        if sp.get('emissive'):
            bsdf.inputs['Emission Color'].default_value = (*sp['emissive'], 1.0)
            bsdf.inputs['Emission Strength'].default_value = 1.0

        me.materials.append(mat)

    idx = [paint_to_slot[p] for p in face_paints]
    me.polygons.foreach_set('material_index', idx)
    if 'paint' in me.attributes:
        me.attributes.remove(me.attributes['paint'])
    return [sp['name'] for sp in specs]


KINDS = {
    'transitShelter': dict(build=build_transit_shelter, budget=9500, ground_z=0.0, ao_dist=0.55, bevel_r=0.008),
    'bench':          dict(build=build_bench,           budget=5500, ground_z=0.0, ao_dist=0.35, bevel_r=0.006),
    'lampHistoric':   dict(build=build_lamp_historic,   budget=8500, ground_z=0.0, ao_dist=0.45, bevel_r=0.009),
    'parkingMeter':   dict(build=build_parking_meter,   budget=4500, ground_z=0.0, ao_dist=0.28, bevel_r=0.005),
    'payStation':     dict(build=build_pay_station,     budget=4800, ground_z=0.0, ao_dist=0.35, bevel_r=0.006),
    'mailbox':        dict(build=build_mailbox,         budget=4800, ground_z=0.0, ao_dist=0.35, bevel_r=0.007),
    'newsBox':        dict(build=build_news_box,        budget=4500, ground_z=0.0, ao_dist=0.35, bevel_r=0.007),
    'bikeRack':       dict(build=build_bike_rack,       budget=4500, ground_z=0.0, ao_dist=0.35, bevel_r=0.006),
    'cafeSet':        dict(build=build_cafe_set,        budget=8500, ground_z=0.0, ao_dist=0.38, bevel_r=0.006),
    'sandwichBoard':  dict(build=build_sandwich_board,  budget=3800, ground_z=0.0, ao_dist=0.32, bevel_r=0.005),
}


def build_kind(kind):
    spec = KINDS[kind]
    vb.reset()
    m = Mesh()
    extra = spec['build'](m) or {}
    obj, paints = vb.to_object(m, kind)
    vb.unwrap_smart(obj)

    cover, pid, P_arr, Nn, ao, edge = vb.bake_channels(
        obj, ATLAS_PX, AO_BAKE_PX, ground_z=spec['ground_z'], ao_dist=spec['ao_dist'], bevel_r=spec['bevel_r']
    )
    col, rough, metal, nrm, ao_b = weather_4k(kind, paints, cover, pid, P_arr, Nn, ao, edge)
    del cover, pid, P_arr, Nn, ao, edge
    gc.collect()

    orm = np.stack([ao_b, rough, metal], axis=-1)
    del ao_b, rough, metal
    gc.collect()

    out_glb = os.path.join(OUT_DIR, f'{kind}-4k-v1.glb')
    with tempfile.TemporaryDirectory(prefix=f'sf4k_{kind}_') as td:
        maps = {
            'albedo': os.path.join(td, 'albedo.jpg'),
            'orm': os.path.join(td, 'orm.jpg'),
            'normal': os.path.join(td, 'normal.jpg'),
        }
        vb.save_jpeg(col, maps['albedo'], encode=True, quality=JPEG_QUALITY_ALB)
        del col
        vb.save_jpeg(orm, maps['orm'], encode=False, quality=JPEG_QUALITY_ORM)
        del orm
        vb.save_jpeg(nrm, maps['normal'], encode=False, quality=JPEG_QUALITY_NRM)
        del nrm
        gc.collect()
        apply_materials_4k(obj, kind, paints, maps)
        vb.export_glb(obj, out_glb)

    info = vb.read_glb_info(out_glb)
    data = open(out_glb, 'rb').read()
    expected_mats = [sp['name'] for sp in SEMANTIC_MATS[kind]]
    assert info['materials'] == expected_mats, f'{kind}: materials {info["materials"]} != {expected_mats}'
    for sp in SEMANTIC_MATS[kind]:
        ex = info['materialExtras'].get(sp['name'], {})
        assert ex.get('shaderTag') == sp['shaderTag'], f'{kind}/{sp["name"]}: bad shaderTag {ex}'
    assert info['triangles'] <= spec['budget'], f'{kind}: {info["triangles"]} > budget {spec["budget"]}'
    assert len(info['images']) == 3, f'{kind}: expected 3 embedded 4K JPEGs, got {len(info["images"])}'

    script_sha = hashlib.sha256(open(SCRIPT, 'rb').read()).hexdigest()
    row = {
        'path': f'public/assets/street-props/{kind}-4k-v1.glb',
        'url': f'/assets/street-props/{kind}-4k-v1.glb',
        'sha256': hashlib.sha256(data).hexdigest(),
        'bytes': len(data),
        'script': 'scripts/assets/build-sf-street-props-4k-v1.py',
        'scriptSha256': script_sha,
        'blenderVersion': bpy.app.version_string,
        'triangles': info['triangles'],
        'triangleBudget': spec['budget'],
        'dimensionsM': [round(d, 4) for d in info['dims']],
        'boundsM': {
            'min': [round(x, 4) for x in info['min']],
            'max': [round(x, 4) for x in info['max']],
        },
        'scale': 1.0,
        'materials': info['materials'],
        'materialTags': {
            sp['name']: {
                'shaderTag': sp['shaderTag'],
                'surfaceClass': sp['surfaceClass'],
                'surfaceTagId': sp['surfaceTagId'],
            } for sp in SEMANTIC_MATS[kind]
        },
        'textures': {
            'resolution': f'{ATLAS_PX}x{ATLAS_PX}',
            'format': 'JPEG (SOF0 baseline)',
            'channels': ['baseColor (sRGB)', 'normal (OpenGL +Y tangent)', 'ORM (R=AO, G=roughness, B=metalness)'],
            'embedded': info['images'],
        },
        **extra,
    }
    print(
        f'[sf-street-props-4k-v1] {kind}: {info["triangles"]}/{spec["budget"]} tris, '
        f'{len(data) / 1048576:.2f} MiB, dims {[round(d, 3) for d in info["dims"]]}, '
        f'min={[round(x, 3) for x in info["min"]]} max={[round(x, 3) for x in info["max"]]}'
    )
    return row


def render_previews(render_dir, kinds):
    os.makedirs(render_dir, exist_ok=True)
    cam_presets = {
        'transitShelter': ((3.6, 4.4, 1.8), (0.0, 0.0, 1.25), 40.0),
        'bench':          ((1.25, 1.65, 0.92), (0.0, 0.0, 0.42), 50.0),
        'lampHistoric':   ((4.5, 6.5, 4.4), (0.0, 0.0, 4.1), 36.0),
        'parkingMeter':   ((0.60, 0.95, 1.08), (0.0, 0.0, 0.78), 55.0),
        'payStation':     ((0.88, 1.35, 1.15), (0.0, 0.0, 0.80), 50.0),
        'mailbox':        ((0.88, 1.30, 0.98), (0.0, 0.0, 0.64), 50.0),
        'newsBox':        ((0.88, 1.30, 0.95), (0.0, 0.0, 0.62), 50.0),
        'bikeRack':       ((2.0, 2.5, 1.15), (0.0, 0.0, 0.45), 45.0),
        'cafeSet':        ((1.8, 2.2, 1.15), (0.0, 0.0, 0.45), 45.0),
        'sandwichBoard':  ((0.85, 1.25, 0.80), (0.0, 0.0, 0.50), 50.0),
    }
    for kind in kinds:
        glb = os.path.join(OUT_DIR, f'{kind}-4k-v1.glb')
        if not os.path.exists(glb):
            continue
        sc = vb.setup_studio_scene()
        vb.import_daylight_glb(glb)
        loc, tgt, lens = cam_presets[kind]
        out_png = os.path.join(render_dir, f'{kind}_4k_preview.png')
        vb.shoot_cam(sc, out_png, loc, tgt, lens=lens, res=(800, 800))


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    render_dir = None
    if '--renders' in argv:
        i = argv.index('--renders')
        render_dir = argv[i + 1]
        del argv[i:i + 2]
    no_build = '--no-build' in argv
    argv = [a for a in argv if not a.startswith('--')]
    only = argv or list(KINDS)

    rows = {}
    if os.path.exists(OUT_PROV):
        try:
            rows = json.load(open(OUT_PROV)).get('assets', {})
        except Exception:
            rows = {}

    if not no_build:
        for kind in only:
            rows[kind] = build_kind(kind)
        script_sha = hashlib.sha256(open(SCRIPT, 'rb').read()).hexdigest()
        for r in rows.values():
            r['scriptSha256'] = script_sha
        prov = {
            'version': 'sf-street-props-4k-v1',
            'note': (
                'San Francisco 4K PBR upgrades for the 10 highest-visibility recurring sidewalk street '
                'furniture assets, modelled from parameters by scripts/assets/build-sf-street-props-4k-v1.py '
                'in Blender: smooth beveled geometry, verified UV0 in [0,1], explicit semantic shader tags, '
                'and one shared 4K (4096x4096) baseline JPEG PBR triple (sRGB albedo, OpenGL +Y tangent normal, '
                'linear ORM R=AO G=rough B=metal) per GLB.'
            ),
            'assets': {k: rows[k] for k in sorted(rows)},
            'dimensionSources': SOURCES,
        }
        with open(OUT_PROV, 'w') as fh:
            json.dump(prov, fh, indent=2)
            fh.write('\n')
        print(f'[sf-street-props-4k-v1] wrote {OUT_PROV} ({len(rows)} assets)')

    if render_dir:
        render_previews(render_dir, only)


if __name__ == '__main__':
    main()

"""Build the San Francisco street-vlog hero street-prop GLBs (v1, 4K PBR + semantic shader tags).

Usage (headless, Blender 4.5 / 5.x):
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \\
      --python scripts/assets/build-sf-vlog-props-v1.py -- \\
      [kind ...] [--renders DIR] [--no-build]

Assets built into public/assets/street-props/:
  1. recologyCartCluster-v1.glb - Authentic SF residential Recology 3-bin wheeled cart cluster
                                  (64-gal blue recycling, 32-gal green compost, 32-gal black
                                  landfill ribbed HDPE rollout carts, hinged lids, rear push
                                  handles, spoked rubber wheels, galvanized steel axles & lift
                                  bars, naturally varied curbside angles; <= 6,500 tris).
  2. sfGamewellBox-v1.glb       - Authentic SF SFFD red cast-iron Gamewell fire-alarm call box
                                  (fluted charcoal cast-iron pedestal with -0.05 m skirt, white
                                  enameled ID band, beveled corner pilasters, red gabled
                                  cottage-roof box, recessed pull door with turned brass lever,
                                  ribbed translucent amber-red glass beacon dome; <= 4,500 tris).
  3. sfKioskJCDecaux-v1.glb     - Authentic SF dark hunter-green domed cylindrical JCDecaux
                                  Morris-column street kiosk (fluted cast-iron plinth with
                                  -0.08 m hill skirt, 3 recessed curved glazed backlit poster
                                  bays with original SF civic art, scalloped cornice eaves,
                                  stepped ribbed dome & turned finial; <= 7,500 tris).
  4. sfCafeParklet-v1.glb       - Authentic SF Shared Spaces curbside cafe parklet (5.40 x 2.00 m
                                  weathered redwood timber deck with recessed -0.24 m dark curb
                                  skirt for sloped SF streets, slatted timber/steel barrier &
                                  drink rail, open sidewalk entry, 2 galvanized corrugated end
                                  planters with dark soil & coastal greenery, 3 bistro tables,
                                  6 slatted chairs, 4 corner string-light posts & festoon bulbs;
                                  <= 12,500 tris).
  5. sfAwssHydrant-v1.glb       - Authentic SF 1909-pattern high-pressure white AWSS cast-iron
                                  fire hydrant (bolted flange base with -0.05 m skirt, 12-flute
                                  white enamel barrel, cobalt-blue ribbed bonnet & nozzle caps,
                                  4.5" front steamer + twin 3" chained pentagon side nozzles,
                                  brass pentagon operating nut, downward bolt rust & paint
                                  chipping; <= 5,500 tris).
  6. sfBigbellyBin-v1.glb       - Authentic SF Bigbelly HC5 solar compactor trash/recycling duo
                                  (unified dark steel toe-kick plinth with -0.06 m skirt,
                                  hunter-green/charcoal dual cabinets, brushed stainless pull
                                  hopper handle & foot pedal on left trash unit, blue-accented
                                  recycling drop slot & bottle hole on right unit, angled 4x6
                                  monocrystalline photovoltaic solar roof panel; <= 4,500 tris).

Provenance manifest written alongside the GLBs:
  public/assets/street-props/sf-vlog-props-v1.provenance.json

Frame convention (matches embarcadero-props-v1, street-props-v2, and eo-render props_lib.rs):
  glTF Y-up, metres, scale 1.0, origin at ground center y = 0.0,
  +X along street/curb frontage, -Z toward roadway/front, +Z toward sidewalk/building back.
  Each GLB embeds ONE shared 4K (4096x4096) baseline JPEG PBR triple reused across all
  semantic material slots: albedo (sRGB), tangent-space normal (OpenGL +Y), and ORM
  (R=AO, G=roughness, B=metalness). Each glTF material carries `extras.shaderTag`,
  `extras.surfaceClass`, and `extras.surfaceTagId` for downstream GPU shader branching.
"""

import bpy
import gc
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import zlib

import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SCRIPT = os.path.abspath(__file__)
OUT_DIR = os.path.join(ROOT, 'public', 'assets', 'street-props')
OUT_PROV = os.path.join(OUT_DIR, 'sf-vlog-props-v1.provenance.json')

ATLAS_PX = 4096
AO_BAKE_PX = 2048
JPEG_QUALITY_ALB = 86
JPEG_QUALITY_ORM = 84
JPEG_QUALITY_NRM = 88
BAKE_MARGIN_4K = 24
BAKE_MARGIN_2K = 12
STRIP_H = 512
SHARP_ANGLE = math.radians(38.0)
TAU = math.tau

# Calibrated night luminaire emission colors (normalized to unit peak, matching embarcadero-props-v1).
BEACON_EMISSIVE = (1.0, 0.26, 0.06)
KIOSK_EMISSIVE = (0.95, 0.88, 0.76)
BULB_EMISSIVE = (1.0, 0.72, 0.36)

SOURCES = [
    dict(
        id='sf-recology-carts',
        value='San Francisco Recology residential 3-stream curbside rollout carts (64-gal blue recycling ~0.61 x 0.71 x 1.06 m, 32-gal green compost and 32-gal black landfill ~0.51 x 0.61 x 0.96 m, rotational-molded ribbed HDPE, hinged lids, rear handle & 8-10 in rubber wheels)',
        url='https://www.recology.com/recology-san-francisco/your-three-carts/',
        usedFor='recologyCartCluster-v1.glb cart proportions, tapered ribbed bodies, hinged lids, rear wheel/axle geometry and SF blue/green/black color coding',
    ),
    dict(
        id='sf-gamewell-fire-alarm-box',
        value='San Francisco Fire Department historic cast-iron Gamewell auxiliary fire alarm call box on fluted cast-iron street pedestal (~2.06 m overall, cottage-roof red cast-iron housing ~0.33 x 0.24 x 0.54 m, white enameled pedestal ID stripe, recessed brass pull door, ribbed amber-red glass beacon dome)',
        url='https://sf-fire.org/services/fire-alarm-boxes',
        usedFor='sfGamewellBox-v1.glb pedestal height, fluted shaft, gabled cottage box, corner pilasters, brass pull lever, white stripe and top beacon dome',
    ),
    dict(
        id='sf-jcdecaux-street-kiosk',
        value='San Francisco Public Works / JCDecaux cylindrical dark hunter-green street advertising kiosk (~4.15 m overall, ~1.36 m fluted cast-iron base plinth, 3 curved backlit glazed poster bays, scalloped 1.56 m cornice eaves, stepped ribbed dome cupola and finial)',
        url='https://sfpublicworks.org/services/street-furniture',
        usedFor='sfKioskJCDecaux-v1.glb cylindrical proportions, fluted plinth, 3 curved display bays, scalloped Beaux-Arts cornice, dome and finial',
    ),
    dict(
        id='sf-shared-spaces-parklet',
        value='San Francisco Shared Spaces Manual curbside commercial cafe parklet (1 standard parking stall 5.40 m x 2.00 m, flush deck with recessed curb/slope leveling skirt, 0.92-1.06 m slatted guardrail barrier with corner safety reflectors, end planters, bistro dining sets, overhead string-light posts)',
        url='https://www.sf.gov/departments/shared-spaces',
        usedFor='sfCafeParklet-v1.glb 5.40 m x 2.00 m footprint, -0.24 m slope skirt, redwood deck & slats, open sidewalk entry, galvanized end planters, bistro sets and string-light posts',
    ),
    dict(
        id='sf-awss-high-pressure-hydrant',
        value='San Francisco Auxiliary Water Supply System (AWSS) 1909-pattern high-pressure cast-iron fire hydrant (~0.88 m tall, heavy 8-bolt flange base, 12-flute white painted cast-iron barrel, color-coded ribbed bonnet, 4.5 in front steamer + twin 3 in chained pentagon side nozzles, pentagon stem nut)',
        url='https://www.sfpuc.gov/about-us/our-systems/auxiliary-water-supply-system',
        usedFor='sfAwssHydrant-v1.glb height (0.88 m), bolted flange base, fluted barrel, cobalt-blue ribbed bonnet, 3 pentagon nozzles, hanging iron chains and top pentagon stem nut',
    ),
    dict(
        id='sf-bigbelly-hc5-duo',
        value='San Francisco Bigbelly HC5 dual-stream solar compactor trash & recycling station (~1.30 m twin width x 0.70 m depth x 1.28 m height, dark hunter-green/charcoal powder-coated steel cabinets, stainless steel hopper pull handle & foot pedal, blue recycling aperture, angled photovoltaic solar panel roof)',
        url='https://sfpublicworks.org/services/public-trash-cans',
        usedFor='sfBigbellyBin-v1.glb dual cabinet dimensions, toe-kick plinth, stainless hopper handle & pedal, recycling aperture and angled 4x6 solar panel roof',
    ),
]

# ============================================================================ paints
# Linear weathering parameters evaluated per texel in numpy.
# Dielectric albedos calibrated inside 0.03-0.85 linear (no neon primaries, dead chalk, or crushed black).
P = dict
PAINTS = {
    # --- 1. recologyCartCluster ---
    'rec_blue':       P(c='#235a96', r=0.52, m=0.00, mottle=0.10, fade=0.10, streak=0.18, grime=0.28,
                        wear=0.34, wear_col='#5b83ad', wear_metal=0.00, hdpe=1.0, bin_id=0, bump=0.008),
    'rec_blue_lid':   P(c='#2d65a0', r=0.56, m=0.00, mottle=0.12, fade=0.18, streak=0.10, grime=0.12,
                        wear=0.32, wear_col='#6d92b8', wear_metal=0.00, hdpe=1.0, bin_id=0, is_lid=1.0, bump=0.009),
    'rec_green':      P(c='#2b6b3e', r=0.52, m=0.00, mottle=0.10, fade=0.10, streak=0.22, grime=0.30,
                        wear=0.34, wear_col='#5e8f6c', wear_metal=0.00, hdpe=1.0, bin_id=1, bump=0.008),
    'rec_green_lid':  P(c='#367749', r=0.56, m=0.00, mottle=0.12, fade=0.18, streak=0.12, grime=0.14,
                        wear=0.32, wear_col='#6e9d7a', wear_metal=0.00, hdpe=1.0, bin_id=1, is_lid=1.0, bump=0.009),
    'rec_black':      P(c='#292d31', r=0.54, m=0.00, mottle=0.11, fade=0.12, streak=0.16, grime=0.30,
                        wear=0.36, wear_col='#585d63', wear_metal=0.00, hdpe=1.0, bin_id=2, bump=0.008),
    'rec_black_lid':  P(c='#32363b', r=0.58, m=0.00, mottle=0.13, fade=0.18, streak=0.10, grime=0.14,
                        wear=0.34, wear_col='#63686f', wear_metal=0.00, hdpe=1.0, bin_id=2, is_lid=1.0, bump=0.009),
    'rec_wheel':      P(c='#222427', r=0.86, m=0.00, mottle=0.16, grime=0.42, dust=0.26,
                        wear=0.20, wear_col='#494c50', wear_metal=0.00, rubber=1.0, bump=0.015),
    'rec_steel':      P(c='#7e8489', r=0.38, m=0.78, mottle=0.18, grime=0.24, rust=0.18,
                        wear=0.34, wear_col='#aeb4b8', wear_metal=0.88, bump=0.010),

    # --- 2. sfGamewellBox ---
    'gw_red':         P(c='#9c221b', r=0.36, m=0.12, mottle=0.10, fade=0.10, streak=0.24, grime=0.14,
                        wear=0.42, wear_col='#4c4745', wear_metal=0.55, rust=0.12, cast_grain=1.0, gw_box=1.0, bump=0.011),
    'gw_red_dark':    P(c='#7d1a15', r=0.42, m=0.14, mottle=0.12, fade=0.08, streak=0.26, grime=0.18,
                        wear=0.38, wear_col='#44403e', wear_metal=0.52, rust=0.15, cast_grain=1.0, bump=0.013),
    'gw_white_band':  P(c='#d6d3ca', r=0.42, m=0.04, mottle=0.08, fade=0.06, streak=0.22, grime=0.20,
                        wear=0.34, wear_col='#7e7a72', wear_metal=0.30, rust=0.14, cast_grain=1.0, gw_plaque=1.0, bump=0.010),
    'gw_iron':        P(c='#282c30', r=0.48, m=0.42, mottle=0.14, fade=0.08, streak=0.26, grime=0.34,
                        wear=0.38, wear_col='#5f6469', wear_metal=0.68, rust=0.18, cast_grain=1.0, bump=0.013),
    'gw_bolt':        P(c='#3f4244', r=0.56, m=0.58, mottle=0.18, grime=0.30, rust=0.48,
                        wear=0.30, wear_col='#787c80', wear_metal=0.76, bump=0.015),
    'gw_brass':       P(c='#b48c3e', r=0.28, m=0.86, mottle=0.18, streak=0.14, grime=0.10,
                        wear=0.45, wear_col='#d6b564', wear_metal=0.92, bump=0.008),
    'gw_beacon':      P(c='#b2290e', r=0.09, m=0.00, mottle=0.04, dust=0.06, beacon_glass=1.0, bump=0.004),

    # --- 3. sfKioskJCDecaux ---
    'kiosk_green':    P(c='#183026', r=0.38, m=0.22, mottle=0.12, fade=0.10, streak=0.24, grime=0.16,
                        wear=0.38, wear_col='#466156', wear_metal=0.58, rust=0.06, cast_grain=1.0, bump=0.010),
    'kiosk_green_dk': P(c='#12241d', r=0.44, m=0.20, mottle=0.14, fade=0.08, streak=0.28, grime=0.22,
                        wear=0.34, wear_col='#3b5349', wear_metal=0.52, rust=0.09, cast_grain=1.0, bump=0.012),
    'kiosk_iron':     P(c='#1d2522', r=0.50, m=0.38, mottle=0.16, streak=0.26, grime=0.36,
                        wear=0.38, wear_col='#525c58', wear_metal=0.66, rust=0.12, cast_grain=1.0, bump=0.014),
    'kiosk_brass':    P(c='#a68646', r=0.32, m=0.84, mottle=0.18, streak=0.16, grime=0.12,
                        wear=0.38, wear_col='#cdb06d', wear_metal=0.90, bump=0.008),
    'kiosk_poster':   P(c='#dcd5c6', r=0.08, m=0.00, mottle=0.02, streak=0.06, kiosk_bay=1.0, bump=0.002),

    # --- 4. sfCafeParklet ---
    'pk_redwood':     P(c='#7b4c33', r=0.76, m=0.00, mottle=0.18, fade=0.14, streak=0.18, grime=0.20,
                        wood=1.0, redwood_plank=1.0, bump=0.015),
    'pk_redwood_cap': P(c='#89654d', r=0.72, m=0.00, mottle=0.20, fade=0.24, streak=0.14, grime=0.10,
                        wood=1.0, redwood_plank=1.0, bump=0.014),
    'pk_steel':       P(c='#272b2e', r=0.44, m=0.32, mottle=0.12, fade=0.06, streak=0.20, grime=0.26,
                        wear=0.36, wear_col='#5b6166', wear_metal=0.60, rust=0.06, bump=0.008),
    'pk_skirt':       P(c='#222426', r=0.64, m=0.22, mottle=0.16, streak=0.24, grime=0.48,
                        wear=0.28, wear_col='#4d5155', wear_metal=0.45, rust=0.12, bump=0.014),
    'pk_bistro_top':  P(c='#3a4c43', r=0.46, m=0.20, mottle=0.08, fade=0.06, streak=0.08, grime=0.08,
                        wear=0.28, wear_col='#6a7c73', wear_metal=0.48, bump=0.004),
    'pk_bistro_frm':  P(c='#2b3430', r=0.44, m=0.32, mottle=0.10, grime=0.14,
                        wear=0.30, wear_col='#5c6662', wear_metal=0.56, bump=0.005),
    'pk_reflector':   P(c='#d4a628', r=0.24, m=0.08, mottle=0.04, grime=0.10, reflector=1.0, bump=0.004),
    'pk_galv':        P(c='#899095', r=0.36, m=0.78, mottle=0.26, streak=0.28, grime=0.22,
                        wear=0.34, wear_col='#b7bec2', wear_metal=0.88, rust=0.06, galv=1.0, bump=0.012),
    'pk_soil':        P(c='#251c14', r=0.95, m=0.00, mottle=0.30, bump=0.030),
    'pk_shrub_dk':    P(c='#2b4425', r=0.74, m=0.00, mottle=0.24, fade=0.08, foliage=1.0, bump=0.020),
    'pk_shrub_md':    P(c='#3f5e33', r=0.70, m=0.00, mottle=0.24, fade=0.12, foliage=1.0, bump=0.018),
    'pk_shrub_lt':    P(c='#577346', r=0.66, m=0.00, mottle=0.22, fade=0.14, foliage=1.0, bump=0.016),
    'pk_bulb':        P(c='#f5e4be', r=0.14, m=0.00, mottle=0.02, bump=0.001),

    # --- 5. sfAwssHydrant ---
    'hy_white':       P(c='#d6d3ca', r=0.40, m=0.06, mottle=0.11, fade=0.06, streak=0.24, grime=0.30,
                        wear=0.48, wear_col='#55585a', wear_metal=0.58, rust=0.26, cast_grain=1.0, hydrant_body=1.0, bump=0.013),
    'hy_white_base':  P(c='#c4c1b8', r=0.50, m=0.08, mottle=0.15, streak=0.28, grime=0.48,
                        wear=0.46, wear_col='#4f5254', wear_metal=0.58, rust=0.36, cast_grain=1.0, hydrant_body=1.0, bump=0.015),
    'hy_bonnet':      P(c='#215783', r=0.36, m=0.14, mottle=0.11, fade=0.10, streak=0.22, grime=0.10,
                        wear=0.42, wear_col='#5a7a95', wear_metal=0.56, rust=0.16, cast_grain=1.0, bump=0.011),
    'hy_chain':       P(c='#414548', r=0.54, m=0.64, mottle=0.18, grime=0.24, rust=0.38,
                        wear=0.36, wear_col='#7c8084', wear_metal=0.80, cast_grain=1.0, bump=0.014),
    'hy_brass':       P(c='#a68646', r=0.32, m=0.84, mottle=0.18, grime=0.14,
                        wear=0.42, wear_col='#cfb26e', wear_metal=0.92, bump=0.009),

    # --- 6. sfBigbellyBin ---
    'bb_green':       P(c='#1d332a', r=0.42, m=0.18, mottle=0.10, fade=0.08, streak=0.22, grime=0.28,
                        wear=0.36, wear_col='#4d6058', wear_metal=0.54, rust=0.05, bb_panel=1.0, bump=0.008),
    'bb_charcoal':    P(c='#272c30', r=0.44, m=0.20, mottle=0.10, fade=0.08, streak=0.20, grime=0.24,
                        wear=0.34, wear_col='#595f64', wear_metal=0.54, rust=0.04, bb_panel=1.0, bump=0.007),
    'bb_blue_trim':   P(c='#21598f', r=0.40, m=0.14, mottle=0.08, fade=0.08, streak=0.16, grime=0.12,
                        wear=0.30, wear_col='#5782ab', wear_metal=0.45, bb_panel=1.0, bump=0.006),
    'bb_stainless':   P(c='#aeb4b9', r=0.26, m=0.90, mottle=0.10, streak=0.12, grime=0.12,
                        wear=0.32, wear_col='#cfd4d8', wear_metal=0.94, brushed=1.0, bump=0.005),
    'bb_solar':       P(c='#101b2f', r=0.15, m=0.04, mottle=0.03, dust=0.07, solar=1.0, bump=0.003),
    'bb_base':        P(c='#1e2124', r=0.62, m=0.30, mottle=0.16, streak=0.22, grime=0.50,
                        wear=0.34, wear_col='#52565a', wear_metal=0.56, rust=0.14, bump=0.013),
}

# Semantic glTF material definitions & shader surface-tag metadata (matching props_lib.rs surface_tag_for_material).
SEMANTIC_MATS = {
    'recologyCartCluster': [
        dict(name='recology_hdpe_bins:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('rec_blue', 'rec_blue_lid', 'rec_green', 'rec_green_lid', 'rec_black', 'rec_black_lid')),
        dict(name='recology_wheels_rubber:rubber', shaderTag='rubber', surfaceClass='generic',
             surfaceTagId=0, paints=('rec_wheel',)),
        dict(name='recology_steel_hardware:steel', shaderTag='steel', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('rec_steel',)),
    ],
    'sfGamewellBox': [
        dict(name='gamewell_red_enamel:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('gw_red', 'gw_red_dark', 'gw_white_band')),
        dict(name='gamewell_pedestal_iron:cast-iron', shaderTag='cast-iron', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('gw_iron', 'gw_bolt')),
        dict(name='gamewell_brass_handle:brass', shaderTag='brass', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('gw_brass',)),
        dict(name='gamewell_beacon_glass:emissive-glass', shaderTag='emissive-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, paints=('gw_beacon',), emissive=BEACON_EMISSIVE),
    ],
    'sfKioskJCDecaux': [
        dict(name='kiosk_hunter_green:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('kiosk_green', 'kiosk_green_dk')),
        dict(name='kiosk_base_iron:cast-iron', shaderTag='cast-iron', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('kiosk_iron',)),
        dict(name='kiosk_brass_trim:brass', shaderTag='brass', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('kiosk_brass',)),
        dict(name='kiosk_poster_glass:emissive-glass', shaderTag='emissive-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, paints=('kiosk_poster',), emissive=KIOSK_EMISSIVE),
    ],
    'sfCafeParklet': [
        dict(name='parklet_redwood:wood', shaderTag='wood', surfaceClass='wood',
             surfaceTagId=6, paints=('pk_redwood', 'pk_redwood_cap')),
        dict(name='parklet_steel_frame:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('pk_steel', 'pk_skirt', 'pk_bistro_top', 'pk_bistro_frm', 'pk_reflector')),
        dict(name='parklet_galvanized_planter:metal', shaderTag='metal', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('pk_galv',)),
        dict(name='parklet_soil:soil', shaderTag='soil', surfaceClass='soil-mulch',
             surfaceTagId=8, paints=('pk_soil',)),
        dict(name='parklet_foliage:foliage', shaderTag='foliage', surfaceClass='foliage',
             surfaceTagId=7, paints=('pk_shrub_dk', 'pk_shrub_md', 'pk_shrub_lt')),
        dict(name='parklet_string_bulbs:emissive-glass', shaderTag='emissive-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, paints=('pk_bulb',), emissive=BULB_EMISSIVE),
    ],
    'sfAwssHydrant': [
        dict(name='hydrant_white_enamel:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('hy_white', 'hy_white_base')),
        dict(name='hydrant_bonnet_accent:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('hy_bonnet',)),
        dict(name='hydrant_chains_iron:cast-iron', shaderTag='cast-iron', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('hy_chain',)),
        dict(name='hydrant_brass_nut:brass', shaderTag='brass', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('hy_brass',)),
    ],
    'sfBigbellyBin': [
        dict(name='bigbelly_body_steel:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('bb_green', 'bb_charcoal', 'bb_blue_trim')),
        dict(name='bigbelly_stainless:stainless', shaderTag='stainless', surfaceClass='bare-metal',
             surfaceTagId=2, paints=('bb_stainless',)),
        dict(name='bigbelly_solar_glass:clear-glass', shaderTag='clear-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, paints=('bb_solar',)),
        dict(name='bigbelly_base_iron:cast-iron', shaderTag='cast-iron', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('bb_base',)),
    ],
}


def lin_hex(hexstr):
    h = hexstr.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return np.array([x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c], dtype=np.float32)


def srgb_encode(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


# ============================================================================ mesh kit

class Mesh:
    """Collector of vertices, faces, and per-face paint tags in glTF Y-up space."""

    def __init__(self):
        self.v = []
        self.f = []
        self.p = []

    def vert(self, pt):
        i = len(self.v)
        self.v.append(Vector(pt))
        return i

    def face(self, idx, paint):
        assert paint in PAINTS, paint
        if len(idx) >= 3 and len(set(idx)) == len(idx):
            self.f.append(tuple(idx))
            self.p.append(paint)

    def mark(self):
        return len(self.v), len(self.f)

    def apply(self, mk, mat):
        for i in range(mk[0], len(self.v)):
            self.v[i] = mat @ self.v[i]

    def place(self, mk, at=(0, 0, 0), axis=None, q=None, scale=None):
        mat = Matrix.Identity(4)
        if scale is not None:
            mat = Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
        if axis is not None:
            d = Vector(axis).normalized()
            u = Vector((0, 1, 0))
            if d.dot(u) < -0.99999:
                rot = Quaternion((1, 0, 0), math.pi)
            else:
                rot = u.rotation_difference(d)
            mat = rot.to_matrix().to_4x4() @ mat
        if q is not None:
            mat = q.to_matrix().to_4x4() @ mat
        mat = Matrix.Translation(Vector(at)) @ mat
        self.apply(mk, mat)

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

    def reverse(self, fi):
        self.f[fi] = tuple(reversed(self.f[fi]))

    def orient_from(self, f0, centre):
        c = Vector(centre)
        for fi in range(f0, len(self.f)):
            if self.newell(self.f[fi]).dot(self.centroid(self.f[fi]) - c) < 0:
                self.reverse(fi)

    def orient_cap(self, fi, outward):
        if self.newell(self.f[fi]).dot(Vector(outward)) < 0:
            self.reverse(fi)


def _bridge(m, rings, centres, paint, closed=True):
    f0 = len(m.f)
    for k in range(len(rings) - 1):
        a, b = rings[k], rings[k + 1]
        n = len(a)
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            seen = []
            for idx in (a[i], a[j], b[j], b[i]):
                if idx not in seen:
                    seen.append(idx)
            if len(seen) >= 3:
                m.face(seen, paint)
    score = 0.0
    for fi in range(f0, len(m.f)):
        idx = m.f[fi]
        nrm = m.newell(idx)
        c = m.centroid(idx)
        k = min(range(len(centres)), key=lambda kk: (Vector(centres[kk]) - c).length)
        r = c - Vector(centres[k])
        if nrm.length > 1e-12 and r.length > 1e-9:
            score += nrm.normalized().dot(r.normalized()) * nrm.length
    if score < 0:
        for fi in range(f0, len(m.f)):
            m.reverse(fi)
    return f0


def lathe(m, prof, sides, paint, at=(0, 0, 0), axis=None, shape=None, phase=0.0, caps=(True, True), q=None, scale=None):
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
        m.face(list(rings[0]), paint)
        m.orient_cap(len(m.f) - 1, (0, -1, 0))
    if caps[1] and prof[-1][0] > 1e-7:
        m.face(list(rings[-1]), paint)
        m.orient_cap(len(m.f) - 1, (0, 1, 0))
    m.place(mk, at=at, axis=axis, q=q, scale=scale)
    return mk


def rect_loft(m, sections, paint, corner_r=0.025, corner_segs=2, caps=(True, True), at=(0, 0, 0), q=None):
    """Loft a smooth rounded-rectangle profile through sections of (y, hx, hz, cz_off)."""
    mk = m.mark()
    rings, centres = [], []
    for sec in sections:
        if len(sec) == 3:
            y, hx, hz = sec
            cz = 0.0
        else:
            y, hx, hz, cz = sec
        cr = min(corner_r, hx * 0.48, hz * 0.48)
        ix, iz = max(1e-4, hx - cr), max(1e-4, hz - cr)
        pts = []
        corners = ((ix, iz, 0.0), (-ix, iz, math.pi * 0.5), (-ix, -iz, math.pi), (ix, -iz, math.pi * 1.5))
        for (cx, czc, a0) in corners:
            for k in range(corner_segs + 1):
                ang = a0 + (math.pi * 0.5) * (k / max(corner_segs, 1))
                pts.append((cx + cr * math.cos(ang), y, cz + czc + cr * math.sin(ang)))
        rings.append([m.vert(p) for p in pts])
        centres.append((0.0, y, cz))
    _bridge(m, rings, centres, paint)
    if caps[0]:
        m.face(list(rings[0]), paint)
        m.orient_cap(len(m.f) - 1, (0, -1, 0))
    if caps[1]:
        m.face(list(rings[-1]), paint)
        m.orient_cap(len(m.f) - 1, (0, 1, 0))
    m.place(mk, at=at, q=q)
    return mk


def sweep(m, pts, radii, sides, paint, caps=True, closed_loop=False, squash=None, phase=0.0):
    pts = [Vector(p) for p in pts]
    n = len(pts)
    rad = lambda i: radii[min(i, len(radii) - 1)]

    def tan(i):
        if closed_loop:
            return (pts[(i + 1) % n] - pts[(i - 1) % n]).normalized()
        return (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()

    t0 = tan(0)
    ref = Vector((0, 0, 1)) if abs(t0.z) < 0.9 else Vector((1, 0, 0))
    nrm = t0.cross(ref).normalized()
    prev = t0
    rings, centres = [], []
    for i in range(n):
        t = tan(i)
        nrm = (prev.rotation_difference(t) @ nrm).normalized()
        prev = t
        b = t.cross(nrm)
        ring = []
        for j in range(sides):
            a = phase + TAU * j / sides
            d = nrm * (math.cos(a) * (squash or 1.0)) + b * math.sin(a)
            ring.append(m.vert(pts[i] + d * rad(i)))
        rings.append(ring)
        centres.append(tuple(pts[i]))
    if closed_loop:
        rings.append(rings[0])
        centres.append(centres[0])
    _bridge(m, rings, centres, paint)
    if caps and not closed_loop:
        m.face(list(rings[0]), paint)
        m.orient_cap(len(m.f) - 1, -tan(0))
        m.face(list(rings[n - 1]), paint)
        m.orient_cap(len(m.f) - 1, tan(n - 1))


def box(m, mn, mx, paint, q=None, pivot=None):
    mn, mx = Vector(mn), Vector(mx)
    c = (mn + mx) / 2
    mk = m.mark()
    ids = [m.vert((mx.x if k & 1 else mn.x, mx.y if k & 2 else mn.y, mx.z if k & 4 else mn.z)) for k in range(8)]
    f0 = len(m.f)
    for quad in ((1, 3, 7, 5), (4, 6, 2, 0), (2, 6, 7, 3), (0, 1, 5, 4), (4, 5, 7, 6), (0, 2, 3, 1)):
        m.face([ids[i] for i in quad], paint)
    m.orient_from(f0, c)
    if q is not None:
        pv = Vector(pivot) if pivot is not None else c
        m.apply(mk, Matrix.Translation(pv) @ q.to_matrix().to_4x4() @ Matrix.Translation(-pv))
    return mk


def bevel_box(m, mn, mx, r, paint, q=None, pivot=None):
    """Chamfered 3D box (beveled vertical corners and top/bottom edges) for crisp rim highlights."""
    mn, mx = Vector(mn), Vector(mx)
    c = (mn + mx) * 0.5
    hx, hy, hz = (mx.x - mn.x) * 0.5, (mx.y - mn.y) * 0.5, (mx.z - mn.z) * 0.5
    rb = min(r, hx * 0.35, hy * 0.35, hz * 0.35)
    sections = [
        (-hy, hx - rb, hz - rb),
        (-hy + rb, hx, hz),
        (hy - rb, hx, hz),
        (hy, hx - rb, hz - rb),
    ]
    mk = rect_loft(m, sections, paint, corner_r=rb, corner_segs=1, caps=(True, True), at=c)
    if q is not None:
        pv = Vector(pivot) if pivot is not None else c
        m.apply(mk, Matrix.Translation(pv) @ q.to_matrix().to_4x4() @ Matrix.Translation(-pv))
    return mk


def cube(m, c, size, paint, q=None):
    c, size = Vector(c), Vector(size)
    return box(m, c - size / 2, c + size / 2, paint, q=q, pivot=c)


def bar(m, p0, p1, w, t, paint):
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    L = d.length
    if L < 1e-6:
        return
    mk = m.mark()
    box(m, (-w / 2, 0.0, -t / 2), (w / 2, L, t / 2), paint)
    dn = d / L
    u = Vector((0, 1, 0))
    q = Quaternion((1, 0, 0), math.pi) if dn.dot(u) < -0.99999 else u.rotation_difference(dn)
    m.place(mk, at=p0, q=q)


def bez(p, k):
    p = [Vector(x) for x in p]
    out = []
    for i in range(k + 1):
        t = i / k
        u = 1.0 - t
        out.append(p[0] * (u * u * u) + p[1] * (3 * u * u * t) + p[2] * (3 * u * t * t) + p[3] * (t * t * t))
    return out


def catenary_pts(p0, p1, sag, n):
    p0, p1 = Vector(p0), Vector(p1)
    pts = []
    for i in range(n + 1):
        t = i / n
        pt = p0.lerp(p1, t)
        pt.y -= sag * 4.0 * t * (1.0 - t)
        pts.append(pt)
    return pts


def flutes(n, depth):
    return lambda a: 1.0 - depth * (0.5 - 0.5 * math.cos(n * a))


def ridges(n, height):
    return lambda a: 1.0 + height * max(0.0, math.cos(n * a)) ** 3


def superellipse(p):
    return lambda a: (abs(math.cos(a)) ** p + abs(math.sin(a)) ** p) ** (-1.0 / p)


def hexbolt(m, at, r, h, paint, axis=(0, 1, 0)):
    lathe(m, [(r * 1.45, 0.0), (r * 1.45, h * 0.25)], 8, paint, at=at, axis=axis, caps=(False, True))
    lathe(m, [(r, h * 0.25), (r, h)], 6, paint, at=at, axis=axis, caps=(False, True))


def pentanut(m, at, r, h, paint, axis=(0, 1, 0)):
    """Authentic 5-sided SFFD fire-hydrant pentagon operating nut & collar."""
    lathe(m, [(r * 1.38, 0.0), (r * 1.38, h * 0.22)], 10, paint, at=at, axis=axis, caps=(False, True))
    lathe(m, [(r, h * 0.20), (r * 0.96, h)], 5, paint, at=at, axis=axis, caps=(False, True))


# ============================================================================ 1. recologyCartCluster

def _build_recology_cart(m, body_paint, lid_paint, w_top, d_top, height, wheel_r, cx, cz, yaw_deg):
    """Single authentic SF Recology ribbed HDPE rollout cart with tapered rounded body,
    recessed front lifter bar pocket, flared upper rim, domed hinged lid, rear push handle,
    steel axle, and spoked rubber wheels. Local front faces -Z, wheels at +Z."""
    mk = m.mark()
    hx_t, hz_t = w_top * 0.5, d_top * 0.5
    hx_b, hz_b = hx_t * 0.78, hz_t * 0.74
    h_rim = height - 0.072

    # 1. Tapered rounded-rectangle main HDPE tub body (bottom resting at y=0.004, flared rim at h_rim)
    body_secs = [
        (0.004, hx_b * 0.94, hz_b * 0.94, 0.010),
        (0.032, hx_b,        hz_b,        0.010),
        (h_rim * 0.45, hx_b + (hx_t - hx_b) * 0.46, hz_b + (hz_t - hz_b) * 0.46, 0.004),
        (h_rim - 0.055, hx_t * 0.97, hz_t * 0.96, 0.000),
        (h_rim - 0.038, hx_t * 1.035, hz_t * 1.025, 0.000),  # flared rolled upper rim collar
        (h_rim,         hx_t * 1.025, hz_t * 1.015, 0.000),
        (h_rim,         hx_t * 0.94,  hz_t * 0.93,  0.000),  # inner lip step
    ]
    rect_loft(m, body_secs, body_paint, corner_r=0.058, corner_segs=2, caps=(True, True))

    # 2. Front molded bottom support runners (resting flush at y = 0.000)
    for sx in (-1.0, 1.0):
        bevel_box(m, (sx * hx_b * 0.62 - 0.034, 0.000, -hz_b * 0.85),
                     (sx * hx_b * 0.62 + 0.034, 0.022,  hz_b * 0.35), 0.006, body_paint)

    # 3. Signature vertical HDPE reinforcement ribs on front (-Z) and sides (+/-X)
    for rx in (-hx_b * 0.48, 0.0, hx_b * 0.48):
        z0 = -hz_b * 0.96 + 0.010
        z1 = -hz_t * 0.95
        bar(m, (rx, 0.075, z0 - 0.006), (rx * 1.15, h_rim - 0.075, z1 - 0.008), 0.024, 0.018, body_paint)
    for sx in (-1.0, 1.0):
        for dz in (-0.09, 0.09):
            x0 = sx * (hx_b * 0.98 + 0.005)
            x1 = sx * (hx_t * 0.96 + 0.006)
            bar(m, (x0, 0.14, dz), (x1, h_rim - 0.08, dz), 0.016, 0.024, body_paint)

    # 4. Recessed front hydraulic lifter-pocket molding + galvanized steel catch bar (y = 0.40..0.52 m)
    y_bar = h_rim * 0.48
    z_front = -(hz_b + (hz_t - hz_b) * 0.48) - 0.008
    # Upper & lower molded plastic pocket hoods flanking the catch bar
    bevel_box(m, (-0.115, y_bar + 0.032, z_front - 0.036), (0.115, y_bar + 0.072, z_front + 0.016), 0.009, body_paint)
    bevel_box(m, (-0.105, y_bar - 0.075, z_front - 0.024), (0.105, y_bar - 0.042, z_front + 0.016), 0.008, body_paint)
    for sx in (-1.0, 1.0):
        bevel_box(m, (sx * 0.098 - 0.018, y_bar - 0.048, z_front - 0.030),
                     (sx * 0.098 + 0.018, y_bar + 0.038, z_front + 0.014), 0.006, body_paint)
    # Galvanized tubular steel catch bar spanning inside the pocket
    lathe(m, [(0.011, -0.092), (0.011, 0.092)], 8, 'rec_steel',
          at=(0.0, y_bar - 0.006, z_front - 0.014), axis=(1, 0, 0), caps=(True, True))

    # 5. Overhanging domed/crowned hinged lid with rain-drip overhang lip & recessed grip top
    lid_secs = [
        (h_rim - 0.016, hx_t * 1.052, hz_t * 1.045,  0.004),  # overhanging rain skirt
        (h_rim + 0.022, hx_t * 1.045, hz_t * 1.038,  0.004),
        (h_rim + 0.048, hx_t * 0.96,  hz_t * 0.94,   0.002),  # gentle crown bevel
        (height,        hx_t * 0.80,  hz_t * 0.78,   0.000),  # domed top crown
    ]
    rect_loft(m, lid_secs, lid_paint, corner_r=0.056, corner_segs=2, caps=(True, True))
    # Front flip-up finger lip tab on lid (-Z)
    bevel_box(m, (-0.085, h_rim - 0.012, -hz_t * 1.085), (0.085, h_rim + 0.016, -hz_t * 1.015), 0.006, lid_paint)

    # 6. Rear ergonomic push handle, twin curved shoulder gussets & molded hinge knuckles (+Z)
    z_rear = hz_t * 1.01
    for sx in (-1.0, 1.0):
        # Curved rear handle bracket arm
        pts_arm = [
            (sx * (hx_t * 0.72), h_rim - 0.145, hz_t * 0.92),
            (sx * (hx_t * 0.72), h_rim - 0.065, z_rear + 0.042),
            (sx * (hx_t * 0.72), h_rim + 0.004, z_rear + 0.054),
        ]
        sweep(m, pts_arm, [0.022, 0.020, 0.018], 6, body_paint, caps=True)
        # Molded lid hinge knuckle strap wrapping back onto handle bar
        bevel_box(m, (sx * (hx_t * 0.42) - 0.028, h_rim - 0.008, z_rear - 0.015),
                     (sx * (hx_t * 0.42) + 0.028, h_rim + 0.028, z_rear + 0.062), 0.007, lid_paint)
    # Cylindrical push-handle bar spanning rear brackets
    lathe(m, [(0.017, -(hx_t * 0.74)), (0.017, hx_t * 0.74)], 10, body_paint,
          at=(0.0, h_rim + 0.004, z_rear + 0.054), axis=(1, 0, 0), caps=(True, True))

    # 7. Rear wheel axle housing, foot-tilt step bar, galvanized steel axle & chunky spoked rubber wheels
    z_ax = hz_b * 0.90 + 0.026
    # Rear molded wheel-well axle saddle + foot tilt ledge
    bevel_box(m, (-hx_b * 0.76, wheel_r - 0.036, z_ax - 0.036), (hx_b * 0.76, wheel_r + 0.042, z_ax + 0.024), 0.010, body_paint)
    bevel_box(m, (-0.095, 0.030, z_ax - 0.022), (0.095, 0.062, z_ax + 0.054), 0.008, body_paint)
    # Galvanized steel axle rod spanning between wheels
    lathe(m, [(0.012, -(hx_b * 1.04)), (0.012, hx_b * 1.04)], 8, 'rec_steel',
          at=(0.0, wheel_r, z_ax), axis=(1, 0, 0), caps=(True, True))
    # Two molded rubber-tired wheels with recessed hub & spoke boss (bottom at y = 0.000!)
    for sx in (-1.0, 1.0):
        wx = sx * (hx_b * 0.94 + 0.018)
        w_prof = [
            (0.024, -0.026), (wheel_r * 0.88, -0.026), (wheel_r, -0.020),
            (wheel_r, 0.020), (wheel_r * 0.88, 0.026), (wheel_r * 0.62, 0.026),
            (wheel_r * 0.56, 0.014), (0.028, 0.014), (0.024, 0.024), (0.000, 0.026),
        ]
        lathe(m, w_prof, 18, 'rec_wheel', at=(wx, wheel_r, z_ax), axis=(sx, 0, 0), caps=(True, False))
        # Five radial molded wheel spokes inside recessed outer wheel dish
        for sp_k in range(5):
            sa = TAU * sp_k / 5.0
            p_in = (wx + sx * 0.017, wheel_r + 0.024 * math.cos(sa), z_ax + 0.024 * math.sin(sa))
            p_out = (wx + sx * 0.017, wheel_r + wheel_r * 0.58 * math.cos(sa), z_ax + wheel_r * 0.58 * math.sin(sa))
            bar(m, p_in, p_out, 0.010, 0.011, 'rec_wheel')
        # Steel retaining push-cap hub center
        lathe(m, [(0.018, 0.022), (0.015, 0.031)], 10, 'rec_steel',
              at=(wx, wheel_r, z_ax), axis=(sx, 0, 0), caps=(False, True))

    m.place(mk, at=(cx, 0.0, cz), q=Quaternion((0, 1, 0), math.radians(yaw_deg)))


def build_recology_cart_cluster(m):
    """Authentic SF residential Recology 3-bin wheeled cart cluster:
    Left: 64-gal Blue Recycling, Center: 32-gal Green Compost, Right: 32-gal Black Landfill,
    arranged at subtly varied organic curbside angles so no two bins sit robot-straight."""
    # Left: 64-gal Blue Recycling (taller/wider standard SF recycling cart)
    _build_recology_cart(m, 'rec_blue', 'rec_blue_lid',
                         w_top=0.58, d_top=0.66, height=1.06, wheel_r=0.118,
                         cx=-0.62, cz=-0.02, yaw_deg=4.5)
    # Center: 32-gal Green Compost (slightly tucked back, slight opposite twist)
    _build_recology_cart(m, 'rec_green', 'rec_green_lid',
                         w_top=0.50, d_top=0.58, height=0.96, wheel_r=0.102,
                         cx=0.04, cz=0.03, yaw_deg=-3.8)
    # Right: 32-gal Black Landfill (natural slight outward turn)
    _build_recology_cart(m, 'rec_black', 'rec_black_lid',
                         w_top=0.50, d_top=0.58, height=0.96, wheel_r=0.102,
                         cx=0.63, cz=-0.01, yaw_deg=5.6)
    return {
        'front': '-Z (roadway/curb)',
        'cartCount': 3,
        'streams': ['blue-recycling-64gal', 'green-compost-32gal', 'black-landfill-32gal'],
    }


# ============================================================================ 2. sfGamewellBox

def build_sf_gamewell_box(m):
    """Authentic SF SFFD red cast-iron Gamewell auxiliary fire-alarm call box on fluted
    charcoal cast-iron pedestal, crisp white enameled band, beveled corner pilasters,
    gabled cottage roof, recessed front pull door with turned brass lever, and ribbed
    translucent amber-red glass beacon dome (total y = -0.05..2.06 m)."""
    # 1. Stepped octagonal bolted cast-iron base flange + -0.05 m slope seating skirt
    lathe(m, [(0.190, -0.050), (0.190, 0.030), (0.180, 0.044)], 8, 'gw_iron',
          phase=math.pi / 8, caps=(True, True))
    for k in range(4):
        a = (k * 0.5 + 0.25) * math.pi
        hexbolt(m, (0.156 * math.cos(a), 0.036, 0.156 * math.sin(a)), 0.011, 0.022, 'gw_bolt')

    # 2. Stepped classical base molding + flared fluted cast-iron pedestal (y = 0.04..0.88 m)
    base_m = [
        (0.156, 0.042), (0.164, 0.062), (0.138, 0.088),
        (0.146, 0.118), (0.122, 0.150), (0.114, 0.180),
    ]
    lathe(m, base_m, 16, 'gw_iron', caps=(False, False))
    # 12-flute tapered cast-iron shaft
    lathe(m, [(0.112, 0.178), (0.094, 0.520), (0.082, 0.875)], 36, 'gw_iron',
          shape=flutes(12, 0.070), caps=(False, False))

    # 3. Iconic SF white enameled pedestal identification collar band (y = 0.87..1.04 m)
    band_p = [
        (0.082, 0.870), (0.096, 0.888), (0.088, 0.905),
        (0.088, 1.008), (0.098, 1.026), (0.084, 1.042),
    ]
    lathe(m, band_p, 16, 'gw_white_band', caps=(False, False))

    # 4. Flared cast-iron capital saddle & molded drip plinth under call box (y = 1.04..1.125 m)
    lathe(m, [(0.086, 1.040), (0.112, 1.072), (0.140, 1.095)], 16, 'gw_iron', caps=(False, True))
    bevel_box(m, (-0.172, 1.092, -0.132), (0.172, 1.128, 0.132), 0.010, 'gw_red_dark')

    # 5. Red cast-iron Gamewell cottage housing (y = 1.125..1.525 m, 0.32 x 0.24 m)
    # Recessed inner box core
    bevel_box(m, (-0.146, 1.125, -0.106), (0.146, 1.525, 0.106), 0.008, 'gw_red_dark')
    # 4 bold beveled/fluted corner pilasters framing recessed panels on all 4 sides
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            bevel_box(m, (sx * 0.140 - 0.022, 1.126, sz * 0.100 - 0.022),
                         (sx * 0.140 + 0.022, 1.522, sz * 0.100 + 0.022), 0.007, 'gw_red')
    # Raised lower sill rail & upper frieze cornice molding
    bevel_box(m, (-0.166, 1.126, -0.124), (0.166, 1.168, 0.124), 0.008, 'gw_red')
    bevel_box(m, (-0.168, 1.482, -0.126), (0.168, 1.526, 0.126), 0.008, 'gw_red')
    # Raised paneled side reliefs (+/-X) & rear cast access plate (+Z)
    for sx in (-1.0, 1.0):
        bevel_box(m, (sx * 0.148 - 0.010, 1.182, -0.072), (sx * 0.148 + 0.010, 1.468, 0.072), 0.005, 'gw_red')
    bevel_box(m, (-0.108, 1.182, 0.098), (0.108, 1.468, 0.118), 0.006, 'gw_red')

    # 6. Recessed front quick-action pull door (-Z), brass hinges, pull lever & instruction plaque
    # Raised outer beveled door frame surround
    for (x0, x1, y0, y1) in (
        (-0.122, 0.122, 1.454, 1.484),
        (-0.122, 0.122, 1.166, 1.196),
        (-0.122, -0.094, 1.192, 1.458),
        (0.094, 0.122, 1.192, 1.458),
    ):
        bevel_box(m, (x0, y0, -0.126), (x1, y1, -0.102), 0.005, 'gw_red')
    # Recessed enameled front door plate (4K crisp plaque graphics baked directly here!)
    bevel_box(m, (-0.098, 1.194, -0.114), (0.098, 1.456, -0.098), 0.003, 'gw_red')
    # Recessed lower pull-handle pocket frame + white contrast inner instruction plate
    bevel_box(m, (-0.072, 1.356, -0.121), (0.072, 1.438, -0.110), 0.003, 'gw_white_band')
    bevel_box(m, (-0.056, 1.224, -0.120), (0.056, 1.332, -0.108), 0.004, 'gw_red_dark')
    # Turned bare brass T-bar quick-action pull lever & mounting boss + keyhole escutcheon
    lathe(m, [(0.018, 0.0), (0.018, 0.014), (0.012, 0.018), (0.012, 0.032)], 10, 'gw_brass',
          at=(0.0, 1.285, -0.114), axis=(0, 0, -1), caps=(False, True))
    lathe(m, [(0.009, -0.044), (0.012, -0.036), (0.010, 0.0), (0.012, 0.036), (0.009, 0.044)], 10, 'gw_brass',
          at=(0.0, 1.285, -0.144), axis=(1, 0, 0), caps=(True, True))
    # Brass escutcheon keyhole below lever & twin cast door hinges on left stile (-X)
    lathe(m, [(0.012, 0.0), (0.011, 0.008), (0.006, 0.010)], 16, 'gw_brass', at=(0.0, 1.236, -0.116), axis=(0, 0, -1), caps=(False, True))
    for hy in (1.235, 1.415):
        lathe(m, [(0.010, -0.022), (0.010, 0.022)], 10, 'gw_brass', at=(-0.120, hy, -0.120), caps=(True, True))

    # 7. Authentic pitched gabled "cottage" roof with overhanging eaves & front triangular pediment
    # Built as a clean extruded gabled prism along Z (ridge along Z, slopes down to +/-X)
    roof_z0, roof_z1 = -0.146, 0.146
    r_pts = [
        (-0.184, 1.522), (-0.184, 1.542), (-0.168, 1.552),
        (-0.020, 1.646), (0.000, 1.656), (0.020, 1.646),
        (0.168, 1.552), (0.184, 1.542), (0.184, 1.522),
    ]
    ring_f = [m.vert((x, y, roof_z0)) for (x, y) in r_pts]
    ring_b = [m.vert((x, y, roof_z1)) for (x, y) in r_pts]
    _bridge(m, [ring_f, ring_b], [(0.0, 1.56, roof_z0), (0.0, 1.56, roof_z1)], 'gw_red', closed=True)
    m.face(ring_f, 'gw_red')
    m.orient_cap(len(m.f) - 1, (0, 0, -1))
    m.face(ring_b, 'gw_red')
    m.orient_cap(len(m.f) - 1, (0, 0, 1))
    # Decorative raised front gable medallion boss (24-sided beveled SFFD badge) & cast ridge cresting bar
    bevel_box(m, (-0.018, 1.644, -0.152), (0.018, 1.668, 0.152), 0.005, 'gw_red_dark')
    lathe(m, [(0.032, 0.0), (0.032, 0.008), (0.027, 0.013), (0.022, 0.011), (0.016, 0.016), (0.0, 0.018)], 24, 'gw_brass',
          at=(0.0, 1.576, -0.144), axis=(0, 0, -1), caps=(False, False))

    # 8. Upper cast-iron beacon fitter collar + ribbed translucent amber-red glass beacon dome (y = 1.65..2.06 m)
    fitter = [
        (0.056, 1.646), (0.050, 1.682), (0.066, 1.706),
        (0.072, 1.724), (0.086, 1.744), (0.076, 1.754),
    ]
    lathe(m, fitter, 20, 'gw_iron', caps=(False, True))
    # Sleek vertically ribbed 16-flute Fresnel ruby-amber glass beacon globe (y = 1.75..1.985 m)
    globe = [
        (0.070, 1.750), (0.086, 1.794), (0.090, 1.848),
        (0.084, 1.904), (0.066, 1.954), (0.040, 1.985),
    ]
    lathe(m, globe, 32, 'gw_beacon', shape=flutes(16, 0.062), caps=(False, False))
    # Crisp dark cast-iron beacon weather cap & finial spire (y = 1.98..2.06 m)
    bcap = [
        (0.048, 1.980), (0.054, 1.992), (0.042, 2.008),
        (0.024, 2.024), (0.014, 2.042), (0.000, 2.060),
    ]
    lathe(m, bcap, 18, 'gw_iron', caps=(True, False))

    return {
        'front': '-Z (pull door & brass handle toward street/pedestrian)',
        'lights': [[0.0, 1.88, 0.0]],
        'heightM': 2.06,
        'skirtBottomY': -0.05,
    }


# ============================================================================ 3. sfKioskJCDecaux

def build_sf_kiosk_jcdecaux(m):
    """Authentic SF dark hunter-green domed cylindrical JCDecaux Morris-column street kiosk.
    Height 4.15 m, plinth r = 0.68 m (-0.08 m slope skirt), cornice eaves r = 0.78 m,
    3 recessed curved backlit glazed poster bays at 120 deg intervals (primary bay facing -Z)."""
    # 1. Heavy fluted dark cast-iron circular base plinth + -0.08 m hill skirt (y = -0.08..0.52 m)
    plinth_base = [
        (0.680, -0.080), (0.680, 0.055), (0.665, 0.078),
        (0.642, 0.092), (0.642, 0.132),
    ]
    lathe(m, plinth_base, 36, 'kiosk_iron', caps=(True, False))
    # 24-flute dark hunter-green cast-iron waist drum (y = 0.13..0.44 m)
    lathe(m, [(0.638, 0.130), (0.630, 0.435)], 48, 'kiosk_iron',
          shape=flutes(24, 0.028), caps=(False, False))
    # Molded torus water-shedding sill ring & brass accent fillet (y = 0.43..0.53 m)
    sill = [
        (0.632, 0.432), (0.662, 0.454), (0.662, 0.482),
        (0.638, 0.512), (0.618, 0.526),
    ]
    lathe(m, sill, 36, 'kiosk_green', caps=(False, True))
    lathe(m, [(0.665, 0.460), (0.665, 0.474)], 36, 'kiosk_brass', caps=(False, False))

    # 2. Recessed curved backlit glazed poster cylinder drum (y = 0.52..2.64 m, r = 0.598 m)
    # Recessed 24 mm inside the outer r = 0.622 m cast-iron pilasters & frame rings!
    lathe(m, [(0.598, 0.522), (0.598, 2.642)], 48, 'kiosk_poster', caps=(False, False))

    # 3. Three bold vertical fluted cast-iron pilasters & glazed door mullions at 120 deg intervals
    # Placed at angles +30 deg, +150 deg, -90 deg (+Z back) so primary curved poster bay faces -Z!
    # Note: in glTF, angle a = -pi/2 is (0, 0, -r) = -Z front; pilasters at a = -pi/2 + 60, +180, -60
    # Wait: math.cos(a), math.sin(a) -> z = r*sin(a). At a = -pi/2 -> z = -r (front -Z).
    # So pilasters at a = -pi/6 (-30 deg), pi/2 (+90 deg, +Z back), 7*pi/6 (+210 deg) frame -Z squarely!
    pilaster_angles = (-math.pi / 6.0, math.pi / 2.0, 7.0 * math.pi / 6.0)
    for ang in pilaster_angles:
        ca, sa = math.cos(ang), math.sin(ang)
        q_p = Quaternion((0, 1, 0), -ang + math.pi * 0.5)
        # Main vertical mullion column with stepped side glazing channels
        mk_p = m.mark()
        bevel_box(m, (-0.068, 0.518, -0.036), (0.068, 2.652, 0.044), 0.009, 'kiosk_green')
        bevel_box(m, (-0.042, 0.540, -0.046), (0.042, 2.630, 0.020), 0.007, 'kiosk_green_dk')
        # Decorative cast capital & base bosses + brass lock plate
        bevel_box(m, (-0.082, 0.520, -0.052), (0.082, 0.610, 0.032), 0.008, 'kiosk_green')
        bevel_box(m, (-0.082, 2.555, -0.052), (0.082, 2.648, 0.032), 0.008, 'kiosk_green')
        bevel_box(m, (-0.014, 1.340, -0.052), (0.014, 1.460, -0.040), 0.003, 'kiosk_brass')
        m.place(mk_p, at=(0.612 * ca, 0.0, 0.612 * sa), q=q_p)

    # Curved upper & lower horizontal glazed bay frame rings clamping the recessed glass
    lathe(m, [(0.622, 0.520), (0.622, 0.568), (0.598, 0.576)], 36, 'kiosk_green_dk', caps=(False, False))
    lathe(m, [(0.598, 2.592), (0.624, 2.600), (0.624, 2.655)], 36, 'kiosk_green_dk', caps=(False, False))

    # 4. Upper Beaux-Arts frieze drum, brass city-name trim band & projecting cornice (y = 2.65..3.08 m)
    frieze = [
        (0.626, 2.650), (0.654, 2.675), (0.646, 2.710),
        (0.646, 2.865), (0.684, 2.905), (0.742, 2.955),
        (0.780, 2.985), (0.780, 3.038), (0.748, 3.065), (0.650, 3.088),
    ]
    lathe(m, frieze, 36, 'kiosk_green', caps=(False, True))
    # Subtle brass frieze molding bands (upper & lower header trim)
    lathe(m, [(0.652, 2.712), (0.652, 2.732)], 36, 'kiosk_brass', caps=(False, False))
    lathe(m, [(0.652, 2.845), (0.652, 2.865)], 36, 'kiosk_brass', caps=(False, False))

    # 5. Signature SF JCDecaux 24 silky arched Beaux-Arts scalloped cresting antefixes around eaves!
    n_scallops = 24
    for k in range(n_scallops):
        a = TAU * k / n_scallops
        ca, sa = math.cos(a), math.sin(a)
        q_s = Quaternion((0, 1, 0), -a + math.pi * 0.5)
        mk_s = m.mark()
        # Solid 14-sided sculpted Beaux-Arts arched antefix seated cleanly flush into cornice edge
        # (local +Z faces radially outward after q_s, so axis=(0, 0, 1) points dome relief outward!)
        sc_prof = [(0.072, -0.022), (0.072, 0.014), (0.056, 0.024)]
        lathe(m, sc_prof, 14, 'kiosk_green', axis=(0, 0, 1), caps=(True, True))
        lathe(m, [(0.036, 0.022), (0.026, 0.032), (0.0, 0.035)], 12, 'kiosk_green_dk', axis=(0, 0, 1), caps=(False, False))
        m.place(mk_s, at=(0.752 * ca, 3.048, 0.752 * sa), q=q_s)

    # 6. Stepped lower dome collar drum + silky 48-sided ribbed Beaux-Arts ogee dome cupola (y = 3.08..3.82 m)
    collar = [
        (0.648, 3.082), (0.648, 3.215), (0.666, 3.235), (0.625, 3.262),
    ]
    lathe(m, collar, 48, 'kiosk_green_dk', caps=(False, True))
    # Silky 48-sided 12-ribbed sweeping dome shell (zero polygonal silhouette faceting!)
    dome_prof = [
        (0.622, 3.260), (0.614, 3.312), (0.594, 3.372), (0.556, 3.442),
        (0.496, 3.518), (0.418, 3.596), (0.326, 3.672), (0.228, 3.744), (0.142, 3.812),
    ]
    lathe(m, dome_prof, 48, 'kiosk_green', shape=ridges(12, 0.028), caps=(False, True))

    # 7. Stepped lantern cap, brass collar ring & ornate turned spire finial (y = 3.81..4.15 m)
    finial = [
        (0.148, 3.810), (0.156, 3.835), (0.118, 3.868), (0.095, 3.895),
        (0.056, 3.928), (0.072, 3.962), (0.068, 3.992), (0.036, 4.028),
        (0.024, 4.065), (0.012, 4.108), (0.000, 4.150),
    ]
    lathe(m, finial, 18, 'kiosk_green_dk', caps=(False, False))
    lathe(m, [(0.128, 3.862), (0.128, 3.882)], 18, 'kiosk_brass', caps=(False, False))

    return {
        'front': '-Z (primary curved backlit poster bay toward roadway/crosswalk)',
        'lights': [[0.0, 1.58, 0.0]],
        'heightM': 4.15,
        'baseRadiusM': 0.68,
        'corniceRadiusM': 0.78,
        'skirtBottomY': -0.08,
    }


# ============================================================================ 4. sfCafeParklet

def _build_parklet_table(m, tx, tz, yaw_deg):
    """Compact SF cafe square powder-coated bistro table (0.66 x 0.66 m, h = 0.74 m above deck)."""
    mk = m.mark()
    sq = superellipse(4.8)
    top_p = [(0.300, 0.712), (0.328, 0.718), (0.332, 0.730), (0.326, 0.740), (0.312, 0.744)]
    lathe(m, top_p, 16, 'pk_bistro_top', shape=sq, caps=(True, True))
    lathe(m, [(0.024, 0.160), (0.024, 0.714)], 8, 'pk_bistro_frm', caps=(True, False))
    lathe(m, [(0.046, 0.682), (0.046, 0.714)], 8, 'pk_bistro_frm', caps=(True, False))
    for k in range(4):
        a = (k * 0.5 + 0.25) * math.pi
        ca, sa = math.cos(a), math.sin(a)
        pts = bez([
            (0.016 * ca, 0.215, 0.016 * sa),
            (0.055 * ca, 0.135, 0.055 * sa),
            (0.215 * ca, 0.090, 0.215 * sa),
            (0.245 * ca, 0.008, 0.245 * sa),
        ], 4)
        sweep(m, pts, [0.012, 0.012, 0.011, 0.011, 0.010], 5, 'pk_bistro_frm', caps=True)
    m.place(mk, at=(tx, 0.040, tz), q=Quaternion((0, 1, 0), math.radians(yaw_deg)))


def _build_parklet_chair(m, cx, cz, yaw_deg):
    """Slatted bent-metal SF cafe chair seated on deck (y_deck = 0.040 m). Faces +Z locally."""
    mk = m.mark()
    w = 0.185
    for sx in (-1.0, 1.0):
        rear = [
            (sx * (w + 0.012), 0.000, -0.210),
            (sx * w, 0.230, -0.175),
            (sx * w, 0.440, -0.162),
            (sx * w, 0.630, -0.194),
            (sx * w, 0.805, -0.222),
        ]
        sweep(m, rear, [0.009], 5, 'pk_bistro_frm', caps=True)
        front = [
            (sx * (w + 0.008), 0.000, 0.185),
            (sx * w, 0.225, 0.166),
            (sx * w, 0.432, 0.156),
            (sx * w, 0.438, -0.162),
        ]
        sweep(m, front, [0.009], 5, 'pk_bistro_frm', caps=True)
    bar(m, (-w, 0.805, -0.222), (w, 0.805, -0.222), 0.015, 0.015, 'pk_bistro_frm')
    bar(m, (-w, 0.390, 0.146), (w, 0.390, 0.146), 0.013, 0.013, 'pk_bistro_frm')
    for zs in (-0.118, -0.042, 0.034, 0.110):
        cube(m, (0.0, 0.444, zs), (w * 1.92, 0.008, 0.048), 'pk_bistro_top')
    for k in range(3):
        t = k / 2.0
        cube(m, (0.0, 0.605 + t * 0.165, -0.188 - t * 0.028), (w * 1.90, 0.044, 0.008),
             'pk_bistro_top', q=Quaternion((1, 0, 0), -0.15))
    m.place(mk, at=(cx, 0.040, cz), q=Quaternion((0, 1, 0), math.radians(yaw_deg)))


def _build_parklet_planter(m, px, pz_c, seed_off):
    """Galvanized corrugated steel SF parklet end planter (0.50 x 1.62 m, y = 0.04..0.72 m)
    with folded rim coping, dark organic soil mound, and layered coastal rosemary/olive sprigs."""
    hx, hz = 0.24, 0.79
    y0, y1 = 0.040, 0.720
    # Dark steel base shoe & galvanized planter trough core
    bevel_box(m, (px - hx - 0.010, y0, pz_c - hz - 0.010), (px + hx + 0.010, y0 + 0.045, pz_c + hz + 0.010), 0.006, 'pk_steel')
    box(m, (px - hx, y0 + 0.040, pz_c - hz), (px + hx, y1 - 0.035, pz_c + hz), 'pk_galv')
    # Authentic horizontal corrugation ribs along both long faces (+/-X) and short ends (+/-Z)
    for k in range(6):
        ry = y0 + 0.095 + k * 0.095
        bevel_box(m, (px - hx - 0.014, ry - 0.016, pz_c - hz - 0.012),
                     (px + hx + 0.014, ry + 0.016, pz_c + hz + 0.012), 0.006, 'pk_galv')
    # Folded matte-black steel top coping lip around open planter top
    rim_t = 0.042
    for (x0, x1, z0, z1) in (
        (px - hx - 0.022, px + hx + 0.022, pz_c - hz - 0.022, pz_c - hz + rim_t),
        (px - hx - 0.022, px + hx + 0.022, pz_c + hz - rim_t, pz_c + hz + 0.022),
        (px - hx - 0.022, px - hx + rim_t, pz_c - hz + rim_t, pz_c + hz - rim_t),
        (px + hx - rim_t, px + hx + 0.022, pz_c - hz + rim_t, pz_c + hz - rim_t),
    ):
        bevel_box(m, (x0, y1 - 0.040, z0), (x1, y1 + 0.010, z1), 0.006, 'pk_steel')

    # Dark moist potting soil bed seated inside rim
    bevel_box(m, (px - hx + 0.028, y1 - 0.085, pz_c - hz + 0.028),
                 (px + hx - 0.028, y1 - 0.032, pz_c + hz - 0.028), 0.015, 'pk_soil')

    # Lush airy coastal SF planter greenery (rosemary, dwarf olive & ornamental grasses):
    # NO smooth egg/pineapple inner domes — pure layered arching curved leafy sprays fanning
    # organically over the dark soil and gently spilling over the planter edges!
    for ci, cz_off in enumerate((-0.48, 0.00, 0.48)):
        cz = pz_c + cz_off
        tiers = [
            # Outer trailing/arching sprays spilling naturally toward planter coping rim
            (8, y1 - 0.035, 0.045, 0.290, 0.098, 72.0, 'pk_shrub_dk'),
            # Mid billowing coastal rosemary & olive foliage crown
            (8, y1 - 0.018, 0.032, 0.265, 0.092, 50.0, 'pk_shrub_md'),
            # Upright sunlit inner botanical shoots & fountain-grass plumes
            (5, y1 - 0.005, 0.018, 0.245, 0.078, 24.0, 'pk_shrub_lt'),
        ]
        sid = seed_off * 100 + ci * 31
        for (cnt, yb, roff, slen, sw, tilt, pt) in tiers:
            for k in range(cnt):
                sid += 1
                a = TAU * (k + 0.38 * math.sin(sid * 2.17)) / cnt + 0.47 * ci + 0.21 * tilt
                jt = math.radians(tilt + 12.0 * math.cos(sid * 3.7))
                jl = slen * (0.82 + 0.34 * abs(math.sin(sid * 1.73)))
                jw = sw * (0.82 + 0.32 * abs(math.cos(sid * 2.91)))
                droop = 0.042 * math.sin(jt)
                mk_l = m.mark()
                # Gracefully arched leafy spray (stem -> broad mid-frond -> gently drooping tip, 2-sided!)
                pts_t = [
                    (0.0, 0.0, 0.002),
                    (-jw * 0.56, jl * 0.36, 0.022),
                    (0.0, jl * 0.40, 0.036),
                    (jw * 0.56, jl * 0.36, 0.022),
                    (-jw * 0.44, jl * 0.74, 0.014 - droop * 0.4),
                    (0.0, jl * 0.80, 0.024 - droop * 0.4),
                    (jw * 0.44, jl * 0.74, 0.014 - droop * 0.4),
                    (0.0, jl, -0.014 - droop),
                ]
                t_id = [m.vert(p) for p in pts_t]
                b_id = [m.vert((p[0], p[1], p[2] - 0.004)) for p in pts_t]
                m.face([t_id[0], t_id[1], t_id[2]], pt)
                m.face([t_id[0], t_id[2], t_id[3]], pt)
                m.face([t_id[1], t_id[4], t_id[5], t_id[2]], pt)
                m.face([t_id[2], t_id[5], t_id[6], t_id[3]], pt)
                m.face([t_id[4], t_id[7], t_id[5]], pt)
                m.face([t_id[5], t_id[7], t_id[6]], pt)
                m.face([b_id[0], b_id[2], b_id[1]], 'pk_shrub_dk')
                m.face([b_id[0], b_id[3], b_id[2]], 'pk_shrub_dk')
                m.face([b_id[1], b_id[2], b_id[5], b_id[4]], 'pk_shrub_dk')
                m.face([b_id[2], b_id[3], b_id[6], b_id[5]], 'pk_shrub_dk')
                m.face([b_id[4], b_id[5], b_id[7]], 'pk_shrub_dk')
                m.face([b_id[5], b_id[6], b_id[7]], 'pk_shrub_dk')
                q_r = Quaternion((0, 1, 0), a) @ Quaternion((1, 0, 0), jt) @ Quaternion((0, 0, 1), 0.25 * math.sin(sid * 5.3))
                m.place(mk_l, at=(px + roff * math.sin(a), yb + 0.016 * math.sin(sid * 4.1), cz + roff * math.cos(a)), q=q_r)


def build_sf_cafe_parklet(m):
    """Authentic SF Shared Spaces curbside cafe parklet (5.40 x 2.00 m, y = -0.24..2.62 m).
    Flush weathered redwood deck at y = +0.04 m, recessed dark curb/slope skirt down to y = -0.24 m,
    slatted redwood & black steel roadway barrier (-Z) with top drink rail & traffic reflectors,
    open sidewalk entry (+Z), twin corrugated galvanized end planters with soil & greenery,
    3 bistro tables, 6 naturally angled chairs, 4 corner string-light posts & warm festoon bulbs."""
    hx, hz = 2.70, 1.00

    # 1. Recessed dark structural leveling skirt (y = -0.24..+0.01 m) for sloped SF streets & curb drop
    box(m, (-hx + 0.04, -0.240, -hz + 0.04), (hx - 0.04, 0.012, hz - 0.04), 'pk_skirt')
    # Perimeter matte-black steel deck fascia band (y = -0.02..+0.042 m)
    bevel_box(m, (-hx, -0.022, -hz), (hx, 0.042, hz), 0.008, 'pk_steel')

    # 2. Individual weathered redwood deck planks running along +X (12 beveled planks across 1.92 m depth!)
    n_planks = 12
    z_span = 1.90
    pw = z_span / n_planks
    for i in range(n_planks):
        z0 = -0.95 + i * pw + 0.005
        z1 = -0.95 + (i + 1) * pw - 0.005
        bevel_box(m, (-hx + 0.03, 0.018, z0), (hx - 0.03, 0.044, z1), 0.004, 'pk_redwood')

    # 3. Matte-black steel structural barrier posts (roadway -Z wall + short end walls + short +Z entry returns)
    post_xs = (-2.66, -1.78, -0.89, 0.00, 0.89, 1.78, 2.66)
    for px in post_xs:
        h_top = 2.62 if abs(px) > 2.60 else 1.04
        bevel_box(m, (px - 0.028, 0.035, -0.992), (px + 0.028, h_top, -0.936), 0.005, 'pk_steel')
    # Sidewalk-side (+Z) tall corner string-light posts + short welcome-wing end posts
    for sx in (-1.0, 1.0):
        bevel_box(m, (sx * 2.66 - 0.028, 0.035, 0.936), (sx * 2.66 + 0.028, 2.620, 0.992), 0.005, 'pk_steel')
        bevel_box(m, (sx * 2.66 - 0.024, 0.035, 0.000 - 0.024), (sx * 2.66 + 0.024, 1.040, 0.000 + 0.024), 0.004, 'pk_steel')
        # Short 0.62 m sidewalk return wing posts framing the open 4.10 m sidewalk entrance
        bevel_box(m, (sx * 2.04 - 0.024, 0.035, 0.940), (sx * 2.04 + 0.024, 1.040, 0.988), 0.004, 'pk_steel')
        # Top steel header rail on short ends & return wings
        bevel_box(m, (sx * 2.66 - 0.032, 1.010, -0.995), (sx * 2.66 + 0.032, 1.052, 0.995), 0.005, 'pk_steel')
        x_r0, x_r1 = (2.02, 2.68) if sx > 0 else (-2.68, -2.02)
        bevel_box(m, (x_r0, 1.010, 0.934), (x_r1, 1.052, 0.994), 0.005, 'pk_steel')
        # Slim overhead horizontal matte-black steel top tie-frame + clean interior corner gussets!
        bevel_box(m, (sx * 2.66 - 0.018, 2.572, -0.978), (sx * 2.66 + 0.018, 2.608, 0.978), 0.004, 'pk_steel')
        for sz in (-1.0, 1.0):
            bar(m, (sx * 2.66, 2.34, sz * 0.964), (sx * 2.40, 2.585, sz * 0.964), 0.020, 0.020, 'pk_steel')
            bar(m, (sx * 2.66, 2.36, sz * 0.964), (sx * 2.66, 2.585, sz * 0.74), 0.020, 0.020, 'pk_steel')
    # Long front & back horizontal steel string-light top header bars connecting the 4 corner posts
    for sz in (-1.0, 1.0):
        bevel_box(m, (-2.68, 2.572, sz * 0.964 - 0.018), (2.68, 2.608, sz * 0.964 + 0.018), 0.004, 'pk_steel')

    # 4. Horizontal weathered redwood privacy slats along roadway barrier (-Z), both short ends (+/-X), & return wings
    slat_ys = (0.14, 0.28, 0.42, 0.56, 0.70, 0.84, 0.96)
    for sy in slat_ys:
        # Roadway wall (-Z)
        bevel_box(m, (-2.64, sy - 0.044, -0.978), (2.64, sy + 0.044, -0.946), 0.004, 'pk_redwood')
        # Short end walls (+/-X)
        for sx in (-1.0, 1.0):
            bevel_box(m, (sx * 2.66 - 0.018, sy - 0.044, -0.95), (sx * 2.66 + 0.018, sy + 0.044, 0.95), 0.004, 'pk_redwood')
            x_r0, x_r1 = (2.05, 2.65) if sx > 0 else (-2.65, -2.05)
            bevel_box(m, (x_r0, sy - 0.044, 0.948), (x_r1, sy + 0.044, 0.978), 0.004, 'pk_redwood')

    # 5. Wide beveled redwood top drink-rail counter shelf along roadway barrier (-Z) & end caps
    bevel_box(m, (-2.69, 1.032, -1.000), (2.69, 1.074, -0.775), 0.007, 'pk_redwood_cap')
    for sx in (-1.0, 1.0):
        bevel_box(m, (sx * 2.62 - 0.080, 1.036, -0.998), (sx * 2.62 + 0.080, 1.072, 0.998), 0.006, 'pk_redwood_cap')
        # Authentic SF SFMTA Shared Spaces roadway-corner yellow safety reflector markers!
        bevel_box(m, (sx * 2.688 - 0.012, 0.36, -0.998), (sx * 2.688 + 0.012, 0.86, -0.952), 0.003, 'pk_reflector')
        bevel_box(m, (sx * 2.58 - 0.055, 0.36, -1.000), (sx * 2.58 + 0.055, 0.86, -0.986), 0.003, 'pk_reflector')

    # 6. Twin galvanized corrugated steel end planters with dark soil & coastal greenery (x = +/-2.34 m)
    _build_parklet_planter(m, px=-2.34, pz_c=0.04, seed_off=1)
    _build_parklet_planter(m, px=2.34,  pz_c=0.04, seed_off=2)

    # 7. Three square Parisian/SF bistro tables + six casually angled slatted chairs inside dining deck
    _build_parklet_table(m, tx=-1.34, tz=-0.06, yaw_deg=3.0)
    _build_parklet_table(m, tx=0.00,  tz=-0.04, yaw_deg=-2.5)
    _build_parklet_table(m, tx=1.34,  tz=-0.07, yaw_deg=4.2)

    _build_parklet_chair(m, cx=-1.74, cz=0.02,  yaw_deg=78.0)
    _build_parklet_chair(m, cx=-0.94, cz=0.14,  yaw_deg=-108.0)
    _build_parklet_chair(m, cx=-0.42, cz=0.06,  yaw_deg=86.0)
    _build_parklet_chair(m, cx=0.43,  cz=0.08,  yaw_deg=-96.0)
    _build_parklet_chair(m, cx=0.92,  cz=0.12,  yaw_deg=102.0)
    _build_parklet_chair(m, cx=1.74,  cz=-0.02, yaw_deg=-84.0)

    # 8. Overhead perimeter & X-crossed steel catenary string-light cables + 14 warm glass Edison bulbs
    corners = [
        Vector((-2.66, 2.58, -0.964)),
        Vector((2.66,  2.58, -0.964)),
        Vector((2.66,  2.58,  0.964)),
        Vector((-2.66, 2.58,  0.964)),
    ]
    spans = [
        (corners[0], corners[1], 0.22, 10, (0.20, 0.40, 0.60, 0.80)),
        (corners[3], corners[2], 0.22, 10, (0.20, 0.40, 0.60, 0.80)),
        (corners[0], corners[3], 0.10, 6,  (0.50,)),
        (corners[1], corners[2], 0.10, 6,  (0.50,)),
        (corners[0], corners[2], 0.26, 10, (0.33, 0.67)),
        (corners[3], corners[1], 0.26, 10, (0.33, 0.67)),
    ]
    bulb_locs = []
    for (p0, p1, sag, segs, bts) in spans:
        pts = catenary_pts(p0, p1, sag, segs)
        sweep(m, pts, [0.006], 4, 'pk_steel', caps=False)
        for bt in bts:
            bp = p0.lerp(p1, bt)
            bp.y -= sag * 4.0 * bt * (1.0 - bt)
            # Short socket drop & Edison glass globe bulb
            lathe(m, [(0.009, 0.0), (0.009, -0.028)], 6, 'pk_steel', at=bp, caps=(True, False))
            b_prof = [(0.008, -0.026), (0.018, -0.044), (0.024, -0.068), (0.017, -0.088), (0.000, -0.095)]
            lathe(m, b_prof, 8, 'pk_bulb', at=bp, caps=(False, False))
            bulb_locs.append([round(bp.x, 3), round(bp.y - 0.065, 3), round(bp.z, 3)])

    return {
        'front': '-Z (roadway barrier wall; +Z open sidewalk dining entry)',
        'lights': bulb_locs[:4],
        'deckTopY': 0.044,
        'skirtBottomY': -0.24,
        'heightM': 2.62,
    }


# ============================================================================ 5. sfAwssHydrant

def _build_hydrant_nozzle(m, at, axis, r_boss, length, cap_paint, has_chain_lug=True):
    """Turned cast-iron hydrant outlet boss, threaded collar, domed pentagon nozzle cap & chain lug."""
    d = Vector(axis).normalized()
    # Cylindrical outlet body + raised bead collar + slight recessed thread neck
    noz_p = [
        (r_boss * 1.12, 0.000), (r_boss * 1.06, 0.018),
        (r_boss * 0.96, 0.028), (r_boss * 0.96, length * 0.62),
        (r_boss * 1.06, length * 0.66), (r_boss * 1.06, length * 0.78),
        (r_boss * 0.90, length * 0.80),
    ]
    lathe(m, noz_p, 16, 'hy_white', at=at, axis=d, caps=(False, True))
    # Subtle brass thread ring
    lathe(m, [(r_boss * 0.93, length * 0.78), (r_boss * 0.93, length * 0.86)], 16, 'hy_brass',
          at=at, axis=d, caps=(False, False))
    # Domed heavy color-accent nozzle cap with perimeter wrench lugs
    cap_p = [
        (r_boss * 1.08, length * 0.82), (r_boss * 1.10, length * 0.96),
        (r_boss * 0.98, length * 1.08), (r_boss * 0.68, length * 1.18),
        (r_boss * 0.34, length * 1.22), (0.000, length * 1.23),
    ]
    lathe(m, cap_p, 16, cap_paint, at=at, axis=d, caps=(True, False))
    # Authentic pentagon wrench nut on nozzle cap center
    nut_pos = Vector(at) + d * (length * 1.18)
    pentanut(m, nut_pos, r_boss * 0.30, 0.024, 'hy_brass', axis=d)
    # Chain attachment eye ring mounted on outer rim of the blue cap (outside the barrel!)
    lug_pos = Vector(at) + d * (length * 0.98) + Vector((0.0, -r_boss * 1.06, 0.0))
    if has_chain_lug:
        lathe(m, [(0.014, -0.008), (0.014, 0.008)], 10, 'hy_chain', at=lug_pos, axis=d, caps=(True, True))
    return lug_pos


def _build_chain(m, p0, p1, outward_dir, bow=0.055, sag=0.045, n_segs=18):
    """Authentic hanging iron hydrant retaining chain routed cleanly OUTSIDE the nozzle barrel
    using a smooth 3D cubic Bezier curve with alternating iron chain-link thickness."""
    p0, p1 = Vector(p0), Vector(p1)
    od = Vector(outward_dir).normalized()
    c1 = p0.lerp(p1, 0.32) + od * bow + Vector((0.0, -sag * 0.65, 0.0))
    c2 = p0.lerp(p1, 0.72) + od * (bow * 1.15) + Vector((0.0, -sag * 1.25, 0.0))
    pts = bez([p0, c1, c2, p1], n_segs)
    radii = [0.0082 if i % 2 == 0 else 0.0044 for i in range(len(pts))]
    sweep(m, pts, radii, 6, 'hy_chain', caps=True)


def build_sf_awss_hydrant(m):
    """Authentic SF 1909-pattern high-pressure white AWSS cast-iron fire hydrant.
    Height 0.88 m, bolted flange base with -0.05 m skirt, 12-flute white enamel barrel,
    cobalt-blue ribbed dome bonnet & nozzle caps, 4.5" front steamer (-Z) + twin 3" chained
    pentagon side nozzles (+/-X), brass pentagon operating stem nut."""
    # 1. Heavy bolted cast-iron base flange + -0.05 m ground skirt (y = -0.05..0.095 m)
    base_p = [
        (0.205, -0.050), (0.205, 0.036), (0.194, 0.052),
        (0.168, 0.062), (0.156, 0.095),
    ]
    lathe(m, base_p, 32, 'hy_white_base', caps=(True, False))
    # 8 raised cast-iron flange anchor hex bolts around base rim
    for k in range(8):
        a = TAU * (k + 0.5) / 8.0
        hexbolt(m, (0.178 * math.cos(a), 0.044, 0.178 * math.sin(a)), 0.011, 0.022, 'hy_chain')

    # 2. Molded lower waist torus + bold 12-flute cast-iron white barrel (y = 0.09..0.635 m)
    lathe(m, [(0.158, 0.092), (0.166, 0.114), (0.146, 0.140)], 32, 'hy_white_base', caps=(False, False))
    lathe(m, [(0.146, 0.136), (0.142, 0.365), (0.137, 0.605)], 48, 'hy_white',
          shape=flutes(12, 0.048), caps=(False, False))
    # Prominent horizontal casting collar band around nozzle zone & upper bolted bonnet flange
    lathe(m, [(0.144, 0.315), (0.154, 0.330), (0.144, 0.345)], 32, 'hy_white', caps=(False, False))
    bonnet_flange = [
        (0.136, 0.600), (0.158, 0.618), (0.174, 0.630),
        (0.174, 0.664), (0.160, 0.676),
    ]
    lathe(m, bonnet_flange, 32, 'hy_white', caps=(False, True))
    # 8 bonnet flange hex bolts cleanly seated on the wide white flange shelf
    for k in range(8):
        a = TAU * (k + 0.5) / 8.0
        hexbolt(m, (0.158 * math.cos(a), 0.666, 0.158 * math.sin(a)), 0.010, 0.022, 'hy_chain')

    # 3. Authentic SF AWSS cobalt-blue bonnet: clean circular seating collar + silky 48-side ribbed dome!
    # Smooth circular base collar sits cleanly INSIDE the 8 flange bolts (ZERO sawtooth overlap!)
    lathe(m, [(0.144, 0.666), (0.144, 0.686), (0.138, 0.692)], 48, 'hy_bonnet', caps=(False, False))
    bonnet_p = [
        (0.138, 0.688), (0.134, 0.712), (0.122, 0.740),
        (0.100, 0.768), (0.074, 0.794), (0.046, 0.812),
    ]
    lathe(m, bonnet_p, 48, 'hy_bonnet', shape=ridges(8, 0.036), caps=(False, True))
    # Stepped stem collar & 5-sided pentagon top operating nut (y = 0.81..0.88 m)
    lathe(m, [(0.052, 0.806), (0.054, 0.828), (0.042, 0.838)], 18, 'hy_bonnet', caps=(False, True))
    pentanut(m, (0.0, 0.834, 0.0), 0.030, 0.046, 'hy_brass', axis=(0, 1, 0))

    # 4. Large 4.5" front steamer nozzle (-Z) + twin 3" side hose nozzles (+/-X, angled 12 deg forward)
    lug_f = _build_hydrant_nozzle(m, (0.0, 0.435, -0.125), (0.0, 0.0, -1.0), 0.072, 0.105, 'hy_bonnet')
    ang_s = math.radians(12.0)
    dir_l = Vector((-math.cos(ang_s), 0.0, -math.sin(ang_s)))
    dir_r = Vector((math.cos(ang_s),  0.0, -math.sin(ang_s)))
    lug_l = _build_hydrant_nozzle(m, (-0.122, 0.490, -0.018), dir_l, 0.052, 0.098, 'hy_bonnet')
    lug_r = _build_hydrant_nozzle(m, (0.122,  0.490, -0.018), dir_r, 0.052, 0.098, 'hy_bonnet')

    # 5. Chain collar lugs tucked under bonnet flange + 3 graceful outward-sweeping retaining chains
    pin_f = Vector((0.088, 0.618, -0.132))
    pin_l = Vector((-0.148, 0.618, -0.078))
    pin_r = Vector((0.148,  0.618, -0.078))
    for pp in (pin_f, pin_l, pin_r):
        lathe(m, [(0.011, -0.010), (0.011, 0.010)], 10, 'hy_chain', at=pp, caps=(True, True))
    _build_chain(m, pin_f, lug_f, outward_dir=(0.45, 0.0, -0.90), bow=0.082, sag=0.048, n_segs=18)
    _build_chain(m, pin_l, lug_l, outward_dir=(-0.82, 0.0, -0.58), bow=0.068, sag=0.042, n_segs=18)
    _build_chain(m, pin_r, lug_r, outward_dir=(0.82,  0.0, -0.58), bow=0.068, sag=0.042, n_segs=18)

    return {
        'front': '-Z (4.5-inch steamer nozzle toward roadway)',
        'heightM': 0.88,
        'skirtBottomY': -0.05,
        'bonnetAccent': 'SF AWSS high-pressure cobalt blue',
    }


# ============================================================================ 6. sfBigbellyBin

def build_sf_bigbelly_bin(m):
    """Authentic SF Bigbelly HC5 dual-stream solar compactor trash & recycling station.
    Total 1.30 x 0.70 x 1.28 m (-0.06 m base skirt), front hopper & recycling slot facing -Z."""
    # 1. Unified heavy dark recessed steel toe-kick plinth + -0.06 m hill seating skirt
    bevel_box(m, (-0.640, -0.060, -0.320), (0.640, 0.088, 0.335), 0.008, 'bb_base')

    # Build twin side-by-side cabinets: Left (x = -0.325, Landfill Compactor) & Right (x = +0.325, Recycling)
    for is_recycle, cx in ((False, -0.325), (True, 0.325)):
        hw, hd = 0.312, 0.335
        # Main beveled sheet-steel cabinet shell (y = 0.085..0.905 m)
        bevel_box(m, (cx - hw, 0.085, -hd), (cx + hw, 0.905, hd), 0.014, 'bb_green')
        # Recessed front service door with crisp perimeter shadow gap (-Z)
        bevel_box(m, (cx - hw + 0.026, 0.118, -hd - 0.010), (cx + hw - 0.026, 0.865, -hd + 0.012), 0.008, 'bb_charcoal')
        # Raised recessed side advertising/graphic frame panels + lower cooling louvers on outer sides
        side_x = cx - hw - 0.006 if not is_recycle else cx + hw + 0.006
        bevel_box(m, (side_x - 0.006, 0.30, -0.23), (side_x + 0.006, 0.82, 0.23), 0.004, 'bb_charcoal')
        for lv in range(4):
            ly = 0.135 + lv * 0.032
            bevel_box(m, (side_x - 0.004, ly - 0.007, -0.16), (side_x + 0.004, ly + 0.007, 0.16), 0.002, 'bb_base')
        # Lower front steel kick bumper strip & stainless T-lock escutcheon
        bevel_box(m, (cx - hw + 0.024, 0.118, -hd - 0.016), (cx + hw - 0.024, 0.185, -hd - 0.002), 0.005, 'bb_base')
        lathe(m, [(0.016, 0.0), (0.014, 0.010)], 8, 'bb_stainless',
              at=(cx + (0.22 if not is_recycle else -0.22), 0.79, -hd - 0.010), axis=(0, 0, -1), caps=(False, True))

        # Upper beveled hopper hood collar (y = 0.895..1.145 m) with color-coded header collar
        collar_paint = 'bb_blue_trim' if is_recycle else 'bb_charcoal'
        bevel_box(m, (cx - hw - 0.006, 0.892, -hd - 0.008), (cx + hw + 0.006, 0.968, hd + 0.006), 0.010, collar_paint)
        # Tapered upper hood body rising higher at rear (+Z = 1.24 m) and sloping gently forward (-Z = 1.14 m)
        # Constructed cleanly from a beveled box + tilted top roof wedge
        bevel_box(m, (cx - hw, 0.962, -hd + 0.005), (cx + hw, 1.142, hd), 0.012, 'bb_green')

        if not is_recycle:
            # LEFT UNIT (LANDFILL COMPACTOR): Slanted recessed pull-down hopper chute door +
            # chunky brushed stainless-steel tubular pull handle + lower stainless foot pedal!
            bevel_box(m, (cx - 0.245, 0.968, -hd - 0.024), (cx + 0.245, 1.122, -hd + 0.014), 0.010, 'bb_charcoal',
                      q=Quaternion((1, 0, 0), math.radians(-16.0)), pivot=(cx, 1.045, -hd))
            # Recessed dark chute shadow bezel around hopper
            bevel_box(m, (cx - 0.258, 0.962, -hd - 0.006), (cx + 0.258, 1.128, -hd + 0.018), 0.006, 'bb_base')
            # Brushed stainless curved U-shaped hopper grab handle mounted on side standoffs!
            h_pts = [
                (cx - 0.165, 1.088, -hd - 0.010),
                (cx - 0.165, 1.088, -hd - 0.064),
                (cx - 0.150, 1.088, -hd - 0.072),
                (cx + 0.150, 1.088, -hd - 0.072),
                (cx + 0.165, 1.088, -hd - 0.064),
                (cx + 0.165, 1.088, -hd - 0.010),
            ]
            sweep(m, h_pts, [0.014], 10, 'bb_stainless', caps=True)
            # Brushed stainless foot pedal protruding cleanly from recessed toe-kick at y = 0.055..0.095 m!
            bevel_box(m, (cx - 0.095, 0.058, -hd - 0.068), (cx + 0.095, 0.094, -hd + 0.020), 0.006, 'bb_stainless',
                      q=Quaternion((1, 0, 0), math.radians(10.0)), pivot=(cx, 0.075, -hd))
        else:
            # RIGHT UNIT (RECYCLING): Recessed dark co-mingled bottle/can circular aperture +
            # slim horizontal paper slot framed in SF recycling cobalt-blue trim!
            bevel_box(m, (cx - 0.250, 0.965, -hd - 0.016), (cx + 0.250, 1.124, -hd + 0.014), 0.008, 'bb_blue_trim')
            # Recessed dark interior cavity behind drop apertures
            bevel_box(m, (cx - 0.220, 0.985, -hd - 0.018), (cx + 0.220, 1.104, -hd - 0.002), 0.005, 'bb_base')
            # Stainless circular bottle-drop collar bezel (left side of recycling hood)
            lathe(m, [(0.058, 0.0), (0.058, 0.018), (0.044, 0.018), (0.044, 0.002)], 16, 'bb_stainless',
                  at=(cx - 0.115, 1.045, -hd - 0.016), axis=(0, 0, -1), caps=(False, False))
            # Stainless horizontal paper-slot bezel (right side of recycling hood)
            bevel_box(m, (cx - 0.015, 1.028, -hd - 0.024), (cx + 0.205, 1.064, -hd - 0.012), 0.004, 'bb_stainless')
            bevel_box(m, (cx - 0.002, 1.036, -hd - 0.026), (cx + 0.192, 1.056, -hd - 0.016), 0.002, 'bb_base')

        # Angled top roof housing & monocrystalline photovoltaic solar panel frame (sloped 14 deg toward -Z!)
        slope_q = Quaternion((1, 0, 0), math.radians(-14.0))
        piv = (cx, 1.195, 0.0)
        # Tapered wedge base supporting the angled solar lid cleanly with zero gap
        wedge_z = (-hd + 0.006, hd - 0.006)
        w_f = [
            m.vert((cx - hw + 0.008, 1.132, wedge_z[0])),
            m.vert((cx + hw - 0.008, 1.132, wedge_z[0])),
            m.vert((cx + hw - 0.008, 1.132, wedge_z[1])),
            m.vert((cx - hw + 0.008, 1.132, wedge_z[1])),
        ]
        w_t = [
            m.vert((cx - hw + 0.010, 1.134, wedge_z[0])),
            m.vert((cx + hw - 0.010, 1.134, wedge_z[0])),
            m.vert((cx + hw - 0.010, 1.258, wedge_z[1])),
            m.vert((cx - hw + 0.010, 1.258, wedge_z[1])),
        ]
        _bridge(m, [w_f, w_t], [(cx, 1.132, 0.0), (cx, 1.196, 0.0)], 'bb_green', closed=True)
        # Overhanging beveled solar bezel hood + glossy dark photovoltaic glass panel
        bevel_box(m, (cx - hw - 0.012, 1.182, -hd - 0.018), (cx + hw + 0.012, 1.216, hd + 0.018),
                  0.009, 'bb_charcoal', q=slope_q, pivot=piv)
        # Inner brushed aluminum solar trim frame & glossy glass photovoltaic solar panel
        bevel_box(m, (cx - hw + 0.032, 1.208, -hd + 0.038), (cx + hw - 0.032, 1.224, hd - 0.038),
                  0.005, 'bb_stainless', q=slope_q, pivot=piv)
        bevel_box(m, (cx - hw + 0.048, 1.216, -hd + 0.052), (cx + hw - 0.048, 1.228, hd - 0.052),
                  0.003, 'bb_solar', q=slope_q, pivot=piv)

    # Center stainless connecting trim strip bridging the two cabinets seamlessly
    bevel_box(m, (-0.016, 0.092, -0.325), (0.016, 1.135, 0.325), 0.004, 'bb_base')

    return {
        'front': '-Z (trash compactor pull handle/foot pedal left, blue recycling slot right)',
        'heightM': 1.28,
        'skirtBottomY': -0.06,
        'streams': ['landfill-solar-compactor', 'recycling-solar-station'],
    }


# ============================================================================ Blender plumbing & UV

def reset():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for col in (bpy.data.meshes, bpy.data.materials, bpy.data.images,
                bpy.data.lights, bpy.data.cameras, bpy.data.worlds, bpy.data.curves):
        for item in list(col):
            if item.users == 0:
                col.remove(item)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.use_denoising = False
    sc.cycles.seed = 0
    sc.cycles.use_animated_seed = False


def select_only(obj):
    for o in bpy.context.scene.objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def to_object(m, name):
    """Build a Blender mesh object; glTF (x, y, z) -> Blender (x, -z, y)."""
    me = bpy.data.meshes.new(name)
    verts = [(p.x, -p.z, p.y) for p in m.v]
    me.from_pydata(verts, [], [list(f) for f in m.f])
    me.update()
    assert len(me.polygons) == len(m.f), f'{name}: {len(me.polygons)} vs {len(m.f)}'
    paints = sorted(set(m.p), key=m.p.index)
    pid = {n: i for i, n in enumerate(paints)}
    attr = me.attributes.new('paint', 'FLOAT', 'FACE')
    attr.data.foreach_set('value', [float(pid[n]) for n in m.p])
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    if hasattr(me, 'set_sharp_from_angle'):
        me.set_sharp_from_angle(angle=SHARP_ANGLE)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj, paints


def unwrap_smart(obj):
    select_only(obj)
    me = obj.data
    uvl = me.uv_layers.new(name='atlas')
    me.uv_layers.active = uvl
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(58.0), island_margin=0.008,
                             area_weight=0.15, correct_aspect=True, scale_to_bounds=False)
    try:
        bpy.ops.uv.pack_islands(rotate=True, margin_method='FRACTION', margin=0.008, shape_method='CONCAVE')
    except TypeError:
        bpy.ops.uv.pack_islands(rotate=True, margin=0.008)
    bpy.ops.object.mode_set(mode='OBJECT')
    # Re-fetch UV layer after leaving EDIT mode (Blender 5.x invalidates prior RNA layer pointers)
    uvl = obj.data.uv_layers['atlas']
    for d in uvl.data:
        u = d.uv.x if math.isfinite(d.uv.x) else 0.5
        v = d.uv.y if math.isfinite(d.uv.y) else 0.5
        d.uv = (max(0.001, min(0.999, u)), max(0.001, min(0.999, v)))


def upsample_2x(a):
    """Fast deterministic bilinear 2x upsample (2048x2048 -> 4096x4096, float32)."""
    h, w = a.shape
    out = np.empty((h * 2, w * 2), dtype=np.float32)
    a_r = np.pad(a, ((0, 1), (0, 1)), mode='edge')
    out[0::2, 0::2] = a
    out[0::2, 1::2] = 0.5 * (a_r[:-1, :-1] + a_r[:-1, 1:])
    out[1::2, 0::2] = 0.5 * (a_r[:-1, :-1] + a_r[1:, :-1])
    out[1::2, 1::2] = 0.25 * (a_r[:-1, :-1] + a_r[:-1, 1:] + a_r[1:, :-1] + a_r[1:, 1:])
    return out


def bake_channels(obj, res4k, res2k, ground_z=0.0, ao_dist=0.40, bevel_r=0.008):
    """Cycles 4K bake of coverage, paint id, glTF object pos, and glTF normal natively at
    res4k (4096x4096), plus smooth AO & bevel edge masks at res2k (2048x2048) upsampled to 4K."""
    sc = bpy.context.scene
    me = obj.data
    gm = bpy.data.meshes.new('_ground')
    gm.from_pydata([(-20.0, -20.0, ground_z), (20.0, -20.0, ground_z),
                    (20.0, 20.0, ground_z), (-20.0, 20.0, ground_z)], [], [[0, 1, 2, 3]])
    go = bpy.data.objects.new('_ground', gm)
    sc.collection.objects.link(go)

    xs = [v.co for v in me.vertices]
    mn = Vector((min(c.x for c in xs), min(c.y for c in xs), min(c.z for c in xs))) - Vector((0.02, 0.02, 0.02))
    mx = Vector((max(c.x for c in xs), max(c.y for c in xs), max(c.z for c in xs))) + Vector((0.02, 0.02, 0.02))
    size = mx - mn

    mat = bpy.data.materials.new('_bake')
    nt = mat.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new('ShaderNodeOutputMaterial')
    em = N.new('ShaderNodeEmission')
    em.inputs['Strength'].default_value = 1.0
    L.new(em.outputs[0], out.inputs[0])

    tex = N.new('ShaderNodeTexImage')
    img4k = bpy.data.images.new('_target4k', res4k, res4k, alpha=False, float_buffer=True)
    img4k.colorspace_settings.name = 'Non-Color'
    img2k = bpy.data.images.new('_target2k', res2k, res2k, alpha=False, float_buffer=True)
    img2k.colorspace_settings.name = 'Non-Color'
    tex.image = img4k
    N.active = tex

    attr = N.new('ShaderNodeAttribute')
    attr.attribute_type = 'GEOMETRY'
    attr.attribute_name = 'paint'
    div = N.new('ShaderNodeMath')
    div.operation = 'DIVIDE'
    div.inputs[1].default_value = 64.0
    L.new(attr.outputs['Fac'], div.inputs[0])

    geom = N.new('ShaderNodeNewGeometry')
    p_sub = N.new('ShaderNodeVectorMath')
    p_sub.operation = 'SUBTRACT'
    p_sub.inputs[1].default_value = mn
    p_div = N.new('ShaderNodeVectorMath')
    p_div.operation = 'DIVIDE'
    p_div.inputs[1].default_value = size
    L.new(geom.outputs['Position'], p_sub.inputs[0])
    L.new(p_sub.outputs['Vector'], p_div.inputs[0])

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
    ao.inputs['Distance'].default_value = ao_dist

    bev = N.new('ShaderNodeBevel')
    bev.samples = 8
    bev.inputs['Radius'].default_value = bevel_r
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
    sc.render.bake.margin_type = 'EXTEND'
    sc.render.bake.use_clear = True

    def run_pass(sock, samples, target_img, res, margin, channels=3):
        tex.image = target_img
        N.active = tex
        for lnk in list(em.inputs['Color'].links):
            L.remove(lnk)
        L.new(sock, em.inputs['Color'])
        sc.cycles.samples = samples
        sc.render.bake.margin = margin
        bpy.ops.object.bake(type='EMIT', margin=margin, margin_type='EXTEND', use_clear=True)
        px = np.empty(res * res * 4, dtype=np.float32)
        target_img.pixels.foreach_get(px)
        arr = px.reshape(res, res, 4)
        return arr[:, :, 0].copy() if channels == 1 else arr[:, :, :3].copy()

    cov4 = run_pass(cov.outputs[0], 1, img4k, res4k, BAKE_MARGIN_4K, channels=1)
    id4 = run_pass(div.outputs[0], 1, img4k, res4k, BAKE_MARGIN_4K, channels=1)
    pos4 = run_pass(p_div.outputs['Vector'], 1, img4k, res4k, BAKE_MARGIN_4K, channels=3)
    nrm4 = run_pass(n_add.outputs['Vector'], 1, img4k, res4k, BAKE_MARGIN_4K, channels=3)
    ao2 = run_pass(ao.outputs['AO'], 16, img2k, res2k, BAKE_MARGIN_2K, channels=1)
    edge2 = run_pass(sub.outputs[0], 12, img2k, res2k, BAKE_MARGIN_2K, channels=1)

    bpy.data.objects.remove(go, do_unlink=True)
    bpy.data.meshes.remove(gm)
    me.materials.clear()
    bpy.data.materials.remove(mat)
    bpy.data.images.remove(img4k)
    bpy.data.images.remove(img2k)

    mn_a = np.array(mn, dtype=np.float32)
    sz_a = np.array(size, dtype=np.float32)
    pos4 *= sz_a[None, None, :]
    pos4 += mn_a[None, None, :]
    P = np.empty_like(pos4)
    P[:, :, 0] = pos4[:, :, 0]
    P[:, :, 1] = pos4[:, :, 2]
    P[:, :, 2] = -pos4[:, :, 1]
    del pos4

    nrm4 *= 2.0
    nrm4 -= 1.0
    Nn = np.empty_like(nrm4)
    Nn[:, :, 0] = nrm4[:, :, 0]
    Nn[:, :, 1] = nrm4[:, :, 2]
    Nn[:, :, 2] = -nrm4[:, :, 1]
    del nrm4
    Nn /= np.maximum(np.linalg.norm(Nn, axis=-1, keepdims=True), 1e-6)

    pid = np.rint(id4 * 64.0).astype(np.int16)
    del id4
    cover = cov4 > 0.5
    del cov4

    ao4 = np.clip(upsample_2x(ao2) if res2k * 2 == res4k else ao2, 0.0, 1.0)
    edge4 = np.clip(upsample_2x(edge2) if res2k * 2 == res4k else edge2, 0.0, 1.0)
    del ao2, edge2
    return cover, pid, P, Nn, ao4, edge4


# ============================================================================ 4K PBR weathering & bespoke SF art

def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.uint64) * np.uint64(0x9E3779B1)) ^ (iy.astype(np.uint64) * np.uint64(0x85EBCA77)) \
        ^ (iz.astype(np.uint64) * np.uint64(0xC2B2AE3D)) ^ np.uint64(seed)
    h ^= h >> np.uint64(15)
    h *= np.uint64(0x2C1B3C6D)
    h ^= h >> np.uint64(12)
    h *= np.uint64(0x297A2D39)
    h ^= h >> np.uint64(15)
    return (h & np.uint64(0xFFFFFF)).astype(np.float32) * np.float32(1.0 / 0xFFFFFF)


def vnoise(P, seed):
    Pi = np.floor(P)
    f = (P - Pi).astype(np.float32)
    f = f * f * (np.float32(3.0) - np.float32(2.0) * f)
    Pi = Pi.astype(np.int64)
    out = np.zeros(len(P), dtype=np.float32)
    for dx in (0, 1):
        wx = f[:, 0] if dx else (np.float32(1.0) - f[:, 0])
        for dy in (0, 1):
            wxy = wx * (f[:, 1] if dy else (np.float32(1.0) - f[:, 1]))
            for dz in (0, 1):
                w = wxy * (f[:, 2] if dz else (np.float32(1.0) - f[:, 2]))
                out += _hash(Pi[:, 0] + dx, Pi[:, 1] + dy, Pi[:, 2] + dz, seed) * w
    return out


def fbm(P, seed, octaves=4):
    tot = np.zeros(len(P), dtype=np.float32)
    amp, norm = np.float32(1.0), np.float32(0.0)
    for o in range(octaves):
        tot += vnoise(P * np.float32(2.0 ** o), seed + o * 1013) * amp
        norm += amp
        amp *= np.float32(0.5)
    return tot / norm


def ss(e0, e1, x):
    t = np.clip((x - np.float32(e0)) / np.float32(e1 - e0), np.float32(0.0), np.float32(1.0))
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


# Compact 5x7 uppercase bitmap glyphs (each row = 5 bits MSB->LSB) for razor-sharp 4K SF signage
_FONT_5X7 = {
    'A': (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    'B': (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    'C': (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    'D': (0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E),
    'E': (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    'F': (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    'G': (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    'H': (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    'I': (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    'K': (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    'L': (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    'M': (0x11, 0x1B, 0x15, 0x11, 0x11, 0x11, 0x11),
    'N': (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    'O': (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    'P': (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    'R': (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    'S': (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    'T': (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    'U': (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    'V': (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    'W': (0x11, 0x11, 0x11, 0x11, 0x15, 0x1B, 0x11),
    'Y': (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    ' ': (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
}


def stamp_text(u, v, text, u0, v0, u1, v1):
    """Vectorized 5x7 crisp text mask over normalized coords (u: left->right, v: bottom->top)."""
    inside = (u >= np.float32(u0)) & (u < np.float32(u1)) & (v >= np.float32(v0)) & (v < np.float32(v1))
    out = np.zeros(len(u), dtype=bool)
    if not inside.any():
        return out
    ui = u[inside]
    vi = v[inside]
    n_ch = len(text)
    total_cols = n_ch * 6 - 1
    col = np.floor((ui - np.float32(u0)) / np.float32(u1 - u0) * np.float32(total_cols)).astype(np.int32)
    row = np.floor((np.float32(v1) - vi) / np.float32(v1 - v0) * np.float32(7.0)).astype(np.int32)
    ch_idx = col // 6
    ch_col = col % 6
    hit = np.zeros(len(ui), dtype=bool)
    valid = (ch_col < 5) & (row >= 0) & (row < 7) & (ch_idx >= 0) & (ch_idx < n_ch)
    if valid.any():
        rows_lut = np.zeros((n_ch, 7), dtype=np.int32)
        for ci, ch in enumerate(text):
            g = _FONT_5X7.get(ch, _FONT_5X7[' '])
            for ri in range(7):
                rows_lut[ci, ri] = g[ri]
        bits = rows_lut[ch_idx[valid], row[valid]]
        hit[valid] = ((bits >> (4 - ch_col[valid])) & 1) != 0
    out[inside] = hit
    return out


def weather(kind, paints, cover, pid, P, N, ao, edge):
    """Strip-processed native 4K PBR weathering synthesis with authentic SF surface physics:
    HDPE molded polymer scuffing, downward bolt rust streaks, 4K backlit SF civic kiosk posters,
    redwood plank variation & grain, galvanized zinc spangle, brushed stainless, and monocrystalline
    photovoltaic wafer grid."""
    H, W = pid.shape
    seed = zlib.crc32(f'sf-vlog-{kind}-v1-4k'.encode())
    dust = lin_hex('#696157')
    rust_col = lin_hex('#713a1d')
    sun_leaf = lin_hex('#5e7d45')
    chalk_scuff = lin_hex('#9ba0a5')
    cream_ink = lin_hex('#dcd8cc')
    luma_w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

    col = np.zeros((H, W, 3), dtype=np.float32)
    rough = np.full((H, W), 0.70, dtype=np.float32)
    metal = np.zeros((H, W), dtype=np.float32)
    height = np.zeros((H, W), dtype=np.float32)
    ao_out = ao.copy()

    bright_ids = {paints.index(b) for b in ('gw_beacon', 'kiosk_poster', 'pk_bulb', 'pk_reflector') if b in paints}
    paint_lin = {name: lin_hex(PAINTS[name]['c']) for name in paints}
    wear_lin = {name: lin_hex(PAINTS[name].get('wear_col', '#909496')) for name in paints}

    # Precompute colors for custom 4K artwork overlays
    p1_sky_top = lin_hex('#1d445c')
    p1_sky_bot = lin_hex('#d68b52')
    p1_bridge = lin_hex('#b53d28')
    p1_water = lin_hex('#1b3346')
    p1_paper = lin_hex('#dfd9cb')

    p2_bg = lin_hex('#e2dac8')
    p2_arch = lin_hex('#2a4d3a')
    p2_sun = lin_hex('#d68c32')
    p2_accent = lin_hex('#a6452c')

    p3_bg = lin_hex('#192840')
    p3_gold = lin_hex('#d49e3a')
    p3_red = lin_hex('#b83c2a')
    p3_cream = lin_hex('#e0d8c6')

    solar_bus = lin_hex('#a5b0bc')
    solar_gap = lin_hex('#080d16')

    for y0 in range(0, H, STRIP_H):
        y1 = min(H, y0 + STRIP_H)
        sh = y1 - y0
        Pf = P[y0:y1].reshape(-1, 3)
        Nf = N[y0:y1].reshape(-1, 3)
        aof = ao[y0:y1].ravel()
        edgef = edge[y0:y1].ravel()
        pidf = pid[y0:y1].ravel()
        n_pix = len(pidf)

        y = Pf[:, 1]
        up = np.clip(Nf[:, 1], np.float32(0.0), np.float32(1.0))
        n1 = fbm(Pf * np.float32(3.4), seed + 1, 3)
        n2 = fbm(Pf * np.float32(11.5), seed + 2, 3)
        n3 = fbm(Pf * np.array([28.0, 1.8, 28.0], dtype=np.float32), seed + 3, 2)
        n4 = fbm(Pf * np.float32(24.0), seed + 4, 2)
        n5 = vnoise(Pf * np.float32(1.7), seed + 5)
        grain_4k = vnoise(Pf * np.float32(140.0), seed + 6)

        em = np.clip(edgef * np.float32(6.5), np.float32(0.0), np.float32(1.0))
        convex = em * ss(0.46, 0.88, aof)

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

            # 4K cast-iron sand-casting micro-pebble grain
            if p.get('cast_grain'):
                cg = grain_4k[s] - np.float32(0.5)
                c *= (np.float32(1.0) + cg * np.float32(0.08))[:, None]
                r += cg * np.float32(0.06)
                ht += cg * np.float32(0.008)

            # 4K rotational-molded HDPE fine micro-pebble stipple, realistic corner scuffs & lid sorting decal
            if p.get('hdpe'):
                stip = grain_4k[s] - np.float32(0.5)
                r += stip * np.float32(0.08)
                ht += stip * np.float32(0.006)
                # Subtle realistic fine-grained curbside abrasion & lower rub scuffs (NO blurry zebra stripes!)
                low_rub = ss(0.18, 0.34, y[s]) * (np.float32(1.0) - ss(0.54, 0.72, y[s])) * (np.float32(1.0) - up[s])
                fine_sc = fbm(Pf[s] * np.array([26.0, 34.0, 26.0], dtype=np.float32), seed + 19, 3)
                scuff = (low_rub * ss(0.56, 0.82, fine_sc) * np.float32(0.16) + convex[s] * ss(0.45, 0.75, n4[s]) * np.float32(0.22))
                c = c + (chalk_scuff - c) * scuff[:, None]
                r = r + (np.float32(0.76) - r) * scuff
                ht -= scuff * np.float32(0.004)
                # Crisp white SF instructional sorting label block on top of each lid & refined molded emblem
                bid = p.get('bin_id', 0)
                bx_c = np.float32(-0.62 if bid == 0 else (0.04 if bid == 1 else 0.63))
                lx = Pf[s, 0] - bx_c
                lz = Pf[s, 2]
                if p.get('is_lid'):
                    on_top = up[s] > np.float32(0.75)
                    # Authentic framed Recology-style lid sorting decal (header + 3 pictogram boxes)
                    in_lbl = on_top & (np.abs(lx) < np.float32(0.145)) & (np.abs(lz + np.float32(0.015)) < np.float32(0.115))
                    in_border = in_lbl & ((np.abs(lx) > np.float32(0.132)) | (np.abs(lz + np.float32(0.015)) > np.float32(0.102)))
                    in_hdr = on_top & (np.abs(lx) < np.float32(0.12)) & (lz > np.float32(-0.098)) & (lz < np.float32(-0.068))
                    # 3 small crisp pictogram squares along bottom row of lid decal
                    px_mod = np.abs(lx)
                    in_icons = on_top & (lz > np.float32(-0.045)) & (lz < np.float32(0.068)) & (
                        (np.abs(lx + np.float32(0.080)) < np.float32(0.028)) |
                        (np.abs(lx) < np.float32(0.028)) |
                        (np.abs(lx - np.float32(0.080)) < np.float32(0.028))
                    )
                    decal = (in_border | in_hdr | in_icons).astype(np.float32) * np.float32(0.72)
                    c = c + (cream_ink - c) * decal[:, None]
                    r = r + (np.float32(0.42) - r) * decal
                else:
                    # Subtle crisp molded horizontal SF stream text badge centered below rim (-lx = left->right on -Z front!)
                    on_front = Nf[s, 2] < np.float32(-0.78)
                    y_em = np.float32(0.84 if bid == 0 else 0.75)
                    lbl_txt = 'RECYCLE' if bid == 0 else ('COMPOST' if bid == 1 else 'LANDFILL')
                    txt_m = on_front & stamp_text(-lx, y[s], lbl_txt, -0.115, y_em - 0.017, 0.115, y_em + 0.017)
                    em_m = txt_m.astype(np.float32) * np.float32(0.68)
                    c = c + (cream_ink - c) * em_m[:, None]
                    ht += em_m * np.float32(0.005)

            # 4K Gamewell front door crisp dark-crimson embossed "FIRE ALARM / PULL DOWN" INSIDE white enamel plate!
            if p.get('gw_plaque'):
                on_front = (Nf[s, 2] < np.float32(-0.78)) & (np.abs(Pf[s, 0]) < np.float32(0.064))
                in_plaque = on_front & (y[s] > np.float32(1.360)) & (y[s] < np.float32(1.434))
                # Fine border hairline + crisp cast lettering (-x = left->right on -Z front!)
                bdr = in_plaque & ((np.abs(Pf[s, 0]) > np.float32(0.056)) | (y[s] < np.float32(1.367)) | (y[s] > np.float32(1.427)))
                t1 = in_plaque & stamp_text(-Pf[s, 0], y[s], 'FIRE ALARM', -0.048, 1.402, 0.048, 1.420)
                t2 = in_plaque & stamp_text(-Pf[s, 0], y[s], 'PULL DOWN', -0.044, 1.376, 0.044, 1.393)
                ink = (bdr | t1 | t2).astype(np.float32) * np.float32(0.88)
                c = c + (lin_hex('#7c1914') - c) * ink[:, None]
                ht += ink * np.float32(0.009)

            # 4K Gamewell ribbed amber-red beacon glass internal prism glow gradient
            if p.get('beacon_glass'):
                g_mid = np.float32(1.0) - ((y[s] - np.float32(1.860)) / np.float32(0.125)) ** 2
                ang_b = np.arctan2(Pf[s, 2], Pf[s, 0])
                prism = np.sin(ang_b * np.float32(16.0)) * np.float32(0.5) + np.float32(0.5)
                amber_hi = lin_hex('#e05014')
                ruby_dk = lin_hex('#631106')
                c = ruby_dk[None, :] * (np.float32(1.0) - prism[:, None]) + c * prism[:, None]
                c = c + (amber_hi - c) * (np.clip(g_mid, 0.0, 1.0) * np.float32(0.55))[:, None]
                ht += prism * np.float32(0.012)

            # 4K JCDecaux 3 curved backlit museum-grade SF civic/cultural exhibition poster bays!
            if p.get('kiosk_bay'):
                ang = np.arctan2(Pf[s, 2], Pf[s, 0])  # -pi/2 = front (-Z)
                rel = (ang + np.float32(math.pi * 0.5 + math.pi / 3.0)) % np.float32(TAU)
                bay_idx = np.floor(rel / np.float32(TAU / 3.0)).astype(np.int32)
                bu = (rel % np.float32(TAU / 3.0)) / np.float32(TAU / 3.0)
                bv = np.clip((y[s] - np.float32(0.56)) / np.float32(2.04), np.float32(0.0), np.float32(1.0))

                in_art = (bu > np.float32(0.09)) & (bu < np.float32(0.91)) & (bv > np.float32(0.04)) & (bv < np.float32(0.96))
                au = np.clip((bu - np.float32(0.09)) / np.float32(0.82), np.float32(0.0), np.float32(1.0))
                av = np.clip((bv - np.float32(0.04)) / np.float32(0.92), np.float32(0.0), np.float32(1.0))

                # Bay 0 (-Z Front): Museum-grade SF Golden Gate Twilight Exhibition Poster
                sky0 = p1_sky_bot[None, :] * (np.float32(1.0) - ss(0.28, 0.92, av)[:, None]) + p1_sky_top[None, :] * ss(0.28, 0.92, av)[:, None]
                sun_d0 = np.hypot((au - np.float32(0.62)) * np.float32(0.85), av - np.float32(0.62))
                c0 = np.where((sun_d0 < np.float32(0.115))[:, None], p3_gold[None, :], sky0)
                # Layered coastal Marin Headlands rolling hills silhouette behind bridge
                hill1 = av < (np.float32(0.32) + np.float32(0.085) * np.exp(-((au - np.float32(0.18)) / np.float32(0.24)) ** 2) + np.float32(0.060) * np.exp(-((au - np.float32(0.82)) / np.float32(0.22)) ** 2))
                c0 = np.where(hill1[:, None], lin_hex('#2e434e')[None, :], c0)
                # Bay water + shimmering golden sun reflection ripples
                in_water0 = av < np.float32(0.29)
                shimmer0 = in_water0 & (np.abs(au - np.float32(0.62)) < (np.float32(0.12) * (np.float32(0.35) + av))) & (np.sin(av * np.float32(210.0)) > np.float32(0.2))
                c0 = np.where(in_water0[:, None], p1_water[None, :], c0)
                c0 = np.where(shimmer0[:, None], p1_sky_bot[None, :], c0)
                # Art-Deco Golden Gate twin towers (stepped twin legs + 4 horizontal cross-struts!)
                t1_legs = ((np.abs(au - np.float32(0.275)) < np.float32(0.015)) | (np.abs(au - np.float32(0.345)) < np.float32(0.015))) & (av > np.float32(0.24)) & (av < np.float32(0.75))
                t1_bars = (np.abs(au - np.float32(0.310)) < np.float32(0.042)) & (
                    (np.abs(av - np.float32(0.73)) < np.float32(0.011)) | (np.abs(av - np.float32(0.62)) < np.float32(0.010)) |
                    (np.abs(av - np.float32(0.51)) < np.float32(0.010)) | (np.abs(av - np.float32(0.41)) < np.float32(0.010))
                )
                t2_legs = ((np.abs(au - np.float32(0.725)) < np.float32(0.011)) | (np.abs(au - np.float32(0.775)) < np.float32(0.011))) & (av > np.float32(0.26)) & (av < np.float32(0.63))
                t2_bars = (np.abs(au - np.float32(0.750)) < np.float32(0.030)) & (
                    (np.abs(av - np.float32(0.61)) < np.float32(0.008)) | (np.abs(av - np.float32(0.51)) < np.float32(0.008)) |
                    (np.abs(av - np.float32(0.42)) < np.float32(0.008))
                )
                deck0 = (np.abs(av - np.float32(0.365)) < np.float32(0.014))
                # Sweeping main parabolic suspension cable (center span + side backstays) + fine vertical suspenders
                cab_y = np.where(au < np.float32(0.31), np.float32(0.365) + np.float32(0.38) * np.clip(au / np.float32(0.31), 0.0, 1.0) ** 1.6,
                        np.where(au <= np.float32(0.75), np.float32(0.395) + np.float32(0.345) * ((au - np.float32(0.54)) / np.float32(0.23)) ** 2,
                                 np.float32(0.365) + np.float32(0.26) * np.clip((np.float32(1.0) - au) / np.float32(0.25), 0.0, 1.0) ** 1.5))
                cab0 = np.abs(av - cab_y) < np.float32(0.009)
                susp0 = (av > np.float32(0.365)) & (av < cab_y) & (np.abs((au * np.float32(22.0) - np.floor(au * np.float32(22.0))) - np.float32(0.5)) < np.float32(0.06))
                c0 = np.where((t1_legs | t1_bars | t2_legs | t2_bars | deck0 | cab0 | susp0)[:, None], p1_bridge[None, :], c0)
                # Refined crisp editorial poster typography (1 - au runs left->right on outside of cylinder!)
                au_lr = np.float32(1.0) - au
                t_rule0 = (np.abs(av - np.float32(0.840)) < np.float32(0.003)) & (au > np.float32(0.08)) & (au < np.float32(0.92))
                t_line1 = stamp_text(au_lr, av, 'SAN FRANCISCO', 0.09, 0.892, 0.91, 0.932)
                t_line2 = stamp_text(au_lr, av, 'GOLDEN GATE ARTS', 0.14, 0.854, 0.86, 0.878)
                f_line0 = stamp_text(au_lr, av, 'BAY AREA CIVIC MUSEUM', 0.12, 0.068, 0.88, 0.098)
                c0 = np.where((t_rule0 | t_line1 | t_line2 | f_line0)[:, None], p1_paper[None, :], c0)

                # Bay 1: SF Botanical Conservatory Exhibition Poster (glasshouse dome + botanical arch)
                c1 = np.broadcast_to(p2_bg, (cnt, 3)).copy()
                arch_d = np.hypot((au - np.float32(0.50)) * np.float32(1.05), np.maximum(av - np.float32(0.46), np.float32(0.0)))
                in_arch = (arch_d < np.float32(0.36)) & (av > np.float32(0.17))
                c1 = np.where(in_arch[:, None], p2_arch[None, :], c1)
                sun1 = np.hypot((au - np.float32(0.50)) * np.float32(0.90), av - np.float32(0.58)) < np.float32(0.125)
                c1 = np.where(sun1[:, None], p2_sun[None, :], c1)
                dome1 = (np.hypot((au - np.float32(0.50)) * np.float32(1.1), (av - np.float32(0.32)) * np.float32(1.1)) < np.float32(0.22)) & (av > np.float32(0.32))
                wing1 = (np.abs(au - np.float32(0.50)) < np.float32(0.32)) & (av > np.float32(0.22)) & (av <= np.float32(0.32))
                rib1 = (dome1 | wing1) & ((np.abs((au * np.float32(18.0) - np.floor(au * np.float32(18.0))) - np.float32(0.5)) < np.float32(0.08)) | (np.abs(av - np.float32(0.32)) < np.float32(0.008)))
                c1 = np.where((dome1 | wing1)[:, None], p1_paper[None, :] * np.float32(0.88), c1)
                c1 = np.where(rib1[:, None], p2_arch[None, :], c1)
                band1 = (av > np.float32(0.17)) & (av < np.float32(0.22)) & (au > np.float32(0.14)) & (au < np.float32(0.86))
                c1 = np.where(band1[:, None], p2_accent[None, :], c1)
                hdr1 = stamp_text(au_lr, av, 'CONSERVATORY', 0.11, 0.888, 0.89, 0.928)
                hdr1b = stamp_text(au_lr, av, 'GOLDEN GATE PARK', 0.16, 0.848, 0.84, 0.872)
                c1 = np.where((hdr1 | hdr1b)[:, None], p2_arch[None, :], c1)

                # Bay 2: SF Symphony & Jazz Modernist Concert Poster
                c2 = np.broadcast_to(p3_bg, (cnt, 3)).copy()
                ring2 = (np.hypot((au - np.float32(0.45)) * np.float32(0.92), av - np.float32(0.52)) < np.float32(0.28))
                c2 = np.where(ring2[:, None], p3_gold[None, :], c2)
                ring2b = (np.hypot((au - np.float32(0.58)) * np.float32(0.92), av - np.float32(0.40)) < np.float32(0.18))
                c2 = np.where(ring2b[:, None], p3_red[None, :], c2)
                strings2 = (np.abs((au - av * np.float32(0.75)) * np.float32(16.0) - np.rint((au - av * np.float32(0.75)) * np.float32(16.0))) < np.float32(0.045)) & (av > np.float32(0.16)) & (av < np.float32(0.82))
                c2 = np.where(strings2[:, None], p3_cream[None, :] * np.float32(0.85), c2)
                hdr2 = stamp_text(au_lr, av, 'SF SYMPHONY', 0.12, 0.888, 0.88, 0.928)
                ftr2 = stamp_text(au_lr, av, 'CIVIC CENTER HALL', 0.14, 0.070, 0.86, 0.098)
                c2 = np.where((hdr2 | ftr2)[:, None], p3_cream[None, :], c2)

                poster = np.where((bay_idx == 0)[:, None], c0, np.where((bay_idx == 1)[:, None], c1, c2))
                c = np.where(in_art[:, None], poster, p1_paper[None, :] * np.float32(0.84))
                edge_sh = ss(0.04, 0.13, bu) * ss(0.04, 0.13, np.float32(1.0) - bu) * ss(0.02, 0.09, bv) * ss(0.02, 0.09, np.float32(1.0) - bv)
                c *= (np.float32(0.72) + np.float32(0.28) * edge_sh)[:, None]
                r = np.full(cnt, 0.08, dtype=np.float32) + n3[s] * np.float32(0.03)

            # 4K weathered redwood timber grain & per-plank tonal variation on parklet
            if p.get('wood'):
                wg = fbm(Pf[s] * np.array([3.5, 42.0, 42.0], dtype=np.float32), seed + 41, 3)
                if p.get('redwood_plank'):
                    plank_id = np.floor(Pf[s, 2] * np.float32(6.3)) + np.floor(Pf[s, 1] * np.float32(7.1)) * np.float32(17.0)
                    p_var = np.sin(plank_id * np.float32(12.9898)) * np.float32(43758.5453)
                    p_var = p_var - np.floor(p_var)
                    # Natural coastal redwood tone variation (warm cedar to weathered silver-brown)
                    silver = lin_hex('#7e756a')
                    c *= (np.float32(0.82) + np.float32(0.34) * p_var)[:, None]
                    c = c + (silver - c) * (up[s] * np.float32(0.28) * (np.float32(0.4) + np.float32(0.6) * p_var))[:, None]
                c *= (np.float32(0.80) + np.float32(0.38) * wg)[:, None]
                r += (np.float32(0.5) - wg) * np.float32(0.14)
                ht += (wg - np.float32(0.5)) * np.float32(0.016)

            # 4K crystalline galvanized zinc spangle pattern on parklet planters
            if p.get('galv'):
                spangle = vnoise(Pf[s] * np.float32(55.0), seed + 61)
                spangle2 = vnoise(Pf[s] * np.float32(110.0), seed + 62)
                sp = np.where(spangle > np.float32(0.5), spangle2, np.float32(1.0) - spangle2)
                c *= (np.float32(0.88) + np.float32(0.24) * sp)[:, None]
                r += (sp - np.float32(0.5)) * np.float32(0.14)
                ht += (sp - np.float32(0.5)) * np.float32(0.005)

            # 4K brushed stainless steel directional grain on Bigbelly handle & pedal
            if p.get('brushed'):
                bg = fbm(Pf[s] * np.array([8.0, 140.0, 140.0], dtype=np.float32), seed + 71, 2)
                c *= (np.float32(0.90) + np.float32(0.20) * bg)[:, None]
                r += (np.float32(0.5) - bg) * np.float32(0.10)
                ht += (bg - np.float32(0.5)) * np.float32(0.004)

            # 4K monocrystalline photovoltaic solar panel wafer grid & silver busbars on Bigbelly roof!
            if p.get('solar'):
                # Local cell coords on left (-0.325) or right (+0.325) solar panel
                sx_local = np.where(Pf[s, 0] < np.float32(0.0), Pf[s, 0] + np.float32(0.325), Pf[s, 0] - np.float32(0.325))
                sz_local = Pf[s, 2]
                # 4 columns x 6 rows of monocrystalline cells
                cu = (sx_local + np.float32(0.264)) / np.float32(0.528) * np.float32(4.0)
                cv = (sz_local + np.float32(0.283)) / np.float32(0.566) * np.float32(6.0)
                fu = np.abs((cu - np.floor(cu)) - np.float32(0.5))
                fv = np.abs((cv - np.floor(cv)) - np.float32(0.5))
                # Dark cell spacing grid + clipped octagonal diamond corners + fine silver busbars
                cell_gap = (fu > np.float32(0.455)) | (fv > np.float32(0.455)) | ((fu + fv) > np.float32(0.84))
                busbar = (~cell_gap) & ((np.abs(fu - np.float32(0.22)) < np.float32(0.016)) | (np.abs((cv * np.float32(5.0) - np.floor(cv * np.float32(5.0))) - np.float32(0.5)) < np.float32(0.045)))
                c = np.where(cell_gap[:, None], solar_gap[None, :], c)
                c = np.where(busbar[:, None], solar_bus[None, :], c)
                mt = np.where(busbar, np.float32(0.75), mt)
                ht -= cell_gap.astype(np.float32) * np.float32(0.008)

            # 4K Bigbelly authentic framed SF dual-stream civic signage panels & green LED status dot!
            if p.get('bb_panel'):
                on_front = Nf[s, 2] < np.float32(-0.78)
                # Left cabinet = Landfill Compactor (x center -0.325), Right cabinet = Recycling (x center +0.325)
                lx_l = Pf[s, 0] + np.float32(0.325)
                lx_r = Pf[s, 0] - np.float32(0.325)
                in_card_l = on_front & (np.abs(lx_l) < np.float32(0.205)) & (y[s] > np.float32(0.30)) & (y[s] < np.float32(0.76))
                in_card_r = on_front & (np.abs(lx_r) < np.float32(0.205)) & (y[s] > np.float32(0.30)) & (y[s] < np.float32(0.76))
                slate_bg = lin_hex('#1d2327')
                blue_hdr = lin_hex('#215d98')
                green_hdr = lin_hex('#264a38')
                # Subtle recessed dark card frame with crisp hairline border
                c = np.where((in_card_l | in_card_r)[:, None], slate_bg[None, :], c)
                bdr_l = in_card_l & ((np.abs(lx_l) > np.float32(0.194)) | (y[s] < np.float32(0.312)) | (y[s] > np.float32(0.748)))
                bdr_r = in_card_r & ((np.abs(lx_r) > np.float32(0.194)) | (y[s] < np.float32(0.312)) | (y[s] > np.float32(0.748)))
                c = np.where((bdr_l | bdr_r)[:, None], lin_hex('#4d555c')[None, :], c)
                # Color-coded civic stream header banners inside each signage panel
                hdr_band_l = in_card_l & (y[s] > np.float32(0.645)) & (y[s] < np.float32(0.742)) & (np.abs(lx_l) < np.float32(0.190))
                hdr_band_r = in_card_r & (y[s] > np.float32(0.645)) & (y[s] < np.float32(0.742)) & (np.abs(lx_r) < np.float32(0.190))
                c = np.where(hdr_band_l[:, None], green_hdr[None, :], c)
                c = np.where(hdr_band_r[:, None], blue_hdr[None, :], c)
                # Crisp 4K bitmap header typography ("LANDFILL" / "RECYCLE") & captions (-lx runs left->right on -Z!)
                txt_l = hdr_band_l & stamp_text(-lx_l, y[s], 'LANDFILL', -0.155, 0.672, 0.155, 0.716)
                txt_r = hdr_band_r & stamp_text(-lx_r, y[s], 'RECYCLE', -0.145, 0.672, 0.145, 0.716)
                sub_l = in_card_l & (y[s] > np.float32(0.45)) & (y[s] < np.float32(0.57)) & (
                    (np.abs(lx_l + np.float32(0.105)) < np.float32(0.038)) | (np.abs(lx_l) < np.float32(0.038)) | (np.abs(lx_l - np.float32(0.105)) < np.float32(0.038))
                )
                sub_r = in_card_r & (y[s] > np.float32(0.45)) & (y[s] < np.float32(0.57)) & (
                    (np.abs(lx_r + np.float32(0.105)) < np.float32(0.038)) | (np.abs(lx_r) < np.float32(0.038)) | (np.abs(lx_r - np.float32(0.105)) < np.float32(0.038))
                )
                cap_l = in_card_l & stamp_text(-lx_l, y[s], 'TRASH ONLY', -0.145, 0.358, 0.145, 0.390)
                cap_r = in_card_r & stamp_text(-lx_r, y[s], 'BOTTLES CANS', -0.160, 0.358, 0.160, 0.390)
                c = np.where((sub_l | sub_r)[:, None], lin_hex('#2c363c')[None, :], c)
                # Recognizable crisp silhouettes: bottle (tapered neck), soda can, newspaper on Recycling;
                # coffee cup (tapered), bag, wrapper on Landfill!
                rl_u = -lx_r
                ico_bottle = sub_r & (((np.abs(rl_u + np.float32(0.105)) < np.float32(0.013)) & (y[s] > np.float32(0.472)) & (y[s] < np.float32(0.525))) |
                                      ((np.abs(rl_u + np.float32(0.105)) < np.float32(0.006)) & (y[s] >= np.float32(0.525)) & (y[s] < np.float32(0.550))))
                ico_can = sub_r & (np.abs(rl_u) < np.float32(0.015)) & (y[s] > np.float32(0.476)) & (y[s] < np.float32(0.542))
                ico_paper = sub_r & (np.abs(rl_u - np.float32(0.105)) < np.float32(0.020)) & (y[s] > np.float32(0.478)) & (y[s] < np.float32(0.542)) & (np.abs(y[s] - np.float32(0.510)) > np.float32(0.004))
                ll_u = -lx_l
                ico_cup = sub_l & (np.abs(ll_u + np.float32(0.105)) < (np.float32(0.011) + np.float32(0.007) * ss(0.47, 0.54, y[s]))) & (y[s] > np.float32(0.474)) & (y[s] < np.float32(0.544))
                ico_bag = sub_l & (np.abs(ll_u) < np.float32(0.018)) & (y[s] > np.float32(0.476)) & (y[s] < np.float32(0.538))
                ico_wrap = sub_l & (np.abs(ll_u - np.float32(0.105)) < np.float32(0.021)) & (np.abs(y[s] - np.float32(0.510)) < np.float32(0.015))
                ico_l = ico_cup | ico_bag | ico_wrap
                ico_r = ico_bottle | ico_can | ico_paper
                # Subtle green LED fullness status dot on upper left compactor collar
                led_d = np.hypot(lx_l - np.float32(0.215), y[s] - np.float32(0.930))
                in_led = on_front & (led_d < np.float32(0.012))
                gfx = (txt_l | txt_r | cap_l | cap_r | ico_l | ico_r).astype(np.float32) * np.float32(0.80)
                c = c + (cream_ink - c) * gfx[:, None]
                c = np.where(in_led[:, None], lin_hex('#3ec25c')[None, :], c)
                r = np.where(in_card_l | in_card_r, np.float32(0.32), r)

            # 4K AWSS hydrant authentic downward iron-oxide rust streaks dripping strictly below the 8 bonnet bolts!
            if p.get('hydrant_body'):
                ang_h = np.arctan2(Pf[s, 2], Pf[s, 0])
                bolt_phase = np.abs(np.sin(ang_h * np.float32(4.0)))  # peaks sharply at the 8 half-step bolt angles (k+0.5)*pi/4!
                bolt_align = ss(0.90, 0.992, bolt_phase)
                below_bonnet = (np.float32(1.0) - ss(0.62, 0.675, y[s])) * ss(0.42, 0.625, y[s])
                below_collar = (np.float32(1.0) - ss(0.31, 0.345, y[s])) * ss(0.16, 0.315, y[s])
                drip = (bolt_align * below_bonnet * np.float32(0.85) + bolt_align * below_collar * np.float32(0.42)) * (np.float32(0.45) + np.float32(0.55) * n3[s])
                drip = np.clip(drip, 0.0, 0.78)
                c = c + (rust_col - c) * drip[:, None]
                r = r + (np.float32(0.86) - r) * drip
                ht += drip * np.float32(0.008)

            # 4K SFMTA Parklet safety corner reflector crisp diagonal chevrons inside slim dark frame
            if p.get('reflector'):
                diag = (y[s] * np.float32(22.0) + (Pf[s, 0] + Pf[s, 2]) * np.float32(22.0))
                chev = (diag - np.floor(diag)) < np.float32(0.52)
                c = np.where(chev[:, None], lin_hex('#d6a422')[None, :], lin_hex('#1e2022')[None, :])
                r = np.where(chev, np.float32(0.18), np.float32(0.52))

            # 4K foliage leaf breakup on parklet planters
            if p.get('foliage'):
                lf = fbm(Pf[s] * np.float32(55.0), seed + 51, 3)
                tip = ss(0.72, 0.94, y[s]) * (np.float32(0.35) + np.float32(0.65) * up[s])
                c = c * (np.float32(0.76) + np.float32(0.48) * lf)[:, None]
                c = c + (sun_leaf - c) * (tip * ss(0.35, 0.72, lf) * np.float32(0.52))[:, None]
                ht += (lf - np.float32(0.5)) * np.float32(0.028)

            # Rubber tire tread micro-grooves
            if p.get('rubber'):
                tr = np.sin(Pf[s, 1] * np.float32(240.0) + Pf[s, 2] * np.float32(240.0)) * np.float32(0.5)
                ht += tr * np.float32(0.010)

            # General realistic outdoor weathering layers (UV fade, vertical rain streaks, edge wear, rust, grime)
            if p.get('fade'):
                lum = (c * luma_w).sum(1, keepdims=True)
                faded = lum * np.float32(1.12) + np.float32(0.018)
                k = (np.float32(p['fade']) * (np.float32(0.28) + np.float32(0.72) * up[s]) * (np.float32(0.55) + np.float32(0.90) * n5[s]))[:, None]
                c = c + (faded - c) * np.clip(k, 0.0, 0.72)
                r = r + np.float32(0.08) * k[:, 0]

            if p.get('streak'):
                mk_st = ss(0.48, 0.74, n3[s]) * np.float32(p['streak']) * (np.float32(0.58) + np.float32(0.42) * (np.float32(1.0) - up[s]))
                c *= (np.float32(1.0) - np.float32(0.26) * mk_st)[:, None]
                r = r + np.float32(0.07) * mk_st

            if p.get('wear'):
                w = np.float32(p['wear']) * ss(0.14, 0.56, convex[s]) * ss(0.30, 0.68, n4[s])
                c = c + (wear_lin[name] - c) * w[:, None]
                r = r + (np.float32(0.36) - r) * w
                mt = mt + (np.float32(p.get('wear_metal', 0.50)) - mt) * w
                ht -= w * np.float32(0.007)

            if p.get('rust'):
                q = n2[s] * np.float32(0.50) + em[s] * np.float32(0.28) + (np.float32(1.0) - ss(0.0, 0.42, y[s])) * np.float32(0.22) + n4[s] * np.float32(0.14)
                rr = np.clip(np.float32(p['rust']) * ss(0.56, 0.78, q) * np.float32(2.0), 0.0, 0.76)
                c = c + (rust_col * (np.float32(0.76) + np.float32(0.48) * n1[s])[:, None] - c) * rr[:, None]
                r = r + (np.float32(0.86) - r) * rr
                mt = mt * (np.float32(1.0) - rr)
                ht += rr * np.float32(0.012)

            if p.get('dust'):
                d = np.float32(p['dust']) * (np.float32(0.45) + np.float32(0.55) * n1[s]) * (np.float32(0.40) + np.float32(0.60) * up[s])
                c = c + (dust * np.float32(1.30) - c) * (d * np.float32(0.38))[:, None]
                r = r + (np.float32(0.62) - r) * d * np.float32(0.48)

            if p.get('grime'):
                g = np.float32(p['grime']) * (np.float32(0.82) * (np.float32(1.0) - ss(-0.05, 0.28, y[s])) + np.float32(0.20) * (np.float32(1.0) - ss(0.0, 0.85, y[s]))) * (np.float32(0.65) + np.float32(0.70) * n4[s])
                g = g + np.float32(p['grime']) * np.float32(0.32) * (np.float32(1.0) - aof[s]) * (np.float32(0.50) + n2[s])
                g = np.clip(g, 0.0, 0.78)
                c = c + (dust * (np.float32(0.76) + np.float32(0.46) * n1[s])[:, None] - c) * g[:, None]
                r = r + (np.float32(0.90) - r) * g
                mt = mt * (np.float32(1.0) - g * np.float32(0.80))

            ao_w = np.float32(0.22) if i in bright_ids else np.float32(0.48)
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

    # Full-frame 4K tangent-space normal map (OpenGL +Y up)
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


def save_jpeg(rgb, path, encode, quality):
    a = srgb_encode(rgb) if encode else np.clip(rgb, 0.0, 1.0).astype(np.float32, copy=False)
    h, w = a.shape[:2]
    img = bpy.data.images.new(os.path.basename(path), w, h, alpha=False)
    img.colorspace_settings.name = 'Non-Color'
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = a
    img.pixels.foreach_set(rgba.ravel())
    del rgba
    img.filepath_raw = path
    img.file_format = 'JPEG'
    img.save(quality=quality)
    bpy.data.images.remove(img)


def apply_materials(obj, kind, paints, maps):
    """Assign explicit semantic glTF material slots sharing ONE 4K PBR texture triple,
    recording `shaderTag`, `surfaceClass`, and `surfaceTagId` in Blender custom properties."""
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


def export_glb(obj, path):
    select_only(obj)
    props = bpy.ops.export_scene.gltf.get_rna_type().properties
    kw = dict(
        filepath=path,
        export_format='GLB',
        use_selection=True,
        export_image_format='JPEG',
        export_jpeg_quality=JPEG_QUALITY_ALB,
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_materials='EXPORT',
        export_animations=False,
        export_skins=False,
        export_morph=False,
        export_extras=True,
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
            assert 'NORMAL' in prim['attributes'], f'{path}: missing NORMAL'
            assert 'TEXCOORD_0' in prim['attributes'], f'{path}: missing TEXCOORD_0'
            uv_acc = js['accessors'][prim['attributes']['TEXCOORD_0']]
            if 'min' in uv_acc and 'max' in uv_acc:
                assert all(0.0 <= v <= 1.0 for v in uv_acc['min'] + uv_acc['max']), f'{path}: UV out of [0,1]'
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
    mats = [mt.get('name') for mt in js.get('materials', [])]
    mat_extras = {mt.get('name'): mt.get('extras', {}) for mt in js.get('materials', [])}
    return {
        'min': mn,
        'max': mx,
        'dims': [mx[i] - mn[i] for i in range(3)],
        'triangles': tris,
        'materials': mats,
        'materialExtras': mat_extras,
        'images': images,
    }


KINDS = {
    'recologyCartCluster': dict(
        build=build_recology_cart_cluster,
        budget=6500,
        ground_z=0.0,
        ao_dist=0.42,
        bevel_r=0.008,
    ),
    'sfGamewellBox': dict(
        build=build_sf_gamewell_box,
        budget=4500,
        ground_z=0.0,
        ao_dist=0.35,
        bevel_r=0.006,
    ),
    'sfKioskJCDecaux': dict(
        build=build_sf_kiosk_jcdecaux,
        budget=7500,
        ground_z=0.0,
        ao_dist=0.50,
        bevel_r=0.009,
    ),
    'sfCafeParklet': dict(
        build=build_sf_cafe_parklet,
        budget=12500,
        ground_z=0.0,
        ao_dist=0.55,
        bevel_r=0.008,
    ),
    'sfAwssHydrant': dict(
        build=build_sf_awss_hydrant,
        budget=5500,
        ground_z=0.0,
        ao_dist=0.30,
        bevel_r=0.006,
    ),
    'sfBigbellyBin': dict(
        build=build_sf_bigbelly_bin,
        budget=4500,
        ground_z=0.0,
        ao_dist=0.40,
        bevel_r=0.007,
    ),
}


def build_kind(kind):
    spec = KINDS[kind]
    reset()
    m = Mesh()
    extra = spec['build'](m) or {}
    obj, paints = to_object(m, kind)
    unwrap_smart(obj)

    cover, pid, P, Nn, ao, edge = bake_channels(
        obj, ATLAS_PX, AO_BAKE_PX, ground_z=spec['ground_z'], ao_dist=spec['ao_dist'], bevel_r=spec['bevel_r']
    )
    col, rough, metal, nrm, ao_b = weather(kind, paints, cover, pid, P, Nn, ao, edge)
    del cover, pid, P, Nn, ao, edge
    gc.collect()

    orm = np.stack([ao_b, rough, metal], axis=-1)
    del ao_b, rough, metal

    out_glb = os.path.join(OUT_DIR, f'{kind}-v1.glb')
    os.makedirs(OUT_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory() as tdir:
        maps = {
            'albedo': os.path.join(tdir, f'{kind}-albedo.jpg'),
            'orm': os.path.join(tdir, f'{kind}-orm.jpg'),
            'normal': os.path.join(tdir, f'{kind}-normal.jpg'),
        }
        save_jpeg(col, maps['albedo'], encode=True, quality=JPEG_QUALITY_ALB)
        del col
        save_jpeg(orm, maps['orm'], encode=False, quality=JPEG_QUALITY_ORM)
        del orm
        save_jpeg(nrm, maps['normal'], encode=False, quality=JPEG_QUALITY_NRM)
        del nrm
        gc.collect()
        apply_materials(obj, kind, paints, maps)
        export_glb(obj, out_glb)

    info = read_glb_info(out_glb)
    data = open(out_glb, 'rb').read()
    expected_mats = [sp['name'] for sp in SEMANTIC_MATS[kind]]
    assert info['materials'] == expected_mats, f'{kind}: materials {info["materials"]} != {expected_mats}'
    for sp in SEMANTIC_MATS[kind]:
        ex = info['materialExtras'].get(sp['name'], {})
        assert ex.get('shaderTag') == sp['shaderTag'], f'{kind} {sp["name"]}: missing/bad shaderTag {ex}'
        assert ex.get('surfaceClass') == sp['surfaceClass'], f'{kind} {sp["name"]}: missing/bad surfaceClass {ex}'
    assert len(info['images']) == 3, f'{kind}: expected 3 shared 4K images, got {len(info["images"])}'
    assert all(im['baseline'] and im['mime'] == 'image/jpeg' and im['size'] == [ATLAS_PX, ATLAS_PX]
               for im in info['images']), f'{kind}: bad images {info["images"]}'
    assert info['triangles'] <= spec['budget'], f'{kind}: {info["triangles"]} tris exceeds budget {spec["budget"]}'

    mat_tags = {
        sp['name']: {
            'shaderTag': sp['shaderTag'],
            'surfaceClass': sp['surfaceClass'],
            'surfaceTagId': sp['surfaceTagId'],
        }
        for sp in SEMANTIC_MATS[kind]
    }
    row = {
        'path': f'public/assets/street-props/{kind}-v1.glb',
        'url': f'/assets/street-props/{kind}-v1.glb',
        'sha256': hashlib.sha256(data).hexdigest(),
        'bytes': len(data),
        'triangles': info['triangles'],
        'triangleBudget': spec['budget'],
        'dimensionsM': [round(d, 4) for d in info['dims']],
        'boundsM': {
            'min': [round(x, 4) for x in info['min']],
            'max': [round(x, 4) for x in info['max']],
        },
        'scale': 1.0,
        'materials': info['materials'],
        'materialTags': mat_tags,
        'atlasPx': ATLAS_PX,
        'images': info['images'],
        'source': {
            'generator': 'procedural Blender model and 4K Cycles-baked PBR weathering atlas (this script); no imported, generated or traced geometry',
            'script': 'scripts/assets/build-sf-vlog-props-v1.py',
            'scriptSha256': hashlib.sha256(open(SCRIPT, 'rb').read()).hexdigest(),
            'blender': bpy.app.version_string,
            'license': 'authored for this repository',
        },
        **extra,
    }
    print(
        f'[sf-vlog-props-v1] {kind}: {info["triangles"]}/{spec["budget"]} tris, '
        f'{len(data)} B ({len(data) / 1048576:.2f} MiB), dims {[round(d, 3) for d in info["dims"]]}, '
        f'bounds min={[round(x, 3) for x in info["min"]]} max={[round(x, 3) for x in info["max"]]}'
    )
    return row


# ============================================================================ Cycles studio critique renders

def setup_studio_scene():
    reset()
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 40
    sc.cycles.use_denoising = False
    for vt in ('AgX', 'Filmic', 'Standard'):
        try:
            sc.view_settings.view_transform = vt
            break
        except TypeError:
            continue

    world = bpy.data.worlds.new('studio_w')
    sc.world = world
    bg = world.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = (0.74, 0.78, 0.83, 1.0)
    bg.inputs['Strength'].default_value = 0.90

    sun = bpy.data.objects.new('key_sun', bpy.data.lights.new('key_sun', 'SUN'))
    sun.data.energy = 3.2
    sun.data.angle = math.radians(3.0)
    sun.rotation_euler = (math.radians(46), math.radians(10), math.radians(-140))
    sc.collection.objects.link(sun)

    fill = bpy.data.objects.new('fill_sun', bpy.data.lights.new('fill_sun', 'SUN'))
    fill.data.energy = 0.85
    fill.data.angle = math.radians(18.0)
    fill.data.color = (0.85, 0.92, 1.0)
    fill.rotation_euler = (math.radians(60), math.radians(-15), math.radians(45))
    sc.collection.objects.link(fill)

    gm = bpy.data.materials.new('studio_floor')
    gb = next(n for n in gm.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    gb.inputs['Base Color'].default_value = (0.58, 0.59, 0.60, 1.0)
    gb.inputs['Roughness'].default_value = 0.90
    me_g = bpy.data.meshes.new('studio_floor')
    me_g.from_pydata([(-25, -25, 0), (25, -25, 0), (25, 25, 0), (-25, 25, 0)], [], [[0, 1, 2, 3]])
    og = bpy.data.objects.new('studio_floor', me_g)
    og.data.materials.append(gm)
    sc.collection.objects.link(og)
    return sc


def import_daylight_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    objs = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
    for o in objs:
        for mt in o.data.materials:
            if mt and mt.node_tree:
                for nd in mt.node_tree.nodes:
                    if nd.type == 'BSDF_PRINCIPLED':
                        nd.inputs['Emission Strength'].default_value = 0.0
    return objs


def shoot_cam(sc, filepath, loc, target, lens=50.0, res=(900, 900), ortho_scale=None):
    cd = bpy.data.cameras.new('cam')
    if ortho_scale is not None:
        cd.type = 'ORTHO'
        cd.ortho_scale = ortho_scale
    else:
        cd.lens = lens
    cd.clip_end = 500.0
    cam = bpy.data.objects.new('cam', cd)
    sc.collection.objects.link(cam)
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.filepath = filepath
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam, do_unlink=True)


def render_critique_sheets(render_dir, kinds):
    """Render Cycles studio turntable & close-up inspection previews for each prop.
    Note: after glTF import into Blender, glTF -Z (front) maps to Blender +Y!"""
    os.makedirs(render_dir, exist_ok=True)

    if 'recologyCartCluster' in kinds:
        sc = setup_studio_scene()
        import_daylight_glb(os.path.join(OUT_DIR, 'recologyCartCluster-v1.glb'))
        shoot_cam(sc, os.path.join(render_dir, '01_recology_front_3q.png'),
                  (-1.85, 2.55, 1.35), (0.0, 0.0, 0.50), lens=46.0, res=(1050, 780))
        shoot_cam(sc, os.path.join(render_dir, '01_recology_rear_3q.png'),
                  (1.85, -2.45, 1.25), (0.0, 0.0, 0.48), lens=46.0, res=(1050, 780))

    if 'sfGamewellBox' in kinds:
        sc = setup_studio_scene()
        import_daylight_glb(os.path.join(OUT_DIR, 'sfGamewellBox-v1.glb'))
        shoot_cam(sc, os.path.join(render_dir, '02_gamewell_front_3q.png'),
                  (-1.68, 2.95, 1.15), (0.0, 0.0, 1.03), lens=48.0, res=(820, 1120))
        shoot_cam(sc, os.path.join(render_dir, '02_gamewell_closeup.png'),
                  (-0.42, 0.95, 1.54), (0.0, 0.0, 1.48), lens=52.0, res=(900, 900))

    if 'sfKioskJCDecaux' in kinds:
        sc = setup_studio_scene()
        import_daylight_glb(os.path.join(OUT_DIR, 'sfKioskJCDecaux-v1.glb'))
        shoot_cam(sc, os.path.join(render_dir, '03_kiosk_front_3q.png'),
                  (-2.85, 4.95, 2.15), (0.0, 0.0, 2.02), lens=48.0, res=(860, 1120))
        shoot_cam(sc, os.path.join(render_dir, '03_kiosk_closeup_crown.png'),
                  (-1.45, 2.75, 2.95), (0.0, 0.0, 2.85), lens=50.0, res=(960, 860))

    if 'sfCafeParklet' in kinds:
        sc = setup_studio_scene()
        import_daylight_glb(os.path.join(OUT_DIR, 'sfCafeParklet-v1.glb'))
        shoot_cam(sc, os.path.join(render_dir, '04_parklet_road_3q.png'),
                  (-4.6, 5.4, 2.35), (0.0, 0.0, 0.95), lens=42.0, res=(1200, 820))
        shoot_cam(sc, os.path.join(render_dir, '04_parklet_sidewalk_3q.png'),
                  (4.5, -5.2, 2.25), (0.0, 0.0, 0.92), lens=42.0, res=(1200, 820))
        shoot_cam(sc, os.path.join(render_dir, '04_parklet_closeup_planter.png'),
                  (-1.45, -2.65, 1.42), (-2.15, 0.0, 0.72), lens=46.0, res=(980, 780))

    if 'sfAwssHydrant' in kinds:
        sc = setup_studio_scene()
        import_daylight_glb(os.path.join(OUT_DIR, 'sfAwssHydrant-v1.glb'))
        shoot_cam(sc, os.path.join(render_dir, '05_hydrant_front_3q.png'),
                  (-0.88, 1.25, 0.62), (0.0, 0.0, 0.44), lens=52.0, res=(900, 960))
        shoot_cam(sc, os.path.join(render_dir, '05_hydrant_side_closeup.png'),
                  (0.95, 0.72, 0.56), (0.0, 0.0, 0.48), lens=56.0, res=(900, 900))

    if 'sfBigbellyBin' in kinds:
        sc = setup_studio_scene()
        import_daylight_glb(os.path.join(OUT_DIR, 'sfBigbellyBin-v1.glb'))
        shoot_cam(sc, os.path.join(render_dir, '06_bigbelly_front_3q.png'),
                  (-1.55, 2.25, 1.22), (0.0, 0.0, 0.64), lens=48.0, res=(1050, 820))
        shoot_cam(sc, os.path.join(render_dir, '06_bigbelly_top_solar.png'),
                  (1.15, 1.65, 1.85), (0.0, 0.0, 0.95), lens=48.0, res=(1000, 800))

    print(f'[sf-vlog-props-v1] studio critique renders written to {render_dir}')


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
        prov = {
            'version': 'sf-vlog-props-v1',
            'note': (
                'San Francisco citywide street-vlog hero street furniture modelled from parameters by '
                'scripts/assets/build-sf-vlog-props-v1.py in Blender: no imported, generated or traced '
                'geometry and no downloaded imagery. Frame: glTF Y up, origin at ground center y = 0.0, '
                '+X along street/curb frontage, -Z toward roadway/front, +Z toward sidewalk/building back. '
                'Every GLB embeds ONE shared 4K (4096x4096) baseline JPEG PBR triple (sRGB albedo, '
                'OpenGL +Y tangent-space normal, linear ORM R=AO G=rough B=metal) reused across explicit '
                'semantic material slots carrying extras.shaderTag / extras.surfaceClass / extras.surfaceTagId.'
            ),
            'assets': {k: rows[k] for k in sorted(rows)},
            'dimensionSources': SOURCES,
            'surfaceTagRegistry': {
                '0': 'generic',
                '1': 'painted-metal',
                '2': 'bare-metal',
                '3': 'cast-iron/steel',
                '4': 'emissive-glass',
                '5': 'fabric',
                '6': 'wood',
                '7': 'foliage',
                '8': 'soil-mulch',
                '9': 'stone-concrete',
                '10': 'glass-block',
            },
            'materialNames': {
                'recology_hdpe_bins:painted-metal': 'weathered SF blue recycling, green compost & black landfill rotational-molded HDPE rollout carts (ORM.B=0 dielectric)',
                'recology_wheels_rubber:rubber': 'matte dusty molded black rubber cart wheels & treads',
                'recology_steel_hardware:steel': 'galvanized steel wheel axles, hub caps & front hydraulic lifter catch bars',
                'gamewell_red_enamel:painted-metal': 'SFFD deep crimson-vermilion enameled cast-iron cottage call box & white pedestal identification stripe',
                'gamewell_pedestal_iron:cast-iron': 'fluted charcoal-grey cast-iron street pedestal, base bolts & beacon weather cap',
                'gamewell_brass_handle:brass': 'patinated turned brass quick-action pull lever, door hinges, escutcheon & gable emblem',
                'gamewell_beacon_glass:emissive-glass': '16-flute Fresnel ribbed translucent amber-red glass beacon dome (optional night glow)',
                'kiosk_hunter_green:painted-metal': 'deep Parisian/SF hunter-green painted cast-iron fluted pilasters, scalloped cornice & ribbed dome',
                'kiosk_base_iron:cast-iron': 'fluted charcoal-green cast-iron circular base plinth & hill skirt',
                'kiosk_brass_trim:brass': 'weathered brass sill trim, header frieze rings, lock plates & finial collar',
                'kiosk_poster_glass:emissive-glass': '3 curved glazed backlit SF civic/cultural exhibition poster display bays',
                'parklet_redwood:wood': 'weathered California coastal redwood beveled deck planks, privacy slats & top drink rail',
                'parklet_steel_frame:painted-metal': 'matte charcoal-black steel posts, slope curb skirt, bistro furniture & SFMTA corner safety reflectors',
                'parklet_galvanized_planter:metal': 'spangled corrugated galvanized zinc-steel end planters',
                'parklet_soil:soil': 'dark moist organic potting soil beds inside end planters',
                'parklet_foliage:foliage': 'layered coastal rosemary/olive/boxwood planter greenery',
                'parklet_string_bulbs:emissive-glass': 'warm 2400 K vintage Edison festoon string-light glass bulbs',
                'hydrant_white_enamel:painted-metal': 'multi-coat municipal SF off-white cast-iron hydrant barrel with downward bolt rust streaks & edge chips',
                'hydrant_bonnet_accent:painted-metal': 'SF AWSS high-pressure cobalt-blue ribbed bonnet & domed nozzle caps',
                'hydrant_chains_iron:cast-iron': 'oxidized iron retaining chains, chain lugs & flange hex bolts',
                'hydrant_brass_nut:brass': 'weathered brass 5-sided pentagon top operating nut, nozzle nuts & threaded collars',
                'bigbelly_body_steel:painted-metal': 'hunter-green & charcoal powder-coated steel dual compactor cabinets with SF blue recycling accent',
                'bigbelly_stainless:stainless': 'brushed stainless-steel pull hopper handle, foot pedal, aperture collars & solar frame',
                'bigbelly_solar_glass:clear-glass': 'angled monocrystalline 4x6 photovoltaic silicon wafer solar roof panel under clear glazing',
                'bigbelly_base_iron:cast-iron': 'scuffed charcoal steel toe-kick leveling plinth, hill skirt & recessed chute cavities',
            },
        }
        with open(OUT_PROV, 'w') as fh:
            json.dump(prov, fh, indent=2)
            fh.write('\n')
        print(f'[sf-vlog-props-v1] wrote {OUT_PROV}')

    if render_dir:
        render_critique_sheets(render_dir, [k for k in only if os.path.exists(os.path.join(OUT_DIR, f'{k}-v1.glb'))])


if __name__ == '__main__':
    main()
